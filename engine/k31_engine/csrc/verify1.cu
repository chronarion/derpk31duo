// K31_VERIFY1 (docs/verifier.md): a verify step's sampling (vLLM's rejection sampler, block verification) in one kernel.
//
// 128 blocks of 1,280 tokens. In a block five groups of five warps; group g takes the step's rows g, g + 5, .., a thread
// eight tokens of each. Two meetings of all the blocks: the last to arrive at the first adds up the partial sums of the
// softmaxes and publishes each row's scales; the last to arrive at the second decides and writes the outputs. Every sum runs
// in a fixed order: the same inputs give the same bits in every run and on both stations.
//
// K31_VERIFY1=3, the verify head by halves: 128 blocks of 640 tokens, a thread four, over this station's half of the vocabulary (for
// more than 20 rows 64 of 1,280, twice, each time for half of the rows). At each meeting the last block sends what its half gave (the sums and the drafts' logits, 20 bytes a row;
// then each row's best token and mass, 16) and waits for the other half's: no logits cross. The parts are put together in the
// vocabulary's order on both stations.
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define DEV __device__ __forceinline__

namespace verify1 {

constexpr int V = 163840, G = 128, SL = V / G;         // the vocabulary, blocks, tokens per block
constexpr int GR = 5, WR = 5, NT = GR * WR * 32;       // groups of warps, warps per group, threads
constexpr int MAXR = 8, MAXN = 40;                     // requests, rows

struct Args {                                          // verify1.py _Args
  const uint16_t *half[2], *draft;                     // BF16: the logits of the vocabulary's halves, [row][V / 2], ldl apart;
                                                       // [slot][position][V], ds0 and ds1 apart
  const int *ids;                                      // the step's tokens, their positions
  const long long *pos;
  const int *seq;                                      // [R]: the request's length with this step's tokens
  long long *out;                                      // [R][cols], cols apart: accepted drafts and one more
  int *num, *rej;                                      // [R]: tokens sampled, tokens rejected
  float4 *pa, *pb, *pc;                                // scratch: [MAXN][G], [MAXN][G], [MAXN]
  unsigned *ctr;                                       // [3] (0 between launches): blocks at the first meeting, its end, the second
  unsigned *err;                                       // waits given up
  // one half from the other station (K31_LS_VSPLIT): its message's trailer, {seq, ..}, awaited until seq = tag + 256 *seq_ctr;
  // null: both halves are here
  const unsigned long long *trailer;
  const long long *seq_ctr;
  unsigned *status;                                    // the wire's (vsx.cu: [0] timeouts, [4] received, [5], [6])
  long long timeout_ns, tag;
  // K31_VERIFY1=3: the two messages, each with a channel of its own (duolink.h, ring mode): the slot it is written to, the one the
  // other station's lands in, the bell (its descriptors behind it), [rings so far, the proxy's ack as last read], the offset there
  struct Msg {
    uint8_t *slot;
    const uint8_t *land;
    uint8_t *bell;
    unsigned long long *ringst;
    unsigned long long dst;
    uint32_t src, tag;
  } msg[2];
  long long ldl, ds0, ds1;
  long long seed[MAXR];
  int start[MAXR + 1], first[MAXR];                    // each request's first row, that row's token among the step's
  int slot[MAXR], prefill[MAXR];                       // its slot, prompt length
  int greedy, cols, R, N;                              // bit r: request r at temperature 0 (else 1); rows in all
  int me, ring_k;                                      // K31_VERIFY1=3: this station's half (else -1); descriptors a channel
  int wide;                                            // ... 0: 64 blocks for 20 rows too (tests: two stations on one GPU)
};

DEV float bf(uint32_t b) { return __uint_as_float(b << 16); }
DEV float lo(uint32_t w) { return bf(w & 0xFFFF); }
DEV float hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

DEV float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
  return v;
}
DEV float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}
// the larger value, the lower token of equal ones
DEV bool better(float g, int t, float best, int at) { return g > best || (g == best && t < at); }
DEV void warp_best(float &g, int &t) {
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float og = __shfl_xor_sync(~0u, g, o);
    const int ot = __shfl_xor_sync(~0u, t, o);
    if (better(og, ot, g, t)) g = og, t = ot;
  }
}

// --------------------------------------------------------------------------------- vLLM's draws (gumbel.py, tl.rand)
DEV uint32_t rotl(uint32_t v, int s) { return v << s | v >> (32 - s); }
DEV uint32_t mix(uint32_t h, uint32_t k) {
  k *= 0xCC9E2D51u;
  k = rotl(k, 15);
  k *= 0x1B873593u;
  h ^= k;
  h = rotl(h, 13);
  return h * 5 + 0xE6546B64u;
}
// the Gumbel noise at `token` is -log of this; h0: the hash of the seed and the position
DEV float expo(uint32_t h0, uint32_t token) {
  uint32_t h = mix(h0, token);
  h ^= 16;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  const float u = (float)(int)(h >> 16) * 1.52587890625e-05f + ((float)(int)(h & 0xFFFF) + 0.5f) * 2.3283064365386963e-10f;
  if (u < 0.25f) {
    float p = 1.f / 8.f;
    p = 1.f / 7.f + u * p;
    p = 1.f / 6.f + u * p;
    p = 1.f / 5.f + u * p;
    p = 1.f / 4.f + u * p;
    p = 1.f / 3.f + u * p;
    p = 1.f / 2.f + u * p;
    p = 1.f + u * p;
    return u * p;
  }
  return -logf(fmaxf(1.f - u, 5.960464477539063e-08f));
}
// the uniform draw of a verified position
DEV float philox(long long seed, long long pos) {
  uint32_t c0 = (uint32_t)pos, c1 = (uint32_t)(pos >> 32), c2 = 0, c3 = 0;
  uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
#pragma unroll
  for (int i = 0; i < 10; i++) {
    const uint32_t p0 = c0, p2 = c2;
    c0 = __umulhi(0xCD9E8D57u, p2) ^ c1 ^ k0;
    c2 = __umulhi(0xD2511F53u, p0) ^ c3 ^ k1;
    c1 = 0xCD9E8D57u * p2;
    c3 = 0xD2511F53u * p0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  int x = (int)c0;
  if (x < 0) x = ~x;
  return fmaxf((float)x * 4.6566127342e-10f, 4.6566127342e-10f);
}

DEV unsigned long long now_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEV unsigned long long ld_acq(const unsigned long long *p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV unsigned now_us() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return (unsigned)(t / 1000);
}
DEV float4 vload(const float4 *p) {
  const volatile float *q = (const volatile float *)p;
  return make_float4(q[0], q[1], q[2], q[3]);
}

// (m, s) of several parts of a softmax, sum over the part = s e^m -> of all of the warp's
DEV void warp_lse(float &m, float &s) {
  const float M = warp_max(m);
  s = warp_sum(s * expf(m - M));
  m = M;
}

DEV void st_sys(void *p, unsigned long long v) { asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }

// what a message's sender needs of device memory, loaded when its block begins
struct Ready {
  unsigned long long seq, prev, ack;
};
DEV Ready ready(const Args &a, const Args::Msg &m) {
  const volatile unsigned long long *rs = m.ringst;
  return {(unsigned long long)*(const volatile long long *)a.seq_ctr * 256ull + m.tag, rs[0], rs[1]};
}
// one thread, behind a barrier behind every writer of m.slot[0 .. len): the trailer, the descriptor, the ring (vsx.cu's
// k_vsx_ring_fast)
DEV void post(const Args &a, const Args::Msg &m, const Ready &r, uint32_t len) {
  st_sys(m.slot + len + 8, (unsigned long long)len | (unsigned long long)m.tag << 32);
  st_sys(m.slot + len, r.seq);
  const unsigned k = (unsigned)a.ring_k;
  if (r.prev + 1 - r.ack > k) {                        // (descriptor prev % k may be unread)
    const unsigned long long *pa = (const unsigned long long *)(m.bell + 24);
    unsigned long long ack = ld_acq(pa);
    if (r.prev + 1 - ack > k) {
      atomicAdd(a.status + 1, 1u);
      const unsigned long long t0 = now_ns();
      while (r.prev + 1 - (ack = ld_acq(pa)) > k)
        if ((long long)(now_ns() - t0) > a.timeout_ns) {
          atomicAdd(a.status + 2, 1u);
          break;
        }
    }
    m.ringst[1] = ack;
  }
  uint8_t *dd = m.bell + 64 + (size_t)(r.prev % k) * 16;
  st_sys(dd, (unsigned long long)(len + 16u) | (unsigned long long)m.src << 32);
  st_sys(dd + 8, m.dst);
  __threadfence_system();                              // (all of the message, by whichever thread, before the ring)
  st_sys(m.bell, r.prev + 1);
  m.ringst[0] = r.prev + 1;
  atomicAdd(a.status + 3, 1u);
}
// one thread: until the other station's message of len bytes is there (the block reads it behind its next barrier)
DEV void await_msg(const Args &a, const Args::Msg &m, unsigned long long seq, uint32_t len) {
  const unsigned long long *p = (const unsigned long long *)(m.land + len);
  const unsigned long long t0 = now_ns();
  unsigned long long v;
  while ((v = ld_acq(p)) != seq)
    if ((long long)(now_ns() - t0) > a.timeout_ns) {
      atomicAdd(a.status, 1u);
      atomicExch(a.status + 5, (unsigned)seq);
      atomicExch(a.status + 6, (unsigned)v);
      return;
    }
  atomicAdd(a.status + 4, 1u);
}

// KT: rows per group in a block; P: parts of the rows (a block takes one of them); HALF: over this station's half of the vocabulary;
// TOK: tokens per thread
template <int KT, int P, bool HALF, int TOK>
__global__ void __launch_bounds__(NT, 1) k_verify(const Args a) {
  constexpr int KR = KT * P, TN = GR * KR;             // rows per group, in all
  constexpr int SLC = WR * 32 * TOK, S = (HALF ? V / 2 : V) / SLC;   // tokens per slice, slices
  __shared__ float4 sh[TN][WR];                        // a row's partial results, per warp
  __shared__ float st[TN][4];                          // a row's: scale, scale, joint ratio, mass
  __shared__ int dr[TN], win[TN];                      // the draft a row verifies (-1 none), its token
  __shared__ uint32_t hs[TN];                          // the hash of its seed and position
  __shared__ long long ps[TN];                         // its token's position
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = wid / WR, w = wid % WR, b = blockIdx.x;
  const int sl = b % S, first = b / S * GR * KT;       // the block's slice, its first row
  const int at = (HALF ? a.me * (V / 2) : 0) + sl * SLC + (w * 32 + lane) * TOK;   // the thread's first token
  const bool lead = w == 0 && lane == 0;               // the group's thread that puts its warps' parts together
  auto req = [&](int t) {
    int r = 0;
#pragma unroll
    for (int q = 1; q < MAXR; q++)
      if (q < a.R && t >= a.start[q]) r = q;
    return r;
  };
  Ready rd[2] = {};
  if (HALF && tid == 0) rd[0] = ready(a, a.msg[0]), rd[1] = ready(a, a.msg[1]);
  auto vec = [](const uint16_t *p) {
    if (TOK == 8) return *(const uint4 *)p;
    const uint2 v = *(const uint2 *)p;
    return make_uint4(v.x, v.y, 0u, 0u);
  };
  // ---- the thread's rows
  bool on[KT], raw[KT], greedy[KT];                    // raw: sampled from the target alone
  uint4 xv[KT], yv[KT];                                // its logits, the drafter's
  auto target = [&](int t) { return vec(a.half[at / (V / 2)] + t * a.ldl + at % (V / 2)); };
#pragma unroll
  for (int k = 0; k < KT; k++) {                       // every load that waits for none first
    const int t = first + g + GR * k;
    on[k] = t < a.N;
    raw[k] = greedy[k] = false;
    if (!on[k]) continue;
    const int r = req(t);
    greedy[k] = a.greedy >> r & 1;
    if (a.trailer == nullptr) xv[k] = target(t);
    if (t + 1 < a.start[r + 1] && !greedy[k]) yv[k] = vec(a.draft + a.slot[r] * a.ds0 + (t - a.start[r]) * a.ds1 + at);
  }
  if (a.trailer != nullptr) {                          // the other station's half
    if (tid == 0) {
      const unsigned long long seq = (unsigned long long)*(const volatile long long *)a.seq_ctr * 256ull + a.tag;
      const unsigned long long t0 = now_ns();
      unsigned long long v;
      bool there = true;
      while ((v = ld_acq(a.trailer)) != seq)
        if ((long long)(now_ns() - t0) > a.timeout_ns) {
          there = false;
          break;
        }
      if (b == 0) {
        if (there) {
          atomicAdd(a.status + 4, 1u);
        } else {
          atomicAdd(a.status, 1u);
          atomicExch(a.status + 5, (unsigned)seq);
          atomicExch(a.status + 6, (unsigned)v);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < KT; k++)
      if (on[k]) xv[k] = target(first + g + GR * k);
  }
  if (tid < TN) dr[tid] = -1;
  if (tid < a.N) {                                     // thread t: row t's draft, position, hash; the draft's logits (for 2.)
    const int t = tid, r = req(t), i = t - a.start[r], j = a.first[r] + i;
    ps[t] = a.pos[j];
    hs[t] = mix(mix(mix(0, (uint32_t)a.seed[r]), (uint32_t)(a.seed[r] >> 32)), (uint32_t)ps[t]);
    if (t + 1 < a.start[r + 1]) {
      int d = a.ids[j + 1];
      if (a.pos[j + 1] - (i + 1) < a.prefill[r]) d = -1;             // (a placeholder: the prompt is not through)
      dr[t] = d;
      if (d >= 0 && !(a.greedy >> r & 1)) {
        if (!HALF || d / (V / 2) == a.me) st[t][0] = bf(a.half[d / (V / 2)][t * a.ldl + d % (V / 2)]);
        st[t][1] = bf(a.draft[a.slot[r] * a.ds0 + i * a.ds1 + d]);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < KT; k++)
    if (on[k]) raw[k] = dr[first + g + GR * k] < 0;
  auto drafted = [&](int t) { return t < a.N && dr[t] >= 0 && !(a.greedy >> req(t) & 1); };
  // ---- 1. each drafted row's softmax sums over the block's tokens
#pragma unroll
  for (int k = 0; k < KT; k++)
    if (on[k] && !raw[k] && !greedy[k]) {
      const int t = first + g + GR * k;
      const uint32_t x[4] = {xv[k].x, xv[k].y, xv[k].z, xv[k].w}, y[4] = {yv[k].x, yv[k].y, yv[k].z, yv[k].w};
      float mx = -1e30f, my = -1e30f;
#pragma unroll
      for (int q = 0; q < TOK / 2; q++) {
        mx = fmaxf(mx, fmaxf(lo(x[q]), hi(x[q])));
        my = fmaxf(my, fmaxf(lo(y[q]), hi(y[q])));
      }
      mx = warp_max(mx);
      my = warp_max(my);
      float sx = 0.f, sy = 0.f;
#pragma unroll
      for (int q = 0; q < TOK / 2; q++) {
        sx += expf(lo(x[q]) - mx);
        sx += expf(hi(x[q]) - mx);
        sy += expf(lo(y[q]) - my);
        sy += expf(hi(y[q]) - my);
      }
      sx = warp_sum(sx);
      sy = warp_sum(sy);
      if (lane == 0) sh[t][w] = make_float4(mx, sx, my, sy);
    }
  __syncthreads();
  // (two parts of a row's sums; a row's parts put together by its lead thread)
  auto both = [](const float4 &p, const float4 &q) {
    const float mx = fmaxf(p.x, q.x), my = fmaxf(p.z, q.z);
    return make_float4(mx, p.y * expf(p.x - mx) + q.y * expf(q.x - mx), my, p.w * expf(p.z - my) + q.w * expf(q.z - my));
  };
  auto join = [&](int t) {
    float4 v = sh[t][0];
#pragma unroll
    for (int q = 1; q < WR; q++) v.x = fmaxf(v.x, sh[t][q].x), v.z = fmaxf(v.z, sh[t][q].z);
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int q = 0; q < WR; q++) s0 += sh[t][q].y * expf(sh[t][q].x - v.x), s1 += sh[t][q].w * expf(sh[t][q].z - v.z);
    return make_float4(v.x, s0, v.z, s1);
  };
  if (lead) {
#pragma unroll
    for (int k = 0; k < KT; k++)
      if (on[k] && !raw[k] && !greedy[k]) a.pa[(first + g + GR * k) * G + sl] = join(first + g + GR * k);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&a.ctr[0], 1u) == S * P - 1;
  __syncthreads();
  if (last) {                                          // ---- 2. the rows' scales
    __threadfence();
#pragma unroll
    for (int k = 0; k < KR; k++) {
      const int t = g + GR * k;
      if (drafted(t)) {
        const int p = w * 32 + lane;
        float4 v = p < S ? vload(a.pa + t * G + p) : make_float4(-1e30f, 0.f, -1e30f, 0.f);
        warp_lse(v.x, v.y);
        warp_lse(v.z, v.w);
        if (lane == 0) sh[t][w] = v;
      }
    }
    __syncthreads();
    if (lead) {
#pragma unroll 1
      for (int k = 0; k < KR; k++) {
        const int t = g + GR * k;
        if (!drafted(t)) continue;
        sh[t][0] = join(t);
        if (HALF) {
          ((float4 *)a.msg[0].slot)[t] = sh[t][0];
          ((float *)(a.msg[0].slot + 16 * a.N))[t] = st[t][0];
        }
      }
    }
    __syncthreads();
    if (HALF) {
      if (tid == 0) {
        const uint32_t len = 16 * a.N + (4 * a.N + 15) / 16 * 16;
        post(a, a.msg[0], rd[0], len);
        await_msg(a, a.msg[0], rd[0].seq, len);
      }
      __syncthreads();
    }
    if (lead) {
#pragma unroll 1
      for (int k = 0; k < KR; k++) {
        const int t = g + GR * k;
        if (!drafted(t)) continue;
        float4 v = sh[t][0];
        if (HALF) {
          const float4 o = vload((const float4 *)a.msg[0].land + t);
          v = a.me == 0 ? both(v, o) : both(o, v);
          if (dr[t] / (V / 2) != a.me) st[t][0] = ((const volatile float *)(a.msg[0].land + 16 * a.N))[t];
        }
        const float lx = v.x + logf(v.y), ly = v.z + logf(v.w);
        st[t][2] = (st[t][0] - lx) - (st[t][1] - ly);
        st[t][0] = lx;
        st[t][1] = ly;
      }
    }
    __syncthreads();
    if (tid == 0) {
      for (int r = 0; r < a.R; r++) {
        if (a.greedy >> r & 1) continue;
        float p = 0.f;                                 // the log of the running joint ratio
        for (int t = a.start[r]; t < a.start[r + 1] - 1 && dr[t] >= 0; t++) {
          const float before = p;
          p = fminf(p + st[t][2], 0.f);
          a.pc[t] = make_float4(before - st[t][0], -st[t][1], p, 0.f);
        }
      }
      __threadfence();
      atomicExch(&a.ctr[1], 1u);
    }
  }
  if (tid == 0) {
    const unsigned t0 = now_us();
    const unsigned most = 200000u + (a.trailer != nullptr || HALF ? (unsigned)(a.timeout_ns / 1000) : 0u);
    while (*(volatile unsigned *)&a.ctr[1] == 0)
      if (now_us() - t0 > most) {
        atomicAdd(a.err, 1u);
        break;
      }
    __threadfence();
  }
  __syncthreads();
  // ---- 3. each row's token over the block's, the drafted rows' masses
#pragma unroll
  for (int k = 0; k < KT; k++)
    if (on[k]) {
      const int t = first + g + GR * k;
      const uint32_t x[4] = {xv[k].x, xv[k].y, xv[k].z, xv[k].w}, h0 = hs[t];
      float best = -INFINITY, mass = 0.f;
      int tok = at;
      if (raw[k] || greedy[k]) {
#pragma unroll
        for (int q = 0; q < TOK; q++) {
          float v = q & 1 ? hi(x[q >> 1]) : lo(x[q >> 1]);
          if (!greedy[k]) v -= logf(expo(h0, (uint32_t)(at + q)));
          if (v > best) best = v, tok = at + q;
        }
        warp_best(best, tok);
      } else {
        const float4 c = vload(a.pc + t);
        const uint32_t y[4] = {yv[k].x, yv[k].y, yv[k].z, yv[k].w};
        best = 0.f;
#pragma unroll
        for (int q = 0; q < TOK; q++) {
          const float xx = q & 1 ? hi(x[q >> 1]) : lo(x[q >> 1]), yy = q & 1 ? hi(y[q >> 1]) : lo(y[q >> 1]);
          const float v = fmaxf(expf(xx + c.x) - expf(yy + c.y), 0.f);
          mass += v;
          const float key = v / expo(h0, (uint32_t)(at + q));
          if (key > best) best = key, tok = at + q;
        }
        warp_best(best, tok);
        mass = warp_sum(mass);
      }
      if (lane == 0) sh[t][w] = make_float4(best, __int_as_float(tok), mass, 0.f);
    }
  __syncthreads();
  auto pick = [&](int t) {
    float best = sh[t][0].x, mass = 0.f;
    int tok = __float_as_int(sh[t][0].y);
#pragma unroll
    for (int q = 1; q < WR; q++) {
      const int o = __float_as_int(sh[t][q].y);
      if (better(sh[t][q].x, o, best, tok)) best = sh[t][q].x, tok = o;
    }
#pragma unroll
    for (int q = 0; q < WR; q++) mass += sh[t][q].z;
    return make_float4(best, __int_as_float(tok), mass, 0.f);
  };
  if (lead) {
#pragma unroll
    for (int k = 0; k < KT; k++)
      if (on[k]) a.pb[(first + g + GR * k) * G + sl] = pick(first + g + GR * k);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&a.ctr[2], 1u) == S * P - 1;
  __syncthreads();
  if (!last) return;
  // ---- 4. the step's outcome
  __threadfence();
#pragma unroll
  for (int k = 0; k < KR; k++) {
    const int t = g + GR * k;
    if (t < a.N) {
      const int p = w * 32 + lane;
      const float4 v = p < S ? vload(a.pb + t * G + p) : make_float4(-INFINITY, __int_as_float(V), 0.f, 0.f);
      float best = v.x;
      int tok = __float_as_int(v.y);
      warp_best(best, tok);
      const float mass = warp_sum(v.z);
      if (lane == 0) sh[t][w] = make_float4(best, __int_as_float(tok), mass, 0.f);
      if (lead) st[t][2] = vload(a.pc + t).z;
      if (w == 1 && lane == 0) {
        const int r = req(t);
        st[t][0] = philox(a.seed[r] ^ ((long long)(t - a.start[r]) << 32), ps[t]);
      }
    }
  }
  __syncthreads();
  if (lead) {
#pragma unroll 1
    for (int k = 0; k < KR; k++) {
      const int t = g + GR * k;
      if (t >= a.N) continue;
      sh[t][0] = pick(t);
      if (HALF) ((float4 *)a.msg[1].slot)[t] = sh[t][0];
    }
  }
  __syncthreads();
  if (HALF) {
    if (tid == 0) {
      post(a, a.msg[1], rd[1], 16 * a.N);
      await_msg(a, a.msg[1], rd[1].seq, 16 * a.N);
    }
    __syncthreads();
  }
  if (lead) {
#pragma unroll 1
    for (int k = 0; k < KR; k++) {
      const int t = g + GR * k;
      if (t >= a.N) continue;
      float4 v = sh[t][0];
      if (HALF) {
        const float4 o = vload((const float4 *)a.msg[1].land + t);
        const bool theirs = better(o.x, __float_as_int(o.y), v.x, __float_as_int(v.y));
        v = make_float4(0.f, theirs ? o.y : v.y, a.me == 0 ? v.z + o.z : o.z + v.z, 0.f);
      }
      win[t] = __float_as_int(v.y);
      st[t][3] = v.z;
    }
  }
  __syncthreads();
  if (tid == 0) {
    for (int r = 0; r < a.R; r++) {
      const int s = a.start[r], nd = a.start[r + 1] - s - 1;
      int acc = 0;
      for (int i = 0; i < nd; i++) {
        const int d = dr[s + i];
        if (d < 0) break;
        if (a.greedy >> r & 1) {
          if (win[s + i] != d) break;
          acc = i + 1;
          continue;
        }
        const float ratio = expf(st[s + i][2]);
        float h = ratio;
        if (i + 1 < nd && dr[s + i + 1] >= 0) {
          const float rest = st[s + i + 1][3], den = rest + 1.f - ratio;
          h = den > 0.f ? rest / den : 1.f;
        }
        if (st[s + i][0] <= h) acc = i + 1;
      }
      for (int i = 0; i < a.cols; i++)
        a.out[r * a.cols + i] = i < acc ? dr[s + i] : i == acc ? win[s + acc] : 0;
      const bool prompt = a.seq[r] < a.prefill[r];
      a.num[r] = prompt ? 0 : acc + 1;
      a.rej[r] = prompt ? 0 : nd - acc;
    }
    a.ctr[0] = a.ctr[1] = a.ctr[2] = 0;                // (no block waits for them any more)
  }
}

}  // namespace verify1

using namespace verify1;

extern "C" {

int verify1_sizes(int which) {
  const int v[] = {(int)sizeof(Args), V, MAXR, MAXN, G};
  return which >= 0 && which < 5 ? v[which] : -1;
}

int verify1_launch(void *stream, const void *args) {
  const Args a = *(const Args *)args;
  const cudaStream_t st = (cudaStream_t)stream;
  if (a.R < 1 || a.R > MAXR || a.N < 1 || a.N > MAXN || a.cols < 1 || a.me > 1) return 1;
  if (a.me < 0) {                                      // (128 blocks; twice as many would not be on the GPU together)
    if (a.N > 4 * GR) return 1;
    if (a.N <= GR) k_verify<1, 1, false, 8><<<G, NT, 0, st>>>(a);
    else if (a.N <= 2 * GR) k_verify<2, 1, false, 8><<<G, NT, 0, st>>>(a);
    else k_verify<4, 1, false, 8><<<G, NT, 0, st>>>(a);
  } else {
    if (!a.msg[0].slot || !a.msg[1].slot || !a.seq_ctr || !a.status || a.trailer || a.ring_k < 1) return 1;
    if (a.N > 6 * GR) k_verify<4, 2, true, 8><<<G, NT, 0, st>>>(a);
    else if (a.N > 4 * GR) k_verify<3, 2, true, 8><<<G, NT, 0, st>>>(a);
    else if (!a.wide) k_verify<4, 1, true, 8><<<G / 2, NT, 0, st>>>(a);
    else if (a.N > 2 * GR) k_verify<4, 1, true, 4><<<G, NT, 0, st>>>(a);
    else if (a.N > GR) k_verify<2, 1, true, 4><<<G, NT, 0, st>>>(a);
    else k_verify<1, 1, true, 4><<<G, NT, 0, st>>>(a);
  }
  return (int)cudaGetLastError();
}

}  // extern "C"
