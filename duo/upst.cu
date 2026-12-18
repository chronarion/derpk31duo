// Round 6, stage 4a: the up-projection after X2 as one kernel whose weights are staged before the wait.
//
//   y[t][n] = bf16( Sh[t][n] + bf16(scale[n] * sum_k (q[n][k] - 128) * x[t][k]) )        (w8i.I8W.addto's rounding)
//   Sh = bf16(S_own + S_peer)                 the two stations' shared-expert halves (Xs rides behind X2)
//   x  = bf16( bf16(s * rinv) * g )           vLLM's rms_norm on s
//   s  = bf16(C_own + C_peer)  [T][K]         the routed latent partials (X2), rinv = rsqrt(sum(s^2) / K + eps)
//
// The weight is the int8 GEMV's packed codes (w8i.quantize: groups of 16 * SPW rows; per group K / 32 k-blocks of
// 32 * SPW uint4, the mma.sync m16n8k16 A fragments of dense_i8.cu). The flattened (group, k-block) units are split
// evenly over one block per SM; each block copies its units (~166 KB) into shared memory with one bulk copy, then one
// thread waits for the peer's markers (X2's slot, then Xs's), then the block reads both partials (the whole rows: the
// statistic needs all of K), writes x as f16 pairs into shared memory, and runs dense_i8's mma loop over its units.
// A group whose units span several blocks is reduced in a fixed order: each block writes its piece into
// part[group][piece] and the block that takes the group's counter to its piece count sums the pieces in piece order
// (bitwise the same every run: the lockstep runs this on both stations). The counters return to 0 (graph-safe).
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <dlfcn.h>
#include <map>
#include <stdint.h>
#include <tuple>

#define DEV __device__ __forceinline__

namespace {

constexpr int SPW = 4;                 // strips of 16 rows per group (w8i.quantize's spw for N % 64 == 0)
constexpr int NW = 8;                  // warps per block
constexpr int UNIT_U4 = 32 * SPW;      // uint4 per (group, k-block) unit: 2 KB
constexpr int MAXT = 8;                // rows (tokens) per call
constexpr int MAXP = 4;                // pieces (blocks) a group may span

// A receiver's input checksum mismatch (window LTF, 12-17): the count ([1]), the first one's sequence ([7], step x 256 +
// layer tag, as duok's receive records it) and, with duo_up_set_mm_ring's ring (mapped host memory: [0] the count, then
// up to 255 sequences), every one's sequence. Only the mismatch branch runs it.
__device__ unsigned *g_mm_ring = nullptr;
__device__ __noinline__ void mm_note(int *status, uint64_t seq) {
  atomicAdd(status + 1, 1);
  atomicCAS((unsigned *)status + 7, 0u, (unsigned)seq);
  unsigned *r = g_mm_ring;
  if (r != nullptr) {
    const unsigned i = atomicAdd(r, 1u);
    if (i < 255u) r[1 + i] = (unsigned)seq;
  }
}

DEV float bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
DEV uint16_t to_bf(float f) {
  __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *(uint16_t *)&h;
}

DEV void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 4 bytes -> (b0, b2) and (b1, b3) as f16x2, minus 128 (dense_i8.cu's dec_i8)
DEV void dec_i8(uint32_t w, uint32_t *a) {
  uint32_t h0, h1;
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h0) : "r"(w));
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h1) : "r"(w >> 8));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[0]) : "r"(h0), "r"(0x64806480u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[1]) : "r"(h1), "r"(0x64806480u));
}

DEV uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEV void mbar_init(uint64_t *bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
DEV void mbar_expect_tx(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes));
}
DEV void mbar_wait(uint64_t *bar, uint32_t phase) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(phase));
}
// one bulk copy global -> shared (bytes a multiple of 16), completing on the mbarrier
DEV void bulk_g2s(void *dst, const void *src, uint32_t bytes, uint64_t *bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}

DEV uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// a slot's marker: {seq u64, chunk u32, magic u32} after the payload (duok.cu's streamed slots, one chunk)
DEV bool marker_seen(const uint8_t *mk, uint64_t seq) {   // the NIC writes it: a system-scope acquire load
  uint64_t v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(mk) : "memory");
  return v == seq;
}

// A lockstep forward's wait, every 256 spins: 0 go on, 1 this wait's bound is over (the first of its forward: the one that
// counts it), 2 another wait of the forward gave up (status [9] = F: one bound per forward; duok.cu x_give_up, whose rule
// this is). F = 0: no forward counter (tests with a short status): the bound alone
DEV int up_give_up(uint64_t t0, long long timeout_ns, int *status, unsigned F) {
  if (F != 0u) {
    if ((unsigned)*(const volatile int *)(status + 9) == F) return 2;
    const long long g = (long long)*(const volatile unsigned *)(status + 10) * 1000000ll;
    if (g > timeout_ns) timeout_ns = g;
  }
  if ((long long)(gtime() - t0) <= timeout_ns) return 0;
  return F != 0u && atomicExch((unsigned *)status + 9, F) == F ? 2 : 1;
}

// this station's own word (device memory, another kernel writes it): a GPU-scope acquire load
DEV bool own_seen(const uint64_t *p, uint64_t seq) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v == seq;
}

struct UpArgs {
  const uint4 *w;          // packed codes [groups][K/32][32*SPW] uint4
  const float *scale;      // [N]
  const uint16_t *c_own;   // [T][K] bf16
  const uint8_t *c_peer;   // the X2 slot: [T][K] bf16, then the 16-byte marker
  const uint16_t *s_own;   // [T][N] bf16 (this station's shared half)
  const uint8_t *s_peer;   // the Xs slot: [T][N] bf16, then the marker (nullptr: no peer shared half)
  const uint16_t *g;       // [K] bf16, the latent norm's weight
  float eps;
  int T, N, K;
  uint64_t seq;
  uint16_t *y;             // [T][N] bf16 out
  float *part;             // [groups][MAXP][16*SPW*MAXT] float scratch
  int *cnt;                // [groups] counters (return to 0)
  uint64_t *stamps;        // [8]: launch seen, weights staged (max), X2 marker seen, Xs seen, done (max), mma
                           // loop done (max), Xs waited (max); or nullptr
  long long timeout_ns;
  int *status;             // [0] timeouts
  uint64_t *bstamps;       // v3, per block [4]: x and weights ready, mma done, Xs in, done (or nullptr)
  const uint64_t *seq_ctr; // v3: seq = *seq_ctr * 256 + seq when given (the lockstep's forward counter: graphs)
  const unsigned long long *my_cks;   // v3: this station's checksums of h, compared with X2's trailer (or nullptr)
  unsigned long long my_owner;        // v3: this station's owner-table checksum
  const unsigned long long *owner_p = nullptr;   // duo_up_staged2: the station's plan word, read at run time
  unsigned stamp_mask = 0;            // duo_up_staged3 (k_up_rows): stamps only on forwards with (step & mask) == 0
  int seq_col = -1;                   // ... and the forward's sequence into stamps[seq_col] (-1: not written)
  const uint64_t *own_done = nullptr; // duo_up_staged4 (K31_LS_UP_AHEAD): launched while this station's band finish
                                      // still works: c_own is complete once this word holds the call's sequence
  const uint64_t *s_own_done = nullptr;   // k_up_land: s_own is complete once this word holds it (null: it is already)
  int nofence = 0;                    // K31_LS_RECV_NOFENCE=1: no system fence behind the markers' acquire (recv_nofence)
  uint16_t *yr = nullptr;  // K31_LATE (docs/late-tier.md): [T][N] bf16, the routed up-projection's output before the
                           // shared rows are added (the bf16 o of y's formula); null: nothing stored
};

constexpr int UP_MAX_PEERS = 7;

// Multi-peer UpArgs (N = 2 .. 8; docs/nway-reduction.md): peers in canonical ascending global-rank order.
struct UpArgsN {
  const uint4 *w;
  const float *scale;
  const uint16_t *c_own;
  const uint8_t *c_peers[UP_MAX_PEERS];   // c_peers[0..n_ranks-2]: peer landing slots
  const uint16_t *s_own;
  const uint8_t *s_peers[UP_MAX_PEERS];   // s_peers[0..n_ranks-2]: peer shared-half slots (s_peers[0] == nullptr: none)
  const uint16_t *g;
  uint16_t *y;
  uint64_t *stamps;
  int *status;                            // [12 + 4 * P]
  const uint64_t *seq_ctr;
  const unsigned long long *my_cks;
  const unsigned long long *owner_p;
  const uint64_t *own_done;
  const uint64_t *s_own_done;
  uint64_t seq;
  unsigned long long my_owner;
  long long timeout_ns;
  float eps;
  int T, N, K;
  unsigned stamp_mask;
  int seq_col;
  int n_ranks;                            // 2 .. 8
  int me;                                 // 0 .. n_ranks - 1
};
static_assert(sizeof(UpArgsN) == 272, "UpArgsN: lockstep.py _UpArgsN has the same 272 bytes");

// Accumulate one uint4 (8 BF16 values) into acc_lo[4], acc_hi[4] in canonical global-rank order (r == 0 initializes;
// r > 0 adds with explicit __fadd_rn, no FMA contraction, no intermediate BF16 rounding).
DEV void up_accum_u4(int r, uint4 v, float acc_lo[4], float acc_hi[4]) {
  const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int h = 0; h < 4; h++) {
    const float lo = bf((uint16_t)(w4[h] & 0xffffu));
    const float hi = bf((uint16_t)(w4[h] >> 16));
    if (r == 0) {
      acc_lo[h] = lo;
      acc_hi[h] = hi;
    } else {
      acc_lo[h] = __fadd_rn(acc_lo[h], lo);
      acc_hi[h] = __fadd_rn(acc_hi[h], hi);
    }
  }
}

// the block whose unit range [total * b / G, total * (b + 1) / G) holds unit u
DEV int block_of(int u, int total, int G) {
  int b = (int)(((long long)u * G) / total);
  while (b > 0 && (int)((long long)total * b / G) > u) b--;
  while (b + 1 < G && (int)((long long)total * (b + 1) / G) <= u) b++;
  return b;
}

}  // namespace

constexpr int XPAD = 4;                 // words of padding per x row: the 8 rows of a B fragment load hit 8 bank groups
constexpr int FR = SPW * 4 * 32;         // accumulator values of one group per warp (64 rows x 8 columns)
constexpr int PERX = (MAXT * 3584 / 8 + NW * 32 - 1) / (NW * 32);   // uint4 of one [T][K] bf16 tensor per thread
constexpr int PERE = (3 * FR + NW * 32 - 1) / (NW * 32);            // epilogue values per thread (3 groups)

// grid: one block per SM; dynamic shared memory: units_max * 2 KB (weights) + MAXT rows of K / 2 + XPAD words (s, then
// x as f16 pairs, then the reduction buffers)
__global__ void __launch_bounds__(NW * 32, 1) k_up_staged(UpArgs a, int units_max) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t bar;
  __shared__ float s_rinv[MAXT];
  __shared__ float s_red[NW][MAXT];
  __shared__ int s_last[3];
  uint4 *ws = (uint4 *)sm;
  uint32_t *xs = (uint32_t *)(sm + (size_t)units_max * UNIT_U4 * 16);
  const int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
  const int K = a.K, N = a.N, T = a.T, kb_n = K / 32, groups = N / (16 * SPW);
  const int XS = K / 2 + XPAD;                        // x row stride in words
  const int total = groups * kb_n, G = gridDim.x;
  const int u0 = (int)((long long)total * blockIdx.x / G), u1 = (int)((long long)total * (blockIdx.x + 1) / G);
  const int nu = u1 - u0, g0 = u0 / kb_n, gl = (u1 - 1) / kb_n;
  const int nv = T * K / 8, rowv = K / 8;
  // 1. this block's weight units: warp 0's lanes each issue one bulk copy of a slice, all on one barrier
  if (threadIdx.x == 0) {
    if (a.stamps && blockIdx.x == 0) a.stamps[0] = gtime();
    mbar_init(&bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wid == 0) {
    const uint32_t bytes = (uint32_t)nu * UNIT_U4 * 16;
    if (lane == 0) mbar_expect_tx(&bar, bytes);
    __syncwarp();
    const uint32_t per = ((bytes + 31) / 32 + 15) / 16 * 16;
    const uint32_t b0 = lane * per, b1 = min(bytes, b0 + per);
    if (b0 < b1) bulk_g2s((uint8_t *)ws + b0, (const uint8_t *)(a.w + (size_t)u0 * UNIT_U4) + b0, b1 - b0, &bar);
  }
  // 2. everything that does not depend on the peer, before the wait: the own partial into shared memory (bf16, rows
  //    of XS words), the norm weight's words this thread will need, the epilogue's scales and own shared rows
  uint4 gr[PERX];
#pragma unroll
  for (int j = 0; j < PERX; j++) {
    const int i = threadIdx.x + j * NW * 32;
    if (i < nv) {
      const int t = i / rowv, k8 = i % rowv;
      *(uint4 *)&xs[t * XS + k8 * 4] = ((const uint4 *)a.c_own)[i];
      gr[j] = ((const uint4 *)a.g)[k8];
    }
  }
  float esc[PERE], esh[PERE];
  int erow[PERE], em[PERE];
#pragma unroll
  for (int u = 0; u < PERE; u++) {
    const int i = threadIdx.x + u * NW * 32, bj = i / FR, ii = i % FR;
    const int q = ii / 32, l = ii % 32, s_ = q / 4, e = q % 4;
    const int g = g0 + bj;
    erow[u] = g * SPW * 16 + s_ * 16 + l / 4 + (e >= 2 ? 8 : 0);
    em[u] = (l % 4) * 2 + (e & 1);
    esc[u] = 0.f;
    esh[u] = 0.f;
    if (bj < 3 && g <= gl && em[u] < T) {
      esc[u] = a.scale[erow[u]];
      esh[u] = bf(a.s_own[(size_t)em[u] * N + erow[u]]);
    }
  }
  // 3. the peer's partial: thread 0 waits for X2's marker
  if (threadIdx.x == 0) {
    const uint8_t *mk = a.c_peer + (size_t)T * K * 2;
    const uint64_t t0 = gtime();
    while (!marker_seen(mk, a.seq)) {
      if ((long long)(gtime() - t0) > a.timeout_ns) { atomicAdd(a.status, 1); break; }
    }
    if (!a.nofence) __threadfence_system();  // the peer's data after its marker (round 12: K31_LS_RECV_NOFENCE)
    if (a.stamps && blockIdx.x == 0) a.stamps[2] = gtime();
  }
  __syncthreads();
  // 4. s = bf16(C_own + C_peer) in place, the statistic, rinv; then x = bf16(s * rinv * g) as f16 pairs in place
  {
    uint4 rp[PERX];
#pragma unroll
    for (int j = 0; j < PERX; j++) {
      const int i = threadIdx.x + j * NW * 32;
      if (i < nv) rp[j] = __ldcg((const uint4 *)a.c_peer + i);
    }
    float ss[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; t++) ss[t] = 0.f;
#pragma unroll
    for (int j = 0; j < PERX; j++) {
      const int i = threadIdx.x + j * NW * 32;
      if (i < nv) {
        const int t = i / rowv, k8 = i % rowv;
        uint4 *px = (uint4 *)&xs[t * XS + k8 * 4];
        const uint4 ov = *px;
        const uint32_t o4[4] = {ov.x, ov.y, ov.z, ov.w}, p4[4] = {rp[j].x, rp[j].y, rp[j].z, rp[j].w};
        uint32_t r4[4];
        float acc = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const uint16_t lo = to_bf(bf(o4[h] & 0xffff) + bf(p4[h] & 0xffff));
          const uint16_t hi = to_bf(bf(o4[h] >> 16) + bf(p4[h] >> 16));
          const float l_ = bf(lo), u_ = bf(hi);
          acc += l_ * l_ + u_ * u_;
          r4[h] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        *px = make_uint4(r4[0], r4[1], r4[2], r4[3]);
#pragma unroll
        for (int u = 0; u < MAXT; u++)
          if (u == t) ss[u] += acc;
      }
    }
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
      float v = ss[t];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) s_red[wid][t] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x < MAXT) {
    float v = 0.f;
    for (int w = 0; w < NW; w++) v += s_red[w][threadIdx.x];     // fixed order
    s_rinv[threadIdx.x] = rsqrtf(v / (float)K + a.eps);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < PERX; j++) {
    const int i = threadIdx.x + j * NW * 32;
    if (i < nv) {
      const int t = i / rowv, k8 = i % rowv;
      uint4 *px = (uint4 *)&xs[t * XS + k8 * 4];
      const uint4 sv = *px;
      const uint32_t s4[4] = {sv.x, sv.y, sv.z, sv.w}, g4[4] = {gr[j].x, gr[j].y, gr[j].z, gr[j].w};
      const float r = s_rinv[t];
      uint32_t o4[4];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const float x0 = bf(to_bf(bf(s4[h] & 0xffff) * r * bf(g4[h] & 0xffff)));     // vLLM's rms_norm: one rounding
        const float x1 = bf(to_bf(bf(s4[h] >> 16) * r * bf(g4[h] >> 16)));
        const half2 hh = __floats2half2_rn(x0, x1);                                    // dense_i8.cu's bf2h2
        o4[h] = *(const uint32_t *)&hh;
      }
      *px = make_uint4(o4[0], o4[1], o4[2], o4[3]);
    }
  }
  // 5. the weights are in, x is written
  mbar_wait(&bar, 0);
  __syncthreads();
  if (a.stamps && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[1], (unsigned long long)gtime());
  // 6. dense_i8's mma loop over this warp's contiguous share of the block's units (two accumulators: a share crosses
  //    at most one group boundary)
  const int wa = u0 + nu * wid / NW, wb = u0 + nu * (wid + 1) / NW;
  float c[2][SPW][4];
#pragma unroll
  for (int j = 0; j < 2; j++)
#pragma unroll
    for (int s_ = 0; s_ < SPW; s_++) c[j][s_][0] = c[j][s_][1] = c[j][s_][2] = c[j][s_][3] = 0.f;
  const int xn = lane / 4, kq = (lane % 4) * 2;
  const bool live = xn < T;
  const int gw = wa < wb ? wa / kb_n : 0;
  const uint32_t *xrow = xs + xn * XS;
  for (int u = wa; u < wb; u++) {
    const int gu = u / kb_n, kb = u % kb_n;
    uint32_t bb[4];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int k0 = kb * 32 + t * 16;
      bb[2 * t] = live ? xrow[(k0 + kq) / 2] : 0u;
      bb[2 * t + 1] = live ? xrow[(k0 + kq) / 2 + 4] : 0u;
    }
    const uint4 *wu = ws + (size_t)(u - u0) * UNIT_U4 + lane;
    uint4 q4[SPW];
#pragma unroll
    for (int s_ = 0; s_ < SPW; s_++) q4[s_] = wu[s_ * 32];
    float(*cc)[4] = (gu == gw) ? c[0] : c[1];
#pragma unroll
    for (int s_ = 0; s_ < SPW; s_++) {
      const uint32_t ww[4] = {q4[s_].x, q4[s_].y, q4[s_].z, q4[s_].w};
#pragma unroll
      for (int t = 0; t < 2; t++) {
        uint32_t aa[4];
        dec_i8(ww[2 * t], aa);
        dec_i8(ww[2 * t + 1], aa + 2);
        mma16816(cc[s_], aa, bb[2 * t], bb[2 * t + 1]);
      }
    }
  }
  if (a.stamps && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[5], (unsigned long long)gtime());
  // 7. the peer's shared half (Xs): its marker; then each thread's epilogue rows of it
  if (a.s_peer && threadIdx.x == 0) {
    const uint8_t *mk = a.s_peer + (size_t)T * N * 2;
    const uint64_t t0 = gtime();
    while (!marker_seen(mk, a.seq)) {
      if ((long long)(gtime() - t0) > a.timeout_ns) { atomicAdd(a.status, 1); break; }
    }
    if (!a.nofence) __threadfence_system();  // the peer's data after its marker (round 12: K31_LS_RECV_NOFENCE)
    if (a.stamps && blockIdx.x == 0) a.stamps[3] = gtime();
  }
  __syncthreads();                                    // (x is dead from here: the reduction buffers overlay it)
  if (a.s_peer) {
#pragma unroll
    for (int u = 0; u < PERE; u++) {
      const int i = threadIdx.x + u * NW * 32, bj = i / FR;
      if (bj < 3 && g0 + bj <= gl && em[u] < T)
        esh[u] = bf(to_bf(esh[u] + bf(__ldcg((const unsigned short *)a.s_peer + (size_t)em[u] * N + erow[u]))));
    }
  }
  if (a.stamps && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[6], (unsigned long long)gtime());
  // 8. the block's groups at once: warps' accumulators summed in warp order; a group split over blocks goes through
  //    part[] and the block that completes its count sums the pieces in piece order (deterministic)
  float *red = (float *)xs;                           // [3][NW][FR]
  if (wa < wb) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int bj = gw + j - g0;
      if (bj < 0 || bj >= 3 || gw + j > gl) continue;
#pragma unroll
      for (int s_ = 0; s_ < SPW; s_++)
#pragma unroll
        for (int e = 0; e < 4; e++) red[(bj * NW + wid) * FR + (s_ * 4 + e) * 32 + lane] = c[j][s_][e];
    }
  }
  // a warp whose share did not reach a group wrote nothing there: count its slot as zero
  for (int bj = 0; bj < 3 && g0 + bj <= gl; bj++) {
    const int g = g0 + bj, ga = g * kb_n, gb = (g + 1) * kb_n;
    const bool mine = wa < wb && wa < gb && wb > ga && (gw == g || gw + 1 == g);
    if (!mine)
      for (int i = lane; i < FR; i += 32) red[(bj * NW + wid) * FR + i] = 0.f;
  }
  __syncthreads();
  int npc[3], pcs[3];
  for (int bj = 0; bj < 3; bj++) {
    npc[bj] = 0;
    pcs[bj] = 0;
    const int g = g0 + bj;
    if (g > gl) continue;
    const int bf_ = block_of(g * kb_n, total, G), bl_ = block_of((g + 1) * kb_n - 1, total, G);
    npc[bj] = bl_ - bf_ + 1;
    pcs[bj] = blockIdx.x - bf_;
  }
  for (int i = threadIdx.x; i < 3 * FR; i += NW * 32) {
    const int bj = i / FR, ii = i % FR;
    if (g0 + bj > gl) continue;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) v += red[(bj * NW + w) * FR + ii];
    if (npc[bj] == 1) red[bj * NW * FR + ii] = v;     // slot (bj, warp 0) keeps the block's sum
    else a.part[((size_t)(g0 + bj) * MAXP + pcs[bj]) * FR + ii] = v;
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x < 3) {
    const int bj = threadIdx.x;
    int last = 0;
    if (g0 + bj <= gl) {
      if (npc[bj] == 1) last = 1;
      else {
        const int n = atomicAdd(&a.cnt[g0 + bj], 1) + 1;
        last = n == npc[bj];
        if (last) a.cnt[g0 + bj] = 0;                 // back to 0 for the next call (every piece is in)
      }
    }
    s_last[bj] = last;
  }
  __syncthreads();
  __threadfence();
#pragma unroll
  for (int u = 0; u < PERE; u++) {
    const int i = threadIdx.x + u * NW * 32, bj = i / FR, ii = i % FR;
    if (bj >= 3 || g0 + bj > gl || !s_last[bj] || em[u] >= T) continue;
    float v = 0.f;
    if (npc[bj] == 1) v = red[bj * NW * FR + ii];
    else
      for (int p = 0; p < npc[bj]; p++) v += __ldcg(&a.part[((size_t)(g0 + bj) * MAXP + p) * FR + ii]);
    const uint16_t o = to_bf(v * esc[u]);
    a.y[(size_t)em[u] * N + erow[u]] = to_bf(esh[u] + bf(o));
    if (a.yr) a.yr[(size_t)em[u] * N + erow[u]] = o;
  }
  if (a.stamps && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[4], (unsigned long long)gtime());
}

// ---------------------------------------------------------------------------------------------------------- v3
// Rows instead of units: block b owns NS3 strips of 16 output rows (48 rows) over all of K, so nothing is reduced
// across blocks: the weights of its strips (NS3 x K / 32 pieces of 512 bytes, strided in the packed layout) come in
// by bulk copies before the wait, x is built as in v2, the warps split K and sum their strips' accumulators in shared
// memory in warp order, and the block writes its rows. 150 blocks for N = 7168; T <= MAXR3 rows (k_up_ahead holds the
// norm's weight in shared memory as well, which leaves room for MAXT3).
constexpr int NS3 = 3;
constexpr int NW3 = 16;                 // warps per block (v4: 16; the k-blocks per warp halve)
constexpr int MAXT3 = 6, MAXR3 = 8;
constexpr int PERX3 = (MAXT3 * 3584 / 8 + NW3 * 32 - 1) / (NW3 * 32);
constexpr int PERXR = (MAXR3 * 3584 / 8 + NW3 * 32 - 1) / (NW3 * 32);
constexpr int FR3 = 4 * 32;                                          // one strip's accumulators per warp
constexpr int PERE3 = (NS3 * FR3 + NW3 * 32 - 1) / (NW3 * 32);

// ID (the identity form): x' = f16(s * g) without the norm's scale, rinv applied in the epilogue (the GEMV need not
// wait for the statistic; the served chain's rounding of x is not kept: equal up to rounding, equal across stations)
template <bool ID>
__global__ void __launch_bounds__(NW3 * 32, 1) k_up_rows(UpArgs a) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ float s_rinv[MAXR3];
  __shared__ float s_red[NW3][MAXR3];
  __shared__ int s_got;                    // the peer's partial (then its Xs rows) came; else they count as zero
  const int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
  const int K = a.K, N = a.N, T = a.T, kb_n = K / 32, strips = N / 16;
  const int XS = K / 2 + XPAD;
  const int sg0 = blockIdx.x * NS3, ns = min(NS3, strips - sg0);
  uint4 *ws = (uint4 *)sm;                                           // [NS3][kb_n][32] uint4
  uint32_t *xs = (uint32_t *)(sm + (size_t)NS3 * kb_n * 32 * 16);
  const int nv = T * K / 8, rowv = K / 8;
  // 1. the weights of this block's strips: every thread issues 16-byte asynchronous copies (cp.async, ~42 each: many
  //    in flight per SM; 512-byte bulk copies from one warp took ~16 us), waited for before the mma loop
  // the stamps (when given) on the latched forwards only: [0] launch, [1] x and weights ready (max over blocks),
  // [2] the peer's X2 seen, [3] Xs seen, [4] done (max), [5] the mma loop done (max), [6] the epilogue's start (max)
  const uint64_t sq0 = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
  const bool stp = a.stamps != nullptr && (a.stamp_mask == 0u || ((sq0 >> 8) & a.stamp_mask) == 0ull);
  if (threadIdx.x == 0 && stp && blockIdx.x == 0) {
    a.stamps[0] = gtime();
    if (a.seq_col >= 0) a.stamps[a.seq_col] = sq0;
  }
  for (int i = threadIdx.x; i < ns * kb_n * 32; i += blockDim.x) {
    const int piece = i / 32, l16 = i % 32, ls = piece / kb_n, kb = piece % kb_n, sg = sg0 + ls;
    const uint4 *src = a.w + ((size_t)(sg / SPW) * kb_n + kb) * UNIT_U4 + (sg % SPW) * 32 + l16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(ws + (size_t)piece * 32 + l16)), "l"(src)
                 : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  // 2. before the wait: the own partial into shared memory (launched ahead: after the wait, it is not complete yet), the
  //    norm weight's words, the epilogue's scales and rows
  const bool ahead = a.own_done != nullptr;
  uint4 gr[PERXR];
#pragma unroll
  for (int j = 0; j < PERXR; j++) {
    const int i = threadIdx.x + j * NW3 * 32;
    if (i < nv) {
      const int t = i / rowv, k8 = i % rowv;
      if (!ahead) *(uint4 *)&xs[t * XS + k8 * 4] = ((const uint4 *)a.c_own)[i];
      gr[j] = ((const uint4 *)a.g)[k8];
    }
  }
  float esc[PERE3], esh[PERE3];
  int erow[PERE3], em[PERE3];
#pragma unroll
  for (int u = 0; u < PERE3; u++) {
    const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3, ii = i % FR3, e = ii / 32, l = ii % 32;
    erow[u] = (sg0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    em[u] = (l % 4) * 2 + (e & 1);
    esc[u] = 0.f;
    esh[u] = 0.f;
    if (ls < ns && em[u] < T) {
      esc[u] = a.scale[erow[u]];
      esh[u] = bf(a.s_own[(size_t)em[u] * N + erow[u]]);
    }
  }
  if (ahead) {                            // (the stamps: [9] the weights are in; the wait costs nothing here)
    asm volatile("cp.async.wait_all;" ::: "memory");
    if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[9], (unsigned long long)gtime());
  }
  // 3. the peer's partial: X2's slot is duok's exchange slot ([T, K] BF16, then the trailer {cks0, cks1, owner, seq});
  //    launched ahead, this station's own first (its band finish writes the sequence after its rows; [7] seen)
  if (threadIdx.x == 0) {
    const uint64_t seq = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
    const unsigned F = a.seq_ctr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    const uint8_t *tr = a.c_peer + (size_t)T * K * 2;
    const uint64_t t0 = gtime();
    bool ok = true;
    unsigned sp = 0u;
    int g = 0;
    if (ahead) {                             // (its own finish late or gone: the peer's rows as zero, its own as they are)
      while (!own_seen(a.own_done, seq))
        if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) { ok = false; break; }
      if (stp && blockIdx.x == 0) a.stamps[7] = gtime();
    }
    while (ok && !marker_seen(tr + 24, seq))
      if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) ok = false;
    if (g == 1) atomicAdd(a.status, 1);      // (this wait's own bound: [0] counts it)
    if (!a.nofence) __threadfence_system();  // the peer's data after its marker (round 12: K31_LS_RECV_NOFENCE)
    if (ok && blockIdx.x == 0) {
      const volatile uint64_t *pt = (const volatile uint64_t *)tr;
      const unsigned long long own = a.owner_p != nullptr ? *(const volatile unsigned long long *)a.owner_p : a.my_owner;
      if (a.my_cks != nullptr && (pt[0] != a.my_cks[0] || pt[1] != a.my_cks[1])) mm_note(a.status, seq);
      if (a.my_cks != nullptr && ((pt[2] ^ own) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1);
      // the peer's control byte (lockstep.py peer_byte), in the first MoE layer only (tag 1): every message of a forward
      // carries it, and this kernel's end waits for a store to host memory (0.9 us)
      if (F != 0u && (seq & 127ull) == 1ull)
        *(volatile int *)(a.status + 12 + (F & 3u)) = (int)(((F & 0xffffffu) << 8) | (unsigned)(pt[2] >> 56));
    }
    if (stp && blockIdx.x == 0) a.stamps[2] = gtime();
    s_got = ok ? 1 : 0;
  }
  __syncthreads();
  // 4. s = bf16(C_own + C_peer) in place with the statistic; rinv; x = bf16(s * rinv * g) as f16 pairs in place
  {
    uint4 rp[PERXR];
    const bool got = s_got != 0;
#pragma unroll
    for (int j = 0; j < PERXR; j++) {
      const int i = threadIdx.x + j * NW3 * 32;
      if (i < nv) rp[j] = got ? __ldcg((const uint4 *)a.c_peer + i) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (ahead) {
      uint4 op[PERXR];
#pragma unroll
      for (int j = 0; j < PERXR; j++) {
        const int i = threadIdx.x + j * NW3 * 32;
        if (i < nv) op[j] = __ldcg((const uint4 *)a.c_own + i);
      }
#pragma unroll
      for (int j = 0; j < PERXR; j++) {
        const int i = threadIdx.x + j * NW3 * 32;
        if (i < nv) *(uint4 *)&xs[(i / rowv) * XS + (i % rowv) * 4] = op[j];
      }
    }
    float ss[MAXR3];
#pragma unroll
    for (int t = 0; t < MAXR3; t++) ss[t] = 0.f;
#pragma unroll
    for (int j = 0; j < PERXR; j++) {
      const int i = threadIdx.x + j * NW3 * 32;
      if (i < nv) {
        const int t = i / rowv, k8 = i % rowv;
        uint4 *px = (uint4 *)&xs[t * XS + k8 * 4];
        const uint4 ov = *px;
        const uint32_t o4[4] = {ov.x, ov.y, ov.z, ov.w}, p4[4] = {rp[j].x, rp[j].y, rp[j].z, rp[j].w};
        uint32_t r4[4];
        float acc = 0.f;
        const uint32_t g4[4] = {gr[j].x, gr[j].y, gr[j].z, gr[j].w};
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const uint16_t lo = to_bf(__fadd_rn(bf(o4[h] & 0xffff), bf(p4[h] & 0xffff)));
          const uint16_t hi = to_bf(__fadd_rn(bf(o4[h] >> 16), bf(p4[h] >> 16)));
          const float l_ = bf(lo), u_ = bf(hi);
          acc += l_ * l_ + u_ * u_;
          if constexpr (ID) {                                    // x' = f16(s * g) now
            const half2 hh = __floats2half2_rn(__fmul_rn(l_, bf(g4[h] & 0xffff)), __fmul_rn(u_, bf(g4[h] >> 16)));
            r4[h] = *(const uint32_t *)&hh;
          } else {
            r4[h] = (uint32_t)lo | ((uint32_t)hi << 16);
          }
        }
        *px = make_uint4(r4[0], r4[1], r4[2], r4[3]);
#pragma unroll
        for (int u = 0; u < MAXR3; u++)
          if (u == t) ss[u] += acc;
      }
    }
#pragma unroll
    for (int t = 0; t < MAXR3; t++) {
      float v = ss[t];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) s_red[wid][t] = v;
    }
  }
  if constexpr (!ID) {
  __syncthreads();
  if (threadIdx.x < MAXR3) {
    float v = 0.f;
    for (int w = 0; w < NW3; w++) v += s_red[w][threadIdx.x];
    s_rinv[threadIdx.x] = rsqrtf(v / (float)K + a.eps);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < PERXR; j++) {
    const int i = threadIdx.x + j * NW3 * 32;
    if (i < nv) {
      const int t = i / rowv;
      uint4 *px = (uint4 *)&xs[t * XS + (i % rowv) * 4];
      const uint4 sv = *px;
      const uint32_t s4[4] = {sv.x, sv.y, sv.z, sv.w}, g4[4] = {gr[j].x, gr[j].y, gr[j].z, gr[j].w};
      const float r = s_rinv[t];
      uint32_t o4[4];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const float x0 = bf(to_bf(bf(s4[h] & 0xffff) * r * bf(g4[h] & 0xffff)));
        const float x1 = bf(to_bf(bf(s4[h] >> 16) * r * bf(g4[h] >> 16)));
        const half2 hh = __floats2half2_rn(x0, x1);
        o4[h] = *(const uint32_t *)&hh;
      }
      *px = make_uint4(o4[0], o4[1], o4[2], o4[3]);
    }
  }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");       // this thread's copies; the barrier makes them all
  __syncthreads();
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[1], (unsigned long long)gtime());
  if (a.bstamps && threadIdx.x == 0) a.bstamps[blockIdx.x * 4 + 0] = gtime();
  // 5. the warps split K; each runs its k-blocks for all of the block's strips
  float c[NS3][4];
#pragma unroll
  for (int ls = 0; ls < NS3; ls++) c[ls][0] = c[ls][1] = c[ls][2] = c[ls][3] = 0.f;
  const int xn = lane / 4, kq = (lane % 4) * 2;
  const bool live = xn < T;
  const uint32_t *xrow = xs + xn * XS;
  const int kb0 = kb_n * wid / NW3, kb1 = kb_n * (wid + 1) / NW3;
  for (int kb = kb0; kb < kb1; kb++) {
    uint32_t bb[4];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int k0 = kb * 32 + t * 16;
      bb[2 * t] = live ? xrow[(k0 + kq) / 2] : 0u;
      bb[2 * t + 1] = live ? xrow[(k0 + kq) / 2 + 4] : 0u;
    }
    uint4 q4[NS3];
#pragma unroll
    for (int ls = 0; ls < NS3; ls++) q4[ls] = ls < ns ? ws[(size_t)(ls * kb_n + kb) * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int ls = 0; ls < NS3; ls++) {
      const uint32_t ww[4] = {q4[ls].x, q4[ls].y, q4[ls].z, q4[ls].w};
#pragma unroll
      for (int t = 0; t < 2; t++) {
        uint32_t aa[4];
        dec_i8(ww[2 * t], aa);
        dec_i8(ww[2 * t + 1], aa + 2);
        mma16816(c[ls], aa, bb[2 * t], bb[2 * t + 1]);
      }
    }
  }
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[5], (unsigned long long)gtime());
  if (a.bstamps) {                                                   // (the block's last warp to finish its k-blocks)
    __syncthreads();
    if (threadIdx.x == 0) a.bstamps[blockIdx.x * 4 + 1] = gtime();
  }
  // PDL: the next kernel on this stream (the next attention's AttnRes, launched as a programmatic dependent) may launch
  // now and run its prologue beside this epilogue; it reads y only after its griddepcontrol.wait (this grid done, its
  // writes visible), as it did behind the int8 up-projection this kernel replaced, which triggers at the same point
  // (L9a: the AttnRes started before the GEMV's end; L10 without a trigger: every kernel of the attention window
  // +1.2-2.1 us later, measured from this kernel's end). A no-op for a successor launched without the attribute
  asm volatile("griddepcontrol.launch_dependents;");
  // 6. Xs, then the warps' sums in warp order and the rows' epilogue
  if (a.s_peer && threadIdx.x == 0) {
    const uint64_t seq = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
    const unsigned F = a.seq_ctr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    const uint8_t *mk = a.s_peer + (size_t)T * N * 2 + 24;
    const uint64_t t0 = gtime();
    unsigned sp = 0u;
    int g = 0;
    s_got = 1;
    while (!marker_seen(mk, seq))
      if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) { s_got = 0; break; }
    if (g == 1) atomicAdd(a.status, 1);
    if (!a.nofence) __threadfence_system();  // the peer's data after its marker (round 12: K31_LS_RECV_NOFENCE)
    if (stp && blockIdx.x == 0) a.stamps[3] = gtime();
  }
  __syncthreads();                                                   // x is dead: the warps' sums overlay it
  float *red = (float *)xs;                                          // [NW3][NS3][FR3]
#pragma unroll
  for (int ls = 0; ls < NS3; ls++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[(wid * NS3 + ls) * FR3 + e * 32 + lane] = c[ls][e];
  if (a.s_peer && s_got) {                                           // (else this station's half alone)
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3;
      if (ls < ns && em[u] < T)
        esh[u] = bf(to_bf(__fadd_rn(esh[u], bf(__ldcg((const unsigned short *)a.s_peer + (size_t)em[u] * N + erow[u])))));
    }
  }
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[6], (unsigned long long)gtime());
  __syncthreads();
  if (a.bstamps && threadIdx.x == 0) a.bstamps[blockIdx.x * 4 + 2] = gtime();
#pragma unroll
  for (int u = 0; u < PERE3; u++) {
    const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3, ii = i % FR3;
    if (ls >= ns || em[u] >= T) continue;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW3; w++) v += red[(w * NS3 + ls) * FR3 + ii];
    if constexpr (ID) {                                              // the norm's scale, now
      float q = 0.f;
      for (int w = 0; w < NW3; w++) q += s_red[w][em[u]];
      v = __fmul_rn(v, rsqrtf(q / (float)K + a.eps));
    }
    const uint16_t o = to_bf(__fmul_rn(v, esc[u]));
    a.y[(size_t)em[u] * N + erow[u]] = to_bf(__fadd_rn(esh[u], bf(o)));
    if (a.yr) a.yr[(size_t)em[u] * N + erow[u]] = o;
  }
  if (a.bstamps) {
    __syncthreads();
    if (threadIdx.x == 0) a.bstamps[blockIdx.x * 4 + 3] = gtime();
  }
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[4], (unsigned long long)gtime());
}

__host__ __device__ inline size_t duo_up_rows_smem_(int K) { return (size_t)NS3 * (K / 32) * 512 + (size_t)MAXT3 * (K / 2 + XPAD) * 4; }

// k_up_rows<false> launched ahead of this station's band finish (duo_up_staged4 after duo_up_warm(1): K31_LS_UP_WARM=1):
// the same work, and the time it waits is used:
//   - everything after the wait runs once before it (a dry pass over whatever the buffers hold, one k-block per warp,
//     nothing stored), so its instructions are in this SM's caches when the peer's rows land;
//   - the peer's shared rows are looked for beside X2's marker and, when they are there (the usual case), loaded with the
//     partials instead of after the mma loop.
// ID (K31_LS_UP_WARM=2): x' = f16(s * g) as the rows come in, the norm's scale in the epilogue (k_up_rows<true>'s form: other
// bits in the last place, the same on both stations): no second pass over x between the partials and the mma loop.
template <bool ID>
__global__ void __maxnreg__(88) k_up_ahead(UpArgs a) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ float s_rinv[MAXT3];
  __shared__ float s_red[NW3][MAXT3];
  __shared__ volatile int s_x2, s_xs;        // thread 0 has X2 (2: gave up); the peer's shared rows were there by then
  const int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
  const int K = a.K, N = a.N, T = a.T, kb_n = K / 32, strips = N / 16;
  const int XS = K / 2 + XPAD;
  const int sg0 = blockIdx.x * NS3, ns = min(NS3, strips - sg0);
  uint4 *ws = (uint4 *)sm;                                           // [NS3][kb_n][32] uint4
  uint32_t *xs = (uint32_t *)(sm + (size_t)NS3 * kb_n * 32 * 16);
  uint4 *gs = (uint4 *)(sm + duo_up_rows_smem_(K));                  // the norm weight's [K] bf16
  const int nv = T * K / 8, rowv = K / 8;
  const uint64_t seq = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
  const bool stp = a.stamps != nullptr && (a.stamp_mask == 0u || ((seq >> 8) & a.stamp_mask) == 0ull);
  if (threadIdx.x == 0) {
    s_x2 = 0;
    s_xs = 0;
    if (stp && blockIdx.x == 0) {
      a.stamps[0] = gtime();
      if (a.seq_col >= 0) a.stamps[a.seq_col] = seq;
    }
  }
  // 1. the weights of this block's strips (k_up_rows' copies)
  for (int i = threadIdx.x; i < ns * kb_n * 32; i += blockDim.x) {
    const int piece = i / 32, l16 = i % 32, ls = piece / kb_n, kb = piece % kb_n, sg = sg0 + ls;
    const uint4 *src = a.w + ((size_t)(sg / SPW) * kb_n + kb) * UNIT_U4 + (sg % SPW) * 32 + l16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(ws + (size_t)piece * 32 + l16)), "l"(src)
                 : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  // 2. the norm weight's words, the epilogue's scales, this station's shared rows
  if (threadIdx.x < rowv) gs[threadIdx.x] = ((const uint4 *)a.g)[threadIdx.x];
  float esc[PERE3], esh[PERE3];
  int erow[PERE3], em[PERE3];
#pragma unroll
  for (int u = 0; u < PERE3; u++) {
    const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3, ii = i % FR3, e = ii / 32, l = ii % 32;
    erow[u] = (sg0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    em[u] = (l % 4) * 2 + (e & 1);
    esc[u] = 0.f;
    esh[u] = 0.f;
    if (ls < ns && em[u] < T) {
      esc[u] = a.scale[erow[u]];
      esh[u] = bf(a.s_own[(size_t)em[u] * N + erow[u]]);
    }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[9], (unsigned long long)gtime());
  const uint8_t *xmk = a.s_peer + (size_t)T * N * 2 + 24;            // (only read when there is an Xs slot)
#pragma unroll 1
  for (int pass = 0; pass < 2; pass++) {
    const bool real = pass != 0;
    // 3. the wait: this station's own partial (its band finish writes the sequence after its rows) into shared memory,
    //    then the peer's
    uint64_t t0 = 0;
    bool ok = true;
    unsigned sp = 0u;
    int g = 0;                               // (one bound per forward: up_give_up)
    const unsigned F = a.seq_ctr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    if (real && threadIdx.x == 0) {
      t0 = gtime();
      while (!own_seen(a.own_done, seq))
        if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) { ok = false; break; }
      if (stp && blockIdx.x == 0) a.stamps[7] = gtime();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nv; i += blockDim.x)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(&xs[(i / rowv) * XS + (i % rowv) * 4])),
                   "l"((const uint4 *)a.c_own + i)
                   : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (real && threadIdx.x == 0) {
      const uint8_t *tr = a.c_peer + (size_t)T * K * 2;
      while (ok && !marker_seen(tr + 24, seq))
        if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) ok = false;
      if (g == 1) atomicAdd(a.status, 1);
      s_x2 = ok ? 1 : 2;                     // (gave up: the peer's rows count as zero)
      if constexpr (!ID) __threadfence_system();   // the peer's data after its marker, at system scope (ID: the marker's
                                                   // acquire load, the barrier below and loads that skip the L1 do)
      if (ok && blockIdx.x == 0) {           // (k_up_rows': the checksums, the plan word's low 56 bits, the control byte)
        const volatile uint64_t *pt = (const volatile uint64_t *)tr;
        const unsigned long long own = a.owner_p != nullptr ? *(const volatile unsigned long long *)a.owner_p : a.my_owner;
        if (a.my_cks != nullptr && (pt[0] != a.my_cks[0] || pt[1] != a.my_cks[1])) mm_note(a.status, seq);
        if (a.my_cks != nullptr && ((pt[2] ^ own) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1);
        if (F != 0u && (seq & 127ull) == 1ull)
          *(volatile int *)(a.status + 12 + (F & 3u)) = (int)(((F & 0xffffffu) << 8) | (unsigned)(pt[2] >> 56));
      }
      if (stp && blockIdx.x == 0) a.stamps[2] = gtime();
    }
    if (real && threadIdx.x == 32 && a.s_peer) {                     // (another warp: X2's poll is never behind it)
      bool seen = false;
      do seen = marker_seen(xmk, seq); while (!seen && !s_x2);
      if (seen) {
        if constexpr (!ID) __threadfence_system();
        s_xs = 1;
        if (stp && blockIdx.x == 0) a.stamps[3] = gtime();
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    const bool xs_in = real && s_xs;
    // 4. s = bf16(C_own + C_peer) with the statistic; rinv; x = bf16(s * rinv * g) as f16 pairs
    {
      uint4 rp[PERX3];
      const bool got = s_x2 != 2;
#pragma unroll
      for (int j = 0; j < PERX3; j++) {
        const int i = threadIdx.x + j * NW3 * 32;
        if (i < nv) rp[j] = got ? __ldcg((const uint4 *)a.c_peer + i) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (xs_in) {
#pragma unroll
        for (int u = 0; u < PERE3; u++) {
          const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3;
          if (ls < ns && em[u] < T)
            esh[u] = bf(to_bf(__fadd_rn(esh[u], bf(__ldcg((const unsigned short *)a.s_peer + (size_t)em[u] * N + erow[u])))));
        }
      }
      float ss[MAXT3];
#pragma unroll
      for (int t = 0; t < MAXT3; t++) ss[t] = 0.f;
#pragma unroll
      for (int j = 0; j < PERX3; j++) {
        const int i = threadIdx.x + j * NW3 * 32;
        if (i < nv) {
          const int t = i / rowv, k8 = i % rowv;
          uint4 *px = (uint4 *)&xs[t * XS + k8 * 4];
          const uint4 ov = *px;
          const uint32_t o4[4] = {ov.x, ov.y, ov.z, ov.w}, p4[4] = {rp[j].x, rp[j].y, rp[j].z, rp[j].w};
          uint32_t g4[4] = {0u, 0u, 0u, 0u};
          if constexpr (ID) {
            const uint4 gv = gs[k8];
            g4[0] = gv.x; g4[1] = gv.y; g4[2] = gv.z; g4[3] = gv.w;
          }
          uint32_t r4[4];
          float acc = 0.f;
#pragma unroll
          for (int h = 0; h < 4; h++) {
            const uint16_t lo = to_bf(__fadd_rn(bf(o4[h] & 0xffff), bf(p4[h] & 0xffff)));
            const uint16_t hi = to_bf(__fadd_rn(bf(o4[h] >> 16), bf(p4[h] >> 16)));
            const float l_ = bf(lo), u_ = bf(hi);
            acc += l_ * l_ + u_ * u_;
            if constexpr (ID) {                                      // x' = f16(s * g) now
              const half2 hh = __floats2half2_rn(__fmul_rn(l_, bf(g4[h] & 0xffff)), __fmul_rn(u_, bf(g4[h] >> 16)));
              r4[h] = *(const uint32_t *)&hh;
            } else {
              r4[h] = (uint32_t)lo | ((uint32_t)hi << 16);
            }
          }
          *px = make_uint4(r4[0], r4[1], r4[2], r4[3]);
#pragma unroll
          for (int u = 0; u < MAXT3; u++)
            if (u == t) ss[u] += acc;
        }
      }
#pragma unroll
      for (int t = 0; t < MAXT3; t++) {
        float v = ss[t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_red[wid][t] = v;
      }
    }
    if constexpr (!ID) {
    __syncthreads();
    if (threadIdx.x < MAXT3) {
      float v = 0.f;
      for (int w = 0; w < NW3; w++) v += s_red[w][threadIdx.x];
      s_rinv[threadIdx.x] = rsqrtf(v / (float)K + a.eps);
    }
    __syncthreads();
#pragma unroll 1
    for (int i = threadIdx.x; i < nv; i += NW3 * 32) {               // (a loop: less code to fetch after the wait)
      {
        const int t = i / rowv;
        uint4 *px = (uint4 *)&xs[t * XS + (i % rowv) * 4];
        const uint4 sv = *px, gv = gs[i % rowv];
        const uint32_t s4[4] = {sv.x, sv.y, sv.z, sv.w}, g4[4] = {gv.x, gv.y, gv.z, gv.w};
        const float r = s_rinv[t];
        uint32_t o4[4];
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const float x0 = bf(to_bf(bf(s4[h] & 0xffff) * r * bf(g4[h] & 0xffff)));
          const float x1 = bf(to_bf(bf(s4[h] >> 16) * r * bf(g4[h] >> 16)));
          const half2 hh = __floats2half2_rn(x0, x1);
          o4[h] = *(const uint32_t *)&hh;
        }
        *px = make_uint4(o4[0], o4[1], o4[2], o4[3]);
      }
    }
    }
    __syncthreads();
    if (real && stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[1], (unsigned long long)gtime());
    // 5. the warps split K (the dry pass: one k-block each)
    float c[NS3][4];
#pragma unroll
    for (int ls = 0; ls < NS3; ls++) c[ls][0] = c[ls][1] = c[ls][2] = c[ls][3] = 0.f;
    const int xn = lane / 4, kq = (lane % 4) * 2;
    const bool live = xn < T;
    const uint32_t *xrow = xs + xn * XS;
    const int kb0 = kb_n * wid / NW3, kb1 = real ? kb_n * (wid + 1) / NW3 : kb0 + 1;
#pragma unroll 1
    for (int kb = kb0; kb < kb1; kb++) {
      uint32_t bb[4];
#pragma unroll
      for (int t = 0; t < 2; t++) {
        const int k0 = kb * 32 + t * 16;
        bb[2 * t] = live ? xrow[(k0 + kq) / 2] : 0u;
        bb[2 * t + 1] = live ? xrow[(k0 + kq) / 2 + 4] : 0u;
      }
      uint4 q4[NS3];
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) q4[ls] = ls < ns ? ws[(size_t)(ls * kb_n + kb) * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) {
        const uint32_t ww[4] = {q4[ls].x, q4[ls].y, q4[ls].z, q4[ls].w};
#pragma unroll
        for (int t = 0; t < 2; t++) {
          uint32_t aa[4];
          dec_i8(ww[2 * t], aa);
          dec_i8(ww[2 * t + 1], aa + 2);
          mma16816(c[ls], aa, bb[2 * t], bb[2 * t + 1]);
        }
      }
    }
    if (real) {
      if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[5], (unsigned long long)gtime());
      asm volatile("griddepcontrol.launch_dependents;");             // (the next attention's AttnRes: k_up_rows)
      if (a.s_peer && !xs_in && threadIdx.x == 0) {                  // Xs came after X2: waited for here
        const uint64_t t1 = gtime();
        while (!marker_seen(xmk, seq))
          if ((++sp & 255u) == 0u && (g = up_give_up(t1, a.timeout_ns, a.status, F)) != 0) {
            if (g == 1) atomicAdd(a.status, 1);
            s_x2 = 2;                                                // (this station's half alone)
            break;
          }
        __threadfence_system();
        if (stp && blockIdx.x == 0) a.stamps[3] = gtime();
      }
    }
    __syncthreads();                                                 // x is dead: the warps' sums overlay it
    float *red = (float *)xs;                                        // [NW3][NS3][FR3]
#pragma unroll
    for (int ls = 0; ls < NS3; ls++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[(wid * NS3 + ls) * FR3 + e * 32 + lane] = c[ls][e];
    if (real && a.s_peer && !xs_in && s_x2 != 2) {
#pragma unroll
      for (int u = 0; u < PERE3; u++) {
        const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3;
        if (ls < ns && em[u] < T)
          esh[u] = bf(to_bf(__fadd_rn(esh[u], bf(__ldcg((const unsigned short *)a.s_peer + (size_t)em[u] * N + erow[u])))));
      }
    }
    if (real && stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[6], (unsigned long long)gtime());
    __syncthreads();
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3, ii = i % FR3;
      if (ls >= ns || em[u] >= T) continue;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW3; w++) v += red[(w * NS3 + ls) * FR3 + ii];
      if constexpr (ID) {                                            // the norm's scale, now
        float q = 0.f;
        for (int w = 0; w < NW3; w++) q += s_red[w][em[u]];
        v = __fmul_rn(v, rsqrtf(q / (float)K + a.eps));
      }
      const uint16_t o = to_bf(__fmul_rn(v, esc[u]));
      const uint16_t yv = to_bf(__fadd_rn(esh[u], bf(o)));
      if (real) a.y[(size_t)em[u] * N + erow[u]] = yv;
      if (real && a.yr) a.yr[(size_t)em[u] * N + erow[u]] = o;
    }
  }
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[4], (unsigned long long)gtime());
}

// K31_LS_UP_WARM=3: k_up_ahead<true>'s output, bit for bit, with less in the way of the peer's rows (docs/tail.md):
//   - the weights come in by tensor copies from one thread (8 KB each) instead of 16-byte copies from all of them;
//   - this station's partial waits in registers, and the peer's rows land in x's place by one bulk copy a row;
//   - what block 0 compares (the trailer's checksums and plan word) is loaded beside the copies and compared at the end.
constexpr int BKL = 16;                                              // k-blocks per tensor copy (K / 32 a multiple)
DEV void tma2d(const CUtensorMap *tm, void *dst, uint32_t c0, uint32_t c1, uint64_t *bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
               "[%4];" ::"r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}

DEV void tma2d_first(const CUtensorMap *tm, void *dst, uint32_t c0, uint32_t c1, uint64_t *bar) {   // ... whose lines leave
  uint64_t pol;                                                                                      // the L2 first
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], "
               "[%1, {%2, %3}], [%4], %5;" ::"r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(smem_u32(bar)), "l"(pol)
               : "memory");
}

// EV: K31_LS_UP_EVICT=1; TR: K31_LS_UP_TRIG=1; MT: the most rows, MAXT3, or MAXR3: then the norm's weight has no room in
// shared memory, and a thread takes 8 columns of every row, with their weights in registers
template <bool EV, bool TR, int MT>
__global__ void __maxnreg__((MT > MAXT3 ? 112 : 96)) k_up_land(UpArgs a, const __grid_constant__ CUtensorMap tm) {
  constexpr bool COLS = MT > MAXT3;
  constexpr int PX = COLS ? MT : PERX3;      // a thread's 16-byte pieces of the rows
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t s_full, s_rows;        // the weights; the peer's rows (a phase per pass)
  __shared__ float s_red[NW3][MT], s_rinv[MT];
  __shared__ volatile int s_x2, s_xs, s_so;  // thread 0 has X2; the peer's, this station's shared rows were there by then
  const int tid = threadIdx.x, lane = tid % 32, wid = tid / 32;
  const int K = a.K, N = a.N, T = a.T, kb_n = K / 32, strips = N / 16;
  const int XS = K / 2 + XPAD;
  const int sg0 = blockIdx.x * NS3, ns = min(NS3, strips - sg0);
  uint4 *ws = (uint4 *)sm;                                           // [NS3][kb_n][32] uint4
  uint32_t *xs = (uint32_t *)(sm + (size_t)NS3 * kb_n * 32 * 16);
  uint4 *gs = (uint4 *)(sm + duo_up_rows_smem_(K));                  // the norm weight's [K] bf16
  const int nv = T * K / 8, rowv = K / 8;
  if (tid == 0) {
    s_x2 = 0;
    s_xs = 0;
    s_so = 0;
    mbar_init(&s_full, 1);
    mbar_init(&s_rows, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // 1. the weights of this block's strips
    mbar_expect_tx(&s_full, (uint32_t)(ns * kb_n * 512));
    for (int ls = 0; ls < ns; ls++) {
      const int sg = sg0 + ls;
#pragma unroll 1
      for (int kb = 0; kb < kb_n; kb += BKL)
        (EV ? tma2d_first : tma2d)(&tm, ws + (size_t)(ls * kb_n + kb) * 32, (uint32_t)((sg % SPW) * 128),
                                   (uint32_t)((sg / SPW) * kb_n + kb), &s_full);
    }
  }
  const uint64_t seq = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
  const bool stp = a.stamps != nullptr && (a.stamp_mask == 0u || ((seq >> 8) & a.stamp_mask) == 0ull);
  if (tid == 0 && stp && blockIdx.x == 0) {
    a.stamps[0] = gtime();
    if (a.seq_col >= 0) a.stamps[a.seq_col] = seq;
  }
  // 2. the norm weight's words, the epilogue's scales, this station's shared rows
  uint4 g1 = make_uint4(0u, 0u, 0u, 0u);
  if (tid < rowv) {
    if (COLS) g1 = ((const uint4 *)a.g)[tid];
    else gs[tid] = ((const uint4 *)a.g)[tid];
  }
  // piece j of this thread's: row t, uint4 k8 of it; false: none
  auto piece = [&](int j, int &t, int &k8) {
    if (COLS) {
      t = j;
      k8 = tid;
      return j < T && tid < rowv;
    }
    const int i = tid + j * NW3 * 32;
    t = i / rowv;
    k8 = i % rowv;
    return i < nv;
  };
  float esc[PERE3], esh[PERE3];
  int erow[PERE3], em[PERE3];
#pragma unroll
  for (int u = 0; u < PERE3; u++) {
    const int i = tid + u * NW3 * 32, ls = i / FR3, ii = i % FR3, e = ii / 32, l = ii % 32;
    erow[u] = (sg0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    em[u] = (l % 4) * 2 + (e & 1);
    esc[u] = 0.f;
    esh[u] = 0.f;
    if (ls < ns && em[u] < T) {
      esc[u] = a.scale[erow[u]];
      if (a.s_own_done == nullptr) esh[u] = bf(a.s_own[(size_t)em[u] * N + erow[u]]);
    }
  }
  // this block's values of a shared half
  auto half = [&](const void *src, float *v) {
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int i = tid + u * NW3 * 32, ls = i / FR3;
      v[u] = ls < ns && em[u] < T ? bf(__ldcg((const unsigned short *)src + (size_t)em[u] * N + erow[u])) : 0.f;
    }
  };
  __syncthreads();                                                   // (the barriers are set up, gs is there)
  const uint8_t *tr = a.c_peer + (size_t)T * K * 2;                  // X2's trailer {cks, cks, plan, seq}
  const uint8_t *xmk = a.s_peer + (size_t)T * N * 2 + 24;            // (only read when there is an Xs slot)
  unsigned long long ck[6] = {0ull, 0ull, 0ull, 0ull, 0ull, 0ull};
  bool ok = true;
  unsigned sp = 0u;
  int g = 0;                                 // (one bound per forward: up_give_up; a void forward's rows are never used)
  const unsigned F = a.seq_ctr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
#pragma unroll 1
  for (int pass = 0; pass < 2; pass++) {
    const bool real = pass != 0;
    // 3. the wait: this station's own partial (its band finish writes the sequence after its rows) into registers, then
    //    the peer's into x's place
    uint64_t t0 = 0;
    if (real && tid == 0) {
      t0 = gtime();
      while (!own_seen(a.own_done, seq))
        if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) { ok = false; break; }
      if (stp && blockIdx.x == 0) a.stamps[7] = gtime();
    }
    __syncthreads();
    uint4 ov[PX];
#pragma unroll
    for (int j = 0; j < PX; j++) {
      int t, k8;
      if (piece(j, t, k8)) ov[j] = __ldcg((const uint4 *)a.c_own + t * rowv + k8);
    }
    if (tid == 0) {
      if (real) {
        while (ok && !marker_seen(tr + 24, seq))
          if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) ok = false;
        if (g == 1) atomicAdd(a.status, 1);
      }
      mbar_expect_tx(&s_rows, (uint32_t)(T * K * 2));
#pragma unroll 1
      for (int t = 0; t < T; t++) bulk_g2s(&xs[t * XS], a.c_peer + (size_t)t * K * 2, (uint32_t)(K * 2), &s_rows);
      if (real) s_x2 = 1;
      if (stp && real && blockIdx.x == 0) a.stamps[2] = gtime();
      if (real && blockIdx.x == 0 && a.my_cks != nullptr) {          // (looked at when the kernel ends)
        const volatile unsigned long long *pt = (const volatile unsigned long long *)tr;
        const volatile unsigned long long *mc = (const volatile unsigned long long *)a.my_cks;
        ck[0] = pt[0]; ck[1] = pt[1]; ck[2] = pt[2];
        ck[3] = mc[0]; ck[4] = mc[1];
        ck[5] = a.owner_p != nullptr ? *(const volatile unsigned long long *)a.owner_p : a.my_owner;
      }
    }
    if (real && tid == 32 && a.s_peer) {                             // (another warp: X2's poll is never behind it)
      bool seen = false;
      do seen = marker_seen(xmk, seq); while (!seen && !s_x2);
      if (seen) {
        s_xs = 1;
        if (stp && blockIdx.x == 0) a.stamps[3] = gtime();
      }
    }
    if (real && tid == 64 && a.s_own_done != nullptr) {              // ... and for its own
      bool seen = false;
      do seen = own_seen(a.s_own_done, seq); while (!seen && !s_x2);
      if (seen) s_so = 1;
    }
    __syncthreads();
    const bool xs_in = real && s_xs, so_in = a.s_own_done == nullptr || (real && s_so);
    const bool both = a.s_peer == nullptr || xs_in;                  // (the peer's rows are there, or there are none)
    float px[PERE3];
    if (xs_in) half(a.s_peer, px);
    if (real && a.s_own_done != nullptr && so_in) half(a.s_own, esh);
    mbar_wait(&s_rows, (uint32_t)pass & 1u);
    // 4. s = bf16(C_own + C_peer) with the statistic; x' = f16(s * g) as f16 pairs
    {
      float ss[MT];
#pragma unroll
      for (int t = 0; t < MT; t++) ss[t] = 0.f;
#pragma unroll
      for (int j = 0; j < PX; j++) {
        int t, k8;
        if (piece(j, t, k8)) {
          uint4 *pw = (uint4 *)&xs[t * XS + k8 * 4];
          const uint4 pv = *pw, gv = COLS ? g1 : gs[k8];
          const uint32_t o4[4] = {ov[j].x, ov[j].y, ov[j].z, ov[j].w}, p4[4] = {pv.x, pv.y, pv.z, pv.w},
                         g4[4] = {gv.x, gv.y, gv.z, gv.w};
          uint32_t r4[4];
          float acc = 0.f;
#pragma unroll
          for (int h = 0; h < 4; h++) {
            const uint16_t lo = to_bf(__fadd_rn(bf(o4[h] & 0xffff), bf(p4[h] & 0xffff)));
            const uint16_t hi = to_bf(__fadd_rn(bf(o4[h] >> 16), bf(p4[h] >> 16)));
            const float l_ = bf(lo), u_ = bf(hi);
            acc += l_ * l_ + u_ * u_;
            const half2 hh = __floats2half2_rn(__fmul_rn(l_, bf(g4[h] & 0xffff)), __fmul_rn(u_, bf(g4[h] >> 16)));
            r4[h] = *(const uint32_t *)&hh;
          }
          *pw = make_uint4(r4[0], r4[1], r4[2], r4[3]);
          if (COLS) {
            ss[j] = acc;
          } else {
#pragma unroll
            for (int u = 0; u < MT; u++)
              if (u == t) ss[u] += acc;
          }
        }
      }
#pragma unroll
      for (int t = 0; t < MT; t++) {
        float v = ss[t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_red[wid][t] = v;
      }
    }
    if (xs_in && so_in) {
#pragma unroll
      for (int u = 0; u < PERE3; u++) esh[u] = bf(to_bf(__fadd_rn(esh[u], px[u])));
    }
    __syncthreads();
    if (real && stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[1], (unsigned long long)gtime());
    if (tid < MT) {                                                  // the norm's scale per row, for the epilogue
      float q = 0.f;
#pragma unroll
      for (int w = 0; w < NW3; w++) q += s_red[w][tid];
      s_rinv[tid] = rsqrtf(q / (float)K + a.eps);
    }
    // (TR: the next kernel, the attention's AttnRes, may start: it sums the saved blocks for 2 us before it needs y)
    if (TR && real) asm volatile("griddepcontrol.launch_dependents;");
    // 5. the warps split K (the dry pass, while the weights still come in: one k-block each)
    if (real) {
      mbar_wait(&s_full, 0);
      if (stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[9], (unsigned long long)gtime());
    }
    float c[NS3][4];
#pragma unroll
    for (int ls = 0; ls < NS3; ls++) c[ls][0] = c[ls][1] = c[ls][2] = c[ls][3] = 0.f;
    const int xn = lane / 4, kq = (lane % 4) * 2;
    const bool live = xn < T;
    const uint32_t *xrow = xs + xn * XS;
    const int kb0 = kb_n * wid / NW3, kb1 = real ? kb_n * (wid + 1) / NW3 : kb0 + 1;
#pragma unroll 1
    for (int kb = kb0; kb < kb1; kb++) {
      uint32_t bb[4];
#pragma unroll
      for (int t = 0; t < 2; t++) {
        const int k0 = kb * 32 + t * 16;
        bb[2 * t] = live ? xrow[(k0 + kq) / 2] : 0u;
        bb[2 * t + 1] = live ? xrow[(k0 + kq) / 2 + 4] : 0u;
      }
      uint4 q4[NS3];
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) q4[ls] = ls < ns ? ws[(size_t)(ls * kb_n + kb) * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) {
        const uint32_t ww[4] = {q4[ls].x, q4[ls].y, q4[ls].z, q4[ls].w};
#pragma unroll
        for (int t = 0; t < 2; t++) {
          uint32_t aa[4];
          dec_i8(ww[2 * t], aa);
          dec_i8(ww[2 * t + 1], aa + 2);
          mma16816(c[ls], aa, bb[2 * t], bb[2 * t + 1]);
        }
      }
    }
    if (real) {
      if (stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[5], (unsigned long long)gtime());
      if (!TR) asm volatile("griddepcontrol.launch_dependents;");
      if (!(both && so_in) && tid == 0) {                            // a shared half came after X2: waited for here
        const uint64_t t1 = gtime();
        while (!both && !marker_seen(xmk, seq))
          if ((++sp & 255u) == 0u && (g = up_give_up(t1, a.timeout_ns, a.status, F)) != 0) {
            if (g == 1) atomicAdd(a.status, 1);
            break;
          }
        if (stp && !both && blockIdx.x == 0) a.stamps[3] = gtime();
        while (!so_in && !own_seen(a.s_own_done, seq))
          if ((++sp & 255u) == 0u && (g = up_give_up(t1, a.timeout_ns, a.status, F)) != 0) {
            if (g == 1) atomicAdd(a.status, 1);
            break;
          }
      }
    }
    __syncthreads();                                                 // x is dead: the warps' sums overlay it
    float *red = (float *)xs;                                        // [NW3][NS3][FR3]
#pragma unroll
    for (int ls = 0; ls < NS3; ls++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[(wid * NS3 + ls) * FR3 + e * 32 + lane] = c[ls][e];
    if (real && !(both && so_in)) {
      if (!so_in) half(a.s_own, esh);
      if (!both) half(a.s_peer, px);
      if (a.s_peer) {
#pragma unroll
        for (int u = 0; u < PERE3; u++) esh[u] = bf(to_bf(__fadd_rn(esh[u], px[u])));
      }
    }
    if (real && stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[6], (unsigned long long)gtime());
    __syncthreads();
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int i = tid + u * NW3 * 32, ls = i / FR3, ii = i % FR3;
      if (ls >= ns || em[u] >= T) continue;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW3; w++) v += red[(w * NS3 + ls) * FR3 + ii];
      v = __fmul_rn(v, s_rinv[em[u]]);
      const uint16_t o = to_bf(__fmul_rn(v, esc[u]));
      const uint16_t yv = to_bf(__fadd_rn(esh[u], bf(o)));
      if (real) a.y[(size_t)em[u] * N + erow[u]] = yv;
      if (real && a.yr) a.yr[(size_t)em[u] * N + erow[u]] = o;
    }
  }
  if (tid == 0) {
    if (blockIdx.x == 0 && ok && a.my_cks != nullptr) {
      // (k_up_rows': the checksums, the plan word's low 56 bits, the control byte)
      if (ck[0] != ck[3] || ck[1] != ck[4]) mm_note(a.status, seq);
      if (((ck[2] ^ ck[5]) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1);
      if (F != 0u && (seq & 127ull) == 1ull)
        *(volatile int *)(a.status + 12 + (F & 3u)) = (int)(((F & 0xffffffu) << 8) | (unsigned)(ck[2] >> 56));
    }
    if (stp) atomicMax((unsigned long long *)&a.stamps[4], (unsigned long long)gtime());
  }
}

// K31_LS_UP_WARM=4 (K31_LS_FLOW, docs/tail.md): the receive as the message comes in. The message is cut along K, not along
// the rows: FCH chunks of FKB k-blocks (512 of the K inputs) of every row, each with a marker behind it (the call's
// sequence), then the trailer. The NIC writes it in address order, so a chunk is there once its marker is, and the
// product can start on the first one while the others are still on the wire. Compute warp w takes k-block w of every
// chunk; inside it the 32 inputs of a row lie in mma.sync's own order (four fragments of 16 bytes, one per lane), so x
// never goes through shared memory as x: the lane adds its fragment of this station's partial (its own send slot, the
// same layout) to the peer's, scales it by the norm's weight and multiplies. The norm's 1 / rms comes in the epilogue.
// One warp more than the sixteen looks for the markers and this station's words, all at once, and starts the copies.
constexpr int FKB = NW3, FCH = 3584 / 32 / FKB;                      // k-blocks per chunk (one per warp), chunks
static_assert(FCH == 7 && FCH * FKB * 32 == 3584, "the routed latent's K");
DEV size_t flow_chunk(int T) { return (size_t)T * FKB * 64; }        // a chunk's bytes, without its marker (16 B)
DEV size_t flow_at(int c, int T) { return (size_t)c * (flow_chunk(T) + 16); }
// (up to MAXR3 rows, `big`: the norm's weight has no room and stays in registers, 16 bytes a thread)
constexpr size_t flow_smem(int K, bool big) { return (size_t)NS3 * (K / 32) * 512 + (size_t)(big ? MAXR3 : MAXT3 + 1) * K * 2; }

DEV void mbar_arrive(uint64_t *bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEV bool mbar_test(uint64_t *bar, uint32_t phase) {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(smem_u32(bar)), "r"(phase) : "memory");
  return r != 0;
}
DEV void flow_bar() { asm volatile("bar.sync 1, 512;" ::: "memory"); }
static_assert(NW3 * 32 == 512, "flow_bar's threads");

template <bool TR, int MT>                // TR: K31_LS_UP_TRIG=1 (the trigger at the first chunk); MT: MAXT3 or MAXR3 rows
__global__ void __maxnreg__(96) k_up_flow(UpArgs a, const __grid_constant__ CUtensorMap tm) {
  constexpr bool BIG = MT > MAXT3;
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t s_full, s_own, s_sh, s_ch[FCH];  // the weights; this station's partial; the shared rows; the chunks
  __shared__ float s_red[NW3][MT], s_rinv[MT];
  const int tid = threadIdx.x, lane = tid % 32, wid = tid / 32;
  const int K = a.K, N = a.N, T = a.T, kb_n = K / 32, strips = N / 16;
  const int sg0 = blockIdx.x * NS3, ns = min(NS3, strips - sg0);
  uint4 *ws = (uint4 *)sm;                                           // [NS3][kb_n][32] uint4
  uint8_t *xs = sm + (size_t)NS3 * kb_n * 512;                       // the peer's chunks, [FCH][FKB][T][64]; then the sums
  uint4 *gs = (uint4 *)(xs + (size_t)MT * K * 2);                    // the norm's weight [kb_n][4], in the fragments' order
                                                                     // (BIG: in the warps' registers)
  const int nsh = (a.s_peer != nullptr) + (a.s_own_done != nullptr); // shared rows to wait for: the peer's, our own
  if (tid == 0) {
    mbar_init(&s_full, 1);
    mbar_init(&s_own, 1);
    mbar_init(&s_sh, nsh > 0 ? nsh : 1);
#pragma unroll
    for (int c = 0; c < FCH; c++) mbar_init(&s_ch[c], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // 1. the weights of this block's strips
    mbar_expect_tx(&s_full, (uint32_t)(ns * kb_n * 512));
    for (int ls = 0; ls < ns; ls++) {
      const int sg = sg0 + ls;
#pragma unroll 1
      for (int kb = 0; kb < kb_n; kb += BKL)
        tma2d(&tm, ws + (size_t)(ls * kb_n + kb) * 32, (uint32_t)((sg % SPW) * 128),
              (uint32_t)((sg / SPW) * kb_n + kb), &s_full);
    }
  }
  const uint64_t seq = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
  const bool stp = a.stamps != nullptr && (a.stamp_mask == 0u || ((seq >> 8) & a.stamp_mask) == 0ull);
  if (tid == 0 && stp && blockIdx.x == 0) {
    a.stamps[0] = gtime();
    if (a.seq_col >= 0) a.stamps[a.seq_col] = seq;
  }
  const uint8_t *tr = a.c_peer + flow_at(FCH, T);                    // the trailer {cks, cks, plan, seq}
  if (wid == NW3) {
    __syncthreads();                                                 // (the barriers are set up)
    // 2. the markers (lanes 0 .. FCH - 1: copy the chunk), this station's partial (8), the shared rows (9, 10), all in
    //    one load per turn
    const uint8_t *p = nullptr;
    if (lane < FCH) p = a.c_peer + flow_at(lane, T) + flow_chunk(T);
    else if (lane == 8) p = (const uint8_t *)a.own_done;
    else if (lane == 9 && a.s_peer != nullptr) p = a.s_peer + (size_t)T * N * 2 + 24;
    else if (lane == 10) p = (const uint8_t *)a.s_own_done;
    const uint64_t t0 = gtime();
    const unsigned F = a.seq_ctr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    bool open = p != nullptr, ok = true;
    unsigned sp = 0u;
    int g = 0;                               // (one bound per forward: up_give_up; a void forward's rows are never used)
    while (__ballot_sync(0xffffffffu, open) != 0u) {
      bool hit = open && marker_seen(p, seq);
      if ((++sp & 255u) == 0u && open && !hit && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) {
        if (g == 1) atomicAdd(a.status, 1);  // it never came: the call goes on, counted
        ok = false;
        hit = true;
      }
      if (hit) {
        if (lane < FCH) {
          mbar_expect_tx(&s_ch[lane], (uint32_t)flow_chunk(T));
          bulk_g2s(xs + (size_t)lane * flow_chunk(T), a.c_peer + flow_at(lane, T), (uint32_t)flow_chunk(T), &s_ch[lane]);
        } else {
          mbar_arrive(lane == 8 ? &s_own : &s_sh);
        }
        if (stp && blockIdx.x == 0) {
          if (lane == FCH - 1) a.stamps[2] = gtime();
          if (lane == 8) a.stamps[7] = gtime();
          if (lane == 9) a.stamps[3] = gtime();
        }
        open = false;
      }
    }
    if (blockIdx.x == 0 && lane == 0 && a.my_cks != nullptr && ok) {    // the message's end: the stations' inputs agree?
      const volatile unsigned long long *pt = (const volatile unsigned long long *)tr;
      const volatile unsigned long long *mc = (const volatile unsigned long long *)a.my_cks;
      while (!marker_seen(tr + 24, seq))
        if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) {
          if (g == 1) atomicAdd(a.status, 1);
          ok = false;
          break;
        }
      const unsigned long long plan = a.owner_p != nullptr ? *(const volatile unsigned long long *)a.owner_p : a.my_owner;
      if (ok) {                              // (k_up_rows': the checksums, the plan word's low 56 bits, the control byte)
        const unsigned long long theirs = pt[2];
        if (pt[0] != mc[0] || pt[1] != mc[1]) mm_note(a.status, seq);
        if (((theirs ^ plan) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1);
        if (F != 0u && (seq & 127ull) == 1ull)
          *(volatile int *)(a.status + 12 + (F & 3u)) = (int)(((F & 0xffffffu) << 8) | (unsigned)(theirs >> 56));
      }
    }
    return;
  }
  // 3. the norm weight's words in the fragments' order, the epilogue's scales, this station's shared rows
  const int xn = lane / 4, xq = lane % 4;
  uint32_t g1[4] = {0u, 0u, 0u, 0u};         // BIG: the words of fragment xq of the warp's k-block in chunk xn
  if (BIG) {
#pragma unroll
    for (int h = 0; h < 4; h++)
      if (xn < FCH) g1[h] = ((const uint32_t *)a.g)[(xn * FKB + wid) * 16 + 4 * h + xq];
  } else if (tid < K / 8) {
    const uint4 v = ((const uint4 *)a.g)[tid];
    const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
    uint32_t *gw = (uint32_t *)(gs + (tid / 4) * 4);
#pragma unroll
    for (int q = 0; q < 4; q++) gw[q * 4 + tid % 4] = w4[q];
  }
  float esc[PERE3], esh[PERE3], px[PERE3];
  int erow[PERE3], em[PERE3];
#pragma unroll
  for (int u = 0; u < PERE3; u++) {
    const int i = tid + u * NW3 * 32, ls = i / FR3, ii = i % FR3, e = ii / 32, l = ii % 32;
    erow[u] = (sg0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    em[u] = (l % 4) * 2 + (e & 1);
    esc[u] = esh[u] = px[u] = 0.f;
    if (ls < ns && em[u] < T) {
      esc[u] = a.scale[erow[u]];
      if (a.s_own_done == nullptr) esh[u] = bf(a.s_own[(size_t)em[u] * N + erow[u]]);
    }
  }
  auto half = [&](const void *src, float *v) {                       // this thread's values of a shared half
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int ls = (tid + u * NW3 * 32) / FR3;
      v[u] = ls < ns && em[u] < T ? bf(__ldcg((const unsigned short *)src + (size_t)em[u] * N + erow[u])) : 0.f;
    }
  };
  __syncthreads();
  const bool live = xn < T;
  const size_t at = (size_t)(wid * T + xn) * 64 + xq * 16;           // this lane's fragment in a chunk
#pragma unroll 1
  for (int pass = 0; pass < 2; pass++) {                             // (0: the code's way into the caches, on one chunk)
    const bool real = pass != 0;
    // 4. this station's fragments into registers
    if (real) mbar_wait(&s_own, 0);
    uint4 ov[FCH];
#pragma unroll
    for (int c = 0; c < FCH; c++)
      ov[c] = live ? __ldcg((const uint4 *)((const uint8_t *)a.c_own + flow_at(c, T) + at)) : make_uint4(0, 0, 0, 0);
    if (real) {
      mbar_wait(&s_full, 0);
      if (stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[9], (unsigned long long)gtime());
    }
    float c_[NS3][4], ss = 0.f;
#pragma unroll
    for (int ls = 0; ls < NS3; ls++) c_[ls][0] = c_[ls][1] = c_[ls][2] = c_[ls][3] = 0.f;
    bool shared_in = nsh == 0;
    const int nc = real ? FCH : 1;
    // 5. chunk by chunk: s = bf16(own + peer), the statistic, x' = f16(s * g), the product
#pragma unroll 1
    for (int c = 0; c < nc; c++) {
      if (real) mbar_wait(&s_ch[c], 0);
      if (real && c == FCH - 1 && stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[1], (unsigned long long)gtime());
      if (TR && real && c == 0) asm volatile("griddepcontrol.launch_dependents;");
      const int kb = c * FKB + wid;
      uint4 pv = live ? *(const uint4 *)(xs + (size_t)c * flow_chunk(T) + at) : make_uint4(0, 0, 0, 0);
      const uint32_t o4[4] = {ov[0].x, ov[0].y, ov[0].z, ov[0].w}, p4[4] = {pv.x, pv.y, pv.z, pv.w};
      uint32_t g4[4];
      if (BIG) {
#pragma unroll
        for (int h = 0; h < 4; h++) g4[h] = __shfl_sync(0xffffffffu, g1[h], c * 4 + xq);
      } else {
        const uint4 gv = gs[kb * 4 + xq];
        g4[0] = gv.x; g4[1] = gv.y; g4[2] = gv.z; g4[3] = gv.w;
      }
      uint32_t bb[4];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const float l_ = bf(to_bf(__fadd_rn(bf(o4[h] & 0xffff), bf(p4[h] & 0xffff))));
        const float u_ = bf(to_bf(__fadd_rn(bf(o4[h] >> 16), bf(p4[h] >> 16))));
        ss += l_ * l_ + u_ * u_;
        const half2 hh = __floats2half2_rn(__fmul_rn(l_, bf(g4[h] & 0xffff)), __fmul_rn(u_, bf(g4[h] >> 16)));
        bb[h] = *(const uint32_t *)&hh;
      }
#pragma unroll
      for (int q = 0; q + 1 < FCH; q++) ov[q] = ov[q + 1];
      uint4 q4[NS3];
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) q4[ls] = ls < ns ? ws[(size_t)(ls * kb_n + kb) * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) {
        const uint32_t ww[4] = {q4[ls].x, q4[ls].y, q4[ls].z, q4[ls].w};
#pragma unroll
        for (int t = 0; t < 2; t++) {
          uint32_t aa[4];
          dec_i8(ww[2 * t], aa);
          dec_i8(ww[2 * t + 1], aa + 2);
          mma16816(c_[ls], aa, bb[2 * t], bb[2 * t + 1]);
        }
      }
      if (real && c == FCH - 3 && !shared_in && mbar_test(&s_sh, 0)) {    // the shared rows are there: on their way now
        if (a.s_peer) half(a.s_peer, px);
        if (a.s_own_done) half(a.s_own, esh);
        shared_in = true;
      }
    }
    if (real) {
      if (stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[5], (unsigned long long)gtime());
      if (!TR) asm volatile("griddepcontrol.launch_dependents;");
      if (!shared_in) {
        mbar_wait(&s_sh, 0);
        if (a.s_peer) half(a.s_peer, px);
        if (a.s_own_done) half(a.s_own, esh);
      }
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);                       // the row's four lanes
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    if (xq == 0 && xn < MT) s_red[wid][xn] = ss;
    flow_bar();                                                      // the chunks are dead: the warps' sums overlay them
    float *red = (float *)xs;                                        // [NW3][NS3][FR3]
#pragma unroll
    for (int ls = 0; ls < NS3; ls++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        if (real) red[(wid * NS3 + ls) * FR3 + e * 32 + lane] = c_[ls][e];   // (the dry pass: the chunks may be landing)
      }
    if (tid < MT) {
      float q = 0.f;
#pragma unroll
      for (int w = 0; w < NW3; w++) q += s_red[w][tid];
      s_rinv[tid] = rsqrtf(q / (float)K + a.eps);
    }
    if (real && stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[6], (unsigned long long)gtime());
    flow_bar();
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int i = tid + u * NW3 * 32, ls = i / FR3, ii = i % FR3;
      if (ls >= ns || em[u] >= T) continue;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW3; w++) v += red[(w * NS3 + ls) * FR3 + ii];
      v = __fmul_rn(v, s_rinv[em[u]]);
      const uint16_t o = to_bf(__fmul_rn(v, esc[u]));
      float sh = esh[u];
      if (a.s_peer) sh = bf(to_bf(__fadd_rn(sh, px[u])));
      const uint16_t yv = to_bf(__fadd_rn(sh, bf(o)));
      if (real) a.y[(size_t)em[u] * N + erow[u]] = yv;
      if (real && a.yr) a.yr[(size_t)em[u] * N + erow[u]] = o;
    }
  }
  if (tid == 0 && stp) atomicMax((unsigned long long *)&a.stamps[4], (unsigned long long)gtime());
}

// ------------------------------------------------------------------------------------ N-way zero-extra-SMEM kernels
// All four N-way variants below keep xs sized for ONE peer only (zero extra dynamic shared memory, staying strictly
// inside GB300's 227 KiB smem limit) and reduce all N partials in strict global rank order 0 -> 1 -> ... -> N - 1
// using explicit FP32 __fadd_rn and a single round-to-nearest-even BF16 conversion (docs/nway-reduction.md).

template <bool ID>
__global__ void __launch_bounds__(NW3 * 32, 1) k_up_rows_n(UpArgsN a) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ float s_rinv[MAXR3];
  __shared__ float s_red[NW3][MAXR3];
  __shared__ uint32_t s_got_mask;
  __shared__ uint32_t s_s_got_mask;
  const int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
  const int K = a.K, N = a.N, T = a.T, kb_n = K / 32, strips = N / 16;
  const int nr = a.n_ranks, np = nr - 1, me = a.me;
  const int XS = K / 2 + XPAD;
  const int sg0 = blockIdx.x * NS3, ns = min(NS3, strips - sg0);
  uint4 *ws = (uint4 *)sm;
  uint32_t *xs = (uint32_t *)(sm + (size_t)NS3 * kb_n * 32 * 16);
  const int nv = T * K / 8, rowv = K / 8;
  const uint64_t sq0 = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
  const bool stp = a.stamps != nullptr && (a.stamp_mask == 0u || ((sq0 >> 8) & a.stamp_mask) == 0ull);
  if (threadIdx.x == 0 && stp && blockIdx.x == 0) {
    a.stamps[0] = gtime();
    if (a.seq_col >= 0) a.stamps[a.seq_col] = sq0;
  }
  for (int i = threadIdx.x; i < ns * kb_n * 32; i += blockDim.x) {
    const int piece = i / 32, l16 = i % 32, ls = piece / kb_n, kb = piece % kb_n, sg = sg0 + ls;
    const uint4 *src = a.w + ((size_t)(sg / SPW) * kb_n + kb) * UNIT_U4 + (sg % SPW) * 32 + l16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(ws + (size_t)piece * 32 + l16)), "l"(src)
                 : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  const bool ahead = a.own_done != nullptr;
  uint4 gr[PERXR];
#pragma unroll
  for (int j = 0; j < PERXR; j++) {
    const int i = threadIdx.x + j * NW3 * 32;
    if (i < nv) {
      const int t = i / rowv, k8 = i % rowv;
      if (!ahead) *(uint4 *)&xs[t * XS + k8 * 4] = ((const uint4 *)a.c_own)[i];
      gr[j] = ((const uint4 *)a.g)[k8];
    }
  }
  float esc[PERE3], esh[PERE3];
  int erow[PERE3], em[PERE3];
#pragma unroll
  for (int u = 0; u < PERE3; u++) {
    const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3, ii = i % FR3, e = ii / 32, l = ii % 32;
    erow[u] = (sg0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    em[u] = (l % 4) * 2 + (e & 1);
    esc[u] = 0.f;
    esh[u] = 0.f;
    if (ls < ns && em[u] < T) {
      esc[u] = a.scale[erow[u]];
      esh[u] = bf(a.s_own[(size_t)em[u] * N + erow[u]]);
    }
  }
  if (ahead) {
    asm volatile("cp.async.wait_all;" ::: "memory");
    if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[9], (unsigned long long)gtime());
  }
  if (threadIdx.x == 0) {
    const uint64_t seq = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
    const unsigned F = a.seq_ctr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    const uint64_t t0 = gtime();
    bool ok = true;
    unsigned sp = 0u;
    int g = 0;
    if (ahead) {
      while (!own_seen(a.own_done, seq))
        if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) { ok = false; break; }
      if (stp && blockIdx.x == 0) a.stamps[7] = gtime();
    }
    uint32_t pending = ok ? ((1u << np) - 1u) : 0u;
    uint32_t got_mask = 0u;
    while (pending != 0u) {
      for (int p = 0; p < np; p++) {
        if (!(pending & (1u << p))) continue;
        const uint8_t *tr = a.c_peers[p] + (size_t)T * K * 2;
        if (marker_seen(tr + 24, seq)) {
          got_mask |= (1u << p);
          pending &= ~(1u << p);
        }
      }
      if (pending == 0u) break;
      if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) break;
    }
    if (g == 1) atomicAdd(a.status, 1);
    __threadfence_system();
    if (blockIdx.x == 0) {
      const unsigned long long own = a.owner_p != nullptr ? *(const volatile unsigned long long *)a.owner_p : a.my_owner;
      for (int p = 0; p < np; p++) {
        if (!(got_mask & (1u << p))) continue;
        const volatile uint64_t *pt = (const volatile uint64_t *)(a.c_peers[p] + (size_t)T * K * 2);
        if (a.my_cks != nullptr && (pt[0] != a.my_cks[0] || pt[1] != a.my_cks[1])) mm_note(a.status, seq);
        if (a.my_cks != nullptr && ((pt[2] ^ own) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1);
        if (F != 0u && (seq & 127ull) == 1ull)
          *(volatile int *)(a.status + 12 + 4 * p + (F & 3u)) = (int)(((F & 0xffffffu) << 8) | (unsigned)(pt[2] >> 56));
      }
    }
    if (stp && blockIdx.x == 0) a.stamps[2] = gtime();
    s_got_mask = got_mask;
  }
  __syncthreads();
  {
    const uint32_t got_mask = s_got_mask;
    float ss[MAXR3];
#pragma unroll
    for (int t = 0; t < MAXR3; t++) ss[t] = 0.f;
#pragma unroll
    for (int j = 0; j < PERXR; j++) {
      const int i = threadIdx.x + j * NW3 * 32;
      if (i < nv) {
        const int t = i / rowv, k8 = i % rowv;
        uint4 *px = (uint4 *)&xs[t * XS + k8 * 4];
        const uint4 ov = ahead ? __ldcg((const uint4 *)a.c_own + i) : *px;
        float acc_lo[4] = {}, acc_hi[4] = {};
        for (int r = 0; r < nr; r++) {
          uint4 v;
          if (r == me) {
            v = ov;
          } else {
            const int p = r < me ? r : r - 1;
            v = (got_mask & (1u << p)) ? __ldcg((const uint4 *)a.c_peers[p] + i) : make_uint4(0u, 0u, 0u, 0u);
          }
          up_accum_u4(r, v, acc_lo, acc_hi);
        }
        uint32_t r4[4];
        float acc = 0.f;
        const uint32_t g4[4] = {gr[j].x, gr[j].y, gr[j].z, gr[j].w};
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const uint16_t lo = to_bf(acc_lo[h]);
          const uint16_t hi = to_bf(acc_hi[h]);
          const float l_ = bf(lo), u_ = bf(hi);
          acc += l_ * l_ + u_ * u_;
          if constexpr (ID) {
            const half2 hh = __floats2half2_rn(__fmul_rn(l_, bf(g4[h] & 0xffff)), __fmul_rn(u_, bf(g4[h] >> 16)));
            r4[h] = *(const uint32_t *)&hh;
          } else {
            r4[h] = (uint32_t)lo | ((uint32_t)hi << 16);
          }
        }
        *px = make_uint4(r4[0], r4[1], r4[2], r4[3]);
#pragma unroll
        for (int u = 0; u < MAXR3; u++)
          if (u == t) ss[u] += acc;
      }
    }
#pragma unroll
    for (int t = 0; t < MAXR3; t++) {
      float v = ss[t];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) s_red[wid][t] = v;
    }
  }
  if constexpr (!ID) {
    __syncthreads();
    if (threadIdx.x < MAXR3) {
      float v = 0.f;
      for (int w = 0; w < NW3; w++) v += s_red[w][threadIdx.x];
      s_rinv[threadIdx.x] = rsqrtf(v / (float)K + a.eps);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < PERXR; j++) {
      const int i = threadIdx.x + j * NW3 * 32;
      if (i < nv) {
        const int t = i / rowv;
        uint4 *px = (uint4 *)&xs[t * XS + (i % rowv) * 4];
        const uint4 sv = *px;
        const uint32_t s4[4] = {sv.x, sv.y, sv.z, sv.w}, g4[4] = {gr[j].x, gr[j].y, gr[j].z, gr[j].w};
        const float r = s_rinv[t];
        uint32_t o4[4];
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const float x0 = bf(to_bf(bf(s4[h] & 0xffff) * r * bf(g4[h] & 0xffff)));
          const float x1 = bf(to_bf(bf(s4[h] >> 16) * r * bf(g4[h] >> 16)));
          const half2 hh = __floats2half2_rn(x0, x1);
          o4[h] = *(const uint32_t *)&hh;
        }
        *px = make_uint4(o4[0], o4[1], o4[2], o4[3]);
      }
    }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[1], (unsigned long long)gtime());
  float c[NS3][4];
#pragma unroll
  for (int ls = 0; ls < NS3; ls++) c[ls][0] = c[ls][1] = c[ls][2] = c[ls][3] = 0.f;
  const int xn = lane / 4, kq = (lane % 4) * 2;
  const bool live = xn < T;
  const uint32_t *xrow = xs + xn * XS;
  const int kb0 = kb_n * wid / NW3, kb1 = kb_n * (wid + 1) / NW3;
  for (int kb = kb0; kb < kb1; kb++) {
    uint32_t bb[4];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int k0 = kb * 32 + t * 16;
      bb[2 * t] = live ? xrow[(k0 + kq) / 2] : 0u;
      bb[2 * t + 1] = live ? xrow[(k0 + kq) / 2 + 4] : 0u;
    }
    uint4 q4[NS3];
#pragma unroll
    for (int ls = 0; ls < NS3; ls++) q4[ls] = ls < ns ? ws[(size_t)(ls * kb_n + kb) * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int ls = 0; ls < NS3; ls++) {
      const uint32_t ww[4] = {q4[ls].x, q4[ls].y, q4[ls].z, q4[ls].w};
#pragma unroll
      for (int t = 0; t < 2; t++) {
        uint32_t aa[4];
        dec_i8(ww[2 * t], aa);
        dec_i8(ww[2 * t + 1], aa + 2);
        mma16816(c[ls], aa, bb[2 * t], bb[2 * t + 1]);
      }
    }
  }
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[5], (unsigned long long)gtime());
  asm volatile("griddepcontrol.launch_dependents;");
  if (a.s_peers[0] != nullptr && threadIdx.x == 0) {
    const uint64_t seq = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
    const unsigned F = a.seq_ctr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    const uint64_t t0 = gtime();
    unsigned sp = 0u;
    int g = 0;
    uint32_t pending = (1u << np) - 1u;
    uint32_t got_mask = 0u;
    while (pending != 0u) {
      for (int p = 0; p < np; p++) {
        if (!(pending & (1u << p))) continue;
        const uint8_t *mk = a.s_peers[p] + (size_t)T * N * 2 + 24;
        if (marker_seen(mk, seq)) {
          got_mask |= (1u << p);
          pending &= ~(1u << p);
        }
      }
      if (pending == 0u) break;
      if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) break;
    }
    if (g == 1) atomicAdd(a.status, 1);
    __threadfence_system();
    s_s_got_mask = got_mask;
    if (stp && blockIdx.x == 0) a.stamps[3] = gtime();
  }
  __syncthreads();
  float *red = (float *)xs;
#pragma unroll
  for (int ls = 0; ls < NS3; ls++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[(wid * NS3 + ls) * FR3 + e * 32 + lane] = c[ls][e];
  if (a.s_peers[0] != nullptr) {
    const uint32_t s_mask = s_s_got_mask;
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3;
      if (ls < ns && em[u] < T) {
        float acc = 0.f;
        for (int r = 0; r < nr; r++) {
          float vr;
          if (r == me) {
            vr = esh[u];
          } else {
            const int p = r < me ? r : r - 1;
            vr = (s_mask & (1u << p))
                     ? bf(__ldcg((const unsigned short *)a.s_peers[p] + (size_t)em[u] * N + erow[u]))
                     : 0.f;
          }
          acc = (r == 0) ? vr : __fadd_rn(acc, vr);
        }
        esh[u] = bf(to_bf(acc));
      }
    }
  }
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[6], (unsigned long long)gtime());
  __syncthreads();
#pragma unroll
  for (int u = 0; u < PERE3; u++) {
    const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3, ii = i % FR3;
    if (ls >= ns || em[u] >= T) continue;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW3; w++) v += red[(w * NS3 + ls) * FR3 + ii];
    if constexpr (ID) {
      float q = 0.f;
      for (int w = 0; w < NW3; w++) q += s_red[w][em[u]];
      v = __fmul_rn(v, rsqrtf(q / (float)K + a.eps));
    }
    const uint16_t o = to_bf(__fmul_rn(v, esc[u]));
    a.y[(size_t)em[u] * N + erow[u]] = to_bf(__fadd_rn(esh[u], bf(o)));
  }
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[4], (unsigned long long)gtime());
}

template <bool ID>
__global__ void __maxnreg__(88) k_up_ahead_n(UpArgsN a) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ float s_rinv[MAXT3];
  __shared__ float s_red[NW3][MAXT3];
  __shared__ volatile uint32_t s_got_mask, s_s_got_mask;
  __shared__ volatile int s_x2, s_xs;
  const int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
  const int K = a.K, N = a.N, T = a.T, kb_n = K / 32, strips = N / 16;
  const int nr = a.n_ranks, np = nr - 1, me = a.me;
  const int XS = K / 2 + XPAD;
  const int sg0 = blockIdx.x * NS3, ns = min(NS3, strips - sg0);
  uint4 *ws = (uint4 *)sm;
  uint32_t *xs = (uint32_t *)(sm + (size_t)NS3 * kb_n * 32 * 16);
  uint4 *gs = (uint4 *)(sm + duo_up_rows_smem_(K));
  const int nv = T * K / 8, rowv = K / 8;
  const uint64_t seq = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
  const bool stp = a.stamps != nullptr && (a.stamp_mask == 0u || ((seq >> 8) & a.stamp_mask) == 0ull);
  if (threadIdx.x == 0) {
    s_got_mask = 0u;
    s_s_got_mask = 0u;
    s_x2 = 0;
    s_xs = 0;
    if (stp && blockIdx.x == 0) {
      a.stamps[0] = gtime();
      if (a.seq_col >= 0) a.stamps[a.seq_col] = seq;
    }
  }
  for (int i = threadIdx.x; i < ns * kb_n * 32; i += blockDim.x) {
    const int piece = i / 32, l16 = i % 32, ls = piece / kb_n, kb = piece % kb_n, sg = sg0 + ls;
    const uint4 *src = a.w + ((size_t)(sg / SPW) * kb_n + kb) * UNIT_U4 + (sg % SPW) * 32 + l16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(ws + (size_t)piece * 32 + l16)), "l"(src)
                 : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  if (threadIdx.x < rowv) gs[threadIdx.x] = ((const uint4 *)a.g)[threadIdx.x];
  float esc[PERE3], esh[PERE3];
  int erow[PERE3], em[PERE3];
#pragma unroll
  for (int u = 0; u < PERE3; u++) {
    const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3, ii = i % FR3, e = ii / 32, l = ii % 32;
    erow[u] = (sg0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    em[u] = (l % 4) * 2 + (e & 1);
    esc[u] = 0.f;
    esh[u] = 0.f;
    if (ls < ns && em[u] < T) {
      esc[u] = a.scale[erow[u]];
      esh[u] = bf(a.s_own[(size_t)em[u] * N + erow[u]]);
    }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[9], (unsigned long long)gtime());
#pragma unroll 1
  for (int pass = 0; pass < 2; pass++) {
    const bool real = pass != 0;
    uint64_t t0 = 0;
    bool ok = true;
    unsigned sp = 0u;
    int g = 0;
    const unsigned F = a.seq_ctr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    if (real && threadIdx.x == 0) {
      t0 = gtime();
      while (!own_seen(a.own_done, seq))
        if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) { ok = false; break; }
      if (stp && blockIdx.x == 0) a.stamps[7] = gtime();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nv; i += blockDim.x)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(&xs[(i / rowv) * XS + (i % rowv) * 4])),
                   "l"((const uint4 *)a.c_own + i)
                   : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (real && threadIdx.x == 0) {
      uint32_t pending = ok ? ((1u << np) - 1u) : 0u;
      uint32_t got_mask = 0u;
      while (pending != 0u) {
        for (int p = 0; p < np; p++) {
          if (!(pending & (1u << p))) continue;
          const uint8_t *tr = a.c_peers[p] + (size_t)T * K * 2;
          if (marker_seen(tr + 24, seq)) {
            got_mask |= (1u << p);
            pending &= ~(1u << p);
          }
        }
        if (pending == 0u) break;
        if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) break;
      }
      if (g == 1) atomicAdd(a.status, 1);
      s_got_mask = got_mask;
      s_x2 = (ok && pending == 0u) ? 1 : 2;
      if constexpr (!ID) __threadfence_system();
      if (blockIdx.x == 0) {
        const unsigned long long own = a.owner_p != nullptr ? *(const volatile unsigned long long *)a.owner_p : a.my_owner;
        for (int p = 0; p < np; p++) {
          if (!(got_mask & (1u << p))) continue;
          const volatile uint64_t *pt = (const volatile uint64_t *)(a.c_peers[p] + (size_t)T * K * 2);
          if (a.my_cks != nullptr && (pt[0] != a.my_cks[0] || pt[1] != a.my_cks[1])) mm_note(a.status, seq);
          if (a.my_cks != nullptr && ((pt[2] ^ own) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1);
          if (F != 0u && (seq & 127ull) == 1ull)
            *(volatile int *)(a.status + 12 + 4 * p + (F & 3u)) = (int)(((F & 0xffffffu) << 8) | (unsigned)(pt[2] >> 56));
        }
      }
      if (stp && blockIdx.x == 0) a.stamps[2] = gtime();
    }
    if (real && threadIdx.x == 32 && a.s_peers[0] != nullptr) {
      uint32_t s_pending = (1u << np) - 1u;
      uint32_t s_got = 0u;
      do {
        for (int p = 0; p < np; p++) {
          if (!(s_pending & (1u << p))) continue;
          const uint8_t *mk = a.s_peers[p] + (size_t)T * N * 2 + 24;
          if (marker_seen(mk, seq)) {
            s_got |= (1u << p);
            s_pending &= ~(1u << p);
          }
        }
      } while (s_pending != 0u && !s_x2);
      if (s_pending == 0u) {
        __threadfence_system();
        s_s_got_mask = s_got;
        s_xs = 1;
        if (stp && blockIdx.x == 0) a.stamps[3] = gtime();
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    const bool xs_in = real && s_xs;
    {
      const uint32_t got_mask = real ? s_got_mask : 0xffffffffu;
      if (xs_in) {
        const uint32_t s_mask = s_s_got_mask;
#pragma unroll
        for (int u = 0; u < PERE3; u++) {
          const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3;
          if (ls < ns && em[u] < T) {
            float acc = 0.f;
            for (int r = 0; r < nr; r++) {
              float vr;
              if (r == me) {
                vr = esh[u];
              } else {
                const int p = r < me ? r : r - 1;
                vr = (s_mask & (1u << p))
                         ? bf(__ldcg((const unsigned short *)a.s_peers[p] + (size_t)em[u] * N + erow[u]))
                         : 0.f;
              }
              acc = (r == 0) ? vr : __fadd_rn(acc, vr);
            }
            esh[u] = bf(to_bf(acc));
          }
        }
      }
      float ss[MAXT3];
#pragma unroll
      for (int t = 0; t < MAXT3; t++) ss[t] = 0.f;
#pragma unroll
      for (int j = 0; j < PERX3; j++) {
        const int i = threadIdx.x + j * NW3 * 32;
        if (i < nv) {
          const int t = i / rowv, k8 = i % rowv;
          uint4 *px = (uint4 *)&xs[t * XS + k8 * 4];
          const uint4 ov = *px;
          float acc_lo[4] = {}, acc_hi[4] = {};
          for (int r = 0; r < nr; r++) {
            uint4 v;
            if (r == me) {
              v = ov;
            } else {
              const int p = r < me ? r : r - 1;
              v = (got_mask & (1u << p)) ? __ldcg((const uint4 *)a.c_peers[p] + i) : make_uint4(0u, 0u, 0u, 0u);
            }
            up_accum_u4(r, v, acc_lo, acc_hi);
          }
          uint32_t g4[4] = {0u, 0u, 0u, 0u};
          if constexpr (ID) {
            const uint4 gv = gs[k8];
            g4[0] = gv.x; g4[1] = gv.y; g4[2] = gv.z; g4[3] = gv.w;
          }
          uint32_t r4[4];
          float acc = 0.f;
#pragma unroll
          for (int h = 0; h < 4; h++) {
            const uint16_t lo = to_bf(acc_lo[h]);
            const uint16_t hi = to_bf(acc_hi[h]);
            const float l_ = bf(lo), u_ = bf(hi);
            acc += l_ * l_ + u_ * u_;
            if constexpr (ID) {
              const half2 hh = __floats2half2_rn(__fmul_rn(l_, bf(g4[h] & 0xffff)), __fmul_rn(u_, bf(g4[h] >> 16)));
              r4[h] = *(const uint32_t *)&hh;
            } else {
              r4[h] = (uint32_t)lo | ((uint32_t)hi << 16);
            }
          }
          *px = make_uint4(r4[0], r4[1], r4[2], r4[3]);
#pragma unroll
          for (int u = 0; u < MAXT3; u++)
            if (u == t) ss[u] += acc;
        }
      }
#pragma unroll
      for (int t = 0; t < MAXT3; t++) {
        float v = ss[t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_red[wid][t] = v;
      }
    }
    if constexpr (!ID) {
      __syncthreads();
      if (threadIdx.x < MAXT3) {
        float v = 0.f;
        for (int w = 0; w < NW3; w++) v += s_red[w][threadIdx.x];
        s_rinv[threadIdx.x] = rsqrtf(v / (float)K + a.eps);
      }
      __syncthreads();
#pragma unroll 1
      for (int i = threadIdx.x; i < nv; i += NW3 * 32) {
        const int t = i / rowv;
        uint4 *px = (uint4 *)&xs[t * XS + (i % rowv) * 4];
        const uint4 sv = *px, gv = gs[i % rowv];
        const uint32_t s4[4] = {sv.x, sv.y, sv.z, sv.w}, g4[4] = {gv.x, gv.y, gv.z, gv.w};
        const float r = s_rinv[t];
        uint32_t o4[4];
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const float x0 = bf(to_bf(bf(s4[h] & 0xffff) * r * bf(g4[h] & 0xffff)));
          const float x1 = bf(to_bf(bf(s4[h] >> 16) * r * bf(g4[h] >> 16)));
          const half2 hh = __floats2half2_rn(x0, x1);
          o4[h] = *(const uint32_t *)&hh;
        }
        *px = make_uint4(o4[0], o4[1], o4[2], o4[3]);
      }
    }
    __syncthreads();
    if (real && stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[1], (unsigned long long)gtime());
    float c[NS3][4];
#pragma unroll
    for (int ls = 0; ls < NS3; ls++) c[ls][0] = c[ls][1] = c[ls][2] = c[ls][3] = 0.f;
    const int xn = lane / 4, kq = (lane % 4) * 2;
    const bool live = xn < T;
    const uint32_t *xrow = xs + xn * XS;
    const int kb0 = kb_n * wid / NW3, kb1 = real ? kb_n * (wid + 1) / NW3 : kb0 + 1;
#pragma unroll 1
    for (int kb = kb0; kb < kb1; kb++) {
      uint32_t bb[4];
#pragma unroll
      for (int t = 0; t < 2; t++) {
        const int k0 = kb * 32 + t * 16;
        bb[2 * t] = live ? xrow[(k0 + kq) / 2] : 0u;
        bb[2 * t + 1] = live ? xrow[(k0 + kq) / 2 + 4] : 0u;
      }
      uint4 q4[NS3];
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) q4[ls] = ls < ns ? ws[(size_t)(ls * kb_n + kb) * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) {
        const uint32_t ww[4] = {q4[ls].x, q4[ls].y, q4[ls].z, q4[ls].w};
#pragma unroll
        for (int t = 0; t < 2; t++) {
          uint32_t aa[4];
          dec_i8(ww[2 * t], aa);
          dec_i8(ww[2 * t + 1], aa + 2);
          mma16816(c[ls], aa, bb[2 * t], bb[2 * t + 1]);
        }
      }
    }
    if (real) {
      if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[5], (unsigned long long)gtime());
      asm volatile("griddepcontrol.launch_dependents;");
      if (a.s_peers[0] != nullptr && !xs_in && threadIdx.x == 0) {
        const uint64_t t1 = gtime();
        uint32_t s_pending = (1u << np) - 1u;
        uint32_t s_got = 0u;
        while (s_pending != 0u) {
          for (int p = 0; p < np; p++) {
            if (!(s_pending & (1u << p))) continue;
            const uint8_t *mk = a.s_peers[p] + (size_t)T * N * 2 + 24;
            if (marker_seen(mk, seq)) {
              s_got |= (1u << p);
              s_pending &= ~(1u << p);
            }
          }
          if (s_pending == 0u) break;
          if ((++sp & 255u) == 0u && (g = up_give_up(t1, a.timeout_ns, a.status, F)) != 0) {
            if (g == 1) atomicAdd(a.status, 1);
            break;
          }
        }
        __threadfence_system();
        s_s_got_mask = s_got;
        if (stp && blockIdx.x == 0) a.stamps[3] = gtime();
      }
    }
    __syncthreads();
    float *red = (float *)xs;
#pragma unroll
    for (int ls = 0; ls < NS3; ls++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[(wid * NS3 + ls) * FR3 + e * 32 + lane] = c[ls][e];
    if (real && a.s_peers[0] != nullptr && !xs_in) {
      const uint32_t s_mask = s_s_got_mask;
#pragma unroll
      for (int u = 0; u < PERE3; u++) {
        const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3;
        if (ls < ns && em[u] < T) {
          float acc = 0.f;
          for (int r = 0; r < nr; r++) {
            float vr;
            if (r == me) {
              vr = esh[u];
            } else {
              const int p = r < me ? r : r - 1;
              vr = (s_mask & (1u << p))
                       ? bf(__ldcg((const unsigned short *)a.s_peers[p] + (size_t)em[u] * N + erow[u]))
                       : 0.f;
            }
            acc = (r == 0) ? vr : __fadd_rn(acc, vr);
          }
          esh[u] = bf(to_bf(acc));
        }
      }
    }
    if (real && stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[6], (unsigned long long)gtime());
    __syncthreads();
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int i = threadIdx.x + u * NW3 * 32, ls = i / FR3, ii = i % FR3;
      if (ls >= ns || em[u] >= T) continue;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW3; w++) v += red[(w * NS3 + ls) * FR3 + ii];
      if constexpr (ID) {
        float q = 0.f;
        for (int w = 0; w < NW3; w++) q += s_red[w][em[u]];
        v = __fmul_rn(v, rsqrtf(q / (float)K + a.eps));
      }
      const uint16_t o = to_bf(__fmul_rn(v, esc[u]));
      const uint16_t yv = to_bf(__fadd_rn(esh[u], bf(o)));
      if (real) a.y[(size_t)em[u] * N + erow[u]] = yv;
    }
  }
  if (stp && threadIdx.x == 0) atomicMax((unsigned long long *)&a.stamps[4], (unsigned long long)gtime());
}

template <bool EV, bool TR, int MT>
__global__ void __maxnreg__((MT > MAXT3 ? 112 : 96)) k_up_land_n(UpArgsN a, const __grid_constant__ CUtensorMap tm) {
  constexpr bool COLS = MT > MAXT3;
  constexpr int PX = COLS ? MT : PERX3;
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t s_full, s_rows;
  __shared__ float s_red[NW3][MT], s_rinv[MT];
  __shared__ volatile uint32_t s_got_mask, s_s_got_mask;
  __shared__ volatile int s_x2, s_xs, s_so;
  const int tid = threadIdx.x, lane = tid % 32, wid = tid / 32;
  const int K = a.K, N = a.N, T = a.T, kb_n = K / 32, strips = N / 16;
  const int nr = a.n_ranks, np = nr - 1, me = a.me;
  const int XS = K / 2 + XPAD;
  const int sg0 = blockIdx.x * NS3, ns = min(NS3, strips - sg0);
  uint4 *ws = (uint4 *)sm;
  uint32_t *xs = (uint32_t *)(sm + (size_t)NS3 * kb_n * 32 * 16);
  uint4 *gs = (uint4 *)(sm + duo_up_rows_smem_(K));
  const int nv = T * K / 8, rowv = K / 8;
  if (tid == 0) {
    s_got_mask = 0u;
    s_s_got_mask = 0u;
    s_x2 = 0;
    s_xs = 0;
    s_so = 0;
    mbar_init(&s_full, 1);
    mbar_init(&s_rows, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(&s_full, (uint32_t)(ns * kb_n * 512));
    for (int ls = 0; ls < ns; ls++) {
      const int sg = sg0 + ls;
#pragma unroll 1
      for (int kb = 0; kb < kb_n; kb += BKL)
        (EV ? tma2d_first : tma2d)(&tm, ws + (size_t)(ls * kb_n + kb) * 32, (uint32_t)((sg % SPW) * 128),
                                   (uint32_t)((sg / SPW) * kb_n + kb), &s_full);
    }
  }
  const uint64_t seq = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
  const bool stp = a.stamps != nullptr && (a.stamp_mask == 0u || ((seq >> 8) & a.stamp_mask) == 0ull);
  if (tid == 0 && stp && blockIdx.x == 0) {
    a.stamps[0] = gtime();
    if (a.seq_col >= 0) a.stamps[a.seq_col] = seq;
  }
  uint4 g1 = make_uint4(0u, 0u, 0u, 0u);
  if (tid < rowv) {
    if (COLS) g1 = ((const uint4 *)a.g)[tid];
    else gs[tid] = ((const uint4 *)a.g)[tid];
  }
  auto piece = [&](int j, int &t, int &k8) {
    if (COLS) {
      t = j;
      k8 = tid;
      return j < T && tid < rowv;
    }
    const int i = tid + j * NW3 * 32;
    t = i / rowv;
    k8 = i % rowv;
    return i < nv;
  };
  float esc[PERE3], esh[PERE3];
  int erow[PERE3], em[PERE3];
#pragma unroll
  for (int u = 0; u < PERE3; u++) {
    const int i = tid + u * NW3 * 32, ls = i / FR3, ii = i % FR3, e = ii / 32, l = ii % 32;
    erow[u] = (sg0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    em[u] = (l % 4) * 2 + (e & 1);
    esc[u] = 0.f;
    esh[u] = 0.f;
    if (ls < ns && em[u] < T) {
      esc[u] = a.scale[erow[u]];
      if (a.s_own_done == nullptr) esh[u] = bf(a.s_own[(size_t)em[u] * N + erow[u]]);
    }
  }
  auto half = [&](const void *src, float *v) {
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int i = tid + u * NW3 * 32, ls = i / FR3;
      v[u] = ls < ns && em[u] < T ? bf(__ldcg((const unsigned short *)src + (size_t)em[u] * N + erow[u])) : 0.f;
    }
  };
  __syncthreads();
  unsigned long long ck_own[3] = {0ull, 0ull, 0ull};
  unsigned long long ck_p[UP_MAX_PEERS][3] = {};
  uint32_t got_end = 0u;
  bool ok = true;
  unsigned sp = 0u;
  int g = 0;
  const unsigned F = a.seq_ctr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
#pragma unroll 1
  for (int pass = 0; pass < 2; pass++) {
    const bool real = pass != 0;
    uint64_t t0 = 0;
    if (real && tid == 0) {
      t0 = gtime();
      while (!own_seen(a.own_done, seq))
        if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) { ok = false; break; }
      if (stp && blockIdx.x == 0) a.stamps[7] = gtime();
    }
    __syncthreads();
    uint4 ov[PX];
#pragma unroll
    for (int j = 0; j < PX; j++) {
      int t, k8;
      if (piece(j, t, k8)) ov[j] = __ldcg((const uint4 *)a.c_own + t * rowv + k8);
    }
    if (tid == 0) {
      uint32_t got_mask = 0u;
      if (real) {
        uint32_t pending = ok ? ((1u << np) - 1u) : 0u;
        while (pending != 0u) {
          for (int p = 0; p < np; p++) {
            if (!(pending & (1u << p))) continue;
            const uint8_t *tr = a.c_peers[p] + (size_t)T * K * 2;
            if (marker_seen(tr + 24, seq)) {
              got_mask |= (1u << p);
              pending &= ~(1u << p);
            }
          }
          if (pending == 0u) break;
          if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) { ok = false; break; }
        }
        if (g == 1) atomicAdd(a.status, 1);
        __threadfence_system();
        s_got_mask = got_mask;
        got_end = got_mask;
      }
      // Peer 0 lands in xs (zero extra SMEM); peers 1..P-1 are read via __ldcg in Step 4.
      mbar_expect_tx(&s_rows, (uint32_t)(T * K * 2));
#pragma unroll 1
      for (int t = 0; t < T; t++) bulk_g2s(&xs[t * XS], a.c_peers[0] + (size_t)t * K * 2, (uint32_t)(K * 2), &s_rows);
      if (real) s_x2 = 1;
      if (stp && real && blockIdx.x == 0) a.stamps[2] = gtime();
      if (real && blockIdx.x == 0 && (a.my_cks != nullptr || (F != 0u && (seq & 127ull) == 1ull))) {
        if (a.my_cks != nullptr) {
          const volatile unsigned long long *mc = (const volatile unsigned long long *)a.my_cks;
          ck_own[0] = mc[0]; ck_own[1] = mc[1];
        }
        ck_own[2] = a.owner_p != nullptr ? *(const volatile unsigned long long *)a.owner_p : a.my_owner;
        for (int p = 0; p < np; p++) {
          if (got_mask & (1u << p)) {
            const volatile unsigned long long *pt = (const volatile unsigned long long *)(a.c_peers[p] + (size_t)T * K * 2);
            ck_p[p][0] = pt[0]; ck_p[p][1] = pt[1]; ck_p[p][2] = pt[2];
          }
        }
      }
    }
    if (real && tid == 32 && a.s_peers[0] != nullptr) {
      uint32_t s_pending = (1u << np) - 1u;
      uint32_t s_got = 0u;
      do {
        for (int p = 0; p < np; p++) {
          if (!(s_pending & (1u << p))) continue;
          const uint8_t *mk = a.s_peers[p] + (size_t)T * N * 2 + 24;
          if (marker_seen(mk, seq)) {
            s_got |= (1u << p);
            s_pending &= ~(1u << p);
          }
        }
      } while (s_pending != 0u && !s_x2);
      if (s_pending == 0u) {
        __threadfence_system();
        s_s_got_mask = s_got;
        s_xs = 1;
        if (stp && blockIdx.x == 0) a.stamps[3] = gtime();
      }
    }
    if (real && tid == 64 && a.s_own_done != nullptr) {
      bool seen = false;
      do seen = own_seen(a.s_own_done, seq); while (!seen && !s_x2);
      if (seen) s_so = 1;
    }
    __syncthreads();
    const bool xs_in = a.s_peers[0] == nullptr || (real && s_xs);
    const bool so_in = a.s_own_done == nullptr || (real && s_so);
    const bool sh_done = xs_in && so_in;
    auto reduce_s_peers = [&](uint32_t s_mask) {
#pragma unroll
      for (int u = 0; u < PERE3; u++) {
        const int i = tid + u * NW3 * 32, ls = i / FR3;
        if (ls < ns && em[u] < T) {
          float acc = 0.f;
          for (int r = 0; r < nr; r++) {
            float vr;
            if (r == me) {
              vr = esh[u];
            } else {
              const int p = r < me ? r : r - 1;
              vr = (s_mask & (1u << p))
                       ? bf(__ldcg((const unsigned short *)a.s_peers[p] + (size_t)em[u] * N + erow[u]))
                       : 0.f;
            }
            acc = (r == 0) ? vr : __fadd_rn(acc, vr);
          }
          esh[u] = bf(to_bf(acc));
        }
      }
    };
    if (real && a.s_own_done != nullptr && so_in) half(a.s_own, esh);
    if (real && a.s_peers[0] != nullptr && sh_done) reduce_s_peers(s_s_got_mask);
    mbar_wait(&s_rows, (uint32_t)pass & 1u);
    {
      const uint32_t got_mask = real ? s_got_mask : 0xffffffffu;
      float ss[MT];
#pragma unroll
      for (int t = 0; t < MT; t++) ss[t] = 0.f;
#pragma unroll
      for (int j = 0; j < PX; j++) {
        int t, k8;
        if (piece(j, t, k8)) {
          uint4 *pw = (uint4 *)&xs[t * XS + k8 * 4];
          const uint4 pv0 = (got_mask & 1u) ? *pw : make_uint4(0u, 0u, 0u, 0u);
          const uint4 gv = COLS ? g1 : gs[k8];
          const uint32_t g4[4] = {gv.x, gv.y, gv.z, gv.w};
          float acc_lo[4] = {}, acc_hi[4] = {};
          for (int r = 0; r < nr; r++) {
            uint4 v;
            if (r == me) {
              v = ov[j];
            } else {
              const int p = r < me ? r : r - 1;
              if (p == 0) v = pv0;
              else v = (got_mask & (1u << p)) ? __ldcg((const uint4 *)a.c_peers[p] + t * rowv + k8)
                                              : make_uint4(0u, 0u, 0u, 0u);
            }
            up_accum_u4(r, v, acc_lo, acc_hi);
          }
          uint32_t r4[4];
          float acc = 0.f;
#pragma unroll
          for (int h = 0; h < 4; h++) {
            const uint16_t lo = to_bf(acc_lo[h]);
            const uint16_t hi = to_bf(acc_hi[h]);
            const float l_ = bf(lo), u_ = bf(hi);
            acc += l_ * l_ + u_ * u_;
            const half2 hh = __floats2half2_rn(__fmul_rn(l_, bf(g4[h] & 0xffff)), __fmul_rn(u_, bf(g4[h] >> 16)));
            r4[h] = *(const uint32_t *)&hh;
          }
          *pw = make_uint4(r4[0], r4[1], r4[2], r4[3]);
          if (COLS) {
            ss[j] = acc;
          } else {
#pragma unroll
            for (int u = 0; u < MT; u++)
              if (u == t) ss[u] += acc;
          }
        }
      }
#pragma unroll
      for (int t = 0; t < MT; t++) {
        float v = ss[t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_red[wid][t] = v;
      }
    }
    __syncthreads();
    if (real && stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[1], (unsigned long long)gtime());
    if (tid < MT) {
      float q = 0.f;
#pragma unroll
      for (int w = 0; w < NW3; w++) q += s_red[w][tid];
      s_rinv[tid] = rsqrtf(q / (float)K + a.eps);
    }
    if (TR && real) asm volatile("griddepcontrol.launch_dependents;");
    if (real) {
      mbar_wait(&s_full, 0);
      if (stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[9], (unsigned long long)gtime());
    }
    float c[NS3][4];
#pragma unroll
    for (int ls = 0; ls < NS3; ls++) c[ls][0] = c[ls][1] = c[ls][2] = c[ls][3] = 0.f;
    const int xn = lane / 4, kq = (lane % 4) * 2;
    const bool live = xn < T;
    const uint32_t *xrow = xs + xn * XS;
    const int kb0 = kb_n * wid / NW3, kb1 = real ? kb_n * (wid + 1) / NW3 : kb0 + 1;
#pragma unroll 1
    for (int kb = kb0; kb < kb1; kb++) {
      uint32_t bb[4];
#pragma unroll
      for (int t = 0; t < 2; t++) {
        const int k0 = kb * 32 + t * 16;
        bb[2 * t] = live ? xrow[(k0 + kq) / 2] : 0u;
        bb[2 * t + 1] = live ? xrow[(k0 + kq) / 2 + 4] : 0u;
      }
      uint4 q4[NS3];
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) q4[ls] = ls < ns ? ws[(size_t)(ls * kb_n + kb) * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) {
        const uint32_t ww[4] = {q4[ls].x, q4[ls].y, q4[ls].z, q4[ls].w};
#pragma unroll
        for (int t = 0; t < 2; t++) {
          uint32_t aa[4];
          dec_i8(ww[2 * t], aa);
          dec_i8(ww[2 * t + 1], aa + 2);
          mma16816(c[ls], aa, bb[2 * t], bb[2 * t + 1]);
        }
      }
    }
    if (real) {
      if (stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[5], (unsigned long long)gtime());
      if (!TR) asm volatile("griddepcontrol.launch_dependents;");
      if (!sh_done && tid == 0) {
        const uint64_t t1 = gtime();
        if (a.s_peers[0] != nullptr && !xs_in) {
          uint32_t s_pending = (1u << np) - 1u;
          uint32_t s_got = 0u;
          while (s_pending != 0u) {
            for (int p = 0; p < np; p++) {
              if (!(s_pending & (1u << p))) continue;
              const uint8_t *mk = a.s_peers[p] + (size_t)T * N * 2 + 24;
              if (marker_seen(mk, seq)) {
                s_got |= (1u << p);
                s_pending &= ~(1u << p);
              }
            }
            if (s_pending == 0u) break;
            if ((++sp & 255u) == 0u && (g = up_give_up(t1, a.timeout_ns, a.status, F)) != 0) {
              if (g == 1) atomicAdd(a.status, 1);
              break;
            }
          }
          __threadfence_system();
          s_s_got_mask = s_got;
          if (stp && blockIdx.x == 0) a.stamps[3] = gtime();
        }
        while (!so_in && !own_seen(a.s_own_done, seq))
          if ((++sp & 255u) == 0u && (g = up_give_up(t1, a.timeout_ns, a.status, F)) != 0) {
            if (g == 1) atomicAdd(a.status, 1);
            break;
          }
      }
    }
    __syncthreads();
    float *red = (float *)xs;
#pragma unroll
    for (int ls = 0; ls < NS3; ls++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[(wid * NS3 + ls) * FR3 + e * 32 + lane] = c[ls][e];
    if (real && !sh_done) {
      if (!so_in) half(a.s_own, esh);
      if (a.s_peers[0] != nullptr) reduce_s_peers(s_s_got_mask);
    }
    if (real && stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[6], (unsigned long long)gtime());
    __syncthreads();
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int i = tid + u * NW3 * 32, ls = i / FR3, ii = i % FR3;
      if (ls >= ns || em[u] >= T) continue;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW3; w++) v += red[(w * NS3 + ls) * FR3 + ii];
      v = __fmul_rn(v, s_rinv[em[u]]);
      const uint16_t o = to_bf(__fmul_rn(v, esc[u]));
      const uint16_t yv = to_bf(__fadd_rn(esh[u], bf(o)));
      if (real) a.y[(size_t)em[u] * N + erow[u]] = yv;
    }
  }
  if (tid == 0) {
    if (blockIdx.x == 0 && (a.my_cks != nullptr || (F != 0u && (seq & 127ull) == 1ull))) {
      for (int p = 0; p < np; p++) {
        if (!(got_end & (1u << p))) continue;
        if (a.my_cks != nullptr && (ck_p[p][0] != ck_own[0] || ck_p[p][1] != ck_own[1])) atomicAdd(a.status + 1, 1);
        if (a.my_cks != nullptr && ((ck_p[p][2] ^ ck_own[2]) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1);
        if (F != 0u && (seq & 127ull) == 1ull)
          *(volatile int *)(a.status + 12 + 4 * p + (F & 3u)) =
              (int)(((F & 0xffffffu) << 8) | (unsigned)(ck_p[p][2] >> 56));
      }
    }
    if (stp) atomicMax((unsigned long long *)&a.stamps[4], (unsigned long long)gtime());
  }
}

template <bool TR, int MT>
__global__ void __maxnreg__(96) k_up_flow_n(UpArgsN a, const __grid_constant__ CUtensorMap tm) {
  constexpr bool BIG = MT > MAXT3;
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t s_full, s_own, s_sh, s_ch[FCH];
  __shared__ uint32_t s_ch_mask[FCH], s_s_got_mask;
  __shared__ float s_red[NW3][MT], s_rinv[MT];
  const int tid = threadIdx.x, lane = tid % 32, wid = tid / 32;
  const int K = a.K, N = a.N, T = a.T, kb_n = K / 32, strips = N / 16;
  const int nr = a.n_ranks, np = nr - 1, me = a.me;
  const int sg0 = blockIdx.x * NS3, ns = min(NS3, strips - sg0);
  uint4 *ws = (uint4 *)sm;
  uint8_t *xs = sm + (size_t)NS3 * kb_n * 512;                       // peer 0's chunks ONLY (zero extra SMEM)
  uint4 *gs = (uint4 *)(xs + (size_t)MT * K * 2);
  const int nsh = (a.s_peers[0] != nullptr) + (a.s_own_done != nullptr);
  if (tid == 0) {
    mbar_init(&s_full, 1);
    mbar_init(&s_own, 1);
    mbar_init(&s_sh, nsh > 0 ? nsh : 1);
    s_s_got_mask = 0u;
#pragma unroll
    for (int c = 0; c < FCH; c++) {
      mbar_init(&s_ch[c], (uint32_t)np);
      s_ch_mask[c] = 0u;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(&s_full, (uint32_t)(ns * kb_n * 512));
    for (int ls = 0; ls < ns; ls++) {
      const int sg = sg0 + ls;
#pragma unroll 1
      for (int kb = 0; kb < kb_n; kb += BKL)
        tma2d(&tm, ws + (size_t)(ls * kb_n + kb) * 32, (uint32_t)((sg % SPW) * 128),
              (uint32_t)((sg / SPW) * kb_n + kb), &s_full);
    }
  }
  const uint64_t seq = a.seq + (a.seq_ctr ? *(const volatile uint64_t *)a.seq_ctr * 256ull : 0ull);
  const bool stp = a.stamps != nullptr && (a.stamp_mask == 0u || ((seq >> 8) & a.stamp_mask) == 0ull);
  if (tid == 0 && stp && blockIdx.x == 0) {
    a.stamps[0] = gtime();
    if (a.seq_col >= 0) a.stamps[a.seq_col] = seq;
  }
  if (wid == NW3) {
    __syncthreads();
    // Poller warp: lane p * FCH + c polls peer p chunk c (for np <= 4, each marker gets its own lane; for np = 5..7,
    // lanes 0..20 also cover peer p + 4); lane 28 polls own_done; lane 29 round-robin polls s_peers[0..np-1]; lane 30
    // polls s_own_done.
    const uint8_t *ptr0 = nullptr, *ptr1 = nullptr;
    if (lane < 4 * FCH) {
      const int c = lane % FCH, p0 = lane / FCH, p1 = p0 + 4;
      if (p0 < np) ptr0 = a.c_peers[p0] + flow_at(c, T) + flow_chunk(T);
      if (p1 < np) ptr1 = a.c_peers[p1] + flow_at(c, T) + flow_chunk(T);
    } else if (lane == 28) {
      ptr0 = (const uint8_t *)a.own_done;
    } else if (lane == 30) {
      ptr0 = (const uint8_t *)a.s_own_done;
    }
    const uint64_t t0 = gtime();
    const unsigned F = a.seq_ctr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    bool open0 = ptr0 != nullptr, open1 = ptr1 != nullptr, ok = true;
    bool s_open = (lane == 29 && a.s_peers[0] != nullptr);
    uint32_t s_pending = s_open ? ((1u << np) - 1u) : 0u;
    uint32_t s_got = 0u;
    unsigned sp = 0u;
    int g = 0;
    while (__ballot_sync(0xffffffffu, open0 || open1 || s_open) != 0u) {
      const bool hit0 = open0 && marker_seen(ptr0, seq);
      const bool hit1 = open1 && marker_seen(ptr1, seq);
      if (s_open) {
        for (int p = 0; p < np; p++) {
          if (!(s_pending & (1u << p))) continue;
          const uint8_t *mk = a.s_peers[p] + (size_t)T * N * 2 + 24;
          if (marker_seen(mk, seq)) {
            s_got |= (1u << p);
            s_pending &= ~(1u << p);
          }
        }
      }
      bool timed_out = false;
      if ((++sp & 255u) == 0u && ((open0 && !hit0) || (open1 && !hit1) || (s_open && s_pending != 0u)) &&
          (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) {
        if (g == 1) atomicAdd(a.status, 1);
        ok = false;
        timed_out = true;
      }
      if (hit0 || (timed_out && open0)) {
        if (lane < 4 * FCH) {
          const int c = lane % FCH, p = lane / FCH;
          if (hit0) atomicOr(&s_ch_mask[c], 1u << p);
          if (p == 0) {
            mbar_expect_tx(&s_ch[c], (uint32_t)flow_chunk(T));
            bulk_g2s(xs + (size_t)c * flow_chunk(T), a.c_peers[0] + flow_at(c, T), (uint32_t)flow_chunk(T), &s_ch[c]);
          } else {
            if (hit0) __threadfence_system();
            mbar_arrive(&s_ch[c]);
          }
          if (stp && blockIdx.x == 0 && c == FCH - 1)
            atomicMax((unsigned long long *)&a.stamps[2], (unsigned long long)gtime());
        } else {
          mbar_arrive(lane == 28 ? &s_own : &s_sh);
          if (stp && blockIdx.x == 0 && lane == 28) a.stamps[7] = gtime();
        }
        open0 = false;
      }
      if (hit1 || (timed_out && open1)) {
        const int c = lane % FCH, p = lane / FCH + 4;
        if (hit1) {
          atomicOr(&s_ch_mask[c], 1u << p);
          __threadfence_system();
        }
        mbar_arrive(&s_ch[c]);
        if (stp && blockIdx.x == 0 && c == FCH - 1)
          atomicMax((unsigned long long *)&a.stamps[2], (unsigned long long)gtime());
        open1 = false;
      }
      if (s_open && (s_pending == 0u || timed_out)) {
        if (s_got != 0u) __threadfence_system();
        s_s_got_mask = s_got;
        mbar_arrive(&s_sh);
        if (stp && blockIdx.x == 0) a.stamps[3] = gtime();
        s_pending = 0u;
        s_open = false;
      }
    }
    const bool all_ok = __ballot_sync(0xffffffffu, !ok) == 0u;
    if (blockIdx.x == 0 && lane == 0 && (a.my_cks != nullptr || (F != 0u && (seq & 127ull) == 1ull)) && all_ok) {
      const volatile unsigned long long *mc = (const volatile unsigned long long *)a.my_cks;
      const unsigned long long plan = a.owner_p != nullptr ? *(const volatile unsigned long long *)a.owner_p : a.my_owner;
      for (int p = 0; p < np; p++) {
        const uint8_t *tr = a.c_peers[p] + flow_at(FCH, T);
        bool pok = true;
        while (!marker_seen(tr + 24, seq))
          if ((++sp & 255u) == 0u && (g = up_give_up(t0, a.timeout_ns, a.status, F)) != 0) {
            if (g == 1) atomicAdd(a.status, 1);
            pok = false;
            break;
          }
        if (pok) {
          const volatile unsigned long long *pt = (const volatile unsigned long long *)tr;
          const unsigned long long theirs = pt[2];
          if (mc != nullptr && (pt[0] != mc[0] || pt[1] != mc[1])) atomicAdd(a.status + 1, 1);
          if (mc != nullptr && ((theirs ^ plan) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1);
          if (F != 0u && (seq & 127ull) == 1ull)
            *(volatile int *)(a.status + 12 + 4 * p + (F & 3u)) =
                (int)(((F & 0xffffffu) << 8) | (unsigned)(theirs >> 56));
        }
      }
    }
    return;
  }
  const int xn = lane / 4, xq = lane % 4;
  uint32_t g1[4] = {0u, 0u, 0u, 0u};
  if (BIG) {
#pragma unroll
    for (int h = 0; h < 4; h++)
      if (xn < FCH) g1[h] = ((const uint32_t *)a.g)[(xn * FKB + wid) * 16 + 4 * h + xq];
  } else if (tid < K / 8) {
    const uint4 v = ((const uint4 *)a.g)[tid];
    const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
    uint32_t *gw = (uint32_t *)(gs + (tid / 4) * 4);
#pragma unroll
    for (int q = 0; q < 4; q++) gw[q * 4 + tid % 4] = w4[q];
  }
  float esc[PERE3], esh[PERE3];
  int erow[PERE3], em[PERE3];
#pragma unroll
  for (int u = 0; u < PERE3; u++) {
    const int i = tid + u * NW3 * 32, ls = i / FR3, ii = i % FR3, e = ii / 32, l = ii % 32;
    erow[u] = (sg0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    em[u] = (l % 4) * 2 + (e & 1);
    esc[u] = esh[u] = 0.f;
    if (ls < ns && em[u] < T) {
      esc[u] = a.scale[erow[u]];
      if (a.s_own_done == nullptr) esh[u] = bf(a.s_own[(size_t)em[u] * N + erow[u]]);
    }
  }
  auto half = [&](const void *src, float *v) {
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int ls = (tid + u * NW3 * 32) / FR3;
      v[u] = ls < ns && em[u] < T ? bf(__ldcg((const unsigned short *)src + (size_t)em[u] * N + erow[u])) : 0.f;
    }
  };
  auto reduce_shared = [&]() {
    if (a.s_own_done) half(a.s_own, esh);
    if (a.s_peers[0] != nullptr) {
      const uint32_t s_mask = s_s_got_mask;
#pragma unroll
      for (int u = 0; u < PERE3; u++) {
        const int ls = (tid + u * NW3 * 32) / FR3;
        if (ls < ns && em[u] < T) {
          float acc = 0.f;
          for (int r = 0; r < nr; r++) {
            float vr;
            if (r == me) {
              vr = esh[u];
            } else {
              const int p = r < me ? r : r - 1;
              vr = (s_mask & (1u << p))
                       ? bf(__ldcg((const unsigned short *)a.s_peers[p] + (size_t)em[u] * N + erow[u]))
                       : 0.f;
            }
            acc = (r == 0) ? vr : __fadd_rn(acc, vr);
          }
          esh[u] = bf(to_bf(acc));
        }
      }
    }
  };
  __syncthreads();
  const bool live = xn < T;
  const size_t at = (size_t)(wid * T + xn) * 64 + xq * 16;
#pragma unroll 1
  for (int pass = 0; pass < 2; pass++) {
    const bool real = pass != 0;
    if (real) mbar_wait(&s_own, 0);
    uint4 ov[FCH];
#pragma unroll
    for (int c = 0; c < FCH; c++)
      ov[c] = live ? __ldcg((const uint4 *)((const uint8_t *)a.c_own + flow_at(c, T) + at)) : make_uint4(0, 0, 0, 0);
    if (real) {
      mbar_wait(&s_full, 0);
      if (stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[9], (unsigned long long)gtime());
    }
    float c_[NS3][4], ss = 0.f;
#pragma unroll
    for (int ls = 0; ls < NS3; ls++) c_[ls][0] = c_[ls][1] = c_[ls][2] = c_[ls][3] = 0.f;
    bool shared_in = nsh == 0;
    const int nc = real ? FCH : 1;
#pragma unroll 1
    for (int c = 0; c < nc; c++) {
      if (real) mbar_wait(&s_ch[c], 0);
      if (real && c == FCH - 1 && stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[1], (unsigned long long)gtime());
      if (TR && real && c == 0) asm volatile("griddepcontrol.launch_dependents;");
      const int kb = c * FKB + wid;
      const uint32_t cmask = real ? *(const volatile uint32_t *)&s_ch_mask[c] : 0xffffffffu;
      float acc_lo[4] = {}, acc_hi[4] = {};
      for (int r = 0; r < nr; r++) {
        uint4 v;
        if (r == me) {
          v = ov[0];
        } else {
          const int p = r < me ? r : r - 1;
          if (!live || !(cmask & (1u << p))) {
            v = make_uint4(0u, 0u, 0u, 0u);
          } else if (p == 0) {
            v = *(const uint4 *)(xs + (size_t)c * flow_chunk(T) + at);
          } else {
            v = __ldcg((const uint4 *)(a.c_peers[p] + flow_at(c, T) + at));
          }
        }
        up_accum_u4(r, v, acc_lo, acc_hi);
      }
      uint32_t g4[4];
      if (BIG) {
#pragma unroll
        for (int h = 0; h < 4; h++) g4[h] = __shfl_sync(0xffffffffu, g1[h], c * 4 + xq);
      } else {
        const uint4 gv = gs[kb * 4 + xq];
        g4[0] = gv.x; g4[1] = gv.y; g4[2] = gv.z; g4[3] = gv.w;
      }
      uint32_t bb[4];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const float l_ = bf(to_bf(acc_lo[h]));
        const float u_ = bf(to_bf(acc_hi[h]));
        ss += l_ * l_ + u_ * u_;
        const half2 hh = __floats2half2_rn(__fmul_rn(l_, bf(g4[h] & 0xffff)), __fmul_rn(u_, bf(g4[h] >> 16)));
        bb[h] = *(const uint32_t *)&hh;
      }
#pragma unroll
      for (int q = 0; q + 1 < FCH; q++) ov[q] = ov[q + 1];
      uint4 q4[NS3];
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) q4[ls] = ls < ns ? ws[(size_t)(ls * kb_n + kb) * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int ls = 0; ls < NS3; ls++) {
        const uint32_t ww[4] = {q4[ls].x, q4[ls].y, q4[ls].z, q4[ls].w};
#pragma unroll
        for (int t = 0; t < 2; t++) {
          uint32_t aa[4];
          dec_i8(ww[2 * t], aa);
          dec_i8(ww[2 * t + 1], aa + 2);
          mma16816(c_[ls], aa, bb[2 * t], bb[2 * t + 1]);
        }
      }
      if (real && c == FCH - 3 && !shared_in && mbar_test(&s_sh, 0)) {
        reduce_shared();
        shared_in = true;
      }
    }
    if (real) {
      if (stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[5], (unsigned long long)gtime());
      if (!TR) asm volatile("griddepcontrol.launch_dependents;");
      if (!shared_in) {
        mbar_wait(&s_sh, 0);
        reduce_shared();
      }
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    if (xq == 0 && xn < MT) s_red[wid][xn] = ss;
    flow_bar();
    float *red = (float *)xs;
#pragma unroll
    for (int ls = 0; ls < NS3; ls++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        if (real) red[(wid * NS3 + ls) * FR3 + e * 32 + lane] = c_[ls][e];
      }
    if (tid < MT) {
      float q = 0.f;
#pragma unroll
      for (int w = 0; w < NW3; w++) q += s_red[w][tid];
      s_rinv[tid] = rsqrtf(q / (float)K + a.eps);
    }
    if (real && stp && tid == 0) atomicMax((unsigned long long *)&a.stamps[6], (unsigned long long)gtime());
    flow_bar();
#pragma unroll
    for (int u = 0; u < PERE3; u++) {
      const int i = tid + u * NW3 * 32, ls = i / FR3, ii = i % FR3;
      if (ls >= ns || em[u] >= T) continue;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW3; w++) v += red[(w * NS3 + ls) * FR3 + ii];
      v = __fmul_rn(v, s_rinv[em[u]]);
      const uint16_t o = to_bf(__fmul_rn(v, esc[u]));
      const uint16_t yv = to_bf(__fadd_rn(esh[u], bf(o)));
      if (real) a.y[(size_t)em[u] * N + erow[u]] = yv;
    }
  }
  if (tid == 0 && stp) atomicMax((unsigned long long *)&a.stamps[4], (unsigned long long)gtime());
}

// a weight's tensor map for k_up_land: its packed codes [N / 64][K / 32][4 strips][512 B] as FP32 rows of 512
// elements, boxes of one strip by BKL k-blocks (i8rows.cu's); on the calling thread's CUDA context
static const CUtensorMap *up_map(const void *w, int N, int K) {
  static std::map<std::tuple<const void *, int, int>, CUtensorMap> maps;
  const auto key = std::make_tuple(w, N, K);
  const auto it = maps.find(key);
  if (it != maps.end()) return &it->second;
  typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                            const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static const enc_t enc = [] {
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return h ? (enc_t)dlsym(h, "cuTensorMapEncodeTiled") : (enc_t) nullptr;
  }();
  if (!enc) return nullptr;
  const cuuint64_t dims[2] = {512, (cuuint64_t)(N / (16 * SPW)) * (cuuint64_t)(K / 32)}, strides[1] = {2048};
  const cuuint32_t box[2] = {128, (cuuint32_t)BKL}, one[2] = {1, 1};
  alignas(64) CUtensorMap t;
  if (enc(&t, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<void *>(w), dims, strides, box, one,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return nullptr;
  return &(maps[key] = t);
}

#include <stdlib.h>
// K31_LS_RECV_NOFENCE=1 (off by default; round 12): no system fence behind a receiver's ld.acquire.sys of the peer's
// marker. The acquire load alone orders the reads after it; the fence only adds a store-side wait over C2C.
static int recv_nofence() {
  static const int v = [] {
    const char *e = getenv("K31_LS_RECV_NOFENCE");
    return e != nullptr && e[0] == '1' && e[1] == 0 ? 1 : 0;
  }();
  return v;
}

extern "C" {

// K31_LATE (docs/late-tier.md): the next launch of any duo_up_staged* stores the routed output's bf16 (UpArgs::yr) at
// yr ([T][N] bf16 of the caller's); the setting is consumed by that launch (a null or no call: nothing stored, the
// kernels' arithmetic and outputs as before). The lockstep sets it only for a (layer, call) that sent a late job.
static void *g_yr = nullptr;
void duo_up_set_yr(void *yr) { g_yr = yr; }
// the mismatch ring (mapped host memory, 256 words; null: none) for every receiver's mismatch branch (mm_note)
void duo_up_set_mm_ring(void *r) { unsigned *p = (unsigned *)r; cudaMemcpyToSymbol(g_mm_ring, &p, sizeof(p)); }
static uint16_t *take_yr() { uint16_t *p = (uint16_t *)g_yr; g_yr = nullptr; return p; }

// the dynamic shared memory one block needs (units of this grid, then x / the reduction buffers)
size_t duo_up_smem(int N, int K, int nblocks) {
  const long long total = (long long)(N / (16 * SPW)) * (K / 32);
  const long long umax = (total + nblocks - 1) / nblocks;
  const size_t xb = (size_t)MAXT * (K / 2 + XPAD) * 4, rb = (size_t)3 * NW * FR * 4;
  return (size_t)umax * UNIT_U4 * 16 + (xb > rb ? xb : rb);
}

// v3 (rows per block, no cross-block reduction) for T <= MAXR3: shared memory per block
size_t duo_up_rows_smem(int K) { return (size_t)NS3 * (K / 32) * 512 + (size_t)MAXR3 * (K / 2 + XPAD) * 4; }

int duo_up_staged(cudaStream_t st, const void *w, const float *scale, const void *c_own, const void *c_peer,
                  const void *s_own, const void *s_peer, const void *g, float eps, int T, int N, int K, uint64_t seq,
                  void *y, float *part, int *cnt, uint64_t *stamps, long long timeout_ns, int *status, int nblocks,
                  uint64_t *bstamps, const void *seq_ctr, const void *my_cks, unsigned long long my_owner) {
  if (T >= 1 && T <= MAXR3 && N % (16 * SPW) == 0 && K % 32 == 0 && K <= 3584 && nblocks <= 0) {   // v3 (-1: identity)
    const size_t smem = duo_up_rows_smem(K);
    if (cudaFuncSetAttribute(k_up_rows<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess ||
        cudaFuncSetAttribute(k_up_rows<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess)
      return -3;
    UpArgs a{(const uint4 *)w, scale, (const uint16_t *)c_own, (const uint8_t *)c_peer, (const uint16_t *)s_own,
             (const uint8_t *)s_peer, (const uint16_t *)g, eps, T, N, K, seq, (uint16_t *)y, part, cnt, stamps,
             timeout_ns, status, bstamps, (const uint64_t *)seq_ctr, (const unsigned long long *)my_cks, my_owner};
    a.nofence = recv_nofence();
    a.yr = take_yr();
    if (nblocks == -1) k_up_rows<true><<<(N / 16 + NS3 - 1) / NS3, NW3 * 32, smem, st>>>(a);
    else k_up_rows<false><<<(N / 16 + NS3 - 1) / NS3, NW3 * 32, smem, st>>>(a);
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
  }
  if (T < 1 || T > MAXT || N % (16 * SPW) || K % 32 || K > 3584 || nblocks < 1) return -1;   // (PERX: K <= 3584)
  const int total = (N / (16 * SPW)) * (K / 32);
  if (total / nblocks < 1 || (K / 32) / (total / nblocks) + 2 > MAXP) return -2;   // a group would span > MAXP blocks
  if ((total + nblocks - 1) / nblocks / NW >= K / 32) return -2;                   // a warp's share must not span 3 groups
  const size_t smem = duo_up_smem(N, K, nblocks);
  if (cudaFuncSetAttribute(k_up_staged, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess)
    return -3;
  UpArgs a{(const uint4 *)w, scale, (const uint16_t *)c_own, (const uint8_t *)c_peer, (const uint16_t *)s_own,
           (const uint8_t *)s_peer, (const uint16_t *)g, eps, T, N, K, seq, (uint16_t *)y, part, cnt, stamps,
           timeout_ns, status, nullptr, nullptr, nullptr, 0ull};
  a.nofence = recv_nofence();
  a.yr = take_yr();
  const int umax = (total + nblocks - 1) / nblocks;
  k_up_staged<<<nblocks, NW * 32, smem, st>>>(a, umax);
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

// duo_up_staged with the station's plan word by pointer (the lockstep's plan_word; graphs carry its changes)
int duo_up_staged2(cudaStream_t st, const void *w, const float *scale, const void *c_own, const void *c_peer,
                  const void *s_own, const void *s_peer, const void *g, float eps, int T, int N, int K, uint64_t seq,
                  void *y, float *part, int *cnt, uint64_t *stamps, long long timeout_ns, int *status, int nblocks,
                  uint64_t *bstamps, const void *seq_ctr, const void *my_cks, const void *owner_p) {
  if (T >= 1 && T <= MAXR3 && N % (16 * SPW) == 0 && K % 32 == 0 && K <= 3584 && nblocks <= 0) {   // v3 (-1: identity)
    const size_t smem = duo_up_rows_smem(K);
    if (cudaFuncSetAttribute(k_up_rows<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess ||
        cudaFuncSetAttribute(k_up_rows<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess)
      return -3;
    UpArgs a{(const uint4 *)w, scale, (const uint16_t *)c_own, (const uint8_t *)c_peer, (const uint16_t *)s_own,
             (const uint8_t *)s_peer, (const uint16_t *)g, eps, T, N, K, seq, (uint16_t *)y, part, cnt, stamps,
             timeout_ns, status, bstamps, (const uint64_t *)seq_ctr, (const unsigned long long *)my_cks, 0ull,
             (const unsigned long long *)owner_p};
    a.nofence = recv_nofence();
    a.yr = take_yr();
    if (nblocks == -1) k_up_rows<true><<<(N / 16 + NS3 - 1) / NS3, NW3 * 32, smem, st>>>(a);
    else k_up_rows<false><<<(N / 16 + NS3 - 1) / NS3, NW3 * 32, smem, st>>>(a);
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
  }
  if (T < 1 || T > MAXT || N % (16 * SPW) || K % 32 || K > 3584 || nblocks < 1) return -1;   // (PERX: K <= 3584)
  const int total = (N / (16 * SPW)) * (K / 32);
  if (total / nblocks < 1 || (K / 32) / (total / nblocks) + 2 > MAXP) return -2;   // a group would span > MAXP blocks
  if ((total + nblocks - 1) / nblocks / NW >= K / 32) return -2;                   // a warp's share must not span 3 groups
  const size_t smem = duo_up_smem(N, K, nblocks);
  if (cudaFuncSetAttribute(k_up_staged, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess)
    return -3;
  UpArgs a{(const uint4 *)w, scale, (const uint16_t *)c_own, (const uint8_t *)c_peer, (const uint16_t *)s_own,
           (const uint8_t *)s_peer, (const uint16_t *)g, eps, T, N, K, seq, (uint16_t *)y, part, cnt, stamps,
           timeout_ns, status, nullptr, nullptr, nullptr, 0ull};
  a.nofence = recv_nofence();
  a.yr = take_yr();
  const int umax = (total + nblocks - 1) / nblocks;
  k_up_staged<<<nblocks, NW * 32, smem, st>>>(a, umax);
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

// lean X2 (K31_LS_LEAN): duo_up_staged2 with the stamps latched as the lockstep's (stamp_mask, seq_col)
int duo_up_staged3(cudaStream_t st, const void *w, const float *scale, const void *c_own, const void *c_peer,
                  const void *s_own, const void *s_peer, const void *g, float eps, int T, int N, int K, uint64_t seq,
                  void *y, float *part, int *cnt, uint64_t *stamps, long long timeout_ns, int *status, int nblocks,
                  uint64_t *bstamps, const void *seq_ctr, const void *my_cks, const void *owner_p,
                  unsigned stamp_mask, int seq_col) {
  if (T >= 1 && T <= MAXR3 && N % (16 * SPW) == 0 && K % 32 == 0 && K <= 3584 && nblocks <= 0) {   // v3 (-1: identity)
    const size_t smem = duo_up_rows_smem(K);
    if (cudaFuncSetAttribute(k_up_rows<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess ||
        cudaFuncSetAttribute(k_up_rows<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess)
      return -3;
    UpArgs a{(const uint4 *)w, scale, (const uint16_t *)c_own, (const uint8_t *)c_peer, (const uint16_t *)s_own,
             (const uint8_t *)s_peer, (const uint16_t *)g, eps, T, N, K, seq, (uint16_t *)y, part, cnt, stamps,
             timeout_ns, status, bstamps, (const uint64_t *)seq_ctr, (const unsigned long long *)my_cks, 0ull,
             (const unsigned long long *)owner_p, stamp_mask, seq_col};
    a.nofence = recv_nofence();
    a.yr = take_yr();
    if (nblocks == -1) k_up_rows<true><<<(N / 16 + NS3 - 1) / NS3, NW3 * 32, smem, st>>>(a);
    else k_up_rows<false><<<(N / 16 + NS3 - 1) / NS3, NW3 * 32, smem, st>>>(a);
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
  }
  if (T < 1 || T > MAXT || N % (16 * SPW) || K % 32 || K > 3584 || nblocks < 1) return -1;   // (PERX: K <= 3584)
  const int total = (N / (16 * SPW)) * (K / 32);
  if (total / nblocks < 1 || (K / 32) / (total / nblocks) + 2 > MAXP) return -2;   // a group would span > MAXP blocks
  if ((total + nblocks - 1) / nblocks / NW >= K / 32) return -2;                   // a warp's share must not span 3 groups
  const size_t smem = duo_up_smem(N, K, nblocks);
  if (cudaFuncSetAttribute(k_up_staged, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess)
    return -3;
  UpArgs a{(const uint4 *)w, scale, (const uint16_t *)c_own, (const uint8_t *)c_peer, (const uint16_t *)s_own,
           (const uint8_t *)s_peer, (const uint16_t *)g, eps, T, N, K, seq, (uint16_t *)y, part, cnt, stamps,
           timeout_ns, status, nullptr, nullptr, nullptr, 0ull};
  a.nofence = recv_nofence();
  a.yr = take_yr();
  const int umax = (total + nblocks - 1) / nblocks;
  k_up_staged<<<nblocks, NW * 32, smem, st>>>(a, umax);
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

// K31_LS_UP_AHEAD: duo_up_staged3 for k_up_rows alone (T <= MAXR3), launched as a programmatic dependent of the kernel
// before it on the stream (this station's band finish, which lets its dependents launch at its first instruction), and
// waiting for own_done (device memory) to hold the call's sequence before it reads c_own. It never calls
// griddepcontrol.wait: everything else it reads must be complete before that kernel is launched, but for s_own with
// s_own_done (k_up_land and k_up_flow, K31_LS_UP_WARM=3 / 4): a word as own_done, set once this station's shared rows are
// there
static int g_up_warm = 0;                  // K31_LS_UP_WARM: launches ahead run k_up_ahead (2: its ID form; 3: k_up_land; 4:
                                           // k_up_flow)
void duo_up_warm(int on) { g_up_warm = on; }
// K31_CARVEOUT: the share (%) of an SM's 256 KB that the receive's kernels ask to have as shared memory
int duo_up_carveout(int pct) {
  cudaError_t e = cudaSuccess;
  auto set = [&](auto kfn) {
    const cudaError_t r = cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    if (e == cudaSuccess) e = r;
  };
  set(k_up_staged); set(k_up_rows<false>); set(k_up_rows<true>); set(k_up_ahead<false>); set(k_up_ahead<true>);
  set(k_up_land<false, false, MAXT3>); set(k_up_land<false, true, MAXT3>); set(k_up_land<false, false, MAXR3>);
  set(k_up_land<true, false, MAXT3>); set(k_up_land<true, true, MAXT3>); set(k_up_land<false, true, MAXR3>);
  set(k_up_flow<false, MAXT3>); set(k_up_flow<true, MAXT3>); set(k_up_flow<false, MAXR3>); set(k_up_flow<true, MAXR3>);
  set(k_up_rows_n<false>); set(k_up_rows_n<true>); set(k_up_ahead_n<false>); set(k_up_ahead_n<true>);
  set(k_up_land_n<false, false, MAXT3>); set(k_up_land_n<false, true, MAXT3>); set(k_up_land_n<false, false, MAXR3>);
  set(k_up_land_n<true, false, MAXT3>); set(k_up_land_n<true, true, MAXT3>); set(k_up_land_n<false, true, MAXR3>);
  set(k_up_flow_n<false, MAXT3>); set(k_up_flow_n<true, MAXT3>); set(k_up_flow_n<false, MAXR3>); set(k_up_flow_n<true, MAXR3>);
  return (int)e;
}
static int g_up_evict = 0;                 // K31_LS_UP_EVICT: k_up_land's weights leave the L2 before anything else
void duo_up_evict(int on) { g_up_evict = on; }
static int g_up_trig = 0;                  // K31_LS_UP_TRIG: k_up_land's dependents may start when x is ready (0: after
void duo_up_trig(int on) { g_up_trig = on; }   // the product)

int duo_up_staged4(cudaStream_t st, const void *w, const float *scale, const void *c_own, const void *c_peer,
                   const void *s_own, const void *s_peer, const void *g, float eps, int T, int N, int K, uint64_t seq,
                   void *y, uint64_t *stamps, long long timeout_ns, int *status, const void *seq_ctr,
                   const void *my_cks, const void *owner_p, unsigned stamp_mask, int seq_col, const void *own_done,
                   const void *s_own_done) {
  if (T < 1 || T > MAXR3 || N % (16 * SPW) || K % 32 || K > 3584 || own_done == nullptr) return -1;
  const bool big = T > MAXT3;
  const int warm = big && g_up_warm < 3 ? 0 : g_up_warm;     // (more rows than k_up_ahead holds: k_up_rows itself)
  if (s_own_done != nullptr && warm != 3 && warm != 4) return -6;
  const bool flow = warm == 4;             // (c_own and c_peer: the two slots, in the chunks' layout)
  if (flow && K != FCH * FKB * 32) return -7;
  const size_t smem = flow ? flow_smem(K, big) : warm == 3 && big ? duo_up_rows_smem(K)
                    : warm ? duo_up_rows_smem_(K) + (size_t)K * 2 : duo_up_rows_smem(K);
  auto kfn = warm == 2 ? k_up_ahead<true> : warm ? k_up_ahead<false> : k_up_rows<false>;
  const CUtensorMap *tm = warm >= 3 && (K / 32) % BKL == 0 ? up_map(w, N, K) : nullptr;
  if (warm >= 3 && tm == nullptr) return -5;
  auto land = flow ? (big ? (g_up_trig ? k_up_flow<true, MAXR3> : k_up_flow<false, MAXR3>)
                          : (g_up_trig ? k_up_flow<true, MAXT3> : k_up_flow<false, MAXT3>))
              : big ? (g_up_trig ? k_up_land<false, true, MAXR3> : k_up_land<false, false, MAXR3>)
              : g_up_evict ? (g_up_trig ? k_up_land<true, true, MAXT3> : k_up_land<true, false, MAXT3>)
                           : (g_up_trig ? k_up_land<false, true, MAXT3> : k_up_land<false, false, MAXT3>);
  if ((tm ? cudaFuncSetAttribute(land, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)
          : cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)) != cudaSuccess)
    return -3;
  UpArgs a{(const uint4 *)w, scale, (const uint16_t *)c_own, (const uint8_t *)c_peer, (const uint16_t *)s_own,
           (const uint8_t *)s_peer, (const uint16_t *)g, eps, T, N, K, seq, (uint16_t *)y, nullptr, nullptr, stamps,
           timeout_ns, status, nullptr, (const uint64_t *)seq_ctr, (const unsigned long long *)my_cks, 0ull,
           (const unsigned long long *)owner_p, stamp_mask, seq_col, (const uint64_t *)own_done,
           (const uint64_t *)s_own_done};
  a.nofence = recv_nofence();
  a.yr = take_yr();
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3((N / 16 + NS3 - 1) / NS3, 1, 1);
  cfg.blockDim = dim3((NW3 + (flow ? 1 : 0)) * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  if (tm) {
    alignas(64) CUtensorMap t = *tm;
    return cudaLaunchKernelEx(&cfg, land, a, t) == cudaSuccess ? 0 : -4;
  }
  return cudaLaunchKernelEx(&cfg, kfn, a) == cudaSuccess ? 0 : -4;
}

int duo_up_args_n_size(void) { return (int)sizeof(UpArgsN); }

int duo_up_staged3_n(cudaStream_t st, const void *args, int nblocks) {
  if (args == nullptr) return -1;
  const UpArgsN a = *(const UpArgsN *)args;
  if (a.n_ranks < 2 || a.n_ranks > UP_MAX_PEERS + 1 || a.me < 0 || a.me >= a.n_ranks) return -1;
  if (a.T < 1 || a.T > MAXR3 || a.N % (16 * SPW) != 0 || a.K % 32 != 0 || a.K > 3584 || nblocks > 0) return -1;
  for (int p = 0; p < a.n_ranks - 1; p++)
    if (a.c_peers[p] == nullptr) return -1;
  if (a.s_peers[0] != nullptr) {
    for (int p = 1; p < a.n_ranks - 1; p++)
      if (a.s_peers[p] == nullptr) return -1;
  }
  const size_t smem = duo_up_rows_smem(a.K);
  if (cudaFuncSetAttribute(k_up_rows_n<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess ||
      cudaFuncSetAttribute(k_up_rows_n<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess)
    return -3;
  if (nblocks == -1) k_up_rows_n<true><<<(a.N / 16 + NS3 - 1) / NS3, NW3 * 32, smem, st>>>(a);
  else k_up_rows_n<false><<<(a.N / 16 + NS3 - 1) / NS3, NW3 * 32, smem, st>>>(a);
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

int duo_up_staged4_n(cudaStream_t st, const void *args) {
  if (args == nullptr) return -1;
  const UpArgsN a = *(const UpArgsN *)args;
  if (a.n_ranks < 2 || a.n_ranks > UP_MAX_PEERS + 1 || a.me < 0 || a.me >= a.n_ranks) return -1;
  if (a.T < 1 || a.T > MAXR3 || a.N % (16 * SPW) || a.K % 32 || a.K > 3584 || a.own_done == nullptr) return -1;
  for (int p = 0; p < a.n_ranks - 1; p++)
    if (a.c_peers[p] == nullptr) return -1;
  if (a.s_peers[0] != nullptr) {
    for (int p = 1; p < a.n_ranks - 1; p++)
      if (a.s_peers[p] == nullptr) return -1;
  }
  const bool big = a.T > MAXT3;
  const int warm = big && g_up_warm < 3 ? 0 : g_up_warm;
  if (a.s_own_done != nullptr && warm != 3 && warm != 4) return -6;
  const bool flow = warm == 4;
  if (flow && a.K != FCH * FKB * 32) return -7;
  const size_t smem = flow ? flow_smem(a.K, big) : warm == 3 && big ? duo_up_rows_smem(a.K)
                    : warm ? duo_up_rows_smem_(a.K) + (size_t)a.K * 2 : duo_up_rows_smem(a.K);
  auto kfn = warm == 2 ? k_up_ahead_n<true> : warm ? k_up_ahead_n<false> : k_up_rows_n<false>;
  const CUtensorMap *tm = warm >= 3 && (a.K / 32) % BKL == 0 ? up_map(a.w, a.N, a.K) : nullptr;
  if (warm >= 3 && tm == nullptr) return -5;
  auto land = flow ? (big ? (g_up_trig ? k_up_flow_n<true, MAXR3> : k_up_flow_n<false, MAXR3>)
                          : (g_up_trig ? k_up_flow_n<true, MAXT3> : k_up_flow_n<false, MAXT3>))
              : big ? (g_up_trig ? k_up_land_n<false, true, MAXR3> : k_up_land_n<false, false, MAXR3>)
              : g_up_evict ? (g_up_trig ? k_up_land_n<true, true, MAXT3> : k_up_land_n<true, false, MAXT3>)
                           : (g_up_trig ? k_up_land_n<false, true, MAXT3> : k_up_land_n<false, false, MAXT3>);
  if ((tm ? cudaFuncSetAttribute(land, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)
          : cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)) != cudaSuccess)
    return -3;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3((a.N / 16 + NS3 - 1) / NS3, 1, 1);
  cfg.blockDim = dim3((NW3 + (flow ? 1 : 0)) * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  if (tm) {
    alignas(64) CUtensorMap t = *tm;
    return cudaLaunchKernelEx(&cfg, land, a, t) == cudaSuccess ? 0 : -4;
  }
  return cudaLaunchKernelEx(&cfg, kfn, a) == cudaSuccess ? 0 : -4;
}

}  // extern "C"
