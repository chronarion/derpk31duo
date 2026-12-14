// The end of a decode batch's MoE layer for 9 - 24 rows in one kernel (K31_LS_MANY_UP; docs/many-rows.md):
//
//   y[t][n] = bf16( sh[t][n] + bf16(scale[n] * sum_k (q[n][k] - 128) * x[t][k]) )        (w8i.I8W.addto's rounding)
//   x = bf16( bf16(s * rinv) * g ),  rinv = rsqrt(sum_k s^2 / K + eps)                    (vLLM's rms_norm)
//   s = bf16(own + peer)  [T][3584]                                                      (duok.cu k_x_recv's sum)
//
// own: this station's routed partial; peer: the other station's, in its landing slot (one message of T rows, BF16, then
// the trailer {cks, cks, plan word, sequence}: the joint finish's lean send, lockstep.joint_send); sh: the shared
// experts' output, which y overwrites. The weight is the up-projection's int8 rows (w8i.quantize's packed codes, SPW 4).
//
// 76 pairs of SMs. A pair owns 5 or 6 strips of 16 output rows, each SM of a pair one half of the 3,584 inputs (56
// k-blocks: 7 chunks of 8). Before the message lands each SM copies its weights into a ring in shared memory, a chunk at a
// time (its strips' 8 k-blocks, 24 KB): all 7 up to 16 rows, 5 at 24 rows (the other 2 as the first ones are done), and
// this station's partial; it prefetches the norm's weight into its L1 and holds the shared rows and the scales of the
// outputs it ends in registers. When the trailer is there, nothing is read from global memory one piece after another:
// s for the SM's half of the inputs by rows (36 / G threads a row, each loading all its pieces of the peer's half at once),
// each row's sum of squares (a thread's pieces in order, then the row's threads in order) pushed into the other SM and
// added there (half 0's + half 1's), x as F16 into shared memory, then warp w takes k-block w of every chunk for all
// strips and tiles of 8 rows (mma.sync m16n8k16 on the int8 GEMV's fragments and decoding), the warps' sums added in order,
// the sums of the other SM's outputs pushed into it, the pair's halves added (half 0's + half 1's), the epilogue. Every sum
// in a fixed order: both stations compute the same bits.
//
// The wait (lane 0 of the last warp of each SM): duok.cu k_x_recv's rules: one time bound per forward (x_give_up, status
// [9] / [10]); a message that never comes counts in status [0] once, and the peer's partial is taken as zero; block 0
// compares the checksums of h (status [1], [7]) and the plan words' low 56 bits (status [2]) and keeps the first MoE
// layer's control byte (status [12 + (F & 3)]).
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <dlfcn.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

namespace upmany {

constexpr int H = 3584, KBN = H / 32, KH = KBN / 2;      // inputs; k-blocks; k-blocks of an SM's half
constexpr int BKW = 8, NCH = KH / BKW;                    // k-blocks a chunk (one per warp); chunks
constexpr int NW = BKW, NT = (NW + 1) * 32;               // the warps of the products, and one that copies and waits
constexpr int MAXS = 6, SPW = 4;                          // strips of a pair; strips of a packed group
constexpr int CHUNK_B = MAXS * BKW * 512;                 // a chunk of the ring: [strip][k-block][32 lanes][16 B]
constexpr int MAXT = 24, XP = KH * 32 + 8;                // rows; a row of x in shared memory, in F16 elements
constexpr int V8 = KH * 32 / 8;                           // 16-byte pieces of a row's half
constexpr int NP = 76;                                    // pairs
constexpr int SMEM_MAX = 227 * 1024;
static_assert(NCH * BKW == KH && V8 == 224, "chunks");

struct Args {                                             // k31_engine/upmany.py _Args has the same fields
  const uint8_t *peer;                                    // the landing slot: [T][3584] BF16, then the trailer
  const uint16_t *own;                                    // [T][3584] BF16
  const uint16_t *g;                                      // [3584] BF16, the norm's weight
  const float *scale;                                     // [N]
  uint16_t *y;                                            // [T][N] BF16: in the shared experts' output, out y
  const uint8_t *s_peer;                                  // null, or the peer's shared expert (K31_LS_MANY_HALF): its slot,
                                                          // [T][N] BF16 then a trailer with the same sequence word; the
                                                          // shared output is then bf16(y + s_peer) (recv_shared_many's)
  const unsigned long long *cks, *plan, *seq_ctr;         // this station's checksums of h (or null); its plan word; the forward
  unsigned *status;
  unsigned long long *stamps;                             // null, or [8] GPU ns (block 0): start, the first chunk there,
                                                          // the trailer, x there, products done, the end, s and the
                                                          // sums of squares done, the warps' sums done
  unsigned long long tag, timeout_ns;
  float eps;
  int T, N, R;                                            // R: chunks of the ring (set by upmany_launch)
};

constexpr int UPMANY_MAX_PEERS = 7;

struct ArgsN {                                            // k31_engine/upmany.py _ArgsN has the same fields
  const uint8_t *peers[UPMANY_MAX_PEERS];                 // peers[0..n_ranks-2]: landing slots (canonical rank order)
  const uint16_t *own;                                    // [T][3584] BF16
  const uint16_t *g;                                      // [3584] BF16, the norm's weight
  const float *scale;                                     // [N]
  uint16_t *y;                                            // [T][N] BF16: in shared output, out y
  const uint8_t *s_peers[UPMANY_MAX_PEERS];               // s_peers[0..n_ranks-2]: peer shared-half slots (s_peers[0]==nullptr: none)
  const unsigned long long *cks, *plan, *seq_ctr;
  unsigned *status;                                       // [12 + 4 * P]
  unsigned long long *stamps;
  unsigned long long tag, timeout_ns;
  float eps;
  int T, N, R;
  int n_ranks, me;                                        // n_ranks in 2..8, me in 0..n_ranks-1
};
static_assert(sizeof(ArgsN) == 224, "ArgsN: k31_engine/upmany.py _ArgsN has the same 224 bytes");

struct Small {
  uint64_t full[NCH], empty[NCH];
  float ssp[NT];                                          // a thread's part of its row's sum of squares (the sum by rows);
                                                          // UPMANY_RAW: then of its row's sum of x
  float ssx[2][MAXT];                                     // the rows' sums of squares of the pair's halves (half h's: SM h's)
  float xsx[2][MAXT];                                     // UPMANY_RAW: the rows' sums of x, by halves
  int ok, ok2;                                            // the partial's message came; the shared half's
};

DEV uint32_t su(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV float bf(uint32_t b) { return __uint_as_float(b << 16); }
DEV uint16_t f2bf(float f) {
  __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *(uint16_t *)&h;
}
DEV uint16_t f2h(float f) {
  __half h = __float2half_rn(f);
  return *(uint16_t *)&h;
}
DEV uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEV uint64_t ld_acq(const void *p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void dec_i8(uint32_t w, uint32_t *a) {                // 4 codes -> (b0, b2), (b1, b3) as f16x2, minus 128 (dense_i8.cu's)
  uint32_t h0, h1;
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h0) : "r"(w));
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h1) : "r"(w >> 8));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[0]) : "r"(h0), "r"(0x64806480u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[1]) : "r"(h1), "r"(0x64806480u));
}
// UPMANY_RAW: 4 codes -> (b0, b2), (b1, b3) as f16x2 of 1024 + code (one prmt a pair; the products subtract 1152 sum x)
DEV void dec_raw(uint32_t w, uint32_t *a) {
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a[0]) : "r"(w), "r"(0x64646464u), "r"(0x4240u));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a[1]) : "r"(w), "r"(0x64646464u), "r"(0x4341u));
}
// packed 16-bit arithmetic and conversions (one rounding each, as the scalar float32 steps they replace: a bfloat16 pair's
// sum or product rounded once; the conversions round once): 1 instruction a pair, not 2 - 6 scalar conversions
DEV uint32_t add_bf2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEV uint32_t mul_bf2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEV uint32_t cvt_bf2(float hi, float lo) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
DEV uint32_t cvt_h2(float hi, float lo) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
DEV void ldm4(uint32_t addr, uint32_t *d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr) : "memory");
}
DEV void mb_init(uint64_t *b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n)); }
DEV void mb_expect(uint64_t *b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
DEV void mb_arrive(uint64_t *b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory"); }
DEV void mb_wait(uint64_t *b, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               ::"r"(su(b)), "r"(ph) : "memory");
}
DEV void tma2d(const CUtensorMap *tm, void *dst, uint32_t c0, uint32_t c1, uint64_t *bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(su(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(su(bar)) : "memory");
}
DEV void cp16(void *dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory");
}
DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEV float peer_f32(const float *p, uint32_t rank) {       // the pair's other SM's shared memory
  uint32_t a;
  float v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(su(p)), "r"(rank));
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory");
  return v;
}
DEV void st_peer_f32(float *p, uint32_t rank, float v) {    // into the pair's other SM's shared memory
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(su(p)), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory");
}
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV void bar_all() {                                      // (a warp whose lane 0 waited alone joins it first)
  __syncwarp();
  asm volatile("bar.sync 1, %0;" ::"n"(NT) : "memory");
}
// duok.cu x_give_up: every 256 polls; 0 go on, 1 this wait's bound is over (the first of its forward), 2 another wait of
// the forward gave up
DEV int give_up(uint64_t t0, uint64_t timeout_ns, unsigned *status, unsigned F) {
  if (F != 0u) {
    if (*(const volatile unsigned *)(status + 9) == F) return 2;
    const uint64_t g = (uint64_t)*(const volatile unsigned *)(status + 10) * 1000000ull;
    if (g > timeout_ns) timeout_ns = g;
  }
  if (gtime() - t0 <= timeout_ns) return 0;
  return F != 0u && atomicExch(status + 9, F) == F ? 2 : 1;
}

template <int G>
__global__ void __launch_bounds__(NT, 1) k_up_many(const Args a, const __grid_constant__ CUtensorMap tm) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int NS = 36 / G, J = (V8 + NS - 1) / NS;     // the sum by rows: threads a row (18, 12); pieces a thread
  constexpr int PS = MAXS * G * 128, EJ = (PS + NT - 1) / NT;   // a warp's sums: [strip][tile][4 x 32]; a thread's outputs
  static_assert(NS * 8 * G == NT, "rows by threads");
  const int R = a.R, T = a.T, N = a.N;
  uint8_t *ring = sm;                                     // [R][MAXS][BKW][32][16 B]
  uint16_t *xs = (uint16_t *)(sm + (size_t)R * CHUNK_B);  // [8 G][XP]: own, then s (BF16), then x (F16)
  Small &q = *reinterpret_cast<Small *>(sm + (size_t)R * CHUNK_B + (size_t)8 * G * XP * 2);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int rank = blockIdx.x & 1, pr = blockIdx.x >> 1;
  const int s0 = (N / 16) * pr / NP, ns = (N / 16) * (pr + 1) / NP - s0;     // the pair's strips (5 or 6)
  const int kb0 = rank * KH;                              // this SM's k-blocks: kb0 .. kb0 + 55
  const int split = (ns + 1) / 2, l0 = rank ? split : 0, l1 = rank ? ns : split;   // this SM's strips of the epilogue
  const bool stp = a.stamps != nullptr && blockIdx.x == 0 && tid == 0;
  if (stp) a.stamps[0] = gtime();
  if (tid == 0) {
#pragma unroll 1
    for (int c = 0; c < NCH; c++) {
      mb_init(&q.full[c], 1);
      mb_init(&q.empty[c], NW);
    }
    q.ok = 1;
    q.ok2 = 1;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cluster_arrive_relaxed();                               // (its wait before the first store into the other SM)
  const uint64_t seq = a.tag + *(const volatile unsigned long long *)a.seq_ctr * 256ull;
  // chunk c into ring slot c % R: the strips' boxes of 8 k-blocks (512 B each)
  auto issue = [&](int c) {
    uint8_t *d = ring + (size_t)(c % R) * CHUNK_B;
    mb_expect(&q.full[c % R], (uint32_t)(ns * BKW * 512));
#pragma unroll 1
    for (int ls = 0; ls < ns; ls++) {
      const int sg = s0 + ls;
      tma2d(&tm, d + (size_t)ls * BKW * 512, (uint32_t)((sg % SPW) * 128), (uint32_t)((sg / SPW) * KBN + kb0 + c * BKW),
            &q.full[c % R]);
    }
  };
  const int first = R < NCH ? R : NCH;
  if (wid == NW && lane == 0) {
#pragma unroll 1
    for (int c = 0; c < first; c++) issue(c);
  }
  if (tid < KH * 64 / 128)                                // the norm's weight of this SM's half (3,584 B) into the L1
    asm volatile("prefetch.global.L1 [%0];" ::"l"(a.g + (size_t)kb0 * 32 + (size_t)tid * 64));
  // a thread's outputs of the epilogue: element i = tid + NT jj of the warps' sums
  auto out_of = [&](int jj, int &row, int &m) {           // true: one of this SM's outputs
    const int i = tid + NT * jj, ls = i / (G * 128), t = i / 128 % G, e = i / 32 % 4, l = i % 32;
    row = (s0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    m = 8 * t + (l % 4) * 2 + (e & 1);
    return i < PS && ls >= l0 && ls < l1 && m < T;
  };
  pdl_wait();                                             // (own and sh: kernels before this one wrote them)
  uint32_t yv[EJ];                                        // the shared rows and the scales of this SM's outputs
  float sc[EJ];
#pragma unroll
  for (int jj = 0; jj < EJ; jj++) {
    int row, m;
    const bool mine = out_of(jj, row, m);
    yv[jj] = mine ? (uint32_t)a.y[(size_t)m * N + row] : 0u;
    sc[jj] = mine ? a.scale[row] : 0.f;
  }
  // this station's half of own into xs (rows past T: zeros)
#pragma unroll 1
  for (int i = tid; i < 8 * G * V8; i += NT) {
    const int t = i / V8, k8 = i - t * V8;
    uint16_t *d = xs + (size_t)t * XP + k8 * 8;
    if (t < T) cp16(d, a.own + (size_t)t * H + (size_t)kb0 * 32 + (size_t)k8 * 8);
    else *(uint4 *)d = make_uint4(0u, 0u, 0u, 0u);
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
  const unsigned F = (unsigned)((seq >> 8) & 0x7fffffffull);
  // a message's trailer (the NIC writes it): 1 it came, 0 it did not (its bound is over, or another wait's of the forward)
  auto wait_for = [&](const uint8_t *tr) {
    const uint64_t t0 = gtime();
    unsigned sp = 0u;
    while (ld_acq(tr + 24) != seq) {
      if ((++sp & 255u) != 0u) continue;
      const int g = give_up(t0, a.timeout_ns, a.status, F);
      if (g == 0) continue;
      if (g == 1) {                                       // [0] timeouts; [5] / [6] the sequence expected / found
        atomicAdd(a.status, 1u);
        atomicExch(a.status + 5, (unsigned)seq);
        atomicExch(a.status + 6, (unsigned)ld_acq(tr + 24));
      }
      return 0;
    }
    __threadfence_system();                               // the payload's reads after the trailer's, at system scope
    return 1;
  };
  if (wid == NW && lane == 0) {                           // the partial's message
    const uint8_t *tr = a.peer + (size_t)T * H * 2;
    const int ok = wait_for(tr);
    if (ok && blockIdx.x == 0) {
      const volatile unsigned long long *pt = (const volatile unsigned long long *)tr;
      if (a.cks != nullptr && (pt[0] != a.cks[0] || pt[1] != a.cks[1])) {
        atomicAdd(a.status + 1, 1u);
        atomicCAS(a.status + 7, 0u, (unsigned)seq);
      }
      if (((pt[2] ^ *(const volatile unsigned long long *)a.plan) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1u);
      if (F != 0u && (seq & 127ull) == 1ull)              // (the first MoE layer's: its control byte)
        *(volatile unsigned *)(a.status + 12 + (F & 3u)) = ((F & 0xffffffu) << 8) | (unsigned)(pt[2] >> 56);
    }
    q.ok = ok;
    if (a.stamps != nullptr && blockIdx.x == 0) a.stamps[2] = gtime();       // (this lane's: not thread 0)
  }
  bar_all();                                              // (own in xs; the trailer there or given up)
  const bool got = *(volatile int *)&q.ok != 0;
  // s = bf16(own + peer) in place, by rows: row r, pieces u, u + NS, ... (all of the peer's loaded at once), and the
  // thread's part of the row's sum of squares, in its pieces' order
  const int r = tid / NS, u = tid - r * NS;
  const bool live = r < T;
  {
    float ss = 0.f;
    if (live) {
      const uint4 *pp = (const uint4 *)(a.peer + ((size_t)r * H + (size_t)kb0 * 32) * 2);
      uint4 p[J];
#pragma unroll
      for (int j = 0; j < J; j++) {
        const int k8 = u + NS * j;
        p[j] = got && k8 < V8 ? __ldcg(pp + k8) : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int j = 0; j < J; j++) {
        const int k8 = u + NS * j;
        if (k8 < V8) {
          uint4 *px = (uint4 *)(xs + (size_t)r * XP + k8 * 8);
          const uint4 o = *px;
          const uint32_t o4[4] = {o.x, o.y, o.z, o.w}, p4[4] = {p[j].x, p[j].y, p[j].z, p[j].w};
          uint32_t r4[4];
#pragma unroll
          for (int h = 0; h < 4; h++) {                 // bf16(own + peer), a pair at a time
            r4[h] = add_bf2(o4[h], p4[h]);
            const float lo = bf(r4[h] & 0xffffu), hi = bf(r4[h] >> 16);
            ss = __fmaf_rn(lo, lo, ss);
            ss = __fmaf_rn(hi, hi, ss);
          }
          *px = make_uint4(r4[0], r4[1], r4[2], r4[3]);
        }
      }
    }
    q.ssp[tid] = ss;
  }
  if (stp) a.stamps[6] = gtime();
  bar_all();
  cluster_wait();                                         // (the other SM has started: its shared memory may be written)
  if (tid < T) {                                          // row tid's half: its threads' parts in order, into both SMs
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < NS; k++) v += q.ssp[tid * NS + k];
    q.ssx[rank][tid] = v;
    st_peer_f32(&q.ssx[rank][tid], (uint32_t)(rank ^ 1), v);
  }
  uint4 gw[J];                                            // the norm's weight of the thread's pieces (from the L1)
  if (live) {
    const uint4 *gp = (const uint4 *)(a.g + (size_t)kb0 * 32);
#pragma unroll
    for (int j = 0; j < J; j++) {
      const int k8 = u + NS * j;
      gw[j] = k8 < V8 ? __ldca(gp + k8) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  cluster_sync();                                         // (both halves' sums there)
  // x = bf16(bf16(s * rinv) * g) as F16, the thread's own pieces (UPMANY_RAW: and their sum, in order)
  [[maybe_unused]] float xp = 0.f;
  if (live) {
    const float ri = rsqrtf(__fadd_rn(q.ssx[0][r], q.ssx[1][r]) / (float)H + a.eps);
#pragma unroll
    for (int j = 0; j < J; j++) {
      const int k8 = u + NS * j;
      if (k8 < V8) {
        uint4 *px = (uint4 *)(xs + (size_t)r * XP + k8 * 8);
        const uint4 sv = *px;
        const uint32_t s4[4] = {sv.x, sv.y, sv.z, sv.w}, g4[4] = {gw[j].x, gw[j].y, gw[j].z, gw[j].w};
        uint32_t r4[4];
#pragma unroll
        for (int h = 0; h < 4; h++) {                   // a pair: bf16(s rinv), bf16(that g), F16
          const uint32_t t = cvt_bf2(__fmul_rn(bf(s4[h] >> 16), ri), __fmul_rn(bf(s4[h] & 0xffffu), ri));
          const uint32_t u = mul_bf2(t, g4[h]);
          const float lo = bf(u & 0xffffu), hi = bf(u >> 16);
          r4[h] = cvt_h2(hi, lo);
#ifdef UPMANY_RAW
          xp = __fadd_rn(__fadd_rn(xp, lo), hi);      // (each its F16 value but under 2^-17 in magnitude)
#endif
        }
        *px = make_uint4(r4[0], r4[1], r4[2], r4[3]);
      }
    }
  }
#ifdef UPMANY_RAW
  q.ssp[tid] = xp;                                        // (the sums of squares' parts were read before the pair's barrier)
#endif
  bar_all();
  if (stp) a.stamps[3] = gtime();
  float c[MAXS][G][4];
#pragma unroll
  for (int ls = 0; ls < MAXS; ls++)
#pragma unroll
    for (int t = 0; t < G; t++) c[ls][t][0] = c[ls][t][1] = c[ls][t][2] = c[ls][t][3] = 0.f;
  if (wid < NW) {                                         // ------------------------------------------- the products
    const uint32_t xb = su(xs) + (uint32_t)(((lane & 7) * XP + (lane >> 3) * 8) * 2);
#pragma unroll 1
    for (int ch = 0; ch < NCH; ch++) {
      const int slot = ch % R, kk = ch * BKW + wid;       // this warp's k-block of the SM's half
      mb_wait(&q.full[slot], (uint32_t)((ch / R) & 1));
      if (stp && ch == 0) a.stamps[1] = gtime();
      uint32_t b[G][4];
#pragma unroll
      for (int t = 0; t < G; t++) ldm4(xb + (uint32_t)((8 * t * XP + kk * 32) * 2), b[t]);
      const uint4 *wq = (const uint4 *)(ring + (size_t)slot * CHUNK_B) + wid * 32 + lane;
#pragma unroll
      for (int ls = 0; ls < MAXS; ls++) {
        if (ls < ns) {
          const uint4 w4 = wq[ls * BKW * 32];
          uint32_t aa[4];
#ifdef UPMANY_RAW
          dec_raw(w4.x, aa);
          dec_raw(w4.y, aa + 2);
#else
          dec_i8(w4.x, aa);
          dec_i8(w4.y, aa + 2);
#endif
#pragma unroll
          for (int t = 0; t < G; t++) mma16816(c[ls][t], aa, b[t][0], b[t][1]);
#ifdef UPMANY_RAW
          dec_raw(w4.z, aa);
          dec_raw(w4.w, aa + 2);
#else
          dec_i8(w4.z, aa);
          dec_i8(w4.w, aa + 2);
#endif
#pragma unroll
          for (int t = 0; t < G; t++) mma16816(c[ls][t], aa, b[t][2], b[t][3]);
        }
      }
      __syncwarp();
      if (lane == 0) mb_arrive(&q.empty[slot]);
    }
  } else {
#ifdef UPMANY_RAW
    if (lane < T) {                                       // row lane's sum of x: its threads' parts in order, into both SMs
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < NS; k++) v += q.ssp[lane * NS + k];
      q.xsx[rank][lane] = v;
      st_peer_f32(&q.xsx[rank][lane], (uint32_t)(rank ^ 1), v);
    }
    __syncwarp();
#endif
    if (lane == 0) {                                      // the chunks past the ring, as its slots are left
#pragma unroll 1
      for (int ch = first; ch < NCH; ch++) {
        mb_wait(&q.empty[ch % R], (uint32_t)((ch / R - 1) & 1));
        issue(ch);
      }
      if (a.s_peer != nullptr) q.ok2 = wait_for(a.s_peer + (size_t)T * N * 2);   // the peer's shared half
    }
  }
  __syncwarp();
  pdl_launch();
  __syncthreads();                                        // (the ring is dead here: the sums overlay it)
  if (stp) a.stamps[4] = gtime();
  const bool got2 = a.s_peer != nullptr && *(volatile int *)&q.ok2 != 0;
  uint32_t sp[EJ];                                        // the peer's shared half at this SM's outputs, loaded now
#pragma unroll
  for (int jj = 0; jj < EJ; jj++) {
    int row, m;
    const bool mine = out_of(jj, row, m);
    sp[jj] = got2 && mine ? (uint32_t)__ldcg((const unsigned short *)(a.s_peer) + (size_t)m * N + row) : 0u;
  }
  // the warps' sums in warp order; then the other SM's outputs' sums pushed into it (over red, once both SMs read theirs)
  float *red = (float *)ring, *pushed = red;
  if (wid < NW) {
#pragma unroll
    for (int ls = 0; ls < MAXS; ls++)
#pragma unroll
      for (int t = 0; t < G; t++)
#pragma unroll
        for (int e = 0; e < 4; e++) red[wid * PS + (ls * G + t) * 128 + e * 32 + lane] = c[ls][t][e];
  }
  __syncthreads();
  float v[EJ];
#pragma unroll
  for (int jj = 0; jj < EJ; jj++) {
    const int i = tid + NT * jj;
    float x = 0.f;
    if (i < PS) {
#pragma unroll
      for (int w = 0; w < NW; w++) x += red[w * PS + i];
    }
    v[jj] = x;
  }
  if (stp) a.stamps[7] = gtime();
  cluster_sync();                                         // (both SMs' red read: free for the pushes)
#pragma unroll
  for (int jj = 0; jj < EJ; jj++) {
    const int i = tid + NT * jj, ls = i / (G * 128), t = i / 128 % G, e = i / 32 % 4, l = i % 32;
    const int m = 8 * t + (l % 4) * 2 + (e & 1);
    if (i < PS && ls < ns && (ls < l0 || ls >= l1) && m < T) st_peer_f32(pushed + i, (uint32_t)(rank ^ 1), v[jj]);
  }
  cluster_sync();                                         // (the pushes there)
#pragma unroll
  for (int jj = 0; jj < EJ; jj++) {
    int row, m;
    if (!out_of(jj, row, m)) continue;
    const int i = tid + NT * jj;
    const float o = pushed[i], v0 = rank == 0 ? v[jj] : o, v1 = rank == 1 ? v[jj] : o;
#ifdef UPMANY_RAW
    const float tot = __fsub_rn(__fadd_rn(v0, v1), __fmul_rn(1152.f, __fadd_rn(q.xsx[0][m], q.xsx[1][m])));
#else
    const float tot = __fadd_rn(v0, v1);
#endif
    const float up = bf(f2bf(__fmul_rn(tot, sc[jj])));
    float sh = bf(yv[jj]);
    if (got2) sh = bf(f2bf(__fadd_rn(sh, bf(sp[jj]))));
    a.y[(size_t)m * N + row] = f2bf(__fadd_rn(sh, up));
  }
  if (stp) a.stamps[5] = gtime();
}

// Multi-peer k_up_many (N = 2 .. 8; docs/nway-reduction.md): zero extra SMEM, waits for all N - 1 peers' trailers
// in round-robin, writes per-peer control bytes to status[12 + 4 * p + (F & 3)], and reduces all N routed partials
// in strict global rank order 0 -> 1 -> ... -> N - 1 using explicit FP32 __fadd_rn + single BF16 round.
template <int G>
__global__ void __launch_bounds__(NT, 1) k_up_many_n(const ArgsN a, const __grid_constant__ CUtensorMap tm) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int NS = 36 / G, J = (V8 + NS - 1) / NS;
  constexpr int PS = MAXS * G * 128, EJ = (PS + NT - 1) / NT;
  static_assert(NS * 8 * G == NT, "rows by threads");
  const int R = a.R, T = a.T, N = a.N;
  const int nr = a.n_ranks, np = nr - 1, me = a.me;
  uint8_t *ring = sm;
  uint16_t *xs = (uint16_t *)(sm + (size_t)R * CHUNK_B);
  Small &q = *reinterpret_cast<Small *>(sm + (size_t)R * CHUNK_B + (size_t)8 * G * XP * 2);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int rank = blockIdx.x & 1, pr = blockIdx.x >> 1;
  const int s0 = (N / 16) * pr / NP, ns = (N / 16) * (pr + 1) / NP - s0;
  const int kb0 = rank * KH;
  const int split = (ns + 1) / 2, l0 = rank ? split : 0, l1 = rank ? ns : split;
  const bool stp = a.stamps != nullptr && blockIdx.x == 0 && tid == 0;
  if (stp) a.stamps[0] = gtime();
  if (tid == 0) {
#pragma unroll 1
    for (int c = 0; c < NCH; c++) {
      mb_init(&q.full[c], 1);
      mb_init(&q.empty[c], NW);
    }
    q.ok = 0;
    q.ok2 = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cluster_arrive_relaxed();
  const uint64_t seq = a.tag + *(const volatile unsigned long long *)a.seq_ctr * 256ull;
  auto issue = [&](int c) {
    uint8_t *d = ring + (size_t)(c % R) * CHUNK_B;
    mb_expect(&q.full[c % R], (uint32_t)(ns * BKW * 512));
#pragma unroll 1
    for (int ls = 0; ls < ns; ls++) {
      const int sg = s0 + ls;
      tma2d(&tm, d + (size_t)ls * BKW * 512, (uint32_t)((sg % SPW) * 128), (uint32_t)((sg / SPW) * KBN + kb0 + c * BKW),
            &q.full[c % R]);
    }
  };
  const int first = R < NCH ? R : NCH;
  if (wid == NW && lane == 0) {
#pragma unroll 1
    for (int c = 0; c < first; c++) issue(c);
  }
  if (tid < KH * 64 / 128)
    asm volatile("prefetch.global.L1 [%0];" ::"l"(a.g + (size_t)kb0 * 32 + (size_t)tid * 64));
  auto out_of = [&](int jj, int &row, int &m) {
    const int i = tid + NT * jj, ls = i / (G * 128), t = i / 128 % G, e = i / 32 % 4, l = i % 32;
    row = (s0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    m = 8 * t + (l % 4) * 2 + (e & 1);
    return i < PS && ls >= l0 && ls < l1 && m < T;
  };
  pdl_wait();
  uint32_t yv[EJ];
  float sc[EJ];
#pragma unroll
  for (int jj = 0; jj < EJ; jj++) {
    int row, m;
    const bool mine = out_of(jj, row, m);
    yv[jj] = mine ? (uint32_t)a.y[(size_t)m * N + row] : 0u;
    sc[jj] = mine ? a.scale[row] : 0.f;
  }
#pragma unroll 1
  for (int i = tid; i < 8 * G * V8; i += NT) {
    const int t = i / V8, k8 = i - t * V8;
    uint16_t *d = xs + (size_t)t * XP + k8 * 8;
    if (t < T) cp16(d, a.own + (size_t)t * H + (size_t)kb0 * 32 + (size_t)k8 * 8);
    else *(uint4 *)d = make_uint4(0u, 0u, 0u, 0u);
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
  const unsigned F = (unsigned)((seq >> 8) & 0x7fffffffull);
  if (wid == NW && lane == 0) {
    const uint64_t t0 = gtime();
    unsigned sp = 0u;
    unsigned pending = (1u << np) - 1u;
    unsigned got_mask = 0u;
    while (pending != 0u) {
      for (int p = 0; p < np; p++) {
        if (!(pending & (1u << p))) continue;
        const uint8_t *tr = a.peers[p] + (size_t)T * H * 2;
        if (ld_acq(tr + 24) == seq) {
          got_mask |= (1u << p);
          pending &= ~(1u << p);
        }
      }
      if (pending == 0u) break;
      if ((++sp & 255u) != 0u) continue;
      const int g = give_up(t0, a.timeout_ns, a.status, F);
      if (g == 0) continue;
      if (g == 1) {
        int mp = 0;
        while (mp < np && !(pending & (1u << mp))) mp++;
        const uint8_t *tr = a.peers[mp] + (size_t)T * H * 2;
        atomicAdd(a.status, 1u);
        atomicExch(a.status + 5, (unsigned)seq);
        atomicExch(a.status + 6, (unsigned)ld_acq(tr + 24));
      }
      break;
    }
    __threadfence_system();
    if (blockIdx.x == 0) {
      const unsigned long long my_plan = *(const volatile unsigned long long *)a.plan;
      for (int p = 0; p < np; p++) {
        if (!(got_mask & (1u << p))) continue;
        const volatile unsigned long long *pt = (const volatile unsigned long long *)(a.peers[p] + (size_t)T * H * 2);
        if (a.cks != nullptr && (pt[0] != a.cks[0] || pt[1] != a.cks[1])) {
          atomicAdd(a.status + 1, 1u);
          atomicCAS(a.status + 7, 0u, (unsigned)seq);
        }
        if (((pt[2] ^ my_plan) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1u);
        if (F != 0u && (seq & 127ull) == 1ull)
          *(volatile unsigned *)(a.status + 12 + 4 * p + (F & 3u)) =
              ((F & 0xffffffu) << 8) | (unsigned)(pt[2] >> 56);
      }
    }
    q.ok = (int)got_mask;
    if (a.stamps != nullptr && blockIdx.x == 0) a.stamps[2] = gtime();
  }
  bar_all();
  const unsigned ok_mask = (unsigned)*(volatile int *)&q.ok;
  const int r = tid / NS, u = tid - r * NS;
  const bool live = r < T;
  {
    float ss = 0.f;
    if (live) {
#pragma unroll
      for (int j = 0; j < J; j++) {
        const int k8 = u + NS * j;
        if (k8 < V8) {
          uint4 *px = (uint4 *)(xs + (size_t)r * XP + k8 * 8);
          const uint4 o = *px;
          float acc_lo[4] = {}, acc_hi[4] = {};
          for (int rk = 0; rk < nr; rk++) {
            uint4 v;
            if (rk == me) {
              v = o;
            } else {
              const int p = rk < me ? rk : rk - 1;
              const uint4 *pp = (const uint4 *)(a.peers[p] + ((size_t)r * H + (size_t)kb0 * 32) * 2);
              v = (ok_mask & (1u << p)) ? __ldcg(pp + k8) : make_uint4(0u, 0u, 0u, 0u);
            }
            const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int h = 0; h < 4; h++) {
              const float lo = bf(w4[h] & 0xffffu), hi = bf(w4[h] >> 16);
              if (rk == 0) {
                acc_lo[h] = lo;
                acc_hi[h] = hi;
              } else {
                acc_lo[h] = __fadd_rn(acc_lo[h], lo);
                acc_hi[h] = __fadd_rn(acc_hi[h], hi);
              }
            }
          }
          uint32_t r4[4];
#pragma unroll
          for (int h = 0; h < 4; h++) {
            const uint16_t blo = f2bf(acc_lo[h]), bhi = f2bf(acc_hi[h]);
            r4[h] = (uint32_t)blo | ((uint32_t)bhi << 16);
            const float lo = bf(blo), hi = bf(bhi);
            ss = __fmaf_rn(lo, lo, ss);
            ss = __fmaf_rn(hi, hi, ss);
          }
          *px = make_uint4(r4[0], r4[1], r4[2], r4[3]);
        }
      }
    }
    q.ssp[tid] = ss;
  }
  if (stp) a.stamps[6] = gtime();
  bar_all();
  cluster_wait();
  if (tid < T) {
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < NS; k++) v += q.ssp[tid * NS + k];
    q.ssx[rank][tid] = v;
    st_peer_f32(&q.ssx[rank][tid], (uint32_t)(rank ^ 1), v);
  }
  uint4 gw[J];
  if (live) {
    const uint4 *gp = (const uint4 *)(a.g + (size_t)kb0 * 32);
#pragma unroll
    for (int j = 0; j < J; j++) {
      const int k8 = u + NS * j;
      gw[j] = k8 < V8 ? __ldca(gp + k8) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  cluster_sync();
  [[maybe_unused]] float xp = 0.f;
  if (live) {
    const float ri = rsqrtf(__fadd_rn(q.ssx[0][r], q.ssx[1][r]) / (float)H + a.eps);
#pragma unroll
    for (int j = 0; j < J; j++) {
      const int k8 = u + NS * j;
      if (k8 < V8) {
        uint4 *px = (uint4 *)(xs + (size_t)r * XP + k8 * 8);
        const uint4 sv = *px;
        const uint32_t s4[4] = {sv.x, sv.y, sv.z, sv.w}, g4[4] = {gw[j].x, gw[j].y, gw[j].z, gw[j].w};
        uint32_t r4[4];
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const uint32_t t = cvt_bf2(__fmul_rn(bf(s4[h] >> 16), ri), __fmul_rn(bf(s4[h] & 0xffffu), ri));
          const uint32_t u = mul_bf2(t, g4[h]);
          const float lo = bf(u & 0xffffu), hi = bf(u >> 16);
          r4[h] = cvt_h2(hi, lo);
#ifdef UPMANY_RAW
          xp = __fadd_rn(__fadd_rn(xp, lo), hi);
#endif
        }
        *px = make_uint4(r4[0], r4[1], r4[2], r4[3]);
      }
    }
  }
#ifdef UPMANY_RAW
  q.ssp[tid] = xp;
#endif
  bar_all();
  if (stp) a.stamps[3] = gtime();
  float c[MAXS][G][4];
#pragma unroll
  for (int ls = 0; ls < MAXS; ls++)
#pragma unroll
    for (int t = 0; t < G; t++) c[ls][t][0] = c[ls][t][1] = c[ls][t][2] = c[ls][t][3] = 0.f;
  if (wid < NW) {
    const uint32_t xb = su(xs) + (uint32_t)(((lane & 7) * XP + (lane >> 3) * 8) * 2);
#pragma unroll 1
    for (int ch = 0; ch < NCH; ch++) {
      const int slot = ch % R, kk = ch * BKW + wid;
      mb_wait(&q.full[slot], (uint32_t)((ch / R) & 1));
      if (stp && ch == 0) a.stamps[1] = gtime();
      uint32_t b[G][4];
#pragma unroll
      for (int t = 0; t < G; t++) ldm4(xb + (uint32_t)((8 * t * XP + kk * 32) * 2), b[t]);
      const uint4 *wq = (const uint4 *)(ring + (size_t)slot * CHUNK_B) + wid * 32 + lane;
#pragma unroll
      for (int ls = 0; ls < MAXS; ls++) {
        if (ls < ns) {
          const uint4 w4 = wq[ls * BKW * 32];
          uint32_t aa[4];
#ifdef UPMANY_RAW
          dec_raw(w4.x, aa);
          dec_raw(w4.y, aa + 2);
#else
          dec_i8(w4.x, aa);
          dec_i8(w4.y, aa + 2);
#endif
#pragma unroll
          for (int t = 0; t < G; t++) mma16816(c[ls][t], aa, b[t][0], b[t][1]);
#ifdef UPMANY_RAW
          dec_raw(w4.z, aa);
          dec_raw(w4.w, aa + 2);
#else
          dec_i8(w4.z, aa);
          dec_i8(w4.w, aa + 2);
#endif
#pragma unroll
          for (int t = 0; t < G; t++) mma16816(c[ls][t], aa, b[t][2], b[t][3]);
        }
      }
      __syncwarp();
      if (lane == 0) mb_arrive(&q.empty[slot]);
    }
  } else {
#ifdef UPMANY_RAW
    if (lane < T) {
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < NS; k++) v += q.ssp[lane * NS + k];
      q.xsx[rank][lane] = v;
      st_peer_f32(&q.xsx[rank][lane], (uint32_t)(rank ^ 1), v);
    }
    __syncwarp();
#endif
    if (lane == 0) {
#pragma unroll 1
      for (int ch = first; ch < NCH; ch++) {
        mb_wait(&q.empty[ch % R], (uint32_t)((ch / R - 1) & 1));
        issue(ch);
      }
      if (a.s_peers[0] != nullptr) {
        const uint64_t t0 = gtime();
        unsigned sp = 0u;
        unsigned pending = (1u << np) - 1u;
        unsigned got_mask = 0u;
        while (pending != 0u) {
          for (int p = 0; p < np; p++) {
            if (!(pending & (1u << p))) continue;
            const uint8_t *tr = a.s_peers[p] + (size_t)T * N * 2;
            if (ld_acq(tr + 24) == seq) {
              got_mask |= (1u << p);
              pending &= ~(1u << p);
            }
          }
          if (pending == 0u) break;
          if ((++sp & 255u) != 0u) continue;
          const int g = give_up(t0, a.timeout_ns, a.status, F);
          if (g == 0) continue;
          if (g == 1) {
            int mp = 0;
            while (mp < np && !(pending & (1u << mp))) mp++;
            const uint8_t *tr = a.s_peers[mp] + (size_t)T * N * 2;
            atomicAdd(a.status, 1u);
            atomicExch(a.status + 5, (unsigned)seq);
            atomicExch(a.status + 6, (unsigned)ld_acq(tr + 24));
          }
          break;
        }
        __threadfence_system();
        q.ok2 = (int)got_mask;
      }
    }
  }
  __syncwarp();
  pdl_launch();
  __syncthreads();
  if (stp) a.stamps[4] = gtime();
  if (a.s_peers[0] != nullptr) {
    const unsigned s_mask = (unsigned)*(volatile int *)&q.ok2;
#pragma unroll
    for (int jj = 0; jj < EJ; jj++) {
      int row, m;
      if (!out_of(jj, row, m)) continue;
      float acc = 0.f;
      for (int rk = 0; rk < nr; rk++) {
        float vr;
        if (rk == me) {
          vr = bf(yv[jj]);
        } else {
          const int p = rk < me ? rk : rk - 1;
          vr = (s_mask & (1u << p))
                   ? bf((uint32_t)__ldcg((const unsigned short *)(a.s_peers[p]) + (size_t)m * N + row))
                   : 0.f;
        }
        acc = (rk == 0) ? vr : __fadd_rn(acc, vr);
      }
      yv[jj] = (uint32_t)f2bf(acc);
    }
  }
  float *red = (float *)ring, *pushed = red;
  if (wid < NW) {
#pragma unroll
    for (int ls = 0; ls < MAXS; ls++)
#pragma unroll
      for (int t = 0; t < G; t++)
#pragma unroll
        for (int e = 0; e < 4; e++) red[wid * PS + (ls * G + t) * 128 + e * 32 + lane] = c[ls][t][e];
  }
  __syncthreads();
  float v[EJ];
#pragma unroll
  for (int jj = 0; jj < EJ; jj++) {
    const int i = tid + NT * jj;
    float x = 0.f;
    if (i < PS) {
#pragma unroll
      for (int w = 0; w < NW; w++) x += red[w * PS + i];
    }
    v[jj] = x;
  }
  if (stp) a.stamps[7] = gtime();
  cluster_sync();
#pragma unroll
  for (int jj = 0; jj < EJ; jj++) {
    const int i = tid + NT * jj, ls = i / (G * 128), t = i / 128 % G, e = i / 32 % 4, l = i % 32;
    const int m = 8 * t + (l % 4) * 2 + (e & 1);
    if (i < PS && ls < ns && (ls < l0 || ls >= l1) && m < T) st_peer_f32(pushed + i, (uint32_t)(rank ^ 1), v[jj]);
  }
  cluster_sync();
#pragma unroll
  for (int jj = 0; jj < EJ; jj++) {
    int row, m;
    if (!out_of(jj, row, m)) continue;
    const int i = tid + NT * jj;
    const float o = pushed[i], v0 = rank == 0 ? v[jj] : o, v1 = rank == 1 ? v[jj] : o;
#ifdef UPMANY_RAW
    const float tot = __fsub_rn(__fadd_rn(v0, v1), __fmul_rn(1152.f, __fadd_rn(q.xsx[0][m], q.xsx[1][m])));
#else
    const float tot = __fadd_rn(v0, v1);
#endif
    const float up = bf(f2bf(__fmul_rn(tot, sc[jj])));
    const float sh = bf(yv[jj]);
    a.y[(size_t)m * N + row] = f2bf(__fadd_rn(sh, up));
  }
  if (stp) a.stamps[5] = gtime();
}

}  // namespace upmany

using namespace upmany;

extern "C" {

int upmany_args_size(void) { return (int)sizeof(Args); }

int upmany_ring(int T) {                                  // chunks of the ring at T rows
  const int G = (T + 7) / 8;
  const long long free_b = (long long)SMEM_MAX - (long long)8 * G * XP * 2 - (long long)sizeof(Small) - 1024;
  const long long r = free_b / CHUNK_B;
  return (int)(r < NCH ? r : NCH);
}

long long upmany_smem(int T) {
  const int G = (T + 7) / 8;
  return (long long)upmany_ring(T) * CHUNK_B + (long long)8 * G * XP * 2 + (long long)sizeof(Small);
}

// the weights' tensor map (128 bytes into `tm`): packed codes [N / 64][K / 32][4 strips][512 B] as a 2-D tensor of FP32
// rows of 512 elements, boxes of one strip by 8 k-blocks (i8rows.cu's, other boxes)
int upmany_map(void *tm, const void *w, int N, int K) {
  typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                            const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static enc_t enc = [] {
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return h ? (enc_t)dlsym(h, "cuTensorMapEncodeTiled") : (enc_t) nullptr;
  }();
  if (!enc) return -1;
  if (K != H || N % 64) return -2;
  const cuuint64_t dims[2] = {512, (cuuint64_t)(N / (16 * SPW)) * (cuuint64_t)(K / 32)}, strides[1] = {2048};
  const cuuint32_t box[2] = {128, (cuuint32_t)BKW}, one[2] = {1, 1};
  alignas(64) CUtensorMap t;
  const CUresult e = enc(&t, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<void *>(w), dims, strides, box, one,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (e != CUDA_SUCCESS) return (int)e;
  *(CUtensorMap *)tm = t;
  return 0;
}

// y [T][N] = sh + up(norm(own + peer)) for 9 - 24 rows (N 7,168: 448 strips over 76 pairs); args: an Args (R is set here)
int upmany_launch(void *stream, const void *args, const void *tm, int pdl) {
  Args a = *(const Args *)args;
  if (a.T < 9 || a.T > MAXT || a.N != 7168 || a.seq_ctr == nullptr || a.plan == nullptr || a.status == nullptr) return -1;
  a.R = upmany_ring(a.T);
  if (a.R < 4) return -2;                                 // (the epilogue's sums overlay four chunks of the ring)
  const int smem = (int)upmany_smem(a.T);
  auto go = [&](auto kernel) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim = {2, 1, 1};
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = dim3(2 * NP);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = (cudaStream_t)stream;
    cfg.attrs = at;
    cfg.numAttrs = pdl ? 2 : 1;
    alignas(64) CUtensorMap t = *(const CUtensorMap *)tm;
    return (int)cudaLaunchKernelEx(&cfg, kernel, a, t);
  };
  return a.T <= 16 ? go(k_up_many<2>) : go(k_up_many<3>);
}

int upmany_args_n_size(void) { return (int)sizeof(ArgsN); }

int upmany_launch_n(void *stream, const void *args, const void *tm, int pdl) {
  if (args == nullptr) return -1;
  ArgsN a = *(const ArgsN *)args;
  if (a.n_ranks < 2 || a.n_ranks > UPMANY_MAX_PEERS + 1 || a.me < 0 || a.me >= a.n_ranks) return -1;
  if (a.T < 9 || a.T > MAXT || a.N != 7168 || a.seq_ctr == nullptr || a.plan == nullptr || a.status == nullptr) return -1;
  for (int p = 0; p < a.n_ranks - 1; p++)
    if (a.peers[p] == nullptr) return -1;
  if (a.s_peers[0] != nullptr) {
    for (int p = 1; p < a.n_ranks - 1; p++)
      if (a.s_peers[p] == nullptr) return -1;
  }
  a.R = upmany_ring(a.T);
  if (a.R < 4) return -2;
  const int smem = (int)upmany_smem(a.T);
  auto go = [&](auto kernel) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim = {2, 1, 1};
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = dim3(2 * NP);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = (cudaStream_t)stream;
    cfg.attrs = at;
    cfg.numAttrs = pdl ? 2 : 1;
    alignas(64) CUtensorMap t = *(const CUtensorMap *)tm;
    return (int)cudaLaunchKernelEx(&cfg, kernel, a, t);
  };
  return a.T <= 16 ? go(k_up_many_n<2>) : go(k_up_many_n<3>);
}

}  // extern "C"
