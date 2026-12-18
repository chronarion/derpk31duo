// The int8 decode GEMV with long rows (o_proj: 7,168 x 12,288), one block per SM (K31_I8_WIDE; w8i.py).
//
//   y[t][n] = bf16( scale[n] * (sum_{k in half 0} + sum_{k in half 1}) (q[n][k] - 128) x[t][k] )
//
// The weights are the int8 GEMV's packed codes (w8i.quantize, SPW 4: per group of 64 output rows, K / 32 k-blocks of
// 2 KB, each four strips of 16 rows: 512 bytes, the mma.sync m16n8k16 fragments of dense_i8.cu). Block b owns NS
// strips (48 rows) over all of K, so nothing is reduced across blocks.
// The weights stream through a ring of NB buffers in shared memory, one tensor copy per strip and buffer. A warp takes
// KW k-blocks of every buffer, of all the block's strips, and goes through the buffers at its own pace; its columns of
// x go from the caller's rows through a corner of shared memory of its own, loaded RP buffers ahead; a buffer is filled
// again once all the warps have left it.
//
// An mma.sync takes 8 rows of x. Up to 8 rows: 16 warps, one turn a buffer. 9 - 24 rows are G = 2 or 3 groups of 8: 8
// warps of twice the registers take 2 or 4 turns a buffer, and use each weight fragment, read and decoded once, for
// every group.
//
// What a block does before the launch wait is paced, so that x, which every SM wants at once when the previous kernel
// ends, does not queue behind other SMs' weights: thread 0 fills the ring a buffer at a time until another warp says
// that the wait is over; the rest of the ring is filled once x is under way. A block whose ring was full by then is
// ahead of those that got an SM only when the previous kernel ended: in its first half it keeps one buffer fewer on its
// way (Args.lag), so that they get more of the memory's bandwidth and all end together.
//
// The rows' two K halves are summed apart and added at the end (one float add, either order), and either half can come
// first: the by-heads KDA decode (docs/kda-heads.md) starts with a station's own half while the peer's crosses, in one
// message per ring buffer's columns.
#include <stdint.h>
#if defined(KDACORE_EMU)
#include "kdacore_emu.h"
#else
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <dlfcn.h>
#endif

#define DEV __device__ __forceinline__

namespace i8rows {

constexpr int SPW = 4;                       // strips per group (w8i.quantize's spw for N % 64 == 0)
constexpr int NS = 3;                        // strips of 16 output rows per block: 150 blocks
constexpr int MAXG = 3, MAXT = 8 * MAXG;     // groups of 8 input rows; input rows
constexpr int BK = 32;                       // k-blocks per ring buffer
constexpr int BUF_B = NS * BK * 512;         // bytes of a ring buffer
constexpr int NB = 4;                        // ring buffers
constexpr int RING_B = NB * BUF_B;
constexpr int RP = 2;                        // x is loaded this many ring buffers ahead
constexpr int FR = 128;                      // a strip's accumulators per warp (and group): 4 per lane
constexpr int MAXR = 8;                      // ring buffers per half (the peer's messages)
constexpr int I8R_MAX_RANKS = 8;             // N-way: 2..8 stations
constexpr int I8R_MAX_RB = 16;               // N-way: up to 16 total ring buffers (12 for K = 12,288)

template <int G>
struct Shape {                               // the block for G groups of 8 rows of x
  static constexpr int NW = G == 1 ? 16 : 8, NT = NW * 32;     // warps, threads
  static constexpr int KW = G == 3 ? 1 : 2;                    // k-blocks per warp and turn
  static constexpr int SUB = BK / (NW * KW);                   // a warp's turns per ring buffer
  static constexpr int LA = RP * SUB;                          // turns per pass of the main loop
  static constexpr int XS_B = NW * KW * G * 8 * 64;            // the warps' corners: KW k-blocks x 8 G rows x 16 f16 pairs
  static constexpr int NC = (NS * FR + NT - 1) / NT;           // a thread's output rows
};

// K31_I8_ROWS_XA's kernel (k_i8_rows_xa, 9 - 24 rows of F16 x): sixteen warps, one k-block a turn, x one ring buffer ahead in
// each warp's corner (a slot a turn), a ring of three buffers
constexpr int RPX = 1;
template <int G>
struct ShapeX {
  static constexpr int NW = 16, NT = NW * 32, KW = 1, SUB = BK / (NW * KW), LA = RPX * SUB;
  static constexpr int XS_B = NW * LA * G * KW * 512;           // the warps' corners
  static constexpr int NB = G == 2 ? 4 : 3, RING_B = NB * BUF_B; // (a fourth buffer fits beside the corners of two groups)
  static constexpr int NC = (NS * FR + NT - 1) / NT;
};

struct Args {                                // k31_engine/i8rows.py _Args has the same fields
  const float *scale;                        // [N]
  const uint16_t *x0, *x1;                   // the rows' K halves, BF16: [T][ldx0], [T][ldx1], by 1,024 columns (a ring
                                             // buffer's): the next 1,024 are xg values on (1,024: plain rows)
  uint16_t *y;                               // BF16 [T][N]
  // x[1 - first] from the other station (by heads), a message for each 1,024 columns: the first one's trailer {cks0,
  // cks1, plan, seq}, polled for seq = tag + 256 * *seq_ctr; the next one's is tg bytes on (0: one message for all of
  // them). null: both halves are here when the kernel starts
  const uint8_t *trailer;
  const unsigned long long *seq_ctr, *plan;
  unsigned long long tag;
  long long timeout_ns;
  int *status;                               // the lockstep's status words: [0] timeouts, [2] plan mismatches
  // diagnostics, GPU ns, on forwards with (*seq_ctr & stamp_mask) == 0: block 0's start [0], own half done [1], the
  // peer's first message seen [2], its last one [7]; the last block's own half done [3] and end [4]; the sequence [5]
  unsigned long long *stamps;
  unsigned long long *rstamp;                // diagnostics: blocks 0 and 140's times, 64 each: [0] start, [1] past the
                                             // launch wait, [2 + 2 r] and [3 + 2 r] round r before and after the wait for
                                             // its weights, [62] the last round's end, [63] the end
  int ldx0, ldx1, xg;
  int T, N, K, first;
  int f16;                                   // the rows are F16 (the by-heads core rounds its BF16 values to it), not BF16
  int tg;
  unsigned stamp_mask;
  int lag;                                   // a block that started early refills a buffer this many rounds after its
                                             // own (1: at once, as the others)
  int nofence;                               // K31_LS_RECV_NOFENCE=1: no system fence behind the trailers' acquire
};

// Multi-peer ArgsN (N = 2..8; docs/nway-reduction.md): arbitrary per-rank ring-buffer slices in global rank order
// 0..n_ranks-1, own-first execution, zero extra dynamic SMEM (reduces through xs into part[blk][r][g][s][el]),
// canonical global-rank 0 -> 1 -> ... -> n_ranks - 1 FP32 __fadd_rn epilogue.
struct ArgsN {                               // k31_engine/i8rows.py _ArgsN (344 bytes)
  const float *scale;                        // [N]
  const uint16_t *xs[I8R_MAX_RANKS];         // xs[r]: global rank r's input slice
  const uint8_t *trailers[I8R_MAX_RANKS];    // trailers[r]: global rank r's msg-0 trailer (nullptr for me or local)
  uint16_t *y;                               // BF16 [T][N]
  float *part;                               // scratch [n_blocks][n_ranks][G][NS][FR] float32
  const unsigned long long *seq_ctr, *plan;
  int *status;                               // [12 + 4 * P]
  unsigned long long *stamps;
  unsigned long long *rstamp;
  unsigned long long tag;
  long long timeout_ns;
  int rb0[I8R_MAX_RANKS];                    // global rank r's first ring buffer (0..R_TOT-1)
  int nrb[I8R_MAX_RANKS];                    // global rank r's ring buffer count (>= 1, sum == R_TOT)
  int ldx[I8R_MAX_RANKS];                    // global rank r's row stride in uint16 elements
  int xg, tg;                                // inter-message offset in elements (xs) and bytes (trailers)
  int T, N, K;
  int n_ranks, me;                           // n_ranks in 2..8, me in 0..n_ranks-1
  int f16;                                   // 1: F16 input (kdacore / dsar), 0: BF16 input
  unsigned stamp_mask;
  int lag;
};
static_assert(sizeof(ArgsN) == 344, "ArgsN: k31_engine/i8rows.py _ArgsN has the same 344 bytes");

#if !defined(KDACORE_EMU)
typedef CUtensorMap TMap;
typedef uint32_t saddr_t;
DEV saddr_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV float bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
DEV uint16_t to_bf(float f) {
  __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *(uint16_t *)&h;
}
DEV uint32_t f16x2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t *>(&h);
}
DEV void mma_f16(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 codes -> (c0, c2) and (c1, c3) as f16 pairs, each + 1024: one instruction a pair (an f16 in 1024 .. 2047 has its
// integer in its low bits). OFS = 1024 + 128 over the weights: the sums are corrected at the end (below). Taking the
// offset off every pair would be two of five instructions per four codes, and an SM takes 2 cycles per instruction
// and quarter: that, not the weights' bandwidth, held this kernel back
constexpr float OFS = 1152.f;
DEV void dec_i8(uint32_t w, uint32_t *a) {
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(a[0]) : "r"(w));
  a[1] = __byte_perm(w, 0x64646464u, 0x4341);
}
DEV void mbar_init(uint64_t *bar, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(n));
}
DEV void mbar_arrive(uint64_t *bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEV void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEV void mbar_expect(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint64_t *bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}\n" ::"r"(smem_u32(bar)), "r"(phase) : "memory");
}
DEV void tma2d(const TMap *tm, void *dst, uint32_t c0, uint32_t c1, uint64_t *bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
               "[%4];" ::"r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
DEV uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEV uint64_t ld_sys(const void *p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_sys(void *p, unsigned long long v) {
  asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
DEV uint32_t ld_rlx(const void *p) {         // (its value may be waited for later)
  uint32_t v;
  asm volatile("ld.relaxed.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV int flag(const int *p) { return *(const volatile int *)p; }
DEV void spin() {}
DEV bool mbar_test(uint64_t *bar, uint32_t phase) {     // has the phase ended? (does not wait)
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.b32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(phase) : "memory");
  return ok != 0;
}
DEV uint4 ldcg4(const void *p) { return __ldcg((const uint4 *)p); }
DEV void ldm4(uint32_t addr, uint32_t *d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr) : "memory");
}
DEV void set_flag(int *p) { *(volatile int *)p = 1; }
DEV void wait_flag(const int *p) {           // (a whole warp)
  while (*(const volatile int *)p == 0) {}
}
#endif

// 4 codes -> (c0, c2) and (c1, c3) as f16 pairs, minus 128 (dense_i8.cu's: the offset off every pair, exact)
DEV void dec_i8x(uint32_t w, uint32_t *a) {
#if defined(KDACORE_EMU)
  a[0] = f16x2((float)(int)(w & 0xffu) - 128.f, (float)(int)((w >> 16) & 0xffu) - 128.f);
  a[1] = f16x2((float)(int)((w >> 8) & 0xffu) - 128.f, (float)(int)(w >> 24) - 128.f);
#else
  uint32_t h0, h1;
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h0) : "r"(w));
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h1) : "r"(w >> 8));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[0]) : "r"(h0), "r"(0x64806480u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[1]) : "r"(h1), "r"(0x64806480u));
#endif
}
// 16 bytes from global memory into shared memory, asynchronously (cp.async), and the groups of such copies
#if defined(KDACORE_EMU)
inline void cp16(void *dst, const void *src) { std::memcpy(dst, src, 16); }
inline void cp_commit() {}
template <int N> inline void cp_wait() {}
#else
DEV void cp16(void *dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
#endif

#if defined(KDACORE_EMU)
DEV float fadd_rn(float a, float b) { return a + b; }
DEV float fmul_rn(float a, float b) { return a * b; }
DEV void set_flag_val(int *p, int v) { *p = v; kda_emu::barrier_gen2++; }
#else
DEV float fadd_rn(float a, float b) { return __fadd_rn(a, b); }
DEV float fmul_rn(float a, float b) { return __fmul_rn(a, b); }
DEV void set_flag_val(int *p, int v) { *(volatile int *)p = v; }
#endif

// a lockstep forward's wait, every 256 polls: 0 go on, 1 its bound is over (the first of its forward), 2 another wait of
// the forward gave up (status [9] = F: one bound per forward; duok.cu x_give_up, whose rule this is)
DEV int give_up(uint64_t t0, long long timeout_ns, int *status, unsigned F) {
  if (*(const volatile unsigned *)(status + 9) == F) return 2;
  const long long g = (long long)*(const volatile unsigned *)(status + 10) * 1000000ll;
  if (g > timeout_ns) timeout_ns = g;
  if ((long long)(gtime() - t0) <= timeout_ns) return 0;
  return atomicExch((unsigned *)status + 9, F) == F ? 2 : 1;
}

DEV int give_up_n(uint64_t t0, long long timeout_ns, int *status, unsigned F) {
  if (F != 0u && status != nullptr) {
    if (*(const volatile unsigned *)(status + 9) == F) return 2;
    const long long g = (long long)*(const volatile unsigned *)(status + 10) * 1000000ll;
    if (g > timeout_ns) timeout_ns = g;
  }
  if ((long long)(gtime() - t0) <= timeout_ns) return 0;
  return F != 0u && status != nullptr && atomicExch((unsigned *)status + 9, F) == F ? 2 : 1;
}

DEV int rk_of_slot(int s, int me) { return s == 0 ? me : (s <= me ? s - 1 : s); }

DEV void issue_n(const TMap *tm, uint4 *ring, uint64_t *full, int r, const int *kmap, int sg0, int ns, int kb_n,
                 int nb = NB) {
  const int kb0 = kmap[r] * BK, b = r % nb;
#pragma unroll
  for (int ls = 0; ls < NS; ls++)
    if (ls < ns) {
      const int sg = sg0 + ls;
      tma2d(tm, ring + (b * NS + ls) * BK * 32, (uint32_t)((sg % SPW) * 128),
            (uint32_t)((sg / SPW) * kb_n + kb0), full + b);
    }
  mbar_expect(full + b, (uint32_t)(ns * BK * 512));
}

// ring buffer r % NB takes round r's k-blocks: rounds 0 .. R - 1 are half `first`'s, R .. 2 R - 1 the other's
DEV void issue(const TMap *tm, uint4 *ring, uint64_t *full, int r, int R, int first, int sg0, int ns, int kb_n, int nb = NB) {
  const int hf = r < R ? first : 1 - first, kb0 = hf * (kb_n / 2) + (r < R ? r : r - R) * BK, b = r % nb;
#pragma unroll
  for (int ls = 0; ls < NS; ls++)
    if (ls < ns) {
      const int sg = sg0 + ls;
      tma2d(tm, ring + (b * NS + ls) * BK * 32, (uint32_t)((sg % SPW) * 128),
            (uint32_t)((sg / SPW) * kb_n + kb0), full + b);
    }
  mbar_expect(full + b, (uint32_t)(ns * BK * 512));
}

// G: the groups of 8 rows of x, (T + 7) / 8
template <int G>
__global__ void __launch_bounds__(Shape<G>::NT, 1) k_i8_rows(const Args a, const __grid_constant__ TMap tm) {
  constexpr int NW = Shape<G>::NW, NT = Shape<G>::NT, KW = Shape<G>::KW, SUB = Shape<G>::SUB, LA = Shape<G>::LA, NC = Shape<G>::NC;
#if defined(KDACORE_EMU)
  uint8_t *sm = KDACORE_SMEM();
  static uint64_t full[NB], empty[NB];
  static int s_there[MAXR], s_go;
#else
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t full[NB], empty[NB];
  __shared__ int s_there[MAXR], s_go;                               // the peer's columns of round i of its half are here;
                                                                    // the launch wait is over
#endif
  uint4 *ring = (uint4 *)sm;                                        // [NB][NS][BK][32]
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int T = a.T, kb_n = a.K / 32, R = kb_n / 2 / BK;
  unsigned long long *dbg = nullptr;
  if (a.rstamp != nullptr && tid == 0 && blockIdx.x % 140 == 0) dbg = a.rstamp + (blockIdx.x ? 64 : 0);
  if (dbg) dbg[0] = gtime();
  const int blk = blockIdx.x, sg0 = blk * NS, ns = min(NS, a.N / 16 - sg0);
  const bool stp = a.stamps != nullptr &&
                   (a.stamp_mask == 0u || (*(const volatile unsigned long long *)a.seq_ctr & a.stamp_mask) == 0ull);
  if (stp && blk == 0 && tid == 0) a.stamps[0] = gtime();
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NB; i++) {
      mbar_init(full + i, 1);
      mbar_init(empty + i, NW);
    }
    mbar_init_fence();
#pragma unroll
    for (int i = 0; i < MAXR; i++) s_there[i] = a.trailer == nullptr;
    s_go = 0;
    issue(&tm, ring, full, 0, R, a.first, sg0, ns, kb_n);
  }
  // the epilogue's scales: this thread's output rows are those of the accumulators el = tid, tid + NT .. (strip el / FR,
  // accumulator el % FR / 32, lane el % 32), for every group of x's rows
  float sc[NC];
  auto row_of = [&](int el) { return (sg0 + el / FR) * 16 + (el & 31) / 4 + (el & 64 ? 8 : 0); };
#pragma unroll
  for (int i = 0; i < NC; i++) sc[i] = tid + i * NT < ns * FR ? a.scale[row_of(tid + i * NT)] : 0.f;
  __syncthreads();                                                  // (the barriers are initialized)
  int filled = 1, lag = 1;                                          // thread 0: rounds under way; Args.lag
  if (wid == 0) {
    if (lane == 0)
      while (!flag(&s_go)) {
        spin();
        if (filled < NB && mbar_test(full + filled - 1, 0u)) issue(&tm, ring, full, filled++, R, a.first, sg0, ns, kb_n);
      }
    if (filled == NB) lag = a.lag;
    __syncwarp();
  }
  pdl_wait();
  if (wid == 1 && lane == 0) set_flag(&s_go);
  if (dbg) dbg[1] = gtime();
  float c[2][G][NS][4], one[G][4];           // the sums; the sums of x, a half's at a time
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int s = 0; s < NS; s++) c[h][g][s][0] = c[h][g][s][1] = c[h][g][s][2] = c[h][g][s][3] = 0.f;
  const uint32_t ones[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
  // x: lane l loads the 8 columns 8 (l % 4) .. of row l / 4 (of each group) of each of the warp's k-blocks; its operands of
  // the MMAs are that row's four pairs 4 e + l % 4 (of the k-block's 16), so the rows pass through shared memory as f16
  // pairs
  const int xn = lane >> 2, xq = lane & 3;
  const int f0 = a.first, xc = wid * KW * 32 + xq * 8;
  const long long l0 = f0 ? a.ldx1 : a.ldx0, l1 = f0 ? a.ldx0 : a.ldx1;
  const uint16_t *xh[2];
  xh[0] = (f0 ? a.x1 : a.x0) + xn * l0 + xc;
  xh[1] = (f0 ? a.x0 : a.x1) + xn * l1 + xc;
  uint32_t *xs = (uint32_t *)(sm + RING_B) + (wid * KW * G * 8 + xn) * 16;
  // (the columns of turn `sub` in ring buffer i of half h, this station's own half first)
  auto load_x = [&](int h, int i, int sub, uint4 *v) {
    const uint16_t *p = (h ? xh[1] : xh[0]) + i * a.xg + sub * (NW * KW * 32);
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int kj = 0; kj < KW; kj++)
        v[g * KW + kj] = g * 8 + xn < T ? ldcg4(p + g * 8 * (h ? l1 : l0) + kj * 32) : make_uint4(0u, 0u, 0u, 0u);
  };
  // (ldmatrix: lanes 8 e .. 8 e + 7 give the addresses of the eight rows of pairs 4 e .. 4 e + 3)
  const saddr_t xm = smem_u32(xs) + (saddr_t)((lane & 7) - xn) * 64 + (saddr_t)(lane >> 3) * 16;
  auto operands = [&](const uint4 *v, uint32_t *bb) {
    if (a.f16) {
#pragma unroll
      for (int kj = 0; kj < G * KW; kj++) *(uint4 *)&xs[kj * 128 + xq * 4] = v[kj];
    } else {
#pragma unroll
      for (int kj = 0; kj < G * KW; kj++) {
        const uint32_t v4[4] = {v[kj].x, v[kj].y, v[kj].z, v[kj].w};
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; e++) o[e] = f16x2(bf((uint16_t)(v4[e] & 0xffff)), bf((uint16_t)(v4[e] >> 16)));
        *(uint4 *)&xs[kj * 128 + xq * 4] = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
    __syncwarp();
#pragma unroll
    for (int kj = 0; kj < G * KW; kj++) ldm4(xm + kj * 512, bb + kj * 4);
  };
  // (a turn's columns stay in the registers their loads were issued into: moving them on would wait for the loads)
  uint4 xv[LA][G * KW];
#pragma unroll
  for (int q = 0; q < LA; q++) load_x(0, q / SUB, q % SUB, xv[q]);
  // the peer's messages (the half that comes second): warp 0's lanes each poll the trailer of one of them once a ring
  // buffer and look at the value a pass later, so the polls hold nobody up; if the first ones are there when the own
  // half ends, their columns load beside it. A round whose message is still missing when its columns are to be loaded
  // waits for it (by the trailer's low word: it changes by 256 or more from one message in the slot to the next)
  const uint32_t seq = a.trailer != nullptr ? (uint32_t)(a.tag + *(const volatile unsigned long long *)a.seq_ctr * 256ull) : 0u;
  uint32_t pend[RP];
#pragma unroll
  for (int q = 0; q < RP; q++) pend[q] = ~seq;
  // thread 0, at round r: the buffers that all the warps have left (those of the rounds up to r - lag) are filled again
  auto refill = [&](int r, int lag) {
    for (const int end = min(2 * R, r - lag + NB + 1); filled < end; filled++) {
      if (filled >= NB) mbar_wait(empty + filled % NB, (uint32_t)((filled / NB - 1) & 1));
      issue(&tm, ring, full, filled, R, a.first, sg0, ns, kb_n);
    }
  };
  auto landed = [&](int i) {
    if (wid == 0) {
      if (lane == 0 && !flag(&s_there[i])) {
        const uint64_t t0 = gtime();
        unsigned sp = 0u;
        while ((uint32_t)ld_sys(a.trailer + (long long)i * a.tg + 24) != seq) {
          if ((++sp & 255u) != 0u) continue;
          const int g = give_up(t0, a.timeout_ns, a.status,
                                (unsigned)(*(const volatile unsigned long long *)a.seq_ctr & 0x7fffffffull));
          if (g == 0) continue;
          if (g == 1) atomicAdd(a.status, 1);
          break;                             // (the lockstep is broken: the forward's rows are never used)
        }
        // (round 12, K31_LS_RECV_NOFENCE=1: no system fence here. ld_sys is ld.acquire.sys, the whole acquire; the
        // columns are loaded past the L1. The fence is a store-side wait over C2C on the path of a layer's messages.)
        if (!a.nofence) __threadfence_system();
        set_flag(&s_there[i]);
      }
      __syncwarp();
    } else {
      wait_flag(&s_there[i]);
    }
  };
  bool ahead = false;
  for (int h = 0; h < 2; h++) {
#pragma unroll
    for (int g = 0; g < G; g++) one[g][0] = one[g][1] = one[g][2] = one[g][3] = 0.f;
    if (h == 1) {                                                   // the other half
      if (stp && tid == 0) {
        const unsigned long long t = gtime();
        if (blk == 0) a.stamps[1] = t;
        atomicMax(&a.stamps[3], t);
      }
      if (!ahead) {
        if (tid == 0) refill(R, 1);                                 // (while it waits)
#pragma unroll
        for (int q = 0; q < LA; q++) {
          if (q % SUB == 0) landed(q / SUB);
          load_x(1, q / SUB, q % SUB, xv[q]);
        }
      }
      if (stp && blk == 0 && tid == 0 && a.trailer != nullptr) {
        a.stamps[2] = ahead ? a.stamps[1] : gtime();
        a.stamps[5] = seq;
      }
    }
    // (the AttnRes behind this kernel sums its saved blocks before it needs y: let it start now, if it finds an SM)
    if (h == 1) pdl_launch();
    for (int i0 = 0; i0 < R; i0 += RP) {
#pragma unroll
      for (int q = 0; q < LA; q++) {
        const int sub = q % SUB, i = i0 + q / SUB, r = h * R + i, b = r % NB;       // turn `sub` in round r's buffer b
        uint32_t bb[G * KW * 4];
        operands(xv[q], bb);
        if (i0 + RP < R) {
          if (h == 1 && sub == 0) {
            landed(i + RP);
            if (stp && blk == 0 && tid == 0 && i + RP == R - 1) a.stamps[7] = gtime();
          }
          load_x(h, i + RP, sub, xv[q]);
        } else if (h == 0) {
          if (q == 0) ahead = flag(&s_there[0]) != 0 && flag(&s_there[RP - 1]) != 0;
          if (ahead) load_x(1, q / SUB, sub, xv[q]);
        }
        if (sub == 0) {
          if (wid == 0 && a.trailer != nullptr && lane < R) {
            if (r >= RP && pend[q / SUB] == seq) set_flag(&s_there[lane]);
            pend[q / SUB] = ld_rlx(a.trailer + (long long)lane * a.tg + 24);
          }
          if (tid == 0) refill(r, h ? 1 : lag);
          if (dbg) dbg[2 + 2 * r] = gtime();
          mbar_wait(full + b, (uint32_t)((r / NB) & 1));
          if (dbg) dbg[3 + 2 * r] = gtime();
        }
        const uint4 *buf = ring + b * NS * BK * 32 + lane;
        uint4 q4[KW][NS];
#pragma unroll
        for (int kj = 0; kj < KW; kj++)
#pragma unroll
          for (int s = 0; s < NS; s++) q4[kj][s] = buf[(s * BK + (sub * NW + wid) * KW + kj) * 32];
#pragma unroll
        for (int kj = 0; kj < KW; kj++)
#pragma unroll
          for (int t = 0; t < 2; t++)
#pragma unroll
            for (int s = 0; s < NS; s++) {
              uint32_t aa[4];
              dec_i8(t ? q4[kj][s].z : q4[kj][s].x, aa);
              dec_i8(t ? q4[kj][s].w : q4[kj][s].y, aa + 2);
#pragma unroll
              for (int g = 0; g < G; g++) {
                const uint32_t *bg = bb + (g * KW + kj) * 4 + 2 * t;
                if (h) mma_f16(c[1][g][s], aa, bg[0], bg[1]);
                else mma_f16(c[0][g][s], aa, bg[0], bg[1]);
              }
            }
#pragma unroll
        for (int g = 0; g < G; g++)
#pragma unroll
          for (int t = 0; t < KW * 2; t++) mma_f16(one[g], ones, bb[g * KW * 4 + 2 * t], bb[g * KW * 4 + 2 * t + 1]);
        if (sub == SUB - 1 && lane == 0) mbar_arrive(empty + b);    // (this warp has left the buffer)
      }
    }
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int s = 0; s < NS; s++)
#pragma unroll
        for (int e = 0; e < 4; e++)
          if (h) c[1][g][s][e] = fmaf(-OFS, one[g][e], c[1][g][s][e]);
          else c[0][g][s][e] = fmaf(-OFS, one[g][e], c[0][g][s][e]);
  }
  if (dbg) dbg[62] = gtime();
  __syncthreads();                                                  // the ring is dead: the warps' sums overlay it
  float *red = (float *)ring;                                       // [2][NW][G][NS][FR]
  static_assert(2 * NW * G * NS * FR * 4 <= RING_B, "the epilogue's sums");
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int s = 0; s < NS; s++)
#pragma unroll
        for (int e = 0; e < 4; e++) red[(((h * NW + wid) * G + g) * NS + s) * FR + e * 32 + lane] = c[h][g][s][e];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NC; i++) {
    const int el = tid + i * NT;
    if (el >= ns * FR) break;
#pragma unroll
    for (int g = 0; g < G; g++) {
      const int m = g * 8 + (lane & 3) * 2 + (el >> 5 & 1);         // the row of x
      if (m >= T) break;
      float v[2];
#pragma unroll
      for (int h = 0; h < 2; h++) {
        v[h] = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) v[h] += red[((h * NW + w) * G + g) * NS * FR + el];
      }
      a.y[(long long)m * a.N + row_of(el)] = to_bf((v[0] + v[1]) * sc[i]);
    }
  }
  if (a.trailer != nullptr && a.plan != nullptr && blk == 0 && tid == 0 &&      // (the two stations' plans differ: the
      ((*(const volatile unsigned long long *)(a.trailer + 16) ^ *(const volatile unsigned long long *)a.plan) &
       0x00ffffffffffffffull) != 0ull)                                          // plan word's low 56 bits)
    atomicAdd(a.status + 2, 1);
  if (stp && tid == 0) atomicMax(&a.stamps[4], (unsigned long long)gtime());
  if (dbg) dbg[63] = gtime();
}

// K31_I8_ROWS_XA=1 (docs/many-rows.md): k_i8_rows for 9 - 24 rows (F16 x by heads, or BF16) with sixteen warps, one k-block a
// turn: x comes into each warp's corner of shared memory by asynchronous copies (cp.async, no registers held: the corner
// has a slot per turn of the look-ahead), the weights' codes decoded exactly (the offset taken off every pair, so no sums
// of x), a ring of three buffers. Other bits in the last place than k_i8_rows' (no offset sums); the halves' sums still
// apart and added once: both stations the same bits.
template <int G>
__global__ void __launch_bounds__(ShapeX<G>::NT, 1) k_i8_rows_xa(const Args a, const __grid_constant__ TMap tm) {
  constexpr int NW = ShapeX<G>::NW, NT = ShapeX<G>::NT, KW = ShapeX<G>::KW, SUB = ShapeX<G>::SUB, LA = ShapeX<G>::LA,
                NC = ShapeX<G>::NC, NB = ShapeX<G>::NB, RP = RPX, RING_B = ShapeX<G>::RING_B;
#if defined(KDACORE_EMU)
  uint8_t *sm = KDACORE_SMEM();
  static uint64_t full[NB], empty[NB];
  static int s_there[MAXR], s_go;
#else
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t full[NB], empty[NB];
  __shared__ int s_there[MAXR], s_go;                               // the peer's columns of round i of its half are here;
                                                                    // the launch wait is over
#endif
  uint4 *ring = (uint4 *)sm;                                        // [NB][NS][BK][32]
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int T = a.T, kb_n = a.K / 32, R = kb_n / 2 / BK;
  unsigned long long *dbg = nullptr;
  if (a.rstamp != nullptr && tid == 0 && blockIdx.x % 140 == 0) dbg = a.rstamp + (blockIdx.x ? 64 : 0);
  if (dbg) dbg[0] = gtime();
  const int blk = blockIdx.x, sg0 = blk * NS, ns = min(NS, a.N / 16 - sg0);
  const bool stp = a.stamps != nullptr &&
                   (a.stamp_mask == 0u || (*(const volatile unsigned long long *)a.seq_ctr & a.stamp_mask) == 0ull);
  if (stp && blk == 0 && tid == 0) a.stamps[0] = gtime();
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NB; i++) {
      mbar_init(full + i, 1);
      mbar_init(empty + i, NW);
    }
    mbar_init_fence();
#pragma unroll
    for (int i = 0; i < MAXR; i++) s_there[i] = a.trailer == nullptr;
    s_go = 0;
    issue(&tm, ring, full, 0, R, a.first, sg0, ns, kb_n, NB);
  }
  // the epilogue's scales: this thread's output rows are those of the accumulators el = tid, tid + NT .. (strip el / FR,
  // accumulator el % FR / 32, lane el % 32), for every group of x's rows
  float sc[NC];
  auto row_of = [&](int el) { return (sg0 + el / FR) * 16 + (el & 31) / 4 + (el & 64 ? 8 : 0); };
#pragma unroll
  for (int i = 0; i < NC; i++) sc[i] = tid + i * NT < ns * FR ? a.scale[row_of(tid + i * NT)] : 0.f;
  __syncthreads();                                                  // (the barriers are initialized)
  int filled = 1, lag = 1;                                          // thread 0: rounds under way; Args.lag
  if (wid == 0) {
    if (lane == 0)
      while (!flag(&s_go)) {
        spin();
        if (filled < NB && mbar_test(full + filled - 1, 0u)) issue(&tm, ring, full, filled++, R, a.first, sg0, ns, kb_n, NB);
      }
    if (filled == NB) lag = a.lag;
    __syncwarp();
  }
  pdl_wait();
  if (wid == 1 && lane == 0) set_flag(&s_go);
  if (dbg) dbg[1] = gtime();
  float c[2][G][NS][4];                      // the sums, a half's apart
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int s = 0; s < NS; s++) c[h][g][s][0] = c[h][g][s][1] = c[h][g][s][2] = c[h][g][s][3] = 0.f;
  // x: lane l loads the 8 columns 8 (l % 4) .. of row l / 4 (of each group) of each of the warp's k-blocks; its operands of
  // the MMAs are that row's four pairs 4 e + l % 4 (of the k-block's 16), so the rows pass through shared memory as f16
  // pairs
  const int xn = lane >> 2, xq = lane & 3;
  const int f0 = a.first, xc = wid * KW * 32 + xq * 8;
  const long long l0 = f0 ? a.ldx1 : a.ldx0, l1 = f0 ? a.ldx0 : a.ldx1;
  const uint16_t *xh[2];
  xh[0] = (f0 ? a.x1 : a.x0) + xn * l0 + xc;
  xh[1] = (f0 ? a.x0 : a.x1) + xn * l1 + xc;
  // this warp's corner: LA slots (a turn's columns each) of G * KW pieces of 8 rows x 32 columns (512 B)
  uint8_t *const xs = sm + RING_B + (size_t)wid * LA * G * KW * 512;
  // (the columns of turn `sub` in ring buffer i of half h into slot q, this station's own half first; one copy group each)
  auto load_x = [&](int h, int i, int sub, int q) {
    const uint16_t *p = (h ? xh[1] : xh[0]) + i * a.xg + sub * (NW * KW * 32);
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int kj = 0; kj < KW; kj++) {
        uint8_t *d = xs + (size_t)(q * G * KW + g * KW + kj) * 512 + xn * 64 + xq * 16;
        if (g * 8 + xn < T) cp16(d, p + g * 8 * (h ? l1 : l0) + kj * 32);
        else *(uint4 *)d = make_uint4(0u, 0u, 0u, 0u);
      }
    cp_commit();
  };
  // (ldmatrix: lanes 8 e .. 8 e + 7 give the addresses of the eight rows of pairs 4 e .. 4 e + 3)
  const saddr_t xm = smem_u32(xs) + (saddr_t)(lane & 7) * 64 + (saddr_t)(lane >> 3) * 16;
  auto operands = [&](int q, uint32_t *bb) {
    cp_wait<LA - 1>();                       // (the group of slot q's turn: every turn commits one, loads or not)
    __syncwarp();
#pragma unroll
    for (int kj = 0; kj < G * KW; kj++) ldm4(xm + (saddr_t)((q * G * KW + kj) * 512), bb + kj * 4);
    if (!a.f16) {                            // (BF16 rows: each pair to the F16 pair the MMA takes, as k_i8_rows does)
#pragma unroll
      for (int j = 0; j < G * KW * 4; j++) bb[j] = f16x2(bf((uint16_t)(bb[j] & 0xffff)), bf((uint16_t)(bb[j] >> 16)));
    }
  };
#pragma unroll
  for (int q = 0; q < LA; q++) load_x(0, q / SUB, q % SUB, q);
  // the peer's messages (the half that comes second): warp 0's lanes each poll the trailer of one of them once a ring
  // buffer and look at the value a pass later, so the polls hold nobody up; if the first ones are there when the own
  // half ends, their columns load beside it. A round whose message is still missing when its columns are to be loaded
  // waits for it (by the trailer's low word: it changes by 256 or more from one message in the slot to the next)
  const uint32_t seq = a.trailer != nullptr ? (uint32_t)(a.tag + *(const volatile unsigned long long *)a.seq_ctr * 256ull) : 0u;
  uint32_t pend[RP];
#pragma unroll
  for (int q = 0; q < RP; q++) pend[q] = ~seq;
  // thread 0, at round r: the buffers that all the warps have left (those of the rounds up to r - lag) are filled again
  auto refill = [&](int r, int lag) {
    for (const int end = min(2 * R, r - lag + NB + 1); filled < end; filled++) {
      if (filled >= NB) mbar_wait(empty + filled % NB, (uint32_t)((filled / NB - 1) & 1));
      issue(&tm, ring, full, filled, R, a.first, sg0, ns, kb_n, NB);
    }
  };
  auto landed = [&](int i) {
    if (wid == 0) {
      if (lane == 0 && !flag(&s_there[i])) {
        const uint64_t t0 = gtime();
        unsigned sp = 0u;
        while ((uint32_t)ld_sys(a.trailer + (long long)i * a.tg + 24) != seq) {
          if ((++sp & 255u) != 0u) continue;
          const int g = give_up(t0, a.timeout_ns, a.status,
                                (unsigned)(*(const volatile unsigned long long *)a.seq_ctr & 0x7fffffffull));
          if (g == 0) continue;
          if (g == 1) atomicAdd(a.status, 1);
          break;                             // (the lockstep is broken: the forward's rows are never used)
        }
        __threadfence_system();
        set_flag(&s_there[i]);
      }
      __syncwarp();
    } else {
      wait_flag(&s_there[i]);
    }
  };
  bool ahead = false;
  for (int h = 0; h < 2; h++) {
    if (h == 1) {                                                   // the other half
      if (stp && tid == 0) {
        const unsigned long long t = gtime();
        if (blk == 0) a.stamps[1] = t;
        atomicMax(&a.stamps[3], t);
      }
      if (!ahead) {
        if (tid == 0) refill(R, 1);                                 // (while it waits)
#pragma unroll
        for (int q = 0; q < LA; q++) {
          if (q % SUB == 0) landed(q / SUB);
          load_x(1, q / SUB, q % SUB, q);
        }
      }
      if (stp && blk == 0 && tid == 0 && a.trailer != nullptr) {
        a.stamps[2] = ahead ? a.stamps[1] : gtime();
        a.stamps[5] = seq;
      }
    }
    // (the AttnRes behind this kernel sums its saved blocks before it needs y: let it start now, if it finds an SM)
    if (h == 1) pdl_launch();
    for (int i0 = 0; i0 < R; i0 += RP) {
#pragma unroll
      for (int q = 0; q < LA; q++) {
        const int sub = q % SUB, i = i0 + q / SUB, r = h * R + i, b = r % NB;       // turn `sub` in round r's buffer b
        uint32_t bb[G * KW * 4];
        operands(q, bb);
        if (i0 + RP < R) {
          if (h == 1 && sub == 0) {
            landed(i + RP);
            if (stp && blk == 0 && tid == 0 && i + RP == R - 1) a.stamps[7] = gtime();
          }
          load_x(h, i + RP, sub, q);
        } else if (h == 0) {
          if (q == 0) ahead = flag(&s_there[0]) != 0 && flag(&s_there[RP - 1]) != 0;
          if (ahead) load_x(1, q / SUB, sub, q);
          else cp_commit();
        } else {
          cp_commit();
        }
        if (sub == 0) {
          if (wid == 0 && a.trailer != nullptr && lane < R) {
            if (r >= RP && pend[q / SUB] == seq) set_flag(&s_there[lane]);
            pend[q / SUB] = ld_rlx(a.trailer + (long long)lane * a.tg + 24);
          }
          if (tid == 0) refill(r, h ? 1 : lag);
          if (dbg) dbg[2 + 2 * r] = gtime();
          mbar_wait(full + b, (uint32_t)((r / NB) & 1));
          if (dbg) dbg[3 + 2 * r] = gtime();
        }
        const uint4 *buf = ring + b * NS * BK * 32 + lane;
        uint4 q4[KW][NS];
#pragma unroll
        for (int kj = 0; kj < KW; kj++)
#pragma unroll
          for (int s = 0; s < NS; s++) q4[kj][s] = buf[(s * BK + (sub * NW + wid) * KW + kj) * 32];
#pragma unroll
        for (int kj = 0; kj < KW; kj++)
#pragma unroll
          for (int t = 0; t < 2; t++)
#pragma unroll
            for (int s = 0; s < NS; s++) {
              uint32_t aa[4];
              dec_i8x(t ? q4[kj][s].z : q4[kj][s].x, aa);
              dec_i8x(t ? q4[kj][s].w : q4[kj][s].y, aa + 2);
#pragma unroll
              for (int g = 0; g < G; g++) {
                const uint32_t *bg = bb + (g * KW + kj) * 4 + 2 * t;
                if (h) mma_f16(c[1][g][s], aa, bg[0], bg[1]);
                else mma_f16(c[0][g][s], aa, bg[0], bg[1]);
              }
            }
        if (sub == SUB - 1 && lane == 0) mbar_arrive(empty + b);    // (this warp has left the buffer)
      }
    }
  }
  if (dbg) dbg[62] = gtime();
  __syncthreads();                                                  // the ring is dead: the warps' sums overlay it
  float *red = (float *)ring;                                       // [2][NW][G][NS][FR]
  static_assert(2 * NW * G * NS * FR * 4 <= RING_B, "the epilogue's sums");
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int s = 0; s < NS; s++)
#pragma unroll
        for (int e = 0; e < 4; e++) red[(((h * NW + wid) * G + g) * NS + s) * FR + e * 32 + lane] = c[h][g][s][e];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NC; i++) {
    const int el = tid + i * NT;
    if (el >= ns * FR) break;
#pragma unroll
    for (int g = 0; g < G; g++) {
      const int m = g * 8 + (lane & 3) * 2 + (el >> 5 & 1);         // the row of x
      if (m >= T) break;
      float v[2];
#pragma unroll
      for (int h = 0; h < 2; h++) {
        v[h] = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) v[h] += red[((h * NW + w) * G + g) * NS * FR + el];
      }
      a.y[(long long)m * a.N + row_of(el)] = to_bf((v[0] + v[1]) * sc[i]);
    }
  }
  if (a.trailer != nullptr && a.plan != nullptr && blk == 0 && tid == 0 &&      // (the two stations' plans differ: the
      ((*(const volatile unsigned long long *)(a.trailer + 16) ^ *(const volatile unsigned long long *)a.plan) &
       0x00ffffffffffffffull) != 0ull)                                          // plan word's low 56 bits)
    atomicAdd(a.status + 2, 1);
  if (stp && tid == 0) atomicMax(&a.stamps[4], (unsigned long long)gtime());
  if (dbg) dbg[63] = gtime();
}

// ------------------------------------------------------------------------------------ N-way zero-extra-SMEM kernels
// Own-first ring traversal (supports arbitrary even/odd nrb[r] >= 1 across N = 2..8), single accumulator bank
// c[G][NS][4], per-rank warp reduction through already-free xs SMEM (NW * FR * 4 <= 8 KiB <= XS_B) into
// part[blk][r][g][s][el], and canonical global-rank 0 -> 1 -> ... -> N - 1 FP32 __fadd_rn epilogue.

template <int G>
__global__ void __launch_bounds__(Shape<G>::NT, 1) k_i8_rows_n(const ArgsN a, const __grid_constant__ TMap tm) {
  constexpr int NW = Shape<G>::NW, NT = Shape<G>::NT, KW = Shape<G>::KW, SUB = Shape<G>::SUB, NC = Shape<G>::NC;
  static_assert(NW * FR * 4 <= Shape<G>::XS_B, "rank reduction fits inside xs");
#if defined(KDACORE_EMU)
  uint8_t *sm = KDACORE_SMEM();
  static uint64_t full[NB], empty[NB];
  static int s_there[I8R_MAX_RB], s_go;
  static int s_kmap[I8R_MAX_RB], s_rmap[I8R_MAX_RB], s_lmap[I8R_MAX_RB], s_rfirst[I8R_MAX_RANKS];
#else
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t full[NB], empty[NB];
  __shared__ int s_there[I8R_MAX_RB], s_go;   // 0: pending, 1: landed/ready, 2: timed out (substitute 0.0f)
  __shared__ int s_kmap[I8R_MAX_RB], s_rmap[I8R_MAX_RB], s_lmap[I8R_MAX_RB], s_rfirst[I8R_MAX_RANKS];
#endif
  uint4 *ring = (uint4 *)sm;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int T = a.T, kb_n = a.K / 32, R_TOT = kb_n / BK;
  const int nr = a.n_ranks, me = a.me;
  unsigned long long *dbg = nullptr;
  if (a.rstamp != nullptr && tid == 0 && blockIdx.x % 140 == 0) dbg = a.rstamp + (blockIdx.x ? 64 : 0);
  if (dbg) dbg[0] = gtime();
  const int blk = blockIdx.x, sg0 = blk * NS, ns = min(NS, a.N / 16 - sg0);
  const bool stp = a.stamps != nullptr && a.seq_ctr != nullptr &&
                   (a.stamp_mask == 0u || (*(const volatile unsigned long long *)a.seq_ctr & a.stamp_mask) == 0ull);
  if (stp && blk == 0 && tid == 0) a.stamps[0] = gtime();
  if (tid == 0) {
    int rr = 0;
    for (int s_idx = 0; s_idx < nr; s_idx++) {
      const int rk = rk_of_slot(s_idx, me);
      s_rfirst[rk] = rr;
      for (int loc = 0; loc < a.nrb[rk]; loc++, rr++) {
        s_kmap[rr] = a.rb0[rk] + loc;
        s_rmap[rr] = rk;
        s_lmap[rr] = loc;
        s_there[rr] = a.trailers[rk] == nullptr ? 1 : 0;
      }
    }
#pragma unroll
    for (int i = 0; i < NB; i++) {
      mbar_init(full + i, 1);
      mbar_init(empty + i, NW);
    }
    mbar_init_fence();
    s_go = 0;
    issue_n(&tm, ring, full, 0, s_kmap, sg0, ns, kb_n);
  }
  float sc[NC];
  auto row_of = [&](int el) { return (sg0 + el / FR) * 16 + (el & 31) / 4 + (el & 64 ? 8 : 0); };
#pragma unroll
  for (int i = 0; i < NC; i++) sc[i] = tid + i * NT < ns * FR ? a.scale[row_of(tid + i * NT)] : 0.f;
  __syncthreads();
  int filled = 1, lag = 1;
  if (wid == 0) {
    if (lane == 0)
      while (!flag(&s_go)) {
        spin();
        if (filled < NB && filled < R_TOT && mbar_test(full + filled - 1, 0u))
          issue_n(&tm, ring, full, filled++, s_kmap, sg0, ns, kb_n);
      }
    if (filled == NB) lag = a.lag;
    __syncwarp();
  }
  pdl_wait();
  if (wid == 1 && lane == 0) set_flag(&s_go);
  if (dbg) dbg[1] = gtime();
  float c[G][NS][4], one[G][4];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int s = 0; s < NS; s++) c[g][s][0] = c[g][s][1] = c[g][s][2] = c[g][s][3] = 0.f;
  const uint32_t ones[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
  const int xn = lane >> 2, xq = lane & 3, xc = wid * KW * 32 + xq * 8;
  uint32_t *xs = (uint32_t *)(sm + RING_B) + (wid * KW * G * 8 + xn) * 16;
  const saddr_t xm = smem_u32(xs) + (saddr_t)((lane & 7) - xn) * 64 + (saddr_t)(lane >> 3) * 16;
  auto load_x_n = [&](int r, int sub, uint4 *v) {
    const int rk = s_rmap[r], loc = s_lmap[r];
    const bool ok_r = flag(&s_there[r]) == 1;
    const long long ld = a.ldx[rk];
    const uint16_t *p = a.xs[rk] + (long long)loc * a.xg + (long long)xn * ld + xc + sub * (NW * KW * 32);
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int kj = 0; kj < KW; kj++)
        v[g * KW + kj] = (ok_r && g * 8 + xn < T) ? ldcg4(p + (long long)g * 8 * ld + kj * 32)
                                                  : make_uint4(0u, 0u, 0u, 0u);
  };
  auto operands = [&](const uint4 *v, uint32_t *bb) {
    if (a.f16) {
#pragma unroll
      for (int kj = 0; kj < G * KW; kj++) *(uint4 *)&xs[kj * 128 + xq * 4] = v[kj];
    } else {
#pragma unroll
      for (int kj = 0; kj < G * KW; kj++) {
        const uint32_t v4[4] = {v[kj].x, v[kj].y, v[kj].z, v[kj].w};
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; e++) o[e] = f16x2(bf((uint16_t)(v4[e] & 0xffff)), bf((uint16_t)(v4[e] >> 16)));
        *(uint4 *)&xs[kj * 128 + xq * 4] = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
    __syncwarp();
#pragma unroll
    for (int kj = 0; kj < G * KW; kj++) ldm4(xm + kj * 512, bb + kj * 4);
  };
  const unsigned long long step_v = a.seq_ctr != nullptr ? *(const volatile unsigned long long *)a.seq_ctr : 0ull;
  const uint32_t seq = (uint32_t)(a.tag + step_v * 256ull);
  const unsigned F = a.seq_ctr != nullptr ? (unsigned)(step_v & 0x7fffffffull) : 0u;
  auto refill = [&](int r, int cur_lag) {
    for (const int end = min(R_TOT, r - cur_lag + NB + 1); filled < end; filled++) {
      if (filled >= NB) mbar_wait(empty + filled % NB, (uint32_t)((filled / NB - 1) & 1));
      issue_n(&tm, ring, full, filled, s_kmap, sg0, ns, kb_n);
    }
  };
  auto landed_n = [&](int r) {
    if (wid == 0) {
      if (lane == 0 && flag(&s_there[r]) == 0) {
        const int rk = s_rmap[r], loc = s_lmap[r];
        const uint8_t *tr = a.trailers[rk] + (long long)loc * a.tg;
        const uint64_t t0 = gtime();
        unsigned sp = 0u;
        int ok = 1;
        while ((uint32_t)ld_sys(tr + 24) != seq) {
          if ((++sp & 255u) != 0u) continue;
          const int g = give_up_n(t0, a.timeout_ns, a.status, F);
          if (g == 0) continue;
          if (g == 1 && a.status != nullptr) atomicAdd(a.status, 1);
          ok = 2;
          break;
        }
        __threadfence_system();
        set_flag_val(&s_there[r], ok);
      }
      __syncwarp();
    } else {
      wait_flag(&s_there[r]);
    }
  };
  uint4 xv[2][SUB][G * KW];
  int r_cur = 0;
  for (int s_idx = 0; s_idx < nr; s_idx++) {
    const int rk = rk_of_slot(s_idx, me);
    const int len = a.nrb[rk];
    if (s_idx == 1) {
      if (stp && tid == 0) {
        const unsigned long long t = gtime();
        if (blk == 0) a.stamps[1] = t;
        atomicMax(&a.stamps[3], t);
      }
      pdl_launch();
    }
#pragma unroll
    for (int g = 0; g < G; g++) one[g][0] = one[g][1] = one[g][2] = one[g][3] = 0.f;
    if (s_idx > 0 && tid == 0) refill(r_cur, 1);
    landed_n(r_cur);
    if (s_idx == 1 && stp && blk == 0 && tid == 0 && a.trailers[rk] != nullptr) {
      a.stamps[2] = gtime();
      a.stamps[5] = seq;
    }
#pragma unroll
    for (int sub = 0; sub < SUB; sub++) load_x_n(r_cur, sub, xv[0][sub]);
    for (int loc = 0; loc < len; loc++) {
      const int r = r_cur + loc, b = r % NB, cur = loc & 1, nxt = cur ^ 1;
#pragma unroll
      for (int sub = 0; sub < SUB; sub++) {
        uint32_t bb[G * KW * 4];
        operands(xv[cur][sub], bb);
        if (loc + 1 < len) {
          if (sub == 0) {
            landed_n(r + 1);
            if (stp && blk == 0 && tid == 0 && r + 1 == R_TOT - 1) a.stamps[7] = gtime();
          }
          load_x_n(r + 1, sub, xv[nxt][sub]);
        }
        if (sub == 0) {
          if (wid == 0 && lane < R_TOT && a.trailers[s_rmap[lane]] != nullptr && flag(&s_there[lane]) == 0) {
            const uint8_t *tr = a.trailers[s_rmap[lane]] + (long long)s_lmap[lane] * a.tg;
            if (ld_rlx(tr + 24) == seq) {
              (void)ld_sys(tr + 24);
              __threadfence_system();
              set_flag_val(&s_there[lane], 1);
            }
          }
          if (tid == 0) refill(r, s_idx ? 1 : lag);
          if (dbg && r < 30) dbg[2 + 2 * r] = gtime();
          mbar_wait(full + b, (uint32_t)((r / NB) & 1));
          if (dbg && r < 30) dbg[3 + 2 * r] = gtime();
        }
        const uint4 *buf = ring + b * NS * BK * 32 + lane;
        uint4 q4[KW][NS];
#pragma unroll
        for (int kj = 0; kj < KW; kj++)
#pragma unroll
          for (int s = 0; s < NS; s++) q4[kj][s] = buf[(s * BK + (sub * NW + wid) * KW + kj) * 32];
#pragma unroll
        for (int kj = 0; kj < KW; kj++)
#pragma unroll
          for (int t = 0; t < 2; t++)
#pragma unroll
            for (int s = 0; s < NS; s++) {
              uint32_t aa[4];
              dec_i8(t ? q4[kj][s].z : q4[kj][s].x, aa);
              dec_i8(t ? q4[kj][s].w : q4[kj][s].y, aa + 2);
#pragma unroll
              for (int g = 0; g < G; g++) {
                const uint32_t *bg = bb + (g * KW + kj) * 4 + 2 * t;
                mma_f16(c[g][s], aa, bg[0], bg[1]);
              }
            }
#pragma unroll
        for (int g = 0; g < G; g++)
#pragma unroll
          for (int t = 0; t < KW * 2; t++) mma_f16(one[g], ones, bb[g * KW * 4 + 2 * t], bb[g * KW * 4 + 2 * t + 1]);
        if (sub == SUB - 1 && lane == 0) mbar_arrive(empty + b);
      }
    }
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int s = 0; s < NS; s++)
#pragma unroll
        for (int e = 0; e < 4; e++) c[g][s][e] = fmaf(-OFS, one[g][e], c[g][s][e]);
    __syncthreads();
    float *red = (float *)(sm + RING_B);
#pragma unroll
    for (int g = 0; g < G; g++) {
#pragma unroll
      for (int s = 0; s < NS; s++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
          red[wid * FR + e * 32 + lane] = c[g][s][e];
          c[g][s][e] = 0.f;
        }
        __syncthreads();
        if (tid < FR) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < NW; w++) sum = fadd_rn(sum, red[w * FR + tid]);
          a.part[(((size_t)blk * nr + rk) * G + g) * NS * FR + s * FR + tid] = sum;
        }
        __syncthreads();
      }
    }
    r_cur += len;
  }
  if (dbg) dbg[62] = gtime();
#pragma unroll
  for (int i = 0; i < NC; i++) {
    const int el = tid + i * NT;
    if (el >= ns * FR) break;
#pragma unroll
    for (int g = 0; g < G; g++) {
      const int m = g * 8 + (lane & 3) * 2 + (el >> 5 & 1);
      if (m >= T) break;
      float acc = a.part[(((size_t)blk * nr + 0) * G + g) * NS * FR + el];
      for (int rk = 1; rk < nr; rk++)
        acc = fadd_rn(acc, a.part[(((size_t)blk * nr + rk) * G + g) * NS * FR + el]);
      a.y[(long long)m * a.N + row_of(el)] = to_bf(fmul_rn(acc, sc[i]));
    }
  }
  if (a.plan != nullptr && a.status != nullptr && blk == 0 && tid == 0) {
    const unsigned long long my_plan = *(const volatile unsigned long long *)a.plan;
    for (int rk = 0; rk < nr; rk++) {
      if (a.trailers[rk] == nullptr || flag(&s_there[s_rfirst[rk]]) != 1) continue;
      if (((*(const volatile unsigned long long *)(a.trailers[rk] + 16) ^ my_plan) & 0x00ffffffffffffffull) != 0ull)
        atomicAdd(a.status + 2, 1);
    }
  }
  if (stp && tid == 0) atomicMax(&a.stamps[4], (unsigned long long)gtime());
  if (dbg) dbg[63] = gtime();
}

template <int G>
__global__ void __launch_bounds__(ShapeX<G>::NT, 1) k_i8_rows_xa_n(const ArgsN a, const __grid_constant__ TMap tm) {
  constexpr int NW = ShapeX<G>::NW, NT = ShapeX<G>::NT, KW = ShapeX<G>::KW, SUB = ShapeX<G>::SUB, LA = ShapeX<G>::LA,
                NC = ShapeX<G>::NC, NB = ShapeX<G>::NB, RING_B = ShapeX<G>::RING_B;
  static_assert(NW * FR * 4 <= ShapeX<G>::XS_B && LA == SUB, "XA rank reduction fits inside xs");
#if defined(KDACORE_EMU)
  uint8_t *sm = KDACORE_SMEM();
  static uint64_t full[NB], empty[NB];
  static int s_there[I8R_MAX_RB], s_go;
  static int s_kmap[I8R_MAX_RB], s_rmap[I8R_MAX_RB], s_lmap[I8R_MAX_RB], s_rfirst[I8R_MAX_RANKS];
#else
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t full[NB], empty[NB];
  __shared__ int s_there[I8R_MAX_RB], s_go;
  __shared__ int s_kmap[I8R_MAX_RB], s_rmap[I8R_MAX_RB], s_lmap[I8R_MAX_RB], s_rfirst[I8R_MAX_RANKS];
#endif
  uint4 *ring = (uint4 *)sm;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int T = a.T, kb_n = a.K / 32, R_TOT = kb_n / BK;
  const int nr = a.n_ranks, me = a.me;
  unsigned long long *dbg = nullptr;
  if (a.rstamp != nullptr && tid == 0 && blockIdx.x % 140 == 0) dbg = a.rstamp + (blockIdx.x ? 64 : 0);
  if (dbg) dbg[0] = gtime();
  const int blk = blockIdx.x, sg0 = blk * NS, ns = min(NS, a.N / 16 - sg0);
  const bool stp = a.stamps != nullptr && a.seq_ctr != nullptr &&
                   (a.stamp_mask == 0u || (*(const volatile unsigned long long *)a.seq_ctr & a.stamp_mask) == 0ull);
  if (stp && blk == 0 && tid == 0) a.stamps[0] = gtime();
  if (tid == 0) {
    int rr = 0;
    for (int s_idx = 0; s_idx < nr; s_idx++) {
      const int rk = rk_of_slot(s_idx, me);
      s_rfirst[rk] = rr;
      for (int loc = 0; loc < a.nrb[rk]; loc++, rr++) {
        s_kmap[rr] = a.rb0[rk] + loc;
        s_rmap[rr] = rk;
        s_lmap[rr] = loc;
        s_there[rr] = a.trailers[rk] == nullptr ? 1 : 0;
      }
    }
#pragma unroll
    for (int i = 0; i < NB; i++) {
      mbar_init(full + i, 1);
      mbar_init(empty + i, NW);
    }
    mbar_init_fence();
    s_go = 0;
    issue_n(&tm, ring, full, 0, s_kmap, sg0, ns, kb_n, NB);
  }
  float sc[NC];
  auto row_of = [&](int el) { return (sg0 + el / FR) * 16 + (el & 31) / 4 + (el & 64 ? 8 : 0); };
#pragma unroll
  for (int i = 0; i < NC; i++) sc[i] = tid + i * NT < ns * FR ? a.scale[row_of(tid + i * NT)] : 0.f;
  __syncthreads();
  int filled = 1, lag = 1;
  if (wid == 0) {
    if (lane == 0)
      while (!flag(&s_go)) {
        spin();
        if (filled < NB && filled < R_TOT && mbar_test(full + filled - 1, 0u))
          issue_n(&tm, ring, full, filled++, s_kmap, sg0, ns, kb_n, NB);
      }
    if (filled == NB) lag = a.lag;
    __syncwarp();
  }
  pdl_wait();
  if (wid == 1 && lane == 0) set_flag(&s_go);
  if (dbg) dbg[1] = gtime();
  float c[G][NS][4];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int s = 0; s < NS; s++) c[g][s][0] = c[g][s][1] = c[g][s][2] = c[g][s][3] = 0.f;
  const int xn = lane >> 2, xq = lane & 3, xc = wid * KW * 32 + xq * 8;
  uint8_t *const xs = sm + RING_B + (size_t)wid * LA * G * KW * 512;
  const saddr_t xm = smem_u32(xs) + (saddr_t)(lane & 7) * 64 + (saddr_t)(lane >> 3) * 16;
  auto load_x_n = [&](int r, int sub, int q) {
    const int rk = s_rmap[r], loc = s_lmap[r];
    const bool ok_r = flag(&s_there[r]) == 1;
    const long long ld = a.ldx[rk];
    const uint16_t *p = a.xs[rk] + (long long)loc * a.xg + (long long)xn * ld + xc + sub * (NW * KW * 32);
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int kj = 0; kj < KW; kj++) {
        uint8_t *d = xs + (size_t)(q * G * KW + g * KW + kj) * 512 + xn * 64 + xq * 16;
        if (ok_r && g * 8 + xn < T) cp16(d, p + (long long)g * 8 * ld + kj * 32);
        else *(uint4 *)d = make_uint4(0u, 0u, 0u, 0u);
      }
    cp_commit();
  };
  auto operands = [&](int q, uint32_t *bb) {
    cp_wait<LA - 1>();
    __syncwarp();
#pragma unroll
    for (int kj = 0; kj < G * KW; kj++) ldm4(xm + (saddr_t)((q * G * KW + kj) * 512), bb + kj * 4);
    if (!a.f16) {
#pragma unroll
      for (int j = 0; j < G * KW * 4; j++) bb[j] = f16x2(bf((uint16_t)(bb[j] & 0xffff)), bf((uint16_t)(bb[j] >> 16)));
    }
  };
  const unsigned long long step_v = a.seq_ctr != nullptr ? *(const volatile unsigned long long *)a.seq_ctr : 0ull;
  const uint32_t seq = (uint32_t)(a.tag + step_v * 256ull);
  const unsigned F = a.seq_ctr != nullptr ? (unsigned)(step_v & 0x7fffffffull) : 0u;
  auto refill = [&](int r, int cur_lag) {
    for (const int end = min(R_TOT, r - cur_lag + NB + 1); filled < end; filled++) {
      if (filled >= NB) mbar_wait(empty + filled % NB, (uint32_t)((filled / NB - 1) & 1));
      issue_n(&tm, ring, full, filled, s_kmap, sg0, ns, kb_n, NB);
    }
  };
  auto landed_n = [&](int r) {
    if (wid == 0) {
      if (lane == 0 && flag(&s_there[r]) == 0) {
        const int rk = s_rmap[r], loc = s_lmap[r];
        const uint8_t *tr = a.trailers[rk] + (long long)loc * a.tg;
        const uint64_t t0 = gtime();
        unsigned sp = 0u;
        int ok = 1;
        while ((uint32_t)ld_sys(tr + 24) != seq) {
          if ((++sp & 255u) != 0u) continue;
          const int g = give_up_n(t0, a.timeout_ns, a.status, F);
          if (g == 0) continue;
          if (g == 1 && a.status != nullptr) atomicAdd(a.status, 1);
          ok = 2;
          break;
        }
        __threadfence_system();
        set_flag_val(&s_there[r], ok);
      }
      __syncwarp();
    } else {
      wait_flag(&s_there[r]);
    }
  };
  int r_cur = 0;
  for (int s_idx = 0; s_idx < nr; s_idx++) {
    const int rk = rk_of_slot(s_idx, me);
    const int len = a.nrb[rk];
    if (s_idx == 1) {
      if (stp && tid == 0) {
        const unsigned long long t = gtime();
        if (blk == 0) a.stamps[1] = t;
        atomicMax(&a.stamps[3], t);
      }
      pdl_launch();
    }
    if (s_idx > 0 && tid == 0) refill(r_cur, 1);
    landed_n(r_cur);
    if (s_idx == 1 && stp && blk == 0 && tid == 0 && a.trailers[rk] != nullptr) {
      a.stamps[2] = gtime();
      a.stamps[5] = seq;
    }
#pragma unroll
    for (int sub = 0; sub < SUB; sub++) load_x_n(r_cur, sub, sub);
    for (int loc = 0; loc < len; loc++) {
      const int r = r_cur + loc, b = r % NB;
#pragma unroll
      for (int sub = 0; sub < SUB; sub++) {
        uint32_t bb[G * KW * 4];
        operands(sub, bb);
        if (loc + 1 < len) {
          if (sub == 0) {
            landed_n(r + 1);
            if (stp && blk == 0 && tid == 0 && r + 1 == R_TOT - 1) a.stamps[7] = gtime();
          }
          load_x_n(r + 1, sub, sub);
        } else {
          cp_commit();
        }
        if (sub == 0) {
          if (wid == 0 && lane < R_TOT && a.trailers[s_rmap[lane]] != nullptr && flag(&s_there[lane]) == 0) {
            const uint8_t *tr = a.trailers[s_rmap[lane]] + (long long)s_lmap[lane] * a.tg;
            if (ld_rlx(tr + 24) == seq) {
              (void)ld_sys(tr + 24);
              __threadfence_system();
              set_flag_val(&s_there[lane], 1);
            }
          }
          if (tid == 0) refill(r, s_idx ? 1 : lag);
          if (dbg && r < 30) dbg[2 + 2 * r] = gtime();
          mbar_wait(full + b, (uint32_t)((r / NB) & 1));
          if (dbg && r < 30) dbg[3 + 2 * r] = gtime();
        }
        const uint4 *buf = ring + b * NS * BK * 32 + lane;
        uint4 q4[KW][NS];
#pragma unroll
        for (int kj = 0; kj < KW; kj++)
#pragma unroll
          for (int s = 0; s < NS; s++) q4[kj][s] = buf[(s * BK + (sub * NW + wid) * KW + kj) * 32];
#pragma unroll
        for (int kj = 0; kj < KW; kj++)
#pragma unroll
          for (int t = 0; t < 2; t++)
#pragma unroll
            for (int s = 0; s < NS; s++) {
              uint32_t aa[4];
              dec_i8x(t ? q4[kj][s].z : q4[kj][s].x, aa);
              dec_i8x(t ? q4[kj][s].w : q4[kj][s].y, aa + 2);
#pragma unroll
              for (int g = 0; g < G; g++) {
                const uint32_t *bg = bb + (g * KW + kj) * 4 + 2 * t;
                mma_f16(c[g][s], aa, bg[0], bg[1]);
              }
            }
        if (sub == SUB - 1 && lane == 0) mbar_arrive(empty + b);
      }
    }
    cp_wait<0>();
    __syncthreads();
    float *red = (float *)(sm + RING_B);
#pragma unroll
    for (int g = 0; g < G; g++) {
#pragma unroll
      for (int s = 0; s < NS; s++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
          red[wid * FR + e * 32 + lane] = c[g][s][e];
          c[g][s][e] = 0.f;
        }
        __syncthreads();
        if (tid < FR) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < NW; w++) sum = fadd_rn(sum, red[w * FR + tid]);
          a.part[(((size_t)blk * nr + rk) * G + g) * NS * FR + s * FR + tid] = sum;
        }
        __syncthreads();
      }
    }
    r_cur += len;
  }
  if (dbg) dbg[62] = gtime();
#pragma unroll
  for (int i = 0; i < NC; i++) {
    const int el = tid + i * NT;
    if (el >= ns * FR) break;
#pragma unroll
    for (int g = 0; g < G; g++) {
      const int m = g * 8 + (lane & 3) * 2 + (el >> 5 & 1);
      if (m >= T) break;
      float acc = a.part[(((size_t)blk * nr + 0) * G + g) * NS * FR + el];
      for (int rk = 1; rk < nr; rk++)
        acc = fadd_rn(acc, a.part[(((size_t)blk * nr + rk) * G + g) * NS * FR + el]);
      a.y[(long long)m * a.N + row_of(el)] = to_bf(fmul_rn(acc, sc[i]));
    }
  }
  if (a.plan != nullptr && a.status != nullptr && blk == 0 && tid == 0) {
    const unsigned long long my_plan = *(const volatile unsigned long long *)a.plan;
    for (int rk = 0; rk < nr; rk++) {
      if (a.trailers[rk] == nullptr || flag(&s_there[s_rfirst[rk]]) != 1) continue;
      if (((*(const volatile unsigned long long *)(a.trailers[rk] + 16) ^ my_plan) & 0x00ffffffffffffffull) != 0ull)
        atomicAdd(a.status + 2, 1);
    }
  }
  if (stp && tid == 0) atomicMax(&a.stamps[4], (unsigned long long)gtime());
  if (dbg) dbg[63] = gtime();
}


#if defined(KDACORE_EMU)
struct EmuRun { const Args *a; const TMap *tm; };
struct EmuRunN { const ArgsN *a; const TMap *tm; };
bool xa_takes_emu(const Args *a) { const char *e = getenv("K31_I8_ROWS_XA"); return a->T > 8 && e && e[0] == '1'; }
bool xa_takes_emu_n(const ArgsN *a) { const char *e = getenv("K31_I8_ROWS_XA"); return a->T > 8 && e && e[0] == '1'; }
void emu_body(void *p) {
  const EmuRun *r = (const EmuRun *)p;
  const int G = (r->a->T + 7) / 8;
  if (G > 1 && xa_takes_emu(r->a)) {
    if (G == 2) k_i8_rows_xa<2>(*r->a, *r->tm);
    else k_i8_rows_xa<3>(*r->a, *r->tm);
  } else if (G == 1) k_i8_rows<1>(*r->a, *r->tm);
  else if (G == 2) k_i8_rows<2>(*r->a, *r->tm);
  else k_i8_rows<3>(*r->a, *r->tm);
}
void emu_body_n(void *p) {
  const EmuRunN *r = (const EmuRunN *)p;
  const int G = (r->a->T + 7) / 8;
  if (G > 1 && xa_takes_emu_n(r->a)) {
    if (G == 2) k_i8_rows_xa_n<2>(*r->a, *r->tm);
    else k_i8_rows_xa_n<3>(*r->a, *r->tm);
  } else if (G == 1) k_i8_rows_n<1>(*r->a, *r->tm);
  else if (G == 2) k_i8_rows_n<2>(*r->a, *r->tm);
  else k_i8_rows_n<3>(*r->a, *r->tm);
}
#endif

}  // namespace i8rows

using namespace i8rows;

extern "C" {

int i8rows_args_size(void) { return (int)sizeof(Args); }
int i8rows_args_n_size(void) { return (int)sizeof(ArgsN); }

// shared memory per block
long long i8rows_smem(int T) { return (long long)RING_B + (T <= 8 ? Shape<1>::XS_B : T <= 16 ? Shape<2>::XS_B : Shape<3>::XS_B); }
// K31_I8_ROWS_XA=1 (read once): calls of 9 - 24 rows of F16 x take k_i8_rows_xa
static bool xa_on() {
  static const bool on = [] { const char *e = getenv("K31_I8_ROWS_XA"); return e != nullptr && e[0] == '1'; }();
  return on;
}
static bool xa_takes(const Args *a) { return a->T > 8 && xa_on(); }
#ifndef KDACORE_EMU
static bool xa_takes_n(const ArgsN *a) { return a->T > 8 && xa_on(); }
#endif
long long i8rows_smem_xa(int T) {
  return T <= 16 ? (long long)ShapeX<2>::RING_B + ShapeX<2>::XS_B : (long long)ShapeX<3>::RING_B + ShapeX<3>::XS_B;
}

bool i8rows_fits(int T, int N, int K) {
  static_assert(RING_B + Shape<1>::XS_B <= 226 * 1024 && Shape<2>::XS_B <= Shape<1>::XS_B && Shape<3>::XS_B <= Shape<1>::XS_B, "shared memory");
  static_assert(ShapeX<3>::RING_B + ShapeX<3>::XS_B <= 226 * 1024 && ShapeX<2>::RING_B + ShapeX<2>::XS_B <= 226 * 1024 &&
                2 * 16 * 3 * NS * FR * 4 <= ShapeX<3>::RING_B && 2 * 16 * 2 * NS * FR * 4 <= ShapeX<2>::RING_B, "shared memory (XA)");
  return T >= 1 && T <= MAXT && N % 64 == 0 && K % (2 * RP * BK * 32) == 0 && K >= BK * 32 * NB && K <= 2 * MAXR * BK * 32;
}

bool i8rows_fits_n(int T, int N, int K, int n_ranks) {
  return T >= 1 && T <= MAXT && N % 64 == 0 && K % (BK * 32) == 0 && K >= BK * 32 * NB &&
         K <= I8R_MAX_RB * BK * 32 && n_ranks >= 2 && n_ranks <= I8R_MAX_RANKS;
}

// the weights' tensor map (128 bytes into `tm`): packed codes [N / 64][K / 32][4 strips][512 B] as a 2-D tensor of FP32
// rows of 512 elements, boxes of one strip by BK k-blocks; on the calling thread's CUDA context
int i8rows_map(void *tm, const void *w, int N, int K) {
#if defined(KDACORE_EMU)
  *(TMap *)tm = kda_emu::tmap(w, 2048, 512, BK);
  return 0;
#else
  typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                            const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static enc_t enc = [] {
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return h ? (enc_t)dlsym(h, "cuTensorMapEncodeTiled") : (enc_t) nullptr;
  }();
  if (!enc) return -1;
  const cuuint64_t dims[2] = {512, (cuuint64_t)(N / (16 * SPW)) * (cuuint64_t)(K / 32)}, strides[1] = {2048};
  const cuuint32_t box[2] = {128, (cuuint32_t)BK}, one[2] = {1, 1};
  alignas(64) CUtensorMap t;
  const CUresult e = enc(&t, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<void *>(w), dims, strides, box, one,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (e != CUDA_SUCCESS) return (int)e;
  *(CUtensorMap *)tm = t;
  return 0;
#endif
}

#if !defined(KDACORE_EMU)
static int launch(void *stream, const Args *a, const void *tm, int pdl) {
  auto go = [&](auto kernel, int NT) {
    const int smem = (int)(xa_takes(a) ? i8rows_smem_xa(a->T) : i8rows_smem(a->T));
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = dim3((a->N / 16 + NS - 1) / NS);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = (cudaStream_t)stream;
    cfg.attrs = at;
    cfg.numAttrs = pdl ? 1 : 0;
    alignas(64) CUtensorMap t = *(const CUtensorMap *)tm;
    return (int)cudaLaunchKernelEx(&cfg, kernel, *a, t);
  };
  if (a->T <= 8) return go(k_i8_rows<1>, Shape<1>::NT);
  if (xa_takes(a)) return a->T <= 16 ? go(k_i8_rows_xa<2>, ShapeX<2>::NT) : go(k_i8_rows_xa<3>, ShapeX<3>::NT);
  if (a->T <= 16) return go(k_i8_rows<2>, Shape<2>::NT);
  return go(k_i8_rows<3>, Shape<3>::NT);
}

static int launch_n(void *stream, const ArgsN *a, const void *tm, int pdl) {
  auto go = [&](auto kernel, int NT) {
    const int smem = (int)(xa_takes_n(a) ? i8rows_smem_xa(a->T) : i8rows_smem(a->T));
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = dim3((a->N / 16 + NS - 1) / NS);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = (cudaStream_t)stream;
    cfg.attrs = at;
    cfg.numAttrs = pdl ? 1 : 0;
    alignas(64) CUtensorMap t = *(const CUtensorMap *)tm;
    return (int)cudaLaunchKernelEx(&cfg, kernel, *a, t);
  };
  if (a->T <= 8) return go(k_i8_rows_n<1>, Shape<1>::NT);
  if (xa_takes_n(a)) return a->T <= 16 ? go(k_i8_rows_xa_n<2>, ShapeX<2>::NT) : go(k_i8_rows_xa_n<3>, ShapeX<3>::NT);
  if (a->T <= 16) return go(k_i8_rows_n<2>, Shape<2>::NT);
  return go(k_i8_rows_n<3>, Shape<3>::NT);
}
#endif

// K31_CARVEOUT: the share (%) of an SM's 256 KB asked for as shared memory (a block joins an SM only if the split that
// the SM has suits its kernel)
int i8rows_carveout(int pct) {
#if defined(KDACORE_EMU)
  return 0;
#else
  int rc = 0;
  auto set = [&](auto kernel) {
    const int e = (int)cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    if (rc == 0) rc = e;
  };
  set(k_i8_rows<1>);
  set(k_i8_rows<2>);
  set(k_i8_rows<3>);
  set(k_i8_rows_xa<2>);
  set(k_i8_rows_xa<3>);
  set(k_i8_rows_n<1>);
  set(k_i8_rows_n<2>);
  set(k_i8_rows_n<3>);
  set(k_i8_rows_xa_n<2>);
  set(k_i8_rows_xa_n<3>);
  return rc;
#endif
}

int i8rows_launch(void *stream, const void *args, const void *tm, int pdl) {
  const Args *a = (const Args *)args;
  if (!i8rows_fits(a->T, a->N, a->K) || a->lag < 1 || a->lag > 2) return 1;                // cudaErrorInvalidValue
#if defined(KDACORE_EMU)
  EmuRun run{a, (const TMap *)tm};
  for (int b = 0; b < (a->N / 16 + NS - 1) / NS; b++) {
    blockIdx.x = b;
    const bool xa = xa_takes_emu(a);
    if (!kda_emu::run_block(a->T <= 8 ? Shape<1>::NT : xa ? ShapeX<2>::NT : Shape<2>::NT,
                            (size_t)(xa ? i8rows_smem_xa(a->T) : i8rows_smem(a->T)), emu_body, &run)) return 2;
  }
  return 0;
#else
  return launch(stream, a, tm, pdl);
#endif
}

int i8rows_launch_n(void *stream, const void *args, const void *tm, int pdl) {
  if (args == nullptr) return 1;
  const ArgsN *a = (const ArgsN *)args;
  if (!i8rows_fits_n(a->T, a->N, a->K, a->n_ranks) || a->me < 0 || a->me >= a->n_ranks || a->lag < 1 || a->lag > 2 ||
      a->scale == nullptr || a->y == nullptr || a->part == nullptr)
    return 1;
  const int r_tot = a->K / (BK * 32);
  int sum_rb = 0;
  for (int r = 0; r < a->n_ranks; r++) {
    if (a->xs[r] == nullptr || a->nrb[r] < 1 || a->rb0[r] < 0 || a->rb0[r] + a->nrb[r] > r_tot) return 1;
    sum_rb += a->nrb[r];
  }
  if (sum_rb != r_tot) return 1;
#if defined(KDACORE_EMU)
  EmuRunN run{a, (const TMap *)tm};
  for (int b = 0; b < (a->N / 16 + NS - 1) / NS; b++) {
    blockIdx.x = b;
    const bool xa = xa_takes_emu_n(a);
    const int nt = a->T <= 8 ? Shape<1>::NT : xa ? ShapeX<2>::NT : (a->T <= 16 ? Shape<2>::NT : Shape<3>::NT);
    if (!kda_emu::run_block(nt, (size_t)(xa ? i8rows_smem_xa(a->T) : i8rows_smem(a->T)), emu_body_n, &run))
      return 2;
  }
  return 0;
#else
  return launch_n(stream, a, tm, pdl);
#endif
}

}  // extern "C"
