// K31_MXPROJ (docs/in-proj.md, the sixth form): the KDA input projection of a decode call for one station's heads
// (docs/kda-heads.md): y = x W^T for 194 of W's 386 tiles of 128 rows (W 49,408 x 7,168 in MXFP4, E2M1 codes with one UE8M0
// scale per 32 columns), x up to 24 rows in MXFP8 (the codes armx8_kernel.py or mxfp4dg's _mx8 made). What the overlay of
// DeepGEMM's FP8 x FP4 GEMM computes, in the form of decmoe.cu:
//   - 76 pairs of SMs. A pair has one tile of 256 rows of its own, and before it a share of the 21 that are left (a
//     stretch of their columns; the pair that finishes a tile's last part adds the parts up in their order);
//   - x stays in shared memory for the whole call (DeepGEMM reads it again for every block of 128 columns on every SM);
//   - the first weights are on their way before the previous kernel has ended: only x waits for that.
#include <cuda_bf16.h>

#include "tc.cuh"

namespace mxproj {

using namespace tc;

constexpr int NP = 76;                       // pairs of SMs
constexpr int KB = 56;                       // blocks of 128 columns
constexpr int TILES = 97, LEFT = TILES - NP; // tiles of 256 rows of a station; those past one per pair
constexpr int NT = 224;                      // warps: 0 the copies, 1 the tensor cores, 2 the weights' scales, 3-6 the sums
constexpr int NF = 28;                       // the pairs that end first (the core's blocks go where they were)
constexpr int PARTS = 8;                     // parts of a left-over tile at most

struct Args {                                // k31_engine/mxproj.py _Args has the same fields
  const uint8_t *x;                          // x's E4M3 codes [T][ldx]
  const uint32_t *xs;                        // its scales, four per word [KB][xs_row]
  uint16_t *out;                             // BF16 [T][ld]: row u of W in column u
  float *part;                               // scratch: [2 LEFT tiles of 128][PARTS][128][TT]
  uint32_t *cnt;                             // scratch, 0 between calls: parts done per left-over tile of 128
  unsigned long long *stamps;                // diagnostics: 8 times (ns) per block, or null
  long long ldx, xs_row, ld;
  int T, station;
  int light;                                 // the blocks the first NF pairs have less than the others
  int trig;                                  // 1: the next kernel may launch as soon as this one has started
};

struct HeadsArgs {                           // k31_engine/mxproj.py _HeadsArgs (72 bytes): arbitrary (h0, nh) with 2*nh+1 <= NP
  const uint8_t *x;
  const uint32_t *xs;
  uint16_t *out;
  unsigned long long *stamps;
  long long ldx, xs_row, ld;
  int T, h0, nh, trig;
};
static_assert(sizeof(HeadsArgs) == 72, "HeadsArgs: mxproj.py _HeadsArgs has the same 72 bytes");

// row tile (128 rows) i of the station's 194: q, k, v, gate of its 48 heads, then f_a and beta
DEV int row_tile(int station, int i) { return i < 192 ? (i / 48) * 96 + station * 48 + i % 48 : 384 + i - 192; }
// row tile (128 rows) i of 4 * nh + 2: q, k, v, gate of heads [h0, h0 + nh), then f_a (384) and beta (385)
DEV int row_tile_h(int h0, int nh, int i) { return i < 4 * nh ? (i / nh) * 96 + h0 + (i % nh) : 384 + i - 4 * nh; }

// the left-over tiles' LEFT x KB blocks in a line: where pair c's begin
HD int start(int c, int light) {
  constexpr int U = LEFT * KB;
  const int a = NF * (U - (NP - NF) * light) / NP;       // the first NF pairs' together
  return c < NF ? c * a / NF : a + (c - NF) * (U - a) / (NP - NF);
}

template <int TT>
struct alignas(1024) Sm {
  static constexpr int N = TT <= 16 ? 16 : 32;          // columns per tensor-core instruction (rows of the call)
  static constexpr int HR = N / 2;                      // of which each CTA's memory holds half
  static constexpr int NST = TT <= 16 ? 8 : 5;          // stages of the ring
  uint8_t w[NST][128 * 128];                            // weight codes, 16 in the low half of every 16 bytes
  uint8_t x[KB][HR * 128];                              // x
  uint32_t sfw[NST][128];                               // the weights' scales
  uint32_t sfx[KB * TT + 32][4];                        // x's: row t's for block k in line k TT + t (a copy into tensor
                                                        // memory takes 32 lines; word 0 counts)
  uint64_t full[NST], empty[NST], sfull[NST], xfull, tfull[3];
  int pc[2][2];                                         // [segment]: its part's index, the tile's parts
  int flag;
  uint32_t tmem;
};

// TT: the most rows of x (8, 16 or 24)
template <int TT>
__global__ void __launch_bounds__(NT, 1) k_mxproj(const Args a, const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap ms) {
  using S = Sm<TT>;
  constexpr int N = S::N, HR = S::HR, NST = S::NST;
  // tensor memory's columns: three sets of sums (the two stretches of left-over tiles, the own tile), the weights'
  // scales, x's for every block
  // (an instruction takes its scales from four columns at a multiple of four)
  constexpr int C_W = 3 * N, C_X = C_W + 4, COLS = 512;
  extern __shared__ __align__(1024) uint8_t sm_[];
  S &sm = *reinterpret_cast<S *>(sm_);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, rank = blockIdx.x & 1, c = blockIdx.x >> 1;
  const bool lead = rank == 0;
  const int T = a.T;
  unsigned long long *const stp = a.stamps != nullptr ? a.stamps + (size_t)blockIdx.x * 8 : nullptr;
#define STAMP(cond, i) do { if (stp != nullptr && (cond)) stp[i] = gtime(); } while (0)
  STAMP(tid == 0, 0);
  if (a.trig && tid == 0) pdl_launch();
  if (tid < 4) sm.pc[tid >> 1][tid & 1] = 0;
  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
      mb_init(sm.full + i, 4);                          // both CTAs' copies and both CTAs' scales
      mb_init(sm.empty + i, 1);
      mb_init(sm.sfull + i, 1);
    }
    for (int i = 0; i < 3; i++) mb_init(sm.tfull + i, 1);
    mb_init(&sm.xfull, 2);                              // both CTAs' x
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_sync();
  if (wid == 1) asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(su(&sm.tmem)), "r"(COLS) : "memory");
  __syncthreads();
  const uint32_t tm = *(volatile uint32_t *)&sm.tmem;

  // this pair's blocks in order: b = p0 .. p1 - 1 of the left-over tiles' line, then the own tile's
  const int p0 = start(c, a.light), p1 = start(c + 1, a.light), nl = p1 - p0, R = nl + KB;
  if (wid == 0) {                                        // ---------------------------------------- the copies
    if (elect()) {
#pragma unroll 1
      for (int g = 0; g < R; g++) {
        const int s = g % NST, b = p0 + g;
        const int tile = g < nl ? NP + b / KB : c, k = g < nl ? b % KB : g - nl;
        const uint32_t row = (uint32_t)row_tile(a.station, 2 * tile + rank) * 128u;
        mb_wait(sm.empty + s, ((g / NST) & 1) ^ 1);
        tma<1, true>(&ms, sm.sfw[s], row, (uint32_t)k, sm.sfull + s);
        mb_expect(sm.sfull + s, 512u);
        tma<2, true>(&mw, sm.w[s], (uint32_t)k * 128u, row, sm.full + s);
        if (lead) mb_expect(sm.full + s, 2u * 8192u);
        else mb_arrive_lead(sm.full + s);
        STAMP(g == NST - 1, 1);
      }
    }
  } else if (wid == 2) {                                 // ---------------------------------------- the weights' scales
#pragma unroll 1
    for (int g = 0; g < R; g++) {                        // (row r of 128: word r -> word r / 32 of line r % 32)
      const int s = g % NST;
      mb_wait(sm.sfull + s, (g / NST) & 1);
      uint32_t v[4];
#pragma unroll
      for (int i = 0; i < 4; i++) v[i] = *(volatile uint32_t *)&sm.sfw[s][i * 32 + lane];
      __syncwarp();
      *(uint4 *)&sm.sfw[s][lane * 4] = make_uint4(v[0], v[1], v[2], v[3]);
      fence_async();
      __syncwarp();
      if (lane == 0) mb_arrive_lead(sm.full + s);
    }
  } else if (wid == 1) {                                 // ---------------------------------------- the tensor cores
    if (lead && elect()) {
      const cute::UMMA::InstrDescriptorBlockScaled id0 =
          cute::UMMA::make_instr_desc_block_scaled<cutlass::detail::float_e2m1_unpacksmem_t, cutlass::float_e4m3_t, float,
                                                   cutlass::float_ue8m0_t, 256, N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
      const uint32_t aw = su(sm.w), ax = su(sm.x), asw = su(sm.sfw);
      mb_wait(&sm.xfull, 0);                             // x is there, in both CTAs
      tm_after_sync();
      STAMP(true, 2);
#pragma unroll 1
      for (int k = 0; k < KB; k++) tm_cp<false>(tm + C_X + 4 * k, sf_desc(su(sm.sfx[k * TT])));
#pragma unroll 1
      for (int g = 0; g < R; g++) {
        const int s = g % NST, b = p0 + g;
        const bool own = g >= nl;
        const int k = own ? g - nl : b % KB, q = own ? 2 : b / KB - p0 / KB;
        const bool first = own ? g == nl : g == 0 || k == 0, last = own ? g == R - 1 : g == nl - 1 || k == KB - 1;
        mb_wait(sm.full + s, (g / NST) & 1);
        tm_after_sync();
        tm_cp<false>(tm + C_W, sf_desc(asw + s * 512u));
#pragma unroll
        for (int z = 0; z < 4; z++) {                    // 32 columns per instruction
          cute::UMMA::InstrDescriptorBlockScaled id = id0;
          id.a_sf_id_ = z;
          id.b_sf_id_ = z;
          tm_mma(tm + q * N, op_desc(aw + s * 16384u + 32u * z), op_desc(ax + k * (HR * 128u) + 32u * z), (uint32_t)id, tm + C_W, tm + C_X + 4 * k,
                 (uint32_t)(!first || z > 0));
        }
        tm_commit(sm.empty + s);
        if (last) tm_commit(sm.tfull + q);
      }
      STAMP(true, 3);
    }
  } else if (wid < 7) {                                  // ---------------------------------------- x, then the sums
    const int w = wid & 3, i = w * 32 + lane;            // (the warps of quarter w read tensor memory's rows 32 w ..)
    pdl_wait();
    {
      constexpr int SN = (TT * KB + 127) / 128, XN = (HR * KB * 8 + 127) / 128;
      uint32_t sf[SN];
#pragma unroll
      for (int p = 0; p < SN; p++) {
        const int u = i + p * 128, t = u / KB;
        sf[p] = t < T ? a.xs[(u - t * KB) * a.xs_row + t] : 0u;
      }
#pragma unroll 1
      for (int p = 0; p < XN; p++) {
        const int u = i + p * 128, r = u / (KB * 8), b = u - r * KB * 8, t = rank * HR + r;
        if (r < HR && t < T)
          cp16(&sm.x[b >> 3][(r >> 3) * 1024 + (r & 7) * 128 + (((b & 7) ^ (r & 7)) << 4)], a.x + t * a.ldx + b * 16);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
      for (int p = 0; p < SN; p++) {
        const int u = i + p * 128, t = u / KB, k = u - t * KB;
        if (t < TT) sm.sfx[k * TT + t][0] = sf[p];
      }
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      fence_async();
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (i == 0) mb_arrive_lead(&sm.xfull);
    }
    // the parts of the left-over tiles: how many pairs have one, and which is this pair's (thread i looks at pair i)
    const int b0 = i < NP ? start(i, a.light) : 0, b1 = i < NP ? start(i + 1, a.light) : 0;
#pragma unroll 1
    for (int q = 0; q < 2; q++) {
      const int t = p0 / KB + q;                         // the segment's tile
      const bool in = b0 < b1 && b0 < (t + 1) * KB && b1 > t * KB;
      const uint32_t all = __ballot_sync(0xFFFFFFFFu, in), low = __ballot_sync(0xFFFFFFFFu, in && i < c);
      if (lane == 0) {
        atomicAdd(&sm.pc[q][0], __popc(low));
        atomicAdd(&sm.pc[q][1], __popc(all));
      }
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
#pragma unroll 1
    for (int q = 0; q < 3; q++) {                        // the two stretches, the own tile
      const int lt = p0 / KB + q;
      if (q < 2 && !(p0 < p1 && p0 < (lt + 1) * KB && p1 > lt * KB)) continue;
      mb_wait(sm.tfull + q, 0);
      tm_after_sync();
      uint32_t v[TT];
#pragma unroll
      for (int t = 0; t < TT; t += 8) tm_ld8(tm + q * N + t, v + t);
      tm_wait_ld();
      float y[TT];
#pragma unroll
      for (int t = 0; t < TT; t++) y[t] = __uint_as_float(v[t]);
      if (q < 2) {
        const int o = 2 * lt + rank, np = sm.pc[q][1];
        float *const po = a.part + (size_t)o * PARTS * 128 * TT;
        float4 *d4 = (float4 *)(po + (size_t)(sm.pc[q][0] * 128 + i) * TT);
#pragma unroll
        for (int t = 0; t < TT; t += 4) d4[t / 4] = make_float4(y[t], y[t + 1], y[t + 2], y[t + 3]);
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (i == 0) {
          __threadfence();
          sm.flag = atomicAdd(a.cnt + o, 1u) + 1u == (uint32_t)np;
          __threadfence();
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (!*(volatile int *)&sm.flag) continue;
        // the tile's last part: all of them, in order
#pragma unroll
        for (int t = 0; t < TT; t++) y[t] = 0.f;
#pragma unroll 2
        for (int p = 0; p < np; p++) {
          const float4 *s4 = (const float4 *)(po + (size_t)(p * 128 + i) * TT);
#pragma unroll
          for (int t = 0; t < TT; t += 4) {
            const float4 f = s4[t / 4];
            y[t] += f.x, y[t + 1] += f.y, y[t + 2] += f.z, y[t + 3] += f.w;
          }
        }
        if (i == 0) a.cnt[o] = 0u;
      }
      uint16_t *o = a.out + row_tile(a.station, 2 * (q < 2 ? NP + lt : c) + rank) * 128 + i;
#pragma unroll
      for (int t = 0; t < TT; t++)
        if (t < T) {
          const __nv_bfloat16 h = __float2bfloat16_rn(y[t]);
          o[t * a.ld] = *(const uint16_t *)&h;
        }
      STAMP(i == 0, 4 + q);
    }
  }
  __syncthreads();
  cluster_sync();
  if (wid == 1) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tm), "r"(COLS));
  STAMP(tid == 0, 7);
#undef STAMP
}

template <int TT>
__global__ void __launch_bounds__(NT, 1) k_mxproj_heads(const HeadsArgs a, const __grid_constant__ CUtensorMap mw,
                                                        const __grid_constant__ CUtensorMap ms) {
  // General N-way head-slice input projection for nh <= 32 (TILES = 2 * nh + 1 <= NP = 76 -> LEFT = 0):
  // gridDim = 2 * (2 * nh + 1), each pair owns one 256-row tile with zero left-over tiles or scratch traffic.
  using S = Sm<TT>;
  constexpr int N = S::N, HR = S::HR, NST = S::NST;
  constexpr int C_W = 3 * N, C_X = C_W + 4, COLS = 512;
  extern __shared__ __align__(1024) uint8_t sm_[];
  S &sm = *reinterpret_cast<S *>(sm_);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, rank = blockIdx.x & 1, c = blockIdx.x >> 1;
  const bool lead = rank == 0;
  const int T = a.T;
  unsigned long long *const stp = a.stamps != nullptr ? a.stamps + (size_t)blockIdx.x * 8 : nullptr;
#define STAMP(cond, i) do { if (stp != nullptr && (cond)) stp[i] = gtime(); } while (0)
  STAMP(tid == 0, 0);
  if (a.trig && tid == 0) pdl_launch();
  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
      mb_init(sm.full + i, 4);
      mb_init(sm.empty + i, 1);
      mb_init(sm.sfull + i, 1);
    }
    mb_init(sm.tfull + 2, 1);
    mb_init(&sm.xfull, 2);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_sync();
  if (wid == 1) asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(su(&sm.tmem)), "r"(COLS) : "memory");
  __syncthreads();
  const uint32_t tm = *(volatile uint32_t *)&sm.tmem;
  const uint32_t row = (uint32_t)row_tile_h(a.h0, a.nh, 2 * c + rank) * 128u;
  if (wid == 0) {
    if (elect()) {
#pragma unroll 1
      for (int g = 0; g < KB; g++) {
        const int s = g % NST;
        mb_wait(sm.empty + s, ((g / NST) & 1) ^ 1);
        tma<1, true>(&ms, sm.sfw[s], row, (uint32_t)g, sm.sfull + s);
        mb_expect(sm.sfull + s, 512u);
        tma<2, true>(&mw, sm.w[s], (uint32_t)g * 128u, row, sm.full + s);
        if (lead) mb_expect(sm.full + s, 2u * 8192u);
        else mb_arrive_lead(sm.full + s);
        STAMP(g == NST - 1, 1);
      }
    }
  } else if (wid == 2) {
#pragma unroll 1
    for (int g = 0; g < KB; g++) {
      const int s = g % NST;
      mb_wait(sm.sfull + s, (g / NST) & 1);
      uint32_t v[4];
#pragma unroll
      for (int i = 0; i < 4; i++) v[i] = *(volatile uint32_t *)&sm.sfw[s][i * 32 + lane];
      __syncwarp();
      *(uint4 *)&sm.sfw[s][lane * 4] = make_uint4(v[0], v[1], v[2], v[3]);
      fence_async();
      __syncwarp();
      if (lane == 0) mb_arrive_lead(sm.full + s);
    }
  } else if (wid == 1) {
    if (lead && elect()) {
      const cute::UMMA::InstrDescriptorBlockScaled id0 =
          cute::UMMA::make_instr_desc_block_scaled<cutlass::detail::float_e2m1_unpacksmem_t, cutlass::float_e4m3_t, float,
                                                   cutlass::float_ue8m0_t, 256, N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
      const uint32_t aw = su(sm.w), ax = su(sm.x), asw = su(sm.sfw);
      mb_wait(&sm.xfull, 0);
      tm_after_sync();
      STAMP(true, 2);
#pragma unroll 1
      for (int k = 0; k < KB; k++) tm_cp<false>(tm + C_X + 4 * k, sf_desc(su(sm.sfx[k * TT])));
#pragma unroll 1
      for (int g = 0; g < KB; g++) {
        const int s = g % NST;
        mb_wait(sm.full + s, (g / NST) & 1);
        tm_after_sync();
        tm_cp<false>(tm + C_W, sf_desc(asw + s * 512u));
#pragma unroll
        for (int z = 0; z < 4; z++) {
          cute::UMMA::InstrDescriptorBlockScaled id = id0;
          id.a_sf_id_ = z;
          id.b_sf_id_ = z;
          tm_mma(tm + 2 * N, op_desc(aw + s * 16384u + 32u * z), op_desc(ax + g * (HR * 128u) + 32u * z), (uint32_t)id,
                 tm + C_W, tm + C_X + 4 * g, (uint32_t)(g > 0 || z > 0));
        }
        tm_commit(sm.empty + s);
        if (g == KB - 1) tm_commit(sm.tfull + 2);
      }
      STAMP(true, 3);
    }
  } else if (wid < 7) {
    const int w = wid & 3, i = w * 32 + lane;
    pdl_wait();
    {
      constexpr int SN = (TT * KB + 127) / 128, XN = (HR * KB * 8 + 127) / 128;
      uint32_t sf[SN];
#pragma unroll
      for (int p = 0; p < SN; p++) {
        const int u = i + p * 128, t = u / KB;
        sf[p] = t < T ? a.xs[(u - t * KB) * a.xs_row + t] : 0u;
      }
#pragma unroll 1
      for (int p = 0; p < XN; p++) {
        const int u = i + p * 128, r = u / (KB * 8), b = u - r * KB * 8, t = rank * HR + r;
        if (r < HR && t < T)
          cp16(&sm.x[b >> 3][(r >> 3) * 1024 + (r & 7) * 128 + (((b & 7) ^ (r & 7)) << 4)], a.x + t * a.ldx + b * 16);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
      for (int p = 0; p < SN; p++) {
        const int u = i + p * 128, t = u / KB, k = u - t * KB;
        if (t < TT) sm.sfx[k * TT + t][0] = sf[p];
      }
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      fence_async();
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (i == 0) mb_arrive_lead(&sm.xfull);
    }
    mb_wait(sm.tfull + 2, 0);
    tm_after_sync();
    uint32_t v[TT];
#pragma unroll
    for (int t = 0; t < TT; t += 8) tm_ld8(tm + 2 * N + t, v + t);
    tm_wait_ld();
    uint16_t *o = a.out + row + i;
#pragma unroll
    for (int t = 0; t < TT; t++)
      if (t < T) {
        const __nv_bfloat16 h = __float2bfloat16_rn(__uint_as_float(v[t]));
        o[t * a.ld] = *(const uint16_t *)&h;
      }
    STAMP(i == 0, 6);
  }
  __syncthreads();
  cluster_sync();
  if (wid == 1) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tm), "r"(COLS));
  STAMP(tid == 0, 7);
#undef STAMP
}

template <int TT>
int launch_heads(cudaStream_t st, const HeadsArgs *a, const CUtensorMap *m, int pdl) {
  const int smem = (int)sizeof(Sm<TT>);
  cudaError_t e = cudaFuncSetAttribute(k_mxproj_heads<TT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e != cudaSuccess) return (int)e;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim = {2, 1, 1};
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  const int tiles = 2 * a->nh + 1;
  cfg.gridDim = dim3(2 * tiles);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  return (int)cudaLaunchKernelEx(&cfg, k_mxproj_heads<TT>, *a, m[0], m[1]);
}

template <int TT>
int launch(cudaStream_t st, const Args *a, const CUtensorMap *m, int pdl) {
  const int smem = (int)sizeof(Sm<TT>);
  cudaError_t e = cudaFuncSetAttribute(k_mxproj<TT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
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
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  return (int)cudaLaunchKernelEx(&cfg, k_mxproj<TT>, *a, m[0], m[1]);
}

}  // namespace mxproj

using namespace mxproj;

extern "C" {

int mxproj_args_size(void) { return (int)sizeof(Args); }
int mxproj_heads_args_size(void) { return (int)sizeof(HeadsArgs); }
int mxproj_smem(int tt) { return (int)(tt <= 8 ? sizeof(Sm<8>) : tt <= 16 ? sizeof(Sm<16>) : sizeof(Sm<24>)); }
// bytes of the scratch buffers for calls of up to 24 rows: 0 part, 1 cnt
long long mxproj_scratch(int which) { return which == 0 ? 2ll * LEFT * PARTS * 128 * 24 * 4 : 2 * LEFT * 4; }
// the weight's tensor maps: codes [49408][3584 bytes], packed scales int32 [56][49408]
int mxproj_maps(void *out, const void *codes, const void *sf) {
  CUtensorMap *m = (CUtensorMap *)out;
  int rc = map_of(m, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, codes, 128 * KB, 49408, 64 * KB, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!rc) rc = map_of(m + 1, CU_TENSOR_MAP_DATA_TYPE_UINT32, sf, 49408, KB, 49408 * 4, 128, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
  return rc;
}
int mxproj_launch(void *stream, const void *args, const void *maps, int pdl) {
  const Args *a = (const Args *)args;
  if (a->T < 1 || a->T > 24 || a->station < 0 || a->station > 1 || a->light < 0 || a->light > 12) return -1;
  alignas(64) CUtensorMap m[2];
  for (int i = 0; i < 2; i++) m[i] = ((const CUtensorMap *)maps)[i];
  cudaStream_t st = (cudaStream_t)stream;
  return a->T <= 8 ? launch<8>(st, a, m, pdl) : a->T <= 16 ? launch<16>(st, a, m, pdl) : launch<24>(st, a, m, pdl);
}
int mxproj_launch_heads(void *stream, const void *args, const void *maps, int pdl) {
  const HeadsArgs *a = (const HeadsArgs *)args;
  if (a->T < 1 || a->T > 24 || a->h0 < 0 || a->nh < 8 || (a->nh % 8) != 0 || a->h0 + a->nh > 96 ||
      2 * a->nh + 1 > NP)
    return -1;
  alignas(64) CUtensorMap m[2];
  for (int i = 0; i < 2; i++) m[i] = ((const CUtensorMap *)maps)[i];
  cudaStream_t st = (cudaStream_t)stream;
  return a->T <= 8 ? launch_heads<8>(st, a, m, pdl)
                   : a->T <= 16 ? launch_heads<16>(st, a, m, pdl) : launch_heads<24>(st, a, m, pdl);
}
int mxproj_carveout(int pct) {
  cudaError_t e = cudaFuncSetAttribute(k_mxproj<8>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mxproj<16>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mxproj<24>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mxproj_heads<8>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mxproj_heads<16>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mxproj_heads<24>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  return (int)e;
}
int mxproj_start(int c, int light) { return start(c, light); }      // for the CPU test

}  // extern "C"
