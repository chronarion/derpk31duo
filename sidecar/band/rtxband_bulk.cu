// The bulk band request of a prompt chunk on the RTX, whole (K31_BAND_BULK2=1; band/bulk.py): the GB300's rows in, the
// work list, the two linears, the sum per row, the result out, in one call from the sidecar's loop (rtxbulk_serve).
//
// Against the first bulk path (rtxband.cu's launches of 16 units of 8 rows, planned with torch ops, a float32 result):
//   * a unit is up to 32 picks of one expert (24 where the GPU has less than 118 KB of shared memory for a block): a
//     warp reads a row tile's weights once and multiplies them with four (three) groups of 8 rows (the MMA's N), so
//     the expert's record is read and expanded a quarter as often;
//   * all units' linear 1 are one launch and all units' linear 2 the next: nobody waits inside a launch;
//   * the work list is made by the CPU (bulk_plan below) while the rows cross the link;
//   * the result is bfloat16: half the bytes back.
// Every unit's rows get the first path's numbers bit for bit (the same MMAs in the same order, the same SiTU, FP8 cast
// and rounding); the sum per row adds the same values in the same order and is rounded to bfloat16 at the end.
// MegaMoE's arithmetic only (flags == FLAG_OUT_BF16): the caller takes the first path for anything else.
//
// Build (build.sh): nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a [-DBAND_K2=1] -shared -Xcompiler -fPIC
//                     -o librtxband_bulk[_k2].so rtxband_bulk.cu
#include "band_core.cuh"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

#ifndef BULK_W
#define BULK_W 16            // warps (row tiles at a time) per CTA
#endif
#ifndef BULK_REP
#define BULK_REP 2           // row tiles a warp computes one after the other from one copy of the rows
#endif

namespace {
using namespace band;

// GR: groups of 8 rows per unit (4 or 3: rtxbulk_make takes what fits), UR = 8 GR: rows per unit
constexpr int BW = BULK_W, BR = BULK_REP;
constexpr int BTH = BW * 32;
constexpr int BCT1 = RT1 / (BW * BR);          // linear-1 CTAs per unit (12)
constexpr int BCT2 = RT2 / (BW * BR);          // linear-2 CTAs per unit (7)
template <int GR> constexpr int SM1 = GR * XF_BYTES + BW * GR * MAXT * 4;   // shared memory: 120,320 (GR = 4), 90,240 (3)
template <int GR> constexpr int SM2 = GR * AQ_BYTES;                        // 101,376, 76,032
constexpr int PICKS = 16;                      // top-k
static_assert(RT1 % (BW * BR) == 0 && RT2 % (BW * BR) == 0 && BW % 4 == 0, "tiles per CTA");
static_assert(BAND_PF == 4, "four steps ahead");

struct BulkArgs {
  const uint8_t* store;   // the band's records, and one byte per slot (Bufs)
  const uint8_t* sbase;
  const uint8_t* xq;      // the chunk's rows: [T][3584] E4M3 codes, [T][112] UE8M0 scale codes
  const uint8_t* xs;
  const int* slot;        // [U] the units' band slots
  const int* rows;        // [U][UR] their rows (-1 = none)
  const float* w;         // [U][UR] and routing weights (0 = none)
  uint8_t* aq;            // [U][GR][AQ_BYTES] linear 2's input
  uint16_t* yu;           // [U][UR][3584] bfloat16: the weighted rows
  int sf_min;
  float alpha, beta;
};

#define BULK_MMA(BID, c, b0, b1, sb)                                                                                 \
  asm volatile(                                                                                                      \
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "          \
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {" #BID ", 0}, {%11}, {" #BID ", 0};\n"          \
      : "+f"((c)[0]), "+f"((c)[1]), "+f"((c)[2]), "+f"((c)[3])                                                       \
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb))

// gemm_tile for a unit's GR groups: group r's activation records lie at bp + r * NSTEP * BREC.
template <int GR, int NSTEP, bool X>
__device__ __forceinline__ void gemm_tile4(Ahead& q, const uint8_t* __restrict__ wc, const uint8_t* __restrict__ ws,
                                           uint32_t base4, const uint8_t* __restrict__ bp, int lane, float (&acc)[GR][4],
                                           const Patch* px) {
  constexpr int GB = NSTEP * BREC;
  const uint8_t* bx = bp + 32 * lane;
  const uint8_t* bs = bp + 1024 + 4 * (lane >> 2);
#pragma unroll 1
  for (int s0 = 0; s0 < NSTEP; s0 += BAND_PF) {
    const bool more = s0 + BAND_PF < NSTEP;
#pragma unroll
    for (int i = 0; i < BAND_PF; i++) {
#if BAND_K2
      const uint32_t s8 = q.s[i];
      uint32_t sa = (s8 | (s8 << 12)) & 0x000F000Fu;
      sa = ((sa | (sa << 6)) & 0x03030303u) + base4;
      if (X) {
        if (s0 + i == px->s0) sa = (sa & ~px->k0) | px->v0;
        if (s0 + i == px->s1) sa = (sa & ~px->k1) | px->v1;
      }
#else
      const uint32_t s16 = q.s[i];
      uint32_t sa = (s16 | (s16 << 8)) & 0x00FF00FFu;
      sa = ((sa | (sa << 4)) & 0x0F0F0F0Fu) + base4;
#endif
      uint4 x0[GR], x1[GR];
      uint32_t sb[GR];
#pragma unroll
      for (int r = 0; r < GR; r++) {
        x0[r] = *reinterpret_cast<const uint4*>(bx + r * GB + i * BREC);
        x1[r] = *reinterpret_cast<const uint4*>(bx + r * GB + i * BREC + 16);
        sb[r] = *reinterpret_cast<const uint32_t*>(bs + r * GB + i * BREC);
      }
      uint32_t a0, a1, a2, a3;
      BAND_EXPAND(q.c[i].x);
#pragma unroll
      for (int r = 0; r < GR; r++) BULK_MMA(0, acc[r], x0[r].x, x0[r].y, sb[r]);
      BAND_EXPAND(q.c[i].y);
#pragma unroll
      for (int r = 0; r < GR; r++) BULK_MMA(1, acc[r], x0[r].z, x0[r].w, sb[r]);
      BAND_EXPAND(q.c[i].z);
#pragma unroll
      for (int r = 0; r < GR; r++) BULK_MMA(2, acc[r], x1[r].x, x1[r].y, sb[r]);
      BAND_EXPAND(q.c[i].w);
#pragma unroll
      for (int r = 0; r < GR; r++) BULK_MMA(3, acc[r], x1[r].z, x1[r].w, sb[r]);
      if (more) {
        q.c[i] = *reinterpret_cast<const uint4*>(wc + (BAND_PF + i) * CSTEP);
        q.s[i] = ld_scales<false>(ws + (BAND_PF + i) * SSTEP);
      }
    }
    wc += BAND_PF * CSTEP; ws += BAND_PF * SSTEP; bx += BAND_PF * BREC; bs += BAND_PF * BREC;
  }
}

// Where row tile `tile` of a linear lies for this lane: its codes, its scale codes, its lowest scale code.
struct Tile { const uint8_t *wc, *ws; uint32_t base4; };
template <int KQ>
__device__ __forceinline__ Tile tile_at(const uint8_t* codes, const uint8_t* scales, int tile, int lane, uint32_t base_rec) {
  const int rr = (lane >> 2) + 8 * (lane & 1);             // the lane's weight row: g or g + 8
  Tile o;
  o.wc = codes + (long long)tile * (KQ * CSTEP) + 16 * lane;
#if BAND_K2
  const uint8_t* wst = scales + (long long)tile * (SHEAD + KQ * SSTEP);
  o.ws = wst + SHEAD + rr;
  o.base4 = (uint32_t)wst[rr] * 0x01010101u;
#else
  o.ws = scales + (long long)tile * (KQ * SSTEP) + 2 * rr;
  o.base4 = base_rec;
#endif
  return o;
}

__device__ __forceinline__ uint16_t bf16_bits(float v) {
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<const uint16_t*>(&b);
}

// Linear 1, SiTU and the FP8 cast of unit blockIdx.x / BCT1 (l1_body, GR groups at once).
template <int GR>
__global__ void __launch_bounds__(BTH, 1) bulk_l1(const BulkArgs a) {
  constexpr int UR = GR * MAXT;
  extern __shared__ __align__(16) uint8_t smem[];
  float* amax_s = reinterpret_cast<float*>(smem + GR * XF_BYTES);          // [BW][UR]
  const int u = blockIdx.x / BCT1, part = blockIdx.x % BCT1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int slot = a.slot[u];
  const uint8_t* rec = a.store + (long long)slot * REC_BYTES;
  const uint32_t sb0 = a.sbase[slot];                                      // BAND_K2: the record has exceptions
  const int tile0 = part * (BW * BR) + warp;
  Tile tl = tile_at<KQ1>(rec, rec + W13C, tile0, lane, sb0 * 0x01010101u);
  Ahead ahead;
  gemm_begin<false>(ahead, tl.wc, tl.ws);                                  // the first misses overlap the fill
  float ww[GR][2];
  const int* ru = a.rows + (long long)u * UR;
#pragma unroll
  for (int r = 0; r < GR; r++) {
    ww[r][0] = a.w[(long long)u * UR + r * MAXT + 2 * t];
    ww[r][1] = a.w[(long long)u * UR + r * MAXT + 2 * t + 1];
  }
  // the unit's rows in fragment order: an item is one row's 32 inputs (a K-block), 32 bytes -> four lanes' 8 bytes
  constexpr int KB = H / 32, ITEMS = UR * KB, B = 4;
  for (int i0 = tid; i0 < ITEMS; i0 += B * BTH) {
    uint4 v[B][2];
#pragma unroll
    for (int j = 0; j < B; j++) {
      const int i = i0 + j * BTH, r = i < ITEMS ? ru[i / KB] : -1;
      v[j][0] = v[j][1] = make_uint4(0u, 0u, 0u, 0u);
      if (r >= 0) {
        const uint8_t* p = a.xq + (long long)r * H + (i % KB) * 32;
        v[j][0] = *reinterpret_cast<const uint4*>(p);
        v[j][1] = *reinterpret_cast<const uint4*>(p + 16);
      }
    }
#pragma unroll
    for (int j = 0; j < B; j++) {
      const int i = i0 + j * BTH;
      if (i >= ITEMS) continue;
      const int q = i / KB, kb = i % KB;
      uint8_t* d = smem + (long long)((q >> 3) * KQ1 + (kb >> 2)) * BREC + (q & 7) * 128 + (kb & 3) * 8;
      const uint32_t lo[4] = {v[j][0].x, v[j][0].y, v[j][0].z, v[j][0].w}, hi[4] = {v[j][1].x, v[j][1].y, v[j][1].z, v[j][1].w};
#pragma unroll
      for (int k = 0; k < 4; k++) *reinterpret_cast<uint2*>(d + 32 * k) = make_uint2(lo[k], hi[k]);
    }
  }
  for (int i = tid; i < UR * KQ1; i += BTH) {
    const int q = i / KQ1, kq = i % KQ1, r = ru[q];
    *reinterpret_cast<uint32_t*>(smem + (long long)((q >> 3) * KQ1 + kq) * BREC + 1024 + 4 * (q & 7)) =
        r >= 0 ? *reinterpret_cast<const uint32_t*>(a.xs + (long long)r * (H / 32) + kq * 4) : 0u;
  }
  __syncthreads();
#pragma unroll 1
  for (int rep = 0; rep < BR; rep++) {
    const int tile = tile0 + rep * BW;
    float acc[GR][4];
#pragma unroll
    for (int r = 0; r < GR; r++) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
#if BAND_K2
    if (sb0) {
      const Patch px = lane_patch<false>(rec, tile >> 3, 16 * (tile & 7) + g + 8 * (t & 1));
      gemm_tile4<GR, KQ1, true>(ahead, tl.wc, tl.ws, tl.base4, smem, lane, acc, &px);
    } else
#endif
    gemm_tile4<GR, KQ1, false>(ahead, tl.wc, tl.ws, tl.base4, smem, lane, acc, nullptr);
    if (rep + 1 < BR) {
      tl = tile_at<KQ1>(rec, rec + W13C, tile + BW, lane, sb0 * 0x01010101u);
      gemm_begin<false>(ahead, tl.wc, tl.ws);
    }
    float v[GR][2], m[GR][2];
#pragma unroll
    for (int r = 0; r < GR; r++) {                         // gate(n, 2t), gate(n, 2t+1), up(n, 2t), up(n, 2t+1)
      v[r][0] = situ(round_bf16(acc[r][0]), round_bf16(acc[r][2]), a.alpha, a.beta, false) * ww[r][0];
      v[r][1] = situ(round_bf16(acc[r][1]), round_bf16(acc[r][3]), a.alpha, a.beta, false) * ww[r][1];
      m[r][0] = fabsf(v[r][0]);
      m[r][1] = fabsf(v[r][1]);
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        m[r][0] = fmaxf(m[r][0], __shfl_xor_sync(0xffffffffu, m[r][0], o));
        m[r][1] = fmaxf(m[r][1], __shfl_xor_sync(0xffffffffu, m[r][1], o));
      }
      if (g == 0) {
        amax_s[warp * UR + r * MAXT + 2 * t] = m[r][0];
        amax_s[warp * UR + r * MAXT + 2 * t + 1] = m[r][1];
      }
    }
    __syncthreads();
    const int wb = warp & ~3, kap = tile >> 2, n32 = 8 * (tile & 3) + g;
    const int off = ((n32 & 15) >> 2) * 32 + (kap & 3) * 8 + 4 * (n32 >> 4) + (n32 & 3);
#pragma unroll
    for (int r = 0; r < GR; r++) {
#pragma unroll
      for (int k = 0; k < 4; k++) {
        m[r][0] = fmaxf(m[r][0], amax_s[(wb + k) * UR + r * MAXT + 2 * t]);
        m[r][1] = fmaxf(m[r][1], amax_s[(wb + k) * UR + r * MAXT + 2 * t + 1]);
      }
      const uint32_t s0 = sf_code(m[r][0], a.sf_min), s1 = sf_code(m[r][1], a.sf_min);
      const float2 scaled = make_float2(v[r][0] * __uint_as_float((254u - s0) << 23), v[r][1] * __uint_as_float((254u - s1) << 23));
      const uint32_t q8 = __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3);
      uint8_t* arec = a.aq + (((long long)u * GR + r) * KQ2 + (kap >> 2)) * BREC;
      arec[(4 * (2 * t)) * 32 + off] = (uint8_t)(q8 & 0xFF);
      arec[(4 * (2 * t + 1)) * 32 + off] = (uint8_t)(q8 >> 8);
      if ((tile & 3) == 0 && g == 0) {
        arec[1024 + 4 * (2 * t) + (kap & 3)] = (uint8_t)s0;
        arec[1024 + 4 * (2 * t + 1) + (kap & 3)] = (uint8_t)s1;
      }
    }
    __syncthreads();
  }
}

// Linear 2 of unit blockIdx.x / BCT2 (l2_body with FLAG_PER_EXPERT | FLAG_OUT_BF16, GR groups at once).
template <int GR>
__global__ void __launch_bounds__(BTH, 1) bulk_l2(const BulkArgs a) {
  constexpr int UR = GR * MAXT;
  extern __shared__ __align__(16) uint8_t smem[];
  const int u = blockIdx.x / BCT2, part = blockIdx.x % BCT2;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int slot = a.slot[u];
  const uint8_t* rec = a.store + (long long)slot * REC_BYTES;
  const uint8_t* rec2 = rec + W13C + W13S;
  const uint32_t sb0 = a.sbase[slot];
  const int tile0 = part * (BW * BR) + warp;
  Tile tl = tile_at<KQ2>(rec2, rec2 + W2C, tile0, lane, sb0 * 0x01010101u);
  Ahead ahead;
  gemm_begin<false>(ahead, tl.wc, tl.ws);
  {
    const uint4* src = reinterpret_cast<const uint4*>(a.aq + (long long)u * (GR * AQ_BYTES));
    uint4* dst = reinterpret_cast<uint4*>(smem);
    constexpr int N = GR * AQ_BYTES / 16, B = 4;
    for (int i = tid; i < N; i += B * BTH) {
      uint4 v[B];
#pragma unroll
      for (int j = 0; j < B; j++) if (i + j * BTH < N) v[j] = src[i + j * BTH];
#pragma unroll
      for (int j = 0; j < B; j++) if (i + j * BTH < N) dst[i + j * BTH] = v[j];
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int rep = 0; rep < BR; rep++) {
    const int tile = tile0 + rep * BW;
    float acc[GR][4];
#pragma unroll
    for (int r = 0; r < GR; r++) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
#if BAND_K2
    if (sb0) {
      const Patch px = lane_patch<false>(rec, RT1 / 8 + (tile >> 3), 16 * (tile & 7) + g + 8 * (t & 1));
      gemm_tile4<GR, KQ2, true>(ahead, tl.wc, tl.ws, tl.base4, smem, lane, acc, &px);
    } else
#endif
    gemm_tile4<GR, KQ2, false>(ahead, tl.wc, tl.ws, tl.base4, smem, lane, acc, nullptr);
    if (rep + 1 < BR) {
      tl = tile_at<KQ2>(rec2, rec2 + W2C, tile + BW, lane, sb0 * 0x01010101u);
      gemm_begin<false>(ahead, tl.wc, tl.ws);
    }
#pragma unroll
    for (int r = 0; r < GR; r++) {                         // y(row, 2t), y(row, 2t+1), y(row+8, 2t), y(row+8, 2t+1)
      uint16_t* q0 = a.yu + ((long long)u * UR + r * MAXT + 2 * t) * H + tile * 16 + g;
      q0[0] = bf16_bits(acc[r][0]);
      q0[H] = bf16_bits(acc[r][1]);
      q0[8] = bf16_bits(acc[r][2]);
      q0[H + 8] = bf16_bits(acc[r][3]);
    }
  }
}

// out[t] = bf16(the float sum of its picks' rows yu[idx[t][k]], in list order); one CTA per row, -1 ends a list.
__global__ void bulk_gather(const uint16_t* __restrict__ yu, const int* __restrict__ idx, uint16_t* __restrict__ out) {
  const int t = blockIdx.x;
  const int* it = idx + (long long)t * PICKS;
  for (int c = threadIdx.x * 8; c < H; c += blockDim.x * 8) {
    float s[8];
#pragma unroll
    for (int k = 0; k < 8; k++) s[k] = 0.f;
    for (int k = 0; k < PICKS; k++) {
      const int j = it[k];
      if (j < 0) break;
      const uint4 v = *reinterpret_cast<const uint4*>(yu + (long long)j * H + c);
      const uint32_t p[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        s[2 * q] += __uint_as_float(p[q] << 16);           // a bfloat16's float has its bits on top
        s[2 * q + 1] += __uint_as_float(p[q] & 0xFFFF0000u);
      }
    }
    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; q++) o[q] = (uint32_t)bf16_bits(s[2 * q]) | ((uint32_t)bf16_bits(s[2 * q + 1]) << 16);
    *reinterpret_cast<uint4*>(out + (long long)t * H + c) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Server {
  const uint8_t *store, *sbase;
  const uint8_t *h_xq, *h_xs;                  // the segment (host memory, registered with CUDA by the caller)
  const int16_t* h_slot;
  const float* h_w;
  uint16_t* h_res;
  int max_rows;
  int gr, ur;                                  // groups and rows per unit
  uint8_t *xq, *xs;                            // device memory
  uint16_t* res;
  int *p_slot, *p_rows, *p_idx;                // the work list: pinned host memory, and its device copy
  float* p_w;
  int *d_slot, *d_rows, *d_idx;
  float* d_w;
  uint8_t* aq;
  uint16_t* yu;
  int cap;                                     // units the buffers hold
  cudaStream_t st;
  cudaEvent_t ev[4];
  std::vector<int> cnt, base, touched;
};

int room(Server& s, int U) {                   // buffers for U units (nothing of an earlier request is running)
  const int UR = s.ur, GR = s.gr;
  if (U <= s.cap) return 0;
  const int n = std::max(U + U / 4, 512);
  for (void* p : {(void*)s.p_slot, (void*)s.p_rows, (void*)s.p_w}) if (p) cudaFreeHost(p);
  for (void* p : {(void*)s.d_slot, (void*)s.d_rows, (void*)s.d_w, (void*)s.aq, (void*)s.yu}) if (p) cudaFree(p);
  s.p_slot = s.p_rows = s.d_slot = s.d_rows = nullptr;
  s.p_w = s.d_w = nullptr;
  s.aq = nullptr;
  s.yu = nullptr;
  s.cap = 0;
  cudaError_t e = cudaMallocHost((void**)&s.p_slot, (size_t)n * 4);
  if (!e) e = cudaMallocHost((void**)&s.p_rows, (size_t)n * UR * 4);
  if (!e) e = cudaMallocHost((void**)&s.p_w, (size_t)n * UR * 4);
  if (!e) e = cudaMalloc((void**)&s.d_slot, (size_t)n * 4);
  if (!e) e = cudaMalloc((void**)&s.d_rows, (size_t)n * UR * 4);
  if (!e) e = cudaMalloc((void**)&s.d_w, (size_t)n * UR * 4);
  if (!e) e = cudaMalloc((void**)&s.aq, (size_t)n * GR * AQ_BYTES);
  if (!e) e = cudaMalloc((void**)&s.yu, (size_t)n * UR * H * 2);
  if (!e) s.cap = n;
  return (int)e;
}

// The request's picks -> units of up to UR picks of one expert (store slots ascending, then rows ascending), and every
// row's picks in ascending unit order (the sum's order). Returns the units, or minus a CUDA error.
int bulk_plan(Server& s, int T, int* rc) {
  constexpr uint64_t NEG = 0x8000800080008000ull;
  const int UR = s.ur;
  *rc = 0;
  s.touched.clear();
  for (int t = 0; t < T; t++) {
    const int16_t* r = s.h_slot + (size_t)t * PICKS;
    uint64_t x[4];
    memcpy(x, r, 32);
    if ((x[0] & x[1] & x[2] & x[3] & NEG) == NEG) continue;                // no band pick in this row
    for (int k = 0; k < PICKS; k++)
      if (r[k] >= 0 && s.cnt[r[k]]++ == 0) s.touched.push_back(r[k]);
  }
  std::sort(s.touched.begin(), s.touched.end());
  int U = 0;
  for (int sl : s.touched) {
    s.base[sl] = U;
    U += (s.cnt[sl] + UR - 1) / UR;
  }
  if (U > s.cap && (*rc = room(s, U)) != 0) {
    for (int sl : s.touched) s.cnt[sl] = 0;
    return 0;
  }
  memset(s.p_rows, 0xFF, (size_t)U * UR * 4);
  memset(s.p_w, 0, (size_t)U * UR * 4);
  for (int sl : s.touched) {
    const int n = (s.cnt[sl] + UR - 1) / UR;
    for (int i = 0; i < n; i++) s.p_slot[s.base[sl] + i] = sl;
    s.cnt[sl] = 0;
  }
  for (int t = 0; t < T; t++) {
    const int16_t* r = s.h_slot + (size_t)t * PICKS;
    int* it = s.p_idx + (size_t)t * PICKS;
    uint64_t x[4];
    memcpy(x, r, 32);
    int n = 0;
    if ((x[0] & x[1] & x[2] & x[3] & NEG) != NEG)
      for (int k = 0; k < PICKS; k++) {
        if (r[k] < 0) continue;
        const int j = s.base[r[k]] * UR + s.cnt[r[k]]++;
        s.p_rows[j] = t;
        s.p_w[j] = s.h_w[(size_t)t * PICKS + k];
        int p = n++;
        for (; p > 0 && it[p - 1] > j; p--) it[p] = it[p - 1];
        it[p] = j;
      }
    if (n < PICKS) it[n] = -1;
  }
  for (int sl : s.touched) s.cnt[sl] = 0;
  return U;
}

int groups() {                                 // groups of 8 rows per unit that the current device has shared memory for
  int dev = 0, most = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
      cudaSuccess) return 3;
  return most >= std::max(SM1<4>, SM2<4>) ? 4 : 3;
}

}  // namespace

extern "C" {

// the record format this library was built for: 1 = hi2-k2; registers, shared memory per CTA and threads of the kernels
// of the current device (its shared memory decides the rows per unit: out[7])
void rtxbulk_info(int* out) {
  cudaFuncAttributes f;
  const int gr = groups();
  out[0] = BAND_K2;
  if (gr == 4) cudaFuncGetAttributes(&f, bulk_l1<4>); else cudaFuncGetAttributes(&f, bulk_l1<3>);
  out[1] = f.numRegs; out[2] = gr == 4 ? SM1<4> : SM1<3>; out[3] = BTH;
  if (gr == 4) cudaFuncGetAttributes(&f, bulk_l2<4>); else cudaFuncGetAttributes(&f, bulk_l2<3>);
  out[4] = f.numRegs; out[5] = gr == 4 ? SM2<4> : SM2<3>; out[6] = f.maxThreadsPerBlock;
  out[7] = gr * MAXT;
}

// store, sbase: the band's records and their bytes (device); seg: the bulk segment as this process maps it (registered
// with CUDA); offs: its [xq, xs, slot, w, result] offsets. Returns the server, or null with *rc.
void* rtxbulk_make(const void* store, const void* sbase, void* seg, const long long* offs, int max_rows, int* rc) {
  Server* s = new Server{};
  uint8_t* b = (uint8_t*)seg;
  s->store = (const uint8_t*)store; s->sbase = (const uint8_t*)sbase;
  s->h_xq = b + offs[0]; s->h_xs = b + offs[1]; s->h_slot = (const int16_t*)(b + offs[2]);
  s->h_w = (const float*)(b + offs[3]); s->h_res = (uint16_t*)(b + offs[4]);
  s->max_rows = max_rows;
  s->cnt.assign(32768, 0);
  s->base.assign(32768, 0);
  s->gr = groups();
  s->ur = s->gr * MAXT;
  const auto most = cudaFuncAttributeMaxDynamicSharedMemorySize;
  cudaError_t e = s->gr == 4 ? cudaFuncSetAttribute(bulk_l1<4>, most, SM1<4>) : cudaFuncSetAttribute(bulk_l1<3>, most, SM1<3>);
  if (!e) e = s->gr == 4 ? cudaFuncSetAttribute(bulk_l2<4>, most, SM2<4>) : cudaFuncSetAttribute(bulk_l2<3>, most, SM2<3>);
  if (!e) e = cudaMalloc((void**)&s->xq, (size_t)max_rows * H);
  if (!e) e = cudaMalloc((void**)&s->xs, (size_t)max_rows * (H / 32));
  if (!e) e = cudaMalloc((void**)&s->res, (size_t)max_rows * H * 2);
  if (!e) e = cudaMalloc((void**)&s->d_idx, (size_t)max_rows * PICKS * 4);
  if (!e) e = cudaMallocHost((void**)&s->p_idx, (size_t)max_rows * PICKS * 4);
  if (!e) e = cudaStreamCreateWithFlags(&s->st, cudaStreamNonBlocking);
  for (auto& v : s->ev) if (!e) e = cudaEventCreateWithFlags(&v, cudaEventDefault);
  if (!e) e = (cudaError_t)room(*s, 512);
  *rc = (int)e;
  return e ? nullptr : s;
}

// One request of T rows: returns 0 (or a CUDA error) with the result in the segment and *units (0: no band pick, nothing
// written). ms: [the CPU's plan, everything queued, done] since the start, then the GPU's [rows in, kernels, result out].
int rtxbulk_serve(void* h, int T, int sf_min, float alpha, float beta, int* units, double* ms) {
  Server& s = *(Server*)h;
  *units = 0;
  if (T < 1 || T > s.max_rows) return -1;
  const double t0 = now();
  cudaEventRecord(s.ev[0], s.st);
  cudaMemcpyAsync(s.xq, s.h_xq, (size_t)T * H, cudaMemcpyHostToDevice, s.st);
  cudaMemcpyAsync(s.xs, s.h_xs, (size_t)T * (H / 32), cudaMemcpyHostToDevice, s.st);
  int rc = 0;
  const int U = bulk_plan(s, T, &rc);
  ms[0] = 1e3 * (now() - t0);
  if (rc || U == 0) {
    cudaStreamSynchronize(s.st);
    ms[1] = ms[2] = 1e3 * (now() - t0);
    ms[3] = ms[4] = ms[5] = 0.0;
    return rc;
  }
  cudaMemcpyAsync(s.d_slot, s.p_slot, (size_t)U * 4, cudaMemcpyHostToDevice, s.st);
  cudaMemcpyAsync(s.d_rows, s.p_rows, (size_t)U * s.ur * 4, cudaMemcpyHostToDevice, s.st);
  cudaMemcpyAsync(s.d_w, s.p_w, (size_t)U * s.ur * 4, cudaMemcpyHostToDevice, s.st);
  cudaMemcpyAsync(s.d_idx, s.p_idx, (size_t)T * PICKS * 4, cudaMemcpyHostToDevice, s.st);
  cudaEventRecord(s.ev[1], s.st);
  const BulkArgs a{s.store, s.sbase, s.xq, s.xs, s.d_slot, s.d_rows, s.d_w, s.aq, s.yu, sf_min, alpha, beta};
  if (s.gr == 4) {
    bulk_l1<4><<<U * BCT1, BTH, SM1<4>, s.st>>>(a);
    bulk_l2<4><<<U * BCT2, BTH, SM2<4>, s.st>>>(a);
  } else {
    bulk_l1<3><<<U * BCT1, BTH, SM1<3>, s.st>>>(a);
    bulk_l2<3><<<U * BCT2, BTH, SM2<3>, s.st>>>(a);
  }
  bulk_gather<<<T, 224, 0, s.st>>>(s.yu, s.d_idx, s.res);
  cudaEventRecord(s.ev[2], s.st);
  cudaMemcpyAsync(s.h_res, s.res, (size_t)T * H * 2, cudaMemcpyDeviceToHost, s.st);
  cudaEventRecord(s.ev[3], s.st);
  cudaError_t e = cudaGetLastError();
  ms[1] = 1e3 * (now() - t0);
  if (e != cudaSuccess) { cudaStreamSynchronize(s.st); return (int)e; }
  while ((e = cudaEventQuery(s.ev[3])) == cudaErrorNotReady) {}
  ms[2] = 1e3 * (now() - t0);
  if (e != cudaSuccess) return (int)e;
  float v[3] = {0.f, 0.f, 0.f};
  for (int i = 0; i < 3; i++) cudaEventElapsedTime(&v[i], s.ev[i], s.ev[i + 1]);
  for (int i = 0; i < 3; i++) ms[3 + i] = v[i];
  *units = U;
  return 0;
}

}  // extern "C"
