// K31_DRAFT_LIN (docs/draft-lin.md): the drafter's linears, int8 GEMVs of up to 8 rows with their neighbours inside.
//
//   y[t][n] = scale[n] sum_k (q[n][k] - 128) x[t][k]
//
//   x: the rows as they are (PLAIN), normed (NORM: h w / rms(h), rms from the sums of squares that the kernel writing h left)
//      or gated (GLU: silu(g) u, g and u the halves of a row of 2 K);
//   y: written (PUT), or added to the residual stream in place, whose sums of squares it leaves (ADD).
//
// The weights are the int8 GEMV's packed codes (w8i.quantize, SPW 4): per group of 64 output rows, K / 32 k-blocks of 2 KB,
// each four strips of 16 rows, 512 bytes: the mma.sync m16n8k16 fragments of dense_i8.cu. A block (one per SM) owns NS strips
// over all of K, so nothing is reduced across blocks. The weights stream through NB buffers in 192 KB of shared memory by
// tensor copies (one a strip), the first buffers' before the programmatic-launch wait; x's columns are loaded three rounds
// ahead and staged as f16 pairs a round ahead (i8rows.cu's scheme). Every sum runs in a fixed order.
#include <stdint.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <dlfcn.h>

#define DEV __device__ __forceinline__

namespace draftlin {

constexpr int NW = 16, NT = NW * 32, MAXT = 8;         // warps and threads per block; rows
constexpr int LA = 3;                                  // rounds x is loaded ahead
constexpr int RING_B = 192 * 1024, STB = 512;          // the ring; bytes of a strip's k-block
enum { PLAIN, NORM, GLU };
enum { PUT, ADD };

struct Args {                                          // draftlin.py _Args
  const float *scale;                                  // [N]
  const uint16_t *x, *xw;                              // BF16 rows, ldx apart; NORM: the norm's weight [K]
  const float *ssq;                                    // NORM: [nssq][MAXT]: the rows' sums of squares, in parts
  uint16_t *y;                                         // BF16 rows, ldy apart
  float *ssq_out;                                      // ADD: [blocks][MAXT]
  long long ldx, ldy;
  float eps;
  int T, N, K, nssq;
};

DEV uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV float lo(uint32_t w) { return __uint_as_float(w << 16); }
DEV float hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
DEV float bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
DEV uint16_t to_bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
DEV uint32_t f16x2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t *>(&h);
}
DEV void mma_f16(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 codes -> (c0, c2) and (c1, c3) - 128 as f16 pairs (dense_i8.cu)
DEV void dec_i8(uint32_t w, uint32_t *a) {
  uint32_t h0, h1;
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h0) : "r"(w));
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h1) : "r"(w >> 8));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[0]) : "r"(h0), "r"(0x64806480u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[1]) : "r"(h1), "r"(0x64806480u));
}
DEV void mbar_init(uint64_t *bar) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(bar))); }
DEV void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEV void mbar_expect(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint64_t *bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}\n" ::"r"(smem_u32(bar)), "r"(phase) : "memory");
}
DEV void tma2d(const CUtensorMap *tm, void *dst, uint32_t c0, uint32_t c1, uint64_t *bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
               "[%4];" ::"r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV uint4 ldcg4(const void *p) { return __ldcg((const uint4 *)p); }

// NS: strips per block; XM, YM: x's and y's kinds
template <int NS>
struct Geo {
  static constexpr int BK = NS <= 4 ? 16 : 8;          // k-blocks per buffer
  static constexpr int HS = NW / BK, WS = NS / HS;     // warps on one k-block; strips per warp
  static constexpr int BUF_B = NS * BK * STB, NB = RING_B / BUF_B;  // a buffer's bytes; buffers
  static constexpr int XC = BK * 32, XS = XC / 2 + 4;  // x's columns per round; words a row of them takes in shared memory
  static constexpr int SMEM = RING_B + 2 * MAXT * XS * 4;
};

template <int NS, int XM, int YM>
__global__ void __launch_bounds__(NT, 1) k_lin(const Args a, const __grid_constant__ CUtensorMap tm) {
  using G = Geo<NS>;
  constexpr int BK = G::BK, WS = G::WS, NB = G::NB, XC = G::XC, XS = G::XS;
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t full[NB];
  __shared__ float part[NW][MAXT];
  uint4 *ring = (uint4 *)sm;                           // [NB][NS][BK][32 lanes]
  uint32_t *xs = (uint32_t *)(sm + RING_B);            // [2][MAXT][XS]: f16 pairs
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, T = a.T;
  const int sg0 = blockIdx.x * NS, ns = min(NS, a.N / 16 - sg0), kb_n = a.K / 32, R = kb_n / BK;
  auto issue = [&](int r) {
    const int b = r % NB;
    mbar_expect(full + b, (uint32_t)(ns * BK * STB));
#pragma unroll
    for (int i = 0; i < NS; i++)
      if (i < ns)
        tma2d(&tm, sm + (b * NS + i) * BK * STB, (uint32_t)((sg0 + i) % 4 * (STB / 8)),
              (uint32_t)((sg0 + i) / 4 * kb_n + r * BK), full + b);
  };
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NB; i++) mbar_init(full + i);
    mbar_init_fence();
#pragma unroll
    for (int r = 0; r < NB; r++)
      if (r < R) issue(r);
  }
  // the thread's outputs: PER elements; strip ls, accumulator e, lane l -> row, m
  constexpr int PER = (NS * 128 + NT - 1) / NT;
  float sc[PER];
  int row[PER], mm[PER];
#pragma unroll
  for (int u = 0; u < PER; u++) {
    const int i = tid + u * NT, ls = i >> 7, e = (i >> 5) & 3, l = i & 31;
    row[u] = (sg0 + ls) * 16 + l / 4 + (e >= 2 ? 8 : 0);
    mm[u] = ls < ns ? (l & 3) * 2 + (e & 1) : MAXT;                // (MAXT: none)
    sc[u] = mm[u] < T ? a.scale[row[u]] : 0.f;
  }
  __syncthreads();                                                 // (the barriers are initialized)
  pdl_wait();
  // ---- x: thread i takes row i / (XC / 8)'s 8 columns i % (XC / 8) of every round
  const bool xl = tid < T * (XC / 8);
  const int xt = tid / (XC / 8), x8 = tid % (XC / 8);
  const uint16_t *xp = a.x + xt * a.ldx + x8 * 8, *x2 = XM == NORM ? a.xw + x8 * 8 : xp + a.K;
  uint4 xv[LA], xw[LA];
#pragma unroll
  for (int q = 0; q < LA; q++) {
    xv[q] = xw[q] = make_uint4(0u, 0u, 0u, 0u);
    if (xl && q < R) {
      xv[q] = ldcg4(xp + q * XC);
      if (XM != PLAIN) xw[q] = ldcg4(x2 + q * XC);
    }
  }
  float old[PER];                                                  // ADD: the residual stream's values
#pragma unroll
  for (int u = 0; u < PER; u++) {
    old[u] = 0.f;
    if (YM == ADD && mm[u] < T) old[u] = bf(__ldcg(a.y + mm[u] * a.ldy + row[u]));
  }
  float s = 1.f;                                                   // NORM: the thread's row's 1 / rms
  if (XM == NORM) {
    float4 v[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
    if (tid < a.nssq) {
      v[0] = __ldcg((const float4 *)(a.ssq + tid * MAXT));
      v[1] = __ldcg((const float4 *)(a.ssq + tid * MAXT + 4));
    }
    float q[MAXT] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
    for (int m = 0; m < MAXT; m++) {
#pragma unroll
      for (int o = 16; o; o >>= 1) q[m] += __shfl_xor_sync(~0u, q[m], o);
      if (lane == 0) part[wid][m] = q[m];
    }
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) sum += part[w][xt & (MAXT - 1)];
    s = rsqrtf(sum / (float)a.K + a.eps);
    __syncthreads();
  }
  float c[WS][4];
#pragma unroll
  for (int i = 0; i < WS; i++) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
  const int kw = wid % BK, s0 = wid / BK * WS;                     // the warp's k-block of a round, its first strip
  const int xn = lane / 4, kq = (lane % 4) * 2;
  const bool live = xn < T;
  // (a round's columns stay in the register their load was issued into: moving them on would wait for the load)
  for (int r0 = 0; r0 < R; r0 += LA) {
#pragma unroll
    for (int q = 0; q < LA; q++) {
      const int r = r0 + q;
      if (r >= R) break;
      uint32_t *xr = xs + (r & 1) * MAXT * XS;
      if (xl) {
        const uint32_t v[4] = {xv[q].x, xv[q].y, xv[q].z, xv[q].w}, w[4] = {xw[q].x, xw[q].y, xw[q].z, xw[q].w};
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float p0 = lo(v[i]), p1 = hi(v[i]);
          if (XM == NORM) p0 = p0 * s * lo(w[i]), p1 = p1 * s * hi(w[i]);
          if (XM == GLU) p0 = p0 / (1.f + expf(-p0)) * lo(w[i]), p1 = p1 / (1.f + expf(-p1)) * hi(w[i]);
          o[i] = f16x2(p0, p1);
        }
        *(uint4 *)&xr[xt * XS + x8 * 4] = make_uint4(o[0], o[1], o[2], o[3]);
        if (r + LA < R) {
          xv[q] = ldcg4(xp + (r + LA) * XC);
          if (XM != PLAIN) xw[q] = ldcg4(x2 + (r + LA) * XC);
        }
      }
      __syncthreads();                                             // the round's x is there; the last round's buffer read
      if (tid == 0 && r > 0 && r - 1 + NB < R) issue(r - 1 + NB);
      const int b = r % NB;
      mbar_wait(full + b, (uint32_t)((r / NB) & 1));
      const uint32_t *xrow = xr + (live ? xn : 0) * XS;
      uint32_t bb[4];
#pragma unroll
      for (int t = 0; t < 2; t++) {
        bb[2 * t] = live ? xrow[(kw * 32 + t * 16 + kq) / 2] : 0u;
        bb[2 * t + 1] = live ? xrow[(kw * 32 + t * 16 + kq) / 2 + 4] : 0u;
      }
      uint4 w4[WS];
#pragma unroll
      for (int i = 0; i < WS; i++) {
        w4[i] = ring[((b * NS + s0 + i) * BK + kw) * 32 + lane];
      }
#pragma unroll
      for (int i = 0; i < WS; i++) {
        const uint32_t ww[4] = {w4[i].x, w4[i].y, w4[i].z, w4[i].w};
#pragma unroll
        for (int t = 0; t < 2; t++) {
          uint32_t aa[4];
          dec_i8(ww[2 * t], aa);
          dec_i8(ww[2 * t + 1], aa + 2);
          mma_f16(c[i], aa, bb[2 * t], bb[2 * t + 1]);
        }
      }
    }
  }
  pdl_launch();                                                    // (the next kernel may start)
  __syncthreads();                                                 // the ring is dead: the warps' sums overlay it
  float *red = (float *)sm;                                        // [BK][NS][4][32]
#pragma unroll
  for (int i = 0; i < WS; i++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[((kw * NS + s0 + i) * 4 + e) * 32 + lane] = c[i][e];
  __syncthreads();
  float sq = 0.f;
#pragma unroll
  for (int u = 0; u < PER; u++)
    if (mm[u] < T) {
      const int i = tid + u * NT;
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < BK; k++) v += red[k * NS * 128 + i];
      uint16_t o = to_bf(v * sc[u]);
      if (YM == ADD) {
        o = to_bf(old[u] + bf(o));
        const float f = bf(o);
        sq += f * f;
      }
      a.y[mm[u] * a.ldy + row[u]] = o;
    }
  if (YM == ADD) {                                                 // (NS <= 4: warp w holds strip w / 4's accumulator w % 4)
#pragma unroll
    for (int o = 16; o > 2; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
    if (lane < 4) part[wid][lane] = sq;
    __syncthreads();
    if (tid < MAXT) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW; w++)
        if ((w & 1) == (tid & 1)) v += part[w][tid >> 1];
      a.ssq_out[blockIdx.x * MAXT + tid] = tid < T ? v : 0.f;
    }
  }
}

template <int NS, int XM, int YM>
int launch(cudaStream_t st, const Args *a, const CUtensorMap &tm, int pdl) {
  cudaError_t e = cudaFuncSetAttribute(k_lin<NS, XM, YM>, cudaFuncAttributeMaxDynamicSharedMemorySize, Geo<NS>::SMEM);
  if (e != cudaSuccess) return (int)e;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3((a->N / 16 + NS - 1) / NS);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = (size_t)Geo<NS>::SMEM;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, k_lin<NS, XM, YM>, *a, tm);
}

}  // namespace draftlin

using namespace draftlin;

extern "C" {

// strips of 16 rows a block takes, for N rows (0: not a shape these kernels take)
int draftlin_strips(int N, int K) {
  if (N % 64 || K % 512) return 0;
  const int s = N / 16;
  return s <= 3 * 152 ? 3 : s <= 4 * 152 ? 4 : s <= 12 * 152 ? 12 : 0;
}

int draftlin_sizes(int which) {
  const int v[] = {(int)sizeof(Args), MAXT, Geo<3>::SMEM, Geo<4>::SMEM, Geo<12>::SMEM};
  return which >= 0 && which < 5 ? v[which] : -1;
}

int draftlin_blocks(int N, int K) {
  const int ns = draftlin_strips(N, K);
  return ns ? (N / 16 + ns - 1) / ns : 0;
}

// the weights' tensor map (128 bytes into `tm`): packed codes [N / 64][K / 32][4 strips][512 B] in rows of four strips, boxes
// of one strip by a buffer's k-blocks
int draftlin_map(void *tm, const void *w, int N, int K) {
  typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                            const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static enc_t enc = [] {
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return h ? (enc_t)dlsym(h, "cuTensorMapEncodeTiled") : (enc_t) nullptr;
  }();
  if (!enc) return -1;
  const int ns = draftlin_strips(N, K);
  if (!ns) return -2;
  const cuuint64_t dims[2] = {4 * STB / 8, (cuuint64_t)(N / 64) * (cuuint64_t)(K / 32)}, strides[1] = {4 * STB};
  const cuuint32_t box[2] = {STB / 8, (cuuint32_t)(ns <= 4 ? Geo<4>::BK : Geo<12>::BK)}, one[2] = {1, 1};
  alignas(64) CUtensorMap t;
  const CUresult e = enc(&t, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, const_cast<void *>(w), dims, strides, box, one,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (e != CUDA_SUCCESS) return (int)e;
  *(CUtensorMap *)tm = t;
  return 0;
}

int draftlin_launch(void *stream, const void *args, const void *tmap, int xm, int ym, int pdl) {
  const Args *a = (const Args *)args;
  const int ns = draftlin_strips(a->N, a->K);
  if (a->T < 1 || a->T > MAXT || !ns) return 1;
  alignas(64) CUtensorMap t = *(const CUtensorMap *)tmap;
  const cudaStream_t st = (cudaStream_t)stream;
  if (ns == 3) {
    if (ym == PUT) return xm == GLU ? launch<3, GLU, PUT>(st, a, t, pdl) : xm == PLAIN ? launch<3, PLAIN, PUT>(st, a, t, pdl) : 1;
    return xm == GLU ? launch<3, GLU, ADD>(st, a, t, pdl) : xm == PLAIN ? launch<3, PLAIN, ADD>(st, a, t, pdl) : 1;
  }
  if (ym != PUT || xm == GLU) return 1;
  if (ns == 4) return xm == PLAIN ? launch<4, PLAIN, PUT>(st, a, t, pdl) : launch<4, NORM, PUT>(st, a, t, pdl);
  return xm == PLAIN ? launch<12, PLAIN, PUT>(st, a, t, pdl) : launch<12, NORM, PUT>(st, a, t, pdl);
}

}  // extern "C"
