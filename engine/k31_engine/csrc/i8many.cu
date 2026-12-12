// The int8 decode GEMV for 9 - 24 rows in one wave of blocks (K31_I8_MANY; docs/between-many.md, "Many rows").
//
//   y[t][n] = bf16( scale[n] * sum_k (q[n][k] - 128) x[t][k] )        (acc: bf16( y[t][n] + that ))
//
// dense_i8.cu's dense_i8_clm_kernel with another grid. Above 8 rows a block's threads need 128 registers, so an SM has room for two
// blocks, the GPU for 304; that kernel's grids of 336 to 448 (a block a group of 64 output rows, in clusters that split the inputs) run
// in two waves, the second on half the SMs. Here a block may take two groups (GB; half of its warps each, over twice the inputs), and
// the cluster size is what still fits one wave. Other sums than dense_i8's, so other bits in the last place where the grid differs; the
// same on every call and on both stations: a thread's products in the inputs' order, a block's warps, then the cluster's blocks in theirs.
//
// The weights are w8i.quantize's packed codes (SPW 4): per group of 64 output rows its K / 32 k-blocks of 2 KB, each four strips of 16
// rows in mma.sync m16n8k16 fragments. An mma takes 8 rows of x: MT tiles, each weight fragment read and decoded once for all of them.
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <dlfcn.h>
#include <stdint.h>

#include <algorithm>

#define DEV __device__ __forceinline__

namespace i8many {

constexpr int WPB = 8, SPW = 4, PD = 2;                  // warps a block, strips a group, k-blocks on their way to a warp
constexpr int FR = SPW * 4 * 32;                         // a group's and a tile's accumulators: 64 rows x 8
constexpr int MAXT = 24;

DEV void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 bytes -> (b0, b2) and (b1, b3) as f16x2, minus 128 (dense_i8.cu)
DEV void dec_i8(uint32_t w, uint32_t *a) {
  uint32_t h0, h1;
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h0) : "r"(w));
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h1) : "r"(w >> 8));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[0]) : "r"(h0), "r"(0x64806480u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[1]) : "r"(h1), "r"(0x64806480u));
}
DEV uint32_t bf2h2(uint32_t v) {                         // a bf16 pair -> the f16 pair the mma takes
  const half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u));
  return *reinterpret_cast<const uint32_t *>(&h);
}

struct Args {
  const uint4 *w;                                        // the codes of group 0's first k-block (of the slice)
  const float *scale;                                    // [N]
  const uint16_t *x;                                     // [M][ldx] bf16: the slice's K columns
  __nv_bfloat16 *y;                                      // [M][ldy]
  int M, N, K, acc;                                      // K: the slice's inputs; acc: y += the product
  int ldx, ldy, kbs;                                     // kbs: k-blocks between two groups' codes (the whole weight's K / 32)
};

// MT: tiles of 8 rows; GB: groups of 64 output rows a block
template <int MT, int GB>
__global__ void __launch_bounds__(WPB * 32, 2) k_i8_many(const Args A) {
  const uint4 *__restrict__ w = A.w;                     // (scale, y and the epilogue's numbers are read from the arguments where
  const uint16_t *__restrict__ x = A.x;                  // they are used: no register holds them through the loop)
  const int M = A.M, K = A.K;
  namespace cg = cooperative_groups;
  cg::cluster_group cl = cg::this_cluster();
  constexpr int WG = WPB / GB;                           // warps a group
  const int CS = (int)cl.num_blocks(), rank = (int)cl.block_rank();
  const int kb_n = K / 32, lane = threadIdx.x % 32, wid = threadIdx.x / 32, gi = wid / WG, wg = wid % WG;
  const int g0 = blockIdx.x / CS * GB;                   // the cluster's first group
  const int s0 = (int)((int64_t)kb_n * rank / CS), s1 = (int)((int64_t)kb_n * (rank + 1) / CS);
  const int a = s0 + (s1 - s0) * wg / WG, b = s0 + (s1 - s0) * (wg + 1) / WG, n = b - a;
  __shared__ float red[WPB][SPW * 4][33];
  __shared__ float part[MT][GB][FR];
  float c[MT][SPW][4];
#pragma unroll
  for (int r = 0; r < MT; r++)
#pragma unroll
    for (int s = 0; s < SPW; s++) c[r][s][0] = c[r][s][1] = c[r][s][2] = c[r][s][3] = 0.f;
  if (n > 0) {
    const uint4 *pf = w + ((size_t)(g0 + gi) * A.kbs + a) * 32 * SPW + lane;
    uint4 ring[PD][SPW];
#pragma unroll
    for (int i = 0; i < PD; i++) {
#pragma unroll
      for (int s = 0; s < SPW; s++) ring[i][s] = i < n ? __ldg(pf + s * 32) : make_uint4(0, 0, 0, 0);
      pf += 32 * SPW;
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");   // x comes from the previous kernel
    const int xn = lane / 4, kq = lane % 4, lt = (M - xn + 7) / 8;     // lt: this lane's tiles with a row of x
    const uint32_t *const xr = (const uint32_t *)(x + (size_t)xn * A.ldx) + kq;
    const size_t x8 = (size_t)A.ldx * 4;                 // (8 rows, in words)
    auto load = [&](int r, int kb) {
      if (r >= lt) return make_uint4(0u, 0u, 0u, 0u);
      const uint32_t *p = xr + r * x8 + kb * 16;
      return make_uint4(__ldg(p), __ldg(p + 4), __ldg(p + 8), __ldg(p + 12));
    };
    int kb = a;
    for (int done = 0; done < n; done += PD) {
#pragma unroll
      for (int j = 0; j < PD; j++) {
        if (done + j >= n) break;
        const bool more = done + j + PD < n;
        uint32_t bb[MT][4];
#pragma unroll
        for (int r = 0; r < MT; r++) {
          const uint4 v = load(r, kb);
          bb[r][0] = bf2h2(v.x), bb[r][1] = bf2h2(v.y), bb[r][2] = bf2h2(v.z), bb[r][3] = bf2h2(v.w);
        }
#pragma unroll
        for (int s = 0; s < SPW; s++) {
          const uint32_t ww[4] = {ring[j][s].x, ring[j][s].y, ring[j][s].z, ring[j][s].w};
#pragma unroll
          for (int t = 0; t < 2; t++) {
            uint32_t aa[4];
            dec_i8(ww[2 * t], aa);
            dec_i8(ww[2 * t + 1], aa + 2);
#pragma unroll
            for (int r = 0; r < MT; r++) mma16816(c[r][s], aa, bb[r][2 * t], bb[r][2 * t + 1]);
          }
          if (more) ring[j][s] = __ldg(pf + s * 32);
        }
        pf += 32 * SPW;
        ++kb;
      }
    }
  }
  asm volatile("griddepcontrol.launch_dependents;");
#pragma unroll
  for (int r = 0; r < MT; r++) {                         // a tile at a time through the same scratch
#pragma unroll
    for (int s = 0; s < SPW; s++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[wid][s * 4 + e][lane] = c[r][s][e];
    __syncthreads();
    for (int i = threadIdx.x; i < GB * FR; i += WPB * 32) {
      const int gq = i / FR, q = i % FR;
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < WG; k++) v += red[gq * WG + k][q / 32][q % 32];
      part[r][gq][q] = v;
    }
    __syncthreads();
  }
  cl.sync();
  // the cluster's blocks take turns at its (tile, group) pairs
  for (int u = threadIdx.x; u < MT * GB * FR; u += WPB * 32) {
    const int r = u / (GB * FR), gq = u / FR % GB, i = u % FR;
    if ((r * GB + gq) % CS != rank) continue;
    const int q = i / 32, l = i % 32, e = q % 4;
    const int row = (g0 + gq) * SPW * 16 + q / 4 * 16 + l / 4 + (e >= 2 ? 8 : 0), m = (l % 4) * 2 + (e & 1) + 8 * r;
    if (m >= M) continue;
    float v = 0.f;
    for (int k = 0; k < CS; k++) v += *cl.map_shared_rank(&part[r][gq][i], k);
    __nv_bfloat16 o = __float2bfloat16_rn(v * A.scale[row]);
    if (A.acc) o = __float2bfloat16_rn(__bfloat162float(A.y[(size_t)m * A.ldy + row]) + __bfloat162float(o));
    A.y[(size_t)m * A.ldy + row] = o;
  }
  cl.sync();
}

DEV void ldm4(uint32_t addr, uint32_t *d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr) : "memory");
}

// The same with x shared: a block's GB groups need the same slice of x, so it is loaded once a block, turned to f16 and kept in shared
// memory in the order of the matrix products' operands ([k-block][tile][8 rows][16 pairs], ldmatrix), before the first product.
template <int MT, int GB>
__global__ void __launch_bounds__(WPB * 32, 2) k_i8_many_s(const Args A) {
  const uint4 *__restrict__ w = A.w;
  const float *__restrict__ scale = A.scale;
  const uint16_t *__restrict__ x = A.x;
  __nv_bfloat16 *__restrict__ y = A.y;
  const int M = A.M, N = A.N, K = A.K, acc = A.acc;
  extern __shared__ __align__(16) uint8_t sm[];
  namespace cg = cooperative_groups;
  cg::cluster_group cl = cg::this_cluster();
  constexpr int WG = WPB / GB, PDS = MT <= 2 ? 3 : 2;
  const int CS = (int)cl.num_blocks(), rank = (int)cl.block_rank();
  const int kb_n = K / 32, lane = threadIdx.x % 32, wid = threadIdx.x / 32, gi = wid / WG, wg = wid % WG;
  const int g0 = blockIdx.x / CS * GB;
  const int s0 = (int)((int64_t)kb_n * rank / CS), s1 = (int)((int64_t)kb_n * (rank + 1) / CS);
  const int a = s0 + (s1 - s0) * wg / WG, b = s0 + (s1 - s0) * (wg + 1) / WG, n = b - a;
  const uint4 *pf = w + ((size_t)(g0 + gi) * A.kbs + a) * 32 * SPW + lane;
  const uint4 *const pend = pf + (size_t)n * 32 * SPW;
  uint4 ring[PDS][SPW];
#pragma unroll
  for (int i = 0; i < PDS; i++) {
#pragma unroll
    for (int s = 0; s < SPW; s++) ring[i][s] = pf < pend ? __ldg(pf + s * 32) : make_uint4(0, 0, 0, 0);
    pf += 32 * SPW;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");     // x comes from the previous kernel
  {
    constexpr int LX = 12;                               // a warp's loads of x on their way
    const int xn = lane / 4, kq = lane % 4, F = (s1 - s0) * MT;
    for (int f0 = wid; f0 < F; f0 += LX * WPB) {
      uint4 v[LX];
#pragma unroll
      for (int i = 0; i < LX; i++) {
        const int f = f0 + i * WPB, m = xn + 8 * (f % MT);
        v[i] = f < F && m < M ? __ldg((const uint4 *)(x + (size_t)m * A.ldx + (s0 + f / MT) * 32 + kq * 8)) : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int i = 0; i < LX; i++) {
        const int f = f0 + i * WPB;
        if (f < F) *(uint4 *)(sm + f * 512 + xn * 64 + kq * 16) = make_uint4(bf2h2(v[i].x), bf2h2(v[i].y), bf2h2(v[i].z), bf2h2(v[i].w));
      }
    }
  }
  __syncthreads();
  float c[MT][SPW][4];
#pragma unroll
  for (int r = 0; r < MT; r++)
#pragma unroll
    for (int s = 0; s < SPW; s++) c[r][s][0] = c[r][s][1] = c[r][s][2] = c[r][s][3] = 0.f;
  uint32_t xm = (uint32_t)__cvta_generic_to_shared(sm) + (a - s0) * MT * 512 + (lane & 7) * 64 + (lane >> 3) * 16;
  for (int done = 0; done < n; done += PDS) {
#pragma unroll
    for (int j = 0; j < PDS; j++) {
      if (done + j >= n) break;
      const bool more = pf < pend;
      uint32_t bb[MT][4];
#pragma unroll
      for (int r = 0; r < MT; r++) ldm4(xm + r * 512, bb[r]);
      xm += MT * 512;
#pragma unroll
      for (int s = 0; s < SPW; s++) {
        const uint32_t ww[4] = {ring[j][s].x, ring[j][s].y, ring[j][s].z, ring[j][s].w};
#pragma unroll
        for (int t = 0; t < 2; t++) {
          uint32_t aa[4];
          dec_i8(ww[2 * t], aa);
          dec_i8(ww[2 * t + 1], aa + 2);
#pragma unroll
          for (int r = 0; r < MT; r++) mma16816(c[r][s], aa, bb[r][2 * t], bb[r][2 * t + 1]);
        }
        if (more) ring[j][s] = __ldg(pf + s * 32);
      }
      pf += 32 * SPW;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();                                       // (no warp reads x any more: the sums go there, [tile][warp][FR])
  float *sums = (float *)sm;
#pragma unroll
  for (int r = 0; r < MT; r++)
#pragma unroll
    for (int s = 0; s < SPW; s++)
#pragma unroll
      for (int e = 0; e < 4; e++) sums[(r * WPB + wid) * FR + (s * 4 + e) * 32 + lane] = c[r][s][e];
  __syncthreads();
  if (WG > 1) {                                          // a group's warps into its first one's place
    for (int u = threadIdx.x; u < MT * GB * FR; u += WPB * 32) {
      const int at = (u / FR / GB * WPB + u / FR % GB * WG) * FR + u % FR;
      float v = sums[at];
#pragma unroll
      for (int k = 1; k < WG; k++) v += sums[at + k * FR];
      sums[at] = v;
    }
    __syncthreads();
  }
  cl.sync();
  for (int u = threadIdx.x; u < MT * GB * FR; u += WPB * 32) {     // the cluster's blocks take turns at its (tile, group) pairs
    const int r = u / (GB * FR), gq = u / FR % GB, i = u % FR;
    if ((r * GB + gq) % CS != rank) continue;
    const int q = i / 32, l = i % 32, e = q % 4;
    const int row = (g0 + gq) * SPW * 16 + q / 4 * 16 + l / 4 + (e >= 2 ? 8 : 0), m = (l % 4) * 2 + (e & 1) + 8 * r;
    if (m >= M) continue;
    float v = 0.f;
    for (int k = 0; k < CS; k++) v += *cl.map_shared_rank(&sums[(r * WPB + gq * WG) * FR + i], k);
    __nv_bfloat16 o = __float2bfloat16_rn(v * scale[row]);
    if (acc) o = __float2bfloat16_rn(__bfloat162float(y[(size_t)m * A.ldy + row]) + __bfloat162float(o));
    y[(size_t)m * A.ldy + row] = o;
  }
  cl.sync();
}

// ---- form T (wave 3): the weights and x through a ring in shared memory, filled by tensor copies
//
// A block per SM: 8 warps multiply, a ninth copies. A stage is KB = 2 k-blocks of each of the block's GB groups (one copy a group, 4 KB)
// and the same 64 columns of x's rows (one copy, 128-byte rows swizzled so that ldmatrix's eight rows fall on other banks); the first
// stages are on their way before the launch wait. A group's WG = 8 / GB warps take its k-blocks in turn. The sums: a warp's in the
// inputs' order, a group's warps, then the cluster's blocks.
constexpr int TKB = 2;
DEV uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t *bar, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(n)); }
DEV void mbar_arrive(uint64_t *bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory"); }
DEV void mbar_expect(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint64_t *bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(phase) : "memory");
}
DEV void tma2d(const CUtensorMap *tm, void *dst, int c0, int c1, uint64_t *bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}

template <int MT, int GB, int NB>
__global__ void __launch_bounds__((WPB + 1) * 32, 1) k_i8_many_t(const Args A, const __grid_constant__ CUtensorMap wm,
                                                                 const __grid_constant__ CUtensorMap xm) {
  extern __shared__ __align__(1024) uint8_t smraw[];
  uint8_t *const sm = smraw + ((1024u - (smem_u32(smraw) & 1023u)) & 1023u);      // (x's swizzled boxes want 1 KB alignment)
  constexpr int WG = WPB / GB, WB = GB * TKB * 2048, XB = MT * 8 * 128, SB = (WB + XB + 1023) / 1024 * 1024;   // bytes a stage
  __shared__ __align__(8) uint64_t full[NB], empty[NB];
  namespace cg = cooperative_groups;
  cg::cluster_group cl = cg::this_cluster();
  const int CS = (int)cl.num_blocks(), rank = (int)cl.block_rank(), kb_n = A.K / 32;
  const int lane = threadIdx.x % 32, wid = threadIdx.x / 32, g0 = blockIdx.x / CS * GB;
  const int s0 = (int)((int64_t)kb_n * rank / CS), s1 = (int)((int64_t)kb_n * (rank + 1) / CS), ks = s1 - s0;
  const int stages = (ks + TKB - 1) / TKB;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NB; i++) mbar_init(full + i, 1), mbar_init(empty + i, WPB);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wid == WPB) {                                      // the copies
    if (lane == 0)
      for (int st = 0; st < stages; st++) {
        const int b = st % NB;
        if (st >= NB) mbar_wait(empty + b, (uint32_t)((st / NB - 1) & 1));
        mbar_expect(full + b, WB + XB);
        for (int q = 0; q < GB; q++) tma2d(&wm, sm + b * SB + q * TKB * 2048, 0, (g0 + q) * A.kbs + s0 + st * TKB, full + b);
        if (st == 0) asm volatile("griddepcontrol.wait;" ::: "memory");      // (x comes from the previous kernel)
        tma2d(&xm, sm + b * SB + WB, (s0 + st * TKB) * 32, 0, full + b);
      }
  } else {
    const int gi = wid % GB, sub = wid / GB;
    float c[MT][SPW][4];
#pragma unroll
    for (int r = 0; r < MT; r++)
#pragma unroll
      for (int s = 0; s < SPW; s++) c[r][s][0] = c[r][s][1] = c[r][s][2] = c[r][s][3] = 0.f;
    // ldmatrix: lane l gives row l % 8 of matrix l / 8 (16-byte chunk l / 8 of a k-block's 64 bytes), chunks swizzled by the row
    const int lr = lane & 7, lc = lane >> 3;
    for (int st = 0; st < stages; st++) {
      const int b = st % NB;
      mbar_wait(full + b, (uint32_t)((st / NB) & 1));
#pragma unroll
      for (int j = sub; j < TKB; j += WG) {
        if (st * TKB + j < ks) {
          const uint4 *wp = (const uint4 *)(sm + b * SB + (gi * TKB + j) * 2048) + lane;
          uint4 q4[SPW];
#pragma unroll
          for (int s = 0; s < SPW; s++) q4[s] = wp[s * 32];
          uint32_t bb[MT][4];
          const uint32_t xb = smem_u32(sm + b * SB + WB);
#pragma unroll
          for (int r = 0; r < MT; r++) {
            const int row = r * 8 + lr, chunk = (j * 4 + lc) ^ (row & 7);
            ldm4(xb + row * 128 + chunk * 16, bb[r]);
#pragma unroll
            for (int e = 0; e < 4; e++) bb[r][e] = bf2h2(bb[r][e]);
          }
#pragma unroll
          for (int s = 0; s < SPW; s++) {
            const uint32_t ww[4] = {q4[s].x, q4[s].y, q4[s].z, q4[s].w};
#pragma unroll
            for (int t = 0; t < 2; t++) {
              uint32_t aa[4];
              dec_i8(ww[2 * t], aa);
              dec_i8(ww[2 * t + 1], aa + 2);
#pragma unroll
              for (int r = 0; r < MT; r++) mma16816(c[r][s], aa, bb[r][2 * t], bb[r][2 * t + 1]);
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + b);
    }
    asm volatile("bar.sync 1, %0;" ::"n"(WPB * 32) : "memory");    // (every warp is past the ring: the sums go there)
    float *sums = (float *)sm;
#pragma unroll
    for (int r = 0; r < MT; r++)
#pragma unroll
      for (int s = 0; s < SPW; s++)
#pragma unroll
        for (int e = 0; e < 4; e++) sums[(r * WPB + wid) * FR + (s * 4 + e) * 32 + lane] = c[r][s][e];
  }
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();
  float *sums = (float *)sm;
  if (WG > 1) {                                          // a group's warps into its first one's place (warp gi + GB k)
    for (int u = threadIdx.x; u < MT * GB * FR; u += (WPB + 1) * 32) {
      const int at = (u / FR / GB * WPB + u / FR % GB) * FR + u % FR;
      float v = sums[at];
#pragma unroll
      for (int k = 1; k < WG; k++) v += sums[at + k * GB * FR];
      sums[at] = v;
    }
    __syncthreads();
  }
  cl.sync();
  for (int u = threadIdx.x; u < MT * GB * FR; u += (WPB + 1) * 32) {
    const int r = u / (GB * FR), gq = u / FR % GB, i = u % FR;
    if ((r * GB + gq) % CS != rank) continue;
    const int q = i / 32, l = i % 32, e = q % 4;
    const int row = (g0 + gq) * SPW * 16 + q / 4 * 16 + l / 4 + (e >= 2 ? 8 : 0), m = (l % 4) * 2 + (e & 1) + 8 * r;
    if (m >= A.M) continue;
    float v = 0.f;
    for (int k = 0; k < CS; k++) v += *cl.map_shared_rank(&sums[(r * WPB + gq) * FR + i], k);
    __nv_bfloat16 o = __float2bfloat16_rn(v * A.scale[row]);
    if (A.acc) o = __float2bfloat16_rn(__bfloat162float(A.y[(size_t)m * A.ldy + row]) + __bfloat162float(o));
    A.y[(size_t)m * A.ldy + row] = o;
  }
  cl.sync();
}

template <int MT, int GB>
constexpr int t_nb() { return GB == 8 ? 5 : 8; }
template <int MT, int GB>
constexpr int t_smem() {
  return t_nb<MT, GB>() * ((GB * TKB * 2048 + MT * 8 * 128 + 1023) / 1024 * 1024) + 1024;
}

// form T's grid: a block an SM at most, GB 8 or 4 groups, the cluster splitting the inputs; 0 where none fits
static bool grid_t(int N, int K, int sms, int *GB, int *CS) {
  const int groups = N / (16 * SPW), kb_n = K / 32;
  int most = 0;
  for (int gb = 8; gb >= 4; gb /= 2) {
    if (groups % gb) continue;
    const int c = std::min(8, std::min(sms / (groups / gb), kb_n / TKB));
    if (c >= 1 && groups / gb * c > most) most = groups / gb * c, *GB = gb, *CS = c;
  }
  return most >= sms / 2;
}

typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                          const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
                          CUtensorMapFloatOOBfill);
static enc_t encoder() {
  static enc_t enc = [] {
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return h ? (enc_t)dlsym(h, "cuTensorMapEncodeTiled") : (enc_t) nullptr;
  }();
  return enc;
}

// the grid with x shared: as many groups a block as leave at least 200 blocks and fit its shared memory. -> bytes of it, 0 (none)
static int grid_s(int N, int K, int MT, int sms, int *GB, int *CS) {
  const int groups = N / (16 * SPW), kb_n = K / 32;
  for (int gb = 8; gb >= 2; gb /= 2) {
    if (groups % gb) continue;
    const int c = std::min(8, std::min(sms * 2 / (groups / gb), kb_n / (WPB / gb)));
    if (c < 1 || groups / gb * c < 200) continue;
    const int bytes = std::max((kb_n + c - 1) / c * MT * 512, WPB * MT * FR * 4);
    if (bytes > 108 * 1024) continue;
    *GB = gb, *CS = c;
    return bytes;
  }
  return 0;
}

// wave 1: the most blocks that are on the GPU at once; 0 (tests), or where none fits: dense_i8.cu's launch_rows_mt's
static void grid(int N, int K, int sms, int wave, int *GB, int *CS) {
  const int groups = N / (16 * SPW), kb_n = K / 32;
  *GB = 1;
  *CS = std::max(1, std::min(8, std::min((sms * 2 + groups / 2) / groups, kb_n / WPB)));
  if (!wave || groups * *CS <= sms * 2) return;
  int most = sms;                                        // (no fewer than one an SM)
  for (int gb = 1; gb <= 2; gb++) {
    if (groups % gb) continue;
    const int c = std::min(8, std::min(sms * 2 / (groups / gb), kb_n / (WPB / gb)));
    if (c >= 1 && groups / gb * c > most) most = groups / gb * c, *GB = gb, *CS = c;
  }
}

}  // namespace i8many

using namespace i8many;

extern "C" {

int i8many_grid(int N, int K, int sms, int wave) {       // (tests: groups a block * 100 + cluster size)
  int GB, CS;
  grid(N, K, sms, wave, &GB, &CS);
  return GB * 100 + CS;
}

// form T: the weight's tensor map (128 bytes into tm): its packed codes as rows of 2 KB, one a k-block, (N / 64) x kbs of them
int i8many_wmap(void *tm, const void *w, int N, int kbs) {
  enc_t enc = encoder();
  if (!enc) return -1;
  const cuuint64_t dims[2] = {256, (cuuint64_t)(N / 64) * (cuuint64_t)kbs}, strides[1] = {2048};
  const cuuint32_t box[2] = {256, TKB}, one[2] = {1, 1};
  return (int)enc((CUtensorMap *)tm, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, const_cast<void *>(w), dims, strides, box, one,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

int i8many_grid_t(int N, int K, int sms) {              // (tests: form T's grid; 0: none)
  int GB, CS;
  return grid_t(N, K, sms, &GB, &CS) ? GB * 100 + CS : 0;
}

int i8many_grid_s(int N, int K, int MT, int sms) {        // (tests: the same for x shared; 0: none)
  int GB, CS;
  return grid_s(N, K, MT, sms, &GB, &CS) ? GB * 100 + CS : 0;
}

// form T: y = x @ W^T with the weight's map from i8many_wmap (wm); 1 where it has no grid for this shape
int i8many_launch_t(void *stream, const void *wm, const void *scale, const void *x, void *y, int M, int N, int K, int acc, int pdl,
                    int ldx, int ldy, int kbs) {
  const Args A{nullptr, (const float *)scale, (const uint16_t *)x, (__nv_bfloat16 *)y, M, N, K, acc, ldx ? ldx : K, ldy ? ldy : N,
               kbs ? kbs : K / 32};
  int sms = 0, dev = 0, GB = 0, CS = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  enc_t enc = encoder();
  if (M < 1 || M > MAXT || N % 256 || K % 64 || A.ldx % 8 || (uintptr_t)x % 16 || !enc || !grid_t(N, K, sms, &GB, &CS)) return 1;
  const int MT = (M + 7) / 8;
  alignas(64) CUtensorMap xm;                            // x's: BF16 [M][K] by rows of ldx, boxes of 64 columns x 8 MT rows
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M}, strides[1] = {(cuuint64_t)A.ldx * 2};
  const cuuint32_t box[2] = {TKB * 32, (cuuint32_t)(MT * 8)}, one[2] = {1, 1};
  CUresult e = enc(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(x), dims, strides, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (e != CUDA_SUCCESS) return 2;
  alignas(64) CUtensorMap w = *(const CUtensorMap *)wm;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3(N / (16 * SPW) / GB * CS);
  cfg.blockDim = dim3((WPB + 1) * 32);
  cfg.stream = (cudaStream_t)stream;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  auto run = [&](auto kernel, int smem) {
    cfg.dynamicSmemBytes = (size_t)smem;
    const cudaError_t e2 = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e2 != cudaSuccess) return (int)e2;
    return (int)cudaLaunchKernelEx(&cfg, kernel, A, w, xm);
  };
#define T_RUN(MT_, GB_) if (MT == MT_ && GB == GB_) return run(k_i8_many_t<MT_, GB_, t_nb<MT_, GB_>()>, t_smem<MT_, GB_>());
  T_RUN(1, 4) T_RUN(1, 8) T_RUN(2, 4) T_RUN(2, 8) T_RUN(3, 4) T_RUN(3, 8)
  return 1;
}

// wave: 0 the old grid (tests), 1 one wave, 2 one wave with x shared where a grid for it is found. ldx, ldy: elements between rows
// (0: K, N); kbs: k-blocks between two groups' codes (0: K / 32; more: w is a K slice of a wider weight). x, y, w: 16-byte aligned
int i8many_launch(void *stream, const void *w, const void *scale, const void *x, void *y, int M, int N, int K, int acc, int pdl,
                  int wave, int ldx, int ldy, int kbs) {
  const Args A{(const uint4 *)w, (const float *)scale, (const uint16_t *)x, (__nv_bfloat16 *)y, M, N, K, acc, ldx ? ldx : K, ldy ? ldy : N,
               kbs ? kbs : K / 32};
  if (M < 1 || M > MAXT || N < 64 || N % 64 || K % 32 || A.ldx < K || A.ldx % 8 || A.ldy < N || A.kbs < K / 32 ||
      ((uintptr_t)w | (uintptr_t)x) % 16)
    return 1;
  int sms = 0, dev = 0, GB, CS;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  const int smem = wave == 2 && M > 8 ? grid_s(N, K, (M + 7) / 8, sms, &GB, &CS) : 0;
  if (!smem) grid(N, K, sms, wave, &GB, &CS);
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3(N / (16 * SPW) / GB * CS);
  cfg.blockDim = dim3(WPB * 32);
  cfg.stream = (cudaStream_t)stream;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  cfg.dynamicSmemBytes = (size_t)smem;
  auto run = [&](auto kernel) {
    if (smem) {
      const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      if (e != cudaSuccess) return (int)e;
    }
    return (int)cudaLaunchKernelEx(&cfg, kernel, A);
  };
  if (smem) switch ((M + 7) / 8 * 10 + GB) {
      case 22: return run(k_i8_many_s<2, 2>);
      case 24: return run(k_i8_many_s<2, 4>);
      case 28: return run(k_i8_many_s<2, 8>);
      case 32: return run(k_i8_many_s<3, 2>);
      case 34: return run(k_i8_many_s<3, 4>);
      default: return run(k_i8_many_s<3, 8>);
    }
  switch ((M + 7) / 8 * 10 + GB) {
    case 11: return run(k_i8_many<1, 1>);
    case 12: return run(k_i8_many<1, 2>);
    case 21: return run(k_i8_many<2, 1>);
    case 22: return run(k_i8_many<2, 2>);
    case 31: return run(k_i8_many<3, 1>);
    default: return run(k_i8_many<3, 2>);
  }
}

}  // extern "C"
