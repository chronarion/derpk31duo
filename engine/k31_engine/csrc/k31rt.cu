// K31_ROUTER_V2 (routerv2.py): the MoE router GEMV of a decode-size call, logits [T][896] float32 = x [T][7168] bf16 @
// W^T (bf16), in place of GateLinear's cuteDSL ll_bf16 kernel (336 blocks in clusters of 6, 9.3 us in the engine for
// 12.8 MB). duo/shi8.cu's kernel with bf16 weights: W packed once in mma.sync m16n8k16 fragment order (groups of 64 rows;
// per group the units of 16 inputs, 2 KB each); a cluster of CS blocks owns one group, block r streams the r-th K slice
// (its NW warps contiguous unit ranges, PD units in flight each), sums its warps' partials in warp order, and block 0
// sums the cluster's in block order and writes the float32 rows: no atomics, the same bits every run. The block's slice
// of x is copied into shared memory once, after griddepcontrol.wait; the weight ring is filled before it.
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

namespace {

constexpr int SPW = 4;                 // strips of 16 rows per group
constexpr int UNIT = 32 * SPW;         // uint4 per (group, 16 inputs): 2 KB
constexpr int PD = 2;                  // units in flight per warp beside the one at work
constexpr int MAXT = 8;
constexpr int XPAD = 4;                // words of padding per x row
constexpr int FR = SPW * 4 * 32;       // a group's accumulators: 64 rows x 8 columns

DEV uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mma16816bf(float *c, const uint4 &a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

struct RtArgs {
  const uint4 *w;            // packed [N / 64][K / 16][32 * SPW]
  const uint16_t *x;         // [T][K] bf16
  float *y;                  // [T][N] float32
  int T, N, K;
};

}  // namespace

template <int NW, int CS>
__global__ void __launch_bounds__(NW * 32) k_rt(RtArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  namespace cg = cooperative_groups;
  cg::cluster_group cl = cg::this_cluster();
  const int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
  const int rank = CS > 1 ? (int)cl.block_rank() : 0, g = blockIdx.x / CS;
  const int T = a.T, N = a.N, K = a.K, un = K / 16;
  const int s0 = un * rank / CS, s1 = un * (rank + 1) / CS, nu = s1 - s0;        // this block's units of the group
  const int ka = nu * wid / NW, n = nu * (wid + 1) / NW - ka;                    // this warp's, from s0
  float *red = (float *)sm;                                                      // [NW][FR], then [FR]
  float *part = red + NW * FR;
  uint32_t *xs = (uint32_t *)(sm + (size_t)(NW + 1) * FR * 4);                   // [T][XS] words of bf16 pairs
  const int XS = nu * 8 + XPAD;
  const uint4 *pf = a.w + ((size_t)g * un + s0 + ka) * UNIT + lane;
  uint4 ring[PD][SPW];
#pragma unroll
  for (int i = 0; i < PD; i++) {
    if (i < n) {
#pragma unroll
      for (int s = 0; s < SPW; s++) ring[i][s] = __ldg(pf + s * 32);
    }
    pf += UNIT;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  {
    const int rowv = nu * 2, nv = T * rowv;                                      // uint4 (8 bf16) per row, in all
    for (int i = threadIdx.x; i < nv; i += blockDim.x)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(xs + (i / rowv) * XS + (i % rowv) * 4)),
                   "l"((const uint4 *)(a.x + (size_t)(i / rowv) * K + s0 * 16) + i % rowv)
                   : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
  }
  __syncthreads();
  float c[SPW][4];
#pragma unroll
  for (int s = 0; s < SPW; s++) c[s][0] = c[s][1] = c[s][2] = c[s][3] = 0.f;
  // (lanes of columns past T read row 0: their accumulators are never stored)
  const int xn = lane / 4;
  const uint32_t *xr = xs + (xn < T ? xn : 0) * XS + lane % 4 + ka * 8;
  for (int done = 0; done < n; done += PD) {
#pragma unroll
    for (int j = 0; j < PD; j++) {
      if (done + j >= n) break;
      const uint32_t b0 = xr[0], b1 = xr[4];
#pragma unroll
      for (int s = 0; s < SPW; s++) mma16816bf(c[s], ring[j][s], b0, b1);
      if (done + j + PD < n) {
#pragma unroll
        for (int s = 0; s < SPW; s++) ring[j][s] = __ldg(pf + s * 32);
      }
      pf += UNIT;
      xr += 8;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;");
#pragma unroll
  for (int s = 0; s < SPW; s++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[wid * FR + (s * 4 + e) * 32 + lane] = c[s][e];
  __syncthreads();
  for (int i = threadIdx.x; i < FR; i += blockDim.x) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NW; q++) v += red[q * FR + i];
    part[i] = v;
  }
  if (CS > 1) cl.sync(); else __syncthreads();
  if (rank == 0) {
    for (int i = threadIdx.x; i < FR; i += blockDim.x) {
      const int q = i / 32, l = i % 32, e = q % 4;
      const int row = g * 64 + (q / 4) * 16 + l / 4 + (e >= 2 ? 8 : 0), m = (l % 4) * 2 + (e & 1);
      if (m >= T) continue;
      float v = 0.f;
#pragma unroll
      for (int r = 0; r < CS; r++) v += (CS > 1 ? cl.map_shared_rank(part, r) : part)[i];
      a.y[(size_t)m * N + row] = v;
    }
  }
  if (CS > 1) cl.sync();
}

namespace {

template <int NW, int CS>
int launch(cudaStream_t st, const RtArgs &a, int pdl) {
  const int nu = (a.K / 16 + CS - 1) / CS;
  const size_t smem = (size_t)(NW + 1) * FR * 4 + (size_t)a.T * (nu * 8 + XPAD) * 4;
  if (a.K / 16 / CS < NW || smem > 224 * 1024) return -1;
  auto kfn = k_rt<NW, CS>;
  if (cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return -3;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  int na = 0;
  if (CS > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = CS;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    na++;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.gridDim = dim3(a.N / 64 * CS, 1, 1);
  cfg.blockDim = dim3(NW * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = na;
  return cudaLaunchKernelEx(&cfg, kfn, a) == cudaSuccess ? 0 : -4;
}

}  // namespace

extern "C" {

// y [T][N] float32 = x [T][K] bf16 @ W^T, W packed (routerv2.pack); nw x cs: 8 x (2, 4, 8) or 16 x (2, 4, 8). 0; -1 shape; -2 no
// such nw x cs; -3 / -4 CUDA
int k31_rt(cudaStream_t st, const void *w, const void *x, float *y, int T, int N, int K, int nw, int cs, int pdl) {
  if (T < 1 || T > MAXT || N % 64 || K % 16) return -1;
  RtArgs a{(const uint4 *)w, (const uint16_t *)x, y, T, N, K};
  if (nw == 8 && cs == 2) return launch<8, 2>(st, a, pdl);
  if (nw == 8 && cs == 4) return launch<8, 4>(st, a, pdl);
  if (nw == 8 && cs == 8) return launch<8, 8>(st, a, pdl);
  if (nw == 16 && cs == 2) return launch<16, 2>(st, a, pdl);
  if (nw == 16 && cs == 4) return launch<16, 4>(st, a, pdl);
  if (nw == 16 && cs == 8) return launch<16, 8>(st, a, pdl);
  return -2;
}

}  // extern "C"
