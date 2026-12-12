// K31_ROUTER_LEAN (round 7, item 4): Kimi K3.1's MoE router GEMV, logits[T, 896] (float32) = h[T, 7168] (bf16) x
// W[896, 7168]^T (bf16), T <= 16, with the arithmetic of vLLM's cuteDSL ll_bf16 split-K kernel at the config it runs
// for this shape (vllm/model_executor/kernels/linear/cute_dsl/_ll_bf16_splitk.py, split_k 6, tile 16 x 16 x 256,
// 4 MMA warps), in 56 CTAs without clusters instead of its 336 CTAs in clusters of 6:
//   - K tile t (256 wide, 28 tiles) belongs to split rank z = t % 6; MMA warp w of a rank takes the tile's k-blocks
//     w, w + 4, w + 8, w + 12 (16 wide), one m16n8k16 BF16 mma.sync per k-block and 8 experts, accumulating in FP32
//     over the rank's tiles in increasing t from zero;
//   - a rank's total is its 4 warps' accumulators summed in warp order from 0.0, the output the 6 ranks' totals summed
//     in rank order from 0.0 (RED 0; RED 1 sums pairwise instead, for the GPU check of which order the DSL's reduce
//     emits).
// Here CTA c holds experts 16c .. 16c + 15 and warp 4 z + w is rank z's warp w: each CTA runs all 6 ranks of its tile
// (round r: tiles 6 r .. 6 r + 5 staged in shared memory by cp.async, double-buffered), so every accumulator sees the
// same MMAs on the same fragments in the same order as in ll_bf16 and the logits should be bit for bit the same.
// PDL: round 0's weights are fetched before griddepcontrol.wait (only h depends on the previous kernel).
// QMODE (K31_SHARED_QF, route A for the shared experts' gate/up): CTA c also quantizes h's 128-column group c of every
// row (56 groups = 56 CTAs) from the tile it has in shared memory, as vLLM's per_token_group_fp8_quant does for the
// shared gate/up (group 128, eps 1e-10, E4M3 +-448, float32 scales, column-major [56, T]): absmax from eps by fmaxf,
// scale = absmax / 448, code = E4M3(clamp(x / scale, +-448)), round to nearest even. The image's library is binary
// only, so the two divisions come in three forms and the GPU check picks the one whose bytes are vLLM's: 1 IEEE
// divisions, 2 IEEE scale then x times its IEEE reciprocal, 3 fast-math divisions (__fdividef).
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

namespace {

constexpr int E = 896, H = 7168, NT = 16, KT = 256, SPLIT = 6, MW = 4, MAXT = 16;
constexpr int TILES = H / KT;                       // 28
constexpr int ROUNDS = (TILES + SPLIT - 1) / SPLIT; // 5
constexpr int WARPS = SPLIT * MW;                   // 24
constexpr int THREADS = WARPS * 32;                 // 768
constexpr int LD = KT + 8;                          // padded row (bf16): conflict-free ldmatrix rows
constexpr int TILE_ELEMS = 16 * LD;                 // one 16-row operand tile
constexpr int BUF_ELEMS = SPLIT * 2 * TILE_ELEMS;   // A and B tiles of one round
constexpr size_t SMEM = 2 * BUF_ELEMS * sizeof(__nv_bfloat16);   // 2 rounds in flight: 202,752 bytes

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// round r's tiles 6 r + z (z < 6, t < 28): A rows < T of h and the CTA's 16 W rows, 16 bytes per cp.async
__device__ __forceinline__ void load_round(__nv_bfloat16* buf, const __nv_bfloat16* __restrict__ h,
                                           const __nv_bfloat16* __restrict__ w, int r, int T, int n0, int tid,
                                           bool a_part, bool b_part) {
  constexpr int CH = KT / 8;                         // 16-byte chunks per tile row
  if (b_part) {
    for (int i = tid; i < SPLIT * NT * CH; i += THREADS) {
      const int z = i / (NT * CH), rem = i % (NT * CH), row = rem / CH, ch = rem % CH;
      const int t = r * SPLIT + z;
      if (t < TILES)
        cp16(buf + (z * 2 + 1) * TILE_ELEMS + row * LD + ch * 8, w + static_cast<size_t>(n0 + row) * H + t * KT + ch * 8);
    }
  }
  if (a_part) {
    for (int i = tid; i < SPLIT * T * CH; i += THREADS) {
      const int z = i / (T * CH), rem = i % (T * CH), row = rem / CH, ch = rem % CH;
      const int t = r * SPLIT + z;
      if (t < TILES)
        cp16(buf + (z * 2) * TILE_ELEMS + row * LD + ch * 8, h + static_cast<size_t>(row) * H + t * KT + ch * 8);
    }
  }
}

__device__ __forceinline__ float qdiv(float a, float b, int mode) {
  return mode == 3 ? __fdividef(a, b) : __fdiv_rn(a, b);
}

// CTA c's group c of every row: warp t < T quantizes row t's 128 values (4 per lane) from the A tile in shared memory
__device__ __forceinline__ void quant_group(const __nv_bfloat16* tile, int T, int g, int warp, int lane,
                                            uint32_t* __restrict__ xq, float* __restrict__ xs, int qmode, float eps) {
  if (warp >= T) return;
  const uint2 u = *reinterpret_cast<const uint2*>(tile + warp * LD + (g & 1) * 128 + lane * 4);
  const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
  const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
  const float v[4] = {__low2float(p0), __high2float(p0), __low2float(p1), __high2float(p1)};
  float m = eps;
#pragma unroll
  for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float ys = qdiv(m, 448.f, qmode);
  const float inv = qmode == 2 ? __frcp_rn(ys) : 0.f;
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float q = qmode == 2 ? v[i] * inv : qdiv(v[i], ys, qmode);
    q = fminf(fmaxf(q, -448.f), 448.f);
    const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
    packed |= static_cast<uint32_t>(c) << (8 * i);
  }
  xq[(static_cast<size_t>(warp) * H + 128 * g + lane * 4) >> 2] = packed;
  if (lane == 0) xs[g * T + warp] = ys;
}

__global__ void __launch_bounds__(THREADS, 1) router16_kernel(const __nv_bfloat16* __restrict__ h,
                                                              const __nv_bfloat16* __restrict__ w,
                                                              float* __restrict__ out, int T, int red, int pdl,
                                                              uint32_t* __restrict__ xq, float* __restrict__ xs,
                                                              int qmode, float eps) {
  extern __shared__ __align__(16) __nv_bfloat16 sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int z = warp / MW, wq = warp % MW;           // split rank, MMA warp within the rank
  const int n0 = blockIdx.x * NT;
  // A rows T .. 15 stay zero in both buffers (never written by cp.async)
  for (int i = tid; i < 2 * SPLIT * (16 - T) * LD; i += THREADS) {
    const int b = i / (SPLIT * (16 - T) * LD), rem = i % (SPLIT * (16 - T) * LD);
    const int zz = rem / ((16 - T) * LD), rem2 = rem % ((16 - T) * LD);
    sm[b * BUF_ELEMS + (zz * 2) * TILE_ELEMS + (T + rem2 / LD) * LD + rem2 % LD] = __float2bfloat16(0.f);
  }
  load_round(sm, h, w, 0, T, n0, tid, false, true);  // the weights do not depend on the previous kernel
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  load_round(sm, h, w, 0, T, n0, tid, true, false);
  asm volatile("cp.async.commit_group;" ::: "memory");
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  for (int r = 0; r < ROUNDS; ++r) {
    __nv_bfloat16* cur = sm + (r & 1) * BUF_ELEMS;
    if (r + 1 < ROUNDS) {
      load_round(sm + ((r + 1) & 1) * BUF_ELEMS, h, w, r + 1, T, n0, tid, true, true);
      asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    if (qmode && ((blockIdx.x >> 1) / SPLIT) == r)  // route A: this CTA's group lies in this round's tiles
      quant_group(cur + (((blockIdx.x >> 1) % SPLIT) * 2) * TILE_ELEMS, T, blockIdx.x, warp, lane, xq, xs, qmode, eps);
    const int t = r * SPLIT + z;
    if (t < TILES) {
      const __nv_bfloat16* A = cur + (z * 2) * TILE_ELEMS;
      const __nv_bfloat16* B = cur + (z * 2 + 1) * TILE_ELEMS;
#pragma unroll
      for (int ki = 0; ki < KT / 16 / MW; ++ki) {
        const int kb = wq + MW * ki;                 // ll_bf16's k-phase interleave
        uint32_t a[4], b[4];
        // A: lanes 0-7 rows 0-7 / cols 0-7, 8-15 rows 8-15 / cols 0-7, 16-23 rows 0-7 / cols 8-15, 24-31 rows 8-15 / 8-15
        ldsm_x4(a, A + (lane & 15) * LD + kb * 16 + (lane >> 4) * 8);
        // B (W rows = experts): lanes 0-7 experts 0-7 / k 0-7, 8-15 experts 0-7 / k 8-15, 16-23 experts 8-15 / k 0-7,
        // 24-31 experts 8-15 / k 8-15 -> b[0], b[1] = atom 0's (k 0-7, k 8-15); b[2], b[3] = atom 1's
        ldsm_x4(b, B + ((lane & 7) + ((lane >> 4) << 3)) * LD + kb * 16 + ((lane >> 3) & 1) * 8);
        mma16816(acc[0], a, b[0], b[1]);
        mma16816(acc[1], a, b[2], b[3]);
      }
    }
    __syncthreads();                                 // the buffer is free for round r + 2
  }
  // warp partials -> shared [z][w][16][16] (float), then rank totals in warp order, then ranks in order
  float* red_s = reinterpret_cast<float*>(sm);
  float* mine = red_s + (z * MW + wq) * 256;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int row = lane >> 2, col = j * 8 + (lane & 3) * 2;
    mine[row * 16 + col] = acc[j][0];
    mine[row * 16 + col + 1] = acc[j][1];
    mine[(row + 8) * 16 + col] = acc[j][2];
    mine[(row + 8) * 16 + col + 1] = acc[j][3];
  }
  __syncthreads();
  if (pdl && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid < T * NT) {
    const int m = tid / NT, n = tid % NT, e = m * 16 + n;
    float tot[SPLIT];
#pragma unroll
    for (int zz = 0; zz < SPLIT; ++zz) {
      const float* p = red_s + zz * MW * 256 + e;
      tot[zz] = red == 0 ? (((0.f + p[0]) + p[256]) + p[512]) + p[768] : (p[0] + p[256]) + (p[512] + p[768]);
    }
    const float o = red == 0 ? (((((0.f + tot[0]) + tot[1]) + tot[2]) + tot[3]) + tot[4]) + tot[5]
                             : ((tot[0] + tot[1]) + (tot[2] + tot[3])) + (tot[4] + tot[5]);
    out[static_cast<size_t>(m) * E + n0 + n] = o;
  }
}

int g_attr = 0;

}  // namespace

// h: bf16 [T, 7168] contiguous, w: bf16 [896, 7168] contiguous, out: float32 [T, 896] contiguous; with qmode 1-3 also
// xq: float8_e4m3fn [>= T, 7168] row-major (rows < T written) and xs: float32 [56 * T] (scale of row t, group g at
// g * T + t: vLLM's column-major [T, 56])
void gemv(torch::Tensor h, torch::Tensor w, torch::Tensor out, int64_t red, int64_t pdl, torch::Tensor xq,
          torch::Tensor xs, int64_t qmode, double eps) {
  const int T = static_cast<int>(h.size(0));
  TORCH_CHECK(T >= 1 && T <= MAXT && h.size(1) == H && w.size(0) == E && w.size(1) == H && out.size(0) == T &&
              out.size(1) == E, "router16: shapes");
  TORCH_CHECK(h.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kFloat,
              "router16: dtypes");
  TORCH_CHECK(h.is_contiguous() && w.is_contiguous() && out.is_contiguous(), "router16: contiguous operands");
  TORCH_CHECK(qmode == 0 || (xq.numel() >= static_cast<int64_t>(T) * H && xq.element_size() == 1 && xq.is_contiguous() &&
              xs.numel() >= static_cast<int64_t>(T) * (H / 128) && xs.scalar_type() == at::kFloat && xs.is_contiguous()),
              "router16: quantization outputs");
  if (!g_attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(router16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    g_attr = 1;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(E / NT);
  cfg.blockDim = dim3(THREADS);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, router16_kernel, reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
                                    reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), out.data_ptr<float>(), T,
                                    static_cast<int>(red), static_cast<int>(pdl),
                                    qmode ? reinterpret_cast<uint32_t*>(xq.data_ptr()) : nullptr,
                                    qmode ? xs.data_ptr<float>() : nullptr, static_cast<int>(qmode),
                                    static_cast<float>(eps)));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemv", &gemv); }
