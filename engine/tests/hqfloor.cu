// The byte floor of duo/hq.cu's kernels (tests/test_hq_rows.py; timing only): k_hq's and k_hqd's copies as they make
// them (the same blocks, rounds, ring and tensor maps of the same packed weights), with no arithmetic: every warp waits for
// each round and lets it go, the last one asks for the next. What k_hq / k_hqd take beyond this is their math and h.
// The dynamic shared memory is k_hq's own (its ring and its copy of h), so that the blocks fit beside others as its do.
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <map>
#include <stdint.h>
#include <utility>

#define DEV __device__ __forceinline__

namespace {

// duo/hq.cu's constants
constexpr int NW = 16, NT = NW * 32, UNIT = 2048, MAXR = 4;
constexpr int TILE = NW * UNIT / 2, ROUND = 2 * TILE;
constexpr int H = 7168, NR = 896, NL = 3584, NU = 3072, XPAD = 4, XS = H / 2 + XPAD;
constexpr int UPR = 4, UPG = H / 32 / NW, PIECES = 7, NB0 = NR / 64 * PIECES, NBL = NL / 64;
constexpr int NBU = 2 * (NU / 64), G = NBU + NBL;              // 96 + 56 = 152 blocks
constexpr int DNG = H / 64, DNR = NU / 32 / NW, XD = NU / 2 + XPAD;   // k_hqd: 112 blocks, 6 rounds
static_assert(G == 152 && NB0 == 98, "k_hq's grid");

DEV uint32_t su(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t *b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n)); }
DEV void mbar_expect_tx(uint64_t *b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes));
}
DEV void mbar_wait(uint64_t *b, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               ::"r"(su(b)), "r"(phase));
}
DEV void tma(const CUtensorMap *tm, void *dst, uint32_t c0, uint32_t c1, uint64_t *bar) {   // (duo/hq.cu's)
  unsigned long long pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], "
               "[%1, {%2, %3}], [%4], %5;" ::"r"(su(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(su(bar)), "l"(pol)
               : "memory");
}

// nu rounds through a ring of R slots; issue(i, slot) by thread 0
template <typename F>
DEV void stream(int R, int nu, uint64_t *mb, int *fin, F issue) {
  const int tid = threadIdx.x, lane = tid % 32;
  if (tid == 0) {
    for (int j = 0; j < R; j++) {
      mbar_init(&mb[j], 1);
      fin[j] = 0;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int j = 0; j < R && j < nu; j++) issue(j, j);
  }
  __syncthreads();
  int slot = 0, par = 0;
#pragma unroll 1
  for (int i = 0; i < nu; i++) {
    mbar_wait(&mb[slot], (uint32_t)par);
    __syncwarp();
    if (lane == 0 && i + R < nu && atomicAdd(&fin[slot], 1) == NW - 1) {
      fin[slot] = 0;
      issue(i + R, slot);
    }
    if (++slot == R) {
      slot = 0;
      par ^= 1;
    }
  }
}

}  // namespace

__global__ void __launch_bounds__(NT, 1) k_hqfloor(int R, const __grid_constant__ CUtensorMap tr,
                                                   const __grid_constant__ CUtensorMap tl,
                                                   const __grid_constant__ CUtensorMap tg,
                                                   const __grid_constant__ CUtensorMap tu) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t mb[MAXR];
  __shared__ int fin[MAXR];
  const int b = blockIdx.x;
  const bool lat = b >= NBU;
  const int n0 = b < NB0 ? UPR : 0, nu = n0 + UPG, q = lat ? b - NBU : b / 2, half = lat ? 0 : b & 1;
  stream(R, nu, mb, fin, [&](int i, int slot) {                      // (duo/hq.cu k_hq's issue)
    uint8_t *d = sm + slot * ROUND;
    mbar_expect_tx(&mb[slot], ROUND);
    if (i < n0) {
      const uint32_t c = (uint32_t)(b / PIECES * (H / 16) + b % PIECES * NW * UPR + i * NW);
      tma(&tr, d, 0, c, &mb[slot]);
      tma(&tr, d + TILE, 256, c, &mb[slot]);
    } else {
      const uint32_t c = (uint32_t)(q * (H / 32) + (i - n0) * NW), c0 = (uint32_t)half * 256;
      if (lat) {
        tma(&tl, d, 0, c, &mb[slot]);
        tma(&tl, d + TILE, 256, c, &mb[slot]);
      } else {
        tma(&tg, d, c0, c, &mb[slot]);
        tma(&tu, d + TILE, c0, c, &mb[slot]);
      }
    }
  });
}

__global__ void __launch_bounds__(NT, 1) k_hqdfloor(int R, int per, int u0, const __grid_constant__ CUtensorMap tw) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t mb[MAXR];
  __shared__ int fin[MAXR];
  const int g = blockIdx.x;
  stream(R, DNR, mb, fin, [&](int i, int slot) {                     // (duo/hq.cu k_hqd's issue)
    uint8_t *d = sm + slot * ROUND;
    const uint32_t c = (uint32_t)(g * per + u0 + i * NW);
    mbar_expect_tx(&mb[slot], ROUND);
    tma(&tw, d, 0, c, &mb[slot]);
    tma(&tw, d + TILE, 256, c, &mb[slot]);
  });
}

// duo/hq.cu's map_of: rows of 512 FP32 (a unit each), boxes of `width` x 16 units
static const CUtensorMap *map_of(const void *w, long long units, int width = 256) {
  static std::map<std::pair<const void *, std::pair<long long, int>>, CUtensorMap> maps;
  const auto key = std::make_pair(w, std::make_pair(units, width));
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
  const cuuint64_t dims[2] = {512, (cuuint64_t)units}, strides[1] = {2048};
  const cuuint32_t box[2] = {(cuuint32_t)width, (cuuint32_t)NW}, one[2] = {1, 1};
  alignas(64) CUtensorMap t;
  if (enc(&t, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<void *>(w), dims, strides, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return nullptr;
  return &(maps[key] = t);
}

extern "C" {

// k_hq's copies for a call of T rows (its shared memory), ring R: wr, wl, wg, wu as hq.launch passes them
int hqfloor_launch(cudaStream_t st, const void *wr, const void *wl, const void *wg, const void *wu, int T, int R) {
  if (T < 1 || T > 8 || R < 2 || R > MAXR) return -1;
  const CUtensorMap *m[4] = {map_of(wr, NR / 64 * (H / 16)), map_of(wl, NL / 64 * (H / 32)), map_of(wg, NU / 64 * (H / 32)),
                             map_of(wu, NU / 64 * (H / 32))};
  if (!m[0] || !m[1] || !m[2] || !m[3]) return -2;
  const int smem = R * ROUND + T * XS * 4;
  static int set = 0;                                   // (attributes once per size: not again inside a graph's capture)
  if (smem > set) {
    cudaError_t e = cudaFuncSetAttribute(k_hqfloor, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(k_hqfloor, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (e != cudaSuccess) return (int)e;
    set = smem;
  }
  k_hqfloor<<<G, NT, smem, st>>>(R, *m[0], *m[1], *m[2], *m[3]);
  return (int)cudaGetLastError();
}
// k_hqd's copies: w the down's packed codes, per its units per 64-row group, u0 the slice's first unit
int hqfloor_down(cudaStream_t st, const void *w, int per, int u0, int T, int R) {
  if (T < 1 || T > 8 || R < 2 || R > MAXR || u0 + NU / 32 > per) return -1;
  const CUtensorMap *m = map_of(w, (long long)DNG * per);
  if (!m) return -2;
  const int smem = R * ROUND + T * XD * 4;
  static int set = 0;
  if (smem > set) {
    const cudaError_t e = cudaFuncSetAttribute(k_hqdfloor, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
    set = smem;
  }
  k_hqdfloor<<<DNG, NT, smem, st>>>(R, per, u0, *m);
  return (int)cudaGetLastError();
}

}  // extern "C"
