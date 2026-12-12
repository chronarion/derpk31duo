// How fast the GB300's SMs can be filled with cold weights, by the way the bytes are asked for (bench_fill.py).
// Every kernel: G blocks of 512 threads, one per SM; block b streams its own contiguous region of `per` bytes and does
// nothing with it. t[0] gets the earliest start, t[1] the latest end (GPU timer).
#include <cuda.h>
#include <dlfcn.h>
#include <stdint.h>
#include <cuda_runtime.h>

#define DEV __device__ __forceinline__
namespace {
DEV uint32_t su(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV unsigned long long gt() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
DEV void mb_init(uint64_t *b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n)); }
DEV void mb_tx(uint64_t *b, uint32_t n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(n));
}
DEV void mb_wait(uint64_t *b, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" ::"r"(su(b)), "r"(ph));
}
DEV void bulk(void *d, const void *s, uint32_t n, uint64_t *b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su(d)), "l"(s), "r"(n), "r"(su(b)) : "memory");
}
DEV void tma2(const CUtensorMap *tm, void *d, uint32_t c0, uint32_t c1, uint64_t *b) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(su(d)), "l"(tm), "r"(c0), "r"(c1), "r"(su(b)) : "memory");
}
struct A {
  const uint8_t *w;
  unsigned long long *t;
  uint64_t per;      // bytes per block, a multiple of unit x slots
  uint32_t unit;     // bytes per copy (bulk, tensor)
  uint32_t slots;    // copies in flight per block (bulk, tensor); 16-byte loads in flight per thread (ld), rounds of 2 (cp)
  uint32_t issuers;  // threads that issue copies and wait for them, each its own slots (1 or one per warp: 16)
  unsigned *sink;
};
DEV void begin(const A &a) { if (threadIdx.x == 0) atomicMin(&a.t[0], gt()); }
DEV void end(const A &a) { if (threadIdx.x == 0) atomicMax(&a.t[1], gt()); }
}  // namespace

// plain 16-byte loads, S in flight per thread
template <int S>
__global__ void __launch_bounds__(512) k_ld(A a) {
  begin(a);
  const uint4 *p = (const uint4 *)(a.w + blockIdx.x * a.per) + threadIdx.x;
  const int n = (int)(a.per / 16 / 512);
  uint4 v[S];
  uint32_t x = 0;
#pragma unroll
  for (int s = 0; s < S; s++) v[s] = __ldg(p + s * 512);
#pragma unroll 1
  for (int i = 0; i < n; i += S) {
#pragma unroll
    for (int s = 0; s < S; s++) {
      x ^= v[s].x ^ v[s].w;
      if (i + s + S < n) v[s] = __ldg(p + (i + s + S) * 512);
    }
  }
  if (x == 0x12345678u) *a.sink = x;
  __syncthreads();
  end(a);
}

// cp.async.cg of 16 bytes, S in flight per thread (two rounds); H: with an L2::256B hint
template <int S, bool H>
__global__ void __launch_bounds__(512) k_cp(A a) {
  extern __shared__ __align__(128) uint8_t sm[];
  begin(a);
  const uint4 *p = (const uint4 *)(a.w + blockIdx.x * a.per) + threadIdx.x;
  uint4 *q = (uint4 *)sm + threadIdx.x;
  const int n = (int)(a.per / 16 / 512), R = S / 2;
  auto go = [&](int i) {
#pragma unroll
    for (int s = 0; s < R; s++) {
      if constexpr (H) asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" ::"r"(su(q + ((i + s) % S) * 512)), "l"(p + (i + s) * 512) : "memory");
      else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(q + ((i + s) % S) * 512)), "l"(p + (i + s) * 512) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  go(0);
#pragma unroll 1
  for (int i = R; i < n; i += R) {
    go(i);
    asm volatile("cp.async.wait_group 1;" ::: "memory");
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  end(a);
}

// linear bulk copies (T false) or tensor copies (T true: FLOAT64 rows of 256 = 2 KB, boxes of unit / 2 KB rows)
template <bool T>
__global__ void __launch_bounds__(512) k_bulk(A a, const __grid_constant__ CUtensorMap tm) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t mb[64];
  begin(a);
  const int step = 512 / a.issuers, me = threadIdx.x / step, S = a.slots / a.issuers;   // my slots: me x S ..
  const int n = (int)(a.per / a.unit / a.issuers);                                      // my copies, every issuers-th
  if (threadIdx.x % step == 0) {
    const uint8_t *p = a.w + blockIdx.x * a.per + (size_t)me * a.unit;
    const uint32_t row0 = (uint32_t)((blockIdx.x * a.per + (size_t)me * a.unit) / 2048);
    for (int s = 0; s < S; s++) mb_init(&mb[me * S + s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    auto go = [&](int i) {
      const int s = me * S + i % S;
      mb_tx(&mb[s], a.unit);
      if (T) tma2(&tm, sm + (size_t)s * a.unit, 0, row0 + (uint32_t)i * a.issuers * (a.unit / 2048), &mb[s]);
      else bulk(sm + (size_t)s * a.unit, p + (size_t)i * a.issuers * a.unit, a.unit, &mb[s]);
    };
    for (int s = 0; s < S; s++) go(s);
#pragma unroll 1
    for (int i = 0; i < n; i++) {
      mb_wait(&mb[me * S + i % S], (uint32_t)(i / S) & 1u);
      if (i + S < n) go(i + S);
    }
  }
  __syncthreads();
  end(a);
}

static const CUtensorMap *map_of(const void *w, size_t bytes, int rows, int promo) {
  typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                            const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static const enc_t enc = [] {
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return h ? (enc_t)dlsym(h, "cuTensorMapEncodeTiled") : (enc_t) nullptr;
  }();
  alignas(64) static CUtensorMap t;
  const cuuint64_t dims[2] = {256, bytes / 2048}, strides[1] = {2048};
  const cuuint32_t box[2] = {256, (cuuint32_t)rows}, one[2] = {1, 1};
  const CUtensorMapL2promotion pr = promo == 256 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : promo == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
  if (!enc || enc(&t, CU_TENSOR_MAP_DATA_TYPE_FLOAT64, 2, const_cast<void *>(w), dims, strides, box, one,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, pr, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return nullptr;
  return &t;
}

extern "C" {
// mode 0 ld, 1 cp.async, 2 cp.async with the hint, 3 bulk, 4 tensor (promo: 0, 128, 256). w0, all: the buffer (maps are
// over all of it); w: this call's first byte, a multiple of 2 KB from w0
int fill(void *st, int mode, const void *w0, size_t all, const void *w, size_t per, int G, int unit, int slots, int issuers,
         int promo, void *t, void *sink) {
  A a{(const uint8_t *)w, (unsigned long long *)t, per, (uint32_t)unit, (uint32_t)slots, (uint32_t)issuers, (unsigned *)sink};
  cudaStream_t s = (cudaStream_t)st;
  if (mode == 0) {
    if (slots == 2) k_ld<2><<<G, 512, 0, s>>>(a);
    else if (slots == 4) k_ld<4><<<G, 512, 0, s>>>(a);
    else if (slots == 8) k_ld<8><<<G, 512, 0, s>>>(a);
    else return -1;
  } else if (mode < 3) {
    const size_t sm = (size_t)slots * 512 * 16;
#define CP(S, H) { cudaFuncSetAttribute(k_cp<S, H>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); k_cp<S, H><<<G, 512, sm, s>>>(a); }
    if (slots == 8) { if (mode == 2) CP(8, true) else CP(8, false) }
    else if (slots == 16) { if (mode == 2) CP(16, true) else CP(16, false) }
    else if (slots == 24) { if (mode == 2) CP(24, true) else CP(24, false) }
    else return -1;
  } else {
    if (slots > 64 || slots % issuers) return -2;
    const size_t sm = (size_t)slots * unit;
    static CUtensorMap none;
    const CUtensorMap *m = &none;
    if (mode == 4) {
      m = map_of(w0, all, unit / 2048, promo);
      if (!m) return -3;
      a.w = (const uint8_t *)w;
      A b = a;
      alignas(64) CUtensorMap tm = *m;
      // the tensor copies' rows count from w0
      const size_t off = (const uint8_t *)w - (const uint8_t *)w0;
      if (off % 2048) return -4;
      // (a region of its own map keeps the kernel simple)
      m = map_of(w, per * G, unit / 2048, promo);
      tm = *m;
      cudaFuncSetAttribute(k_bulk<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      k_bulk<true><<<G, 512, sm, s>>>(b, tm);
    } else {
      cudaFuncSetAttribute(k_bulk<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      k_bulk<false><<<G, 512, sm, s>>>(a, *m);
    }
  }
  return (int)cudaGetLastError();
}
}
