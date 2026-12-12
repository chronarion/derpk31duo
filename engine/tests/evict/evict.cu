// Does a stream of weights through the L2 leave other lines there when its copies ask to be evicted first? (bench_evict.py)
//   k_stream   reads BYTES by tensor copies on G blocks (box 256 FP32 x 16 rows = 16 KB, 4 in flight), policy 0: none,
//              1: L2 evict_first
//   k_probe    one thread: the mean latency of dependent loads over a region (a pointer chase)
//   k_code<I>  ~64 KB of straight-line code on one block; its time from first to last instruction
#include <cuda.h>
#include <dlfcn.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
namespace {
DEV uint32_t su(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
constexpr int TILE = 16384, SL = 4;
__global__ void k_stream(const __grid_constant__ CUtensorMap tm, long long rows, int policy, unsigned *sink) {
  __shared__ __align__(128) uint8_t sm[SL * TILE];
  __shared__ uint64_t mb[SL];
  const int G = gridDim.x, b = blockIdx.x;
  const long long tiles = rows * 2 / 16, n = tiles / G + (b < tiles % G ? 1 : 0);       // (a row: 2 KB, two tiles wide)
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  if (threadIdx.x == 0) {
    for (int i = 0; i < SL; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(su(&mb[i])));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    auto issue = [&](long long i) {
      const long long t = b + i * G;
      const int s = (int)(i % SL);
      const uint32_t c0 = (uint32_t)(t & 1) * 256, c1 = (uint32_t)(t >> 1) * 16;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(&mb[s])), "r"(TILE));
      if (policy)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], "
                     "[%1, {%2, %3}], [%4], %5;" ::"r"(su(sm + s * TILE)), "l"(&tm), "r"(c0), "r"(c1), "r"(su(&mb[s])), "l"(pol) : "memory");
      else
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
                     "[%4];" ::"r"(su(sm + s * TILE)), "l"(&tm), "r"(c0), "r"(c1), "r"(su(&mb[s])) : "memory");
    };
    for (long long i = 0; i < SL && i < n; i++) issue(i);
    unsigned x = 0;
    for (long long i = 0; i < n; i++) {
      const int s = (int)(i % SL);
      const uint32_t ph = (uint32_t)((i / SL) & 1);
      asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" ::"r"(su(&mb[s])), "r"(ph));
      x += *(volatile unsigned *)(sm + s * TILE);
      if (i + SL < n) issue(i + SL);
    }
    if (x == 0x12345u) *sink = x;
  }
}
__global__ void k_probe(const unsigned *chain, int n, unsigned long long *out) {
  unsigned p = 0;
  const unsigned long long t0 = gt();
  for (int i = 0; i < n; i++) p = *(const volatile unsigned *)(chain + p);
  const unsigned long long t1 = gt();
  out[0] = t1 - t0;
  out[1] = p;
}
// 16 independent chains: an instruction never waits for the one before it
#define I1(k, r) asm volatile("mad.lo.s32 %0, %0, %1, %2;" : "+r"(r) : "r"(m), "n"((k) * 64 + I));
#define I16(k) I1(k, r0) I1(k, r1) I1(k, r2) I1(k, r3) I1(k, r4) I1(k, r5) I1(k, r6) I1(k, r7) I1(k, r8) I1(k, r9) I1(k, r10) I1(k, r11) \
               I1(k, r12) I1(k, r13) I1(k, r14) I1(k, r15)
#define I128(k) I16(k) I16(k + 1) I16(k + 2) I16(k + 3) I16(k + 4) I16(k + 5) I16(k + 6) I16(k + 7)
#define I1024(k) I128(k) I128(k + 8) I128(k + 16) I128(k + 24) I128(k + 32) I128(k + 40) I128(k + 48) I128(k + 56)
template <int I> __global__ void k_code(unsigned long long *out, unsigned *sink) {
  unsigned m = threadIdx.x * 2 + 3, r0 = threadIdx.x, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3, r4 = r0 + 4, r5 = r0 + 5, r6 = r0 + 6,
           r7 = r0 + 7, r8 = r0 + 8, r9 = r0 + 9, r10 = r0 + 10, r11 = r0 + 11, r12 = r0 + 12, r13 = r0 + 13, r14 = r0 + 14, r15 = r0 + 15;
  const unsigned long long t0 = gt();
  I1024(0) I1024(64) I1024(128) I1024(192)
  const unsigned long long t1 = gt();
  if ((r0 ^ r1 ^ r2 ^ r3 ^ r4 ^ r5 ^ r6 ^ r7 ^ r8 ^ r9 ^ r10 ^ r11 ^ r12 ^ r13 ^ r14 ^ r15) == 0x1234567u) *sink = r0;
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = t1 - t0;
}
}  // namespace
extern "C" {
int ev_stream(cudaStream_t st, const void *w, long long rows, int policy, int G, unsigned *sink) {
  typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                            const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static const enc_t enc = (enc_t)dlsym(dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL), "cuTensorMapEncodeTiled");
  const cuuint64_t dims[2] = {512, (cuuint64_t)rows}, strides[1] = {2048};
  const cuuint32_t box[2] = {256, 16}, one[2] = {1, 1};
  alignas(64) CUtensorMap t;
  if (enc(&t, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<void *>(w), dims, strides, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return -2;
  k_stream<<<G, 32, 0, st>>>(t, rows, policy, sink);
  return (int)cudaGetLastError();
}
int ev_probe(cudaStream_t st, const unsigned *chain, int n, unsigned long long *out) {
  k_probe<<<1, 1, 0, st>>>(chain, n, out);
  return (int)cudaGetLastError();
}
int ev_code(cudaStream_t st, int i, unsigned long long *out, unsigned *sink) {
  switch (i) {
    case 0: k_code<0><<<152, 128, 0, st>>>(out, sink); break;
    case 1: k_code<1><<<152, 128, 0, st>>>(out, sink); break;
    case 2: k_code<2><<<152, 128, 0, st>>>(out, sink); break;
    case 3: k_code<3><<<152, 128, 0, st>>>(out, sink); break;
    case 4: k_code<4><<<152, 128, 0, st>>>(out, sink); break;
    case 5: k_code<5><<<152, 128, 0, st>>>(out, sink); break;
    case 6: k_code<6><<<152, 128, 0, st>>>(out, sink); break;
    case 7: k_code<7><<<152, 128, 0, st>>>(out, sink); break;
  }
  return (int)cudaGetLastError();
}
}
