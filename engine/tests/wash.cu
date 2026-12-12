// Four kernels of 64 KB of straight code each on every SM: what runs after them finds its code cold, as a kernel of a
// forward does (test_kda_core.py's WASH=1). Build: out/nv.sh engine/tests/wash.cu out/mb/libwash.so
#include <cuda_runtime.h>
template <int S>
__global__ void k_wash(float *p) {
  extern __shared__ float sm[];
  float x = p[threadIdx.x & 7];
#pragma unroll 4096
  for (int i = 0; i < 4096; i++) x = fmaf(x, 1.0001f + (S * 4096 + i) * 1e-7f, (S * 4096 + i) * 1e-5f);
  if (x == 1.2345f) p[0] = x + sm[0];
}
template <int S>
int go(cudaStream_t st, float *p) {
  cudaFuncSetAttribute(k_wash<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, 100 * 1024);
  k_wash<S><<<304, 64, 100 * 1024, st>>>(p);
  return (int)cudaGetLastError();
}
extern "C" int wash(void *stream, void *p) {
  cudaStream_t st = (cudaStream_t)stream;
  return go<0>(st, (float *)p) | go<1>(st, (float *)p) | go<2>(st, (float *)p) | go<3>(st, (float *)p);
}
