// Which settings let a small kernel's blocks join the SMs of a large one (bench_carve.py): two spinning kernels with dynamic
// shared memory; each writes its first block's start and its last block's end.
#include <cuda_runtime.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
namespace {
DEV unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
template <int ID>
__global__ void k_spin(unsigned long long *out, unsigned long long ns) {
  extern __shared__ uint8_t sm[];
  const unsigned long long t0 = gt();
  sm[threadIdx.x] = (uint8_t)t0;
  while (gt() - t0 < ns) {
  }
  if (threadIdx.x == 0) {
    atomicMin(out, t0);
    atomicMax(out + 1, t0);
    atomicMax(out + 2, gt() + (sm[1] == 255 && sm[2] == 254));
  }
}
template <int ID>
int go(cudaStream_t st, unsigned long long *out, unsigned long long ns, int blocks, int threads, int smem, int carve) {
  cudaFuncSetAttribute(k_spin<ID>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaError_t e = cudaFuncSetAttribute(k_spin<ID>, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
  if (e != cudaSuccess) return (int)e;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(blocks); cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  return (int)cudaLaunchKernelEx(&cfg, k_spin<ID>, out, ns);
}
}  // namespace
extern "C" {
int spin_big(cudaStream_t st, void *out, unsigned long long ns, int blocks, int threads, int smem, int carve) {
  return go<0>(st, (unsigned long long *)out, ns, blocks, threads, smem, carve);
}
int spin_small(cudaStream_t st, void *out, unsigned long long ns, int blocks, int threads, int smem, int carve) {
  return go<1>(st, (unsigned long long *)out, ns, blocks, threads, smem, carve);
}
int spin_third(cudaStream_t st, void *out, unsigned long long ns, int blocks, int threads, int smem, int carve) {
  return go<2>(st, (unsigned long long *)out, ns, blocks, threads, smem, carve);
}
}
