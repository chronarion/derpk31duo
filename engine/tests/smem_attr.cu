// smem_attr.py's kernel: touches all of its dynamic shared memory. smem_launch sets the function's limit (cudaFuncAttribute
// MaxDynamicSharedMemorySize) to `limit` bytes first, then (bytes > 0) launches it with `bytes` of dynamic shared memory.
#include <cuda_runtime.h>

__global__ void k_touch(unsigned *out, int words) {
  extern __shared__ unsigned sm[];
  for (int i = threadIdx.x; i < words; i += blockDim.x) sm[i] = i * 2654435761u;
  __syncthreads();
  unsigned s = 0;
  for (int i = threadIdx.x; i < words; i += blockDim.x) s += sm[(i * 7 + blockIdx.x) % words];
  atomicAdd(out, s);
}

extern "C" int smem_launch(cudaStream_t st, unsigned *out, int bytes, int limit, int blocks) {
  cudaError_t e = cudaFuncSetAttribute(k_touch, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
  if (e != cudaSuccess) return (int)e;
  if (bytes <= 0) return 0;
  k_touch<<<blocks, 256, bytes, st>>>(out, bytes / 4);
  return (int)cudaGetLastError();
}
