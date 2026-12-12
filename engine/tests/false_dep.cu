// false_dep.py's kernel: one block that runs for `ns` nanoseconds (the GPU's global timer) and takes one SM at most.
#include <cuda_runtime.h>

__device__ __forceinline__ long long now() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void k_spin(long long ns, unsigned *out) {
  const long long t0 = now();
  while (now() - t0 < ns) {}
  atomicAdd(out, 1u);
}

extern "C" int fd_spin(cudaStream_t st, long long ns, unsigned *out) {
  k_spin<<<1, 1, 0, st>>>(ns, out);
  return (int)cudaGetLastError();
}

extern "C" int fd_h2d(cudaStream_t st, void *dst, const void *src, size_t n) {
  return (int)cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, st);
}

extern "C" int fd_d2h(cudaStream_t st, void *dst, const void *src, size_t n) {
  return (int)cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, st);
}
