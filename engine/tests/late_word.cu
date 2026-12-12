// duo/test_lean.py: a kernel that is there early and, `ns` after its start, copies n bf16 values and then writes a
// lockstep sequence (tag + 256 x *ctr) into a word: this station's shared rows, late (k_up_land's s_own_done).
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void k_late(uint16_t *dst, const uint16_t *src, int n, uint64_t *word, const uint64_t *ctr, uint64_t tag,
                       unsigned long long ns) {
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
  do asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); while (t - t0 < ns);
  for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint64_t v = tag + 256ull * *(const volatile uint64_t *)ctr;
    __threadfence();
    asm volatile("st.release.gpu.u64 [%0], %1;" ::"l"(word), "l"(v) : "memory");
  }
}
extern "C" int late_word(void *st, void *dst, const void *src, int n, void *word, const void *ctr, unsigned long long tag,
                         unsigned long long ns) {
  k_late<<<1, 512, 0, (cudaStream_t)st>>>((uint16_t *)dst, (const uint16_t *)src, n, (uint64_t *)word, (const uint64_t *)ctr,
                                          tag, ns);
  return (int)cudaGetLastError();
}
