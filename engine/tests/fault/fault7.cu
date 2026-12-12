// More deliberate faults (see fault.cu), one per process: loads of host addresses that are no longer mapped, and the widths a global address
// may have. ./fault7: the list
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <cuda_runtime.h>

__global__ void k_l(uint64_t at, uint32_t *out) {
  if (threadIdx.x != 0) return;
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory");
  *out = v;
}
#define N_KINDS 14
static const char *NAMES[N_KINDS + 1] = {"none", "an unmapped anonymous page of the host's", "pinned host memory after cudaFreeHost", "device memory after cudaFree",
    "2^47 + 4096", "2^48 - 65536", "2^48 + 65536", "2^49 + 65536", "2^50 + 65536", "2^51 + 65536", "2^52 + 65536", "2^53 + 65536", "2^54 + 65536", "2^55 + 65536",
    "a host address, mapped but never touched (no fault meant)"};
int main(int argc, char **argv) {
  const int k = argc > 1 ? atoi(argv[1]) : 0;
  if (k < 1 || k > N_KINDS) {
    for (int i = 1; i <= N_KINDS; i++) printf("%d %s\n", i, NAMES[i]);
    return 2;
  }
  uint32_t *p = nullptr;
  cudaMalloc((void **)&p, 1 << 20);
  uint64_t at = 0;
  if (k == 1 || k == 14) {
    void *m = mmap(nullptr, 64 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    at = (uint64_t)m + (8 << 20);
    if (k == 1) munmap(m, 64 << 20);
  }
  if (k == 2) {
    void *m = nullptr;
    cudaMallocHost(&m, 64 << 20);
    at = (uint64_t)m + (8 << 20);
    cudaFreeHost(m);
  }
  if (k == 3) {
    void *m = nullptr;
    cudaMalloc(&m, 1ull << 30);
    at = (uint64_t)m + (8 << 20);
    cudaFree(m);
  }
  if (k == 4) at = (1ull << 47) + 4096;
  if (k == 5) at = (1ull << 48) - 65536;
  if (k >= 6 && k <= 13) at = (1ull << (42 + k)) + 65536;
  k_l<<<1, 32>>>(at, p);
  const cudaError_t e1 = cudaGetLastError(), e2 = cudaDeviceSynchronize();
  printf("%2d %-46s at %lx: launch %d, then %d (%s)\n", k, NAMES[k], (unsigned long)at, (int)e1, (int)e2, cudaGetErrorName(e2));
  fflush(stdout);
  _Exit(0);
}
