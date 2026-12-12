// More deliberate faults (see fault.cu), one per process: global pointers that are no canonical addresses (what an index or a
// pointer made of float data gives). ./fault5: the list
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define ONE 69
__global__ void k_g(uint64_t at, int how, uint32_t *out) {
  if (threadIdx.x != ONE) return;
  uint32_t v = 0;
  if (how == 0) asm volatile("st.global.u32 [%0], %1;" ::"l"(at), "r"(1u) : "memory");
  if (how == 1) { asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory"); *out = v; }
  if (how == 2) { asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(at) : "memory"); *out = v; }
  if (how == 3) asm volatile("st.u32 [%0], %1;" ::"l"(at), "r"(1u) : "memory");
}
#define N_KINDS 8
static const char *NAMES[N_KINDS + 1] = {"none", "global store 2^56", "global store 2^57", "global store 2^60", "global load 0x0123456789abcde0",
    "global store 0x3f803f803f803f80", "global load base + 4 x 0x3f803f803f803f80", "global atomic 0xbf80bf80bf80bf80", "generic store 0x0123456789abcde0"};
int main(int argc, char **argv) {
  const int k = argc > 1 ? atoi(argv[1]) : 0;
  if (k < 1 || k > N_KINDS) {
    for (int i = 1; i <= N_KINDS; i++) printf("%d %s\n", i, NAMES[i]);
    return 2;
  }
  uint32_t *p = nullptr;
  cudaMalloc((void **)&p, 1 << 20);
  const uint64_t a[N_KINDS + 1] = {0, 1ull << 56, 1ull << 57, 1ull << 60, 0x0123456789abcde0ull, 0x3f803f803f803f80ull,
                                   (uint64_t)p + 4ull * 0x3f803f803f803f80ull, 0xbf80bf80bf80bf80ull, 0x0123456789abcde0ull};
  const int how[N_KINDS + 1] = {0, 0, 0, 0, 1, 0, 1, 2, 3};
  k_g<<<1, 256>>>(a[k], how[k], p);
  const cudaError_t e1 = cudaGetLastError(), e2 = cudaDeviceSynchronize();
  printf("%2d %-42s launch %d, then %d (%s)\n", k, NAMES[k], (int)e1, (int)e2, cudaGetErrorName(e2));
  fflush(stdout);
  _Exit(0);
}
