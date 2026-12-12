// More deliberate faults (see fault.cu), one per process: local memory by every road. ./fault4: the list
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define ONE 69
// how: 0 st.local at a + at, 1 st.local at the absolute address at, 2 a generic store at a + at, 3 a generic load at a + at,
// 4 a generic store at the local window's base + at, 5 ld.local absolute, 6 an array indexed in C++ (the compiler's way)
__global__ void k_l(int how, long long at, uint32_t *out) {
  volatile uint32_t a[64];
  for (int i = 0; i < 64; i++) a[(i * out[0] + i) & 63] = i;
  const uint32_t l = (uint32_t)(uint64_t)__cvta_generic_to_local((void *)a);
  const uint64_t g = (uint64_t)(void *)a;
  uint32_t v = 0;
  if (threadIdx.x == ONE) {
    if (how == 0) asm volatile("st.local.u32 [%0], %1;" ::"r"(l + (uint32_t)at), "r"(1u) : "memory");
    if (how == 1) asm volatile("st.local.u32 [%0], %1;" ::"r"((uint32_t)at), "r"(1u) : "memory");
    if (how == 2) asm volatile("st.u32 [%0], %1;" ::"l"(g + at), "r"(1u) : "memory");
    if (how == 3) asm volatile("ld.u32 %0, [%1];" : "=r"(v) : "l"(g + at) : "memory");
    if (how == 4) asm volatile("st.u32 [%0], %1;" ::"l"(g - l + at), "r"(1u) : "memory");
    if (how == 5) asm volatile("ld.local.u32 %0, [%1];" : "=r"(v) : "r"((uint32_t)at) : "memory");
    if (how == 6) v = a[at];
    if (how == 7) { asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(g) : "memory"); }        // a global load of a local address
    if (how == 8) { asm volatile("atom.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(g + at) : "memory"); }  // an atomic there
  }
  out[1 + threadIdx.x] = a[out[0] & 63] + v;
}
// a generic pointer in a kernel without a stack frame of its own: the windows of shared and local memory from fixed offsets
__global__ void k_win(uint64_t p, int how, uint32_t *out) {
  if (threadIdx.x != ONE) return;
  uint32_t v = 0;
  if (how == 0) asm volatile("st.u32 [%0], %1;" ::"l"(p), "r"(1u) : "memory");
  if (how == 1) asm volatile("ld.local.u32 %0, [%1];" : "=r"(v) : "r"((uint32_t)p) : "memory");
  if (how == 2) asm volatile("st.local.u32 [%0], %1;" ::"r"((uint32_t)p), "r"(1u) : "memory");
  out[0] = v;
}
#define N_KINDS 18
static const char *NAMES[N_KINDS + 1] = {"none", "generic store, local + 8 KB", "generic store, local + 64 KB", "generic store, local + 1 MB",
    "generic load, local - 64 KB", "generic load, local + 12 MB", "generic store at the window's base - 16", "st.local at -16", "st.local at 0x80000000",
    "st.local at 0x00ffffff0", "ld.local at 0x40000000", "a C++ array's element 2^20", "a C++ array's element -2^20", "ld.global of a local address",
    "atomic, local + 64 KB", "no frame: ld.local at 64 KB", "no frame: st.local at 0", "no frame: st.local at -16", "generic store, window base + 2^32 - 16"};
int main(int argc, char **argv) {
  const int k = argc > 1 ? atoi(argv[1]) : 0;
  if (k < 1 || k > N_KINDS) {
    for (int i = 1; i <= N_KINDS; i++) printf("%d %s\n", i, NAMES[i]);
    return 2;
  }
  uint32_t *p = nullptr;
  cudaMalloc((void **)&p, 1 << 20);
  cudaMemset(p, 0, 1 << 20);
  switch (k) {
    case 1: k_l<<<1, 256>>>(2, 8192, p); break;
    case 2: k_l<<<1, 256>>>(2, 65536, p); break;
    case 3: k_l<<<1, 256>>>(2, 1 << 20, p); break;
    case 4: k_l<<<1, 256>>>(3, -65536, p); break;
    case 5: k_l<<<1, 256>>>(3, 12 << 20, p); break;
    case 6: k_l<<<1, 256>>>(4, -16, p); break;
    case 7: k_l<<<1, 256>>>(1, -16, p); break;
    case 8: k_l<<<1, 256>>>(1, 0x80000000ll, p); break;
    case 9: k_l<<<1, 256>>>(1, 0xfffff0ll, p); break;
    case 10: k_l<<<1, 256>>>(5, 0x40000000ll, p); break;
    case 11: k_l<<<1, 256>>>(6, 1 << 20, p); break;
    case 12: k_l<<<1, 256>>>(6, -(1 << 20), p); break;
    case 13: k_l<<<1, 256>>>(7, 0, p); break;
    case 14: k_l<<<1, 256>>>(8, 65536, p); break;
    case 15: k_win<<<1, 256>>>(65536, 1, p); break;
    case 16: k_win<<<1, 256>>>(0, 2, p); break;
    case 17: k_win<<<1, 256>>>(0xfffffff0ull, 2, p); break;
    case 18: k_l<<<1, 256>>>(4, 0xfffffff0ll, p); break;
  }
  const cudaError_t e1 = cudaGetLastError(), e2 = cudaDeviceSynchronize();
  printf("%2d %-42s launch %d, then %d (%s)\n", k, NAMES[k], (int)e1, (int)e2, cudaGetErrorName(e2));
  fflush(stdout);
  _Exit(0);
}
