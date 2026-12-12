// Deliberate faults, one per process: what each kind of bad access is called (CUDA's error here; the Xid and its ESR words
// in the kernel log), and, with test_fault.py, whether a GPU core dump names its kernel while torch's profiler runs. A
// fault ends only the process that makes it.
//   nvcc -O3 -gencode arch=compute_103a,code=sm_103a -o fault fault.cu && ./fault 1      (./fault: the list)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define ONE 69                               // the one thread that faults (warp 2)
#define DEV __device__ __forceinline__

__global__ void k_good(int *p) { p[threadIdx.x] = (int)threadIdx.x; }

// shared memory: how 0 store, 1 load, 2 a generic pointer's store, 3 an atomic
__global__ void k_fault_shared(uint32_t at, int how, uint32_t *out) {
  extern __shared__ uint8_t sm[];
  if (threadIdx.x != ONE) return;
  const uint32_t s = (uint32_t)__cvta_generic_to_shared(sm) + at;
  uint32_t v = 0;
  if (how == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(s), "r"(1u) : "memory");
  if (how == 1) { asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(s) : "memory"); *out = v; }
  if (how == 2) asm volatile("st.u32 [%0], %1;" ::"l"((uint64_t)(sm) + at), "r"(1u) : "memory");
  if (how == 3) { asm volatile("atom.shared.add.u32 %0, [%1], 1;" : "=r"(v) : "r"(s) : "memory"); *out = v; }
}

// global memory: how 0 store, 1 load, 2 an atomic, 3 a generic load, 4 a 16-byte load
__global__ void k_fault_global(uint64_t at, int how, uint32_t *out) {
  if (threadIdx.x != ONE) return;
  uint32_t v = 0;
  if (how == 0) asm volatile("st.global.u32 [%0], %1;" ::"l"(at), "r"(1u) : "memory");
  if (how == 1) { asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory"); *out = v; }
  if (how == 2) { asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(at) : "memory"); *out = v; }
  if (how == 3) { asm volatile("ld.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory"); *out = v; }
  if (how == 4) { uint32_t a, b, c; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v), "=r"(a), "=r"(b), "=r"(c) : "l"(at) : "memory"); *out = v + a + b + c; }
}

__global__ void k_fault_local(uint32_t at) {
  uint32_t a[64];
  for (int i = 0; i < 64; i++) ((volatile uint32_t *)a)[i] = i;
  if (threadIdx.x == ONE) ((volatile uint32_t *)a)[at] = 1u;
}

// a bulk copy: src, length and place in shared memory given; waits for what a right one of 512 bytes would bring
__global__ void k_fault_bulk(uint64_t src, uint32_t bytes, uint32_t at) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) uint64_t bar;
  if (threadIdx.x != ONE) return;
  const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar), d = (uint32_t)__cvta_generic_to_shared(sm) + at;
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(b));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(512) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(d), "l"(src), "r"(bytes), "r"(b) : "memory");
  for (int i = 0; i < 4000; i++) asm volatile("nanosleep.u32 1000;");
}

extern "C" int fault_launch(void *stream, int kind, uint64_t at) {        // test_fault.py: 0 a good kernel, 1 a fault
  cudaStream_t st = (cudaStream_t)stream;
  if (kind == 0) k_good<<<1, 256, 0, st>>>((int *)at);
  else k_fault_shared<<<1, 256, 4096, st>>>(1u << 20, 0, (uint32_t *)at);
  return (int)cudaGetLastError();
}

#define N_KINDS 20
static const char *NAMES[N_KINDS + 1] = {"none", "shared store 1 MB past", "shared load 1 MB past",
    "generic store 1 MB past shared", "shared atomic 1 MB past", "shared load just past 4 KB of it", "bulk copy of 4 GB",
    "bulk copy of 1 MB", "bulk copy to 1 MB past shared", "bulk copy from 2^52", "bulk copy from -4096",
    "bulk copy from base + 2^31 x 6.3 MB", "global load 2^52", "global store 2^52", "global atomic 2^52",
    "generic load 2^52", "global load -4096", "global 16-byte load base + 2^31 x 6.3 MB", "global load, unmapped 48-bit",
    "local store 16 MB past", "local store 8 KB past"};

int main(int argc, char **argv) {
  const int k = argc > 1 ? atoi(argv[1]) : 0;
  if (k < 1 || k > N_KINDS) {
    for (int i = 1; i <= N_KINDS; i++) printf("%d %s\n", i, NAMES[i]);
    return 2;
  }
  uint32_t *p = nullptr;
  cudaMalloc((void **)&p, 1 << 24);
  const uint64_t b = (uint64_t)p, wild = (1ull << 52) + 0x1000ull, neg = (uint64_t)-4096ll,
                 idx = b + (1ull << 31) * 6291456ull;
  switch (k) {
    case 1: k_fault_shared<<<1, 256, 4096>>>(1u << 20, 0, p); break;
    case 2: k_fault_shared<<<1, 256, 4096>>>(1u << 20, 1, p); break;
    case 3: k_fault_shared<<<1, 256, 4096>>>(1u << 20, 2, p); break;
    case 4: k_fault_shared<<<1, 256, 4096>>>(1u << 20, 3, p); break;
    case 5: k_fault_shared<<<1, 256, 4096>>>(8192u, 1, p); break;
    case 6: k_fault_bulk<<<1, 256, 4096>>>(b, 0xfffffe00u, 0); break;
    case 7: k_fault_bulk<<<1, 256, 4096>>>(b, 1u << 20, 0); break;
    case 8: k_fault_bulk<<<1, 256, 4096>>>(b, 512, 1u << 20); break;
    case 9: k_fault_bulk<<<1, 256, 4096>>>(wild, 512, 0); break;
    case 10: k_fault_bulk<<<1, 256, 4096>>>(neg, 512, 0); break;
    case 11: k_fault_bulk<<<1, 256, 4096>>>(idx, 512, 0); break;
    case 12: k_fault_global<<<1, 256>>>(wild, 1, p); break;
    case 13: k_fault_global<<<1, 256>>>(wild, 0, p); break;
    case 14: k_fault_global<<<1, 256>>>(wild, 2, p); break;
    case 15: k_fault_global<<<1, 256>>>(wild, 3, p); break;
    case 16: k_fault_global<<<1, 256>>>(neg, 1, p); break;
    case 17: k_fault_global<<<1, 256>>>(idx, 4, p); break;
    case 18: k_fault_global<<<1, 256>>>(0x0000600000000000ull, 1, p); break;
    case 19: k_fault_local<<<1, 256>>>(1u << 22); break;
    case 20: k_fault_local<<<1, 256>>>(2048u); break;
  }
  const cudaError_t e1 = cudaGetLastError(), e2 = cudaDeviceSynchronize();
  printf("%2d %-40s launch %d, then %d (%s)\n", k, NAMES[k], (int)e1, (int)e2, cudaGetErrorName(e2));
  fflush(stdout);
  _Exit(0);
}
