// More deliberate faults (see fault.cu), one per process: a load through an address that is not canonical, by one thread, one warp,
// several warps, a whole grid, beside other kernels' warps on the SM, and by a bulk copy: what the kernel log's warp number
// and its second word say. ./fault6: the list
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <cuda_runtime.h>

__global__ void k_a(uint64_t at, int lo, int hi, uint32_t *out) {
  const int t = threadIdx.x;
  if (t < lo || t >= hi) return;
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory");
  out[t] = v;
}
__global__ void k_bulk(uint64_t at, int tid, uint32_t *out) {
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t *bar = (uint64_t *)sm;
  if ((int)threadIdx.x == tid) {
    const uint32_t b = (uint32_t)__cvta_generic_to_shared(bar), d = (uint32_t)__cvta_generic_to_shared(sm + 128);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(b));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(1024) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(d), "l"(at), "r"(1024), "r"(b) : "memory");
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W_%=;\n}\n" ::"r"(b) : "memory");
    out[0] = *(volatile uint32_t *)(sm + 128);
  }
}
__device__ __forceinline__ uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__global__ void k_spin(uint64_t ns) {
  const uint64_t t0 = gtime();
  while (gtime() - t0 < ns) {}
}
#define N_KINDS 10
static const char *NAMES[N_KINDS + 1] = {"none", "4 warps, all threads", "1 warp, all threads", "4 warps, thread 0", "4 warps, warp 2's threads",
    "8 warps, all threads", "152 blocks of 8 warps, all threads", "2 warps, all threads", "1 warp beside 2 resident warps on every SM",
    "a bulk copy by thread 64 of 256", "4 warps beside 2 resident warps on every SM"};
int main(int argc, char **argv) {
  const int k = argc > 1 ? atoi(argv[1]) : 0;
  if (k < 1 || k > N_KINDS) {
    for (int i = 1; i <= N_KINDS; i++) printf("%d %s\n", i, NAMES[i]);
    return 2;
  }
  uint32_t *p = nullptr;
  cudaMalloc((void **)&p, 1 << 20);
  const uint64_t bad = (uint64_t)p + 4ull * 0x3f803f803f803f80ull;
  cudaStream_t s2;
  cudaStreamCreate(&s2);
  if (k == 8 || k == 10) {
    k_spin<<<152, 64, 0, s2>>>(300000000ull);
    usleep(50000);
  }
  if (k == 1 || k == 10) k_a<<<1, 128>>>(bad, 0, 128, p);
  if (k == 2 || k == 8) k_a<<<1, 32>>>(bad, 0, 32, p);
  if (k == 3) k_a<<<1, 128>>>(bad, 0, 1, p);
  if (k == 4) k_a<<<1, 128>>>(bad, 64, 96, p);
  if (k == 5) k_a<<<1, 256>>>(bad, 0, 256, p);
  if (k == 6) k_a<<<152, 256>>>(bad, 0, 256, p);
  if (k == 7) k_a<<<1, 64>>>(bad, 0, 64, p);
  if (k == 9) k_bulk<<<1, 256, 4096>>>(bad & ~0xfull, 64, p);
  const cudaError_t e1 = cudaGetLastError(), e2 = cudaDeviceSynchronize();
  printf("%2d %-46s launch %d, then %d (%s)\n", k, NAMES[k], (int)e1, (int)e2, cudaGetErrorName(e2));
  fflush(stdout);
  _Exit(0);
}
