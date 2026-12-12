// L2 prefetch of weight ranges (a bench first: engine/tests/bench_l2.py): a range's lines brought into the GPU's L2 while
// another kernel runs, so the kernel that reads them next streams them from there.
//   mode 0   prefetch.global.L2, one per 128-byte line (a hint: no register, no wait)
//   mode 1   plain 16-byte loads of every byte, dropped (the same lines through this SM's L1)
#include <stdint.h>

__global__ void k_pf(const uint8_t *p, long long lines, int mode) {
  const long long n = (long long)gridDim.x * blockDim.x;
  if (mode == 0) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < lines; i += n)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p + i * 128));
  } else {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, W = blockDim.x >> 5;
    for (long long i = (blockIdx.x * (long long)W + w) * 4; i < lines; i += gridDim.x * (long long)W * 4) {
      unsigned a, b, c, d;
      asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(p + i * 128 + lane * 16) : "memory");
    }
  }
}

// plain reads with a sum, so nothing is dropped: the time of reading a range
__global__ void k_rd(const uint8_t *p, long long lines, unsigned *out) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, W = blockDim.x >> 5;
  unsigned s = 0;
  for (long long i = (blockIdx.x * (long long)W + w) * 4; i < lines; i += gridDim.x * (long long)W * 4) {
    const uint4 v = *(const uint4 *)(p + i * 128 + lane * 16);
    s += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (s == 0x12345678u) out[0] = s;
}

extern "C" {
int pf_l2(cudaStream_t st, const void *p, long long bytes, int nb, int mode) {
  k_pf<<<nb, 256, 0, st>>>((const uint8_t *)p, bytes / 128, mode);
  return (int)cudaGetLastError();
}
int pf_read(cudaStream_t st, const void *p, long long bytes, int nb, void *out) {
  k_rd<<<nb, 256, 0, st>>>((const uint8_t *)p, bytes / 128, (unsigned *)out);
  return (int)cudaGetLastError();
}
}
