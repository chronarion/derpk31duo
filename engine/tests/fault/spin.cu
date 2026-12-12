// A kernel that waits for a number in memory, as the vocabulary split's wait for the peer's message does (duo/vsx.cu k_vsx_wait): one
// block, one thread at work (test_spin_prof.py).
#include <stdint.h>
#include <cuda_runtime.h>

__global__ void k_spin(const uint64_t *flag, uint64_t seq, uint64_t timeout_ns, int *ok) {
  if (threadIdx.x) return;
  uint64_t t0, t, v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  int got = 1;
  for (;;) {
    asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(flag) : "memory");
    if (v >= seq) break;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (t - t0 > timeout_ns) { got = 0; break; }
  }
  *ok = got;
}
extern "C" int spin_launch(void *stream, const void *flag, uint64_t seq, uint64_t timeout_ns, void *ok) {
  k_spin<<<1, 32, 0, (cudaStream_t)stream>>>((const uint64_t *)flag, seq, timeout_ns, (int *)ok);
  return (int)cudaGetLastError();
}

// canaries: memory with a pattern in it, to see whether something else writes there
static const uint64_t PAT = 0x5aa5c33c0ff0a55aull;
__global__ void k_fill(uint64_t *p, uint64_t n) {
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) p[i] = PAT ^ i;
}
__global__ void k_look(const uint64_t *p, uint64_t n, unsigned long long *res) {   // [0] values changed, [1..7] some of them, [8..14] where
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t v = p[i];
    if (v != (PAT ^ i)) {
      const unsigned long long k = atomicAdd(res, 1ull);
      if (k < 7) {
        res[1 + k] = v;
        res[8 + k] = i * 8;
      }
    }
  }
}
extern "C" void *canary_new(uint64_t bytes) {
  void *p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
  k_fill<<<(int)((bytes / 8 + (1 << 16)) >> 16), 256>>>((uint64_t *)p, bytes / 8);
  return p;
}
extern "C" void canary_free(void *p) { cudaFree(p); }
// waits for the device; out [15]: as k_look's
extern "C" int canary_look(const void *p, uint64_t bytes, unsigned long long *out) {
  static unsigned long long *res = nullptr;
  if (!res) cudaMalloc((void **)&res, 128);
  cudaMemset(res, 0, 128);
  k_look<<<(int)((bytes / 8 + (1 << 16)) >> 16), 256>>>((const uint64_t *)p, bytes / 8, res);
  cudaDeviceSynchronize();
  cudaMemcpy(out, res, 120, cudaMemcpyDeviceToHost);
  return (int)cudaGetLastError();
}
