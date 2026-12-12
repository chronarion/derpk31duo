// Stand-ins for tests/unitk_side/test_unitk_side_gpu.py (what runs beside unitk): the stager (48 blocks, 98,432 bytes
// of shared memory each, launched as a programmatic dependent of the plan, waits for it and stages nothing), a busy
// one-block kernel (the band send's shape: 512 threads, 4,740 bytes, spinning ns nanoseconds), a one-warp delay.
#include <cstdint>

static __device__ inline unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

__global__ void stager_k(const int *list, int *sink) {
  extern __shared__ char sm[];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int s = 0;
    for (int i = 0; i < 16; i++) s += list[i];
    sm[0] = (char)s;
    sink[0] = sm[0];
  }
}

__global__ void busy_k(long long ns, int *sink) {
  extern __shared__ char sm[];
  const unsigned long long t0 = gtime();
  unsigned x = threadIdx.x;
  while ((long long)(gtime() - t0) < ns) x = x * 1664525u + 1013904223u;
  sm[threadIdx.x] = (char)x;
  if (threadIdx.x == 0) sink[1] = sm[0];
}

__global__ void delay_k(long long ns) {
  const unsigned long long t0 = gtime();
  while ((long long)(gtime() - t0) < ns) {}
}

// one byte of every `stride` bytes of nb buffers of n bytes (TLB pressure: one page each)
__global__ void touch_k(const unsigned char *const *bufs, int nb, size_t n, size_t stride, int *sink) {
  const long long pages = (long long)nb * (long long)(n / stride);
  unsigned x = 0;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < pages; i += gridDim.x * blockDim.x)
    x += bufs[i / (n / stride)][(i % (n / stride)) * stride];
  if (x == 0xffffffffu) sink[2] = (int)x;
}

extern "C" {
int us_touch(void *stream, const void *bufs, int nb, unsigned long long n, unsigned long long stride, int *sink) {
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(128);
  c.blockDim = dim3(256);
  c.stream = (cudaStream_t)stream;
  return (int)cudaLaunchKernelEx(&c, touch_k, (const unsigned char *const *)bufs, nb, (size_t)n, (size_t)stride, sink);
}

int us_stager(void *stream, const int *list, int *sink) {
  static int opt = (int)cudaFuncSetAttribute(stager_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 98432);
  if (opt) return opt;                                        // (over 48 KB of shared memory needs the opt-in)
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(48);
  c.blockDim = dim3(256);
  c.dynamicSmemBytes = 98432;
  c.stream = (cudaStream_t)stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a;
  c.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&c, stager_k, list, sink);
}

int us_busy(void *stream, long long ns, int *sink) {
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(1);
  c.blockDim = dim3(512);
  c.dynamicSmemBytes = 4740;
  c.stream = (cudaStream_t)stream;
  return (int)cudaLaunchKernelEx(&c, busy_k, ns, sink);
}

int us_delay(void *stream, long long ns) {
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(1);
  c.blockDim = dim3(32);
  c.stream = (cudaStream_t)stream;
  return (int)cudaLaunchKernelEx(&c, delay_k, ns);
}
}
