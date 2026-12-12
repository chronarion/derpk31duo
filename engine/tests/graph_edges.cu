// Two questions about kernels in a captured CUDA graph (graph_edges.py): which edges a programmatic launch gets when
// its stream also waits for another stream's kernel, and whether a launch priority decides which of two pending kernels
// gets the freed processors.
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ unsigned long long gt() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
// t[0] the first block's start, t[1] the last block's start, t[2] the last block's end; every block spins `ns`.
// trig: 1 lets dependents launch at the start, 0 at the end. smem: the launch's, to fill a processor
__global__ void __launch_bounds__(512) k_spin(unsigned long long *t, unsigned long long ns, int trig) {
  const unsigned long long t0 = gt();
  if (trig) asm volatile("griddepcontrol.launch_dependents;");
  if (threadIdx.x == 0) {
    atomicMin(&t[0], t0);
    atomicMax(&t[1], t0);
  }
  while (gt() - t0 < ns) {}
  if (threadIdx.x == 0) atomicMax(&t[2], gt());
}

extern "C" int spin(void *st, unsigned long long *t, unsigned long long ns, int trig, int blocks, int threads, int smem, int pdl,
                    int prio) {
  cudaFuncSetAttribute(k_spin, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  int n = 0;
  if (pdl) {
    at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[n++].val.programmaticStreamSerializationAllowed = 1;
  }
  if (prio) {
    at[n].id = cudaLaunchAttributePriority;
    at[n++].val.priority = prio;
  }
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = (cudaStream_t)st;
  cfg.attrs = at;
  cfg.numAttrs = n;
  return (int)cudaLaunchKernelEx(&cfg, k_spin, t, ns, trig);
}

// The handoff of a kernel's rows to the next: the producer's blocks each store 16-byte fragments of `buf` (one per
// thread) `ns` after their start, stamping the last store (t[2], max); the consumer, already resident (a programmatic
// launch), takes them behind griddepcontrol.wait (poll 0) or by polling each fragment until it holds no sentinel (poll
// 1; it puts the sentinels back when all its block's are there), and stamps when its block has all of its fragments
// (t[1], max). Both: 35 blocks of 128 threads, 4,480 fragments (5 rows of 7,168 bf16).
__global__ void k_produce(uint4 *buf, unsigned long long *t, unsigned long long ns) {
  const unsigned long long t0 = gt();
  asm volatile("griddepcontrol.launch_dependents;");
  while (gt() - t0 < ns) {}
  const int i = blockIdx.x * 128 + threadIdx.x;
  __syncthreads();
  buf[i] = make_uint4(i, i + 1, i + 2, i + 3);
  if (threadIdx.x == 0) atomicMax(&t[2], gt());
}
__global__ void k_consume(uint4 *buf, unsigned long long *t, int poll, unsigned *sink) {
  const int i = blockIdx.x * 128 + threadIdx.x;
  uint4 v;
  if (poll) {
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(buf + i) : "memory");
    } while (v.x == 0x80000000u || v.y == 0x80000000u || v.z == 0x80000000u || v.w == 0x80000000u);
  } else {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (threadIdx.x == 0) atomicMax(&t[0], gt());
    v = buf[i];
  }
  if (v.x + v.y + v.z + v.w == 0x12345u) *sink = v.x;
  __syncthreads();
  if (threadIdx.x == 0) atomicMax(&t[1], gt());
  buf[i] = make_uint4(0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
  if (poll) asm volatile("griddepcontrol.wait;" ::: "memory");
}
extern "C" int handoff(void *st, void *buf, unsigned long long *t, unsigned long long ns, int poll, void *sink) {
  k_produce<<<35, 128, 0, (cudaStream_t)st>>>((uint4 *)buf, t, ns);
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3(35);
  cfg.blockDim = dim3(128);
  cfg.stream = (cudaStream_t)st;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, k_consume, (uint4 *)buf, t, poll, (unsigned *)sink);
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}
