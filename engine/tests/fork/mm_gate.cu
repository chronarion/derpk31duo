// Stand-ins for the kernels around MegaMoE in a decode layer (tests/fork/mm_gate.py), each block holding its SM until a time
// that the call's clock kernel has set. Build (with tests/wash.cu, the code wash):
//   nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -shared -Xcompiler -fPIC -o libmmgate.so mm_gate.cu ../wash.cu
// t (int64, device): [0] the clock kernel's time, [1] the time MegaMoE can start: the clock's + lead ns, [2] the end stamp;
// s (int64, device), 4 words a stand-in: [0] its first block's start, [1] its last block's start, [2] its last block's end.
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ long long now() {
  long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__global__ void k_clock(long long *t, long long lead) {
  if (threadIdx.x == 0) {
    const long long a = now();
    t[0] = a;
    t[1] = a + lead;
  }
}
__global__ void k_stamp(long long *p) {
  if (threadIdx.x == 0) *p = now();
}
// as the shared experts' down or the stager before MegaMoE (its dependents let in at once: MegaMoE's blocks take SMs as
// these leave them), or as the RTX's request on a stream of its own: until t[1] + off ns
__global__ void __maxnreg__(64) k_hold(const long long *t, long long off, long long *s, int early) {
  extern __shared__ long long sm[];
  if (early) asm volatile("griddepcontrol.launch_dependents;");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) {
    const long long a = now();
    atomicMin(s, a);
    atomicMax(s + 1, a);
    sm[0] = *(const volatile long long *)(t + 1) + off;
  }
  __syncthreads();
  const long long end = sm[0];
  while (now() < end) {
  }
  __syncthreads();
  if (threadIdx.x == 0) atomicMax(s + 2, now());
}

namespace {
int launch_hold(cudaStream_t st, int blocks, int threads, size_t smem, bool pdl, const long long *t, long long off,
                long long *s, int early) {
  static size_t set = 0;
  static bool carve = false;
  if (!carve) {   // (the whole split for shared memory, as the engine's own kernels here ask: MegaMoE's SMs need no change)
    const cudaError_t e = cudaFuncSetAttribute(k_hold, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (e != cudaSuccess) return (int)e;
    carve = true;
  }
  if (smem > set) {
    const cudaError_t e = cudaFuncSetAttribute(k_hold, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, k_hold, t, off, s, early);
}
}  // namespace

extern "C" {
int mmgate_clock(void *stream, void *t, long long lead) {
  k_clock<<<1, 32, 0, (cudaStream_t)stream>>>((long long *)t, lead);
  return (int)cudaGetLastError();
}
int mmgate_stamp(void *stream, void *p) {
  k_stamp<<<1, 32, 0, (cudaStream_t)stream>>>((long long *)p);
  return (int)cudaGetLastError();
}
int mmgate_hold(void *stream, int blocks, int threads, long long smem, int pdl, const void *t, long long off, void *s,
                int early) {
  return launch_hold((cudaStream_t)stream, blocks, threads, (size_t)smem, pdl != 0, (const long long *)t, off, (long long *)s,
                     early);
}
}
