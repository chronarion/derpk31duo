// K31_DRAFT_CTX_EARLY=3 (docs/between-streams.md, 7): a wait between two streams that a captured CUDA graph can hold.
//   k_set    flag = 1 (the context projection's last kernel, on its stream)
//   k_take   one thread: until flag is 1, then flag = 0 (a node of the drafter's graph, on the branch that reads the
//            projection); 100 ms at most, counted in err
#include <cuda_runtime.h>

namespace {

__global__ void k_set(int *flag) {
  __threadfence();
  atomicExch(flag, 1);
}

__global__ void k_take(int *flag, unsigned *err) {
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  while (atomicCAS(flag, 1, 0) != 1) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (t - t0 > 100000000ull) {
      atomicAdd(err, 1u);
      break;
    }
  }
  __threadfence();
}

}  // namespace

extern "C" {

int ctxwait_set(void *stream, void *flag) {
  k_set<<<1, 1, 0, (cudaStream_t)stream>>>((int *)flag);
  return (int)cudaGetLastError();
}

int ctxwait_take(void *stream, void *flag, void *err) {
  k_take<<<1, 1, 0, (cudaStream_t)stream>>>((int *)flag, (unsigned *)err);
  return (int)cudaGetLastError();
}

}  // extern "C"
