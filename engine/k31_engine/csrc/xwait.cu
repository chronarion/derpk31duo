// K31_COMMIT_SPLIT (commitsplit.py) and test_graph_xwait.py: an event-wait node captured into a CUDA graph (cudaStreamWaitEvent with cudaEventWaitExternal) holds the
// graph's later kernels until the event's latest record, made on another stream outside the graph, has completed.
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// the late writer (side stream): spins *wait_ns, then val[0] = *src (the step's number)
__global__ void k_late(const long long *wait_ns, const long long *src, long long *val) {
  const unsigned long long t0 = gtime();
  while ((long long)(gtime() - t0) < *wait_ns) {}
  *(volatile long long *)val = *src;
}
// the reader (in the graph): out[i] = val[0] for step i = *step
__global__ void k_read(const long long *val, const long long *step, long long *out) {
  out[*step] = *(const volatile long long *)val;
}
// work in the graph ahead of the wait
__global__ void k_busy(float *x, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = x[i] * 0.999f + 1.f;
}

extern "C" {
int xw_wait(void *stream, void *event, int external) {
  return (int)cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)event, external ? cudaEventWaitExternal : 0);
}
int xw_late(void *stream, const void *wait_ns, const void *src, void *val) {
  k_late<<<1, 1, 0, (cudaStream_t)stream>>>((const long long *)wait_ns, (const long long *)src, (long long *)val);
  return (int)cudaGetLastError();
}
int xw_read(void *stream, const void *val, const void *step, void *out) {
  k_read<<<1, 1, 0, (cudaStream_t)stream>>>((const long long *)val, (const long long *)step, (long long *)out);
  return (int)cudaGetLastError();
}
int xw_busy(void *stream, void *x, int n) {
  k_busy<<<132, 256, 0, (cudaStream_t)stream>>>((float *)x, n);
  return (int)cudaGetLastError();
}
}
