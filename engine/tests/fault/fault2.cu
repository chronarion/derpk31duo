// More deliberate faults (see fault.cu), one per process: which kinds of bad access the kernel log's Xid 13 "Out Of Range
// Address" words tell apart (bits 24-31 of the first ESR word). Local memory, other blocks' shared memory, barriers,
// copies that are still under way when their block ends.
//   nvcc -O3 -gencode arch=compute_103a,code=sm_103a -o fault2 fault2.cu -lcuda && ./fault2 1      (./fault2: the list)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define ONE 69                               // the one thread that faults (warp 2)
#define DEV __device__ __forceinline__
DEV uint32_t sa(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void naps(int n) { for (int i = 0; i < n; i++) asm volatile("nanosleep.u32 1000;"); }
DEV uint32_t peer(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }

// local memory: how 0 store, 1 load, 2 a generic pointer's store
__global__ void k_fault_local(uint32_t at, int how, uint32_t *out) {
  volatile uint32_t a[64];
  for (int i = 0; i < 64; i++) a[(i * out[0] + i) & 63] = i;
  const uint32_t l = (uint32_t)(uint64_t)__cvta_generic_to_local((void *)a) + at;
  uint32_t v = 0;
  if (threadIdx.x == ONE) {
    if (how == 0) asm volatile("st.local.u32 [%0], %1;" ::"r"(l), "r"(1u) : "memory");
    if (how == 1) asm volatile("ld.local.u32 %0, [%1];" : "=r"(v) : "r"(l) : "memory");
    if (how == 2) asm volatile("st.u32 [%0], %1;" ::"l"((uint64_t)(void *)a + at), "r"(1u) : "memory");
  }
  out[1 + threadIdx.x] = a[out[0] & 63] + v;
}

// a cluster of two: block 1 may end at once, block 0 then touches its shared memory. how 0 load of it (there), 1 load 1 MB
// past it, 2 load after it ended, 3 st.async after it ended, 4 remote barrier arrive after it ended, 5 atomic after it ended
__global__ void k_fault_peer(int how, uint32_t *out) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) uint64_t bar;
  if (blockIdx.x == 1) {
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&bar)));
    naps(how < 2 ? 400 : 0);
    return;
  }
  naps(40);
  if (threadIdx.x != ONE) { naps(100); return; }
  const uint32_t a = peer(sa(sm) + (how == 1 ? 1u << 20 : 0u), 1), b = peer(sa(&bar), 1);
  uint32_t v = 0;
  if (how <= 2) asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  if (how == 3) asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%1,%1,%1}, [%2];" ::"r"(a), "r"(1u), "r"(b) : "memory");
  if (how == 4) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(b) : "memory");
  if (how == 5) asm volatile("atom.shared::cluster.add.u32 %0, [%1], 1;" : "=r"(v) : "r"(a) : "memory");
  out[0] = v;
}

// one block's other uses of shared memory, 1 MB past it. how 0 cp.async's 16 bytes, 1 an mbarrier's arrive, 2 a
// try_wait, 3 a bulk copy from shared memory to global, 4 cp.async from a wild global pointer, 5 a bulk load's barrier
__global__ void k_fault_misc(int how, uint32_t *g) {
  extern __shared__ __align__(128) uint8_t sm[];
  if (threadIdx.x != ONE) return;
  const uint32_t s = sa(sm), far = s + (1u << 20);
  if (how == 0) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(far), "l"(g) : "memory"); asm volatile("cp.async.wait_all;" ::: "memory"); }
  if (how == 1) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(far) : "memory");
  if (how == 2) { int r; asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.b32 %0, 1, 0, p; }" : "=r"(r) : "r"(far) : "memory"); g[8] = r; }
  if (how == 3) { asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 512;" ::"l"(g), "r"(far) : "memory"); asm volatile("cp.async.bulk.commit_group;" ::: "memory"); asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
  if (how == 4) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"((1ull << 52) + 0x1000ull) : "memory"); asm volatile("cp.async.wait_all;" ::: "memory"); }
  if (how == 5) { asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 512, [%2];" ::"r"(s), "l"(g), "r"(far) : "memory"); naps(100); }
}

// every block: copies into its shared memory, and it ends without waiting for them. how 0 bulk copies (128 KB), 1 cp.async
// (16 KB), 2 bulk copies from shared memory to global (128 KB)
__global__ void k_fault_leave(int how, uint8_t *g) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) uint64_t bar;
  uint8_t *src = g + (size_t)blockIdx.x * (128 << 10);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&bar)));
    if (how != 1)
      for (int i = 0; i < 16; i++) {
        if (how == 0) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 8192, [%2];" ::"r"(sa(sm + i * 8192)), "l"(src + i * 8192), "r"(sa(&bar)) : "memory");
        else asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 8192;" ::"l"(src + i * 8192), "r"(sa(sm + i * 8192)) : "memory");
      }
  }
  if (how == 1)
    for (int i = 0; i < 4; i++)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa(sm + (threadIdx.x + 256 * i) * 16)), "l"(src + (threadIdx.x + 256 * i) * 16) : "memory");
}

__device__ __noinline__ int deep(int n, volatile int *p) { volatile int pad[512]; pad[n & 511] = n; return n <= 0 ? *p : deep(n - 1, p) + pad[(n * 7) & 511]; }
__global__ void k_fault_stack(int n, int *p) { if (threadIdx.x == ONE) p[1] = deep(n, p); }

// tensor copies (TMA): how 0 into shared memory 1 MB past, 1 blocks that end with theirs under way, 2 coordinates past the tensor
__global__ void k_fault_tma(const __grid_constant__ CUtensorMap tm, int how) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) uint64_t bar;
  if (threadIdx.x != 0) return;
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&bar)));
  const uint32_t d = sa(sm) + (how == 0 ? 1u << 20 : 0u);
  for (int i = 0; i < (how == 1 ? 16 : 1); i++)
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(d + i * 8192), "l"(&tm), "r"(0), "r"(how == 2 ? 1 << 30 : (int)((blockIdx.x * 16 + i) * 16)), "r"(sa(&bar)) : "memory");
  if (how != 1) naps(200);
}

#define N_KINDS 25
static const char *NAMES[N_KINDS + 1] = {"none", "local store 16 MB past", "local load 16 MB past", "generic store 16 MB past local",
    "local store 8 KB past", "cluster: load of the peer's, there", "cluster: load 1 MB past the peer's", "cluster: load, the peer has ended",
    "cluster: st.async, the peer has ended", "cluster: barrier arrive, the peer has ended", "cluster: atomic, the peer has ended",
    "cp.async to 1 MB past shared", "mbarrier arrive 1 MB past", "mbarrier try_wait 1 MB past", "bulk store from 1 MB past shared",
    "cp.async from 2^52", "bulk load, its barrier 1 MB past", "blocks end with bulk loads under way", "blocks end with cp.async under way",
    "blocks end with bulk stores under way", "stack: 64 calls of 2 KB", "TMA to 1 MB past shared", "blocks end with TMA loads under way",
    "TMA past the tensor", "local store 1 KB past", "local load 64 KB past"};

int main(int argc, char **argv) {
  const int k = argc > 1 ? atoi(argv[1]) : 0;
  if (k < 1 || k > N_KINDS) {
    for (int i = 1; i <= N_KINDS; i++) printf("%d %s\n", i, NAMES[i]);
    return 2;
  }
  uint32_t *p = nullptr;
  cudaMalloc((void **)&p, 1 << 26);
  cudaMemset(p, 0, 1 << 26);
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t two = {};
  two.gridDim = dim3(2); two.blockDim = dim3(256); two.dynamicSmemBytes = 4096; two.attrs = at; two.numAttrs = 1;
  cudaFuncSetAttribute(k_fault_leave, cudaFuncAttributeMaxDynamicSharedMemorySize, 128 << 10);
  cudaFuncSetAttribute(k_fault_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, 128 << 10);
  CUtensorMap tm;
  cuuint64_t dims[2] = {512, 131072}, strides[1] = {512};
  cuuint32_t box[2] = {512, 16}, es[2] = {1, 1};
  const CUresult tr = cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, p, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (k >= 21 && k <= 23 && tr != CUDA_SUCCESS) printf("tensor map: %d\n", (int)tr);
  switch (k) {
    case 1: k_fault_local<<<1, 256>>>(1u << 24, 0, p); break;
    case 2: k_fault_local<<<1, 256>>>(1u << 24, 1, p); break;
    case 3: k_fault_local<<<1, 256>>>(1u << 24, 2, p); break;
    case 4: k_fault_local<<<1, 256>>>(8192u, 0, p); break;
    case 5: case 6: case 7: case 8: case 9: case 10: cudaLaunchKernelEx(&two, k_fault_peer, k - 5, p); break;
    case 11: case 12: case 13: case 14: case 15: case 16: k_fault_misc<<<1, 256, 4096>>>(k - 11, p); break;
    case 17: case 18: case 19: for (int i = 0; i < 20; i++) k_fault_leave<<<304, 256, 128 << 10>>>(k - 17, (uint8_t *)p); break;
    case 20: k_fault_stack<<<1, 256>>>(64, (int *)p); break;
    case 21: k_fault_tma<<<1, 256, 128 << 10>>>(tm, 0); break;
    case 22: for (int i = 0; i < 20; i++) k_fault_tma<<<304, 256, 128 << 10>>>(tm, 1); break;
    case 23: k_fault_tma<<<1, 256, 128 << 10>>>(tm, 2); break;
    case 24: k_fault_local<<<1, 256>>>(1024u, 0, p); break;
    case 25: k_fault_local<<<1, 256>>>(65536u, 1, p); break;
  }
  const cudaError_t e1 = cudaGetLastError(), e2 = cudaDeviceSynchronize();
  printf("%2d %-42s launch %d, then %d (%s)\n", k, NAMES[k], (int)e1, (int)e2, cudaGetErrorName(e2));
  fflush(stdout);
  _Exit(0);
}
