// More deliberate faults (see fault.cu), one per process: the tensor core's memory, constant banks, tensor copies, other
// blocks' shared memory. ./fault3: the list
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define ONE 69
#define DEV __device__ __forceinline__
DEV uint32_t sa(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void naps(int n) { for (int i = 0; i < n; i++) asm volatile("nanosleep.u32 1000;"); }
DEV uint32_t peer(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }

// tensor memory. how 0 ld past 512 columns, 1 st past 512, 2 ld past the 64 allocated, 3 st past them, 4 ld with none
// allocated, 5 mma f16 into a column past 512, 6 mma whose operand is past shared memory, 7 commit to a bad barrier, 8 ld of
// a wild address
__global__ void k_fault_tm(int how, uint32_t *out) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint32_t tm;
  __shared__ __align__(8) uint64_t bar;
  const int wid = threadIdx.x >> 5;
  if (how != 4 && wid == 0) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 64;" ::"r"(sa(&tm)) : "memory");
  if (how == 4 && threadIdx.x == 0) tm = 0;
  if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&bar)));
  __syncthreads();
  if (wid != 2) { naps(100); return; }
  uint32_t v = 0, c = tm;
  if (how == 0 || how == 1) c = 600;
  if (how == 2 || how == 3) c = tm + 200;
  if (how == 8) c = 0x7fff0fffu;
  if (how == 0 || how == 2 || how == 4 || how == 8) { asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v) : "r"(c) : "memory"); asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
  if (how == 1 || how == 3) { asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(c), "r"(1u) : "memory"); asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
  if ((how == 5 || how == 6) && (threadIdx.x & 31) == 5) {
    // (smem descriptor: start address >> 4 in bits 0-13, stride byte offset >> 4 in 32-45, version 1 in 46-47, layout swizzle 128B (2) in 61-63)
    const uint64_t d = ((uint64_t)((how == 6 ? (1u << 20) : sa(sm)) >> 4) & 0x3fffull) | (512ull << 32) | (1ull << 46) | (2ull << 61);
    const uint64_t dd = how == 6 ? (d | 0x3fffull) : d;
    // (instruction descriptor: M 128, N 16, FP32 out, F16 in: bits 24-28 M >> 4, 17-22 N >> 3, 4-5 dtype out FP32 = 1)
    const uint32_t idesc = (8u << 24) | (2u << 17) | (1u << 4);
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(how == 5 ? 600u : c), "l"(dd), "l"(dd), "r"(idesc), "r"(0) : "memory");
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(&bar)) : "memory");
  }
  if (how == 7 && (threadIdx.x & 31) == 5) asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(&bar) + (1u << 20)) : "memory");
  naps(200);
  out[threadIdx.x] = v;
}

// constant banks: how 0 a kernel parameter's array, 1 a __constant__ array, 2 ld.param-like through a pointer
struct Par { uint32_t a[256]; };
__constant__ uint32_t C_ARR[256];
__global__ void k_fault_const(const __grid_constant__ Par p, int how, uint32_t at, uint32_t *out) {
  if (threadIdx.x != ONE) return;
  if (how == 0) out[0] = p.a[at];
  if (how == 1) out[0] = C_ARR[at];
  if (how == 2) out[0] = *(const volatile uint32_t *)((const uint8_t *)&p + (size_t)at * 4);
}

// tensor copies from a right tensor map. how 0 to 1 MB past shared memory, 1 the barrier 1 MB past, 2 blocks that end with
// theirs under way, 3 coordinates past the tensor, 4 a map whose base address is wild (2^52)
__global__ void k_fault_tma(const __grid_constant__ CUtensorMap tm, int how) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) uint64_t bar;
  if (threadIdx.x != 0) return;
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&bar)));
  const uint32_t d = sa(sm) + (how == 0 ? 1u << 20 : 0u), b = sa(&bar) + (how == 1 ? 1u << 20 : 0u);
  for (int i = 0; i < (how == 2 ? 16 : 1); i++)
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(d + i * 8192), "l"(&tm), "r"(0), "r"(how == 3 ? 1 << 30 : (int)((blockIdx.x * 16 + i) * 16)), "r"(b) : "memory");
  if (how != 2) naps(200);
}

// a cluster of two that both stay: how 0 st.async 1 MB past the peer's shared memory, 1 its barrier 1 MB past, 2 an arrive there,
// 3 an atomic there, 4 a generic load there, 5 a bulk copy from shared memory there, 6 rank 5 of 2
__global__ void k_fault_peer(int how, uint32_t *out) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) uint64_t bar;
  if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&bar)));
  naps(50);
  if (blockIdx.x == 1 || threadIdx.x != ONE) { naps(300); return; }
  const uint32_t far = 1u << 20, a = peer(sa(sm), how == 6 ? 5 : 1), b = peer(sa(&bar), 1);
  uint32_t v = 0;
  if (how == 0 || how == 1) asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%1,%1,%1}, [%2];" ::"r"(a + (how == 0 ? far : 0)), "r"(1u), "r"(b + (how == 1 ? far : 0)) : "memory");
  if (how == 2) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(b + far) : "memory");
  if (how == 3) asm volatile("atom.shared::cluster.add.u32 %0, [%1], 1;" : "=r"(v) : "r"(a + far) : "memory");
  if (how == 5) asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], 512, [%2];" ::"r"(a + far), "r"(sa(sm)), "r"(b) : "memory");
  if (how == 6) asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  naps(200);
  out[0] = v;
}

// alignment and the like: how 0 a misaligned shared load, 1 a misaligned global load, 2 a negative shared address, 3 an mbarrier
// with a misaligned address, 4 ldm/stm-like 16-byte shared load past the end, 5 a 4-byte barrier address of 0
__global__ void k_fault_odd(int how, uint64_t g, uint32_t *out) {
  extern __shared__ __align__(128) uint8_t sm[];
  if (threadIdx.x != ONE) return;
  uint32_t v = 0;
  if (how == 0) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(sa(sm) + 2) : "memory");
  if (how == 1) asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(g + 2) : "memory");
  if (how == 2) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(0xfffffff0u) : "memory");
  if (how == 3) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(sm) + 4) : "memory");
  if (how == 4) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(0xfffffff8u) : "memory");
  out[0] = v;
}

#define N_KINDS 28
static const char *NAMES[N_KINDS + 1] = {"none", "tensor memory: ld past 512 columns", "tensor memory: st past 512", "tensor memory: ld past the allocated",
    "tensor memory: st past the allocated", "tensor memory: ld, none allocated", "tensor memory: mma into column 600", "mma, operands past shared memory",
    "tcgen05.commit to a bad barrier", "tensor memory: ld of a wild address", "kernel parameter, index 2^28", "__constant__, index 2^28",
    "parameter by pointer, index 2^28", "kernel parameter, index 8192", "TMA to 1 MB past shared", "TMA, its barrier 1 MB past", "blocks end with TMA under way",
    "TMA past the tensor", "TMA of a wild base", "peer: st.async 1 MB past", "peer: st.async's barrier 1 MB past", "peer: arrive 1 MB past", "peer: atomic 1 MB past",
    "peer: bulk copy 1 MB past", "peer: rank 5 of 2", "misaligned shared load", "misaligned global load", "negative shared address", "misaligned barrier"};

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
  cudaFuncSetAttribute(k_fault_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, 128 << 10);
  cudaFuncSetAttribute(k_fault_tm, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 << 10);
  CUtensorMap tm = {};
  cuuint64_t dims[2] = {128, 131072}, strides[1] = {512};
  cuuint32_t box[2] = {128, 16}, es[2] = {1, 1};
  const CUresult tr = cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, k == 18 ? (void *)((1ull << 52) + 0x1000ull) : (void *)p, dims, strides, box, es,
                                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (k >= 14 && k <= 18 && tr != CUDA_SUCCESS) printf("tensor map: %d\n", (int)tr);
  Par par = {};
  if (k <= 9) k_fault_tm<<<1, 256, 64 << 10>>>(k - 1, p);
  else if (k <= 12) k_fault_const<<<1, 256>>>(par, k - 10, 1u << 28, p);
  else if (k == 13) k_fault_const<<<1, 256>>>(par, 0, 8192u, p);
  else if (k == 16) for (int i = 0; i < 4; i++) k_fault_tma<<<152, 256, 128 << 10>>>(tm, 2);
  else if (k <= 18) k_fault_tma<<<1, 256, 128 << 10>>>(tm, k - 14);
  else if (k <= 24) { const int h[6] = {0, 1, 2, 3, 5, 6}; cudaLaunchKernelEx(&two, k_fault_peer, h[k - 19], p); }
  else k_fault_odd<<<1, 256, 4096>>>(k - 25, (uint64_t)p, p);
  const cudaError_t e1 = cudaGetLastError(), e2 = cudaDeviceSynchronize();
  printf("%2d %-42s launch %d, then %d (%s)\n", k, NAMES[k], (int)e1, (int)e2, cudaGetErrorName(e2));
  fflush(stdout);
  _Exit(0);
}
