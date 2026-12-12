// K31_DRAFT_ATTN (docs/draft-lin.md, "The attention"): the drafter's attention in a decode call: per request n queries (up to
// 4) of 96 heads over the keys of 16 heads in vLLM's paged cache, the last `window` tokens before each query and itself.
//
// One cluster of eight blocks per request and key head; block s takes the s-th eighth of the keys: six query heads by n
// queries against them (BF16 mma), the softmax by its own largest score, the weighted values; then every block of the
// cluster puts an eighth of the output together from all eight blocks' parts. Every sum runs in a fixed order.
#include <stdint.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define DEV __device__ __forceinline__

namespace draftatt {

constexpr int D = 64, HK = 16, GQ = 6, HQ = HK * GQ;   // a head's width; key heads; query heads per key head, in all
constexpr int MAXN = 4, QN = GQ * MAXN, QP = 32;       // queries a request, a key head; these in groups of 16
constexpr int CS = 8, NW = 8, NT = NW * 32;            // blocks per cluster; warps and threads per block
constexpr int KM = 288;                                // keys per block, at most

struct Args {                                          // draftatt.py _Args
  const uint16_t *q, *kv;                              // BF16 [R n][HQ D]; the cache [page][HK][bs][2 D]: key, value
  uint16_t *out;                                       // BF16 [R n][HQ D]
  const int *qsl, *len, *table;                        // [R + 1]: first queries; [R]: lengths with the queries; [R][..]: pages
  long long tstride;                                   // the page table's row
  float scale;
  int bs, window, R, n;                                // tokens per page; tokens before a query; requests; queries of each
};

struct Sm {
  __align__(16) uint16_t q[QP][D];                     // the block's queries
  __align__(16) uint16_t kv[KM][2 * D];                // its keys and values
  uint64_t full;
  float s[QN][KM];                                     // scores
  __align__(16) uint16_t p[QP][KM];                    // weights (BF16)
  float o[QP][D], top[QP], sum[QP];                    // weighted values; the largest score; the weights' sum
};

DEV uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t *bar) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(bar))); }
DEV void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEV void mbar_expect(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint64_t *bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}\n" ::"r"(smem_u32(bar)), "r"(phase) : "memory");
}
DEV void bulk_load(void *dst, const void *src, uint32_t bytes, uint64_t *bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEV float bf(uint32_t b) { return __uint_as_float(b << 16); }
DEV uint16_t to_bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
DEV void mma_bf16(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(NT) k_att(const Args a) {
  namespace cg = cooperative_groups;
  extern __shared__ __align__(16) uint8_t sm_[];
  Sm &sm = *reinterpret_cast<Sm *>(sm_);
  cg::cluster_group cl = cg::this_cluster();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int c = blockIdx.x / CS, part = blockIdx.x % CS, r = c / HK, h = c % HK, n = a.n, qn = GQ * n;
  if (tid == 0) {
    mbar_init(&sm.full);
    mbar_init_fence();
  }
  // ---- the block's keys [k0, k0 + nk)
  const int L = a.len[r], p0 = L - n, lo = max(0, p0 - a.window), cnt = L - lo;
  const int per = min(((cnt + CS - 1) / CS + 15) / 16 * 16, KM);
  const int k0 = lo + part * per, nk = max(0, min(per, L - k0)), pad = (nk + 15) / 16 * 16;
  const int q0 = a.qsl[r];
  // queries: query head h GQ + j of the request's query i in row i GQ + j
  for (int i = tid; i < QP * (D / 8); i += NT) {
    const int row = i / (D / 8), w = i % (D / 8);
    *(uint4 *)&sm.q[row][w * 8] = row < qn ? *(const uint4 *)(a.q + ((long long)(q0 + row / GQ) * HQ + h * GQ + row % GQ) * D + w * 8)
                                           : make_uint4(0u, 0u, 0u, 0u);
  }
  for (int i = nk * 16 + tid; i < pad * 16; i += NT)   // (zeros up to the next 16 keys)
    *(uint4 *)&sm.kv[i >> 4][(i & 15) * 8] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();                                     // (the barrier is there)
  if (nk > 0) {                                        // thread i takes the block's i-th page (a part of it at the ends)
    const int pg = k0 / a.bs + tid, j0 = max(k0, pg * a.bs), j1 = min(k0 + nk, (pg + 1) * a.bs);
    if (tid == 0) mbar_expect(&sm.full, (uint32_t)(nk * 4 * D));
    if (j0 < j1) {
      const long long page = a.table[r * a.tstride + pg];
      bulk_load(sm.kv[j0 - k0], a.kv + ((page * HK + h) * a.bs + j0 % a.bs) * (2 * D), (uint32_t)((j1 - j0) * 4 * D), &sm.full);
    }
    mbar_wait(&sm.full, 0);
  }
  // ---- scores: 16 queries by 8 keys a step
  const int qg_n = (qn + 15) / 16, l4 = lane >> 2, l2 = (lane & 3) * 2;
  for (int u = wid; u < qg_n * (pad / 8); u += NW) {
    const int qr = u % qg_n * 16, kr = u / qg_n * 8;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < D; k += 16) {
      const uint32_t A[4] = {*(const uint32_t *)&sm.q[qr + l4][k + l2], *(const uint32_t *)&sm.q[qr + l4 + 8][k + l2],
                             *(const uint32_t *)&sm.q[qr + l4][k + l2 + 8], *(const uint32_t *)&sm.q[qr + l4 + 8][k + l2 + 8]};
      const uint32_t *kp = (const uint32_t *)&sm.kv[kr + l4][k + l2];
      mma_bf16(x, A, kp[0], kp[4]);
    }
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int qi = qr + l4 + (e >= 2 ? 8 : 0), ki = kr + l2 + (e & 1);
      if (qi < qn) sm.s[qi][ki] = x[e] * a.scale;
    }
  }
  __syncthreads();
  // ---- each query's weights over the block's keys
  for (int qi = wid; qi < QP; qi += NW) {
    float m = -INFINITY, z = 0.f;
    const int at = p0 + qi / GQ;                       // the query's place
    auto sees = [&](int t) { return qi < qn && t < nk && k0 + t <= at && k0 + t >= at - a.window; };
    for (int t = lane; t < pad; t += 32)
      if (sees(t)) m = fmaxf(m, sm.s[qi][t]);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    for (int t = lane; t < pad; t += 32) {
      const float e = sees(t) ? expf(sm.s[qi][t] - m) : 0.f;
      z += e;
      sm.p[qi][t] = to_bf(e);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(~0u, z, o);
    if (lane == 0) sm.top[qi] = m, sm.sum[qi] = z;
  }
  __syncthreads();
  // ---- the weighted values: 16 queries by 8 places a step
  for (int u = wid; u < qg_n * (D / 8); u += NW) {
    const int qr = u % qg_n * 16, d0 = u / qg_n * 8;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < pad; t += 16) {
      const uint32_t A[4] = {*(const uint32_t *)&sm.p[qr + l4][t + l2], *(const uint32_t *)&sm.p[qr + l4 + 8][t + l2],
                             *(const uint32_t *)&sm.p[qr + l4][t + l2 + 8], *(const uint32_t *)&sm.p[qr + l4 + 8][t + l2 + 8]};
      const int dd = d0 + l4;
      const uint32_t b0 = (uint32_t)sm.kv[t + l2][D + dd] | (uint32_t)sm.kv[t + l2 + 1][D + dd] << 16;
      const uint32_t b1 = (uint32_t)sm.kv[t + l2 + 8][D + dd] | (uint32_t)sm.kv[t + l2 + 9][D + dd] << 16;
      mma_bf16(x, A, b0, b1);
    }
#pragma unroll
    for (int e = 0; e < 4; e++) sm.o[qr + l4 + (e >= 2 ? 8 : 0)][d0 + l2 + (e & 1)] = x[e];
  }
  cl.sync();
  // ---- the cluster's parts together
  const int share = (qn * D + CS - 1) / CS;
  for (int i = part * share + tid; i < min(qn * D, (part + 1) * share); i += NT) {
    const int qi = i / D, d = i % D;
    float top[CS], sum[CS], o[CS], m = -INFINITY, z = 0.f, y = 0.f;
#pragma unroll
    for (int s = 0; s < CS; s++) {
      const Sm *p = cl.map_shared_rank(&sm, s);
      top[s] = p->top[qi];
      sum[s] = p->sum[qi];
      o[s] = p->o[qi][d];
    }
#pragma unroll
    for (int s = 0; s < CS; s++) m = fmaxf(m, top[s]);
#pragma unroll
    for (int s = 0; s < CS; s++)
      if (top[s] > -INFINITY) {
        const float f = expf(top[s] - m);
        z += sum[s] * f;
        y += o[s] * f;
      }
    a.out[((long long)(q0 + qi / GQ) * HQ + h * GQ + qi % GQ) * D + d] = to_bf(z > 0.f ? y / z : 0.f);   // (0: a padding row)
  }
  cl.sync();
}

}  // namespace draftatt

using namespace draftatt;

extern "C" {

int draftatt_sizes(int which) {
  const int v[] = {(int)sizeof(Args), (int)sizeof(Sm), MAXN, (KM - 16) * CS};       // (the last: the most keys)
  return which >= 0 && which < 4 ? v[which] : -1;
}

int draftatt_launch(void *stream, const void *args) {
  const Args a = *(const Args *)args;
  if (a.R < 1 || a.n < 1 || a.n > MAXN || a.bs < 1 || a.window < 0 || a.window + a.n > (KM - 16) * CS) return 1;
  cudaError_t e = cudaFuncSetAttribute(k_att, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Sm));
  if (e != cudaSuccess) return (int)e;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS;
  at[0].val.clusterDim.y = at[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(a.R * HK * CS);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = sizeof(Sm);
  cfg.stream = (cudaStream_t)stream;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, k_att, a);
}

}  // extern "C"
