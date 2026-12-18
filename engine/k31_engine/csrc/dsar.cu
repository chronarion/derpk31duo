// K31_DSA_CHAIN part R (docs/dsa-chain.md): the end of a DSA layer's decode attention in one kernel.
//
// FlashInfer's sparse attention cuts a token's 2,048 keys into up to 8 splits, one block each, which leave their partial
// outputs and softmax sums in its workspace; a second kernel adds the splits up, and a third multiplies by W_UV and the
// gate. Here:
//   dsar_node       finds the attention kernel's launch in a captured graph of FlashInfer's call (its first node)
//   dsar_attention  launches that kernel alone, with the same parameters
//   k_dsa_value     the splits' sum, W_UV and the gate. A cluster of NB blocks (4, or 1) per head and 8 tokens: block b
//                   sums 512 / NB of the 512 latent columns and multiplies them by W_UV's share; the cluster adds its
//                   products, 128 / NB outputs a block. The sums run in a fixed order, so both stations compute the same
//                   bits (the two forms' orders differ).
#include <dlfcn.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define DEV __device__ __forceinline__

namespace dsar {

constexpr int NR = 8, NS = 8;                  // token rows of a block; splits

DEV uint32_t smem(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV float bf(uint32_t b) { return __uint_as_float(b << 16); }
DEV uint16_t to_bf(float f) {
  __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *(uint16_t *)&h;
}
DEV uint32_t f16x2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t *>(&h);
}
DEV void mma_bf16(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void ldm4(uint32_t addr, uint32_t *d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr) : "memory");
}
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV uint32_t peer(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEV float2 peer_f32x2(uint32_t addr) {
  float2 r;
  asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "r"(addr) : "memory");
  return r;
}
constexpr int SPINS = 1 << 20;                 // a wait gives up rather than hang the GPU (a try itself sleeps)
DEV void mbar_wait(uint32_t b) {
  uint32_t ok = 0;
  for (int i = 0; i < SPINS && !ok; i++)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; "
                 "selp.b32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
}

struct ValArgs {                               // k31_engine/dsar.py _Val has the same fields
  const uint16_t *po;                          // the splits' outputs, BF16 [row][head / 64][split][head % 64][512]
  const float2 *ps;                            // their largest score and their softmax sum [row][head / 64][split][head % 64]
  const int *valid;                            // [row] its keys
  const uint16_t *uv;                          // W_UV, BF16 [head: uv_head apart][output: uv_v apart][512]
  const uint16_t *g;                           // the gate's logits, BF16 [T][nh * 128]
  uint16_t *out;                               // BF16 [T][nh * 128]
  // by heads (K31_DSA_CHAIN_HEADS): `out` is a send slot of the lockstep's exchange, 8 heads a message, as kdacore.cu's
  // rows: group g's T rows of 1,024 values start g * out_g values on (out_g 0: plain rows of all the heads), and the last
  // of its blocks to finish writes the trailer {0, 0, the plan word, seq = tag + 256 * *seq_ctr} behind them (`payload`
  // bytes) and rings the group's doorbell (kdacore.cu's ring_bell). bell null: no message
  uint8_t *bell;                               // group 0's ring-mode channel's doorbell (duolink.h duo_bell, then its
                                               // descriptors); the next group's is bell_stride bytes on
  unsigned long long *ringst;                  // device, per group: its rings so far, the proxy's ack as last read
  const unsigned long long *plan, *seq_ctr;
  unsigned *cnt;                               // device, per group: blocks done (0 between calls)
  unsigned *status;                            // the lockstep's status words
  unsigned long long *rstamp;                  // diagnostics: the ring's time (ns) on forwards with (*seq_ctr &
  unsigned long long dst_base, timeout_ns;     // stamp_mask) == 0, or null. The slot's offset in the peer's region; how
  long long uv_head, uv_v;                     // long a ring waits for the proxy
  unsigned src_off, ring_k, tag, payload, stamp_mask, bell_stride;
  int out_g, f16;                              // f16: the values are stored as F16 (what o_proj multiplies)
  int T, splits;
  int h0, nh;                                  // the layer's heads h0 .. h0 + nh - 1 (the query's heads 0 .. nh - 1)
  int tiles;                                   // FlashInfer's head tiles of 64
  float scale;                                 // the softmax's scale x log2 e
  int form;                                    // 0: 4 blocks per head; 1: one
  int trig;                                    // the next kernel may launch when this one's blocks start (0: as they end)
};

template <int NB>
struct Sv {
  __align__(16) uint16_t w[128][512 / NB + 8]; // W_UV [output][this block's latent columns]
  __align__(16) uint16_t l[NR][512 / NB + 8];  // the latent, this block's columns (rows T .. 7 zero)
  __align__(16) float part[NR][128];           // this block's share of the product [row][output]
  __align__(8) uint64_t bar;
};

DEV unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEV unsigned long long ld_sys(const void *p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_sys(void *p, unsigned long long v) {
  asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
// Word mode's ring (duolink.h: bit 31 of ring_k = DUO_RING_WORD, bit 30 = DUO_RING_ASYNC; duok.cu ring_word): one
// 64-bit store rings, {ring number mod 256, bytes / 16, the message's offset in both regions}. Before it the message is
// released at device scope (the NIC reads it through the GPU's bus interface, not from the host), or the word itself
// is an asynchronous release store at system scope.
DEV void ring_word(void *slot, unsigned long long r, unsigned long long len, unsigned long long off, bool as) {
  const unsigned long long w = ((r & 0xffull) << 56) | (((len >> 4) & 0xffffffull) << 32) | (off & 0xffffffffull);
  if (as) {
    asm volatile("st.async.release.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(w) : "memory");
  } else {
    asm volatile("fence.release.gpu;" ::: "memory");
    st_sys(slot, w);
  }
}
// the end of group g's message (its last block's thread 0, every row stored): kdacore.cu's ring_bell (what it reads is
// loaded when the block starts: plan, step, the rings so far and the proxy's ack as last read)
DEV void ring_bell(const ValArgs &a, int g, unsigned long long plan, unsigned long long step, unsigned long long prev,
                   unsigned long long acked) {
  const unsigned goff = (unsigned)g * (unsigned)a.out_g * 2u;
  uint8_t *tr = (uint8_t *)a.out + goff + a.payload, *bell = a.bell + (unsigned)g * a.bell_stride;
  st_sys(tr, 0ull);
  st_sys(tr + 8, 0ull);
  st_sys(tr + 16, plan);
  st_sys(tr + 24, (unsigned long long)a.tag + step * 256ull);
  const unsigned long long k = a.ring_k & 0xffffu;   // (bits 31, 30: word mode)
  if (prev + 1 - acked > k) {                  // descriptor prev % ring_k may be unread: the proxy's ack (one host read
    unsigned long long ack = ld_sys(bell + 24);                          // per ring_k rings while it keeps up)
    if (prev + 1 - ack > k) {
      atomicAdd(a.status + 4, 1u);             // [4] rings that waited for the proxy
      const unsigned long long t0 = gtime();
      while (prev + 1 - ack > k) {
        if (gtime() - t0 > a.timeout_ns) {
          atomicAdd(a.status + 3, 1u);         // [3] ... and gave up (that ring overwrites)
          break;
        }
        ack = ld_sys(bell + 24);
      }
    }
    a.ringst[2 * g + 1] = ack;
  }
  uint8_t *dd = bell + 64 + (size_t)(prev % k) * 16;
  if (a.ring_k & 0x80000000u) {                // word mode: one store rings (a.dst_base = a.src_off)
    ring_word(dd, prev + 1, a.payload + 32u, a.src_off + goff, (a.ring_k & 0x40000000u) != 0u);
  } else {
    st_sys(dd, (unsigned long long)(a.payload + 32u) | ((unsigned long long)(a.src_off + goff) << 32));
    st_sys(dd + 8, a.dst_base + goff);
    __threadfence_system();                    // the message and the descriptor before the ring
    st_sys(bell, prev + 1);
  }
  a.ringst[2 * g] = prev + 1;
  if (a.rstamp != nullptr && (step & a.stamp_mask) == 0ull) *a.rstamp = gtime();
}

// NB blocks per head and 8 tokens, of NW warps: 4 blocks of 4 (192 for a station's heads), or 1 of 8 (48, so that most
// processors are free for o_proj's blocks, which prefetch their weights there)
template <int NB, int NW>
__global__ void __launch_bounds__(NW * 32, NB) k_dsa_value(const ValArgs a) {
  constexpr int NT = NW * 32, KC = 512 / NB;                // threads; a block's latent columns
  constexpr int PC = NR * KC / 8 / NT;                      // a thread's pieces of 8 columns of a row
  constexpr int OW = 128 / NW, OS = 128 / NB / NW;          // a warp's outputs of the product; those it stores
  static_assert(PC >= 1 && OW % 8 == 0 && OS % 8 == 0, "a thread's share");
  extern __shared__ __align__(128) uint8_t sm_[];
  Sv<NB> &sm = *reinterpret_cast<Sv<NB> *>(sm_);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int b = blockIdx.x, head = blockIdx.z, t0 = blockIdx.y * NR, nt = min(NR, a.T - t0), grp = head >> 3;
  const uint32_t bar = smem(&sm.bar);
  if (a.trig) pdl_launch();
  unsigned long long m_plan = 0, m_step = 0, m_prev = 0, m_ack = 0;      // (by heads: thread 0 may send the message)
  if (a.bell != nullptr && tid == 0) {
    m_plan = *(const volatile unsigned long long *)a.plan;
    m_step = *(const volatile unsigned long long *)a.seq_ctr;
    m_prev = *(const volatile unsigned long long *)(a.ringst + 2 * grp);
    m_ack = *(const volatile unsigned long long *)(a.ringst + 2 * grp + 1);
  }
  // ------------------------------------------------------------------------------- before the wait: W_UV's share
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("{ .reg .b64 s; mbarrier.arrive.expect_tx.shared::cta.b64 s, [%0], %1; }" ::"r"(bar), "r"(128 * KC * 2)
                 : "memory");
  }
  for (int i = tid; i < NR * (KC + 8) / 8; i += NT) ((uint4 *)sm.l)[i] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();
  if (tid < 128)
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(smem(sm.w[tid])), "l"(a.uv + (a.h0 + head) * a.uv_head + tid * a.uv_v + b * KC), "r"(KC * 2), "r"(bar) : "memory");
  pdl_wait();
  // ------------------------------------------------- the splits' sum: a thread 8 columns of one row, every split
  // the outputs this thread stores: row gr, columns col + 8 u and the next
  const int gr = t0 + (lane >> 2), col = (128 / NB) * b + OS * wid + 2 * (lane & 3);
  uint32_t gw[OS / 8];
#pragma unroll
  for (int u = 0; u < OS / 8; u++)
    gw[u] = gr < a.T ? *(const uint32_t *)(a.g + (long long)gr * (a.nh * 128) + head * 128 + col + 8 * u) : 0u;
#pragma unroll
  for (int pc = 0; pc < PC; pc++) {
    const int at8 = tid + pc * NT, r = at8 / (KC / 8), k = at8 % (KC / 8), row = t0 + (r < nt ? r : 0);
    const long long base = ((long long)row * a.tiles + (head >> 6)) * a.splits;
    uint4 v[NS];
    float2 s[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) {
      const long long at = (base + (i < a.splits ? i : 0)) * 64 + (head & 63);
      s[i] = a.ps[at];
      v[i] = ((const uint4 *)(a.po + at * 512 + b * KC))[k];
    }
    const int keys = a.valid[row], ns = min((keys + 127) / 128, a.splits);
    float mx = -FLT_MAX, sum = 0.f, w[NS], o[8];
#pragma unroll
    for (int i = 0; i < NS; i++)
      if (i < ns) mx = fmaxf(mx, s[i].x);
#pragma unroll
    for (int i = 0; i < NS; i++) {
      w[i] = exp2f(a.scale * (s[i].x - mx));
      if (i < ns) sum = fmaf(s[i].y, w[i], sum);
    }
    const float f = ns > 0 ? 448.f / sum : 0.f;                                  // (the sums count in 1 / 448)
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = 0.f;
#pragma unroll
    for (int i = 0; i < NS; i++)
      if (i < ns) {
        const uint32_t x[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
        for (int e = 0; e < 8; e++) o[e] = fmaf(bf(x[e >> 1] >> (16 * (e & 1)) & 0xFFFFu), w[i], o[e]);
      }
    uint32_t q[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int e = 0; e < 8; e++) q[e >> 1] |= (uint32_t)to_bf(o[e] * f) << (16 * (e & 1));
    if (r < nt) *(uint4 *)&sm.l[r][8 * k] = make_uint4(q[0], q[1], q[2], q[3]);
  }
  mbar_wait(bar);
  __syncthreads();
  // ----------------------------------------------------------- the product: warp w the outputs OW w .. OW w + OW - 1
  {
    float c[OW / 8][4];
#pragma unroll
    for (int n = 0; n < OW / 8; n++) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
#pragma unroll
    for (int k = 0; k < KC / 32; k++) {
      uint32_t la[4];
      ldm4(smem(&sm.l[lane & 7][32 * k + 8 * (lane >> 3)]), la);
#pragma unroll
      for (int n = 0; n < OW / 8; n++) {
        uint32_t w[4];
        ldm4(smem(&sm.w[OW * wid + 8 * n + (lane & 7)][32 * k + 8 * (lane >> 3)]), w);
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const uint32_t x[4] = {la[2 * h], 0u, la[2 * h + 1], 0u};
          mma_bf16(c[n], x, w[2 * h], w[2 * h + 1]);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < OW / 8; n++)
      *(float2 *)&sm.part[lane >> 2][OW * wid + 8 * n + 2 * (lane & 3)] = make_float2(c[n][0], c[n][1]);
  }
  __syncthreads();
  if (NB > 1) {
    cluster_arrive();
    cluster_wait();
  }
  // ------------------------------------------------------------------- the cluster's sum, the gate: 128 / NB outputs
#pragma unroll
  for (int u = 0; u < OS / 8; u++) {
    const uint32_t at = smem(&sm.part[lane >> 2][col + 8 * u]);
    float2 y = make_float2(0.f, 0.f);
#pragma unroll
    for (int p = 0; p < NB; p++) {
      const float2 z = NB > 1 ? peer_f32x2(peer(at, p)) : *(const float2 *)&sm.part[lane >> 2][col + 8 * u];
      y.x += z.x;
      y.y += z.y;
    }
    if (gr < a.T) {
      const float g0 = 1.f / (1.f + expf(-bf(gw[u] & 0xFFFFu))), g1 = 1.f / (1.f + expf(-bf(gw[u] >> 16)));
      const uint32_t q = (uint32_t)to_bf(bf(to_bf(y.x)) * g0) | (uint32_t)to_bf(bf(to_bf(y.y)) * g1) << 16;
      const uint32_t o = a.f16 ? f16x2(bf(q & 0xFFFFu), bf(q >> 16)) : q;
      if (a.out_g) *(uint32_t *)(a.out + grp * a.out_g + gr * 1024 + (head & 7) * 128 + col + 8 * u) = o;
      else *(uint32_t *)(a.out + (long long)gr * (a.nh * 128) + head * 128 + col + 8 * u) = o;
    }
  }
  if (!a.trig) pdl_launch();                   // (earlier, o_proj's blocks would settle unevenly around 192 of these)
  __syncthreads();                             // (every thread's values before the count)
  if (a.bell != nullptr && tid == 0) {         // by heads: the last block of a group to finish sends its rows
    __threadfence();
    if (atomicAdd(a.cnt + grp, 1u) == 8u * gridDim.x * gridDim.y - 1u) {
      a.cnt[grp] = 0u;
      __threadfence();
      ring_bell(a, grp, m_plan, m_step, m_prev, m_ack);
    }
  }
  if (NB > 1) {
    cluster_arrive();                          // no block ends while another reads its shared memory
    cluster_wait();
  }
}

// ------------------------------------------------------------------------------------------ FlashInfer's attention
template <typename F>
F sym(const char *name) {
  static void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  return lib ? (F)dlsym(lib, name) : (F) nullptr;
}

}  // namespace dsar

using namespace dsar;

extern "C" {

int dsar_val_size(void) { return (int)sizeof(ValArgs); }

// graph: a captured CUDA graph of one FlashInfer call: the attention (a root, with shared memory), then its reduction.
// Returns a handle for dsar_attention (it uses the graph's copy of the parameters: the graph must stay alive), or null.
// info: [0] the error or 0, [1] partial outputs, [2] partial sums, [3] the key counts, [4] a device pointer to the
// softmax's scale x log2 e or 0, [5] tokens, [6] splits, [7] query heads, [8 .. 10] the grid, [11] shared bytes, [12] nodes
void *dsar_node(void *graph, long long *info) {
  auto nodes = sym<CUresult (*)(CUgraph, CUgraphNode *, size_t *)>("cuGraphGetNodes");
  auto type = sym<CUresult (*)(CUgraphNode, CUgraphNodeType *)>("cuGraphNodeGetType");
  auto params = sym<CUresult (*)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS *)>("cuGraphKernelNodeGetParams_v2");
  for (int i = 0; i < 13; i++) info[i] = 0;
  info[0] = -1;
  if (!nodes || !type || !params) return nullptr;
  CUgraphNode v[16];
  size_t n = 16;
  CUresult e = nodes((CUgraph)graph, v, &n);
  if (e != CUDA_SUCCESS) { info[0] = e; return nullptr; }
  info[12] = (long long)n;
  auto *got = (CUDA_KERNEL_NODE_PARAMS *)calloc(1, sizeof(CUDA_KERNEL_NODE_PARAMS));
  int found = 0, others = 0;
  for (size_t i = 0; i < n; i++) {
    CUgraphNodeType t;
    if (type(v[i], &t) != CUDA_SUCCESS || t != CU_GRAPH_NODE_TYPE_KERNEL) continue;
    CUDA_KERNEL_NODE_PARAMS p = {};
    if ((e = params(v[i], &p)) != CUDA_SUCCESS) { info[0] = e; return nullptr; }
    if (p.sharedMemBytes > 100000) { *got = p; found++; } else others++;
  }
  if (found != 1 || others != 1 || !got->kernelParams) { info[0] = -2 - 10 * found - others; return nullptr; }
  const char *k = (const char *)got->kernelParams[0];                // FlashInfer's KernelParams (trtllm/fmha/kernelParams.h)
  info[1] = *(const long long *)(k + 1024);
  info[2] = *(const long long *)(k + 1032);
  info[3] = *(const long long *)(k + 1096);
  info[4] = *(const long long *)(k + 1072);
  info[5] = *(const int *)(k + 1152);
  info[6] = *(const int *)(k + 1200);
  info[7] = *(const int *)(k + 1212);
  info[8] = got->gridDimX;
  info[9] = got->gridDimY;
  info[10] = got->gridDimZ;
  info[11] = got->sharedMemBytes;
  info[0] = 0;
  return got;
}

int dsar_attention(void *stream, void *node) {
  auto run = sym<CUresult (*)(const CUlaunchConfig *, CUfunction, void **, void **)>("cuLaunchKernelEx");
  const auto *p = (const CUDA_KERNEL_NODE_PARAMS *)node;
  if (!run || !p) return -1;
  CUlaunchAttribute at[1] = {};
  at[0].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
  at[0].value.programmaticStreamSerializationAllowed = 1;
  CUlaunchConfig c = {};
  c.gridDimX = p->gridDimX;
  c.gridDimY = p->gridDimY;
  c.gridDimZ = p->gridDimZ;
  c.blockDimX = p->blockDimX;
  c.blockDimY = p->blockDimY;
  c.blockDimZ = p->blockDimZ;
  c.sharedMemBytes = p->sharedMemBytes;
  c.hStream = (CUstream)stream;
  c.attrs = at;
  c.numAttrs = 1;
  return (int)run(&c, p->func ? p->func : (CUfunction)p->kern, p->kernelParams, nullptr);
}

int dsar_carveout(int pct) {
  const cudaError_t e = cudaFuncSetAttribute(k_dsa_value<4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  return e != cudaSuccess ? (int)e : (int)cudaFuncSetAttribute(k_dsa_value<1, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
}

int dsar_value(void *stream, const void *args, int pdl) {
  const ValArgs *a = (const ValArgs *)args;
  if (a->T < 1 || a->splits < 1 || a->splits > NS || a->h0 < 0 || a->nh < 1 || a->h0 + a->nh > 96 ||
      a->tiles != (a->nh + 63) / 64 || (a->bell && (a->nh % 8 || a->out_g < a->T * 1024)))
    return 1;                                                                              // cudaErrorInvalidValue
  auto go = [&](auto kernel, int nb, int nt, int bytes) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return (int)e;
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = nb;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = dim3(nb, (a->T + NR - 1) / NR, a->nh);
    cfg.blockDim = dim3(nt);
    cfg.dynamicSmemBytes = (size_t)bytes;
    cfg.stream = (cudaStream_t)stream;
    cfg.attrs = at;
    cfg.numAttrs = pdl ? 2 : 1;
    return (int)cudaLaunchKernelEx(&cfg, kernel, *a);
  };
  return a->form ? go(k_dsa_value<1, 8>, 1, 256, (int)sizeof(Sv<1>)) : go(k_dsa_value<4, 4>, 4, 128, (int)sizeof(Sv<4>));
}

}  // extern "C"
