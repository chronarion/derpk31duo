// K31_DSA_CHAIN part W (docs/dsa-chain.md 10): the int8 GEMV at the start of a DSA layer, qkv_a's rows (with the index
// keys') and, by heads, g_proj's: K 7,168, calls of up to 8 rows.
//
//   y[t][n] = bf16( scale[n] * sum_k (q[n][k] - 128) x[t][k] )
//
// The weights are w8i.quantize's packed codes (SPW 4: per group of 64 output rows, K / 32 k-blocks of 2 KB, each four
// strips of 16 rows: 512 bytes, the mma.sync m16n8k16 fragments of dense_i8.cu). As i8rows.cu: block b owns NS strips
// over all of K, so nothing is summed across blocks; their weights stream through a ring of NB buffers of BK k-blocks in
// shared memory, a tensor copy per strip and buffer, and 8 warps go through the buffers at their own pace, KW k-blocks
// of each; a warp's columns of x go from the caller's rows through a corner of shared memory of its own, loaded RP
// buffers ahead. Two forms:
//   A   NS 1, a ring that holds all of its weights: the fewest rows per block, so the soonest done
//   G   NS 4 (or 3), a ring of 80 KB (72): fits on a processor beside blocks of k_dsa_query and k_dsa_index
#include <stdint.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <dlfcn.h>

#define DEV __device__ __forceinline__

namespace i8one {

constexpr int SPW = 4, NW = 8, NT = NW * 32, MAXT = 8;       // strips per group; warps, threads per block; rows of x
constexpr int FR = 128;                                      // a strip's accumulators per warp

struct Args {                                // k31_engine/i8one.py _Args has the same fields
  const float *scale;                        // [N]
  const uint16_t *x;                         // BF16 [T][ldx]
  uint16_t *y;                               // BF16 [T][ldy]
  int ldx, ldy, T, N, K;
  int trig;                                  // the next kernel may launch: 1 once this one's launch wait is over, 0 when
                                             // the sums are done
};

typedef uint32_t saddr_t;
DEV saddr_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV float bf(uint32_t b) { return __uint_as_float(b << 16); }
DEV uint16_t to_bf(float f) {
  __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *(uint16_t *)&h;
}
DEV uint32_t f16x2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t *>(&h);
}
DEV void mma_f16(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 codes -> (c0, c2) and (c1, c3) as f16 pairs, each + 1024 (i8rows.cu's: one instruction a pair); OFS = 1024 + 128 comes
// off the sums at the end
constexpr float OFS = 1152.f;
DEV void dec_i8(uint32_t w, uint32_t *a) {
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(a[0]) : "r"(w));
  a[1] = __byte_perm(w, 0x64646464u, 0x4341);
}
DEV void mbar_init(uint64_t *bar, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(n));
}
DEV void mbar_arrive(uint64_t *bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEV void mbar_expect(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint64_t *bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}\n" ::"r"(smem_u32(bar)), "r"(phase) : "memory");
}
DEV bool mbar_test(uint64_t *bar, uint32_t phase) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.b32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(phase) : "memory");
  return ok != 0;
}
DEV void tma2d(const CUtensorMap *tm, void *dst, uint32_t c0, uint32_t c1, uint64_t *bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
               "[%4];" ::"r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
DEV void ldm4(uint32_t addr, uint32_t *d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr) : "memory");
}
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// NS: strips per block; KW: k-blocks per warp and buffer; NB: buffers; RP: buffers that x is loaded ahead; LB: blocks that
// should fit on a processor by their registers
template <int NS, int KW, int NB, int RP>
struct Form {
  static constexpr int BK = NW * KW, BUF = NS * BK * 512, RING = NB * BUF, XS = NW * KW * 8 * 64, SMEM = RING + XS;
  static_assert(RING >= NW * NS * FR * 4, "the epilogue's sums overlay the ring");
};

template <int NS, int KW, int NB, int RP, int LB>
__global__ void __launch_bounds__(NT, LB) k_i8_one(const Args a, const __grid_constant__ CUtensorMap tm) {
  typedef Form<NS, KW, NB, RP> F;
  constexpr int BK = F::BK;
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ uint64_t full[NB], empty[NB];
  __shared__ volatile int s_go;                                     // the launch wait is over
  uint4 *ring = (uint4 *)sm;                                        // [NB][NS][BK][32]
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int T = a.T, kb_n = a.K / 32, R = kb_n / BK, sg0 = blockIdx.x * NS, ns = min(NS, a.N / 16 - sg0);
  auto issue = [&](int r) {                                         // round r's weights into buffer r % NB
    const int b = r % NB;
#pragma unroll
    for (int s = 0; s < NS; s++)
      if (s < ns)
        tma2d(&tm, ring + (b * NS + s) * BK * 32, (uint32_t)(((sg0 + s) % SPW) * 128),
              (uint32_t)(((sg0 + s) / SPW) * kb_n + r * BK), full + b);
    mbar_expect(full + b, (uint32_t)(ns * BK * 512));
  };
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NB; i++) {
      mbar_init(full + i, 1);
      mbar_init(empty + i, NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    s_go = 0;
    issue(0);
  }
  // the epilogue's scales: this thread's output rows are those of the accumulators el = tid, tid + NT .. (strip el / FR,
  // accumulator el % FR / 32, lane el % 32)
  constexpr int NC = (NS * FR + NT - 1) / NT;
  float sc[NC];
  auto row_of = [&](int el) { return (sg0 + el / FR) * 16 + (el & 31) / 4 + (el & 64 ? 8 : 0); };
#pragma unroll
  for (int i = 0; i < NC; i++) sc[i] = tid + i * NT < ns * FR ? a.scale[row_of(tid + i * NT)] : 0.f;
  __syncthreads();                                                  // (the barriers are initialized)
  int filled = 1;                                                   // thread 0: rounds under way
  if (wid == 0) {                                                   // (the ring a buffer at a time until x is there, so
    if (lane == 0)                                                  // that x does not queue behind other blocks' weights)
      while (!s_go)
        if (filled < min(NB, R) && mbar_test(full + filled - 1, 0u)) issue(filled++);
    __syncwarp();
  }
  pdl_wait();
  if (a.trig == 1) pdl_launch();
  if (wid == 1 && lane == 0) s_go = 1;
  // x: lane l loads the 8 columns 8 (l % 4) .. of row l / 4 of each of the warp's k-blocks; its operands of the MMAs are
  // that row's four pairs 4 e + l % 4 (of the k-block's 16), so the rows pass through shared memory as f16 pairs
  const int xn = lane >> 2, xq = lane & 3;
  const bool live = xn < T;
  const uint16_t *xp = a.x + (long long)(live ? xn : 0) * a.ldx + wid * KW * 32 + xq * 8;
  uint32_t *xs = (uint32_t *)(sm + F::RING) + (wid * KW * 8 + xn) * 16;
  const saddr_t xm = smem_u32(xs) + (saddr_t)((lane & 7) - xn) * 64 + (saddr_t)(lane >> 3) * 16;
  auto load_x = [&](int r, uint4 *v) {
#pragma unroll
    for (int j = 0; j < KW; j++)
      v[j] = live ? __ldcg((const uint4 *)(xp + (r * BK + j) * 32)) : make_uint4(0u, 0u, 0u, 0u);
  };
  uint4 xv[RP][KW];
#pragma unroll
  for (int q = 0; q < RP; q++) load_x(q, xv[q]);
  float c[NS][4], one[4] = {0.f, 0.f, 0.f, 0.f};                    // the sums; the sums of x
#pragma unroll
  for (int s = 0; s < NS; s++) c[s][0] = c[s][1] = c[s][2] = c[s][3] = 0.f;
  const uint32_t ones[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
  for (int r0 = 0; r0 < R; r0 += RP) {
#pragma unroll
    for (int q = 0; q < RP; q++) {
      const int r = r0 + q, b = r % NB;
      if (r < R) {
        uint32_t bb[KW * 4];
#pragma unroll
        for (int j = 0; j < KW; j++) {
          const uint32_t v4[4] = {xv[q][j].x, xv[q][j].y, xv[q][j].z, xv[q][j].w};
          uint32_t o[4];
#pragma unroll
          for (int e = 0; e < 4; e++) o[e] = f16x2(bf(v4[e] & 0xffffu), bf(v4[e] >> 16));
          *(uint4 *)&xs[j * 128 + xq * 4] = make_uint4(o[0], o[1], o[2], o[3]);
        }
        if (r + RP < R) load_x(r + RP, xv[q]);
        __syncwarp();
#pragma unroll
        for (int j = 0; j < KW; j++) ldm4(xm + j * 512, bb + j * 4);
        if (tid == 0)                                               // the buffers that all the warps have left are filled
          for (const int end = min(R, r + NB); filled < end; filled++) {                                        // again
            if (filled >= NB) mbar_wait(empty + filled % NB, (uint32_t)((filled / NB - 1) & 1));
            issue(filled);
          }
        mbar_wait(full + b, (uint32_t)((r / NB) & 1));
        const uint4 *buf = ring + b * NS * BK * 32 + lane;
        uint4 q4[KW][NS];
#pragma unroll
        for (int j = 0; j < KW; j++)
#pragma unroll
          for (int s = 0; s < NS; s++) q4[j][s] = buf[(s * BK + wid * KW + j) * 32];
#pragma unroll
        for (int j = 0; j < KW; j++)
#pragma unroll
          for (int t = 0; t < 2; t++)
#pragma unroll
            for (int s = 0; s < NS; s++) {
              uint32_t aa[4];
              dec_i8(t ? q4[j][s].z : q4[j][s].x, aa);
              dec_i8(t ? q4[j][s].w : q4[j][s].y, aa + 2);
              mma_f16(c[s], aa, bb[j * 4 + 2 * t], bb[j * 4 + 2 * t + 1]);
            }
#pragma unroll
        for (int t = 0; t < KW * 2; t++) mma_f16(one, ones, bb[2 * t], bb[2 * t + 1]);
        if (lane == 0) mbar_arrive(empty + b);                      // (this warp has left the buffer)
      }
    }
  }
#pragma unroll
  for (int s = 0; s < NS; s++)
#pragma unroll
    for (int e = 0; e < 4; e++) c[s][e] = fmaf(-OFS, one[e], c[s][e]);
  if (a.trig == 0) pdl_launch();
  __syncthreads();                                                  // the ring is dead: the warps' sums overlay it
  float *red = (float *)ring;                                       // [NW][NS][FR]
#pragma unroll
  for (int s = 0; s < NS; s++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[(wid * NS + s) * FR + e * 32 + lane] = c[s][e];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NC; i++) {
    const int el = tid + i * NT, m = (lane & 3) * 2 + (el >> 5 & 1);
    if (el < ns * FR && m < T) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW; w++) v += red[w * NS * FR + el];
      a.y[(long long)m * a.ldy + row_of(el)] = to_bf(v * sc[i]);
    }
  }
}

}  // namespace i8one

using namespace i8one;

extern "C" {

int i8one_args_size(void) { return (int)sizeof(Args); }

// the forms: 0 A (1 strip a block, 144 blocks for qkv_a's 2,304 rows), 1 G of 4 strips (96 blocks for half of g_proj), 2 G
// of 3 strips (128), 3 A with a ring of 64 KB
#define I8ONE_FORMS(f, X) \
  switch (f) {            \
    case 0: X(1, 4, 7, 2, 1) break; \
    case 1: X(4, 1, 5, 4, 3) break; \
    case 2: X(3, 1, 6, 4, 3) break; \
    case 3: X(1, 2, 8, 2, 2) break; \
    default: break;       \
  }

int i8one_bk(int form) {                     // the k-blocks of a tensor copy
#define X(NS, KW, NB, RP, LB) return Form<NS, KW, NB, RP>::BK;
  I8ONE_FORMS(form, X)
#undef X
  return 0;
}

// the weights' tensor map (128 bytes into `tm`): packed codes [N / 64][K / 32][4 strips][512 B] as a 2-D tensor of FP32
// rows of 512 elements, boxes of one strip by bk k-blocks (i8rows.cu's); on the calling thread's CUDA context
int i8one_map(void *tm, const void *w, int N, int K, int bk) {
  typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                            const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static const enc_t enc = [] {
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return h ? (enc_t)dlsym(h, "cuTensorMapEncodeTiled") : (enc_t) nullptr;
  }();
  if (!enc) return -1;
  const cuuint64_t dims[2] = {512, (cuuint64_t)(N / (16 * SPW)) * (cuuint64_t)(K / 32)}, strides[1] = {2048};
  const cuuint32_t box[2] = {128, (cuuint32_t)bk}, one[2] = {1, 1};
  alignas(64) CUtensorMap t;
  const CUresult e = enc(&t, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<void *>(w), dims, strides, box, one,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (e != CUDA_SUCCESS) return (int)e;
  *(CUtensorMap *)tm = t;
  return 0;
}

// K31_CARVEOUT: the share (%) of an SM's 256 KB asked for as shared memory
int i8one_carveout(int pct) {
  int rc = 0;
  for (int f = 0; f < 4; f++) {
#define X(NS, KW, NB, RP, LB) { \
      const int e = (int)cudaFuncSetAttribute(k_i8_one<NS, KW, NB, RP, LB>, cudaFuncAttributePreferredSharedMemoryCarveout, pct); \
      if (rc == 0) rc = e; }
    I8ONE_FORMS(f, X)
#undef X
  }
  return rc;
}

int i8one_launch(void *stream, const void *args, const void *tm, int form, int pdl) {
  const Args *a = (const Args *)args;
  if (a->T < 1 || a->T > MAXT || a->N % (16 * SPW) || a->K % 32) return 1;                  // cudaErrorInvalidValue
  alignas(64) CUtensorMap t = *(const CUtensorMap *)tm;
  auto go = [&](auto kernel, int ns, int bk, int smem) {
    if ((a->K / 32) % bk) return 1;
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = dim3((a->N / 16 + ns - 1) / ns);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = (cudaStream_t)stream;
    cfg.attrs = at;
    cfg.numAttrs = pdl ? 1 : 0;
    return (int)cudaLaunchKernelEx(&cfg, kernel, *a, t);
  };
#define X(NS, KW, NB, RP, LB) return go(k_i8_one<NS, KW, NB, RP, LB>, NS, Form<NS, KW, NB, RP>::BK, Form<NS, KW, NB, RP>::SMEM);
  I8ONE_FORMS(form, X)
#undef X
  return 1;
}

}  // extern "C"
