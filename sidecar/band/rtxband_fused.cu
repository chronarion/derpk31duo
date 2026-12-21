// RTX band of derpk31pro: the engine's GB300 side fused into two kernels per MoE call (k31_engine/band.py, K31_BAND_FUSED):
//
//   band_qsend        the call's work list from the router's picks (distinct non-resident band experts by largest
//                     weight, ties by lower id, at most 16; each row's weight for them), the MXFP8 rows of the call's
//                     latent input (DeepGEMM's rule: smallest power-of-two scale with amax / scale <= 448, round to
//                     nearest even, saturating) written straight into the request slot in the band's byte order, then
//                     the tag (release). Replaces band.plan + band.quant + band_send.
//   band_finish_bf16  the bounded wait of band_finish, then the result rows added into the routed latent sum
//                     out [T][3584] bfloat16 in place (float32 add, one rounding). Replaces the memset, band_finish
//                     and the float32 -> bfloat16 add.
//
// Same state block (bandgb::GbState) and mailbox protocol as rtxband_gb300.cu; the two can be mixed call by call.
// K31_BAND_PRIOR (B1, band_prior.cuh): with prior_on, a call past its cap keeps the experts with the largest
// weight x the row's prior chance of being accepted (plan / hint kernel and send alike); prior_on = 0 is today's plan.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -shared -Xcompiler -fPIC -o librtxband_fused.so
//        rtxband_fused.cu
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>

#include "band_gb300.cuh"
#include "band_prior.cuh"
#include "band_wplan.cuh"

namespace {
using namespace bandgb;

constexpr int THREADS = 512, NE = 16, MT = 8, NPMAX = MT * 16, CALL_INTS = 8 + NE + NE * MT;

// Programmatic dependent launch: launched with programmatic stream serialization (rtxband_fused_pdl), a kernel may
// start while the previous one in the stream ends; it waits for that kernel's writes before reading anything and lets
// the next kernel launch at once. Both instructions are no-ops without the launch attribute.
__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Test-only builds (-DK31_QSEND_STAMPS, tests/test_qsend.py): the GB300's timer at the steps of each send variant,
// into a ring of QS_RING sends per variant (rtxband_fused_stamps). Points: 0 start, 1 plan done, 2 rows quantized
// (variants 1 / 2: in shared memory), 3 rows' stores issued, 4 stores visible (fences done), 5 tag published. Without
// the macro the stamps compile to nothing.
#ifdef K31_QSEND_STAMPS
constexpr int QS_RING = 256, QS_PTS = 8;
__device__ unsigned long long g_qs_stamps[3][QS_RING][QS_PTS];
__device__ unsigned int g_qs_next[3];
#define QS_DECL __shared__ unsigned long long* qs_row;
#define QS_BEGIN(v)                                                                           \
  do {                                                                                        \
    if (threadIdx.x == 0) {                                                                   \
      qs_row = g_qs_stamps[v][atomicAdd(&g_qs_next[v], 1u) % QS_RING];                        \
      for (int qs_i = 1; qs_i < QS_PTS; qs_i++) qs_row[qs_i] = 0;                             \
      qs_row[0] = globaltimer();                                                              \
    }                                                                                         \
  } while (0)
#define QS_AT(i) do { if (threadIdx.x == 0) qs_row[i] = globaltimer(); } while (0)
#define QS_SYNC_AT(i) do { __syncthreads(); QS_AT(i); } while (0)
#else
#define QS_DECL
#define QS_BEGIN(v) do {} while (0)
#define QS_AT(i) do {} while (0)
#define QS_SYNC_AT(i) do {} while (0)
#endif

struct FusedArgs {
  uint8_t* seg;
  GbState* st;
  const int* ids;                      // [T][16] int32 (the router's picks)
  const float* w;                      // [T][16] float32 (their weights)
  const int* row_map;                  // [896]: resident row or -1
  const int* band_map;                 // [896]: band store slot or -1
  const __nv_bfloat16* x;              // [T][3584] the call's latent input rows
  __nv_bfloat16* out;                  // [T][3584] the routed latent sum (finish adds here)
  int* stats;                          // [3]: picks served, past a call's 16 experts, all picks (or null)
  int T, layer, flags, sf_min;
  float alpha, beta;
  unsigned long long timeout_ns;
  int* served;                         // [T][16] or null: 1 where the call's send serves the pick (v3, the cut-mean's
                                       // test: band picks past the cap get the mean instead of nothing)
  const float* msum;                   // [T][3584] float32 or null (v4): the cut picks' mean sum, added with the rows
  float* rstd;                         // [T] or null (v4): rsqrt(mean(out^2) + eps) of the finished BF16 rows, for the
  float eps;                           //   routed up-projection's RMSNorm (w8a16 NORM 2: no statistic prologue)
  float prior[MT];                     // B1: row t's prior chance of being accepted (used when prior_on != 0)
  int prior_on;                        //   0: the cap keeps the largest weights (today's plan)
};

// B1: the kept set by weight x the row's prior, then today's work-list order among the kept experts, written into p_s
// (past the cap: NPMAX). Called by every thread of the CTA after p_s and n_first are final (it has its own barriers);
// the code after it reads p_s exactly as without a prior.
__device__ __forceinline__ void prior_places(const FusedArgs& a, int NP, const int* e_s, const int* b_s,
                                             const float* w_s, const int* f_s, const float* sc_s, int* p_s) {
  __shared__ float k_s[NPMAX], pr_s[MT];
  __shared__ int kp_s[NPMAX];
  const int tid = threadIdx.x;
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < MT; r++) pr_s[r] = a.prior[r];    // constant offsets into the argument block
  }
  __syncthreads();
  if (tid < NPMAX) k_s[tid] = bandprior::key(tid, NP, e_s, b_s, w_s, pr_s);
  __syncthreads();
  if (tid < NPMAX) kp_s[tid] = bandprior::kept(tid, NP, e_s, b_s, f_s, k_s, ne);
  __syncthreads();
  if (tid < NPMAX && b_s[tid] >= 0) p_s[tid] = bandprior::place(tid, NP, e_s, f_s, kp_s, sc_s, NPMAX);
  __syncthreads();
}

// The plan / hint kernel (K31_BAND_HINT): the send's planning half, launched right after top-k on the
// band's stream, writes the served flags and stats and publishes the call's band slots as a hint, so the RTX pulls
// those records into its L2 while the latent down-projection still runs; band_qsend then recomputes the same plan
// (same inputs) with served = stats = null and sends the rows.
__global__ void __launch_bounds__(THREADS) band_plan_hint(const FusedArgs a) {
  pdl_enter();
  __shared__ int e_s[NPMAX], b_s[NPMAX], f_s[NPMAX], p_s[NPMAX];
  __shared__ float w_s[NPMAX], sc_s[NPMAX];
  __shared__ int n_first;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  if (tid < NPMAX) {
    int e = -1, b = -1;
    float w = 0.f;
    if (tid < NP) {
      e = a.ids[tid];
      w = a.w[tid];
      if (e >= 0 && e < 896 && a.row_map[e] < 0) b = a.band_map[e];
    }
    e_s[tid] = e; w_s[tid] = w; b_s[tid] = b >= 0 ? b : -1;
  }
  __syncthreads();
  if (tid < NPMAX) {                   // first occurrence of the expert in the call, the expert's largest weight
    int first = 0;
    float sc = -INFINITY;
    if (b_s[tid] >= 0) {
      first = 1;
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (b_s[j] >= 0 && e_s[j] == e) {
          if (j < tid) first = 0;
          sc = fmaxf(sc, w_s[j]);
        }
    }
    f_s[tid] = first; sc_s[tid] = sc;
  }
  __syncthreads();
  if (tid < NPMAX) {                   // place among the distinct experts: by largest weight, ties by lower id
    int pos = -1;
    if (b_s[tid] >= 0) {
      pos = 0;
      const float sc = sc_s[tid];
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (f_s[j] && (sc_s[j] > sc || (sc_s[j] == sc && e_s[j] < e))) pos++;
    }
    p_s[tid] = pos;
  }
  if (tid == 0) {
    int n = 0;
    for (int j = 0; j < NP; j++) n += f_s[j];
    n_first = n;
  }
  __syncthreads();
  if (a.prior_on) prior_places(a, NP, e_s, b_s, w_s, f_s, sc_s, p_s);    // B1 (a uniform branch: a kernel argument)
  // a runtime cap on the call's experts (K31_BAND_MAXE: flags bits 16-23, 0 = the full NE): the RTX's time per call
  // grows with its experts; picks past the cap count as past-16 (cut), as past NE always did
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  const int n_exp = min(n_first, ne);
  if (a.served != nullptr && tid < NP) a.served[tid] = (b_s[tid] >= 0 && p_s[tid] < ne) ? 1 : 0;
  if (tid == 0 && a.stats != nullptr) {
    int served = 0, past = 0, all = 0;
    for (int j = 0; j < NP; j++) {
      all += e_s[j] >= 0;
      if (b_s[j] >= 0) { if (p_s[j] < ne) served++; else past++; }
    }
    atomicAdd(a.stats + 0, served); atomicAdd(a.stats + 1, past); atomicAdd(a.stats + 2, all);
  }
  __shared__ int hint_s[1 + NE];
  if (tid < 1 + NE) hint_s[tid] = 0;
  __syncthreads();
  if (tid < NP && b_s[tid] >= 0 && p_s[tid] < n_exp && f_s[tid]) hint_s[1 + p_s[tid]] = b_s[tid];
  if (tid == 0) hint_s[0] = n_exp;
  __syncthreads();
  if (n_exp > 0) bandgb::hint_body(a.seg, a.st, hint_s);   // uniform branch: n_exp is the same in every thread
}

// K31_BAND_QSEND (1.5, A1): VAR 0 is band_qsend as it was (each 32-input block's eight 4-byte words and its code byte
// stored straight into the request slot in host memory: ~5,000 stores for 5 rows, each its own C2C write); VAR 1 and
// 2 quantize the rows into shared memory first (the same bytes in the same layout) and then write them out in large
// pieces: VAR 1 with 16-byte stores by every thread (~1,200 for 5 rows), VAR 2 with one bulk copy per row
// (cp.async.bulk from shared memory, one thread). The plan, the call header, the fences and the tag are the same.
__device__ __forceinline__ void bulk_store_row(void* gdst, const void* ssrc, uint32_t bytes) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ssrc));
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
               :: "l"(__cvta_generic_to_global(gdst)), "r"(s), "r"(bytes) : "memory");
}

template <int VAR>
__device__ __forceinline__ void band_qsend_t(const FusedArgs& a) {
  pdl_enter();
  QS_DECL
  QS_BEGIN(VAR);
  __shared__ __align__(128) uint8_t rows_s[VAR == 0 ? 16 : MT * ROW_IN];   // VAR 1 / 2: the rows, as in the slot
  __shared__ int e_s[NPMAX], b_s[NPMAX], f_s[NPMAX], p_s[NPMAX];
  __shared__ float w_s[NPMAX], sc_s[NPMAX];
  __shared__ __align__(16) int call_s[CALL_INTS];
  __shared__ int n_first;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  if (tid < NPMAX) {
    int e = -1, b = -1;
    float w = 0.f;
    if (tid < NP) {
      e = a.ids[tid];
      w = a.w[tid];
      if (e >= 0 && e < 896 && a.row_map[e] < 0) b = a.band_map[e];
    }
    e_s[tid] = e; w_s[tid] = w; b_s[tid] = b >= 0 ? b : -1;
  }
  if (tid < CALL_INTS) call_s[tid] = 0;
  __syncthreads();
  if (tid < NPMAX) {                   // first occurrence of the expert in the call, the expert's largest weight
    int first = 0;
    float sc = -INFINITY;
    if (b_s[tid] >= 0) {
      first = 1;
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (b_s[j] >= 0 && e_s[j] == e) {
          if (j < tid) first = 0;
          sc = fmaxf(sc, w_s[j]);
        }
    }
    f_s[tid] = first; sc_s[tid] = sc;
  }
  __syncthreads();
  if (tid < NPMAX) {                   // place among the distinct experts: by largest weight, ties by lower id
    int pos = -1;
    if (b_s[tid] >= 0) {
      pos = 0;
      const float sc = sc_s[tid];
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (f_s[j] && (sc_s[j] > sc || (sc_s[j] == sc && e_s[j] < e))) pos++;
    }
    p_s[tid] = pos;
  }
  if (tid == 0) {
    int n = 0;
    for (int j = 0; j < NP; j++) n += f_s[j];
    n_first = n;
  }
  __syncthreads();
  if (a.prior_on) prior_places(a, NP, e_s, b_s, w_s, f_s, sc_s, p_s);    // B1 (a uniform branch: a kernel argument)
  // a runtime cap on the call's experts (K31_BAND_MAXE: flags bits 16-23, 0 = the full NE): the RTX's time per call
  // grows with its experts; picks past the cap count as past-16 (cut), as past NE always did
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  const int n_exp = min(n_first, ne);
  if (a.served != nullptr && tid < NP) a.served[tid] = (b_s[tid] >= 0 && p_s[tid] < ne) ? 1 : 0;
  if (tid == 0 && a.stats != nullptr) {
    int served = 0, past = 0, all = 0;
    for (int j = 0; j < NP; j++) {
      all += e_s[j] >= 0;
      if (b_s[j] >= 0) { if (p_s[j] < ne) served++; else past++; }
    }
    atomicAdd(a.stats + 0, served); atomicAdd(a.stats + 1, past); atomicAdd(a.stats + 2, all);
  }
  QS_AT(1);
  if (n_exp == 0) {                    // no band expert in this call: nothing goes out (the finish sees tag 0)
    if (tid == 0) a.st->tag = 0;
    QS_AT(5);
    return;
  }
  if (tid == 0) {
    call_s[0] = n_exp; call_s[1] = T; call_s[2] = a.flags & 0xFFFF; call_s[3] = a.sf_min;
    call_s[4] = __float_as_int(a.alpha); call_s[5] = __float_as_int(a.beta);
  }
  __syncthreads();
  if (tid < NP && b_s[tid] >= 0 && p_s[tid] < ne) {    // unused slots stay 0: the service checks all 16
    const int p = p_s[tid];
    if (f_s[tid]) call_s[8 + p] = b_s[tid];
    call_s[8 + NE + p * MT + tid / 16] = __float_as_int(w_s[tid]);
  }
  __syncthreads();
  const unsigned long long seq = a.st->seq + 1;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  if (tid < CALL_BYTES / 16)
    reinterpret_cast<uint4*>(rq + REQ_CALL)[tid] = reinterpret_cast<const uint4*>(call_s)[tid];
  uint8_t* const rows_dst = VAR == 0 ? rq + REQ_ROWS : rows_s;
  for (int blk = tid; blk < T * (H / 32); blk += THREADS) {   // MXFP8 rows, 32 inputs per thread and turn
    const int g = blk / (H / 32), b = blk % (H / 32);
    const uint4* xp = reinterpret_cast<const uint4*>(a.x + (size_t)g * H + b * 32);
    float v[32];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint4 u = xp[q];
      const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int r = 0; r < 4; r++) {
        v[q * 8 + 2 * r] = __uint_as_float(wd[r] << 16);
        v[q * 8 + 2 * r + 1] = __uint_as_float(wd[r] & 0xFFFF0000u);
      }
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
    const int code = max((int)((__float_as_uint(amax) + 0x1FFFFFu) >> 23) - 8, 0);
    const float inv = __uint_as_float((uint32_t)(254 - code) << 23);
    uint8_t* row = rows_dst + (size_t)g * ROW_IN;
    const int k0 = b * 32, base = (k0 / 128) * 128 + ((k0 % 128) / 32) * 8;
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int c = 0; c < 4; c++) {    // inputs i = 16h + 4c .. +3 -> bytes base + 32c + 4h .. +3
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
          word |= (uint32_t)__nv_cvt_float_to_fp8(v[16 * h + 4 * c + j] * inv, __NV_SATFINITE, __NV_E4M3) << (8 * j);
        *reinterpret_cast<uint32_t*>(row + base + 32 * c + 4 * h) = word;
      }
    row[H + b] = (uint8_t)code;
  }
  if constexpr (VAR == 0) {
    QS_SYNC_AT(3);
    fence_sys();
    __syncthreads();
    QS_AT(4);
  } else if constexpr (VAR == 1) {     // the rows out of shared memory in 16-byte stores
    __syncthreads();
    QS_AT(2);
    const int n16 = T * (ROW_IN / 16);
    const uint4* src = reinterpret_cast<const uint4*>(rows_s);
    uint4* dst = reinterpret_cast<uint4*>(rq + REQ_ROWS);
    for (int i = tid; i < n16; i += THREADS) dst[i] = src[i];
    QS_SYNC_AT(3);
    fence_sys();
    __syncthreads();
    QS_AT(4);
  } else {                             // one bulk copy per row: the shared-memory writes made visible to the async
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // proxy, the header's stores fenced by their
    if (tid < CALL_BYTES / 16) fence_sys();                         // threads, then thread 0 copies, waits for the
    __syncthreads();                                                // copies' writes and fences them before the tag
    QS_AT(2);
    if (tid == 0) {
      for (int g = 0; g < T; g++)
        bulk_store_row(rq + REQ_ROWS + (size_t)g * ROW_IN, rows_s + (size_t)g * ROW_IN, ROW_IN);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      QS_AT(3);
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");
      fence_sys();
      QS_AT(4);
    }
  }
  if (tid == 0) {
    const unsigned long long tag = make_tag(seq, (uint32_t)a.layer, (uint32_t)T);
    st_release_sys_u64(a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT), tag);
    a.st->seq = seq; a.st->tag = tag; a.st->t_pub = globaltimer();
    QS_AT(5);
  }
}

__global__ void __launch_bounds__(THREADS) band_qsend(const FusedArgs a) { band_qsend_t<0>(a); }
__global__ void __launch_bounds__(THREADS) band_qsend_v1(const FusedArgs a) { band_qsend_t<1>(a); }
__global__ void __launch_bounds__(THREADS) band_qsend_v2(const FusedArgs a) { band_qsend_t<2>(a); }

// Lean X2 (K31_LS_LEAN, docs/lean-x2.md): the lockstep's send fused into the finish. The finished partial goes into the
// call's send slot as well as into out, then thread 0 writes the slot's 32-byte trailer {cks0, cks1, plan word, seq},
// the descriptor into the doorbell's ring, one system fence and the ring (duo/duok.cu k_x_send_ring's tail, one chunk):
// the NIC copies the slot whole and in order, so the trailer needs no fence of its own. The slot and the doorbell are
// the lockstep's (k31_engine/lockstep.py LockStep.lean_args); the stamps row (latched forwards only) gets [1] the
// finish's start, [2] the RTX's answer known, [12] every row stored, [3] the ring, [15] the sequence.
struct LsSend {
  uint8_t* slot;                       // the call's send slot (device): [T][3584] bf16, then the trailer
  uint8_t* bell;                       // its doorbell (mapped host memory): duo_bell (64 B), then ring_k descriptors
  unsigned long long* ringst;          // [2] device: rings so far, the proxy's ack as last read
  const unsigned long long* cks;       // [2] the call's checksums of h (null: zeros, not checked)
  const unsigned long long* plan;      // the plan word (owner-table checksum xor the residency plan's hash)
  const unsigned long long* seq_ctr;   // the lockstep's forward counter
  unsigned long long* stamps;          // the call's phase-stamp row, lockstep.py PCOLS words (or null)
  unsigned* status;                    // the lockstep's status words (mapped host): [3] rings that gave up, [4] waited
  unsigned long long dst_base;         // the slot's offset in the peer's region (the descriptor's destination)
  unsigned long long timeout_ns;       // how long a ring waits for the proxy's ack
  unsigned src_off;                    // the slot's offset in this station's registered region (the descriptor's source)
  unsigned ring_k;                     // descriptors per doorbell
  unsigned tag;                        // the layer's tag, j + 1 (the sequence's low byte)
  unsigned stamp_mask;                 // stamps only on forwards with (step & mask) == 0 (0: every forward)
};
static_assert(sizeof(LsSend) == 96, "LsSend: k31_engine/lockstep.py _LsSend has the same 96 bytes");

__device__ __forceinline__ unsigned long long ls_acq64(const void* p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void ls_st64(void* p, unsigned long long v) {
  asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
// Word mode (K31_LS_WORD; duo/duolink.h DUO_RING_WORD = bit 31 of ring_k, DUO_RING_ASYNC = bit 30; round 12): a ring is
// one 64-bit store, {ring number mod 256, bytes / 16, the slot's offset in both regions}, into the first word of
// descriptor slot prev % K (or, by parts, into every part's flag). No descriptor, and no system fence: the message is
// device memory that the NIC reads through the GPU's bus interface, so its release is at device scope (no round trip
// over C2C, which a system fence makes and which queues behind the RTX's rows and every copy there).
__device__ __forceinline__ bool ls_word(const LsSend& ls) { return (ls.ring_k & 0x80000000u) != 0u; }
__device__ __forceinline__ unsigned long long ls_k(const LsSend& ls) { return ls.ring_k & 0xffffu; }
__device__ __forceinline__ void fence_dev() { asm volatile("fence.release.gpu;" ::: "memory"); }
__device__ __forceinline__ unsigned long long ls_word_of(const LsSend& ls, unsigned long long prev, size_t payload) {
  return (((prev + 1) & 0xffull) << 56) | ((((unsigned long long)payload + 32ull) >> 4) << 32) |
         (unsigned long long)ls.src_off;
}
// the ring (one thread, the message complete): word mode's store into slot prev % K, else the bell's count
__device__ __forceinline__ void ls_bell(const LsSend& ls, unsigned long long prev, size_t payload) {
  if (ls_word(ls)) {
    void* slot = ls.bell + 64 + (size_t)(prev % ls_k(ls)) * 16;
    const unsigned long long w = ls_word_of(ls, prev, payload);
    if (ls.ring_k & 0x40000000u) {
      asm volatile("st.async.release.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(w) : "memory");
    } else {
      fence_dev();
      ls_st64(slot, w);
    }
  } else {
    ls_st64(ls.bell, prev + 1);                                  // duo_bell.seq
  }
}

// K31_FIN_WORD (docs/tail.md): the send's completion as a word, the 16 bytes behind the state block (band.py allocates
// them): {the call's tag, 0 where nothing was sent; the call's sequence, the layer's tag + 256 x the forward counter},
// stored in one piece by band_qsend_s1f once it has sent and its mean sum is there. The finish that takes it needs no
// launch edge on the send, so MegaMoE is its only predecessor.
__device__ __forceinline__ void send_word_set(GbState* st, unsigned long long tag, unsigned long long seq) {
  const unsigned __int128 v = ((unsigned __int128)seq << 64) | tag;
  asm volatile("st.release.gpu.global.b128 [%0], %1;" ::"l"(st + 1), "q"(v) : "memory");
}
__device__ __forceinline__ void send_word_get(const GbState* st, unsigned long long* tag, unsigned long long* seq) {
  unsigned __int128 v;
  asm volatile("ld.acquire.gpu.global.b128 %0, [%1];" : "=q"(v) : "l"(st + 1) : "memory");
  *tag = (unsigned long long)v;
  *seq = (unsigned long long)(v >> 64);
}

// the message's 32-byte trailer, then (once its descriptor slot is free) its descriptor in the doorbell's ring; prev: the
// rings so far. One thread. Nothing leaves before the ring.
// flow (K31_LS_UP_WARM=4: duo/upst.cu k_up_flow's layout): the rows cut along K into FLOW_CH chunks of FLOW_KB k-blocks (32
// values each), a 16-byte marker {sequence, 0} behind each; in a chunk the k-blocks, in them the rows, in those four
// fragments of 16 bytes, each the 8 values that a lane of mma.sync's 8 columns takes: 2q + {0, 1, 8, 9, 16, 17, 24, 25}
constexpr int FLOW_KB = 16, FLOW_CH = H / 32 / FLOW_KB;
__device__ __forceinline__ size_t flow_at(int c, int T) { return (size_t)c * ((size_t)T * FLOW_KB * 64 + 16); }
__device__ __forceinline__ void ls_message(const LsSend& ls, int T, unsigned long long seq, unsigned long long prev,
                                           bool flow = false) {
  const size_t payload = flow ? flow_at(FLOW_CH, T) : (size_t)T * H * 2;
  if (flow) {
#pragma unroll
    for (int c = 0; c < FLOW_CH; c++) {
      ls_st64(ls.slot + flow_at(c + 1, T) - 16, seq);
      ls_st64(ls.slot + flow_at(c + 1, T) - 8, 0ull);
    }
  }
  uint8_t* tr = ls.slot + payload;
  ls_st64(tr, ls.cks != nullptr ? ls.cks[0] : 0ull);
  ls_st64(tr + 8, ls.cks != nullptr ? ls.cks[1] : 0ull);
  ls_st64(tr + 16, *(const volatile unsigned long long*)ls.plan);
  ls_st64(tr + 24, seq);
  unsigned long long* rs = ls.ringst;
  if (prev + 1 - rs[1] > ls_k(ls)) {                             // descriptor slot prev % K may be unread: the ack
    unsigned long long a = ls_acq64(ls.bell + 24);               // (duo_bell.ack; one host read per K rings)
    if (prev + 1 - a > ls_k(ls)) {
      if (ls.status != nullptr) atomicAdd(ls.status + 4, 1u);   // [4] rings that waited for the proxy
      const unsigned long long t0 = globaltimer();
      while (prev + 1 - a > ls_k(ls)) {
        // (status [9] = this forward: a wait of it already gave up, one bound per forward; duok.cu x_give_up)
        const bool over = globaltimer() - t0 > ls.timeout_ns;
        const bool void_f = ls.status != nullptr &&
            *(const volatile unsigned*)(ls.status + 9) == (unsigned)((seq >> 8) & 0x7fffffffull);
        if (over || void_f) {
          if (over && ls.status != nullptr) atomicAdd(ls.status + 3, 1u);   // [3] ... and gave up (that ring overwrites)
          break;
        }
        a = ls_acq64(ls.bell + 24);
      }
    }
    rs[1] = a;
  }
  if (ls_word(ls)) return;                                       // (word mode: the ring says it all)
  uint8_t* dd = ls.bell + 64 + (size_t)(prev % ls_k(ls)) * 16;
  ls_st64(dd, (unsigned long long)(unsigned)(payload + 32) | ((unsigned long long)ls.src_off << 32));
  ls_st64(dd + 8, ls.dst_base);
}

// the send's tail, thread 0 only, after every thread's slot stores and a block barrier
__device__ __forceinline__ void ls_ring(const LsSend& ls, int T, unsigned long long seq, bool stamp) {
  if (stamp) ls.stamps[12] = globaltimer();                      // [12] every row stored (after the block barrier)
  unsigned long long* rs = ls.ringst;
  const unsigned long long prev = rs[0];
  ls_message(ls, T, seq, prev);
  if (!ls_word(ls)) __threadfence_system();                      // the message and the descriptor before the ring
  ls_bell(ls, prev, (size_t)T * H * 2);
  rs[0] = prev + 1;
  if (stamp) {
    ls.stamps[3] = globaltimer();
    ls.stamps[15] = seq;
  }
}

// A finish's entry. FusedArgs.flags bit 0 (K31_LS_UP_AHEAD): its dependents may launch at once, before this kernel's own
// wait: every CTA of it is on an SM by then, so a dependent that polls for this kernel's result never holds an SM it
// still needs.
// The word the dependent polls (GbState pad[1]) may hold this very sequence already: a split batch runs several calls of
// a layer in one forward, all with the layer's sequence (L13b's first prompt: k_up_rows read a partial its finish had
// not completed, and the stations' states parted). So it is cleared first: no dependent starts before every CTA of this
// kernel has passed the trigger, and the one that clears it passes it after the clear.
// Bits 3-4 (K31_FIN_TRIG, the finish by rows): when they may launch instead: 1 once the RTX's rows are loaded, 2 once this
// CTA's values are stored and fenced. What follows this kernel streams its weights at once, and this kernel's loads and
// stores queue behind them (L15c: the answer known -> the ring 5.0 / 7.2 us, 3.5 alone).
__device__ __forceinline__ void finish_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void finish_enter(const FusedArgs& a) {
  if (a.flags & 1) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      *const_cast<volatile unsigned long long*>(&a.st->pad[1]) = 0ull;
      __threadfence();
    }
    __syncthreads();
    if ((a.flags & 0x18) == 0) finish_trigger();
  }
  pdl_enter();
}

template <bool LS>
__device__ __forceinline__ void band_finish_body(const FusedArgs& a, const LsSend& ls) {
  finish_enter(a);
  __shared__ unsigned long long sh[4];
  const int tid = threadIdx.x;
  GbState* st = a.st;
  const unsigned long long tag = st->tag;
  uint8_t* res = a.seg + OFF_RES + (tag_seq(tag) % NSLOT) * RES_BYTES;
  unsigned long long lseq = 0;                     // LS: this call's sequence, and whether this forward is stamped
  bool lstamp = false;
  if constexpr (LS) {
    if (tid == 0) {
      lseq = (unsigned long long)ls.tag + *(const volatile unsigned long long*)ls.seq_ctr * 256ull;
      lstamp = ls.stamps != nullptr && (ls.stamp_mask == 0u || ((lseq >> 8) & ls.stamp_mask) == 0ull);
      if (lstamp) ls.stamps[1] = globaltimer();
    }
  }
  if (tid == 0) {
    const unsigned long long t0 = globaltimer();
    unsigned long long status = ST_TIMEOUT;
    if (tag == 0) {
      status = ST_EMPTY;
    } else if (ld_acquire_sys_u64(a.seg + OFF_STATE + STATE_RUNNING) == 0 && ld_acquire_sys_u64(res + RES_TAG) != tag) {
      status = ST_DOWN;
    } else {
      for (;;) {
        if (ld_acquire_sys_u64(res + RES_TAG) == tag) {
          const unsigned long long rs = ld_acquire_sys_u64(res + RES_STATUS);
          status = (rs & RES_ERROR) ? ST_ERROR : (rs & RES_EMPTY) ? ST_EMPTY : ST_ADDED;
          break;
        }
        if (globaltimer() - t0 > a.timeout_ns) break;
      }
    }
    sh[0] = status;
    if constexpr (LS) {
      if (lstamp) ls.stamps[2] = globaltimer();
    }
  }
  __syncthreads();
  const unsigned long long status = sh[0];
  bool slot_done = false;                          // LS: the slot holds the finished rows (stored with out's)
  if (a.msum != nullptr || a.rstd != nullptr) {
    // v4: out = bf16(out + rows (if added) + msum) with one rounding, and each row's RMS statistic of the result.
    // Element groups of 8: i = tid + j * THREADS; a warp's 32 groups of a turn lie in one row (448 = 14 x 32)
    // the RMS statistic's partial sums: one slot per (row, 32-group chunk), written once and added in index order below
    // (1.5: shared-memory atomics added them in the order the warps arrived, so the statistic's last bits could change
    // from run to run and between kernels; the joint finish must equal this one bit for bit)
    __shared__ float rpart[MT][H / 8 / 32];
    static_assert((H / 8) % 32 == 0, "a warp's 32 groups of a turn lie in one row");
    constexpr int TURNS4 = (MT * (H / 8) + THREADS - 1) / THREADS;
    const bool added = status == ST_ADDED;
    const int T = min(max(a.T, 1), MT), n8 = T * (H / 8);
    constexpr int PASS = 4;              // turns per pass: 4 x (2 row + 1 out loads, 2 msum loads) fit the registers
    for (int base = 0; base < TURNS4; base += PASS) {
      uint4 r0[PASS], r1[PASS], o[PASS];
      float4 m0[PASS], m1[PASS];
#pragma unroll
      for (int j = 0; j < PASS; j++) {
        const int i = tid + (base + j) * THREADS;
        if (base + j < TURNS4 && i < n8) {
          if (added) {
            r0[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
            r1[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
          }
          if (a.msum != nullptr) {
            m0[j] = reinterpret_cast<const float4*>(a.msum)[2 * i];
            m1[j] = reinterpret_cast<const float4*>(a.msum)[2 * i + 1];
          }
          o[j] = reinterpret_cast<const uint4*>(a.out)[i];
        }
      }
#pragma unroll
      for (int j = 0; j < PASS; j++) {
        const int i = tid + (base + j) * THREADS;
        float ss = 0.f;
        if (base + j < TURNS4 && i < n8) {
          float v[8];
          uint32_t* ow = reinterpret_cast<uint32_t*>(&o[j]);
#pragma unroll
          for (int k = 0; k < 4; k++) {
            v[2 * k] = __uint_as_float(ow[k] << 16);
            v[2 * k + 1] = __uint_as_float(ow[k] & 0xFFFF0000u);
          }
          if (added) {
            v[0] += __uint_as_float(r0[j].x); v[1] += __uint_as_float(r0[j].y);
            v[2] += __uint_as_float(r0[j].z); v[3] += __uint_as_float(r0[j].w);
            v[4] += __uint_as_float(r1[j].x); v[5] += __uint_as_float(r1[j].y);
            v[6] += __uint_as_float(r1[j].z); v[7] += __uint_as_float(r1[j].w);
          }
          if (a.msum != nullptr) {
            v[0] += m0[j].x; v[1] += m0[j].y; v[2] += m0[j].z; v[3] += m0[j].w;
            v[4] += m1[j].x; v[5] += m1[j].y; v[6] += m1[j].z; v[7] += m1[j].w;
          }
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
            ow[k] = *reinterpret_cast<const uint32_t*>(&p);
            const float lo = __uint_as_float(ow[k] << 16), hi = __uint_as_float(ow[k] & 0xFFFF0000u);
            ss += lo * lo + hi * hi;
          }
          reinterpret_cast<uint4*>(a.out)[i] = o[j];
          if constexpr (LS) reinterpret_cast<uint4*>(ls.slot)[i] = o[j];
        }
        if (a.rstd != nullptr && base + j < TURNS4) {
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
          const int i0 = (tid & ~31) + (base + j) * THREADS;
          if ((tid & 31) == 0 && i0 < n8) rpart[i0 / (H / 8)][(i0 % (H / 8)) / 32] = ss;
        }
      }
    }
    __syncthreads();
    if (a.rstd != nullptr && tid < T) {
      float sum = 0.f;
#pragma unroll
      for (int c = 0; c < H / 8 / 32; c++) sum += rpart[tid][c];
      a.rstd[tid] = rsqrtf(sum / (float)H + a.eps);
    }
    slot_done = true;                              // (every row of the call: n8 = T x H / 8 above)
  } else if (status == ST_ADDED) {     // 8 values per thread and turn: two 16 B loads of float32, one of bfloat16
    // All of a thread's turns (<= MT x 448 / THREADS = 7) load first, then add and store: the result rows sit in host
    // memory (read over C2C), so one round trip instead of one per turn (8.8 us on the chain per call, 11-18 profile)
    constexpr int TURNS = (MT * (H / 8) + THREADS - 1) / THREADS;
    const int n8 = (int)tag_rows(tag) * (H / 8);
    uint4 r0[TURNS], r1[TURNS], o[TURNS];
#pragma unroll
    for (int j = 0; j < TURNS; j++) {
      const int i = tid + j * THREADS;
      if (i < n8) {
        r0[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
        r1[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
        o[j] = reinterpret_cast<const uint4*>(a.out)[i];
      }
    }
#pragma unroll
    for (int j = 0; j < TURNS; j++) {
      const int i = tid + j * THREADS;
      if (i < n8) {
        const float rv[8] = {__uint_as_float(r0[j].x), __uint_as_float(r0[j].y), __uint_as_float(r0[j].z),
                             __uint_as_float(r0[j].w), __uint_as_float(r1[j].x), __uint_as_float(r1[j].y),
                             __uint_as_float(r1[j].z), __uint_as_float(r1[j].w)};
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o[j]);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const float lo = __uint_as_float(ow[k] << 16) + rv[2 * k];
          const float hi = __uint_as_float(ow[k] & 0xFFFF0000u) + rv[2 * k + 1];
          const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
          ow[k] = *reinterpret_cast<const uint32_t*>(&p);
        }
        reinterpret_cast<uint4*>(a.out)[i] = o[j];
      }
    }
  }
  if constexpr (LS) {
    if (!slot_done) {                              // the other paths: the call's rows of out (as finished) into the slot
      __syncthreads();
      const int n8 = min(max(a.T, 1), MT) * (H / 8);
      for (int i = tid; i < n8; i += THREADS) reinterpret_cast<uint4*>(ls.slot)[i] = reinterpret_cast<const uint4*>(a.out)[i];
    }
  }
  __syncthreads();
  if constexpr (LS) {
    if (tid == 0) {
      ls_ring(ls, min(max(a.T, 1), MT), lseq, lstamp);
      st->pad[1] = lseq;                           // (after the ring's fence) this station's partial is complete: the
    }                                              // word a k_up_rows launched before this kernel's end polls
  }
  if (tid == 0) {
    st->status = status;
    if (status == ST_ADDED) st->n_added += 1;
    else if (status == ST_ERROR) st->n_error += 1;
    else if (status == ST_EMPTY) st->n_empty += 1;
    else if (status == ST_DOWN) st->n_down += 1;
    else {
      st->n_timeout += 1;
      if (st->late_tag != 0) st->n_lost += 1;
      st->late_tag = tag;
      st->late_idx = st->idx;
    }
    st->idx += 1;
  }
}

__global__ void __launch_bounds__(THREADS) band_finish_bf16(const FusedArgs a) { band_finish_body<false>(a, LsSend{}); }
__global__ void __launch_bounds__(THREADS) band_finish_ls(const FusedArgs a, const LsSend ls) {
  band_finish_body<true>(a, ls);
}

// ---- the finish by rows (K31_BAND_FIN_ROWS=1; docs/rtx-answer.md 3): band_finish_body's work, one CTA per row ----
// CTA r takes row r, its 448 threads one group of 8 values each, so every load is issued once and nothing is loaded
// after the answer but the RTX's rows:
//   1. before the answer: MegaMoE's row and the cut picks' mean sum (device memory); thread 32 (the closer: not the
//      poller, so none of this delays the poll): the rings so far, and in CTA 0 the send's trailer and descriptor;
//   2. the wait, every CTA's thread 0: the result tag first; the service's running word only if the tag is not there;
//   3. the RTX's rows and the status word in one host round trip; the same float32 adds in the same order and the one
//      rounding of band_finish_body (v4's, and without msum / rstd the plain add), into out and the send slot;
//   4. a system fence, then the call's ticket (GbState pad[0], zero between calls): the last CTA rings, writes the
//      call's sequence into GbState pad[1] (as band_finish_ls does: this station's partial is complete), and updates the
//      counters without reading them.
// Two CTAs can decide differently when the answer comes just at the bound: such a call counts as timed out, and the rows
// whose CTA saw it in time keep the RTX's part (the lockstep's stations still agree: the peer gets these very rows).
constexpr int RTHREADS = H / 8;

template <bool LS>
__global__ void __launch_bounds__(RTHREADS, 3) band_finish_rows(const FusedArgs a, const LsSend ls) {
  finish_enter(a);
  __shared__ int st_s;
  __shared__ unsigned long long known_s;             // when this CTA knew the answer (the stamped forwards' CTA 0)
  __shared__ float rpart[RTHREADS / 32];
  constexpr int CLOSER = 32;
  __shared__ unsigned long long tag_s;
  const int tid = threadIdx.x, row = blockIdx.x, T = gridDim.x, i = row * RTHREADS + tid;
  const bool word = LS && (a.flags & 4) != 0;        // the send's completion by its word, not by the launch's edges: the
  GbState* st = a.st;                                // tag comes with it, the mean sum is read behind it
  unsigned long long tag = word ? 0ull : st->tag;
  unsigned long long lseq = 0, prev = 0;             // LS, the closer: this call's sequence, the rings so far; is this
                                                     // forward stamped
  bool lstamp = false;
  uint4 o = reinterpret_cast<const uint4*>(a.out)[i];
  float4 m0 = make_float4(0.f, 0.f, 0.f, 0.f), m1 = m0;
  if (a.msum != nullptr && !word) {
    m0 = reinterpret_cast<const float4*>(a.msum)[2 * i];
    m1 = reinterpret_cast<const float4*>(a.msum)[2 * i + 1];
  }
  if constexpr (LS) {
    if (tid == CLOSER) {
      lseq = (unsigned long long)ls.tag + *(const volatile unsigned long long*)ls.seq_ctr * 256ull;
      lstamp = ls.stamps != nullptr && (ls.stamp_mask == 0u || ((lseq >> 8) & ls.stamp_mask) == 0ull);
      prev = *(const volatile unsigned long long*)ls.ringst;       // (only the last CTA of a call moves it)
      if (row == 0) {
        if (lstamp) ls.stamps[1] = globaltimer();
        ls_message(ls, T, lseq, prev);
      }
    }
  }
  if (tid == 0) {
    int status = (int)ST_EMPTY;                      // tag 0: the send had nothing to send
    const unsigned long long t0 = globaltimer();
    if constexpr (LS) {
      if (word) {
        const unsigned long long fwd = *(const volatile unsigned long long*)ls.seq_ctr;
        for (;;) {
          unsigned long long tg, sq;
          send_word_get(st, &tg, &sq);
          if (sq == (unsigned long long)ls.tag + fwd * 256ull) { tag = tg; break; }
          if (globaltimer() - t0 > a.timeout_ns) { status = (int)ST_TIMEOUT; break; }
        }
        tag_s = tag;
      }
    }
    if (tag != 0) {
      const uint8_t* rs = a.seg + OFF_RES + (tag_seq(tag) % NSLOT) * RES_BYTES;
      bool looked = false;
      status = (int)ST_TIMEOUT;
      for (;;) {
        if (ld_acquire_sys_u64(rs + RES_TAG) == tag) { status = (int)ST_ADDED; break; }
        if (!looked) {                               // no service kernel: nothing to wait for
          looked = true;
          if (ld_acquire_sys_u64(a.seg + OFF_STATE + STATE_RUNNING) == 0 && ld_acquire_sys_u64(rs + RES_TAG) != tag) {
            status = (int)ST_DOWN;
            break;
          }
        }
        if (globaltimer() - t0 > a.timeout_ns) break;
      }
    }
    st_s = status;
    known_s = globaltimer();
  }
  __syncthreads();
  if (word) {
    tag = tag_s;
    if (a.msum != nullptr) {                         // (device memory: there before the RTX's rows from the host's)
      m0 = __ldcg(reinterpret_cast<const float4*>(a.msum) + 2 * i);
      m1 = __ldcg(reinterpret_cast<const float4*>(a.msum) + 2 * i + 1);
    }
  }
  uint8_t* res = a.seg + OFF_RES + (tag_seq(tag) % NSLOT) * RES_BYTES;
  uint4 r0 = make_uint4(0, 0, 0, 0), r1 = r0;
  bool added = st_s == (int)ST_ADDED;
  if (added) {
    r0 = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
    r1 = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
    if (tid == 0) {
      const unsigned long long rs = ld_acquire_sys_u64(res + RES_STATUS);
      if (rs & RES_ERROR) st_s = (int)ST_ERROR;
      else if (rs & RES_EMPTY) st_s = (int)ST_EMPTY;
    }
    __syncthreads();
    added = st_s == (int)ST_ADDED;
  }
  const int trig = (a.flags & 1) ? (a.flags >> 3) & 3 : 0;
  if (trig == 1) finish_trigger();
  float v[8];
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    v[2 * k] = __uint_as_float(ow[k] << 16);
    v[2 * k + 1] = __uint_as_float(ow[k] & 0xFFFF0000u);
  }
  if (added) {
    v[0] += __uint_as_float(r0.x); v[1] += __uint_as_float(r0.y); v[2] += __uint_as_float(r0.z); v[3] += __uint_as_float(r0.w);
    v[4] += __uint_as_float(r1.x); v[5] += __uint_as_float(r1.y); v[6] += __uint_as_float(r1.z); v[7] += __uint_as_float(r1.w);
  }
  if (a.msum != nullptr) {
    v[0] += m0.x; v[1] += m0.y; v[2] += m0.z; v[3] += m0.w;
    v[4] += m1.x; v[5] += m1.y; v[6] += m1.z; v[7] += m1.w;
  }
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
    ow[k] = *reinterpret_cast<const uint32_t*>(&p);
    const float lo = __uint_as_float(ow[k] << 16), hi = __uint_as_float(ow[k] & 0xFFFF0000u);
    ss += lo * lo + hi * hi;
  }
  reinterpret_cast<uint4*>(a.out)[i] = o;
  if constexpr (LS) reinterpret_cast<uint4*>(ls.slot)[i] = o;
  if (LS && ls_word(ls)) fence_dev();                // (word mode: device scope, for the NIC and the dependents alike)
  else fence_sys();                                  // every thread: its values (CTA 0's closer: the message's rest too)
  if (trig > 1) finish_trigger();
  if (a.rstd != nullptr) {                           // the row's RMS statistic, band_finish_body's sums in its order
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if ((tid & 31) == 0) rpart[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
      float sum = 0.f;
#pragma unroll
      for (int c = 0; c < RTHREADS / 32; c++) sum += rpart[c];
      a.rstd[row] = rsqrtf(sum / (float)H + a.eps);
    }
  }
  __syncthreads();
  if (tid == CLOSER) {
    if constexpr (LS) {
      if (lstamp && row == 0) ls.stamps[2] = known_s;
    }
    volatile unsigned* ticket = reinterpret_cast<volatile unsigned*>(&st->pad[0]);
    const unsigned mine = 1u + (st_s == (int)ST_ADDED ? 0u : 0x100u);
    const unsigned now = atomicAdd(const_cast<unsigned*>(ticket), mine) + mine;
    if ((now & 0xFFu) == (unsigned)T) {              // the last row: the call is complete
      if (!(LS && ls_word(ls))) fence_sys();         // the other CTAs' rows (fenced before their tickets) before the ring
      *ticket = 0u;
      if constexpr (LS) {
        if (lstamp) ls.stamps[12] = globaltimer();
        ls_bell(ls, prev, (size_t)T * H * 2);
        ls.ringst[0] = prev + 1;
        st->pad[1] = lseq;
        if (lstamp) {
          ls.stamps[3] = globaltimer();
          ls.stamps[15] = lseq;
        }
      }
      const int status = st_s == (int)ST_ADDED && (now >> 8) != 0u ? (int)ST_TIMEOUT : st_s;
      st->status = (unsigned long long)status;
      if (status == (int)ST_ADDED) atomicAdd(&st->n_added, 1ULL);
      else if (status == (int)ST_ERROR) atomicAdd(&st->n_error, 1ULL);
      else if (status == (int)ST_EMPTY) atomicAdd(&st->n_empty, 1ULL);
      else if (status == (int)ST_DOWN) atomicAdd(&st->n_down, 1ULL);
      else {
        atomicAdd(&st->n_timeout, 1ULL);
        if (atomicExch(&st->late_tag, tag) != 0) atomicAdd(&st->n_lost, 1ULL);
        st->late_idx = st->idx;
      }
      atomicAdd(&st->idx, 1ULL);
    }
  }
}

// K31_FIN_PARTS=1 (docs/tail.md): band_finish_rows<true> for a call whose up-projection was launched ahead, with less
// between its start and the message: two CTAs per row (each reads half as much through its SM's port), the result tags of
// all four slots looked at beside the send's word, and no ticket on the message's path. Each CTA, once its values are
// stored and fenced, sets its part's flag (the ring's number) behind the doorbell's descriptors: the proxy posts the
// message when every part's is there (duolink.cc, duo_chan.part). The ticket then orders what is not on that path: the
// last CTA sets the doorbell's own word (the proxy has posted that ring by then), the word for k_up_land (pad[1]) and the
// counters.
constexpr int FPARTS = 2, FTHREADS = H / 8 / FPARTS;
static_assert(FTHREADS % 32 == 0, "whole warps");

__global__ void __launch_bounds__(FTHREADS, 4) band_finish_parts(const FusedArgs a, const LsSend ls) {
  finish_enter(a);
  __shared__ int st_s;
  __shared__ unsigned long long known_s, tag_s;
  __shared__ unsigned long long rtx_s[2];            // stamped runs, part 0: the RTX's own times of the call (below)
  constexpr int CLOSER = 32;
  const int tid = threadIdx.x, part = blockIdx.x, parts = gridDim.x, i = part * FTHREADS + tid;
  const bool word = (a.flags & 4) != 0, flow = (a.flags & 32) != 0;
  GbState* st = a.st;
  unsigned long long lseq = 0, prev = 0;
  bool lstamp = false;
  uint4 o = reinterpret_cast<const uint4*>(a.out)[i];
  float4 m0 = make_float4(0.f, 0.f, 0.f, 0.f), m1 = m0;
  if (a.msum != nullptr && !word) {
    m0 = reinterpret_cast<const float4*>(a.msum)[2 * i];
    m1 = reinterpret_cast<const float4*>(a.msum)[2 * i + 1];
  }
  if (tid == CLOSER) {
    prev = *(const volatile unsigned long long*)ls.ringst;         // (only the last CTA of a call moves it)
    lseq = (unsigned long long)ls.tag + *(const volatile unsigned long long*)ls.seq_ctr * 256ull;
    lstamp = ls.stamps != nullptr && (ls.stamp_mask == 0u || ((lseq >> 8) & ls.stamp_mask) == 0ull);
    if (part == 0) {
      if (lstamp) ls.stamps[1] = globaltimer();
      ls_message(ls, parts / FPARTS, lseq, prev, flow);
    }
  }
  if (tid == 0) {
    int status = (int)ST_EMPTY;                      // tag 0: the send had nothing to send
    const unsigned long long t0 = globaltimer();
    unsigned long long peek[NSLOT], tag = 0;         // every slot's done tag, beside the call's own
#pragma unroll
    for (int s = 0; s < NSLOT; s++)
      peek[s] = *(const volatile unsigned long long*)(a.seg + OFF_RES + s * RES_BYTES + RES_TAG);
    if (word) {
      const unsigned long long fwd = *(const volatile unsigned long long*)ls.seq_ctr;
      for (;;) {
        unsigned long long tg, sq;
        send_word_get(st, &tg, &sq);
        if (sq == (unsigned long long)ls.tag + fwd * 256ull) { tag = tg; break; }
        if (globaltimer() - t0 > a.timeout_ns) { status = (int)ST_TIMEOUT; break; }
      }
    } else {
      tag = *(const volatile unsigned long long*)&st->tag;
    }
    tag_s = tag;
    if (tag != 0) {
      const uint8_t* rs = a.seg + OFF_RES + (tag_seq(tag) % NSLOT) * RES_BYTES;
      bool looked = false, there = false;
#pragma unroll
      for (int s = 0; s < NSLOT; s++) there |= peek[s] == tag;
      status = there ? (int)ST_ADDED : (int)ST_TIMEOUT;
      while (!there) {
        if (ld_acquire_sys_u64(rs + RES_TAG) == tag) { status = (int)ST_ADDED; break; }
        if (!looked) {                               // no service kernel: nothing to wait for
          looked = true;
          if (ld_acquire_sys_u64(a.seg + OFF_STATE + STATE_RUNNING) == 0 && ld_acquire_sys_u64(rs + RES_TAG) != tag) {
            status = (int)ST_DOWN;
            break;
          }
        }
        if (globaltimer() - t0 > a.timeout_ns) break;
      }
    }
    st_s = status;
    known_s = globaltimer();
    rtx_s[0] = rtx_s[1] = 0ull;
  }
  __syncthreads();
  const unsigned long long tag = tag_s;
  if (word && a.msum != nullptr) {
    m0 = __ldcg(reinterpret_cast<const float4*>(a.msum) + 2 * i);
    m1 = __ldcg(reinterpret_cast<const float4*>(a.msum) + 2 * i + 1);
  }
  const uint8_t* res = a.seg + OFF_RES + (tag_seq(tag) % NSLOT) * RES_BYTES;
  uint4 r0 = make_uint4(0, 0, 0, 0), r1 = r0;
  bool added = st_s == (int)ST_ADDED;
  if (added) {
    r0 = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
    r1 = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
    if (tid == 0) {
      // stamped runs (part 0): the service's times of this call (band_mailbox.h RES_TIMES, RTX timer: [0] tag seen,
      // [1] released, [2] done, [3] first worker at work, [4] last unit's sum stored), from the status word's line: no
      // round trip of their own. Only differences of one clock leave here: [30] released | first worker << 32, [31]
      // sum stored | done << 32, ns after the tag was seen
      unsigned long long rt[5] = {0ull, 0ull, 0ull, 0ull, 0ull};
      const bool times = part == 0 && ls.stamps != nullptr;
      if (times) {
#pragma unroll
        for (int k = 0; k < 5; k++) rt[k] = *(const volatile unsigned long long*)(res + RES_TIMES + 8 * k);
      }
      const unsigned long long rs = ld_acquire_sys_u64(res + RES_STATUS);
      if (rs & RES_ERROR) st_s = (int)ST_ERROR;
      else if (rs & RES_EMPTY) st_s = (int)ST_EMPTY;
      if (times) {
        rtx_s[0] = ((rt[1] - rt[0]) & 0xFFFFFFFFull) | ((rt[3] - rt[0]) << 32);
        rtx_s[1] = ((rt[4] - rt[0]) & 0xFFFFFFFFull) | ((rt[2] - rt[0]) << 32);
      }
    }
    __syncthreads();
    added = st_s == (int)ST_ADDED;
  }
  const int trig = (a.flags & 1) ? (a.flags >> 3) & 3 : 0;
  if (trig == 1) finish_trigger();
  const float rv[8] = {__uint_as_float(r0.x), __uint_as_float(r0.y), __uint_as_float(r0.z), __uint_as_float(r0.w),
                       __uint_as_float(r1.x), __uint_as_float(r1.y), __uint_as_float(r1.z), __uint_as_float(r1.w)};
  const float mv[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int k = 0; k < 4; k++) {                      // band_finish_rows' adds, in its order
    float lo = __uint_as_float(ow[k] << 16), hi = __uint_as_float(ow[k] & 0xFFFF0000u);
    if (added) { lo += rv[2 * k]; hi += rv[2 * k + 1]; }
    if (a.msum != nullptr) { lo += mv[2 * k]; hi += mv[2 * k + 1]; }
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    ow[k] = *reinterpret_cast<const uint32_t*>(&p);
  }
  reinterpret_cast<uint4*>(a.out)[i] = o;
  if (flow) {                                        // values 8 m .. 8 m + 7 of k-block kb of row t: pair q into fragment q
    const int T = parts / FPARTS, t = part / FPARTS, g = (part % FPARTS) * FTHREADS + tid, kb = g / 4, m = g % 4;
    // (the k-block's four threads hold its 16 pairs by m, the fragments go by q: a 4 x 4 transpose, then whole fragments)
    uint32_t x = m & 2 ? ow[0] : ow[2], y = m & 2 ? ow[1] : ow[3];
    x = __shfl_xor_sync(0xffffffffu, x, 2); y = __shfl_xor_sync(0xffffffffu, y, 2);
    if (m & 2) { ow[0] = x; ow[1] = y; } else { ow[2] = x; ow[3] = y; }
    x = m & 1 ? ow[0] : ow[1]; y = m & 1 ? ow[2] : ow[3];
    x = __shfl_xor_sync(0xffffffffu, x, 1); y = __shfl_xor_sync(0xffffffffu, y, 1);
    if (m & 1) { ow[0] = x; ow[2] = y; } else { ow[1] = x; ow[3] = y; }
    reinterpret_cast<uint4*>(ls.slot + flow_at(kb / FLOW_KB, T) + (size_t)((kb % FLOW_KB) * T + t) * 64)[m] = o;
  } else {
    reinterpret_cast<uint4*>(ls.slot)[i] = o;
  }
  __syncthreads();
  if (trig > 1) finish_trigger();
  if (tid == CLOSER) {
    if (ls_word(ls)) {                               // word mode: this CTA's values at device scope, then the ring's word
      fence_dev();                                   // as its flag (the proxy posts when every part's holds it)
      ls_st64(ls.bell + 64 + (size_t)ls_k(ls) * 16 + 8 * part,
              ls_word_of(ls, prev, flow ? flow_at(FLOW_CH, parts / FPARTS) : (size_t)(parts / FPARTS) * H * 2));
    } else {
      fence_sys();                                   // this CTA's values (CTA 0's: the message's rest too), then its flag
      ls_st64(ls.bell + 64 + (size_t)ls.ring_k * 16 + 8 * part, prev + 1);
    }
    if (lstamp) {
      if (part == 0) {
        ls.stamps[2] = known_s;
        ls.stamps[30] = rtx_s[0];                    // (0, 0: no rows came)
        ls.stamps[31] = rtx_s[1];
      }
      atomicMax(&ls.stamps[3], globaltimer());       // ([3], [12]: the last part's flag)
      atomicMax(&ls.stamps[12], globaltimer());
    }
    volatile unsigned* ticket = reinterpret_cast<volatile unsigned*>(&st->pad[0]);
    const unsigned mine = 1u + (st_s == (int)ST_ADDED ? 0u : 0x100u);
    const unsigned now = atomicAdd(const_cast<unsigned*>(ticket), mine) + mine;
    if ((now & 0xFFu) == (unsigned)parts) {          // the last one: the call is complete
      if (!ls_word(ls)) {
        fence_sys();
        ls_st64(ls.bell, prev + 1);                  // duo_bell.seq
      } else {                                       // word mode: the flags were the ring; the slot's word for a proxy
        ls_st64(ls.bell + 64 + (size_t)(prev % ls_k(ls)) * 16,                  // that fell behind (duolink.cc)
                ls_word_of(ls, prev, flow ? flow_at(FLOW_CH, parts / FPARTS) : (size_t)(parts / FPARTS) * H * 2));
      }
      *ticket = 0u;
      ls.ringst[0] = prev + 1;
      st->pad[1] = lseq;
      if (lstamp) ls.stamps[15] = lseq;
      const int status = st_s == (int)ST_ADDED && (now >> 8) != 0u ? (int)ST_TIMEOUT : st_s;
      st->status = (unsigned long long)status;
      if (status == (int)ST_ADDED) atomicAdd(&st->n_added, 1ULL);
      else if (status == (int)ST_ERROR) atomicAdd(&st->n_error, 1ULL);
      else if (status == (int)ST_EMPTY) atomicAdd(&st->n_empty, 1ULL);
      else if (status == (int)ST_DOWN) atomicAdd(&st->n_down, 1ULL);
      else {
        atomicAdd(&st->n_timeout, 1ULL);
        if (atomicExch(&st->late_tag, tag) != 0) atomicAdd(&st->n_lost, 1ULL);
        st->late_idx = st->idx;
      }
      atomicAdd(&st->idx, 1ULL);
    }
  }
}

// K31_FIN_MEAN=1 (docs/tail.md): band_finish_rows with the lockstep's send, which also makes the cut picks' mean sum, so
// that no kernel of its own stands between MegaMoE's end and this one. CTA r takes row r: 448 threads one group of 8
// values each, one warp more that polls for the RTX's answer and one that writes the message's end and rings: neither
// waits for the mean rows, nor they for it.
//   1. MegaMoE's row; the picks, and once they are known the mean rows' values of the cut ones (an expert, no resident
//      row, not served by the band: defer.cut_mean's test), summed in pick order in float32 (a.msum is not read);
//   2. - 4. as band_finish_rows, but one fence per CTA before its ticket.
struct FinMean {
  const int* rows;                     // [T][16] the picks' resident rows (-1: none)
  const int* ids;                      // [T][16] the picks
  const float* w;                      // [T][16] their weights
  const int* served;                   // [T][16] 1 where the RTX band serves the pick, or null: band_map says
  const int* band_map;                 // [896] the band's slot (-1: none), or null: no band
  const uint16_t* mean;                // [896][H] bf16: each expert's mean output
};

constexpr int MVT = H / 8, MTHREADS = MVT + 64;

// the cut picks' mean sum, one group of 8 values: ce [16] (shared memory) the row's cut picks' experts (-1: not one),
// cw their weights; summed in pick order in float32
__device__ __forceinline__ void mean_group(const int* ce, const float* cw, const uint16_t* mean, int g, float ms[8]) {
  constexpr int NV = 4;                              // mean rows in flight at once
  int nc = 0;
  unsigned long long ord = 0;                        // the cut picks' places, 4 bits each
#pragma unroll
  for (int k = 0; k < 16; k++)
    if (ce[k] >= 0) ord |= (unsigned long long)k << (4 * nc++);
#pragma unroll 1
  for (int b = 0; b < nc; b += NV) {
    uint4 mv[NV];
    float mw[NV];
#pragma unroll
    for (int j = 0; j < NV; j++) {
      mw[j] = 0.f;
      mv[j] = make_uint4(0, 0, 0, 0);
      if (b + j < nc) {
        const int k = (int)(ord >> (4 * (b + j))) & 15;
        mw[j] = cw[k];
        mv[j] = reinterpret_cast<const uint4*>(mean + (size_t)ce[k] * H)[g];
      }
    }
#pragma unroll
    for (int j = 0; j < NV; j++) {
      if (b + j >= nc) break;
      const uint32_t u[4] = {mv[j].x, mv[j].y, mv[j].z, mv[j].w};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        ms[2 * k] += mw[j] * __uint_as_float(u[k] << 16);
        ms[2 * k + 1] += mw[j] * __uint_as_float(u[k] & 0xFFFF0000u);
      }
    }
  }
}

__global__ void __maxnreg__(48) band_finish_mean(const FusedArgs a, const LsSend ls,
                                                                             const FinMean mn) {
  finish_enter(a);
  __shared__ int st_s;
  __shared__ unsigned long long known_s;
  __shared__ float cw_s[16];                         // the row's cut picks (ce_s -1: not one), their weights
  __shared__ int ce_s[16];
  constexpr int CLOSER = MVT + 32;
  const int tid = threadIdx.x, row = blockIdx.x, T = gridDim.x, i = row * MVT + tid, aux = tid - MVT;
  const bool val = tid < MVT;
  GbState* st = a.st;
  const unsigned long long tag = st->tag;
  uint8_t* res = a.seg + OFF_RES + (tag_seq(tag) % NSLOT) * RES_BYTES;
  unsigned long long lseq = 0, prev = 0;
  bool lstamp = false;
  if (tid >= 64 && tid < 80) {
    const int k = tid - 64, at = row * 16 + k, e = mn.ids[at], r = mn.rows[at];
    const float w = mn.w[at];
    bool cut = e >= 0 && e < 896 && r < 0;
    if (cut) cut = mn.served != nullptr ? mn.served[at] == 0 : mn.band_map == nullptr || mn.band_map[e] < 0;
    ce_s[k] = cut ? e : -1;
    cw_s[k] = w;
  }
  if (tid == CLOSER) {
    lseq = (unsigned long long)ls.tag + *(const volatile unsigned long long*)ls.seq_ctr * 256ull;
    lstamp = ls.stamps != nullptr && (ls.stamp_mask == 0u || ((lseq >> 8) & ls.stamp_mask) == 0ull);
    prev = *(const volatile unsigned long long*)ls.ringst;         // (only the last CTA of a call moves it)
    if (row == 0) {
      if (lstamp) ls.stamps[1] = globaltimer();
      ls_message(ls, T, lseq, prev);
    }
  }
  float ms[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint4 o = make_uint4(0, 0, 0, 0);
  if (val) {
    asm volatile("barrier.cta.sync.aligned 1, %0;" ::"n"(MVT) : "memory");     // the picks (the value warps alone)
    mean_group(ce_s, cw_s, mn.mean, tid, ms);
    o = reinterpret_cast<const uint4*>(a.out)[i];    // (it lands while the RTX's rows do)
  } else if (aux == 0) {
    int status = (int)ST_EMPTY;                      // tag 0: the send had nothing to send
    if (tag != 0) {
      const unsigned long long t0 = globaltimer();
      bool looked = false;
      status = (int)ST_TIMEOUT;
      for (;;) {
        if (ld_acquire_sys_u64(res + RES_TAG) == tag) { status = (int)ST_ADDED; break; }
        if (!looked) {                               // no service kernel: nothing to wait for
          looked = true;
          if (ld_acquire_sys_u64(a.seg + OFF_STATE + STATE_RUNNING) == 0 && ld_acquire_sys_u64(res + RES_TAG) != tag) {
            status = (int)ST_DOWN;
            break;
          }
        }
        if (globaltimer() - t0 > a.timeout_ns) break;
      }
    }
    st_s = status;
    known_s = globaltimer();
  }
  __syncthreads();
  uint4 r0 = make_uint4(0, 0, 0, 0), r1 = r0;
  bool added = st_s == (int)ST_ADDED;
  if (added) {
    if (val) {
      r0 = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
      r1 = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
    } else if (aux == 0) {
      const unsigned long long rs = ld_acquire_sys_u64(res + RES_STATUS);
      if (rs & RES_ERROR) st_s = (int)ST_ERROR;
      else if (rs & RES_EMPTY) st_s = (int)ST_EMPTY;
    }
    __syncthreads();
    added = st_s == (int)ST_ADDED;
  }
  if (val) {
    const float rv[8] = {__uint_as_float(r0.x), __uint_as_float(r0.y), __uint_as_float(r0.z), __uint_as_float(r0.w),
                         __uint_as_float(r1.x), __uint_as_float(r1.y), __uint_as_float(r1.z), __uint_as_float(r1.w)};
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float lo = __uint_as_float(ow[k] << 16), hi = __uint_as_float(ow[k] & 0xFFFF0000u);
      if (added) { lo += rv[2 * k]; hi += rv[2 * k + 1]; }
      const __nv_bfloat162 p = __floats2bfloat162_rn(lo + ms[2 * k], hi + ms[2 * k + 1]);
      ow[k] = *reinterpret_cast<const uint32_t*>(&p);
    }
    reinterpret_cast<uint4*>(a.out)[i] = o;
    reinterpret_cast<uint4*>(ls.slot)[i] = o;
  }
  __syncthreads();
  if (tid == CLOSER) {
    if (lstamp && row == 0) ls.stamps[2] = known_s;
    volatile unsigned* ticket = reinterpret_cast<volatile unsigned*>(&st->pad[0]);
    const unsigned mine = 1u + (st_s == (int)ST_ADDED ? 0u : 0x100u);
    __threadfence();                                 // this CTA's values (CTA 0's: the message's rest too) before its
    const unsigned now = atomicAdd(const_cast<unsigned*>(ticket), mine) + mine;      // ticket
    if ((now & 0xFFu) == (unsigned)T) {              // the last row: the call is complete
      fence_sys();                                   // ... and every CTA's, behind their tickets, before the ring
      *ticket = 0u;
      if (lstamp) ls.stamps[12] = globaltimer();
      ls_bell(ls, prev, (size_t)T * H * 2);
      ls.ringst[0] = prev + 1;
      st->pad[1] = lseq;
      if (lstamp) {
        ls.stamps[3] = globaltimer();
        ls.stamps[15] = lseq;
      }
      const int status = st_s == (int)ST_ADDED && (now >> 8) != 0u ? (int)ST_TIMEOUT : st_s;
      st->status = (unsigned long long)status;
      if (status == (int)ST_ADDED) atomicAdd(&st->n_added, 1ULL);
      else if (status == (int)ST_ERROR) atomicAdd(&st->n_error, 1ULL);
      else if (status == (int)ST_EMPTY) atomicAdd(&st->n_empty, 1ULL);
      else if (status == (int)ST_DOWN) atomicAdd(&st->n_down, 1ULL);
      else {
        atomicAdd(&st->n_timeout, 1ULL);
        if (atomicExch(&st->late_tag, tag) != 0) atomicAdd(&st->n_lost, 1ULL);
        st->late_idx = st->idx;
      }
      atomicAdd(&st->idx, 1ULL);
    }
  }
}

// ---- 1.5, J: a decode batch's band calls in one send launch and one finish launch ----------
// The joint path (K31_DECODE_JOINT=2) used to send its verify blocks' calls one after the other on the band stream (a
// launch and a tag copy each) and to finish them one after the other; a send not yet on an SM when MegaMoE's blocks
// arrived could not start until MegaMoE ended. Here CTA j of one launch is verify block j's send as band_qsend_t
// does it (the same plan, request bytes and tag protocol) with seq = the state's seq at entry + 1 + j: an empty call
// publishes nothing and leaves its seq unused, which the mailbox allows ("a sender may skip seqs ... but never reuses
// one"). The doors go out in seq order (joint_send_end). Every call's tag (0: nothing sent) and publish time go to
// jtags / jtpub; the last CTA to end moves the state's seq past the batch. Block j of the finish launch waits for call j
// with a deadline (band_finish_joint) and adds its rows exactly as band_finish_bf16 does; the state's counters move by
// atomics (today's kernels run one at a time on one stream and update them plainly).
constexpr int JMAX = NSLOT;
struct JointArgs {
  FusedArgs blk[JMAX];                 // block j's call as band_qsend / band_finish_bf16 take it: ids, w, x, served
                                       //   (row-indexed flags), out, msum, rstd and T at block j's rows; one seg / st
  int nb, pad0;                        // blocks (1 .. JMAX)
  unsigned long long* jtags;           // [JMAX] block j's tag (0: nothing sent)
  unsigned long long* jtpub;           // [JMAX] GB300 timer when block j's tag was published (0: nothing sent)
  unsigned long long* jstatus;         // [JMAX] the finish's status per block (ST_*), or null
  unsigned int* jcount;                // [3] the send's tickets (joint_send_end): zero between launches
  unsigned long long* jdone;           // [JMAX] the finish's GB300 timer when call j was done (0: not yet; cleared by
                                       //   the batch's last finishing CTA); jcount[3] / jcount[0]: the finish's tickets
};

// The send's end for call jb (thread 0): its door after call jb - 1's, then the ticket. The doors go out in seq order:
// the RTX poller serves the oldest request above the last one it served, so a later seq seen first would make it pass
// over the earlier one for good (today's sends publish in order by running one after the other). CTAs take their
// calls in the order they started (jcount[1]), so the CTA a wait is for is already running. The last CTA to end moves
// the state's seq past the batch, after every CTA has read it, and clears the words for the next launch.
//   jcount[0]: CTAs ended, jcount[1]: CTAs started, jcount[2]: the call whose turn it is to publish
__device__ __forceinline__ void joint_send_end(const JointArgs& ja, int jb, unsigned long long seq0, uint8_t* door,
                                               unsigned long long tag) {
  while (ld_acquire_gpu_u32(ja.jcount + 2) != (uint32_t)jb) {
  }
  unsigned long long tp = 0;
  if (tag != 0) {
    st_release_sys_u64(door, tag);
    tp = globaltimer();
  }
  ja.jtags[jb] = tag;
  ja.jtpub[jb] = tp;
  st_release_gpu_u32(ja.jcount + 2, (uint32_t)jb + 1u);   // the next call's turn, after this call's door and words
  __threadfence();
  if (atomicAdd(ja.jcount, 1u) == (unsigned)(ja.nb - 1)) {
    __threadfence();
    GbState* st = ja.blk[0].st;
    const volatile unsigned long long* vt = ja.jtags;
    const volatile unsigned long long* vp = ja.jtpub;
    const unsigned long long last = vt[ja.nb - 1];
    unsigned long long tmax = 0;
    for (int j = 0; j < ja.nb; j++) tmax = max(tmax, (unsigned long long)vp[j]);
    st->seq = seq0 + (unsigned long long)ja.nb;
    st->tag = last;                  // as after today's sends: the last call's tag (0 if it was empty)
    if (tmax != 0) st->t_pub = tmax;
    ja.jcount[1] = 0u;
    ja.jcount[2] = 0u;
    ja.jcount[0] = 0u;
  }
}

template <int VAR>
__global__ void __launch_bounds__(THREADS) band_qsend_joint(const JointArgs ja) {
  pdl_enter();
  __shared__ int jb_s;
  __shared__ unsigned long long seq0_s;
  if (threadIdx.x == 0) {
    jb_s = (int)atomicAdd(ja.jcount + 1, 1u);   // this CTA's call: in the order the CTAs started (joint_send_end)
    seq0_s = ja.blk[0].st->seq;                 // read once at entry; only the batch's last CTA moves it
  }
  __syncthreads();
  const int jb = jb_s;
  const FusedArgs& a = ja.blk[jb];
  __shared__ __align__(128) uint8_t rows_s[VAR == 0 ? 16 : MT * ROW_IN];
  __shared__ int e_s[NPMAX], b_s[NPMAX], f_s[NPMAX], p_s[NPMAX];
  __shared__ float w_s[NPMAX], sc_s[NPMAX];
  __shared__ __align__(16) int call_s[CALL_INTS];
  __shared__ int n_first;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  if (tid < NPMAX) {
    int e = -1, b = -1;
    float w = 0.f;
    if (tid < NP) {
      e = a.ids[tid];
      w = a.w[tid];
      if (e >= 0 && e < 896 && a.row_map[e] < 0) b = a.band_map[e];
    }
    e_s[tid] = e; w_s[tid] = w; b_s[tid] = b >= 0 ? b : -1;
  }
  if (tid < CALL_INTS) call_s[tid] = 0;
  __syncthreads();
  if (tid < NPMAX) {
    int first = 0;
    float sc = -INFINITY;
    if (b_s[tid] >= 0) {
      first = 1;
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (b_s[j] >= 0 && e_s[j] == e) {
          if (j < tid) first = 0;
          sc = fmaxf(sc, w_s[j]);
        }
    }
    f_s[tid] = first; sc_s[tid] = sc;
  }
  __syncthreads();
  if (tid < NPMAX) {
    int pos = -1;
    if (b_s[tid] >= 0) {
      pos = 0;
      const float sc = sc_s[tid];
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (f_s[j] && (sc_s[j] > sc || (sc_s[j] == sc && e_s[j] < e))) pos++;
    }
    p_s[tid] = pos;
  }
  if (tid == 0) {
    int n = 0;
    for (int j = 0; j < NP; j++) n += f_s[j];
    n_first = n;
  }
  __syncthreads();
  if (a.prior_on) prior_places(a, NP, e_s, b_s, w_s, f_s, sc_s, p_s);
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  const int n_exp = min(n_first, ne);
  if (a.served != nullptr && tid < NP) a.served[tid] = (b_s[tid] >= 0 && p_s[tid] < ne) ? 1 : 0;
  if (tid == 0 && a.stats != nullptr) {
    int served = 0, past = 0, all = 0;
    for (int j = 0; j < NP; j++) {
      all += e_s[j] >= 0;
      if (b_s[j] >= 0) { if (p_s[j] < ne) served++; else past++; }
    }
    atomicAdd(a.stats + 0, served); atomicAdd(a.stats + 1, past); atomicAdd(a.stats + 2, all);
  }
  const unsigned long long seq0 = seq0_s;
  if (n_exp == 0) {                    // nothing goes out (its seq stays unused); the finish sees tag 0 (status empty)
    if (tid == 0) joint_send_end(ja, jb, seq0, nullptr, 0);
    return;
  }
  if (tid == 0) {
    call_s[0] = n_exp; call_s[1] = T; call_s[2] = a.flags & 0xFFFF; call_s[3] = a.sf_min;
    call_s[4] = __float_as_int(a.alpha); call_s[5] = __float_as_int(a.beta);
  }
  __syncthreads();
  if (tid < NP && b_s[tid] >= 0 && p_s[tid] < ne) {
    const int p = p_s[tid];
    if (f_s[tid]) call_s[8 + p] = b_s[tid];
    call_s[8 + NE + p * MT + tid / 16] = __float_as_int(w_s[tid]);
  }
  __syncthreads();
  const unsigned long long seq = seq0 + 1 + (unsigned long long)jb;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  if (tid < CALL_BYTES / 16)
    reinterpret_cast<uint4*>(rq + REQ_CALL)[tid] = reinterpret_cast<const uint4*>(call_s)[tid];
  uint8_t* const rows_dst = VAR == 0 ? rq + REQ_ROWS : rows_s;
  for (int blk = tid; blk < T * (H / 32); blk += THREADS) {
    const int g = blk / (H / 32), b = blk % (H / 32);
    const uint4* xp = reinterpret_cast<const uint4*>(a.x + (size_t)g * H + b * 32);
    float v[32];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint4 u = xp[q];
      const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int r = 0; r < 4; r++) {
        v[q * 8 + 2 * r] = __uint_as_float(wd[r] << 16);
        v[q * 8 + 2 * r + 1] = __uint_as_float(wd[r] & 0xFFFF0000u);
      }
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
    const int code = max((int)((__float_as_uint(amax) + 0x1FFFFFu) >> 23) - 8, 0);
    const float inv = __uint_as_float((uint32_t)(254 - code) << 23);
    uint8_t* row = rows_dst + (size_t)g * ROW_IN;
    const int k0 = b * 32, base = (k0 / 128) * 128 + ((k0 % 128) / 32) * 8;
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int c = 0; c < 4; c++) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
          word |= (uint32_t)__nv_cvt_float_to_fp8(v[16 * h + 4 * c + j] * inv, __NV_SATFINITE, __NV_E4M3) << (8 * j);
        *reinterpret_cast<uint32_t*>(row + base + 32 * c + 4 * h) = word;
      }
    row[H + b] = (uint8_t)code;
  }
  if constexpr (VAR == 0) {           // the same steps as band_qsend_t without the test stamps
    fence_sys();
    __syncthreads();
  } else if constexpr (VAR == 1) {
    __syncthreads();
    const int n16 = T * (ROW_IN / 16);
    const uint4* src = reinterpret_cast<const uint4*>(rows_s);
    uint4* dst = reinterpret_cast<uint4*>(rq + REQ_ROWS);
    for (int i = tid; i < n16; i += THREADS) dst[i] = src[i];
    fence_sys();
    __syncthreads();
  } else {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (tid < CALL_BYTES / 16) fence_sys();
    __syncthreads();
    if (tid == 0) {
      for (int g = 0; g < T; g++)
        bulk_store_row(rq + REQ_ROWS + (size_t)g * ROW_IN, rows_s + (size_t)g * ROW_IN, ROW_IN);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");
      fence_sys();
    }
  }
  if (tid == 0)
    joint_send_end(ja, jb, seq0, a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT),
                   make_tag(seq, (uint32_t)a.layer, (uint32_t)T));
}

// CTA j: band_finish_bf16 for call j of the batch (its tag from jtags[j]), the CTAs taking their calls in the order they
// started (jcount[3]). The deadline is today's: today the batch's finishes run one after the other, so call j's 60-us
// window (timeout_ns) opens when call j - 1's finish is done, D[j - 1], and D[j] = max(when call j's wait ended,
// D[j - 1]) + its own add + the gap to the next finish (<= 4 us in a graph). Here call j gives up only when timeout_ns has
// passed since its own start AND since D[j - 1]
// (jdone[j - 1], published by call j - 1's CTA, which takes its predecessor's D into account the same way), so no call
// gives up earlier than today's finish would, while every call already in is added at once. The last CTA to end clears
// jdone and the tickets.
__global__ void __launch_bounds__(THREADS) band_finish_joint(const JointArgs ja) {
  pdl_enter();
  __shared__ int jb_s;
  if (threadIdx.x == 0) jb_s = (int)atomicAdd(ja.jcount + 3, 1u);
  __syncthreads();
  const int jb = jb_s;
  const FusedArgs& a = ja.blk[jb];
  __shared__ unsigned long long sh[4];
  const int tid = threadIdx.x;
  GbState* st = a.st;
  const unsigned long long tag = ja.jtags[jb];
  uint8_t* res = a.seg + OFF_RES + (tag_seq(tag) % NSLOT) * RES_BYTES;
  __shared__ unsigned long long tw_s;   // when this call's wait ended (its status decided)
  if (tid == 0) {
    const unsigned long long t0 = globaltimer();
    unsigned long long status = ST_TIMEOUT;
    if (tag == 0) {
      status = ST_EMPTY;
    } else if (ld_acquire_sys_u64(a.seg + OFF_STATE + STATE_RUNNING) == 0 && ld_acquire_sys_u64(res + RES_TAG) != tag) {
      status = ST_DOWN;
    } else {
      for (;;) {
        if (ld_acquire_sys_u64(res + RES_TAG) == tag) {
          const unsigned long long rs = ld_acquire_sys_u64(res + RES_STATUS);
          status = (rs & RES_ERROR) ? ST_ERROR : (rs & RES_EMPTY) ? ST_EMPTY : ST_ADDED;
          break;
        }
        const unsigned long long prev = jb == 0 ? t0 : ld_acquire_gpu_u64(ja.jdone + jb - 1);   // 0: not done yet
        const unsigned long long now = globaltimer();
        if (now - t0 > a.timeout_ns && prev != 0 && now > prev && now - prev > a.timeout_ns) break;
      }
    }
    sh[0] = status;
    tw_s = globaltimer();
  }
  __syncthreads();
  const unsigned long long status = sh[0];
  if (a.msum != nullptr || a.rstd != nullptr) {
    // the RMS statistic's partial sums: one slot per (row, 32-group chunk), written once and added in index order below
    // (1.5: shared-memory atomics added them in the order the warps arrived, so the statistic's last bits could change
    // from run to run and between kernels; the joint finish must equal this one bit for bit)
    __shared__ float rpart[MT][H / 8 / 32];
    static_assert((H / 8) % 32 == 0, "a warp's 32 groups of a turn lie in one row");
    constexpr int TURNS4 = (MT * (H / 8) + THREADS - 1) / THREADS;
    const bool added = status == ST_ADDED;
    const int T = min(max(a.T, 1), MT), n8 = T * (H / 8);
    constexpr int PASS = 4;
    for (int base = 0; base < TURNS4; base += PASS) {
      uint4 r0[PASS], r1[PASS], o[PASS];
      float4 m0[PASS], m1[PASS];
#pragma unroll
      for (int j = 0; j < PASS; j++) {
        const int i = tid + (base + j) * THREADS;
        if (base + j < TURNS4 && i < n8) {
          if (added) {
            r0[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
            r1[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
          }
          if (a.msum != nullptr) {
            m0[j] = reinterpret_cast<const float4*>(a.msum)[2 * i];
            m1[j] = reinterpret_cast<const float4*>(a.msum)[2 * i + 1];
          }
          o[j] = reinterpret_cast<const uint4*>(a.out)[i];
        }
      }
#pragma unroll
      for (int j = 0; j < PASS; j++) {
        const int i = tid + (base + j) * THREADS;
        float ss = 0.f;
        if (base + j < TURNS4 && i < n8) {
          float v[8];
          uint32_t* ow = reinterpret_cast<uint32_t*>(&o[j]);
#pragma unroll
          for (int k = 0; k < 4; k++) {
            v[2 * k] = __uint_as_float(ow[k] << 16);
            v[2 * k + 1] = __uint_as_float(ow[k] & 0xFFFF0000u);
          }
          if (added) {
            v[0] += __uint_as_float(r0[j].x); v[1] += __uint_as_float(r0[j].y);
            v[2] += __uint_as_float(r0[j].z); v[3] += __uint_as_float(r0[j].w);
            v[4] += __uint_as_float(r1[j].x); v[5] += __uint_as_float(r1[j].y);
            v[6] += __uint_as_float(r1[j].z); v[7] += __uint_as_float(r1[j].w);
          }
          if (a.msum != nullptr) {
            v[0] += m0[j].x; v[1] += m0[j].y; v[2] += m0[j].z; v[3] += m0[j].w;
            v[4] += m1[j].x; v[5] += m1[j].y; v[6] += m1[j].z; v[7] += m1[j].w;
          }
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
            ow[k] = *reinterpret_cast<const uint32_t*>(&p);
            const float lo = __uint_as_float(ow[k] << 16), hi = __uint_as_float(ow[k] & 0xFFFF0000u);
            ss += lo * lo + hi * hi;
          }
          reinterpret_cast<uint4*>(a.out)[i] = o[j];
        }
        if (a.rstd != nullptr && base + j < TURNS4) {
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
          const int i0 = (tid & ~31) + (base + j) * THREADS;
          if ((tid & 31) == 0 && i0 < n8) rpart[i0 / (H / 8)][(i0 % (H / 8)) / 32] = ss;
        }
      }
    }
    __syncthreads();
    if (a.rstd != nullptr && tid < T) {
      float sum = 0.f;
#pragma unroll
      for (int c = 0; c < H / 8 / 32; c++) sum += rpart[tid][c];
      a.rstd[tid] = rsqrtf(sum / (float)H + a.eps);
    }
  } else if (status == ST_ADDED) {
    constexpr int TURNS = (MT * (H / 8) + THREADS - 1) / THREADS;
    const int n8 = (int)tag_rows(tag) * (H / 8);
    uint4 r0[TURNS], r1[TURNS], o[TURNS];
#pragma unroll
    for (int j = 0; j < TURNS; j++) {
      const int i = tid + j * THREADS;
      if (i < n8) {
        r0[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
        r1[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
        o[j] = reinterpret_cast<const uint4*>(a.out)[i];
      }
    }
#pragma unroll
    for (int j = 0; j < TURNS; j++) {
      const int i = tid + j * THREADS;
      if (i < n8) {
        const float rv[8] = {__uint_as_float(r0[j].x), __uint_as_float(r0[j].y), __uint_as_float(r0[j].z),
                             __uint_as_float(r0[j].w), __uint_as_float(r1[j].x), __uint_as_float(r1[j].y),
                             __uint_as_float(r1[j].z), __uint_as_float(r1[j].w)};
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o[j]);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const float lo = __uint_as_float(ow[k] << 16) + rv[2 * k];
          const float hi = __uint_as_float(ow[k] & 0xFFFF0000u) + rv[2 * k + 1];
          const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
          ow[k] = *reinterpret_cast<const uint32_t*>(&p);
        }
        reinterpret_cast<uint4*>(a.out)[i] = o[j];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {                      // the state block by atomics: the batch's blocks end in any order
    // D[jb] = max(this wait's end, D[jb - 1]) + this call's add + kChainGapNs (today's tag copy and launch between two
    // finishes), published once D[jb - 1] is (call jb + 1 waits on it)
    constexpr unsigned long long kChainGapNs = 4000;
    const unsigned long long tw = tw_s, add = globaltimer() - tw + kChainGapNs;
    unsigned long long dprev = 0;
    if (jb > 0)
      while ((dprev = ld_acquire_gpu_u64(ja.jdone + jb - 1)) == 0) {
      }
    st_release_gpu_u64(ja.jdone + jb, max(tw, dprev) + add);
    if (ja.jstatus != nullptr) ja.jstatus[jb] = status;
    atomicExch(&st->status, status);
    const unsigned long long idx = atomicAdd(&st->idx, 1ULL);
    if (status == ST_ADDED) atomicAdd(&st->n_added, 1ULL);
    else if (status == ST_ERROR) atomicAdd(&st->n_error, 1ULL);
    else if (status == ST_EMPTY) atomicAdd(&st->n_empty, 1ULL);
    else if (status == ST_DOWN) atomicAdd(&st->n_down, 1ULL);
    else {
      atomicAdd(&st->n_timeout, 1ULL);
      if (atomicExch(&st->late_tag, tag) != 0) atomicAdd(&st->n_lost, 1ULL);
      atomicExch(&st->late_idx, idx);
    }
    __threadfence();
    if (atomicAdd(ja.jcount, 1u) == (unsigned)(ja.nb - 1)) {   // the last CTA to end: no CTA reads these any more
      for (int j = 0; j < ja.nb; j++) ja.jdone[j] = 0ULL;
      ja.jcount[3] = 0u;
      ja.jcount[0] = 0u;
    }
  }
}

// ---- the joint finish by rows (K31_LS_JOINT_LEAN=1): band_finish_rows for a decode batch, in one launch ----
// CTA r is row r of the batch (the verify blocks' rows, one block after another): it waits for its own block's call and adds
// as band_finish_rows does, and the last CTA to end sends the batch's whole partial to the other station as one
// message (ls), whose rows are the batch's. A block's wait is bounded by (its place + 1) x timeout_ns from this kernel's
// start: the RTX serves the calls one after another. No RMS statistic (under the lockstep it would be of this
// station's part alone). Tickets: GbState pad[0], as band_finish_rows'.
template <bool LS>
__global__ void __launch_bounds__(RTHREADS, 3) band_finish_joint_rows(const JointArgs ja, const LsSend ls) {
  pdl_enter();
  __shared__ int st_s;
  constexpr int CLOSER = 32;
  const int tid = threadIdx.x, T = gridDim.x;
  int jb = 0, row = blockIdx.x;
  while (jb < ja.nb - 1 && row >= ja.blk[jb].T) row -= ja.blk[jb++].T;
  const FusedArgs& a = ja.blk[jb];
  const int i = row * RTHREADS + tid;
  GbState* st = a.st;
  const unsigned long long tag = ja.jtags[jb];
  uint8_t* res = a.seg + OFF_RES + (tag_seq(tag) % NSLOT) * RES_BYTES;
  unsigned long long lseq = 0, prev = 0;             // LS, the closer: the message's sequence, the rings so far
  uint4 o = reinterpret_cast<const uint4*>(a.out)[i];
  float4 m0 = make_float4(0.f, 0.f, 0.f, 0.f), m1 = m0;
  if (a.msum != nullptr) {
    m0 = reinterpret_cast<const float4*>(a.msum)[2 * i];
    m1 = reinterpret_cast<const float4*>(a.msum)[2 * i + 1];
  }
  if constexpr (LS) {
    if (tid == CLOSER) {
      lseq = (unsigned long long)ls.tag + *(const volatile unsigned long long*)ls.seq_ctr * 256ull;
      prev = *(const volatile unsigned long long*)ls.ringst;       // (only the last CTA of a batch moves it)
      if (blockIdx.x == 0) ls_message(ls, T, lseq, prev);
    }
  }
  if (tid == 0) {
    int status = (int)ST_EMPTY;                      // tag 0: the send had nothing to send
    if (tag != 0) {
      const unsigned long long t0 = globaltimer(), bound = a.timeout_ns * (unsigned long long)(jb + 1);
      bool looked = false;
      status = (int)ST_TIMEOUT;
      for (;;) {
        if (ld_acquire_sys_u64(res + RES_TAG) == tag) { status = (int)ST_ADDED; break; }
        if (!looked) {                               // no service kernel: nothing to wait for
          looked = true;
          if (ld_acquire_sys_u64(a.seg + OFF_STATE + STATE_RUNNING) == 0 && ld_acquire_sys_u64(res + RES_TAG) != tag) {
            status = (int)ST_DOWN;
            break;
          }
        }
        if (globaltimer() - t0 > bound) break;
      }
    }
    st_s = status;
  }
  __syncthreads();
  uint4 r0 = make_uint4(0, 0, 0, 0), r1 = r0;
  bool added = st_s == (int)ST_ADDED;
  if (added) {
    r0 = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
    r1 = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
    if (tid == 0) {
      const unsigned long long rs = ld_acquire_sys_u64(res + RES_STATUS);
      if (rs & RES_ERROR) st_s = (int)ST_ERROR;
      else if (rs & RES_EMPTY) st_s = (int)ST_EMPTY;
    }
    __syncthreads();
    added = st_s == (int)ST_ADDED;
  }
  float v[8];
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    v[2 * k] = __uint_as_float(ow[k] << 16);
    v[2 * k + 1] = __uint_as_float(ow[k] & 0xFFFF0000u);
  }
  if (added) {
    v[0] += __uint_as_float(r0.x); v[1] += __uint_as_float(r0.y); v[2] += __uint_as_float(r0.z); v[3] += __uint_as_float(r0.w);
    v[4] += __uint_as_float(r1.x); v[5] += __uint_as_float(r1.y); v[6] += __uint_as_float(r1.z); v[7] += __uint_as_float(r1.w);
  }
  if (a.msum != nullptr) {
    v[0] += m0.x; v[1] += m0.y; v[2] += m0.z; v[3] += m0.w;
    v[4] += m1.x; v[5] += m1.y; v[6] += m1.z; v[7] += m1.w;
  }
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
    ow[k] = *reinterpret_cast<const uint32_t*>(&p);
  }
  reinterpret_cast<uint4*>(a.out)[i] = o;
  if constexpr (LS) reinterpret_cast<uint4*>(ls.slot)[blockIdx.x * RTHREADS + tid] = o;
  if (tid == 0 && row == 0) ja.jstatus[jb] = (unsigned long long)st_s;     // the block's status, for the last CTA
  fence_sys();                                       // every thread: its values (CTA 0's closer: the message's rest too)
  __syncthreads();
  if (tid == CLOSER) {
    volatile unsigned* ticket = reinterpret_cast<volatile unsigned*>(&st->pad[0]);
    const unsigned now = atomicAdd(const_cast<unsigned*>(ticket), 1u) + 1u;
    if (now == (unsigned)T) {                        // the last row: the batch is complete
      fence_sys();                                   // the other CTAs' rows (fenced before their tickets) before the ring
      *ticket = 0u;
      if constexpr (LS) {
        ls_bell(ls, prev, (size_t)T * H * 2);        // duo_bell.seq; word mode (K31_LS_WORD): the ring's word instead
        ls.ringst[0] = prev + 1;
      }
      for (int j = 0; j < ja.nb; j++) {              // the counters, as the batch's finishes one after another
        const int status = (int)*(const volatile unsigned long long*)(ja.jstatus + j);
        st->status = (unsigned long long)status;
        if (status == (int)ST_ADDED) atomicAdd(&st->n_added, 1ULL);
        else if (status == (int)ST_ERROR) atomicAdd(&st->n_error, 1ULL);
        else if (status == (int)ST_EMPTY) atomicAdd(&st->n_empty, 1ULL);
        else if (status == (int)ST_DOWN) atomicAdd(&st->n_down, 1ULL);
        else {
          atomicAdd(&st->n_timeout, 1ULL);
          if (atomicExch(&st->late_tag, ja.jtags[j]) != 0) atomicAdd(&st->n_lost, 1ULL);
          st->late_idx = st->idx;
        }
        atomicAdd(&st->idx, 1ULL);
      }
    }
  }
}

// ---- 1.5, S1 (K31_BAND_QSEND=3): the send's plan before its wait, beside the quantization ----
// The plan reads only the router's ids and weights and the two maps; the rows need the latent down's output. So the
// first NPMAX threads plan before their griddepcontrol.wait (ids and weights through L2, ld.global.cg, so that the
// re-read below cannot come from this SM's L1), then wait, re-read the ids and weights and compare: all equal, the plan
// stands; otherwise they plan again from the re-read values (a block-wide decision; g_s1_replans counts them). Their
// barriers are named (bar 1, NPMAX threads). The other threads wait first and quantize the rows into shared memory in
// variant 1's layout meanwhile. Served flags and stats are written after the wait; then the header and the rows go out
// together (16-byte stores), the fence and the tag, as variant 1. The same plan, bytes and tag as band_qsend
// (tests/test_qsend.py, also with a PDL predecessor that writes the inputs after letting the send start).
__device__ unsigned int g_s1_replans;

__device__ __forceinline__ void s1_bar() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ int s1_bar_or(int v) {
  int r;
  asm volatile("{\n\t.reg .pred p, q;\n\tsetp.ne.s32 p, %1, 0;\n\tbar.red.or.pred q, 1, 128, p;\n\tselp.s32 %0, 1, 0, q;\n}"
               : "=r"(r) : "r"(v) : "memory");
  return r;
}
static_assert(NPMAX == 128, "S1's named barrier counts NPMAX threads");

struct S1Plan {
  int e[NPMAX], b[NPMAX], f[NPMAX], p[NPMAX];
  float w[NPMAX], sc[NPMAX], k[NPMAX];
  int kp[NPMAX];
  float pr[MT];
  int n_first;
};

// band_qsend_t's plan steps (and B1's prior_places) on the CTA's first NPMAX threads, named barriers
__device__ __forceinline__ void s1_plan(const FusedArgs& a, int NP, S1Plan& P) {
  const int tid = threadIdx.x;
  {
    int e = -1, b = -1;
    float w = 0.f;
    if (tid < NP) {
      e = __ldcg(a.ids + tid);
      w = __ldcg(a.w + tid);
      if (e >= 0 && e < 896 && a.row_map[e] < 0) b = a.band_map[e];
    }
    P.e[tid] = e; P.w[tid] = w; P.b[tid] = b >= 0 ? b : -1;
  }
  s1_bar();
  {
    int first = 0;
    float sc = -INFINITY;
    if (P.b[tid] >= 0) {
      first = 1;
      const int e = P.e[tid];
      for (int j = 0; j < NP; j++)
        if (P.b[j] >= 0 && P.e[j] == e) {
          if (j < tid) first = 0;
          sc = fmaxf(sc, P.w[j]);
        }
    }
    P.f[tid] = first; P.sc[tid] = sc;
  }
  s1_bar();
  {
    int pos = -1;
    if (P.b[tid] >= 0) {
      pos = 0;
      const float sc = P.sc[tid];
      const int e = P.e[tid];
      for (int j = 0; j < NP; j++)
        if (P.f[j] && (P.sc[j] > sc || (P.sc[j] == sc && P.e[j] < e))) pos++;
    }
    P.p[tid] = pos;
  }
  if (tid == 0) {
    int n = 0;
    for (int j = 0; j < NP; j++) n += P.f[j];
    P.n_first = n;
  }
  s1_bar();
  if (a.prior_on) {                    // prior_places with the named barrier
    const int cap = (a.flags >> 16) & 0xFF;
    const int ne = (cap > 0 && cap < NE) ? cap : NE;
    if (tid == 0) {
#pragma unroll
      for (int r = 0; r < MT; r++) P.pr[r] = a.prior[r];
    }
    s1_bar();
    P.k[tid] = bandprior::key(tid, NP, P.e, P.b, P.w, P.pr);
    s1_bar();
    P.kp[tid] = bandprior::kept(tid, NP, P.e, P.b, P.f, P.k, ne);
    s1_bar();
    if (P.b[tid] >= 0) P.p[tid] = bandprior::place(tid, NP, P.e, P.f, P.kp, P.sc, NPMAX);
    s1_bar();
  }
}

// ---- the plan by warps (K31_BAND_QSEND=4: the hint's kernel and the send) ----
// The same plan as the loops above (band_plan_hint, s1_plan: tests/test_band_prior.py and test_qsend.py compare every
// byte), in a fraction of the time. There each pick's thread scans the call's picks one after the other, up to six times,
// and a thread alone counts the stats: 16-21 us of every request's path to the RTX (L13a's trace). Here a warp holds one
// pick against all the others at once (32 per turn), only for the picks that have a band record; the distinct experts go
// into a list, and their places come from the list.
using bandplan::WPlan;
using bandplan::wplace;
static_assert(bandplan::NE == NE && bandplan::MT == MT && bandplan::NPMAX == NPMAX, "band_wplan.cuh's sizes");

// S1: the CTA's first NPMAX threads with the named barrier; else all of it
template <bool S1>
__device__ __forceinline__ void wplan(const FusedArgs& a, int NP, int ne, WPlan& P) {
  const int tid = threadIdx.x;
  const auto bar = [] {
    if constexpr (S1) s1_bar(); else __syncthreads();
  };
  if (tid < NPMAX) {
    int e = -1, b = -1;
    float w = 0.f;
    if (tid < NP) {
      e = __ldcg(a.ids + tid);
      w = __ldcg(a.w + tid);
      const bool in = e >= 0 && e < 896;
      const int i = in ? e : 0, r = a.row_map[i], s = a.band_map[i];      // (both loads in flight)
      if (in && r < 0 && s >= 0) b = s;
    }
    P.e[tid] = e; P.w[tid] = w; P.b[tid] = b; P.eb[tid] = b >= 0 ? e : -1;
  }
  if (tid == 0) {
    P.n = 0;
#pragma unroll
    for (int r = 0; r < MT; r++) P.pr[r] = a.prior[r];     // constant offsets into the argument block
  }
  bar();
  bandplan::plan<(S1 ? NPMAX : THREADS) / 32>(P, NP, ne, a.prior_on != 0, tid >> 5, bar);
}

// threads 0 .. NPMAX - 1: the served flags, and the counts into cnt_s[3] (zero before; shared memory)
__device__ __forceinline__ void wp_flags(const FusedArgs& a, int NP, int ne, const WPlan& P, int* cnt_s) {
  const int tid = threadIdx.x;
  const bool in = tid < NP;
  const bool band = in && P.b[tid] >= 0, sv = band && wplace(P, tid) < ne;
  if (in && a.served != nullptr) a.served[tid] = sv ? 1 : 0;
  if (a.stats != nullptr) {
    const int ns = __popc(__ballot_sync(0xffffffffu, sv)), nb = __popc(__ballot_sync(0xffffffffu, band));
    const int na = __popc(__ballot_sync(0xffffffffu, in && P.e[tid] >= 0));
    if ((tid & 31) == 0) {
      atomicAdd(&cnt_s[0], ns); atomicAdd(&cnt_s[1], nb - ns); atomicAdd(&cnt_s[2], na);
    }
  }
}

// band_plan_hint with the plan by warps
__global__ void __launch_bounds__(THREADS) band_plan_hint_w(const FusedArgs a) {
  pdl_enter();
  __shared__ WPlan P;
  __shared__ int hint_s[1 + NE], cnt_s[3];
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  const bool door = a.flags >> 24 & 1;                     // K31_BAND_HINT_DOOR
  const unsigned long long hs = door && tid < HINT2_WORDS ? *(const volatile unsigned long long*)&a.st->hint_seq + 1 : 0ull;
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  if (tid < 1 + NE) hint_s[tid] = 0;
  if (tid < 3) cnt_s[tid] = 0;
  wplan<false>(a, NP, ne, P);
  const int n_exp = min(P.n, ne);
  if (tid < P.n && P.lp[tid] < n_exp) hint_s[1 + P.lp[tid]] = P.lb[tid];
  if (tid == 0) hint_s[0] = n_exp;
  if (tid < NPMAX) wp_flags(a, NP, ne, P, cnt_s);
  __syncthreads();
  if (a.stats != nullptr && tid >= 256 && tid < 259) atomicAdd(a.stats + (tid - 256), cnt_s[tid - 256]);
  if (n_exp > 0) {                                         // uniform branch: n_exp is the same in every thread
    if (door) bandgb::hint_door(a.seg, a.st, hint_s, hs);
    else bandgb::hint_body(a.seg, a.st, hint_s);
  }
}

// the quantizing threads (NPMAX .. THREADS - 1): the call's rows as MXFP8 into rows_s, variant 1's layout
__device__ __forceinline__ void s1_quant(const FusedArgs& a, uint8_t* rows_s, int T) {
  const int tid = threadIdx.x;
  for (int blk = tid - NPMAX; blk < T * (H / 32); blk += THREADS - NPMAX) {   // band_qsend_t's quantization
    const int g = blk / (H / 32), b = blk % (H / 32);
    const uint4* xp = reinterpret_cast<const uint4*>(a.x + (size_t)g * H + b * 32);
    float v[32];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint4 u = xp[q];
      const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int r = 0; r < 4; r++) {
        v[q * 8 + 2 * r] = __uint_as_float(wd[r] << 16);
        v[q * 8 + 2 * r + 1] = __uint_as_float(wd[r] & 0xFFFF0000u);
      }
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
    const int code = max((int)((__float_as_uint(amax) + 0x1FFFFFu) >> 23) - 8, 0);
    const float inv = __uint_as_float((uint32_t)(254 - code) << 23);
    uint8_t* row = rows_s + (size_t)g * ROW_IN;
    const int k0 = b * 32, base = (k0 / 128) * 128 + ((k0 % 128) / 32) * 8;
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int c = 0; c < 4; c++) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
          word |= (uint32_t)__nv_cvt_float_to_fp8(v[16 * h + 4 * c + j] * inv, __NV_SATFINITE, __NV_E4M3) << (8 * j);
        *reinterpret_cast<uint32_t*>(row + base + 32 * c + 4 * h) = word;
      }
    row[H + b] = (uint8_t)code;
  }
}

// The call's plan and rows: plan threads plan, wait, check (and plan again on a change), write served / stats and the
// header (call_s); the others wait and quantize into rows_s. Ends with a CTA barrier after which every thread has passed
// its griddepcontrol.wait. Returns the call's experts (n_exp, 0: nothing to send).
__device__ __forceinline__ int s1_core(const FusedArgs& a, uint8_t* rows_s, int* call_s) {
  __shared__ S1Plan P;
  __shared__ int n_exp_s;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  if (tid < NPMAX) {
    s1_plan(a, NP, P);                 // before the wait: the inputs as this SM sees them now
    pdl_enter();
    int changed = 0;
    if (tid < NP)
      changed = __ldcg(a.ids + tid) != P.e[tid] || __float_as_int(__ldcg(a.w + tid)) != __float_as_int(P.w[tid]);
    if (s1_bar_or(changed)) {          // the predecessor wrote them after this plan read them: plan again
      if (tid == 0) atomicAdd(&g_s1_replans, 1u);
      s1_plan(a, NP, P);
    }
    const int cap = (a.flags >> 16) & 0xFF;
    const int ne = (cap > 0 && cap < NE) ? cap : NE;
    const int n_exp = min(P.n_first, ne);
    if (a.served != nullptr && tid < NP) a.served[tid] = (P.b[tid] >= 0 && P.p[tid] < ne) ? 1 : 0;
    if (tid == 0 && a.stats != nullptr) {
      int served = 0, past = 0, all = 0;
      for (int j = 0; j < NP; j++) {
        all += P.e[j] >= 0;
        if (P.b[j] >= 0) { if (P.p[j] < ne) served++; else past++; }
      }
      atomicAdd(a.stats + 0, served); atomicAdd(a.stats + 1, past); atomicAdd(a.stats + 2, all);
    }
    call_s[tid] = 0;
    if (tid + NPMAX < CALL_INTS) call_s[tid + NPMAX] = 0;
    s1_bar();
    if (tid == 0) {
      n_exp_s = n_exp;
      call_s[0] = n_exp; call_s[1] = T; call_s[2] = a.flags & 0xFFFF; call_s[3] = a.sf_min;
      call_s[4] = __float_as_int(a.alpha); call_s[5] = __float_as_int(a.beta);
    }
    if (tid < NP && P.b[tid] >= 0 && P.p[tid] < ne) {   // unused slots stay 0: the service checks all 16
      const int p = P.p[tid];
      if (P.f[tid]) call_s[8 + p] = P.b[tid];
      call_s[8 + NE + p * MT + tid / 16] = __float_as_int(P.w[tid]);
    }
  } else {
    pdl_enter();
    s1_quant(a, rows_s, T);
  }
  __syncthreads();
  return n_exp_s;
}

// s1_core with the plan by warps: the header is made before the wait too, and made again only when the inputs changed
__device__ __forceinline__ void w_header(const FusedArgs& a, int NP, int ne, const WPlan& P, int* call_s) {
  const int tid = threadIdx.x;
  call_s[tid] = 0;
  if (tid + NPMAX < CALL_INTS) call_s[tid + NPMAX] = 0;
  s1_bar();
  if (tid == 0) {
    call_s[0] = min(P.n, ne); call_s[1] = NP / 16; call_s[2] = a.flags & 0xFFFF; call_s[3] = a.sf_min;
    call_s[4] = __float_as_int(a.alpha); call_s[5] = __float_as_int(a.beta);
  }
  if (tid < NP) {                      // unused slots stay 0: the service checks all 16
    const int p = wplace(P, tid);
    if (p >= 0 && p < ne) {
      if (P.first[tid] == tid) call_s[8 + p] = P.b[tid];
      call_s[8 + NE + p * MT + tid / 16] = __float_as_int(P.w[tid]);
    }
  }
}

// The routing front's word (k31front.cu, K31_BAND_SEND_AUX): the call's picks are out once it holds the sequence
// tag + 256 x *seq_ctr (the lockstep's forward counter)
struct FrontWait {
  const unsigned long long* word;
  const unsigned long long* seq_ctr;
  unsigned long long tag;
  const unsigned long long* xword;      // K31_HQ: the latent rows are out once this word holds the sequence too (null:
                                        // after griddepcontrol.wait)
  unsigned long long* stamps;           // K31_LS_STAMPS: the call's phase-stamp row (lockstep.py PCOLS), or null. The send's
                                        // points, GB300 timer: [24] the front's word seen, [25] the plan's side done (the
                                        // header made), [26] the latent rows' word seen, [27] the two sides joined, [28] the
                                        // header and rows stored and fenced, [29] the tag published
  unsigned long long stamp_mask;        // stamps only on forwards with (forward & mask) == 0 (0: every forward)
  const unsigned long long* rword;      // K31_FRONT_EARLY: word is the front's early word (the picks are out after its step
                                        // 3a) and this its own word (the picks' rows are out after step 4, the same
                                        // sequence): the plan goes from word; the cut picks' rows (SendMean.rows) are read
                                        // after the tag, once rword holds the sequence. null: word is the front's word
  unsigned long long rflags;            // bit 0, K31_BAND_ROWS_EARLY (1.10 items M1 + M3): the quantizing threads store
                                        // the rows into the request slot, fence them and announce them (DOOR_ROWS) as
                                        // soon as they are made; the plan's side then stores the work list alone, its
                                        // pad0 carrying the announcement's key (band_mailbox.h rows_key)
};
static_assert(sizeof(FrontWait) == 64, "FrontWait: k31_engine/band.py _FrontWait has the same 64 bytes");

// whether this call's send stamps its points (a latched forward of a stamped run): read once by each stamping thread
__device__ __forceinline__ bool fw_stamp(const FrontWait& fw) {
  return fw.stamps != nullptr &&
         (fw.stamp_mask == 0ull || (*(const volatile unsigned long long*)fw.seq_ctr & fw.stamp_mask) == 0ull);
}
constexpr unsigned long long FRONT_NS = 20000000ull;     // a front that never comes (20 ms): the call sends nothing

// K31_FIN_WORD: the send also makes the call's cut picks' mean sum (defer.cut_mean_pre's: the picks of an expert with no
// row here that the band does not serve), behind its door, so that no kernel of its own stands before the finish
struct SendMean {
  const int* rows;                     // [T][16] the picks' rows (the front's; -1: none)
  const uint16_t* mean;                // [896][H] bf16: each expert's mean output, or null: no mean sum
  float* msum;                         // [T][H] float32: the sum
};
static_assert(sizeof(SendMean) == 24, "SendMean: k31_engine/band.py _SendMean has the same 24 bytes");

__device__ __forceinline__ bool front_poll(const unsigned long long* word, const FrontWait& fw) {
  const unsigned long long seq = fw.tag + 256ull * *(const volatile unsigned long long*)fw.seq_ctr;
  const unsigned long long t0 = globaltimer();
  while (ld_acquire_gpu_u64(word) != seq)
    if (globaltimer() - t0 > FRONT_NS) return false;
  return true;
}

// K31_BAND_ROWS_EARLY (fw.rflags bit 0; 1.10 item M1): the quantizing threads put the rows straight into the request slot
// the call will have (the last send's seq + 1), fence them and announce them in the doorbell line (DOOR_ROWS: the tag the
// call will have, the forward counter's low 16 bits << 48) while the plan's side still plans; the RTX can copy them
// before the tag (M3). A call that then sends nothing leaves them unused (the next call takes its seq and announces its
// own). okx: the latent rows' word came (tid NPMAX's own value: only it announces)
static_assert(ROW_IN % 16 == 0, "rows in 16-byte stores");
__device__ __forceinline__ void s1_rows_early(const FusedArgs& a, const FrontWait& fw, const uint8_t* rows_s, int T,
                                              int okx) {
  const int tid = threadIdx.x;
  asm volatile("bar.sync 2, 384;" ::: "memory");     // every quantizing thread's rows are in rows_s
  const unsigned long long seq = a.st->seq + 1;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  const int n16 = T * (ROW_IN / 16);
  const uint4* src = reinterpret_cast<const uint4*>(rows_s);
  uint4* dst = reinterpret_cast<uint4*>(rq + REQ_ROWS);
  for (int i = tid - NPMAX; i < n16; i += THREADS - NPMAX) dst[i] = src[i];
  fence_sys();
  asm volatile("bar.sync 2, 384;" ::: "memory");     // every row stored and fenced
  if (tid == NPMAX && okx) {
    const unsigned long long fwd = *(const volatile unsigned long long*)fw.seq_ctr;
    const unsigned long long tg = make_tag(seq, (uint32_t)a.layer, (uint32_t)T) & ROWS_TAG_MASK;   // (seq's low 32 bits)
    st_release_sys_u64(a.seg + OFF_DOOR + DOOR_ROWS, ((fwd & 0xFFFFull) << 48) | tg);
    if (fw_stamp(fw)) fw.stamps[14] = globaltimer();
  }
}

// K31_BAND_ROWS_EARLY: the work list alone into the request slot (the rows are there, fenced: s1_rows_early)
__device__ __forceinline__ void s1_out_list(uint8_t* rq, const int* call_s) {
  const int tid = threadIdx.x;
  if (tid < CALL_BYTES / 16) {
    reinterpret_cast<uint4*>(rq + REQ_CALL)[tid] = reinterpret_cast<const uint4*>(call_s)[tid];
    fence_sys();
  }
  __syncthreads();
}

// s1w_core behind the front's word: the kernel is the latent down's programmatic dependent, so it holds its SM before
// MegaMoE takes them all; the plan's threads wait for the picks (nothing else orders this kernel behind the front),
// the others for the latent rows. 0 (nothing to send) also when the word never came. stp (thread 0): this call stamps
// its points (fw.stamps; [24] - [26] here, the rest in band_qsend_s1f)
__device__ __forceinline__ int s1f_core(const FusedArgs& a, const FrontWait& fw, const SendMean& sm, uint8_t* rows_s,
                                        int* call_s, int* cut_s, float* cw_s, int& stp) {
  __shared__ WPlan P;
  __shared__ int cnt_s[3], ok_s, okx_s;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  if (tid < NPMAX) {
    if (tid == 0) {
      ok_s = front_poll(fw.word, fw);
      stp = fw_stamp(fw) ? 1 : 0;
      if (stp) fw.stamps[24] = globaltimer();
    }
    s1_bar();
    if (ok_s) {
      wplan<true>(a, NP, ne, P);
      w_header(a, NP, ne, P, call_s);
      if (tid == 0 && (fw.rflags & 1ull) != 0ull)     // (K31_BAND_ROWS_EARLY: the key of the rows' announcement)
        call_s[6] = rows_key(*(const volatile unsigned long long*)fw.seq_ctr);
      if (a.served != nullptr || a.stats != nullptr) {
        if (tid < 3) cnt_s[tid] = 0;
        s1_bar();
        wp_flags(a, NP, ne, P, cnt_s);
        s1_bar();
        if (a.stats != nullptr && tid < 3) atomicAdd(a.stats + tid, cnt_s[tid]);
      }
    } else if (tid == 0) {
      P.n = 0;
    }
    if (sm.mean != nullptr) {
      const int e = ok_s && tid < NP ? P.e[tid] : -1;
      // (K31_FRONT_EARLY: the rows may not be out yet; band_qsend_s1f drops the picks with a row after the tag)
      const bool cut = e >= 0 && e < 896 && (fw.rword != nullptr || __ldcg(sm.rows + tid) < 0) &&
                       !(P.b[tid] >= 0 && wplace(P, tid) < ne);
      cut_s[tid] = cut ? e : -1;
      cw_s[tid] = P.w[tid];
    }
    if (fw.xword == nullptr) pdl_enter();
    if (tid == 0 && stp) fw.stamps[25] = globaltimer();
  } else {
    if (fw.xword != nullptr) {
      if (tid == NPMAX) {
        okx_s = front_poll(fw.xword, fw);
        if (fw_stamp(fw)) fw.stamps[26] = globaltimer();
      }
      static_assert(THREADS - NPMAX == 384, "the quantizing threads' barrier");
      asm volatile("bar.sync 2, 384;" ::: "memory");
    } else {
      if (tid == NPMAX) okx_s = 1;
      pdl_enter();
    }
    s1_quant(a, rows_s, T);
    if ((fw.rflags & 1ull) != 0ull) s1_rows_early(a, fw, rows_s, T, okx_s);   // (K31_BAND_ROWS_EARLY, M1)
  }
  __syncthreads();
  return okx_s ? min(P.n, ne) : 0;
}

__device__ __forceinline__ int s1w_core(const FusedArgs& a, uint8_t* rows_s, int* call_s) {
  __shared__ WPlan P;
  __shared__ int cnt_s[3];
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  if (tid < NPMAX) {
    wplan<true>(a, NP, ne, P);         // before the wait: the inputs as L2 has them now
    w_header(a, NP, ne, P, call_s);
    pdl_enter();
    int changed = 0;
    if (tid < NP)
      changed = __ldcg(a.ids + tid) != P.e[tid] || __float_as_int(__ldcg(a.w + tid)) != __float_as_int(P.w[tid]);
    if (s1_bar_or(changed)) {          // the predecessor wrote them after this plan read them: plan again
      if (tid == 0) atomicAdd(&g_s1_replans, 1u);
      wplan<true>(a, NP, ne, P);
      w_header(a, NP, ne, P, call_s);
    }
    if (a.served != nullptr || a.stats != nullptr) {
      if (tid < 3) cnt_s[tid] = 0;
      s1_bar();
      wp_flags(a, NP, ne, P, cnt_s);
      s1_bar();
      if (a.stats != nullptr && tid < 3) atomicAdd(a.stats + tid, cnt_s[tid]);
    }
  } else {
    pdl_enter();
    s1_quant(a, rows_s, T);
  }
  __syncthreads();
  return min(P.n, ne);
}

// The header and the rows into request slot rq (16-byte stores by every thread), then the system fence (variant 1)
__device__ __forceinline__ void s1_out(uint8_t* rq, const uint8_t* rows_s, const int* call_s, int T) {
  const int tid = threadIdx.x;
  if (tid < CALL_BYTES / 16)
    reinterpret_cast<uint4*>(rq + REQ_CALL)[tid] = reinterpret_cast<const uint4*>(call_s)[tid];
  const int n16 = T * (ROW_IN / 16);
  const uint4* src = reinterpret_cast<const uint4*>(rows_s);
  uint4* dst = reinterpret_cast<uint4*>(rq + REQ_ROWS);
  for (int i = tid; i < n16; i += THREADS) dst[i] = src[i];
  fence_sys();
  __syncthreads();
}

__global__ void __launch_bounds__(THREADS) band_qsend_s1(const FusedArgs a) {
  __shared__ __align__(128) uint8_t rows_s[MT * ROW_IN];
  __shared__ __align__(16) int call_s[CALL_INTS];
  const int T = min(max(a.T, 1), MT);
  const int n_exp = s1_core(a, rows_s, call_s);
  if (n_exp == 0) {                    // nothing goes out; the finish sees tag 0 (status empty)
    if (threadIdx.x == 0) a.st->tag = 0;
    return;
  }
  const unsigned long long seq = a.st->seq + 1;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  s1_out(rq, rows_s, call_s, T);
  if (threadIdx.x == 0) {
    const unsigned long long tag = make_tag(seq, (uint32_t)a.layer, (uint32_t)T);
    st_release_sys_u64(a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT), tag);
    a.st->seq = seq; a.st->tag = tag; a.st->t_pub = globaltimer();
  }
}

// K31_BAND_QSEND=4: band_qsend_s1 with the plan by warps
__global__ void __launch_bounds__(THREADS) band_qsend_s1w(const FusedArgs a) {
  __shared__ __align__(128) uint8_t rows_s[MT * ROW_IN];
  __shared__ __align__(16) int call_s[CALL_INTS];
  const int T = min(max(a.T, 1), MT);
  const int n_exp = s1w_core(a, rows_s, call_s);
  if (n_exp == 0) {                    // nothing goes out; the finish sees tag 0 (status empty)
    if (threadIdx.x == 0) a.st->tag = 0;
    return;
  }
  const unsigned long long seq = a.st->seq + 1;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  s1_out(rq, rows_s, call_s, T);
  if (threadIdx.x == 0) {
    const unsigned long long tag = make_tag(seq, (uint32_t)a.layer, (uint32_t)T);
    st_release_sys_u64(a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT), tag);
    a.st->seq = seq; a.st->tag = tag; a.st->t_pub = globaltimer();
  }
}

// K31_BAND_SEND_AUX: band_qsend_s1w launched behind the latent down, its picks by the front's word
__global__ void __launch_bounds__(THREADS) band_qsend_s1f(const FusedArgs a, const FrontWait fw, const SendMean sm) {
  __shared__ __align__(128) uint8_t rows_s[MT * ROW_IN];
  __shared__ __align__(16) int call_s[CALL_INTS];
  __shared__ int cut_s[NPMAX];
  __shared__ float cw_s[NPMAX];
  __shared__ int okr_s;                // (K31_FRONT_EARLY: the front's own word came)
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT);
  int stp = 0;                         // (thread 0: this call stamps its points)
  const int n_exp = s1f_core(a, fw, sm, rows_s, call_s, cut_s, cw_s, stp);
  if (tid == 0 && stp) fw.stamps[27] = globaltimer();
  unsigned long long tag = 0;
  if (n_exp != 0) {
    const unsigned long long seq = a.st->seq + 1;
    uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
    if ((fw.rflags & 1ull) != 0ull) s1_out_list(rq, call_s);      // (K31_BAND_ROWS_EARLY: the rows are there already)
    else s1_out(rq, rows_s, call_s, T);
    if (tid == 0) {
      if (stp) fw.stamps[28] = globaltimer();
      tag = make_tag(seq, (uint32_t)a.layer, (uint32_t)T);
      st_release_sys_u64(a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT), tag);
      const unsigned long long tp = globaltimer();
      a.st->seq = seq; a.st->tag = tag; a.st->t_pub = tp;
      if (stp) fw.stamps[29] = tp;
    }
  } else if (tid == 0) {               // nothing goes out; the finish sees tag 0 (status empty)
    a.st->tag = 0;
    if (stp) fw.stamps[28] = fw.stamps[29] = 0ull;
  }
  if (sm.mean != nullptr && fw.rword != nullptr) {   // K31_FRONT_EARLY: the picks' rows, once the front's own word is out
    if (tid == 0) okr_s = front_poll(fw.rword, fw);
    __syncthreads();
    if (tid < NPMAX && cut_s[tid] >= 0 && (!okr_s || __ldcg(sm.rows + tid) >= 0)) cut_s[tid] = -1;
    __syncthreads();
  }
  if (sm.mean != nullptr) {
#pragma unroll 1
    for (int i = tid; i < T * MVT; i += THREADS) {
      const int row = i / MVT;
      float ms[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      mean_group(cut_s + 16 * row, cw_s + 16 * row, sm.mean, i - row * MVT, ms);
      reinterpret_cast<float4*>(sm.msum)[2 * i] = make_float4(ms[0], ms[1], ms[2], ms[3]);
      reinterpret_cast<float4*>(sm.msum)[2 * i + 1] = make_float4(ms[4], ms[5], ms[6], ms[7]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    __threadfence();
    send_word_set(a.st, tag, fw.tag + 256ull * *(const volatile unsigned long long*)fw.seq_ctr);
  }
}

// J + S1: the joint send's CTA j as band_qsend_s1 (its call by the entry ticket, before the wait; seq0 after it)
__global__ void __launch_bounds__(THREADS) band_qsend_joint_s1(const JointArgs ja) {
  __shared__ __align__(128) uint8_t rows_s[MT * ROW_IN];
  __shared__ __align__(16) int call_s[CALL_INTS];
  __shared__ int jb_s;
  if (threadIdx.x == 0) jb_s = (int)atomicAdd(ja.jcount + 1, 1u);   // the layer's own words: no predecessor writes them
  __syncthreads();
  const int jb = jb_s;
  const FusedArgs& a = ja.blk[jb];
  const int T = min(max(a.T, 1), MT);
  const int n_exp = s1_core(a, rows_s, call_s);
  const unsigned long long seq0 = ja.blk[0].st->seq;   // after every thread's wait (s1_core's last barrier)
  __syncthreads();                     // every thread has read it before thread 0's end can move it
  if (n_exp == 0) {
    if (threadIdx.x == 0) joint_send_end(ja, jb, seq0, nullptr, 0);
    return;
  }
  const unsigned long long seq = seq0 + 1 + (unsigned long long)jb;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  s1_out(rq, rows_s, call_s, T);
  if (threadIdx.x == 0)
    joint_send_end(ja, jb, seq0, a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT), make_tag(seq, (uint32_t)a.layer, (uint32_t)T));
}

// K31_BAND_QSEND_J=4: the joint send with the plan by warps
__global__ void __launch_bounds__(THREADS) band_qsend_joint_s1w(const JointArgs ja) {
  __shared__ __align__(128) uint8_t rows_s[MT * ROW_IN];
  __shared__ __align__(16) int call_s[CALL_INTS];
  __shared__ int jb_s;
  if (threadIdx.x == 0) jb_s = (int)atomicAdd(ja.jcount + 1, 1u);   // the layer's own words: no predecessor writes them
  __syncthreads();
  const int jb = jb_s;
  const FusedArgs& a = ja.blk[jb];
  const int T = min(max(a.T, 1), MT);
  const int n_exp = s1w_core(a, rows_s, call_s);
  const unsigned long long seq0 = ja.blk[0].st->seq;   // after every thread's wait (s1w_core's last barrier)
  __syncthreads();                     // every thread has read it before thread 0's end can move it
  if (n_exp == 0) {
    if (threadIdx.x == 0) joint_send_end(ja, jb, seq0, nullptr, 0);
    return;
  }
  const unsigned long long seq = seq0 + 1 + (unsigned long long)jb;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  s1_out(rq, rows_s, call_s, T);
  if (threadIdx.x == 0)
    joint_send_end(ja, jb, seq0, a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT), make_tag(seq, (uint32_t)a.layer, (uint32_t)T));
}

// K31_BAND_HINT_J=1: one hint for a whole decode batch of several requests: the records of up to HINT_MAX of the experts
// its rows pick on the band, the heaviest first. A hint only: the calls' own plans come with their sends.
struct HintJoint {
  uint8_t* seg;
  GbState* st;
  const int* ids;                      // [T][16] int32, after the owner mask
  const float* w;                      // [T][16] float32
  const int* row_map;
  const int* band_map;
  int T;                               // the batch's rows (up to 32)
};
__global__ void __launch_bounds__(THREADS) band_hint_joint(const HintJoint a) {
  pdl_enter();
  constexpr int NX = 896, NL = 128;
  __shared__ float acc[NX];            // per expert: its picks' weights
  __shared__ int slot_s[NX];
  __shared__ float lw[NL];             // the experts picked, in any order
  __shared__ int lb[NL], n_s, hint_s[1 + HINT_MAX];
  const int tid = threadIdx.x, NP = min(max(a.T, 0), THREADS / 16) * 16;
  for (int i = tid; i < NX; i += THREADS) acc[i] = 0.f;
  if (tid <= HINT_MAX) hint_s[tid] = 0;
  if (tid == 0) n_s = 0;
  __syncthreads();
  if (tid < NP) {
    const int e = a.ids[tid];
    const float w = a.w[tid];
    if (e >= 0 && e < NX) {
      const int r = a.row_map[e], s = a.band_map[e];
      if (r < 0 && s >= 0) {
        slot_s[e] = s;                 // (the same value whoever writes it)
        atomicAdd(&acc[e], fmaxf(w, 0.f) + 1e-6f);
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < NX; i += THREADS) {
    if (acc[i] > 0.f) {
      const int k = atomicAdd(&n_s, 1);
      if (k < NL) { lw[k] = acc[i]; lb[k] = slot_s[i]; }
    }
  }
  __syncthreads();
  const int n = min(n_s, NL);
  if (tid < n) {
    int rank = 0;
    for (int j = 0; j < n; j++) rank += lw[j] > lw[tid] || (lw[j] == lw[tid] && j < tid);
    if (rank < HINT_MAX) hint_s[1 + rank] = lb[tid];
  }
  __syncthreads();
  if (tid == 0) hint_s[0] = min(n, HINT_MAX);
  __syncthreads();
  if (n > 0) hint_body(a.seg, a.st, hint_s);       // (the same n in every thread)
}

// Test-only (tests/test_qsend.py, test_band_joint.py): a PDL predecessor that lets its dependents start at once, then
// waits delay_ns and copies n bytes from src to dst, so a send launched after it plans from what dst held before.
__global__ void s1_test_writer(uint8_t* dst, const uint8_t* src, unsigned long long n, unsigned long long delay_ns) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const unsigned long long t0 = globaltimer();
  while (globaltimer() - t0 < delay_ns) {
  }
  for (unsigned long long i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

int g_pdl = 1;

// One CTA of THREADS, with programmatic stream serialization unless rtxband_fused_pdl(0) turned it off.
int launch_pdl(void (*kernel)(const FusedArgs), const FusedArgs& args, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = g_pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args);
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

// The joint kernels: nb CTAs of THREADS, PDL as launch_pdl's
int launch_joint(void (*kernel)(const JointArgs), const JointArgs& args, cudaStream_t stream) {
  if (args.nb < 1 || args.nb > JMAX) return -1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(args.nb); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = g_pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args);
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

}  // namespace

extern "C" {

struct RtxBandFused {
  void* seg; void* st;
  const void* ids; const void* w; const void* row_map; const void* band_map;
  const void* x; void* out; void* stats;
  int T, layer, flags, sf_min;
  float alpha, beta;
  unsigned long long timeout_ns;
  void* served;
  const void* msum; void* rstd; float eps;
  float prior[MT]; int prior_on;
};
static_assert(sizeof(RtxBandFused) == sizeof(FusedArgs), "argument block");
static_assert(sizeof(FusedArgs) == 168, "argument block: k31_engine/band.py _Fused has the same 168 bytes");

void rtxband_fused_pdl(int on) { g_pdl = on; }

// K31_CARVEOUT: the share (%) of an SM's 256 KB that these kernels ask to have as shared memory; 100 for all who should
// share SMs: a block joins an SM only if the split that the SM has suits its kernel (a unit, 12-11)
int rtxband_fused_carveout(int pct) {
  cudaError_t e = cudaSuccess;
  auto set = [&](auto kfn) {
    const cudaError_t r = cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    if (e == cudaSuccess) e = r;
  };
  set(band_plan_hint); set(band_plan_hint_w);
  set(band_qsend); set(band_qsend_v1); set(band_qsend_v2); set(band_qsend_s1); set(band_qsend_s1w); set(band_qsend_s1f);
  set(band_finish_bf16); set(band_finish_ls); set(band_finish_rows<false>); set(band_finish_rows<true>); set(band_finish_mean);
  set(band_finish_parts);
  set(band_qsend_joint_s1); set(band_finish_joint);
  return (int)e;
}

// B1 (K31_BAND_PRIOR): this build reads prior / prior_on (older builds ignore the fields past eps)
int rtxband_fused_prior(void) { return 1; }

int rtxband_fused_hint(const RtxBandFused* a, void* stream) {
  return launch_pdl(band_plan_hint, *reinterpret_cast<const FusedArgs*>(a), (cudaStream_t)stream);
}

int rtxband_fused_qsend(const RtxBandFused* a, void* stream) {
  return launch_pdl(band_qsend, *reinterpret_cast<const FusedArgs*>(a), (cudaStream_t)stream);
}

// K31_BAND_QSEND (1.5): the send in variant 0 (band_qsend), 1 or 2 (rows through shared memory; band_qsend_t)
int rtxband_fused_qsend_v(const RtxBandFused* a, void* stream, int variant) {
  const FusedArgs& f = *reinterpret_cast<const FusedArgs*>(a);
  if (variant == 1) return launch_pdl(band_qsend_v1, f, (cudaStream_t)stream);
  if (variant == 2) return launch_pdl(band_qsend_v2, f, (cudaStream_t)stream);
  if (variant == 3) return launch_pdl(band_qsend_s1, f, (cudaStream_t)stream);
  if (variant == 4) return launch_pdl(band_qsend_s1w, f, (cudaStream_t)stream);
  return launch_pdl(band_qsend, f, (cudaStream_t)stream);
}

// K31_BAND_SEND_AUX: variant 4 waiting for the routing front's word (fw: a FrontWait); sm: a SendMean or null. It leaves
// its completion in the 16 bytes behind the state block (send_word_set), for the finish by rows with flags bit 2
int rtxband_fused_send_word(void) { return (int)sizeof(SendMean); }

// the size of the FrontWait this build reads (64 since K31_BAND_ROWS_EARLY, 56 since K31_FRONT_EARLY, 48 since the send's stamps 12-17, 32 before: band.py checks it)
int rtxband_fused_front_wait_bytes(void) { return (int)sizeof(FrontWait); }
// K31_FRONT_EARLY: where FrontWait.rword lies (band.py _FrontWait.rword.offset; tests/test_front_early_cpu.py)
int rtxband_fused_front_rword_offset(void) { return (int)offsetof(FrontWait, rword); }
// K31_BAND_ROWS_EARLY: where FrontWait.rflags lies, and the doorbell word of the rows (tests/test_rows_early_cpu.py)
int rtxband_fused_front_rflags_offset(void) { return (int)offsetof(FrontWait, rflags); }
int rtxband_fused_door_rows(void) { return (int)DOOR_ROWS; }

int rtxband_fused_qsend_fm(const RtxBandFused* a, const void* fw, const void* sm, void* stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = 0; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = g_pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, band_qsend_s1f, *reinterpret_cast<const FusedArgs*>(a),
                                           *reinterpret_cast<const FrontWait*>(fw),
                                           sm != nullptr ? *reinterpret_cast<const SendMean*>(sm) : SendMean{});
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

int rtxband_fused_qsend_f(const RtxBandFused* a, const void* fw, void* stream) {
  return rtxband_fused_qsend_fm(a, fw, nullptr, stream);
}

// K31_BAND_QSEND=4: this build has the plan by warps (variant 4 and its hint kernel)
int rtxband_fused_wplan(void) { return 4; }

// K31_BAND_HINT_DOOR: this build's hint kernel of variant 4 takes flags bit 24 (bandgb::hint_door)
int rtxband_fused_hint_door(void) { return 24; }

int rtxband_fused_hint_w(const RtxBandFused* a, void* stream) {
  return launch_pdl(band_plan_hint_w, *reinterpret_cast<const FusedArgs*>(a), (cudaStream_t)stream);
}

// 1.5, S1: this build has variant 3 (band_qsend_s1 / band_qsend_joint_s1)
int rtxband_fused_s1(void) { return 3; }

// S1 tests: the plans made again after the wait (a predecessor changed the ids or weights), read and cleared
unsigned int rtxband_fused_s1_replans(void) {
  unsigned int v = 0, z = 0;
  if (cudaDeviceSynchronize() != cudaSuccess) return 0xFFFFFFFFu;
  if (cudaMemcpyFromSymbol(&v, g_s1_replans, sizeof(v)) != cudaSuccess) return 0xFFFFFFFFu;
  cudaMemcpyToSymbol(g_s1_replans, &z, sizeof(z));
  return v;
}

// S1 tests: s1_test_writer on one CTA of 512 threads (a plain launch: it is the send's PDL predecessor)
int rtxband_fused_test_writer(void* dst, const void* src, unsigned long long n, unsigned long long delay_ns, void* stream) {
  s1_test_writer<<<1, 512, 0, (cudaStream_t)stream>>>((uint8_t*)dst, (const uint8_t*)src, n, delay_ns);
  return (int)cudaGetLastError();
}

#ifdef K31_QSEND_STAMPS
// test-only builds: copies the stamps ([3][ring][points] uint64, GB300 timer ns; 0 = point not reached) to host and
// clears them; ring and points get the sizes
int rtxband_fused_stamps(void* host, int* ring, int* pts) {
  static unsigned long long zero[3][QS_RING][QS_PTS];
  const unsigned int zn[3] = {0, 0, 0};
  *ring = QS_RING; *pts = QS_PTS;
  cudaError_t e = cudaDeviceSynchronize();
  if (e == cudaSuccess) e = cudaMemcpyFromSymbol(host, g_qs_stamps, sizeof(zero));
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_qs_stamps, zero, sizeof(zero));
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_qs_next, zn, sizeof(zn));
  return (int)e;
}
#endif

int rtxband_fused_finish(const RtxBandFused* a, void* stream) {
  return launch_pdl(band_finish_bf16, *reinterpret_cast<const FusedArgs*>(a), (cudaStream_t)stream);
}

// Lean X2 (K31_LS_LEAN): the finish that also sends the call's partial (LsSend: k31_engine/lockstep.py _LsSend)
int rtxband_fused_ls(void) { return (int)sizeof(LsSend); }

int rtxband_fused_finish_ls(const RtxBandFused* a, const void* ls, void* stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = 0; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = g_pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, band_finish_ls, *reinterpret_cast<const FusedArgs*>(a),
                                           *reinterpret_cast<const LsSend*>(ls));
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

// K31_BAND_FIN_ROWS=1: the finish with one CTA per row (band_finish_rows); ls: the lockstep's send (LsSend) or null
int rtxband_fused_finish_rows(const RtxBandFused* a, const void* ls, void* stream) {
  const FusedArgs& f = *reinterpret_cast<const FusedArgs*>(a);
  if (f.T < 1 || f.T > MT) return -1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(f.T); cfg.blockDim = dim3(RTHREADS); cfg.dynamicSmemBytes = 0; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = g_pdl ? 1 : 0;
  const cudaError_t e = ls != nullptr
      ? cudaLaunchKernelEx(&cfg, band_finish_rows<true>, f, *reinterpret_cast<const LsSend*>(ls))
      : cudaLaunchKernelEx(&cfg, band_finish_rows<false>, f, LsSend{});
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

// K31_FIN_PARTS=1: a lean call's finish in two CTAs a row, a flag per CTA for the proxy (band_finish_parts)
int rtxband_fused_finish_parts(const RtxBandFused* a, const void* ls, void* stream) {
  const FusedArgs& f = *reinterpret_cast<const FusedArgs*>(a);
  if (f.T < 1 || f.T > MT || ls == nullptr || f.rstd != nullptr) return -1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(f.T * FPARTS); cfg.blockDim = dim3(FTHREADS); cfg.dynamicSmemBytes = 0; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = g_pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, band_finish_parts, f, *reinterpret_cast<const LsSend*>(ls));
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

// K31_FIN_MEAN=1: the finish by rows that sends and makes the cut picks' mean sum itself (band_finish_mean; mean: FinMean)
int rtxband_fused_finish_mean(const RtxBandFused* a, const void* ls, const void* mean, void* stream) {
  const FusedArgs& f = *reinterpret_cast<const FusedArgs*>(a);
  if (f.T < 1 || f.T > MT || ls == nullptr || mean == nullptr || f.rstd != nullptr) return -1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(f.T); cfg.blockDim = dim3(MTHREADS); cfg.dynamicSmemBytes = 0; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = g_pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, band_finish_mean, f, *reinterpret_cast<const LsSend*>(ls),
                                           *reinterpret_cast<const FinMean*>(mean));
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

// the registers per thread and shared memory of band_finish_rows<true>, and how many of its CTAs fit an SM (tests)
int rtxband_fused_finish_rows_attrs(int* out) {
  cudaFuncAttributes fa;
  cudaError_t e = cudaFuncGetAttributes(&fa, band_finish_rows<true>);
  if (e != cudaSuccess) return (int)e;
  int n = 0;
  e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, band_finish_rows<true>, RTHREADS, 0);
  out[0] = fa.numRegs; out[1] = (int)fa.sharedSizeBytes; out[2] = n;
  return (int)e;
}

// 1.5, J: a decode batch's band calls in one send launch and one finish launch (k31_engine/band.py Fused.qsend_joint /
// finish_joint; K31_BAND_J). The argument block: JMAX call blocks as RtxBandFused, then the batch's fields.
struct RtxBandJoint {
  RtxBandFused blk[JMAX];
  int nb, pad0;
  void* jtags; void* jtpub; void* jstatus; void* jcount;
  void* jdone;
};
static_assert(sizeof(RtxBandJoint) == sizeof(JointArgs), "joint argument block");
static_assert(sizeof(JointArgs) == JMAX * 168 + 48, "joint argument block: k31_engine/band.py _Joint has the same bytes");

int rtxband_fused_joint(void) { return JMAX; }    // this build has the joint kernels, for up to JMAX blocks

int rtxband_fused_qsend_joint(const RtxBandJoint* a, void* stream, int variant) {
  const JointArgs& j = *reinterpret_cast<const JointArgs*>(a);
  if (variant == 1) return launch_joint(band_qsend_joint<1>, j, (cudaStream_t)stream);
  if (variant == 2) return launch_joint(band_qsend_joint<2>, j, (cudaStream_t)stream);
  if (variant == 3) return launch_joint(band_qsend_joint_s1, j, (cudaStream_t)stream);
  if (variant == 4) return launch_joint(band_qsend_joint_s1w, j, (cudaStream_t)stream);
  return launch_joint(band_qsend_joint<0>, j, (cudaStream_t)stream);
}

int rtxband_fused_joint_wplan(void) { return 4; }  // this build has variant 4 of the joint send (K31_BAND_QSEND_J)

// K31_BAND_HINT_J: one hint for a decode batch of T rows (HintJoint)
int rtxband_fused_hint_joint(void* seg, void* st, const void* ids, const void* w, const void* row_map,
                             const void* band_map, int T, void* stream) {
  if (T < 1) return -1;                 // (of more than THREADS / 16 rows: the first ones')
  const HintJoint h{(uint8_t*)seg, (GbState*)st, (const int*)ids, (const float*)w, (const int*)row_map,
                    (const int*)band_map, T};
  band_hint_joint<<<1, THREADS, 0, (cudaStream_t)stream>>>(h);
  return (int)cudaGetLastError();
}

int rtxband_fused_finish_joint(const RtxBandJoint* a, void* stream) {
  return launch_joint(band_finish_joint, *reinterpret_cast<const JointArgs*>(a), (cudaStream_t)stream);
}

// K31_LS_JOINT_LEAN=1: the joint finish with one CTA per row; ls: the lockstep's send of the batch (LsSend) or null
int rtxband_fused_finish_joint_rows(const RtxBandJoint* a, const void* ls, void* stream) {
  const JointArgs& j = *reinterpret_cast<const JointArgs*>(a);
  if (j.nb < 1 || j.nb > JMAX || j.jstatus == nullptr) return -1;
  int T = 0;
  for (int k = 0; k < j.nb; k++) {
    if (j.blk[k].T < 1 || j.blk[k].T > MT) return -1;
    T += j.blk[k].T;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T); cfg.blockDim = dim3(RTHREADS); cfg.dynamicSmemBytes = 0; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = g_pdl ? 1 : 0;
  const cudaError_t e = ls != nullptr
      ? cudaLaunchKernelEx(&cfg, band_finish_joint_rows<true>, j, *reinterpret_cast<const LsSend*>(ls))
      : cudaLaunchKernelEx(&cfg, band_finish_joint_rows<false>, j, LsSend{});
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

}  // extern "C"
