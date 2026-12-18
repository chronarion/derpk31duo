// The late tier's GB300 side (K31_LATE, k31_engine/latetier.py): two one-CTA kernels around a job of the Grace pool.
// The pool (engine/pool, libcpustage.so) and these kernels share one pinned segment laid out by
// engine/pool/cpustage_seg2.h: NSLOT job / result slots used round-robin by sequence number.
//
//   late_send   after the late plan (late.py `plan`, on the late stream): the job header (the call's late records and
//               each row's routing weight for them), then the call's latent rows as int8 with a power-of-two scale per
//               32 inputs in row-planar byte order (the rule of cpustage_seg2.h) into job slot seq % NSLOT, a
//               system-scope fence, and the door tag (release). A call whose plan named no record publishes nothing:
//               the state's tag is 0 and the landing finds no job.
//   late_land   after the layer's routed output transform (late stream): a bounded wait for the done tag of the job
//               the send published, then one pass over the T x 3584 late rows (float32 in the segment, host memory
//               read over C2C), with u = the routed latent sum the layer normalized and v = rows - mfix (mfix = the
//               mean sum the layer's on-time cut-mean already gave these picks, or none):
//                   A = sum u^2, C = sum u v, B = sum v^2 per row (fixed-order reductions: the output is deterministic)
//                   rb = rsqrt(A / H + eps), ra = rsqrt((A + 2 C + B) / H + eps) = rb / sqrt(1 + q),
//                   q = (2 C + B) / (A + H eps), cb = ra / rb - 1 = -q / (sqrt(1 + q) (1 + sqrt(1 + q)))
//                   xl = bf16((v * ra) * g)          the input of the layer's own up GEMV: z = up(xl)
//                   coef[t] = (has, cb, ra, rb)      has = 1 if the row has a late share (some v != 0)
//               The completion is then dst += z + cb * y (late.py `late_add`; y = the layer's on-time routed output, the
//               up GEMV's result before the residual add):
//                   up(norm(u + v)) - up(norm(u)) = up(ra g v) + (ra / rb - 1) y          (check_identity.py)
//               If the pool is late, down or refused the job, every row has has = 0 and xl = 0: the completion adds
//               exactly nothing, and the late picks keep the mean they got on time ("mean now, correction later").
//               With seg == null the rows come from device memory (v_dev, float32 or bf16): the GPU variant, and the
//               tests' way to check the arithmetic without a pool.
//
//   late_take   the lockstep's form (K31_LATE with K31_LS, docs/late-tier.md), after the layer's receiver: the same
//               bounded wait, then this station's late rows as the message the peer receives: vout = bf16(rows - mfix)
//               for a job that is done, zeros for one that is late, refused, absent or of another layer. The station
//               itself lands what it sent (the decision is its own, made once), so both stations add the same rows.
//   late_usum   the routed latent sum the receiver normalized, u = bf16(own + peer), from this station's partial (the
//               band finish's output, [T][H]) and the peer's as it landed in the lean slot (the flow layout of
//               K31_FIN_PARTS: chunks of 16 k-blocks x T rows x 64 bytes, each 16-byte fragment q of a k-block holding
//               the value pairs 8 k + 2 q, 8 k + 2 q + 1, k = 0..3, then a 16-byte marker; or [T][H] with flow = 0):
//               the landing's u, bit for bit the receiver's sums (both fp32 adds rounded to bf16 once).
//
// The sequence: the state's `seq` is the last job's sequence number, `tag` the tag of the job the current call sent
// (0 = none). The send and the landing of a layer run on one stream (send(L), landing(L), send(L + 1), ...), so the
// landing finds its own job in `tag` and clears it.
//
// Build (build.sh, or engine/k31_engine/csrc/build_late.sh): nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a
//   -shared -Xcompiler -fPIC -I engine/pool -o engine/band/liblate.so engine/k31_engine/csrc/late.cu
// The CPU tests build the same kernels for the host with -DLATE_EMU (late_emu.h: one CTA = 512 host threads).
#if defined(LATE_EMU)
#include "late_emu.h"
#else
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

#include <time.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "cpustage_seg2.h"

#if defined(LATE_EMU)
#define LATE_FN inline
#else
#define LATE_FN __host__ __device__ __forceinline__
#endif

namespace late {

constexpr int H = CPUSEG_H;                        // 3,584 latent inputs
constexpr int KB = CPUSEG_KB;                      // 112 blocks of 32
constexpr int MT = CPUSEG_MAXT;                    // 8 rows
constexpr int PM = CPUSEG2_PMAX;                   // 8 records per job
constexpr int NS = CPUSEG2_NSLOT;                  // 4 slots
constexpr int THREADS = 512;
constexpr int G8 = H / 8;                          // 448 groups of 8 values per row
constexpr int TURNS = MT * G8 / THREADS;           // 7 groups per thread at T = 8
constexpr int WARPS = THREADS / 32;
static_assert(MT * G8 == TURNS * THREADS, "whole turns");
static_assert(G8 % 32 == 0, "a warp's 32 groups of a turn lie in one row");
static_assert(sizeof(CpuJob2) == 328, "CpuJob2 layout (cpustage_seg2.h)");
static_assert(offsetof(CpuJob2, slot) == 40 && offsetof(CpuJob2, w) == 72, "CpuJob2 layout (cpustage_seg2.h)");

// Device state, 16 u64 words (latetier.py STATE_WORDS), zero at start but for `seq`.
struct LateState {
  unsigned long long seq;          // sequence number of the last job sent
  unsigned long long tag;          // tag of the job the current call sent; 0 = none (the landing reads and clears it)
  unsigned long long n_jobs;       // jobs published
  unsigned long long n_recs;       // records in them
  unsigned long long n_added;      // landings that found their rows
  unsigned long long n_timeout;    // landings that gave up waiting
  unsigned long long n_error;      // jobs the pool refused
  unsigned long long n_empty;      // landings of calls that sent no job
  unsigned long long n_down;       // landings that found the pool stopped
  unsigned long long wait_ns;      // sum of the landings' waits (from the kernel's start)
  unsigned long long wait_max;     // the longest
  unsigned long long t_pub;        // GB300 timer when the last tag was published
  unsigned long long n_rows;       // rows that received a late share
  unsigned long long tag2;         // K31_LATE_LAG=2: the tag of the job an odd layer sent (tag holds an even layer's), so
                                   // two jobs are in flight: layer L's is taken at L + 1's receiver, after L + 1 sent
  unsigned long long pad[2];
};
static_assert(sizeof(LateState) == 128, "state block");

enum : unsigned long long { LT_ADDED = 0, LT_TIMEOUT = 1, LT_ERROR = 2, LT_EMPTY = 3, LT_DOWN = 4 };

// ------------------------------------------------------------------------------------------------ shared arithmetic
LATE_FN uint32_t f2u(float f) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(f);
#else
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
#endif
}
LATE_FN float u2f(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float f;
  std::memcpy(&f, &u, 4);
  return f;
#endif
}
LATE_FN int rint_even(float v) {                   // round to nearest, ties to even (the default rounding mode)
#if defined(__CUDA_ARCH__)
  return __float2int_rn(v);
#else
  return (int)std::lrintf(v);
#endif
}
LATE_FN float bf16_value(uint16_t b) { return u2f((uint32_t)b << 16); }

// One 32-input block of a row -> 32 int8 codes in row-planar order (input k = 4 i + p of the block is byte 8 p + i)
// as eight little-endian words, and the exponent byte e + 128 (cpustage_seg2.h / r12 cpustage_seg.h):
//   amax = max |v|; e = ((bits(amax) + 0x1FFFF) >> 23) - 133 clamped to [e_min, 120] (the smallest e with
//   amax 2^-e <= 127); q = round-to-nearest-even(v 2^-e) clamped to [-127, 127].
LATE_FN int quant_block(const float* v, int e_min, uint32_t* o) {
  float amax = 0.f;
  for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
  int e = (int)((f2u(amax) + 0x1FFFFu) >> 23) - 133;
  e = e < e_min ? e_min : (e > 120 ? 120 : e);
  const float inv = u2f((uint32_t)(127 - e) << 23);             // 2^-e, exact
  for (int w = 0; w < 8; w++) o[w] = 0u;
  for (int k = 0; k < 32; k++) {
    int q = rint_even(v[k] * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    const int idx = 8 * (k & 3) + (k >> 2);
    o[idx >> 2] |= (uint32_t)(q & 0xFF) << (8 * (idx & 3));
  }
  return e + 128;
}

// The job header the send writes (thread 0; the host twin for the tests uses the same function).
LATE_FN void fill_header(CpuJob2* h, unsigned long long tag, int n, int T, int layer, int flags, int e_min, float alpha,
                         float beta, const int* lslot, const float* lw) {
  h->tag = tag;
  h->n_pick = (uint32_t)n;
  h->n_rows = (uint32_t)T;
  h->layer = (uint32_t)layer;
  h->flags = (uint32_t)flags;
  h->alpha = alpha;
  h->beta = beta;
  h->e_min = e_min;
  h->pad = 0u;
  for (int p = 0; p < PM; p++) {
    h->slot[p] = p < n ? lslot[p] : -1;
    for (int t = 0; t < MT; t++) h->w[p][t] = (p < n && t < T) ? lw[p * MT + t] : 0.f;
  }
}

// A row's coefficients from its four sums (A = sum u^2, C = sum u v, B = sum v^2, N = sum |v|): (has, cb, ra, rb).
LATE_FN void row_coef(float A, float C, float B, float N, bool rows, float eps, float* coef) {
  const float hE = (float)H * eps, den = A + hE;
#if defined(__CUDA_ARCH__)
  const float rb = rsqrtf(A / (float)H + eps);
#else
  const float rb = 1.f / std::sqrt(A / (float)H + eps);
#endif
  const bool has = rows && N > 0.f;
  float ra = rb, cb = 0.f;
  if (has) {
    float q = (2.f * C + B) / den;
    float s = 1.f + q;
    const float smin = hE / den;                   // |u + v| = 0: the RMS is eps's alone (rounding can undershoot it)
    if (!(s > smin)) {
      s = smin;
      q = smin - 1.f;
    }
    const float sq = sqrtf(s);
    cb = -q / (sq * (1.f + sq));                  // ra / rb - 1 without the cancellation of a small share
    ra = rb / sq;
  }
  coef[0] = has ? 1.f : 0.f;
  coef[1] = cb;
  coef[2] = ra;
  coef[3] = rb;
}

#if defined(__CUDACC__) || defined(LATE_EMU)
// ------------------------------------------------------------------------------------------------ device helpers
#if defined(LATE_EMU)
inline unsigned long long globaltimer() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
}
inline unsigned long long ld_acquire_sys(const void* p) {
  return __atomic_load_n(reinterpret_cast<const unsigned long long*>(p), __ATOMIC_ACQUIRE);
}
inline void st_release_sys(void* p, unsigned long long v) {
  __atomic_store_n(reinterpret_cast<unsigned long long*>(p), v, __ATOMIC_RELEASE);
}
inline void fence_sys() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
inline uint4 ld_volatile_u4(const void* p) {
  const volatile uint32_t* q = reinterpret_cast<const volatile uint32_t*>(p);
  return make_uint4(q[0], q[1], q[2], q[3]);
}
inline void pdl_wait() {}
inline void pdl_trigger() {}
#else
__device__ __forceinline__ unsigned long long globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ unsigned long long ld_acquire_sys(const void* p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_sys(void* p, unsigned long long v) {
  asm volatile("st.release.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void fence_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
// Loads that never hit a line this SM cached earlier (host memory another agent writes).
__device__ __forceinline__ uint4 ld_volatile_u4(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
// Programmatic dependent launch: no-ops without the launch attribute.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
#endif

// ------------------------------------------------------------------------------------------------ kernel stamps
// K31_LATE_STAMPS (latetier.py; design review 25 section 2: the profiler cannot see inside the replayed graphs): each
// late kernel's GPU timer when its thread 0 starts and when it ends, for the forwards whose step (the lockstep's
// counter, `step`) is a multiple of mask + 1 (the phase stamps' latch), into a ring of `ring` such forwards:
//     tab [ring][KS_LAYERS][KS_N][4]: start, end (u64 ns), the step it was stamped in, -; steps [ring] the step a slot
//     holds (-1: none yet). An entry whose step is not its slot's is an older forward's (the piece did not run)
// Set once by late_set_stamps; tab null (the default): no stamps. The pieces that are not late.cu kernels (the
// message, the receive, the up GEMV, the u sum) are stamped by late_kstamp, a one-thread kernel before and after them.
enum : int { KS_POST = 0, KS_TAKE = 1, KS_SEND = 2, KS_RECV = 3, KS_LAND = 4, KS_GEMV = 5, KS_USUM = 6, KS_N = 8 };
// late_post's flags bit (never in a header the pool reads): K31_LATE_ORACLE's post writes the job and rings no door
constexpr unsigned LATE_NODOOR = 0x100u;
constexpr int KS_LAYERS = 128;
#if defined(LATE_EMU)
inline unsigned long long* g_kst = nullptr;
inline const unsigned long long* g_kstep = nullptr;
inline unsigned long long* g_ksteps = nullptr;
inline unsigned long long g_kmask = 31ull, g_kring = 64ull;
#define LATE_DEV inline
#else
__device__ unsigned long long* g_kst = nullptr;
__device__ const unsigned long long* g_kstep = nullptr;
__device__ unsigned long long* g_ksteps = nullptr;
__device__ unsigned long long g_kmask = 31ull, g_kring = 64ull;
#define LATE_DEV __device__ __forceinline__
#endif

// The stamp entry of (layer, kernel) in this forward's ring slot, its step written, or null (stamps off, not a latched
// forward, no layer).
LATE_DEV unsigned long long* kst_at(int layer, int kid) {
  if (g_kst == nullptr || g_kstep == nullptr || layer < 0 || layer >= KS_LAYERS) return nullptr;
  const unsigned long long step = *reinterpret_cast<const volatile unsigned long long*>(g_kstep);
  if ((step & g_kmask) != 0ull) return nullptr;
  const unsigned long long slot = (step / (g_kmask + 1ull)) % g_kring;
  g_ksteps[slot] = step;
  unsigned long long* e = g_kst + ((slot * KS_LAYERS + (unsigned long long)layer) * KS_N + (unsigned long long)kid) * 4ull;
  e[2] = step;
  return e;
}

// A kernel's own stamps: thread 0 asks and stamps the start, the block learns the answer through shared memory (one
// barrier, only with stamps on); kst_end stamps the end once every thread is done.
LATE_DEV unsigned long long* kst_begin(int layer, int kid) {
  if (g_kst == nullptr) return nullptr;
  __shared__ unsigned long long* ks_s;
  if (threadIdx.x == 0) {
    ks_s = kst_at(layer, kid);
    if (ks_s != nullptr) ks_s[0] = globaltimer();
  }
  __syncthreads();
  return ks_s;
}
LATE_DEV void kst_end(unsigned long long* ks) {
  if (ks == nullptr) return;
  __syncthreads();
  if (threadIdx.x == 0) ks[1] = globaltimer();
}

struct KstampArgs {
  int layer, kid, which;           // which: 0 the piece's start, 1 its end
};
__global__ void late_kstamp(const KstampArgs a) {
  if (threadIdx.x == 0) {
    unsigned long long* p = kst_at(a.layer, a.kid);
    if (p != nullptr) p[a.which] = globaltimer();
  }
}

// ------------------------------------------------------------------------------------------------ late_send
struct SendArgs {
  uint8_t* seg;                    // the segment (device pointer of the pinned pages)
  LateState* st;
  const int* lslot;                // [PM]: bank record of late slot p, -1 past the last (the plan fills from 0)
  const float* lw;                 // [PM][MT]: routing weight of row t for slot p (0 = the row does not use it)
  const __nv_bfloat16* x;          // [T][H] the call's latent rows
  int T, layer, flags, e_min;      // flags: CPUJOB_* of cpustage_seg2.h
  float alpha, beta;               // SiTU constants
  int slot;                        // the state's tag word this job's tag goes to: 0 tag, 1 tag2 (K31_LATE_LAG=2)
};

LATE_FN unsigned long long* tag_word(LateState* st, int slot) { return slot ? &st->tag2 : &st->tag; }

__global__ void __launch_bounds__(THREADS) late_send(const SendArgs a) {
  unsigned long long* const ks = kst_begin(a.layer, KS_POST);
  pdl_wait();
  __shared__ __align__(16) uint32_t hdr[CPUSEG2_JOB_BYTES / 4];
  __shared__ __align__(16) uint8_t ex[MT * KB];
  __shared__ int n_s;
  __shared__ unsigned long long seq_s;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT);
  if (tid < CPUSEG2_JOB_BYTES / 4) hdr[tid] = 0u;
  if (tid == 0) {
    int n = 0;
    while (n < PM && a.lslot[n] >= 0) n++;
    n_s = n;
    seq_s = a.st->seq + 1;
  }
  __syncthreads();
  const int n = n_s;
  if (n == 0) {                                     // nothing late in this call: no job, the landing finds tag 0
    if (tid == 0) *tag_word(a.st, a.slot) = 0;
    kst_end(ks);
    pdl_trigger();
    return;
  }
  const unsigned long long seq = seq_s;
  const unsigned long long tag = cpuseg_tag(seq, (uint32_t)a.layer, (uint32_t)T);
  const int s = (int)(seq % NS);
  if (tid == 0)
    fill_header(reinterpret_cast<CpuJob2*>(hdr), tag, n, T, a.layer, a.flags, a.e_min, a.alpha, a.beta, a.lslot,
                a.lw);
  uint8_t* xq = a.seg + CPUSEG2_OFF_X + (size_t)s * CPUSEG2_X_STRIDE;    // int8 rows [MT][H], then exponents [MT][KB]
  for (int blk = tid; blk < T * KB; blk += THREADS) {   // one 32-input block per thread and turn
    const int g = blk / KB, b = blk % KB;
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
    uint32_t o[8];
    ex[blk] = (uint8_t)quant_block(v, a.e_min, o);
    uint4* dst = reinterpret_cast<uint4*>(xq + (size_t)g * H + b * 32);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
  __syncthreads();                                  // the header and the exponents are in shared memory
  if (tid < CPUSEG2_JOB_BYTES / 16)
    reinterpret_cast<uint4*>(a.seg + CPUSEG2_OFF_JOB + (size_t)s * CPUSEG2_JOB_BYTES)[tid] =
        reinterpret_cast<const uint4*>(hdr)[tid];
  if (tid < T * KB / 16)                            // 7 x 16 B per row
    reinterpret_cast<uint4*>(xq + MT * H)[tid] = reinterpret_cast<const uint4*>(ex)[tid];
  fence_sys();                                      // every thread's writes are visible system-wide ...
  __syncthreads();
  if (tid == 0) {                                   // ... before the door says there is a job
    st_release_sys(a.seg + CPUSEG2_OFF_DOOR, tag);
    LateState* st = a.st;
    st->seq = seq;
    *tag_word(st, a.slot) = tag;
    st->n_jobs += 1;
    st->n_recs += (unsigned long long)n;
    st->t_pub = globaltimer();
  }
  kst_end(ks);
  pdl_trigger();
}

// ------------------------------------------------------------------------------------------------ late_land
struct LandArgs {
  uint8_t* seg;                    // the segment, or null: the rows are on the device (v_dev)
  LateState* st;
  const __nv_bfloat16* u;          // [T][H] the routed latent sum the layer normalized (rows contiguous)
  const void* v_dev;               // seg == null: [T][H] float32, or bf16 when v_bf16
  const float* mfix;               // [T][H] float32 or null: the mean sum the on-time path gave the late picks
  const __nv_bfloat16* g;          // [H] the routed output transform's RMSNorm weight
  __nv_bfloat16* xl;               // [T][H] out
  float* coef;                     // [T][4] out: has, cb, ra, rb
  int T, v_bf16;
  float eps;
  int layer;                       // the job must be this layer's, with T rows (else: no job)
  unsigned long long timeout_ns;   // bound of the wait, from this kernel's start
};

__global__ void __launch_bounds__(THREADS) late_land(const LandArgs a) {
  unsigned long long* const ks = kst_begin(a.layer, KS_LAND);
  pdl_wait();
  __shared__ unsigned long long sh[2];
  __shared__ float part[TURNS][WARPS][4];
  __shared__ float scale_s[MT];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int T = min(max(a.T, 1), MT), n8 = T * G8;
  if (tid == 0) {
    unsigned long long status = LT_ADDED, slot = 0;
    if (a.seg != nullptr) {
      LateState* st = a.st;
      const unsigned long long tag = st->tag;
      const unsigned long long t0 = globaltimer();
      if (tag == 0 || ((tag >> 8) & 0xFF) != (unsigned long long)(a.layer & 0xFF) || (tag & 0xFF) != (unsigned long long)T) {
        status = LT_EMPTY;                          // no job in this call (or not this layer's: never read its rows)
      } else {
        slot = cpuseg_seq(tag) % NS;
        const uint8_t* done = a.seg + CPUSEG2_OFF_DONE + 128 * (size_t)slot;
        if (ld_acquire_sys(a.seg + CPUSEG2_OFF_STATE) == 0 && ld_acquire_sys(done) != tag) {
          status = LT_DOWN;                         // no pool: nothing to wait for
        } else {
          status = LT_TIMEOUT;
          for (;;) {
            if (ld_acquire_sys(done) == tag) {      // the rows and the status word were written before the tag
              status = (ld_acquire_sys(done + 8) & CPUSEG_ST_ERROR) ? LT_ERROR : LT_ADDED;
              break;
            }
            if (globaltimer() - t0 > a.timeout_ns) break;
          }
          const unsigned long long w = globaltimer() - t0;
          st->wait_ns += w;
          if (w > st->wait_max) st->wait_max = w;
        }
      }
      st->tag = 0;                                  // a later landing without a send finds no job
    }
    sh[0] = status;
    sh[1] = slot;
  }
  __syncthreads();
  const unsigned long long status = sh[0];
  const bool rows = status == LT_ADDED;
  const uint8_t* res = (rows && a.seg != nullptr) ? a.seg + CPUSEG2_OFF_RES + (size_t)sh[1] * CPUSEG2_RES_BYTES : nullptr;
  // 1. v = rows - mfix for every group of 8 values the thread owns (all loads first: the rows are a C2C round trip)
  float v[TURNS][8];
  if (rows) {
    if (res != nullptr) {
      uint4 r0[TURNS], r1[TURNS];
#pragma unroll
      for (int j = 0; j < TURNS; j++) {
        const int i = tid + j * THREADS;
        if (i < n8) {
          r0[j] = ld_volatile_u4(res + 32 * (size_t)i);
          r1[j] = ld_volatile_u4(res + 32 * (size_t)i + 16);
        } else {
          r0[j] = make_uint4(0u, 0u, 0u, 0u);
          r1[j] = r0[j];
        }
      }
#pragma unroll
      for (int j = 0; j < TURNS; j++) {
        v[j][0] = __uint_as_float(r0[j].x); v[j][1] = __uint_as_float(r0[j].y);
        v[j][2] = __uint_as_float(r0[j].z); v[j][3] = __uint_as_float(r0[j].w);
        v[j][4] = __uint_as_float(r1[j].x); v[j][5] = __uint_as_float(r1[j].y);
        v[j][6] = __uint_as_float(r1[j].z); v[j][7] = __uint_as_float(r1[j].w);
      }
    } else {
#pragma unroll
      for (int j = 0; j < TURNS; j++) {
        const int i = tid + j * THREADS;
        if (i < n8 && a.v_bf16) {
          const uint4 r = reinterpret_cast<const uint4*>(a.v_dev)[i];
          const uint32_t rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
          for (int k = 0; k < 4; k++) {
            v[j][2 * k] = __uint_as_float(rw[k] << 16);
            v[j][2 * k + 1] = __uint_as_float(rw[k] & 0xFFFF0000u);
          }
        } else if (i < n8) {
          const float4 r0 = reinterpret_cast<const float4*>(a.v_dev)[2 * i];
          const float4 r1 = reinterpret_cast<const float4*>(a.v_dev)[2 * i + 1];
          v[j][0] = r0.x; v[j][1] = r0.y; v[j][2] = r0.z; v[j][3] = r0.w;
          v[j][4] = r1.x; v[j][5] = r1.y; v[j][6] = r1.z; v[j][7] = r1.w;
        } else {
#pragma unroll
          for (int k = 0; k < 8; k++) v[j][k] = 0.f;
        }
      }
    }
    if (a.mfix != nullptr) {
#pragma unroll
      for (int j = 0; j < TURNS; j++) {
        const int i = tid + j * THREADS;
        if (i < n8) {
          const float4 m0 = reinterpret_cast<const float4*>(a.mfix)[2 * i];
          const float4 m1 = reinterpret_cast<const float4*>(a.mfix)[2 * i + 1];
          v[j][0] = __fsub_rn(v[j][0], m0.x); v[j][1] = __fsub_rn(v[j][1], m0.y);
          v[j][2] = __fsub_rn(v[j][2], m0.z); v[j][3] = __fsub_rn(v[j][3], m0.w);
          v[j][4] = __fsub_rn(v[j][4], m1.x); v[j][5] = __fsub_rn(v[j][5], m1.y);
          v[j][6] = __fsub_rn(v[j][6], m1.z); v[j][7] = __fsub_rn(v[j][7], m1.w);
        }
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < TURNS; j++)
#pragma unroll
      for (int k = 0; k < 8; k++) v[j][k] = 0.f;
  }
  // 2. the four sums of each (turn, warp): one row each (a warp's 32 groups lie in one row), fixed-order shuffles
#pragma unroll
  for (int j = 0; j < TURNS; j++) {
    const int i = tid + j * THREADS;
    float sA = 0.f, sC = 0.f, sB = 0.f, sN = 0.f;
    if (i < n8) {
      const uint4 ur = reinterpret_cast<const uint4*>(a.u)[i];
      const uint32_t uw[4] = {ur.x, ur.y, ur.z, ur.w};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float u0 = __uint_as_float(uw[k] << 16), u1 = __uint_as_float(uw[k] & 0xFFFF0000u);
        const float v0 = v[j][2 * k], v1 = v[j][2 * k + 1];
        sA = __fadd_rn(sA, __fadd_rn(__fmul_rn(u0, u0), __fmul_rn(u1, u1)));
        sC = __fadd_rn(sC, __fadd_rn(__fmul_rn(u0, v0), __fmul_rn(u1, v1)));
        sB = __fadd_rn(sB, __fadd_rn(__fmul_rn(v0, v0), __fmul_rn(v1, v1)));
        sN = __fadd_rn(sN, __fadd_rn(fabsf(v0), fabsf(v1)));
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sA += __shfl_xor_sync(0xffffffffu, sA, off);
      sC += __shfl_xor_sync(0xffffffffu, sC, off);
      sB += __shfl_xor_sync(0xffffffffu, sB, off);
      sN += __shfl_xor_sync(0xffffffffu, sN, off);
    }
    if (lane == 0) {
      part[j][warp][0] = sA; part[j][warp][1] = sC; part[j][warp][2] = sB; part[j][warp][3] = sN;
    }
  }
  __syncthreads();
  // 3. per row, the (turn, warp) partial sums in a fixed order, then the coefficients
  if (tid < T) {
    float A = 0.f, C = 0.f, B = 0.f, N = 0.f;
    for (int j = 0; j < TURNS; j++)
      for (int w = 0; w < WARPS; w++) {
        const int i0 = 32 * w + THREADS * j;
        if (i0 < n8 && i0 / G8 == tid) {
          A += part[j][w][0]; C += part[j][w][1]; B += part[j][w][2]; N += part[j][w][3];
        }
      }
    float c[4];
    row_coef(A, C, B, N, rows, a.eps, c);
    reinterpret_cast<float4*>(a.coef)[tid] = make_float4(c[0], c[1], c[2], c[3]);
    scale_s[tid] = c[0] > 0.f ? c[2] : 0.f;         // xl = 0 for a row without a share
  }
  __syncthreads();
  // 4. xl = bf16((v * ra) * g)
#pragma unroll
  for (int j = 0; j < TURNS; j++) {
    const int i = tid + j * THREADS;
    if (i < n8) {
      const float sc = scale_s[i / G8];
      const uint4 gr = reinterpret_cast<const uint4*>(a.g)[i % G8];
      const uint32_t gw[4] = {gr.x, gr.y, gr.z, gr.w};
      uint32_t ow[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float g0 = __uint_as_float(gw[k] << 16), g1 = __uint_as_float(gw[k] & 0xFFFF0000u);
        const __nv_bfloat162 p = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v[j][2 * k], sc), g0),
                                                       __fmul_rn(__fmul_rn(v[j][2 * k + 1], sc), g1));
        ow[k] = *reinterpret_cast<const uint32_t*>(&p);
      }
      reinterpret_cast<uint4*>(a.xl)[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
  }
  if (tid == 0 && a.seg != nullptr) {
    LateState* st = a.st;
    if (status == LT_ADDED) st->n_added += 1;
    else if (status == LT_TIMEOUT) st->n_timeout += 1;
    else if (status == LT_ERROR) st->n_error += 1;
    else if (status == LT_EMPTY) st->n_empty += 1;
    else st->n_down += 1;
  }
  __syncthreads();                                  // scale_s is final: count the rows that received a share
  if (tid == 0 && a.seg != nullptr) {
    unsigned long long nr = 0;
    for (int t = 0; t < T; t++) nr += scale_s[t] != 0.f ? 1ull : 0ull;
    a.st->n_rows += nr;
  }
  kst_end(ks);
  pdl_trigger();                                    // at the end: the up GEMV that follows must not hold SMs while
}                                                   // this kernel waits for the pool

// ------------------------------------------------------------------------------------------------ late_take
struct TakeArgs {
  uint8_t* seg;                    // the segment (device pointer of the pinned pages)
  LateState* st;
  const float* mfix;               // [T][H] float32 or null: the mean sum the on-time path gave the late picks
  __nv_bfloat16* vout;             // [T][H] out: bf16(rows - mfix), or zeros
  int T, layer;                    // the job must be this layer's, with T rows (else: no job)
  unsigned long long timeout_ns;   // bound of the wait, from this kernel's start
  int slot;                        // the state's tag word the job's tag is in: 0 tag, 1 tag2 (K31_LATE_LAG=2)
  unsigned long long* lcount;      // [LCOUNT_LAYERS][2] or null: per layer, the jobs taken and of them those landed
  // K31_LATE_LAG=2: the mean fix computed here instead of in the post (cmean non-null; mfix then null): row t's late
  // picks (lmask[t][k] >= 0) take back weight w[t][k] x the cut-mean row of their expert ids[t][k] (< ne)
  const int* lmask;                // [MT][KP] the plan's late mask of this job's call
  const int* cids;                 // [MT][KP] the router's picks
  const float* cw;                 // [MT][KP] their weights
  const void* cmean;               // [ne][H] bf16: the layer's cut-mean table, or null
  int ne;
};
constexpr int LCOUNT_LAYERS = 128;
constexpr int KP = 16;                             // the router's picks a row

__global__ void __launch_bounds__(THREADS) late_take(const TakeArgs a) {
  unsigned long long* const ks = kst_begin(a.layer, KS_TAKE);
  pdl_wait();
  __shared__ unsigned long long sh[2];
  __shared__ unsigned rowbits;
  const int tid = threadIdx.x;
  const int T = min(max(a.T, 1), MT), n8 = T * G8;
  if (tid == 0) {                                   // late_land's wait, word for word
    unsigned long long status = LT_ADDED, slot = 0;
    LateState* st = a.st;
    unsigned long long* tw = tag_word(st, a.slot);
    const unsigned long long tag = *tw;
    const unsigned long long t0 = globaltimer();
    if (tag == 0 || ((tag >> 8) & 0xFF) != (unsigned long long)(a.layer & 0xFF) || (tag & 0xFF) != (unsigned long long)T) {
      status = LT_EMPTY;
    } else {
      slot = cpuseg_seq(tag) % NS;
      const uint8_t* done = a.seg + CPUSEG2_OFF_DONE + 128 * (size_t)slot;
      if (ld_acquire_sys(a.seg + CPUSEG2_OFF_STATE) == 0 && ld_acquire_sys(done) != tag) {
        status = LT_DOWN;
      } else {
        status = LT_TIMEOUT;
        for (;;) {
          if (ld_acquire_sys(done) == tag) {
            status = (ld_acquire_sys(done + 8) & CPUSEG_ST_ERROR) ? LT_ERROR : LT_ADDED;
            break;
          }
          if (globaltimer() - t0 > a.timeout_ns) break;
        }
        const unsigned long long w = globaltimer() - t0;
        st->wait_ns += w;
        if (w > st->wait_max) st->wait_max = w;
      }
    }
    *tw = 0;
    sh[0] = status;
    sh[1] = slot;
    rowbits = 0u;
  }
  __syncthreads();
  const bool rows = sh[0] == LT_ADDED;
  const uint8_t* res = rows ? a.seg + CPUSEG2_OFF_RES + (size_t)sh[1] * CPUSEG2_RES_BYTES : nullptr;
  for (int i = tid; i < n8; i += THREADS) {         // one group of 8 values a thread and turn
    uint32_t ow[4] = {0u, 0u, 0u, 0u};
    if (rows) {
      const uint4 r0 = ld_volatile_u4(res + 32 * (size_t)i), r1 = ld_volatile_u4(res + 32 * (size_t)i + 16);
      float v[8] = {__uint_as_float(r0.x), __uint_as_float(r0.y), __uint_as_float(r0.z), __uint_as_float(r0.w),
                    __uint_as_float(r1.x), __uint_as_float(r1.y), __uint_as_float(r1.z), __uint_as_float(r1.w)};
      if (a.cmean != nullptr) {                     // the mean fix of this row's late picks, here (K31_LATE_LAG=2)
        const int t = i / G8, c8 = (i % G8) * 8;
        float m[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < KP; k++) {               // (in pick order, one product and one sum at a time)
          const int e = a.cids[t * KP + k];
          if (a.lmask[t * KP + k] < 0 || e < 0 || e >= a.ne) continue;
          const float wk = a.cw[t * KP + k];
          const uint4 q = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(a.cmean) + (size_t)e * H + c8);
          const uint32_t wd[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
          for (int r = 0; r < 4; r++) {
            m[2 * r] = __fadd_rn(m[2 * r], __fmul_rn(wk, __uint_as_float(wd[r] << 16)));
            m[2 * r + 1] = __fadd_rn(m[2 * r + 1], __fmul_rn(wk, __uint_as_float(wd[r] & 0xFFFF0000u)));
          }
        }
#pragma unroll
        for (int r = 0; r < 8; r++) v[r] = __fsub_rn(v[r], m[r]);
      } else if (a.mfix != nullptr) {
        const float4 m0 = reinterpret_cast<const float4*>(a.mfix)[2 * i];
        const float4 m1 = reinterpret_cast<const float4*>(a.mfix)[2 * i + 1];
        v[0] = __fsub_rn(v[0], m0.x); v[1] = __fsub_rn(v[1], m0.y); v[2] = __fsub_rn(v[2], m0.z);
        v[3] = __fsub_rn(v[3], m0.w); v[4] = __fsub_rn(v[4], m1.x); v[5] = __fsub_rn(v[5], m1.y);
        v[6] = __fsub_rn(v[6], m1.z); v[7] = __fsub_rn(v[7], m1.w);
      }
      bool any = false;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const __nv_bfloat162 p = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
        ow[k] = *reinterpret_cast<const uint32_t*>(&p);
        any |= (ow[k] & 0x7FFF7FFFu) != 0u;           // a non-zero value (either sign)
      }
      if (any) atomicOr(&rowbits, 1u << (i / G8));
    }
    reinterpret_cast<uint4*>(a.vout)[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
  __syncthreads();
  if (tid == 0) {
    LateState* st = a.st;
    const unsigned long long status = sh[0];
    if (status == LT_ADDED) st->n_added += 1;
    else if (status == LT_TIMEOUT) st->n_timeout += 1;
    else if (status == LT_ERROR) st->n_error += 1;
    else if (status == LT_EMPTY) st->n_empty += 1;
    else st->n_down += 1;
    st->n_rows += (unsigned long long)__popc(rowbits);
    if (a.lcount != nullptr && status != LT_EMPTY && a.layer >= 0 && a.layer < LCOUNT_LAYERS) {
      a.lcount[2 * a.layer] += 1;                   // (one thread of the one block: no other writer)
      if (status == LT_ADDED) a.lcount[2 * a.layer + 1] += 1;
    }
  }
  kst_end(ks);
  pdl_trigger();
}

// ------------------------------------------------------------------------------------------------ late_post
// The anytime post (design review 25 sections 1.4 and 2.1; latetier.py with K31_LATE_ANY): no plan and no mean on the
// GB300. Per pick of the call the plan's candidate test (late.py `plan`: an expert in range with no resident row, a
// record in this station's bank, not staged on time by unitk, not on the RTX band, of a rank in [lfrom, lto) within its
// row by unitk's rule); the candidates in pick order into CAND[s] (row, expert, bank record, weight; an expert at most
// once a row), the call's latent rows as int8 into X[s] as late_send writes them, the header (n_pick 0, flags |
// CPUJOB3_ANYTIME), a system-scope fence and the door. The pool merges the candidates by expert, orders them by value
// and publishes prefixes (cpustage_seg2.h). A call with no candidate publishes nothing: the state's tag word is 0.
struct PostArgs {
  uint8_t* seg;                    // the segment (device pointer of the pinned pages)
  LateState* st;
  const void* ids;                 // [T][KP] the router's picks: int32, or int64 with ids64
  const void* w;                   // [T][KP] their routing weights: float32, or bf16 with w_bf16
  const int* rows;                 // [T][KP] unitk's row ids (>= 0: staged on time)
  const int* row_map;              // [ne] expert -> resident row (>= 0: resident)
  const int* bank_map;             // [ne] expert -> record in this station's bank (< 0: none)
  const int* band_map;             // [ne] or null: expert -> RTX band entry (>= 0: on the band)
  const float* roww;               // [MT] or null: the chance row t is kept (the value's row weight; null: 1)
  const __nv_bfloat16* x;          // [T][H] the call's latent rows
  unsigned long long* cnt;         // or null: candidate picks posted (cumulative)
  int T, layer, flags, e_min;      // flags: CPUJOB_* of cpustage_seg2.h (CPUJOB3_ANYTIME is added)
  float alpha, beta;               // SiTU constants
  int slot;                        // the state's tag word this job's tag goes to: 0 tag, 1 tag2
  int lfrom, lto;                  // ranks within a row that may go late
  int cap;                         // records the pool may compute (1..CPUSEG3_CAPMAX)
  int ne;                          // experts (the maps' length)
  int ids64, w_bf16;
};

LATE_FN void quant_rows(const __nv_bfloat16* x, int T, int e_min, uint8_t* xq, uint8_t* ex, int tid) {
  for (int blk = tid; blk < T * KB; blk += THREADS) {   // one 32-input block per thread and turn (late_send's loop)
    const int g = blk / KB, b = blk % KB;
    const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)g * H + b * 32);
    float v[32];
    for (int q = 0; q < 4; q++) {
      const uint4 u = xp[q];
      const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
      for (int r = 0; r < 4; r++) {
        v[q * 8 + 2 * r] = u2f(wd[r] << 16);
        v[q * 8 + 2 * r + 1] = u2f(wd[r] & 0xFFFF0000u);
      }
    }
    uint32_t o[8];
    ex[blk] = (uint8_t)quant_block(v, e_min, o);
    uint4* dst = reinterpret_cast<uint4*>(xq + (size_t)g * H + b * 32);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}

__global__ void __launch_bounds__(THREADS) late_post(const PostArgs a) {
  unsigned long long* const ks = kst_begin(a.layer, KS_POST);
  pdl_wait();
  __shared__ __align__(16) uint32_t hdr[CPUSEG2_JOB_BYTES / 4];
  __shared__ __align__(16) uint32_t cand[CPUSEG3_CAND_BYTES / 4];
  __shared__ __align__(16) uint8_t ex[MT * KB];
  __shared__ float wsh[MT * KP];
  __shared__ int esh[MT * KP];
  __shared__ int csh[MT * KP];
  __shared__ int n_s;
  __shared__ unsigned long long seq_s;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), N = T * KP;
  if (tid < N) {
    const long long e = a.ids64 ? reinterpret_cast<const long long*>(a.ids)[tid] : reinterpret_cast<const int*>(a.ids)[tid];
    esh[tid] = (e >= 0 && e < a.ne) ? (int)e : -1;
    wsh[tid] = a.w_bf16 ? bf16_value(reinterpret_cast<const uint16_t*>(a.w)[tid]) : reinterpret_cast<const float*>(a.w)[tid];
  }
  for (int i = tid; i < CPUSEG3_CAND_BYTES / 4; i += THREADS) cand[i] = 0u;
  if (tid < CPUSEG2_JOB_BYTES / 4) hdr[tid] = 0u;
  __syncthreads();
  if (tid < N) {                                    // the plan's candidate test, one pick a thread
    const int t = tid / KP, k = tid % KP, e = esh[tid];
    bool c = e >= 0 && a.row_map[e] < 0 && a.bank_map[e] >= 0 && a.rows[tid] < 0 &&
             (a.band_map == nullptr || a.band_map[e] < 0);
    if (c) {                                        // its rank in the row: a larger weight, or an equal one earlier
      const float wi = wsh[tid];
      int r = 0;
      for (int j = 0; j < KP; j++) {
        const float wj = wsh[t * KP + j];
        r += (wj > wi || (wj == wi && j < k)) ? 1 : 0;
      }
      c = r >= a.lfrom && r < a.lto;
    }
    csh[tid] = c ? 1 : 0;
  }
  __syncthreads();
  if (tid == 0) {                                   // the list in pick order (one thread; at most 128 picks)
    CpuCand3* cl = reinterpret_cast<CpuCand3*>(cand);
    int n = 0;
    for (int i = 0; i < N; i++) {
      if (!csh[i]) continue;
      CpuCandPick3& p = cl->c[n++];
      p.row = (uint8_t)(i / KP);
      p.pad = 0;
      p.expert = (uint16_t)esh[i];
      p.slot = a.bank_map[esh[i]];
      p.w = wsh[i];
    }
    cl->n = (uint32_t)n;
    cl->cap = (uint32_t)min(max(a.cap, 1), (int)CPUSEG3_CAPMAX);
    for (int t = 0; t < MT; t++) cl->roww[t] = t < T ? (a.roww != nullptr ? a.roww[t] : 1.f) : 0.f;
    n_s = n;
    seq_s = a.st->seq + 1;
  }
  __syncthreads();
  const int n = n_s;
  if (n == 0) {                                     // nothing late in this call: no job, the take finds tag 0
    if (tid == 0) *tag_word(a.st, a.slot) = 0;
    kst_end(ks);
    pdl_trigger();
    return;
  }
  const unsigned long long seq = seq_s;
  const unsigned long long tag = cpuseg_tag(seq, (uint32_t)a.layer, (uint32_t)T);
  const int s = (int)(seq % NS);
  const bool door = (a.flags & (int)LATE_NODOOR) == 0;   // (K31_LATE_ORACLE: the job written, the pool never told)
  if (tid == 0)
    fill_header(reinterpret_cast<CpuJob2*>(hdr), tag, 0, T, a.layer, (a.flags & ~(int)LATE_NODOOR) | (int)CPUJOB3_ANYTIME,
                a.e_min, a.alpha, a.beta, nullptr, nullptr);
  uint8_t* xq = a.seg + CPUSEG2_OFF_X + (size_t)s * CPUSEG2_X_STRIDE;    // int8 rows [MT][H], then exponents [MT][KB]
  quant_rows(a.x, T, a.e_min, xq, ex, tid);
  __syncthreads();                                  // the header, the list and the exponents are in shared memory
  if (tid < CPUSEG2_JOB_BYTES / 16)
    reinterpret_cast<uint4*>(a.seg + CPUSEG2_OFF_JOB + (size_t)s * CPUSEG2_JOB_BYTES)[tid] =
        reinterpret_cast<const uint4*>(hdr)[tid];
  if (tid < CPUSEG3_CAND_BYTES / 16)
    reinterpret_cast<uint4*>(a.seg + CPUSEG3_OFF_CAND + (size_t)s * CPUSEG3_CAND_BYTES)[tid] =
        reinterpret_cast<const uint4*>(cand)[tid];
  if (tid < T * KB / 16)                            // 7 x 16 B per row
    reinterpret_cast<uint4*>(xq + MT * H)[tid] = reinterpret_cast<const uint4*>(ex)[tid];
  fence_sys();                                      // every thread's writes are visible system-wide ...
  __syncthreads();
  if (tid == 0) {                                   // ... before the door says there is a job
    if (door) st_release_sys(a.seg + CPUSEG2_OFF_DOOR, tag);
    LateState* st = a.st;
    st->seq = seq;
    *tag_word(st, a.slot) = tag;
    st->n_jobs += 1;
    st->n_recs += (unsigned long long)n;            // (anytime: candidate picks; the pool counts its records)
    st->t_pub = globaltimer();
    if (a.cnt != nullptr) *a.cnt += (unsigned long long)n;
  }
  kst_end(ks);
  pdl_trigger();
}

// ------------------------------------------------------------------------------------------------ late_takep
// The anytime take (design review 25 section 1.6, stage 1): no loop on the clock. The job of the state's tag word (this
// layer's, T rows) is read once: its progress word PROG[s] (acquire); with its sequence there and k >= 1 records
// published, vout = PREFIX[s][k - 1] (the pool's bf16(S_k - M_k): the mean share is already in it), else zeros; then
// TAKEN[s] = (seq << 8) | k (release), so the pool drops the rest of the job. lhist [LCOUNT_LAYERS][LH]: per layer the
// jobs taken and how many were taken at each k (0..CAPMAX). final_wait (the test modes K31_LATE_TAKE=full / replay):
// wait, at most timeout_ns, for the job's final prefix; past the bound the take sends zeros and counts a timeout.
// layer < 0 (K31_LATE_MISS_RANK): the job is taken at k = 0 (zeros, counted under "no job"). final_wait 2 (the oracle,
// K31_LATE_ORACLE: timing only): every job of this layer is taken at k = 1 from PREFIX[s][0], whatever the pool did
// (the bind fills those rows once): the whole path runs every layer with a landing, and no CPU work.
struct TakePArgs {
  uint8_t* seg;                    // the segment (device pointer of the pinned pages)
  LateState* st;
  __nv_bfloat16* vout;             // [T][H] out: the prefix's rows, or zeros
  unsigned long long* lhist;       // [LCOUNT_LAYERS][LH] or null
  unsigned long long timeout_ns;   // final_wait's bound
  int T, layer;                    // the job must be this layer's, with T rows (else: no job)
  int slot;                        // the state's tag word the job's tag is in: 0 tag, 1 tag2
  int final_wait;
  uint8_t* send;                   // K31_LATE_SENDFUSE: the late channel's send slot, or null: the same T rows written
                                   // there too ([T][H] BF16, the transport's payload: duok_x_send3 with no source then
                                   // only writes the trailer and rings, its copy and its blocks spared)
};
constexpr int LH = 8;                              // [jobs, k = 0 .. CAPMAX, final-wait timeouts, -]
static_assert(CPUSEG3_CAPMAX + 3 <= LH, "the take's histogram");

__global__ void __launch_bounds__(THREADS) late_takep(const TakePArgs a) {
  unsigned long long* const ks = kst_begin(a.layer, KS_TAKE);
  pdl_wait();
  __shared__ unsigned long long sh[3];
  __shared__ unsigned rowbits;
  const int tid = threadIdx.x;
  const int T = min(max(a.T, 1), MT), n8 = T * G8;
  if (tid == 0) {
    unsigned long long status = LT_EMPTY, slot = 0, k = 0;
    LateState* st = a.st;
    unsigned long long* tw = tag_word(st, a.slot);
    const unsigned long long tag = *tw;
    const bool miss = a.layer < 0;
    if (tag != 0 && (tag & 0xFF) == (unsigned long long)T &&
        (miss || ((tag >> 8) & 0xFF) == (unsigned long long)(a.layer & 0xFF))) {
      const unsigned long long seq = cpuseg_seq(tag);
      slot = seq % NS;
      const uint8_t* pw = a.seg + CPUSEG2_OFF_DONE + 128 * (size_t)slot + CPUSEG3_PROG_OFF;
      unsigned long long prog = a.final_wait == 2 ? ((seq << 8) | 0x81ull) : ld_acquire_sys(pw);   // (the oracle)
      bool timed_out = false;
      if (a.final_wait == 1 && !miss) {
        const unsigned long long t0 = globaltimer();
        while (!((prog >> 8) == seq && (prog & 0x80ull) != 0ull)) {
          if (globaltimer() - t0 > a.timeout_ns) {
            timed_out = true;
            break;
          }
          prog = ld_acquire_sys(pw);
        }
        const unsigned long long w = globaltimer() - t0;
        st->wait_ns += w;
        if (w > st->wait_max) st->wait_max = w;
      }
      k = (!miss && !timed_out && (prog >> 8) == seq) ? (prog & 0x7Full) : 0ull;
      if (k > (unsigned long long)CPUSEG3_CAPMAX) k = CPUSEG3_CAPMAX;
      st_release_sys(a.seg + CPUSEG3_OFF_TAKEN + 128 * (size_t)slot, (seq << 8) | k);
      if (miss) status = LT_EMPTY;
      else if (k > 0) status = LT_ADDED;
      else if (ld_acquire_sys(a.seg + CPUSEG2_OFF_STATE) == 0) status = LT_DOWN;
      else status = LT_TIMEOUT;
      if (a.lhist != nullptr && !miss && a.layer < LCOUNT_LAYERS) {
        unsigned long long* hl = a.lhist + (size_t)LH * a.layer;   // (one thread of the one block: no other writer)
        hl[0] += 1;
        hl[1 + k] += 1;
        if (timed_out) hl[2 + CPUSEG3_CAPMAX] += 1;
      }
    }
    *tw = 0;
    sh[0] = status;
    sh[1] = slot;
    sh[2] = k;
    rowbits = 0u;
  }
  __syncthreads();
  const bool rows = sh[0] == LT_ADDED;
  const uint8_t* pre = rows ? a.seg + CPUSEG3_OFF_PREFIX +
                                  ((size_t)sh[1] * CPUSEG3_CAPMAX + (size_t)(sh[2] - 1)) * CPUSEG3_PREFIX_BYTES
                            : nullptr;
  for (int i = tid; i < n8; i += THREADS) {         // one group of 8 values a thread and turn: a 16-byte copy
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (rows) {
      v = ld_volatile_u4(pre + 16 * (size_t)i);
      if (((v.x | v.y | v.z | v.w) & 0x7FFF7FFFu) != 0u) atomicOr(&rowbits, 1u << (i / G8));
    }
    reinterpret_cast<uint4*>(a.vout)[i] = v;
    if (a.send != nullptr) reinterpret_cast<uint4*>(a.send)[i] = v;   // (K31_LATE_SENDFUSE: the message's payload)
  }
  __syncthreads();
  if (tid == 0) {
    LateState* st = a.st;
    const unsigned long long status = sh[0];
    if (status == LT_ADDED) st->n_added += 1;
    else if (status == LT_TIMEOUT) st->n_timeout += 1;
    else if (status == LT_EMPTY) st->n_empty += 1;
    else st->n_down += 1;
    st->n_rows += (unsigned long long)__popc(rowbits);
  }
  kst_end(ks);
  pdl_trigger();
}

// ------------------------------------------------------------------------------------------------ late_usum
struct UsumArgs {
  const __nv_bfloat16* own;        // [T][H] this station's routed partial (the band finish's output)
  const uint8_t* peer;             // the peer's partial as it landed: the flow layout (flow = 1) or [T][H] bf16
  __nv_bfloat16* u;                // [T][H] out: bf16(own + peer)
  int T, flow;
};

constexpr int FLOW_KB = 16;                         // k-blocks of 32 values per chunk (upst.cu FKB, rtxband FLOW_KB)

__global__ void __launch_bounds__(THREADS) late_usum(const UsumArgs a) {
  pdl_wait();
  const int T = min(max(a.T, 1), MT), n8 = T * G8;
  const size_t chunk = (size_t)T * FLOW_KB * 64 + 16;               // a chunk and its marker
  for (int i = threadIdx.x; i < n8; i += THREADS) {                 // row t, values 8 g .. 8 g + 7
    const int t = i / G8, g = i % G8, kb = g / 4, m = g % 4;
    const uint4 o = reinterpret_cast<const uint4*>(a.own)[i];
    uint32_t pw[4];
    if (a.flow) {                                   // pair q of these 8 values: fragment q, word m of the k-block's row
      const uint8_t* row = a.peer + (size_t)(kb / FLOW_KB) * chunk + (size_t)((kb % FLOW_KB) * T + t) * 64;
#pragma unroll
      for (int q = 0; q < 4; q++) pw[q] = *reinterpret_cast<const uint32_t*>(row + 16 * q + 4 * m);
    } else {
      const uint4 p = reinterpret_cast<const uint4*>(a.peer)[i];
      pw[0] = p.x; pw[1] = p.y; pw[2] = p.z; pw[3] = p.w;
    }
    const uint32_t ow_[4] = {o.x, o.y, o.z, o.w};
    uint32_t uw[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float lo = __fadd_rn(__uint_as_float(ow_[q] << 16), __uint_as_float(pw[q] << 16));
      const float hi = __fadd_rn(__uint_as_float(ow_[q] & 0xFFFF0000u), __uint_as_float(pw[q] & 0xFFFF0000u));
      const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
      uw[q] = *reinterpret_cast<const uint32_t*>(&p);
    }
    reinterpret_cast<uint4*>(a.u)[i] = make_uint4(uw[0], uw[1], uw[2], uw[3]);
  }
  pdl_trigger();
}

#if defined(LATE_EMU)
template <typename Args>
int launch(void (*kernel)(const Args), const Args& args, void*, int) {
  late_emu::run_block(THREADS, [&] { kernel(args); });
  return 0;
}
#else
template <typename Args>
int launch(void (*kernel)(const Args), const Args& args, cudaStream_t stream, int pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(THREADS);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args);
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}
#endif
#endif  // __CUDACC__ || LATE_EMU

}  // namespace late

extern "C" {

// ctypes mirrors of the argument blocks (latetier.py _Send / _Land)
struct LateSendC {
  void* seg; void* st; const void* lslot; const void* lw; const void* x;
  int T, layer, flags, e_min;
  float alpha, beta;
  int slot;
};
struct LateLandC {
  void* seg; void* st; const void* u; const void* v_dev; const void* mfix; const void* g; void* xl; void* coef;
  int T, v_bf16;
  float eps;
  int layer;
  unsigned long long timeout_ns;
};

struct LateTakeC {
  void* seg; void* st; const void* mfix; void* vout;
  int T, layer;
  unsigned long long timeout_ns;
  int slot;
  void* lcount;
  const void* lmask; const void* cids; const void* cw; const void* cmean;
  int ne;
};
struct LateUsumC {
  const void* own; const void* peer; void* u;
  int T, flow;
};
struct LatePostC {
  void* seg; void* st; const void* ids; const void* w; const void* rows; const void* row_map; const void* bank_map;
  const void* band_map; const void* roww; const void* x; void* cnt;
  int T, layer, flags, e_min;
  float alpha, beta;
  int slot, lfrom, lto, cap, ne, ids64, w_bf16;
};
struct LateTakePC {
  void* seg; void* st; void* vout; void* lhist;
  unsigned long long timeout_ns;
  int T, layer, slot, final_wait;
  void* send;
};

#if defined(LATE_EMU)
typedef void* late_stream_t;
#else
typedef cudaStream_t late_stream_t;
#endif
static_assert(sizeof(LateSendC) == sizeof(late::SendArgs), "send argument block");
static_assert(sizeof(LateLandC) == sizeof(late::LandArgs), "landing argument block");
static_assert(sizeof(LateTakeC) == sizeof(late::TakeArgs), "take argument block");
static_assert(sizeof(LateUsumC) == sizeof(late::UsumArgs), "usum argument block");
static_assert(sizeof(LatePostC) == sizeof(late::PostArgs), "post argument block");
static_assert(sizeof(LateTakePC) == sizeof(late::TakePArgs), "prefix take argument block");

int late_send(const LateSendC* a, void* stream, int pdl) {
  return late::launch(late::late_send, *reinterpret_cast<const late::SendArgs*>(a), (late_stream_t)stream, pdl);
}

int late_land(const LateLandC* a, void* stream, int pdl) {
  return late::launch(late::late_land, *reinterpret_cast<const late::LandArgs*>(a), (late_stream_t)stream, pdl);
}

int late_take(const LateTakeC* a, void* stream, int pdl) {
  return late::launch(late::late_take, *reinterpret_cast<const late::TakeArgs*>(a), (late_stream_t)stream, pdl);
}

int late_usum(const LateUsumC* a, void* stream, int pdl) {
  return late::launch(late::late_usum, *reinterpret_cast<const late::UsumArgs*>(a), (late_stream_t)stream, pdl);
}

int late_post(const LatePostC* a, void* stream, int pdl) {
  return late::launch(late::late_post, *reinterpret_cast<const late::PostArgs*>(a), (late_stream_t)stream, pdl);
}

int late_takep(const LateTakePC* a, void* stream, int pdl) {
  return late::launch(late::late_takep, *reinterpret_cast<const late::TakePArgs*>(a), (late_stream_t)stream, pdl);
}

// K31_LATE_STAMPS: the ring of the late kernels' stamps (tab [ring][128][8][4] u64, device memory, zeroed), the
// lockstep's step counter (device u64), steps [ring] (device u64, -1 at start), the latch mask (a forward is stamped
// when step & mask == 0) and the ring's length. tab null: stamps off. Returns a CUDA error code (0: set).
int late_set_stamps(void* tab, const void* step, void* steps, unsigned long long mask, unsigned long long ring) {
  if (tab != nullptr && (step == nullptr || steps == nullptr || ring == 0)) return 1;
#if defined(LATE_EMU)
  late::g_kst = reinterpret_cast<unsigned long long*>(tab);
  late::g_kstep = reinterpret_cast<const unsigned long long*>(step);
  late::g_ksteps = reinterpret_cast<unsigned long long*>(steps);
  late::g_kmask = mask;
  late::g_kring = ring;
  return 0;
#else
  unsigned long long* t = reinterpret_cast<unsigned long long*>(tab);
  const unsigned long long* sp = reinterpret_cast<const unsigned long long*>(step);
  unsigned long long* ss = reinterpret_cast<unsigned long long*>(steps);
  cudaError_t e = cudaMemcpyToSymbol(late::g_kstep, &sp, sizeof(sp));
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(late::g_ksteps, &ss, sizeof(ss));
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(late::g_kmask, &mask, sizeof(mask));
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(late::g_kring, &ring, sizeof(ring));
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(late::g_kst, &t, sizeof(t));     // (last: it turns them on)
  return (int)e;
#endif
}

// One stamp (start: which 0, end: 1) of the piece kid of layer `layer`, on the stream (a one-thread kernel).
int late_kstamp(int layer, int kid, int which, void* stream) {
  const late::KstampArgs a{layer, kid, which};
#if defined(LATE_EMU)
  late_emu::run_block(32, [&] { late::late_kstamp(a); });
  return 0;
#else
  late::late_kstamp<<<1, 32, 0, (late_stream_t)stream>>>(a);
  return (int)cudaGetLastError();
#endif
}

#if defined(LATE_EMU)
int late_map(void* host, long long, void** dev) {          // host memory is the "device" memory here
  *dev = host;
  return 0;
}
int late_unmap(void*) { return 0; }
#else

// The segment's pages pinned and mapped for the GPU (anonymous mmap from the engine; the pool uses the host address).
int late_map(void* host, long long bytes, void** dev) {
  cudaError_t e = cudaHostRegister(host, (size_t)bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
  if (e != cudaSuccess) return (int)e;
  e = cudaHostGetDevicePointer(dev, host, 0);
  return (int)e;
}

int late_unmap(void* host) { return (int)cudaHostUnregister(host); }
#endif

// What a Python caller needs of cpustage_seg2.h, so that it never restates an offset: [segment bytes, door, state, done,
// job, job bytes, x, x stride, result, result bytes, slots, records per job, rows, H, blocks, magic, sizeof(CpuJob2),
// offsetof slot, offsetof w, state block bytes, threads; the anytime job's: taken, cand, cand bytes, prefix, prefix
// bytes, the progress word's offset in a done line, records a job at most, candidate picks a job, sizeof(CpuCand3),
// the take's histogram words a layer]
void late_layout(long long* out) {
  out[0] = CPUSEG2_BYTES; out[1] = CPUSEG2_OFF_DOOR; out[2] = CPUSEG2_OFF_STATE; out[3] = CPUSEG2_OFF_DONE;
  out[4] = CPUSEG2_OFF_JOB; out[5] = CPUSEG2_JOB_BYTES; out[6] = CPUSEG2_OFF_X; out[7] = CPUSEG2_X_STRIDE;
  out[8] = CPUSEG2_OFF_RES; out[9] = CPUSEG2_RES_BYTES; out[10] = CPUSEG2_NSLOT; out[11] = CPUSEG2_PMAX;
  out[12] = CPUSEG_MAXT; out[13] = CPUSEG_H; out[14] = CPUSEG_KB; out[15] = (long long)CPUSEG2_MAGIC;
  out[16] = (long long)sizeof(CpuJob2); out[17] = (long long)offsetof(CpuJob2, slot);
  out[18] = (long long)offsetof(CpuJob2, w); out[19] = (long long)sizeof(late::LateState); out[20] = late::THREADS;
  out[21] = CPUSEG3_OFF_TAKEN; out[22] = CPUSEG3_OFF_CAND; out[23] = CPUSEG3_CAND_BYTES; out[24] = CPUSEG3_OFF_PREFIX;
  out[25] = CPUSEG3_PREFIX_BYTES; out[26] = CPUSEG3_PROG_OFF; out[27] = CPUSEG3_CAPMAX; out[28] = CPUSEG3_CMAX;
  out[29] = (long long)sizeof(CpuCand3); out[30] = late::LH;
}

// Host twins of the send's arithmetic (CPU tests; the kernel runs the same functions):
//   the T rows x [T][3584] (float values of bf16) -> row-planar int8 codes xq [T][3584] and exponent bytes xe [T][112]
void late_host_quant_rows(const float* x, int T, int e_min, uint8_t* xq, uint8_t* xe) {
  for (int g = 0; g < T; g++)
    for (int b = 0; b < late::KB; b++) {
      uint32_t o[8];
      xe[g * late::KB + b] = (uint8_t)late::quant_block(x + (size_t)g * late::H + 32 * b, e_min, o);
      std::memcpy(xq + (size_t)g * late::H + 32 * b, o, 32);
    }
}

//   the job header bytes (CPUSEG2_JOB_BYTES, zero-padded) the send writes
void late_host_header(unsigned long long seq, int layer, int T, const int* lslot, const float* lw, int flags, int e_min,
                      float alpha, float beta, uint8_t* out) {
  int n = 0;
  while (n < late::PM && lslot[n] >= 0) n++;
  std::memset(out, 0, CPUSEG2_JOB_BYTES);
  CpuJob2 h;
  std::memset(&h, 0, sizeof(h));
  late::fill_header(&h, cpuseg_tag(seq, (uint32_t)layer, (uint32_t)T), n, T, layer, flags, e_min, alpha, beta, lslot,
                    lw);
  std::memcpy(out, &h, sizeof(h));
}

//   a row's coefficients from its four sums (has, cb, ra, rb); rows = the job's rows exist
void late_host_coef(const float* sums, int rows, float eps, float* coef) {
  late::row_coef(sums[0], sums[1], sums[2], sums[3], rows != 0, eps, coef);
}

// The segment's control words from a CPU thread (the bind's self-check, the tests' stand-in pool): acquire loads and
// release stores, as the pool and the kernels use them.
unsigned long long late_host_get(const uint8_t* seg, long long off) {
  return __atomic_load_n(reinterpret_cast<const unsigned long long*>(seg + off), __ATOMIC_ACQUIRE);
}
void late_host_set(uint8_t* seg, long long off, unsigned long long v) {
  __atomic_store_n(reinterpret_cast<unsigned long long*>(seg + off), v, __ATOMIC_RELEASE);
}
// Spin until the u64 at off holds v (0) or timeout_ns passed (1).
int late_host_wait(const uint8_t* seg, long long off, unsigned long long v, long long timeout_ns) {
  timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  for (unsigned n = 1;; n++) {
    if (late_host_get(seg, off) == v) return 0;
    if ((n & 255) == 0) {
      clock_gettime(CLOCK_MONOTONIC, &t1);
      if ((t1.tv_sec - t0.tv_sec) * 1000000000ll + (t1.tv_nsec - t0.tv_nsec) > timeout_ns) return 1;
    }
  }
}

}  // extern "C"
