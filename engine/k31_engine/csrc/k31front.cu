// K31_NOPREP_FRONT (docs/front.md): the routing chain of a decode-size MoE call in one CTA, from the router's logits to
// MegaMoE's routing inputs. It replaces four launches in a row: vLLM's grouped top-k, the lockstep's owner mask, unitk's
// plan and the index half of vLLM's prep kernel (the x half is in the latent down's epilogue: noprep.py).
//   1. vLLM's sigmoid grouped top-k for one group, 896 experts, top 16, with vLLM's arithmetic (as noprep_plan.cu, which
//      this file starts from: the scoring and the routing weights are vLLM's csrc/moe/grouped_topk_kernels.cu, image
//      commit 266e88c05; Apache-2.0, LICENSE.vllm here; adapted there from TensorRT-LLM and FlashInfer). vLLM's
//      selection orders the keys (twiddled biased score << 32 | 65535 - id), a strict total order, so any exact top 16
//      of it is vLLM's: the 16th largest lane maximum bounds a candidate set that is ranked directly (or, past 64
//      candidates, 16 rounds of the warp maximum).
//   2. the owner mask (K31_LS): a pick of an expert this station does not own loses its id (-1); its weight stays, so
//      the ranks below are among all 16 picks of the row (lockstep.py mask).
//   3. unitk's plan (k31_engine/unitk.py, non-PRE mode, ALLROWS or not), the same function of the same inputs: ranks
//      (by weight, ties by position), candidates (no resident row, a bank record, rank < strong), the distinct
//      candidate experts by their largest weight (ties: lower id) into the first `cap` slots, the stage list, the
//      call's row ids; the residency's pending rows (K31_ACCEPTED: ids and w^2, or K31_SCORE_INT's integer q^2; with
//      psrc the ids before the owner mask) and pick counts.
//   4. MegaMoE's index half in its symmetric buffer: the row ids as int64 and the weights as float32, padding rows
//      unrouted (-1 and 0.0), as vLLM's prep kernel writes them.
//   5. K31_FRONT_HINT (FrontArgs.seg): beside 2-4, on four other warps, the RTX band's plan of the call (band_wplan.cuh:
//      the picks that the band serves, for the cut-mean) and its hint to the RTX, as band_plan_hint_w
//      (sidecar/band/rtxband_fused.cu) makes them on the masked ids: no hint kernel of its own after this one.
// Built without fast math (vLLM's _moe_C is: IEEE division, no flush to zero; FMA contraction on).
#include <cuda/std/cmath>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "band_gb300.cuh"     // (sidecar/band: the mailbox, the band's state block)
#include "band_wplan.cuh"

namespace {

constexpr int E = 896;          // experts
constexpr int K = 16;           // picks per row
constexpr int MAXT = 8;         // rows per call (the int8 latent down with prep's x half takes 1..8)
constexpr int SP = 4;           // unitk: candidate ranks considered (strong <= SP)
constexpr int SLOTS = 16;       // staging slots per call
constexpr int WARPS = 16, THREADS = 32 * WARPS;
constexpr int STEP_WARPS = 8;   // the warps that go on after the picks (one per row)
constexpr int CHUNKS = E / 32;  // experts per lane and row
constexpr int CAND = 32;        // candidates per warp
constexpr float QUICK_ERR = 1.0e-5F;   // above the quick score's largest error
constexpr unsigned FULL = 0xffffffffu;
constexpr unsigned long long ACC_NS = 50000000ull;   // K31_HQ: sums that never complete (50 ms; the kernel then goes on)

struct FrontArgs {           // (noprep.py _Front: the same fields in the same order)
  const float* logits;       // [T, E] float32, contiguous, 16-byte aligned
  const float* bias;         // [E] float32 (e_score_correction_bias)
  const int8_t* mine;        // [E] 1 where this station owns the expert, or null (no owner mask)
  const int* row_map;        // [E] resident row or -1
  const int* bank_map;       // [E] bank index or -1
  int* stats;                // [4] pick counts, or null (no residency inputs)
  int* pid;                  // the pending rows: [16, K] ids
  void* pw;                  // [16, K] float32 w^2, or int64 q^2 (pw_int)
  int* pt;                   // [1] rows
  const uint8_t* pad;        // [T] bool (vLLM's is_padding) or null
  float* out_w;              // [T, K] routing weights
  int* out_ids;              // [T, K] expert ids after the owner mask
  int* rows;                 // [T, K] the call's row ids (unitk's out)
  int* stage;                // [SLOTS] bank index per slot or -1
  long long* mm_idx;         // MegaMoE's topk_idx (int64), row stride mm_idx_sm
  float* mm_w;               // MegaMoE's topk_weights (float32), row stride mm_w_sm
  long long mm_idx_sm, mm_w_sm, pad_sm;
  int T, strong, S, resmax, renorm, cap, allrows, pw_int, psrc;
  float scale;
  // K31_FRONT_HINT (seg null: none): the band's plan and hint of the call
  uint8_t* seg;              // the band's mailbox segment
  bandgb::GbState* gst;      // its state block
  const int* band_map;       // [E] band store slot or -1
  int* served;               // [T, K]: 1 where the band serves the pick
  int* bstats;               // [3]: picks served, past the call's experts, all picks
  float prior[8];            // row t's prior chance of being accepted (prior_on)
  int prior_on, ne;          // ne: the most experts per call
  // K31_BAND_SEND_AUX (done null: none): this word gets the call's sequence (done_tag + 256 x *seq_ctr, the lockstep's
  // forward counter) once the picks (out_ids, out_w) are out, for the band's send, which holds its SM already
  unsigned long long* done;
  const unsigned long long* seq_ctr;
  unsigned long long done_tag;
  // K31_HQ (acc null: the logits): the router's sums as duo/hq.cu adds them up, [MAXT][E] int64: (the value in units of
  // 2^-acc_fx) << acc_bits, + 1 per contribution, complete at acc_n of them; polled here (nothing orders this kernel behind
  // the one that computes them), and cleared for the next call
  long long* acc;
  int acc_fx, acc_bits, acc_n;
  int hint2;                 // K31_BAND_HINT_DOOR: the hint as six words in the doorbell's line (band_mailbox.h DOOR_HINT2)
  unsigned long long* stamps;        // the call's row of the lockstep's phase stamps (lockstep.py PCOLS; null: none), on the
  unsigned stamp_mask, pad2;         // forwards with (*seq_ctr & stamp_mask) == 0: [19] the sums seen, [20] the picks, [21]
                                     // the word, [22] the band's hint out, [23] the early word (K31_FRONT_EARLY)
  // K31_FRONT_EARLY (with done; null: none): this word gets the same sequence as done once the picks (out_ids, out_w)
  // are out, right after step 3a, by warp 12 (front_early): the band's send plans from them before steps 3c-4 end
  unsigned long long* early;
};

// where the dry pass (K31_HQ) puts what the real one gives out: nothing reads it
__device__ __align__(16) unsigned long long front_dry[8 * 16 + 8];
constexpr int JMAX = 5;                  // blocks of a joint launch (front_kernel_joint)
__device__ float front_lg[JMAX][MAXT * E];      // (the slow path's: the logits, by block)

#ifdef FRONT_STAMPS     // (tests, tests/test_hq_gpu.py: a build of its own) when each call with a seq_ctr got where
__device__ unsigned long long front_stamps[4097][8];      // ([4096]: the dry pass's)
#define STAMP(t, k) do { if (tid == (t) && a.seq_ctr) front_stamps[stamp_seq][k] = bandmb::globaltimer(); } while (0)
#else
#define STAMP(t, k) ((void)0)
#endif

// ------------------------------------------------------------------------------- vLLM's scoring (copied, see top)
__device__ inline float sigmoid_accurate(float x) { return 0.5f * tanhf(0.5f * x) + 0.5f; }

__device__ __forceinline__ void preprocess_score(float input_float, float bias, float& unbiased_score,
                                                 float& selection_score) {
  unbiased_score = 0.0F;
  selection_score = -INFINITY;
  if (!cuda::std::isfinite(input_float) || !cuda::std::isfinite(bias)) {
    return;
  }
  float const unbiased = sigmoid_accurate(input_float);
  float const biased = unbiased + bias;
  unbiased_score = unbiased;
  selection_score = biased == 0.0F ? 0.0F : biased;
}

// the selection score within QUICK_ERR (of 1e-6, the sigmoid's approximate exp and division; the bias's sum)
__device__ __forceinline__ float quick_score(float x, float b) {
  float e, r;
  if (!cuda::std::isfinite(x) || !cuda::std::isfinite(b)) return -INFINITY;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634F));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0F + e));
  return r + b;
}

// cub::Traits<float>::TwiddleIn / TwiddleOut: order-preserving unsigned bits of a float
__device__ __forceinline__ uint32_t twiddle_in(float v) {
  const uint32_t b = __float_as_uint(v);
  return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
__device__ __forceinline__ float twiddle_out(uint32_t b) {
  return __uint_as_float(b ^ ((b & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu));
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
  const uint32_t hi = static_cast<uint32_t>(v >> 32), lo = static_cast<uint32_t>(v);
  const uint32_t mh = __reduce_max_sync(FULL, hi);
  const uint32_t ml = __reduce_max_sync(FULL, hi == mh ? lo : 0u);
  return (static_cast<uint64_t>(mh) << 32) | ml;
}

// the named barriers: warps 0-7 (the steps after the picks), warps 8-11 (the band's plan)
__device__ __forceinline__ void bar_band() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void bar_steps() { asm volatile("bar.sync 2, 256;" ::: "memory"); }

// 5. warps 8-11, with the router's picks (ids, weights) and the maps in shared memory; hseq: the first HINT2_WORDS threads',
// the last hint's sequence. real: as in the kernel below (else everything given out goes to front_dry)
__device__ __forceinline__ void front_band(const FrontArgs& a, const int* ids_s, const float* w_s, bool real,
                                           const int16_t* rm_s, const int16_t* bd_s, const int8_t* own_s,
                                           unsigned long long hseq) {
  using namespace bandgb;
  __shared__ bandplan::WPlan P;
  __shared__ int hint_s[1 + bandplan::NE];
  const int q = threadIdx.x - 32 * STEP_WARPS, NP = a.T * K;
  int e = -1, b = -1;
  float w = 0.0F;
  if (q < NP) {
    const int id = ids_s[q];
    w = w_s[q];
    const bool in = id >= 0 && id < E;
    const int i = in ? id : 0, r = rm_s[i], s = bd_s[i];
    const bool own = own_s[i] != 0;
    if (in && own) {
      e = id;
      if (r < 0 && s >= 0) b = s;
    }
  }
  P.e[q] = e;
  P.w[q] = w;
  P.b[q] = b;
  P.eb[q] = b >= 0 ? e : -1;
  if (q <= bandplan::NE) hint_s[q] = 0;
  if (q == 0) {
    P.n = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) P.pr[r] = a.prior[r];
  }
  bar_band();
  bandplan::plan<4>(P, NP, a.ne, a.prior_on != 0, q >> 5, [] { bar_band(); });
  const int n_exp = min(P.n, a.ne);
  if (q < P.n && P.lp[q] < n_exp) hint_s[1 + P.lp[q]] = P.lb[q];
  if (q == 0) hint_s[0] = n_exp;
  const bool in = q < NP, band = in && b >= 0, sv = band && bandplan::wplace(P, q) < a.ne;
  bar_band();
  if (n_exp > 0 || !real) {                      // bandgb::hint_body, on these threads
    if (a.hint2 != 0) {                          // nothing to fence: every word carries the hint's number
      uint8_t* const line = real ? a.seg + OFF_DOOR + DOOR_HINT2 : reinterpret_cast<uint8_t*>(front_dry + 40);
      if (q < HINT2_WORDS) st_relaxed_sys_u64(line + 8 * q, hint2_word(hseq + 1, hint_s + 1, hint_s[0], q));
    } else {
      int* const hl = real ? reinterpret_cast<int*>(a.seg + OFF_HINT) : reinterpret_cast<int*>(front_dry);
      if (q < 1 + HINT_MAX) hl[q] = hint_s[q];
      if (real) fence_sys();
      bar_band();
      uint8_t* const door = real ? a.seg + OFF_DOOR + DOOR_HINT : reinterpret_cast<uint8_t*>(front_dry + 32);
      if (q == 0) st_release_sys_u64(door, ((hseq + 1) << 8) | (unsigned long long)(hint_s[0] & 0xFF));
    }
    if (q == 0) {
      (real ? a.gst->hint_seq : front_dry[33]) = hseq + 1;
      (real ? a.gst->t_hint : front_dry[34]) = globaltimer();
    }
  }
  int* const dry = reinterpret_cast<int*>(front_dry);
  if (in && a.served != nullptr) *(real ? a.served + q : dry + q) = sv ? 1 : 0;
  if (a.bstats != nullptr) {
    const int ns = __popc(__ballot_sync(FULL, sv)), nb = __popc(__ballot_sync(FULL, band));
    const int na = __popc(__ballot_sync(FULL, in && e >= 0));
    int* const bs = real ? a.bstats : dry + 128;
    if ((q & 31) == 0) {
      atomicAdd(bs + 0, ns);
      atomicAdd(bs + 1, nb - ns);
      atomicAdd(bs + 2, na);
    }
  }
}

// K31_FRONT_EARLY (a.early): warp 12, idle after the picks, gives the band's send the call's picks as soon as step 3a has
// them: the ids after the owner mask and the weights into out_ids / out_w (the same values step 4 writes again), then the
// early word with the call's sequence (seq: thread 0's, through shared memory). The send's plan needs nothing of steps 3c-4
// (the slots, the rows, MegaMoE's index half); its cut picks' rows wait for the word itself (rtxband_fused.cu
// FrontWait.rword). real: as in the kernel below (the dry pass's go to front_dry, its word too)
__device__ __forceinline__ void front_early(const FrontArgs& a, const int* ids_s, const float* w_s, const int8_t* own_s,
                                            bool real, unsigned long long seq) {
  const int lane = threadIdx.x & 31, NP = a.T * K;
  int* const dry = reinterpret_cast<int*>(front_dry);
#pragma unroll 1
  for (int p = lane; p < NP; p += 32) {
    const int id = ids_s[p];
    const bool in = id >= 0 && id < E;
    const bool valid = in && own_s[in ? id : 0] != 0;  // (as step 3a: a pick of an expert this station does not own: -1)
    *(real ? a.out_ids + p : dry + 2 * p) = valid ? id : -1;
    *(real ? a.out_w + p : reinterpret_cast<float*>(dry + 2 * p)) = w_s[p];
  }
  __syncwarp();
  if (lane == 0) {
    if (real) __threadfence();
    bandmb::st_release_gpu_u64(real ? a.early : front_dry + 8 * 16 + 1, a.done_tag + 256ull * seq);
    if (real && a.stamps != nullptr && (seq & a.stamp_mask) == 0ull) a.stamps[23] = bandmb::globaltimer();
  }
}

// Steps, each behind a barrier of the block (T rows, K = 16 picks):
//   a lane's 10 or 14 logits of a row's 896 (2 or 3 warps a row), in registers, and a quick score of each (sigmoid within 1e-6,
//   plus the bias); each warp's 6th or 8th largest of its lanes' largest: at least 16 of the row's are no smaller than the
//   least of those, so the row's candidates are the quick scores above that (less the error): 18 to 40 of 896;
//   each warp packs its candidates and scores them as vLLM does;
//   their ranks in the row: the 16 picks;
//   a warp per row: the weights, the picks' ranks and places; from there on warps 0-7 go on by themselves.
// A row with more than CAND candidates in a warp (ties) takes 16 rounds of the maximum instead. What lies between the sums and
// the word is a chain of small steps, each waiting for the one before: so loops are unrolled (their turns side by side), and
// the dry pass has brought the code in.
// pt_rows: the pending rows' count (the call's rows, or the whole batch's: front_kernel_joint)
template <bool BAND, bool ACC, int WPR>          // WPR: the scoring's warps a row: 3 (up to 5 rows) or 2
__device__ __forceinline__ void front_body(const FrontArgs& a, int pt_rows) {
  __shared__ float bias_s[E];
  __shared__ int16_t rm_s[E], bm_s[E], bd_s[BAND ? E : 1];   // the maps and the owner mask
  __shared__ int8_t own_s[E];
  __shared__ uint8_t pad_s[MAXT];
  __shared__ unsigned tau_s[WARPS];              // per warp: the bound (a score's bits in order)
  __shared__ int cn_s[WARPS], ce_s[WARPS][CAND]; // per warp: its candidates (their number; experts, logits, keys)
  __shared__ float cx_s[WARPS][CAND];
  __shared__ uint64_t ck_s[WARPS][CAND], wb_s[WARPS];
  __shared__ int slow_s;                         // a warp has more than CAND
  __shared__ int ids_s[MAXT * K];                // the picks: expert, unbiased score, whether it has a score, weight
  __shared__ float un_s[MAXT * K], w_s[MAXT * K];
  __shared__ uint8_t fin_s[MAXT * K];
  __shared__ int ent_e[MAXT * SP], ent_b[MAXT * SP], ent_slot[MAXT * SP];
  __shared__ float ent_w[MAXT * SP], ent_score[MAXT * SP];
  __shared__ uint8_t ent_c[MAXT * SP], ent_first[MAXT * SP];
  __shared__ int stage_s[SLOTS], hold_s[SLOTS];  // per slot: bank index, expert
  __shared__ int cnt_s[3];                       // resident, staged, valid picks
  __shared__ int any_s;                          // a pick is to be staged
  __shared__ unsigned long long seq_s;           // thread 0's forward counter, for the early word (K31_FRONT_EARLY)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int T = a.T, NE = T * SP;
  constexpr int wpr = WPR, MAXV = (CHUNKS + WPR - 1) / WPR;      // a lane's logits
  const int row = WPR == 3 ? warp * 11 >> 5 : warp >> 1, part = warp - row * wpr;
  const bool on = row < T;                       // this lane's experts of the row: lane + 32 (part + wpr i), i < MAXV
#ifdef FRONT_STAMPS
  const unsigned stamp_call = a.seq_ctr && (tid == 0 || tid == 256) ? (unsigned)*(const volatile unsigned long long*)a.seq_ctr & 4095u : 0u;
  unsigned stamp_seq = stamp_call;
#endif
  STAMP(0, 0);
  unsigned long long seq = 0ull, hseq = 0ull;    // thread 0's: the forward counter (K31_BAND_SEND_AUX); from 256: the hints'
  bool stp = false;                              // thread 0's and 256's: this forward is stamped
  if constexpr (BAND)
    if (tid >= 32 * STEP_WARPS && tid < 32 * STEP_WARPS + bandmb::HINT2_WORDS) hseq = *(const volatile unsigned long long*)&a.gst->hint_seq;

  // what no kernel of this forward changes, before anything is waited for
#pragma unroll 1
  for (int i = tid; i < E; i += THREADS) {
    const int r = a.row_map[i], b = a.bank_map[i], m = a.mine == nullptr ? 1 : a.mine[i];
    const float bi = a.bias[i];
    rm_s[i] = (int16_t)r;
    bm_s[i] = (int16_t)b;
    if constexpr (BAND) bd_s[i] = (int16_t)a.band_map[i];
    own_s[i] = (int8_t)m;
    bias_s[i] = bi;
  }
  if (tid < T) pad_s[tid] = a.pad != nullptr && a.pad[static_cast<long long>(tid) * a.pad_sm] != 0;
  if (ACC && tid >= 32 && tid < 39) {            // the pages of what it will write (a load each; nothing waits for it)
    const void* pg = tid == 32 ? (const void*)a.rows : tid == 33 ? (const void*)a.out_ids : tid == 34 ? (const void*)a.out_w :
                     tid == 35 ? (const void*)a.mm_idx : tid == 36 ? (const void*)a.mm_w : tid == 37 ? (const void*)a.stage :
                     a.done != nullptr ? (const void*)a.done : (const void*)a.stage;
    unsigned dummy;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(dummy) : "l"(pg) : "memory");
  }
  __syncthreads();
  float bv[MAXV];                                // their biases
#pragma unroll
  for (int i = 0; i < MAXV; ++i) bv[i] = part + wpr * i < CHUNKS ? bias_s[lane + 32 * (part + wpr * i)] : 0.F;

  // K31_HQ: this kernel is there before the sums are. Until they are complete it runs its own code once on whatever they
  // hold, all it gives out going to front_dry: its code, its arguments and the memory's pages are then warm. (While the merged
  // kernel loads its weights one load takes 2-4 us, a load of code or of a constant too: so the second pass should run no
  // instruction up to its word that the first did not)
#pragma unroll 1
  for (int pass = ACC ? 0 : 1; pass < 2; ++pass) {
  int real_i = !ACC || pass != 0;
  asm volatile("mov.u32 %0, %0;" : "+r"(real_i));                    // (no second copy of the loop's body for the dry pass)
  const bool real = real_i != 0;
#ifdef FRONT_STAMPS
  stamp_seq = real ? stamp_call : 4096u;
#endif
  if (!ACC) {
    asm volatile("griddepcontrol.wait;" ::: "memory");               // the router's logits are visible
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the stager may be placed (it waits for this end)
    if (tid == 0 && a.seq_ctr != nullptr) seq = *(const volatile unsigned long long*)a.seq_ctr;
  }
  // 1a. this lane's logits
  float xv[MAXV], qv[MAXV];
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    xv[i] = 0.F;
    qv[i] = -INFINITY;
  }
  if (on) {
    if constexpr (ACC) {                         // the sums, polled until they are complete
      const unsigned msk = (1u << a.acc_bits) - 1u, full = (unsigned)a.acc_n;
      const float fx = __uint_as_float((uint32_t)(127 - a.acc_fx) << 23);
      const unsigned long long t0 = bandmb::globaltimer();
      const long long* p0 = a.acc + row * E + lane + 32 * part;
#pragma unroll 1
      for (;;) {
        long long v[MAXV];
#pragma unroll
        for (int i = 0; i < MAXV; ++i) {
          v[i] = (long long)full;
          if (part + wpr * i < CHUNKS) asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v[i]) : "l"(p0 + 32 * wpr * i) : "memory");
        }
        // (the counter moved on before the merged kernel began: with the sums it made, this round reads the forward's)
        if (tid == 0 && a.seq_ctr != nullptr) asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(seq) : "l"(a.seq_ctr) : "memory");
        bool all = true;
#pragma unroll
        for (int i = 0; i < MAXV; ++i) {
          all &= ((unsigned)v[i] & msk) == full;
          xv[i] = __ll2float_rn(v[i] >> a.acc_bits) * fx;
        }
        if (all || !real || bandmb::globaltimer() - t0 >= ACC_NS) break;
      }
    } else {
      const float* p0 = a.logits + row * E + lane + 32 * part;
#pragma unroll
      for (int i = 0; i < MAXV; ++i)
        if (part + wpr * i < CHUNKS) xv[i] = p0[32 * wpr * i];
    }
  }
  STAMP(0, 2);
  if (ACC && tid == 0 && a.stamps != nullptr) {
    stp = real && (seq & a.stamp_mask) == 0ull;
    if (stp) a.stamps[19] = bandmb::globaltimer();
  }
  // 1b. their quick scores; this warp's bound: the `kr`th largest of its lanes' largest
  if (on) {
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < MAXV; ++i) {
      if (part + wpr * i < CHUNKS) qv[i] = quick_score(xv[i], bv[i]);
      m = fmaxf(m, qv[i]);
    }
    unsigned mm = twiddle_in(m), tw = 0;
#pragma unroll
    for (int k = wpr == 3 ? 6 : 8; k > 0; --k) {                     // (of 3 warps or of 2: 18 or 16 of the row's)
      const unsigned r = __reduce_max_sync(FULL, mm);
      if (r != 0) tw = r;                                            // (0: every lane's is behind: all 32 are >= tw)
      if (mm == r) mm = 0;
    }
    if (lane == 0) tau_s[warp] = tw;
  }
  if (tid < WARPS) cn_s[tid] = 0;
  if (tid == 0) slow_s = 0;
  if (tid < SLOTS) stage_s[tid] = hold_s[tid] = -1;
  if (tid < 3) cnt_s[tid] = 0;
  if (tid == 0) any_s = 0;
  __syncthreads();
  STAMP(0, 3);
  if (ACC && real && tid == 0)                   // (not before: what it places must not take the merged kernel's SMs)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // 1c. the warp's candidates, packed: candidate j on lane j from here; its key as vLLM orders them: (selection score, lower id
  // first), 0 where there is none
  int nc = 0, ce = 0;
  float cu = 0.F, cs = 0.F;
  uint64_t ck = 0;
  if (on) {
    unsigned tu = tau_s[row * wpr];
#pragma unroll
    for (int p = 1; p < 3; ++p)
      if (p < wpr) tu = min(tu, tau_s[row * wpr + p]);
    const float bound = twiddle_out(tu) - 2.0F * QUICK_ERR;
    const unsigned below = (1u << lane) - 1u;
#pragma unroll
    for (int i = 0; i < MAXV; ++i) {
      const bool is = part + wpr * i < CHUNKS && qv[i] >= bound;
      const unsigned bits = __ballot_sync(FULL, is);
      const int at = nc + __popc(bits & below);
      if (is && at < CAND) {
        ce_s[warp][at] = lane + 32 * (part + wpr * i);
        cx_s[warp][at] = xv[i];
      }
      nc += __popc(bits);
    }
    if (lane == 0) {
      cn_s[warp] = min(nc, CAND);
      if (nc > CAND) slow_s = 1;
    }
    __syncwarp();
    if (lane < nc) {
      ce = ce_s[warp][lane];
      preprocess_score(cx_s[warp][lane], bias_s[ce], cu, cs);
      ck = (static_cast<uint64_t>(twiddle_in(cs)) << 32) | static_cast<uint64_t>(65535 - ce);
    }
    ck_s[warp][lane] = ck;
  }
  __syncthreads();
  if (slow_s != 0 && real) {                     // any input: 16 rounds of the row's largest key not yet taken
#pragma unroll
    for (int i = 0; i < MAXV; ++i)
      if (on && part + wpr * i < CHUNKS) front_lg[blockIdx.x][row * E + lane + 32 * (part + wpr * i)] = xv[i];
    uint32_t taken = 0;
#pragma unroll 1
    for (int k = 0; k < K; ++k) {
      uint64_t best = 0;
      int bi = -1;
#pragma unroll 1
      for (int i = 0, c = part; on && c < CHUNKS; ++i, c += wpr) {
        const int e = lane + 32 * c;
        float un, se;
        preprocess_score(*(const volatile float*)(front_lg[blockIdx.x] + row * E + e), bias_s[e], un, se);
        const uint64_t kk = (static_cast<uint64_t>(twiddle_in(se)) << 32) | static_cast<uint64_t>(65535 - e);
        if (!((taken >> i) & 1u) && kk > best) {
          best = kk;
          bi = i;
        }
      }
      const uint64_t wb = warp_max_u64(best);
      if (lane == 0) wb_s[warp] = wb;
      __syncthreads();
      if (on) {
        uint64_t rb = 0;
#pragma unroll 1
        for (int p = 0; p < wpr; ++p) rb = wb_s[row * wpr + p] > rb ? wb_s[row * wpr + p] : rb;
        if (bi >= 0 && best == rb) {             // (the keys are unique: one lane of the row)
          taken |= 1u << bi;
          const int e = lane + 32 * (part + wpr * bi);
          float un, se;
          preprocess_score(*(const volatile float*)(front_lg[blockIdx.x] + row * E + e), bias_s[e], un, se);
          ids_s[row * K + k] = e;
          un_s[row * K + k] = un;
          fin_s[row * K + k] = se != -INFINITY;
        }
      }
      __syncthreads();
    }
  } else if (on && lane < nc) {                  // 1d. the candidates' ranks in the row: the first 16 are its picks
    int rank = 0;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const int w = row * wpr + p, n = p < wpr ? cn_s[w] : 0;
#pragma unroll 1
      for (int q = 0; q < n; q += 8) {           // (keys beyond a warp's last are 0)
#pragma unroll
        for (int o = 0; o < 8; ++o) rank += ck_s[w][q + o] > ck;
      }
    }
    if (rank < K) {
      const int p = row * K + rank;
      ids_s[p] = ce;
      un_s[p] = cu;
      fin_s[p] = cs != -INFINITY;
    }
  }
  if (tid == 0) seq_s = seq;                     // (K31_FRONT_EARLY: warp 12 publishes the early word with it)
  __syncthreads();
  STAMP(0, 4);
  if (stp) a.stamps[20] = bandmb::globaltimer();
  // 2 / 3a. warp t < T: row t's picks on lanes 0-15: vLLM's write_outputs (the weights), the owner mask, rows, rank within
  // the row (larger weight first, ties: lower position), candidates to stage; each rank below SP is an entry
  const bool pick = warp < T && lane < K;
  const int p = warp * K + lane;
  int id = -1, e = 0, native = -1, rank = 0;
  float w = 0.F;
  bool valid = false, cand = false;
  if (warp < T) {
    float lu = 0.F;
    bool fin = false;
    if (pick) {
      id = ids_s[p];
      fin = fin_s[p] != 0;
      if (fin) lu = un_s[p];
    }
    const unsigned finite_mask = __ballot_sync(FULL, fin);
    float sum = lu;                              // (cooperative_groups' reduce of a warp)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = sum + __shfl_xor_sync(FULL, sum, o);
    if (pick) {
      if (finite_mask == 0) {
        if (a.renorm) w = 1.0F / static_cast<float>(K);
      } else if (fin) {
        float scale = a.scale;
        if (a.renorm) scale /= sum + 1e-20F;
        w = lu * scale;
      }
      w_s[p] = w;
    }
#pragma unroll
    for (int j = 0; j < K; ++j) {
      const float wj = __shfl_sync(FULL, w, j);
      rank += (wj > w) || (wj == w && j < lane);
    }
    if (pick) {
      const bool in = id >= 0 && id < E;
      e = in ? id : 0;
      const int nat = rm_s[e], bnk = bm_s[e];
      valid = in && own_s[e] != 0;
      native = valid ? nat : -1;
      cand = valid && nat < 0 && bnk >= 0 && rank < a.strong;
      e = valid ? e : 0;
      if (rank < SP) {
        const int n = warp * SP + rank;
        ent_e[n] = e;
        ent_w[n] = w;
        ent_c[n] = cand;
        ent_b[n] = valid ? bnk : -1;
      }
      if (cand) any_s = 1;
    }
  }
  __syncthreads();
  if (warp >= STEP_WARPS) {                      // warps 8-11: the band's plan; 0-7: the rest, with their own barrier
    if constexpr (BAND) {
      if (warp < STEP_WARPS + 4) front_band(a, ids_s, w_s, real, rm_s, bd_s, own_s, hseq);
      STAMP(256, 6);
      if (ACC && tid == 256 && real && a.stamps != nullptr && (*(const volatile unsigned long long*)a.seq_ctr & a.stamp_mask) == 0ull)
        a.stamps[22] = bandmb::globaltimer();
    }
    if (warp == STEP_WARPS + 4 && a.early != nullptr) front_early(a, ids_s, w_s, own_s, real, seq_s);   // warp 12
    if (real) return;
    __syncthreads();                             // (the dry pass's end)
    continue;
  }
  const bool any = any_s != 0;
  if (any) {
    const int n = tid;
    // 3c. the first entry of each candidate expert and the expert's largest weight
    if (n < NE) {
      bool first = false;
      float sc = -INFINITY;
      if (ent_c[n]) {
        first = true;
#pragma unroll 1
        for (int m = 0; m < NE; ++m) {
          if (ent_c[m] && ent_e[m] == ent_e[n]) {
            if (m < n) first = false;
            sc = ent_w[m] > sc ? ent_w[m] : sc;
          }
        }
      }
      ent_first[n] = first;
      ent_score[n] = sc;
    }
    bar_steps();
    // 3d. slots: place among the distinct candidate experts (larger weight first, ties: lower id); the stage list
    if (n < NE) {
      int slot = -1;
      if (ent_first[n]) {
        slot = 0;
#pragma unroll 1
        for (int m = 0; m < NE; ++m)
          slot += ent_first[m] && (ent_score[m] > ent_score[n] || (ent_score[m] == ent_score[n] && ent_e[m] < ent_e[n]));
        if (slot >= a.cap) slot = -1;
        if (slot >= 0) {
          stage_s[slot] = ent_b[n];
          hold_s[slot] = ent_e[n];
        }
      }
      ent_slot[n] = slot;                        // (of an expert's first entry; -1: not staged)
    }
    bar_steps();
  }
  // 4. the call's rows, MegaMoE's index half
  int out = -1;
  bool served = false;
  if (pick) {
    served = valid && native >= 0 && rank < a.resmax;
    out = served ? native : -1;
    if (any && a.allrows) {                      // the slot that holds this pick's expert (at most one does)
      int sidx = -1;
#pragma unroll 1
      for (int s = 0; s < SLOTS; ++s)
        if (hold_s[s] >= 0 && hold_s[s] == e) sidx = s;
      if (valid && native < 0 && sidx >= 0) out = a.S + sidx;
    } else if (any && cand) {                    // a candidate: its expert's slot
#pragma unroll 1
      for (int m = 0; m < NE; ++m)
        if (ent_slot[m] >= 0 && ent_e[m] == e) out = a.S + ent_slot[m];
    }
    int* const dry = reinterpret_cast<int*>(front_dry) + 2 * p;
    *(real ? a.rows + p : dry) = out;
    *(real ? a.out_ids + p : dry) = valid ? id : -1;
    *(real ? a.out_w + p : reinterpret_cast<float*>(dry)) = w;
    const bool is_pad = pad_s[warp] != 0;
    if (!real || a.mm_idx != nullptr) {          // (null: vLLM's prep kernel writes them, after this one)
      *(real ? a.mm_idx + warp * a.mm_idx_sm + lane : reinterpret_cast<long long*>(dry)) = is_pad ? -1LL : static_cast<long long>(out);
      *(real ? a.mm_w + warp * a.mm_w_sm + lane : reinterpret_cast<float*>(dry)) = is_pad ? 0.0F : w;
    }
  }
  if (tid < SLOTS) *(real ? a.stage + tid : reinterpret_cast<int*>(front_dry) + 2 * tid) = stage_s[tid];
  if (a.done != nullptr) {
    bar_steps();
    if (tid == 0) {
      if (real) __threadfence();
      bandmb::st_release_gpu_u64(real ? a.done : front_dry + 8 * 16, a.done_tag + 256ull * seq);
      if (stp) a.stamps[21] = bandmb::globaltimer();
    }
    STAMP(0, 5);
  }
  if (!real) {
    __syncthreads();                             // (the dry pass's end)
#ifdef FRONT_STAMPS
    stamp_seq = stamp_call;
#endif
    STAMP(0, 1);
    continue;
  }
  // 5. what nothing waits for: the residency's inputs; the sums cleared for the next call
  if (a.stats != nullptr) {
    if (pick) {
      const bool vs = a.psrc ? (id >= 0 && id < E) : valid;          // the pending rows' picks
      a.pid[p] = vs ? id : -1;
      if (a.pw_int) {
        const float q = fminf(floorf((vs ? w : 0.0F) * 65536.0F), 262144.0F);
        const long long qi = static_cast<long long>(q);
        static_cast<long long*>(a.pw)[p] = vs ? qi * qi : 0LL;
      } else {
        static_cast<float*>(a.pw)[p] = vs ? w * w : 0.0F;
      }
      if (served) atomicAdd(&cnt_s[0], 1);
      if (out >= a.S && out < a.S + SLOTS && native < 0 && valid) atomicAdd(&cnt_s[1], 1);
      if (valid) atomicAdd(&cnt_s[2], 1);
    }
    bar_steps();
    if (tid == 0) {
      atomicAdd(a.stats + 0, cnt_s[0]);
      atomicAdd(a.stats + 1, cnt_s[1]);
      atomicAdd(a.stats + 2, cnt_s[2] - cnt_s[0] - cnt_s[1]);
      atomicAdd(a.stats + 3, cnt_s[2]);
      if (a.pt != nullptr) *a.pt = pt_rows;
    }
  }
  if constexpr (ACC) {
#pragma unroll 1
    for (int i = tid; i < T * E / 2; i += 32 * STEP_WARPS) reinterpret_cast<uint4*>(a.acc)[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  STAMP(0, 7);
  }
}

template <bool BAND, bool ACC, int WPR>
__global__ void __maxnreg__(64) front_kernel(const FrontArgs a) {
  front_body<BAND, ACC, WPR>(a, a.T);
}

// K31_JOINT_FRONT (noprep.py front_joint): a decode batch of several requests, one block per verify block (its own rows,
// slots and stage list); the pending rows' count is the batch's, by the block whose pt is set
struct FrontJoint {
  FrontArgs a[JMAX];
  int nb, pt_rows;
};
template <int WPR>
__global__ void __maxnreg__(64) front_kernel_joint(const FrontJoint j) {
  front_body<false, false, WPR>(j.a[blockIdx.x], j.pt_rows);
}

}  // namespace

namespace {
void (*const KERNELS[8])(const FrontArgs) = {                                    // [more than 5 rows][acc][band]
    front_kernel<false, false, 3>, front_kernel<true, false, 3>, front_kernel<false, true, 3>, front_kernel<true, true, 3>,
    front_kernel<false, false, 2>, front_kernel<true, false, 2>, front_kernel<false, true, 2>, front_kernel<true, true, 2>};
}

extern "C" {

int k31_front_args_bytes() { return (int)sizeof(FrontArgs); }
// K31_FRONT_EARLY: where FrontArgs.early lies (noprep.py _Front.early.offset; tests/test_front_early_cpu.py)
int k31_front_early_offset() { return (int)offsetof(FrontArgs, early); }

// the share of an SM's memory (%) the kernels ask to have as shared memory (duo/hq.cu hq_carveout)
int k31_front_carveout(int pct) {
  for (auto kfn : KERNELS) {
    const cudaError_t e = cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    if (e != cudaSuccess) return (int)e;
  }
  return 0;
}

// one launch on st (args: a FrontArgs; void here: a type of the unnamed namespace would keep the symbol local); pdl: as
// a programmatic dependent of the kernel before it. 0, -1 (arguments) or a CUDA error
int k31_front(const void* args, int pdl, cudaStream_t st) {
  const FrontArgs* a = static_cast<const FrontArgs*>(args);
  if (a->T < 1 || a->T > MAXT || a->strong > SP || a->cap < 0 || a->cap > SLOTS) return -1;
  if ((!a->logits && !a->acc) || !a->bias || !a->row_map || !a->bank_map || !a->rows || !a->stage || !a->mm_idx || !a->mm_w ||
      !a->out_w || !a->out_ids || (a->stats && (!a->pid || !a->pw || !a->pt)))
    return -1;
  if (a->seg && (!a->gst || !a->band_map || a->ne < 1 || a->ne > bandplan::NE)) return -1;
  if (a->done && !a->seq_ctr) return -1;
  if (a->early && (!a->done || a->early == a->done)) return -1;    // (K31_FRONT_EARLY: a word of its own, with done's tag)
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(THREADS);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, KERNELS[(a->T > 5 ? 4 : 0) + (a->acc ? 2 : 0) + (a->seg ? 1 : 0)], *a);
}

// one launch for the nb <= JMAX verify blocks of a decode batch: args: nb FrontArgs; pt_rows: the batch's rows
int k31_front_joint(const void* args, int nb, int pt_rows, int pdl, cudaStream_t st) {
  if (nb < 1 || nb > JMAX) return -1;
  FrontJoint j = {};
  j.nb = nb;
  j.pt_rows = pt_rows;
  int T = 0;
  for (int k = 0; k < nb; ++k) {
    const FrontArgs& a = j.a[k] = static_cast<const FrontArgs*>(args)[k];
    T = a.T > T ? a.T : T;
    if (a.T < 1 || a.T > MAXT || a.strong > SP || a.cap < 0 || a.cap > SLOTS || a.seg || a.done || a.acc || a.early) return -1;
    if (!a.logits || !a.bias || !a.row_map || !a.bank_map || !a.rows || !a.stage || !a.out_w || !a.out_ids ||
        (a.mm_idx && !a.mm_w) || (a.stats && (!a.pid || !a.pw)))
      return -1;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(nb);
  cfg.blockDim = dim3(THREADS);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, T > 5 ? front_kernel_joint<2> : front_kernel_joint<3>, j);   // (as k31_front)
}

#ifdef FRONT_STAMPS
int k31_front_stamps(unsigned long long* out) { return (int)cudaMemcpyFromSymbol(out, front_stamps, sizeof(unsigned long long) * 4096 * 8); }
#endif

// registers per thread and static shared memory (tests)
int k31_front_attrs(int* out) {
  cudaFuncAttributes fa;
  const cudaError_t e = cudaFuncGetAttributes(&fa, front_kernel<true, true, 3>);
  out[0] = fa.numRegs;
  out[1] = (int)fa.sharedSizeBytes;
  return (int)e;
}

}  // extern "C"
