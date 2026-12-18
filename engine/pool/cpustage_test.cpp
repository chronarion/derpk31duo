// derpk31pro Grace pool: self-checking tests of cpustage.h / cpustage.cpp, and the pool's benches. Exit code 0 = PASS.
//
//   ./cpustage_test                       every check: single thread + pools of every size the process's CPU set holds
//                                         (1, 2, 3, 8, 24, 32, 48 threads; a few seconds per size, ~350 MB)
//   ./cpustage_test --hi2 /hi2/L01.hi2    the decode / GEMV / job checks also on real records (experts 0, 1, 2)
//   ./cpustage_test --bench 48 24 [N]     on-time jobs through the pool: 48 threads on cores 24..71, N jobs per case
//   ./cpustage_test --bench-late 48 24 [N]   late jobs (3 / 5 / 7 / 8 records), back to back and queued in pairs
//   ./cpustage_test --bench-sparse 48 24 [N] sparse late jobs (cpustage_sparse.h) beside full ones: 1 / 3 / 5 / 8
//                                         records x 5 rows, static pair masks, unit masks and the gate-first rule
//   ./cpustage_test --anytime             the anytime-job sections alone (15, 15k)
//   ./cpustage_test --bench-any 32 40 [N] anytime jobs: tag -> each prefix for 1-4 records at 5 and 8 rows (against a
//                                         classic job of the same records), 1-12 candidates at 1-8 rows, and a take
//                                         at a fixed time after the post (the prefixes it gets)
//   bench options: --poster CORE (the thread that posts and waits, as the GB300 does; default core0 - 1),
//                  --records N (bank size, default 96: 892 MB, the records are cold when a job reads them)
//   The benches are load-window measurements: they spin all the pool's cores (engine/pool/bench_pool.sh).
//
// What is checked, bit for bit unless a tolerance is named:
//   1  record decode: the kernel's planes and block scales against an independent decode of the hi2-k1 layout
//      (build_store.py: 4 pairs per byte from bit 0; stager.py: nibble = (pair << 2) | 3; hook.FP4: 1.5, 6, -1.5, -6;
//      scale byte = native - 1; vLLM's kernel layout for the scale rows); the block-scale builder for all 256 bytes
//   2  the 2 x 2 integer block (SMMLA or its SDOT form) against its definition
//   3  bfloat16 rounding against a nearest-neighbour search; the activation quantizer against a scalar copy of the rule
//   4  exp and SiTU: NEON against scalar twins (same operations, same order), and against libm (exp within 4e-7;
//      SiTU within the absolute error of its 2 sigmoid(2 v) - 1 form)
//   5  one weight-row pair x row pairs (the GEMV) against scalar dots in the documented order
//   6  whole jobs (linear 1, SiTU, routing weight, quantization, linear 2, bf16, sum over picks) against a scalar
//      reference pipeline, and against float64 formulas on the same quantized inputs (relative L2 < 5e-3: float32
//      against float64 sums flip a few roundings); 10: a job of 8 records x 5 rows
//   7  the pool: rows equal the single-thread ones for 1-3 and 8 records and every pool size; refused jobs (bad slot,
//      unknown layer, 9 records, a header that disagrees with its tag, a non-finite weight, alpha 0) publish an error
//      under their own tag; an on-time job is counted as one
//   8  three jobs posted back to back while the pool is held, then released: all three run in order (FIFO), each
//      slot holds its own job's rows
//   9  NSLOT + 2 jobs posted while held: the oldest three are counted stale and publish nothing, the newest three run;
//      a slot whose header carries another sequence number is skipped; a long job overtaken by NSLOT - 1 newer jobs
//      is abandoned (or, if it finished first, its rows are right) and the newer ones run
//   11 the door reset to a small sequence number (the engine restarted with the pool kept): the next job runs
//   12 sparse jobs (cpustage_sparse.h): unit masks, neuron masks, the gate-first rule and their combinations against
//      the scalar reference of their definition (masked neurons' activations are +0, then the full job's arithmetic,
//      with no block or row skipped), static masks also against the float64 formulas; all-ones masks give the full
//      job's bits; the work counters and the zeroed activations
//   13 sparse jobs through the pool: the layer's mask table, unit masks in the job slot, neuron masks in the
//      activation slot, the gate-first parameter, each bit-equal to the single-thread kernel; a job without the flag
//      bits ignores whatever those bytes hold; a bad gate-first parameter is refused; the sparse counters
//   15 anytime jobs (CPUJOB3_ANYTIME): the order (values, ties to the lower id, the cap, experts in several rows,
//      roww) against a reference written from the contract; every prefix k bit-equal to bf16 of the single-thread
//      job of the first k records in that order, and with a mean table (set before and while the pool runs) to
//      bf16(S_k - M_k) with M_k a scalar sum; the progress words (0 on a fresh segment; final on the last record);
//      each prefix copied the moment its progress word appears against the expectation, and against its buffer after
//      the job (written before the word, never rewritten while its job is in its slot); the taken word after record 1 (exactly prefix 1, the
//      next job runs), inside record 2 (not published), before record 1 (no prefix), of an older job (no effect);
//      16 refusals; classic jobs between anytime ones; NSLOT + 2 jobs behind the door; a job overtaken inside a record
//      (abandoned: nothing published); a door reset; the counters. 15k: the same jobs on hi2-k2 records, both readers
#include "cpustage.h"

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
int cpustage_init(void* seg, int threads, int core0, int nice_val);
int cpustage_set_layer(int layer, const void* bank, long long nrec);
int cpustage_start();
void cpustage_stop();
void cpustage_stats(unsigned long long* out);
int cpustage_stats_n(unsigned long long* out, int n);
long long cpustage_record_bytes();
int cpustage_layout(long long* out, int n);
int cpustage_run_single(const void* const* recs, int n_pick, const float* x, const float* w, int T, float alpha,
                        float beta, unsigned flags, int e_min, float* out, signed char* xq_out,
                        unsigned char* xe_out);
unsigned long long cpustage_test_post(void* seg, unsigned long long seq, int layer, const int* slots, int n_pick,
                                      const float* x, const float* w, int T, float alpha, float beta, unsigned flags,
                                      int e_min);
int cpustage_test_wait(void* seg, unsigned long long tag, unsigned long long timeout_ns, unsigned long long* status);
void cpustage_test_land(void* seg, unsigned long long tag, const float* rows, int T, unsigned long long status);
void cpustage_test_hold(int on);
int cpustage_set_masks(int layer, const void* table, long long nrec);
int cpustage_set_format(int fmt, int k2_unpack);
int cpustage_format();
long long cpustage_record_bytes_fmt(int fmt);
long cpustage_test_k1_to_k2(const void* k1, void* k2);
long cpustage_test_k2_to_k1(const void* k2, void* k1);
int cpustage_run_single_sparse(const void* const* recs, int n_pick, const float* x, const float* w, int T, float alpha,
                               float beta, unsigned flags, int e_min, float* out, const unsigned* masks,
                               int gate_keep, float* act_out, unsigned* work_out);
unsigned long long cpustage_test_post_sparse(void* seg, unsigned long long seq, int layer, const int* slots,
                                             int n_pick, const float* x, const float* w, int T, float alpha,
                                             float beta, unsigned flags, int e_min, unsigned gate_keep,
                                             const unsigned* umasks, const unsigned* nmasks);
int cpustage_set_mean(int layer, const void* table, int ne);
unsigned long long cpustage_test_post_any(void* seg, unsigned long long seq, int layer, int T, const float* x, int n,
                                          int cap, const float* roww, const int* rows, const int* experts,
                                          const int* slots, const float* w, float alpha, float beta, unsigned flags,
                                          int e_min, int n_pick);
void cpustage_test_take(void* seg, unsigned long long seq, int k);
void cpustage_test_any_pause(int where, int k);
int cpustage_test_any_paused();
int cpustage_test_any_order(int slot, int* experts, unsigned long long* seq);
}

using namespace cpustage;

enum { S_RUNNING, S_DONE, S_ABANDONED, S_REFUSED, S_JOB_NS, S_PICKS, S_MAX_NS, S_STALE, S_RESETS, S_ONTIME, S_QUEUED,
       S_QMAX, S_SPARSE, S_L1_PAIRS, S_L2_UNITS, S_L2_PLANES, S_ANY_JOBS, S_ANY_RECORDS, S_ANY_TAKEN, S_ANY_CUT,
       S_ANY_FINAL, S_ANY_FIRST_NS, S_ANY_REC_NS, S_ANY_JOB_NS, S_ANY_CANDS, S_ANY_K0, S_WORDS = 32 };

static int g_fail = 0;
static int g_hi2_first = 0;                 // --hi2-first: the first record read from the --hi2 file
#define CHECK(cond, ...)                                 \
  do {                                                   \
    if (!(cond)) {                                       \
      if (g_fail < 40) { std::printf("  FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } \
      ++g_fail;                                          \
    }                                                    \
  } while (0)

// ------------------------------------------------------------------------------------------------ random numbers
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static inline uint64_t rnd64() {
  g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
  return g_rng * 0x2545F4914F6CDD1Dull;
}
static inline float rndu() { return (float)(rnd64() >> 40) * (1.0f / 16777216.0f); }       // [0, 1)
static inline float rndn() {                                                             // about normal
  float s = 0.0f;
  for (int i = 0; i < 12; ++i) s += rndu();
  return s - 6.0f;
}

// ------------------------------------------------------------------- independent reference: layout and arithmetic
static const double FP4[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};   // hook.py FP4

struct RefLin {
  const uint8_t* codes;
  const uint8_t* scales;
  int rows, K;
};
// record: w13 codes [6144][896], w2 codes [3584][768], w13 scales int32 [28][6144], w2 scales int32 [24][3584]
static RefLin ref_lin(const uint8_t* rec, int which) {
  const long long c13 = 6144LL * 896, c2 = 3584LL * 768, s13 = 28LL * 6144 * 4;
  if (which == 1) return RefLin{rec, rec + c13 + c2, 6144, 3584};
  return RefLin{rec + c13, rec + c13 + c2 + s13, 3584, 3072};
}
static inline int ref_pair(const RefLin& L, int r, int k) {
  return (L.codes[(size_t)r * (size_t)(L.K / 4) + (size_t)(k / 4)] >> (2 * (k % 4))) & 3;
}
static inline int ref_sb(const RefLin& L, int r, int kb) {
  const int sr = 128 * (r / 128) + 4 * (r % 32) + (r % 128) / 32;       // _kernel_layout_shard's scale row
  return L.scales[((size_t)(kb / 4) * (size_t)L.rows + (size_t)sr) * 4 + (size_t)(kb % 4)];
}
// the staged weight as MegaMoE reads it: e2m1 value of nibble (pair << 2) | 3 times 2^(scale byte - 127); this tier
// reads scale byte 0 as an empty block (MegaMoE: 2^-127)
static inline double ref_value(const RefLin& L, int r, int k) {
  const int sb = ref_sb(L, r, k / 32);
  return sb == 0 ? 0.0 : FP4[(ref_pair(L, r, k) << 2) | 3] * std::ldexp(1.0, sb - 127);
}
static inline int ref_code(const RefLin& L, int r, int k) {              // the value in units of 1.5 x the block scale
  return (int)std::lround(FP4[(ref_pair(L, r, k) << 2) | 3] / 1.5);
}
static inline float ref_wscale(int sb) { return sb == 0 ? 0.0f : 1.5f * std::ldexp(1.0f, std::min(sb, 254) - 127); }
static inline float ref_xscale(int eb) { return std::ldexp(1.0f, eb - 128); }

static inline float ref_bf16(float v) {
  uint32_t u = bits_from_f32(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  u &= 0xFFFF0000u;
  return f32_from_bits(u);
}
static float ref_exp(float x) {
  x = x < -87.0f ? -87.0f : (x > 87.0f ? 87.0f : x);
  const float n = std::nearbyint(x * 1.44269504088896341f);
  float r = __builtin_fmaf(-n, 0.693359375f, x);
  r = __builtin_fmaf(-n, -2.12194440e-4f, r);
  float p = 1.9875691500e-4f;
  p = __builtin_fmaf(p, r, 1.3981999507e-3f);
  p = __builtin_fmaf(p, r, 8.3334519073e-3f);
  p = __builtin_fmaf(p, r, 4.1665795894e-2f);
  p = __builtin_fmaf(p, r, 1.6666665459e-1f);
  p = __builtin_fmaf(p, r, 5.0000001201e-1f);
  const float r2 = r * r;
  float y = __builtin_fmaf(p, r2, r);
  y = y + 1.0f;
  return y * f32_from_bits((uint32_t)((int)n + 127) << 23);
}
static float ref_situ(float g, float u, float alpha, float beta) {
  const float inv_alpha = 1.0f / alpha;
  const float sig = 1.0f / (1.0f + ref_exp(-g));
  const float eg = ref_exp(-2.0f * (g * inv_alpha));
  const float th = 2.0f * (1.0f / (1.0f + eg)) - 1.0f;
  const float gated = (th * alpha) * sig;
  if (beta > 0.0f) {
    const float inv_beta = 1.0f / beta;
    const float eu = ref_exp(-2.0f * (u * inv_beta));
    const float tu = 2.0f * (1.0f / (1.0f + eu)) - 1.0f;
    u = tu * beta;
  }
  return gated * u;
}
// the gate factor alone (ref_situ's first half, the same operations): what the gate-first rule ranks by
static float ref_situ_gate(float g, float alpha) {
  const float inv_alpha = 1.0f / alpha;
  const float sig = 1.0f / (1.0f + ref_exp(-g));
  const float eg = ref_exp(-2.0f * (g * inv_alpha));
  const float th = 2.0f * (1.0f / (1.0f + eg)) - 1.0f;
  return (th * alpha) * sig;
}
// v [K] -> int8 in natural input order and exponent bytes: a scalar copy of the rule in cpustage.h
static void ref_quant(const float* v, int K, int emin, int8_t* q, uint8_t* eb) {
  for (int b = 0; b < K / 32; ++b) {
    float amax = 0.0f;
    for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(v[32 * b + k]));
    int e = (int)((bits_from_f32(amax) + 0x1FFFFu) >> 23) - 133;
    e = std::max(emin, std::min(120, e));
    for (int k = 0; k < 32; ++k) {
      long r = std::lrint(std::ldexp(v[32 * b + k], -e));
      q[32 * b + k] = (int8_t)std::max(-127L, std::min(127L, r));
    }
    eb[b] = (uint8_t)(e + 128);
  }
}
// one weight row decoded: codes [K] and block scales [K / 32]
static void ref_row(const RefLin& L, int r, int8_t* c, float* s) {
  for (int k = 0; k < L.K; ++k) c[k] = (int8_t)ref_code(L, r, k);
  for (int b = 0; b < L.K / 32; ++b) s[b] = ref_wscale(ref_sb(L, r, b));
}
// the dot of a decoded weight row with a quantized row: blocks ascending, float32
static float ref_dot(const int8_t* c, const float* s, int K, const int8_t* q, const uint8_t* eb) {
  float acc = 0.0f;
  for (int b = 0; b < K / 32; ++b) {
    int D = 0;
    for (int k = 0; k < 32; ++k) D += (int)c[32 * b + k] * (int)q[32 * b + k];
    const float sc = s[b] * ref_xscale(eb[b]);
    acc = acc + (float)D * sc;
  }
  return acc;
}

struct JobSpec {
  int P, T;
  const uint8_t* rec[PMAX];
  float w[PMAX][MAXT];
  float alpha, beta;
  unsigned flags;
  int emin;
  const uint32_t* mask[PMAX] = {};   // sparse jobs: pick p's neuron mask (96 words), null = every neuron
  int gate_keep = 0;                 // the gate-first rule: pairs kept per unit (1..15), 0 = off
};
static inline bool mask_bit(const uint32_t* m, int n) { return m == nullptr || ((m[n >> 5] >> (n & 31)) & 1u); }
static std::vector<uint8_t> g_ref_keep[PMAX];      // ref_job's last run: the neurons each pick kept (I bytes; empty:
                                                   // the pick had no row)
// The linear-2 work a job with these kept neurons needs: units with a kept neuron, and their planes (neurons 4 i + p
// of a unit are plane p) with one.
static void ref_l2_work(int P, unsigned& units, unsigned& planes) {
  units = planes = 0;
  for (int p = 0; p < P; ++p) {
    if (g_ref_keep[p].empty()) continue;
    for (int u = 0; u < I / 32; ++u) {
      unsigned pl = 0;
      for (int n = 0; n < 32; ++n)
        if (g_ref_keep[p][(size_t)(32 * u + n)]) pl |= 1u << (n & 3);
      units += pl != 0;
      planes += (unsigned)__builtin_popcount(pl);
    }
  }
}

// The neurons of pick p whose activation a sparse job keeps, from the definition in cpustage_sparse.h: the mask, and
// with the gate-first rule only the first gate_keep pairs of each unit by the largest |gate factor| of their
// masked-in neurons over the pick's rows (ties: lower pair first). gate [T][I]: the pick's gate values (not rounded).
static void ref_keep(const JobSpec& S, int p, const float* gate, std::vector<uint8_t>& keep) {
  keep.assign(I, 0);
  for (int n = 0; n < I; ++n) keep[n] = mask_bit(S.mask[p], n) ? 1 : 0;
  if (S.gate_keep <= 0 || S.gate_keep >= 16) return;
  for (int u = 0; u < I / 32; ++u) {
    float score[16];
    bool cand[16];
    for (int i = 0; i < 16; ++i) {
      score[i] = 0.0f;
      cand[i] = false;
      for (int k = 0; k < 2; ++k) {
        const int n = 32 * u + 2 * i + k;
        if (!keep[n]) continue;
        cand[i] = true;
        for (int t = 0; t < S.T; ++t) {
          if (S.w[p][t] == 0.0f) continue;
          float g = gate[(size_t)t * I + n];
          if (!(S.flags & CPUJOB_NO_BF16)) g = ref_bf16(g);
          const float a = std::fabs(ref_situ_gate(g, S.alpha));
          if (a > score[i]) score[i] = a;
        }
      }
    }
    for (int i = 0; i < 16; ++i) {
      int rank = 0;
      for (int c = 0; c < 16; ++c)
        if (cand[c] && (score[c] > score[i] || (score[c] == score[i] && c < i))) ++rank;
      if (!(cand[i] && rank < S.gate_keep)) keep[32 * u + 2 * i] = keep[32 * u + 2 * i + 1] = 0;
    }
  }
}

// The scalar reference pipeline: out [T][H].
static void ref_job(const JobSpec& S, const float* x, float* out) {
  std::vector<int8_t> xq((size_t)S.T * H), c(H);
  std::vector<uint8_t> xe((size_t)S.T * KB1);
  std::vector<float> s(KB1), gate((size_t)S.T * I), up((size_t)S.T * I), a(I);
  for (int t = 0; t < S.T; ++t)
    ref_quant(x + (size_t)t * H, H, S.emin, xq.data() + (size_t)t * H, xe.data() + (size_t)t * KB1);
  std::fill(out, out + (size_t)S.T * H, 0.0f);
  for (int p = 0; p < PMAX; ++p) g_ref_keep[p].clear();
  for (int p = 0; p < S.P; ++p) {
    const RefLin L1 = ref_lin(S.rec[p], 1), L2 = ref_lin(S.rec[p], 2);
    for (int n = 0; n < I; ++n) {
      for (int half = 0; half < 2; ++half) {
        ref_row(L1, 16 * (n / 8) + 8 * half + n % 8, c.data(), s.data());        // gate (w1) / up (w3) row of neuron n
        for (int t = 0; t < S.T; ++t) {
          if (S.w[p][t] == 0.0f) continue;
          const float v = ref_dot(c.data(), s.data(), H, xq.data() + (size_t)t * H, xe.data() + (size_t)t * KB1);
          (half ? up : gate)[(size_t)t * I + n] = v;
        }
      }
    }
    std::vector<int8_t> aqs((size_t)S.T * I);
    std::vector<uint8_t> aes((size_t)S.T * KB2);
    std::vector<uint8_t> keep;
    ref_keep(S, p, gate.data(), keep);
    bool used = false;
    for (int t = 0; t < S.T; ++t) used = used || S.w[p][t] != 0.0f;
    if (used) g_ref_keep[p] = keep;
    for (int t = 0; t < S.T; ++t) {
      if (S.w[p][t] == 0.0f) continue;
      for (int n = 0; n < I; ++n) {
        float g = gate[(size_t)t * I + n], u = up[(size_t)t * I + n];
        if (!(S.flags & CPUJOB_NO_BF16)) { g = ref_bf16(g); u = ref_bf16(u); }
        a[n] = keep[n] ? ref_situ(g, u, S.alpha, S.beta) * S.w[p][t] : 0.0f;      // a sparse job's zeros
      }
      ref_quant(a.data(), I, S.emin, aqs.data() + (size_t)t * I, aes.data() + (size_t)t * KB2);
    }
    for (int j = 0; j < H; ++j) {
      ref_row(L2, j, c.data(), s.data());
      for (int t = 0; t < S.T; ++t) {
        if (S.w[p][t] == 0.0f) continue;
        float y = ref_dot(c.data(), s.data(), I, aqs.data() + (size_t)t * I, aes.data() + (size_t)t * KB2);
        if (S.flags & CPUJOB_OUT_BF16) y = ref_bf16(y);
        out[(size_t)t * H + j] += y;
      }
    }
  }
}

// float64 formulas on the same quantized inputs (hook._selfcheck's form: gate = x @ w1^T, up = x @ w3^T,
// a = alpha tanh(gate / alpha) sigmoid(gate) * beta tanh(up / beta) * w, y = a @ w2^T), libm functions.
static void formula_job(const JobSpec& S, const float* x, std::vector<double>& out) {
  std::vector<int8_t> xq((size_t)S.T * H), aq(I);
  std::vector<uint8_t> xe((size_t)S.T * KB1), ae(KB2);
  std::vector<double> xd((size_t)S.T * H), wrow(H), ad((size_t)S.T * I);
  std::vector<float> gate((size_t)S.T * I), up((size_t)S.T * I), a(I);
  for (int t = 0; t < S.T; ++t) {
    ref_quant(x + (size_t)t * H, H, S.emin, xq.data() + (size_t)t * H, xe.data() + (size_t)t * KB1);
    for (int k = 0; k < H; ++k)
      xd[(size_t)t * H + k] = std::ldexp((double)xq[(size_t)t * H + k], (int)xe[(size_t)t * KB1 + k / 32] - 128);
  }
  out.assign((size_t)S.T * H, 0.0);
  for (int p = 0; p < S.P; ++p) {
    const RefLin L1 = ref_lin(S.rec[p], 1), L2 = ref_lin(S.rec[p], 2);
    for (int n = 0; n < I; ++n)
      for (int half = 0; half < 2; ++half) {
        const int r = 16 * (n / 8) + 8 * half + n % 8;
        for (int k = 0; k < H; ++k) wrow[k] = ref_value(L1, r, k);
        for (int t = 0; t < S.T; ++t) {
          if (S.w[p][t] == 0.0f) continue;
          double acc = 0.0;
          for (int k = 0; k < H; ++k) acc += wrow[k] * xd[(size_t)t * H + k];
          (half ? up : gate)[(size_t)t * I + n] = (float)acc;
        }
      }
    for (int t = 0; t < S.T; ++t) {
      if (S.w[p][t] == 0.0f) continue;
      for (int n = 0; n < I; ++n) {
        double g = gate[(size_t)t * I + n], u = up[(size_t)t * I + n];
        if (!(S.flags & CPUJOB_NO_BF16)) { g = ref_bf16((float)g); u = ref_bf16((float)u); }
        double v = S.alpha * std::tanh(g / S.alpha) / (1.0 + std::exp(-g));
        v *= S.beta > 0.0f ? S.beta * std::tanh(u / S.beta) : u;
        a[n] = mask_bit(S.mask[p], n) ? (float)(v * S.w[p][t]) : 0.0f;       // (static masks; not the gate-first rule)
      }
      ref_quant(a.data(), I, S.emin, aq.data(), ae.data());
      for (int n = 0; n < I; ++n) ad[(size_t)t * I + n] = std::ldexp((double)aq[n], (int)ae[n / 32] - 128);
    }
    for (int j = 0; j < H; ++j) {
      for (int k = 0; k < I; ++k) wrow[k] = ref_value(L2, j, k);
      for (int t = 0; t < S.T; ++t) {
        if (S.w[p][t] == 0.0f) continue;
        double acc = 0.0;
        for (int k = 0; k < I; ++k) acc += wrow[k] * ad[(size_t)t * I + k];
        if (S.flags & CPUJOB_OUT_BF16) acc = ref_bf16((float)acc);
        out[(size_t)t * H + j] += acc;
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------- test data
// A synthetic record: random codes; scale bytes around a per-row level (range 12), a few empty blocks (0).
static void make_record(uint8_t* rec, uint64_t seed) {
  g_rng = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
  const long long codes = C13 + C2;
  for (long long i = 0; i + 8 <= codes; i += 8) { const uint64_t v = rnd64(); std::memcpy(rec + i, &v, 8); }
  for (int which = 1; which <= 2; ++which) {
    const RefLin L = ref_lin(rec, which);
    uint8_t* sc = const_cast<uint8_t*>(L.scales);
    for (int r = 0; r < L.rows; ++r) {
      const int level = 110 + (int)(rnd64() % 8);
      const int sr = 128 * (r / 128) + 4 * (r % 32) + (r % 128) / 32;
      for (int kb = 0; kb < L.K / 32; ++kb) {
        int v = level + (int)(rnd64() % 5);
        if (rnd64() % 997 == 0) v = 0;
        sc[((size_t)(kb / 4) * (size_t)L.rows + (size_t)sr) * 4 + (size_t)(kb % 4)] = (uint8_t)v;
      }
    }
  }
}
static void make_x(float* x, int T, uint64_t seed) {
  g_rng = seed * 0xD1342543DE82EF95ull + 77ull;
  for (int i = 0; i < T * H; ++i) {
    float v = rndn() * 0.5f;
    if (rnd64() % 211 == 0) v *= 9.0f;                    // a few outliers
    if (rnd64() % 500 == 0) v = 0.0f;
    x[i] = ref_bf16(v);                                    // the engine's rows are bfloat16
  }
  for (int k = 64; k < 96; ++k) x[k] = 0.0f;               // one all-zero block (row 0)
}

static bool same_bits(float a, float b) { return bits_from_f32(a) == bits_from_f32(b) || (a == 0.0f && b == 0.0f); }

// --------------------------------------------------------------------------------------------------- the checks
static void test_decode(const uint8_t* rec) {
  std::printf("1  record decode\n");
  for (int which = 1; which <= 2; ++which) {
    const RefLin R = ref_lin(rec, which);
    const Lin L = which == 1 ? lin1(rec) : lin2(rec);
    CHECK(L.rows == R.rows && L.kb * 32 == R.K && L.rowbytes == R.K / 4, "linear %d geometry", which);
    const int rows[] = {0, 2, 30, 62, 126, 128, 1000, R.rows / 2 - 2, R.rows - 130, R.rows - 2};
    alignas(64) float sw[KB1 * 4];
    for (int r0 : rows) {
      const uint8_t* c0 = L.codes + (size_t)r0 * L.rowbytes;
      for (int b = 0; b < L.kb; ++b) {
        int8x16_t w[4];
        decode_planes(c0 + 8 * b, c0 + L.rowbytes + 8 * b, w[0], w[1], w[2], w[3]);
        for (int p = 0; p < 4; ++p) {
          int8_t v[16];
          vst1q_s8(v, w[p]);
          for (int i = 0; i < 16; ++i) {
            const int want = ref_code(R, r0 + (i >> 3), 32 * b + 4 * (i & 7) + p);
            CHECK(v[i] == want, "linear %d rows %d block %d plane %d byte %d: %d, want %d", which, r0, b, p, i, v[i],
                  want);
          }
        }
      }
      pair_scales(L, r0, sw);
      for (int b = 0; b < L.kb; ++b)
        for (int l = 0; l < 4; ++l) {
          const float want = ref_wscale(ref_sb(R, r0 + (l >> 1), b));
          CHECK(same_bits(sw[4 * b + l], want), "linear %d rows %d block %d lane %d scale %a, want %a", which, r0, b, l,
                (double)sw[4 * b + l], (double)want);
          // and the decoded weight equals the staged value of the record
          const double val = (double)ref_code(R, r0 + (l >> 1), 32 * b) * (double)sw[4 * b + l];
          CHECK(val == ref_value(R, r0 + (l >> 1), 32 * b), "linear %d rows %d block %d: value", which, r0, b);
        }
    }
  }
  // the block-scale builder on every byte value, in every position of the two words
  for (int sb = 0; sb < 256; ++sb)
    for (int j = 0; j < 4; ++j) {
      const uint32_t a = (uint32_t)sb << (8 * j), b = (uint32_t)(255 - sb) << (8 * ((j + 1) & 3));
      float32x4_t v[4];
      scale_vectors(a, b, v);
      float o[4];
      vst1q_f32(o, v[j]);
      CHECK(same_bits(o[0], wscale((uint32_t)sb)) && same_bits(o[1], wscale((uint32_t)sb)),
            "scale byte %d lane a%d", sb, j);
      const int bj = (int)((b >> (8 * j)) & 0xFF);
      CHECK(same_bits(o[2], wscale((uint32_t)bj)) && same_bits(o[3], wscale((uint32_t)bj)),
            "scale byte %d lane b%d", bj, j);
      CHECK(bits_from_f32(o[0]) == bits_from_f32(ref_wscale(sb)) || (sb == 0 && o[0] == 0.0f), "wscale(%d)", sb);
    }
  CHECK(wscale(0) == 0.0f && wscale(127) == 1.5f && wscale(126) == 0.75f && wscale(255) == wscale(254), "wscale");
  CHECK(xscale(128) == 1.0f && xscale(129) == 2.0f && xscale(28) == std::ldexp(1.0f, -100), "xscale");
}

static void test_mmla() {
  std::printf("2  the 2 x 2 integer block\n");
  g_rng = 4242;
  for (int it = 0; it < 2000; ++it) {
    int8_t a[16], b[16];
    int32_t r0[4], r[4];
    for (int i = 0; i < 16; ++i) {
      a[i] = (int8_t)(rnd64() & 0xFF);
      b[i] = (int8_t)(rnd64() & 0xFF);
      if (it < 4) { a[i] = (it & 1) ? 127 : -128; b[i] = (it & 2) ? 127 : -128; }
    }
    for (int i = 0; i < 4; ++i) r0[i] = (int32_t)(rnd64() & 0xFFFF) - 32768;
    vst1q_s32(r, mmla(vld1q_s32(r0), vld1q_s8(a), vld1q_s8(b)));
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) {
        int32_t want = r0[2 * i + j];
        for (int k = 0; k < 8; ++k) want += (int32_t)a[8 * i + k] * (int32_t)b[8 * j + k];
        CHECK(r[2 * i + j] == want, "mmla lane %d: %d, want %d", 2 * i + j, r[2 * i + j], want);
      }
  }
}

static void test_round_quant() {
  std::printf("3  bfloat16 rounding and the quantizer\n");
  g_rng = 99;
  for (int it = 0; it < 200000; ++it) {
    float v[4], o[4];
    for (int i = 0; i < 4; ++i) {
      const uint32_t u = (uint32_t)rnd64();
      v[i] = it < 64 ? f32_from_bits((u & 0xFFFF0000u) | (it & 1 ? 0x8000u : 0x7FFFu + (uint32_t)(it & 2)))
                     : f32_from_bits(u);
      if (!std::isfinite(v[i]) || std::fabs(v[i]) > 1e30f) v[i] = 1.0f + rndu();
    }
    vst1q_f32(o, round_bf16(vld1q_f32(v)));
    for (int i = 0; i < 4; ++i) {
      CHECK(same_bits(o[i], ref_bf16(v[i])), "round_bf16(%a) = %a, twin %a", (double)v[i], (double)o[i],
            (double)ref_bf16(v[i]));
      // nearest of the two neighbours, ties to the even one
      const uint32_t u = bits_from_f32(v[i]), lo = u & 0xFFFF0000u, hi = lo + 0x10000u;
      const double x = v[i], dl = std::fabs(x - (double)f32_from_bits(lo));
      const double dh = std::fabs((double)f32_from_bits(hi) - x);
      const uint32_t want = dl < dh ? lo : (dh < dl ? hi : ((lo >> 16) & 1u ? hi : lo));
      CHECK(bits_from_f32(o[i]) == want, "round_bf16(%a): %08x, nearest %08x", (double)v[i], bits_from_f32(o[i]), want);
    }
  }
  std::vector<float> v(H);
  std::vector<int8_t> qp(H), qn(H);
  std::vector<uint8_t> e1(KB1), e2(KB1);
  for (int it = 0; it < 20; ++it) {
    make_x(v.data(), 1, 1000 + it);
    if (it == 3) for (int k = 0; k < 32; ++k) v[k] = (k == 5) ? 127.0f : 1.0f;            // amax exactly 127
    if (it == 4) for (int k = 0; k < 32; ++k) v[k] = (k == 5) ? 127.5f : 1.0f;            // just above
    if (it == 5) for (int k = 0; k < 32; ++k) v[k] = 1e-37f;                              // under the floor
    quant_row(v.data(), H, -100, qp.data(), e1.data());
    ref_quant(v.data(), H, -100, qn.data(), e2.data());
    for (int b = 0; b < KB1; ++b) {
      CHECK(e1[b] == e2[b], "quant exponent block %d: %d, want %d", b, e1[b], e2[b]);
      int mx = 0;
      for (int k = 0; k < 32; ++k) {
        CHECK(qp[cpuseg_planar(32 * b + k)] == qn[32 * b + k], "quant value %d", 32 * b + k);
        mx = std::max(mx, std::abs((int)qn[32 * b + k]));
      }
      CHECK(mx <= 127 && (mx >= 64 || e2[b] == 28), "quant range block %d: max %d exponent byte %d", b, mx, e2[b]);
    }
    if (it == 3) CHECK(e2[0] == 128 && qn[5] == 127, "amax 127 -> e 0");
    if (it == 4) CHECK(e2[0] == 129 && qn[5] == 64, "amax 127.5 -> e 1");
  }
}

static void test_situ() {
  std::printf("4  exp and SiTU\n");
  g_rng = 7;
  double worst_e = 0.0, worst_s = 0.0;
  for (int it = 0; it < 400000; ++it) {
    float x[4], g[4], u[4], o[4];
    for (int i = 0; i < 4; ++i) {
      x[i] = it < 2000 ? -90.0f + 0.0225f * (float)(4 * it + i) : (rndu() - 0.5f) * 60.0f;
      g[i] = rndn() * (it % 3 == 0 ? 12.0f : 2.0f);
      u[i] = rndn() * (it % 5 == 0 ? 60.0f : 3.0f);
    }
    vst1q_f32(o, exp_ps(vld1q_f32(x)));
    for (int i = 0; i < 4; ++i) {
      CHECK(same_bits(o[i], ref_exp(x[i])), "exp(%a) = %a, twin %a", (double)x[i], (double)o[i], (double)ref_exp(x[i]));
      const double xc = std::max(-87.0, std::min(87.0, (double)x[i])), want = std::exp(xc);
      worst_e = std::max(worst_e, std::fabs((double)o[i] - want) / want);
    }
    for (int k = 0; k < 2; ++k) {
      const Situ s = make_situ(4.0f, k ? 0.0f : 25.0f);
      vst1q_f32(o, situ_ps(vld1q_f32(g), vld1q_f32(u), s));
      for (int i = 0; i < 4; ++i) {
        const float tw = ref_situ(g[i], u[i], s.alpha, s.beta);
        CHECK(same_bits(o[i], tw), "situ(%a, %a) = %a, twin %a", (double)g[i], (double)u[i], (double)o[i], (double)tw);
        if (i == 0) {                             // the two-step form of sparse jobs: the same bits, and its twin
          float o2[4], gf[4];
          const float32x4_t f = situ_gate_ps(vld1q_f32(g), s);
          vst1q_f32(gf, f);
          vst1q_f32(o2, situ_up_ps(f, vld1q_f32(u), s));
          for (int l = 0; l < 4; ++l) {
            CHECK(bits_from_f32(o2[l]) == bits_from_f32(o[l]), "situ in two steps (%a, %a)", (double)g[l], (double)u[l]);
            CHECK(same_bits(gf[l], ref_situ_gate(g[l], s.alpha)), "gate factor of %a", (double)g[l]);
          }
        }
        // accuracy: tanh as 2 sigmoid(2 v) - 1 has an absolute error of a few 1e-7 (MegaMoE's form has it too), so
        // the bound is 2e-6 |value| + 3e-6 |up term| + 1.2e-5 |gate term| (the 25 x tanh of the up term)
        const double gd = g[i], ud = u[i];
        const double gated = 4.0 * std::tanh(gd / 4.0) / (1.0 + std::exp(-gd));
        const double upt = k ? ud : 25.0 * std::tanh(ud / 25.0);
        const double want = gated * upt;
        const double tol =
            2e-6 * std::fabs(want) + 3e-6 * std::fabs(upt) + (k ? 0.0 : 1.2e-5 * std::fabs(gated)) + 1e-12;
        worst_s = std::max(worst_s, std::fabs((double)o[i] - want) / tol);
      }
    }
  }
  std::printf("   exp: worst relative error against libm %.2e; SiTU: worst error / bound %.2f\n", worst_e, worst_s);
  CHECK(worst_e < 4e-7, "exp accuracy %.3e", worst_e);
  CHECK(worst_s <= 1.0, "SiTU error is %.2f of its bound", worst_s);
}

static void test_gemv(const uint8_t* rec) {
  std::printf("5  the row-pair GEMV\n");
  static JobBufs buf;
  std::vector<float> x((size_t)MAXT * H);
  make_x(x.data(), MAXT, 555);
  std::vector<int8_t> xq((size_t)MAXT * H), xn((size_t)MAXT * H), c0(H), c1(H);
  std::vector<uint8_t> xe((size_t)MAXT * KB1);
  std::vector<float> s0(KB1), s1(KB1);
  for (int t = 0; t < MAXT; ++t) {
    quant_row(x.data() + (size_t)t * H, H, -100, xq.data() + (size_t)t * H, xe.data() + (size_t)t * KB1);
    for (int k = 0; k < H; ++k) xn[(size_t)t * H + k] = xq[(size_t)t * H + cpuseg_planar(k)];
  }
  for (int which = 1; which <= 2; ++which) {
    const RefLin R = ref_lin(rec, which);
    const Lin L = which == 1 ? lin1(rec) : lin2(rec);
    // linear 2 reads K = 3072: use the first 3072 inputs of the same rows as its activations
    for (int nrow = 1; nrow <= MAXT; ++nrow) {
      const int np = (nrow + 1) / 2;
      const int8_t* xo[MAXPAIR];
      const float* xs[MAXPAIR];
      for (int q = 0; q < np; ++q) {
        const int ta = 2 * q, tb = 2 * q + 1 < nrow ? 2 * q + 1 : -1;
        build_pair(xq.data() + (size_t)ta * H, xe.data() + (size_t)ta * KB1,
                   tb >= 0 ? xq.data() + (size_t)tb * H : nullptr, tb >= 0 ? xe.data() + (size_t)tb * KB1 : nullptr,
                   L.kb, buf.xop[q], buf.xs4[q]);
        xo[q] = buf.xop[q];
        xs[q] = buf.xs4[q];
      }
      const int rows[] = {0, 126, 2 * (nrow * 131 % (R.rows / 2)), R.rows - 2};
      for (int r0 : rows) {
        float32x4_t acc[MAXPAIR];
        gemv(L, r0, 2 * L.rowbytes, xo, xs, np, acc);
        ref_row(R, r0, c0.data(), s0.data());
        ref_row(R, r0 + 1, c1.data(), s1.data());
        for (int q = 0; q < np; ++q) {
          float o[4];
          vst1q_f32(o, acc[q]);
          for (int l = 0; l < 4; ++l) {
            const int t = 2 * q + (l & 1);
            if (t >= nrow) continue;
            const float want = ref_dot(l < 2 ? c0.data() : c1.data(), l < 2 ? s0.data() : s1.data(), R.K,
                                       xn.data() + (size_t)t * H, xe.data() + (size_t)t * KB1);
            CHECK(same_bits(o[l], want), "linear %d rows %d, %d rows, pair %d lane %d: %a, want %a", which, r0, nrow,
                  q, l, (double)o[l], (double)want);
          }
        }
      }
    }
  }
}

static double rel_l2(const float* a, const double* b, int n) {
  double num = 0.0, den = 0.0;
  for (int i = 0; i < n; ++i) { const double d = (double)a[i] - b[i]; num += d * d; den += b[i] * b[i]; }
  return std::sqrt(num / (den + 1e-300));
}

static JobSpec make_spec(int P, int T, const uint8_t* const* recs, const float w[][MAXT],
                         unsigned flags = CPUJOB_OUT_BF16, float beta = 25.0f) {
  JobSpec S;
  S.P = P; S.T = T; S.alpha = 4.0f; S.beta = beta; S.flags = flags; S.emin = -100;
  for (int p = 0; p < PMAX; ++p) {
    S.rec[p] = p < P ? recs[p] : nullptr;
    for (int t = 0; t < MAXT; ++t) S.w[p][t] = (p < P && t < T) ? w[p][t] : 0.0f;
  }
  return S;
}

static void run_kernel(const JobSpec& S, const float* x, float* out) {
  const void* recs[PMAX];
  float w[PMAX * MAXT];
  for (int p = 0; p < PMAX; ++p) {
    recs[p] = S.rec[p];
    for (int t = 0; t < MAXT; ++t) w[p * MAXT + t] = S.w[p][t];
  }
  bool sparse = S.gate_keep > 0;
  for (int p = 0; p < S.P; ++p) sparse = sparse || S.mask[p] != nullptr;
  if (sparse) {
    std::vector<uint32_t> m((size_t)S.P * MASK_WORDS, 0xFFFFFFFFu);
    bool any = false;
    for (int p = 0; p < S.P; ++p)
      if (S.mask[p] != nullptr) {
        std::memcpy(m.data() + (size_t)p * MASK_WORDS, S.mask[p], sizeof(uint32_t) * MASK_WORDS);
        any = true;
      }
    const int rc = cpustage_run_single_sparse(recs, S.P, x, w, S.T, S.alpha, S.beta, S.flags, S.emin, out,
                                              any ? m.data() : nullptr, S.gate_keep, nullptr, nullptr);
    CHECK(rc == 0, "cpustage_run_single_sparse returned %d", rc);
    return;
  }
  const int rc = cpustage_run_single(recs, S.P, x, w, S.T, S.alpha, S.beta, S.flags, S.emin, out, nullptr, nullptr);
  CHECK(rc == 0, "cpustage_run_single returned %d", rc);
}

static void check_job(const char* name, const JobSpec& S, const float* x, bool formulas) {
  std::vector<float> got((size_t)S.T * H, -1.0f), want((size_t)S.T * H);
  run_kernel(S, x, got.data());
  ref_job(S, x, want.data());
  long bad = 0;
  double norm = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!same_bits(got[i], want[i])) {
      if (bad < 3)
        CHECK(false, "%s: row %zu element %zu: %a, reference %a", name, i / H, i % H, (double)got[i], (double)want[i]);
      ++bad;
    }
    norm += (double)want[i] * want[i];
  }
  CHECK(bad == 0, "%s: %ld of %zu elements differ from the scalar reference", name, bad, got.size());
  std::printf("   %-34s %d picks x %d rows: %s the scalar reference (rms %.3e)", name, S.P, S.T,
              bad == 0 ? "bit-equal to" : "DIFFERS from", std::sqrt(norm / (double)got.size()));
  if (formulas) {
    std::vector<double> f;
    formula_job(S, x, f);
    double worst = 0.0;
    bool finite = true;
    for (int t = 0; t < S.T; ++t) {
      bool used = false;
      for (int p = 0; p < S.P; ++p) used = used || S.w[p][t] != 0.0f;
      if (!used) continue;
      const double r = rel_l2(got.data() + (size_t)t * H, f.data() + (size_t)t * H, H);
      finite = finite && std::isfinite(r);
      worst = std::max(worst, r);
    }
    std::printf("; float64 formulas: worst row relative L2 %.2e", worst);
    CHECK(finite && worst < 5e-3, "%s: relative L2 %.3e against the float64 formulas", name, worst);
  }
  std::printf("\n");
}

static void test_jobs(const uint8_t* const* recs, const char* label) {
  std::printf("6  whole jobs (%s)\n", label);
  std::vector<float> x((size_t)MAXT * H);
  make_x(x.data(), MAXT, 31337);
  {
    const float w[PMAX][MAXT] = {{0.7f}};
    check_job("one pick, one row", make_spec(1, 1, recs, w), x.data(), true);
  }
  {
    const float w[PMAX][MAXT] = {{0.31f, 0, 0, 0.12f, 0}, {0, 0.22f, 0.05f, 0, 0.4f}};
    check_job("two picks, five rows (2 + 3)", make_spec(2, 5, recs, w), x.data(), true);
  }
  {
    const float w[PMAX][MAXT] = {{0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.05f, 0.25f, 0.35f}, {0, 0, 0, 0, 0, 0, 0, 0},
                                 {0, 0, 0.11f, 0, 0, 0, 0, 0.09f}};
    check_job("three picks (one unused), 8 rows", make_spec(3, 8, recs, w), x.data(), false);
  }
  {
    const float w[PMAX][MAXT] = {{0.2f, 0.3f, 0.1f}};
    check_job("no bf16 on gate / up", make_spec(1, 3, recs, w, CPUJOB_OUT_BF16 | CPUJOB_NO_BF16), x.data(), true);
    check_job("no bf16 on the output, beta 0", make_spec(1, 3, recs, w, 0u, 0.0f), x.data(), true);
  }
  {
    // 10: eight records, five rows; picks share rows (operands built once per pair of rows), one pick per row only
    const float w[PMAX][MAXT] = {{0.30f, 0.21f}, {0.25f, 0, 0, 0.18f}, {0, 0.12f, 0.07f, 0, 0.33f}, {0.11f, 0.09f},
                                 {0, 0, 0, 0, 0.05f}, {0.02f, 0.03f, 0.04f, 0.05f, 0.06f}, {0, 0, 0.27f},
                                 {0.08f, 0, 0, 0, 0.01f}};
    const uint8_t* r8[PMAX];
    for (int p = 0; p < PMAX; ++p) r8[p] = recs[p % 3];
    check_job("eight picks, five rows", make_spec(8, 5, r8, w), x.data(), false);
  }
}

// ------------------------------------------------------------------------------------------------- sparse jobs
// Masks for the tests and the benches: unit masks (whole units), neuron masks (any neurons), pair masks (k of each
// unit's 16 neuron pairs: what a calibrated table would hold).
static void mask_units(uint32_t* m, int keep_units, uint64_t seed) {
  g_rng = seed * 0x9E3779B97F4A7C15ull + 99ull;
  int idx[MASK_WORDS];
  for (int u = 0; u < MASK_WORDS; ++u) idx[u] = u;
  for (int u = MASK_WORDS - 1; u > 0; --u) std::swap(idx[u], idx[(int)(rnd64() % (uint64_t)(u + 1))]);
  for (int u = 0; u < MASK_WORDS; ++u) m[u] = 0u;
  for (int k = 0; k < keep_units; ++k) m[idx[k]] = 0xFFFFFFFFu;
}
static void mask_neurons(uint32_t* m, int per_mille, uint64_t seed) {
  g_rng = seed * 0xD1342543DE82EF95ull + 5ull;
  for (int u = 0; u < MASK_WORDS; ++u) {
    m[u] = 0u;
    for (int n = 0; n < 32; ++n)
      if ((int)(rnd64() % 1000ull) < per_mille) m[u] |= 1u << n;
  }
}
static void mask_pairs(uint32_t* m, int k, uint64_t seed) {        // (also ANDed into units a caller dropped: 0 stays)
  g_rng = seed * 0xA24BAED4963EE407ull + 11ull;
  for (int u = 0; u < MASK_WORDS; ++u) {
    int idx[16];
    for (int i = 0; i < 16; ++i) idx[i] = i;
    for (int i = 15; i > 0; --i) std::swap(idx[i], idx[(int)(rnd64() % (uint64_t)(i + 1))]);
    m[u] = 0u;
    for (int i = 0; i < k; ++i) m[u] |= 3u << (2 * idx[i]);
  }
}
// k (<= 8) pairs of one parity in every unit: even-numbered pairs lie in planes 0 and 1 of linear 2's K-block, odd ones
// in planes 2 and 3, so such a mask reads half the planes
static void mask_pairs_parity(uint32_t* m, int k, uint64_t seed) {
  g_rng = seed * 0x9FB21C651E98DF25ull + 13ull;
  for (int u = 0; u < MASK_WORDS; ++u) {
    const int odd = (int)(rnd64() & 1ull);
    int idx[8];
    for (int i = 0; i < 8; ++i) idx[i] = 2 * i + odd;
    for (int i = 7; i > 0; --i) std::swap(idx[i], idx[(int)(rnd64() % (uint64_t)(i + 1))]);
    m[u] = 0u;
    for (int i = 0; i < k && i < 8; ++i) m[u] |= 3u << (2 * idx[i]);
  }
}
static void units_of(const uint32_t* m, uint32_t* um) {
  um[0] = um[1] = um[2] = 0u;
  for (int u = 0; u < MASK_WORDS; ++u)
    if (m[u] != 0u) um[u >> 5] |= 1u << (u & 31);
}

static void test_sparse(const uint8_t* const* recs, const char* label) {
  std::printf("12 sparse jobs (%s)\n", label);
  std::vector<float> x((size_t)MAXT * H);
  make_x(x.data(), MAXT, 4711);
  std::vector<uint32_t> mk((size_t)PMAX * MASK_WORDS);
  uint32_t* m[PMAX];
  for (int p = 0; p < PMAX; ++p) m[p] = mk.data() + (size_t)p * MASK_WORDS;
  const float w2[PMAX][MAXT] = {{0.31f, 0, 0, 0.12f, 0}, {0, 0.22f, 0.05f, 0, 0.4f}};
  const float w3[PMAX][MAXT] = {{0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.05f, 0.25f, 0.35f}, {0, 0, 0, 0, 0, 0, 0, 0},
                                {0, 0, 0.11f, 0, 0, 0, 0, 0.09f}};
  {  // all-ones masks: the sparse path with nothing to skip gives the full job's bits
    JobSpec S = make_spec(2, 5, recs, w2);
    std::vector<float> full((size_t)5 * H), sp((size_t)5 * H);
    run_kernel(S, x.data(), full.data());
    for (int p = 0; p < 2; ++p) { for (int u = 0; u < MASK_WORDS; ++u) m[p][u] = 0xFFFFFFFFu; S.mask[p] = m[p]; }
    run_kernel(S, x.data(), sp.data());
    long bad = 0;
    for (size_t i = 0; i < full.size(); ++i) bad += bits_from_f32(full[i]) != bits_from_f32(sp[i]);
    CHECK(bad == 0, "all-ones masks: %ld elements differ from the full job", bad);
    check_job("all-ones masks", S, x.data(), false);
    S.gate_keep = 16;                              // and 16 pairs per unit = the rule off
    for (int p = 0; p < 2; ++p) S.mask[p] = nullptr;
    unsigned work[3] = {0, 0, 0};
    const void* rr[PMAX] = {recs[0], recs[1]};
    float wf[PMAX * MAXT] = {};
    for (int p = 0; p < 2; ++p) for (int t = 0; t < MAXT; ++t) wf[p * MAXT + t] = S.w[p][t];
    CHECK(cpustage_run_single_sparse(rr, 2, x.data(), wf, 5, 4.0f, 25.0f, CPUJOB_OUT_BF16, -100, sp.data(), nullptr, 16,
                                     nullptr, work) == 0, "run_single_sparse");
    bad = 0;
    for (size_t i = 0; i < full.size(); ++i) bad += bits_from_f32(full[i]) != bits_from_f32(sp[i]);
    CHECK(bad == 0 && work[0] == 2u * 3072u && work[1] == 2u * 96u && work[2] == 2u * 384u,
          "16 pairs per unit: %ld differ, work %u / %u / %u", bad, work[0], work[1], work[2]);
  }
  {  // unit masks
    JobSpec S = make_spec(2, 5, recs, w2);
    mask_units(m[0], 48, 1); mask_units(m[1], 24, 2);
    S.mask[0] = m[0]; S.mask[1] = m[1];
    check_job("unit masks (48 and 24 of 96)", S, x.data(), true);
    JobSpec S3 = make_spec(3, 8, recs, w3);
    mask_units(m[0], 24, 3);
    for (int u = 0; u < MASK_WORDS; ++u) { m[1][u] = 0xFFFFFFFFu; m[2][u] = 0u; }      // pick 2: nothing kept
    S3.mask[0] = m[0]; S3.mask[1] = m[1]; S3.mask[2] = m[2];
    check_job("unit masks, one pick empty", S3, x.data(), false);
  }
  {  // neuron masks: any neurons, and whole pairs
    JobSpec S = make_spec(2, 5, recs, w2);
    mask_neurons(m[0], 250, 4); mask_neurons(m[1], 60, 5);
    S.mask[0] = m[0]; S.mask[1] = m[1];
    check_job("neuron masks (25% and 6%)", S, x.data(), true);
    mask_pairs(m[0], 4, 6); mask_pairs(m[1], 2, 7);
    check_job("pair masks (4 and 2 of 16)", S, x.data(), false);
    unsigned work[3] = {0, 0, 0}, wu = 0, wp = 0;
    ref_l2_work(2, wu, wp);
    std::vector<float> out((size_t)5 * H), act((size_t)2 * MAXT * I, 7.0f);
    const void* rr[PMAX] = {recs[0], recs[1]};
    float wf[PMAX * MAXT] = {};
    for (int p = 0; p < 2; ++p) for (int t = 0; t < MAXT; ++t) wf[p * MAXT + t] = S.w[p][t];
    CHECK(cpustage_run_single_sparse(rr, 2, x.data(), wf, 5, 4.0f, 25.0f, CPUJOB_OUT_BF16, -100, out.data(), mk.data(),
                                     0, act.data(), work) == 0, "run_single_sparse with activations");
    CHECK(work[0] == 96u * 2u * (4u + 2u) && work[1] == 2u * 96u && work[1] == wu && work[2] == wp && wp < 2u * 384u,
          "pair masks: work %u / %u / %u (planes by the reference: %u)", work[0], work[1], work[2], wp);
    long nonzero_out = 0, kept = 0;
    for (int p = 0; p < 2; ++p)
      for (int j = 0; j < (p == 0 ? 2 : 3); ++j)
        for (int n = 0; n < I; ++n) {
          const float a = act[((size_t)p * MAXT + j) * I + n];
          if (!mask_bit(m[p], n)) nonzero_out += a != 0.0f || std::signbit(a);
          else kept += a != 0.0f;
        }
    CHECK(nonzero_out == 0 && kept > 1000, "pair masks: %ld masked activations are not +0, %ld kept ones nonzero",
          nonzero_out, kept);
    // pairs of one parity in every unit: half the planes of linear 2
    mask_pairs_parity(m[0], 4, 12); mask_pairs_parity(m[1], 2, 13);
    check_job("pair masks of one parity per unit", S, x.data(), false);
    ref_l2_work(2, wu, wp);
    CHECK(cpustage_run_single_sparse(rr, 2, x.data(), wf, 5, 4.0f, 25.0f, CPUJOB_OUT_BF16, -100, out.data(), mk.data(),
                                     0, nullptr, work) == 0, "run_single_sparse");
    CHECK(work[1] == wu && work[2] == wp && wp == 2u * wu, "one parity: work %u / %u / %u (reference %u / %u)", work[0],
          work[1], work[2], wu, wp);
    JobSpec S1 = make_spec(1, 3, recs, w3, CPUJOB_OUT_BF16 | CPUJOB_NO_BF16);
    mask_neurons(m[0], 400, 8);
    S1.mask[0] = m[0];
    check_job("neuron masks, no bf16 on gate / up", S1, x.data(), true);
    JobSpec S0 = make_spec(1, 3, recs, w3, 0u, 0.0f);
    S0.mask[0] = m[0];
    check_job("neuron masks, no out bf16, beta 0", S0, x.data(), true);
  }
  {  // the gate-first rule, alone and inside masks
    for (int k : {1, 4, 15}) {
      JobSpec S = make_spec(2, 5, recs, w2);
      S.gate_keep = k;
      char name[64];
      std::snprintf(name, sizeof(name), "gate first, %d of 16 pairs", k);
      check_job(name, S, x.data(), false);
    }
    JobSpec S = make_spec(3, 8, recs, w3);
    mask_neurons(m[0], 500, 9); mask_pairs(m[1], 8, 10); mask_units(m[2], 60, 11);
    S.mask[0] = m[0]; S.mask[1] = m[1]; S.mask[2] = m[2];
    S.gate_keep = 3;
    check_job("gate first (3) inside masks, 8 rows", S, x.data(), false);
    unsigned work[3] = {0, 0, 0}, wu = 0, wp = 0;
    ref_l2_work(3, wu, wp);                        // (the planes the rule's kept pairs lie in: known to linear 1 only)
    std::vector<float> out((size_t)8 * H);
    const void* rr[PMAX] = {recs[0], recs[1], recs[2]};
    float wf[PMAX * MAXT] = {};
    for (int p = 0; p < 3; ++p) for (int t = 0; t < MAXT; ++t) wf[p * MAXT + t] = S.w[p][t];
    CHECK(cpustage_run_single_sparse(rr, 3, x.data(), wf, 8, 4.0f, 25.0f, CPUJOB_OUT_BF16, -100, out.data(), mk.data(),
                                     3, nullptr, work) == 0, "run_single_sparse");
    unsigned want1 = 0, want2 = 0;                 // picks 0 and 2 have rows; pick 1 has none: no work counted
    for (int p : {0, 2})
      for (int u = 0; u < MASK_WORDS; ++u) {
        const int c = __builtin_popcount((m[p][u] | (m[p][u] >> 1)) & 0x55555555u);
        want1 += (unsigned)(c + std::min(c, 3));
        want2 += m[p][u] != 0u;
      }
    CHECK(work[0] == want1 && work[1] == want2 && work[1] == wu && work[2] == wp,
          "gate first inside masks: work %u / %u / %u, want %u / %u / %u", work[0], work[1], work[2], want1, want2, wp);
    JobSpec Sn = make_spec(1, 3, recs, w3, CPUJOB_OUT_BF16 | CPUJOB_NO_BF16);
    Sn.gate_keep = 5;
    check_job("gate first (5), no bf16 on gate / up", Sn, x.data(), false);
    // every gate equal (an all-zero row): the ties keep the lower pairs; the rows are zero either way
    std::vector<float> xz((size_t)MAXT * H, 0.0f);
    std::memcpy(xz.data() + H, x.data() + H, sizeof(float) * H);          // row 1 is a real row
    const float wz[PMAX][MAXT] = {{0.3f}, {0.2f, 0.1f}};
    JobSpec Sz = make_spec(2, 2, recs, wz);
    Sz.gate_keep = 4;
    check_job("gate first (4), a zero row (ties)", Sz, xz.data(), false);
  }
  {  // eight picks, five rows, every source at once
    const float w[PMAX][MAXT] = {{0.30f, 0.21f}, {0.25f, 0, 0, 0.18f}, {0, 0.12f, 0.07f, 0, 0.33f}, {0.11f, 0.09f},
                                 {0, 0, 0, 0, 0.05f}, {0.02f, 0.03f, 0.04f, 0.05f, 0.06f}, {0, 0, 0.27f},
                                 {0.08f, 0, 0, 0, 0.01f}};
    const uint8_t* r8[PMAX];
    for (int p = 0; p < PMAX; ++p) r8[p] = recs[p % 3];
    JobSpec S = make_spec(8, 5, r8, w);
    for (int p = 0; p < PMAX; ++p) {
      if (p % 3 == 0) mask_pairs(m[p], 4, 20 + (uint64_t)p);
      else if (p % 3 == 1) mask_units(m[p], 40, 20 + (uint64_t)p);
      else mask_neurons(m[p], 300, 20 + (uint64_t)p);
      S.mask[p] = m[p];
    }
    check_job("eight picks, five rows, masks", S, x.data(), false);
    S.gate_keep = 2;
    check_job("eight picks, masks + gate first (2)", S, x.data(), false);
  }
}

// ------------------------------------------------------------------------------------------------------ the pool
static void* seg_alloc() {
  void* p = nullptr;
  if (posix_memalign(&p, 65536, CPUSEG2_BYTES) != 0) return nullptr;
  std::memset(p, 0, CPUSEG2_BYTES);
  return p;
}
static int first_core(int n) {            // the first n consecutive cores this process may use, or -1
  cpu_set_t cs;
  CPU_ZERO(&cs);
  if (sched_getaffinity(0, sizeof(cs), &cs) != 0) return -1;
  for (int c = CPU_SETSIZE - n; c >= 0; --c) {
    bool ok = true;
    for (int i = 0; i < n && ok; ++i) ok = CPU_ISSET(c + i, &cs);
    if (ok) return c;                     // the highest such range (the engine's own threads sit on the low cores)
  }
  return -1;
}
static int count_cores() {
  cpu_set_t cs;
  CPU_ZERO(&cs);
  if (sched_getaffinity(0, sizeof(cs), &cs) != 0) return 0;
  return CPU_COUNT(&cs);
}
static void stats(unsigned long long* s) { cpustage_stats_n(s, S_WORDS); }
static void sleep_us(long us) {
  struct timespec ts = {us / 1000000, (us % 1000000) * 1000};
  nanosleep(&ts, nullptr);
}
static uint64_t done_word(void* seg, int s) {
  return __atomic_load_n(reinterpret_cast<const uint64_t*>(seg_done(static_cast<uint8_t*>(seg), s)), __ATOMIC_ACQUIRE);
}

// A job of the pool tests: records by bank slot, weights, the rows it reads (x), its expected rows.
struct PJob {
  int P = 1, T = 1, layer = 7;
  int slots[PMAX] = {};
  float w[PMAX * MAXT] = {};
  unsigned flags = CPUJOB_OUT_BF16;
  float alpha = 4.0f;
  std::vector<float> want;
  // sparse jobs: what the job's flags make the pool use (the expectation is the single-thread kernel on the AND)
  unsigned gate_keep = 0;
  std::vector<uint32_t> umasks, nmasks;        // [P][3] / [P][96], empty = not sent
};
static PJob make_pjob(int nrec, int P, int T, uint64_t seed, unsigned flags = CPUJOB_OUT_BF16) {
  PJob j;
  j.P = P;
  j.T = T;
  j.flags = flags;
  g_rng = seed * 0xA24BAED4963EE407ull + 3ull;
  for (int p = 0; p < P; ++p) {
    j.slots[p] = (int)(rnd64() % (uint64_t)nrec);
    const int used = 1 + (int)(rnd64() % (uint64_t)std::min(T, 3));
    for (int k = 0; k < used; ++k) j.w[p * MAXT + (int)(rnd64() % (uint64_t)T)] = 0.02f + 0.3f * rndu();
  }
  return j;
}
static void expect(PJob& j, const uint8_t* bank, const float* x, const uint32_t* table = nullptr) {
  const void* recs[PMAX] = {};
  for (int p = 0; p < j.P; ++p) recs[p] = bank + (size_t)j.slots[p] * (size_t)REC_BYTES;
  j.want.assign((size_t)j.T * H, 0.0f);
  if (j.flags & CPUJOB_SPARSE_BITS) {          // the AND of the sources the flags name
    std::vector<uint32_t> m((size_t)j.P * MASK_WORDS, 0xFFFFFFFFu);
    bool any = false;
    for (int p = 0; p < j.P; ++p)
      for (int u = 0; u < MASK_WORDS; ++u) {
        uint32_t& d = m[(size_t)p * MASK_WORDS + u];
        if ((j.flags & CPUJOB_MASK_TABLE) && table != nullptr) {
          d &= table[(size_t)j.slots[p] * MASK_WORDS + u];
          any = true;
        }
        if (j.flags & CPUJOB_MASK_UNITS) {
          if (!((j.umasks[(size_t)p * UMASK_WORDS + (u >> 5)] >> (u & 31)) & 1u)) d = 0u;
          any = true;
        }
        if (j.flags & CPUJOB_MASK_NEURONS) {
          d &= j.nmasks[(size_t)p * MASK_WORDS + u];
          any = true;
        }
      }
    const int rc = cpustage_run_single_sparse(recs, j.P, x, j.w, j.T, j.alpha, 25.0f, j.flags, -100, j.want.data(),
                                              any ? m.data() : nullptr,
                                              (j.flags & CPUJOB_GATE_KEEP) ? (int)j.gate_keep : 0, nullptr, nullptr);
    CHECK(rc == 0, "run_single_sparse %d", rc);
    return;
  }
  const int rc =
      cpustage_run_single(recs, j.P, x, j.w, j.T, j.alpha, 25.0f, j.flags, -100, j.want.data(), nullptr, nullptr);
  CHECK(rc == 0, "run_single %d", rc);
}
static unsigned long long post(void* seg, uint64_t seq, const PJob& j, const float* x) {
  if ((j.flags & CPUJOB_SPARSE_BITS) || j.gate_keep != 0 || !j.umasks.empty() || !j.nmasks.empty())
    return cpustage_test_post_sparse(seg, seq, j.layer, j.slots, j.P, x, j.w, j.T, j.alpha, 25.0f, j.flags, -100,
                                     j.gate_keep, j.umasks.empty() ? nullptr : j.umasks.data(),
                                     j.nmasks.empty() ? nullptr : j.nmasks.data());
  return cpustage_test_post(seg, seq, j.layer, j.slots, j.P, x, j.w, j.T, j.alpha, 25.0f, j.flags, -100);
}
static long diff_rows(void* seg, uint64_t seq, const PJob& j) {
  const float* res = reinterpret_cast<const float*>(seg_res(static_cast<uint8_t*>(seg), (int)(seq % NSLOT)));
  long bad = 0;
  for (size_t i = 0; i < (size_t)j.T * H; ++i) bad += !same_bits(res[i], j.want[i]);
  return bad;
}

static void test_pool(const uint8_t* bank, int nrec) {
  std::printf("7  the pool (and 8, 9, 11: the job ring)\n");
  std::vector<float> x((size_t)MAXT * H);
  make_x(x.data(), MAXT, 2024);
  const int counts[] = {1, 2, 3, 8, 24, 32, 48};
  const unsigned long long LONG_NS = 60000000000ull;
  int ran = 0;
  for (int nt : counts) {
    const int core0 = first_core(nt);
    if (core0 < 0) { std::printf("   %d threads: not enough cores in this process's set, skipped\n", nt); continue; }
    ++ran;
    void* seg = seg_alloc();
    CHECK(seg != nullptr, "segment allocation");
    if (seg == nullptr) return;
    CHECK(cpustage_init(seg, nt, core0, 0) == 0, "init");
    CHECK(cpustage_set_layer(7, bank, nrec) == 0, "set_layer");
    // 13: layer 8 = the same bank with a mask table (4 of each unit's 16 pairs, a few units dropped per record)
    std::vector<uint32_t> table((size_t)nrec * MASK_WORDS), dropped(MASK_WORDS);
    for (int e = 0; e < nrec; ++e) {
      uint32_t* row = table.data() + (size_t)e * MASK_WORDS;
      mask_pairs(row, 4, 500 + (uint64_t)e);
      mask_units(dropped.data(), 80, 600 + (uint64_t)e);
      for (int u = 0; u < MASK_WORDS; ++u) row[u] &= dropped[u];
    }
    CHECK(cpustage_set_masks(9, table.data(), nrec) != 0, "a mask table for a layer without a bank was accepted");
    CHECK(cpustage_set_layer(8, bank, nrec) == 0, "set_layer 8");
    CHECK(cpustage_set_masks(8, table.data(), nrec - 1) != 0, "a mask table of another size was accepted");
    CHECK(cpustage_set_masks(8, table.data(), nrec) == 0, "set_masks");
    CHECK(cpustage_start() == 0, "start");
    CHECK(cpustage_set_masks(8, nullptr, nrec) != 0, "set_masks on a running pool was accepted");
    unsigned long long s0[S_WORDS], s1[S_WORDS], st = 0;
    uint64_t seq = 0;
    // 7: jobs of 1, 2, 3 and 8 records, each against the single-thread result
    long bad = 0;
    int njobs = 0;
    for (int P : {1, 2, 3, 8}) {
      for (int T : {1, 4, 5}) {
        PJob j = make_pjob(nrec, P, T, 1000u * (unsigned)P + (unsigned)T);
        expect(j, bank, x.data());
        const unsigned long long tag = post(seg, ++seq, j, x.data());
        const int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
        CHECK(rc == 0 && st == 0, "%d threads, %d picks x %d rows: wait %d status %llu", nt, P, T, rc, st);
        bad += diff_rows(seg, seq, j);
        ++njobs;
      }
    }
    CHECK(bad == 0, "%d threads: %ld elements differ from the single-thread result", nt, bad);
    // refused jobs: each publishes an error under its own tag
    stats(s0);
    {
      PJob j = make_pjob(nrec, 2, 4, 77);
      j.slots[1] = nrec + 5;                                                            // a slot outside the bank
      unsigned long long tag = post(seg, ++seq, j, x.data());
      int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      CHECK(rc == 0 && (st & CPUSEG_ST_ERROR), "%d threads: a bad slot was not refused (wait %d status %llu)", nt, rc,
            st);
      j = make_pjob(nrec, 1, 4, 78);
      j.layer = 9;                                                                      // an unregistered layer
      tag = post(seg, ++seq, j, x.data());
      rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      CHECK(rc == 0 && (st & CPUSEG_ST_ERROR), "%d threads: an unknown layer was not refused", nt);
      j = make_pjob(nrec, PMAX, 4, 79);
      tag = cpustage_test_post(seg, ++seq, 7, j.slots, PMAX + 1, x.data(), j.w, 4, 4.0f, 25.0f, CPUJOB_OUT_BF16, -100);
      rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      CHECK(rc == 0 && (st & CPUSEG_ST_ERROR), "%d threads: 9 records were not refused", nt);
      j = make_pjob(nrec, 1, 4, 80);
      cpustage_test_hold(1);                                                            // the pool reads nothing ...
      sleep_us(2000);
      tag = post(seg, ++seq, j, x.data());                                              // ... of this 4-row job ...
      reinterpret_cast<CpuJob2*>(seg_job(static_cast<uint8_t*>(seg), (int)(seq % NSLOT)))->n_rows = 3;   // ... now 3
      cpustage_test_hold(0);
      rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      CHECK(rc == 0 && (st & CPUSEG_ST_ERROR), "%d threads: a header that disagrees with its tag was not refused", nt);
      j = make_pjob(nrec, 2, 2, 81);
      j.w[1 * MAXT + 1] = std::nanf("");                                                // a non-finite weight
      tag = post(seg, ++seq, j, x.data());
      rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      CHECK(rc == 0 && (st & CPUSEG_ST_ERROR), "%d threads: a NaN weight was not refused", nt);
      j = make_pjob(nrec, 1, 2, 82);
      j.alpha = 0.0f;                                                                   // SiTU alpha 0
      tag = post(seg, ++seq, j, x.data());
      rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      CHECK(rc == 0 && (st & CPUSEG_ST_ERROR), "%d threads: alpha 0 was not refused", nt);
    }
    stats(s1);
    CHECK(s1[S_REFUSED] - s0[S_REFUSED] == 6, "%d threads: %llu refused, want 6", nt, s1[S_REFUSED] - s0[S_REFUSED]);
    // an on-time job is counted as one
    {
      PJob j = make_pjob(nrec, 2, 5, 83, CPUJOB_OUT_BF16 | CPUJOB2_ONTIME);
      expect(j, bank, x.data());
      const unsigned long long tag = post(seg, ++seq, j, x.data());
      const int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      stats(s0);
      CHECK(rc == 0 && st == 0 && diff_rows(seg, seq, j) == 0 && s0[S_ONTIME] - s1[S_ONTIME] == 1,
            "%d threads: the on-time job (wait %d status %llu, on-time count %llu)", nt, rc, st,
            s0[S_ONTIME] - s1[S_ONTIME]);
    }
    // 8: three jobs back to back, queued behind a held pool, then run in order; each slot keeps its own rows
    {
      stats(s0);
      PJob j[3] = {make_pjob(nrec, 3, 5, 90), make_pjob(nrec, 1, 2, 91), make_pjob(nrec, 5, 5, 92)};
      unsigned long long tags[3];
      cpustage_test_hold(1);
      sleep_us(2000);
      for (int k = 0; k < 3; ++k) { expect(j[k], bank, x.data()); tags[k] = post(seg, ++seq, j[k], x.data()); }
      cpustage_test_hold(0);
      long b8 = 0;
      for (int k = 0; k < 3; ++k) {
        const int rc = cpustage_test_wait(seg, tags[k], LONG_NS, &st);
        CHECK(rc == 0 && st == 0, "%d threads: queued job %d (wait %d status %llu)", nt, k, rc, st);
      }
      for (int k = 0; k < 3; ++k) b8 += diff_rows(seg, seq - 2 + (uint64_t)k, j[k]);
      stats(s1);
      CHECK(b8 == 0, "%d threads: queued jobs: %ld wrong elements", nt, b8);
      CHECK(s1[S_DONE] - s0[S_DONE] == 3 && s1[S_STALE] == s0[S_STALE] && s1[S_QMAX] >= 2,
            "%d threads: queued jobs: done %llu stale %llu max queue %llu", nt, s1[S_DONE] - s0[S_DONE],
            s1[S_STALE] - s0[S_STALE], s1[S_QMAX]);
      // and free-running: posted as fast as the host can, all three run
      for (int k = 0; k < 3; ++k) tags[k] = post(seg, ++seq, j[k], x.data());
      b8 = 0;
      for (int k = 0; k < 3; ++k) {
        const int rc = cpustage_test_wait(seg, tags[k], LONG_NS, &st);
        CHECK(rc == 0 && st == 0, "%d threads: back-to-back job %d (wait %d status %llu)", nt, k, rc, st);
        b8 += diff_rows(seg, seq - 2 + (uint64_t)k, j[k]);
      }
      CHECK(b8 == 0, "%d threads: back-to-back jobs: %ld wrong elements", nt, b8);
    }
    // 9a: NSLOT + 2 jobs while held: the oldest three are stale and publish nothing, the newest three run
    {
      stats(s0);
      PJob j[NSLOT + 2];
      unsigned long long tags[NSLOT + 2];
      cpustage_test_hold(1);
      sleep_us(2000);
      const uint64_t first = seq + 1;
      const uint64_t before = done_word(seg, (int)((first + 2) % NSLOT));
      for (int k = 0; k < NSLOT + 2; ++k) {
        j[k] = make_pjob(nrec, 1 + k % 3, 3, 100 + (uint64_t)k);
        expect(j[k], bank, x.data());
        tags[k] = post(seg, ++seq, j[k], x.data());
      }
      cpustage_test_hold(0);
      long b9 = 0;
      for (int k = 3; k < NSLOT + 2; ++k) {
        const int rc = cpustage_test_wait(seg, tags[k], LONG_NS, &st);
        CHECK(rc == 0 && st == 0, "%d threads: the newest jobs: job %d (wait %d status %llu)", nt, k, rc, st);
        b9 += diff_rows(seg, first + (uint64_t)k, j[k]);
      }
      sleep_us(1000);
      stats(s1);
      CHECK(b9 == 0, "%d threads: the newest jobs: %ld wrong elements", nt, b9);
      CHECK(s1[S_STALE] - s0[S_STALE] == 3 && s1[S_DONE] - s0[S_DONE] == 3,
            "%d threads: behind the door: stale %llu (want 3), done %llu (want 3)", nt, s1[S_STALE] - s0[S_STALE],
            s1[S_DONE] - s0[S_DONE]);
      // the slot of the third-oldest is no one else's: its done word did not move
      CHECK(done_word(seg, (int)((first + 2) % NSLOT)) == before, "%d threads: a skipped job published its done tag",
            nt);
    }
    // 9b: a slot whose header carries another sequence number (rewritten): skipped, nothing published
    {
      stats(s0);
      cpustage_test_hold(1);
      sleep_us(2000);
      PJob j = make_pjob(nrec, 1, 2, 120);
      expect(j, bank, x.data());
      const uint64_t sq = ++seq;
      post(seg, sq, j, x.data());
      const uint64_t before = done_word(seg, (int)(sq % NSLOT));
      CpuJob2* h = reinterpret_cast<CpuJob2*>(seg_job(static_cast<uint8_t*>(seg), (int)(sq % NSLOT)));
      h->tag = cpuseg_tag(sq - NSLOT, 7, 2);                                            // the job NSLOT earlier
      cpustage_test_hold(0);
      PJob k = make_pjob(nrec, 2, 3, 121);
      expect(k, bank, x.data());
      const unsigned long long tag = post(seg, ++seq, k, x.data());
      const int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      stats(s1);
      CHECK(rc == 0 && st == 0 && diff_rows(seg, seq, k) == 0, "%d threads: the job after a rewritten slot", nt);
      CHECK(s1[S_STALE] - s0[S_STALE] == 1 && done_word(seg, (int)(sq % NSLOT)) == before,
            "%d threads: a rewritten slot: stale %llu (want 1)", nt, s1[S_STALE] - s0[S_STALE]);
    }
    // 9c: a long job overtaken by NSLOT - 1 newer ones is abandoned (or done first: then its rows are right)
    {
      stats(s0);
      PJob big = make_pjob(nrec, PMAX, MAXT, 130);
      for (int p = 0; p < PMAX; ++p)
        for (int t = 0; t < MAXT; ++t) big.w[p * MAXT + t] = 0.01f + 0.01f * (float)(p + t);
      expect(big, bank, x.data());
      const uint64_t sb = ++seq;
      const unsigned long long btag = post(seg, sb, big, x.data());
      sleep_us(1500);
      PJob j[NSLOT - 1];
      unsigned long long tags[NSLOT - 1];
      for (int k = 0; k < NSLOT - 1; ++k) {
        j[k] = make_pjob(nrec, 1, 2, 140 + (uint64_t)k);
        expect(j[k], bank, x.data());
        tags[k] = post(seg, ++seq, j[k], x.data());
      }
      long b9 = 0;
      for (int k = 0; k < NSLOT - 1; ++k) {
        const int rc = cpustage_test_wait(seg, tags[k], LONG_NS, &st);
        CHECK(rc == 0 && st == 0, "%d threads: after the long job: job %d (wait %d status %llu)", nt, k, rc, st);
        b9 += diff_rows(seg, sb + 1 + (uint64_t)k, j[k]);
      }
      stats(s1);
      const bool big_done = done_word(seg, (int)(sb % NSLOT)) == btag;
      const unsigned long long ab = s1[S_ABANDONED] - s0[S_ABANDONED], stl = s1[S_STALE] - s0[S_STALE];
      CHECK(b9 == 0, "%d threads: after the long job: %ld wrong elements", nt, b9);
      CHECK((big_done ? 1 : 0) + ab + stl == 1, "%d threads: the long job: done %d abandoned %llu stale %llu", nt,
            big_done ? 1 : 0, ab, stl);
      if (big_done) CHECK(diff_rows(seg, sb, big) == 0, "%d threads: the long job finished with wrong rows", nt);
      std::printf("   %2d threads: the overtaken long job was %s\n", nt,
                  big_done ? "done first" : (ab ? "abandoned" : "skipped"));
    }
    // 11: the door reset to a small sequence number (the engine restarted, the pool kept): the next job runs
    {
      stats(s0);
      PJob j = make_pjob(nrec, 2, 4, 150);
      expect(j, bank, x.data());
      seq = 1;
      unsigned long long tag = post(seg, seq, j, x.data());
      int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      CHECK(rc == 0 && st == 0 && diff_rows(seg, seq, j) == 0, "%d threads: the first job after a door reset", nt);
      PJob k = make_pjob(nrec, 1, 3, 151);
      expect(k, bank, x.data());
      tag = post(seg, ++seq, k, x.data());
      rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      stats(s1);
      CHECK(rc == 0 && st == 0 && diff_rows(seg, seq, k) == 0, "%d threads: the second job after a door reset", nt);
      CHECK(s1[S_RESETS] - s0[S_RESETS] == 1, "%d threads: door resets %llu, want 1", nt, s1[S_RESETS] - s0[S_RESETS]);
    }
    // 13: sparse jobs through the ring, each against the single-thread kernel on the same masks
    {
      stats(s0);
      long b13 = 0;
      int n13 = 0;
      unsigned long long want_pairs = 0, want_units = 0, want_planes = 0;
      const auto run13 = [&](PJob& j, const uint32_t* tab, const char* what) {
        expect(j, bank, x.data(), tab);
        const unsigned long long tag = post(seg, ++seq, j, x.data());
        const int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
        const long d = diff_rows(seg, seq, j);
        CHECK(rc == 0 && st == 0 && d == 0, "%d threads: sparse job (%s): wait %d status %llu, %ld wrong elements", nt,
              what, rc, st, d);
        b13 += d;
        ++n13;
      };
      {  // the table
        PJob j = make_pjob(nrec, 3, 5, 200, CPUJOB_OUT_BF16 | CPUJOB_MASK_TABLE);
        j.layer = 8;
        run13(j, table.data(), "table");
        for (int p = 0; p < j.P; ++p) {
          bool used = false;
          for (int t = 0; t < j.T; ++t) used = used || j.w[p * MAXT + t] != 0.0f;
          const uint32_t* row = table.data() + (size_t)j.slots[p] * MASK_WORDS;
          for (int u = 0; used && u < MASK_WORDS; ++u) {
            want_pairs += 2ull * (unsigned)__builtin_popcount((row[u] | (row[u] >> 1)) & 0x55555555u);
            want_units += row[u] != 0u;
            for (int pp = 0; pp < 4; ++pp) want_planes += (row[u] & (0x11111111u << pp)) != 0u;
          }
        }
        stats(s1);
        CHECK(s1[S_SPARSE] - s0[S_SPARSE] == 1 && s1[S_L1_PAIRS] - s0[S_L1_PAIRS] == want_pairs &&
                  s1[S_L2_UNITS] - s0[S_L2_UNITS] == want_units && s1[S_L2_PLANES] - s0[S_L2_PLANES] == want_planes,
              "%d threads: table job counters: sparse %llu, pairs %llu (want %llu), units %llu (want %llu), planes "
              "%llu (want %llu)", nt, s1[S_SPARSE] - s0[S_SPARSE], s1[S_L1_PAIRS] - s0[S_L1_PAIRS], want_pairs,
              s1[S_L2_UNITS] - s0[S_L2_UNITS], want_units, s1[S_L2_PLANES] - s0[S_L2_PLANES], want_planes);
        PJob k = make_pjob(nrec, 2, 4, 201, CPUJOB_OUT_BF16 | CPUJOB_MASK_TABLE);   // a layer without a table: full
        run13(k, nullptr, "table flag, no table");
        stats(s0);
        CHECK(s0[S_SPARSE] - s1[S_SPARSE] == 0, "%d threads: a job on a layer without a table ran sparse", nt);
      }
      {  // unit masks in the job slot; neuron masks in the activation slot; both with the table
        PJob j = make_pjob(nrec, 2, 5, 202, CPUJOB_OUT_BF16 | CPUJOB_MASK_UNITS);
        j.umasks.assign((size_t)j.P * UMASK_WORDS, 0u);
        std::vector<uint32_t> mm(MASK_WORDS);
        for (int p = 0; p < j.P; ++p) {
          mask_units(mm.data(), 30 + 20 * p, 210 + (uint64_t)p);
          units_of(mm.data(), j.umasks.data() + (size_t)p * UMASK_WORDS);
        }
        run13(j, nullptr, "unit masks");
        PJob k = make_pjob(nrec, 8, 5, 203, CPUJOB_OUT_BF16 | CPUJOB_MASK_NEURONS);
        k.nmasks.assign((size_t)k.P * MASK_WORDS, 0u);
        for (int p = 0; p < k.P; ++p) mask_neurons(k.nmasks.data() + (size_t)p * MASK_WORDS, 150 + 100 * p, 220 + (uint64_t)p);
        run13(k, nullptr, "neuron masks");
        PJob a = make_pjob(nrec, 3, 4, 204, CPUJOB_OUT_BF16 | CPUJOB_MASK_TABLE | CPUJOB_MASK_UNITS | CPUJOB_MASK_NEURONS);
        a.layer = 8;
        a.umasks = j.umasks;
        a.umasks.resize((size_t)a.P * UMASK_WORDS, 0xFFFFFFFFu);
        a.nmasks.assign(k.nmasks.begin(), k.nmasks.begin() + (size_t)a.P * MASK_WORDS);
        run13(a, table.data(), "table + unit + neuron masks");
        // a job without the flag bits ignores the bytes the last jobs left (and those written now)
        PJob o = make_pjob(nrec, 2, 5, 205);
        o.umasks.assign((size_t)o.P * UMASK_WORDS, 0u);
        o.nmasks.assign((size_t)o.P * MASK_WORDS, 0u);
        o.gate_keep = 3;
        stats(s0);
        run13(o, nullptr, "no flag bits, masks present");
        stats(s1);
        CHECK(s1[S_SPARSE] - s0[S_SPARSE] == 0, "%d threads: a job without the flag bits ran sparse", nt);
      }
      {  // the gate-first rule, alone and with the table
        for (unsigned kk : {1u, 4u, 16u}) {
          PJob j = make_pjob(nrec, 3, 5, 230 + kk, CPUJOB_OUT_BF16 | CPUJOB_GATE_KEEP);
          j.gate_keep = kk;
          run13(j, nullptr, "gate first");
        }
        PJob j = make_pjob(nrec, 5, 5, 240, CPUJOB_OUT_BF16 | CPUJOB_GATE_KEEP | CPUJOB_MASK_TABLE);
        j.layer = 8;
        j.gate_keep = 2;
        run13(j, table.data(), "gate first inside the table");
        stats(s0);
        for (unsigned bad_keep : {0u, 17u}) {     // refused: published with an error under its own tag
          PJob r = make_pjob(nrec, 1, 2, 250, CPUJOB_OUT_BF16 | CPUJOB_GATE_KEEP);
          r.gate_keep = bad_keep;
          const unsigned long long tag = post(seg, ++seq, r, x.data());
          const int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
          CHECK(rc == 0 && (st & CPUSEG_ST_ERROR), "%d threads: gate-first parameter %u was not refused", nt, bad_keep);
        }
        stats(s1);
        CHECK(s1[S_REFUSED] - s0[S_REFUSED] == 2, "%d threads: %llu refused, want 2", nt, s1[S_REFUSED] - s0[S_REFUSED]);
      }
      CHECK(b13 == 0, "%d threads: sparse jobs: %ld wrong elements in %d jobs", nt, b13, n13);
    }
    cpustage_stop();
    stats(s1);
    std::printf("   %2d threads on cores %d..%d: %s; done %llu, refused %llu, stale %llu, abandoned %llu, resets %llu, "
                "on-time %llu, sparse %llu, mean job %.0f us\n", nt, core0, core0 + nt - 1,
                g_fail == 0 ? "every job's rows bit-equal to the single-thread results" : "FAILURES above", s1[S_DONE],
                s1[S_REFUSED], s1[S_STALE], s1[S_ABANDONED], s1[S_RESETS], s1[S_ONTIME], s1[S_SPARSE],
                s1[S_DONE] ? (double)s1[S_JOB_NS] / (double)s1[S_DONE] / 1000.0 : 0.0);
    CHECK(s1[S_RUNNING] == 0, "running word after stop");
    std::free(seg);
  }
  CHECK(ran > 0, "no pool size fits this process's CPU set");
  // a pool that cannot pin its threads does not start
  {
    void* seg = seg_alloc();
    cpu_set_t cs;
    CPU_ZERO(&cs);
    sched_getaffinity(0, sizeof(cs), &cs);
    int outside = -1;
    for (int c = 0; c < CPU_SETSIZE - 1 && outside < 0; ++c)
      if (!CPU_ISSET(c, &cs)) outside = c;
    if (outside >= 0) {
      CHECK(cpustage_init(seg, 1, outside, 0) == 0 && cpustage_start() == -3,
            "a pool on core %d (outside the set) started", outside);
    }
    std::free(seg);
  }
}


// ------------------------------------------------------------------------------------------- hi2-k2 records
// A synthetic record whose scales fit hi2-k2, as the checkpoint's do: every scale row has a level and 1-4 values from
// it; `exc_tiles` tiles then get 1-4 bytes outside their row's window (a far value, or 0 = an empty block), in
// first / last rows and K-blocks too. over: one tile gets six such bytes (more than a tile's four entries).
static void make_record_k2able(uint8_t* rec, uint64_t seed, int exc_tiles, bool over = false) {
  make_record(rec, seed);
  g_rng = seed * 0xC2B2AE3D27D4EB4Full + 0x51ull;
  for (int which = 1; which <= 2; ++which) {
    const RefLin L = ref_lin(rec, which);
    uint8_t* sc = const_cast<uint8_t*>(L.scales);
    const int nk = L.K / 32;
    for (int sr = 0; sr < L.rows; ++sr) {
      const int level = 109 + (int)(rnd64() % 9), span = 1 + (int)(rnd64() % 4);
      for (int kb = 0; kb < nk; ++kb)
        sc[((size_t)(kb / 4) * (size_t)L.rows + (size_t)sr) * 4 + (size_t)(kb % 4)] =
            (uint8_t)(level + (int)(rnd64() % (uint64_t)span));
    }
  }
  const auto poke = [&](int which, int tile, int n) {
    const RefLin L = ref_lin(rec, which);
    uint8_t* sc = const_cast<uint8_t*>(L.scales);
    const int nk = L.K / 32;
    for (int i = 0; i < n; ++i) {
      const int pick = (int)(rnd64() % 4), kpick = (int)(rnd64() % 4);
      const int sr = 128 * tile + (pick == 0 ? 0 : (pick == 1 ? 127 : (int)(rnd64() % 128)));
      const int kb = kpick == 0 ? 0 : (kpick == 1 ? nk - 1 : (int)(rnd64() % (uint64_t)nk));
      const int v = rnd64() % 3 == 0 ? 0 : (rnd64() % 2 == 0 ? 130 + (int)(rnd64() % 20) : 90 + (int)(rnd64() % 8));
      sc[((size_t)(kb / 4) * (size_t)L.rows + (size_t)sr) * 4 + (size_t)(kb % 4)] = (uint8_t)v;
    }
  };
  std::vector<int> used[2] = {std::vector<int>(R1 / 128, 0), std::vector<int>(R2 / 128, 0)};
  for (int e = 0; e < exc_tiles; ++e) {
    const int which = 1 + (e & 1), tiles = (which == 1 ? R1 : R2) / 128;
    const int tile = e < 2 ? 0 : (e < 4 ? tiles - 1 : (int)(rnd64() % (uint64_t)tiles));
    int& u = used[which - 1][(size_t)tile];
    const int n = std::min(1 + (int)(rnd64() % 4), K2_EXC_TILE - u);     // a tile holds four entries
    u += n;
    poke(which, tile, n);
  }
  if (over) {                                         // six distinct bytes of one tile (rows 3, 9, 15, ...)
    const RefLin L = ref_lin(rec, 1);
    uint8_t* sc = const_cast<uint8_t*>(L.scales);
    for (int i = 0; i < 6; ++i)
      sc[((size_t)(i % 5) * (size_t)L.rows + (size_t)(128 * 7 + 3 + 6 * i)) * 4 + 1] = (uint8_t)(200 + i);
  }
}

static bool same_words(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// 14: hi2-k2 records. The encoder / decoder pair, the scale words read in place, whole jobs (full and sparse) and
// the pool (both readers) against the hi2-k1 path on the same experts: every result word equal.
static void test_k2(const uint8_t* real, int nreal) {
  std::printf("14 hi2-k2 records (packed block scales): the same bits as hi2-k1\n");
  CHECK(cpustage_record_bytes_fmt(0) == REC_BYTES && cpustage_record_bytes_fmt(1) == REC_BYTES_K2, "record sizes");
  const int NREC = 6 + (real != nullptr ? nreal : 0);
  std::vector<uint8_t> k1((size_t)NREC * REC_BYTES), k2((size_t)NREC * REC_BYTES_K2), back((size_t)REC_BYTES);
  const int exc[6] = {0, 6, 40, 3, 0, 17};
  for (int e = 0; e < 6; ++e) make_record_k2able(k1.data() + (size_t)e * REC_BYTES, 4000 + (uint64_t)e, exc[e]);
  for (int e = 6; e < NREC; ++e) std::memcpy(k1.data() + (size_t)e * REC_BYTES, real + (size_t)(e - 6) * REC_BYTES, REC_BYTES);
  // a. encode, decode (the NEON decoder), status; entries counted
  long entries = 0, entries_real = 0;
  for (int e = 0; e < NREC; ++e) {
    const uint8_t* a = k1.data() + (size_t)e * REC_BYTES;
    uint8_t* b = k2.data() + (size_t)e * REC_BYTES_K2;
    const long over = cpustage_test_k1_to_k2(a, b);
    CHECK(over == 0, "record %d: %ld exceptions did not fit", e, over);
    std::memset(back.data(), 0xA5, back.size());
    const long st = cpustage_test_k2_to_k1(b, back.data());
    CHECK(st == 0, "record %d: status %ld", e, st);
    CHECK(std::memcmp(a, back.data(), (size_t)REC_BYTES) == 0, "record %d: decode(encode) is not the hi2-k1 record", e);
    CHECK(std::memcmp(a, b, (size_t)(C13 + C2)) == 0, "record %d: code bytes", e);
    for (int u = 0; u < R1 / K2_UNIT_ROWS + R2 / K2_UNIT_ROWS; ++u) {     // every unit's entries
      const int u2 = u - R1 / K2_UNIT_ROWS;
      const long long o = C13 + C2 + (u2 < 0 ? (long long)u * K2_UNIT13 : K2_P13 + (long long)u2 * K2_UNIT2) + K2_UNIT_ROWS;
      for (int i = 0; i < K2_EXC; ++i) {
        uint32_t v;
        std::memcpy(&v, b + o + 4 * i, 4);
        entries += v != K2_EMPTY;
        entries_real += e >= 6 && v != K2_EMPTY;
      }
    }
  }
  {
    std::vector<uint8_t> bad((size_t)REC_BYTES), badk2((size_t)REC_BYTES_K2);
    make_record_k2able(bad.data(), 4100, 0, true);
    const long over = cpustage_test_k1_to_k2(bad.data(), badk2.data());
    CHECK(over == 2, "a tile with six exceptions: %ld did not fit, want 2", over);
    CHECK(cpustage_test_k2_to_k1(badk2.data(), back.data()) == 2, "its status words");
  }
  std::printf("   %d records (%d real, from record %d of the file, with %ld exception entries): decode(encode) = the "
              "hi2-k1 record, %ld exception entries in all; a tile over its entries is counted\n", NREC, NREC - 6,
              g_hi2_first, entries_real, entries);
  CHECK(entries - entries_real >= 20, "the synthetic records hold exception entries (%ld)", entries - entries_real);
  // b. the scale words read in place (every weight-row pair of both linears) and through an unpacked copy
  long badw = 0;
  std::vector<uint8_t> un((size_t)(S13 + S2));
  for (int e = 0; e < NREC; ++e) {
    const uint8_t* a = k1.data() + (size_t)e * REC_BYTES;
    const uint8_t* b = k2.data() + (size_t)e * REC_BYTES_K2;
    k2_unpack_record(b, un.data());
    CHECK(std::memcmp(un.data(), a + C13 + C2, (size_t)(S13 + S2)) == 0, "record %d: unpacked scales", e);
    for (int which = 1; which <= 2; ++which) {
      const Lin L1 = which == 1 ? lin1(a) : lin2(a);
      const Lin L2 = which == 1 ? lin1_k2(b) : lin2_k2(b);
      const Lin L3 = which == 1 ? lin1_k2(b, un.data()) : lin2_k2(b, un.data());
      CHECK(L2.k2 != nullptr && L3.k2 == nullptr && L3.scales != nullptr, "Lin of a k2 record");
      alignas(64) float s1[KB1 * 4], s2[KB1 * 4], s3[KB1 * 4];
      for (int r0 = 0; r0 < L1.rows; r0 += 2) {
        pair_scales(L1, r0, s1);
        pair_scales(L2, r0, s2);
        pair_scales(L3, r0, s3);
        badw += !same_words(s1, s2, (size_t)L1.kb * 4) || !same_words(s1, s3, (size_t)L1.kb * 4);
      }
    }
  }
  CHECK(badw == 0, "%ld weight-row pairs with other scale words", badw);
  std::printf("   scale words of every weight-row pair, read in place and from the unpacked copy: %s\n",
              badw == 0 ? "equal to hi2-k1's" : "DIFFERENT");
  // c. whole jobs on the calling thread: hi2-k1, hi2-k2 in place, hi2-k2 unpacked
  std::vector<float> x((size_t)MAXT * H);
  make_x(x.data(), MAXT, 777);
  struct JS { int P, T; float w[PMAX][MAXT]; unsigned flags; int gate_keep; int mask; };
  const JS specs[] = {
      {1, 1, {{0.7f}}, CPUJOB_OUT_BF16, 0, 0},
      {2, 5, {{0.31f, 0, 0, 0.12f, 0}, {0, 0.22f, 0.05f, 0, 0.4f}}, CPUJOB_OUT_BF16, 0, 0},
      {3, 8, {{0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.05f, 0.25f, 0.35f}, {0}, {0, 0, 0.11f, 0, 0, 0, 0, 0.09f}},
       CPUJOB_OUT_BF16, 0, 0},
      {8, 5, {{0.30f, 0.21f}, {0.25f, 0, 0, 0.18f}, {0, 0.12f, 0.07f, 0, 0.33f}, {0.11f, 0.09f}, {0, 0, 0, 0, 0.05f},
              {0.02f, 0.03f, 0.04f, 0.05f, 0.06f}, {0, 0, 0.27f}, {0.08f, 0, 0, 0, 0.01f}}, CPUJOB_OUT_BF16, 0, 0},
      {2, 3, {{0.2f, 0.3f, 0.1f}, {0.1f, 0, 0.2f}}, 0u, 0, 0},
      {3, 5, {{0.31f, 0, 0, 0.12f, 0}, {0, 0.22f, 0.05f, 0, 0.4f}, {0.1f, 0.1f}}, CPUJOB_OUT_BF16, 4, 0},
      {3, 5, {{0.31f, 0, 0, 0.12f, 0}, {0, 0.22f, 0.05f, 0, 0.4f}, {0.1f, 0.1f}}, CPUJOB_OUT_BF16, 0, 1},
      {4, 6, {{0.3f, 0.2f}, {0, 0, 0.4f}, {0.1f, 0, 0, 0, 0.2f, 0.3f}, {0, 0.6f}}, CPUJOB_OUT_BF16, 6, 1},
  };
  int njobs = 0;
  long badj = 0;
  for (const JS& js : specs) {
    std::vector<float> o[3];
    std::vector<uint32_t> m((size_t)js.P * MASK_WORDS);
    for (int p = 0; p < js.P; ++p) mask_pairs(m.data() + (size_t)p * MASK_WORDS, 5, 900 + (uint64_t)p);
    float w[PMAX * MAXT] = {};
    for (int p = 0; p < js.P; ++p)
      for (int t = 0; t < js.T; ++t) w[p * MAXT + t] = js.w[p][t];
    for (int f = 0; f < 3; ++f) {
      const void* recs[PMAX] = {};
      for (int p = 0; p < js.P; ++p) {
        const int e = (p * 5 + njobs) % NREC;           // records with and without exception entries
        recs[p] = f == 0 ? k1.data() + (size_t)e * REC_BYTES : k2.data() + (size_t)e * REC_BYTES_K2;
      }
      CHECK(cpustage_set_format(f == 0 ? 0 : 1, f == 2 ? 1 : 0) == 0 && cpustage_format() == f, "set_format");
      o[f].assign((size_t)js.T * H, -1.0f);
      int rc;
      if (js.gate_keep > 0 || js.mask)
        rc = cpustage_run_single_sparse(recs, js.P, x.data(), w, js.T, 4.0f, 25.0f, js.flags, -100, o[f].data(),
                                        js.mask ? m.data() : nullptr, js.gate_keep, nullptr, nullptr);
      else
        rc = cpustage_run_single(recs, js.P, x.data(), w, js.T, 4.0f, 25.0f, js.flags, -100, o[f].data(), nullptr,
                                 nullptr);
      CHECK(rc == 0, "run_single (format %d) returned %d", f, rc);
    }
    double norm = 0.0;
    for (float v : o[0]) norm += (double)v * v;
    CHECK(norm > 0.0, "job %d: an all-zero result", njobs);
    const bool ok = same_words(o[0].data(), o[1].data(), o[0].size()) && same_words(o[0].data(), o[2].data(), o[0].size());
    badj += !ok;
    ++njobs;
  }
  CHECK(cpustage_set_format(0, 0) == 0, "set_format back");
  CHECK(badj == 0, "%ld of %d jobs differ between the formats", badj, njobs);
  std::printf("   %d jobs on one thread (full, masked, gate-first): hi2-k2 in place and unpacked %s hi2-k1\n", njobs,
              badj == 0 ? "bit-equal to" : "DIFFER from");
  // d. the pool, both readers, pools of several sizes: jobs against the hi2-k1 single-thread kernel
  std::vector<uint32_t> table((size_t)NREC * MASK_WORDS);
  for (int e = 0; e < NREC; ++e) mask_pairs(table.data() + (size_t)e * MASK_WORDS, 6, 1500 + (uint64_t)e);
  std::vector<PJob> jobs;
  const int shapes[][2] = {{1, 1}, {2, 5}, {5, 5}, {8, 5}, {3, 8}, {8, 8}, {7, 5}, {4, 2}};
  for (int i = 0; i < 8; ++i) {
    PJob j = make_pjob(NREC, shapes[i][0], shapes[i][1], 7000 + (uint64_t)i);
    if (i == 4) { j.layer = 8; j.flags |= CPUJOB_MASK_TABLE; }
    if (i == 5) { j.flags |= CPUJOB_GATE_KEEP; j.gate_keep = 5; }
    if (i == 6) { j.layer = 8; j.flags |= CPUJOB_MASK_TABLE | CPUJOB_GATE_KEEP; j.gate_keep = 3; }
    expect(j, k1.data(), x.data(), table.data());      // (the format is hi2-k1 here)
    jobs.push_back(j);
  }
  const int counts[] = {1, 3, 8, 24, 32, 48};
  for (int mode = 0; mode < 2; ++mode)
    for (int nt : counts) {
      const int core0 = first_core(nt);
      if (core0 < 0) continue;
      void* seg = seg_alloc();
      CHECK(seg != nullptr, "segment allocation");
      if (seg == nullptr) return;
      bool ok = cpustage_set_format(1, mode) == 0 && cpustage_init(seg, nt, core0, 0) == 0 &&
                cpustage_set_layer(7, k2.data(), NREC) == 0 && cpustage_set_layer(8, k2.data(), NREC) == 0 &&
                cpustage_set_masks(8, table.data(), NREC) == 0 && cpustage_start() == 0;
      CHECK(ok, "k2 pool of %d threads did not start", nt);
      long bad = 0, timeouts = 0;
      uint64_t seq = 0;
      if (ok) {
        for (int rep = 0; rep < 2; ++rep)
          for (size_t i = 0; i < jobs.size(); ++i) {
            unsigned long long st = 9;
            const unsigned long long tag = post(seg, ++seq, jobs[i], x.data());
            if (cpustage_test_wait(seg, tag, 120000000000ull, &st) != 0 || st != 0) { ++timeouts; continue; }
            bad += diff_rows(seg, seq, jobs[i]);
          }
        // the single-thread kernel in this format too
        for (size_t i = 0; i < 2; ++i) {
          const PJob& j = jobs[i];
          const void* recs[PMAX] = {};
          for (int p = 0; p < j.P; ++p) recs[p] = k2.data() + (size_t)j.slots[p] * (size_t)REC_BYTES_K2;
          std::vector<float> o((size_t)j.T * H);
          cpustage_run_single(recs, j.P, x.data(), j.w, j.T, j.alpha, 25.0f, j.flags, -100, o.data(), nullptr, nullptr);
          bad += !same_words(o.data(), j.want.data(), o.size());
        }
        unsigned long long s[S_WORDS];
        stats(s);
        CHECK(s[S_DONE] == 2 * jobs.size() && s[S_REFUSED] == 0, "k2 pool counters: done %llu refused %llu", s[S_DONE],
              s[S_REFUSED]);
        cpustage_stop();
      }
      CHECK(bad == 0 && timeouts == 0, "k2 pool (%s, %d threads): %ld differing elements, %ld jobs not served",
            mode ? "unpack" : "in place", nt, bad, timeouts);
      std::printf("   pool of %2d threads, hi2-k2 %s: %zu jobs x 2 (full, table masks, gate-first) %s\n", nt,
                  mode ? "unpacked first" : "read in place", jobs.size(),
                  bad == 0 && timeouts == 0 ? "bit-equal to the hi2-k1 kernel" : "DIFFER");
      std::free(seg);
    }
  CHECK(cpustage_set_format(0, 0) == 0, "set_format back");
}

// ------------------------------------------------------------------------------------------------- anytime jobs
// 15: jobs with CPUJOB3_ANYTIME (cpustage_seg2.h). The order against a reference written from the contract's words;
// each published prefix k against bf16 of the single-thread kernel's job of the first k records in that order (no
// mean table), or bf16(S_k - M_k) with M_k a scalar sum (one product, one sum, record order); the taken word before a
// record and inside one; the refusals; classic jobs between anytime ones; the door's rules; hi2-k2 records.
struct ACand {
  int row, expert;
  float w;
};
struct AnyCase {
  const char* name = "";
  int T = 1, cap = 4, layer = 7;                // layer 10 (and 11): the same bank with a mean table
  std::vector<ACand> c;
  float roww[MAXT] = {1, 1, 1, 1, 1, 1, 1, 1};
  std::vector<int> order, slots;                // expected: the records' experts and bank slots
  std::vector<std::vector<uint16_t>> prefix;    // expected prefix k, bf16 bits [T * H]
};
static const int ANY_NE = 64;                   // the mean tables' experts
static int any_slot(int expert, int nrec) { return (expert * 7 + 3) % nrec; }   // one expert, one bank record
static void make_mean(std::vector<uint16_t>& m, uint64_t seed) {
  g_rng = seed * 0x9E3779B97F4A7C15ull + 5ull;
  m.resize((size_t)ANY_NE * H);
  for (size_t i = 0; i < m.size(); ++i) m[i] = (uint16_t)(bits_from_f32(ref_bf16(rndn() * 0.02f)) >> 16);
}

// The expectation of a case: its order and its prefixes (records from `bank` in `fmt` k1 layout: REC_BYTES each).
static void any_expect(AnyCase& A, const uint8_t* bank, int nrec, const float* x, const uint16_t* mean) {
  std::vector<int> ex;
  std::vector<std::vector<float>> wv;
  for (const ACand& c : A.c) {
    size_t d = 0;
    while (d < ex.size() && ex[d] != c.expert) ++d;
    if (d == ex.size()) {
      ex.push_back(c.expert);
      wv.push_back(std::vector<float>(MAXT, 0.0f));
    }
    wv[d][(size_t)c.row] = c.w;
  }
  std::vector<float> v(ex.size());
  for (size_t d = 0; d < ex.size(); ++d) {         // in ascending t, each product and sum rounded on its own
    float a = 0.0f;
    for (int t = 0; t < A.T; ++t) {
      const float sq = wv[d][(size_t)t] * wv[d][(size_t)t];
      const float term = A.roww[t] * sq;
      a = a + term;
    }
    v[d] = a;
  }
  std::vector<int> idx(ex.size());
  for (size_t d = 0; d < idx.size(); ++d) idx[d] = (int)d;
  std::sort(idx.begin(), idx.end(), [&](int i, int j) { return v[(size_t)i] > v[(size_t)j] ||
                                                                (v[(size_t)i] == v[(size_t)j] && ex[(size_t)i] < ex[(size_t)j]); });
  const int K = std::min(A.cap, (int)ex.size());
  A.order.clear();
  A.slots.clear();
  A.prefix.assign((size_t)K, std::vector<uint16_t>((size_t)A.T * H));
  std::vector<float> S((size_t)A.T * H), M((size_t)A.T * H, 0.0f);
  const void* recs[PMAX] = {};
  float w[PMAX * MAXT] = {};
  for (int k = 1; k <= K; ++k) {
    const size_t d = (size_t)idx[(size_t)k - 1];
    A.order.push_back(ex[d]);
    A.slots.push_back(any_slot(ex[d], nrec));
    recs[k - 1] = bank + (size_t)A.slots.back() * (size_t)REC_BYTES;
    for (int t = 0; t < MAXT; ++t) w[(k - 1) * MAXT + t] = t < A.T ? wv[d][(size_t)t] : 0.0f;
    const int rc = cpustage_run_single(recs, k, x, w, A.T, 4.0f, 25.0f, CPUJOB_OUT_BF16, -100, S.data(), nullptr,
                                       nullptr);
    CHECK(rc == 0, "%s: run_single %d", A.name, rc);
    for (int t = 0; t < A.T; ++t) {
      const float wt = wv[d][(size_t)t];
      for (int c = 0; c < H; ++c) {
        float& m = M[(size_t)t * H + (size_t)c];
        if (mean != nullptr && wt != 0.0f) {
          const float p = wt * f32_from_bits((uint32_t)mean[(size_t)ex[d] * H + (size_t)c] << 16);
          m = m + p;
        }
        A.prefix[(size_t)k - 1][(size_t)t * H + (size_t)c] =
            (uint16_t)(bits_from_f32(ref_bf16(S[(size_t)t * H + (size_t)c] - m)) >> 16);
      }
    }
  }
}

static unsigned long long any_post(void* seg, uint64_t seq, const AnyCase& A, const float* x, int nrec,
                                   unsigned flags = CPUJOB_OUT_BF16 | CPUJOB3_ANYTIME, int n_pick = 0) {
  std::vector<int> rows, experts, slots;
  std::vector<float> w;
  for (const ACand& c : A.c) {
    rows.push_back(c.row);
    experts.push_back(c.expert);
    slots.push_back(any_slot(c.expert, nrec));
    w.push_back(c.w);
  }
  return cpustage_test_post_any(seg, seq, A.layer, A.T, x, (int)A.c.size(), A.cap, A.roww, rows.data(),
                                experts.data(), slots.data(), w.data(), 4.0f, 25.0f, flags, -100, n_pick);
}
static uint64_t ld_word(void* seg, size_t off) {
  return __atomic_load_n(reinterpret_cast<const uint64_t*>(static_cast<uint8_t*>(seg) + off), __ATOMIC_ACQUIRE);
}
static uint64_t prog_word(void* seg, uint64_t seq) {
  return ld_word(seg, (size_t)(seg_prog(static_cast<uint8_t*>(seg), (int)(seq % NSLOT)) - static_cast<uint8_t*>(seg)));
}
// Elements of prefixes 1..kmax of the job in seq's slot that differ from the case's; and the order the pool used.
static long any_diff(void* seg, uint64_t seq, const AnyCase& A, int kmax, bool* order_ok) {
  const int s = (int)(seq % NSLOT);
  int ex[CAPMAX] = {};
  unsigned long long sq = 0;
  const int n = cpustage_test_any_order(s, ex, &sq);
  bool ok = n == (int)A.order.size() && sq == seq;
  for (int p = 0; ok && p < n; ++p) ok = ex[p] == A.order[(size_t)p];
  if (order_ok != nullptr) *order_ok = ok;
  long bad = 0;
  for (int k = 1; k <= kmax && k <= (int)A.prefix.size(); ++k) {
    const uint16_t* got = seg_prefix(static_cast<uint8_t*>(seg), s, k);
    for (size_t i = 0; i < (size_t)A.T * H; ++i) bad += got[i] != A.prefix[(size_t)k - 1][i];
  }
  return bad;
}
static bool wait_paused(int want, double seconds = 60.0) {
  struct timespec a, b;
  clock_gettime(CLOCK_MONOTONIC, &a);
  for (;;) {
    if (cpustage_test_any_paused() == want) return true;
    clock_gettime(CLOCK_MONOTONIC, &b);
    if ((double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec) > seconds) return false;
    sched_yield();
  }
}

// The cases of the order and prefix checks (their expectations from the hi2-k1 bank).
static std::vector<AnyCase> any_cases(const uint8_t* bank, int nrec, const float* x, const uint16_t* mean) {
  std::vector<AnyCase> v;
  auto add = [&](AnyCase A) { any_expect(A, bank, nrec, x, A.layer == 7 ? nullptr : mean); v.push_back(A); };
  {  // values: experts in several rows, four records
    AnyCase A; A.name = "values, experts in several rows"; A.T = 5;
    A.c = {{0, 12, 0.30f}, {0, 3, 0.11f}, {1, 3, 0.25f}, {1, 40, 0.07f}, {2, 12, 0.05f}, {3, 3, 0.21f},
           {3, 27, 0.33f}, {4, 40, 0.02f}, {4, 27, 0.08f}};
    add(A);
  }
  {  // ties: equal values go to the lower expert id; the cap falls inside a tie
    AnyCase A; A.name = "ties to the lower id, cap inside a tie"; A.T = 4; A.cap = 2;
    A.c = {{0, 21, 0.25f}, {1, 9, 0.25f}, {2, 33, 0.25f}, {3, 5, 0.1f}};
    add(A);
    A.name = "ties, cap 4"; A.cap = 4;
    add(A);
  }
  {  // the cap: eight experts, three records
    AnyCase A; A.name = "cap 3 of 8 experts"; A.T = 8; A.cap = 3;
    for (int i = 0; i < 8; ++i) A.c.push_back({i, 50 - 5 * i, 0.04f + 0.03f * (float)((i * 5) % 8)});
    add(A);
  }
  {  // one expert in three rows (small weights) against one in one row (a larger weight)
    AnyCase A; A.name = "several rows add up"; A.T = 5;
    A.c = {{0, 5, 0.2f}, {0, 6, 0.3f}, {2, 5, 0.2f}, {4, 5, 0.2f}};
    add(A);
  }
  {  // roww changes the order (row 1 hardly kept)
    AnyCase A; A.name = "roww reorders"; A.T = 3;
    A.c = {{0, 30, 0.3f}, {1, 31, 0.5f}, {2, 32, 0.2f}};
    add(A);
    A.name = "roww reorders (weighted)";
    A.roww[1] = 0.1f; A.roww[2] = 0.7f;
    add(A);
  }
  {  // one row, one candidate
    AnyCase A; A.name = "one row, one candidate"; A.T = 1; A.cap = 1;
    A.c = {{0, 17, 0.4f}};
    add(A);
  }
  {  // eight rows, sixteen candidates (two a row), a zero-weight pick (its record adds nothing)
    AnyCase A; A.name = "eight rows, 16 candidates"; A.T = 8;
    for (int t = 0; t < 8; ++t) {
      A.c.push_back({t, (t * 3) % 11, 0.05f + 0.04f * (float)t});
      A.c.push_back({t, 20 + (t % 4), 0.3f - 0.03f * (float)t});
    }
    add(A);
    AnyCase B; B.name = "a zero-weight candidate"; B.T = 2;
    B.c = {{0, 44, 0.3f}, {1, 45, 0.0f}};
    add(B);
  }
  // the same calls with the layer's mean table
  const size_t n0 = v.size();
  for (size_t i = 0; i < n0; ++i) {
    if (i == 1 || i == 5 || i == 7) continue;
    AnyCase A = v[i];
    A.layer = 10;
    add(A);
  }
  return v;
}

static void test_any(const uint8_t* bank, int nrec) {
  std::printf("15 anytime jobs: order, prefixes bit-equal to the single-thread kernel, the taken word, refusals, the ring\n");
  std::vector<float> x((size_t)MAXT * H);
  make_x(x.data(), MAXT, 4242);
  std::vector<uint16_t> mean;
  make_mean(mean, 77);
  const std::vector<AnyCase> cases = any_cases(bank, nrec, x.data(), mean.data());
  {  // the order reference itself: ties, cap and roww cases came out as the contract says
    bool ok = cases[1].order == std::vector<int>{9, 21} && cases[2].order == std::vector<int>{9, 21, 33, 5} &&
              cases[5].order == std::vector<int>{31, 30, 32} && cases[6].order == std::vector<int>{30, 32, 31} &&
              cases[3].order.size() == 3 && cases[4].order == std::vector<int>{5, 6};
    CHECK(ok, "the order reference: ties %d %d, roww %d %d", cases[1].order[0], cases[1].order[1],
          cases[5].order[0], cases[6].order[0]);
  }
  const int counts[] = {1, 3, 8, 24, 32};
  const unsigned long long LONG_NS = 60000000000ull;
  const unsigned ANYF = CPUJOB_OUT_BF16 | CPUJOB3_ANYTIME;
  int ran = 0;
  for (int nt : counts) {
    const int core0 = first_core(nt);
    if (core0 < 0) { std::printf("   %d threads: not enough cores in this process's set, skipped\n", nt); continue; }
    ++ran;
    void* seg = seg_alloc();
    CHECK(seg != nullptr, "segment allocation");
    if (seg == nullptr) return;
    uint8_t* sg = static_cast<uint8_t*>(seg);
    CHECK(cpustage_init(seg, nt, core0, 0) == 0, "init");
    CHECK(cpustage_set_mean(10, mean.data(), ANY_NE) == 0, "set_mean before the bank");   // (a table needs no bank)
    CHECK(cpustage_set_layer(7, bank, nrec) == 0 && cpustage_set_layer(10, bank, nrec) == 0 &&
              cpustage_set_layer(11, bank, nrec) == 0, "set_layer");
    CHECK(cpustage_set_mean(10, mean.data(), 0) == -2 && cpustage_set_mean(300, mean.data(), ANY_NE) == -1,
          "set_mean accepted a bad table size or layer");
    CHECK(cpustage_start() == 0, "start");
    {  // a fresh segment: every progress and taken word 0 (the pool writes neither before a job; the taker owns TAKEN)
      bool zero = true;
      for (int s = 0; s < NSLOT; ++s)
        zero = zero && ld_word(seg, (size_t)(seg_prog(sg, s) - sg)) == 0 && ld_word(seg, (size_t)(seg_taken(sg, s) - sg)) == 0;
      CHECK(zero, "%d threads: a progress or taken word is not 0 on a fresh segment", nt);
    }
    unsigned long long s0[S_WORDS], s1[S_WORDS], st = 0;
    stats(s0);
    uint64_t seq = 0;
    long bad = 0;
    int bad_order = 0, bad_prog = 0;
    // h. the prefixes as a taker sees them: each copied the moment its progress word appears (the rows are written
    //    before the word's release) equals the expectation, and still equals the buffer after the job ends (a published
    //    prefix is never rewritten while its job is in its slot); the last word carries final
    {
      long early = 0, later = 0;
      int seen_bad = 0;
      for (int rep = 0; rep < 4; ++rep) {
        const AnyCase& A = cases[rep % 2 ? 10 : 0];            // four records, without and with the mean table
        const uint64_t sq = ++seq;
        const int K = (int)A.order.size();
        std::vector<std::vector<uint16_t>> copy((size_t)K, std::vector<uint16_t>((size_t)A.T * H));
        const unsigned long long tag = any_post(seg, sq, A, x.data(), nrec);
        int seen = 0;
        bool fin = false;
        struct timespec a0, b0;
        clock_gettime(CLOCK_MONOTONIC, &a0);
        while (!fin) {
          const uint64_t v = prog_word(seg, sq);
          if ((v >> 8) == sq && (int)(v & 0x7F) > seen) {
            const int k = (int)(v & 0x7F);
            std::memcpy(copy[(size_t)k - 1].data(), seg_prefix(sg, (int)(sq % NSLOT), k), sizeof(uint16_t) * (size_t)A.T * H);
            seen_bad += k != seen + 1;                         // (a skipped word: the copy of the one between is late)
            for (int j = seen + 1; j < k; ++j)
              std::memcpy(copy[(size_t)j - 1].data(), seg_prefix(sg, (int)(sq % NSLOT), j), sizeof(uint16_t) * (size_t)A.T * H);
            seen = k;
            fin = (v & 0x80) != 0;
            CHECK(!fin || k == K, "%d threads: final at k %d of %d", nt, k, K);
          }
          clock_gettime(CLOCK_MONOTONIC, &b0);
          if ((double)(b0.tv_sec - a0.tv_sec) > 60.0) break;
        }
        CHECK(fin && seen == K && cpustage_test_wait(seg, tag, LONG_NS, &st) == 0 && st == 0,
              "%d threads: the progress words of a free-running job: seen %d of %d, final %d", nt, seen, K, fin);
        for (int k = 1; k <= seen; ++k) {
          const uint16_t* now = seg_prefix(sg, (int)(sq % NSLOT), k);
          for (size_t i = 0; i < (size_t)A.T * H; ++i) {
            early += copy[(size_t)k - 1][i] != A.prefix[(size_t)k - 1][i];
            later += copy[(size_t)k - 1][i] != now[i];
          }
        }
      }
      CHECK(early == 0 && later == 0, "%d threads: prefixes read as their progress word appeared: %ld elements differ "
            "from the expectation, %ld were rewritten afterwards", nt, early, later);
      if (seen_bad) std::printf("   (%d threads: %d progress words skipped one while the poster copied)\n", nt, seen_bad);
    }
    stats(s0);
    // a. every case, then again with a mean table set on layer 11 while the pool runs
    CHECK(cpustage_set_mean(11, mean.data(), ANY_NE) == 0, "set_mean while running");
    for (int rep = 0; rep < 2; ++rep)
      for (const AnyCase& A0 : cases) {
        AnyCase A = A0;
        if (rep == 1 && A.layer == 10) A.layer = 11;
        const unsigned long long tag = any_post(seg, ++seq, A, x.data(), nrec);
        const int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
        CHECK(rc == 0 && st == 0, "%d threads: %s: wait %d status %llu", nt, A.name, rc, st);
        bool ook = false;
        const long d = any_diff(seg, seq, A, (int)A.order.size(), &ook);
        bad += d;
        bad_order += !ook;
        const uint64_t want = cpuseg_prog(seq, (uint32_t)A.order.size(), 1u);
        if (prog_word(seg, seq) != want) {
          ++bad_prog;
          CHECK(false, "%d threads: %s: progress word %llx, want %llx", nt, A.name,
                (unsigned long long)prog_word(seg, seq), (unsigned long long)want);
        }
        if (d != 0) CHECK(false, "%d threads: %s (layer %d): %ld prefix elements differ", nt, A.name, A.layer, d);
      }
    stats(s1);
    unsigned long long recs = 0;
    for (const AnyCase& A : cases) recs += 2 * A.order.size();
    CHECK(bad == 0 && bad_order == 0 && bad_prog == 0, "%d threads: %ld prefix elements, %d orders, %d progress words wrong",
          nt, bad, bad_order, bad_prog);
    CHECK(s1[S_ANY_JOBS] - s0[S_ANY_JOBS] == 2 * cases.size() && s1[S_ANY_RECORDS] - s0[S_ANY_RECORDS] == recs &&
              s1[S_ANY_FINAL] - s0[S_ANY_FINAL] == 2 * cases.size() && s1[S_ANY_CUT] == s0[S_ANY_CUT] &&
              s1[S_DONE] == s0[S_DONE],
          "%d threads: counters: jobs %llu final %llu records %llu (want %llu) cut %llu classic done %llu", nt,
          s1[S_ANY_JOBS] - s0[S_ANY_JOBS], s1[S_ANY_FINAL] - s0[S_ANY_FINAL], s1[S_ANY_RECORDS] - s0[S_ANY_RECORDS],
          recs, s1[S_ANY_CUT] - s0[S_ANY_CUT], s1[S_DONE] - s0[S_DONE]);
    // b. the taken word after record 1 (the pool held there): exactly prefix 1, the job ends, the next one runs
    const AnyCase& C3 = cases[0];                   // four records
    {
      stats(s0);
      cpustage_test_any_pause(1, 1);
      const uint64_t sq = ++seq;
      const unsigned long long tag = any_post(seg, sq, C3, x.data(), nrec);
      const bool paused = wait_paused(16 + 1);
      uint16_t* p2 = seg_prefix(sg, (int)(sq % NSLOT), 2);
      for (size_t i = 0; i < (size_t)C3.T * H; ++i) p2[i] = 0x5A5A;          // record 2 never starts
      const uint64_t pw = prog_word(seg, sq);
      cpustage_test_take(seg, sq, 1);
      cpustage_test_any_pause(0, 0);
      const int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      stats(s1);
      long sentinel = 0;
      for (size_t i = 0; i < (size_t)C3.T * H; ++i) sentinel += p2[i] != 0x5A5A;
      CHECK(paused && pw == cpuseg_prog(sq, 1, 0) && rc == 0 && st == 0 && prog_word(seg, sq) == pw && sentinel == 0 &&
                any_diff(seg, sq, C3, 1, nullptr) == 0,
            "%d threads: taken after record 1: paused %d, progress %llx, wait %d status %llu, prefix 2 touched %ld", nt,
            paused, (unsigned long long)prog_word(seg, sq), rc, st, sentinel);
      CHECK(s1[S_ANY_TAKEN] - s0[S_ANY_TAKEN] == 1 && s1[S_ANY_RECORDS] - s0[S_ANY_RECORDS] == 1 &&
                s1[S_ANY_CUT] == s0[S_ANY_CUT] && s1[S_ANY_K0 + 1] - s0[S_ANY_K0 + 1] == 1,
            "%d threads: taken after record 1: counters taken %llu records %llu cut %llu", nt,
            s1[S_ANY_TAKEN] - s0[S_ANY_TAKEN], s1[S_ANY_RECORDS] - s0[S_ANY_RECORDS], s1[S_ANY_CUT] - s0[S_ANY_CUT]);
      const unsigned long long t2 = any_post(seg, ++seq, cases[4], x.data(), nrec);      // the next job runs
      CHECK(cpustage_test_wait(seg, t2, LONG_NS, &st) == 0 && st == 0 && any_diff(seg, seq, cases[4], 4, nullptr) == 0,
            "%d threads: the job after a taken one", nt);
    }
    // c. the taken word inside record 2 (the pool held between its linears): record 2 is not published
    {
      stats(s0);
      cpustage_test_any_pause(2, 2);
      const uint64_t sq = ++seq;
      const unsigned long long tag = any_post(seg, sq, C3, x.data(), nrec);
      const bool paused = wait_paused(32 + 2);
      cpustage_test_take(seg, sq, 1);
      cpustage_test_any_pause(0, 0);
      const int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      stats(s1);
      CHECK(paused && rc == 0 && st == 0 && prog_word(seg, sq) == cpuseg_prog(sq, 1, 0) &&
                any_diff(seg, sq, C3, 1, nullptr) == 0,
            "%d threads: taken inside record 2: paused %d, progress %llx, wait %d status %llu", nt, paused,
            (unsigned long long)prog_word(seg, sq), rc, st);
      CHECK(s1[S_ANY_CUT] - s0[S_ANY_CUT] == 1 && s1[S_ANY_TAKEN] - s0[S_ANY_TAKEN] == 1 &&
                s1[S_ANY_RECORDS] - s0[S_ANY_RECORDS] == 1,
            "%d threads: taken inside record 2: cut %llu taken %llu records %llu", nt, s1[S_ANY_CUT] - s0[S_ANY_CUT],
            s1[S_ANY_TAKEN] - s0[S_ANY_TAKEN], s1[S_ANY_RECORDS] - s0[S_ANY_RECORDS]);
    }
    // d. taken before its first record (posted while the pool is held): no prefix, the done tag
    {
      stats(s0);
      cpustage_test_hold(1);
      sleep_us(2000);
      const uint64_t sq = ++seq;
      const uint64_t before = prog_word(seg, sq);
      const unsigned long long tag = any_post(seg, sq, C3, x.data(), nrec);
      cpustage_test_take(seg, sq, 0);
      cpustage_test_hold(0);
      const int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
      stats(s1);
      CHECK(rc == 0 && st == 0 && prog_word(seg, sq) == before && s1[S_ANY_TAKEN] - s0[S_ANY_TAKEN] == 1 &&
                s1[S_ANY_K0] - s0[S_ANY_K0] == 1 && s1[S_ANY_RECORDS] == s0[S_ANY_RECORDS],
            "%d threads: taken before record 1: wait %d status %llu, progress moved %d, taken %llu", nt, rc, st,
            prog_word(seg, sq) != before, s1[S_ANY_TAKEN] - s0[S_ANY_TAKEN]);
      // a taken word of the slot's previous job (another sequence number) does not stop the next one
      const uint64_t sq2 = seq + NSLOT;
      for (uint64_t q = seq + 1; q < sq2; ++q) {      // three classic jobs keep the ring going
        PJob j = make_pjob(nrec, 1, 2, 900 + q);
        expect(j, bank, x.data());
        const unsigned long long tg = post(seg, q, j, x.data());
        CHECK(cpustage_test_wait(seg, tg, LONG_NS, &st) == 0 && st == 0 && diff_rows(seg, q, j) == 0,
              "%d threads: a classic job between anytime ones", nt);
      }
      seq = sq2;
      const unsigned long long t3 = any_post(seg, seq, cases[4], x.data(), nrec);
      CHECK(cpustage_test_wait(seg, t3, LONG_NS, &st) == 0 && st == 0 && any_diff(seg, seq, cases[4], 4, nullptr) == 0 &&
                prog_word(seg, seq) == cpuseg_prog(seq, (uint32_t)cases[4].order.size(), 1),
            "%d threads: a stale taken word stopped a job", nt);
    }
    // e. refusals: each publishes an error under its own tag and no prefix
    {
      stats(s0);
      int nref = 0;
      const auto refuse = [&](const char* what, AnyCase A, unsigned flags, int n_pick, int n_override,
                              std::vector<int> slots_override, float alpha) {
        std::vector<int> rows, experts, slots;
        std::vector<float> w;
        for (const ACand& c : A.c) {
          rows.push_back(c.row);
          experts.push_back(c.expert);
          slots.push_back(any_slot(c.expert, nrec));
          w.push_back(c.w);
        }
        if (!slots_override.empty()) slots = slots_override;
        rows.resize(CMAX + 1, 0); experts.resize(CMAX + 1, 1); slots.resize(CMAX + 1, 0); w.resize(CMAX + 1, 0.1f);
        const int n = n_override >= 0 ? n_override : (int)A.c.size();
        const uint64_t sq = ++seq;
        const uint64_t before = prog_word(seg, sq);
        const unsigned long long tag =
            cpustage_test_post_any(seg, sq, A.layer, A.T, x.data(), n, A.cap, A.roww, rows.data(), experts.data(),
                                   slots.data(), w.data(), alpha, 25.0f, flags, -100, n_pick);
        const int rc = cpustage_test_wait(seg, tag, LONG_NS, &st);
        CHECK(rc == 0 && (st & CPUSEG_ST_ERROR) && prog_word(seg, sq) == before,
              "%d threads: %s was not refused (wait %d status %llu)", nt, what, rc, st);
        ++nref;
      };
      AnyCase B = cases[0];
      refuse("n = 0", B, ANYF, 0, 0, {}, 4.0f);
      refuse("n = 129", B, ANYF, 0, CMAX + 1, {}, 4.0f);
      AnyCase Bc = B; Bc.cap = 0; refuse("cap 0", Bc, ANYF, 0, -1, {}, 4.0f);
      Bc.cap = 5; refuse("cap 5", Bc, ANYF, 0, -1, {}, 4.0f);
      AnyCase Br = B; Br.c[2].row = B.T; refuse("a row >= T", Br, ANYF, 0, -1, {}, 4.0f);
      std::vector<int> sl;
      for (const ACand& c : B.c) sl.push_back(any_slot(c.expert, nrec));
      std::vector<int> s1v = sl; s1v[0] = -1; refuse("slot -1", B, ANYF, 0, -1, s1v, 4.0f);
      s1v = sl; s1v[0] = nrec; refuse("slot past the bank", B, ANYF, 0, -1, s1v, 4.0f);
      s1v = sl; s1v[2] = (s1v[2] + 1) % nrec; refuse("one expert with two bank records", B, ANYF, 0, -1, s1v, 4.0f);
      AnyCase Bm = B; Bm.layer = 10; Bm.c[1].expert = ANY_NE;
      refuse("an expert past the mean table", Bm, ANYF, 0, -1, {}, 4.0f);
      refuse("a sparse bit", B, ANYF | CPUJOB_MASK_TABLE, 0, -1, {}, 4.0f);
      refuse("n_pick 1", B, ANYF, 1, -1, {}, 4.0f);
      AnyCase Bn = B; Bn.c[3].w = std::nanf(""); refuse("a NaN weight", Bn, ANYF, 0, -1, {}, 4.0f);
      AnyCase Bw = B; Bw.roww[1] = INFINITY; refuse("an infinite row weight", Bw, ANYF, 0, -1, {}, 4.0f);
      AnyCase Bd = B; Bd.c.push_back({0, 12, 0.1f}); refuse("an expert twice in a row", Bd, ANYF, 0, -1, {}, 4.0f);
      AnyCase Bl = B; Bl.layer = 9; refuse("an unknown layer", Bl, ANYF, 0, -1, {}, 4.0f);
      refuse("alpha 0", B, ANYF, 0, -1, {}, 0.0f);
      stats(s1);
      CHECK(s1[S_REFUSED] - s0[S_REFUSED] == (unsigned long long)nref && s1[S_ANY_JOBS] == s0[S_ANY_JOBS],
            "%d threads: %llu refused (want %d), anytime jobs run %llu", nt, s1[S_REFUSED] - s0[S_REFUSED], nref,
            s1[S_ANY_JOBS] - s0[S_ANY_JOBS]);
      // (a pick of row T but n smaller: only the n picks count)
      AnyCase Bs = B; Bs.c.push_back({B.T, 13, 0.3f});
      const unsigned long long tg =
          [&] {
            std::vector<int> rows, experts, slots;
            std::vector<float> w;
            for (const ACand& c : Bs.c) { rows.push_back(c.row); experts.push_back(c.expert);
                                          slots.push_back(any_slot(c.expert, nrec)); w.push_back(c.w); }
            return cpustage_test_post_any(seg, ++seq, B.layer, B.T, x.data(), (int)B.c.size(), B.cap, B.roww,
                                          rows.data(), experts.data(), slots.data(), w.data(), 4.0f, 25.0f, ANYF, -100, 0);
          }();
      CHECK(cpustage_test_wait(seg, tg, LONG_NS, &st) == 0 && st == 0 && any_diff(seg, seq, B, 4, nullptr) == 0,
            "%d threads: a pick past n was read", nt);
    }
    // f. classic and anytime jobs back to back, free-running (three at a time: a fourth would put the first NSLOT - 1
    //    behind the door)
    {
      PJob j[2] = {make_pjob(nrec, 3, 5, 950), make_pjob(nrec, 8, 8, 951)};
      for (int k = 0; k < 2; ++k) expect(j[k], bank, x.data());
      long b = 0;
      for (int round = 0; round < 2; ++round) {
        unsigned long long tags[3];
        const uint64_t first = seq + 1;
        if (round == 0) {
          tags[0] = post(seg, ++seq, j[0], x.data());
          tags[1] = any_post(seg, ++seq, cases[0], x.data(), nrec);
          tags[2] = post(seg, ++seq, j[1], x.data());
        } else {
          tags[0] = any_post(seg, ++seq, cases[3], x.data(), nrec);
          tags[1] = post(seg, ++seq, j[1], x.data());
          tags[2] = any_post(seg, ++seq, cases[8], x.data(), nrec);
        }
        for (int k = 0; k < 3; ++k) {
          const int rc = cpustage_test_wait(seg, tags[k], LONG_NS, &st);
          CHECK(rc == 0 && st == 0, "%d threads: mixed job %d.%d (wait %d status %llu)", nt, round, k, rc, st);
        }
        if (round == 0)
          b += diff_rows(seg, first, j[0]) + any_diff(seg, first + 1, cases[0], 4, nullptr) + diff_rows(seg, first + 2, j[1]);
        else
          b += any_diff(seg, first, cases[3], 4, nullptr) + diff_rows(seg, first + 1, j[1]) +
               any_diff(seg, first + 2, cases[8], 4, nullptr);
      }
      CHECK(b == 0, "%d threads: classic and anytime jobs back to back: %ld wrong elements", nt, b);
    }
    // g. the door: NSLOT + 2 anytime jobs while held (the oldest three stale, nothing published); a job abandoned
    //    inside a record by NSLOT - 1 newer ones (nothing published, no done tag); a door reset
    {
      stats(s0);
      cpustage_test_hold(1);
      sleep_us(2000);
      const uint64_t first = seq + 1;
      const uint64_t before = done_word(seg, (int)((first + 2) % NSLOT));
      unsigned long long tags[NSLOT + 2];
      for (int k = 0; k < NSLOT + 2; ++k) tags[k] = any_post(seg, ++seq, cases[(size_t)(3 + k % 3)], x.data(), nrec);
      cpustage_test_hold(0);
      long b = 0;
      for (int k = 3; k < NSLOT + 2; ++k) {
        const int rc = cpustage_test_wait(seg, tags[k], LONG_NS, &st);
        CHECK(rc == 0 && st == 0, "%d threads: the newest anytime jobs: %d (wait %d status %llu)", nt, k, rc, st);
        b += any_diff(seg, first + (uint64_t)k, cases[(size_t)(3 + k % 3)], 4, nullptr);
      }
      sleep_us(1000);
      stats(s1);
      CHECK(b == 0 && s1[S_STALE] - s0[S_STALE] == 3 && s1[S_ANY_JOBS] - s0[S_ANY_JOBS] == 3 &&
                done_word(seg, (int)((first + 2) % NSLOT)) == before,
            "%d threads: anytime jobs behind the door: %ld wrong, stale %llu, run %llu", nt, b, s1[S_STALE] - s0[S_STALE],
            s1[S_ANY_JOBS] - s0[S_ANY_JOBS]);
      // abandoned inside record 1
      stats(s0);
      cpustage_test_any_pause(2, 1);
      const uint64_t sa = ++seq;
      const uint64_t done_before = done_word(seg, (int)(sa % NSLOT));
      const uint64_t prog_before = prog_word(seg, sa);
      any_post(seg, sa, cases[0], x.data(), nrec);
      const bool paused = wait_paused(32 + 1);
      unsigned long long nt3[NSLOT - 1];
      for (int k = 0; k < NSLOT - 1; ++k) nt3[k] = any_post(seg, ++seq, cases[(size_t)(4 + k % 2)], x.data(), nrec);
      cpustage_test_any_pause(0, 0);
      b = 0;
      for (int k = 0; k < NSLOT - 1; ++k) {
        const int rc = cpustage_test_wait(seg, nt3[k], LONG_NS, &st);
        CHECK(rc == 0 && st == 0, "%d threads: after the abandoned job: %d (wait %d status %llu)", nt, k, rc, st);
        b += any_diff(seg, sa + 1 + (uint64_t)k, cases[(size_t)(4 + k % 2)], 4, nullptr);
      }
      stats(s1);
      // (the slot of the abandoned job was taken over by none of the three: its done word and progress word stay)
      CHECK(paused && b == 0 && s1[S_ABANDONED] - s0[S_ABANDONED] == 1 && s1[S_ANY_CUT] - s0[S_ANY_CUT] == 1 &&
                done_word(seg, (int)(sa % NSLOT)) == done_before && prog_word(seg, sa) == prog_before,
            "%d threads: an anytime job overtaken inside a record: paused %d, wrong %ld, abandoned %llu, cut %llu", nt,
            paused, b, s1[S_ABANDONED] - s0[S_ABANDONED], s1[S_ANY_CUT] - s0[S_ANY_CUT]);
      // the door reset (the engine restarted with the pool kept; its taken and progress words cleared as reset_ring)
      stats(s0);
      for (int s = 0; s < NSLOT; ++s) {
        __atomic_store_n(reinterpret_cast<uint64_t*>(seg_taken(sg, s)), 0ull, __ATOMIC_RELEASE);
        __atomic_store_n(reinterpret_cast<uint64_t*>(seg_prog(sg, s)), 0ull, __ATOMIC_RELEASE);
        __atomic_store_n(reinterpret_cast<uint64_t*>(seg_done(sg, s) + 8), 0ull, __ATOMIC_RELEASE);
        __atomic_store_n(reinterpret_cast<uint64_t*>(seg_done(sg, s)), 0ull, __ATOMIC_RELEASE);
      }
      seq = 1;
      const unsigned long long tr = any_post(seg, seq, cases[3], x.data(), nrec);
      const int rc = cpustage_test_wait(seg, tr, LONG_NS, &st);
      stats(s1);
      CHECK(rc == 0 && st == 0 && any_diff(seg, seq, cases[3], 4, nullptr) == 0 && s1[S_RESETS] - s0[S_RESETS] == 1,
            "%d threads: an anytime job after a door reset (wait %d status %llu, resets %llu)", nt, rc, st,
            s1[S_RESETS] - s0[S_RESETS]);
    }
    cpustage_stop();
    stats(s1);
    std::printf("   %2d threads on cores %d..%d: %s; anytime jobs %llu (final %llu, taken %llu), prefixes %llu, cut %llu, "
                "first prefix %.0f us, %.0f us a record\n", nt, core0, core0 + nt - 1,
                g_fail == 0 ? "every prefix bit-equal" : "FAILURES above", s1[S_ANY_JOBS], s1[S_ANY_FINAL],
                s1[S_ANY_TAKEN], s1[S_ANY_RECORDS], s1[S_ANY_CUT],
                s1[S_ANY_JOBS] > s1[S_ANY_K0] ? (double)s1[S_ANY_FIRST_NS] / (double)(s1[S_ANY_JOBS] - s1[S_ANY_K0]) / 1e3 : 0.0,
                s1[S_ANY_RECORDS] ? (double)s1[S_ANY_REC_NS] / (double)s1[S_ANY_RECORDS] / 1e3 : 0.0);
    std::free(seg);
  }
  CHECK(ran > 0, "no pool size fits this process's CPU set");
}

// 15k: anytime jobs on hi2-k2 records (scales read in place and unpacked first) against the hi2-k1 expectation.
static void test_any_k2() {
  std::printf("15k anytime jobs on hi2-k2 records (in place, unpacked first): prefixes bit-equal to hi2-k1's\n");
  const int NREC = 6;
  std::vector<uint8_t> k1((size_t)NREC * REC_BYTES), k2((size_t)NREC * REC_BYTES_K2);
  for (int e = 0; e < NREC; ++e) {
    make_record_k2able(k1.data() + (size_t)e * REC_BYTES, 5000 + (uint64_t)e, e % 2 ? 9 : 0);
    CHECK(cpustage_test_k1_to_k2(k1.data() + (size_t)e * REC_BYTES, k2.data() + (size_t)e * REC_BYTES_K2) == 0,
          "k2 encode");
  }
  std::vector<float> x((size_t)MAXT * H);
  make_x(x.data(), MAXT, 4343);
  std::vector<uint16_t> mean;
  make_mean(mean, 78);
  CHECK(cpustage_set_format(0, 0) == 0, "set_format k1");
  std::vector<AnyCase> cases = any_cases(k1.data(), NREC, x.data(), mean.data());
  const int counts[] = {1, 8, 32};
  for (int mode = 0; mode < 2; ++mode)
    for (int nt : counts) {
      const int core0 = first_core(nt);
      if (core0 < 0) continue;
      void* seg = seg_alloc();
      bool ok = seg != nullptr && cpustage_set_format(1, mode) == 0 && cpustage_init(seg, nt, core0, 0) == 0 &&
                cpustage_set_layer(7, k2.data(), NREC) == 0 && cpustage_set_layer(10, k2.data(), NREC) == 0 &&
                cpustage_set_mean(10, mean.data(), ANY_NE) == 0 && cpustage_start() == 0;
      CHECK(ok, "k2 anytime pool of %d threads did not start", nt);
      long bad = 0, timeouts = 0;
      uint64_t seq = 0;
      if (ok) {
        for (const AnyCase& A : cases) {
          unsigned long long st = 9;
          const unsigned long long tag = any_post(seg, ++seq, A, x.data(), NREC);
          if (cpustage_test_wait(seg, tag, 120000000000ull, &st) != 0 || st != 0) { ++timeouts; continue; }
          bad += any_diff(seg, seq, A, 4, nullptr);
        }
        cpustage_stop();
      }
      CHECK(bad == 0 && timeouts == 0, "k2 anytime (%s, %d threads): %ld differing elements, %ld jobs not served",
            mode ? "unpack" : "in place", nt, bad, timeouts);
      std::printf("   pool of %2d threads, hi2-k2 %s: %zu anytime jobs %s\n", nt, mode ? "unpacked first" : "read in place",
                  cases.size(), bad == 0 && timeouts == 0 ? "bit-equal to the hi2-k1 expectation" : "DIFFER");
      std::free(seg);
    }
  CHECK(cpustage_set_format(0, 0) == 0, "set_format back");
}

// ---------------------------------------------------------------------------------------------------- benches
static int g_poster = -1;
static void pin_self(int core) {
  if (core < 0) return;
  cpu_set_t cs;
  CPU_ZERO(&cs);
  CPU_SET(core, &cs);
  if (pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) != 0)
    std::printf("note: could not pin the poster to core %d\n", core);
}
static double tdiff_us(const struct timespec& a, const struct timespec& b) {
  return ((double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec)) / 1000.0;
}
struct Pct {
  double med, p10, p90, p99, mx;
};
static double pool_us(const unsigned long long* s0, const unsigned long long* s1) {   // the pool's mean us per job
  return s1[S_DONE] > s0[S_DONE] ? (double)(s1[S_JOB_NS] - s0[S_JOB_NS]) / (double)(s1[S_DONE] - s0[S_DONE]) / 1000.0
                                 : 0.0;
}
static Pct pct(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return Pct{v[n / 2], v[n / 10], v[n * 9 / 10], v[std::min(n - 1, n * 99 / 100)], v.back()};
}

// The header of slot s for the next job (records taken in turn from the bank: cold), then the door. The rows of all
// slots were written once (the GB300 writes them per job; their 29 KB are not what is measured here).
struct Poster {
  uint8_t* seg;
  uint64_t seq;
  int nrec, next = 0;
  unsigned long long post(int P, int T, const float* wflat, unsigned flags, int layer = 7, unsigned gate_keep = 0) {
    ++seq;
    const int s = (int)(seq % NSLOT);
    CpuJob2* h = reinterpret_cast<CpuJob2*>(seg_job(seg, s));
    h->tag = cpuseg_tag(seq, (uint32_t)layer, (uint32_t)T);
    h->n_pick = (uint32_t)P;
    h->n_rows = (uint32_t)T;
    h->layer = (uint32_t)layer;
    h->flags = flags;
    h->alpha = 4.0f;
    h->beta = 25.0f;
    h->e_min = -100;
    h->pad = gate_keep;
    for (int p = 0; p < PMAX; ++p) {
      h->slot[p] = p < P ? next : 0;
      if (p < P) next = (next + 1) % nrec;
      for (int t = 0; t < MAXT; ++t) h->w[p][t] = p < P && t < T ? wflat[p * MAXT + t] : 0.0f;
    }
    __atomic_store_n(reinterpret_cast<uint64_t*>(seg + CPUSEG2_OFF_DOOR), (uint64_t)h->tag, __ATOMIC_RELEASE);
    return h->tag;
  }
};

struct MaskLayer {
  int layer;
  const uint32_t* table;      // [nrec][96]
};
static void* bench_start(const uint8_t* bank, int nrec, int nt, int core0, Poster& ps,
                         const std::vector<MaskLayer>* tables = nullptr) {
  void* seg = seg_alloc();
  bool ok = seg != nullptr && cpustage_init(seg, nt, core0, 0) == 0 && cpustage_set_layer(7, bank, nrec) == 0;
  if (ok && tables != nullptr)                    // the same bank under more layer numbers, each with its mask table
    for (const MaskLayer& m : *tables)
      ok = ok && cpustage_set_layer(m.layer, bank, nrec) == 0 && cpustage_set_masks(m.layer, m.table, nrec) == 0;
  if (!ok || cpustage_start() != 0) {
    std::printf("bench: the pool did not start (threads %d on cores %d..%d)\n", nt, core0, core0 + nt - 1);
    return nullptr;
  }
  std::vector<float> x((size_t)MAXT * H);
  make_x(x.data(), MAXT, 1);
  ps.seg = static_cast<uint8_t*>(seg);
  ps.seq = 0;
  ps.nrec = nrec;
  // the rows of every slot, once; a few jobs to fault in the result slots and warm the threads
  const int slots[PMAX] = {};
  float w[PMAX * MAXT] = {0.1f};
  unsigned long long st, tag = 0;
  for (int k = 0; k < 2 * NSLOT; ++k) {
    tag = cpustage_test_post(seg, ++ps.seq, 7, slots, 1, x.data(), w, MAXT, 4.0f, 25.0f, CPUJOB_OUT_BF16, -100);
    if (cpustage_test_wait(seg, tag, 10000000000ull, &st) != 0) {
      std::printf("bench: a warm-up job timed out\n");
      return nullptr;
    }
  }
  return seg;
}

// rows: how many of the job's T rows use each record (rows 0.., spread)
static void weights(float* wflat, int P, int T, int rows) {
  std::memset(wflat, 0, sizeof(float) * PMAX * MAXT);
  for (int p = 0; p < P; ++p)
    for (int k = 0; k < rows; ++k) wflat[p * MAXT + (p + k) % T] = 0.1f + 0.01f * (float)(p + k);
}

// On-time jobs: one job per call, jobs 0.3 ms apart; tag -> done as the poster sees it.
static void bench_ontime(const uint8_t* bank, int nrec, int nt, int core0, int n) {
  Poster ps{};
  void* seg = bench_start(bank, nrec, nt, core0, ps);
  if (seg == nullptr) return;
  unsigned long long s0[S_WORDS], s1[S_WORDS], st;
  std::printf("on-time jobs: pool of %d threads on cores %d..%d, poster on core %d, %d records of %.2f MB taken in "
              "turn (cold), jobs 0.3 ms apart, %d per case\n",
              nt, core0, core0 + nt - 1, g_poster, nrec, REC_BYTES / 1e6, n);
  std::printf("records rows/record | tag -> done us: median    p10    p90    p99    max | pool us/job | us/record\n");
  for (int P = 1; P <= 4; ++P)
    for (int rows : {1, 2, 4, 6}) {
      float wflat[PMAX * MAXT];
      weights(wflat, P, 6, rows);
      stats(s0);
      std::vector<double> us;
      for (int it = 0; it < n; ++it) {
        sleep_us(300);
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        const unsigned long long tag = ps.post(P, 6, wflat, CPUJOB_OUT_BF16 | CPUJOB2_ONTIME);
        if (cpustage_test_wait(seg, tag, 2000000000ull, &st) != 0) { std::printf("bench: a job timed out\n"); break; }
        clock_gettime(CLOCK_MONOTONIC, &b);
        us.push_back(tdiff_us(a, b));
      }
      if (us.empty()) continue;
      stats(s1);
      const Pct q = pct(us);
      const double pool = pool_us(s0, s1);
      std::printf("  %d        %d        | %24.1f %6.1f %6.1f %6.1f %6.1f | %11.1f | %9.1f\n", P, rows, q.med, q.p10,
                  q.p90, q.p99, q.mx, pool, q.med / P);
    }
  stats(s1);
  std::printf("pool: %llu jobs, %llu abandoned, %llu stale, longest %.1f us\n", s1[S_DONE], s1[S_ABANDONED],
              s1[S_STALE], (double)s1[S_MAX_NS] / 1000.0);
  std::printf("gate: 1 record <= 40 us, 2 records <= 70 us, tag to done, 1-2 rows per record\n");
  cpustage_stop();
  std::free(seg);
}

// Late jobs: 5 rows per call, each record used by 1 or 2 of them; back to back (the next job posted
// when the previous one is done) and in pairs (two jobs posted together: the second waits for the first, FIFO).
static void bench_late(const uint8_t* bank, int nrec, int nt, int core0, int n) {
  Poster ps{};
  void* seg = bench_start(bank, nrec, nt, core0, ps);
  if (seg == nullptr) return;
  unsigned long long s0[S_WORDS], s1[S_WORDS], st;
  std::printf("late jobs: pool of %d threads on cores %d..%d, poster on core %d, %d records of %.2f MB (%s) taken in "
              "turn (cold), 5 rows per job, %d jobs per case\n",
              nt, core0, core0 + nt - 1, g_poster, nrec, (double)cpustage_record_bytes() / 1e6,
              cpustage_format() == 0 ? "hi2-k1" : (cpustage_format() == 1 ? "hi2-k2, scales read in place"
                                                                         : "hi2-k2, scales unpacked first"), n);
  std::printf("mode         records rows/record | tag -> done us: median    p10    p90    p99    max | pool us/job | "
              "us/record\n");
  for (int mode = 0; mode < 2; ++mode)
    for (int P : {1, 3, 5, 7, 8})
      for (int rows : {1, 2}) {
        if (rows == 1 && P != 5) continue;
        float wflat[PMAX * MAXT];
        weights(wflat, P, 5, rows);
        stats(s0);
        std::vector<double> us;
        for (int it = 0; it < n; ++it) {
          struct timespec a, b;
          if (mode == 0) {
            clock_gettime(CLOCK_MONOTONIC, &a);
            const unsigned long long tag = ps.post(P, 5, wflat, CPUJOB_OUT_BF16);
            if (cpustage_test_wait(seg, tag, 2000000000ull, &st) != 0) {
              std::printf("bench: a job timed out\n");
              break;
            }
            clock_gettime(CLOCK_MONOTONIC, &b);
            us.push_back(tdiff_us(a, b));
          } else {
            sleep_us(200);
            clock_gettime(CLOCK_MONOTONIC, &a);
            ps.post(P, 5, wflat, CPUJOB_OUT_BF16);
            const unsigned long long tag = ps.post(P, 5, wflat, CPUJOB_OUT_BF16);
            if (cpustage_test_wait(seg, tag, 2000000000ull, &st) != 0) {
              std::printf("bench: a job timed out\n");
              break;
            }
            clock_gettime(CLOCK_MONOTONIC, &b);
            us.push_back(tdiff_us(a, b) / 2.0);                       // per job of the pair
          }
        }
        if (us.empty()) continue;
        stats(s1);
        const Pct q = pct(us);
        const double pool = pool_us(s0, s1);
        std::printf("%-12s %d       %d           | %24.1f %6.1f %6.1f %6.1f %6.1f | %11.1f | %9.1f\n",
                    mode == 0 ? "back-to-back" : "pairs (/2)", P, rows, q.med, q.p10, q.p90, q.p99, q.mx, pool,
                    q.med / P);
      }
  stats(s1);
  std::printf("pool: %llu jobs, %llu abandoned, %llu stale, max queue %llu, longest %.1f us\n", s1[S_DONE],
              s1[S_ABANDONED], s1[S_STALE], s1[S_QMAX], (double)s1[S_MAX_NS] / 1000.0);
  std::printf("gate: <= 28 us per record in jobs of 5 -> 5 late records per KDA layer-step; <= 40 -> 3; "
              "above 40: build S5 instead\n");
  cpustage_stop();
  std::free(seg);
}

// Sparse late jobs beside full ones (cpustage_sparse.h): 5 rows per job, each record used by 2 of them, back to back.
// The static masks sit in mask tables (the same bank registered under one layer number per table), as a calibrated
// table would in the engine; the gate-first cases need none. "x full" = the case's median over the full job's at the
// same record count; "steps" = the share of the full job's block steps the case reads, from the pool's own counters:
// (2/3) x linear-1 weight-row pairs + (1/3) x linear-2 K-blocks; "model" = the same with a linear-2 K-block counted
// by the planes read in it, half of its work taken as fixed (decode, scales, the float step) and half as its four
// planes: (2/3) x pairs + (1/3) x (K-blocks / 2 + planes / 8). The Grace cores decide which of the two is right.
static void bench_sparse(const uint8_t* bank, int nrec, int nt, int core0, int n) {
  struct Case {
    const char* name;
    int layer;                 // 7 = no table
    unsigned flags, gate_keep;
  };
  std::vector<std::vector<uint32_t>> tabs(9, std::vector<uint32_t>((size_t)nrec * MASK_WORDS));
  std::vector<uint32_t> tmp(MASK_WORDS);
  for (int e = 0; e < nrec; ++e) {
    const uint64_t sd = 7000 + (uint64_t)e;
    const size_t o = (size_t)e * MASK_WORDS;
    mask_pairs(tabs[0].data() + o, 8, sd);
    mask_pairs(tabs[1].data() + o, 4, sd);
    mask_pairs(tabs[2].data() + o, 2, sd);
    mask_units(tabs[3].data() + o, 48, sd);
    mask_units(tabs[4].data() + o, 24, sd);
    mask_pairs(tabs[5].data() + o, 4, sd);
    mask_units(tmp.data(), 72, sd);
    for (int u = 0; u < MASK_WORDS; ++u) tabs[5][o + (size_t)u] &= tmp[u];
    mask_neurons(tabs[6].data() + o, 250, sd);
    mask_pairs_parity(tabs[7].data() + o, 4, sd);
    mask_pairs_parity(tabs[8].data() + o, 2, sd);
  }
  std::vector<MaskLayer> layers;
  for (int i = 0; i < 9; ++i) layers.push_back(MaskLayer{20 + i, tabs[(size_t)i].data()});
  const unsigned F = CPUJOB_OUT_BF16, TB = F | CPUJOB_MASK_TABLE, GK = F | CPUJOB_GATE_KEEP;
  const Case cases[] = {
      {"full", 7, F, 0},
      {"table: 8 of 16 pairs per unit", 20, TB, 0},
      {"table: 4 of 16 pairs", 21, TB, 0},
      {"table: 2 of 16 pairs", 22, TB, 0},
      {"table: 4 pairs of one parity", 27, TB, 0},
      {"table: 2 pairs of one parity", 28, TB, 0},
      {"table: 48 of 96 units", 23, TB, 0},
      {"table: 24 of 96 units", 24, TB, 0},
      {"table: 72 units x 4 pairs", 25, TB, 0},
      {"table: 25% of neurons, any", 26, TB, 0},
      {"gate first: 8 of 16 pairs", 7, GK, 8},
      {"gate first: 4 of 16 pairs", 7, GK, 4},
      {"gate first: 2 of 16 pairs", 7, GK, 2},
      {"table 8 pairs + gate first 2", 20, TB | CPUJOB_GATE_KEEP, 2},
  };
  Poster ps{};
  void* seg = bench_start(bank, nrec, nt, core0, ps, &layers);
  if (seg == nullptr) return;
  unsigned long long s0[S_WORDS], s1[S_WORDS], st;
  std::printf("sparse late jobs: pool of %d threads on cores %d..%d, poster on core %d, %d records of %.2f MB taken in "
              "turn (cold), 5 rows per job, 2 rows per record, back to back, %d jobs per case\n",
              nt, core0, core0 + nt - 1, g_poster, nrec, REC_BYTES / 1e6, n);
  std::printf("case                          records | tag -> done us: median    p10    p90    p99 | pool us/job | "
              "us/record | x full | steps | model\n");
  double full_med[PMAX + 1] = {};
  for (const Case& c : cases)
    for (int P : {1, 3, 5, 8}) {
      float wflat[PMAX * MAXT];
      weights(wflat, P, 5, 2);
      stats(s0);
      std::vector<double> us;
      for (int it = 0; it < n; ++it) {
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        const unsigned long long tag = ps.post(P, 5, wflat, c.flags, c.layer, c.gate_keep);
        if (cpustage_test_wait(seg, tag, 2000000000ull, &st) != 0 || st != 0) {
          std::printf("bench: a job timed out or was refused (status %llu)\n", st);
          break;
        }
        clock_gettime(CLOCK_MONOTONIC, &b);
        us.push_back(tdiff_us(a, b));
      }
      if (us.empty()) continue;
      stats(s1);
      const Pct q = pct(us);
      const double jobs = (double)(s1[S_DONE] - s0[S_DONE]);
      const double l1 = jobs > 0 ? (double)(s1[S_L1_PAIRS] - s0[S_L1_PAIRS]) / (3072.0 * P * jobs) : 0.0;
      const double l2u = jobs > 0 ? (double)(s1[S_L2_UNITS] - s0[S_L2_UNITS]) / (96.0 * P * jobs) : 0.0;
      const double l2p = jobs > 0 ? (double)(s1[S_L2_PLANES] - s0[S_L2_PLANES]) / (384.0 * P * jobs) : 0.0;
      const double steps = (2.0 / 3.0) * l1 + (1.0 / 3.0) * l2u;
      const double model = (2.0 / 3.0) * l1 + (1.0 / 3.0) * (0.5 * l2u + 0.5 * l2p);
      if (c.layer == 7 && c.flags == F) full_med[P] = q.med;
      std::printf("%-29s %d       | %24.1f %6.1f %6.1f %6.1f | %11.1f | %9.1f | %6.2f | %5.2f | %5.2f\n", c.name, P,
                  q.med, q.p10, q.p90, q.p99, pool_us(s0, s1), q.med / P, full_med[P] > 0 ? q.med / full_med[P] : 0.0,
                  steps, model);
    }
  stats(s1);
  std::printf("pool: %llu jobs (%llu sparse), %llu abandoned, %llu stale, longest %.1f us\n", s1[S_DONE], s1[S_SPARSE],
              s1[S_ABANDONED], s1[S_STALE], (double)s1[S_MAX_NS] / 1000.0);
  std::printf("read: the late tier's landing bound is about 145 us after the tag before a KDA layer and 200 us before "
              "an MLA layer (a block end with a full-layer landing: roughly 270-390 us); records per job that fit = "
              "bound / us per record\n");
  cpustage_stop();
  std::free(seg);
}

// Anytime jobs (cpustage_seg2.h): the poster writes a call's candidates (CAND), the header and the door, then spins on
// the progress word and notes when each prefix appears ("tag -> prefix k", as the GB300's take would see it), then
// waits for the done tag; the next job follows. Every candidate is a distinct expert whose record is the bank's next
// (taken in turn: cold); the layer has a mean table of 896 experts (the pool computes M as well).
struct AnyPoster {
  uint8_t* seg;
  uint64_t seq = 0;
  int nrec = 1, next = 0, ebase = 0;
  // the i-th record taken in turn lies at bank slot (37 i + 11) mod nrec when 37 is prime to nrec: the records a job
  // reads are scattered over the bank, as the engine's are, not neighbours (each still read once per cycle: cold)
  int scatter(int i) const { return nrec % 37 != 0 ? (int)((37LL * (i % nrec) + 11) % nrec) : i % nrec; }
  // D experts, each picked in `rows_per` rows of T ((i + r) % T); cap records at most. Expert i's weight is 0.30 - 0.01 i
  // in each of its rows, so the records computed are experts 0 .. min(cap, D) - 1, and they are the bank's next
  // records (taken in turn: cold); the candidates never computed name the records after them (not read)
  unsigned long long post(int T, int D, int cap, int rows_per) {
    ++seq;
    const int s = (int)(seq % NSLOT);
    CpuCand3* c = reinterpret_cast<CpuCand3*>(seg_cand(seg, s));
    const int rp = std::min(rows_per, T);
    int m = 0;
    for (int i = 0; i < D; ++i) {
      const int slot = scatter(next + i);
      for (int r = 0; r < rp && m < CMAX; ++r, ++m) {
        c->c[m].row = (uint8_t)((i + r) % T);
        c->c[m].pad = 0;
        c->c[m].expert = (uint16_t)((ebase + i) % 896);
        c->c[m].slot = slot;
        c->c[m].w = 0.30f - 0.01f * (float)i;
      }
    }
    next = (next + std::min(cap, D) + 1) % nrec;     // (+ 1: each place in a job meets every record of the bank)
    ebase = (ebase + D) % 896;
    c->n = (uint32_t)m;
    c->cap = (uint32_t)cap;
    for (int t = 0; t < MAXT; ++t) c->roww[t] = t < T ? 1.0f : 0.0f;
    return header(T, 0, CPUJOB_OUT_BF16 | CPUJOB3_ANYTIME, nullptr, nullptr);
  }
  // a classic job of P records, each in rows_per rows (the reference: tag -> done)
  unsigned long long post_classic(int T, int P, int rows_per) {
    ++seq;
    int slots[PMAX];
    float w[PMAX * MAXT] = {};
    for (int p = 0; p < P; ++p) {
      slots[p] = scatter(next);
      next = (next + 1) % nrec;
      for (int r = 0; r < std::min(rows_per, T); ++r) w[p * MAXT + (p + r) % T] = 0.05f + 0.02f * (float)((p * 7 + r) % 10);
    }
    return header(T, P, CPUJOB_OUT_BF16, slots, w);
  }
  unsigned long long header(int T, int P, unsigned flags, const int* slots, const float* w) {
    const int s = (int)(seq % NSLOT);
    CpuJob2* h = reinterpret_cast<CpuJob2*>(seg_job(seg, s));
    h->tag = cpuseg_tag(seq, 7u, (uint32_t)T);
    h->n_pick = (uint32_t)P;
    h->n_rows = (uint32_t)T;
    h->layer = 7;
    h->flags = flags;
    h->alpha = 4.0f;
    h->beta = 25.0f;
    h->e_min = -100;
    h->pad = 0;
    for (int p = 0; p < PMAX; ++p) {
      h->slot[p] = p < P ? slots[p] : 0;
      for (int t = 0; t < MAXT; ++t) h->w[p][t] = p < P ? w[p * MAXT + t] : 0.0f;
    }
    __atomic_store_n(reinterpret_cast<uint64_t*>(seg + CPUSEG2_OFF_DOOR), (uint64_t)h->tag, __ATOMIC_RELEASE);
    return h->tag;
  }
  // after post(): us from `a` to each prefix k (tk[1..]); the take at `take_us` (>= 0: read the progress word once
  // then, write the taken word, return the k taken), else until the last prefix. Then the done tag. -1: timed out.
  int watch(const struct timespec& a, double* tk, double take_us = -1.0) {
    const uint8_t* prog = seg_prog(seg, (int)(seq % NSLOT));
    int seen = 0;
    uint32_t spins = 0;
    for (;;) {
      const uint64_t v = __atomic_load_n(reinterpret_cast<const uint64_t*>(prog), __ATOMIC_ACQUIRE);
      const bool mine = (v >> 8) == seq;
      if (mine && (int)(v & 0x7F) > seen) {
        struct timespec b;
        clock_gettime(CLOCK_MONOTONIC, &b);
        for (int j = seen + 1; j <= (int)(v & 0x7F); ++j) tk[j] = tdiff_us(a, b);
        seen = (int)(v & 0x7F);
      }
      if (take_us < 0.0 && mine && (v & 0x80)) break;
      if (take_us >= 0.0 || (++spins & 4095) == 0) {
        struct timespec b;
        clock_gettime(CLOCK_MONOTONIC, &b);
        const double us = tdiff_us(a, b);
        if (take_us >= 0.0 && us >= take_us) {
          const uint64_t w = __atomic_load_n(reinterpret_cast<const uint64_t*>(prog), __ATOMIC_ACQUIRE);
          const int k = (w >> 8) == seq ? (int)(w & 0x7F) : 0;
          cpustage_test_take(seg, seq, k);
          seen = k;
          break;
        }
        if (us > 2e6) return -1;
      }
    }
    unsigned long long st;
    if (cpustage_test_wait(seg, cpuseg_tag(seq, 7u, (uint32_t)(reinterpret_cast<CpuJob2*>(seg_job(seg, (int)(seq % NSLOT)))->n_rows)),
                           2000000000ull, &st) != 0) return -1;
    return seen;
  }
};

static void bench_any(const uint8_t* bank, int nrec, int nt, int core0, int n) {
  void* seg = seg_alloc();
  std::vector<uint16_t> mean((size_t)896 * H);
  g_rng = 99;
  for (size_t i = 0; i < mean.size(); ++i) mean[i] = (uint16_t)(bits_from_f32(ref_bf16(rndn() * 0.02f)) >> 16);
  bool ok = seg != nullptr && cpustage_init(seg, nt, core0, 0) == 0 && cpustage_set_layer(7, bank, nrec) == 0 &&
            cpustage_set_mean(7, mean.data(), 896) == 0 && cpustage_start() == 0;
  if (!ok) {
    std::printf("bench: the pool did not start (threads %d on cores %d..%d)\n", nt, core0, core0 + nt - 1);
    return;
  }
  std::vector<float> x((size_t)MAXT * H);
  make_x(x.data(), MAXT, 1);
  AnyPoster ps;
  ps.seg = static_cast<uint8_t*>(seg);
  ps.nrec = nrec;
  {  // the rows of every slot once (the GB300 writes them per job; not what is measured), and a warm-up
    const int slots[PMAX] = {};
    float w[PMAX * MAXT] = {0.1f};
    unsigned long long st;
    for (int k = 0; k < 2 * NSLOT; ++k) {
      const unsigned long long tag =
          cpustage_test_post(seg, ++ps.seq, 7, slots, 1, x.data(), w, MAXT, 4.0f, 25.0f, CPUJOB_OUT_BF16, -100);
      if (cpustage_test_wait(seg, tag, 10000000000ull, &st) != 0) { std::printf("bench: warm-up timed out\n"); return; }
    }
    double tk[CAPMAX + 1];
    for (int k = 0; k < 20; ++k) {
      struct timespec a;
      clock_gettime(CLOCK_MONOTONIC, &a);
      ps.post(5, 4, 4, 2);
      if (ps.watch(a, tk) < 0) { std::printf("bench: an anytime warm-up job timed out\n"); return; }
    }
  }
  unsigned long long s0[S_WORDS], s1[S_WORDS];
  std::printf("anytime jobs: pool of %d threads on cores %d..%d, poster on core %d, %d records of %.2f MB (%s) taken in "
              "turn (cold), mean table set (896 experts), back to back, %d jobs per case\n", nt, core0, core0 + nt - 1,
              g_poster, nrec, (double)cpustage_record_bytes() / 1e6,
              cpustage_format() == 0 ? "hi2-k1" : (cpustage_format() == 1 ? "hi2-k2, scales read in place"
                                                                         : "hi2-k2, scales unpacked first"), n);
  const auto pool_line = [&](const unsigned long long* a, const unsigned long long* b, double& first, double& rec) {
    const double jobs = (double)(b[S_ANY_JOBS] - a[S_ANY_JOBS]) - (double)(b[S_ANY_K0] - a[S_ANY_K0]);
    const double rs = (double)(b[S_ANY_RECORDS] - a[S_ANY_RECORDS]);
    first = jobs > 0 ? (double)(b[S_ANY_FIRST_NS] - a[S_ANY_FIRST_NS]) / jobs / 1e3 : 0.0;
    rec = rs > 0 ? (double)(b[S_ANY_REC_NS] - a[S_ANY_REC_NS]) / rs / 1e3 : 0.0;
  };
  // A. records 1-4 at 5 and 8 rows (each record used by 2 rows), against a classic job of the same records
  std::printf("A. tag -> prefix k (median us), the record's own time (median of prefix k - prefix k-1), and a classic "
              "job of the same records (tag -> done)\n");
  std::printf("rows records | prefix 1  prefix 2  prefix 3  prefix 4 | per record: 1st   2nd   3rd   4th | p90 last | "
              "pool: first  record | classic done | records/s\n");
  for (int T : {5, 8})
    for (int K = 1; K <= CAPMAX; ++K) {
      std::vector<double> t[CAPMAX + 1], inc[CAPMAX + 1], cl;
      stats(s0);
      for (int it = 0; it < n; ++it) {
        double tk[CAPMAX + 1] = {};
        struct timespec a;
        clock_gettime(CLOCK_MONOTONIC, &a);
        ps.post(T, K, CAPMAX, 2);
        if (ps.watch(a, tk) != K) { std::printf("bench: an anytime job timed out or stopped short\n"); break; }
        for (int k = 1; k <= K; ++k) {
          t[k].push_back(tk[k]);
          inc[k].push_back(tk[k] - (k > 1 ? tk[k - 1] : 0.0));
        }
      }
      stats(s1);
      double pf = 0, pr = 0;
      pool_line(s0, s1, pf, pr);
      for (int it = 0; it < n; ++it) {                 // the classic job of the same K records
        struct timespec a, b;
        unsigned long long st;
        clock_gettime(CLOCK_MONOTONIC, &a);
        const unsigned long long tag = ps.post_classic(T, K, 2);
        if (cpustage_test_wait(seg, tag, 2000000000ull, &st) != 0) { std::printf("bench: a classic job timed out\n"); break; }
        clock_gettime(CLOCK_MONOTONIC, &b);
        cl.push_back(tdiff_us(a, b));
      }
      if (t[1].empty() || cl.empty()) continue;
      std::printf("  %d   %d      |", T, K);
      for (int k = 1; k <= CAPMAX; ++k)
        if (k <= K) std::printf(" %8.1f ", pct(t[k]).med); else std::printf("    -     ");
      std::printf("|            ");
      for (int k = 1; k <= CAPMAX; ++k)
        if (k <= K) std::printf(" %5.1f", pct(inc[k]).med); else std::printf("     -");
      std::printf(" | %8.1f | %11.1f %7.1f | %12.1f | %9.0f\n", pct(t[K]).p90, pf, pr, pct(cl).med,
                  1e6 * K / pct(t[K]).med);
    }
  // B. 1-12 candidates (distinct experts, one row each; cap 4) at 1-8 rows: the first prefix and the rate
  std::printf("B. candidates (distinct experts, one row each), cap 4: tag -> first prefix, tag -> last prefix, records a "
              "second (records / last prefix)\n");
  std::printf("rows candidates records | first: median    p90 | last: median    p90 | records/s\n");
  for (int T : {1, 2, 5, 8})
    for (int D : {1, 2, 4, 8, 12}) {
      const int K = std::min(D, CAPMAX);
      std::vector<double> f, l;
      for (int it = 0; it < n; ++it) {
        double tk[CAPMAX + 1] = {};
        struct timespec a;
        clock_gettime(CLOCK_MONOTONIC, &a);
        ps.post(T, D, CAPMAX, 1);
        if (ps.watch(a, tk) != K) { std::printf("bench: an anytime job timed out or stopped short\n"); break; }
        f.push_back(tk[1]);
        l.push_back(tk[K]);
      }
      if (f.empty()) continue;
      std::printf("  %d   %2d         %d       | %13.1f %6.1f | %12.1f %6.1f | %9.0f\n", T, D, K, pct(f).med, pct(f).p90,
                  pct(l).med, pct(l).p90, 1e6 * K / pct(l).med);
    }
  // C. a take at a fixed time after the post (as the GB300's take looks once): the records it gets
  std::printf("C. 5 rows, 8 candidates (one row each), cap 4, the take at W us after the post: prefixes taken (share of "
              "jobs with 0..4), mean, records cut per job\n");
  for (double W : {75.0, 100.0, 150.0, 200.0, 250.0}) {
    int hist[CAPMAX + 1] = {};
    int jobs = 0;
    stats(s0);
    for (int it = 0; it < n; ++it) {
      double tk[CAPMAX + 1] = {};
      struct timespec a;
      clock_gettime(CLOCK_MONOTONIC, &a);
      ps.post(5, 8, CAPMAX, 1);
      const int k = ps.watch(a, tk, W);
      if (k < 0) { std::printf("bench: a taken job timed out\n"); break; }
      ++hist[k];
      ++jobs;
    }
    stats(s1);
    if (jobs == 0) continue;
    double mean_k = 0;
    for (int k = 0; k <= CAPMAX; ++k) mean_k += (double)k * hist[k] / jobs;
    std::printf("  W %3.0f us: k = 0..4: %5.1f%% %5.1f%% %5.1f%% %5.1f%% %5.1f%%  mean %.2f  cut %.2f a job\n", W,
                100.0 * hist[0] / jobs, 100.0 * hist[1] / jobs, 100.0 * hist[2] / jobs, 100.0 * hist[3] / jobs,
                100.0 * hist[4] / jobs, mean_k, (double)(s1[S_ANY_CUT] - s0[S_ANY_CUT]) / jobs);
  }
  stats(s1);
  std::printf("pool: %llu anytime jobs (final %llu, taken %llu), %llu prefixes, %llu records cut, %llu abandoned, %llu "
              "stale; classic %llu\n", s1[S_ANY_JOBS], s1[S_ANY_FINAL], s1[S_ANY_TAKEN], s1[S_ANY_RECORDS],
              s1[S_ANY_CUT], s1[S_ABANDONED], s1[S_STALE], s1[S_DONE]);
  std::printf("read: design review 25 priced a record at about 50-75 us at 32 threads beside serving (this bench is "
              "without serving); a take 195-250 us after the door\n");
  cpustage_stop();
  std::free(seg);
}

// A canary: with fused multiply-adds formed by the compiler the documented order would not hold everywhere. The
// kernel's own sums are written so that it does not matter (exact products, explicit fma); this only warns.
__attribute__((noinline)) static float canary(float a, float b, float c) { return a * b + c; }

static bool read_records(const std::string& path, uint8_t* dst, int n) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  bool ok = true;
  for (int e = 0; ok && e < n; ++e) {
    size_t got = 0;
    while (ok && got < (size_t)REC_BYTES) {
      const ssize_t r = pread(fd, dst + (size_t)e * REC_BYTES + got, (size_t)REC_BYTES - got,
                              (off_t)(e + g_hi2_first) * REC_BYTES + (off_t)got);
      ok = r > 0;
      if (ok) got += (size_t)r;
    }
  }
  close(fd);
  return ok;
}

int main(int argc, char** argv) {
  std::string hi2, fmt;
  bool k2_only = false, any_only = false;
  int bench_mode = 0, bench_nt = 0, bench_core = 0, bench_n = 200, nrec_bench = 96;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--hi2" && i + 1 < argc) hi2 = argv[++i];
    else if ((a == "--bench" || a == "--bench-late" || a == "--bench-sparse" || a == "--bench-any") && i + 2 < argc) {
      bench_mode = a == "--bench" ? 1 : (a == "--bench-late" ? 2 : (a == "--bench-sparse" ? 3 : 4));
      bench_nt = std::atoi(argv[++i]);
      bench_core = std::atoi(argv[++i]);
      if (i + 1 < argc && argv[i + 1][0] != '-') bench_n = std::atoi(argv[++i]);
    } else if (a == "--poster" && i + 1 < argc) g_poster = std::atoi(argv[++i]);
    else if (a == "--records" && i + 1 < argc) nrec_bench = std::max(PMAX, std::atoi(argv[++i]));
    else if (a == "--fmt" && i + 1 < argc) fmt = argv[++i];
    else if (a == "--k2-only") k2_only = true;
    else if (a == "--anytime") any_only = true;
    else if (a == "--hi2-first" && i + 1 < argc) g_hi2_first = std::max(0, std::atoi(argv[++i]));
    else {
      std::printf("usage: %s [--hi2 FILE] [--bench | --bench-late | --bench-sparse | --bench-any THREADS CORE0 [N]] "
                  "[--poster CORE] [--records N] [--fmt k1 | k2 | k2u] [--k2-only] [--anytime] [--hi2-first N]\n"
                  "  --fmt (benches): the bank's record format: k1 = hi2-k1; k2 = hi2-k2, scales read in place; k2u = "
                  "hi2-k2, scales unpacked\n  first. With --fmt the synthetic records are ones hi2-k2 can hold (the "
                  "same experts in every format).\n  --k2-only: the self-test's hi2-k2 section alone. --anytime: its "
                  "anytime-job sections (15, 15k) alone.\n  --hi2-first N: the --hi2 "
                  "file's records from number N on\n  (a hi2-k1 file; e.g. an expert whose scales need exception "
                  "entries).\n", argv[0]);
      return 2;
    }
  }
  if (!fmt.empty() && fmt != "k1" && fmt != "k2" && fmt != "k2u") { std::printf("--fmt: k1, k2 or k2u\n"); return 2; }
  if (cpustage_record_bytes() != REC_BYTES) { std::printf("library and header disagree\n"); return 2; }
  {
    long long lay[32];
    const int m = cpustage_layout(lay, 32);
    CHECK(m == 25 && lay[0] == CPUSEG2_BYTES && lay[8] == (long long)MAXT * H && lay[14] == (long long)sizeof(CpuJob2) &&
              lay[15] == S_WORDS && lay[16] == CPUSEG3_OFF_TAKEN && lay[17] == CPUSEG3_OFF_CAND &&
              lay[18] == CPUSEG3_CAND_BYTES && lay[19] == CPUSEG3_OFF_PREFIX && lay[20] == CPUSEG3_PREFIX_BYTES &&
              lay[21] == CPUSEG3_PROG_OFF && lay[22] == CAPMAX && lay[23] == CMAX &&
              lay[24] == (long long)sizeof(CpuCand3),
          "library layout (%d values)", m);
    // (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 rounds to 1 + 2^-11: 0 with separate operations, 2^-24 when fused
    volatile float va = 1.0f + 0x1p-12f, vb = 1.0f + 0x1p-12f, vc = -(1.0f + 0x1p-11f);
    if (canary(va, vb, vc) != 0.0f)
      std::printf("note: the compiler fuses a * b + c here; build with -ffp-contract=off\n");
  }
  if (bench_mode != 0) {
    if (g_poster < 0) g_poster = bench_core > 0 ? bench_core - 1 : bench_core + bench_nt;
    pin_self(g_poster);
    std::vector<uint8_t> bank((size_t)nrec_bench * REC_BYTES);
    for (int e = 0; e < nrec_bench; ++e) {
      if (fmt.empty()) make_record(bank.data() + (size_t)e * REC_BYTES, 1000 + (uint64_t)e);
      else make_record_k2able(bank.data() + (size_t)e * REC_BYTES, 1000 + (uint64_t)e, e % 7 == 0 ? 3 : 0);
    }
    if (!hi2.empty() && !read_records(hi2, bank.data(), nrec_bench))   // real records time the same; allowed
      std::printf("note: could not read %d records from %s; synthetic records\n", nrec_bench, hi2.c_str());
    if (fmt == "k2" || fmt == "k2u") {             // the same experts as hi2-k2 records (in place: the k1 bank shrinks)
      std::vector<uint8_t> one((size_t)REC_BYTES_K2);
      long over = 0;
      for (int e = 0; e < nrec_bench; ++e) {
        over += cpustage_test_k1_to_k2(bank.data() + (size_t)e * REC_BYTES, one.data());
        std::memcpy(bank.data() + (size_t)e * REC_BYTES_K2, one.data(), (size_t)REC_BYTES_K2);
      }
      if (over != 0) { std::printf("bench: %ld scale bytes do not fit hi2-k2 (records not usable)\n", over); return 2; }
      bank.resize((size_t)nrec_bench * REC_BYTES_K2);
      bank.shrink_to_fit();
      if (cpustage_set_format(1, fmt == "k2u" ? 1 : 0) != 0) { std::printf("bench: set_format failed\n"); return 2; }
    }
    if (bench_mode == 1) bench_ontime(bank.data(), nrec_bench, bench_nt, bench_core, bench_n);
    else if (bench_mode == 2) bench_late(bank.data(), nrec_bench, bench_nt, bench_core, bench_n);
    else if (bench_mode == 3) bench_sparse(bank.data(), nrec_bench, bench_nt, bench_core, bench_n);
    else bench_any(bank.data(), nrec_bench, bench_nt, bench_core, bench_n);
    return g_fail == 0 ? 0 : 1;
  }
  std::printf("CPU set: %d cores; build: %s\n", count_cores(),
#if defined(__ARM_FEATURE_MATMUL_INT8) && !defined(CPUSTAGE_NO_I8MM)
              "SMMLA (i8mm)"
#else
              "SDOT (no i8mm)"
#endif
  );
  const int NREC = 12;
  std::vector<uint8_t> bank((size_t)NREC * REC_BYTES);
  if (!hi2.empty()) std::printf("synthetic records first, then %s\n", hi2.c_str());
  for (int e = 0; e < NREC; ++e) make_record(bank.data() + (size_t)e * REC_BYTES, 1000 + (uint64_t)e);
  const uint8_t* recs[PMAX];
  for (int p = 0; p < PMAX; ++p) recs[p] = bank.data() + (size_t)(p % 3) * REC_BYTES;
  if (k2_only) {
    std::vector<uint8_t> real((size_t)3 * REC_BYTES);
    const bool ok = !hi2.empty() && read_records(hi2, real.data(), 3);
    test_k2(ok ? real.data() : nullptr, 3);
    std::printf(g_fail == 0 ? "CPUSTAGE K2: PASS\n" : "CPUSTAGE K2: FAIL (%d checks)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
  }
  if (any_only) {
    test_any(bank.data(), NREC);
    test_any_k2();
    std::printf(g_fail == 0 ? "CPUSTAGE ANYTIME: PASS\n" : "CPUSTAGE ANYTIME: FAIL (%d checks)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
  }
  test_decode(bank.data());
  test_decode(bank.data() + 2 * REC_BYTES);
  test_mmla();
  test_round_quant();
  test_situ();
  test_gemv(bank.data() + REC_BYTES);
  test_jobs(recs, "synthetic records");
  test_sparse(recs, "synthetic records");
  std::vector<uint8_t> real3;
  if (!hi2.empty()) {
    std::vector<uint8_t> real((size_t)3 * REC_BYTES);
    const bool ok = read_records(hi2, real.data(), 3);
    CHECK(ok, "could not read three records from %s", hi2.c_str());
    if (ok) {
      real3 = real;
      const uint8_t* rr[PMAX];
      for (int p = 0; p < PMAX; ++p) rr[p] = real.data() + (size_t)(p % 3) * REC_BYTES;
      test_decode(real.data());
      test_gemv(real.data() + REC_BYTES);
      test_jobs(rr, hi2.c_str());
      test_sparse(rr, hi2.c_str());
    }
  }
  test_pool(bank.data(), NREC);
  test_k2(real3.empty() ? nullptr : real3.data(), 3);
  test_any(bank.data(), NREC);
  test_any_k2();
  std::printf(g_fail == 0 ? "CPUSTAGE: PASS\n" : "CPUSTAGE: FAIL (%d checks)\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
