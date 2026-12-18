// derpk31pro Grace pool: a persistent set of pinned threads that serves the job ring of cpustage_seg2.h. The GB300
// writes a job into slot seq % NSLOT (header with its own tag, the quantized rows) and then the door (the newest tag,
// st.release.sys); the pool runs the jobs in sequence order, computes their records where they lie in the layer's
// pinned bank (cpustage.h), writes the float32 rows into the job's result slot and releases that slot's done tag,
// which the GB300's landing (late job) or finish (on-time job) waits for with a bound. The shape of Hecate's cpuband
// (glm53-exl3/tier/cpuband.cpp) with its gather barrier.
//
// A job in the pool:
//   thread 0   the only thread that watches the door. It takes the next sequence number it has not run (FIFO), reads
//              that slot's header, checks it (its tag must carry that sequence number, the fields must be sane),
//              copies the quantized rows into pair operands                                            (~1-2 us)
//   barrier    (the workers wait here between jobs)
//   all        linear 1 + SiTU + routing weight + quantization: thread t owns units [96 t / n, 96 (t + 1) / n),
//              the same weight rows of every pick (64 rows = 57 KB of codes per unit and pick, read in place)
//   barrier
//   all        linear 2 + the sum over picks: thread t owns row pairs [1792 t / n, 1792 (t + 1) / n) and writes its
//              slice of every result row
//   barrier
//   thread 0   status, then the slot's done tag (release)
// With n = 48, 32 or 24 threads every thread has the same number of linear-1 units.
//
// Staleness (a job whose landing has given up): when thread 0 finds the door NSLOT - 1 or more jobs ahead of the
// next one, it skips to the oldest of the newest NSLOT - 1 (the others are counted stale, nothing is published); a
// running job is abandoned when the door gets NSLOT - 1 jobs ahead of it (the GB300 may be about to rewrite its slot);
// a job whose header does not carry the expected sequence number (its slot was rewritten) is skipped. A door that goes
// backwards (the engine restarted its sequence with this pool kept) is followed. The GB300 never reads rows behind a
// done tag it did not expect, so a skipped or abandoned job costs nothing but its time.
//
// Record formats (cpustage_set_format, before the banks are set and the pool starts): hi2-k1 (default), or hi2-k2
// (packed block scales, cpustage_k2.h) read in one of two ways with the same result bits:
//   in place   the kernels build each scale word from the row bases and 2-bit codes where they lie (no extra step)
//   unpack     one more step before linear 1: all threads unpack the job's records' scales (76 tiles of 128 scale
//              rows per record, thread t owns tiles [76 P t / n, 76 P (t + 1) / n)) into the pool's own buffer in the
//              hi2-k1 layout (1.03 MB per record), a barrier, then the hi2-k1 kernels read that copy
//
// Sparse jobs (cpustage_sparse.h: flag bits, masks, the gate-first rule): thread 0 builds each pick's mask (the AND
// of the layer's table row for its bank slot, the job's unit masks and the job's neuron masks) into the job's
// buffers; linear 1 then runs unit by unit off a shared counter instead of fixed ranges (masks make units uneven),
// reading only the weight-row pairs the masks leave, and linear 2 reads, per K-block, only the planes that hold a kept
// neuron (none: the block is skipped). A job without those flag bits takes the code path of before.
//
// Anytime jobs (CPUJOB3_ANYTIME, cpustage_seg2.h; derpk31duo 1.9's late tier, design review 25 sections 1.2-1.4): the
// header carries no picks, CAND[s] the call's candidate picks. Thread 0 merges them by expert, orders the experts by
// value and keeps min(cap, experts) (any_order, cpustage.h), then the threads compute the records one at a time:
//   (unpack    hi2-k2 unpacked first: this thread's tiles of the record's scales; barrier)
//   all        linear 1 of the record (this thread's units)
//   barrier
//   all        linear 2 of the record (this thread's row pairs) into Y, then on the same columns S += Y and
//              M += w x mean on the rows that use the record, and prefix k = bf16(S - M) on every row (any_rows)
//   barrier    thread 0, the workers held: unless the taken word or the door came during the record (then it is not
//              published and the job ends), the progress word (release), then whether a record follows: not after
//              the last one, nor when the taken word (acquire) holds this job's sequence number or the door is past it
// Every thread checks the taken word and the door after each unit and each chunk of row pairs, as a classic job checks
// the door. The job ends with its done tag (status 0) when taken or after its last record; abandoned by the door it
// publishes nothing more; refused (status CPUSEG_ST_ERROR) as a classic job. S and M are the pool's, float32 [8][3584];
// S_k is bit for bit the rows of a classic job of the same k picks in the same order (l2_pairs sums from +0 in pick
// order). The layers' mean tables (cpustage_set_mean: bf16 [experts][3584], the caller's memory) may be set while the
// pool runs: a job reads its layer's table once (acquire).
//
// Build:  g++ -O3 -mcpu=neoverse-v2 -std=c++17 -ffp-contract=off -fPIC -shared -pthread cpustage.cpp -o libcpustage.so
// C ABI (ctypes): cpustage_set_format, cpustage_format, cpustage_record_bytes, cpustage_init, cpustage_set_layer, cpustage_set_masks, cpustage_start, cpustage_stop, cpustage_stats
// (7 words), cpustage_stats_n, cpustage_layout, cpustage_run_single, cpustage_run_single_sparse, cpustage_set_mean,
// and for tests and host-side engines cpustage_test_post, cpustage_test_post_sparse, cpustage_test_post_any,
// cpustage_test_take, cpustage_test_wait, cpustage_test_land, cpustage_test_hold, cpustage_test_any_pause,
// cpustage_test_any_paused, cpustage_test_any_order.
#include "cpustage.h"

#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {
using namespace cpustage;

static_assert(sizeof(CpuJob2) == 328, "CpuJob2 layout");
static_assert(offsetof(CpuJob2, n_pick) == 8 && offsetof(CpuJob2, alpha) == 24 && offsetof(CpuJob2, e_min) == 32 &&
                  offsetof(CpuJob2, slot) == 40 && offsetof(CpuJob2, w) == 72,
              "CpuJob2 field offsets");

constexpr int MAX_THREADS = 96;
constexpr int MAX_LAYERS = 256;

// Pool counters: u64 words at CPUSEG2_OFF_STATE + 8 i, written by thread 0 only (RUNNING by start / stop).
enum {
  ST_RUNNING = 0,     // 1 while the threads run
  ST_DONE = 1,        // jobs whose rows were published
  ST_ABANDONED = 2,   // jobs given up while running (the door got NSLOT - 1 ahead): nothing published
  ST_REFUSED = 3,     // jobs with a bad header: published with CPUSEG_ST_ERROR, no rows
  ST_JOB_NS = 4,      // sum over done jobs of ns from thread 0 taking the job to its done tag
  ST_PICKS = 5,       // records computed (done jobs)
  ST_MAX_NS = 6,      // the longest done job, ns
  ST_STALE = 7,       // jobs skipped without running (behind the door, rewritten slot): nothing published
  ST_RESETS = 8,      // times the door went backwards
  ST_ONTIME = 9,      // done jobs flagged CPUJOB2_ONTIME
  ST_QUEUED = 10,     // sum over taken jobs of the jobs behind them at the door when taken
  ST_QMAX = 11,       // the most jobs seen behind one
  ST_SPARSE = 12,     // done jobs that ran sparse (a masked pick or the gate-first rule)
  ST_L1_PAIRS = 13,   // sum over done jobs of the linear-1 weight-row pairs read (3,072 per record of a full job)
  ST_L2_UNITS = 14,   // sum over done jobs of the linear-2 K-blocks read (96 per record of a full job)
  ST_L2_PLANES = 15,  // sum over done jobs of the planes read in them (384 per record of a full job)
  // anytime jobs (the words above count classic jobs, except the door's: abandoned, refused, stale, resets, queued)
  ST_ANY_JOBS = 16,       // anytime jobs run (neither refused nor stale)
  ST_ANY_RECORDS = 17,    // prefixes published
  ST_ANY_TAKEN = 18,      // anytime jobs stopped by the taken word (before their last record)
  ST_ANY_CUT = 19,        // records started and not published (the taken word or the door came during them)
  ST_ANY_FINAL = 20,      // anytime jobs whose last record was published
  ST_ANY_FIRST_NS = 21,   // sum over anytime jobs with a prefix: ns from thread 0 taking the job to its first prefix
  ST_ANY_REC_NS = 22,     // sum over published records: ns from the record's start to its progress word
  ST_ANY_JOB_NS = 23,     // sum over anytime jobs: ns from taking the job to its end
  ST_ANY_CANDS = 24,      // sum over anytime jobs of their distinct candidate experts
  ST_ANY_K0 = 25,         // words 25 + k, k = 0..4: anytime jobs that ended with k prefixes published
  ST_WORDS = 32,
};
static_assert(CPUSEG2_OFF_STATE + 8 * ST_WORDS <= CPUSEG2_OFF_DONE, "state block");
static_assert(ST_ANY_K0 + CAPMAX < ST_WORDS, "the histogram of prefixes a job");
enum { ANY_RUN = 0, ANY_FINAL = 1, ANY_TAKEN = 2, ANY_ABANDON = 3 };   // how an anytime job ended

struct alignas(128) Line {
  std::atomic<uint32_t> v{0};
};

struct Bank {
  const uint8_t* base = nullptr;
  long long nrec = 0;
  const uint32_t* masks = nullptr;       // sparse jobs: [nrec][MASK_WORDS], row = bank slot (the host's memory)
};

struct MeanTab {                         // a layer's mean table (cpustage_set_mean): immutable once published
  const uint16_t* rows = nullptr;        // bf16 [ne][H], the caller's memory
  long long ne = 0;
};

struct Pool {
  uint8_t* seg = nullptr;
  int nt = 0, core0 = 0, nice_val = 0;
  Bank bank[MAX_LAYERS];
  std::vector<std::thread> th;
  std::atomic<bool> stop{false};
  bool started = false;
  uint64_t next0 = 1;                    // the first sequence number thread 0 expects
  std::atomic<int> ready{0}, pin_fail{0};
  std::atomic<int> hold{0};              // tests: thread 0 leaves the door alone while set
  // gather barrier: each worker releases its own line, thread 0 collects them and releases `go`
  Line go;
  Line arrived[MAX_THREADS];
  // the job (written by thread 0 before the first barrier, read-only afterwards)
  Job J;
  int rc = 0, slot = 0;                  // rc: 0 run, 1 refuse
  uint64_t seq = 0, tag = 0, t0 = 0;
  std::atomic<uint64_t> t_seen{0};       // when thread 0 last took a job (ns): the idle clock of every thread
  alignas(128) std::atomic<uint32_t> abandon{0};
  alignas(128) std::atomic<int> next_unit{0};      // sparse jobs: linear 1's units are taken off this counter
  int fmt = FMT_K1;                      // the banks' record format, and for hi2-k2 whether a job's scales are
  bool unpack = false;                   //   unpacked first (k1s: PMAX x (S13 + S2) bytes) or read in place
  size_t rec_bytes = (size_t)REC_BYTES;
  std::vector<uint8_t> k1s;
  alignas(64) JobBufs buf;
  // anytime jobs: written by thread 0 before a barrier's release, read by every thread after it
  bool any = false;                      // the job (P.rc == 0) is an anytime one; its first record runs
  int dec[2] = {};                       // barrier_do's value by generation parity (1: the next record runs)
  int any_k = 0;                         // prefixes published
  int any_end = ANY_RUN;
  uint64_t any_t_rec = 0;                // thread 0's clock when the record began
  AnyOrder ord;                          // the job's records in order
  const uint16_t* any_mean[CAPMAX] = {}; // per record: its expert's mean row (bf16 [H]), or null
  alignas(64) float S[MAXT * H];         // the running sums, rows t < T (each thread its own columns)
  alignas(64) float M[MAXT * H];
  alignas(64) float Y[MAXT * H];         // the record's rows (J.out)
  std::atomic<const MeanTab*> mean[MAX_LAYERS];
  std::vector<std::unique_ptr<MeanTab>> mean_keep;   // every table ever published (freed by cpustage_init)
  std::mutex mean_mu;
  // tests: a pause of thread 0 inside an anytime job (cpustage_test_any_pause), and each slot's last order
  std::atomic<int> pause_where{0}, pause_k{0}, paused{0};
  int last_n[NSLOT] = {};
  int last_e[NSLOT][CAPMAX] = {};
  uint64_t last_seq[NSLOT] = {};
};

Pool* g_pool = nullptr;
int g_fmt = FMT_K1;                      // cpustage_set_format: the process's record format (one store per engine)
bool g_unpack = false;

inline uint64_t now_ns() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
#if defined(__aarch64__)
inline void relax() { __asm__ __volatile__("yield"); }
#else
inline void relax() { __builtin_ia32_pause(); }      // the host build of the tests (neon_emu.h)
#endif

// An idle server: spin for 50 ms after the last job, then 20 us sleeps, 1 ms sleeps after 2 s. (A decode step has a
// job every ~0.25 ms and 2-3 ms between forwards: the pool spins through it.) The first job after a pause is late
// for the threads that sleep; its landing falls back.
inline void idle_backoff(uint64_t idle_ns) {
  if (idle_ns > 2000000000ull) {
    struct timespec ts = {0, 1000000};
    nanosleep(&ts, nullptr);
  } else if (idle_ns > 50000000ull) {
    struct timespec ts = {0, 20000};
    nanosleep(&ts, nullptr);
  }
}

inline uint64_t ld_acq(const uint8_t* p) {
  return __atomic_load_n(reinterpret_cast<const uint64_t*>(p), __ATOMIC_ACQUIRE);
}
inline uint64_t ld_rlx(const uint8_t* p) {
  return __atomic_load_n(reinterpret_cast<const uint64_t*>(p), __ATOMIC_RELAXED);
}
inline void st_rel(uint8_t* p, uint64_t v) { __atomic_store_n(reinterpret_cast<uint64_t*>(p), v, __ATOMIC_RELEASE); }
inline void st_rlx(uint8_t* p, uint64_t v) { __atomic_store_n(reinterpret_cast<uint64_t*>(p), v, __ATOMIC_RELAXED); }
inline uint8_t* stw(Pool& P, int i) { return P.seg + CPUSEG2_OFF_STATE + 8 * i; }
inline void st_add(Pool& P, int i, uint64_t v) { st_rlx(stw(P, i), ld_rlx(stw(P, i)) + v); }
inline void st_max(Pool& P, int i, uint64_t v) { if (v > ld_rlx(stw(P, i))) st_rlx(stw(P, i), v); }

// Every thread calls the barriers of a job in the same order; `gen` is the caller's count of them. A worker's
// first barrier of a job is also its wait for the job: only thread 0 watches the door, so every thread runs the same
// sequence of jobs whatever tags it could have seen itself (two tags in quick succession, a thread asleep in its idle
// back-off). `idle`: the wait may be long (no job): back off as thread 0 does. False: the pool is stopping.
bool barrier(Pool& P, int t, uint32_t& gen, bool idle = false) {
  ++gen;
  uint32_t spins = 0;
  if (t == 0) {
    for (int i = 1; i < P.nt; ++i)
      while (P.arrived[i].v.load(std::memory_order_acquire) != gen) {
        relax();
        if ((++spins & 0xFFFF) == 0 && P.stop.load(std::memory_order_relaxed)) return false;
      }
    P.go.v.store(gen, std::memory_order_release);
  } else {
    P.arrived[t].v.store(gen, std::memory_order_release);
    while (P.go.v.load(std::memory_order_acquire) != gen) {
      relax();
      if ((++spins & 1023) == 0) {
        if (P.stop.load(std::memory_order_relaxed)) return false;
        if (idle) {
          const uint64_t seen = P.t_seen.load(std::memory_order_relaxed), now = now_ns();
          idle_backoff(now > seen ? now - seen : 0);
        }
      }
    }
  }
  return true;
}

// barrier() with an action: thread 0 gathers every worker, runs f alone (they are all held), then releases them; every
// thread returns f's value (0 or 1), or -1 when the pool is stopping. Inside a job only (never the idle wait for one).
// The value travels in dec[gen & 1]: the next write to that word is two barriers later, after every worker has arrived
// at the one between, so a worker always reads its own barrier's value, whatever thread 0 does meanwhile (it may be
// writing the next job's fields already).
template <class F>
int barrier_do(Pool& P, int t, uint32_t& gen, F&& f) {
  ++gen;
  uint32_t spins = 0;
  if (t == 0) {
    for (int i = 1; i < P.nt; ++i)
      while (P.arrived[i].v.load(std::memory_order_acquire) != gen) {
        relax();
        if ((++spins & 0xFFFF) == 0 && P.stop.load(std::memory_order_relaxed)) return -1;
      }
    const int d = f();
    P.dec[gen & 1] = d;
    P.go.v.store(gen, std::memory_order_release);
    return d;
  }
  P.arrived[t].v.store(gen, std::memory_order_release);
  while (P.go.v.load(std::memory_order_acquire) != gen) {
    relax();
    if ((++spins & 1023) == 0 && P.stop.load(std::memory_order_relaxed)) return -1;
  }
  return P.dec[gen & 1];
}

// The taken word (seq << 8) | k holds this job's sequence number.
inline bool taken_by(uint64_t word, uint64_t seq) { return (word >> 8) == seq; }

// Tests: thread 0 waits at this point of an anytime job while cpustage_test_any_pause names it (where 1: after record
// k's progress word; 2: inside record k, between its two linears), the other threads held at the barrier.
inline void test_pause(Pool& P, int where, int k) {
  if (P.pause_where.load(std::memory_order_relaxed) != where) return;      // (one relaxed load when off)
  if (P.pause_k.load(std::memory_order_relaxed) != k) return;
  P.paused.store(16 * where + k, std::memory_order_release);
  uint32_t spins = 0;
  while (P.pause_where.load(std::memory_order_acquire) == where &&
         P.pause_k.load(std::memory_order_relaxed) == k) {
    relax();
    if ((++spins & 0xFFFF) == 0 && P.stop.load(std::memory_order_relaxed)) break;
  }
  P.paused.store(0, std::memory_order_release);
}

// Thread 0: the anytime job of slot s (header h, its tag checked) into P.J and P.ord. 0: run it; 1: refuse it. Refused:
// a header with picks (n_pick != 0) or a sparse bit, the classic header checks (rows, tag fields, layer, bank, SiTU
// constants), and any_order's (cpustage.h: the candidates, against the bank and the layer's mean table).
int parse_any(Pool& P, int s, const CpuJob2& h) {
  Job& J = P.J;
  if (h.n_pick != 0u || (h.flags & CPUJOB_SPARSE_BITS) || h.n_rows < 1u || h.n_rows > (uint32_t)MAXT) return 1;
  if (h.n_rows != (uint32_t)(h.tag & 0xFF) || (h.layer & 0xFF) != (uint32_t)((h.tag >> 8) & 0xFF)) return 1;
  if (h.layer >= (uint32_t)MAX_LAYERS || P.bank[h.layer].base == nullptr) return 1;
  if (!(h.alpha > 0.0f) || !(h.beta >= 0.0f) || !std::isfinite(h.alpha) || !std::isfinite(h.beta)) return 1;
  const Bank& B = P.bank[h.layer];
  const MeanTab* mt = P.mean[h.layer].load(std::memory_order_acquire);     // (set while the pool runs)
  AnyOrder& O = P.ord;
  if (any_order(seg_cand(P.seg, s), (int)h.n_rows, B.nrec, mt != nullptr ? mt->ne : -1, O) != 0) return 1;
  for (int p = 0; p < O.n; ++p) {
    J.rec[p] = B.base + (size_t)O.slot[p] * P.rec_bytes;
    J.k1s[p] = P.unpack ? P.k1s.data() + (size_t)p * (size_t)(S13 + S2) : nullptr;
    for (int t = 0; t < MAXT; ++t) J.w[p][t] = O.w[p][t];
    P.any_mean[p] = mt != nullptr ? mt->rows + (size_t)O.expert[p] * (size_t)H : nullptr;
  }
  J.fmt = P.fmt;
  J.flags = h.flags;
  J.emin = h.e_min < -120 ? -120 : (h.e_min > 0 ? 0 : h.e_min);
  J.situ = make_situ(h.alpha, h.beta);
  J.buf = &P.buf;
  J.out = P.Y;
  J.T = (int)h.n_rows;
  J.P = O.n;
  sparse_begin(J);
  prepare(J, reinterpret_cast<const int8_t*>(seg_xq(P.seg, s)), seg_xe(P.seg, s));
  P.any = true;
  P.last_seq[s] = cpuseg_seq(h.tag);
  P.last_n[s] = O.n;
  for (int p = 0; p < O.n; ++p) P.last_e[s][p] = O.expert[p];
  return 0;
}

// Thread 0: the job of sequence number `seq` in slot s into P.J. 0: run it; 1: refuse it (a bad header: publish an
// error under its tag); 2: stale (the header is not that job's: publish nothing).
int parse(Pool& P, int s, uint64_t seq) {
  CpuJob2 h;
  std::memcpy(&h, seg_job(P.seg, s), sizeof(h));
  Job& J = P.J;
  J.T = 0;
  J.P = 0;
  P.tag = h.tag;
  P.any = false;
  if (cpuseg_seq(h.tag) != seq) return 2;
  if (h.flags & CPUJOB3_ANYTIME) {
    const int rc = parse_any(P, s, h);
    if (rc != 0) { J.T = 0; J.P = 0; P.any = false; }
    return rc;
  }
  if (h.n_pick < 1 || h.n_pick > (uint32_t)PMAX || h.n_rows < 1 || h.n_rows > (uint32_t)MAXT) return 1;
  if (h.n_rows != (uint32_t)(h.tag & 0xFF) || (h.layer & 0xFF) != (uint32_t)((h.tag >> 8) & 0xFF)) return 1;
  if (h.layer >= (uint32_t)MAX_LAYERS || P.bank[h.layer].base == nullptr) return 1;
  if (!(h.alpha > 0.0f) || !(h.beta >= 0.0f) || !std::isfinite(h.alpha) || !std::isfinite(h.beta)) return 1;
  const Bank& B = P.bank[h.layer];
  for (uint32_t p = 0; p < h.n_pick; ++p) {
    if (h.slot[p] < 0 || h.slot[p] >= B.nrec) return 1;
    J.rec[p] = B.base + (size_t)h.slot[p] * P.rec_bytes;
    J.k1s[p] = P.unpack ? P.k1s.data() + (size_t)p * (size_t)(S13 + S2) : nullptr;
    for (int t = 0; t < MAXT; ++t) {
      const float wt = t < (int)h.n_rows ? h.w[p][t] : 0.0f;
      if (!std::isfinite(wt)) return 1;
      J.w[p][t] = wt;
    }
  }
  J.fmt = P.fmt;
  J.flags = h.flags;
  J.emin = h.e_min < -120 ? -120 : (h.e_min > 0 ? 0 : h.e_min);
  J.situ = make_situ(h.alpha, h.beta);
  J.buf = &P.buf;
  J.out = reinterpret_cast<float*>(seg_res(P.seg, s));
  J.T = (int)h.n_rows;
  J.P = (int)h.n_pick;
  sparse_begin(J);
  if (h.flags & CPUJOB_SPARSE_BITS) {              // cpustage_sparse.h; none of the bits: the job of before
    int keep = 0;
    if (h.flags & CPUJOB_GATE_KEEP) {
      if (h.pad < 1u || h.pad > (uint32_t)CPUJOB_UNIT_PAIRS) { J.T = 0; J.P = 0; return 1; }
      keep = (int)h.pad;
    }
    const uint8_t* um = seg_job(P.seg, s) + CPUJOB_OFF_UMASK;
    const uint8_t* nm = seg_xq(P.seg, s) + CPUSEG2_X_OFF_NMASK;
    for (int p = 0; p < J.P; ++p) {
      if ((h.flags & CPUJOB_MASK_TABLE) && B.masks != nullptr)
        sparse_and(J, p, B.masks + (size_t)h.slot[p] * MASK_WORDS);
      if (h.flags & CPUJOB_MASK_UNITS)
        sparse_and_units(J, p, reinterpret_cast<const uint32_t*>(um + (size_t)p * 4 * UMASK_WORDS));
      if (h.flags & CPUJOB_MASK_NEURONS)
        sparse_and(J, p, reinterpret_cast<const uint32_t*>(nm + (size_t)p * 4 * MASK_WORDS));
    }
    sparse_end(J, keep);
  }
  prepare(J, reinterpret_cast<const int8_t*>(seg_xq(P.seg, s)), seg_xe(P.seg, s));
  return 0;
}

// The door's sequence number says the running job `seq` is no longer wanted: NSLOT - 1 newer jobs (its slot may be
// rewritten next), or a door that went back (the engine restarted its sequence).
inline bool unwanted(uint64_t door_seq, uint64_t seq) { return door_seq >= seq + NSLOT - 1 || door_seq < seq; }

// Thread 0, inside the last barrier of record kk (1-based; every thread's rows of it are written): publish it and
// decide whether another follows (returns 1) or the job ends (0, P.any_end says why). A record during which the taken
// word or the door came is not published, and the job ends (cpustage_seg2.h: a record cut short is never published;
// the prefixes the taker may be copying stay as they are).
int any_after(Pool& P, int kk) {
  const uint64_t seq = P.seq, now = now_ns();
  const uint8_t* door = P.seg + CPUSEG2_OFF_DOOR;
  const uint8_t* taken = seg_taken(P.seg, P.slot);
  const bool gone = unwanted(cpuseg_seq(ld_acq(door)), seq);
  const bool tk = taken_by(ld_acq(taken), seq);
  if (P.abandon.load(std::memory_order_relaxed) || gone || tk) {
    st_add(P, ST_ANY_CUT, 1);
    P.any_end = tk && !gone ? ANY_TAKEN : ANY_ABANDON;
    return 0;
  }
  const bool fin = kk == P.ord.n;
  st_add(P, ST_ANY_RECORDS, 1);                       // the counters first: a reader that saw the word sees them too
  st_add(P, ST_ANY_REC_NS, now - P.any_t_rec);
  if (kk == 1) st_add(P, ST_ANY_FIRST_NS, now - P.t0);
  st_rel(seg_prog(P.seg, P.slot), cpuseg_prog(seq, (uint32_t)kk, fin ? 1u : 0u));   // after every thread's prefix rows
  P.any_k = kk;
  test_pause(P, 1, kk);
  if (fin) {
    P.any_end = ANY_FINAL;
    return 0;
  }
  if (unwanted(cpuseg_seq(ld_acq(door)), seq)) {
    P.any_end = ANY_ABANDON;
    return 0;
  }
  if (taken_by(ld_acq(taken), seq)) {                 // before starting a record: the taken word (acquire)
    P.any_end = ANY_TAKEN;
    return 0;
  }
  P.any_t_rec = now_ns();
  return 1;
}

// An anytime job's records, all threads on each, one after another (thread t: units [u0, u1) of linear 1, row pairs
// [p0, p1) of linear 2 and those columns of S, M and the prefixes). The first record always runs (a job taken before
// it never reaches the workers); each record's last barrier says whether another follows. False: the pool is
// stopping. After that barrier no thread but 0 reads a field of the job.
bool run_any(Pool& P, int t, uint32_t& gen, int u0, int u1, int p0, int p1) {
  const Job& J = P.J;
  const uint64_t seq = P.seq;
  const int s = P.slot, nt = P.nt;
  const uint8_t* door = P.seg + CPUSEG2_OFF_DOOR;
  const uint8_t* taken = seg_taken(P.seg, s);
  for (int r = 0; r < J.T; ++r) {                   // S_0 = M_0 = +0 on this thread's columns
    std::memset(P.S + (size_t)r * H + 2 * (size_t)p0, 0, sizeof(float) * 2 * (size_t)(p1 - p0));
    std::memset(P.M + (size_t)r * H + 2 * (size_t)p0, 0, sizeof(float) * 2 * (size_t)(p1 - p0));
  }
  for (int k = 0;; ++k) {                           // record k + 1
    if (P.unpack) {                                 // hi2-k2, unpack first: this thread's tiles of the record's scales
      uint8_t* dst = P.k1s.data() + (size_t)k * (size_t)(S13 + S2);
      for (int i = K2_TILES * t / nt; i < K2_TILES * (t + 1) / nt; ++i) k2_unpack_record_tile(J.rec[k], i, dst);
      if (!barrier(P, t, gen)) return false;
    }
    prefetch_scales(lin1(J, k), 64 * u0, 64 * u1);
    for (int u = u0; u < u1; ++u) {
      if (P.abandon.load(std::memory_order_relaxed)) break;
      l1_block(J, u, nullptr, k, k + 1);
      if (unwanted(cpuseg_seq(ld_rlx(door)), seq) || taken_by(ld_rlx(taken), seq))
        P.abandon.store(1, std::memory_order_relaxed);
    }
    if (barrier_do(P, t, gen, [&] { test_pause(P, 2, k + 1); return 1; }) < 0) return false;
    uint16_t* pre = seg_prefix(P.seg, s, k + 1);
    if (!P.abandon.load(std::memory_order_relaxed)) prefetch_scales(lin2(J, k), 2 * p0, 2 * p1);
    for (int rp = p0; rp < p1; rp += 8) {
      if (P.abandon.load(std::memory_order_relaxed)) break;
      const int re = rp + 8 < p1 ? rp + 8 : p1;
      l2_pairs(J, rp, re, k, k + 1);
      any_rows(J, k, rp, re, P.S, P.M, P.any_mean[k], pre);
      if (unwanted(cpuseg_seq(ld_rlx(door)), seq) || taken_by(ld_rlx(taken), seq))
        P.abandon.store(1, std::memory_order_relaxed);
    }
    const int next = barrier_do(P, t, gen, [&] { return any_after(P, k + 1); });
    if (next < 0) return false;
    if (next == 0) return true;
  }
}

// Thread 0, after the job's last barrier: its end. Taken or its last record published: the done tag (status 0);
// abandoned by the door: nothing more (as a classic job).
void any_end(Pool& P) {
  st_add(P, ST_ANY_JOB_NS, now_ns() - P.t0);
  st_add(P, ST_ANY_K0 + P.any_k, 1);
  if (P.any_end == ANY_ABANDON) {
    st_add(P, ST_ABANDONED, 1);
    return;
  }
  st_add(P, P.any_end == ANY_FINAL ? ST_ANY_FINAL : ST_ANY_TAKEN, 1);
  uint8_t* done = seg_done(P.seg, P.slot);
  st_rlx(done + 8, 0ull);
  st_rel(done, P.tag);
}

void worker(Pool* pool, int t) {
  Pool& P = *pool;
  {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(P.core0 + t, &cs);
    if (pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) != 0) P.pin_fail.fetch_add(1);
    if (P.nice_val != 0) setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), P.nice_val);
    P.ready.fetch_add(1);
  }
  const uint8_t* door = P.seg + CPUSEG2_OFF_DOOR;
  uint64_t next = P.next0, spins = 0;               // thread 0 only
  uint32_t gen = 0;
  const int nt = P.nt;
  const int u0 = L1_BLOCKS * t / nt, u1 = L1_BLOCKS * (t + 1) / nt;
  const int p0 = (int)((long long)L2_PAIRS * t / nt), p1 = (int)((long long)L2_PAIRS * (t + 1) / nt);
  while (!P.stop.load(std::memory_order_relaxed)) {
    if (t == 0) {                                   // thread 0: the queue
      uint64_t newest = 0;
      const bool held = P.hold.load(std::memory_order_relaxed) != 0;
      if (!held) {
        newest = cpuseg_seq(ld_acq(door));
        if (newest + 1 < next) {                    // the door went back: the engine restarted its sequence
          st_add(P, ST_RESETS, 1);
          next = newest > (uint64_t)(NSLOT - 2) ? newest - (NSLOT - 2) : 1;
        }
      }
      if (held || newest < next) {
        relax();
        if ((++spins & 1023) == 0) idle_backoff(now_ns() - P.t_seen.load(std::memory_order_relaxed));
        continue;
      }
      spins = 0;
      if (newest - next >= (uint64_t)(NSLOT - 1)) {  // too far behind: only the newest NSLOT - 1 can still be wanted
        const uint64_t keep = newest - (NSLOT - 2);
        st_add(P, ST_STALE, keep - next);
        next = keep;
      }
      const uint64_t seq = next++;
      const int s = (int)(seq % NSLOT);
      const uint64_t t0 = now_ns();
      P.t_seen.store(t0, std::memory_order_relaxed);
      P.abandon.store(0, std::memory_order_relaxed);
      P.slot = s;
      P.seq = seq;
      P.t0 = t0;
      int rc = parse(P, s, seq);
      if (rc != 2) {                                // a slot the GB300 may have rewritten while it was read: drop it
        std::atomic_thread_fence(std::memory_order_acquire);
        if (unwanted(cpuseg_seq(ld_acq(door)), seq)) rc = 2;
      }
      if (rc == 2) {
        st_add(P, ST_STALE, 1);
        continue;                                   // no barrier: the workers keep waiting for a job
      }
      P.rc = rc;
      P.next_unit.store(0, std::memory_order_relaxed);   // (the barrier's release makes it visible to the workers)
      st_add(P, ST_QUEUED, newest - seq);
      st_max(P, ST_QMAX, newest - seq);
      if (rc == 0 && P.any) {                       // an anytime job
        st_add(P, ST_ANY_JOBS, 1);
        st_add(P, ST_ANY_CANDS, (uint64_t)P.ord.distinct);
        P.any_k = 0;
        P.any_end = ANY_RUN;
        if (taken_by(ld_acq(seg_taken(P.seg, s)), seq)) {   // taken before its first record: it ends here, the
          P.any_end = ANY_TAKEN;                            // workers never see it
          any_end(P);
          continue;
        }
        P.any_t_rec = now_ns();
      }
    }
    if (!barrier(P, t, gen, true)) break;           // the job starts: the workers were waiting here
    if (P.any) {                                    // an anytime job (cpustage_seg2.h): its records, then its end
      if (!run_any(P, t, gen, u0, u1, p0, p1)) break;
      if (t == 0) any_end(P);
      continue;
    }
    const bool run = P.rc == 0;
    const uint64_t seq = P.seq;
    const Job& J = P.J;
    if (P.unpack) {                                 // hi2-k2, unpack first: this thread's share of the job's tiles
      if (run) {
        const int n = J.P * K2_TILES;
        const int i0 = (int)((long long)n * t / nt), i1 = (int)((long long)n * (t + 1) / nt);
        for (int i = i0; i < i1; ++i)
          k2_unpack_record_tile(J.rec[i / K2_TILES], i % K2_TILES,
                                P.k1s.data() + (size_t)(i / K2_TILES) * (size_t)(S13 + S2));
      }
      if (!barrier(P, t, gen)) break;
    }
    if (run && J.sparse) {                          // units off the shared counter: any thread, the same bits
      for (;;) {
        if (P.abandon.load(std::memory_order_relaxed)) break;
        const int u = P.next_unit.fetch_add(1, std::memory_order_relaxed);
        if (u >= L1_BLOCKS) break;
        for (int p = 0; p < J.P; ++p)
          if (J.nrow[p] != 0 && (J.nmask[p] == nullptr || J.nmask[p][u] != 0u))
            prefetch_scales(lin1(J, p), 64 * u, 64 * u + 64);
        l1_block_sparse(J, u);
        if (unwanted(cpuseg_seq(ld_rlx(door)), seq)) P.abandon.store(1, std::memory_order_relaxed);
      }
    } else if (run) {
      for (int p = 0; p < J.P; ++p) prefetch_scales(lin1(J, p), 64 * u0, 64 * u1);
      for (int u = u0; u < u1; ++u) {
        if (P.abandon.load(std::memory_order_relaxed)) break;
        l1_block(J, u);
        if (unwanted(cpuseg_seq(ld_rlx(door)), seq)) P.abandon.store(1, std::memory_order_relaxed);
      }
    }
    if (!barrier(P, t, gen)) break;
    if (run) {
      for (int p = 0; p < J.P; ++p) prefetch_scales(lin2(J, p), 2 * p0, 2 * p1);
      for (int rp = p0; rp < p1; rp += 8) {
        if (P.abandon.load(std::memory_order_relaxed)) break;
        if (J.sparse) l2_pairs_sparse(J, rp, rp + 8 < p1 ? rp + 8 : p1);
        else l2_pairs(J, rp, rp + 8 < p1 ? rp + 8 : p1);
        if (unwanted(cpuseg_seq(ld_rlx(door)), seq)) P.abandon.store(1, std::memory_order_relaxed);
      }
    }
    if (!barrier(P, t, gen)) break;
    if (t == 0) {
      const uint64_t dt = now_ns() - P.t0;
      uint8_t* done = seg_done(P.seg, P.slot);
      if (run && P.abandon.load(std::memory_order_relaxed)) {
        st_add(P, ST_ABANDONED, 1);                                    // nothing is published
      } else {
        if (run) {                                                     // the counters first: a reader that saw the
          st_add(P, ST_DONE, 1);                                       // done tag sees them too
          st_add(P, ST_JOB_NS, dt);
          st_add(P, ST_PICKS, (uint64_t)J.P);
          st_max(P, ST_MAX_NS, dt);
          if (J.flags & CPUJOB2_ONTIME) st_add(P, ST_ONTIME, 1);
          if (J.sparse) {
            uint32_t units, planes;
            sparse_l2_work(J, units, planes);
            st_add(P, ST_SPARSE, 1);
            st_add(P, ST_L1_PAIRS, J.l1_pairs);
            st_add(P, ST_L2_UNITS, units);
            st_add(P, ST_L2_PLANES, planes);
          } else {
            uint64_t used = 0;
            for (int p = 0; p < J.P; ++p) used += J.nrow[p] != 0;
            st_add(P, ST_L1_PAIRS, used * (uint64_t)(R1 / 2));
            st_add(P, ST_L2_UNITS, used * (uint64_t)KB2);
            st_add(P, ST_L2_PLANES, used * (uint64_t)(4 * KB2));
          }
        } else {
          st_add(P, ST_REFUSED, 1);
        }
        st_rlx(done + 8, run ? 0ull : CPUSEG_ST_ERROR);
        st_rel(done, P.tag);                                           // the rows and the status are visible first
      }
    }
  }
}

}  // namespace

// A serial job's records in the process's format: with hi2-k2 and the unpack reader, their scales into `scratch`.
void job_format(Job& J, std::vector<uint8_t>& scratch) {
  J.fmt = g_fmt;
  for (int p = 0; p < PMAX; ++p) J.k1s[p] = nullptr;
  if (g_fmt == FMT_K2 && g_unpack) {
    scratch.resize((size_t)J.P * (size_t)(S13 + S2));
    for (int p = 0; p < J.P; ++p) {
      uint8_t* d = scratch.data() + (size_t)p * (size_t)(S13 + S2);
      k2_unpack_record(J.rec[p], d);
      J.k1s[p] = d;
    }
  }
}

extern "C" {

// The record format of every bank and of the single-thread calls: fmt 0 = hi2-k1 (the default), 1 = hi2-k2 (packed
// block scales); k2_unpack (hi2-k2 only): 0 = the scales are read in place, 1 = a job's scales are unpacked into the
// hi2-k1 layout first. Call before cpustage_init / cpustage_set_layer; refused (-1) while the pool runs.
int cpustage_set_format(int fmt, int k2_unpack) {
  if ((g_pool != nullptr && g_pool->started) || (fmt != FMT_K1 && fmt != FMT_K2) || (k2_unpack != 0 && k2_unpack != 1))
    return -1;
  g_fmt = fmt;
  g_unpack = fmt == FMT_K2 && k2_unpack == 1;
  if (g_pool != nullptr) {
    Pool& P = *g_pool;
    P.fmt = g_fmt;
    P.unpack = g_unpack;
    P.rec_bytes = (size_t)(g_fmt == FMT_K2 ? REC_BYTES_K2 : REC_BYTES);
    P.k1s.assign(g_unpack ? (size_t)PMAX * (size_t)(S13 + S2) : 0, 0);
  }
  return 0;
}

// The format in use: 0 hi2-k1, 1 hi2-k2 in place, 2 hi2-k2 unpacked first.
int cpustage_format() { return g_fmt == FMT_K2 ? (g_unpack ? 2 : 1) : 0; }

// seg: CPUSEG2_BYTES of zeroed memory (pinned and mapped for the GB300 by the caller). threads on cores core0 ..
// core0 + threads - 1 (the caller keeps every other thread of the process off them); nice_val < 0 needs CAP_SYS_NICE
// (0 = leave).
int cpustage_init(void* seg, int threads, int core0, int nice_val) {
  if (g_pool != nullptr && g_pool->started) return -1;
  if (seg == nullptr || threads < 1 || threads > MAX_THREADS || core0 < 0 || core0 + threads > CPU_SETSIZE) return -2;
  if (g_pool == nullptr) g_pool = new Pool();
  Pool& P = *g_pool;
  P.seg = static_cast<uint8_t*>(seg);
  P.nt = threads;
  P.core0 = core0;
  P.nice_val = nice_val;
  P.fmt = g_fmt;
  P.unpack = g_unpack;
  P.rec_bytes = (size_t)(g_fmt == FMT_K2 ? REC_BYTES_K2 : REC_BYTES);
  P.k1s.assign(g_unpack ? (size_t)PMAX * (size_t)(S13 + S2) : 0, 0);
  for (int l = 0; l < MAX_LAYERS; ++l) P.mean[l].store(nullptr, std::memory_order_relaxed);   // a new pool: no tables
  P.mean_keep.clear();
  const uint64_t magic = CPUSEG2_MAGIC, bytes = CPUSEG2_BYTES;
  std::memcpy(P.seg + CPUSEG2_OFF_MAGIC, &magic, 8);
  std::memcpy(P.seg + CPUSEG2_OFF_MAGIC + 8, &bytes, 8);
  return 0;
}

// Anytime jobs: layer's mean table, bf16 [ne][3584] (row = expert id) in host memory the caller keeps alive (and
// unchanged) while the pool may read it; null clears it. May be called while the pool runs: each job reads its
// layer's table once (acquire), and an expert >= ne in a job's candidates refuses that job. 0, or -1 (no pool, layer
// out of range) / -2 (ne outside 1..65536).
int cpustage_set_mean(int layer, const void* table, int ne) {
  if (g_pool == nullptr || layer < 0 || layer >= MAX_LAYERS) return -1;
  if (table != nullptr && (ne < 1 || ne > 65536)) return -2;
  Pool& P = *g_pool;
  const MeanTab* m = nullptr;
  if (table != nullptr) {
    std::lock_guard<std::mutex> lk(P.mean_mu);
    P.mean_keep.emplace_back(new MeanTab{static_cast<const uint16_t*>(table), (long long)ne});
    m = P.mean_keep.back().get();
  }
  P.mean[layer].store(m, std::memory_order_release);
  return 0;
}

// The layer's bank: nrec records of the format's size (cpustage_record_bytes) at `bank` (the address st.bank_cpu
// has in this process).
int cpustage_set_layer(int layer, const void* bank, long long nrec) {
  if (g_pool == nullptr || g_pool->started || layer < 0 || layer >= MAX_LAYERS || nrec < 0) return -1;
  g_pool->bank[layer].base = static_cast<const uint8_t*>(bank);
  g_pool->bank[layer].nrec = bank != nullptr ? nrec : 0;
  g_pool->bank[layer].masks = nullptr;
  return 0;
}

// Sparse jobs: the layer's mask table, uint32 [nrec][96] (nrec = the layer's bank records; row = bank slot, a neuron
// mask as cpustage_sparse.h defines it), read by jobs flagged CPUJOB_MASK_TABLE. The table stays the caller's
// memory: it may rewrite a row while no job can name that slot (as it refills the slot's record), and must keep it
// alive while the pool runs. Null: no table (those jobs then compute every neuron). Call after cpustage_set_layer
// and before cpustage_start.
int cpustage_set_masks(int layer, const void* table, long long nrec) {
  if (g_pool == nullptr || g_pool->started || layer < 0 || layer >= MAX_LAYERS) return -1;
  Bank& B = g_pool->bank[layer];
  if (table != nullptr && (B.base == nullptr || nrec != B.nrec)) return -2;
  B.masks = static_cast<const uint32_t*>(table);
  return 0;
}

// Starts the threads; returns once every thread has pinned itself. -3: a thread could not be pinned to its core (the
// process's CPU set does not hold core0 .. core0 + threads - 1): nothing runs.
int cpustage_start() {
  if (g_pool == nullptr || g_pool->started || g_pool->seg == nullptr) return -1;
  Pool& P = *g_pool;
  P.stop.store(false);
  P.next0 = cpuseg_seq(ld_acq(P.seg + CPUSEG2_OFF_DOOR)) + 1;
  P.t_seen.store(now_ns());
  P.go.v.store(0);
  P.ready.store(0);
  P.pin_fail.store(0);
  for (int i = 0; i < MAX_THREADS; ++i) P.arrived[i].v.store(0);
  for (int t = 0; t < P.nt; ++t) P.th.emplace_back(worker, &P, t);
  const uint64_t t0 = now_ns();
  while (P.ready.load() < P.nt && now_ns() - t0 < 10000000000ull) {
    struct timespec ts = {0, 100000};
    nanosleep(&ts, nullptr);
  }
  if (P.ready.load() < P.nt || P.pin_fail.load() > 0) {
    P.stop.store(true);
    for (auto& th : P.th) th.join();
    P.th.clear();
    return -3;
  }
  P.started = true;
  st_rel(P.seg + CPUSEG2_OFF_STATE + 8 * ST_RUNNING, 1);
  return 0;
}

// Call with no job in flight (the GPU idle).
void cpustage_stop() {
  if (g_pool == nullptr || !g_pool->started) return;
  Pool& P = *g_pool;
  P.stop.store(true);
  for (auto& t : P.th) t.join();
  P.th.clear();
  P.started = false;
  st_rel(P.seg + CPUSEG2_OFF_STATE + 8 * ST_RUNNING, 0);
}

// The pool's counters (the state block's words, also readable in the segment): out[0 .. n - 1] of running, jobs
// done, abandoned, refused, sum of job ns, picks computed, longest job ns, stale, door resets, on-time jobs done, sum
// of jobs queued behind a taken job, most jobs queued behind one, the sparse jobs' four, then the anytime jobs' (16:
// jobs, prefixes published, jobs taken, records cut, jobs final, sum of ns to the first prefix, sum of ns per published
// record, sum of job ns, sum of distinct candidates, and from 25 the jobs that ended with 0..4 prefixes). Returns the
// number of words written (at most 32).
int cpustage_stats_n(unsigned long long* out, int n) {
  const int m = n < ST_WORDS ? n : ST_WORDS;
  for (int i = 0; i < m; ++i)
    out[i] = g_pool != nullptr && g_pool->seg != nullptr ? ld_rlx(g_pool->seg + CPUSEG2_OFF_STATE + 8 * i) : 0ull;
  return m;
}

// The original call: the first 7 words (running .. longest job ns).
void cpustage_stats(unsigned long long* out) { cpustage_stats_n(out, 7); }

// Bytes of one record in the format in use (cpustage_set_format; hi2-k1 unless set), and of a given format.
long long cpustage_record_bytes() { return g_fmt == FMT_K2 ? REC_BYTES_K2 : REC_BYTES; }
long long cpustage_record_bytes_fmt(int fmt) { return fmt == FMT_K2 ? REC_BYTES_K2 : (fmt == FMT_K1 ? REC_BYTES : -1); }

// Tests and tools: a hi2-k1 record (REC_BYTES at k1) -> the hi2-k2 record (REC_BYTES_K2 at k2); returns the
// exceptions that did not fit (0 = usable). And back: the hi2-k1 record of a hi2-k2 record (returns its status sum).
long cpustage_test_k1_to_k2(const void* k1, void* k2) {
  return k2_encode_record(static_cast<const uint8_t*>(k1), static_cast<uint8_t*>(k2));
}
long cpustage_test_k2_to_k1(const void* k2, void* k1) {
  const uint8_t* s = static_cast<const uint8_t*>(k2);
  uint8_t* d = static_cast<uint8_t*>(k1);
  std::memcpy(d, s, (size_t)(C13 + C2));
  k2_unpack_record(s, d + C13 + C2);
  return k2_status(s);
}

// The segment as this library reads it, for the callers' own constants: bytes, door, state, done, job, job bytes,
// activation slots, their stride, exponent bytes inside a slot, results, result bytes, slots, records per job, rows,
// sizeof(CpuJob2), state words; then the anytime job's: taken words, candidate lists, a list's bytes, prefixes, a
// prefix's bytes, the progress word's offset in a done line, records a job at most, candidates at most,
// sizeof(CpuCand3). Returns the number of values (25; a library without anytime jobs: 16).
int cpustage_layout(long long* out, int n) {
  const long long v[] = {CPUSEG2_BYTES, CPUSEG2_OFF_DOOR, CPUSEG2_OFF_STATE, CPUSEG2_OFF_DONE, CPUSEG2_OFF_JOB,
                         CPUSEG2_JOB_BYTES, CPUSEG2_OFF_X, CPUSEG2_X_STRIDE, (long long)X_OFF_E, CPUSEG2_OFF_RES,
                         CPUSEG2_RES_BYTES, NSLOT, PMAX, MAXT, (long long)sizeof(CpuJob2), ST_WORDS,
                         CPUSEG3_OFF_TAKEN, CPUSEG3_OFF_CAND, CPUSEG3_CAND_BYTES, CPUSEG3_OFF_PREFIX,
                         CPUSEG3_PREFIX_BYTES, CPUSEG3_PROG_OFF, CAPMAX, CMAX, (long long)sizeof(CpuCand3)};
  const int m = (int)(sizeof(v) / sizeof(v[0]));
  for (int i = 0; i < n && i < m; ++i) out[i] = v[i];
  return m;
}

// One job on the calling thread, from float rows: x [T][3584] (the values of the call's bfloat16 rows), w
// [n_pick][8], recs[n_pick] record addresses. out [T][3584]. Optional outputs: xq [T][3584] int8 in natural input
// order and xe [T][112] exponent bytes (what the GB300 kernel would have written, for references).
// masks: null, or uint32 [n_pick][96] neuron masks (cpustage_sparse.h; a pick whose words are all ones still runs the
// sparse path, with the full job's bits); gate_keep: 0 (or 16) = off, 1..15 = the gate-first rule. act_out: null, or
// float [n_pick][8][3072], the activations (after the routing weight, masked ones +0) by the pick's row position;
// work_out: null, or three words: the linear-1 weight-row pairs, the linear-2 K-blocks and the planes of those
// K-blocks the job read (a full record with rows: 3072, 96, 384).
int cpustage_run_single_sparse(const void* const* recs, int n_pick, const float* x, const float* w, int T, float alpha,
                               float beta, unsigned flags, int e_min, float* out, const unsigned* masks,
                               int gate_keep, float* act_out, unsigned* work_out) {
  if (n_pick < 1 || n_pick > PMAX || T < 1 || T > MAXT || !(alpha > 0.0f) || !(beta >= 0.0f)) return -1;
  if (gate_keep < 0 || gate_keep > CPUJOB_UNIT_PAIRS) return -1;
  JobBufs* buf = new JobBufs();
  std::vector<int8_t> xq((size_t)T * H);
  std::vector<uint8_t> xe((size_t)T * KB1);
  for (int t = 0; t < T; ++t)
    quant_row(x + (size_t)t * H, H, e_min, xq.data() + (size_t)t * H, xe.data() + (size_t)t * KB1);
  Job J;
  J.T = T;
  J.P = n_pick;
  J.flags = flags & ~(unsigned)CPUJOB_SPARSE_BITS;
  J.emin = e_min;
  J.situ = make_situ(alpha, beta);
  J.buf = buf;
  J.out = out;
  for (int p = 0; p < n_pick; ++p) {
    J.rec[p] = static_cast<const uint8_t*>(recs[p]);
    for (int t = 0; t < MAXT; ++t) J.w[p][t] = t < T ? w[p * MAXT + t] : 0.0f;
  }
  std::vector<uint8_t> k1s;
  job_format(J, k1s);
  sparse_begin(J);
  if (masks != nullptr)
    for (int p = 0; p < n_pick; ++p) sparse_and(J, p, masks + (size_t)p * MASK_WORDS);
  sparse_end(J, gate_keep);
  prepare(J, xq.data(), xe.data());
  if (act_out != nullptr) {
    std::vector<float> a32((size_t)PMAX * MAXT * 32);
    for (int u = 0; u < L1_BLOCKS; ++u) {
      std::fill(a32.begin(), a32.end(), 0.0f);
      if (J.sparse) l1_block_sparse(J, u, a32.data());
      else l1_block(J, u, a32.data());
      for (int p = 0; p < n_pick; ++p)
        for (int j = 0; j < J.nrow[p]; ++j)
          std::memcpy(act_out + ((size_t)p * MAXT + j) * I + 32 * (size_t)u, a32.data() + ((size_t)p * MAXT + j) * 32,
                      32 * sizeof(float));
    }
    if (J.sparse) l2_pairs_sparse(J, 0, L2_PAIRS);
    else l2_pairs(J, 0, L2_PAIRS);
  } else {
    run_serial(J);
  }
  if (work_out != nullptr) {
    if (J.sparse) {
      uint32_t units, planes;
      sparse_l2_work(J, units, planes);
      work_out[0] = J.l1_pairs;
      work_out[1] = units;
      work_out[2] = planes;
    } else {
      unsigned used = 0;
      for (int p = 0; p < n_pick; ++p) used += J.nrow[p] != 0;
      work_out[0] = used * (unsigned)(R1 / 2);
      work_out[1] = used * (unsigned)KB2;
      work_out[2] = used * (unsigned)(4 * KB2);
    }
  }
  delete buf;
  return 0;
}

int cpustage_run_single(const void* const* recs, int n_pick, const float* x, const float* w, int T, float alpha,
                        float beta, unsigned flags, int e_min, float* out, signed char* xq_out,
                        unsigned char* xe_out) {
  if (n_pick < 1 || n_pick > PMAX || T < 1 || T > MAXT || !(alpha > 0.0f) || !(beta >= 0.0f)) return -1;
  JobBufs* buf = new JobBufs();
  std::vector<int8_t> xq((size_t)T * H);
  std::vector<uint8_t> xe((size_t)T * KB1);
  for (int t = 0; t < T; ++t)
    quant_row(x + (size_t)t * H, H, e_min, xq.data() + (size_t)t * H, xe.data() + (size_t)t * KB1);
  Job J;
  J.T = T;
  J.P = n_pick;
  J.flags = flags;
  J.emin = e_min;
  J.situ = make_situ(alpha, beta);
  J.buf = buf;
  J.out = out;
  for (int p = 0; p < n_pick; ++p) {
    J.rec[p] = static_cast<const uint8_t*>(recs[p]);
    for (int t = 0; t < MAXT; ++t) J.w[p][t] = t < T ? w[p * MAXT + t] : 0.0f;
  }
  std::vector<uint8_t> k1s;
  job_format(J, k1s);
  prepare(J, xq.data(), xe.data());
  run_serial(J);
  if (xq_out != nullptr)
    for (int t = 0; t < T; ++t)
      for (int k = 0; k < H; ++k) xq_out[(size_t)t * H + k] = xq[(size_t)t * H + cpuseg_planar(k)];
  if (xe_out != nullptr) std::memcpy(xe_out, xe.data(), xe.size());
  delete buf;
  return 0;
}

// The GB300's half of a job on the host (tests, an engine without a GPU send): the header of slot seq % NSLOT, the
// quantized rows, then the door. n_pick may exceed the slots' 8 (a job the pool must refuse); only 8 are written.
// Returns the tag.
unsigned long long cpustage_test_post(void* segv, unsigned long long seq, int layer, const int* slots, int n_pick,
                                      const float* x, const float* w, int T, float alpha, float beta, unsigned flags,
                                      int e_min) {
  uint8_t* seg = static_cast<uint8_t*>(segv);
  const int s = (int)(seq % NSLOT);
  CpuJob2 h;
  std::memset(&h, 0, sizeof(h));
  h.tag = cpuseg_tag(seq, (uint32_t)layer, (uint32_t)T);
  h.n_pick = (uint32_t)n_pick;
  h.n_rows = (uint32_t)T;
  h.layer = (uint32_t)layer;
  h.flags = flags;
  h.alpha = alpha;
  h.beta = beta;
  h.e_min = e_min;
  for (int p = 0; p < n_pick && p < PMAX; ++p) {
    h.slot[p] = slots[p];
    for (int t = 0; t < MAXT; ++t) h.w[p][t] = t < T ? w[p * MAXT + t] : 0.0f;
  }
  std::memcpy(seg_job(seg, s), &h, sizeof(h));
  for (int t = 0; t < T && t < MAXT; ++t)
    quant_row(x + (size_t)t * H, H, e_min, reinterpret_cast<int8_t*>(seg_xq(seg, s)) + (size_t)t * H,
              seg_xe(seg, s) + (size_t)t * KB1);
  st_rel(seg + CPUSEG2_OFF_DOOR, h.tag);
  return h.tag;
}

// A sparse job from the host (tests): cpustage_test_post with the sparse fields of cpustage_sparse.h. flags carries the
// CPUJOB_* bits to set; gate_keep goes to the header's `pad` (written as given, also when the flag is off); umasks
// (uint32 [n_pick][3]) and nmasks (uint32 [n_pick][96]) are written when not null, whatever the flags say.
unsigned long long cpustage_test_post_sparse(void* segv, unsigned long long seq, int layer, const int* slots,
                                             int n_pick, const float* x, const float* w, int T, float alpha,
                                             float beta, unsigned flags, int e_min, unsigned gate_keep,
                                             const unsigned* umasks, const unsigned* nmasks) {
  uint8_t* seg = static_cast<uint8_t*>(segv);
  const int s = (int)(seq % NSLOT);
  CpuJob2 h;
  std::memset(&h, 0, sizeof(h));
  h.tag = cpuseg_tag(seq, (uint32_t)layer, (uint32_t)T);
  h.n_pick = (uint32_t)n_pick;
  h.n_rows = (uint32_t)T;
  h.layer = (uint32_t)layer;
  h.flags = flags;
  h.alpha = alpha;
  h.beta = beta;
  h.e_min = e_min;
  h.pad = gate_keep;
  for (int p = 0; p < n_pick && p < PMAX; ++p) {
    h.slot[p] = slots[p];
    for (int t = 0; t < MAXT; ++t) h.w[p][t] = t < T ? w[p * MAXT + t] : 0.0f;
  }
  const int np = n_pick < PMAX ? n_pick : PMAX;
  if (umasks != nullptr && np > 0)
    std::memcpy(seg_job(seg, s) + CPUJOB_OFF_UMASK, umasks, (size_t)np * UMASK_WORDS * sizeof(uint32_t));
  if (nmasks != nullptr && np > 0)
    std::memcpy(seg_xq(seg, s) + CPUSEG2_X_OFF_NMASK, nmasks, (size_t)np * MASK_WORDS * sizeof(uint32_t));
  std::memcpy(seg_job(seg, s), &h, sizeof(h));
  for (int t = 0; t < T && t < MAXT; ++t)
    quant_row(x + (size_t)t * H, H, e_min, reinterpret_cast<int8_t*>(seg_xq(seg, s)) + (size_t)t * H,
              seg_xe(seg, s) + (size_t)t * KB1);
  st_rel(seg + CPUSEG2_OFF_DOOR, h.tag);
  return h.tag;
}

// Spin until the done tag of the tag's slot is `tag` (0) or timeout_ns passed (1). *status = the done status word.
int cpustage_test_wait(void* segv, unsigned long long tag, unsigned long long timeout_ns, unsigned long long* status) {
  uint8_t* seg = static_cast<uint8_t*>(segv);
  uint8_t* done = seg_done(seg, (int)(cpuseg_seq(tag) % NSLOT));
  const uint64_t t0 = now_ns();
  for (;;) {
    if (ld_acq(done) == tag) {
      if (status != nullptr) *status = ld_rlx(done + 8);
      return 0;
    }
    if (now_ns() - t0 > timeout_ns) return 1;
    relax();
  }
}

// The pool's half of one job without a pool (tests of the GB300's landing): rows [T][3584] float32 (null: none) into
// the tag's result slot, the status, then the done tag (release).
void cpustage_test_land(void* segv, unsigned long long tag, const float* rows, int T, unsigned long long status) {
  uint8_t* seg = static_cast<uint8_t*>(segv);
  const int s = (int)(cpuseg_seq(tag) % NSLOT);
  if (rows != nullptr && T > 0) std::memcpy(seg_res(seg, s), rows, (size_t)(T < MAXT ? T : MAXT) * H * sizeof(float));
  st_rlx(seg_done(seg, s) + 8, status);
  st_rel(seg_done(seg, s), tag);
}

// Tests: while on, thread 0 does not read the door (jobs posted meanwhile queue up as if the pool were busy).
void cpustage_test_hold(int on) {
  if (g_pool != nullptr) g_pool->hold.store(on != 0 ? 1 : 0);
}

// An anytime job from the host (tests, host-side engines; the GB300's late_post writes the same): CAND[s] with n
// candidate picks (rows, experts, slots, weights w, in pick order), cap and roww (null: 1 on rows t < T), the header
// (n_pick and flags as given: 0 and CPUJOB_OUT_BF16 | CPUJOB3_ANYTIME for a well-formed job), the quantized rows,
// then the door. n may lie outside 1..128 (a job the pool must refuse): at most 128 picks are written. Returns the tag.
unsigned long long cpustage_test_post_any(void* segv, unsigned long long seq, int layer, int T, const float* x, int n,
                                          int cap, const float* roww, const int* rows, const int* experts,
                                          const int* slots, const float* w, float alpha, float beta, unsigned flags,
                                          int e_min, int n_pick) {
  uint8_t* seg = static_cast<uint8_t*>(segv);
  const int s = (int)(seq % NSLOT);
  CpuCand3 c;
  std::memset(&c, 0, sizeof(c));
  c.n = (uint32_t)n;
  c.cap = (uint32_t)cap;
  for (int t = 0; t < MAXT; ++t) c.roww[t] = roww != nullptr ? roww[t] : (t < T ? 1.0f : 0.0f);
  for (int i = 0; i < n && i < CMAX; ++i) {
    c.c[i].row = (uint8_t)rows[i];
    c.c[i].expert = (uint16_t)experts[i];
    c.c[i].slot = slots[i];
    c.c[i].w = w[i];
  }
  std::memcpy(seg_cand(seg, s), &c, sizeof(c));
  CpuJob2 h;
  std::memset(&h, 0, sizeof(h));
  h.tag = cpuseg_tag(seq, (uint32_t)layer, (uint32_t)T);
  h.n_pick = (uint32_t)n_pick;
  h.n_rows = (uint32_t)T;
  h.layer = (uint32_t)layer;
  h.flags = flags;
  h.alpha = alpha;
  h.beta = beta;
  h.e_min = e_min;
  std::memcpy(seg_job(seg, s), &h, sizeof(h));
  for (int t = 0; t < T && t < MAXT; ++t)
    quant_row(x + (size_t)t * H, H, e_min, reinterpret_cast<int8_t*>(seg_xq(seg, s)) + (size_t)t * H,
              seg_xe(seg, s) + (size_t)t * KB1);
  st_rel(seg + CPUSEG2_OFF_DOOR, h.tag);
  return h.tag;
}

// The taker's half (tests, a host-side engine): TAKEN[seq % NSLOT] = (seq << 8) | k, release.
void cpustage_test_take(void* segv, unsigned long long seq, int k) {
  st_rel(seg_taken(static_cast<uint8_t*>(segv), (int)(seq % NSLOT)), (seq << 8) | (uint64_t)(k & 0xFF));
}

// Tests: thread 0 of the pool waits at a point of the next anytime job that reaches it (where 1: after record k's
// progress word; 2: inside record k, between its two linears) until the pause is changed; (0, 0) = no pause (and lets
// a waiting pool go on). cpustage_test_any_paused: the point thread 0 waits at now (16 where + k), or 0.
void cpustage_test_any_pause(int where, int k) {
  if (g_pool == nullptr) return;
  g_pool->pause_k.store(k, std::memory_order_relaxed);
  g_pool->pause_where.store(where, std::memory_order_release);
}
int cpustage_test_any_paused() { return g_pool != nullptr ? g_pool->paused.load(std::memory_order_acquire) : 0; }

// Tests: the order of the last anytime job the pool parsed in a slot (read it after that job's done tag): the experts
// of its records into experts[0 .. 3], its sequence number into *seq. Returns the number of records.
int cpustage_test_any_order(int slot, int* experts, unsigned long long* seq) {
  if (g_pool == nullptr || slot < 0 || slot >= NSLOT) return -1;
  const Pool& P = *g_pool;
  for (int p = 0; p < P.last_n[slot]; ++p) experts[p] = P.last_e[slot][p];
  if (seq != nullptr) *seq = P.last_seq[slot];
  return P.last_n[slot];
}

}  // extern "C"
