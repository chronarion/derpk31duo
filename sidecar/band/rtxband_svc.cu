// RTX band of derpk31pro: the persistent service kernel. One cooperative launch stays on the RTX and serves the
// mailbox (band_mailbox.h) without the host: calls (the two linears of band_core.cuh), L2 prefetch hints, and the
// repack of an arriving hi2 record into its store slot.
//
//   CTA 0, the poller: warp 0 reads the doorbell line of the mailbox over PCIe in a loop (one turn = 1.0 us). On a
//     call's tag the whole CTA copies the request slot (work list, T rows) to device memory, publishes an item in a
//     small ring of device memory and waits for the call's completion word; then it polls again. Hints and repack
//     requests are items too. A work list that names a slot outside the store is refused (error bit, no rows).
//   CTAs 1..G-1, the workers: thread 0 spins on the ring's head word (device memory), the others wait at a barrier.
//     For a call every worker walks its share of the units: linear-1 unit u of the call (expert u / 48, part u % 48)
//     belongs to worker u mod Wk, linear-2 unit v (expert v / 28, part v % 28) to worker Wk - 1 - (v mod Wk), so
//     workers without linear-1 work start on linear 2 at once. Units wait on each other only through the counters of
//     band_core.cuh (an expert's linear 2 for its linear 1, the last expert's sum for the others' partial rows), and
//     a worker's list is ordered so that no wait can be circular.
//     The units that finish the sum store their part of the T result rows straight into the mailbox, as whole
//     128 B lines (band_core.cuh: scattered 4 B stores of the same rows reach the host up to 20 us later); the last
//     of them publishes the done tag (system-scope release) and the completion word for the poller.
//   Nothing in a call depends on the grid size or on timing: results are bit-identical to the launched kernels.
//
// A kernel that never ends never gets its L1 flushed, so every global load of data that changes between calls goes
// around L1 (band_core.cuh, SVC = true) and host memory is read with volatile loads.
// K31_BAND_PIPE=1 (SvcParams.pipe): calls overlap. The poller does not wait for a call it has released: it takes the
// next one (several conversations send theirs together) while the workers still compute, and a worker that has done its
// share of a call goes on with the next call's. Everything a call writes (its input, its experts' activations, partial
// rows and counters) is therefore one of NSLOT sets, by mailbox slot, and its work list one of RING, by item. Every worker
// walks the calls in the same order and within a call as before, so no wait is circular; a call's rows are the same bits.
// Hints, repacks and leaving wait until no call is running.
// K31_BAND_AHEAD=N (SvcParams.ahead): while the RTX idles between two layers' calls, it reads up to N records (at most 16)
// into L2 that the next layer's last calls used: the last step's, the heaviest of each call first, then the ones
// before. Only an L2 prefetch, as a hint is: it cannot change a result, and a call or a hint of the sender's ends it.
// A hint comes as a list and its tag (DOOR_HINT), or whole in the doorbell line (DOOR_HINT2), which the poller reads anyway.
// The state words count the experts of the calls that had such a list, and how many of them were on it.
// K31_BAND_AHEAD_MODE (SvcParams.ahead_mode, with K31_BAND_AHEAD > 0; round 24 item 4(a)): 0 is the list above. 1 scores
// the slots of the layer's last ahead_depth calls (at most 8) by recency, 1024 x g^k for the call k steps back (g =
// ahead_decay / 1024), and takes the best; 2 adds the followers of the last call's slots (the layer before), a table the
// poller learns from its own calls (band_ahead.h: per slot 8 words of next-layer slot and count, updated beside a call
// that follows a call of the layer before; a slot's words are dropped when it gets a new record). band_ahead.h holds
// the reference of both lists; the poller computes them with all its threads, and keeps the last 64 lists in the
// control block for the GPU test. Still only an L2 prefetch.
// Every wait is bounded; a wait that gives up sets the error word in the mailbox and the kernel leaves.
// The launcher keeps the kernel on its own non-blocking stream; after an idle limit the kernel leaves by itself and
// the host relaunches it when a call is pending (an idle RTX should not spin).
// A repack occupies every worker for ~15 us, so it starts right after a call has ended (the next call is a layer
// away then) or when no call has ended for a while; a call that is pending always goes first.
#include "band_core.cuh"
#include "band_mailbox.h"
#include "band_ahead.h"

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <thread>

namespace {
using namespace band;
using namespace bandmb;

// An idle worker looks at the ring's head once per BAND_SVC_IDLE_NS (0 = as fast as it can).
#ifndef BAND_SVC_IDLE_NS
#define BAND_SVC_IDLE_NS 0
#endif

constexpr int RING = 8;
constexpr int ITEM_CALL = 1, ITEM_HINT = 2, ITEM_RANGE = 3, ITEM_PACK = 4, ITEM_EXIT = 5;
constexpr int ACT_AHEAD = 6;           // (the poller's own: it makes a hint of the next layer's last calls)
constexpr int ACT_ROWS = 7;            // (the poller's own, K31_BAND_ROWS_EARLY: a call's rows into its slot's input before its tag)
constexpr int HINT_ISSUERS = 8;        // workers whose thread 0 issues prefetch pieces (more lose pieces)
constexpr int HINT_BURST = 4;          // pieces between two looks for something newer (a look is a round trip to the
                                       // memory: at one piece a look the 8 issuers ask for 0.8 TB/s)

struct Item {                          // 64 B, written by the poller before it publishes the generation
  int kind;
  int mslot;                           // call: mailbox slot
  unsigned long long tag;              // call: its tag
  int a, b, c, pad;                    // call: rows; hint: count; range: landing; pack: landing, store slot, base
  unsigned long long t_seen, t_rel;    // RTX timer: tag seen, item released
  unsigned long long pad2[2];
};
static_assert(sizeof(Item) == 64, "item size");

struct Ctl {                           // device memory, zero at every launch
  unsigned long long head;             // generation of the newest item (poller: release, workers: acquire)
  unsigned long long pad0[15];
  Item items[RING];
  int fin;                             // units of the running call that have stored their result rows
  int fin_gen;                         // generation of the last call whose done tag is out
  int phase;                           // workers that finished the running repack phase
  int err;
  int range[2];                        // scale range of the record being repacked (as band_scale_range)
  int pad1[2];
  unsigned long long pad5;
  int pad3[22];
  int pad4[64];
  BandCall pad6;
  int hint[4 + HINT_MAX];              // count, slots (80 B copied from the mailbox)
  int pad2[12];
  // per mailbox slot: one call each (fin, fin_gen and sync of the running call were single words above)
  int s_fin[NSLOT];                    // units of the slot's call that have stored their result rows
  int s_done[NSLOT];                   // generation of the slot's last call whose done tag is out
  unsigned long long s_work[NSLOT];    // RTX timer: worker 0 starts on the slot's call
  int s_sync[NSLOT][64];               // the linears' counters (band_core.cuh)
  BandCall calls[RING];                // the work list of item g (a call) at g % RING
  int pad7[8];
  int last[128][4][MAXE];              // per layer: the store slots of its last four calls, at (calls seen) % 4
  // K31_BAND_AHEAD_MODE >= 1: per layer the slots of its last AH_DEPTH calls, at (calls seen) % AH_DEPTH; the last 64
  // lists made (layer, count, slots), at ahlog_n % 64
  int hist[128][bandah::AH_DEPTH][MAXE];
  int ahlog_n;
  int pad9[3];
  int ahlog[64][2 + HINT_MAX];
};
static_assert(SYNC_WORDS <= 64, "counters");
static_assert(sizeof(Ctl) % 16 == 0, "ctl size");
static_assert(bandah::AH_MAXE == MAXE && bandah::AH_DEPTH == 8, "band_ahead.h's sizes");

struct SvcParams {
  uint8_t* seg;                        // the mailbox as this device sees it
  uint8_t* store;                      // band records by slot
  uint8_t* sbase;                      // lowest scale code by slot
  uint8_t* xf;                         // the running call's input in fragment order (XF_BYTES)
  uint8_t* aq;                         // [MAXE][AQ_BYTES]
  float* ypart;                        // [MAXE - 1][MAXT][H]
  Ctl* ctl;
  const uint8_t* landing;              // [n][HI2_BYTES]: hi2 records waiting for their repack
  unsigned long long idle_limit_ns;    // leave after this long without an item (0 = never)
  unsigned long long wait_limit_ns;    // a wait of the poller that takes longer is an error
  long long n_slots;                   // slots of the store: a work list that names another one is refused
  unsigned long long repack_after_ns;  // a repack starts within this long after a call's end (the next call is
  unsigned long long repack_idle_ns;   // then a layer away), or once no call has ended for this long
  unsigned long long pipe;             // calls overlap (K31_BAND_PIPE)
  unsigned long long ahead;            // records read ahead for the next layer (K31_BAND_AHEAD; 0: none)
  unsigned long long hint_issuers, hint_burst;           // 0: HINT_ISSUERS, HINT_BURST
  unsigned long long ahead_mode;       // K31_BAND_AHEAD_MODE: 0 today's list, 1 by score, 2 + the learned followers
  unsigned long long ahead_depth;      // calls of history a layer for modes 1 and 2 (1 .. 8; 0: 8)
  unsigned long long ahead_decay;      // g x 1024 (0: 614, g = 0.6)
  uint32_t* fol;                       // mode 2: [n_slots][AH_FOL] follower words, and
  uint32_t* foln;                      //   [n_slots] the times each slot was learned from
  unsigned long long rows_early;       // K31_BAND_ROWS_EARLY (1.10 item M3): copy a call's rows when DOOR_ROWS announces them
};

// A worker's shared memory beyond the linears' work area: its copy of the work list, the item, the hint's slot
// list, and the buffer pointers of the running call. They are read where they are used: nothing of them has to stay
// in registers across a tile's GEMM (the service must fit three CTAs per SM without spilling in that loop).
constexpr int SVC_CALL_OFF = SMEM_BYTES;
constexpr int SVC_ITEM_OFF = SVC_CALL_OFF + (int)sizeof(BandCall);
constexpr int SVC_HINT_OFF = SVC_ITEM_OFF + 64;
constexpr int SVC_BUFS_OFF = SVC_HINT_OFF + 80;
constexpr int SVC_SMEM = SVC_BUFS_OFF + 64;
static_assert(SVC_SMEM % 16 == 0 && sizeof(Bufs) <= 64, "shared memory layout");

__device__ __forceinline__ void put_item(Ctl* C, unsigned gen, int kind, int mslot, unsigned long long tag, int a, int b,
                                         int c, unsigned long long t_seen) {
  Item* it = &C->items[gen % RING];
  it->kind = kind; it->mslot = mslot; it->tag = tag; it->a = a; it->b = b; it->c = c;
  it->t_seen = t_seen; it->t_rel = globaltimer();
  __threadfence();
  st_release_gpu_u64(&C->head, gen);
}

// thread 0 of the poller: wait until *word == want; false after the limit
__device__ __forceinline__ bool poller_wait(const int* word, int want, unsigned long long limit) {
  const unsigned long long t0 = globaltimer();
  for (unsigned n = 1;; n++) {
    if ((int)ld_acquire_gpu_u32(word) == want) return true;
    if ((n & 255) == 0 && limit != 0 && globaltimer() - t0 > limit) return false;
  }
}

// K31_BAND_ROWS_EARLY (1.10 item M3): a call's T rows (the rest of MAXT zero) from its request slot rq into its slot's
// input xf in the step records' order, with every thread of the poller: the loads and stores of the call's copy in
// poller() below, without the work list (every load issued before any is used: one PCIe round trip)
__device__ __forceinline__ void rows_into(const uint8_t* rq, uint8_t* xf, int T) {
  constexpr int PER = MAXT * KQ1 * 8 / THREADS;
  const int tid = threadIdx.x;
  uint4 v[PER];
  uint32_t sc = 0u;
  const int sg = tid / KQ1, skq = tid % KQ1;           // this thread's scale code: token sg, step skq
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int idx = tid + j * THREADS, g = idx / (KQ1 * 8), r = idx % (KQ1 * 8);
    v[j] = make_uint4(0, 0, 0, 0);
    if (g < T) v[j] = ld_volatile_u4(rq + REQ_ROWS + g * ROW_IN + r * 16);
  }
  if (sg < T && sg < MAXT) sc = ld_volatile_u32(rq + REQ_ROWS + sg * ROW_IN + H + 4 * skq);
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int idx = tid + j * THREADS, g = idx / (KQ1 * 8), r = idx % (KQ1 * 8);
    *reinterpret_cast<uint4*>(xf + (r >> 3) * BREC + g * 128 + (r & 7) * 16) = v[j];
  }
  if (sg < MAXT) *reinterpret_cast<uint32_t*>(xf + skq * BREC + 1024 + 4 * sg) = sc;
}

// ---------------------------------------------------------------------------------------------------------------
// CTA 0
// ---------------------------------------------------------------------------------------------------------------
struct PState {
  int act, n_exp;
  unsigned long long word, t_seen, turns, idle_ns;
  int bad;                             // the work list names a slot outside the store
  unsigned gen;                        // the last item's generation
  int pub[NSLOT];                      // per mailbox slot: the generation of the last call released
  unsigned long long last_seq, calls;  // pipe: the last call taken, and how many
  // ahead: the layer of the last call, the first layer seen, the layer whose list is out, its list
  int la_prev, la_first, la_layer, la_n;
  __align__(16) int la_list[HINT_MAX]; // (these three are read and written 16 bytes at a time)
  __align__(16) int la_now[MAXE];      // the call's slots
  unsigned long long la_hits, la_all;
  unsigned char la_seen[128], la_run[128], la_cnt[128][4];   // per layer: calls seen (mod 256, 0 = none yet: then 4),
  __align__(16) int la_buf[4 * MAXE];                        // calls in its last run, experts of its last four calls
  int slot[3 * HINT2_WORDS];           // a hint of the doorbell line: its slots (-1: none)
  unsigned long long rows_tag[NSLOT];   // K31_BAND_ROWS_EARLY: per slot, the tag of the announced rows its input holds (0:
  unsigned rows_fwd[NSLOT];            // none) and the announcement's forward bits; rows_fwd_new: the look's to ACT_ROWS
  unsigned rows_fwd_new;
  int rows_ok;                         // the call's work list carries that announcement's key (its rows need no copy)
  // K31_BAND_AHEAD_MODE >= 1 (band_ahead.h): per layer the calls seen (mod 256, 248 after 255; 0 = none yet) and the
  // experts of its last AH_DEPTH calls; the last call's slots (fl_*: the keys of mode 2's followers and the previous
  // call of its learning); the candidates of a list, their weights and keys; the recency weights
  unsigned char h_seen[128], h_cnt[128][bandah::AH_DEPTH];
  __align__(16) int fl_slots[MAXE];
  int fl_n, fl_layer, fl_do, ah_m;
  int ah_w[bandah::AH_DEPTH];
  unsigned long long ah_hmax, ah_fmax;
  __align__(16) int c_slot[bandah::AH_CAND];
  int c_wt[bandah::AH_CAND], c_hs[bandah::AH_CAND], c_fs[bandah::AH_CAND];
  long long c_key[bandah::AH_CAND];
};
static_assert(sizeof(PState) <= SVC_SMEM, "the poller's shared memory");

// K31_BAND_AHEAD_MODE 1 and 2: layer L's list by score, with every thread of the poller (band_ahead.h's ah_list, the
// same lists): candidate i (i < AH_DEPTH x MAXE: the call k = i / MAXE steps back, rank i % MAXE; then mode 2's
// followers of the last call's slots, AH_FOL each) -> whether it is its slot's first place, its history and follower
// sums -> its key -> its rank among the keys; the `most` best go into ps->la_list, best first, ps->ah_m = how many keys.
__device__ __forceinline__ void ahead_scored(const SvcParams& p, Ctl* C, PState* ps, int L, int most) {
  using namespace bandah;
  const int tid = threadIdx.x;
  const int mode = (int)p.ahead_mode;
  const int seen = ps->h_seen[L];
  const int have = seen < AH_DEPTH ? seen : AH_DEPTH;
  const int depth = p.ahead_depth >= 1 && p.ahead_depth <= (unsigned long long)AH_DEPTH ? (int)p.ahead_depth : AH_DEPTH;
  const int kmax = have < depth ? have : depth;
  if (tid == 0) { ps->ah_hmax = 0ull; ps->ah_fmax = 0ull; ps->ah_m = 0; }
  for (int i = tid; i < AH_CAND; i += THREADS) {
    int s = -1, w = 0;
    if (i < AH_DEPTH * MAXE) {
      const int k = i / MAXE, r = i % MAXE;
      if (k < kmax) {
        const int at = (seen - 1 - k) & (AH_DEPTH - 1);
        if (r < ps->h_cnt[L][at]) {
          s = (int)ld_u32<true>(reinterpret_cast<const uint8_t*>(&C->hist[L][at][r]));
          w = ps->ah_w[k];
        }
      }
    } else if (mode == 2 && p.fol != nullptr) {
      const int a = (i - AH_DEPTH * MAXE) / AH_FOL, j = (i - AH_DEPTH * MAXE) % AH_FOL;
      if (a < ps->fl_n) {
        const int f = ps->fl_slots[a];
        const uint32_t v = ld_u32<true>(reinterpret_cast<const uint8_t*>(p.fol + (long long)f * AH_FOL + j));
        const uint32_t n = ld_u32<true>(reinterpret_cast<const uint8_t*>(p.foln + f));
        if (v != 0u && n != 0u) { s = (int)(v & 0xFFFFu) - 1; w = (int)(((v >> 16) * 1024u) / n); }
      }
    }
    ps->c_slot[i] = s;
    ps->c_wt[i] = w;
  }
  __syncthreads();
  for (int i = tid; i < AH_CAND; i += THREADS) {     // first place and sums: every candidate against all (broadcast)
    const int s = ps->c_slot[i];
    int hs = 0, fs = 0;
    bool first = s >= 0;
    if (s >= 0) {
      for (int j = 0; j < AH_CAND; j++) {
        if (ps->c_slot[j] != s) continue;
        if (j < i) first = false;
        if (j < AH_DEPTH * MAXE) hs += ps->c_wt[j]; else fs += ps->c_wt[j];
      }
    }
    ps->c_hs[i] = first ? hs : -1;
    ps->c_fs[i] = fs;
    if (first) {
      atomicMax(&ps->ah_hmax, (unsigned long long)hs);
      atomicMax(&ps->ah_fmax, (unsigned long long)fs);
    }
  }
  __syncthreads();
  for (int i = tid; i < AH_CAND; i += THREADS) {
    long long key = -1;
    const long long hs = ps->c_hs[i], fs = ps->c_fs[i];
    if (hs >= 0) {
      const long long hm = (long long)ps->ah_hmax, fm = (long long)ps->ah_fmax;
      const long long s = mode == 2 && fm > 0 ? (hm > 0 ? hs * 1024 / hm : 0) + fs * 1024 / fm : hs;
      if (s > 0) key = (s << 9) | (long long)(511 - i);
    }
    ps->c_key[i] = key;
    if (key >= 0) atomicAdd(&ps->ah_m, 1);
  }
  __syncthreads();
  for (int i = tid; i < AH_CAND; i += THREADS) {     // a key's rank: how many keys are larger (keys are distinct)
    const long long key = ps->c_key[i];
    if (key < 0) continue;
    int rank = 0;
    for (int j = 0; j < AH_CAND; j++) rank += ps->c_key[j] > key;
    if (rank < most) ps->la_list[rank] = ps->c_slot[i];
  }
  __syncthreads();
}

// K31_BAND_AHEAD_MODE 2: learning beside a call of layer L whose call before was of layer L - 1 (band_ahead.h's
// ah_learn, the same words): a source slot of the call before per warp, its AH_FOL words in lanes 0 .. AH_FOL - 1, this
// call's slots in order.
__device__ __forceinline__ void ahead_learn(const SvcParams& p, PState* ps, const int* cur, int n_cur) {
  using namespace bandah;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int a = warp; a < ps->fl_n; a += W) {
    const int f = ps->fl_slots[a];
    uint32_t* wv = p.fol + (long long)f * AH_FOL;
    uint32_t v = lane < AH_FOL ? ld_u32<true>(reinterpret_cast<const uint8_t*>(wv + lane)) : 0u;
    for (int b = 0; b < n_cur; b++) {
      const uint32_t tag = (uint32_t)(cur[b] + 1) & 0xFFFFu;
      const unsigned hit = __ballot_sync(0xffffffffu, lane < AH_FOL && v != 0u && (v & 0xFFFFu) == tag);
      if (hit != 0u) {
        if (lane == __ffs(hit) - 1 && (v >> 16) < 0xFFFFu) v += 1u << 16;
      } else {                                   // the first word with the smallest count takes the slot
        uint32_t k = lane < AH_FOL ? ((v >> 16) << 8) | (uint32_t)lane : 0xFFFFFFFFu;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) k = min(k, __shfl_xor_sync(0xffffffffu, k, o));
        if (lane == (int)(k & 0xFFu)) v = (((v >> 16) + 1u) << 16) | tag;
      }
    }
    uint32_t n = 0u;
    if (lane == 0) n = ld_u32<true>(reinterpret_cast<const uint8_t*>(p.foln + f)) + 1u;
    n = __shfl_sync(0xffffffffu, n, 0);
    if (n >= AH_AGE) {
      const uint32_t c = (v >> 16) >> 1;
      v = c == 0u ? 0u : (c << 16) | (v & 0xFFFFu);
      n >>= 1;
    }
    if (lane < AH_FOL) wv[lane] = v;
    if (lane == 0) p.foln[f] = n;
  }
}

__device__ __forceinline__ void poller(const SvcParams& p, uint8_t* smem) {
  Ctl* C = p.ctl;
  PState* ps = reinterpret_cast<PState*>(smem);
  const int tid = threadIdx.x, lane = tid & 31;
  const int Wk = gridDim.x - 1;
  uint8_t* door = p.seg + OFF_DOOR;
  uint8_t* state = p.seg + OFF_STATE;
  unsigned long long next_seq = 0, hint_seen = 0, rep_seen = 0, calls = 0, hints = 0, turns = 0, idle_ns = 0;
  unsigned hint2_seen = 0;             // warp 0: the sequence of the last hint of the doorbell line
  unsigned long long rows_seen = 0;    // warp 0, K31_BAND_ROWS_EARLY: the last DOOR_ROWS word acted on
  unsigned long long t_done = 0;       // warp 0: when the last call ended
  unsigned long long t_pub = 0;        // warp 0, pipe: when the last call was released
  bool was_busy = false;               // warp 0, pipe: calls were running at the last look
  bool ahead = false;                  // warp 0: a call has ended since the last list for the next layer
  unsigned gen = 0;
  if (tid == 0) {
    ps->gen = 0; ps->last_seq = 0; ps->calls = 0;
    ps->la_prev = ps->la_layer = -1; ps->la_first = 128; ps->la_n = 0; ps->la_hits = ps->la_all = 0;
    for (int i = 0; i < 128; i++) {
      ps->la_seen[i] = ps->la_run[i] = 0;
#pragma unroll
      for (int k = 0; k < 4; k++) ps->la_cnt[i][k] = 0;
    }
#pragma unroll
    for (int s = 0; s < NSLOT; s++) ps->pub[s] = 0;
    for (int s = 0; s < NSLOT; s++) ps->rows_tag[s] = 0ull;
    if (p.ahead_mode != 0) {           // (K31_BAND_AHEAD_MODE: the follower table outlives a launch; nothing else does)
      for (int i = 0; i < 128; i++) {
        ps->h_seen[i] = 0;
        for (int k = 0; k < bandah::AH_DEPTH; k++) ps->h_cnt[i][k] = 0;
      }
      ps->fl_n = 0; ps->fl_layer = -1; ps->fl_do = 0; ps->ah_m = 0;
      bandah::ah_weights(p.ahead_decay ? (int)p.ahead_decay : 614, ps->ah_w);
    }
  }
  __syncthreads();
  if (tid < 32) {                      // where the previous launch stopped; requests older than this launch's start
    unsigned long long a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0;
    if (lane == 0) {
      a = ld_acquire_sys_u64(state + STATE_SERVED); b = ld_acquire_sys_u64(door + DOOR_HINT);
      c = ld_acquire_sys_u64(door + DOOR_REPACK); d = ld_acquire_sys_u64(state + STATE_CALLS);
      e = ld_acquire_sys_u64(state + STATE_HINTS); f = ld_acquire_sys_u64(door + DOOR_HINT2);
      g = p.rows_early ? ld_acquire_sys_u64(door + DOOR_ROWS) : 0ull;
    }
    rows_seen = __shfl_sync(0xffffffffu, g, 0);
    next_seq = __shfl_sync(0xffffffffu, a, 0) + 1; hint_seen = __shfl_sync(0xffffffffu, b, 0);
    rep_seen = __shfl_sync(0xffffffffu, c, 0); calls = __shfl_sync(0xffffffffu, d, 0);
    hints = __shfl_sync(0xffffffffu, e, 0); hint2_seen = (unsigned)(__shfl_sync(0xffffffffu, f, 0) >> 48);
  }
  for (;;) {
    if (tid < 32) {                    // warp 0: the doorbell line, one PCIe read per turn
      const unsigned long long idle0 = __shfl_sync(0xffffffffu, globaltimer(), 0);
      int act = 0;
      unsigned long long word = 0, w = 0;
      unsigned n = 1, rfwd = 0;        // (rfwd: ACT_ROWS's forward bits)
      for (;; n++) {
        constexpr int LB = 8 + HINT2_WORDS;              // (lanes 8 .. LB - 1: the words of a hint in the doorbell line)
        static_assert(DOOR_HINT2 == 64 && LB + NSLOT <= 32, "the poller's lanes");
        w = 0ull;
        bool mine = false;             // pipe: this lane's mailbox slot has a call running
        if (lane < LB) w = ld_acquire_sys_u64(door + 8 * lane);
        else if (p.pipe && lane < LB + NSLOT) mine = (int)ld_acquire_gpu_u32(&C->s_done[lane - LB]) != ps->pub[lane - LB];
        else if (lane == 31 && p.rows_early) w = ld_acquire_sys_u64(door + DOOR_ROWS);   // (K31_BAND_ROWS_EARLY)
        const bool busy = p.pipe && __any_sync(0xffffffffu, mine);
        if (was_busy && !busy) {       // pipe: every call taken is done
          t_done = __shfl_sync(0xffffffffu, globaltimer(), 0);
          if (lane == 0) {
            st_relaxed_sys_u64(state + STATE_SERVED, ps->last_seq);
            st_relaxed_sys_u64(state + STATE_CALLS, ps->calls);
          }
        }
        was_busy = busy;
        const unsigned long long ctrl = __shfl_sync(0xffffffffu, w, 0);
        unsigned long long req = 0;    // the oldest call not served yet: normally the only one, and seq = next_seq
#pragma unroll
        for (int s = 1; s <= NSLOT; s++) {
          const unsigned long long r = __shfl_sync(0xffffffffu, w, s);
          if (tag_seq(r) >= next_seq && (req == 0 || r < req)) req = r;
        }
        const unsigned long long hint = __shfl_sync(0xffffffffu, w, (int)(DOOR_HINT / 8)), rep = __shfl_sync(0xffffffffu, w, (int)(DOOR_REPACK / 8));
        if (ctrl != 0 && !busy) { act = ITEM_EXIT; break; }
        if (req != 0) { act = ITEM_CALL; word = req; break; }
        const unsigned long long rows = __shfl_sync(0xffffffffu, w, 31);     // (0 without K31_BAND_ROWS_EARLY)
        if (rows != rows_seen) {        // a call's rows announced: into its slot's input now, unless that slot's last call
          const unsigned long long rt = rows & ROWS_TAG_MASK;       // still runs (pipe: then at a later turn)
          unsigned long long fs = (next_seq & ~0xFFFFFFFFull) | tag_seq(rt);   // its seq: the word has the low 32 bits,
          if (fs + 0x80000000ull < next_seq) fs += 0x100000000ull;             // the rest are next_seq's (or one more)
          const int rs = (int)(fs % NSLOT);
          const bool rbusy = __shfl_sync(0xffffffffu, mine ? 1 : 0, LB + rs) != 0;
          if (!rbusy) {
            rows_seen = rows;
            const unsigned T_ = tag_rows(rt);
            if (fs >= next_seq && T_ >= 1 && T_ <= (unsigned)MAXT) {
              act = ACT_ROWS; word = (fs << 16) | (rt & 0xFFFFull); rfwd = (unsigned)(rows >> 48); break;   // (the tag)
            }
          }
        }
        if (busy) {
          if ((n & 255) == 0 && p.wait_limit_ns != 0 &&
              __shfl_sync(0xffffffffu, globaltimer(), 0) - t_pub > p.wait_limit_ns) {        // a call never ends
            if (lane == 0) st_release_sys_u64(state + STATE_ERROR, (1ull << 32) | ps->gen);
            if (lane >= LB && lane < LB + NSLOT) ps->pub[lane - LB] = (int)ld_acquire_gpu_u32(&C->s_done[lane - LB]);
          }
          continue;
        }
        if (rep != rep_seen) {         // a record waits for its repack: right after a call, or when calls are rare
          const unsigned long long since = __shfl_sync(0xffffffffu, globaltimer(), 0) - t_done;
          if (since <= p.repack_after_ns || since >= p.repack_idle_ns) { act = ITEM_PACK; word = rep; rep_seen = rep; break; }
        }
        if (hint != hint_seen) { act = ITEM_HINT; word = hint; hint_seen = hint; ahead = false; break; }
        const unsigned h2 = (unsigned)(__shfl_sync(0xffffffffu, w, 8) >> 48);      // a hint in the doorbell line, once all
        if (h2 != hint2_seen && __all_sync(0xffffffffu, lane < 8 || lane >= LB || (unsigned)(w >> 48) == h2)) {    // its
          act = ITEM_HINT; hint2_seen = h2; ahead = false; break;                  // words are there (word 0)
        }
        if (ahead) { act = ACT_AHEAD; ahead = false; break; }
        if ((n & 63) == 0 && p.idle_limit_ns != 0) {
          const unsigned long long now = __shfl_sync(0xffffffffu, globaltimer(), 0);
          if (now - idle0 > p.idle_limit_ns) { act = ITEM_EXIT; break; }
        }
      }
      if (lane == 0) {
        const unsigned long long now = globaltimer();
        ps->act = act; ps->word = word; ps->t_seen = now; ps->n_exp = 1; ps->bad = 0; ps->gen = gen;
        ps->rows_fwd_new = rfwd;
        ps->turns = n; ps->idle_ns = now - idle0;
      }
      if (act == ITEM_HINT && lane >= 8 && lane < 8 + HINT2_WORDS) {
#pragma unroll
        for (int j = 0; j < 3; j++) ps->slot[3 * (lane - 8) + j] = (int)(w >> (16 * j) & 0xFFFFu) - 1;
      }
    }
    __syncthreads();
    const int act = ps->act;
    const unsigned long long word = ps->word;
    if (act == ITEM_EXIT) {
      if (tid == 0) {
        put_item(C, ++gen, ITEM_EXIT, 0, 0, 0, 0, 0, 0);
        st_release_sys_u64(state + STATE_RUNNING, 0);
      }
      return;
    }
    if (act == ACT_ROWS) {             // K31_BAND_ROWS_EARLY: the announced call's rows into its slot's input now; its
      const int T = (int)tag_rows(word), ms = (int)(tag_seq(word) % NSLOT);    // tag (word) will find them there
      rows_into(p.seg + OFF_REQ + (unsigned long long)ms * REQ_BYTES, p.xf + (unsigned long long)ms * XF_BYTES, T);
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        ps->rows_tag[ms] = word;
        ps->rows_fwd[ms] = ps->rows_fwd_new;
      }
      __syncthreads();
      continue;
    }
    if (act == ITEM_CALL) {
      const int T = (int)tag_rows(word), ms = (int)(tag_seq(word) % NSLOT);
      const uint8_t* rq = p.seg + OFF_REQ + (unsigned long long)ms * REQ_BYTES;
      uint8_t* res = p.seg + OFF_RES + (unsigned long long)ms * RES_BYTES;
      if (p.pipe) {                    // the slot's last call must be over before its buffers are used again
        if (tid == 0 && !poller_wait(&C->s_done[ms], ps->pub[ms], p.wait_limit_ns))
          st_release_sys_u64(state + STATE_ERROR, (1ull << 32) | gen);
        __syncthreads();
      }
      BandCall* list = &C->calls[(ps->gen + 1) % RING];                            // (the item this call will be)
      const int layer = (int)tag_layer(word) & 127;
      int* keep = p.ahead ? C->last[layer][ps->la_seen[layer] & 3] : nullptr;      // (ahead: the layer's calls)
      int* keep8 = p.ahead && p.ahead_mode ? C->hist[layer][ps->h_seen[layer] & (bandah::AH_DEPTH - 1)] : nullptr;
      uint8_t* xf = p.xf + (unsigned long long)ms * XF_BYTES;
      // K31_BAND_ROWS_EARLY: this call's rows were announced and copied before its tag (ACT_ROWS): the work list alone
      const bool pre = p.rows_early && ps->rows_tag[ms] == word;
      {                                // the request in one PCIe round trip: every load is issued before any is used
        constexpr int PER = MAXT * KQ1 * 8 / THREADS;
        static_assert(PER * THREADS == MAXT * KQ1 * 8 && MAXT * KQ1 <= THREADS && CALL_BYTES / 16 <= THREADS,
                      "the request copy's shares");
        uint4 w = make_uint4(0, 0, 0, 0), v[PER];
        uint32_t sc = 0u;
        const int sg = tid / KQ1, skq = tid % KQ1;       // this thread's scale code: token sg, step skq
        if (tid < CALL_BYTES / 16) w = ld_volatile_u4(rq + REQ_CALL + 16 * tid);       // the work list
        if (!pre) {
#pragma unroll
          for (int j = 0; j < PER; j++) {                // the rows
            const int idx = tid + j * THREADS, g = idx / (KQ1 * 8), r = idx % (KQ1 * 8);
            v[j] = make_uint4(0, 0, 0, 0);
            if (g < T) v[j] = ld_volatile_u4(rq + REQ_ROWS + g * ROW_IN + r * 16);
          }
          if (sg < T && sg < MAXT) sc = ld_volatile_u32(rq + REQ_ROWS + sg * ROW_IN + H + 4 * skq);
        }
        if (tid < CALL_BYTES / 16) {
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(list) + 16 * tid) = w;
          if (tid == 0) ps->n_exp = (int)w.x;
          if (tid == 1 && pre)                           // (ints 4 .. 7: pad0 carries the announcement's key)
            ps->rows_ok = (int)w.z == rows_key(ps->rows_fwd[ms]) ? 1 : 0;
          if (tid >= 2 && tid < 2 + MAXE / 4) {          // its slots (ints 8 .. 8 + MAXE): all inside the store,
            const unsigned long long ns = (unsigned long long)p.n_slots;     // whether the call uses them or not
            if (w.x >= ns || w.y >= ns || w.z >= ns || w.w >= ns) ps->bad = 1;
            if (keep != nullptr) {
              reinterpret_cast<uint4*>(keep)[tid - 2] = w;
              reinterpret_cast<uint4*>(ps->la_now)[tid - 2] = w;
            }
            if (keep8 != nullptr) reinterpret_cast<uint4*>(keep8)[tid - 2] = w;
          }
        }
        if (!pre) {
#pragma unroll
          for (int j = 0; j < PER; j++) {                // token g's 128 B of step kq -> lanes 4g .. 4g + 3 of the
            const int idx = tid + j * THREADS, g = idx / (KQ1 * 8), r = idx % (KQ1 * 8);     // step record
            *reinterpret_cast<uint4*>(xf + (r >> 3) * BREC + g * 128 + (r & 7) * 16) = v[j];
          }
          if (sg < MAXT) *reinterpret_cast<uint32_t*>(xf + skq * BREC + 1024 + 4 * sg) = sc;
        }
      }
      if (pre) {                       // the rows copied were another call's (a call that sent nothing left its seq and
        __syncthreads();               // its announcement to this one: the forward key tells): this call's now
        if (!ps->rows_ok) rows_into(rq, xf, T);
      }
      if (tid == 0) ps->rows_tag[ms] = 0ull;            // (the slot's input is this call's from here on)
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        calls++;
        turns += ps->turns; idle_ns += ps->idle_ns;
        st_relaxed_sys_u64(state + STATE_POLL_TURNS, turns);
        st_relaxed_sys_u64(state + STATE_POLL_NS, idle_ns);
        ps->fl_do = 0;
        const bool refused = ps->n_exp > MAXE || ps->bad != 0 || T < 1 || T > MAXT;
        if (ps->n_exp <= 0 || refused) {                 // nothing to compute, or not a work list: acknowledge alone
          st_relaxed_sys_u64(res + RES_STATUS, refused ? (RES_EMPTY | RES_ERROR) : RES_EMPTY);
          st_release_sys_u64(res + RES_TAG, word);
        } else {
          put_item(C, ++gen, ITEM_CALL, ms, word, T, 0, 0, ps->t_seen);
          ps->pub[ms] = (int)gen;
          if (p.ahead) {                                 // (the call is released: this runs beside it)
            if (layer == ps->la_layer) {                 // how good was the list read ahead for this layer?
              for (int i = 0; i < ps->n_exp; i++) {
                bool hit = false;
                for (int j = 0; j < ps->la_n; j++) hit |= ps->la_list[j] == ps->la_now[i];
                ps->la_hits += hit;
              }
              ps->la_all += ps->n_exp;
              st_relaxed_sys_u64(state + STATE_AHEAD_HITS, ps->la_hits);
              st_relaxed_sys_u64(state + STATE_AHEAD_ALL, ps->la_all);
            }
            const int at = ps->la_seen[layer] & 3;
            ps->la_cnt[layer][at] = (unsigned char)ps->n_exp;
            ps->la_seen[layer] = (unsigned char)(ps->la_seen[layer] == 255 ? 252 : ps->la_seen[layer] + 1);
            ps->la_run[layer] = (unsigned char)(layer == ps->la_prev ? min(ps->la_run[layer] + 1, 4) : 1);
            ps->la_prev = layer;
            ps->la_first = min(ps->la_first, layer);
            if (p.ahead_mode != 0) {                     // (K31_BAND_AHEAD_MODE: eight calls of history a layer)
              ps->h_cnt[layer][ps->h_seen[layer] & (bandah::AH_DEPTH - 1)] = (unsigned char)ps->n_exp;
              ps->h_seen[layer] = (unsigned char)(ps->h_seen[layer] == 255 ? 248 : ps->h_seen[layer] + 1);
              if (p.ahead_mode == 2 && p.fol != nullptr)  // bit 1: a key for the next call; bit 0: learn from the last
                ps->fl_do = 2 | (ps->fl_n > 0 && (layer == ps->fl_layer + 1 ||
                                                  (layer == ps->la_first && ps->fl_layer > layer)) ? 1 : 0);
            }
          }
          if (!p.pipe && !poller_wait(&C->s_done[ms], (int)gen, p.wait_limit_ns))
            st_release_sys_u64(state + STATE_ERROR, (1ull << 32) | gen);
        }
        ps->last_seq = tag_seq(word); ps->calls = calls;
        if (!p.pipe) {                                   // (pipe: once no call is running)
          st_relaxed_sys_u64(state + STATE_SERVED, tag_seq(word));
          st_relaxed_sys_u64(state + STATE_CALLS, calls);
        }
      }
      if (p.ahead_mode == 2) {         // learning beside the call; then this call's slots are the keys of the next
        __syncthreads();
        if (ps->fl_do & 1) ahead_learn(p, ps, ps->la_now, ps->n_exp);
        __syncthreads();
        if (tid == 0) {
          if (ps->fl_do & 2) {
            for (int i = 0; i < MAXE; i++) ps->fl_slots[i] = ps->la_now[i];
            ps->fl_n = ps->n_exp;
            ps->fl_layer = layer;
          } else {
            ps->fl_n = 0;
          }
        }
      }
      if (tid < 32) {
        next_seq = tag_seq(word) + 1;                    // calls the sender gave up on (a gap) are not waited for
        t_done = t_pub = __shfl_sync(0xffffffffu, globaltimer(), 0);
        was_busy = p.pipe != 0;
        ahead = p.ahead != 0;
      }
    } else if (act == ITEM_HINT) {
      if (word == 0) {                 // (in the doorbell line: its slots are here already)
        if (tid < HINT_MAX) C->hint[1 + tid] = ps->slot[tid];
      } else if (tid < (4 + HINT_MAX) / 4) {
        const uint4 v = ld_volatile_u4(p.seg + OFF_HINT + 16 * tid);
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(C->hint) + 16 * tid) = v;
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        put_item(C, ++gen, ITEM_HINT, 0, word, word == 0 ? HINT_MAX : (int)(word & 0xFF), 0, 0, ps->t_seen);
        st_relaxed_sys_u64(state + STATE_HINTS, ++hints);
      }
    } else if (act == ACT_AHEAD && p.ahead_mode != 0) {   // K31_BAND_AHEAD_MODE 1 / 2: the next layer's list by score
      const int prev = ps->la_prev, up = prev + 1;
      const int L = up < 128 && ps->h_seen[up & 127] != 0 ? up : ps->la_first;
      const int most = min((int)p.ahead, HINT_MAX);
      if (prev >= 0 && L < 128) {
        ahead_scored(p, C, ps, L, most);                 // (every thread: its barriers are uniform here)
        if (tid == 0) {
          const int m = min(ps->ah_m, most);
          ps->la_n = m;
          ps->la_layer = L;
          const int g = C->ahlog_n & 63;                 // (the last 64 lists, for the GPU test)
          C->ahlog[g][0] = L;
          C->ahlog[g][1] = m;
          for (int j = 0; j < HINT_MAX; j++) C->ahlog[g][2 + j] = j < m ? ps->la_list[j] : -1;
          C->ahlog_n = C->ahlog_n + 1;
          if (m > 0) {
            for (int j = 0; j < m; j++) C->hint[1 + j] = ps->la_list[j];
            put_item(C, ++gen, ITEM_HINT, 0, 0, m, 0, 0, ps->t_seen);      // (its release fences the list)
          }
        }
      }
    } else if (act == ACT_AHEAD) {     // the next layer's last calls: a hint of the records they used
      const int prev = ps->la_prev, up = prev + 1;
      const int L = up < 128 && ps->la_seen[up & 127] != 0 ? up : ps->la_first;
      if (tid < MAXE && prev >= 0)
        reinterpret_cast<uint4*>(ps->la_buf)[tid] = ld_u4<true>(reinterpret_cast<const uint8_t*>(C->last[L]) + 16 * tid);
      __syncthreads();
      if (tid == 0 && prev >= 0) {
        const int seen = ps->la_seen[L], have = min(seen, 4), run = min((int)ps->la_run[L], have);
        const int most = min((int)p.ahead, HINT_MAX);
        int m = 0;
        for (int part = 0; part < 2; part++) {           // the calls of its last step, then the ones before them
          const int k0 = part == 0 ? 1 : run + 1, k1 = part == 0 ? run : have;
          for (int r = 0; r < MAXE && m < most; r++) {   // (a call's list has its heaviest experts first)
            for (int k = k0; k <= k1 && m < most; k++) {
              const int at = (seen - k) & 3;
              if (r >= ps->la_cnt[L][at]) continue;
              const int sl = ps->la_buf[at * MAXE + r];
              bool dup = false;
              for (int j = 0; j < m; j++) dup |= ps->la_list[j] == sl;
              if (!dup) ps->la_list[m++] = sl;
            }
          }
        }
        ps->la_n = m;
        ps->la_layer = L;
        if (m > 0) {
          for (int j = 0; j < m; j++) C->hint[1 + j] = ps->la_list[j];
          put_item(C, ++gen, ITEM_HINT, 0, 0, m, 0, 0, ps->t_seen);        // (its release fences the list)
        }
      }
    } else if (act == ITEM_PACK) {     // scale range, then the permutation: two items for every worker
      if (tid == 0) {
        const int landing = (int)((word >> 32) & 0xFF), dst = (int)(word & 0xFFFFFFFFull);
        bool fine = true;
        put_item(C, ++gen, ITEM_RANGE, 0, 0, landing, 0, 0, ps->t_seen);
        fine &= poller_wait(&C->phase, Wk, p.wait_limit_ns);
        atomicExch(&C->phase, 0);
#if BAND_K2                             // range[0]: the record does not fit; range[1]: it has exception entries
        const bool fits = atomicExch(&C->range[0], 0) == 0;
        const int lo = atomicExch(&C->range[1], 0);          // (the byte for sbase[dst])
#else
        const int lo = 255 - atomicExch(&C->range[0], 0), hi = atomicExch(&C->range[1], 0);
        const bool fits = lo > 0 && hi - lo <= 15;
#endif
        put_item(C, ++gen, ITEM_PACK, 0, 0, landing, dst, lo, ps->t_seen);
        fine &= poller_wait(&C->phase, Wk, p.wait_limit_ns);
        atomicExch(&C->phase, 0);
        if (fits) { p.sbase[dst] = (uint8_t)lo; __threadfence(); }
        if (p.ahead_mode == 2 && p.fol != nullptr && dst < p.n_slots) {   // a new record: its learned followers go
          for (int j = 0; j < bandah::AH_FOL; j++) p.fol[(long long)dst * bandah::AH_FOL + j] = 0u;
          p.foln[dst] = 0u;
        }
        if (!fine) st_release_sys_u64(state + STATE_ERROR, (2ull << 32) | gen);
        st_release_sys_u64(state + STATE_REPACK_ACK, ((word >> 40) << 40) | ((unsigned long long)fits << 8) | (unsigned)lo);
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// CTAs 1 .. G-1
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void worker(const SvcParams& p, uint8_t* smem) {
  Ctl* C = p.ctl;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wi = blockIdx.x - 1, Wk = gridDim.x - 1;
  BandCall* call = reinterpret_cast<BandCall*>(smem + SVC_CALL_OFF);
  Item* it = reinterpret_cast<Item*>(smem + SVC_ITEM_OFF);
  int* hslot = reinterpret_cast<int*>(smem + SVC_HINT_OFF);
  Bufs* bufs = reinterpret_cast<Bufs*>(smem + SVC_BUFS_OFF);
  unsigned seen = 0;
  for (;;) {
    if (tid == 0) {                    // the next item of the ring
      while ((unsigned)ld_acquire_gpu_u64(&C->head) == seen) {
#if BAND_SVC_IDLE_NS > 0
        const unsigned long long t = globaltimer();
        while (globaltimer() - t < BAND_SVC_IDLE_NS) {}
#endif
      }
    }
    __syncthreads();
    // the item, and with it (in case it is a call) the call's work list: one round trip for both. The poller wrote the
    // list before it published the item, and writes the next one only when this call is done
    if (tid < CALL_BYTES / 16)
      reinterpret_cast<uint4*>(call)[tid] = ld_u4<true>(reinterpret_cast<const uint8_t*>(&C->calls[(seen + 1) % RING]) + 16 * tid);
    if (tid == 0) {
      const uint8_t* src = reinterpret_cast<const uint8_t*>(&C->items[(seen + 1) % RING]);
#pragma unroll
      for (int k = 0; k < 4; k++) reinterpret_cast<uint4*>(it)[k] = ld_u4<true>(src + 16 * k);
    }
    if (tid >= 64 && tid < 64 + (4 + HINT_MAX) / 4)      // (and, in case it is a hint, the hint's list)
      reinterpret_cast<uint4*>(hslot)[tid - 64] = ld_u4<true>(reinterpret_cast<const uint8_t*>(C->hint) + 16 * (tid - 64));
    __syncthreads();
    seen++;
    const int kind = it->kind;
    if (kind == ITEM_EXIT) return;
    if (kind == ITEM_CALL) {
      if (tid == 0)
        *bufs = Bufs{p.store, p.sbase, p.aq + (long long)it->mslot * MAXE * AQ_BYTES,
                     p.ypart + (long long)it->mslot * (MAXE - 1) * MAXT * H,
                     reinterpret_cast<float*>(p.seg + OFF_RES + (unsigned long long)it->mslot * RES_BYTES + RES_ROWS),
                     C->s_sync[it->mslot]};
      __syncthreads();
      if (wi == 0 && tid == 0) C->s_work[it->mslot] = globaltimer();
      const int n_exp = call->n_exp;
      for (int u = wi; u < n_exp * CTAS1; u += Wk)
        l1_body<true>(call, *bufs, p.xf + (long long)it->mslot * XF_BYTES, u / CTAS1, u % CTAS1, smem, true);
      for (int v = Wk - 1 - wi; v < n_exp * CTAS2; v += Wk) {
        if (!l2_body<true>(call, *bufs, v / CTAS2, v % CTAS2, n_exp, it->a, smem, true)) continue;
        const unsigned long long t_sum = tid == 0 ? globaltimer() : 0ull;
        if (warp < it->a || tid == 0) fence_sys();       // a thread's result rows are in host memory before anyone says done
        __syncthreads();
        if (tid == 0 && atomicAdd(&C->s_fin[it->mslot], 1) == CTAS2 - 1) {
          uint8_t* res = p.seg + OFF_RES + (unsigned long long)it->mslot * RES_BYTES;
          atomicExch(&C->s_fin[it->mslot], 0);
          st_relaxed_sys_u64(res + RES_TIMES, it->t_seen);
          st_relaxed_sys_u64(res + RES_TIMES + 8, it->t_rel);
          st_relaxed_sys_u64(res + RES_TIMES + 24, C->s_work[it->mslot]);
          st_relaxed_sys_u64(res + RES_TIMES + 32, t_sum);
          st_relaxed_sys_u64(res + RES_TIMES + 40, globaltimer());
          st_relaxed_sys_u64(res + RES_TIMES + 16, globaltimer());
          st_relaxed_sys_u64(res + RES_STATUS, atomicExch(&C->s_sync[it->mslot][SYNC_ERR], 0) != 0 ? RES_ERROR : 0ull);
          st_release_sys_u64(res + RES_TAG, it->tag);
          st_relaxed_sys_u64(res + RES_TIMES + 48, globaltimer());
          st_release_gpu_u32(&C->s_done[it->mslot], seen);
        }
      }
    } else if (kind == ITEM_HINT) {
      const int issuers = p.hint_issuers ? (int)p.hint_issuers : HINT_ISSUERS;
      const int burst = p.hint_burst ? (int)p.hint_burst : HINT_BURST;
      if (wi < issuers && tid == 0) {
        const int n = min(it->a, HINT_MAX);
        int e = 0, j = wi, left = 0;                     // record e of the list, its piece j
        while (e < n) {
          if (left == 0) {
            if ((unsigned)ld_acquire_gpu_u64(&C->head) != seen) break;    // something newer: the hint is over
            left = burst;
          }
          left--;
          const int slot = hslot[1 + e];
          if (slot < 0 || slot >= p.n_slots) break;
          prefetch_piece(p.store, slot, j);
          j += issuers;
          if (j >= PIECES) { j -= PIECES; e++; }
        }
      }
    } else if (kind == ITEM_RANGE) {
#if BAND_K2
      uint32_t unfit = 0, hasx = 0;
      scan_share<true>(p.landing + (long long)it->a * HI2_BYTES, wi * THREADS + tid, Wk * THREADS, unfit, hasx);
      if (unfit) atomicMax(&C->range[0], 1);
      if (hasx) atomicMax(&C->range[1], 1);
#else
      uint32_t lo = 0xFFFFFFFFu, hi = 0;
      scale_range_share<true>(p.landing + (long long)it->a * HI2_BYTES, wi * THREADS + tid, Wk * THREADS, lo, hi);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
      }
      if (lane == 0 && lo <= 255u) {
        atomicMax(&C->range[0], 255 - (int)lo);
        atomicMax(&C->range[1], (int)hi);
      }
#endif
      __syncthreads();
      if (tid == 0) atomicAdd(&C->phase, 1);
    } else if (kind == ITEM_PACK) {
      repack_share<true>(p.landing + (long long)it->a * HI2_BYTES, p.store + (long long)it->b * REC_BYTES,
                         wi * W + warp, Wk * W, (uint32_t)it->c * 0x01010101u);
#if BAND_K2
      for (int i = wi * THREADS + tid; i < XTILES * XENT; i += Wk * THREADS)
        xent_part<true>(p.landing + (long long)it->a * HI2_BYTES, p.store + (long long)it->b * REC_BYTES, i);
#endif
      __threadfence();
      __syncthreads();
      if (tid == 0) atomicAdd(&C->phase, 1);
    }
    __syncthreads();
  }
}

// BAND_SVC_PER_SM CTAs must fit on an SM at once: the compiler keeps the registers per thread under
// 65536 / (BAND_SVC_PER_SM * THREADS). Two is what the linears' code needs without spilling (125 registers); three
// (80 registers, a stack frame in the GEMM loop) gives 563 workers instead of 375 and is slower: unhinted p99 +3 us,
// hinted p50 +3 us on the RTX PRO 6000.
#ifndef BAND_SVC_PER_SM
#define BAND_SVC_PER_SM 2
#endif
__global__ void __launch_bounds__(THREADS, BAND_SVC_PER_SM) band_service(const SvcParams p) {
  extern __shared__ __align__(16) uint8_t smem[];
  if (blockIdx.x == 0) poller(p, smem);
  else worker(p, smem);
}

cudaStream_t g_stream = nullptr, g_copy = nullptr;

// A host thread that lets records enter the band while the kernel serves calls: copy-engine transfers of an hi2
// record from pinned host memory into one of two landing buffers, then the repack word, then its acknowledgement
// (awaited before the next repack word; the other landing buffer is filled meanwhile).
// The transfers share the PCIe link with the poller's reads of the mailbox, and a transfer in flight while a call
// arrives slows the call (its staging read above all; whole records at 2,300 per second cost a call +10 to +26 us).
// So the record goes in chunks. gate 1: a chunk is started only right after a call has ended (the next call is then
// a layer away), or after 1 ms without a call. gate 2: chunks are started as long as no call is in flight (no
// request tag above the last call served), so only the chunk on the wire when a call arrives overlaps it.
struct Feed {
  std::thread th;
  std::atomic<int> stop{0};
  long long done = 0, copy_ns = 0, pack_ns = 0, pack_max_ns = 0, unfit = 0, errors = 0, behind = 0, chunks = 0;
  long long chunk_ns = 0, chunk_max_ns = 0;
  unsigned long long rseq = 0;
};
Feed* g_feed = nullptr;

long long host_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (long long)ts.tv_sec * 1000000000ll + ts.tv_nsec;
}

struct FeedArgs {
  uint8_t* seg; uint8_t* landing; const uint8_t* records; const int* recs; const int* slots; int m;
  long long period_ns, chunk_bytes; int gate, mode;      // mode bit 0: no copies after the first two, bit 1: no repacks
};

void feed_loop(Feed* f, FeedArgs a) {
  uint64_t* door = reinterpret_cast<uint64_t*>(a.seg + OFF_DOOR + DOOR_REPACK);
  const uint64_t* ack = reinterpret_cast<const uint64_t*>(a.seg + OFF_STATE + STATE_REPACK_ACK);
  const uint64_t* ended = reinterpret_cast<const uint64_t*>(a.seg + OFF_STATE + STATE_CALLS);
  const uint64_t* served = reinterpret_cast<const uint64_t*>(a.seg + OFF_STATE + STATE_SERVED);
  const uint64_t* req = reinterpret_cast<const uint64_t*>(a.seg + OFF_DOOR + DOOR_REQ);
  auto in_flight = [&] {               // a call has been sent and is not served yet
    const uint64_t s = __atomic_load_n(served, __ATOMIC_ACQUIRE);
    for (int k = 0; k < NSLOT; k++)
      if (tag_seq(__atomic_load_n(req + k, __ATOMIC_ACQUIRE)) > s) return true;
    return false;
  };
  const long long chunk = a.chunk_bytes > 0 ? a.chunk_bytes : HI2_BYTES;
  auto stopped = [&] { return f->stop.load(std::memory_order_relaxed) != 0; };
  auto wait_ack = [&](uint64_t rseq, long long t_post) {   // false: stop or error
    for (unsigned n = 1;; n++) {
      const uint64_t got = __atomic_load_n(ack, __ATOMIC_ACQUIRE);
      if ((got >> 40) == rseq) {
        const long long d = host_ns() - t_post;
        f->done++; f->pack_ns += d;
        if (d > f->pack_max_ns) f->pack_max_ns = d;
        if (((got >> 8) & 1) == 0) f->unfit++;
        return true;
      }
      if ((n & 255) == 0 && host_ns() - t_post > 100000000ll) { f->errors++; return false; }
    }
  };
  const long long t0 = host_ns();
  bool posted = false;
  uint64_t posted_seq = 0;
  long long t_post = 0;
  uint64_t seen = __atomic_load_n(ended, __ATOMIC_ACQUIRE);
  for (long long i = 0; !stopped(); i++) {
    const long long due = t0 + i * a.period_ns;
    if (a.period_ns > 0) {
      if (host_ns() > due + a.period_ns) f->behind++;
      while (host_ns() < due)
        if (stopped()) break;
    }
    uint8_t* land = a.landing + (i & 1) * (long long)HI2_BYTES;
    const uint8_t* src = a.records + (long long)a.recs[i % a.m] * HI2_BYTES;
    const long long c0 = host_ns();
    if (!(a.mode & 1) || i < 2) {
      for (long long o = 0; o < HI2_BYTES && !stopped(); o += chunk) {
        if (a.gate == 1) {             // the end of a call, or a quiet millisecond
          const long long w0 = host_ns();
          for (unsigned n = 1;; n++) {
            const uint64_t now = __atomic_load_n(ended, __ATOMIC_ACQUIRE);
            if (now != seen) { seen = now; break; }
            if ((n & 63) == 0 && (host_ns() - w0 > 1000000ll || stopped())) break;
          }
        } else if (a.gate == 2) {      // no call in flight
          while (in_flight() && !stopped()) {}
        }
        const long long nb = o + chunk <= HI2_BYTES ? chunk : HI2_BYTES - o;
        const long long k0 = host_ns();
        if (cudaMemcpyAsync(land + o, src + o, (size_t)nb, cudaMemcpyHostToDevice, g_copy) != cudaSuccess) { f->errors++; return; }
        cudaError_t e;
        while ((e = cudaStreamQuery(g_copy)) == cudaErrorNotReady) {}
        if (e != cudaSuccess) { f->errors++; return; }
        const long long kd = host_ns() - k0;
        f->chunks++; f->chunk_ns += kd;
        if (kd > f->chunk_max_ns) f->chunk_max_ns = kd;
        if (a.gate == 1) seen = __atomic_load_n(ended, __ATOMIC_ACQUIRE);   // calls that ended meanwhile are gone
      }
    }
    if (stopped()) break;              // a record that is not whole is not repacked
    f->copy_ns += host_ns() - c0;
    if (a.mode & 2) { f->done++; continue; }
    if (posted && !wait_ack(posted_seq, t_post)) return;
    posted_seq = f->rseq++;
    t_post = host_ns();
    __atomic_store_n(door, (posted_seq << 40) | ((uint64_t)(i & 1) << 32) | (uint64_t)(uint32_t)a.slots[i % a.m],
                     __ATOMIC_RELEASE);
    posted = true;
  }
  if (posted) wait_ack(posted_seq, t_post);
}

}  // namespace

extern "C" {

// What the service's host side passes at launch: device pointers (seg = the device pointer of the registered
// mailbox mapping) and the two limits.
struct RtxSvc {
  void* seg; void* store; void* sbase; void* xf; void* aq; void* ypart; void* ctl; const void* landing;
  unsigned long long idle_limit_ns, wait_limit_ns;
  long long n_slots;
  unsigned long long repack_after_ns, repack_idle_ns, pipe, ahead, hint_issuers, hint_burst;
  unsigned long long ahead_mode, ahead_depth, ahead_decay;   // K31_BAND_AHEAD_MODE (0: today's list), its depth and g
  void* fol; void* foln;               // mode 2: the follower table (uint32 [n_slots][8], [n_slots]; zero at first)
  unsigned long long rows_early;       // K31_BAND_ROWS_EARLY (1.10 item M3; service.py: the environment)
};
// the RtxSvc this build reads (service.py checks it: a library without this export reads no rows_early)
int rtxband_svc_args_bytes(void) { return (int)sizeof(RtxSvc); }

// K31_BAND_AHEAD_MODE's log of lists in the control block: [byte offset of the count word, of the lists, lists kept,
// words a list] (the lists: int32 [64][2 + 16]: layer, count, slots; the count word: lists made since the launch)
void rtxband_svc_ahead_log(long long* out) {
  out[0] = (long long)offsetof(Ctl, ahlog_n); out[1] = (long long)offsetof(Ctl, ahlog); out[2] = 64; out[3] = 2 + HINT_MAX;
}

// [ctl bytes, shared memory per CTA, mailbox bytes, hi2 record bytes, band record bytes, xf bytes, aq bytes,
//  ypart bytes, threads per CTA]
void rtxband_svc_sizes(long long* out) {
  out[0] = sizeof(Ctl); out[1] = SVC_SMEM; out[2] = SEG_BYTES; out[3] = HI2_BYTES; out[4] = REC_BYTES;
  out[5] = (long long)NSLOT * XF_BYTES; out[6] = (long long)NSLOT * MAXE * AQ_BYTES;
  out[7] = (long long)NSLOT * (MAXE - 1) * MAXT * H * 4;
  out[8] = THREADS;
}

// Load the module now (nothing may be loaded lazily once the kernel spins) and report [registers per thread,
// CTAs that fit on one SM, SMs]. Returns a CUDA error code.
int rtxband_svc_preload(int* out) {
  cudaError_t e = cudaFuncSetAttribute(band_service, cudaFuncAttributeMaxDynamicSharedMemorySize, SVC_SMEM);
  if (e != cudaSuccess) return (int)e;
  cudaFuncAttributes a;
  e = cudaFuncGetAttributes(&a, band_service);
  if (e != cudaSuccess) return (int)e;
  int per_sm = 0, dev = 0, sms = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, band_service, THREADS, SVC_SMEM);
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  out[0] = a.numRegs; out[1] = per_sm; out[2] = sms;
  if (g_stream == nullptr) e = cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
  if (e == cudaSuccess && g_copy == nullptr) e = cudaStreamCreateWithFlags(&g_copy, cudaStreamNonBlocking);
  return (int)e;
}

// Launch the service with `grid` CTAs (all co-resident: a cooperative launch) on its own stream. The control block
// must be zero and the mailbox's running word 1. Returns a CUDA error code; the kernel then runs until the mailbox's
// control word or its idle limit makes it leave.
int rtxband_svc_launch(const RtxSvc* h, int grid) {
  SvcParams p{(uint8_t*)h->seg, (uint8_t*)h->store, (uint8_t*)h->sbase, (uint8_t*)h->xf, (uint8_t*)h->aq,
              (float*)h->ypart, (Ctl*)h->ctl, (const uint8_t*)h->landing, h->idle_limit_ns, h->wait_limit_ns,
              h->n_slots, h->repack_after_ns, h->repack_idle_ns, h->pipe, h->ahead, h->hint_issuers, h->hint_burst,
              h->ahead_mode, h->ahead_depth, h->ahead_decay, (uint32_t*)h->fol, (uint32_t*)h->foln, h->rows_early};
  if (h->ahead_mode > 2 || (h->ahead_mode != 0 && h->ahead == 0) || (h->ahead_mode == 2 && (h->fol == nullptr ||
      h->foln == nullptr || h->n_slots >= 65535)))
    return (int)cudaErrorInvalidValue;           // (mode 1 / 2 need a list size; mode 2 its table and 16-bit slots)
  void* args[] = {&p};
  return (int)cudaLaunchCooperativeKernel((void*)band_service, dim3(grid), dim3(THREADS), args, SVC_SMEM, g_stream);
}

// 1 while the kernel runs, 0 once it has left, negative = a CUDA error (the kernel died).
int rtxband_svc_running() {
  const cudaError_t e = cudaStreamQuery(g_stream);
  if (e == cudaErrorNotReady) return 1;
  return e == cudaSuccess ? 0 : -(int)e;
}

int rtxband_svc_wait_exit() { return (int)cudaStreamSynchronize(g_stream); }

// Register a host mapping of the mailbox with CUDA for the current device and return the pointer kernels use.
int rtxband_svc_map(void* host, long long bytes, void** dev) {
  cudaError_t e = cudaHostRegister(host, (size_t)bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
  if (e != cudaSuccess) return (int)e;
  return (int)cudaHostGetDevicePointer(dev, host, 0);
}

// Pin a host buffer (the source of rtxband_svc_copy).
int rtxband_svc_pin(void* host, long long bytes) { return (int)cudaHostRegister(host, (size_t)bytes, cudaHostRegisterDefault); }

// Zero the control block (between launches; the kernel must not be running).
int rtxband_svc_reset(void* ctl) { return (int)cudaMemset(ctl, 0, sizeof(Ctl)); }

// An hi2 record from pinned host memory into a landing buffer by the copy engine, on its own stream, while the
// kernel runs. rtxband_svc_copy_done: 1 = landed, 0 = in flight, negative = error.
int rtxband_svc_copy(void* landing, const void* host, long long bytes) {
  return (int)cudaMemcpyAsync(landing, host, (size_t)bytes, cudaMemcpyHostToDevice, g_copy);
}
int rtxband_svc_copy_done() {
  const cudaError_t e = cudaStreamQuery(g_copy);
  if (e == cudaErrorNotReady) return 0;
  return e == cudaSuccess ? 1 : -(int)e;
}

// Records enter the band from a host thread: entry i copies record recs[i % m] of `records` (pinned host memory,
// [..][hi2 bytes]) into landing buffer i % 2 (`landing` = two device buffers of hi2 bytes) and has it repacked into
// store slot slots[i % m]. period_ns: one entry per period (0 = as fast as the rest allows). chunk_bytes: size of
// one copy-engine transfer (0 = the whole record). gate = 1: a transfer starts only right after a call has ended
// or after a quiet millisecond; gate = 2: transfers start as long as no call is in flight.
// mode: 0, or 1 = the two landing buffers are filled once and repacked over and over,
// 2 = transfers only, no repack (to price the two halves apart). rseq0: the first repack seq (above every seq used
// before). The arrays must stay alive until the stop.
int rtxband_svc_feed_start(void* seg_host, void* landing, const void* records, const int* recs, const int* slots, int m,
                           long long period_ns, long long chunk_bytes, int gate, int mode, unsigned long long rseq0) {
  if (g_feed != nullptr) return -1;
  g_feed = new Feed;
  g_feed->rseq = rseq0;
  FeedArgs a{(uint8_t*)seg_host, (uint8_t*)landing, (const uint8_t*)records, recs, slots, m, period_ns, chunk_bytes,
             gate, mode};
  g_feed->th = std::thread(feed_loop, g_feed, a);
  return 0;
}
// Stop the feeder. out: [entries, copy ns (sum, first chunk requested to last landed), repack ns (sum, request to
// acknowledgement), longest repack ns, records that did not fit the band format, errors, periods it was behind,
// next repack seq, transfers, transfer ns (sum, request to landed), longest transfer ns].
int rtxband_svc_feed_stop(long long* out) {
  if (g_feed == nullptr) return -1;
  g_feed->stop.store(1);
  g_feed->th.join();
  out[0] = g_feed->done; out[1] = g_feed->copy_ns; out[2] = g_feed->pack_ns; out[3] = g_feed->pack_max_ns;
  out[4] = g_feed->unfit; out[5] = g_feed->errors; out[6] = g_feed->behind; out[7] = (long long)g_feed->rseq;
  out[8] = g_feed->chunks; out[9] = g_feed->chunk_ns; out[10] = g_feed->chunk_max_ns;
  delete g_feed;
  g_feed = nullptr;
  return 0;
}

}  // extern "C"
