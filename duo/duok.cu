// libduok: the small kernels around a two-station service call, launched on the caller's stream (and so captured
// into its CUDA graphs): wait for a request in this station's slot, turn its expert ids into this station's bank
// rows, and send an answer (trailer, then the doorbell the proxy watches).
//
// Request slot (written by the peer's NIC in one RDMA write), for T rows:
//   [0, 64)          header: magic, layer, T, mode, seq (u64), npick ...
//   [64, ..)         ids int32 [T, 16] (global expert ids; -1: not for this station), weights float32 [T, 16]
//   req_h_off(T)     h bf16 [T, 7168] (the shared experts' input)
//   req_x_off(T)     latent rows bf16 [T, 3584] (MegaMoE's input)
//   req_end(T)       trailer {seq u64, len u32, tag u32}: the kernel spins on seq
// Answers: a payload region in this station's registered arena, then a trailer; the proxy posts payload + trailer.
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include <atomic>
#include <vector>

#include "duolink.h"

#define DEV __device__ __forceinline__

static constexpr uint32_t REQ_MAGIC = 0xd0a5e901;
// stamps: a device ring of NSC columns per request seq (GPU timer, ns). A (the requester): [0] request 1 sent (its
// doorbells rung), [1] the shared rows' wait ended, [2] the main stream at the join, [3] the fold's wait (ns; bit 63: a
// miss) or a ping's header doorbell, [4] request 2 sent, [5] the fold began. B: [0] request 1 seen, [1] peer answer
// sent, [2] shared answer sent, [3] request 2 seen.
static constexpr int NSC = 8;

DEV uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEV uint64_t ld_acq(const volatile void *p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_rlx64(volatile void *p, uint64_t v) { asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
DEV void st_rlx32(volatile void *p, uint32_t v) { asm volatile("st.relaxed.sys.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
// Word mode's ring (duolink.h DUO_RING_WORD; round 12). The message lies in device memory and the NIC reads it through
// the GPU's own bus interface, so the release before the ring is at device scope (MEMBAR.ALL.GPU: no round trip to the
// host, which a system fence makes over C2C and which queues behind copies there); the ring itself is the one store
// that goes to the host. as: the word by an asynchronous release store at system scope instead (sm_100+: the thread
// runs on, the hardware orders the store behind what this thread, and the block before its barrier, stored).
DEV void ring_word(volatile void *slot, uint64_t w, bool as) {
  if (as) {
    asm volatile("st.async.release.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(w) : "memory");
  } else {
    asm volatile("fence.release.gpu;" ::: "memory");
    st_rlx64(slot, w);
  }
}

struct ReqHdr {
  uint32_t magic, layer, T, mode;
  uint64_t seq;
  uint32_t npick, pad[9];
};

// status words (device): [0] abort (a wait timed out: later waits return at once), [1] header mismatches,
// [2] picks whose expert is not in this station's map, [3] waits, [4] answers sent, [5] distinct bank rows over the
// calls with picks, [6] calls with picks
// A request's wait. advance = 1: the request of the next seq (the counter moves on); 0: the current seq's second
// request (a wing call's picks and latent rows). mode: the header's mode the graph expects (0: any).
__global__ void k_wait(const uint8_t *req, uint32_t trailer_off, int T, int layer, uint32_t mode, int advance,
                       uint64_t *seq_ctr, const int32_t *rowmap, int64_t *ids_out, float *w_out, uint64_t *stamps,
                       int ring, int col, unsigned *status, uint64_t timeout_ns) {
  __shared__ int s_skip;
  __shared__ unsigned s_bm[16];                      // bank rows used by the call's picks (rows < 512)
  if (threadIdx.x < 16) s_bm[threadIdx.x] = 0;
  if (threadIdx.x == 0) {
    const uint64_t want = *seq_ctr + (advance ? 1 : 0);
    int skip = *(volatile unsigned *)&status[0] != 0;
    const volatile uint64_t *tr = (const volatile uint64_t *)(req + trailer_off);
    const uint64_t t0 = gtime();
    uint32_t spins = 0;
    while (!skip && ld_acq(tr) != want)
      if ((++spins & 255) == 0 && (gtime() - t0 > timeout_ns || *(volatile unsigned *)&status[0])) {
        atomicExch(&status[0], 1u);
        skip = 1;
      }
    __threadfence_system();                          // the request's header and rows after its trailer, system scope
    const uint64_t t = gtime();
    const ReqHdr *h = (const ReqHdr *)req;
    if (!skip && (h->magic != REQ_MAGIC || (int)h->layer != layer || (int)h->T != T || h->seq != want ||
                  (mode != 0 && h->mode != mode)))
      atomicAdd(&status[1], 1u);
    uint64_t *row = stamps + (want % (uint64_t)ring) * NSC;
    if (advance)                                     // a new request: this seq's own stamps only (the ring wraps)
      for (int c = 0; c < NSC; c++) row[c] = 0;
    row[col] = t;
    if (advance) *seq_ctr = want;
    atomicAdd(&status[3], 1u);
    s_skip = skip;
  }
  __syncthreads();
  if (rowmap == nullptr) return;                     // a request without picks (the shared chain alone)
  const int32_t *ids_in = (const int32_t *)(req + 64);
  const float *w_in = (const float *)(req + 64 + (size_t)T * 16 * 4);
  for (int i = threadIdx.x; i < T * 16; i += blockDim.x) {
    const int32_t g = s_skip ? -1 : ids_in[i];
    int32_t r = -1;
    if (g >= 0 && g < 896) r = rowmap[g];
    if (g >= 0 && r < 0) atomicAdd(&status[2], 1u);
    if (r >= 0 && r < 512) atomicOr(&s_bm[r >> 5], 1u << (r & 31));
    ids_out[i] = r;
    w_out[i] = r >= 0 ? w_in[i] : 0.0f;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned n = 0;
    for (int j = 0; j < 16; j++) n += __popc(s_bm[j]);
    atomicAdd(&status[5], n);
    atomicAdd(&status[6], 1u);
  }
}

// an answer: trailer {seq, len, tag} after `len` payload bytes at `trailer` - len, then the doorbell
__global__ void k_send(uint8_t *trailer, uint32_t len, uint32_t tag, const uint64_t *seq_ctr, duo_bell *bell,
                       uint32_t src_off, uint64_t dst_off, const uint32_t *dst_add, uint64_t *stamps, int ring, int col,
                       unsigned *status) {
  const uint64_t seq = *seq_ctr;
  if (dst_add != nullptr) dst_off += *(const volatile uint32_t *)dst_add;   // the requester's landing slot
  st_rlx32(trailer + 8, len);
  st_rlx32(trailer + 12, tag);
  st_rlx64(trailer, seq);
  __threadfence_system();
  st_rlx32(&bell->len, len + 16);
  st_rlx32(&bell->src_off, src_off);
  st_rlx64(&bell->dst_off, dst_off);
  __threadfence_system();
  st_rlx64(&bell->seq, seq);
  stamps[(seq % (uint64_t)ring) * NSC + col] = gtime();
  atomicAdd(&status[4], 1u);
}

// a stamp in the ring (column col) for the request whose seq is at seq_ctr (the counter, or a call's own cell)
__global__ void k_stamp(const uint64_t *seq_ctr, uint64_t *stamps, int ring, int col) {
  stamps[(*seq_ctr % (uint64_t)ring) * NSC + col] = gtime();
}

// ---------------------------------------------------------------------------------------------- the requester (A)
// One request of the shared chain alone: h [T, 7168] bf16 into the send slot after a 64-byte header, its trailer
// after it, then two doorbells: bell[0] posts header + h + trailer into the peer's request slot, bell[1] posts the
// header into the peer's mailbox ring (the peer's dispatcher launches the layer's graph when it sees it). The answer
// will land at the requester's landing slot `land` (offset land_off of its landing region). `want` (the landing
// slot's cell) gets the request's seq: the call's later kernels (its second request, the answer's wait, the fold, the
// join stamp) read it there, not from the counter, which a later call's request may have moved on by then.
// delay_ns > 0 (clock pings, T = 0): the header's doorbell, then the request's delay_ns later.
__global__ void k_req_shared(const uint4 *h, int T, int layer, uint32_t mode, uint64_t *seq_ctr, uint8_t *send,
                             uint32_t land_off, duo_bell *bells, uint32_t mbox_slots, uint64_t *stamps, int ring,
                             unsigned *status, uint64_t *want, uint64_t delay_ns) {
  __shared__ uint64_t s_seq;
  if (threadIdx.x == 0) s_seq = *seq_ctr + 1;
  __syncthreads();
  const uint64_t seq = s_seq;
  const uint32_t words = (uint32_t)T * 7168 * 2 / 16;
  uint4 *dst = (uint4 *)(send + 64);
  for (uint32_t j = threadIdx.x; j < words; j += blockDim.x) dst[j] = h[j];
  __syncthreads();
  if (threadIdx.x == 0) {
    ReqHdr *hd = (ReqHdr *)send;
    hd->magic = REQ_MAGIC;
    hd->layer = layer;
    hd->T = T;
    hd->mode = mode;
    hd->seq = seq;
    hd->npick = 0;
    hd->pad[0] = land_off;
    const uint32_t tr = 64 + words * 16;
    st_rlx32(send + tr + 8, tr);
    st_rlx32(send + tr + 12, 0x5348);
    st_rlx64(send + tr, seq);
    __threadfence_system();
    st_rlx32(&bells[0].len, tr + 16);
    st_rlx32(&bells[0].src_off, 0);
    st_rlx64(&bells[0].dst_off, 0);
    st_rlx32(&bells[1].len, 64);
    st_rlx32(&bells[1].src_off, 0);
    st_rlx64(&bells[1].dst_off, (seq % mbox_slots) * 64);
    __threadfence_system();
    uint64_t t_hdr = 0;
    if (delay_ns) {                                // an armed ping: the header first (the peer's dispatcher starts
      st_rlx64(&bells[1].seq, seq);                // its graph), the request delay_ns later, when the peer's kernel
      t_hdr = gtime();                             // is already waiting for it: its stamp is the arrival
      while (gtime() - t_hdr < delay_ns) {
      }
      st_rlx64(&bells[0].seq, seq);
    } else {
      st_rlx64(&bells[0].seq, seq);
      st_rlx64(&bells[1].seq, seq);
    }
    const uint64_t t0 = gtime();                   // the request sent: its doorbells rung
    *seq_ctr = seq;
    if (want != nullptr) *want = seq;
    uint64_t *row = stamps + (seq % (uint64_t)ring) * NSC;
    row[0] = t0;
    for (int c = 1; c < NSC; c++) row[c] = 0;      // this request's own stamps only (the ring wraps)
    row[3] = t_hdr;                                // (an armed ping: when its header's doorbell rang)
    atomicAdd(&status[4], 1u);
  }
}

// wait for the answer of the request whose seq is at seq_ctr (the call's own cell): its trailer (seq) at `trailer`;
// [0] of status counts timeouts (the rows are then stale: the caller's outputs are wrong, the engine is told through
// status). Column 1 of the stamps: when the wait ended (the answer's arrival if it came after the wait began).
__global__ void k_ans_wait(const uint8_t *trailer, const uint64_t *seq_ctr, unsigned *status, uint64_t timeout_ns,
                           uint64_t *stamps, int ring) {
  const uint64_t want = *seq_ctr;
  const uint64_t t0 = gtime();
  uint32_t spins = 0;
  int late = 0;
  while (ld_acq(trailer) != want)
    if ((++spins & 255) == 0 && gtime() - t0 > timeout_ns) {
      late = 1;
      break;
    }
  __threadfence_system();                            // the answer's rows after its trailer, at system scope
  if (late) atomicAdd(&status[0], 1u);
  stamps[(want % (uint64_t)ring) * NSC + 1] = gtime();
  atomicAdd(&status[3], 1u);
}

// A wing call's second request (after the first carried h): the picks whose expert is in the peer's map (global ids,
// others -1, weights 0) and the latent rows x [T, 3584], with the same seq, into send2; bell2 posts it into the
// peer's second request slot (dst2). The current seq is the first request's (no advance).
// B's picks are chosen here, once: a pick of an expert in B's map whose rank in its row (by weight, ties to the lower
// position, as unitk ranks) is under caps[row] (16: no cap). sel [T, 16] gets the pick's expert or -1: A's mean sum
// skips those picks and the fold's fallback covers exactly them (after this kernel's event).
__global__ void k_req_peer(const uint4 *x, int T, int layer, const uint64_t *seq_ctr, uint8_t *send2, uint32_t src_off,
                           uint64_t dst2, uint32_t land_off, const void *ids, int ids64, const float *w,
                           const int32_t *pmap, const int32_t *caps, int32_t *sel, duo_bell *bell2,
                           unsigned *status, uint64_t *stamps, int ring, const int32_t *row_map,
                           const int32_t *band_map) {
  __shared__ unsigned s_n;
  __shared__ float s_w[8 * 16];
  __shared__ int64_t s_e[8 * 16];
  if (threadIdx.x == 0) s_n = 0;
  for (int i = threadIdx.x; i < T * 16; i += blockDim.x) {
    s_e[i] = ids64 ? ((const int64_t *)ids)[i] : (int64_t)((const int32_t *)ids)[i];
    s_w[i] = s_e[i] >= 0 ? w[i] : -INFINITY;
  }
  __syncthreads();
  const uint64_t seq = *seq_ctr;
  int32_t *ids_out = (int32_t *)(send2 + 64);
  float *w_out = (float *)(send2 + 64 + (size_t)T * 64);
  for (int i = threadIdx.x; i < T * 16; i += blockDim.x) {
    const int t = i / 16, k = i - t * 16;
    const int64_t e = s_e[i];
    int p = (e >= 0 && e < 896) ? pmap[e] : -1;
    // an expert of B's map that this station holds right now (a resident row or a band record: the residency may have
    // promoted or fed it) is this station's: B computes only the others (the maps are rewritten between steps only)
    if (p >= 0 && ((row_map != nullptr && row_map[e] >= 0) || (band_map != nullptr && band_map[e] >= 0))) p = -1;
    if (p >= 0 && caps != nullptr) {
      const float wi = s_w[i];
      int rank = 0;
      for (int j = 0; j < 16; j++) {
        const float wj = s_w[t * 16 + j];
        rank += (wj > wi) || (wj == wi && j < k);
      }
      if (rank >= caps[t]) p = -1;
    }
    ids_out[i] = p >= 0 ? (int32_t)e : -1;
    w_out[i] = p >= 0 ? w[i] : 0.0f;
    if (sel != nullptr) sel[i] = p >= 0 ? (int32_t)e : -1;
    if (p >= 0) atomicAdd(&s_n, 1u);
  }
  const uint32_t xoff = (64 + (uint32_t)T * 128 + 1023) / 1024 * 1024;
  const uint32_t words = (uint32_t)T * 3584 * 2 / 16;
  uint4 *dst = (uint4 *)(send2 + xoff);
  for (uint32_t j = threadIdx.x; j < words; j += blockDim.x) dst[j] = x[j];
  __syncthreads();
  if (threadIdx.x == 0) {
    ReqHdr *hd = (ReqHdr *)send2;
    hd->magic = REQ_MAGIC;
    hd->layer = layer;
    hd->T = T;
    hd->mode = 1;
    hd->seq = seq;
    hd->npick = s_n;
    hd->pad[0] = land_off;
    const uint32_t tr = xoff + words * 16;
    st_rlx32(send2 + tr + 8, tr);
    st_rlx32(send2 + tr + 12, 0x5045);
    st_rlx64(send2 + tr, seq);
    __threadfence_system();
    st_rlx32(&bell2->len, tr + 16);
    st_rlx32(&bell2->src_off, src_off);
    st_rlx64(&bell2->dst_off, dst2);
    __threadfence_system();
    st_rlx64(&bell2->seq, seq);
    if (stamps != nullptr) stamps[(seq % (uint64_t)ring) * NSC + 4] = gtime();
    atomicAdd(&status[5], s_n);
  }
}

// The fold (A, before the band finish): wait for the peer's rows of the call's seq (its cell) in the landing slot
// (trailer after T x 3584 bf16) until the deadline; on time msum [T, 3584] (float32, the finish adds it to the routed
// sum) += the rows;
// late, msum += the peer picks' mean substitute (w x mean[e] for every pick whose expert is in the peer's map), and
// status[1] counts the miss. stamps column 3: how long the fold waited (ns; the top bit set on a miss).
__global__ void __launch_bounds__(1024) k_fold(const uint8_t *land_peer, int T, const uint64_t *seq_ctr,
                                               uint64_t deadline_ns, float *msum, const void *ids, int ids64,
                                               const float *w, const int32_t *pmap, const uint16_t *mean,
                                               uint64_t *stamps, int ring, unsigned *status) {
  __shared__ int s_ok;
  if (threadIdx.x == 0) {
    const uint64_t want = *seq_ctr;
    const volatile uint64_t *tr = (const volatile uint64_t *)(land_peer + (size_t)T * 3584 * 2);
    const uint64_t t0 = gtime();
    uint32_t spins = 0;
    int ok = 1;
    while (ld_acq(tr) != want)
      if ((++spins & 63) == 0 && gtime() - t0 > deadline_ns) {
        ok = 0;
        break;
      }
    __threadfence_system();                          // the peer's rows after its trailer, at system scope
    const uint64_t waited = gtime() - t0;
    stamps[(want % (uint64_t)ring) * NSC + 3] = waited | (ok ? 0ull : (1ull << 63));
    stamps[(want % (uint64_t)ring) * NSC + 5] = t0;
    if (!ok) atomicAdd(&status[1], 1u);
    atomicAdd(&status[2], 1u);
    s_ok = ok;
  }
  __syncthreads();
  const int n = T * 3584;
  if (s_ok) {
    const uint16_t *y = (const uint16_t *)land_peer;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const uint16_t b = __ldcg(y + i);
      msum[i] += __uint_as_float((uint32_t)b << 16);
    }
    return;
  }
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int t = i / 3584, c = i - t * 3584;
    float acc = 0.0f;
    for (int k = 0; k < 16; k++) {
      const int64_t e = ids64 ? ((const int64_t *)ids)[t * 16 + k] : (int64_t)((const int32_t *)ids)[t * 16 + k];
      if (e >= 0 && e < 896 && pmap[e] >= 0)
        acc += w[t * 16 + k] * __uint_as_float((uint32_t)mean[(size_t)e * 3584 + c] << 16);
    }
    msum[i] += acc;
  }
}

// ------------------------------------------------------------------------------------------ the streamed exchange
// A block of partial rows P [T, H] (T <= 8) crosses in nch chunks of CK = H / nch columns. Chunk c fills one slot of
// the send region: its T x CK values (bf16, or FP8 e4m3 with one float scale per row and 128 columns: the wire
// option), then a 16-byte marker {seq, c, len, tag}; it goes by its own doorbell (one channel per chunk on one queue
// pair: RC writes land in the order posted) as soon as it is written. The receiver runs the next projection in the
// RMSNorm-scale form chunk by chunk as the markers land:
//   s = bf16(local + P) per element; acc[t, n] += W[n, k] g[k] s[t, k]; ss[t] += s[t, k]^2;
//   y[t, n] = acc[t, n] / sqrt(ss[t] / H + eps) once the last chunk is in.
// (RMSNorm's scale is one number per row, so it can be applied after the sum: the same math in another order.)
static constexpr int ST_MAXT = 8;
static constexpr int ST_KT = 1024;     // the receiver's K tile (columns per pass through shared memory)
static constexpr int ST_QG = 128;      // FP8 wire: columns per scale

__host__ __device__ inline size_t st_payload(int T, int ck, int fp8) {
  return fp8 ? (size_t)T * ck + (size_t)T * (ck / ST_QG) * 4 : (size_t)T * ck * 2;
}
__host__ __device__ inline size_t st_slot(int T, int ck, int fp8) { return (st_payload(T, ck, fp8) + 16 + 255) / 256 * 256; }

DEV float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
DEV uint16_t f2bf(float f) {                     // round to nearest even (no NaNs here)
  const uint32_t u = __float_as_uint(f);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
DEV uint8_t f2e4m3(float f) {
  __nv_fp8_e4m3 v(f);
  return *(uint8_t *)&v;
}
DEV float e4m32f(uint8_t b) {
  __nv_fp8_e4m3 v;
  *(uint8_t *)&v = b;
  return (float)v;
}

// the sender: one block; chunk c's values (row-major [T][CK]) into slot c, its marker, its doorbell; then gap_ns of
// waiting before the next chunk (a stand-in for a producer that finishes the chunks over time)
__global__ void k_stream_send(const uint16_t *src, int T, int H, int nch, int fp8, uint8_t *send, uint32_t send_off,
                              duo_bell *bells, uint64_t seq, uint64_t gap_ns, uint64_t *stamps) {
  const int ck = H / nch;
  const size_t slot = st_slot(T, ck, fp8);
  for (int c = 0; c < nch; c++) {
    uint8_t *dst = send + c * slot;
    if (!fp8) {
      uint16_t *d16 = (uint16_t *)dst;
      for (int i = threadIdx.x; i < T * ck; i += blockDim.x) {
        const int t = i / ck, k = i - t * ck;
        d16[i] = src[(size_t)t * H + (size_t)c * ck + k];
      }
    } else {                                     // per (row, 128 columns): scale = amax / 448
      float *scales = (float *)(dst + (size_t)T * ck);
      const int ng = ck / ST_QG;
      for (int gi = threadIdx.x / 32; gi < T * ng; gi += blockDim.x / 32) {
        const int t = gi / ng, q = gi - t * ng, lane = threadIdx.x & 31;
        const uint16_t *row = src + (size_t)t * H + (size_t)c * ck + q * ST_QG;
        float a = 0.f;
        for (int j = lane; j < ST_QG; j += 32) a = fmaxf(a, fabsf(bf2f(row[j])));
        for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const float sc = a > 0.f ? a / 448.f : 1.f;
        for (int j = lane; j < ST_QG; j += 32) dst[(size_t)t * ck + q * ST_QG + j] = f2e4m3(bf2f(row[j]) / sc);
        if (lane == 0) scales[gi] = sc;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      uint8_t *mk = dst + st_payload(T, ck, fp8);
      st_rlx32(mk + 8, (uint32_t)c);
      st_rlx32(mk + 12, 0x5354);
      st_rlx64(mk, seq);
      __threadfence_system();
      duo_bell *b = bells + c;
      st_rlx32(&b->len, (uint32_t)(st_payload(T, ck, fp8) + 16));
      st_rlx32(&b->src_off, (uint32_t)(send_off + c * slot));
      st_rlx64(&b->dst_off, (uint64_t)(c * slot));
      __threadfence_system();
      st_rlx64(&b->seq, seq);
      if (stamps != nullptr) stamps[c] = gtime();
      if (gap_ns) {
        const uint64_t t0 = gtime();
        while (gtime() - t0 < gap_ns) {
        }
      }
    }
    __syncthreads();
  }
}

// the receiver: blocks of 8 warps, RPW output rows per warp; every block reads every chunk (its s values and the
// row sums of squares, computed redundantly per block: T x CK elements, from L2), its rows of W for the chunk's
// columns, and keeps its accumulators in registers until the last chunk. stamps (may be null): [c] when block 0 saw
// chunk c's marker, [nch] the last block's end (atomicMax)
template <int RPW>
__global__ void __launch_bounds__(256) k_stream_gemv(const uint8_t *land, int T, int H, int nch, int fp8,
                                                     const uint16_t *local, const uint16_t *W, const uint16_t *g,
                                                     int N, float eps, uint64_t seq, float *y, uint64_t *stamps,
                                                     uint64_t timeout_ns, unsigned *status) {
  constexpr int NW = 8, NB = NW * RPW;
  __shared__ __align__(16) float s_x[ST_MAXT][ST_KT];
  __shared__ float s_ss[NW][ST_MAXT];
  __shared__ int s_skip;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = blockIdx.x * NB + warp * RPW;
  const int ck = H / nch;
  const size_t slot = st_slot(T, ck, fp8);
  float acc[RPW][ST_MAXT];
#pragma unroll
  for (int r = 0; r < RPW; r++)
#pragma unroll
    for (int t = 0; t < ST_MAXT; t++) acc[r][t] = 0.f;
  float ss[ST_MAXT];
#pragma unroll
  for (int t = 0; t < ST_MAXT; t++) ss[t] = 0.f;
  for (int c = 0; c < nch; c++) {
    const uint8_t *chunk = land + c * slot;
    if (threadIdx.x == 0) {
      const volatile uint64_t *mk = (const volatile uint64_t *)(chunk + st_payload(T, ck, fp8));
      const uint64_t t0 = gtime();
      uint32_t spins = 0;
      int skip = 0;
      while (ld_acq(mk) != seq)
        if ((++spins & 255) == 0 && gtime() - t0 > timeout_ns) {
          skip = 1;
          atomicAdd(&status[0], 1u);
          break;
        }
      __threadfence_system();                        // the chunk's payload after its marker, at system scope
      if (blockIdx.x == 0 && stamps != nullptr) stamps[c] = gtime();
      s_skip = skip;
    }
    __syncthreads();
    const uint16_t *r16 = (const uint16_t *)chunk;
    const uint8_t *r8 = chunk;
    const float *rsc = (const float *)(chunk + (size_t)T * ck);
    for (int k0 = 0; k0 < ck; k0 += ST_KT) {
      const int kt = min(ST_KT, ck - k0);
      // s for the tile, 8 columns per item (16-byte loads of the local rows, the chunk and g)
      const int items = T * (kt / 8);
      for (int it = threadIdx.x; it < items; it += blockDim.x) {
        const int t = it / (kt / 8), kk = (it - t * (kt / 8)) * 8, kc = k0 + kk, k = c * ck + kc;
        const uint4 l4 = __ldg((const uint4 *)(local + (size_t)t * H + k));
        const uint4 g4 = __ldg((const uint4 *)(g + k));
        float rv[8];
        if (s_skip) {
#pragma unroll
          for (int j = 0; j < 8; j++) rv[j] = 0.f;
        } else if (fp8) {
          const uint2 q = __ldcg((const uint2 *)(r8 + (size_t)t * ck + kc));
          const float sc = __ldcg(rsc + t * (ck / ST_QG) + kc / ST_QG);
          const uint32_t qw[2] = {q.x, q.y};
#pragma unroll
          for (int j = 0; j < 8; j++) rv[j] = e4m32f((uint8_t)(qw[j >> 2] >> (8 * (j & 3)))) * sc;
        } else {
          const uint4 r4 = __ldcg((const uint4 *)(r16 + (size_t)t * ck + kc));
          const uint32_t rw[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
          for (int j = 0; j < 4; j++) {
            rv[2 * j] = __uint_as_float(rw[j] << 16);
            rv[2 * j + 1] = __uint_as_float(rw[j] & 0xffff0000u);
          }
        }
        const uint32_t lw[4] = {l4.x, l4.y, l4.z, l4.w}, gw[4] = {g4.x, g4.y, g4.z, g4.w};
        float o[8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float a0 = __uint_as_float(lw[j] << 16) + rv[2 * j], a1 = __uint_as_float(lw[j] & 0xffff0000u) + rv[2 * j + 1];
          const float s0 = bf2f(f2bf(a0)), s1 = bf2f(f2bf(a1));       // the bf16 residual stream's sum
          ss[t] += s0 * s0 + s1 * s1;
          o[2 * j] = s0 * __uint_as_float(gw[j] << 16);
          o[2 * j + 1] = s1 * __uint_as_float(gw[j] & 0xffff0000u);
        }
        *(float4 *)&s_x[t][kk] = make_float4(o[0], o[1], o[2], o[3]);
        *(float4 *)&s_x[t][kk + 4] = make_float4(o[4], o[5], o[6], o[7]);
      }
      __syncthreads();
      // W: lane j takes the tile's columns 8j .. 8j + 7 and 256 further on; every load of the warp's RPW rows is
      // issued before the arithmetic (a warp reads 512 consecutive bytes of a row per load)
      constexpr int KI = ST_KT / 256;
      uint4 w4[RPW][KI];
#pragma unroll
      for (int r = 0; r < RPW; r++) {
        const uint16_t *wr = W + (size_t)min(n0 + r, N - 1) * H + (size_t)c * ck + k0;
#pragma unroll
        for (int i = 0; i < KI; i++)
          w4[r][i] = (lane * 8 + i * 256 < kt) ? __ldg((const uint4 *)(wr + lane * 8 + i * 256)) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int r = 0; r < RPW; r++) {
#pragma unroll
        for (int i = 0; i < KI; i++) {
          const int kk = lane * 8 + i * 256;
          if (kk >= kt) continue;
          const uint32_t wv[4] = {w4[r][i].x, w4[r][i].y, w4[r][i].z, w4[r][i].w};
          float wf[8];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            wf[2 * j] = __uint_as_float(wv[j] << 16);
            wf[2 * j + 1] = __uint_as_float(wv[j] & 0xffff0000u);
          }
#pragma unroll
          for (int t = 0; t < ST_MAXT; t++) {
            if (t >= T) continue;
            const float4 a = *(const float4 *)&s_x[t][kk], b = *(const float4 *)&s_x[t][kk + 4];
            acc[r][t] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y +
                         wf[6] * b.z + wf[7] * b.w;
          }
        }
      }
      __syncthreads();
    }
  }
  // the row sums of squares: each thread's share, then the block's
#pragma unroll
  for (int t = 0; t < ST_MAXT; t++) {
    float v = ss[t];
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) s_ss[warp][t] = v;
  }
  __syncthreads();
  float rinv[ST_MAXT];
#pragma unroll
  for (int t = 0; t < ST_MAXT; t++) {
    float v = 0.f;
    for (int w = 0; w < NW; w++) v += s_ss[w][t];
    rinv[t] = rsqrtf(v / (float)H + eps);
  }
#pragma unroll
  for (int r = 0; r < RPW; r++) {
#pragma unroll
    for (int t = 0; t < ST_MAXT; t++) {
      float v = acc[r][t];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0 && t < T && n0 + r < N) y[(size_t)t * N + n0 + r] = v * rinv[t];
    }
  }
  if (stamps != nullptr) {
    __syncthreads();
    if (threadIdx.x == 0) atomicMax((unsigned long long *)&stamps[nch], (unsigned long long)gtime());
  }
}


// ------------------------------------------------------------ the lockstep's exchange (both stations at once)
// Each station sends its own partial rows P [T, H] and receives the peer's, in nch chunks; chunk c's slot holds the
// chunk's values (wire 0: BF16; wire 1: int8 with one float scale per row and X_QG columns, scale = amax / 127,
// round to nearest) and a 32-byte trailer {cks0, cks1, owner, seq}: the sender's checksums of its replicated input
// (k_cksum: 64-bit sums of its BF16 words, plain and position-weighted), its owner table's checksum, and seq last
// (the receiver polls it). Both stations sum Q(P_A) + Q(P_B) with Q the wire's rounding (a station rounds its own
// partial too), so both get the same bits; a receiver whose own checksums differ from the trailer's counts a desync.
static constexpr int X_QG = 32;
static constexpr int X_MAXT = 16384;               // (rows: decode blocks and prompt chunks alike)

__host__ __device__ inline size_t x_payload(int T, int ck, int wire) {
  return wire ? (size_t)T * ck + (size_t)T * (ck / X_QG) * 4 : (size_t)T * ck * 2;
}
__host__ __device__ inline size_t x_slot(int T, int ck, int wire) { return (x_payload(T, ck, wire) + 32 + 255) / 256 * 256; }

// checksums of n BF16 words into out[0], out[1] (zeroed by the launcher): sum of words and sum of (i + 1) * word, mod
// 2^64 (integer sums: any order gives the same value)
__global__ void k_cksum(const uint16_t *x, int n, unsigned long long *out, const long long *nrows, int row_elems,
                        long long row0, uint64_t *stamps = nullptr, const uint64_t *seq_ctr = nullptr, uint64_t tag = 0,
                        unsigned stamp_mask = 0u) {
  if (stamps != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {   // lean X2's phase stamps: [0] h ready (this
    const uint64_t seq = tag + (seq_ctr != nullptr ? *(const volatile uint64_t *)seq_ctr * 256ull : 0ull);   // kernel
    if (stamp_mask == 0u || ((seq >> 8) & stamp_mask) == 0ull) stamps[0] = gtime();   // starts when h is), latched
  }
  if (nrows != nullptr) {                       // only the step's real rows (a graph's padding rows hold leftovers);
    // x starts at the batch's row row0 (a decode split runs a batch as calls of a few rows each)
    const long long m = (*(const volatile long long *)nrows - row0) * (long long)row_elems;
    if (m < n) n = (int)(m > 0 ? m : 0);
  }
  unsigned long long a = 0, b = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const unsigned long long w = x[i];
    a += w;
    b += (unsigned long long)(i + 1) * w;
  }
  for (int o = 16; o; o >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, o);
    b += __shfl_xor_sync(0xffffffffu, b, o);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(out, a);
    atomicAdd(out + 1, b);
  }
}

// k_cksum with 16-byte loads on a grid that fills the GPU (duok_cksum_mode(1), K31_LS_CKSUM_V): the same two sums mod 2^64,
// word i weighted by i + 1, so any grid and any order give k_cksum's bits. A prompt chunk's h (8,192 x 7,168 words) took
// k_cksum 2.2 ms on 64 blocks of the SIDE_PRIO stream, which held 64 SMs as MegaMoE's first slice began (its last CTAs
// started when k_cksum ended: +1.1 ms a layer, LC2X's P8 trace); here ~30 us. Unit u holds words 8u .. 8u + 7, so it adds
// s = sum w_j to a and (8u + 1) s + sum j w_j to b; the n % 8 last words one by one; one atomicAdd pair per block.
static constexpr int CKV_THREADS = 256, CKV_UNROLL = 4;
__global__ void __launch_bounds__(CKV_THREADS) k_cksum_v(const uint16_t *x, int n, unsigned long long *out,
                                                        const long long *nrows, int row_elems, long long row0,
                                                        uint64_t *stamps, const uint64_t *seq_ctr, uint64_t tag,
                                                        unsigned stamp_mask) {
  if (stamps != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {   // (as k_cksum: [0] h ready, latched)
    const uint64_t seq = tag + (seq_ctr != nullptr ? *(const volatile uint64_t *)seq_ctr * 256ull : 0ull);
    if (stamp_mask == 0u || ((seq >> 8) & stamp_mask) == 0ull) stamps[0] = gtime();
  }
  if (nrows != nullptr) {
    const long long m = (*(const volatile long long *)nrows - row0) * (long long)row_elems;
    if (m < n) n = (int)(m > 0 ? m : 0);
  }
  const uint4 *x4 = reinterpret_cast<const uint4 *>(x);
  const long long n8 = n >> 3, stride = (long long)gridDim.x * CKV_THREADS;
  unsigned long long a = 0, b = 0;
  for (long long u0 = (long long)blockIdx.x * CKV_THREADS + threadIdx.x; u0 < n8; u0 += CKV_UNROLL * stride) {
    uint4 v[CKV_UNROLL];
#pragma unroll
    for (int q = 0; q < CKV_UNROLL; q++) {
      const long long u = u0 + q * stride;
      v[q] = u < n8 ? x4[u] : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int q = 0; q < CKV_UNROLL; q++) {
      const long long u = u0 + q * stride;
      const uint32_t w[4] = {v[q].x, v[q].y, v[q].z, v[q].w};
      unsigned long long s = 0, t = 0;
#pragma unroll
      for (int k = 0; k < 4; k++) {                                  // words 2k (low half) and 2k + 1 (high half)
        const unsigned long long lo = w[k] & 0xFFFFu, hi = w[k] >> 16;
        s += lo + hi;
        t += (unsigned long long)(2 * k) * lo + (unsigned long long)(2 * k + 1) * hi;
      }
      if (u < n8) {
        a += s;
        b += (unsigned long long)(8 * u + 1) * s + t;
      }
    }
  }
  const long long tail = (long long)n - 8 * n8;                     // (n % 8 words: block 0's first threads)
  if (blockIdx.x == 0 && threadIdx.x < tail) {
    const long long i = 8 * n8 + threadIdx.x;
    const unsigned long long w = x[i];
    a += w;
    b += (unsigned long long)(i + 1) * w;
  }
  for (int o = 16; o; o >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, o);
    b += __shfl_xor_sync(0xffffffffu, b, o);
  }
  __shared__ unsigned long long part[CKV_THREADS / 32][2];
  if ((threadIdx.x & 31) == 0) {
    part[threadIdx.x >> 5][0] = a;
    part[threadIdx.x >> 5][1] = b;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    a = b = 0;
#pragma unroll
    for (int i = 0; i < CKV_THREADS / 32; i++) {
      a += part[i][0];
      b += part[i][1];
    }
    atomicAdd(out, a);
    atomicAdd(out + 1, b);
  }
}

// k_cksum for a decode call's rows, in one block: the same two sums (its shared memory takes the parts, so `out` is
// written once, without a memset before it). In a CUDA graph that memset, a node of its own, and the kernel behind it
// found no SM before MegaMoE's end, and the band finish (its trailer carries the checksums) waited for them: 4 us of
// every layer (L14a)
__global__ void k_cksum1(const uint16_t *x, int n, unsigned long long *out, const long long *nrows, int row_elems,
                         long long row0, uint64_t *stamps, const uint64_t *seq_ctr, uint64_t tag, unsigned stamp_mask) {
  if (stamps != nullptr && threadIdx.x == 0) {                      // lean X2's phase stamps: [0] h ready (k_cksum's)
    const uint64_t seq = tag + (seq_ctr != nullptr ? *(const volatile uint64_t *)seq_ctr * 256ull : 0ull);
    if (stamp_mask == 0u || ((seq >> 8) & stamp_mask) == 0ull) stamps[0] = gtime();
  }
  if (nrows != nullptr) {
    const long long m = (*(const volatile long long *)nrows - row0) * (long long)row_elems;
    if (m < n) n = (int)(m > 0 ? m : 0);
  }
  __shared__ unsigned long long part[32][2];
  const int warp = threadIdx.x >> 5;
  unsigned long long a = 0, b = 0;
#pragma unroll 4
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const unsigned long long w = x[i];
    a += w;
    b += (unsigned long long)(i + 1) * w;
  }
#pragma unroll 1
  for (int o = 16; o; o >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, o);
    b += __shfl_xor_sync(0xffffffffu, b, o);
  }
  if ((threadIdx.x & 31) == 0) {
    part[warp][0] = a;
    part[warp][1] = b;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    a = b = 0;
#pragma unroll 1
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) {
      a += part[w][0];
      b += part[w][1];
    }
    out[0] = a;
    out[1] = b;
  }
}

// one int8 group: 32 values of a row (one per lane) -> code, the group's scale (every lane gets it)
DEV int8_t x_q8(float v, float &sc) {
  float a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  sc = a > 0.f ? a / 127.f : 1.f;
  return (int8_t)max(-127, min(127, __float2int_rn(v / sc)));
}

// A lockstep forward's wait (a receive for the peer's message, a send for the proxy's ack), every 256 spins or so:
// 0 = go on; 1 = this wait's bound is over (timeout_ns, or status [10] ms if that is longer: a grace the host gives an
// epoch's first forward), the first of its forward: the one that counts it; 2 = another wait of the same forward already
// gave up (status [9] = F): one bound per forward, not one per layer, when a station is gone. F is the forward's number
// (seq >> 8), 0 without a forward counter (tests with an 8-word status: the bound alone); the first give-up of a forward
// writes F into status [9] for the rest and for the host (duomode.py)
DEV int x_give_up(uint64_t t0, uint64_t timeout_ns, unsigned *status, unsigned F) {
  if (F != 0u && status != nullptr) {
    if (*(const volatile unsigned *)(status + 9) == F) return 2;
    const uint64_t g = (uint64_t)*(const volatile unsigned *)(status + 10) * 1000000ull;
    if (g > timeout_ns) timeout_ns = g;
  }
  if (gtime() - t0 <= timeout_ns) return 0;
  return F != 0u && status != nullptr && atomicExch(status + 9, F) == F ? 2 : 1;
}

// the sender: X_BPC blocks per chunk write the chunk's slot (16-byte words; int8: one warp per 32-value group), and
// the chunk's last block to finish (a counter per chunk, back to 0 after) writes the trailer and rings the doorbell
static constexpr int X_BPC = 8;
__global__ void k_x_send(const uint16_t *src, int T, int H, int nch, int wire, uint8_t *send, uint32_t send_off,
                         duo_bell *bells, uint64_t seq, const unsigned long long *cks, unsigned long long owner,
                         uint64_t *stamps, const uint64_t *seq_ctr, uint64_t dst_base, int *cnt, uint64_t timeout_ns,
                         unsigned *status, const unsigned long long *owner_p, unsigned stamp_mask, int seq_col) {
  if (seq_ctr != nullptr) seq += *(const volatile uint64_t *)seq_ctr * 256ull;   // (step count x 256 + layer tag)
  // stamps only on latched forwards (stamp_mask 0: every one): both stations latch the same forwards
  if (stamps != nullptr && stamp_mask != 0u && ((seq >> 8) & stamp_mask) != 0ull) stamps = nullptr;
  const int c = blockIdx.x / X_BPC, part = blockIdx.x % X_BPC, ck = H / nch;
  const size_t slot = x_slot(T, ck, wire);
  uint8_t *dst = send + c * slot;
  if (!wire) {
    const int n8 = T * ck / 8;
    for (int i = part * blockDim.x + threadIdx.x; i < n8; i += X_BPC * blockDim.x) {
      const int t = i / (ck / 8), k8 = i - t * (ck / 8);
      ((uint4 *)dst)[i] = *(const uint4 *)(src + (size_t)t * H + (size_t)c * ck + k8 * 8);
    }
  } else {
    float *scales = (float *)(dst + (size_t)T * ck);
    const int ng = ck / X_QG, lane = threadIdx.x & 31, wpb = blockDim.x / 32;
    for (int gi = part * wpb + threadIdx.x / 32; gi < T * ng; gi += X_BPC * wpb) {
      const int t = gi / ng, q = gi - t * ng;
      float sc;
      const int8_t v = x_q8(bf2f(src[(size_t)t * H + (size_t)c * ck + q * X_QG + lane]), sc);
      dst[(size_t)t * ck + q * X_QG + lane] = (uint8_t)v;
      if (lane == 0) scales[gi] = sc;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(cnt + c, 1) == X_BPC - 1) {                      // the chunk's last block: trailer and doorbell
      cnt[c] = 0;
      __threadfence();
      uint8_t *tr = dst + x_payload(T, ck, wire);
      st_rlx64(tr, cks ? cks[0] : 0ull);
      st_rlx64(tr + 8, cks ? cks[1] : 0ull);
      st_rlx64(tr + 16, owner_p != nullptr ? *(const volatile unsigned long long *)owner_p : owner);
      __threadfence_system();
      st_rlx64(tr + 24, seq);
      __threadfence_system();
      duo_bell *b = bells + c;
      // the proxy must have read this bell's last ring (the station ahead of its peer rings layer after layer)
      const uint64_t prev = ld_acq(&b->seq);                         // (host memory: system-scope acquire loads)
      if (ld_acq(&b->ack) != prev) {
        if (status != nullptr) atomicAdd(status + 4, 1u);              // [4] rings that waited for the proxy
        const uint64_t t0 = gtime();
        while (ld_acq(&b->ack) != prev)
          if (gtime() - t0 > timeout_ns) {
            if (status != nullptr) atomicAdd(status + 3, 1u);          // [3] ... and gave up (that ring is lost)
            break;
          }
      }
      st_rlx32(&b->len, (uint32_t)(x_payload(T, ck, wire) + 32));
      st_rlx32(&b->src_off, (uint32_t)(send_off + c * slot));
      st_rlx64(&b->dst_off, dst_base + (uint64_t)(c * slot));
      __threadfence_system();
      // the bell's value counts its rings (the proxy posts when it changes): the calls of a layer carry one message
      // sequence, so ringing with it posted only the first call of each layer
      st_rlx64(&b->seq, prev + 1);
      if (stamps != nullptr) {
        stamps[c] = gtime();
        if (seq_col >= 0) stamps[seq_col] = seq;     // which forward and layer these stamps are (both stations alike)
      }
    }
  }
}

// The sender of a ring-mode channel (duo_chan.ring = K): bpc blocks per chunk copy the partial (one at decode sizes:
// no counter between blocks), then one thread writes the trailer (cks, the plan word read at run time, seq; the NIC
// copies the message whole and in order, so no fence between its fields), the descriptor into slot prev % K of the
// bell's ring, ONE system fence, and the ring. prev and the proxy's ack as last read live in device memory (ringst:
// [2c] rings so far, [2c + 1] ack as read): the host's ack is read only when K rings are outstanding, so the common
// ring has no host-memory round trip. Stamps on latched forwards as k_x_send.
__global__ void k_x_send_ring(const uint16_t *src, int T, int H, int nch, int wire, uint8_t *send, uint32_t send_off,
                              uint8_t *bells, uint32_t bell_stride, uint32_t ring_k, uint64_t *ringst, uint64_t seq,
                              const unsigned long long *cks, const unsigned long long *owner_p, uint64_t *stamps,
                              const uint64_t *seq_ctr, uint64_t dst_base, int *cnt, uint64_t timeout_ns,
                              unsigned *status, unsigned stamp_mask, int seq_col, int bpc) {
  if (seq_ctr != nullptr) seq += *(const volatile uint64_t *)seq_ctr * 256ull;
  if (stamps != nullptr && stamp_mask != 0u && ((seq >> 8) & stamp_mask) != 0ull) stamps = nullptr;
  const bool word = (ring_k & DUO_RING_WORD) != 0u, word_async = (ring_k & DUO_RING_ASYNC) != 0u;
  ring_k = DUO_RING_K(ring_k);
  const int c = blockIdx.x / bpc, part = blockIdx.x % bpc, ck = H / nch;
  const size_t slot = x_slot(T, ck, wire);
  uint8_t *dst = send + c * slot;
  if (src == nullptr) {
    // (no source: the payload is in the slot already, written by the kernel before this one on the stream, e.g. the
    // late tier's take with K31_LATE_SENDFUSE; a kernel boundary orders it before the fence and the ring below)
  } else if (!wire) {
    const int n8 = T * ck / 8;
    for (int i = part * blockDim.x + threadIdx.x; i < n8; i += bpc * blockDim.x) {
      const int t = i / (ck / 8), k8 = i - t * (ck / 8);
      ((uint4 *)dst)[i] = *(const uint4 *)(src + (size_t)t * H + (size_t)c * ck + k8 * 8);
    }
  } else {
    float *scales = (float *)(dst + (size_t)T * ck);
    const int ng = ck / X_QG, lane = threadIdx.x & 31, wpb = blockDim.x / 32;
    for (int gi = part * wpb + threadIdx.x / 32; gi < T * ng; gi += bpc * wpb) {
      const int t = gi / ng, q = gi - t * ng;
      float sc;
      const int8_t v = x_q8(bf2f(src[(size_t)t * H + (size_t)c * ck + q * X_QG + lane]), sc);
      dst[(size_t)t * ck + q * X_QG + lane] = (uint8_t)v;
      if (lane == 0) scales[gi] = sc;
    }
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  if (bpc > 1) {                                                   // the chunk's last block rings
    __threadfence();
    if (atomicAdd(cnt + c, 1) != bpc - 1) return;
    cnt[c] = 0;
    __threadfence();
  }
  uint8_t *tr = dst + x_payload(T, ck, wire);
  st_rlx64(tr, cks ? cks[0] : 0ull);
  st_rlx64(tr + 8, cks ? cks[1] : 0ull);
  st_rlx64(tr + 16, *(const volatile unsigned long long *)owner_p);
  st_rlx64(tr + 24, seq);
  duo_bell *b = (duo_bell *)(bells + (size_t)c * bell_stride);
  uint64_t *rs = ringst + 2 * c;
  const uint64_t prev = rs[0];
  if (prev + 1 - rs[1] > (uint64_t)ring_k) {                       // slot prev % K may be unread: the proxy's ack
    uint64_t a = ld_acq(&b->ack);                                  // (one host read per K rings when it keeps up)
    if (prev + 1 - a > (uint64_t)ring_k) {
      if (status != nullptr) atomicAdd(status + 4, 1u);            // [4] rings that waited for the proxy
      const unsigned F = seq_ctr != nullptr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
      const uint64_t t0 = gtime();
      while (prev + 1 - a > (uint64_t)ring_k) {
        const int g = x_give_up(t0, timeout_ns, status, F);
        if (g) {
          if (g == 1 && status != nullptr) atomicAdd(status + 3, 1u);   // [3] ... and gave up (that ring overwrites)
          break;
        }
        a = ld_acq(&b->ack);
      }
    }
    rs[1] = a;
  }
  uint8_t *dd = (uint8_t *)(b + 1) + (size_t)(prev % ring_k) * 16;
  if (word) {                                                      // one store rings (dst_base + c * slot = the source's)
    ring_word(dd, DUO_RING_WORDV(prev + 1, x_payload(T, ck, wire) + 32, send_off + c * slot), word_async);
  } else {
    st_rlx64(dd, (uint64_t)(uint32_t)(x_payload(T, ck, wire) + 32) | ((uint64_t)(uint32_t)(send_off + c * slot) << 32));
    st_rlx64(dd + 8, dst_base + (uint64_t)(c * slot));
    __threadfence_system();                                        // the message and the descriptor before the ring
    st_rlx64(&b->seq, prev + 1);
  }
  rs[0] = prev + 1;
  if (stamps != nullptr) {
    stamps[c] = gtime();
    if (seq_col >= 0) stamps[seq_col] = seq;
  }
}

// the receiver: out [T, H] BF16 = bf16(Q(own) + Q(peer)), chunk by chunk as the trailers land; X_BPC blocks per
// chunk, each waiting for its chunk's trailer. The sum is two rounded products (int8) or values (BF16) and one add,
// written so the compiler fuses nothing: both stations get the same bits. status: [0] timeouts, [1] checksum
// mismatches (desync), [2] owner-table mismatches (counted once per chunk; the plan words' low 56 bits: the top byte
// is the peer's control byte, which goes into status [12 + (F & 3)] with the forward's low 24 bits, lockstep.py
// peer_byte). A receive that gives up (x_give_up) sums this station's own partial alone (the peer's as zero).
// stamps (may be null): [c] when chunk c's trailer was seen, [nch] the last block's end (atomicMax)
__global__ void k_x_recv(const uint8_t *land, int T, int H, int nch, int wire, const uint16_t *own, uint64_t seq,
                         const unsigned long long *my_cks, unsigned long long my_owner, uint16_t *out,
                         uint64_t *stamps, uint64_t timeout_ns, unsigned *status, const uint64_t *seq_ctr,
                         const uint16_t *hsrc, int hcols, const long long *nrows, long long row0, uint8_t *dump,
                         int dump_rows, const unsigned long long *owner_p, unsigned stamp_mask, int seq_col, int bpc,
                         int nofence) {
  if (seq_ctr != nullptr) seq += *(const volatile uint64_t *)seq_ctr * 256ull;
  if (stamps != nullptr && stamp_mask != 0u && ((seq >> 8) & stamp_mask) != 0ull) stamps = nullptr;
  if (owner_p != nullptr) my_owner = *(const volatile unsigned long long *)owner_p;   // the station's plan word now
  const int c = blockIdx.x / bpc, part = blockIdx.x % bpc, ck = H / nch;
  const uint8_t *src = land + c * x_slot(T, ck, wire);
  const uint8_t *tr = src + x_payload(T, ck, wire);
  __shared__ int ok, dumpit;
  __shared__ unsigned long long dk[2];
  if (threadIdx.x == 0) {
    dumpit = 0;
    // the NIC writes the slot: poll it with system-scope acquire loads (a plain volatile poll could keep reading a
    // stale line while the write had landed: the station ahead of its peer never saw its early calls arrive)
    const volatile uint64_t *ps = (const volatile uint64_t *)(tr + 24);
    const unsigned F = seq_ctr != nullptr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    const uint64_t t0 = gtime();
    unsigned sp = 0u;
    ok = 1;
    while (ld_acq(ps) != seq) {
      if ((++sp & 255u) != 0u) continue;
      const int g = x_give_up(t0, timeout_ns, status, F);
      if (g == 0) continue;
      if (g == 1 && (F != 0u || part == 0)) {   // [0] timeouts; [5] / [6] the sequence expected / found (low 32 bits)
        atomicAdd(status, 1u);
        atomicExch(status + 5, (unsigned)seq);
        atomicExch(status + 6, (unsigned)ld_acq(ps));
      }
      ok = 0;
      break;
    }
    // the payload's reads after the trailer's, at system scope. (round 12, K31_LS_RECV_NOFENCE=1: no fence; ld.acquire.sys
    // is the whole acquire: a strong load and the SM's L1 lines dropped; the payload is read past L1 (__ldcg). A system
    // fence only adds a store-side wait over C2C: 0.5 us quiet, more beside copies.)
    if (!nofence) __threadfence_system();
    if (ok && part == 0) {
      const volatile uint64_t *pt = (const volatile uint64_t *)tr;
      if (my_cks != nullptr && (pt[0] != my_cks[0] || pt[1] != my_cks[1])) {
        atomicAdd(status + 1, 1u);
        // [7] the first mismatch's sequence (step x 256 + layer tag); its block dumps the call's input rows
        if (atomicCAS(status + 7, 0u, (unsigned)seq) == 0u && dump != nullptr && hsrc != nullptr) {
          dumpit = 1;
          dk[0] = pt[0];
          dk[1] = pt[1];
        }
      }
      if (((pt[2] ^ my_owner) & 0x00ffffffffffffffull) != 0ull) atomicAdd(status + 2, 1u);
      // (the first MoE layer's only, tag 1 or 129: every message of a forward carries the same byte, and a kernel's end
      // waits for its store to host memory, 0.9 us)
      if (F != 0u && (seq & 127ull) == 1ull)
        *(volatile unsigned *)(status + 12 + (F & 3u)) = ((F & 0xffffffu) << 8) | (unsigned)(pt[2] >> 56);
      if (stamps != nullptr) {
        stamps[c] = gtime();
        if (seq_col >= 0 && part == 0) stamps[seq_col] = seq;
      }
    }
  }
  __syncthreads();
  if (dumpit) {                                 // header (128 bytes) then the call's first rows of h, BF16
    const int rows = T < dump_rows ? T : dump_rows;
    const size_t words = (size_t)rows * hcols;
    uint16_t *dst = (uint16_t *)(dump + 128);
    for (size_t i = threadIdx.x; i < words; i += blockDim.x) dst[i] = hsrc[i];
    __syncthreads();
    if (threadIdx.x == 0) {
      volatile unsigned long long *hd = (volatile unsigned long long *)dump;
      hd[1] = seq;
      hd[2] = (unsigned long long)T;
      hd[3] = nrows != nullptr ? (unsigned long long)*(const volatile long long *)nrows : ~0ull;
      hd[4] = (unsigned long long)row0;
      hd[5] = (unsigned long long)rows;
      hd[6] = dk[0];
      hd[7] = dk[1];
      hd[8] = my_cks[0];
      hd[9] = my_cks[1];
      hd[10] = (unsigned long long)hcols;
      __threadfence_system();
      hd[0] = 0x4C53444D50ull;                  // "LSDMP": the dump is complete
      __threadfence_system();
    }
  }
  const bool got = ok != 0;                       // (else this station's own partial alone)
  if (!wire) {
    const int n8 = T * ck / 8;
    for (int i = part * blockDim.x + threadIdx.x; i < n8; i += bpc * blockDim.x) {
      const int t = i / (ck / 8), k8 = i - t * (ck / 8);
      const size_t at = (size_t)t * H + (size_t)c * ck + k8 * 8;
      const uint4 o = *(const uint4 *)(own + at), p = got ? __ldcg((const uint4 *)src + i) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t o4[4] = {o.x, o.y, o.z, o.w}, p4[4] = {p.x, p.y, p.z, p.w};
      uint32_t r4[4];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const uint16_t lo = f2bf(__fadd_rn(bf2f(o4[h] & 0xffff), bf2f(p4[h] & 0xffff)));
        const uint16_t hi = f2bf(__fadd_rn(bf2f(o4[h] >> 16), bf2f(p4[h] >> 16)));
        r4[h] = (uint32_t)lo | ((uint32_t)hi << 16);
      }
      *(uint4 *)(out + at) = make_uint4(r4[0], r4[1], r4[2], r4[3]);
    }
  } else {
    const float *scales = (const float *)(src + (size_t)T * ck);
    const int ng = ck / X_QG, lane = threadIdx.x & 31, wpb = blockDim.x / 32;
    for (int gi = part * wpb + threadIdx.x / 32; gi < T * ng; gi += bpc * wpb) {
      const int t = gi / ng, q = gi - t * ng;
      const size_t at = (size_t)t * H + (size_t)c * ck + q * X_QG + lane;
      float sc_own;
      const int8_t qo = x_q8(bf2f(own[at]), sc_own);                 // the own partial through the same rounding
      const float po = __fmul_rn((float)qo, sc_own);
      const float pv = got ? __fmul_rn((float)(int8_t)__ldcg((const unsigned char *)src + (size_t)t * ck + q * X_QG +
                                                            lane), __ldcg(scales + gi)) : 0.f;
      out[at] = f2bf(__fadd_rn(po, pv));
    }
  }
  __syncthreads();
  if (stamps != nullptr && threadIdx.x == 0) atomicMax((unsigned long long *)&stamps[nch], (unsigned long long)gtime());
}

// ------------------------------------------------------------------------------------ N-way canonical FP32 receive
// Cross-station determinism contract (docs/nway-reduction.md):
//   Every station sums the exact same N wire-rounded partials in strict global rank order 0 -> 1 -> ... -> N - 1
//   using explicit FP32 __fadd_rn (no FMA contraction, no intermediate BF16 rounding) and a single round-to-nearest-even
//   BF16 conversion at the end. Peer slot p (0 .. N - 2) holds global rank (p < me ? p : p + 1).
struct XRecvNArgs {
  const uint8_t *peers[DUO_MAX_PEERS];   // peers[0..n_ranks-2]: landing slot base per peer (canonical rank order)
  const uint16_t *own;                   // [T, H] BF16
  const unsigned long long *my_cks;      // [2] checksums of h (or nullptr)
  const unsigned long long *owner_p;     // plan word pointer (or nullptr -> my_owner)
  uint16_t *out;                         // [T, H] BF16 output
  uint64_t *stamps;                      // [nch + 2] (or nullptr)
  unsigned *status;                      // [12 + 4 * P]
  const uint64_t *seq_ctr;               // forward counter (or nullptr)
  const uint16_t *hsrc;                  // dump h source (or nullptr)
  const long long *nrows;                // step real rows (or nullptr)
  uint8_t *dump;                         // mapped dump buffer (or nullptr)
  uint64_t seq;                          // tag (+ *seq_ctr * 256)
  unsigned long long my_owner;           // fallback if owner_p == nullptr
  uint64_t timeout_ns;
  long long row0;
  int T, H, nch, wire;
  int hcols, dump_rows;
  unsigned stamp_mask;
  int seq_col;
  int n_ranks;                           // 2 .. 8
  int me;                                // 0 .. n_ranks - 1
};

template <int NR>
DEV float x_reduce_f32([[maybe_unused]] int nr, int me, float vo, const float *vp) {
  if constexpr (NR > 0) {
    float acc = (me == 0) ? vo : vp[0];
#pragma unroll
    for (int r = 1; r < NR; r++) {
      const float v = (r == me) ? vo : vp[r < me ? r : r - 1];
      acc = __fadd_rn(acc, v);
    }
    return acc;
  } else {
    float acc = (me == 0) ? vo : vp[0];
    for (int r = 1; r < nr; r++) {
      const float v = (r == me) ? vo : vp[r < me ? r : r - 1];
      acc = __fadd_rn(acc, v);
    }
    return acc;
  }
}

template <int NR>
__global__ void k_x_recv_n(XRecvNArgs a, int bpc) {
  constexpr int NP_CAP = NR > 0 ? NR - 1 : DUO_MAX_PEERS;
  const int nr = NR > 0 ? NR : a.n_ranks;
  const int np = nr - 1;
  uint64_t seq = a.seq;
  if (a.seq_ctr != nullptr) seq += *(const volatile uint64_t *)a.seq_ctr * 256ull;
  uint64_t *stamps = a.stamps;
  if (stamps != nullptr && a.stamp_mask != 0u && ((seq >> 8) & a.stamp_mask) != 0ull) stamps = nullptr;
  const unsigned long long my_owner = a.owner_p != nullptr ? *(const volatile unsigned long long *)a.owner_p : a.my_owner;
  const int c = blockIdx.x / bpc, part = blockIdx.x % bpc, ck = a.H / a.nch;
  const size_t sl = x_slot(a.T, ck, a.wire), pay = x_payload(a.T, ck, a.wire);
  __shared__ uint32_t s_ok_mask;
  __shared__ int dumpit;
  __shared__ unsigned long long dk[2];
  if (threadIdx.x == 0) {
    dumpit = 0;
    const unsigned F = a.seq_ctr != nullptr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    const uint64_t t0 = gtime();
    unsigned sp = 0u;
    uint32_t pending = (1u << np) - 1u;
    uint32_t got_mask = 0u;
    while (pending != 0u) {
      for (int p = 0; p < np; p++) {
        if (!(pending & (1u << p))) continue;
        const uint8_t *tr = a.peers[p] + c * sl + pay;
        if (ld_acq(tr + 24) == seq) {
          got_mask |= (1u << p);
          pending &= ~(1u << p);
        }
      }
      if (pending == 0u) break;
      if ((++sp & 255u) != 0u) continue;
      const int g = x_give_up(t0, a.timeout_ns, a.status, F);
      if (g == 0) continue;
      if (g == 1 && (F != 0u || part == 0) && a.status != nullptr) {
        int mp = 0;
        while (mp < np && !(pending & (1u << mp))) mp++;
        const uint8_t *tr = a.peers[mp] + c * sl + pay;
        atomicAdd(a.status, 1u);
        atomicExch(a.status + 5, (unsigned)seq);
        atomicExch(a.status + 6, (unsigned)ld_acq(tr + 24));
      }
      break;
    }
    __threadfence_system();
    s_ok_mask = got_mask;
    if (part == 0) {
      for (int p = 0; p < np; p++) {
        if (!(got_mask & (1u << p))) continue;
        const volatile uint64_t *pt = (const volatile uint64_t *)(a.peers[p] + c * sl + pay);
        if (a.status != nullptr) {
          if (a.my_cks != nullptr && (pt[0] != a.my_cks[0] || pt[1] != a.my_cks[1])) {
            atomicAdd(a.status + 1, 1u);
            if (atomicCAS(a.status + 7, 0u, (unsigned)seq) == 0u && a.dump != nullptr && a.hsrc != nullptr) {
              dumpit = 1;
              dk[0] = pt[0];
              dk[1] = pt[1];
            }
          }
          if (((pt[2] ^ my_owner) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1u);
          if (F != 0u && (seq & 127ull) == 1ull)
            *(volatile unsigned *)(a.status + 12 + 4 * p + (F & 3u)) =
                ((F & 0xffffffu) << 8) | (unsigned)(pt[2] >> 56);
        }
      }
      if (pending == 0u && stamps != nullptr) {
        stamps[c] = gtime();
        if (a.seq_col >= 0) stamps[a.seq_col] = seq;
      }
    }
  }
  __syncthreads();
  if (dumpit) {
    const int rows = a.T < a.dump_rows ? a.T : a.dump_rows;
    const size_t words = (size_t)rows * a.hcols;
    uint16_t *dst = (uint16_t *)(a.dump + 128);
    for (size_t i = threadIdx.x; i < words; i += blockDim.x) dst[i] = a.hsrc[i];
    __syncthreads();
    if (threadIdx.x == 0) {
      volatile unsigned long long *hd = (volatile unsigned long long *)a.dump;
      hd[1] = seq;
      hd[2] = (unsigned long long)a.T;
      hd[3] = a.nrows != nullptr ? (unsigned long long)*(const volatile long long *)a.nrows : ~0ull;
      hd[4] = (unsigned long long)a.row0;
      hd[5] = (unsigned long long)rows;
      hd[6] = dk[0];
      hd[7] = dk[1];
      hd[8] = a.my_cks[0];
      hd[9] = a.my_cks[1];
      hd[10] = (unsigned long long)a.hcols;
      __threadfence_system();
      hd[0] = 0x4C53444D50ull;
      __threadfence_system();
    }
  }
  const uint32_t ok_mask = s_ok_mask;
  if (!a.wire) {
    const int n8 = a.T * ck / 8;
    for (int i = part * blockDim.x + threadIdx.x; i < n8; i += bpc * blockDim.x) {
      const int t = i / (ck / 8), k8 = i - t * (ck / 8);
      const size_t at = (size_t)t * a.H + (size_t)c * ck + k8 * 8;
      const uint4 o = *(const uint4 *)(a.own + at);
      const uint32_t o4[4] = {o.x, o.y, o.z, o.w};
      uint4 pv[NP_CAP];
#pragma unroll
      for (int p = 0; p < NP_CAP; p++) {
        if (NR > 0 || p < np) {
          const uint8_t *src = a.peers[p] + c * sl;
          pv[p] = (ok_mask & (1u << p)) ? __ldcg((const uint4 *)src + i) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
      uint32_t r4[4];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        float plo[NP_CAP], phi[NP_CAP];
#pragma unroll
        for (int p = 0; p < NP_CAP; p++) {
          if (NR > 0 || p < np) {
            const uint32_t w = (h == 0) ? pv[p].x : (h == 1) ? pv[p].y : (h == 2) ? pv[p].z : pv[p].w;
            plo[p] = bf2f(w & 0xffffu);
            phi[p] = bf2f(w >> 16);
          }
        }
        const uint16_t lo = f2bf(x_reduce_f32<NR>(nr, a.me, bf2f(o4[h] & 0xffffu), plo));
        const uint16_t hi = f2bf(x_reduce_f32<NR>(nr, a.me, bf2f(o4[h] >> 16), phi));
        r4[h] = (uint32_t)lo | ((uint32_t)hi << 16);
      }
      *(uint4 *)(a.out + at) = make_uint4(r4[0], r4[1], r4[2], r4[3]);
    }
  } else {
    const int ng = ck / X_QG, lane = threadIdx.x & 31, wpb = blockDim.x / 32;
    for (int gi = part * wpb + threadIdx.x / 32; gi < a.T * ng; gi += bpc * wpb) {
      const int t = gi / ng, q = gi - t * ng;
      const size_t at = (size_t)t * a.H + (size_t)c * ck + q * X_QG + lane;
      float sc_own;
      const int8_t qo = x_q8(bf2f(a.own[at]), sc_own);
      const float vo = __fmul_rn((float)qo, sc_own);
      float vp[NP_CAP];
#pragma unroll
      for (int p = 0; p < NP_CAP; p++) {
        if (NR > 0 || p < np) {
          if (ok_mask & (1u << p)) {
            const uint8_t *src = a.peers[p] + c * sl;
            const float *scales = (const float *)(src + (size_t)a.T * ck);
            vp[p] = __fmul_rn((float)(int8_t)__ldcg((const unsigned char *)src + (size_t)t * ck + q * X_QG + lane),
                              __ldcg(scales + gi));
          } else {
            vp[p] = 0.f;
          }
        }
      }
      a.out[at] = f2bf(x_reduce_f32<NR>(nr, a.me, vo, vp));
    }
  }
  __syncthreads();
  if (stamps != nullptr && threadIdx.x == 0)
    atomicMax((unsigned long long *)&stamps[a.nch], (unsigned long long)gtime());
}

// ------------------------------------------------------------------------------------ N-way KDA head-slice gather
// Variable-width column gather for K31_LS_KDA_HEADS (N > 2, kda_exchange): each station sends its own [T, cols[me]]
// BF16 head slice as a 1-chunk message; this kernel polls every peer p's trailer at peers[p] + T * cols[r_p] * 2,
// checks the plan word (low 56 bits) and control byte (per-peer status slot 12 + 4 * p + (F & 3)), and scatters own
// plus all arrived peers (zeros on Rule 5 timeout) into canonical [T, H_total] output at [col0[r] : col0[r] + cols[r]).
struct GatherArgsN {
  const uint8_t *peers[DUO_MAX_PEERS];   // peers[0..n_ranks-2]: landing slot base per peer (canonical rank order)
  const uint16_t *own;                   // [T, cols[me]] BF16
  const unsigned long long *owner_p;     // plan word pointer (or nullptr -> my_owner)
  uint16_t *out;                         // [T, H_total] BF16 output
  unsigned *status;                      // [12 + 4 * P] (or nullptr)
  const uint64_t *seq_ctr;               // forward counter (or nullptr)
  uint64_t seq;                          // tag (+ *seq_ctr * 256)
  unsigned long long my_owner;           // fallback if owner_p == nullptr
  uint64_t timeout_ns;
  int col0[DUO_MAX_PEERS + 1];           // starting column in out for global rank r (multiple of 8)
  int cols[DUO_MAX_PEERS + 1];           // column width for global rank r (multiple of 8)
  int T;                                 // rows (1 .. X_MAXT)
  int H_total;                           // output width (multiple of 8)
  int n_ranks;                           // 2 .. DUO_MAX_PEERS + 1
  int me;                                // 0 .. n_ranks - 1
};
static_assert(sizeof(GatherArgsN) == 200, "GatherArgsN ABI mismatch with duo/duolink.py");

__global__ void k_x_gather_n(GatherArgsN a, int bpc) {
  const int r = blockIdx.x / bpc, part = blockIdx.x % bpc;
  const int cols = a.cols[r], col0 = a.col0[r];
  const int c8 = cols / 8, n8 = a.T * c8;
  if (r == a.me) {
    for (int i = part * blockDim.x + threadIdx.x; i < n8; i += bpc * blockDim.x) {
      const int t = i / c8, k8 = i - t * c8;
      *(uint4 *)(a.out + (size_t)t * a.H_total + col0 + k8 * 8) = ((const uint4 *)a.own)[i];
    }
    return;
  }
  const int p = r < a.me ? r : r - 1;
  const uint8_t *src = a.peers[p];
  const uint8_t *tr = src + (size_t)a.T * cols * 2;
  __shared__ int ok;
  if (threadIdx.x == 0) {
    uint64_t seq = a.seq;
    if (a.seq_ctr != nullptr) seq += *(const volatile uint64_t *)a.seq_ctr * 256ull;
    const unsigned long long my_owner =
        a.owner_p != nullptr ? *(const volatile unsigned long long *)a.owner_p : a.my_owner;
    const unsigned F = a.seq_ctr != nullptr ? (unsigned)((seq >> 8) & 0x7fffffffull) : 0u;
    const volatile uint64_t *ps = (const volatile uint64_t *)(tr + 24);
    const uint64_t t0 = gtime();
    unsigned sp = 0u;
    ok = 1;
    while (ld_acq(ps) != seq) {
      if ((++sp & 255u) != 0u) continue;
      const int g = x_give_up(t0, a.timeout_ns, a.status, F);
      if (g == 0) continue;
      if (g == 1 && (F != 0u || part == 0) && a.status != nullptr) {
        atomicAdd(a.status, 1u);
        atomicExch(a.status + 5, (unsigned)seq);
        atomicExch(a.status + 6, (unsigned)ld_acq(ps));
      }
      ok = 0;
      break;
    }
    __threadfence_system();
    if (ok && part == 0 && a.status != nullptr) {
      const volatile uint64_t *pt = (const volatile uint64_t *)tr;
      if (((pt[2] ^ my_owner) & 0x00ffffffffffffffull) != 0ull) atomicAdd(a.status + 2, 1u);
      if (F != 0u && (seq & 127ull) == 1ull)
        *(volatile unsigned *)(a.status + 12 + 4 * p + (F & 3u)) =
            ((F & 0xffffffu) << 8) | (unsigned)(pt[2] >> 56);
    }
  }
  __syncthreads();
  const bool got = ok != 0;
  for (int i = part * blockDim.x + threadIdx.x; i < n8; i += bpc * blockDim.x) {
    const int t = i / c8, k8 = i - t * c8;
    const uint4 v = got ? __ldcg((const uint4 *)src + i) : make_uint4(0u, 0u, 0u, 0u);
    *(uint4 *)(a.out + (size_t)t * a.H_total + col0 + k8 * 8) = v;
  }
}

// A big message's thread blocks per chunk (both kernels of duok_x_send3 / duok_x_recv3): X_BPC, or with duok_x_blocks(n) one
// per 32 KiB of the chunk's payload, X_BPC .. n. A block's loop waits for memory once a value group, so eight of them took
// 2.9 ms each way for a prompt chunk of 8,192 rows
static int g_x_blocks = X_BPC;
static int g_x_recv_bpc = 0;                    // duok_x_recv_bpc: 0 = x_bpc's rule
static int x_bpc(int T, int ck, int wire) {
  const size_t want = (size_t)T * ck * (wire ? 1 : 2) / 32768;
  return want <= (size_t)X_BPC ? X_BPC : want >= (size_t)g_x_blocks ? g_x_blocks : (int)want;
}

#include <stdlib.h>
// K31_LS_RECV_NOFENCE=1 (off by default; round 12): no system fence behind a receiver's ld.acquire.sys of the peer's
// marker. The acquire load alone orders the reads after it; the fence only adds a store-side wait over C2C.
static int recv_nofence() {
  static const int v = [] {
    const char *e = getenv("K31_LS_RECV_NOFENCE");
    return e != nullptr && e[0] == '1' && e[1] == 0 ? 1 : 0;
  }();
  return v;
}

extern "C" {

// duok_x_recv3's blocks per chunk for the receives launched (or captured) while it is set: n in 1 .. X_BPC, 0 = x_bpc's
// rule (the default). Every block of a chunk polls the chunk's trailer and holds its SM until it lands or times out: the
// late tier's message needs fewer than eight (window LCU, engine/tests/bench_late_chain.py). Set around one's own
// launches only and back to 0 after (the kernel's loops take any count). Returns the value now in force.
int duok_x_recv_bpc(int n) {
  g_x_recv_bpc = n < 0 ? 0 : n > X_BPC ? X_BPC : n;
  return g_x_recv_bpc;
}

int duok_x_blocks(int n) {
  g_x_blocks = n < X_BPC ? X_BPC : n > 304 ? 304 : n;
  return g_x_blocks;
}

uint32_t duok_req_magic(void) { return REQ_MAGIC; }

int duok_req_peer(void *stream, const void *x, int T, int layer, const void *seq_ctr, void *send2, uint32_t src_off,
                  unsigned long long dst2, uint32_t land_off, const void *ids, int ids64, const void *w,
                  const void *pmap, const void *caps, void *sel, void *bell2_dev, void *status, void *stamps,
                  int ring, const void *row_map, const void *band_map) {
  if (T > 8) return (int)cudaErrorInvalidValue;
  k_req_peer<<<1, 256, 0, (cudaStream_t)stream>>>((const uint4 *)x, T, layer, (const uint64_t *)seq_ctr,
                                                  (uint8_t *)send2, src_off, dst2, land_off, ids, ids64,
                                                  (const float *)w, (const int32_t *)pmap, (const int32_t *)caps,
                                                  (int32_t *)sel, (duo_bell *)bell2_dev, (unsigned *)status,
                                                  (uint64_t *)stamps, ring, (const int32_t *)row_map,
                                                  (const int32_t *)band_map);
  return (int)cudaGetLastError();
}

int duok_fold(void *stream, const void *land_peer, int T, const void *seq_ctr, unsigned long long deadline_ns,
              void *msum, const void *ids, int ids64, const void *w, const void *pmap, const void *mean, void *stamps,
              int ring, void *status) {
  k_fold<<<1, 1024, 0, (cudaStream_t)stream>>>((const uint8_t *)land_peer, T, (const uint64_t *)seq_ctr, deadline_ns,
                                               (float *)msum, ids, ids64, (const float *)w, (const int32_t *)pmap,
                                               (const uint16_t *)mean, (uint64_t *)stamps, ring, (unsigned *)status);
  return (int)cudaGetLastError();
}

int duok_req_shared(void *stream, const void *h, int T, int layer, uint32_t mode, void *seq_ctr, void *send,
                    uint32_t land_off, void *bells_dev, uint32_t mbox_slots, void *stamps, int ring, void *status,
                    void *want, unsigned long long delay_ns) {
  k_req_shared<<<1, 256, 0, (cudaStream_t)stream>>>((const uint4 *)h, T, layer, mode, (uint64_t *)seq_ctr,
                                                    (uint8_t *)send, land_off, (duo_bell *)bells_dev, mbox_slots,
                                                    (uint64_t *)stamps, ring, (unsigned *)status, (uint64_t *)want,
                                                    delay_ns);
  return (int)cudaGetLastError();
}

int duok_ans_wait(void *stream, const void *trailer, const void *seq_ctr, void *status, unsigned long long timeout_ns,
                  void *stamps, int ring) {
  k_ans_wait<<<1, 1, 0, (cudaStream_t)stream>>>((const uint8_t *)trailer, (const uint64_t *)seq_ctr,
                                                (unsigned *)status, timeout_ns, (uint64_t *)stamps, ring);
  return (int)cudaGetLastError();
}

int duok_wait(void *stream, const void *req, uint32_t trailer_off, int T, int layer, uint32_t mode, int advance,
              void *seq_ctr, const void *rowmap, void *ids_out, void *w_out, void *stamps, int ring, int col,
              void *status, unsigned long long timeout_ns) {
  k_wait<<<1, 128, 0, (cudaStream_t)stream>>>((const uint8_t *)req, trailer_off, T, layer, mode, advance,
                                               (uint64_t *)seq_ctr, (const int32_t *)rowmap, (int64_t *)ids_out,
                                               (float *)w_out, (uint64_t *)stamps, ring, col, (unsigned *)status,
                                               timeout_ns);
  return (int)cudaGetLastError();
}

int duok_send(void *stream, void *trailer, uint32_t len, uint32_t tag, const void *seq_ctr, void *bell_dev,
              uint32_t src_off, unsigned long long dst_off, const void *dst_add, void *stamps, int ring, int col,
              void *status) {
  k_send<<<1, 1, 0, (cudaStream_t)stream>>>((uint8_t *)trailer, len, tag, (const uint64_t *)seq_ctr,
                                            (duo_bell *)bell_dev, src_off, dst_off, (const uint32_t *)dst_add,
                                            (uint64_t *)stamps, ring, col, (unsigned *)status);
  return (int)cudaGetLastError();
}

int duok_stamp(void *stream, const void *seq_ctr, void *stamps, int ring, int col) {
  k_stamp<<<1, 1, 0, (cudaStream_t)stream>>>((const uint64_t *)seq_ctr, (uint64_t *)stamps, ring, col);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------------------------- the dispatcher (B)
// A thread polls the mailbox ring (host memory the requester's NIC writes headers into, slot seq % slots) and
// launches the CUDA graph of each request's (mode, layer, T) on `stream`, in seq order; the graph's wait kernel then
// finds the request in the request slot. table[((mode & 3) * 256 + layer) * tmax1 + T]: a cudaGraphExec_t, or 0 (no
// graph: counted, the request is left unanswered and the requester times out).
struct Disp {
  uint64_t *seen = nullptr;     // per seq % nseen: CLOCK_REALTIME ns at which the dispatcher saw the header
  uint32_t nseen = 0;
  const volatile uint8_t *mbox;
  uint32_t slots;
  std::vector<uint64_t> table;
  int tmax1;
  cudaStream_t stream;
  int core;
  pthread_t th;
  std::atomic<int> stop{0};
  std::atomic<uint64_t> launched{0}, missing{0}, errors{0};
  uint64_t last_launch_ns = 0;
};

static void *disp_main(void *arg) {
  Disp *d = (Disp *)arg;
  if (d->core >= 0) {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(d->core, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
  }
  uint64_t want = 1;
  uint32_t spins = 0;
  while (!d->stop.load(std::memory_order_relaxed)) {
    const volatile ReqHdr *h = (const volatile ReqHdr *)(d->mbox + (want % d->slots) * 64);
    if (__atomic_load_n(&h->seq, __ATOMIC_ACQUIRE) != want) {
      if ((++spins & 4095) == 0) sched_yield();
      continue;
    }
    if (d->seen) {
      struct timespec ts;
      clock_gettime(CLOCK_REALTIME, &ts);
      d->seen[want % d->nseen] = (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
    }
    const uint32_t layer = h->layer, T = h->T, mode = h->mode & 3;
    const uint64_t g = (layer < 256 && (int)T < d->tmax1) ? d->table[((size_t)mode * 256 + layer) * d->tmax1 + T] : 0;
    if (!g) {
      d->missing.fetch_add(1);
    } else if (cudaGraphLaunch((cudaGraphExec_t)g, d->stream) != cudaSuccess) {
      d->errors.fetch_add(1);
    } else {
      d->launched.fetch_add(1);
    }
    want++;
  }
  return nullptr;
}

// a device region of its own (one cudaMalloc: dma-buf registration needs the range inside one allocation), 2 MiB
// aligned, zeroed
void *duok_alloc(size_t n) {
  void *p = nullptr;
  if (cudaMalloc(&p, n) != cudaSuccess) return nullptr;
  if (cudaMemset(p, 0, n) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return nullptr;
  return p;
}

// the dispatcher: mbox = the mailbox ring's host pointer (slots x 64 B); table = (4 x 256 x tmax1) graph handles
void *duok_disp_start(const void *mbox, uint32_t slots, const uint64_t *table, int tmax1, void *stream, int core,
                      uint64_t *seen, uint32_t nseen) {
  Disp *d = new Disp();
  d->seen = seen;
  d->nseen = nseen;
  d->mbox = (const volatile uint8_t *)mbox;
  d->slots = slots;
  d->table.assign(table, table + (size_t)4 * 256 * tmax1);
  d->tmax1 = tmax1;
  d->stream = (cudaStream_t)stream;
  d->core = core;
  if (pthread_create(&d->th, nullptr, disp_main, d)) {
    delete d;
    return nullptr;
  }
  return d;
}

// stop it; out[0..2] = launched, missing graphs, launch errors
void duok_disp_stop(void *p, uint64_t *out) {
  Disp *d = (Disp *)p;
  d->stop.store(1);
  pthread_join(d->th, nullptr);
  out[0] = d->launched.load();
  out[1] = d->missing.load();
  out[2] = d->errors.load();
  delete d;
}

void duok_disp_counts(void *p, uint64_t *out) {
  Disp *d = (Disp *)p;
  out[0] = d->launched.load();
  out[1] = d->missing.load();
  out[2] = d->errors.load();
}

// pinned, mapped host memory (doorbells): the host pointer, and the device pointer in *dptr
// a plain device-to-host copy (diagnostics: probe_calls.py reads the landing regions with it)
int duok_d2h(void *dst, const void *src, size_t n) { return (int)cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost); }

void *duok_host_alloc(size_t n, void **dptr) {
  void *p = nullptr;
  if (cudaHostAlloc(&p, n, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return nullptr;
  memset(p, 0, n);
  if (cudaHostGetDevicePointer(dptr, p, 0) != cudaSuccess) return nullptr;
  return p;
}

// the streamed exchange (above): slot size per chunk, the sender (one block), the receiver (N / 32 blocks of 256)
unsigned long long duok_stream_slot(int T, int H, int nch, int fp8) { return st_slot(T, H / nch, fp8); }

int duok_stream_send(void *stream, const void *src, int T, int H, int nch, int fp8, void *send, uint32_t send_off,
                     void *bells_dev, unsigned long long seq, unsigned long long gap_ns, void *stamps) {
  if (T < 1 || T > ST_MAXT || H % nch || (H / nch) % ST_QG) return (int)cudaErrorInvalidValue;
  k_stream_send<<<1, 512, 0, (cudaStream_t)stream>>>((const uint16_t *)src, T, H, nch, fp8, (uint8_t *)send, send_off,
                                                     (duo_bell *)bells_dev, seq, gap_ns, (uint64_t *)stamps);
  return (int)cudaGetLastError();
}

int duok_stream_gemv(void *stream, const void *land, int T, int H, int nch, int fp8, const void *local, const void *W,
                     const void *g, int N, float eps, unsigned long long seq, void *y, void *stamps,
                     unsigned long long timeout_ns, void *status) {
  if (T < 1 || T > ST_MAXT || H % nch || (H / nch) % 256) return (int)cudaErrorInvalidValue;   // whole 256-col steps
  constexpr int RPW = 4;
  const int nb = (N + 8 * RPW - 1) / (8 * RPW);
  k_stream_gemv<RPW><<<nb, 256, 0, (cudaStream_t)stream>>>((const uint8_t *)land, T, H, nch, fp8,
                                                           (const uint16_t *)local, (const uint16_t *)W,
                                                           (const uint16_t *)g, N, eps, seq, (float *)y,
                                                           (uint64_t *)stamps, timeout_ns, (unsigned *)status);
  return (int)cudaGetLastError();
}

unsigned long long duok_x_slot(int T, int H, int nch, int wire) { return x_slot(T, H / nch, wire); }

int duok_cksum(void *stream, const void *x, int n, void *out) {
  cudaMemsetAsync(out, 0, 16, (cudaStream_t)stream);
  const int nb = min(64, max(1, (n + 255) / 256));
  k_cksum<<<nb, 256, 0, (cudaStream_t)stream>>>((const uint16_t *)x, n, (unsigned long long *)out, nullptr, 0, 0);
  return (int)cudaGetLastError();
}

// the checksum of x's real rows (row_elems BF16 words each): x holds the batch's rows row0 .. row0 + n / row_elems,
// and the batch's first *nrows rows are real. A CUDA graph replays it with the step's real row count, so padding rows
// (whatever the buffers held) do not count
// a decode call's rows (up to 9 of 7,168): k_cksum1, one block of 1,024 threads and no memset
static bool cksum_one(int n) { return n <= 65536; }

// duok_cksum_mode(m): 1 = the calls of more than cksum_one's words take k_cksum_v (16-byte loads on a full grid; the same
// bits), 0 = k_cksum on 64 blocks (until 12-11); m < 0 only reads it. Returns the mode before the call. A CUDA graph keeps
// the kernel of its capture.
static int g_cksum_mode = 0;
int duok_cksum_mode(int m) {
  const int o = g_cksum_mode;
  if (m >= 0) g_cksum_mode = m ? 1 : 0;
  return o;
}

// k_cksum_v's grid for n words: up to four blocks an SM, fewer when there are fewer than 4 x 256 units of 8 words a block
static int cksum_v_blocks(int n) {
  static int sms = 0;
  if (sms == 0) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
      sms = 64;
  }
  const long long units = ((long long)n >> 3) + 1;
  const long long want = (units + CKV_THREADS * CKV_UNROLL - 1) / (CKV_THREADS * CKV_UNROLL);
  return (int)(want < 4LL * sms ? (want > 0 ? want : 1) : 4LL * sms);
}
static bool cksum_v(const void *x) { return g_cksum_mode == 1 && ((uintptr_t)x & 15u) == 0; }

int duok_cksum_rows(void *stream, const void *x, int n, void *out, const void *nrows, int row_elems, long long row0) {
  if (cksum_one(n)) {
    k_cksum1<<<1, 1024, 0, (cudaStream_t)stream>>>((const uint16_t *)x, n, (unsigned long long *)out,
                                                   (const long long *)nrows, row_elems, row0, nullptr, nullptr, 0ull, 0u);
    return (int)cudaGetLastError();
  }
  cudaMemsetAsync(out, 0, 16, (cudaStream_t)stream);
  if (cksum_v(x))
    k_cksum_v<<<cksum_v_blocks(n), CKV_THREADS, 0, (cudaStream_t)stream>>>((const uint16_t *)x, n, (unsigned long long *)out,
                                                                           (const long long *)nrows, row_elems, row0,
                                                                           nullptr, nullptr, 0ull, 0u);
  else
    k_cksum<<<64, 256, 0, (cudaStream_t)stream>>>((const uint16_t *)x, n, (unsigned long long *)out,
                                                  (const long long *)nrows, row_elems, row0);
  return (int)cudaGetLastError();
}

// lean X2's phase stamps: duok_cksum_rows that also stamps [0] of the call's stamp row (h ready) on the latched
// forwards (sequence = tag + forward counter x 256, as the call's messages)
int duok_cksum_rows2(void *stream, const void *x, int n, void *out, const void *nrows, int row_elems, long long row0,
                     void *stamps, const void *seq_ctr, unsigned long long tag, unsigned stamp_mask) {
  if (cksum_one(n)) {
    k_cksum1<<<1, 1024, 0, (cudaStream_t)stream>>>((const uint16_t *)x, n, (unsigned long long *)out,
                                                   (const long long *)nrows, row_elems, row0, (uint64_t *)stamps,
                                                   (const uint64_t *)seq_ctr, tag, stamp_mask);
    return (int)cudaGetLastError();
  }
  cudaMemsetAsync(out, 0, 16, (cudaStream_t)stream);
  if (cksum_v(x))
    k_cksum_v<<<cksum_v_blocks(n), CKV_THREADS, 0, (cudaStream_t)stream>>>((const uint16_t *)x, n, (unsigned long long *)out,
                                                                           (const long long *)nrows, row_elems, row0,
                                                                           (uint64_t *)stamps, (const uint64_t *)seq_ctr,
                                                                           tag, stamp_mask);
  else
    k_cksum<<<64, 256, 0, (cudaStream_t)stream>>>((const uint16_t *)x, n, (unsigned long long *)out,
                                                  (const long long *)nrows, row_elems, row0, (uint64_t *)stamps,
                                                  (const uint64_t *)seq_ctr, tag, stamp_mask);
  return (int)cudaGetLastError();
}

int duok_x_send(void *stream, const void *src, int T, int H, int nch, int wire, void *send, uint32_t send_off,
                void *bells_dev, unsigned long long seq, const void *cks, unsigned long long owner, void *stamps,
                const void *seq_ctr, unsigned long long dst_base, void *cnt, unsigned long long timeout_ns, void *status) {
  // cnt: int32 [nch] zeroed once (the chunks' last blocks set them back to 0); status (may be null): uint32 [5+],
  // [3] rings whose wait for the proxy timed out, [4] rings that waited for the proxy at all
  if (T < 1 || T > X_MAXT || H % nch || (H / nch) % (wire ? X_QG : 8) || cnt == nullptr) return (int)cudaErrorInvalidValue;
  k_x_send<<<nch * X_BPC, 256, 0, (cudaStream_t)stream>>>((const uint16_t *)src, T, H, nch, wire, (uint8_t *)send, send_off,
                                                  (duo_bell *)bells_dev, seq, (const unsigned long long *)cks, owner,
                                                  (uint64_t *)stamps, (const uint64_t *)seq_ctr, dst_base,
                                                  (int *)cnt, (uint64_t)timeout_ns, (unsigned *)status, nullptr, 0u, -1);
  return (int)cudaGetLastError();
}

int duok_x_recv(void *stream, const void *land, int T, int H, int nch, int wire, const void *own,
                unsigned long long seq, const void *my_cks, unsigned long long my_owner, void *out, void *stamps,
                unsigned long long timeout_ns, void *status, const void *seq_ctr) {
  if (T < 1 || T > X_MAXT || H % nch || (H / nch) % (wire ? X_QG : 8)) return (int)cudaErrorInvalidValue;
  k_x_recv<<<nch * X_BPC, 256, 0, (cudaStream_t)stream>>>((const uint8_t *)land, T, H, nch, wire, (const uint16_t *)own, seq,
                                                  (const unsigned long long *)my_cks, my_owner, (uint16_t *)out,
                                                  (uint64_t *)stamps, timeout_ns, (unsigned *)status,
                                                  (const uint64_t *)seq_ctr, nullptr, 0, nullptr, 0, nullptr, 0, nullptr,
                                                  0u, -1, X_BPC, recv_nofence());
  return (int)cudaGetLastError();
}

// duok_x_recv with a dump: the block that finds the run's first input-checksum mismatch (status [7] still 0) copies the
// call's first dump_rows rows of h (hcols BF16 words each) and a header into `dump` (mapped host memory): magic last,
// then the sequence, the call's rows, the step's real rows (*nrows), the call's first row (row0), the rows copied,
// the peer's and its own checksums, hcols
int duok_x_recv2(void *stream, const void *land, int T, int H, int nch, int wire, const void *own,
                 unsigned long long seq, const void *my_cks, unsigned long long my_owner, void *out, void *stamps,
                 unsigned long long timeout_ns, void *status, const void *seq_ctr, const void *hsrc, int hcols,
                 const void *nrows, long long row0, void *dump, int dump_rows) {
  if (T < 1 || T > X_MAXT || H % nch || (H / nch) % (wire ? X_QG : 8)) return (int)cudaErrorInvalidValue;
  k_x_recv<<<nch * X_BPC, 256, 0, (cudaStream_t)stream>>>((const uint8_t *)land, T, H, nch, wire, (const uint16_t *)own, seq,
                                                  (const unsigned long long *)my_cks, my_owner, (uint16_t *)out,
                                                  (uint64_t *)stamps, timeout_ns, (unsigned *)status,
                                                  (const uint64_t *)seq_ctr, (const uint16_t *)hsrc, hcols,
                                                  (const long long *)nrows, row0, (uint8_t *)dump, dump_rows, nullptr,
                                                  0u, -1, X_BPC, recv_nofence());
  return (int)cudaGetLastError();
}

// duok_x_send3: k_x_send_ring on a ring-mode channel (bells_dev: the chunks' bells, bell_stride bytes apart, ring_k
// descriptors each; ringst: device int64 [2 nch], zeroed with the bells). duok_x_recv3: duok_x_recv2 with (a) the
// station's plan word read from device memory at run time (owner_p: the owner table's checksum XOR the residency plan's
// hash; graphs then carry its changes) in place of the owner checksum by value, and (b) stamps written only on
// forwards whose step & stamp_mask is 0, with the message's sequence in column seq_col (the stamp snapshots pair the
// two stations by it)
int duok_x_send3(void *stream, const void *src, int T, int H, int nch, int wire, void *send, uint32_t send_off,
                 void *bells_dev, uint32_t bell_stride, uint32_t ring_k, void *ringst, unsigned long long seq,
                 const void *cks, const void *owner_p, void *stamps, const void *seq_ctr, unsigned long long dst_base,
                 void *cnt, unsigned long long timeout_ns, void *status, unsigned stamp_mask, int seq_col) {
  if (T < 1 || T > X_MAXT || H % nch || (H / nch) % (wire ? X_QG : 8) || cnt == nullptr || DUO_RING_K(ring_k) < 1 ||
      ringst == nullptr || owner_p == nullptr || bell_stride < 64 + 16 * DUO_RING_K(ring_k))
    return (int)cudaErrorInvalidValue;
  // one block per chunk while a chunk's partial is small (decode sizes: no counter between blocks), X_BPC beyond; with
  // no source (src null: the payload already in the slot) one block per chunk, the trailer and the ring only
  const int bpc = src == nullptr || (size_t)T * (H / nch) * (wire ? 1 : 2) <= 16384 ? 1 : x_bpc(T, H / nch, wire);
  k_x_send_ring<<<nch * bpc, 256, 0, (cudaStream_t)stream>>>((const uint16_t *)src, T, H, nch, wire, (uint8_t *)send,
                                                       send_off, (uint8_t *)bells_dev, bell_stride, ring_k,
                                                       (uint64_t *)ringst, seq, (const unsigned long long *)cks,
                                                       (const unsigned long long *)owner_p, (uint64_t *)stamps,
                                                       (const uint64_t *)seq_ctr, dst_base, (int *)cnt,
                                                       (uint64_t)timeout_ns, (unsigned *)status, stamp_mask, seq_col,
                                                       bpc);
  return (int)cudaGetLastError();
}

int duok_x_recv3(void *stream, const void *land, int T, int H, int nch, int wire, const void *own,
                 unsigned long long seq, const void *my_cks, const void *owner_p, void *out, void *stamps,
                 unsigned long long timeout_ns, void *status, const void *seq_ctr, const void *hsrc, int hcols,
                 const void *nrows, long long row0, void *dump, int dump_rows, unsigned stamp_mask, int seq_col) {
  if (T < 1 || T > X_MAXT || H % nch || (H / nch) % (wire ? X_QG : 8)) return (int)cudaErrorInvalidValue;
  const int bpc = g_x_recv_bpc > 0 ? g_x_recv_bpc : x_bpc(T, H / nch, wire);
  k_x_recv<<<nch * bpc, 256, 0, (cudaStream_t)stream>>>((const uint8_t *)land, T, H, nch, wire, (const uint16_t *)own, seq,
                                                  (const unsigned long long *)my_cks, 0ull, (uint16_t *)out,
                                                  (uint64_t *)stamps, timeout_ns, (unsigned *)status,
                                                  (const uint64_t *)seq_ctr, (const uint16_t *)hsrc, hcols,
                                                  (const long long *)nrows, row0, (uint8_t *)dump, dump_rows,
                                                  (const unsigned long long *)owner_p, stamp_mask, seq_col, bpc,
                                                  recv_nofence());
  return (int)cudaGetLastError();
}

int duok_x_recv_n_size(void) { return (int)sizeof(XRecvNArgs); }

int duok_x_recv_n(void *stream, const void *args) {
  if (args == nullptr) return (int)cudaErrorInvalidValue;
  const XRecvNArgs a = *(const XRecvNArgs *)args;
  if (a.n_ranks < 2 || a.n_ranks > DUO_MAX_PEERS + 1 || a.me < 0 || a.me >= a.n_ranks)
    return (int)cudaErrorInvalidValue;
  if (a.T < 1 || a.T > X_MAXT || a.nch < 1 || a.H % a.nch || (a.H / a.nch) % (a.wire ? X_QG : 8))
    return (int)cudaErrorInvalidValue;
  if (a.own == nullptr || a.out == nullptr) return (int)cudaErrorInvalidValue;
  for (int p = 0; p < a.n_ranks - 1; p++)
    if (a.peers[p] == nullptr) return (int)cudaErrorInvalidValue;
  const int bpc = x_bpc(a.T, a.H / a.nch, a.wire);
  const cudaStream_t st = (cudaStream_t)stream;
  switch (a.n_ranks) {
    case 2:
      k_x_recv_n<2><<<a.nch * bpc, 256, 0, st>>>(a, bpc);
      break;
    case 3:
      k_x_recv_n<3><<<a.nch * bpc, 256, 0, st>>>(a, bpc);
      break;
    case 4:
      k_x_recv_n<4><<<a.nch * bpc, 256, 0, st>>>(a, bpc);
      break;
    default:
      k_x_recv_n<0><<<a.nch * bpc, 256, 0, st>>>(a, bpc);
      break;
  }
  return (int)cudaGetLastError();
}

int duok_gather_args_n_size(void) { return (int)sizeof(GatherArgsN); }

int duok_x_gather_n(void *stream, const void *args) {
  if (args == nullptr) return (int)cudaErrorInvalidValue;
  const GatherArgsN a = *(const GatherArgsN *)args;
  if (a.n_ranks < 2 || a.n_ranks > DUO_MAX_PEERS + 1 || a.me < 0 || a.me >= a.n_ranks)
    return (int)cudaErrorInvalidValue;
  if (a.T < 1 || a.T > X_MAXT || a.H_total < 8 || (a.H_total & 7) != 0)
    return (int)cudaErrorInvalidValue;
  if (a.own == nullptr || a.out == nullptr) return (int)cudaErrorInvalidValue;
  for (int p = 0; p < a.n_ranks - 1; p++)
    if (a.peers[p] == nullptr) return (int)cudaErrorInvalidValue;
  int max_cols = 0;
  for (int r = 0; r < a.n_ranks; r++) {
    if (a.cols[r] < 8 || (a.cols[r] & 7) != 0 || a.col0[r] < 0 || (a.col0[r] & 7) != 0 ||
        a.col0[r] + a.cols[r] > a.H_total)
      return (int)cudaErrorInvalidValue;
    if (a.cols[r] > max_cols) max_cols = a.cols[r];
  }
  const int bpc = x_bpc(a.T, max_cols, 0);
  k_x_gather_n<<<a.n_ranks * bpc, 256, 0, (cudaStream_t)stream>>>(a, bpc);
  return (int)cudaGetLastError();
}
}
