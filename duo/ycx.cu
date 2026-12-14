// libycx: the prompt rows' crossing (docs/prompt-rows.md; design review 15 section 3.2). When a prompt piece's attention
// is split by rows, each station's finished rows of a layer's attention output (o_proj's rows, [rows, 7168] BF16) go
// from its Y buffer to the same offsets of the peer's Y buffer, block by block, each block followed by a flag record
// that lands in the peer's flag slot; the reader waits for the flags and reads the rows where they landed. No packing
// and no receive kernel. The same ring carries any message of bytes (a KDA layer's states: M1, M2).
//
// The transport is duolink's ring-mode channel (duolink.h): a kernel writes descriptors {len, src_off, dst_off} after
// the bell's line and rings it; the proxy posts every descriptor since its last ring as one RDMA write on the channel's
// queue pair, in order. A block's data and its flag record go on the same channel (one queue pair: RC writes land in
// the order posted), two descriptors and one ring; with two cables block b takes channel b % 2.
//
// A flag record (32 bytes, one per 64-byte line): [s0 | s1 | 0 | key]. s0 / s1 are the block's checksum words (k_y_sum:
// the sum of its 32-bit words and the sum of (i + 1) x word i, mod 2^64), key = (forward << 16) | (tag << 8) | block,
// the forward read from the lockstep's counter at run time (the MoE messages' sequence, lockstep.py), so a flag left
// from an earlier forward or layer never matches. The receiver sums the landed rows the same way and compares
// (k_y_sum with a record to check): a wrong landing counts as an input checksum mismatch (status [1], the first one's
// sequence in [7]), which takes the stations out of the lockstep (duomode.py) as a desync of the MoE inputs does.
//
//   k_y_ring   one thread: for each block of [b0, b1): the key into its record (whose sums k_y_sum wrote), the two
//              descriptors, ONE system fence, the ring; the proxy's ack is read only when the ring would run past it
//   k_y_wait   one warp: lane i waits for block b0 + i's record (system-scope acquire loads), then a system fence
//   k_y_sum    the checksum words of up to Y_MAXB blocks (CTAs per block, the last CTA adds the partials): into the
//              records (a sender), or compared with the landed records (a receiver)
//   k_y_spin / k_y_fill / k_y_check   the units' delay and their deterministic pattern of 32-bit words
//
// Waits follow the lockstep's bound (duok.cu x_give_up): timeout_ns, or status [10] ms when longer (the host's grace),
// and once a wait of a forward gave up (status [9] = the forward), every other wait of that forward returns at once:
// one bound per forward, not one per layer, when the other station is gone. Status words as lockstep.py's: [0] waits
// that gave up, [1] checksum mismatches, [3] / [4] rings that gave up waiting for the proxy / that waited, [5] / [6]
// the last wait that gave up: the (forward << 8 | tag) it expected / found (low 32 bits), [7] the first mismatch.
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include "duolink.h"

#define DEV __device__ __forceinline__

static constexpr int Y_MAXB = 24;            // blocks a launch may carry (Y blocks 0-15, M1 16, M2 17)
static constexpr int Y_FLAG_STRIDE = 64;     // bytes between flag records (their own lines)
static constexpr int Y_REC = 32;             // a flag record's bytes: [s0 | s1 | 0 | key]
static constexpr int Y_SUM_CTAS = 64;        // CTAs per block of k_y_sum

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
DEV void st_rlx64(volatile void *p, uint64_t v) {
  asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

// duok.cu's x_give_up: 0 = go on; 1 = this wait's bound is over, the first of its forward (it counts); 2 = another wait
// of the same forward gave up already (status [9] = F). F = 0: the bound alone (no forward counter: the units)
DEV int y_give_up(uint64_t t0, uint64_t timeout_ns, unsigned *status, unsigned F) {
  if (F != 0u && status != nullptr) {
    if (*(const volatile unsigned *)(status + 9) == F) return 2;
    const uint64_t g = (uint64_t)*(const volatile unsigned *)(status + 10) * 1000000ull;
    if (g > timeout_ns) timeout_ns = g;
  }
  if (gtime() - t0 <= timeout_ns) return 0;
  return F != 0u && status != nullptr && atomicExch(status + 9, F) == F ? 2 : 1;
}

DEV uint64_t y_fwd(const uint64_t *seq_ctr) { return seq_ctr != nullptr ? *(const volatile uint64_t *)seq_ctr : 0ull; }

// block b's key: (forward << 16) | (tag << 8) | b with the counter, key_base | b without (the units)
DEV uint64_t y_key(const uint64_t *seq_ctr, uint64_t fwd, uint32_t tag, uint64_t key_base, uint32_t b) {
  return seq_ctr != nullptr ? (fwd << 16) | ((uint64_t)(tag & 0xFFu) << 8) | (uint64_t)b : key_base | (uint64_t)b;
}

struct YRing {
  uint8_t *bells;          // channel c's bell at bells + c * bell_stride (mapped host memory: its device pointer)
  uint64_t *ringst;        // [2 c] rings so far on channel c, [2 c + 1] its proxy's ack as last read (device memory)
  uint8_t *flag_src;       // block b's record at flag_src + b * 64 (device memory in the registered region)
  uint64_t *stamps;        // [b] when block b was rung (global timer, ns), or null
  unsigned *status;        // lockstep.py's status words (mapped host memory), or null
  const uint64_t *seq_ctr; // the lockstep's forward counter (device), or null: keys key_base | b
  uint64_t timeout_ns;
  uint64_t key_base;
  uint32_t bell_stride, ring_k, nchan, b0, b1, tag;
  uint32_t len[Y_MAXB];             // block b's data: length, offset of its source in the channel's region,
  uint32_t src_off[Y_MAXB];         // offset of its destination in the peer's region (the same rows there)
  uint64_t dst_off[Y_MAXB];
  uint32_t flag_src_off[Y_MAXB];    // its record: source offset (= flag_src + b * 64 in the region), destination offset
  uint64_t flag_dst_off[Y_MAXB];
};

__global__ void k_y_ring(YRing a) {
  if (threadIdx.x != 0) return;
  const uint64_t fwd = y_fwd(a.seq_ctr);
  const unsigned F = a.seq_ctr != nullptr ? (unsigned)(fwd & 0x7fffffffull) : 0u;
  for (uint32_t b = a.b0; b < a.b1; b++) {
    const uint32_t c = b % a.nchan;
    duo_bell *bell = (duo_bell *)(a.bells + (size_t)c * a.bell_stride);
    uint64_t *rs = a.ringst + 2 * c;
    st_rlx64(a.flag_src + (size_t)b * Y_FLAG_STRIDE + 24, y_key(a.seq_ctr, fwd, a.tag, a.key_base, b));
    const uint64_t prev = rs[0];
    if (prev + 2 - rs[1] > (uint64_t)a.ring_k) {               // slots prev % K, (prev + 1) % K may be unread
      uint64_t ack = ld_acq(&bell->ack);
      if (prev + 2 - ack > (uint64_t)a.ring_k) {
        if (a.status != nullptr) atomicAdd(a.status + 4, 1u);
        const uint64_t t0 = gtime();
        while (prev + 2 - ack > (uint64_t)a.ring_k) {
          const int g = y_give_up(t0, a.timeout_ns, a.status, F);
          if (g) {
            if (g == 1 && a.status != nullptr) atomicAdd(a.status + 3, 1u);
            break;
          }
          ack = ld_acq(&bell->ack);
        }
      }
      rs[1] = ack;
    }
    uint8_t *ring = (uint8_t *)(bell + 1);
    uint8_t *d0 = ring + (size_t)(prev % a.ring_k) * 16, *d1 = ring + (size_t)((prev + 1) % a.ring_k) * 16;
    st_rlx64(d0, (uint64_t)a.len[b] | ((uint64_t)a.src_off[b] << 32));
    st_rlx64(d0 + 8, a.dst_off[b]);
    st_rlx64(d1, (uint64_t)Y_REC | ((uint64_t)a.flag_src_off[b] << 32));
    st_rlx64(d1 + 8, a.flag_dst_off[b]);
    __threadfence_system();                                       // rows, record and descriptors before the ring
    st_rlx64(&bell->seq, prev + 2);
    rs[0] = prev + 2;
    if (a.stamps != nullptr) a.stamps[b] = gtime();
  }
}

// lane i < b1 - b0 waits for block b0 + i's record; a wait that gives up (y_give_up) counts in status [0] (the rows are
// then stale: the forward is void, duomode.py leaves the lockstep); stamps[b]: when it was seen
__global__ void k_y_wait(const uint8_t *flags, uint32_t b0, uint32_t b1, const uint64_t *seq_ctr, uint32_t tag,
                         uint64_t key_base, uint64_t timeout_ns, unsigned *status, uint64_t *stamps) {
  const uint32_t b = b0 + threadIdx.x;
  if (b < b1) {
    const uint64_t fwd = y_fwd(seq_ctr);
    const unsigned F = seq_ctr != nullptr ? (unsigned)(fwd & 0x7fffffffull) : 0u;
    const volatile uint64_t *p = (const volatile uint64_t *)(flags + (size_t)b * Y_FLAG_STRIDE + 24);
    const uint64_t want = y_key(seq_ctr, fwd, tag, key_base, b);
    const uint64_t t0 = gtime();
    unsigned sp = 0u;
    uint64_t got;
    while ((got = ld_acq(p)) != want) {
      if ((++sp & 255u) != 0u) continue;
      const int g = y_give_up(t0, timeout_ns, status, F);
      if (g == 0) continue;
      if (g == 1 && status != nullptr) {
        atomicAdd(status, 1u);
        atomicExch(status + 5, (unsigned)((want >> 16) << 8 | ((want >> 8) & 0xFFull)));
        atomicExch(status + 6, (unsigned)((got >> 16) << 8 | ((got >> 8) & 0xFFull)));
      }
      break;
    }
    if (stamps != nullptr) stamps[b] = gtime();
  }
  __syncwarp();
  __threadfence_system();                                         // the rows' reads after the records', system scope
}

struct YSum {
  const uint8_t *base;     // the region: block i's bytes at base + off[i], len[i] (multiples of 16)
  uint8_t *recs;           // block i's record at recs + blk[i] * 64: written (check == 0) or compared (check == 1)
  uint64_t *part;          // [Y_MAXB][Y_SUM_CTAS][2] partial sums
  unsigned *cnt;           // [Y_MAXB] CTAs done (back to 0 after)
  unsigned *status;        // check: [1] mismatches, [7] the first one's (forward << 8 | mtag); may be null
  const uint64_t *seq_ctr; // check: the keys a landed record must carry to be compared (null: key_base | blk)
  uint64_t key_base;
  uint32_t nb, check, tag, mtag;
  uint32_t blk[Y_MAXB];
  uint64_t off[Y_MAXB];
  uint64_t len[Y_MAXB];
};

__global__ void k_y_sum(YSum s) {
  const uint32_t i = blockIdx.y;
  if (i >= s.nb) return;
  const uint4 *p = (const uint4 *)(s.base + s.off[i]);
  const uint64_t n16 = s.len[i] / 16;
  uint64_t a = 0ull, w = 0ull;
  for (uint64_t v = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; v < n16; v += (uint64_t)gridDim.x * blockDim.x) {
    const uint4 x = p[v];
    const uint64_t i0 = 4ull * v + 1ull;                         // the words' (index + 1)
    a += (uint64_t)x.x + (uint64_t)x.y + (uint64_t)x.z + (uint64_t)x.w;
    w += i0 * x.x + (i0 + 1ull) * x.y + (i0 + 2ull) * x.z + (i0 + 3ull) * x.w;
  }
  for (int o = 16; o; o >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, o);
    w += __shfl_xor_sync(0xffffffffu, w, o);
  }
  __shared__ uint64_t sa[32], sw[32];
  __shared__ int last;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) {
    sa[wid] = a;
    sw[wid] = w;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t ta = 0ull, tw = 0ull;
    for (int k = 0; k < (int)(blockDim.x >> 5); k++) {
      ta += sa[k];
      tw += sw[k];
    }
    uint64_t *pp = s.part + ((size_t)i * Y_SUM_CTAS + blockIdx.x) * 2;
    pp[0] = ta;
    pp[1] = tw;
    __threadfence();
    last = atomicAdd(s.cnt + i, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last || threadIdx.x != 0) return;
  __threadfence();
  uint64_t ta = 0ull, tw = 0ull;
  const volatile uint64_t *pp = s.part + (size_t)i * Y_SUM_CTAS * 2;
  for (uint32_t k = 0; k < gridDim.x; k++) {
    ta += pp[2 * k];
    tw += pp[2 * k + 1];
  }
  s.cnt[i] = 0u;
  volatile uint64_t *r = (volatile uint64_t *)(s.recs + (size_t)s.blk[i] * Y_FLAG_STRIDE);
  if (!s.check) {
    r[0] = ta;
    r[1] = tw;
    r[2] = 0ull;
    return;
  }
  const uint64_t fwd = y_fwd(s.seq_ctr);
  if (r[3] != y_key(s.seq_ctr, fwd, s.tag, s.key_base, s.blk[i])) return;   // (not landed: its wait gave up)
  if ((r[0] != ta || r[1] != tw) && s.status != nullptr) {
    atomicAdd(s.status + 1, 1u);
    atomicCAS(s.status + 7, 0u, (unsigned)((fwd << 8) | (uint64_t)(s.mtag & 0xFFu)));
  }
}

__global__ void k_y_spin(uint64_t ns) {
  const uint64_t t0 = gtime();
  while (gtime() - t0 < ns) {
  }
}

DEV uint32_t y_word(uint32_t seed, uint64_t i) {
  uint32_t x = (uint32_t)(i * 2654435761ull) ^ (seed * 0x9E3779B9u) ^ (uint32_t)(i >> 32);
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__global__ void k_y_fill(uint32_t *p, uint64_t n, uint32_t seed, uint64_t i0) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
    p[i] = y_word(seed, i0 + i);
}

__global__ void k_y_check(const uint32_t *p, uint64_t n, uint32_t seed, uint64_t i0, unsigned long long *bad) {
  unsigned long long nb = 0;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
    nb += p[i] != y_word(seed, i0 + i);
  if (nb) atomicAdd(bad, nb);
}

extern "C" {

int ycx_flag_stride() { return Y_FLAG_STRIDE; }
int ycx_rec_bytes() { return Y_REC; }
int ycx_max_blocks() { return Y_MAXB; }
int ycx_sum_ctas() { return Y_SUM_CTAS; }
int ycx_ring_size() { return (int)sizeof(YRing); }
int ycx_sum_size() { return (int)sizeof(YSum); }

int ycx_ring(void *stream, const YRing *a) {
  if (a == nullptr || a->nchan < 1 || a->ring_k < 2 || a->b1 > (uint32_t)Y_MAXB || a->b0 >= a->b1 ||
      a->bell_stride < 64 + 16 * a->ring_k || (a->seq_ctr == nullptr && (a->key_base & 0xFFull) != 0ull))
    return (int)cudaErrorInvalidValue;
  for (uint32_t b = a->b0; b < a->b1; b++)
    if (a->len[b] == 0u || (a->len[b] & 15u) != 0u) return (int)cudaErrorInvalidValue;
  k_y_ring<<<1, 32, 0, (cudaStream_t)stream>>>(*a);
  return (int)cudaGetLastError();
}

int ycx_wait(void *stream, const void *flags, uint32_t b0, uint32_t b1, const void *seq_ctr, uint32_t tag,
             unsigned long long key_base, unsigned long long timeout_ns, void *status, void *stamps) {
  if (b1 > (uint32_t)Y_MAXB || b0 >= b1 || b1 - b0 > 32u || (seq_ctr == nullptr && (key_base & 0xFFull) != 0ull))
    return (int)cudaErrorInvalidValue;
  k_y_wait<<<1, 32, 0, (cudaStream_t)stream>>>((const uint8_t *)flags, b0, b1, (const uint64_t *)seq_ctr, tag, key_base,
                                               timeout_ns, (unsigned *)status, (uint64_t *)stamps);
  return (int)cudaGetLastError();
}

int ycx_sum(void *stream, const YSum *s) {
  if (s == nullptr || s->nb < 1 || s->nb > (uint32_t)Y_MAXB) return (int)cudaErrorInvalidValue;
  for (uint32_t i = 0; i < s->nb; i++)
    if (s->len[i] == 0ull || (s->len[i] & 15ull) != 0ull || s->blk[i] >= (uint32_t)Y_MAXB)
      return (int)cudaErrorInvalidValue;
  k_y_sum<<<dim3(Y_SUM_CTAS, s->nb), 256, 0, (cudaStream_t)stream>>>(*s);
  return (int)cudaGetLastError();
}

int ycx_spin(void *stream, unsigned long long ns) {
  k_y_spin<<<1, 1, 0, (cudaStream_t)stream>>>(ns);
  return (int)cudaGetLastError();
}

int ycx_fill(void *stream, void *p, unsigned long long words, unsigned seed, unsigned long long i0) {
  k_y_fill<<<1216, 256, 0, (cudaStream_t)stream>>>((uint32_t *)p, words, seed, i0);
  return (int)cudaGetLastError();
}

int ycx_check(void *stream, const void *p, unsigned long long words, unsigned seed, unsigned long long i0, void *bad) {
  k_y_check<<<1216, 256, 0, (cudaStream_t)stream>>>((const uint32_t *)p, words, seed, i0, (unsigned long long *)bad);
  return (int)cudaGetLastError();
}
}
