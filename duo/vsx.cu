// vsx: the byte messages of K31_LS_VSPLIT (engine/k31_engine/vsplit.py; docs/between-lockstep.md section 2) on
// libduolink's model (duolink.h): a sender writes its payload into its send slot, the trailer {seq u64, len u32, tag
// u32} right after it, then rings its doorbell in pinned host memory (once the proxy has read the doorbell's previous
// ring); the proxy posts one RDMA write of payload + trailer into the peer's landing slot; the receiver spins on the
// trailer's seq with system-scope acquire loads, then reads the payload. seq is the lockstep's forward counter x 256 +
// the tag (as the MoE exchange tags its messages), so a message of an earlier step is never taken for this one.
//
//   vsx_ring      the trailer and the doorbell of a payload already in the send slot (path G: the half head's GEMM
//                 wrote it there)
//   vsx_gather    path G's receive: one warp waits for the peer's trailer, then a copy assembles this station's half
//                 (its send slot) and the peer's (the landing slot) into the full logits rows [T, V]
//   vsx_pack      path S's send: block columns of up to four 2-D arrays (and the target logit at each row's next draft
//                 token where this station owns that column) packed into the send slot, then the trailer and the doorbell
//   vsx_unpack    path S's receive: the peer's block columns into the arrays, the peer's draft-token logits into the logits
//   vsx_exch      both in one kernel (K31_LS_VSPLIT_FUSED=1; docs/between-lockstep.md 8): pack, ring, wait, unpack
//   vsx_ring_chk / vsx_gather_chk / vsx_verdict_check   (2.0, B) the verdict word of a step whose head is not split
//                 (and K31_VERIFY1=2's path G), with verify1.cu's 48-byte trailer: the payload's digest and the head
//                 input checksum, checked by the receiver before the step's tokens are taken
//   vsx_ring_chunks / vsx_gather_chunks   (2.0, B) path G's message between two stations, checked by chunks: each
//                 chunk's digest in the message and compared where the receiver copies it, no sums across blocks
//
// Every launcher runs on the caller's current stream. Built by vsplit.py with torch's load_inline (/duo-src on the path).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include "duolink.h"

#define DEV __device__ __forceinline__

DEV uint64_t vsx_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEV uint64_t vsx_ld_acq(const volatile void *p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
// (2.0) relaxed system-scope loads: words of host memory read for their value alone, so several can be in flight
DEV uint64_t vsx_ld_rlx(const volatile void *p) {
  uint64_t v;
  asm volatile("ld.relaxed.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV uint32_t vsx_ld_rlx32(const volatile void *p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV void vsx_st64(volatile void *p, uint64_t v) { asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
DEV void vsx_st32(volatile void *p, uint32_t v) { asm volatile("st.relaxed.sys.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }

// status (mapped host memory, uint32 x 8): [0] receive timeouts, [1] rings that waited for the proxy, [2] rings that gave
// up waiting (that message is lost), [3] messages sent, [4] messages received, [5] / [6] the last timeout's expected /
// found seq (low 32 bits)
enum { ST_TIMEOUT = 0, ST_WAITED = 1, ST_LOST = 2, ST_SENT = 3, ST_RECV = 4, ST_EXP = 5, ST_FOUND = 6 };

// one thread: until the proxy has read this doorbell's ring `prev` (its last), or the timeout (counted: that message's
// descriptor is then overwritten)
DEV void vsx_bell_free(duo_bell *bell, uint64_t prev, uint64_t timeout_ns, unsigned *status) {
  if (vsx_ld_acq(&bell->ack) == prev) return;
  atomicAdd(status + ST_WAITED, 1u);
  const uint64_t t0 = vsx_gtime();
  while (vsx_ld_acq(&bell->ack) != prev)
    if (vsx_gtime() - t0 > timeout_ns) {
      atomicAdd(status + ST_LOST, 1u);
      break;
    }
}

// one thread: the trailer after the payload's len bytes, then the doorbell
DEV void vsx_ring_one(uint8_t *slot, uint32_t len, uint32_t tag, const int64_t *seq_ctr, duo_bell *bell,
                      uint32_t src_off, uint64_t dst_off, uint64_t timeout_ns, unsigned *status) {
  const uint64_t seq = (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag;
  uint8_t *tr = slot + len;
  vsx_st32(tr + 8, len);
  vsx_st32(tr + 12, tag);
  __threadfence_system();
  vsx_st64(tr, seq);
  __threadfence_system();
  const uint64_t prev = vsx_ld_acq(&bell->seq);
  vsx_bell_free(bell, prev, timeout_ns, status);
  vsx_st32(&bell->len, len + 16);
  vsx_st32(&bell->src_off, src_off);
  vsx_st64(&bell->dst_off, dst_off);
  __threadfence_system();
  vsx_st64(&bell->seq, prev + 1);
  atomicAdd(status + ST_SENT, 1u);
}

// one thread: wait for this step's trailer at land + len; 1 when it came, 0 after the timeout (counted)
DEV int vsx_wait_one(const uint8_t *land, uint32_t len, uint32_t tag, const int64_t *seq_ctr, uint64_t timeout_ns,
                     unsigned *status, int count) {
  const uint64_t seq = (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag;
  const volatile uint64_t *ps = (const volatile uint64_t *)(land + len);
  const uint64_t t0 = vsx_gtime();
  while (vsx_ld_acq(ps) != seq)
    if (vsx_gtime() - t0 > timeout_ns) {
      if (count) {
        atomicAdd(status + ST_TIMEOUT, 1u);
        atomicExch(status + ST_EXP, (unsigned)seq);
        atomicExch(status + ST_FOUND, (unsigned)vsx_ld_acq(ps));
      }
      return 0;
    }
  __threadfence_system();                        // the payload's reads after the trailer's
  if (count) atomicAdd(status + ST_RECV, 1u);
  return 1;
}

// K31_LS_VSPLIT_RING=1: the trailer and the doorbell over a ring-mode channel (duolink.h): the descriptor goes into slot
// prev % k behind the bell's line, so nothing of the host's is read but once in k messages (the proxy's ack), and one
// system fence puts the message and the descriptor before the ring. ringst (device memory): [0] the channel's rings so
// far, [1] the ack as last read
__global__ void k_vsx_ring_fast(uint8_t *slot, uint32_t len, uint32_t tag, const int64_t *seq_ctr, uint8_t *bell, uint32_t k,
                                volatile uint64_t *ringst, uint32_t src_off, uint64_t dst_off, uint64_t timeout_ns,
                                unsigned *status) {
  const uint64_t seq = (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag;
  const uint64_t prev = ringst[0];
  uint64_t ack = ringst[1];
  uint8_t *tr = slot + len, *dd = bell + 64 + (size_t)(prev % k) * 16;
  vsx_st64(tr + 8, (uint64_t)len | (uint64_t)tag << 32);
  vsx_st64(tr, seq);
  if (prev + 1 - ack > k) {                      // descriptor prev % k may be unread
    ack = vsx_ld_acq(bell + 24);
    if (prev + 1 - ack > k) {
      atomicAdd(status + ST_WAITED, 1u);
      const uint64_t t0 = vsx_gtime();
      while (prev + 1 - (ack = vsx_ld_acq(bell + 24)) > k)
        if (vsx_gtime() - t0 > timeout_ns) {
          atomicAdd(status + ST_LOST, 1u);
          break;
        }
    }
    ringst[1] = ack;
  }
  vsx_st64(dd, (uint64_t)(len + 16u) | (uint64_t)src_off << 32);
  vsx_st64(dd + 8, dst_off);
  __threadfence_system();
  vsx_st64(bell, prev + 1);
  ringst[0] = prev + 1;
  atomicAdd(status + ST_SENT, 1u);
}

// ... and the wait without a fence of its own: whatever reads the message is another kernel
__global__ void k_vsx_wait_fast(const uint8_t *land, uint32_t len, uint32_t tag, const int64_t *seq_ctr,
                                uint64_t timeout_ns, unsigned *status, int *ok) {
  if (threadIdx.x) return;
  const uint64_t seq = (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag;
  const volatile uint64_t *ps = (const volatile uint64_t *)(land + len);
  const uint64_t t0 = vsx_gtime();
  int got = 1;
  while (vsx_ld_acq(ps) != seq)
    if (vsx_gtime() - t0 > timeout_ns) {
      got = 0;
      atomicAdd(status + ST_TIMEOUT, 1u);
      atomicExch(status + ST_EXP, (unsigned)seq);
      atomicExch(status + ST_FOUND, (unsigned)vsx_ld_acq(ps));
      break;
    }
  *ok = got;
  if (got) atomicAdd(status + ST_RECV, 1u);
}

__global__ void k_vsx_ring(uint8_t *slot, uint32_t len, uint32_t tag, const int64_t *seq_ctr, duo_bell *bell,
                           uint32_t src_off, uint64_t dst_off, uint64_t timeout_ns, unsigned *status) {
  vsx_ring_one(slot, len, tag, seq_ctr, bell, src_off, dst_off, timeout_ns, status);
}

// path G's receive, in two kernels: one warp waits for the peer's trailer (a wait that spans many blocks would hold a
// slot on nearly every SM while it spins, and a GEMM on another stream, whose blocks each need a whole SM's registers,
// could not start until the wait ended: VS2b's times loop, where the peer's GEMM was that GEMM and every wait ran to
// its timeout), then a copy without any wait assembles out [rows, 2 * half] (16-byte units) from this station's rows in
// its send slot (columns [lo, lo + half)) and the peer's in its landing slot. ok (device int): 1 when the trailer came;
// after a timeout the copy leaves out untouched.
__global__ void k_vsx_wait(const uint8_t *land, uint32_t len, uint32_t tag, const int64_t *seq_ctr,
                           uint64_t timeout_ns, unsigned *status, int *ok) {
  if (threadIdx.x == 0) *ok = vsx_wait_one(land, len, tag, seq_ctr, timeout_ns, status, 1);
}

__global__ void k_vsx_assemble(const uint4 *mine, const uint4 *peer, uint4 *out, uint32_t rows, uint32_t half16,
                               uint32_t lo_is_first, const int *ok) {
  if (!*(const volatile int *)ok) return;
  const uint32_t row16 = 2 * half16;
  const uint32_t mine_off = lo_is_first ? 0 : half16, peer_off = lo_is_first ? half16 : 0;
  const uint32_t n = rows * half16;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const uint32_t r = i / half16, c = i - r * half16;
    out[(size_t)r * row16 + mine_off + c] = mine[i];
    out[(size_t)r * row16 + peer_off + c] = peer[i];
  }
}

// the sum of this station's rows and the peer's (K31_LS_MLP0), BF16, rounded once: the same bits on both stations. n:
// 16-byte units
__global__ void k_vsx_add(const uint4 *mine, const uint4 *peer, uint4 *out, uint32_t n, const int *ok) {
  if (!*(const volatile int *)ok) return;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const uint4 a = mine[i], b = peer[i];
    const uint32_t x[4] = {a.x, a.y, a.z, a.w}, y[4] = {b.x, b.y, b.z, b.w};
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float lo = __uint_as_float(x[k] << 16) + __uint_as_float(y[k] << 16);
      const float hi = __uint_as_float(x[k] & 0xFFFF0000u) + __uint_as_float(y[k] & 0xFFFF0000u);
      o[k] = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
             (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16;
    }
    out[i] = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

// K31_LS_DRAFT_MLP: out [n4 x 4] BF16 = this station's FP32 values (its send slot, whole when this kernel starts) + the peer's, once
// their message is there: shi8.cu's, whose 32-byte trailer ends with the tag + 256 x *seq_ctr. A timeout (counted) adds nothing
__global__ void k_vsx_sum32(const float4 *mine, const float4 *peer, uint2 *out, uint32_t n4, uint32_t tag, const int64_t *seq_ctr,
                            uint64_t timeout_ns, unsigned *status) {
  __shared__ int ok;
  if (threadIdx.x == 0) {
    const uint64_t seq = (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag;
    const volatile uint64_t *ps = (const volatile uint64_t *)(peer + n4) + 3;
    const uint64_t t0 = vsx_gtime();
    ok = 1;
    while (vsx_ld_acq(ps) != seq)
      if (vsx_gtime() - t0 > timeout_ns) {
        ok = 0;
        break;
      }
    __threadfence_system();                      // the payload's reads after the trailer's
    if (blockIdx.x == 0) {
      atomicAdd(status + (ok ? ST_RECV : ST_TIMEOUT), 1u);
      if (!ok) {
        atomicExch(status + ST_EXP, (unsigned)seq);
        atomicExch(status + ST_FOUND, (unsigned)vsx_ld_acq(ps));
      }
    }
  }
  __syncthreads();
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
    const float4 a = mine[i];
    float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
    if (ok) {
      const volatile float *q = (const volatile float *)(peer + i);
      b = make_float4(q[0], q[1], q[2], q[3]);
    }
    const uint32_t x = __bfloat16_as_ushort(__float2bfloat16_rn(a.x + b.x)), y = __bfloat16_as_ushort(__float2bfloat16_rn(a.y + b.y)),
                   z = __bfloat16_as_ushort(__float2bfloat16_rn(a.z + b.z)), w = __bfloat16_as_ushort(__float2bfloat16_rn(a.w + b.w));
    out[i] = make_uint2(x | y << 16, z | w << 16);
  }
}

// path S's messages: block columns of up to four 2-D arrays, and optionally one value per row: the logit at the row's
// next draft token (row r reads column draft[r + 1], as vLLM's rejection kernels do) where the sender owns the column
struct vsx_part {
  uint64_t base;          // element [0, 0]
  uint64_t row_bytes;     // the array's row stride in bytes
  uint32_t c0_bytes;      // this station's columns: first byte within a row (pack)
  uint32_t pc0_bytes;     // the peer's columns: first byte within a row (unpack)
  uint32_t n_bytes;       // bytes per row in one station's part (a multiple of 4)
  uint32_t pad;
};
struct vsx_desc {
  vsx_part part[4];
  uint32_t nparts, rows;
  uint64_t logits;        // 0: no draft-token values
  uint64_t logits_row_bytes;
  uint64_t draft;         // [rows] token ids (int32 or int64)
  uint32_t logits_es, draft_es;
  uint32_t lo, hi;        // this station's vocabulary [lo, hi)
};

DEV int64_t vsx_draft(const vsx_desc &d, uint32_t r) {
  return d.draft_es == 8 ? ((const int64_t *)d.draft)[r] : (int64_t)((const int32_t *)d.draft)[r];
}

// the payload's size: the parts' rows x n_bytes, then 4 bytes per row for the draft-token values, rounded up to 16
static uint32_t vsx_payload_bytes(const vsx_desc &d) {
  uint64_t b = 0;
  for (uint32_t p = 0; p < d.nparts; ++p) b += (uint64_t)d.rows * d.part[p].n_bytes;
  if (d.logits) b += 4ull * d.rows;
  return (uint32_t)((b + 15) / 16 * 16);
}

// every thread of one block: the message's words into the slot
DEV void vsx_pack_body(const vsx_desc &d, uint8_t *slot, uint32_t len) {
  uint32_t *dst = (uint32_t *)slot;
  uint64_t w0 = 0;
  for (uint32_t p = 0; p < d.nparts; ++p) {
    const vsx_part &q = d.part[p];
    const uint32_t nw = q.n_bytes / 4, n = d.rows * nw;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
      const uint32_t r = i / nw, w = i - r * nw;
      dst[w0 + i] = *(const uint32_t *)(q.base + r * q.row_bytes + q.c0_bytes + 4ull * w);
    }
    w0 += n;
  }
  if (d.logits) {
    for (uint32_t r = threadIdx.x; r < d.rows; r += blockDim.x) {
      uint32_t v = 0;
      if (r + 1 < d.rows) {
        const int64_t c = vsx_draft(d, r + 1);
        if (c >= (int64_t)d.lo && c < (int64_t)d.hi) {
          const uint64_t a = d.logits + r * d.logits_row_bytes + (uint64_t)c * d.logits_es;
          v = d.logits_es == 2 ? (uint32_t)(*(const uint16_t *)a) : *(const uint32_t *)a;
        }
      }
      dst[w0 + r] = v;
    }
    w0 += d.rows;
  }
  for (uint32_t i = w0 + threadIdx.x; i < len / 4; i += blockDim.x) dst[i] = 0;   // (the padding)
}

// every thread of one block: the peer's message into the arrays and the logits
DEV void vsx_unpack_body(const vsx_desc &d, const uint8_t *land) {
  const uint32_t *src = (const uint32_t *)land;
  uint64_t w0 = 0;
  for (uint32_t p = 0; p < d.nparts; ++p) {
    const vsx_part &q = d.part[p];
    const uint32_t nw = q.n_bytes / 4, n = d.rows * nw;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
      const uint32_t r = i / nw, w = i - r * nw;
      *(uint32_t *)(q.base + r * q.row_bytes + q.pc0_bytes + 4ull * w) = src[w0 + i];
    }
    w0 += n;
  }
  if (d.logits) {
    for (uint32_t r = threadIdx.x; r + 1 < d.rows; r += blockDim.x) {
      const int64_t c = vsx_draft(d, r + 1);
      if (c >= 0 && !(c >= (int64_t)d.lo && c < (int64_t)d.hi)) {   // the peer's column: the peer sent its value
        const uint64_t a = d.logits + r * d.logits_row_bytes + (uint64_t)c * d.logits_es;
        const uint32_t v = src[w0 + r];
        if (d.logits_es == 2) *(uint16_t *)a = (uint16_t)v;
        else *(uint32_t *)a = v;
      }
    }
  }
}

__global__ void k_vsx_pack(vsx_desc d, uint8_t *slot, uint32_t len, uint32_t tag, const int64_t *seq_ctr,
                           duo_bell *bell, uint32_t src_off, uint64_t dst_off, uint64_t timeout_ns, unsigned *status) {
  vsx_pack_body(d, slot, len);
  __threadfence_system();                        // every thread's payload words before the trailer and the doorbell
  __syncthreads();
  if (threadIdx.x == 0) vsx_ring_one(slot, len, tag, seq_ctr, bell, src_off, dst_off, timeout_ns, status);
}

__global__ void k_vsx_unpack(vsx_desc d, const uint8_t *land, uint32_t len, uint32_t tag, const int64_t *seq_ctr,
                             uint64_t timeout_ns, unsigned *status) {
  __shared__ int ok;
  if (threadIdx.x == 0) ok = vsx_wait_one(land, len, tag, seq_ctr, timeout_ns, status, 1);
  __syncthreads();
  if (ok) vsx_unpack_body(d, land);
}

// path S's exchange in one kernel (256 threads). Beside the packing, one thread of the second warp writes the trailer and
// the doorbell's fields (nothing leaves before the doorbell's seq), so a single fence and one store follow the payload;
// then thread 0 waits for the peer's message and the block unpacks it. spans (mapped host memory, uint64 x 4; or null):
// summed ns from the kernel's start to the ring, from there to the peer's trailer, from there to the end; exchanges
__global__ void k_vsx_exch(vsx_desc d, uint8_t *slot, const uint8_t *land, uint32_t len, uint32_t tag,
                           const int64_t *seq_ctr, duo_bell *bell, uint32_t src_off, uint64_t dst_off,
                           uint64_t timeout_ns, unsigned *status, unsigned long long *spans) {
  constexpr uint32_t RINGER = 32;
  __shared__ int ok;
  uint64_t t0 = 0, t1 = 0, t2 = 0, prev = 0;
  if (threadIdx.x == 0) t0 = vsx_gtime();
  if (threadIdx.x == RINGER) {
    uint8_t *tr = slot + len;
    vsx_st32(tr + 8, len);
    vsx_st32(tr + 12, tag);
    vsx_st64(tr, (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag);
    prev = vsx_ld_acq(&bell->seq);
    vsx_bell_free(bell, prev, timeout_ns, status);
    vsx_st32(&bell->len, len + 16);
    vsx_st32(&bell->src_off, src_off);
    vsx_st64(&bell->dst_off, dst_off);
  }
  vsx_pack_body(d, slot, len);
  __threadfence_system();                        // the payload, the trailer and the doorbell's fields before its seq
  __syncthreads();
  if (threadIdx.x == RINGER) {
    vsx_st64(&bell->seq, prev + 1);
    atomicAdd(status + ST_SENT, 1u);
  }
  if (threadIdx.x == 0) {
    t1 = vsx_gtime();
    ok = vsx_wait_one(land, len, tag, seq_ctr, timeout_ns, status, 1);
    t2 = vsx_gtime();
  }
  __syncthreads();
  if (ok) vsx_unpack_body(d, land);
  __syncthreads();
  if (threadIdx.x == 0 && spans != nullptr) {
    atomicAdd(spans, t1 - t0);
    atomicAdd(spans + 1, t2 - t1);
    atomicAdd(spans + 2, vsx_gtime() - t2);
    atomicAdd(spans + 3, 1ull);
  }
}

// ======================================================================== 2.0 (B): the head's checked messages
// Path G's message between two stations and the verdict word end in verify1.cu's 48-byte trailer (1.9.1's H6):
//   +0 cks0, +8 cks1   the sender's head input checksum: k_cksum's two sums over the BF16 words of the rows its head
//                      reads (0, 0: none)
//   +16 dig0, +24 dig1 the payload's digest over its 32-bit words w_i (i from 0): sum w_i, sum (i + 1) w_i mod 2^64 (raw
//                      bits), then the meta word added in: dig0 += meta, dig1 += (n + 1) meta (n = len / 4)
//   +32 meta           len | tag << 32 | flags << 48 (VSX_TF_INVALID: the sender's lockstep gave up a receive in this
//                      forward, its status [9] = the forward, as duok.cu's x_give_up writes it)
//   +40 seq            the forward x 256 + tag, written last; the receiver polls it
// The receiver digests the very units it copies out and compares; a failure is counted in the wire's status words as
// verify1.cu counts its own: [7] head inputs, [8] payload or meta, [9] marked invalid by the sender, [12] / [13] the
// first failure's seq (low 32 bits) and kind. A step whose head neither station splits (one logits row, or more than
// the split's rows) sends the verdict word: a 16-byte payload {rows, 0, 0, 0} and the same trailer, so that a torn last
// message of the step (the stations' head inputs differ) is counted before either station takes the step's tokens.
constexpr uint32_t VSX_TR = 48;
constexpr unsigned long long VSX_TF_INVALID = 1ull;
enum { WS_HEAD = 7, WS_PAYLOAD = 8, WS_PEER = 9, WS_FIRST_SEQ = 12, WS_FIRST_KIND = 13 };
enum { VSX_FAULT_FLIP = 1, VSX_FAULT_CKS = 2, VSX_FAULT_INVALID = 3 };   // (tests only: K31_VSX_FAULT, vsplit.py)

// the digest's share of 16-byte unit u of a payload: words 4u .. 4u + 3, word j weighted j + 1
DEV void vsx_dig_unit(uint4 v, uint64_t u, unsigned long long &d0, unsigned long long &d1) {
  const unsigned long long w0 = v.x, w1 = v.y, w2 = v.z, w3 = v.w, s = w0 + w1 + w2 + w3;
  d0 += s;
  d1 += (4ull * u + 1ull) * s + w1 + 2ull * w2 + 3ull * w3;
}

// k_cksum's share (duok.cu, k_cksum_v's form) of 16-byte unit u of BF16 rows: words 8u .. 8u + 7, word i weighted i + 1
DEV void vsx_cks_unit(uint4 v, uint64_t u, unsigned long long &a, unsigned long long &b) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  unsigned long long s = 0ull, t = 0ull;
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const unsigned long long lo = w[q] & 0xFFFFu, hi = w[q] >> 16;
    s += lo + hi;
    t += (unsigned long long)(2 * q) * lo + (unsigned long long)(2 * q + 1) * hi;
  }
  a += s;
  b += (8ull * u + 1ull) * s + t;
}

// the block's four sums into thread 0's (every thread of the block calls it once; blockDim.x a multiple of 32)
DEV void vsx_block_sum4(unsigned long long v[4]) {
  __shared__ unsigned long long part[4][32];
#pragma unroll
  for (int q = 0; q < 4; q++)
    for (int o = 16; o; o >>= 1) v[q] += __shfl_xor_sync(0xffffffffu, v[q], o);
  if ((threadIdx.x & 31) == 0)
    for (int q = 0; q < 4; q++) part[q][threadIdx.x >> 5] = v[q];
  __syncthreads();
  if (threadIdx.x == 0) {
    const int nw = (int)(blockDim.x + 31) >> 5;
    for (int q = 0; q < 4; q++) {
      unsigned long long s = 0ull;
      for (int i = 0; i < nw; i++) s += part[q][i];
      v[q] = s;
    }
  }
}

// The sender of a checked message: path G's (verdict_rows < 0: the half logits the head wrote into the slot before this
// kernel) or the verdict (verdict_rows >= 0: its 16 bytes written here). Every block adds the payload's digest and
// this station's head input checksum (hin: hwords BF16 words, or null) into acc (device, 5 words, zero between
// messages: the four sums, the blocks done); the last block to finish keeps this station's own checksum for its
// receive (hcks), writes the trailer, rings (the plain doorbell when k is 0, vsx_ring_one's form; else a ring-mode
// channel of k descriptors, k_vsx_ring_fast's) and zeroes acc again (the next message's launch follows on the stream).
// fault (tests only) at the forward fault_fwd (-1: every one): 1 flips a payload word after the digest, 2 sends the
// head checksum off by one, 3 sets the invalid flag.
__global__ void __launch_bounds__(256) k_vsx_ring_chk(uint8_t *slot, uint32_t len, int verdict_rows, uint32_t tag,
                                                      const int64_t *seq_ctr, uint8_t *bell, uint32_t k,
                                                      volatile uint64_t *ringst, uint32_t src_off, uint64_t dst_off,
                                                      uint64_t timeout_ns, unsigned *status, const uint16_t *hin,
                                                      uint64_t hwords, unsigned long long *hcks,
                                                      const unsigned *ls_status, unsigned long long *acc, int fault,
                                                      long long fault_fwd) {
  unsigned long long v[4] = {0ull, 0ull, 0ull, 0ull};
  const uint64_t i0 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, step = (uint64_t)gridDim.x * blockDim.x;
  if (verdict_rows < 0) {
    const uint4 *p = (const uint4 *)slot;
    for (uint64_t u = i0; u < len / 16; u += step) vsx_dig_unit(p[u], u, v[0], v[1]);
  }
  if (hin != nullptr) {
    const uint4 *h = (const uint4 *)hin;
    const uint64_t n8 = hwords / 8;
    for (uint64_t u = i0; u < n8; u += step) vsx_cks_unit(h[u], u, v[2], v[3]);
    if (blockIdx.x == 0 && threadIdx.x < hwords - 8 * n8) {      // (the last words, one a thread)
      const uint64_t i = 8 * n8 + threadIdx.x;
      const unsigned long long w = hin[i];
      v[2] += w;
      v[3] += (i + 1ull) * w;
    }
  }
  vsx_block_sum4(v);
  __shared__ int last;
  if (threadIdx.x == 0) {
    for (int q = 0; q < 4; q++) atomicAdd(acc + q, v[q]);
    __threadfence();
    last = atomicAdd(acc + 4, 1ull) == (unsigned long long)gridDim.x - 1ull;
  }
  __syncthreads();
  if (!last || threadIdx.x != 0) return;
  __threadfence();
  unsigned long long d0 = atomicAdd(acc, 0ull), d1 = atomicAdd(acc + 1, 0ull);
  const unsigned long long a = atomicAdd(acc + 2, 0ull), b = atomicAdd(acc + 3, 0ull);
  for (int q = 0; q < 5; q++) acc[q] = 0ull;
  if (verdict_rows >= 0) {                                         // the verdict's payload
    const uint4 w = make_uint4((uint32_t)verdict_rows, 0u, 0u, 0u);
    *(uint4 *)slot = w;
    d0 = d1 = 0ull;
    vsx_dig_unit(w, 0, d0, d1);
  }
  const uint64_t F = (uint64_t)(*(const volatile int64_t *)seq_ctr), seq = F * 256ull + tag;
  const bool hit = fault != 0 && (fault_fwd < 0 || (long long)F == fault_fwd);
  unsigned long long flags = 0ull;
  if (ls_status != nullptr) {
    const unsigned f = (unsigned)(F & 0x7fffffffull);
    if (f != 0u && *(const volatile unsigned *)(ls_status + 9) == f) flags |= VSX_TF_INVALID;
  }
  if (hit && fault == VSX_FAULT_INVALID) flags |= VSX_TF_INVALID;
  const unsigned long long meta = (unsigned long long)len | (unsigned long long)tag << 32 | flags << 48;
  d0 += meta;
  d1 += (unsigned long long)(len / 4u + 1u) * meta;
  unsigned long long c0 = hin != nullptr ? a : 0ull, c1 = hin != nullptr ? b : 0ull;
  if (hcks != nullptr) {                                           // (this station's own, for its receive's check)
    hcks[0] = c0;
    hcks[1] = c1;
  }
  if (hit && fault == VSX_FAULT_CKS) c0 += 1ull;
  uint8_t *tr = slot + len;
  vsx_st64(tr, c0);
  vsx_st64(tr + 8, c1);
  vsx_st64(tr + 16, d0);
  vsx_st64(tr + 24, d1);
  vsx_st64(tr + 32, meta);
  if (hit && fault == VSX_FAULT_FLIP) ((volatile uint32_t *)slot)[0] ^= 0x00010000u;   // (after its digest)
  vsx_st64(tr + 40, seq);
  __threadfence_system();                         // the payload and the trailer before the descriptor and the ring
  if (k == 0) {
    duo_bell *bl = (duo_bell *)bell;
    const uint64_t prev = vsx_ld_acq(&bl->seq);
    vsx_bell_free(bl, prev, timeout_ns, status);
    vsx_st32(&bl->len, len + VSX_TR);
    vsx_st32(&bl->src_off, src_off);
    vsx_st64(&bl->dst_off, dst_off);
    __threadfence_system();
    vsx_st64(&bl->seq, prev + 1);
  } else {
    const uint64_t prev = ringst[0];
    uint64_t ack = ringst[1];
    if (prev + 1 - ack > k) {                     // descriptor prev % k may be unread
      ack = vsx_ld_acq(bell + 24);
      if (prev + 1 - ack > k) {
        atomicAdd(status + ST_WAITED, 1u);
        const uint64_t t0 = vsx_gtime();
        while (prev + 1 - (ack = vsx_ld_acq(bell + 24)) > k)
          if (vsx_gtime() - t0 > timeout_ns) {
            atomicAdd(status + ST_LOST, 1u);
            break;
          }
      }
      ringst[1] = ack;
    }
    uint8_t *dd = bell + 64 + (size_t)(prev % k) * 16;
    vsx_st64(dd, (uint64_t)(len + VSX_TR) | (uint64_t)src_off << 32);
    vsx_st64(dd + 8, dst_off);
    __threadfence_system();
    vsx_st64(bell, prev + 1);
    ringst[0] = prev + 1;
  }
  atomicAdd(status + ST_SENT, 1u);
}

// one warp's thread 0: the checked message's seq at land + len + 40; ok (device int) 1 when it came, 0 after the timeout
// (counted)
__global__ void k_vsx_wait_tr(const uint8_t *land, uint32_t len, uint32_t tag, const int64_t *seq_ctr,
                              uint64_t timeout_ns, unsigned *status, int *ok) {
  if (threadIdx.x != 0) return;
  const uint64_t seq = (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag;
  const volatile uint64_t *ps = (const volatile uint64_t *)(land + len + 40);
  const uint64_t t0 = vsx_gtime();
  int got = 1;
  while (vsx_ld_acq(ps) != seq)
    if (vsx_gtime() - t0 > timeout_ns) {
      got = 0;
      atomicAdd(status + ST_TIMEOUT, 1u);
      atomicExch(status + ST_EXP, (unsigned)seq);
      atomicExch(status + ST_FOUND, (unsigned)vsx_ld_acq(ps));
      break;
    }
  __threadfence_system();                         // the payload's and the trailer's reads after the seq's
  *ok = got;
  if (got) atomicAdd(status + ST_RECV, 1u);
}

// the checks of a received checked message (one thread): digest (d0, d1: the sums over the words as copied, before the
// meta), meta, the head input checksum against this station's own (cks, or null: not compared), the invalid flag
DEV void vsx_check(const uint8_t *land, uint32_t len, uint32_t tag, unsigned long long d0, unsigned long long d1,
                   const unsigned long long *cks, unsigned *status, int extra_bad) {
  const unsigned long long *tr = (const unsigned long long *)(land + len);
  const unsigned long long c0 = __ldcg(tr), c1 = __ldcg(tr + 1), g0 = __ldcg(tr + 2), g1 = __ldcg(tr + 3),
                           meta = __ldcg(tr + 4), seq = __ldcg(tr + 5);
  d0 += meta;
  d1 += (unsigned long long)(len / 4u + 1u) * meta;
  int kind = 0;
  if ((meta & 0xffffffffull) != len || (meta >> 32 & 0xffffull) != tag || g0 != d0 || g1 != d1 || extra_bad)
    kind = WS_PAYLOAD;
  else if (cks != nullptr && c0 != 0ull && (c0 != cks[0] || c1 != cks[1]))
    kind = WS_HEAD;
  else if (meta >> 48 & VSX_TF_INVALID)
    kind = WS_PEER;
  if (kind) {
    atomicAdd(status + kind, 1u);
    if (atomicCAS(status + WS_FIRST_SEQ, 0u, (unsigned)seq) == 0u) atomicExch(status + WS_FIRST_KIND, (unsigned)kind);
  }
}

// path G's whole rows from the checked message (as k_vsx_assemble), every block digesting the peer's units as it copies
// them; the last block to finish checks (acc: 3 device words, zero between messages, zeroed again here). After a
// timeout (ok 0) nothing is copied or checked: the wait counted it
__global__ void __launch_bounds__(256) k_vsx_assemble_chk(const uint4 *mine, const uint4 *peer, uint4 *out,
                                                          uint32_t rows, uint32_t half16, uint32_t lo_is_first,
                                                          const int *ok, uint32_t tag, const unsigned long long *cks,
                                                          unsigned *status, unsigned long long *acc) {
  if (!*(const volatile int *)ok) return;
  const uint32_t row16 = 2 * half16;
  const uint32_t mine_off = lo_is_first ? 0 : half16, peer_off = lo_is_first ? half16 : 0;
  const uint32_t n = rows * half16;
  unsigned long long v[4] = {0ull, 0ull, 0ull, 0ull};
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const uint32_t r = i / half16, c = i - r * half16;
    const uint4 x = __ldcg(peer + i);
    out[(size_t)r * row16 + mine_off + c] = mine[i];
    out[(size_t)r * row16 + peer_off + c] = x;
    vsx_dig_unit(x, i, v[0], v[1]);
  }
  vsx_block_sum4(v);
  __shared__ int last;
  if (threadIdx.x == 0) {
    atomicAdd(acc, v[0]);
    atomicAdd(acc + 1, v[1]);
    __threadfence();
    last = atomicAdd(acc + 2, 1ull) == (unsigned long long)gridDim.x - 1ull;
  }
  __syncthreads();
  if (!last || threadIdx.x != 0) return;
  __threadfence();
  const unsigned long long d0 = atomicAdd(acc, 0ull), d1 = atomicAdd(acc + 1, 0ull);
  acc[0] = acc[1] = acc[2] = 0ull;
  vsx_check((const uint8_t *)peer, n * 16, tag, d0, d1, cks, status, 0);
}

// the peer's verdict word (one thread): wait for it, then its checks and its rows against this step's
__global__ void k_vsx_verdict_check(const uint8_t *land, uint32_t rows, uint32_t tag, const int64_t *seq_ctr,
                                    uint64_t timeout_ns, const unsigned long long *cks, unsigned *status) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const uint64_t seq = (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag;
  const volatile uint64_t *ps = (const volatile uint64_t *)(land + 16 + 40);
  const uint64_t t0 = vsx_gtime();
  while (vsx_ld_acq(ps) != seq)
    if (vsx_gtime() - t0 > timeout_ns) {
      atomicAdd(status + ST_TIMEOUT, 1u);
      atomicExch(status + ST_EXP, (unsigned)seq);
      atomicExch(status + ST_FOUND, (unsigned)vsx_ld_acq(ps));
      return;
    }
  __threadfence_system();
  atomicAdd(status + ST_RECV, 1u);
  const uint4 w = __ldcg((const uint4 *)land);
  unsigned long long d0 = 0ull, d1 = 0ull;
  vsx_dig_unit(w, 0, d0, d1);
  vsx_check(land, 16, tag, d0, d1, cks, status, w.x != rows);
}

// ---------------------------------------------------------------- 2.0 (B), path G's checked message by chunks
// The single digest above (k_vsx_ring_chk / k_vsx_assemble_chk, kept for the verdict word and K31_VERIFY1=2's g_post)
// cost path G +11.1 us a step at T 5 in unit B192U2 (12-19 19:11; +6.4 median): on each side the blocks' sums met in
// global atomics, a fence, a counter and a last block, and the sender's last block then read three words of host
// memory one after another. Path G's message is now checked by chunks of VSX_CH 16-byte units (16 KiB):
//   sender    every block digests whole chunks and stores each chunk's two sums in the message itself (no sums cross
//             blocks); one more block reads the host's words meanwhile (the plain doorbell's last ring and the proxy's
//             ack, the lockstep's give-up word); one counter across the blocks, and the last of them writes the tail
//             and rings
//   receiver  every block copies whole chunks out, digests them as it copies and compares each chunk's sums where it
//             made them; one block checks the tail; a failure is counted once a message; no block waits for another
// The message: payload (len bytes) | the payload's chunk digests (npc x 16 B) | the head input's checksums by chunk of
// its rows (nhc x 16 B; none without a head) | meta, mcheck, 0, seq (32 B, seq last: the receiver polls it). A chunk's
// digest is its share of the single digest (vsx_dig_unit's sums over its units, at their index in the payload) and a
// head chunk's its share of the head input checksum (vsx_cks_unit's), so together they say what the single sums said,
// and each says where. mcheck ties meta to the message's seq: a stale meta under a fresh seq does not pass.
constexpr uint32_t VSX_CH = 1024;
__host__ __device__ inline uint64_t vsx_nch(uint64_t units) { return (units + VSX_CH - 1) / VSX_CH; }
__host__ __device__ inline uint64_t vsx_trc_bytes(uint64_t len, uint64_t hunits) {
  return 16ull * (vsx_nch(len / 16) + vsx_nch(hunits)) + 32ull;
}
DEV unsigned long long vsx_mcheck(unsigned long long meta, unsigned long long seq) {
  return (meta ^ 0x9E3779B97F4A7C15ull) * (seq | 1ull) + seq;
}

// a block's two sums into thread 0's; every thread of the block calls it (blockDim.x a multiple of 32, at most 1024),
// as often as it likes (the shared words are free again when it returns)
DEV void vsx_block_sum2(unsigned long long &a, unsigned long long &b) {
  __shared__ unsigned long long part[2][32];
  for (int o = 16; o; o >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, o);
    b += __shfl_xor_sync(0xffffffffu, b, o);
  }
  if ((threadIdx.x & 31) == 0) {
    part[0][threadIdx.x >> 5] = a;
    part[1][threadIdx.x >> 5] = b;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long s = 0ull, t = 0ull;
    for (int i = 0; i < (int)(blockDim.x + 31) >> 5; i++) {
      s += part[0][i];
      t += part[1][i];
    }
    a = s;
    b = t;
  }
  __syncthreads();
}

// a failed check, counted once a message (rflag, device: the seq of the last message counted; the first block to find
// a failure of this seq counts it), the first failure's seq and kind kept as vsx_check keeps them
DEV void vsx_count_once(unsigned *status, unsigned long long *rflag, unsigned long long seq, int kind) {
  if (atomicExch(rflag, seq) == seq) return;
  atomicAdd(status + kind, 1u);
  if (atomicCAS(status + WS_FIRST_SEQ, 0u, (unsigned)seq) == 0u) atomicExch(status + WS_FIRST_KIND, (unsigned)kind);
}

// The sender. ctl (device, 4 words): [0] the blocks done (zero between messages), [1] the invalid flag, [2] the plain
// doorbell's last ring, [3] 1 when the proxy had read that ring as this message began. Blocks 0 .. gridDim.x - 2
// digest (the payload's chunks, then the head's: hin, hunits 16-byte units of BF16 rows, or null), block gridDim.x - 1
// reads the host's words; the last block to finish writes the tail and rings: the plain doorbell when k is 0 (waiting
// for the proxy only if it had not read the last ring), else a ring-mode channel of k descriptors as k_vsx_ring_chk.
// hcks (device): this station's own head checksums by chunk, for its receive. fault (tests only) at the forward
// fault_fwd (-1: every one): 1 flips a payload word after the digests, 2 sends the first head chunk's checksum off by
// one, 3 sets the invalid flag.
__global__ void __launch_bounds__(1024) k_vsx_ring_chunks(uint8_t *slot, uint32_t len, uint32_t tag,
                                                          const int64_t *seq_ctr, uint8_t *bell, uint32_t k,
                                                          volatile uint64_t *ringst, uint32_t src_off, uint64_t dst_off,
                                                          uint64_t timeout_ns, unsigned *status, const uint4 *hin,
                                                          uint32_t hunits, unsigned long long *hcks,
                                                          const unsigned *ls_status, unsigned long long *ctl,
                                                          int fault, long long fault_fwd) {
  const uint32_t npc = (uint32_t)vsx_nch(len / 16), nhc = (uint32_t)vsx_nch(hunits), nbd = gridDim.x - 1;
  unsigned long long *dg = (unsigned long long *)(slot + len);
  const uint64_t F = (uint64_t)(*(const volatile int64_t *)seq_ctr);
  if (blockIdx.x == nbd) {                       // the host's words, while the others digest
    if (threadIdx.x == 0) {
      unsigned long long fl = 0ull;
      if (ls_status != nullptr) {
        const unsigned f = (unsigned)(F & 0x7fffffffull);
        if (f != 0u && vsx_ld_rlx32(ls_status + 9) == f) fl = VSX_TF_INVALID;
      }
      if (k == 0) {
        duo_bell *bl = (duo_bell *)bell;
        const uint64_t prev = vsx_ld_rlx(&bl->seq);
        ctl[2] = prev;
        ctl[3] = vsx_ld_acq(&bl->ack) == prev ? 1ull : 0ull;
      }
      ctl[1] = fl;
    }
  } else {
    const uint32_t U = len / 16;
    for (uint32_t it = blockIdx.x; it < npc + nhc; it += nbd) {
      unsigned long long a = 0ull, b = 0ull;
      if (it < npc) {
        const uint4 *p = (const uint4 *)slot;
        const uint32_t u1 = min(U, (it + 1) * VSX_CH);
        for (uint32_t u = it * VSX_CH + threadIdx.x; u < u1; u += blockDim.x) vsx_dig_unit(p[u], u, a, b);
      } else {
        const uint32_t j = it - npc, u1 = min(hunits, (j + 1) * VSX_CH);
        for (uint32_t u = j * VSX_CH + threadIdx.x; u < u1; u += blockDim.x) vsx_cks_unit(hin[u], u, a, b);
      }
      vsx_block_sum2(a, b);
      if (threadIdx.x == 0) {
        dg[2 * it] = a;
        dg[2 * it + 1] = b;
        if (it >= npc && hcks != nullptr) {
          hcks[2 * (it - npc)] = a;
          hcks[2 * (it - npc) + 1] = b;
        }
      }
    }
  }
  __shared__ int last;
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(ctl, 1ull) == (unsigned long long)gridDim.x - 1ull;
  }
  __syncthreads();
  if (!last || threadIdx.x != 0) return;
  __threadfence();
  ctl[0] = 0ull;
  const uint64_t seq = F * 256ull + tag;
  const bool hit = fault != 0 && (fault_fwd < 0 || (long long)F == fault_fwd);
  unsigned long long flags = *(volatile unsigned long long *)(ctl + 1);
  if (hit && fault == VSX_FAULT_INVALID) flags |= VSX_TF_INVALID;
  if (hit && fault == VSX_FAULT_CKS && nhc > 0) dg[2 * npc] = __ldcg(dg + 2 * npc) + 1ull;   // (the sent copy; hcks own)
  if (hit && fault == VSX_FAULT_FLIP) ((volatile uint32_t *)slot)[0] ^= 0x00010000u;          // (after its digest)
  const unsigned long long meta = (unsigned long long)len | (unsigned long long)tag << 32 | flags << 48;
  uint8_t *tail = slot + len + 16ull * (npc + nhc);
  vsx_st64(tail, meta);
  vsx_st64(tail + 8, vsx_mcheck(meta, seq));
  vsx_st64(tail + 16, 0ull);
  vsx_st64(tail + 24, seq);
  __threadfence_system();                         // the payload, the digests and the tail before the descriptor and ring
  const uint32_t mlen = len + (uint32_t)vsx_trc_bytes(len, hunits);
  if (k == 0) {
    duo_bell *bl = (duo_bell *)bell;
    const uint64_t prev = *(volatile unsigned long long *)(ctl + 2);
    if (*(volatile unsigned long long *)(ctl + 3) == 0ull) vsx_bell_free(bl, prev, timeout_ns, status);
    vsx_st32(&bl->len, mlen);
    vsx_st32(&bl->src_off, src_off);
    vsx_st64(&bl->dst_off, dst_off);
    __threadfence_system();
    vsx_st64(&bl->seq, prev + 1);
  } else {
    const uint64_t prev = ringst[0];
    uint64_t ack = ringst[1];
    if (prev + 1 - ack > k) {                     // descriptor prev % k may be unread
      ack = vsx_ld_acq(bell + 24);
      if (prev + 1 - ack > k) {
        atomicAdd(status + ST_WAITED, 1u);
        const uint64_t t0 = vsx_gtime();
        while (prev + 1 - (ack = vsx_ld_acq(bell + 24)) > k)
          if (vsx_gtime() - t0 > timeout_ns) {
            atomicAdd(status + ST_LOST, 1u);
            break;
          }
      }
      ringst[1] = ack;
    }
    uint8_t *dd = bell + 64 + (size_t)(prev % k) * 16;
    vsx_st64(dd, (uint64_t)mlen | (uint64_t)src_off << 32);
    vsx_st64(dd + 8, dst_off);
    __threadfence_system();
    vsx_st64(bell, prev + 1);
    ringst[0] = prev + 1;
  }
  atomicAdd(status + ST_SENT, 1u);
}

// The receiver's whole rows from a message by chunks, after k_vsx_wait found its seq (ok 1; after a timeout, ok 0,
// nothing is copied or checked). Items: the payload's chunks (copied out as k_vsx_assemble copies, digested as copied,
// compared with the peer's sums for that chunk), the head's chunks (this station's own checksums, hcks, against the
// peer's; hcks null: not compared) and the tail (meta's len and tag, mcheck, the invalid flag). A failure: payload or
// tail [8], head input [7], marked invalid [9], counted once a message (rflag).
__global__ void __launch_bounds__(1024) k_vsx_assemble_chunks(const uint4 *mine, const uint8_t *land, uint4 *out,
                                                              uint32_t rows, uint32_t half16, uint32_t lo_is_first,
                                                              const int *ok, uint32_t tag, uint32_t hunits,
                                                              const unsigned long long *hcks, const int64_t *seq_ctr,
                                                              unsigned *status, unsigned long long *rflag) {
  if (!*(const volatile int *)ok) return;
  const uint4 *peer = (const uint4 *)land;
  const uint32_t U = rows * half16, len = 16u * U, npc = (uint32_t)vsx_nch(U), nhc = (uint32_t)vsx_nch(hunits);
  const unsigned long long *dg = (const unsigned long long *)(land + len);
  const unsigned long long *tail = dg + 2ull * (npc + nhc);
  const unsigned long long seq = (unsigned long long)(*(const volatile int64_t *)seq_ctr) * 256ull + tag;
  const uint32_t row16 = 2 * half16, mine_off = lo_is_first ? 0 : half16, peer_off = lo_is_first ? half16 : 0;
  for (uint32_t it = blockIdx.x; it <= npc + nhc; it += gridDim.x) {
    int bad = 0;
    if (it < npc) {
      unsigned long long a = 0ull, b = 0ull, e0 = 0ull, e1 = 0ull;
      if (threadIdx.x == 0) {                    // (the peer's sums for this chunk, loaded while the block copies)
        e0 = __ldcg(dg + 2 * it);
        e1 = __ldcg(dg + 2 * it + 1);
      }
      const uint32_t u1 = min(U, (it + 1) * VSX_CH);
      for (uint32_t u = it * VSX_CH + threadIdx.x; u < u1; u += blockDim.x) {
        const uint32_t r = u / half16, c = u - r * half16;
        const uint4 x = __ldcg(peer + u);
        out[(size_t)r * row16 + mine_off + c] = mine[u];
        out[(size_t)r * row16 + peer_off + c] = x;
        vsx_dig_unit(x, u, a, b);
      }
      vsx_block_sum2(a, b);
      if (threadIdx.x == 0 && (e0 != a || e1 != b)) bad = WS_PAYLOAD;
    } else if (threadIdx.x == 0 && it < npc + nhc) {
      const uint32_t j = it - npc;
      if (hcks != nullptr && (__ldcg(dg + 2 * it) != hcks[2 * j] || __ldcg(dg + 2 * it + 1) != hcks[2 * j + 1]))
        bad = WS_HEAD;
    } else if (threadIdx.x == 0) {
      const unsigned long long meta = __ldcg(tail), mc = __ldcg(tail + 1);
      if (mc != vsx_mcheck(meta, seq) || (meta & 0xffffffffffffull) != ((unsigned long long)len | (unsigned long long)tag << 32))
        bad = WS_PAYLOAD;
      else if (meta >> 48 & VSX_TF_INVALID)
        bad = WS_PEER;
    }
    if (bad) vsx_count_once(status, rflag, seq, bad);
  }
}

static cudaStream_t vsx_stream() { return c10::cuda::getCurrentCUDAStream(); }

int64_t vsx_ring(int64_t slot, int64_t len, int64_t tag, int64_t seq_ctr, int64_t bell, int64_t src_off, int64_t dst_off,
                 int64_t timeout_ns, int64_t status) {
  if (len % 16 != 0) return -1;
  k_vsx_ring<<<1, 1, 0, vsx_stream()>>>((uint8_t *)slot, (uint32_t)len, (uint32_t)tag, (const int64_t *)seq_ctr,
                                         (duo_bell *)bell, (uint32_t)src_off, (uint64_t)dst_off, (uint64_t)timeout_ns,
                                         (unsigned *)status);
  return (int64_t)cudaGetLastError();
}

int64_t vsx_gather(int64_t mine, int64_t land, int64_t out, int64_t rows, int64_t half_bytes, int64_t lo_is_first,
                   int64_t tag, int64_t seq_ctr, int64_t timeout_ns, int64_t status, int64_t ok, int64_t blocks) {
  if (half_bytes % 16 != 0 || rows <= 0) return -1;
  const uint32_t half16 = (uint32_t)(half_bytes / 16);
  int nb = (int)blocks;
  if (nb <= 0) {
    const int64_t want = (rows * half16 + 255) / 256;
    nb = (int)(want < 1 ? 1 : (want > 264 ? 264 : want));
  }
  cudaStream_t st = vsx_stream();
  k_vsx_wait<<<1, 32, 0, st>>>((const uint8_t *)land, (uint32_t)(rows * half_bytes), (uint32_t)tag,
                               (const int64_t *)seq_ctr, (uint64_t)timeout_ns, (unsigned *)status, (int *)ok);
  k_vsx_assemble<<<nb, 256, 0, st>>>((const uint4 *)mine, (const uint4 *)land, (uint4 *)out, (uint32_t)rows, half16,
                                     (uint32_t)lo_is_first, (const int *)ok);
  return (int64_t)cudaGetLastError();
}

// the same over a ring-mode channel of k descriptors (k_vsx_ring_fast)
int64_t vsx_ring_fast(int64_t slot, int64_t len, int64_t tag, int64_t seq_ctr, int64_t bell, int64_t k, int64_t ringst,
                      int64_t src_off, int64_t dst_off, int64_t timeout_ns, int64_t status) {
  if (len % 16 != 0 || k < 1) return -1;
  k_vsx_ring_fast<<<1, 1, 0, vsx_stream()>>>((uint8_t *)slot, (uint32_t)len, (uint32_t)tag, (const int64_t *)seq_ctr,
                                              (uint8_t *)bell, (uint32_t)k, (volatile uint64_t *)ringst, (uint32_t)src_off,
                                              (uint64_t)dst_off, (uint64_t)timeout_ns, (unsigned *)status);
  return (int64_t)cudaGetLastError();
}

// vsx_gather's two kernels with the fast wait
int64_t vsx_gather_fast(int64_t mine, int64_t land, int64_t out, int64_t rows, int64_t half_bytes, int64_t lo_is_first,
                        int64_t tag, int64_t seq_ctr, int64_t timeout_ns, int64_t status, int64_t ok) {
  if (half_bytes % 16 != 0 || rows <= 0) return -1;
  const uint32_t half16 = (uint32_t)(half_bytes / 16);
  const int64_t want = (rows * half16 + 255) / 256;
  const int nb = (int)(want < 1 ? 1 : (want > 264 ? 264 : want));
  cudaStream_t st = vsx_stream();
  k_vsx_wait_fast<<<1, 32, 0, st>>>((const uint8_t *)land, (uint32_t)(rows * half_bytes), (uint32_t)tag,
                                    (const int64_t *)seq_ctr, (uint64_t)timeout_ns, (unsigned *)status, (int *)ok);
  k_vsx_assemble<<<nb, 256, 0, st>>>((const uint4 *)mine, (const uint4 *)land, (uint4 *)out, (uint32_t)rows, half16,
                                     (uint32_t)lo_is_first, (const int *)ok);
  return (int64_t)cudaGetLastError();
}

int64_t vsx_wait_fast(int64_t land, int64_t len, int64_t tag, int64_t seq_ctr, int64_t timeout_ns, int64_t status,
                      int64_t ok) {
  if (len % 16 != 0) return -1;
  k_vsx_wait_fast<<<1, 32, 0, vsx_stream()>>>((const uint8_t *)land, (uint32_t)len, (uint32_t)tag, (const int64_t *)seq_ctr,
                                              (uint64_t)timeout_ns, (unsigned *)status, (int *)ok);
  return (int64_t)cudaGetLastError();
}

// the wait alone, for a message whose reader takes it from the landing slot (draftcand.cu)
int64_t vsx_wait(int64_t land, int64_t len, int64_t tag, int64_t seq_ctr, int64_t timeout_ns, int64_t status, int64_t ok) {
  if (len % 16 != 0) return -1;
  k_vsx_wait<<<1, 32, 0, vsx_stream()>>>((const uint8_t *)land, (uint32_t)len, (uint32_t)tag, (const int64_t *)seq_ctr,
                                         (uint64_t)timeout_ns, (unsigned *)status, (int *)ok);
  return (int64_t)cudaGetLastError();
}

// behind a wait (its ok): out = mine + peer, n bytes of BF16
int64_t vsx_add(int64_t mine, int64_t land, int64_t out, int64_t n, int64_t ok) {
  if (n % 16 != 0 || n < 16) return -1;
  const uint32_t units = (uint32_t)(n / 16);
  k_vsx_add<<<(int)((units + 255) / 256), 256, 0, vsx_stream()>>>((const uint4 *)mine, (const uint4 *)land, (uint4 *)out,
                                                                  units, (const int *)ok);
  return (int64_t)cudaGetLastError();
}

// n: FP32 values (a multiple of 4)
int64_t vsx_sum32(int64_t mine, int64_t land, int64_t out, int64_t n, int64_t tag, int64_t seq_ctr, int64_t timeout_ns,
                  int64_t status) {
  if (n < 4 || n % 4 != 0) return -1;
  const uint32_t n4 = (uint32_t)(n / 4);
  k_vsx_sum32<<<(int)((n4 + 1023) / 1024), 256, 0, vsx_stream()>>>((const float4 *)mine, (const float4 *)land, (uint2 *)out, n4,
                                                                   (uint32_t)tag, (const int64_t *)seq_ctr, (uint64_t)timeout_ns,
                                                                   (unsigned *)status);
  return (int64_t)cudaGetLastError();
}

static vsx_desc vsx_desc_of(torch::Tensor parts, int64_t rows, int64_t logits, int64_t logits_row_bytes, int64_t draft,
                            int64_t logits_es, int64_t draft_es, int64_t lo, int64_t hi) {
  // parts: int64 [nparts, 5] on the host: base, row_bytes, c0_bytes, pc0_bytes, n_bytes
  TORCH_CHECK(parts.device().is_cpu() && parts.dtype() == torch::kInt64 && parts.dim() == 2 && parts.size(1) == 5 &&
              parts.size(0) <= 4, "vsx: parts must be a host int64 [<= 4, 5] tensor");
  vsx_desc d{};
  const int64_t *p = parts.data_ptr<int64_t>();
  d.nparts = (uint32_t)parts.size(0);
  for (uint32_t i = 0; i < d.nparts; ++i) {
    d.part[i].base = (uint64_t)p[5 * i];
    d.part[i].row_bytes = (uint64_t)p[5 * i + 1];
    d.part[i].c0_bytes = (uint32_t)p[5 * i + 2];
    d.part[i].pc0_bytes = (uint32_t)p[5 * i + 3];
    d.part[i].n_bytes = (uint32_t)p[5 * i + 4];
    TORCH_CHECK(d.part[i].n_bytes % 4 == 0 && d.part[i].c0_bytes % 4 == 0 && d.part[i].pc0_bytes % 4 == 0 &&
                d.part[i].row_bytes % 4 == 0 && d.part[i].base % 4 == 0, "vsx: parts must be 4-byte aligned");
  }
  d.rows = (uint32_t)rows;
  d.logits = (uint64_t)logits;
  d.logits_row_bytes = (uint64_t)logits_row_bytes;
  d.draft = (uint64_t)draft;
  d.logits_es = (uint32_t)logits_es;
  d.draft_es = (uint32_t)draft_es;
  d.lo = (uint32_t)lo;
  d.hi = (uint32_t)hi;
  TORCH_CHECK(!d.logits || ((d.logits_es == 2 || d.logits_es == 4) && (d.draft_es == 4 || d.draft_es == 8)),
              "vsx: logits of 2 or 4 bytes, draft ids of 4 or 8");
  return d;
}

int64_t vsx_payload(torch::Tensor parts, int64_t rows, int64_t with_logits) {
  vsx_desc d = vsx_desc_of(parts, rows, with_logits ? 1 : 0, 0, 0, 2, 4, 0, 0);
  return (int64_t)vsx_payload_bytes(d);
}

int64_t vsx_pack(torch::Tensor parts, int64_t rows, int64_t logits, int64_t logits_row_bytes, int64_t draft,
                 int64_t logits_es, int64_t draft_es, int64_t lo, int64_t hi, int64_t slot, int64_t len, int64_t tag,
                 int64_t seq_ctr, int64_t bell, int64_t src_off, int64_t dst_off, int64_t timeout_ns, int64_t status) {
  vsx_desc d = vsx_desc_of(parts, rows, logits, logits_row_bytes, draft, logits_es, draft_es, lo, hi);
  if ((int64_t)vsx_payload_bytes(d) != len) return -2;
  k_vsx_pack<<<1, 1024, 0, vsx_stream()>>>(d, (uint8_t *)slot, (uint32_t)len, (uint32_t)tag, (const int64_t *)seq_ctr,
                                           (duo_bell *)bell, (uint32_t)src_off, (uint64_t)dst_off,
                                           (uint64_t)timeout_ns, (unsigned *)status);
  return (int64_t)cudaGetLastError();
}

int64_t vsx_unpack(torch::Tensor parts, int64_t rows, int64_t logits, int64_t logits_row_bytes, int64_t draft,
                   int64_t logits_es, int64_t draft_es, int64_t lo, int64_t hi, int64_t land, int64_t len, int64_t tag,
                   int64_t seq_ctr, int64_t timeout_ns, int64_t status) {
  vsx_desc d = vsx_desc_of(parts, rows, logits, logits_row_bytes, draft, logits_es, draft_es, lo, hi);
  if ((int64_t)vsx_payload_bytes(d) != len) return -2;
  k_vsx_unpack<<<1, 1024, 0, vsx_stream()>>>(d, (const uint8_t *)land, (uint32_t)len, (uint32_t)tag,
                                             (const int64_t *)seq_ctr, (uint64_t)timeout_ns, (unsigned *)status);
  return (int64_t)cudaGetLastError();
}

int64_t vsx_exch(torch::Tensor parts, int64_t rows, int64_t logits, int64_t logits_row_bytes, int64_t draft,
                 int64_t logits_es, int64_t draft_es, int64_t lo, int64_t hi, int64_t slot, int64_t land, int64_t len,
                 int64_t tag, int64_t seq_ctr, int64_t bell, int64_t src_off, int64_t dst_off, int64_t timeout_ns,
                 int64_t status, int64_t spans) {
  vsx_desc d = vsx_desc_of(parts, rows, logits, logits_row_bytes, draft, logits_es, draft_es, lo, hi);
  if ((int64_t)vsx_payload_bytes(d) != len) return -2;
  k_vsx_exch<<<1, 256, 0, vsx_stream()>>>(d, (uint8_t *)slot, (const uint8_t *)land, (uint32_t)len, (uint32_t)tag,
                                          (const int64_t *)seq_ctr, (duo_bell *)bell, (uint32_t)src_off,
                                          (uint64_t)dst_off, (uint64_t)timeout_ns, (unsigned *)status,
                                          (unsigned long long *)spans);
  return (int64_t)cudaGetLastError();
}

// 2.0 (B): the checked messages' launchers. ring_chk: path G's message of len bytes in its slot (verdict_rows -1), or
// the verdict word (len 16, verdict_rows >= 0); k: the channel's descriptors (0: the plain doorbell); hin / hwords: the
// head's input rows (BF16, 16-byte aligned; 0: none); hcks: 2 device words for this station's own checksum; acc: 5
// device words (zero). gather_chk: path G's wait and whole rows with the checks; cks: this station's checksum (hcks; 0:
// not compared); acc: 3 device words (zero), not ring_chk's. verdict_check: the peer's verdict word.
int64_t vsx_ring_chk(int64_t slot, int64_t len, int64_t verdict_rows, int64_t tag, int64_t seq_ctr, int64_t bell,
                     int64_t k, int64_t ringst, int64_t src_off, int64_t dst_off, int64_t timeout_ns, int64_t status,
                     int64_t hin, int64_t hwords, int64_t hcks, int64_t ls_status, int64_t acc, int64_t fault,
                     int64_t fault_fwd) {
  if (len <= 0 || len % 16 != 0 || k < 0 || (verdict_rows >= 0 && len != 16) || hwords < 0 || hin % 16 != 0 || !acc)
    return -1;
  const int64_t units = verdict_rows >= 0 ? 0 : len / 16, hunits = hin ? hwords / 8 : 0;
  const int64_t want = ((units > hunits ? units : hunits) + 1023) / 1024;
  const int nb = (int)(want < 1 ? 1 : (want > 132 ? 132 : want));
  k_vsx_ring_chk<<<nb, 256, 0, vsx_stream()>>>((uint8_t *)slot, (uint32_t)len, (int)verdict_rows, (uint32_t)tag,
                                               (const int64_t *)seq_ctr, (uint8_t *)bell, (uint32_t)k,
                                               (volatile uint64_t *)ringst, (uint32_t)src_off, (uint64_t)dst_off,
                                               (uint64_t)timeout_ns, (unsigned *)status, (const uint16_t *)hin,
                                               (uint64_t)hwords, (unsigned long long *)hcks, (const unsigned *)ls_status,
                                               (unsigned long long *)acc, (int)fault, (long long)fault_fwd);
  return (int64_t)cudaGetLastError();
}

int64_t vsx_gather_chk(int64_t mine, int64_t land, int64_t out, int64_t rows, int64_t half_bytes, int64_t lo_is_first,
                       int64_t tag, int64_t seq_ctr, int64_t timeout_ns, int64_t status, int64_t ok, int64_t cks,
                       int64_t acc) {
  if (half_bytes % 16 != 0 || rows <= 0 || !acc) return -1;
  const uint32_t half16 = (uint32_t)(half_bytes / 16);
  const int64_t want = (rows * half16 + 255) / 256;
  const int nb = (int)(want < 1 ? 1 : (want > 264 ? 264 : want));
  cudaStream_t st = vsx_stream();
  k_vsx_wait_tr<<<1, 32, 0, st>>>((const uint8_t *)land, (uint32_t)(rows * half_bytes), (uint32_t)tag,
                                  (const int64_t *)seq_ctr, (uint64_t)timeout_ns, (unsigned *)status, (int *)ok);
  k_vsx_assemble_chk<<<nb, 256, 0, st>>>((const uint4 *)mine, (const uint4 *)land, (uint4 *)out, (uint32_t)rows, half16,
                                         (uint32_t)lo_is_first, (const int *)ok, (uint32_t)tag,
                                         (const unsigned long long *)cks, (unsigned *)status, (unsigned long long *)acc);
  return (int64_t)cudaGetLastError();
}

int64_t vsx_verdict_check(int64_t land, int64_t rows, int64_t tag, int64_t seq_ctr, int64_t timeout_ns, int64_t cks,
                          int64_t status) {
  k_vsx_verdict_check<<<1, 32, 0, vsx_stream()>>>((const uint8_t *)land, (uint32_t)rows, (uint32_t)tag,
                                                  (const int64_t *)seq_ctr, (uint64_t)timeout_ns,
                                                  (const unsigned long long *)cks, (unsigned *)status);
  return (int64_t)cudaGetLastError();
}

// (2.0, B) path G's message by chunks: the sender (one block a chunk of the payload or of the head's rows, up to 264,
// and the block of the host's words). hwords: the head rows' BF16 words (a multiple of 8; 0 without a head); hcks:
// this station's own checksums by chunk (2 words each, room for hcks_chunks chunks)
int64_t vsx_ring_chunks(int64_t slot, int64_t len, int64_t tag, int64_t seq_ctr, int64_t bell, int64_t k, int64_t ringst,
                        int64_t src_off, int64_t dst_off, int64_t timeout_ns, int64_t status, int64_t hin, int64_t hwords,
                        int64_t hcks, int64_t hcks_chunks, int64_t ls_status, int64_t ctl, int64_t fault,
                        int64_t fault_fwd) {
  const uint64_t hunits = hin ? (uint64_t)hwords / 8 : 0;
  if (len <= 0 || len % 16 != 0 || len > 0x7fffffff || k < 0 || hwords < 0 || hwords % 8 != 0 || hin % 16 != 0 || !ctl ||
      (hunits && (!hcks || vsx_nch(hunits) > (uint64_t)hcks_chunks)))
    return -1;
  const uint64_t items = vsx_nch((uint64_t)len / 16) + vsx_nch(hunits);
  const int nbd = (int)(items > 264 ? 264 : items);
  k_vsx_ring_chunks<<<nbd + 1, 1024, 0, vsx_stream()>>>((uint8_t *)slot, (uint32_t)len, (uint32_t)tag,
                                                        (const int64_t *)seq_ctr, (uint8_t *)bell, (uint32_t)k,
                                                        (volatile uint64_t *)ringst, (uint32_t)src_off, (uint64_t)dst_off,
                                                        (uint64_t)timeout_ns, (unsigned *)status, (const uint4 *)hin,
                                                        (uint32_t)hunits, (unsigned long long *)hcks,
                                                        (const unsigned *)ls_status, (unsigned long long *)ctl,
                                                        (int)fault, (long long)fault_fwd);
  return (int64_t)cudaGetLastError();
}

// ... and the receiver: one warp waits for the seq at the message's end (k_vsx_wait), then the whole rows and the
// checks by chunk. hwords: the head rows' words as the sender's (its message's layout); hcks: this station's own
// checksums by chunk (0: the head input not compared); rflag (device): the count-once word
int64_t vsx_gather_chunks(int64_t mine, int64_t land, int64_t out, int64_t rows, int64_t half_bytes, int64_t lo_is_first,
                          int64_t tag, int64_t seq_ctr, int64_t timeout_ns, int64_t status, int64_t ok, int64_t hcks,
                          int64_t hwords, int64_t rflag) {
  if (half_bytes % 16 != 0 || rows <= 0 || hwords < 0 || hwords % 8 != 0 || !rflag ||
      (uint64_t)rows * (uint64_t)half_bytes > 0x7fffffffull)
    return -1;
  const uint64_t len = (uint64_t)rows * (uint64_t)half_bytes, hunits = (uint64_t)hwords / 8;
  cudaStream_t st = vsx_stream();
  k_vsx_wait<<<1, 32, 0, st>>>((const uint8_t *)land + len + vsx_trc_bytes(len, hunits) - 8, 0u, (uint32_t)tag,
                               (const int64_t *)seq_ctr, (uint64_t)timeout_ns, (unsigned *)status, (int *)ok);
  const uint64_t items = vsx_nch(len / 16) + vsx_nch(hunits) + 1;
  const int nb = (int)(items > 264 ? 264 : items);
  k_vsx_assemble_chunks<<<nb, 1024, 0, st>>>((const uint4 *)mine, (const uint8_t *)land, (uint4 *)out, (uint32_t)rows,
                                             (uint32_t)(half_bytes / 16), (uint32_t)lo_is_first, (const int *)ok,
                                             (uint32_t)tag, (uint32_t)hunits, (const unsigned long long *)hcks,
                                             (const int64_t *)seq_ctr, (unsigned *)status,
                                             (unsigned long long *)rflag);
  return (int64_t)cudaGetLastError();
}

// ================================================================================================= N-way extensions
// Keep all N = 2 kernels and bindings above 100% untouched. Below: multi-peer (N = 2..8, P = N - 1 <= 7) wait,
// variable-width vocab gather, Path-S unpack/exchange (with exact lo_p <= c < hi_p draft ownership), and canonical
// 0 -> 1 -> ... -> N - 1 FP32 __fadd_rn reductions for K31_LS_MLP0 (BF16) and K31_LS_DRAFT_MLP (FP32).
constexpr int VSX_MAX_RANKS = 8;
constexpr int VSX_MAX_PEERS = VSX_MAX_RANKS - 1;

struct vsx_wait_n_args {
  const uint8_t *peers[VSX_MAX_PEERS];
  uint32_t peer_bytes[VSX_MAX_PEERS];
  uint32_t n_peers;
};

struct vsx_ptrs_n {
  const void *p[VSX_MAX_PEERS];
};

struct vsx_gather_n_args {
  const uint4 *own;
  const uint4 *peers[VSX_MAX_PEERS];
  uint32_t col0_16[VSX_MAX_RANKS];   // rank r's starting 16-byte unit in out row
  uint32_t cols_16[VSX_MAX_RANKS];   // rank r's width in 16-byte units
  uint32_t row16;                    // total row width in 16-byte units
  uint32_t rows;
  uint32_t n_ranks;
  uint32_t me;
};

struct vsx_part_n {
  uint64_t base;
  uint64_t row_bytes;
  uint32_t c0_bytes;
  uint32_t n_bytes;
  uint32_t pc0_bytes[VSX_MAX_PEERS];
  uint32_t pn_bytes[VSX_MAX_PEERS];
};

struct vsx_desc_n {
  vsx_part_n part[4];
  const uint8_t *peers[VSX_MAX_PEERS];
  uint32_t peer_len[VSX_MAX_PEERS];
  uint32_t peer_lo[VSX_MAX_PEERS];
  uint32_t peer_hi[VSX_MAX_PEERS];
  uint64_t logits;
  uint64_t logits_row_bytes;
  uint64_t draft;
  uint32_t nparts, rows, n_peers;
  uint32_t logits_es, draft_es;
  uint32_t lo, hi;
};

DEV int64_t vsx_draft_n(const vsx_desc_n &d, uint32_t r) {
  return d.draft_es == 8 ? ((const int64_t *)d.draft)[r] : (int64_t)((const int32_t *)d.draft)[r];
}

// One thread: round-robin poll all P peer trailers (peers[p] + peer_bytes[p]) for seq; returns arrived bitmask.
DEV uint32_t vsx_wait_n_one(const vsx_wait_n_args &w, uint32_t tag, const int64_t *seq_ctr, uint64_t timeout_ns,
                            unsigned *status, int count) {
  const uint64_t seq = (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag;
  const uint32_t full = (1u << w.n_peers) - 1u;
  uint32_t done = 0u;
  const uint64_t t0 = vsx_gtime();
  while (done != full) {
    for (uint32_t p = 0; p < w.n_peers; ++p) {
      if (done & (1u << p)) continue;
      const volatile uint64_t *ps = (const volatile uint64_t *)(w.peers[p] + w.peer_bytes[p]);
      if (vsx_ld_acq(ps) == seq) {
        done |= (1u << p);
        if (count) atomicAdd(status + ST_RECV, 1u);
      }
    }
    if (done == full) break;
    if (vsx_gtime() - t0 > timeout_ns) {
      if (count) {
        uint32_t found = 0u;
        for (uint32_t p = 0; p < w.n_peers; ++p) {
          if (!(done & (1u << p))) {
            const volatile uint64_t *ps = (const volatile uint64_t *)(w.peers[p] + w.peer_bytes[p]);
            found = (unsigned)vsx_ld_acq(ps);
            break;
          }
        }
        atomicAdd(status + ST_TIMEOUT, 1u);
        atomicExch(status + ST_EXP, (unsigned)seq);
        atomicExch(status + ST_FOUND, found);
      }
      break;
    }
  }
  __threadfence_system();
  return done;
}

__global__ void k_vsx_wait_n(vsx_wait_n_args w, uint32_t tag, const int64_t *seq_ctr, uint64_t timeout_ns,
                             unsigned *status, uint32_t *ok_mask) {
  if (threadIdx.x == 0) *ok_mask = vsx_wait_n_one(w, tag, seq_ctr, timeout_ns, status, 1);
}

__global__ void k_vsx_wait_fast_n(vsx_wait_n_args w, uint32_t tag, const int64_t *seq_ctr, uint64_t timeout_ns,
                                  unsigned *status, uint32_t *ok_mask) {
  if (threadIdx.x == 0) *ok_mask = vsx_wait_n_one(w, tag, seq_ctr, timeout_ns, status, 1);
}

// Path G & Path D N-way assembly: copy own [rows, cols_16[me]] and each arrived peer [rows, cols_16[r]] into
// canonical [col0_16[r], col0_16[r] + cols_16[r]) slices of out [rows, row16]; timed-out peer substitutes 0.0f.
__global__ void k_vsx_assemble_n(vsx_gather_n_args a, uint4 *out, const uint32_t *ok_mask) {
  const uint32_t mask = *(const volatile uint32_t *)ok_mask;
  const uint32_t total = a.rows * a.row16;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
    const uint32_t r = i / a.row16;
    const uint32_t c = i - r * a.row16;
    uint32_t rk = 0;
    for (uint32_t u = 1; u < a.n_ranks; ++u) {
      if (c >= a.col0_16[u]) rk = u;
    }
    const uint32_t lc = c - a.col0_16[rk];
    const uint32_t w16 = a.cols_16[rk];
    if (rk == a.me) {
      out[i] = a.own[(size_t)r * w16 + lc];
    } else {
      const uint32_t p = rk < a.me ? rk : rk - 1;
      out[i] = (mask & (1u << p)) ? __ldcg(a.peers[p] + (size_t)r * w16 + lc) : zero4;
    }
  }
}

DEV float vsx_bf2f_lo(uint32_t w) { return __uint_as_float(w << 16); }
DEV float vsx_bf2f_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// K31_LS_MLP0 N-way: canonical 0 -> 1 -> ... -> n_ranks - 1 FP32 __fadd_rn + single final __float2bfloat16_rn.
__global__ void k_vsx_add_n(const uint4 *mine, vsx_ptrs_n peers, uint4 *out, uint32_t n, uint32_t n_ranks, uint32_t me,
                            const uint32_t *ok_mask) {
  const uint32_t mask = *(const volatile uint32_t *)ok_mask;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float alo[4], ahi[4];
    for (uint32_t r = 0; r < n_ranks; ++r) {
      uint4 v;
      if (r == me) {
        v = mine[i];
      } else {
        const uint32_t p = r < me ? r : r - 1;
        v = (mask & (1u << p)) ? __ldcg((const uint4 *)peers.p[p] + i) : zero4;
      }
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      if (r == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          alo[k] = vsx_bf2f_lo(w[k]);
          ahi[k] = vsx_bf2f_hi(w[k]);
        }
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          alo[k] = __fadd_rn(alo[k], vsx_bf2f_lo(w[k]));
          ahi[k] = __fadd_rn(ahi[k], vsx_bf2f_hi(w[k]));
        }
      }
    }
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      o[k] = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(alo[k])) |
             ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(ahi[k])) << 16);
    }
    out[i] = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

// K31_LS_DRAFT_MLP N-way: wait on all P peers' shi8.cu 32-byte trailers, then sum FP32 partials strictly in canonical
// global-rank order 0 -> 1 -> ... -> n_ranks - 1 with explicit __fadd_rn + single final __float2bfloat16_rn.
__global__ void k_vsx_sum32_n(const float4 *mine, vsx_ptrs_n peers, uint2 *out, uint32_t n4, uint32_t tag,
                              const int64_t *seq_ctr, uint64_t timeout_ns, unsigned *status, uint32_t n_ranks,
                              uint32_t me) {
  __shared__ uint32_t mask;
  const uint32_t n_peers = n_ranks - 1u;
  if (threadIdx.x == 0) {
    const uint64_t seq = (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag;
    const uint32_t full = (1u << n_peers) - 1u;
    uint32_t done = 0u;
    const uint64_t t0 = vsx_gtime();
    while (done != full) {
      for (uint32_t p = 0; p < n_peers; ++p) {
        if (done & (1u << p)) continue;
        const volatile uint64_t *ps = (const volatile uint64_t *)((const float4 *)peers.p[p] + n4) + 3;
        if (vsx_ld_acq(ps) == seq) {
          done |= (1u << p);
          if (blockIdx.x == 0) atomicAdd(status + ST_RECV, 1u);
        }
      }
      if (done == full) break;
      if (vsx_gtime() - t0 > timeout_ns) {
        if (blockIdx.x == 0) {
          uint32_t found = 0u;
          for (uint32_t p = 0; p < n_peers; ++p) {
            if (!(done & (1u << p))) {
              const volatile uint64_t *ps = (const volatile uint64_t *)((const float4 *)peers.p[p] + n4) + 3;
              found = (unsigned)vsx_ld_acq(ps);
              break;
            }
          }
          atomicAdd(status + ST_TIMEOUT, 1u);
          atomicExch(status + ST_EXP, (unsigned)seq);
          atomicExch(status + ST_FOUND, found);
        }
        break;
      }
    }
    __threadfence_system();
    mask = done;
  }
  __syncthreads();
  const uint32_t m = mask;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
    float ax = 0.f, ay = 0.f, az = 0.f, aw = 0.f;
    for (uint32_t r = 0; r < n_ranks; ++r) {
      float4 v;
      if (r == me) {
        v = mine[i];
      } else {
        const uint32_t p = r < me ? r : r - 1;
        if (m & (1u << p)) {
          const volatile float *q = (const volatile float *)((const float4 *)peers.p[p] + i);
          v = make_float4(q[0], q[1], q[2], q[3]);
        } else {
          v = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      if (r == 0) {
        ax = v.x;
        ay = v.y;
        az = v.z;
        aw = v.w;
      } else {
        ax = __fadd_rn(ax, v.x);
        ay = __fadd_rn(ay, v.y);
        az = __fadd_rn(az, v.z);
        aw = __fadd_rn(aw, v.w);
      }
    }
    const uint32_t x = __bfloat16_as_ushort(__float2bfloat16_rn(ax));
    const uint32_t y = __bfloat16_as_ushort(__float2bfloat16_rn(ay));
    const uint32_t z = __bfloat16_as_ushort(__float2bfloat16_rn(az));
    const uint32_t w = __bfloat16_as_ushort(__float2bfloat16_rn(aw));
    out[i] = make_uint2(x | (y << 16), z | (w << 16));
  }
}

DEV void vsx_pack_body_n(const vsx_desc_n &d, uint8_t *slot, uint32_t len) {
  uint32_t *dst = (uint32_t *)slot;
  uint64_t w0 = 0;
  for (uint32_t k = 0; k < d.nparts; ++k) {
    const vsx_part_n &q = d.part[k];
    const uint32_t nw = q.n_bytes / 4, n = d.rows * nw;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
      const uint32_t r = i / nw, w = i - r * nw;
      dst[w0 + i] = *(const uint32_t *)(q.base + r * q.row_bytes + q.c0_bytes + 4ull * w);
    }
    w0 += n;
  }
  if (d.logits) {
    for (uint32_t r = threadIdx.x; r < d.rows; r += blockDim.x) {
      uint32_t v = 0;
      if (r + 1 < d.rows) {
        const int64_t c = vsx_draft_n(d, r + 1);
        if (c >= (int64_t)d.lo && c < (int64_t)d.hi) {
          const uint64_t a = d.logits + r * d.logits_row_bytes + (uint64_t)c * d.logits_es;
          v = d.logits_es == 2 ? (uint32_t)(*(const uint16_t *)a) : *(const uint32_t *)a;
        }
      }
      dst[w0 + r] = v;
    }
    w0 += d.rows;
  }
  for (uint32_t i = w0 + threadIdx.x; i < len / 4; i += blockDim.x) dst[i] = 0;
}

// Path S N-way unpack: each peer p writes its own block columns and copies draft-token logit ONLY when
// peer_lo[p] <= c < peer_hi[p] (fixes N > 2 clobber). Timed-out peer's block columns are zeroed cleanly.
DEV void vsx_unpack_body_n(const vsx_desc_n &d, uint32_t mask) {
  for (uint32_t p = 0; p < d.n_peers; ++p) {
    const bool arrived = (mask & (1u << p)) != 0u;
    const uint32_t *src = (const uint32_t *)d.peers[p];
    uint64_t w0 = 0;
    for (uint32_t k = 0; k < d.nparts; ++k) {
      const vsx_part_n &q = d.part[k];
      const uint32_t nw = q.pn_bytes[p] / 4, n = d.rows * nw;
      for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const uint32_t r = i / nw, w = i - r * nw;
        *(uint32_t *)(q.base + r * q.row_bytes + q.pc0_bytes[p] + 4ull * w) = arrived ? __ldcg(src + w0 + i) : 0u;
      }
      w0 += n;
    }
    if (d.logits && arrived) {
      for (uint32_t r = threadIdx.x; r + 1 < d.rows; r += blockDim.x) {
        const int64_t c = vsx_draft_n(d, r + 1);
        if (c >= (int64_t)d.peer_lo[p] && c < (int64_t)d.peer_hi[p]) {
          const uint64_t a = d.logits + r * d.logits_row_bytes + (uint64_t)c * d.logits_es;
          const uint32_t v = __ldcg(src + w0 + r);
          if (d.logits_es == 2) *(uint16_t *)a = (uint16_t)v;
          else *(uint32_t *)a = v;
        }
      }
    }
  }
}

__global__ void k_vsx_unpack_n(vsx_desc_n d, uint32_t tag, const int64_t *seq_ctr, uint64_t timeout_ns,
                               unsigned *status) {
  __shared__ uint32_t mask;
  if (threadIdx.x == 0) {
    vsx_wait_n_args w{};
    w.n_peers = d.n_peers;
    for (uint32_t p = 0; p < d.n_peers; ++p) {
      w.peers[p] = d.peers[p];
      w.peer_bytes[p] = d.peer_len[p];
    }
    mask = vsx_wait_n_one(w, tag, seq_ctr, timeout_ns, status, 1);
  }
  __syncthreads();
  vsx_unpack_body_n(d, mask);
}

__global__ void k_vsx_exch_n(vsx_desc_n d, uint8_t *slot, uint32_t my_len, uint32_t tag, const int64_t *seq_ctr,
                             duo_bell *bell, uint32_t src_off, uint64_t dst_off, uint64_t timeout_ns, unsigned *status,
                             unsigned long long *spans) {
  constexpr uint32_t RINGER = 32;
  __shared__ uint32_t mask;
  uint64_t t0 = 0, t1 = 0, t2 = 0, prev = 0;
  if (threadIdx.x == 0) t0 = vsx_gtime();
  if (threadIdx.x == RINGER) {
    uint8_t *tr = slot + my_len;
    vsx_st32(tr + 8, my_len);
    vsx_st32(tr + 12, tag);
    vsx_st64(tr, (uint64_t)(*(const volatile int64_t *)seq_ctr) * 256ull + tag);
    prev = vsx_ld_acq(&bell->seq);
    vsx_bell_free(bell, prev, timeout_ns, status);
    vsx_st32(&bell->len, my_len + 16);
    vsx_st32(&bell->src_off, src_off);
    vsx_st64(&bell->dst_off, dst_off);
  }
  vsx_pack_body_n(d, slot, my_len);
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == RINGER) {
    vsx_st64(&bell->seq, prev + 1);
    atomicAdd(status + ST_SENT, 1u);
  }
  if (threadIdx.x == 0) {
    t1 = vsx_gtime();
    vsx_wait_n_args w{};
    w.n_peers = d.n_peers;
    for (uint32_t p = 0; p < d.n_peers; ++p) {
      w.peers[p] = d.peers[p];
      w.peer_bytes[p] = d.peer_len[p];
    }
    mask = vsx_wait_n_one(w, tag, seq_ctr, timeout_ns, status, 1);
    t2 = vsx_gtime();
  }
  __syncthreads();
  vsx_unpack_body_n(d, mask);
  __syncthreads();
  if (threadIdx.x == 0 && spans != nullptr) {
    atomicAdd(spans, t1 - t0);
    atomicAdd(spans + 1, t2 - t1);
    atomicAdd(spans + 2, vsx_gtime() - t2);
    atomicAdd(spans + 3, 1ull);
  }
}

static bool vsx_fill_wait_n(const std::vector<int64_t> &peers, const std::vector<int64_t> &peer_bytes,
                            vsx_wait_n_args &w) {
  if (peers.empty() || peers.size() > VSX_MAX_PEERS || peer_bytes.size() != peers.size()) return false;
  w = vsx_wait_n_args{};
  w.n_peers = (uint32_t)peers.size();
  for (uint32_t p = 0; p < w.n_peers; ++p) {
    if (peer_bytes[p] < 0 || (peer_bytes[p] % 16) != 0) return false;
    w.peers[p] = (const uint8_t *)peers[p];
    w.peer_bytes[p] = (uint32_t)peer_bytes[p];
  }
  return true;
}

int64_t vsx_wait_n(std::vector<int64_t> peers, std::vector<int64_t> peer_bytes, int64_t tag, int64_t seq_ctr,
                   int64_t timeout_ns, int64_t status, int64_t ok_mask) {
  vsx_wait_n_args w;
  if (!vsx_fill_wait_n(peers, peer_bytes, w)) return -1;
  k_vsx_wait_n<<<1, 32, 0, vsx_stream()>>>(w, (uint32_t)tag, (const int64_t *)seq_ctr, (uint64_t)timeout_ns,
                                           (unsigned *)status, (uint32_t *)ok_mask);
  return (int64_t)cudaGetLastError();
}

int64_t vsx_wait_fast_n(std::vector<int64_t> peers, std::vector<int64_t> peer_bytes, int64_t tag, int64_t seq_ctr,
                        int64_t timeout_ns, int64_t status, int64_t ok_mask) {
  vsx_wait_n_args w;
  if (!vsx_fill_wait_n(peers, peer_bytes, w)) return -1;
  k_vsx_wait_fast_n<<<1, 32, 0, vsx_stream()>>>(w, (uint32_t)tag, (const int64_t *)seq_ctr, (uint64_t)timeout_ns,
                                                (unsigned *)status, (uint32_t *)ok_mask);
  return (int64_t)cudaGetLastError();
}

static int64_t vsx_gather_n_impl(int64_t mine, const std::vector<int64_t> &peers,
                                 const std::vector<int64_t> &peer_bytes, const std::vector<int64_t> &col0_bytes,
                                 const std::vector<int64_t> &cols_bytes, int64_t out, int64_t rows, int64_t row_bytes,
                                 int64_t n_ranks, int64_t me, int64_t tag, int64_t seq_ctr, int64_t timeout_ns,
                                 int64_t status, int64_t ok_mask, int64_t blocks, bool fast) {
  if (n_ranks < 2 || n_ranks > VSX_MAX_RANKS || me < 0 || me >= n_ranks || rows <= 0 || row_bytes <= 0 ||
      (row_bytes % 16) != 0)
    return -1;
  if ((int64_t)peers.size() != n_ranks - 1 || (int64_t)col0_bytes.size() != n_ranks ||
      (int64_t)cols_bytes.size() != n_ranks)
    return -1;
  vsx_wait_n_args w;
  if (!vsx_fill_wait_n(peers, peer_bytes, w)) return -1;
  vsx_gather_n_args ga{};
  ga.own = (const uint4 *)mine;
  ga.row16 = (uint32_t)(row_bytes / 16);
  ga.rows = (uint32_t)rows;
  ga.n_ranks = (uint32_t)n_ranks;
  ga.me = (uint32_t)me;
  for (uint32_t p = 0; p < w.n_peers; ++p) ga.peers[p] = (const uint4 *)peers[p];
  int64_t cur = 0;
  for (int64_t r = 0; r < n_ranks; ++r) {
    if (col0_bytes[r] != cur || cols_bytes[r] <= 0 || (col0_bytes[r] % 16) != 0 || (cols_bytes[r] % 16) != 0) return -1;
    ga.col0_16[r] = (uint32_t)(col0_bytes[r] / 16);
    ga.cols_16[r] = (uint32_t)(cols_bytes[r] / 16);
    cur += cols_bytes[r];
  }
  if (cur != row_bytes) return -1;
  int nb = (int)blocks;
  if (nb <= 0) {
    const int64_t want = (rows * (int64_t)ga.row16 + 255) / 256;
    nb = (int)(want < 1 ? 1 : (want > 264 ? 264 : want));
  }
  cudaStream_t st = vsx_stream();
  if (fast) {
    k_vsx_wait_fast_n<<<1, 32, 0, st>>>(w, (uint32_t)tag, (const int64_t *)seq_ctr, (uint64_t)timeout_ns,
                                        (unsigned *)status, (uint32_t *)ok_mask);
  } else {
    k_vsx_wait_n<<<1, 32, 0, st>>>(w, (uint32_t)tag, (const int64_t *)seq_ctr, (uint64_t)timeout_ns, (unsigned *)status,
                                   (uint32_t *)ok_mask);
  }
  k_vsx_assemble_n<<<nb, 256, 0, st>>>(ga, (uint4 *)out, (const uint32_t *)ok_mask);
  return (int64_t)cudaGetLastError();
}

int64_t vsx_gather_n(int64_t mine, std::vector<int64_t> peers, std::vector<int64_t> peer_bytes,
                     std::vector<int64_t> col0_bytes, std::vector<int64_t> cols_bytes, int64_t out, int64_t rows,
                     int64_t row_bytes, int64_t n_ranks, int64_t me, int64_t tag, int64_t seq_ctr, int64_t timeout_ns,
                     int64_t status, int64_t ok_mask, int64_t blocks) {
  return vsx_gather_n_impl(mine, peers, peer_bytes, col0_bytes, cols_bytes, out, rows, row_bytes, n_ranks, me, tag,
                           seq_ctr, timeout_ns, status, ok_mask, blocks, false);
}

int64_t vsx_gather_fast_n(int64_t mine, std::vector<int64_t> peers, std::vector<int64_t> peer_bytes,
                          std::vector<int64_t> col0_bytes, std::vector<int64_t> cols_bytes, int64_t out, int64_t rows,
                          int64_t row_bytes, int64_t n_ranks, int64_t me, int64_t tag, int64_t seq_ctr,
                          int64_t timeout_ns, int64_t status, int64_t ok_mask) {
  return vsx_gather_n_impl(mine, peers, peer_bytes, col0_bytes, cols_bytes, out, rows, row_bytes, n_ranks, me, tag,
                           seq_ctr, timeout_ns, status, ok_mask, 0, true);
}

int64_t vsx_add_n(int64_t mine, std::vector<int64_t> peers, int64_t out, int64_t n, int64_t n_ranks, int64_t me,
                  int64_t ok_mask) {
  if (n < 16 || (n % 16) != 0 || n_ranks < 2 || n_ranks > VSX_MAX_RANKS || me < 0 || me >= n_ranks ||
      (int64_t)peers.size() != n_ranks - 1)
    return -1;
  vsx_ptrs_n ps{};
  for (int64_t p = 0; p < n_ranks - 1; ++p) ps.p[p] = (const void *)peers[p];
  const uint32_t units = (uint32_t)(n / 16);
  k_vsx_add_n<<<(int)((units + 255) / 256), 256, 0, vsx_stream()>>>((const uint4 *)mine, ps, (uint4 *)out, units,
                                                                    (uint32_t)n_ranks, (uint32_t)me,
                                                                    (const uint32_t *)ok_mask);
  return (int64_t)cudaGetLastError();
}

int64_t vsx_sum32_n(int64_t mine, std::vector<int64_t> peers, int64_t out, int64_t n, int64_t tag, int64_t seq_ctr,
                    int64_t timeout_ns, int64_t status, int64_t n_ranks, int64_t me) {
  if (n < 4 || (n % 4) != 0 || n_ranks < 2 || n_ranks > VSX_MAX_RANKS || me < 0 || me >= n_ranks ||
      (int64_t)peers.size() != n_ranks - 1)
    return -1;
  vsx_ptrs_n ps{};
  for (int64_t p = 0; p < n_ranks - 1; ++p) ps.p[p] = (const void *)peers[p];
  const uint32_t n4 = (uint32_t)(n / 4);
  k_vsx_sum32_n<<<(int)((n4 + 1023) / 1024), 256, 0, vsx_stream()>>>((const float4 *)mine, ps, (uint2 *)out, n4,
                                                                     (uint32_t)tag, (const int64_t *)seq_ctr,
                                                                     (uint64_t)timeout_ns, (unsigned *)status,
                                                                     (uint32_t)n_ranks, (uint32_t)me);
  return (int64_t)cudaGetLastError();
}

static uint32_t vsx_own_payload_bytes_n(const vsx_desc_n &d) {
  uint64_t b = 0;
  for (uint32_t k = 0; k < d.nparts; ++k) b += (uint64_t)d.rows * d.part[k].n_bytes;
  if (d.logits) b += 4ull * d.rows;
  return (uint32_t)((b + 15) / 16 * 16);
}

static uint32_t vsx_peer_payload_bytes_n(const vsx_desc_n &d, uint32_t p) {
  uint64_t b = 0;
  for (uint32_t k = 0; k < d.nparts; ++k) b += (uint64_t)d.rows * d.part[k].pn_bytes[p];
  if (d.logits) b += 4ull * d.rows;
  return (uint32_t)((b + 15) / 16 * 16);
}

static vsx_desc_n vsx_desc_n_of(torch::Tensor parts, const std::vector<int64_t> &peers,
                                const std::vector<int64_t> &peer_len, const std::vector<int64_t> &peer_lo,
                                const std::vector<int64_t> &peer_hi, int64_t rows, int64_t logits,
                                int64_t logits_row_bytes, int64_t draft, int64_t logits_es, int64_t draft_es,
                                int64_t lo, int64_t hi) {
  const int64_t np = (int64_t)peers.size();
  TORCH_CHECK(np >= 1 && np <= VSX_MAX_PEERS, "vsx_n: invalid n_peers");
  TORCH_CHECK((int64_t)peer_len.size() == np && (int64_t)peer_lo.size() == np && (int64_t)peer_hi.size() == np,
              "vsx_n: peer metadata length mismatch");
  TORCH_CHECK(parts.device().is_cpu() && parts.dtype() == torch::kInt64 && parts.dim() == 2 && parts.size(0) <= 4 &&
                  parts.size(1) == 4 + 2 * np,
              "vsx_n: parts must be a host int64 [<= 4, 4 + 2 * n_peers] tensor");
  vsx_desc_n d{};
  d.nparts = (uint32_t)parts.size(0);
  d.n_peers = (uint32_t)np;
  const int64_t cols = parts.size(1);
  const int64_t *pt = parts.data_ptr<int64_t>();
  for (uint32_t i = 0; i < d.nparts; ++i) {
    const int64_t *row = pt + i * cols;
    d.part[i].base = (uint64_t)row[0];
    d.part[i].row_bytes = (uint64_t)row[1];
    d.part[i].c0_bytes = (uint32_t)row[2];
    d.part[i].n_bytes = (uint32_t)row[3];
    TORCH_CHECK(d.part[i].base % 4 == 0 && d.part[i].row_bytes % 4 == 0 && d.part[i].c0_bytes % 4 == 0 &&
                    d.part[i].n_bytes % 4 == 0,
                "vsx_n: parts must be 4-byte aligned");
    for (int64_t p = 0; p < np; ++p) {
      d.part[i].pc0_bytes[p] = (uint32_t)row[4 + 2 * p];
      d.part[i].pn_bytes[p] = (uint32_t)row[4 + 2 * p + 1];
      TORCH_CHECK(d.part[i].pc0_bytes[p] % 4 == 0 && d.part[i].pn_bytes[p] % 4 == 0,
                  "vsx_n: peer parts must be 4-byte aligned");
    }
  }
  for (int64_t p = 0; p < np; ++p) {
    d.peers[p] = (const uint8_t *)peers[p];
    d.peer_len[p] = (uint32_t)peer_len[p];
    d.peer_lo[p] = (uint32_t)peer_lo[p];
    d.peer_hi[p] = (uint32_t)peer_hi[p];
  }
  d.rows = (uint32_t)rows;
  d.logits = (uint64_t)logits;
  d.logits_row_bytes = (uint64_t)logits_row_bytes;
  d.draft = (uint64_t)draft;
  d.logits_es = (uint32_t)logits_es;
  d.draft_es = (uint32_t)draft_es;
  d.lo = (uint32_t)lo;
  d.hi = (uint32_t)hi;
  TORCH_CHECK(!d.logits || ((d.logits_es == 2 || d.logits_es == 4) && (d.draft_es == 4 || d.draft_es == 8)),
              "vsx_n: logits of 2 or 4 bytes, draft ids of 4 or 8");
  return d;
}

int64_t vsx_unpack_n(torch::Tensor parts, std::vector<int64_t> peers, std::vector<int64_t> peer_len,
                     std::vector<int64_t> peer_lo, std::vector<int64_t> peer_hi, int64_t rows, int64_t logits,
                     int64_t logits_row_bytes, int64_t draft, int64_t logits_es, int64_t draft_es, int64_t lo,
                     int64_t hi, int64_t tag, int64_t seq_ctr, int64_t timeout_ns, int64_t status) {
  vsx_desc_n d =
      vsx_desc_n_of(parts, peers, peer_len, peer_lo, peer_hi, rows, logits, logits_row_bytes, draft, logits_es,
                    draft_es, lo, hi);
  for (uint32_t p = 0; p < d.n_peers; ++p) {
    if (d.peer_len[p] != vsx_peer_payload_bytes_n(d, p)) return -2;
  }
  k_vsx_unpack_n<<<1, 1024, 0, vsx_stream()>>>(d, (uint32_t)tag, (const int64_t *)seq_ctr, (uint64_t)timeout_ns,
                                               (unsigned *)status);
  return (int64_t)cudaGetLastError();
}

int64_t vsx_exch_n(torch::Tensor parts, std::vector<int64_t> peers, std::vector<int64_t> peer_len,
                   std::vector<int64_t> peer_lo, std::vector<int64_t> peer_hi, int64_t rows, int64_t logits,
                   int64_t logits_row_bytes, int64_t draft, int64_t logits_es, int64_t draft_es, int64_t lo,
                   int64_t hi, int64_t slot, int64_t my_len, int64_t tag, int64_t seq_ctr, int64_t bell,
                   int64_t src_off, int64_t dst_off, int64_t timeout_ns, int64_t status, int64_t spans) {
  vsx_desc_n d =
      vsx_desc_n_of(parts, peers, peer_len, peer_lo, peer_hi, rows, logits, logits_row_bytes, draft, logits_es,
                    draft_es, lo, hi);
  if ((int64_t)vsx_own_payload_bytes_n(d) != my_len) return -2;
  for (uint32_t p = 0; p < d.n_peers; ++p) {
    if (d.peer_len[p] != vsx_peer_payload_bytes_n(d, p)) return -2;
  }
  k_vsx_exch_n<<<1, 256, 0, vsx_stream()>>>(d, (uint8_t *)slot, (uint32_t)my_len, (uint32_t)tag,
                                            (const int64_t *)seq_ctr, (duo_bell *)bell, (uint32_t)src_off,
                                            (uint64_t)dst_off, (uint64_t)timeout_ns, (unsigned *)status,
                                            (unsigned long long *)spans);
  return (int64_t)cudaGetLastError();
}

// every kernel's module loaded now (CUDA loads lazily by default: a first launch in a split step would load it then,
// and the load can wait for the work queued before it, receives included)
int64_t vsx_preload() {
  cudaFuncAttributes a;
  int64_t rc = 0;
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_ring);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_wait);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_assemble);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_pack);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_unpack);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_exch);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_ring_fast);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_wait_fast);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_add);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_sum32);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_wait_n);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_wait_fast_n);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_assemble_n);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_add_n);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_sum32_n);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_unpack_n);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_exch_n);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_ring_chk);        // (2.0, B)
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_wait_tr);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_assemble_chk);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_verdict_check);
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_ring_chunks);     // (2.0, B: path G by chunks)
  rc |= (int64_t)cudaFuncGetAttributes(&a, k_vsx_assemble_chunks);
  return rc;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("preload", &vsx_preload);
  m.def("ring", &vsx_ring);
  m.def("gather", &vsx_gather);
  m.def("wait", &vsx_wait);
  m.def("payload", &vsx_payload);
  m.def("pack", &vsx_pack);
  m.def("unpack", &vsx_unpack);
  m.def("exch", &vsx_exch);
  m.def("ring_fast", &vsx_ring_fast);
  m.def("gather_fast", &vsx_gather_fast);
  m.def("wait_fast", &vsx_wait_fast);
  m.def("add", &vsx_add);
  m.def("sum32", &vsx_sum32);
  m.def("wait_n", &vsx_wait_n);
  m.def("wait_fast_n", &vsx_wait_fast_n);
  m.def("gather_n", &vsx_gather_n);
  m.def("gather_fast_n", &vsx_gather_fast_n);
  m.def("add_n", &vsx_add_n);
  m.def("sum32_n", &vsx_sum32_n);
  m.def("unpack_n", &vsx_unpack_n);
  m.def("exch_n", &vsx_exch_n);
  m.def("ring_chk", &vsx_ring_chk);                                // (2.0, B: the head's checked messages)
  m.def("gather_chk", &vsx_gather_chk);
  m.def("verdict_check", &vsx_verdict_check);
  m.def("ring_chunks", &vsx_ring_chunks);                          // (2.0, B: path G's message by chunks)
  m.def("gather_chunks", &vsx_gather_chunks);
}
