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
//
// Every launcher runs on the caller's current stream. Built by vsplit.py with torch's load_inline (/duo-src on the path).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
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
}
