// Everything that reads h in a decode call's MoE layer, in one kernel (docs/hq.md, K31_HQ; k31_engine/hq.py):
//
//   the router's sums    [T][896] int64, for the routing front to poll    h @ Wr^T    (bf16 weights, held as f16: 12.8 MB)
//   the latent down      [T][3584] bf16 = h @ Wl^T  (int8 rows, w8i: 25.7 MB), and MegaMoE's MXFP8 rows of it (as vLLM's
//                        prep writes them: k31i8's dense_i8_rows_mx)
//   the shared half      [T][3072] bf16 = SiTU(gate, up)                              (int8 rows: 44 MB), shi8.cu's gate/up
//   h's checksum (duok.cu k_cksum1)
//
// As three kernels (112 + 280 + 144 blocks) they fight for the SMs and end 8 / 18 / 27 us after h (L14a); all their bytes
// take 14 us at the HBM's 6 TB/s. Here one block per SM streams 64 whole rows of the latent down (blocks 96-151) or 32 whole
// rows of the gate and 32 of the up (blocks 0-95), so no block waits for another; blocks 0-97 do 1/98 of the router first.
// A block's weights come in rounds of 16 units (one per warp; a unit: 64 rows x 32 int8 or 16 f16 inputs, 2 KB) into a ring
// in shared memory, the first rounds before h is there: by tensor copies, whose maps ask for 256-byte reads of the L2 (plain
// loads and cp.async fill an SM at 17-23 B/ns, these at 40-64).
//
// The router's partial sums (7 blocks of 16 warps per row) go to the L2 as fixed point, with 1 in the low bits of each:
// an integer sum does not depend on the order (the same bits on both stations), and a sum is complete when its low bits
// say 112. The reader polls that, and clears the sums for the next call.
//
// K31_HQ_PIECES=1 (k_hq<NU, true>; docs/hq.md, "h in pieces"): h comes into a block in two copies, first the 512 words of
// a row that its first rounds read (the router's 1,024 inputs of its piece, or its rows' first two rounds'), then the rest,
// waited for at the first round that reads it; x stays bf16 and each lane makes its own f16 pairs as it reads them (the
// same bf2h2 as the pass, word for word), so there is no pass over h and no barrier after it. The same bits (unit HQSTEP's
// variant 2, 12-17: equal at 1-8 rows; 0.8-1.4 us sooner to the end at 4-8 rows alone).
//
// k_hqd: the half's down, [T][7168] bf16 = act @ Wd^T (the station's 3,072 of 6,144 inputs, 22 MB; shi8.cu's k_sh<!GU>) in
// the same form, one block per 64 rows; its last block says that the rows are there (a word) and sends them to the peer.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <dlfcn.h>
#include <map>
#include <stdint.h>
#include <utility>

#define DEV __device__ __forceinline__

namespace {

constexpr int NW = 16, NT = NW * 32;   // warps, threads per block
constexpr int SPW = 4;                 // strips of 16 rows per unit
constexpr int UNIT = 2048;             // bytes per unit
constexpr int FR = SPW * 4 * 32;       // a block's accumulators: 64 rows x 8 columns
static_assert(FR == NT, "a thread per accumulator");
constexpr int MAXT = 8;                // rows per call
constexpr int XPAD = 4;                // words of padding per x row
constexpr int MAXR = 4;                // ring slots
constexpr int TILE = NW * UNIT / 2, ROUND = 2 * TILE;   // bytes of a tensor copy (half of each warp's unit), of a round
constexpr int H = 7168, NR = 896, NL = 3584, NU_DEFAULT = 3072;
constexpr int XS = H / 2 + XPAD;       // words per x row
constexpr int UPR = 4;                 // the router's rounds (of the blocks that have any)
constexpr int UPG = H / 32 / NW;       // the rounds of the block's own rows: 14
constexpr int PIECES = 7;              // blocks per 64-row group of the router
static_assert(NR / 64 * PIECES * NW * UPR == NR / 64 * (H / 16), "the router's units");
constexpr int NB0 = NR / 64 * PIECES;  // blocks with a share of the router: 98
constexpr int NBL = NL / 64;           // blocks of the latent down: 56
template <int NU> constexpr int HQ_NBU = 2 * (NU / 64);      // blocks of the gate and the up (96 for 3072, 64 for 2048)
template <int NU> constexpr int HQ_G = HQ_NBU<NU> + NBL;     // total blocks (152 for 3072, 120 for 2048)
// the router's sums: (the value in units of 2^-FXS) << CNTB, + 1 per contribution
constexpr int FXS = 24, CNTB = 7, PARTS = PIECES * NW;
static_assert(PARTS < (1 << CNTB), "the contributions fit the low bits");

struct HqArgs {
  const uint16_t *x;                   // h [T][H] bf16
  const uint8_t *wr, *wl, *wg, *wu;    // the packed weights
  const float *sl, *sg, *su;           // the int8 rows' scales
  long long *acc;                      // [MAXT][NR] the router's sums, zero before the call
  uint16_t *y;                         // [T][NL] bf16
  uint8_t *xq, *xsf;                   // MegaMoE's input rows (strides below)
  uint16_t *act;                       // [T][NU] bf16
  unsigned *cnt;                       // [1] zero between calls: latent blocks done
  unsigned long long *cks;             // [2] h's checksum, or null
  const long long *nrows;              // the step's real rows (or null), and this call's first
  unsigned long long *word_l;          // gets the call's sequence once the latent rows are out, or null
  const unsigned long long *seq_ctr;   // the sequence: tag + 256 x *seq_ctr
  unsigned long long *stamps;          // on the latched forwards: [0] h ready, the last [16] router share summed, [17] latent
                                       // row out, [18] block's end; or null
  unsigned long long *times;           // benches: [0] h ready, the last [1] router share summed, [2] latent row out,
                                       // [3] block's end: each call's into [4 * (step % 4096)...]; or null
  long long row0, xq_sm, xsf_sm;
  unsigned long long tag;
  float beta, lbeta;                   // SiTU
  int T, R;                            // rows; ring slots
  unsigned stamp_mask;
  int early;                           // the dependents may be placed once h is in: MegaMoE's blocks then take the SMs as these
                                       // leave them, and set up, while the last of these still work
};

struct Send {                          // shi8.cu's ShArgs::Send (shhalf.py ShSend): the rows' message to the peer
  uint16_t *slot;                      // [T][N] bf16, then the 32-byte trailer {0, 0, the plan word, tag + 256 x *seq_ctr}
  uint8_t *bell;                       // a ring-mode channel's doorbell (duolink.h duo_bell, then ring_k descriptors)
  unsigned long long *ringst;          // device: its rings so far, the proxy's ack as last read
  const unsigned long long *plan, *seq_ctr;
  unsigned *cnt, *status;              // cnt: device, blocks done (0 between calls)
  unsigned long long dst_base, timeout_ns;   // the slot's offset in the peer's region; a ring's wait for the proxy
  unsigned src_off, ring_k, tag, pad;
};
static_assert(sizeof(Send) == 88, "Send: k31_engine/shhalf.py ShSend has the same 88 bytes");

struct DnArgs {
  const uint16_t *x;                   // the act [T][NU] bf16
  const float *s;                      // the rows' scales
  uint16_t *y;                         // [T][H] bf16
  unsigned long long *done;            // gets the call's sequence (tag + 256 x *seq_ctr) once the rows are there, or null
  int T, R, u0, per;                   // rows; ring slots; a group's units: the slice's first, all
  int early, pad;                      // 1: between the band finish and the up-projection launched ahead, all programmatic: no
                                       // griddepcontrol.wait (the act was complete before either), and the dependents
                                       // may be placed once every block of this one is on its SM: the up-projection
                                       // takes every SM and waits there for these rows. 2 (K31_HQ_DOWN): behind the merged
                                       // kernel: the wait, and the dependents placed the same way
  Send send;
};
constexpr int DNG = H / 64;                                   // k_hqd's blocks: 112
template <int NU> constexpr int HQ_DNR = NU / 32 / NW;        // k_hqd's rounds (6 for 3072, 4 for 2048)
template <int NU> constexpr int HQ_XD = NU / 2 + XPAD;        // k_hqd's words per x row

DEV uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
DEV void mbar_init(uint64_t *bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
DEV void mbar_expect_tx(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes));
}
DEV void mbar_wait(uint64_t *bar, uint32_t phase) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(phase));
}
DEV void bulk_g2s(void *dst, const void *src, uint32_t bytes, uint64_t *bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}
// a half of 16 consecutive units (the weight as rows of 512 FP32, a unit each), completing on the mbarrier; read once a
// layer, so its L2 lines are the first to go (kernels' code and what they pass on stay)
DEV void tma(const CUtensorMap *tm, void *dst, uint32_t c0, uint32_t c1, uint64_t *bar) {
  unsigned long long pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], "
               "[%1, {%2, %3}], [%4], %5;" ::"r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(smem_u32(bar)), "l"(pol)
               : "memory");
}
DEV void red_add(long long *p, long long v) {
  asm volatile("red.global.add.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
DEV uint16_t to_bf(float f) {
  __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *(uint16_t *)&h;
}
DEV uint32_t bf2h2(uint32_t v) {       // a bf16 pair -> the f16 pair the mma takes
  const half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u));
  return *(const uint32_t *)&h;
}
DEV void mma16816(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV void dec_i8(uint32_t w, uint32_t *a) {   // 4 bytes -> (b0, b2) and (b1, b3) as f16x2, minus 128
  uint32_t h0, h1;
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h0) : "r"(w));
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h1) : "r"(w >> 8));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[0]) : "r"(h0), "r"(0x64806480u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[1]) : "r"(h1), "r"(0x64806480u));
}

DEV unsigned long long ld_sys(const void *p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_sys(void *p, unsigned long long v) {
  asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
// Word mode's ring (duolink.h: bit 31 of ring_k = DUO_RING_WORD, bit 30 = DUO_RING_ASYNC; duok.cu ring_word): one
// 64-bit store rings, {ring number mod 256, bytes / 16, the message's offset in both regions}. Before it the message is
// released at device scope (the NIC reads it through the GPU's bus interface, not from the host), or the word itself
// is an asynchronous release store at system scope.
DEV void ring_word(void *slot, unsigned long long r, unsigned long long len, unsigned long long off, bool as) {
  const unsigned long long w = ((r & 0xffull) << 56) | (((len >> 4) & 0xffffffull) << 32) | (off & 0xffffffffull);
  if (as) {
    asm volatile("st.async.release.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(w) : "memory");
  } else {
    asm volatile("fence.release.gpu;" ::: "memory");
    st_sys(slot, w);
  }
}
// The message's end (one thread, every row stored): shi8.cu's
DEV void ring_bell(const Send &m, unsigned long long payload) {
  uint8_t *tr = (uint8_t *)m.slot + payload;
  st_sys(tr, 0ull);
  st_sys(tr + 8, 0ull);
  st_sys(tr + 16, *(const volatile unsigned long long *)m.plan);
  st_sys(tr + 24, (unsigned long long)m.tag + *(const volatile unsigned long long *)m.seq_ctr * 256ull);
  const unsigned long long prev = m.ringst[0], k = m.ring_k & 0xffffu;   // (bits 31, 30: word mode)
  if (prev + 1 - m.ringst[1] > k) {          // descriptor prev % ring_k may be unread: the proxy's ack (one host read
    unsigned long long ack = ld_sys(m.bell + 24);                      // per ring_k rings while it keeps up)
    if (prev + 1 - ack > k) {
      atomicAdd(m.status + 4, 1u);           // [4] rings that waited for the proxy
      const unsigned long long t0 = gtime();
      while (prev + 1 - ack > k) {
        if (gtime() - t0 > m.timeout_ns) {
          atomicAdd(m.status + 3, 1u);       // [3] ... and gave up (that ring overwrites)
          break;
        }
        ack = ld_sys(m.bell + 24);
      }
    }
    m.ringst[1] = ack;
  }
  uint8_t *dd = m.bell + 64 + (size_t)(prev % k) * 16;
  if (m.ring_k & 0x80000000u) {              // word mode: one store rings (m.dst_base = m.src_off)
    ring_word(dd, prev + 1, payload + 32ull, m.src_off, (m.ring_k & 0x40000000u) != 0u);
  } else {
    st_sys(dd, (payload + 32ull) | ((unsigned long long)m.src_off << 32));
    st_sys(dd + 8, m.dst_base);
    __threadfence_system();                  // the message and the descriptor before the ring
    st_sys(m.bell, prev + 1);
  }
  m.ringst[0] = prev + 1;
}

// MegaMoE's MXFP8 rows (engine/csrc/k31i8/dense_i8_mx.cu mx_group): 32 values -> the exponent byte, 32 e4m3 codes
DEV float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
DEV uint32_t mx_group(const uint16_t *g32, uint32_t *wd) {
  float v[32], amax = 0.f;
#pragma unroll
  for (int j = 0; j < 32; j++) {
    v[j] = __uint_as_float((uint32_t)g32[j] << 16);
    amax = fmaxf(amax, fabsf(v[j]));
  }
  amax = fmaxf(amax, 1.0e-4f);
  const uint32_t sb = __float_as_uint(div_full(amax, 448.0f));
  uint32_t ex = ((sb >> 23) & 0xFFu) + ((sb & 0x7FFFFFu) != 0u ? 1u : 0u);
  ex = ex < 1u ? 1u : (ex > 254u ? 254u : ex);
  const float inv = div_full(1.0f, __uint_as_float(ex << 23));
#pragma unroll
  for (int k = 0; k < 8; k++) {
    uint32_t word = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
      word |= (uint32_t)__nv_cvt_float_to_fp8(v[4 * k + j] * inv, __NV_SATFINITE, __NV_E4M3) << (8 * j);
    wd[k] = word;
  }
  return ex;
}

}  // namespace

constexpr int PW = 512;                // K31_HQ_PIECES: words of h's first copy, a row (a block's first rounds' inputs)
static_assert(PIECES * PW == H / 2 && NW * UPR * 8 == PW && 2 * NW * 16 == PW, "h's first copy: the router's piece, two rounds");

// PC (K31_HQ_PIECES): h in two copies, kept as bf16, made f16 by each lane as it reads (see the top)
template <int NU, bool PC>
__global__ void __maxnreg__(64) k_hq(const __grid_constant__ HqArgs a, const __grid_constant__ CUtensorMap tr,
                                     const __grid_constant__ CUtensorMap tl, const __grid_constant__ CUtensorMap tg,
                                     const __grid_constant__ CUtensorMap tu) {
  constexpr int NBU = HQ_NBU<NU>;
  constexpr int G = HQ_G<NU>;
  static_assert(NU % 64 == 0 && G >= NB0, "k_hq NU must be multiple of 64 with enough blocks for router");
  // (64 registers x 512 threads: the routing front's block fits beside it)
  extern __shared__ __align__(128) uint8_t sm[];                     // the ring [R][2][TILE], then x [T][XS] words
  __shared__ uint64_t mb[MAXR], mx;                                  // (PC: then the rest's barrier, 8 bytes)
  __shared__ int fin[MAXR];                                          // warps done with a slot's round
  __shared__ uint16_t ob[MAXT][64];
  __shared__ unsigned long long ck_s[NW][2];
  const int tid = threadIdx.x, lane = tid % 32, wid = tid / 32, b = blockIdx.x, T = a.T, R = a.R;
  const bool lat = b >= NBU;                                         // the latent down's rows, or the gate and the up's
  const int n0 = b < NB0 ? UPR : 0, nu = n0 + UPG;                   // the rounds: the router's, the block's rows'
  uint32_t *xs = (uint32_t *)(sm + (size_t)R * ROUND);
  [[maybe_unused]] uint64_t *mx2 = (uint64_t *)(xs + T * XS);        // PC: the barrier of h's rest
  auto cv = [](uint32_t w) -> uint32_t {                             // a word of x as the mma takes it
    if constexpr (PC) return bf2h2(w);                               // (PC: x holds h's bf16 pairs)
    else return w;                                                   // (x was made f16 pairs in place)
  };
  const int q = lat ? b - NBU : b / 2, half = lat ? 0 : b & 1;       // the 64-row group; (gate, up: its half)
  auto issue = [&](int i, int slot) {                                // one thread: round i's copies into a ring slot
    uint8_t *d = sm + slot * ROUND;
    mbar_expect_tx(&mb[slot], ROUND);
    if (i < n0) {                                                    // the router: inputs 16 (piece x 64 + 16 i) ..
      const uint32_t c = (uint32_t)(b / PIECES * (H / 16) + b % PIECES * NW * UPR + i * NW);
      tma(&tr, d, 0, c, &mb[slot]);
      tma(&tr, d + TILE, 256, c, &mb[slot]);
    } else {                                                         // inputs 32 (16 (i - n0)) ..
      const uint32_t c = (uint32_t)(q * (H / 32) + (i - n0) * NW), c0 = (uint32_t)half * 256;
      if (lat) {
        tma(&tl, d, 0, c, &mb[slot]);
        tma(&tl, d + TILE, 256, c, &mb[slot]);
      } else {
        tma(&tg, d, c0, c, &mb[slot]);
        tma(&tu, d + TILE, c0, c, &mb[slot]);
      }
    }
  };
  if (tid == 0) {
#pragma unroll 1
    for (int j = 0; j < R; j++) {
      mbar_init(&mb[j], 1);
      fin[j] = 0;
    }
    mbar_init(&mx, 1);
    if constexpr (PC) mbar_init(mx2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
    for (int j = 0; j < R; j++) issue(j, j);
  }
  // an accumulator's row in its 64 and its column (the row of h), by thread
  const int rl = (tid / 128) * 16 + lane / 4 + ((tid / 32) % 4 >= 2 ? 8 : 0), m = (lane % 4) * 2 + ((tid / 32) & 1);
  const int row = q * 64 + (lat ? rl : half * 32 + rl % 32);
  const float sc0 = lat ? a.sl[row] : a.sg[row], sc1 = lat ? 0.f : a.su[row];
  unsigned long long sq0 = 0ull;                                     // (here: no thread waits for this load behind h)
  if (tid == 0 && a.stamps != nullptr) asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(sq0) : "l"(a.seq_ctr));
  __syncthreads();                                                   // (the barriers are set up)
  // 1. h: into shared memory, as f16 pairs; its checksum on the last block
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const bool stp = tid == 0 && a.stamps != nullptr && (sq0 & a.stamp_mask) == 0ull;   // (this forward is stamped)
  if (stp && b == 0) a.stamps[0] = gtime();
  unsigned long long *tm = a.times != nullptr ? a.times + 4 * (*(const volatile unsigned long long *)a.seq_ctr % 4096ull) : nullptr;
  if (tm != nullptr && b == 0 && tid == 0) tm[0] = gtime();
  unsigned long long ck0 = 0, ck1 = 0;
  if constexpr (!PC) {
    if (tid == 0) {
      mbar_expect_tx(&mx, (uint32_t)(T * H * 2));
#pragma unroll 1
      for (int t = 0; t < T; t++) bulk_g2s(xs + t * XS, a.x + (size_t)t * H, H * 2, &mx);
    }
    mbar_wait(&mx, 0);
    {
      constexpr int ROWV = H / 8;                                    // uint4 (8 bf16) per row
      const int nv = T * ROWV;
      long long nw = 0;                                              // the words the checksum covers
      if (b == G - 1 && a.cks != nullptr) {
        nw = (long long)T * H;
        if (a.nrows != nullptr) {
          const long long mm = (*(const volatile long long *)a.nrows - a.row0) * (long long)H;
          if (mm < nw) nw = mm > 0 ? mm : 0;
        }
      }
#pragma unroll 1
      for (int i = tid; i < nv; i += NT) {
        uint4 *p = (uint4 *)(xs + (i / ROWV) * XS + (i % ROWV) * 4);
        const uint4 v = *p;
        if (nw > 0) {
          const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll 1
          for (int j = 0; j < 8; j++) {
            const long long k = (long long)i * 8 + j;
            const unsigned long long w = (w4[j / 2] >> (16 * (j & 1))) & 0xFFFFu;
            if (k < nw) {
              ck0 += w;
              ck1 += (unsigned long long)(k + 1) * w;
            }
          }
        }
        *p = make_uint4(bf2h2(v.x), bf2h2(v.y), bf2h2(v.z), bf2h2(v.w));
      }
    }
    __syncthreads();
  } else {
    // PC: first the PW words of each row that the block's first rounds read (the router's piece of the inputs, or its rows'
    // first two rounds'), then the rest (one or two copies a row) on mx2; nothing converted here
    const int w0 = n0 > 0 ? (b % PIECES) * PW : 0;
    if (tid == 0) {
      mbar_expect_tx(&mx, (uint32_t)(T * PW * 4));
#pragma unroll 1
      for (int t = 0; t < T; t++) bulk_g2s(xs + t * XS + w0, a.x + (size_t)t * H + 2 * w0, PW * 4, &mx);
      mbar_expect_tx(mx2, (uint32_t)(T * (H / 2 - PW) * 4));
#pragma unroll 1
      for (int t = 0; t < T; t++) {
        if (w0 > 0) bulk_g2s(xs + t * XS, a.x + (size_t)t * H, w0 * 4, mx2);
        if (w0 + PW < H / 2) bulk_g2s(xs + t * XS + w0 + PW, a.x + (size_t)t * H + 2 * (w0 + PW), (H / 2 - w0 - PW) * 4, mx2);
      }
    }
    mbar_wait(&mx, 0);
    if (b == G - 1 && a.cks != nullptr) {                            // h's checksum, from the bf16 words (as above)
      mbar_wait(mx2, 0);                                             // (the last block has no router share: all of h)
      constexpr int ROWV = H / 8;
      const int nv = T * ROWV;
      long long nw = (long long)T * H;
      if (a.nrows != nullptr) {
        const long long mm = (*(const volatile long long *)a.nrows - a.row0) * (long long)H;
        if (mm < nw) nw = mm > 0 ? mm : 0;
      }
#pragma unroll 1
      for (int i = tid; i < nv && nw > 0; i += NT) {
        const uint4 v = *(const uint4 *)(xs + (i / ROWV) * XS + (i % ROWV) * 4);
        const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll 1
        for (int j = 0; j < 8; j++) {
          const long long k = (long long)i * 8 + j;
          const unsigned long long w = (w4[j / 2] >> (16 * (j & 1))) & 0xFFFFu;
          if (k < nw) {
            ck0 += w;
            ck1 += (unsigned long long)(k + 1) * w;
          }
        }
      }
    }
  }
  if (a.early) asm volatile("griddepcontrol.launch_dependents;");
  // 2. the warp's units
  // (lanes of columns past T read row 0: their accumulators are never stored)
  const uint32_t *x0 = xs + (lane / 4 < T ? lane / 4 : 0) * XS + lane % 4;
  float c[SPW][4];
#pragma unroll
  for (int k = 0; k < SPW; k++) c[k][0] = c[k][1] = c[k][2] = c[k][3] = 0.f;
  int slot = 0, par = 0;
#pragma unroll 1
  for (int i = 0; i < nu; i++) {
    if constexpr (PC) {                                              // h's rest, from the first round that reads it: the
      if (i == (n0 > 0 ? n0 : 2)) mbar_wait(mx2, 0);                // rows' first round (router blocks), or their third
    }
    mbar_wait(&mb[slot], (uint32_t)par);
    const uint4 *r = (const uint4 *)(sm + slot * ROUND + wid * (UNIT / 2)) + lane;   // strips 0, 1; 2, 3 are TILE behind
    if (i < n0) {                                                    // the router: 16 f16 inputs
      const uint32_t *xr = x0 + (b % PIECES * NW * UPR + i * NW + wid) * 8;
      const uint32_t b0 = cv(xr[0]), b1 = cv(xr[4]);
#pragma unroll
      for (int s = 0; s < SPW; s++) {
        const uint4 v = r[(s & 1) * 32 + (s >> 1) * (TILE / 16)];
        mma16816(c[s], v.x, v.y, v.z, v.w, b0, b1);
      }
    } else {                                                         // 32 int8 inputs
      const uint32_t *xr = x0 + ((i - n0) * NW + wid) * 16;
      const uint32_t b0 = cv(xr[0]), b1 = cv(xr[4]), b2 = cv(xr[8]), b3 = cv(xr[12]);
#pragma unroll
      for (int s = 0; s < SPW; s++) {
        const uint4 v = r[(s & 1) * 32 + (s >> 1) * (TILE / 16)];
        uint32_t aa[4];
        dec_i8(v.x, aa);
        dec_i8(v.y, aa + 2);
        mma16816(c[s], aa[0], aa[1], aa[2], aa[3], b0, b1);
        dec_i8(v.z, aa);
        dec_i8(v.w, aa + 2);
        mma16816(c[s], aa[0], aa[1], aa[2], aa[3], b2, b3);
      }
    }
    __syncwarp();                                                    // (every lane has its weights)
    if (lane == 0 && i + R < nu && atomicAdd(&fin[slot], 1) == NW - 1) {   // the slot's last warp: its next round
      fin[slot] = 0;
      issue(i + R, slot);
    }
    if (++slot == R) {
      slot = 0;
      par ^= 1;
    }
    if (i == n0 - 1) {                                               // the router's share: into the sums
      const int g = b / PIECES;
#pragma unroll
      for (int s = 0; s < SPW; s++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int mm = (lane % 4) * 2 + (e & 1), rr = s * 16 + lane / 4 + (e >= 2 ? 8 : 0);
          const long long fx = __float2ll_rn(c[s][e] * (float)(1 << FXS));
          if (mm < T) red_add(a.acc + (size_t)mm * NR + g * 64 + rr, (fx << CNTB) + 1ll);
          c[s][e] = 0.f;
        }
      if (tm != nullptr && lane == 0) atomicMax(&tm[1], gtime());
      if (stp) atomicMax(&a.stamps[16], gtime());
    }
  }
  if (!a.early) asm volatile("griddepcontrol.launch_dependents;");
  // 3. the block's sums (the warps in order; the ring is dead: they overlay it), its rows
  float *red = (float *)sm;                                          // [NW][FR]
  __syncthreads();
#pragma unroll
  for (int k = 0; k < SPW; k++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[wid * FR + (k * 4 + e) * 32 + lane] = c[k][e];
  __syncthreads();
  float v = 0.f;
#pragma unroll
  for (int w = 0; w < NW; w++) v += red[w * FR + tid];
  if (!lat) {                                                        // threads 0-255 the gate's 32 rows, 256-511 the up's
    if (tid < 256) {
      float u = 0.f;
#pragma unroll
      for (int w = 0; w < NW; w++) u += red[w * FR + tid + 256];
      if (m < T) {
        const float gv = v * sc0, uv = u * sc1;
        const float o = a.beta * tanhf(gv / a.beta) / (1.f + __expf(-gv)) * (a.lbeta > 0.f ? a.lbeta * tanhf(uv / a.lbeta) : uv);
        a.act[(size_t)m * NU + row] = to_bf(o);
      }
    }
  } else {
    if (m < T) {
      const uint16_t o = to_bf(v * sc0 + 0.f);
      a.y[(size_t)m * NL + row] = o;
      ob[m][rl] = o;
    }
    __syncthreads();
    if (tid < T * 2) {                                               // MegaMoE's MXFP8 rows of these 64 columns
      const int mm = tid / 2, qg = tid % 2, col = q * 64 + qg * 32;
      uint32_t wd[8];
      const uint32_t ex = mx_group(&ob[mm][qg * 32], wd);
      uint4 *dq = (uint4 *)(a.xq + mm * a.xq_sm + col);
      dq[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
      dq[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
      a.xsf[mm * a.xsf_sm + col / 32] = (uint8_t)ex;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0 && atomicAdd(a.cnt, 1u) == (unsigned)NBL - 1u) {    // the last latent block: the rows' word
      *a.cnt = 0u;
      __threadfence();
      if (tm != nullptr) tm[2] = gtime();
      if (stp) a.stamps[17] = gtime();
      if (a.word_l != nullptr) {
        const unsigned long long sq = a.tag + 256ull * *(const volatile unsigned long long *)a.seq_ctr;
        asm volatile("st.release.gpu.u64 [%0], %1;" ::"l"(a.word_l), "l"(sq) : "memory");
      }
    }
  }
  if (b == G - 1 && a.cks != nullptr) {                              // h's checksum
#pragma unroll 1
    for (int o = 16; o; o >>= 1) {
      ck0 += __shfl_xor_sync(0xffffffffu, ck0, o);
      ck1 += __shfl_xor_sync(0xffffffffu, ck1, o);
    }
    if (lane == 0) {
      ck_s[wid][0] = ck0;
      ck_s[wid][1] = ck1;
    }
    __syncthreads();
    if (tid == 0) {
      ck0 = ck1 = 0;
#pragma unroll 1
      for (int w = 0; w < NW; w++) {
        ck0 += ck_s[w][0];
        ck1 += ck_s[w][1];
      }
      a.cks[0] = ck0;
      a.cks[1] = ck1;
    }
  }
  if (tm != nullptr && tid == 0) atomicMax(&tm[3], gtime());
  if (stp) atomicMax(&a.stamps[18], gtime());
}

// K31_HQ_FORM=3, the same results in another order of work: every block computes half groups (32 rows) one after another
// without a barrier between them, so that the latent rows, which the RTX's request waits for, come first:
//   blocks 0-111     7 rounds of the router (4 blocks x 16 warps a row: 64 contributions), 32 rows of the latent down, then
//                    16 rows of the gate and the 16 of the up that go with them
//   blocks 112-151   two such pairs of 16 + 16 rows
// A round is 16 KB: 16 units' 2 strips (the router, the latent down: one copy) or a strip of each (the gate and the up: two
// copies of 8 KB). Each warp leaves its sums of an item in shared memory; the last one adds them in warp order and writes
// the rows, while the others go on.
namespace {
constexpr int TILE3 = NW * UNIT / 2;   // a round: 16 KB
constexpr int IT3 = H / 32 / NW;       // the rounds of an item: 14
constexpr int RT3 = 7, PIECES3 = 4;    // the router's rounds of a block that has any; blocks per half group (32 rows)
constexpr int NL3 = NL / 32;           // blocks that start with the latent down: 112
constexpr int FR3 = 2 * 4 * 32;        // an item's accumulators: 32 rows x 8 columns
static_assert(NR / 32 * PIECES3 == NL3 && PIECES3 * RT3 * NW == H / 16, "the router's shares");
static_assert(HQ_G<3072> >= NL3 && NL3 + (HQ_G<3072> - NL3) * 2 == 3072 / 16, "the pairs of strips (3072)");
static_assert(HQ_G<2048> >= NL3 && NL3 + (HQ_G<2048> - NL3) * 2 == 2048 / 16, "the pairs of strips (2048)");
constexpr int PARTS3 = PIECES3 * NW;
static_assert(PARTS3 < (1 << CNTB), "the contributions fit the low bits");
constexpr int MAXR3 = 6;
}  // namespace

template <int NU>
__global__ void __maxnreg__(64) k_hq3(const __grid_constant__ HqArgs a, const __grid_constant__ CUtensorMap tr,
                                      const __grid_constant__ CUtensorMap tl, const __grid_constant__ CUtensorMap tg,
                                      const __grid_constant__ CUtensorMap tu) {
  constexpr int G = HQ_G<NU>;
  static_assert(NU % 64 == 0 && G >= NL3 && NL3 + (G - NL3) * 2 == NU / 16, "k_hq3 strip pairs");
  extern __shared__ __align__(128) uint8_t sm[];                     // the ring [R][TILE3], x [T][XS] words, dep [NW][FR3]
  __shared__ uint64_t mb[MAXR3], mx;
  __shared__ int fin[MAXR3];                                         // warps done with a slot's round
  __shared__ int ndep, epi;                                          // sums left by warps; the first item's rows are out
  __shared__ float scl[2][32];                                       // the items' scales (gate 0-15, up 16-31)
  __shared__ uint16_t ob[MAXT][32];
  __shared__ unsigned long long ck_s[NW][2];
  const int tid = threadIdx.x, lane = tid % 32, wid = tid / 32, b = blockIdx.x, T = a.T, R = a.R;
  const bool lat = b < NL3;
  const int n0 = lat ? RT3 : 0, nu = n0 + 2 * IT3;                   // rounds: the router's, the two items'
  const int q0 = lat ? b : NL3 + 2 * (b - NL3), q1 = lat ? b : q0 + 1;   // the items: 32 latent rows or a strip pair; a pair
  const int hg = b / PIECES3, pc = b % PIECES3;                      // the router's half group and the share of its rounds
  uint32_t *xs = (uint32_t *)(sm + (size_t)R * TILE3);
  float *dep = (float *)(xs + T * XS);
  auto issue = [&](int i, int slot) {                                // one thread: round i's copies into a ring slot
    uint8_t *d = sm + slot * TILE3;
    mbar_expect_tx(&mb[slot], TILE3);
    if (i < n0) {
      tma(&tr, d, (uint32_t)(hg & 1) * 256, (uint32_t)((hg >> 1) * (H / 16) + (pc * RT3 + i) * NW), &mb[slot]);
    } else {
      const bool second = i - n0 >= IT3;
      const uint32_t r = (uint32_t)(second ? i - n0 - IT3 : i - n0) * NW;
      if (lat && !second) {
        tma(&tl, d, (uint32_t)(q0 & 1) * 256, (uint32_t)(q0 >> 1) * (H / 32) + r, &mb[slot]);
      } else {
        const int q = second ? q1 : q0;
        const uint32_t c0 = (uint32_t)(q & 3) * 128, c1 = (uint32_t)(q >> 2) * (H / 32) + r;
        tma(&tg, d, c0, c1, &mb[slot]);
        tma(&tu, d + TILE3 / 2, c0, c1, &mb[slot]);
      }
    }
  };
  if (tid == 0) {
    ndep = 0;
    epi = 0;
#pragma unroll 1
    for (int j = 0; j < R; j++) {
      mbar_init(&mb[j], 1);
      fin[j] = 0;
    }
    mbar_init(&mx, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
    for (int j = 0; j < R; j++) issue(j, j);
  }
  if (tid >= 32 && tid < 96) {                                       // (another warp than the copies')
    const int k = (tid - 32) / 32, i = lane;
    scl[k][i] = lat && k == 0 ? a.sl[q0 * 32 + i] : i < 16 ? a.sg[(k ? q1 : q0) * 16 + i] : a.su[(k ? q1 : q0) * 16 + i - 16];
  }
  __syncthreads();                                                   // (the barriers are set up)
  // 1. h: into shared memory, as f16 pairs; its checksum on the last block
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (b == 0 && tid == 0 && a.stamps != nullptr) {
    const unsigned long long step = *(const volatile unsigned long long *)a.seq_ctr;
    if (a.stamp_mask == 0u || (step & a.stamp_mask) == 0ull) a.stamps[0] = gtime();
  }
  unsigned long long *tm = a.times != nullptr ? a.times + 4 * (*(const volatile unsigned long long *)a.seq_ctr % 4096ull) : nullptr;
  if (tm != nullptr && b == 0 && tid == 0) tm[0] = gtime();
  if (tid == 0) {
    mbar_expect_tx(&mx, (uint32_t)(T * H * 2));
#pragma unroll 1
    for (int t = 0; t < T; t++) bulk_g2s(xs + t * XS, a.x + (size_t)t * H, H * 2, &mx);
  }
  mbar_wait(&mx, 0);
  unsigned long long ck0 = 0, ck1 = 0;
  {
    constexpr int ROWV = H / 8;                                      // uint4 (8 bf16) per row
    const int nv = T * ROWV;
    long long nw = 0;                                                // the words the checksum covers
    if (b == G - 1 && a.cks != nullptr) {
      nw = (long long)T * H;
      if (a.nrows != nullptr) {
        const long long mm = (*(const volatile long long *)a.nrows - a.row0) * (long long)H;
        if (mm < nw) nw = mm > 0 ? mm : 0;
      }
    }
#pragma unroll 1
    for (int i = tid; i < nv; i += NT) {
      uint4 *p = (uint4 *)(xs + (i / ROWV) * XS + (i % ROWV) * 4);
      const uint4 v = *p;
      if (nw > 0) {
        const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll 1
        for (int j = 0; j < 8; j++) {
          const long long k = (long long)i * 8 + j;
          const unsigned long long w = (w4[j / 2] >> (16 * (j & 1))) & 0xFFFFu;
          if (k < nw) {
            ck0 += w;
            ck1 += (unsigned long long)(k + 1) * w;
          }
        }
      }
      *p = make_uint4(bf2h2(v.x), bf2h2(v.y), bf2h2(v.z), bf2h2(v.w));
    }
  }
  __syncthreads();
  if (a.early) asm volatile("griddepcontrol.launch_dependents;");
  // 2. the warp's units
  // (lanes of columns past T read row 0: their accumulators are never stored)
  const uint32_t *x0 = xs + (lane / 4 < T ? lane / 4 : 0) * XS + lane % 4;
  float c[2][4];
#pragma unroll
  for (int k = 0; k < 2; k++) c[k][0] = c[k][1] = c[k][2] = c[k][3] = 0.f;
  int slot = 0, par = 0;
#pragma unroll 1
  for (int i = 0; i < nu; i++) {
    mbar_wait(&mb[slot], (uint32_t)par);
    const bool rt = i < n0, second = i - n0 >= IT3, pair = !rt && (!lat || second);
    const int rd = rt ? pc * RT3 + i : second ? i - n0 - IT3 : i - n0;   // the round in its rows' inputs
    const uint32_t *xr = x0 + (rd * NW + wid) * (rt ? 8 : 16);
    const uint4 *w = (const uint4 *)(sm + slot * TILE3 + wid * (pair ? UNIT / 4 : UNIT / 2)) + lane;
    const int sd = pair ? TILE3 / 32 : 32;                           // from strip 0 to strip 1
    if (rt) {                                                        // the router: 16 f16 inputs
      const uint32_t b0 = xr[0], b1 = xr[4];
#pragma unroll
      for (int s = 0; s < 2; s++) {
        const uint4 v = w[s * sd];
        mma16816(c[s], v.x, v.y, v.z, v.w, b0, b1);
      }
    } else {                                                         // 32 int8 inputs
      const uint32_t b0 = xr[0], b1 = xr[4], b2 = xr[8], b3 = xr[12];
#pragma unroll
      for (int s = 0; s < 2; s++) {
        const uint4 v = w[s * sd];
        uint32_t aa[4];
        dec_i8(v.x, aa);
        dec_i8(v.y, aa + 2);
        mma16816(c[s], aa[0], aa[1], aa[2], aa[3], b0, b1);
        dec_i8(v.z, aa);
        dec_i8(v.w, aa + 2);
        mma16816(c[s], aa[0], aa[1], aa[2], aa[3], b2, b3);
      }
    }
    __syncwarp();                                                    // (every lane has its weights)
    if (lane == 0 && i + R < nu && atomicAdd(&fin[slot], 1) == NW - 1) {   // the slot's last warp: its next round
      fin[slot] = 0;
      issue(i + R, slot);
    }
    if (++slot == R) {
      slot = 0;
      par ^= 1;
    }
    if (i == n0 - 1) {                                               // the router's share: into the sums
#pragma unroll
      for (int s = 0; s < 2; s++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int mm = (lane % 4) * 2 + (e & 1), rr = s * 16 + lane / 4 + (e >= 2 ? 8 : 0);
          const long long fx = __float2ll_rn(c[s][e] * (float)(1 << FXS));
          if (mm < T) red_add(a.acc + (size_t)mm * NR + hg * 32 + rr, (fx << CNTB) + 1ll);
          c[s][e] = 0.f;
        }
      if (tm != nullptr && lane == 0) atomicMax(&tm[1], gtime());
    } else if (i == n0 + IT3 - 1 || i == nu - 1) {                   // an item's end: the warp's sums; the last warp: its rows
      const int k = i == nu - 1 ? 1 : 0;
      if (k == 1) {
        if (!a.early) asm volatile("griddepcontrol.launch_dependents;");
        while (*(volatile int *)&epi == 0) {                         // (the first item's are read)
        }
      }
#pragma unroll
      for (int s = 0; s < 2; s++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          dep[wid * FR3 + (s * 4 + e) * 32 + lane] = c[s][e];
          c[s][e] = 0.f;
        }
      __threadfence_block();
      __syncwarp();
      int last = 0;
      if (lane == 0) last = atomicAdd(&ndep, 1) == (k + 1) * NW - 1;
      last = __shfl_sync(0xffffffffu, last, 0);
      if (last) {
        float v[2][4];
#pragma unroll
        for (int s = 0; s < 2; s++)
#pragma unroll
          for (int e = 0; e < 4; e++) {
            float sum = 0.f;
#pragma unroll
            for (int wq = 0; wq < NW; wq++) sum += dep[wq * FR3 + (s * 4 + e) * 32 + lane];
            v[s][e] = sum;
          }
        if (lat && k == 0) {
#pragma unroll
          for (int s = 0; s < 2; s++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
              const int mm = (lane % 4) * 2 + (e & 1), rr = s * 16 + lane / 4 + (e >= 2 ? 8 : 0);
              if (mm < T) {
                const uint16_t o = to_bf(v[s][e] * scl[0][rr] + 0.f);
                a.y[(size_t)mm * NL + q0 * 32 + rr] = o;
                ob[mm][rr] = o;
              }
            }
          __syncwarp();
          if (lane < T) {                                            // MegaMoE's MXFP8 rows of these 32 columns
            uint32_t wd[8];
            const uint32_t ex = mx_group(ob[lane], wd);
            uint4 *dq = (uint4 *)(a.xq + lane * a.xq_sm + q0 * 32);
            dq[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
            dq[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
            a.xsf[lane * a.xsf_sm + q0] = (uint8_t)ex;
          }
          __threadfence();
          __syncwarp();
          if (lane == 0 && atomicAdd(a.cnt, 1u) == (unsigned)NL3 - 1u) {   // the last latent rows: their word
            *a.cnt = 0u;
            __threadfence();
            if (tm != nullptr) tm[2] = gtime();
            if (a.word_l != nullptr) {
              const unsigned long long sq = a.tag + 256ull * *(const volatile unsigned long long *)a.seq_ctr;
              asm volatile("st.release.gpu.u64 [%0], %1;" ::"l"(a.word_l), "l"(sq) : "memory");
            }
          }
        } else {
          const int q = k ? q1 : q0;
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const int mm = (lane % 4) * 2 + (e & 1), rr = lane / 4 + (e >= 2 ? 8 : 0);
            if (mm < T) {
              const float gv = v[0][e] * scl[k][rr], uv = v[1][e] * scl[k][16 + rr];
              const float o = a.beta * tanhf(gv / a.beta) / (1.f + __expf(-gv)) *
                              (a.lbeta > 0.f ? a.lbeta * tanhf(uv / a.lbeta) : uv);
              a.act[(size_t)mm * NU + q * 16 + rr] = to_bf(o);
            }
          }
        }
        if (k == 0) {
          __threadfence_block();
          __syncwarp();
          if (lane == 0) *(volatile int *)&epi = 1;
        }
      }
    }
  }
  if (b == G - 1 && a.cks != nullptr) {                              // h's checksum
#pragma unroll 1
    for (int o = 16; o; o >>= 1) {
      ck0 += __shfl_xor_sync(0xffffffffu, ck0, o);
      ck1 += __shfl_xor_sync(0xffffffffu, ck1, o);
    }
    if (lane == 0) {
      ck_s[wid][0] = ck0;
      ck_s[wid][1] = ck1;
    }
    __syncthreads();
    if (tid == 0) {
      ck0 = ck1 = 0;
#pragma unroll 1
      for (int w = 0; w < NW; w++) {
        ck0 += ck_s[w][0];
        ck1 += ck_s[w][1];
      }
      a.cks[0] = ck0;
      a.cks[1] = ck1;
    }
  }
  if (tm != nullptr && tid < 512 && lane == 0) atomicMax(&tm[3], gtime());
}

template <int NU>
__global__ void __maxnreg__(64) k_hqd(const __grid_constant__ DnArgs a, const __grid_constant__ CUtensorMap tw) {
  constexpr int DNR = HQ_DNR<NU>;
  constexpr int XD = HQ_XD<NU>;
  static_assert(NU % (32 * NW) == 0 && DNR >= MAXR, "k_hqd NU must divide cleanly into >= MAXR rounds");
  extern __shared__ __align__(128) uint8_t sm[];                     // the ring [R][2][TILE], then x [T][XD] words
  __shared__ uint64_t mb[MAXR], mx;
  __shared__ int fin[MAXR];
  const int tid = threadIdx.x, lane = tid % 32, wid = tid / 32, g = blockIdx.x, T = a.T, R = a.R;
  uint32_t *xs = (uint32_t *)(sm + (size_t)R * ROUND);
  auto issue = [&](int i, int slot) {                                // one thread: round i's copies into a ring slot
    uint8_t *d = sm + slot * ROUND;
    const uint32_t c = (uint32_t)(g * a.per + a.u0 + i * NW);
    mbar_expect_tx(&mb[slot], ROUND);
    tma(&tw, d, 0, c, &mb[slot]);
    tma(&tw, d + TILE, 256, c, &mb[slot]);
  };
  if (tid == 0) {
#pragma unroll 1
    for (int j = 0; j < R; j++) {
      mbar_init(&mb[j], 1);
      fin[j] = 0;
    }
    mbar_init(&mx, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
    for (int j = 0; j < R; j++) issue(j, j);
  }
  if (a.early) asm volatile("griddepcontrol.launch_dependents;");
  const int rl = (tid / 128) * 16 + lane / 4 + ((tid / 32) % 4 >= 2 ? 8 : 0), m = (lane % 4) * 2 + ((tid / 32) & 1);
  const int row = g * 64 + rl;
  const float sc = a.s[row];
  __syncthreads();                                                   // (the barriers are set up)
  if (a.early != 1) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (tid == 0) {
    mbar_expect_tx(&mx, (uint32_t)(T * NU * 2));
#pragma unroll 1
    for (int t = 0; t < T; t++) bulk_g2s(xs + t * XD, a.x + (size_t)t * NU, NU * 2, &mx);
  }
  mbar_wait(&mx, 0);
#pragma unroll 1
  for (int i = tid; i < T * (NU / 8); i += NT) {
    uint4 *p = (uint4 *)(xs + (i / (NU / 8)) * XD + (i % (NU / 8)) * 4);
    const uint4 v = *p;
    *p = make_uint4(bf2h2(v.x), bf2h2(v.y), bf2h2(v.z), bf2h2(v.w));
  }
  __syncthreads();
  const uint32_t *x0 = xs + (lane / 4 < T ? lane / 4 : 0) * XD + lane % 4;
  float c[SPW][4];
#pragma unroll
  for (int k = 0; k < SPW; k++) c[k][0] = c[k][1] = c[k][2] = c[k][3] = 0.f;
  int slot = 0, par = 0;
#pragma unroll 1
  for (int i = 0; i < DNR; i++) {
    mbar_wait(&mb[slot], (uint32_t)par);
    const uint4 *r = (const uint4 *)(sm + slot * ROUND + wid * (UNIT / 2)) + lane;
    const uint32_t *xr = x0 + (i * NW + wid) * 16;
    const uint32_t b0 = xr[0], b1 = xr[4], b2 = xr[8], b3 = xr[12];
#pragma unroll
    for (int s = 0; s < SPW; s++) {
      const uint4 v = r[(s & 1) * 32 + (s >> 1) * (TILE / 16)];
      uint32_t aa[4];
      dec_i8(v.x, aa);
      dec_i8(v.y, aa + 2);
      mma16816(c[s], aa[0], aa[1], aa[2], aa[3], b0, b1);
      dec_i8(v.z, aa);
      dec_i8(v.w, aa + 2);
      mma16816(c[s], aa[0], aa[1], aa[2], aa[3], b2, b3);
    }
    __syncwarp();
    if (lane == 0 && i + R < DNR && atomicAdd(&fin[slot], 1) == NW - 1) {
      fin[slot] = 0;
      issue(i + R, slot);
    }
    if (++slot == R) {
      slot = 0;
      par ^= 1;
    }
  }
  if (!a.early) asm volatile("griddepcontrol.launch_dependents;");
  float *red = (float *)sm;                                          // [NW][FR]
  __syncthreads();
#pragma unroll
  for (int k = 0; k < SPW; k++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[wid * FR + (k * 4 + e) * 32 + lane] = c[k][e];
  __syncthreads();
  if (m < T) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) v += red[w * FR + tid];
    const uint16_t o = to_bf(v * sc);
    a.y[(size_t)m * H + row] = o;
    if (a.send.slot != nullptr) a.send.slot[(size_t)m * H + row] = o;
  }
  __threadfence();
  __syncthreads();
  if (a.send.slot != nullptr && tid == 0 && atomicAdd(a.send.cnt, 1u) == (unsigned)DNG - 1u) {   // the last block
    *a.send.cnt = 0u;
    __threadfence();
    if (a.done != nullptr) {
      const unsigned long long sq = a.send.tag + 256ull * *(const volatile unsigned long long *)a.send.seq_ctr;
      asm volatile("st.release.gpu.u64 [%0], %1;" ::"l"(a.done), "l"(sq) : "memory");
    }
    ring_bell(a.send, (unsigned long long)T * H * 2);
  }
}

// a packed weight's tensor map: rows of 512 FP32 (a unit each), boxes of 16 half units; on the calling thread's CUDA context
static const CUtensorMap *map_of(const void *w, long long units, int width = 256) {
  static std::map<std::pair<const void *, std::pair<long long, int>>, CUtensorMap> maps;
  const auto key = std::make_pair(w, std::make_pair(units, width));
  const auto it = maps.find(key);
  if (it != maps.end()) return &it->second;
  typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                            const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static const enc_t enc = [] {
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return h ? (enc_t)dlsym(h, "cuTensorMapEncodeTiled") : (enc_t) nullptr;
  }();
  if (!enc) return nullptr;
  const cuuint64_t dims[2] = {512, (cuuint64_t)units}, strides[1] = {2048};
  const cuuint32_t box[2] = {(cuuint32_t)width, (cuuint32_t)NW}, one[2] = {1, 1};
  alignas(64) CUtensorMap t;
  if (enc(&t, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<void *>(w), dims, strides, box, one,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return nullptr;
  return &(maps[key] = t);
}

namespace {

template <int NU>
int hq_launch_impl(cudaStream_t st, const void *args, int pdl, int form, bool pieces) {
  const HqArgs &a = *static_cast<const HqArgs *>(args);
  const bool f3 = form == 3;
  if (a.T < 1 || a.T > MAXT || a.R < 2 || a.R > (f3 ? MAXR3 : MAXR) || !a.x || !a.wr || !a.wl || !a.wg || !a.wu || !a.acc ||
      !a.y || !a.xq || !a.xsf || !a.act || !a.cnt || ((a.word_l || a.stamps || a.times) && !a.seq_ctr) || (f3 && pieces))
    return -1;
  const int wd = f3 ? 128 : 256;
  const CUtensorMap *m[4] = {map_of(a.wr, NR / 64 * (H / 16)), map_of(a.wl, NL / 64 * (H / 32)),
                             map_of(a.wg, NU / 64 * (H / 32), wd), map_of(a.wu, NU / 64 * (H / 32), wd)};
  if (!m[0] || !m[1] || !m[2] || !m[3]) return -2;
  auto kfn = f3 ? k_hq3<NU> : pieces ? k_hq<NU, true> : k_hq<NU, false>;
  const size_t smem = f3 ? (size_t)a.R * TILE3 + (size_t)a.T * XS * 4 + NW * FR3 * 4
                         : (size_t)a.R * ROUND + (size_t)a.T * XS * 4 + (pieces ? 16 : 0);   // (pieces: h's rest's barrier)
  static size_t set[3] = {0, 0, 0};                                  // (k_hq, k_hq pieces, k_hq3: the largest asked so far)
  const int k = f3 ? 2 : pieces ? 1 : 0;
  if (smem > set[k]) {
    const cudaError_t e = cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    set[k] = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(HQ_G<NU>);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  alignas(64) CUtensorMap t0 = *m[0], t1 = *m[1], t2 = *m[2], t3 = *m[3];
  return (int)cudaLaunchKernelEx(&cfg, kfn, a, t0, t1, t2, t3);
}

template <int NU>
int hq_down_impl(cudaStream_t st, const void *w, const void *s, int per, int u0, const void *x, void *y, int T, int R,
                 const void *send, void *done, int early, int pdl) {
  if (T < 1 || T > MAXT || R < 2 || R > MAXR || !w || !s || !x || !y || u0 + NU / 32 > per || (done && !send)) return -1;
  DnArgs a = {(const uint16_t *)x, (const float *)s, (uint16_t *)y, (unsigned long long *)done, T, R, u0, per, early, 0, {}};
  if (send) {
    a.send = *static_cast<const Send *>(send);
    if (!a.send.slot || !a.send.bell || !a.send.ringst || !a.send.plan || !a.send.seq_ctr || !a.send.cnt ||
        !a.send.status || (a.send.ring_k & 0xffffu) < 1)
      return -1;
  }
  const CUtensorMap *m = map_of(w, (long long)DNG * per);
  if (!m) return -2;
  const size_t smem = (size_t)R * ROUND + (size_t)T * HQ_XD<NU> * 4;
  static size_t set = 0;
  if (smem > set) {
    const cudaError_t e = cudaFuncSetAttribute(k_hqd<NU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(DNG);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  alignas(64) CUtensorMap t = *m;
  return (int)cudaLaunchKernelEx(&cfg, k_hqd<NU>, a, t);
}

}  // namespace

extern "C" {

int hq_args_bytes() { return (int)sizeof(HqArgs); }
int hq_supports_nu(int nu) { return (nu == 3072 || nu == 2048) ? 1 : 0; }
// the share of an SM's memory (%) that the kernels ask to have as shared memory, the rest being L1: a block can join another
// kernel's on an SM only within the split that one brought (-1: the driver's choice)
int hq_carveout(int pct) {
  for (auto kfn : {k_hq<3072, false>, k_hq<3072, true>, k_hq3<3072>, k_hq<2048, false>, k_hq<2048, true>, k_hq3<2048>}) {
    const cudaError_t e = cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    if (e != cudaSuccess) return (int)e;
  }
  for (auto dfn : {k_hqd<3072>, k_hqd<2048>}) {
    const cudaError_t e = cudaFuncSetAttribute(dfn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    if (e != cudaSuccess) return (int)e;
  }
  return 0;
}
static int g_form = 2;                 // K31_HQ_FORM: 2 (k_hq), 3 (k_hq3)
int hq_form(int form) {
  if (form != 2 && form != 3) return -1;
  g_form = form;
  return 0;
}
static bool g_pieces = false;          // K31_HQ_PIECES: h in two copies (k_hq<NU, true>, form 2 only); the same bits
int hq_pieces(int on) {
  if ((on != 0 && on != 1) || (on && g_form == 3)) return -1;
  g_pieces = on == 1;
  return 0;
}
// the router's sums: int64s the caller allocates (zeroed), their fixed-point shift, count bits, and count when complete
void hq_layout(int *out) {
  out[0] = MAXT * NR;
  out[1] = FXS;
  out[2] = CNTB;
  out[3] = g_form == 3 ? PARTS3 : PARTS;
}

// one launch on st; pdl: as a programmatic dependent of the kernel before it (the weights' first units are read before its
// griddepcontrol.wait). 0, -1 (arguments), or a CUDA error
int hq_launch(cudaStream_t st, const void *args, int pdl) {
  return hq_launch_impl<NU_DEFAULT>(st, args, pdl, g_form, g_pieces);
}

int hq_launch_n(cudaStream_t st, const void *args, int nu, int pdl) {
  if (nu == 3072) return hq_launch_impl<3072>(st, args, pdl, g_form, g_pieces);
  if (nu == 2048) return hq_launch_impl<2048>(st, args, pdl, g_form, g_pieces);
  return -1;
}

// the half's down on st: w the weight's packed codes (per units per 64-row group, 112 groups), u0 the slice's first unit;
// send: a Send, or null (y alone). done, early: see DnArgs. pdl: as hq_launch's
int hq_down(cudaStream_t st, const void *w, const void *s, int per, int u0, const void *x, void *y, int T, int R,
            const void *send, void *done, int early, int pdl) {
  return hq_down_impl<NU_DEFAULT>(st, w, s, per, u0, x, y, T, R, send, done, early, pdl);
}

int hq_down_n(cudaStream_t st, const void *w, const void *s, int per, int u0, int nu, const void *x, void *y, int T,
              int R, const void *send, void *done, int early, int pdl) {
  if (nu == 3072) return hq_down_impl<3072>(st, w, s, per, u0, x, y, T, R, send, done, early, pdl);
  if (nu == 2048) return hq_down_impl<2048>(st, w, s, per, u0, x, y, T, R, send, done, early, pdl);
  return -1;
}

}  // extern "C"
