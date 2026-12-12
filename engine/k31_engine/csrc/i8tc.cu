// K31_I8_TC (docs/many-rows.md): y [T][N] = x [T][K] @ W^T for an int8 weight in w8i's packed form (groups of 64 rows),
// up to 32 rows of x, on the tensor cores: what k31i8's dense_i8_rows does for calls of more than 8 rows.
//   76 pairs of SMs (tcgen05 in groups of two CTAs). A tile is 256 rows of W, 128 an SM; a stage 64 inputs of a tile. The
//   stages of all tiles in a line are cut into 76 pieces; each SM streams its half of its stages' codes through a ring,
//   eight warps turn them into F16, and one instruction multiplies 256 x 16 values by up to 32 rows of x.
//   The tensor cores have no int8 kind on sm_103a; F16 holds a code - 128 exactly.
// The inputs' order: a lane of the packed form holds, of rows r and r + 8 of a strip of 16, the inputs 2c, 2c + 1 of each of
// the four groups of 8 in a block of 32. So a 16-byte piece c of a row of F16 values holds those eight, and x's too.
// A tile's sums are in 2 - 7 pairs' parts. Each of those pairs adds up the parts of some rows of x, in the pairs' order.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "tc.cuh"

namespace i8tc {

using namespace tc;

constexpr int NP = 76;                       // pairs of SMs
constexpr int TR = 256, KS = 64;             // a tile's rows; a stage's inputs
constexpr int MAXR = 16, MAXA = 6;           // the most stages of the ring of codes (8 KB each); of the F16 values' (16 KB)
constexpr int RAW_B = 8192, VAL_B = 16384;
constexpr int TEAMS = 2, TW = 4;             // the warps that turn codes into F16: teams that take the stages in turn
constexpr int NT = (2 + TEAMS * TW) * 32;    // warps: 0 the copies, 1 the tensor cores, 2-9 F16, of which 2-5 the sums

struct Args {                                // k31_engine/i8tc.py _Args has the same fields
  const uint16_t *x;                         // BF16 [T][ldx]
  const float *s;                            // the rows' scales [N]
  uint16_t *y;                               // BF16 [T][ldy]
  uint4 *part;                               // scratch: [2][NP + tiles][128][rows / 3]: three rows' sums and the call's mark
  unsigned long long *calls;                 // scratch, 0 at first: 1 by each SM for each tile it has a part of, in each call
  unsigned long long *stamps;                // diagnostics: 8 times (ns) per block, or null
  uint8_t *xq, *xsf;                         // LATENT: MegaMoE's input rows: E4M3 codes [T][xq_sm bytes], their scales (one byte
  long long ldx, ldy, xq_sm, xsf_sm;         // per 32 values) [T][xsf_sm bytes]
  int T, N, K, acc;                          // acc: y = bf16(y + the product)
  int rr, ra, cells;                         // set at the launch: the rings' stages; the parts of all tiles
  int trig;                                  // 1: the next kernel may be launched as this one starts
  // where the product's rows and inputs lie in the weight: an SM's 128 rows of a tile are the groups g0 and g1, + (2 x
  // the tile + the SM's place) x gt; its inputs start at block kb0 of 32 of a group's kbs blocks. Plain: {0, 1}, 2; 0, K / 32
  int g0, g1, gt, kb0, kbs;
  float beta, lbeta;                         // GU: SiTU
};

// The kernel's forms
//   0  y = the product (or added to y)
//   1  the lockstep's receive (Up, below)
//   2  the shared experts' gates and ups: of an SM's 128 rows the first 64 are gates, the others the ups of the same units;
//      y [T][N / 2] = SiTU(gate, up)
//   3  the latent down-projection: y, and MegaMoE's input rows made of it as vLLM's prep kernel does
enum { PLAIN = 0, RECV = 1, GU = 2, LATENT = 3 };

// RECV (K31_LS_MANY_UP): a decode batch's receive in the lockstep and the routed output's transform in one kernel:
// x = f16(bf16(own + peer) * g), the two stations' partials of the routed latent sum (own: Args.x) and the latent norm's
// weight, as soon as the peer's message is there, and y = bf16(y + bf16(the product x the norm's scale)) onto the shared
// experts' output. The norm's scale, rsqrt(sum(s^2) / K + eps), comes with the parts of the sums. What every wait for the
// other station must do is duok.cu k_x_recv's: one bound a forward, the trailer's checks, the control byte
struct Up {                                  // k31_engine/i8tc.py _Up has the same fields
  const uint8_t *peer;                       // the landing slot: [T][K] BF16, then {checksum, checksum, plan word, sequence}
  const uint16_t *g;                         // [K] BF16
  uint4 *stat;                               // scratch: [NP + tiles][2][rows / 3]: three rows' sums of squares and the mark
  const unsigned long long *cks, *plan, *seq_ctr;        // this station's checksums of h, its plan word; the forward's number
  unsigned *status;                          // lockstep.py LockStep.status
  const uint8_t *half;                       // or null: the landing slot of the peer's half of the shared experts' rows: [T][N]
                                             // BF16, then a trailer as above (y holds this station's half)
  unsigned long long timeout_ns, tag;        // the bound of each wait; the messages' sequence is tag + 256 x *seq_ctr
  float eps;
  int pad;
};

// the pair that has stage u of S; its stages are [start(c), start(c + 1))
HD int start(int S, int c) { return S * c / NP; }
HD int pair_of(int S, int u) {
  int c = u * NP / S;
#pragma unroll 1
  while (c + 1 < NP && start(S, c + 1) <= u) c++;
#pragma unroll 1
  while (c > 0 && start(S, c) > u) c--;
  return c;
}

// Shared memory: Sm; the F16 values [ra][16 KB] (64 inputs a row of 128 bytes; at the start x lands there, at the end the
// parts of the sums); x [n stages][TT / 2 rows][128 bytes]; RECV: the peer's rows, as many, the norm's weight [n][128], the
// sums of squares [n][TT / 2]; the ring of codes [rr][8 KB]
HD size_t recv_bytes(int n, int HR) { return ((size_t)n * (HR * 128 + 128 + HR * 4) + 1023) / 1024 * 1024; }

struct alignas(1024) Sm {
  uint64_t rfull[MAXR], rempty[MAXR], afull[MAXA], aempty[MAXA], tfull, xraw, xfull;
  unsigned long long ck[3];                  // RECV: what the message's trailer says
  uint32_t tmem, mark;
  int got, half;                             // RECV: the peer's rows, its shared rows are there (0: they never came)
  uint4 st[128];                             // RECV: the sums of squares of a tile's parts ...
  float nrm[32];                             // ... the norm's scales
};

DEV float bf(uint32_t v) { return __uint_as_float(v << 16); }
DEV uint16_t to_bf(float f) {
  const __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *(const uint16_t *)&h;
}
DEV uint32_t bf2h2(uint32_t v) {             // a BF16 pair as an F16 pair
  const half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u));
  return *(const uint32_t *)&h;
}
// four codes: rows r and r + 8 (the even and the odd bytes), two inputs each, as F16 pairs less 128
DEV void dec(uint32_t w, uint32_t &e, uint32_t &o) {
  uint32_t h0;
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h0) : "r"(w));      // (an f16 in 1024 .. 2047 has its integer
  const uint32_t h1 = __byte_perm(w, 0x64646464u, 0x4341);                        // in its low bits)
  asm("sub.f16x2 %0, %1, %2;" : "=r"(e) : "r"(h0), "r"(0x64806480u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(o) : "r"(h1), "r"(0x64806480u));
}
DEV void mma_f16(uint32_t col, uint64_t da, uint64_t db, uint32_t idesc, uint32_t acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n}\n"
               ::"r"(col), "l"(da), "l"(db), "r"(idesc), "r"(acc));
}
DEV float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
DEV unsigned long long ld_sys(const void *p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
// duok.cu x_give_up: 0 go on; 1 this wait's bound is over, the first of its forward F (it counts it); 2 another wait of the
// forward gave up before
DEV int give_up(unsigned long long t0, unsigned long long timeout_ns, unsigned *status, unsigned F) {
  if (F != 0u) {
    if (*(const volatile unsigned *)(status + 9) == F) return 2;
    const unsigned long long g = (unsigned long long)*(const volatile unsigned *)(status + 10) * 1000000ull;
    if (g > timeout_ns) timeout_ns = g;
  }
  if (gtime() - t0 <= timeout_ns) return 0;
  return F != 0u && atomicExch(status + 9, F) == F ? 2 : 1;
}
// waits for a message (its trailer's last word): whether it came. M: Up or Op
template <typename M>
DEV bool message(const M &up, const uint8_t *tr, bool note) {
  const unsigned long long fwd = *(const volatile unsigned long long *)up.seq_ctr, seq = up.tag + fwd * 256ull, t0 = gtime();
  const unsigned F = (unsigned)(fwd & 0x7FFFFFFFull);
#pragma unroll 1
  for (unsigned sp = 1; ld_sys(tr + 24) != seq; sp++) {
    if (sp & 255u) continue;
    const int gu = give_up(t0, up.timeout_ns, up.status, F);
    if (gu == 0) continue;
    if (gu == 1) {
      atomicAdd(up.status, 1u);
      if (note) {
        atomicExch(up.status + 5, (unsigned)seq);
        atomicExch(up.status + 6, (unsigned)ld_sys(tr + 24));
      }
    }
    return false;
  }
  __threadfence_system();
  return true;
}
DEV void mb_arrive(const uint64_t *b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory"); }
DEV void sync_f16() { asm volatile("bar.sync 1, 256;" ::: "memory"); }       // warps 2-9
DEV void sync_sums() { asm volatile("bar.sync 2, 128;" ::: "memory"); }      // warps 2-5

// TT: the most rows of x (16 or 32): as many columns of the product, half of them in each CTA's memory
template <int TT, int FORM>
__global__ void __launch_bounds__(NT, 1) k_i8tc(const Args a, const __grid_constant__ CUtensorMap mw, const Up up) {
  constexpr int HR = TT / 2, ENT = (TT + 2) / 3, COLS = 64, HE = (HR + 2) / 3;
  extern __shared__ __align__(1024) uint8_t sm_[];
  Sm &sm = *reinterpret_cast<Sm *>(sm_);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, rank = blockIdx.x & 1, c = blockIdx.x >> 1;
  const bool lead = rank == 0;
  const int T = a.T, N = a.N, RR = a.rr, NA = a.ra, ks = a.K / KS, tiles = (N + TR - 1) / TR, S = tiles * ks;
  const int u0 = start(S, c), n = start(S, c + 1) - u0, t0 = u0 / ks, k0 = u0 - t0 * ks;  // this pair's stages: the first's
                                                                                          // tile and inputs
  uint8_t *const vals = sm_ + sizeof(Sm), *const xs = vals + NA * VAL_B;
  uint8_t *const ps = xs + (size_t)n * HR * 128, *const gs = ps + (size_t)n * HR * 128;
  float *const sq = (float *)(gs + (size_t)n * 128);
  uint8_t *const raw = ps + (FORM == RECV ? recv_bytes(n, HR) : (size_t)0);
  unsigned long long *const stp = a.stamps != nullptr ? a.stamps + (size_t)blockIdx.x * 8 : nullptr;
#define STAMP(cond, i) do { if (stp != nullptr && (cond)) stp[i] = gtime(); } while (0)
  STAMP(tid == 0, 0);
  if (tid == 0) {
    if (a.trig) pdl_launch();
#pragma unroll 1
    for (int i = 0; i < RR; i++) {
      mb_init(sm.rfull + i, 1);
      mb_init(sm.rempty + i, TW);
    }
#pragma unroll 1
    for (int i = 0; i < NA; i++) {
      mb_init(sm.afull + i, 2 * TW);                    // both CTAs' warps (at the leader)
      mb_init(sm.aempty + i, 1);
    }
    mb_init(&sm.tfull, 1);
    mb_init(&sm.xraw, 1);
    mb_init(&sm.xfull, 2);                              // both CTAs' x (at the leader)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_sync();
  if (wid == 1) asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(su(&sm.tmem)), "r"(COLS) : "memory");
  __syncthreads();
  const uint32_t tm = *(volatile uint32_t *)&sm.tmem;

  if (wid == 0) {                                        // ---------------------------------------- the copies of codes
    if (elect()) {
      int t = t0, k = k0, r = 0, par = 1;
#pragma unroll 1
      for (int i = 0; i < n; i++) {
        mb_wait(sm.rempty + r, (uint32_t)par);
        uint8_t *const d = raw + r * RAW_B;
#pragma unroll
        for (int g = 0; g < 2; g++) {                    // a group's 2 blocks of 32 inputs: strips 0 and 1, then 2 and 3
          const uint32_t row = (uint32_t)(((g ? a.g1 : a.g0) + (t * 2 + rank) * a.gt) * a.kbs + a.kb0 + 2 * k);
          tma<1, true>(&mw, d + g * 4096, 0u, row, sm.rfull + r);
          tma<1, true>(&mw, d + g * 4096 + 2048, 256u, row, sm.rfull + r);
        }
        mb_expect(sm.rfull + r, RAW_B);
        if (++k == ks) k = 0, t++;
        if (++r == RR) r = 0, par ^= 1;
      }
    }
  } else if (wid == 1) {                                 // ---------------------------------------- the tensor cores
    if (lead && elect()) {
      const uint32_t id = (uint32_t)cute::UMMA::make_instr_desc<cutlass::half_t, cutlass::half_t, float, 256, TT, cute::UMMA::Major::K, cute::UMMA::Major::K>();
      const uint32_t aw = su(vals), ax = su(xs);
      mb_wait(&sm.xfull, 0);                             // x is there, in both CTAs
      tm_after_sync();
      STAMP(true, 1);
      int k = k0, r = 0, par = 0;
      uint32_t col = tm;
#pragma unroll 1
      for (int i = 0; i < n; i++) {
        mb_wait(sm.afull + r, (uint32_t)par);
        tm_after_sync();
        STAMP(i == 0, 2);
        const uint32_t da = aw + r * (uint32_t)VAL_B, db = ax + (uint32_t)i * (HR * 128u), more = i > 0 && k > 0 ? 1u : 0u;
        mma_f16(col, op_desc(da), op_desc(db), id, more);
#pragma unroll
        for (int z = 1; z < 4; z++) mma_f16(col, op_desc(da + 32u * z), op_desc(db + 32u * z), id, 1u);
        tm_commit(sm.aempty + r);
        if (++k == ks) k = 0, col += TT;
        if (++r == NA) r = 0, par ^= 1;
      }
      tm_commit(&sm.tfull);
      STAMP(true, 3);
    }
  } else {                                               // ---------------------------------------- x; F16 values; the sums
    const int me = tid - 64, mine_x = max(0, min(HR, T - rank * HR));      // this SM's rows of x
    pdl_wait();
    if (me == 64) sm.mark = (uint32_t)(*(const volatile unsigned long long *)a.calls / (unsigned)(2 * a.cells)) + 1u;
    // (one lane: those rows' inputs of this pair's stages, a row after another)
    const int n0 = min(n, ks - k0);
    auto land = [&](const uint16_t *from, long long ld, uint8_t *to) {
#pragma unroll 1
      for (int r = 0; r < mine_x; r++) {
        const uint16_t *const row = from + (rank * HR + r) * ld;
        bulk(to + (size_t)r * n * 128, row + k0 * KS, (uint32_t)n0 * 128u, &sm.xraw);
        if (n > n0) bulk(to + (size_t)(r * n + n0) * 128, row, (uint32_t)(n - n0) * 128u, &sm.xraw);
      }
    };
    auto landed = [&](int times) {
      if (mine_x > 0) mb_expect(&sm.xraw, (uint32_t)(mine_x * n * 128 * times));
      else mb_arrive(&sm.xraw);
    };
    if constexpr (FORM == RECV) {
#pragma unroll 1
      for (int j = me; j < n * 8; j += 256) ((uint4 *)gs)[j] = ((const uint4 *)up.g)[((k0 + (j >> 3)) % ks) * 8 + (j & 7)];
      if (wid == 2 && elect()) land(a.x, a.ldx, vals);
      if (me == 32) {                                    // the peer's message: its trailer comes last
        const uint8_t *const tr = up.peer + (size_t)T * a.K * 2;
        sm.got = message(up, tr, true) ? 1 : 0;
        if (blockIdx.x == 0 && sm.got) {
          const volatile unsigned long long *pt = (const volatile unsigned long long *)tr;
          sm.ck[0] = pt[0], sm.ck[1] = pt[1], sm.ck[2] = pt[2];
        }
      }
      sync_f16();
      if (wid == 2 && elect()) {
        const int got = *(volatile int *)&sm.got;
        if (got) land((const uint16_t *)up.peer, a.K, ps);
        landed(got ? 2 : 1);
      }
    } else if (wid == 2 && elect()) {
      land(a.x, a.ldx, vals);
      landed(1);
    }
    mb_wait(&sm.xraw, 0);
    constexpr int LH = HR == 8 ? 3 : 4;
#pragma unroll 1
    for (int p = me; p < n * HR; p += 256) {             // a row of a stage: 64 inputs, in the order of the codes, as F16
      const int i = p >> LH, r = p & (HR - 1);
      if (r >= mine_x) continue;
      const uint4 *const from = (const uint4 *)(vals + (size_t)(r * n + i) * 128);
      uint32_t v[32];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint4 u = from[j];
        v[4 * j] = u.x, v[4 * j + 1] = u.y, v[4 * j + 2] = u.z, v[4 * j + 3] = u.w;
      }
      if constexpr (FORM == RECV) {                      // s = bf16(own + peer), its sum of squares; f16(s * g)
        const int got = *(volatile int *)&sm.got;
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const uint4 pu = ((const uint4 *)(ps + (size_t)(r * n + i) * 128))[j], gu = ((const uint4 *)(gs + (size_t)i * 128))[j];
          const uint32_t pw[4] = {pu.x, pu.y, pu.z, pu.w}, gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
          for (int z = 0; z < 4; z++) {
            const uint32_t ov = v[4 * j + z], pv = got ? pw[z] : 0u;
            const float lo = bf(to_bf(__fadd_rn(bf(ov & 0xFFFFu), bf(pv & 0xFFFFu)))), hi = bf(to_bf(__fadd_rn(bf(ov >> 16), bf(pv >> 16))));
            acc += lo * lo + hi * hi;
            const half2 hh = __floats2half2_rn(__fmul_rn(lo, bf(gw[z] & 0xFFFFu)), __fmul_rn(hi, bf(gw[z] >> 16)));
            v[4 * j + z] = *(const uint32_t *)&hh;
          }
        }
        sq[p] = acc;
      }
      const auto f16 = [](uint32_t w) { return FORM == RECV ? w : bf2h2(w); };
      uint4 *const to = (uint4 *)(xs + (size_t)p * 128);
#pragma unroll
      for (int b = 0; b < 2; b++)
#pragma unroll
        for (int z = 0; z < 4; z++)
          to[(4 * b + z) ^ (p & 7)] = make_uint4(f16(v[16 * b + z]), f16(v[16 * b + 4 + z]), f16(v[16 * b + 8 + z]), f16(v[16 * b + 12 + z]));
    }
    fence_async_pair();
    sync_f16();
    if (me == 0) mb_arrive_lead_rel(&sm.xfull);
    if constexpr (FORM == RECV) {                        // this SM's rows' sums of squares over its stages of each tile
      const int row = me & 15, q = me >> 4;              // (thread 16 q + row)
      if (me < 32 && row < HE && (q == 0 || n > n0)) {
        float z3[3] = {0.f, 0.f, 0.f};
        const int i0 = q ? n0 : 0, i1 = q ? n : n0;
#pragma unroll 1
        for (int i = i0; i < i1; i++)
#pragma unroll
          for (int z = 0; z < 3; z++)
            if (3 * row + z < mine_x) z3[z] += sq[i * HR + 3 * row + z];
        st16(up.stat + (size_t)((c + t0 + q) * 2 + rank) * 11 + row,
             make_uint4(__float_as_uint(z3[0]), __float_as_uint(z3[1]), __float_as_uint(z3[2]), sm.mark));
      }
    }

    // the codes of every second stage: four units of 16 rows x 32 inputs
    const int d = wid - 2, team = d & 1, g = d >> 2, h = (d >> 1) & 1, r8 = lane >> 2, c4 = lane & 3;
    {
      int r = team, rp = 0, f = team, fp = 1;            // the slots of the two rings, the parity of their uses
#pragma unroll 1
      for (int i = team; i < n; i += TEAMS) {
        mb_wait(sm.rfull + r, (uint32_t)rp);
        mb_wait(sm.aempty + f, (uint32_t)fp);
        const uint4 *const src = (const uint4 *)(raw + r * RAW_B + g * 4096 + h * 2048) + lane;
        uint8_t *const dst = vals + f * VAL_B + g * 8192 + h * 4096 + r8 * 128;
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
          for (int st = 0; st < 2; st++) {               // (strip 2 h + st: rows 16 (2 h + st) + r8, + 8)
            const uint4 v = src[b * 64 + st * 32];
            uint32_t e[4], o[4];
            dec(v.x, e[0], o[0]);
            dec(v.y, e[1], o[1]);
            dec(v.z, e[2], o[2]);
            dec(v.w, e[3], o[3]);
            uint4 *const out = (uint4 *)(dst + st * 2048 + (((4 * b + c4) ^ r8) << 4));
            out[0] = make_uint4(e[0], e[1], e[2], e[3]);
            out[64] = make_uint4(o[0], o[1], o[2], o[3]);
          }
        fence_async_pair();
        __syncwarp();
        if (lane == 0) {
#ifdef I8TC_STRONG
          mb_arrive_lead_rel(sm.afull + f);
#else
          mb_arrive_lead(sm.afull + f);
#endif
          mb_arrive(sm.rempty + r);
        }
        if ((r += TEAMS) >= RR) r -= RR, rp ^= 1;
        if ((f += TEAMS) >= NA) f -= NA, fp ^= 1;
      }
    }
    if (wid < 6) {                                       // the sums: the warps of quarter w read tensor memory's rows 32 w ..
      const int w = wid & 3, i = w * 32 + lane;
      const uint32_t mark = sm.mark;
      mb_wait(&sm.tfull, 0);
      tm_after_sync();
      STAMP(i == 0, 4);
      const int t1 = (u0 + n - 1) / ks;                  // this pair's last tile: t0 or the next
      uint32_t v[2][TT];
#pragma unroll
      for (int q = 0; q < 2; q++)
        if (q == 0 || t1 > t0)
#pragma unroll
          for (int t = 0; t < TT; t += 8) tm_ld8(tm + q * TT + t, v[q] + t);
      tm_wait_ld();
      tm_before_sync();
      // The sums of three rows of x are an entry. A tile's entry x is added up by the pair of its part x % np: the others
      // leave theirs in the scratch memory, in 16 bytes that carry the call's mark
      uint4 *const buf = (uint4 *)vals + i;              // (every product is done: the rings are dead) [..][128]
      const int E = (T + 2) / 3;
#pragma unroll 1
      for (int q = 0; q <= t1 - t0; q++) {
        const int t = t0 + q, first = pair_of(S, t * ks), np = pair_of(S, (t + 1) * ks - 1) - first + 1, mine = c - first;
        const int own = mine < E ? (E - mine + np - 1) / np : 0, J = own * (np - 1);
        // part p of a tile's half: slot (first + p) + t
        uint4 *const base = a.part + (size_t)(((rank * (NP + tiles) + first + t) * 128 + i) * (size_t)ENT);
        {
          int o = 0, xi = 0;
#pragma unroll
          for (int x = 0; x < ENT; x++)
            if (x < E) {
              const int e = 3 * x;
              const uint32_t z0 = q ? v[1][e] : v[0][e], z1 = e + 1 < TT ? (q ? v[1][min(e + 1, TT - 1)] : v[0][min(e + 1, TT - 1)]) : 0u,
                             z2 = e + 2 < TT ? (q ? v[1][min(e + 2, TT - 1)] : v[0][min(e + 2, TT - 1)]) : 0u;
              if (o != mine) st16(base + (size_t)mine * 128 * ENT + x, make_uint4(z0, z1, z2, mark));
              else buf[(J + xi++) * 128] = make_uint4(z0, z1, z2, mark);
              if (++o == np) o = 0;
            }
        }
        const int stats = FORM == RECV && own > 0 ? np * 2 * HE : 0, sp = i / (2 * HE), sx = i % (2 * HE);
        const uint4 *const sat = FORM == RECV ? up.stat + (size_t)((first + sp + t) * 2 + sx / HE) * 11 + sx % HE : nullptr;
        uint4 sv = make_uint4(0u, 0u, 0u, mark);         // RECV: each part's sums of squares, a thread each
        if (i < stats && sx / HE * HR + 3 * (sx % HE) < T) sv = ld16(sat);
#pragma unroll 1
        for (int j0 = 0; j0 < J; j0 += 8) {              // the others' parts of this pair's entries
          uint4 e[8];
          const uint4 *at[8];
          int xi = j0 / (np - 1), pi = j0 - xi * (np - 1);
#pragma unroll
          for (int j = 0; j < 8; j++) {
            at[j] = base + (size_t)(pi + (pi >= mine ? 1 : 0)) * 128 * ENT + mine + xi * np;
            e[j] = make_uint4(0u, 0u, 0u, mark);
            if (j0 + j < J) e[j] = ld16(at[j]);
            if (++pi == np - 1) pi = 0, xi++;
          }
#pragma unroll
          for (int j = 0; j < 8; j++) {
#pragma unroll 1
            for (uint32_t o = 0; e[j].w != mark; o++) {
              e[j] = ld16(at[j]);
              if (o > 1u << 24) asm volatile("trap;");
            }
            if (j0 + j < J) buf[(j0 + j) * 128] = e[j];
          }
        }
        int half = 0;                                    // RECV: the peer's half of the shared rows is there
        if constexpr (FORM == RECV) {                    // the norm's scales
          if (own > 0) {
#pragma unroll 1
            for (uint32_t o = 0; sv.w != mark; o++) {
              sv = ld16(sat);
              if (o > 1u << 24) asm volatile("trap;");
            }
            sm.st[i] = sv;
            if (up.half != nullptr && i == 127) sm.half = message(up, up.half + (size_t)T * N * 2, false) ? 1 : 0;
            sync_sums();
            if (i < TT) {
              float q2 = 0.f;
              const int h2 = i / HR, x = i % HR / 3, z3 = i % HR % 3;
#pragma unroll 1
              for (int p = 0; p < np; p++) q2 += ((const float *)&sm.st[(p * 2 + h2) * HE + x])[z3];
              sm.nrm[i] = rsqrtf(q2 / (float)a.K + up.eps);
            }
            sync_sums();
            half = up.half != nullptr && *(volatile int *)&sm.half;
          }
        }
        const int row = ((i >= 64 ? a.g1 : a.g0) + (t * 2 + rank) * a.gt) * 64 + (i & 63);
        const float sc = FORM == GU || row < N ? a.s[row] : 0.f;
        float *const fin = (float *)((uint4 *)vals + own * np * 128);        // GU: [128][own][3]
#pragma unroll 1
        for (int xi = 0; xi < own; xi++) {
          float z[3] = {0.f, 0.f, 0.f};
#pragma unroll 1
          for (int p = 0; p < np; p++) {                 // the parts in their order
            const uint4 e = buf[(p == mine ? J + xi : xi * (np - 1) + p - (p > mine ? 1 : 0)) * 128];
            z[0] += __uint_as_float(e.x), z[1] += __uint_as_float(e.y), z[2] += __uint_as_float(e.z);
          }
#pragma unroll
          for (int z3 = 0; z3 < 3; z3++) {
            const int e = 3 * (mine + xi * np) + z3;
            if constexpr (FORM == GU) {
              fin[(i * own + xi) * 3 + z3] = z[z3] * sc;
            } else if (e < T && row < N) {
              uint16_t *const o = a.y + e * a.ldy + row;
              const uint16_t b = to_bf((FORM == RECV ? __fmul_rn(z[z3], sm.nrm[e]) : z[z3]) * sc);
              if (FORM == RECV || a.acc) {
                float old = bf(*o);
                if (FORM == RECV && half) old = bf(to_bf(__fadd_rn(old, bf(__ldcg((const unsigned short *)up.half + (size_t)e * N + row)))));
                *o = to_bf(__fadd_rn(old, bf(b)));
              } else {
                *o = b;
              }
              if constexpr (FORM == LATENT) {            // (hq.cu mx_group: this warp's 32 values of row e)
                const float fv = bf(b);
                float amax = fabsf(fv);
#pragma unroll
                for (int j = 16; j; j >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, j));
                const uint32_t sb = __float_as_uint(div_full(fmaxf(amax, 1.0e-4f), 448.0f));
                uint32_t ex = ((sb >> 23) & 0xFFu) + ((sb & 0x7FFFFFu) != 0u ? 1u : 0u);
                ex = ex < 1u ? 1u : (ex > 254u ? 254u : ex);
                a.xq[e * a.xq_sm + row] = __nv_cvt_float_to_fp8(fv * div_full(1.0f, __uint_as_float(ex << 23)), __NV_SATFINITE, __NV_E4M3);
                if (lane == 0) a.xsf[e * a.xsf_sm + row / 32] = (uint8_t)ex;
              }
            }
          }
        }
        if constexpr (FORM == GU) {
          sync_sums();
          if (i < 64) {
            const int unit = (t * 2 + rank) * 64 + i;
#pragma unroll 1
            for (int j = 0; j < own * 3; j++) {
              const int e = 3 * (mine + j / 3 * np) + j % 3;
              if (e >= T) continue;
              const float gv = fin[i * own * 3 + j], uv = fin[(i + 64) * own * 3 + j];
              a.y[e * a.ldy + unit] = to_bf(a.beta * tanhf(gv / a.beta) / (1.f + __expf(-gv)) * (a.lbeta > 0.f ? a.lbeta * tanhf(uv / a.lbeta) : uv));
            }
          }
        }
        sync_sums();
        if (i == 0) red_add64(a.calls, 1ull);
        STAMP(i == 0, 5);
      }
    }
  }
  __syncthreads();
  if constexpr (FORM == RECV) {                          // the trailer's checks (duok.cu k_x_recv's)
    if (blockIdx.x == 0 && tid == 0 && sm.got) {
      const unsigned long long fwd = *(const volatile unsigned long long *)up.seq_ctr, seq = up.tag + fwd * 256ull;
      const unsigned F = (unsigned)(fwd & 0x7FFFFFFFull);
      const volatile unsigned long long *const mc = (const volatile unsigned long long *)up.cks;
      if (sm.ck[0] != mc[0] || sm.ck[1] != mc[1]) {
        atomicAdd(up.status + 1, 1u);
        atomicCAS(up.status + 7, 0u, (unsigned)seq);
      }
      if (((sm.ck[2] ^ *(const volatile unsigned long long *)up.plan) & 0x00FFFFFFFFFFFFFFull) != 0ull) atomicAdd(up.status + 2, 1u);
      if (F != 0u && (seq & 127ull) == 1ull) *(volatile unsigned *)(up.status + 12 + (F & 3u)) = ((F & 0xFFFFFFu) << 8) | (unsigned)(sm.ck[2] >> 56);
    }
  }
  cluster_sync();
  if (wid == 1) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tm), "r"(COLS));
  STAMP(tid == 0, 6);
#undef STAMP
}

// ------------------------------------------------------------------------------------------- o_proj by heads
// The KDA layers' o_proj for more than 8 rows of a by-heads decode (K31_KDA_OTC; docs/kda-heads.md, i8rows.cu): the same
// product, one tensor-core instruction's columns for all of x's rows, the inputs in two halves one after the other: this
// station's heads' (here once the kernel before this one ends), then the peer's, as its six messages of 1,024 inputs land.
// The core leaves x as F16 values in the order of the codes (kdacore.cu f16 = 2), so a stage of x goes straight from its
// rows into the tensor cores' operand, by a copy of its own.
struct Op {                                  // k31_engine/i8tc.py _Op has the same fields
  const uint16_t *x0, *x1;                   // the halves' rows: 1,024 inputs of a row, the next row; the next 1,024 inputs xg on
  const uint8_t *trailer;                    // the peer's first message's {cks, cks, plan word, sequence}, the next one's tg bytes on
                                             // (null: both halves are here when the kernel before this one ends)
  const unsigned long long *plan, *seq_ctr;
  unsigned *status;
  unsigned long long timeout_ns, tag;
  int xg, tg, first, pad;                    // first: the half that is used first
};

struct alignas(1024) So {
  uint64_t rfull[MAXR], rempty[MAXR], xfull[MAXR], xempty[MAXR], afull[MAXA], aempty[MAXA], tfull;
  uint32_t tmem, mark;
};
constexpr int NTO = NT + 32;                 // k_i8tc's warps, and 10: the copies of x

template <int TT>
__global__ void __launch_bounds__(NTO, 1) k_o(const Args a, const Op o, const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap mx0,
                                              const __grid_constant__ CUtensorMap mx1) {
  constexpr int HR = TT / 2, ENT = (TT + 2) / 3, COLS = 64;
  extern __shared__ __align__(1024) uint8_t sm_[];
  So &sm = *reinterpret_cast<So *>(sm_);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, rank = blockIdx.x & 1, c = blockIdx.x >> 1;
  const bool lead = rank == 0;
  const int T = a.T, N = a.N, RR = a.rr, NA = a.ra, ks = a.K / 2 / KS, tiles = (N + TR - 1) / TR, S = tiles * ks;
  const int u0 = start(S, c), n = start(S, c + 1) - u0, t0 = u0 / ks, k0 = u0 - t0 * ks;       // this pair's stages of a half
  uint8_t *const vals = sm_ + sizeof(So), *const xr = vals + NA * VAL_B, *const raw = xr + RR * HR * 128;
  unsigned long long *const stp = a.stamps != nullptr ? a.stamps + (size_t)blockIdx.x * 8 : nullptr;
#define STAMP(cond, i) do { if (stp != nullptr && (cond)) stp[i] = gtime(); } while (0)
  STAMP(tid == 0, 0);
  if (tid == 0) {
    if (a.trig) pdl_launch();
#pragma unroll 1
    for (int i = 0; i < RR; i++) {
      mb_init(sm.rfull + i, 1);
      mb_init(sm.rempty + i, TW);
      mb_init(sm.xfull + i, 2);                          // both CTAs' copies (at the leader)
      mb_init(sm.xempty + i, 1);
    }
#pragma unroll 1
    for (int i = 0; i < NA; i++) {
      mb_init(sm.afull + i, 2 * TW);
      mb_init(sm.aempty + i, 1);
    }
    mb_init(&sm.tfull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_sync();
  if (wid == 1) asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(su(&sm.tmem)), "r"(COLS) : "memory");
  __syncthreads();
  const uint32_t tm = *(volatile uint32_t *)&sm.tmem;

  if (wid == 0) {                                        // ---------------------------------------- the copies of codes
    if (elect()) {
      int t = t0, k = k0, r = 0, par = 1;
#pragma unroll 1
      for (int i = 0; i < 2 * n; i++) {
        if (i == n) t = t0, k = k0;
        const int half = (i < n ? o.first : 1 - o.first) * (a.kbs / 2);
        mb_wait(sm.rempty + r, (uint32_t)par);
        uint8_t *const d = raw + r * RAW_B;
#pragma unroll
        for (int g = 0; g < 2; g++) {
          const uint32_t row = (uint32_t)(((t * 2 + rank) * 2 + g) * a.kbs + half + 2 * k);
          tma<1, true>(&mw, d + g * 4096, 0u, row, sm.rfull + r);
          tma<1, true>(&mw, d + g * 4096 + 2048, 256u, row, sm.rfull + r);
        }
        mb_expect(sm.rfull + r, RAW_B);
        if (++k == ks) k = 0, t++;
        if (++r == RR) r = 0, par ^= 1;
      }
    }
  } else if (wid == 10) {                                // ---------------------------------------- the copies of x
    pdl_wait();
    STAMP(lane == 0, 1);
    if (elect()) {
      const int box1 = min(HR / 8, (T - HR + 7) / 8), boxes = lead ? HR / 8 : box1;       // (T > HR)
      int k = k0, r = 0, par = 1;
      uint32_t seen = 0u;
#pragma unroll 1
      for (int i = 0; i < 2 * n; i++) {
        if (i == n) k = k0;
        const int g = k >> 4, h = i < n ? o.first : 1 - o.first;
        if (i >= n && o.trailer != nullptr && !(seen >> g & 1u)) {
          message(o, o.trailer + (long long)g * o.tg, false);      // (it never came: the forward is void, its rows are never used)
          seen |= 1u << g;
        }
        STAMP(i == n, 2);
        mb_wait(sm.xempty + r, (uint32_t)par);
#pragma unroll
        for (int j = 0; j < HR / 8; j++)
          if (j < boxes) {
            uint8_t *const d = xr + r * HR * 128 + j * 1024;
            if (h) tma3(&mx1, d, (uint32_t)(k & 15) * KS, (uint32_t)(rank * HR + 8 * j), (uint32_t)g, sm.xfull + r);
            else tma3(&mx0, d, (uint32_t)(k & 15) * KS, (uint32_t)(rank * HR + 8 * j), (uint32_t)g, sm.xfull + r);
          }
        if (lead) mb_expect(sm.xfull + r, (uint32_t)(HR / 8 + box1) * 1024u);
        else mb_arrive_lead(sm.xfull + r);
        if (++k == ks) k = 0;
        if (++r == RR) r = 0, par ^= 1;
      }
    }
  } else if (wid == 1) {                                 // ---------------------------------------- the tensor cores
    if (lead && elect()) {
      const uint32_t id = (uint32_t)cute::UMMA::make_instr_desc<cutlass::half_t, cutlass::half_t, float, 256, TT, cute::UMMA::Major::K, cute::UMMA::Major::K>();
      const uint32_t aw = su(vals), ax = su(xr);
      int k = k0, r = 0, par = 0, f = 0, fp = 0;
      uint32_t col = tm;
#pragma unroll 1
      for (int i = 0; i < 2 * n; i++) {
        if (i == n) k = k0, col = tm;
        mb_wait(sm.afull + f, (uint32_t)fp);
        mb_wait(sm.xfull + r, (uint32_t)par);
        tm_after_sync();
        STAMP(i == 0, 3);
        const uint32_t da = aw + f * (uint32_t)VAL_B, db = ax + (uint32_t)r * (HR * 128u), more = i >= n || (i > 0 && k > 0) ? 1u : 0u;
        mma_f16(col, op_desc(da), op_desc(db), id, more);
#pragma unroll
        for (int z = 1; z < 4; z++) mma_f16(col, op_desc(da + 32u * z), op_desc(db + 32u * z), id, 1u);
        tm_commit(sm.aempty + f);
        tm_commit(sm.xempty + r);
        if (++k == ks) k = 0, col += TT;
        if (++r == RR) r = 0, par ^= 1;
        if (++f == NA) f = 0, fp ^= 1;
      }
      tm_commit(&sm.tfull);
      STAMP(true, 4);
    }
  } else {                                               // ---------------------------------------- F16 values; the sums
    // the codes of every second stage: four units of 16 rows x 32 inputs (k_i8tc's)
    const int d = wid - 2, team = d & 1, g = d >> 2, h = (d >> 1) & 1, r8 = lane >> 2, c4 = lane & 3;
    {
      int r = team, rp = 0, f = team, fp = 1;
#pragma unroll 1
      for (int i = team; i < 2 * n; i += TEAMS) {
        mb_wait(sm.rfull + r, (uint32_t)rp);
        mb_wait(sm.aempty + f, (uint32_t)fp);
        const uint4 *const src = (const uint4 *)(raw + r * RAW_B + g * 4096 + h * 2048) + lane;
        uint8_t *const dst = vals + f * VAL_B + g * 8192 + h * 4096 + r8 * 128;
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
          for (int st = 0; st < 2; st++) {
            const uint4 v = src[b * 64 + st * 32];
            uint32_t e[4], q[4];
            dec(v.x, e[0], q[0]);
            dec(v.y, e[1], q[1]);
            dec(v.z, e[2], q[2]);
            dec(v.w, e[3], q[3]);
            uint4 *const out = (uint4 *)(dst + st * 2048 + (((4 * b + c4) ^ r8) << 4));
            out[0] = make_uint4(e[0], e[1], e[2], e[3]);
            out[64] = make_uint4(q[0], q[1], q[2], q[3]);
          }
        fence_async_pair();
        __syncwarp();
        if (lane == 0) {
          mb_arrive_lead(sm.afull + f);
          mb_arrive(sm.rempty + r);
        }
        if ((r += TEAMS) >= RR) r -= RR, rp ^= 1;
        if ((f += TEAMS) >= NA) f -= NA, fp ^= 1;
      }
    }
    if (wid < 6) {                                       // the sums, as k_i8tc's
      const int w = wid & 3, i = w * 32 + lane;
      if (i == 0) {                                      // (every kernel before the last one has ended: this one's own last call too)
        pdl_wait();
        sm.mark = (uint32_t)(*(const volatile unsigned long long *)a.calls / (unsigned)(2 * a.cells)) + 1u;
      }
      sync_sums();
      const uint32_t mark = *(volatile uint32_t *)&sm.mark;
      mb_wait(&sm.tfull, 0);
      tm_after_sync();
      STAMP(i == 0, 5);
      const int t1 = (u0 + n - 1) / ks;
      uint32_t v[2][TT];
#pragma unroll
      for (int q = 0; q < 2; q++)
        if (q == 0 || t1 > t0)
#pragma unroll
          for (int t = 0; t < TT; t += 8) tm_ld8(tm + q * TT + t, v[q] + t);
      tm_wait_ld();
      tm_before_sync();
      uint4 *const buf = (uint4 *)vals + i;
      const int E = (T + 2) / 3;
#pragma unroll 1
      for (int q = 0; q <= t1 - t0; q++) {
        const int t = t0 + q, first = pair_of(S, t * ks), np = pair_of(S, (t + 1) * ks - 1) - first + 1, mine = c - first;
        const int own = mine < E ? (E - mine + np - 1) / np : 0, J = own * (np - 1);
        uint4 *const base = a.part + (size_t)(((rank * (NP + tiles) + first + t) * 128 + i) * (size_t)ENT);
        {
          int p = 0, xi = 0;
#pragma unroll
          for (int x = 0; x < ENT; x++)
            if (x < E) {
              const int e = 3 * x;
              const uint32_t z0 = q ? v[1][e] : v[0][e], z1 = e + 1 < TT ? (q ? v[1][min(e + 1, TT - 1)] : v[0][min(e + 1, TT - 1)]) : 0u,
                             z2 = e + 2 < TT ? (q ? v[1][min(e + 2, TT - 1)] : v[0][min(e + 2, TT - 1)]) : 0u;
              if (p != mine) st16(base + (size_t)mine * 128 * ENT + x, make_uint4(z0, z1, z2, mark));
              else buf[(J + xi++) * 128] = make_uint4(z0, z1, z2, mark);
              if (++p == np) p = 0;
            }
        }
#pragma unroll 1
        for (int j0 = 0; j0 < J; j0 += 8) {
          uint4 e[8];
          const uint4 *at[8];
          int xi = j0 / (np - 1), pi = j0 - xi * (np - 1);
#pragma unroll
          for (int j = 0; j < 8; j++) {
            at[j] = base + (size_t)(pi + (pi >= mine ? 1 : 0)) * 128 * ENT + mine + xi * np;
            e[j] = make_uint4(0u, 0u, 0u, mark);
            if (j0 + j < J) e[j] = ld16(at[j]);
            if (++pi == np - 1) pi = 0, xi++;
          }
#pragma unroll
          for (int j = 0; j < 8; j++) {
#pragma unroll 1
            for (uint32_t x = 0; e[j].w != mark; x++) {
              e[j] = ld16(at[j]);
              if (x > 1u << 24) asm volatile("trap;");
            }
            if (j0 + j < J) buf[(j0 + j) * 128] = e[j];
          }
        }
        const int row = t * TR + rank * 128 + i;
        const float sc = row < N ? a.s[row] : 0.f;
#pragma unroll 1
        for (int xi = 0; xi < own; xi++) {
          float z[3] = {0.f, 0.f, 0.f};
#pragma unroll 1
          for (int p = 0; p < np; p++) {
            const uint4 e = buf[(p == mine ? J + xi : xi * (np - 1) + p - (p > mine ? 1 : 0)) * 128];
            z[0] += __uint_as_float(e.x), z[1] += __uint_as_float(e.y), z[2] += __uint_as_float(e.z);
          }
#pragma unroll
          for (int z3 = 0; z3 < 3; z3++) {
            const int e = 3 * (mine + xi * np) + z3;
            if (e < T && row < N) a.y[e * a.ldy + row] = to_bf(z[z3] * sc);
          }
        }
        sync_sums();
        if (i == 0) red_add64(a.calls, 1ull);
        STAMP(i == 0, 6);
      }
    }
  }
  __syncthreads();
  if (o.trailer != nullptr && blockIdx.x == 0 && tid == 0 &&     // (the two stations' plans differ: the plan word's low 56 bits)
      ((*(const volatile unsigned long long *)(o.trailer + 16) ^ *(const volatile unsigned long long *)o.plan) & 0x00FFFFFFFFFFFFFFull) != 0ull)
    atomicAdd(o.status + 2, 1u);
  cluster_sync();
  if (wid == 1) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tm), "r"(COLS));
  STAMP(tid == 0, 7);
#undef STAMP
}

constexpr int SMEM = 227 * 1024;             // the most shared memory a block may have

int tiles_of(int N) { return (N + TR - 1) / TR; }
int stages(int N, int K) { return tiles_of(N) * (K / KS); }
int per_pair(int N, int K) { return (stages(N, K) + NP - 1) / NP; }
int cells(int N, int K) {                    // the parts of all tiles
  const int S = stages(N, K), ks = K / KS;
  int m = 0;
  for (int c = 0; c < NP; c++) m += (start(S, c + 1) - 1) / ks - start(S, c) / ks + 1;
  return m;
}

// the rings' stages for a call of T rows (rr 0: it cannot run); want: at most so many stages of codes
struct Rings { int rr, ra; };
Rings rings(int N, int K, int T, int want, bool recv) {
  if (T < 1 || T > 32 || N % 64 || K % KS || N < 64 || K < KS || tiles_of(N) > NP || stages(N, K) < NP) return {0, 0};
  const int n = per_pair(N, K), hr = T <= 16 ? 8 : 16, x = n * hr * 128;
  const int ra = max(4, (x + VAL_B - 1) / VAL_B);        // (x lands in the F16 values' place)
  if (ra > MAXA) return {0, 0};
  const int left = SMEM - (int)sizeof(Sm) - ra * VAL_B - x - (recv ? (int)recv_bytes(n, hr) : 0);
  const int rr = min(min(left / RAW_B, want), MAXR);
  return {rr < 4 ? 0 : rr, ra};
}

template <int TT, int FORM>
int launch(cudaStream_t st, const Args &a, const CUtensorMap &mw, const Up &up, int pdl) {
  const int n = per_pair(a.N, a.K);
  const int smem = (int)(sizeof(Sm) + (size_t)a.ra * VAL_B + (size_t)n * (TT / 2) * 128 + (FORM == RECV ? recv_bytes(n, TT / 2) : 0) + (size_t)a.rr * RAW_B);
  cudaError_t e = cudaFuncSetAttribute(k_i8tc<TT, FORM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e != cudaSuccess) return (int)e;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim = {2, 1, 1};
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3(2 * NP);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  return (int)cudaLaunchKernelEx(&cfg, k_i8tc<TT, FORM>, a, mw, up);
}
template <int FORM>
int launch_t(void *st, const Args &a, const CUtensorMap &mw, const Up &up, int pdl) {
  return a.T <= 16 ? launch<16, FORM>((cudaStream_t)st, a, mw, up, pdl) : launch<32, FORM>((cudaStream_t)st, a, mw, up, pdl);
}

template <int TT>
int launch_o(cudaStream_t st, const Args &a, const Op &o, const CUtensorMap &mw, const CUtensorMap *mx, int pdl) {
  const int smem = (int)(sizeof(So) + (size_t)a.ra * VAL_B + (size_t)a.rr * (TT / 2 * 128 + RAW_B));
  cudaError_t e = cudaFuncSetAttribute(k_o<TT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e != cudaSuccess) return (int)e;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim = {2, 1, 1};
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3(2 * NP);
  cfg.blockDim = dim3(NTO);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  return (int)cudaLaunchKernelEx(&cfg, k_o<TT>, a, o, mw, mx[0], mx[1]);
}

}  // namespace i8tc

using namespace i8tc;

extern "C" {

int i8tc_args_size(void) { return (int)sizeof(Args); }
int i8tc_up_size(void) { return (int)sizeof(Up); }
int i8tc_ring(int N, int K, int T, int want, int recv) { return rings(N, K, T, want, recv != 0).rr; }
// bytes of a shape's scratch: its parts; RECV's sums of squares
long long i8tc_scratch(int N) { return 2ll * (NP + tiles_of(N)) * 128 * 11 * 16; }
long long i8tc_scratch_up(int N) { return 2ll * (NP + tiles_of(N)) * 11 * 16; }
// a weight's tensor map (128 bytes): its packed codes, 2 KB for 64 rows x 32 inputs
int i8tc_map(void *out, const void *q, int N, int K) {
  return map_of((CUtensorMap *)out, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, q, 512, (cuuint64_t)(N / 64) * (K / 32), 2048, 256, 2, CU_TENSOR_MAP_SWIZZLE_NONE);
}
// args: rr: the most stages of codes; ra, cells: set here. up: RECV's, or null
int i8tc_launch(void *stream, const void *args, const void *map_w, const void *up, int form, int pdl) {
  Args a = *(const Args *)args;
  const Rings r = rings(a.N, a.K, a.T, a.rr, form == RECV);
  if (r.rr == 0 || ((uintptr_t)a.x | (uintptr_t)(a.ldx * 2)) % 16 != 0 || (form == RECV) != (up != nullptr)) return -1;
  a.rr = r.rr, a.ra = r.ra, a.cells = cells(a.N, a.K);
  alignas(64) CUtensorMap mw = *(const CUtensorMap *)map_w;
  const Up u = up != nullptr ? *(const Up *)up : Up{};
  return form == RECV ? launch_t<RECV>(stream, a, mw, u, pdl) : form == GU ? launch_t<GU>(stream, a, mw, u, pdl)
         : form == LATENT ? launch_t<LATENT>(stream, a, mw, u, pdl) : launch_t<PLAIN>(stream, a, mw, u, pdl);
}
int i8tc_op_size(void) { return (int)sizeof(Op); }
// o_proj by heads: args' N x K the whole weight; its x, ra and cells are set here
int i8tc_launch_o(void *stream, const void *args, const void *map_w, const void *op, int pdl) {
  Args a = *(const Args *)args;
  const Op o = *(const Op *)op;
  const int G = a.K / 2 / 1024, hr = a.T <= 16 ? 8 : 16;
  if (a.T <= hr || a.T > 32 || a.N % 64 || a.K % 2048 || stages(a.N, a.K / 2) < NP || tiles_of(a.N) > NP || o.xg < a.T * 1024 ||
      (((uintptr_t)o.x0 | (uintptr_t)o.x1 | (uintptr_t)(o.xg * 2)) & 15) != 0)
    return -1;
  a.ra = 4;
  a.rr = max(4, min(min(a.rr, MAXR), (SMEM - (int)sizeof(So) - a.ra * VAL_B) / (hr * 128 + RAW_B)));
  a.cells = cells(a.N, a.K / 2);
  alignas(64) CUtensorMap mw = *(const CUtensorMap *)map_w, mx[2];
  const uint16_t *x[2] = {o.x0, o.x1};
  for (int h = 0; h < 2; h++) {
    const int rc = map_of3(&mx[h], x[h], 1024, (cuuint64_t)a.T, (cuuint64_t)G, 2048, (cuuint64_t)o.xg * 2, KS, 8);
    if (rc) return rc;
  }
  return a.T <= 16 ? launch_o<16>((cudaStream_t)stream, a, o, mw, mx, pdl) : launch_o<32>((cudaStream_t)stream, a, o, mw, mx, pdl);
}
// for the CPU test: pair c's stages [0] .. [1]; the pair of stage u; the parts of all tiles
int i8tc_share(int N, int K, int c, int *out) {
  const int S = stages(N, K);
  out[0] = start(S, c);
  out[1] = start(S, c + 1);
  return 0;
}
int i8tc_pair(int N, int K, int u) { return pair_of(stages(N, K), u); }
int i8tc_cells(int N, int K) { return cells(N, K); }

}  // extern "C"
