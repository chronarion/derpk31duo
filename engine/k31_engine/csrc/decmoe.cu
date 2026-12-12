// K31_DECMOE (docs/decode-moe.md): the routed experts of a decode call of Kimi K3.1's MoE layer (up to 24 rows), what
// DeepGEMM's MegaMoE computes from the same inputs and weights, in one kernel without its counts, pools and claims:
//   L1   [rows][3072] = SiTU(gate, up) x the row's routing weight, as E4M3 codes, for each distinct expert of the call
//   L2   [rows][3584] = the sum over the experts of L1 x w2
// 76 pairs of SMs (tcgen05 in groups of two CTAs, MXF8F6F4 with block scales: 256 rows of a weight x 16 or 32 of the
// call's rows at a time). Every pair works out its share from the call's distinct experts (Deal): whole tiles of 256 rows
// of w13, then blocks of 128 columns of w2, as many that every pair reads the same bytes in all. The experts whose rows
// are staging rows (a.shared first rows of a bank) come after all others, once the stager's word is there.
#include <cuda_bf16.h>

#include "tc.cuh"

namespace decmoe {

using namespace tc;

constexpr int NP = 76;                       // pairs of SMs
constexpr int KA = 28, KB = 24;              // blocks of 128 columns of w13 and w2
constexpr int TA = 24, TB = 14;              // an expert's tiles of 256 rows of w13 and w2
constexpr int KP = 16;                       // picks per row of the call
constexpr int NST = 8;                       // stages of the ring, each one block of a tile
constexpr int NT = 192;                      // warps: 0 the copies, 1 the tensor cores, 2-5 the sums (on the four quarters)
constexpr int PARTS = 16;                    // parts of an output tile at most
constexpr int ROWS = 1024;                   // rows of a bank at most
constexpr uint32_t E0 = 96;                  // sf6.py's: a weight's scale is its code + E0; the rows' scales carry the E0

struct Args {                                // k31_engine/decmoe.py _Args has the same fields
  const uint8_t *x;                          // the rows' E4M3 codes [T][ldx]
  const uint32_t *xsf;                       // ... and scales, four per word [T][ldsf]
  const long long *idx;                      // row of the banks per pick, or -1 [T][ldi]
  const float *w;                            // its routing weight [T][ldw]
  uint16_t *y;                               // BF16 [T][ldy]
  uint8_t *h;                                // scratch: L1's codes [expert][KB][TT rows][128]
  uint4 *part;                               // scratch: [28 output tiles of 128][PARTS][128][rows / 3]: three rows' sums and
                                             // the call's mark
  uint32_t *done;                            // scratch: L1 tiles done (of 48) per expert, [2][experts]: calls take the two
                                             // in turn and zero the other for the next
  unsigned long long *calls;                 // scratch: 28 x the calls so far (1 by each output tile's end)
  // words that say (word == tag + 256 x *ctr): the routing is out, the rows' codes are out, the staging rows are there.
  // front null: griddepcontrol.wait instead (as for a word that is 2 ms late)
  const unsigned long long *front, *latent, *stage, *ctr;
  unsigned long long tag_f, tag_l, tag_s;
  unsigned long long *stamps;                // diagnostics: 16 times (ns) per block, or null
  long long ldx, ldsf, ldi, ldw, ldy;
  int T, shared;                             // rows; a bank's rows below `shared` are staging rows
  int trig;                                  // 1: the next kernel may be launched once L1 is done
};

// a / b (a < 2^24, b > 0)
HD int quot(int a, int b) {
#ifdef __CUDA_ARCH__
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"((float)b));
  const int q = (int)((float)a * r), d = a - q * b;      // (off by one at most)
  return q + (d >= b ? 1 : 0) - (d < 0 ? 1 : 0);
#else
  return a / b;
#endif
}

// How the work for n experts is dealt. L1: tile i (of 24 n) to pair i % NP, so m pairs have one more than the others;
// those are spread evenly (pair c is one if before(c + 1) > before(c)). L2: 14 tiles x 24 blocks x n experts in a line,
// cut into NP pieces; start(c) is where pair c's begins. A pair without the tile more gets `more` blocks more of it: the
// tile's 28, so that all pairs end together, or fewer with few experts, where it would wait for the last ones' L1
// (tests/test_decmoe_cpu.py's model)
struct Deal {
  int n, q, m, xa, xb;
  HD explicit Deal(int n_) : Deal(n_, n_ < 9 ? (int)(0x1C14020404000000ull >> (8 * (n_ - 1)) & 255) : KA) {}
  HD Deal(int n_, int more) : n(n_), q(TA * n_ / NP), m(TA * n_ % NP) {
    const int u = TB * KB * n;
    const int v = u - more * (NP - m);       // per pair with a tile more: v / NP
    xa = m > 0 && v > 0 ? v * m / NP : 0;    // (n <= 384: all of it fits 32 bits)
    xb = u - xa;
  }
  HD int before(int c) const { return c * m / NP; }
  HD int start(int c) const {
    const int b = before(c);
    return (m > 0 ? quot(b * xa, m) : 0) + quot((c - b) * xb, NP - m);
  }
};

// Pair c's share. L1: tiles c, c + NP, .. (q of them), then `extra` (or -1: none). L2: its piece of the line, which lies
// in one output tile or two. In a tile the line runs over the experts first, then over the blocks (block k of expert e
// at k n + e), so the pair takes blocks lo(e) .. hi(e) - 1 of expert e
struct Seg {
  int t, a0, b0, a1, b1;                     // t < 0: none
  HD int lo(int e) const { return a0 + (e < b0 ? 1 : 0); }
  HD int hi(int e) const { return a1 + (e < b1 ? 1 : 0); }
};
struct Share {
  int n, q, extra;
  Seg s[2];
  HD void set(const Deal &d, int c) {
    const int b = d.before(c), p0 = d.start(c), p1 = d.start(c + 1), L = KB * d.n;
    n = d.n, q = d.q, extra = d.before(c + 1) > b ? d.q * NP + b : -1;
    int t = quot(p0, L);
#pragma unroll 1
    for (int i = 0; i < 2; i++, t++) {
      const int u0 = p0 > t * L ? p0 - t * L : 0, u1 = p1 < (t + 1) * L ? p1 - t * L : L;
      const int a0 = quot(u0, d.n), a1 = u1 > 0 ? quot(u1, d.n) : 0;
      s[i].t = u1 > u0 ? t : -1;
      s[i].a0 = a0, s[i].b0 = u0 - a0 * d.n, s[i].a1 = a1, s[i].b1 = u1 - a1 * d.n;
    }
  }
  HD int tiles() const { return q + (extra >= 0 ? 1 : 0); }
  HD int tile(int c, int i) const { return i < q ? i * NP + c : extra; }
};

DEV void sync_sums() { asm volatile("bar.sync 1, 128;" ::: "memory"); }      // warps 2-5 among themselves
DEV void sync_plan() { asm volatile("bar.sync 2, 64;" ::: "memory"); }       // warps 0 and 1

// ---------------------------------------------------------------------------------------------------------- arithmetic
DEV float bf_round(float v) {
  const __nv_bfloat16 h = __float2bfloat16_rn(v);
  return __uint_as_float((uint32_t)*(const uint16_t *)&h << 16);
}
DEV float rcp(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV float sigmoid(float x) { return rcp(1.f + __expf(-x)); }
DEV float tanh_(float x) { return 2.f * sigmoid(2.f * x) - 1.f; }
DEV float situ(float g, float u) { return tanh_(g * 0.25f) * 4.f * sigmoid(g) * (tanh_(u * (1.f / 25.f)) * 25.f); }
// the scale (its exponent byte) of a row's L1 codes: |SiTU| <= 100, and 100 |w| must fit 448
DEV uint32_t scale_of(float w) {
  const uint32_t e = (__float_as_uint(100.f * fabsf(w)) + 0x1FFFFFu) >> 23;
  return max(e, 113u) - 8u;
}
// two FP32 to E4M3 (a in the low byte), to nearest, saturated
DEV uint32_t e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
  return r;
}

template <int TT>
struct alignas(1024) Sm {
  static constexpr int N = TT <= 8 ? 16 : 32;           // columns per tensor-core instruction (rows of the call)
  static constexpr int HR = N / 2;                      // of which each CTA's memory holds half
  uint8_t w[NST][128 * 128];                            // weight codes, 16 in the low half of every 16 bytes
  uint8_t x[KA][HR * 128];                              // the call's rows
  uint8_t h[NST][HR * 128];                             // L2: the rows' L1 codes
  uint32_t sfw[NST][128], sfh[NST][128];                // the weights' scale codes; L2: the rows' scales (word 4 t)
  uint32_t sfx[KA * TT + 32][4];                        // the rows' scales: row t's for block k in line k TT + t (a
                                                        // copy into tensor memory takes 32 lines; word 0 counts)
  uint64_t full[NST], empty[NST], tfull[4], tempty[4], xfull;
  uint32_t bm[ROWS / 32], pre[ROWS / 32];
  float pw[TT * KP], mult[TT];
  alignas(16) uint8_t eb[4][TT][16];
  int16_t pk[TT * KP], row[TT * KP];
  Share sh[2];                                          // the resident experts', the staged ones' (n 0: none)
  int pc[4][2];                                         // [2 round + segment]: its part's index, the tile's parts
  int n_all, n_stg, flag, flag_b;
  uint32_t tmem;
  unsigned long long call;                              // calls before this one
};

// TT: the most rows of the call
template <int TT>
__global__ void __launch_bounds__(NT, 1) k_decmoe(const Args a, const __grid_constant__ CUtensorMap m13, const __grid_constant__ CUtensorMap s13,
                                                  const __grid_constant__ CUtensorMap m2, const __grid_constant__ CUtensorMap s2,
                                                  const __grid_constant__ CUtensorMap mh) {
  using S = Sm<TT>;
  constexpr int N = S::N, HR = S::HR, G = TT / 8, MAXP = TT * KP, ENT = (TT + 2) / 3;
  // tensor memory's columns: four sets of sums (L1 takes 0 and 1 in turn, L2 2 and 3), the weights' scales, the rows'
  // for every block of w13, the rows' for L2
  // (an instruction takes its scales from four columns at a multiple of four)
  constexpr int C_W = 4 * N, C_X = C_W + 4, C_H = C_X + 4 * KA, COLS = 256;
  extern __shared__ __align__(1024) uint8_t sm_[];
  S &sm = *reinterpret_cast<S *>(sm_);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, rank = blockIdx.x & 1, c = blockIdx.x >> 1;
  const bool lead = rank == 0;
  const int T = a.T;
  unsigned long long *const stp = a.stamps != nullptr ? a.stamps + (size_t)blockIdx.x * 16 : nullptr;
#define STAMP(cond, i) do { if (stp != nullptr && (cond)) stp[i] = gtime(); } while (0)
  STAMP(tid == 0, 0);
  if (tid < ROWS / 32) sm.bm[tid] = 0u;
  if (tid < 8) sm.pc[tid >> 1][tid & 1] = 0;
  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
      mb_init(sm.full + i, 2);                          // both CTAs' copies (and the leader's bytes)
      mb_init(sm.empty + i, 1);
    }
#pragma unroll 1
    for (int i = 0; i < 4; i++) {
      mb_init(sm.tfull + i, 1);
      mb_init(sm.tempty + i, 2 * 4);                    // both CTAs' four warps (at the leader)
    }
    mb_init(&sm.xfull, 2);                              // both CTAs' rows
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_sync();
  if (wid == 1) asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(su(&sm.tmem)), "r"(COLS) : "memory");

  // ------------------------------------------------------------------------------------ the rows and the routing are out
  const bool words = a.front != nullptr;
  // (thread poller: its word has come, or else everything before this kernel has ended; then the threads of its group)
  auto await = [&](bool poller, const unsigned long long *word, unsigned long long tag, int *flag) {
    if (poller) *flag = word_seen(word, tag + 256ull * *(const volatile unsigned long long *)a.ctr, 2000000ull) ? 1 : 0;
  };
  if (wid >= 2) {                                       // warps 2-5: the rows, for the tensor cores' warp
    constexpr int SN = (TT * KA + 127) / 128, XN = (HR * KA * 8 + 127) / 128;
    const int me = tid - 64;
    if (words) {
      await(me == 0, a.latent, a.tag_l, &sm.flag);
      sync_sums();
      if (!*(volatile int *)&sm.flag) pdl_wait();
    } else pdl_wait();
    uint32_t sf[SN];                                    // (every load under way before the first is used)
#pragma unroll
    for (int p = 0; p < SN; p++) {
      const int i = me + p * 128, t = i / KA;
      sf[p] = t < T ? a.xsf[t * a.ldsf + i - t * KA] : 0u;
    }
#pragma unroll 1
    for (int p = 0; p < XN; p++) {
      const int i = me + p * 128, r = i / (KA * 8), b = i - r * KA * 8, t = rank * HR + r;
      if (r < HR && t < T)
        cp16(&sm.x[b >> 3][(r >> 3) * 1024 + (r & 7) * 128 + (((b & 7) ^ (r & 7)) << 4)], a.x + t * a.ldx + b * 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
    for (int p = 0; p < SN; p++) {
      const int i = me + p * 128, t = i / KA, k = i - t * KA;
      if (t < TT) sm.sfx[k * TT + t][0] = sf[p] + E0 * 0x01010101u;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    fence_async();
    sync_sums();
    if (me == 0) mb_arrive_lead(&sm.xfull);
    asm volatile("bar.sync 3, 192;" ::: "memory");      // (the plan)
    if (blockIdx.x == 0)                                // the counters of the next call
#pragma unroll 1
      for (int x = me; x < MAXP; x += 128) a.done[((sm.call & 1ull) ? 0 : MAXP) + x] = 0u;
  } else {                                              // warps 0 and 1: the plan
    constexpr int PN = (MAXP + 63) / 64;
    if (words) {
      await(tid == 0, a.front, a.tag_f, &sm.flag_b);
      sync_plan();
      if (!*(volatile int *)&sm.flag_b) pdl_wait();
    } else pdl_wait();
    STAMP(tid == 0, 1);
    unsigned long long calls = 0ull;
    if (tid == 63) calls = *(const volatile unsigned long long *)a.calls;                    // (those calls have ended)
    long long id[PN];
    float pw[PN];
#pragma unroll
    for (int p = 0; p < PN; p++) {
      const int i = tid + p * 64;
      id[p] = -1ll;
      pw[p] = 0.f;
      if (i < T * KP) {
        id[p] = a.idx[(i >> 4) * a.ldi + (i & 15)];
        pw[p] = a.w[(i >> 4) * a.ldw + (i & 15)];
      }
    }
#pragma unroll
    for (int p = 0; p < PN; p++) {
      const int i = tid + p * 64, r = (int)id[p];
      if (i < MAXP) {
        sm.pk[i] = (int16_t)r;
        sm.pw[i] = pw[p];
        if (r >= 0) atomicOr(&sm.bm[r >> 5], 1u << (r & 31));
      }
    }
    if (tid == 63) sm.call = calls / (2 * TB);
    sync_plan();
    // the distinct rows: rank among them, ascending; the staging rows (the lowest) after all others
    if (wid == 0) {
      const int v = __popc(sm.bm[lane]);
      int s = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xFFFFFFFFu, s, o);
        if (lane >= o) s += u;
      }
      sm.pre[lane] = (uint32_t)(s - v);
      if (lane == 31) sm.n_all = s;
      if (lane == (a.shared >> 5)) sm.n_stg = s - v;
    }
    sync_plan();
    const int ns = *(volatile int *)&sm.n_stg, nr = *(volatile int *)&sm.n_all - ns;
    {                                                   // (thread tid: 16 rows of the banks)
      const int wd = tid >> 1, hf = (tid & 1) << 4;
      const uint32_t b = sm.bm[wd];
      int k = (int)sm.pre[wd] + (hf ? __popc(b & 0xFFFFu) : 0);
#pragma unroll 1
      for (uint32_t x = (b >> hf) & 0xFFFFu; x != 0u; x &= x - 1u, k++)
        sm.row[k < ns ? nr + k : k - ns] = (int16_t)(wd * 32 + hf + __ffs((int)x) - 1);
    }
    if (tid < 2) {
      const int n = tid ? ns : nr;
      if (n > 0) sm.sh[tid].set(Deal(n), c);
      else sm.sh[tid].n = 0;
    }
    sync_plan();
    asm volatile("bar.arrive 3, 192;" ::: "memory");
  }
  const int ns = *(volatile int *)&sm.n_stg, nr = *(volatile int *)&sm.n_all - ns;
  const uint32_t tm = *(volatile uint32_t *)&sm.tmem;
  // the call's mark of its sums, and its counters of done tiles
  const uint32_t mark = (uint32_t)*(volatile unsigned long long *)&sm.call + 1u;
  uint32_t *const done = a.done + ((mark & 1u) ? 0 : MAXP);
  STAMP(tid == 0, 2);

  if (wid == 0) {                                        // ---------------------------------------- the copies
    int g = 0;                                           // stages issued
    // one stage: a block of 128 columns of 128 rows of a weight (both CTAs'), its scale codes; L2: the rows' L1 codes
    auto issue = [&](const CUtensorMap *mw, const CUtensorMap *ms, uint32_t k, uint32_t wy, uint32_t sy, int hy) {
      const int s = g & (NST - 1);
      tma<2, true>(mw, sm.w[s], k * 128u, wy, sm.full + s);
      tma<2, true>(ms, sm.sfw[s], 0u, sy + 4u * k, sm.full + s);
      uint32_t bytes = 2u * (8192u + 384u);
      if (hy >= 0) {
        if constexpr (TT <= 8) {                         // (the pair's first CTA holds all eight rows)
          if (lead) tma<1, false>(&mh, sm.h[s], 0u, (uint32_t)hy, sm.full + s);
          bytes += HR * 128u;
        } else {
          tma<2, false>(&mh, sm.h[s], 0u, (uint32_t)(hy + rank * HR), sm.full + s);
          bytes += 2u * HR * 128u;
        }
      }
      if (lead) mb_expect(sm.full + s, bytes);
      else mb_arrive_lead(sm.full + s);
    };
#pragma unroll 1
    for (int rd = 0; rd < 2; rd++) {                     // the resident experts, then the staged ones
      const Share sh = sm.sh[rd];
      const int n = sh.n, e0 = rd ? nr : 0, nt = sh.tiles();
      if (n == 0) continue;
      if (rd) {
        if (lane == 0) {
          const unsigned long long *st = a.stage;
          if (st == nullptr || !word_seen(st, a.tag_s + 256ull * *(const volatile unsigned long long *)a.ctr, 2000000ull)) pdl_wait();
        }
        __syncwarp();
        fence_async_global();
        STAMP(lane == 0, 11);
      }
      if (elect()) {
        for (int i = 0; i < nt; i++) {
          const int tile = sh.tile(c, i), e = tile / TA, j = tile - e * TA, row = sm.row[e0 + e];
          const uint32_t wy = (uint32_t)(row * TA + j) * 256u + rank * 128u, sy = ((uint32_t)(row * TA + j) * 2u + rank) * (4u * KA);
          for (int k = 0; k < KA; k++, g++) {
            mb_wait(sm.empty + (g & (NST - 1)), ((g / NST) & 1) ^ 1);
            issue(&m13, &s13, (uint32_t)k, wy, sy, -1);
          }
        }
      } else g += nt * KA;
      __syncwarp();
      STAMP(lane == 0 && rd == 0, 3);
      int known = 0;                                     // experts whose L1 is there
      for (int e = 0; e < n; e++) {
        int blocks = 0;
#pragma unroll
        for (int i = 0; i < 2; i++)
          if (sh.s[i].t >= 0) blocks += sh.s[i].hi(e) - sh.s[i].lo(e);
        if (blocks == 0) continue;
        if (e >= known) {                                // up to 32 experts' counters at once
          const unsigned long long t0 = gtime();
          for (;;) {
            const int x = e + lane;
            const uint32_t ok = __ballot_sync(0xFFFFFFFFu, x >= n || ld_acq(done + e0 + x) == 2u * TA);
            const int k = ok == 0xFFFFFFFFu ? 32 : __ffs(~ok) - 1;
            if (k > 0) {
              known = e + k;
              break;
            }
            if (lane == 0 && gtime() - t0 > 1000000000ull) asm volatile("trap;");
          }
          fence_async_global();
        }
        const int row = sm.row[e0 + e];
        // lane t: row t's scale for this expert's L1 codes
        float w = 0.f;
        if (lane < T) {
#pragma unroll 4
          for (int k = 0; k < KP; k++)
            if (sm.pk[lane * KP + k] == row) w = sm.pw[lane * KP + k];
        }
        const uint32_t sw = (scale_of(w) + E0) * 0x01010101u;
#pragma unroll 1
        for (int i = 0; i < 2; i++) {
          const Seg q = sm.sh[rd].s[i];
          if (q.t < 0) continue;
          const uint32_t wy = (uint32_t)(row * TB + q.t) * 256u + rank * 128u;
          const uint32_t sy = ((uint32_t)(row * TB + q.t) * 2u + rank) * (4u * KB);
          const int k1 = q.hi(e);
          for (int k = q.lo(e); k < k1; k++, g++) {
            const int s = g & (NST - 1);
            if (lane == 0) mb_wait(sm.empty + s, ((g / NST) & 1) ^ 1);
            __syncwarp();
            if (lane < N) sm.sfh[s][lane * 4] = sw;
#ifndef NOFENCE
            fence_async();
#endif
            __syncwarp();
            if (elect()) issue(&m2, &s2, (uint32_t)k, wy, sy, ((e0 + e) * KB + k) * TT);
          }
        }
      }
    }
    STAMP(lane == 0, 4);
  } else if (wid == 1) {                                 // ---------------------------------------- the tensor cores
    if (lead && elect()) {
      const cute::UMMA::InstrDescriptorBlockScaled id0 =
          cute::UMMA::make_instr_desc_block_scaled<cutlass::detail::float_e2m1_unpacksmem_t, cutlass::float_e4m3_t, float,
                                                   cutlass::float_ue8m0_t, 256, N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
      const uint32_t aw = su(sm.w), ax = su(sm.x), ah = su(sm.h), asw = su(sm.sfw), ash = su(sm.sfh);
      int g = 0, ta = 0, u = 0;                          // stages, L1 tiles, the parity of the uses of the sums 2 and 3
      mb_wait(&sm.xfull, 0);                             // the rows are there, in both CTAs
      tm_after_sync();
#pragma unroll 1
      for (int k = 0; k < KA; k++) tm_cp<false>(tm + C_X + 4 * k, sf_desc(su(sm.sfx[k * TT])));
      // a stage's four instructions (32 columns each)
      auto block = [&](uint32_t col, uint32_t b, uint32_t sfb, bool first) {
        const int s = g & (NST - 1);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          cute::UMMA::InstrDescriptorBlockScaled id = id0;
          id.a_sf_id_ = k;
          id.b_sf_id_ = k;
          tm_mma(col, op_desc(aw + s * 16384u + 32u * k), op_desc(b + 32u * k), (uint32_t)id, tm + C_W, sfb, (uint32_t)(!first || k > 0));
        }
        tm_commit(sm.empty + s);
      };
      auto stage = [&]() {                               // the next stage is there: its weights' scales
        const int s = g & (NST - 1);
        mb_wait(sm.full + s, (g / NST) & 1);
        tm_after_sync();
        tm_cp<true>(tm + C_W, sf_desc(asw + s * 512u));
      };
#pragma unroll 1
      for (int rd = 0; rd < 2; rd++) {
        const int n = sm.sh[rd].n, nt = sm.sh[rd].tiles();
        if (n == 0) continue;
        for (int i = 0; i < nt; i++, ta++) {
          const int m = ta & 1;
          mb_wait(sm.tempty + m, ((ta >> 1) & 1) ^ 1);
          tm_after_sync();
          for (int k = 0; k < KA; k++, g++) {
            stage();
            STAMP(g == 0, 5);
            block(tm + m * N, ax + k * (HR * 128u), tm + C_X + 4 * k, k == 0);
          }
          tm_commit(sm.tfull + m);
        }
#pragma unroll 1
        for (int i = 0; i < 2; i++)
          if (sm.sh[rd].s[i].t >= 0) mb_wait(sm.tempty + 2 + i, ((u >> i) & 1) ^ 1);
        tm_after_sync();
        int begun = 0;
        for (int e = 0; e < n; e++) {
#pragma unroll 1
          for (int i = 0; i < 2; i++) {
            const Seg q = sm.sh[rd].s[i];
            if (q.t < 0) continue;
            const int k1 = q.hi(e);
            for (int k = q.lo(e); k < k1; k++, g++) {
              const int s = g & (NST - 1);
              stage();
              tm_cp<false>(tm + C_H, sf_desc(ash + s * 512u));
              block(tm + (2 + i) * N, ah + s * (HR * 128u), tm + C_H, ((begun >> i) & 1) == 0);
              begun |= 1 << i;
            }
          }
        }
#pragma unroll 1
        for (int i = 0; i < 2; i++)
          if (sm.sh[rd].s[i].t >= 0) {
            tm_commit(sm.tfull + 2 + i);
            u ^= 1 << i;
          }
      }
      STAMP(true, 6);
    }
  } else if (wid < 6) {                                  // ---------------------------------------- the sums
    const int w = wid & 3, i = w * 32 + lane;            // (the warps of quarter w read tensor memory's rows 32 w ..)
    // the parts of this pair's output tiles: how many pairs have one, and which is this pair's (round 0's, then round 1's;
    // thread i looks at pair i's share)
#pragma unroll 1
    for (int r = 0; r < 2; r++) {
      const int n = sm.sh[r].n, L = KB * n;
      if (n == 0) continue;
      const Deal d(n);
      const int p0 = i < NP ? d.start(i) : 0, p1 = i < NP ? d.start(i + 1) : 0;
#pragma unroll 1
      for (int z = 0; z < 4; z++) {
        const int t = sm.sh[z >> 1].n > 0 ? sm.sh[z >> 1].s[z & 1].t : -1;
        if (t < 0) continue;
        const bool in = p0 < p1 && p0 < (t + 1) * L && p1 > t * L;
        const uint32_t all = __ballot_sync(0xFFFFFFFFu, in), low = __ballot_sync(0xFFFFFFFFu, in && (r < z >> 1 || (r == z >> 1 && i < c)));
        if (lane == 0) {
          atomicAdd(&sm.pc[z][0], __popc(low));
          atomicAdd(&sm.pc[z][1], __popc(all));
        }
      }
    }
    sync_sums();
    int ta = 0, u = 0;
#pragma unroll 1
    for (int rd = 0; rd < 2; rd++) {
      const int e0 = rd ? nr : 0, nt = sm.sh[rd].tiles();
      if (sm.sh[rd].n == 0) continue;
      for (int q = 0; q < nt; q++, ta++) {               // L1
        const int tile = sm.sh[rd].tile(c, q), e = tile / TA, j = tile - e * TA, row = sm.row[e0 + e], m = ta & 1;
        // what a row's values are multiplied with: its routing weight over its codes' scale, 0 if it is not routed here
        if (i < TT) sm.mult[i] = 0.f;
        sync_sums();
#pragma unroll
        for (int p = i; p < MAXP; p += 128)
          if (p < T * KP && sm.pk[p] == row) sm.mult[p >> 4] = sm.pw[p] * __uint_as_float((254u - scale_of(sm.pw[p])) << 23);
        sync_sums();
        mb_wait(sm.tfull + m, (ta >> 1) & 1);
        tm_after_sync();
        uint32_t v[G][8];
#pragma unroll
        for (int t = 0; t < G; t++) {
          tm_ld4(tm + m * N + 8 * t, v[t]);
          tm_ld4((tm + m * N + 8 * t) | 0x00100000u, v[t] + 4);
        }
        tm_wait_ld();
        tm_before_sync();
        __syncwarp();
        if (lane == 0) mb_arrive_lead(sm.tempty + m);
        const int r8 = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
        for (int t = 0; t < G; t++) {
          const float m0 = sm.mult[8 * t + t2], m1 = sm.mult[8 * t + t2 + 1];
#pragma unroll
          for (int b = 0; b < 2; b++) {
            float f[4];
#pragma unroll
            for (int z = 0; z < 4; z++) f[z] = bf_round(__uint_as_float(v[t][4 * b + z]));
            const uint32_t cc = e4m3x2(situ(f[0], f[2]) * m0, situ(f[1], f[3]) * m1);
            sm.eb[w][8 * t + t2][8 * b + r8] = (uint8_t)cc;
            sm.eb[w][8 * t + t2 + 1][8 * b + r8] = (uint8_t)(cc >> 8);
          }
        }
        __syncwarp();
        if (lane < TT) {
          const int t8 = lane & 7;
          uint8_t *o = a.h + (((size_t)(e0 + e) * KB + j) * TT + lane) * 128 + (((4 * rank + w) ^ t8) << 4);
          *(uint4 *)o = *(const uint4 *)sm.eb[w][lane];
        }
        sync_sums();
        if (i == 0) red_add_rel(done + e0 + e, 1u);
      }
      STAMP(i == 0 && rd == 0, 7);
      if (a.trig && i == 0) pdl_launch();
#pragma unroll 1
      for (int q = 0; q < 2; q++) {                      // L2
        const int ot = sm.sh[rd].s[q].t;
        if (ot < 0) continue;
        mb_wait(sm.tfull + 2 + q, (u >> q) & 1);
        u ^= 1 << q;
        tm_after_sync();
        uint32_t v[TT];
#pragma unroll
        for (int t = 0; t < TT; t += 8) tm_ld8(tm + (2 + q) * N + t, v + t);
        tm_wait_ld();
        tm_before_sync();
        __syncwarp();
        if (lane == 0) mb_arrive_lead(sm.tempty + 2 + q);
        STAMP(i == 0, 8);
        // (for whoever adds the tile up: three rows' sums and the call's mark in 16 bytes that are written at once)
        uint4 *const po = a.part + (size_t)(((2 * ot + rank) * PARTS + sm.pc[2 * rd + q][0]) * 128 + i) * ENT;
#pragma unroll
        for (int t = 0; t < TT; t += 3)
          if (t < T) st16(po + t / 3, make_uint4(v[t], t + 1 < TT ? v[t + 1] : 0u, t + 2 < TT ? v[t + 2] : 0u, mark));
      }
    }
    // an output tile is added up by the pair that has its second part: all its parts, in their order, as they come
#pragma unroll 1
    for (int z = sm.sh[0].n > 0 ? 0 : 2, ze = z + 2; z < ze; z++) {
      if (sm.sh[z >> 1].n == 0 || sm.sh[z >> 1].s[z & 1].t < 0 || sm.pc[z][0] != 1) continue;
      const int o = 2 * sm.sh[z >> 1].s[z & 1].t + rank, np = sm.pc[z][1];
      const uint4 *const po = a.part + ((size_t)o * PARTS * 128 + i) * ENT;
      float y[ENT * 3];
#pragma unroll
      for (int t = 0; t < ENT * 3; t++) y[t] = 0.f;
      constexpr int PB = TT <= 8 ? 4 : 2;
#pragma unroll 1
      for (int p0 = 0; p0 < np; p0 += PB) {
        uint4 v[PB][ENT];
#pragma unroll
        for (int p = 0; p < PB; p++)
#pragma unroll
          for (int k = 0; k < ENT; k++) {
            v[p][k] = make_uint4(0u, 0u, 0u, mark);
            if (p0 + p < np && 3 * k < T) v[p][k] = ld16(po + (size_t)(p0 + p) * 128 * ENT + k);
          }
#pragma unroll
        for (int p = 0; p < PB; p++)
#pragma unroll
          for (int k = 0; k < ENT; k++) {
#pragma unroll 1
            for (uint32_t x = 0; v[p][k].w != mark; x++) {
              v[p][k] = ld16(po + (size_t)(p0 + p) * 128 * ENT + k);
              if (x > 1u << 24) asm volatile("trap;");
            }
            y[3 * k] += __uint_as_float(v[p][k].x);
            y[3 * k + 1] += __uint_as_float(v[p][k].y);
            y[3 * k + 2] += __uint_as_float(v[p][k].z);
          }
      }
#pragma unroll
      for (int t = 0; t < TT; t++)
        if (t < T) {
          const __nv_bfloat16 b = __float2bfloat16_rn(y[t]);
          a.y[t * a.ldy + o * 128 + i] = *(const uint16_t *)&b;
        }
      STAMP(i == 0, 9);
      if (i == 0) red_add64(a.calls, 1ull);
    }
  }
  __syncthreads();
  if (nr + ns == 0 && blockIdx.x < 2 * TB && tid < 128) {  // (no pick is this station's)
#pragma unroll 1
    for (int t = 0; t < T; t++) a.y[t * a.ldy + blockIdx.x * 128 + tid] = 0;
    if (tid == 0) red_add64(a.calls, 1ull);
  }
  cluster_sync();
  if (wid == 1) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tm), "r"(COLS));
  STAMP(tid == 0, 10);
#undef STAMP
}

// (the unit's stand-in for the stager: after ns, the word and the time)
__global__ void __launch_bounds__(32) k_word(unsigned long long *word, unsigned long long value, unsigned long long ns, unsigned long long *t) {
  if (threadIdx.x) return;
  const unsigned long long t0 = gtime();
  while (gtime() - t0 < ns) {}
  *t = gtime();
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(word), "l"(value) : "memory");
}

template <int TT>
int launch(cudaStream_t st, const Args *a, const CUtensorMap *m, int pdl) {
  const int smem = (int)sizeof(Sm<TT>);
  cudaError_t e = cudaFuncSetAttribute(k_decmoe<TT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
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
  return (int)cudaLaunchKernelEx(&cfg, k_decmoe<TT>, *a, m[0], m[1], m[2], m[3], m[4]);
}

}  // namespace decmoe

using namespace decmoe;

extern "C" {

int decmoe_args_size(void) { return (int)sizeof(Args); }
int decmoe_smem(int tt) { return (int)(tt <= 8 ? sizeof(Sm<8>) : sizeof(Sm<24>)); }
int decmoe_pairs(void) { return NP; }

// bytes of the scratch buffers for calls of up to tt rows: 0 h, 1 part, 2 done, 3 calls (the last three 0 at first)
long long decmoe_scratch(int which, int tt) {
  const long long e = (long long)tt * KP;
  return which == 0 ? (e * KB * tt + 64) * 128 : which == 1 ? 2ll * TB * PARTS * 128 * ((tt + 2) / 3) * 16 : which == 2 ? 2 * e * 4 : 8;
}

// a layer's four tensor maps (128 bytes each): w13's and w2's FP4 codes [rows][6144][1792 B], [rows][3584][1536 B] and
// their 6-bit scale codes [rows][48][28][4][96 B], [rows][28][24][4][96 B]
int decmoe_maps(void *out, const void *w13, const void *s13, const void *w2, const void *s2, int rows) {
  CUtensorMap *m = (CUtensorMap *)out;
  const int FP4 = CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, SIX = CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B;
  int rc = map_of(m, FP4, w13, 128 * KA, (cuuint64_t)rows * TA * 256, 64 * KA, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!rc) rc = map_of(m + 1, SIX, s13, 128, (cuuint64_t)rows * TA * 2 * KA * 4, 96, 128, 4, CU_TENSOR_MAP_SWIZZLE_NONE);
  if (!rc) rc = map_of(m + 2, FP4, w2, 128 * KB, (cuuint64_t)rows * TB * 256, 64 * KB, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!rc) rc = map_of(m + 3, SIX, s2, 128, (cuuint64_t)rows * TB * 2 * KB * 4, 96, 128, 4, CU_TENSOR_MAP_SWIZZLE_NONE);
  return rc;
}
// the map of the scratch h for calls of up to tt rows
int decmoe_map_h(void *out, const void *h, int tt) {
  return map_of((CUtensorMap *)out, CU_TENSOR_MAP_DATA_TYPE_UINT8, h, 128, (cuuint64_t)tt * KP * KB * tt + 64, 128, 128, tt <= 8 ? 8 : 16,
                CU_TENSOR_MAP_SWIZZLE_NONE);
}

// maps: the layer's four and h's
int decmoe_launch(void *stream, const void *args, const void *maps, int pdl) {
  const Args *a = (const Args *)args;
  if (a->T < 1 || a->T > 24 || a->shared < 0 || a->shared >= ROWS || (a->shared & 31)) return -1;
  alignas(64) CUtensorMap m[5];
  for (int i = 0; i < 5; i++) m[i] = ((const CUtensorMap *)maps)[i];
  return a->T <= 8 ? launch<8>((cudaStream_t)stream, a, m, pdl) : launch<24>((cudaStream_t)stream, a, m, pdl);
}

// the share of an SM's memory (%) the kernels ask to have as shared memory
int decmoe_carveout(int pct) {
  cudaError_t e = cudaFuncSetAttribute(k_decmoe<8>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_decmoe<24>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  return (int)e;
}

int decmoe_word(void *stream, void *word, unsigned long long value, unsigned long long ns, void *t) {
  k_word<<<1, 32, 0, (cudaStream_t)stream>>>((unsigned long long *)word, value, ns, (unsigned long long *)t);
  return (int)cudaGetLastError();
}

// for the CPU test: pair c's share of n experts (more < 0: the kernel's): [tiles of L1 .., then for each segment t, lo(e),
// hi(e) per expert]
int decmoe_deal(int n, int more, int c, int *tiles, int *seg) {
  Share h;
  h.set(more < 0 ? Deal(n) : Deal(n, more), c);
  for (int i = 0; i < h.tiles(); i++) tiles[i] = h.tile(c, i);
  for (int i = 0; i < 2; i++) {
    seg[i * (1 + 2 * n)] = h.s[i].t;
    for (int e = 0; e < n; e++) {
      seg[i * (1 + 2 * n) + 1 + 2 * e] = h.s[i].lo(e);
      seg[i * (1 + 2 * n) + 2 + 2 * e] = h.s[i].hi(e);
    }
  }
  return h.tiles();
}

}  // extern "C"
