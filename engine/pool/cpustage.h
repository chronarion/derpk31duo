// derpk31pro Grace pool: the kernel that computes 2-bit expert records (formats hi2-k1 and hi2-k2) where they lie, on
// the Neoverse V2 cores. Header-only core, shared by the pool (cpustage.cpp) and the tests (cpustage_test.cpp).
//
// A job: P records (picks), T rows; for each record e and each row t that uses it (routing weight w[e][t] != 0)
//     gate, up = x[t] . W13_e^T        (int8 x with a power-of-two scale per 32 inputs; 2-bit weights, block scales)
//     a        = SiTU(bf16(gate), bf16(up)) * w[e][t]
//     y_e[t]   = bf16( int8(a) . W2_e^T )
//     out[t]   = sum over e of y_e[t]  (float32, record order)
// The record is read in place (the layer's pinned bank): weights in MegaMoE's kernel layout as build_store.py wrote
// them (w13 rows interleave gate / up by 8; one scale byte per 32 inputs in the UTCCP row order). A hi2-k2 record has
// the same code bytes and its block scales packed (cpustage_k2.h): the kernel builds the same 4-byte scale words from
// them in place, or from a copy unpacked into the hi2-k1 layout (Job::fmt, Job::k1s); the results keep their bits.
//
// Arithmetic (fixed, so that a scalar reference can match it bit for bit; cpustage_test.cpp holds that reference):
//   weights      code pair c -> 1, 4, -1, -4 (the staged nibble (c << 2) | 3 = 1.5, 6, -1.5, -6), times the block
//                scale 1.5 * 2^(sb - 127) (sb = the record's scale byte; 0 = an empty block, above 254 read as 254)
//   activations  int8 q and one exponent e per 32 inputs: v ~ q * 2^e (the rule below the includes); the GB300 kernel
//                quantizes x, this kernel the intermediate
//   a dot        per (weight row, row, 32-block) the exact integer D = sum c * q (SMMLA: a 2 x 2 block of two weight
//                rows x two rows at once), then acc = fma(float(D), sw * sx, acc) over the blocks in ascending order,
//                float32. Both products are exact (powers of two times 1.5 and |D| <= 16,256), so the result does
//                not depend on fused or separate multiply-add
//   SiTU         MegaMoE's form (sigmoid = 1 / (1 + exp(-v)), tanh(v) = 2 sigmoid(2 v) - 1) with IEEE division and
//                the single-precision exp below instead of the GPU's approximate ones
//   rounding     gate, up and each record's output rounded to bfloat16 (nearest even) as MegaMoE does
//
// Build: g++ -O3 -mcpu=neoverse-v2 -std=c++17 -ffp-contract=off ... (needs dotprod; i8mm unless -DCPUSTAGE_NO_I8MM)
#pragma once
#if defined(__aarch64__)
#include <arm_neon.h>
#else
#include "neon_emu.h"      // tests on other hosts only: the same intrinsics as scalar code (build.sh emu)
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The segment (kept byte for byte; its one static_assert compares two enums, which C++ warns about).
// What it leaves implicit, as this pool and the GB300's send read it:
//   activation slot s (CPUSEG2_OFF_X + s * CPUSEG2_X_STRIDE): int8 [CPUSEG_MAXT][CPUSEG_H] row-planar rows at +0, then
//   uint8 [CPUSEG_MAXT][CPUSEG_KB] exponent bytes at +CPUSEG_MAXT * CPUSEG_H (28,672); result slot s: float32
//   [T][CPUSEG_H] (rows no pick uses are 0); done line s: u64 tag, u64 status (CPUSEG_ST_ERROR = refused);
//   state block: u64 words written by the pool (+0 running, see cpustage.cpp for the rest).
// Quantized activations: block b of a row = inputs 32 b .. 32 b + 31; amax = their largest
// magnitude; e = ((float_bits(amax) + 0x1FFFF) >> 23) - 133 clamped to [e_min, 120] (the smallest e with
// amax * 2^-e <= 127); q[k] = round-to-nearest-even(v[k] * 2^-e) clamped to [-127, 127]; exponent byte e + 128.
// Row-planar order: input k = 32 b + 4 i + p (p = 0..3, i = 0..7) is byte 32 b + 8 p + i of the row (cpuseg_planar).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wenum-compare"
#include "cpustage_seg2.h"
#pragma GCC diagnostic pop
#include "cpustage_sparse.h"      // sparse jobs: masks and the gate-first rule (optional; all zero = a full job)
#include "cpustage_k2.h"          // hi2-k2 records: packed block scales

namespace cpustage {

constexpr int H = 3584;                  // latent: K of linear 1, rows of linear 2
constexpr int I = 3072;                  // intermediate: gate / up rows of linear 1, K of linear 2
constexpr int R1 = 2 * I, R2 = H;        // weight rows of w13 (kernel layout) and w2
constexpr int KB1 = H / 32, KB2 = I / 32;   // 32-wide K-blocks: 112, 96
constexpr int RB1 = H / 4, RB2 = I / 4;     // code bytes per weight row: 896, 768
constexpr long long C13 = (long long)R1 * RB1;            // 5,505,024
constexpr long long C2 = (long long)R2 * RB2;             // 2,752,512
constexpr long long S13 = (long long)(KB1 / 4) * R1 * 4;  //   688,128
constexpr long long S2 = (long long)(KB2 / 4) * R2 * 4;   //   344,064
constexpr long long REC_BYTES = C13 + C2 + S13 + S2;
static_assert(REC_BYTES == 9289728, "hi2-k1 record size");
// hi2-k2 (cpustage_k2.h): the same code bytes, then the packed scales of w13 and w2, one status word per 128-row tile,
// zeros up to a whole 4 KiB block.
constexpr int K2_UNIT13 = k2_unit_bytes(KB1 / 4), K2_UNIT2 = k2_unit_bytes(KB2 / 4);       // 14,912 and 12,864
constexpr long long K2_P13 = (long long)(R1 / K2_UNIT_ROWS) * K2_UNIT13;                   // 178,944
constexpr long long K2_P2 = (long long)(R2 / K2_UNIT_ROWS) * K2_UNIT2;                     //  90,048
constexpr int K2_TILES13 = R1 / K2_TILE_ROWS, K2_TILES2 = R2 / K2_TILE_ROWS, K2_TILES = K2_TILES13 + K2_TILES2;   // 76
constexpr long long K2_STATUS = C13 + C2 + K2_P13 + K2_P2;                                 // offset of the status words
constexpr long long REC_BYTES_K2 = (K2_STATUS + 4 * K2_TILES + 4095) / 4096 * 4096;
static_assert(REC_BYTES_K2 == 8527872, "hi2-k2 record size");
static_assert(R1 % K2_UNIT_ROWS == 0 && R2 % K2_UNIT_ROWS == 0, "scale rows are whole units");
constexpr int FMT_K1 = 0, FMT_K2 = 1;
static_assert(H == CPUSEG_H && KB1 == CPUSEG_KB, "segment constants");
static_assert(KB1 % 4 == 0 && KB2 % 4 == 0, "scale words hold four K-blocks");
constexpr int MAXT = CPUSEG_MAXT, MAXPAIR = CPUSEG_MAXT / 2, PMAX = CPUSEG2_PMAX, NSLOT = CPUSEG2_NSLOT;
constexpr int L1_BLOCKS = R1 / 64;       // 96 units of linear 1: 64 weight rows = 32 neurons = one K-block of linear 2
constexpr int L2_PAIRS = R2 / 2;         // 1792 row pairs of linear 2
constexpr int MASK_WORDS = CPUJOB_MASK_WORDS, UMASK_WORDS = CPUJOB_UMASK_WORDS;   // sparse jobs (cpustage_sparse.h)
static_assert(MASK_WORDS == L1_BLOCKS && 32 * MASK_WORDS == I && 32 * UMASK_WORDS == L1_BLOCKS, "mask geometry");

// The slots of the segment (cpustage_seg2.h): job header, activation rows and their exponent bytes, result rows, done
// line (u64 tag, u64 status).
constexpr size_t X_OFF_E = (size_t)MAXT * H;   // exponent bytes after the int8 rows inside an activation slot
static_assert(X_OFF_E + (size_t)MAXT * KB1 == CPUSEG2_X_BYTES, "activation slot layout");
static inline uint8_t* seg_job(uint8_t* seg, int s) { return seg + CPUSEG2_OFF_JOB + (size_t)s * CPUSEG2_JOB_BYTES; }
static inline uint8_t* seg_xq(uint8_t* seg, int s) { return seg + CPUSEG2_OFF_X + (size_t)s * CPUSEG2_X_STRIDE; }
static inline uint8_t* seg_xe(uint8_t* seg, int s) { return seg_xq(seg, s) + X_OFF_E; }
static inline uint8_t* seg_res(uint8_t* seg, int s) { return seg + CPUSEG2_OFF_RES + (size_t)s * CPUSEG2_RES_BYTES; }
static inline uint8_t* seg_done(uint8_t* seg, int s) { return seg + CPUSEG2_OFF_DONE + 128 * (size_t)s; }

// One linear of a record.
struct Lin {
  const uint8_t* codes;    // [rows][kb * 8]: 2 bits per weight, k ascending from bit 0 of each byte
  const uint8_t* scales;   // [kb / 4][rows, scale-row order][4]: byte j of a word = K-block 4 q + j (null with k2)
  int rows, kb, rowbytes;
  const uint8_t* k2 = nullptr;   // a hi2-k2 record read in place: the tensor's packed scale section (cpustage_k2.h)
  int unit = 0;                  //   and the bytes of one of its units
};
static inline Lin lin1(const uint8_t* rec) { return Lin{rec, rec + C13 + C2, R1, KB1, RB1}; }
static inline Lin lin2(const uint8_t* rec) { return Lin{rec + C13, rec + C13 + C2 + S13, R2, KB2, RB2}; }
// The same for a hi2-k2 record: its packed scales in place, or (k1s != null) their copy in the hi2-k1 layout
// (S13 + S2 bytes: k2_unpack_record).
static inline Lin lin1_k2(const uint8_t* rec, const uint8_t* k1s = nullptr) {
  if (k1s != nullptr) return Lin{rec, k1s, R1, KB1, RB1};
  return Lin{rec, nullptr, R1, KB1, RB1, rec + C13 + C2, K2_UNIT13};
}
static inline Lin lin2_k2(const uint8_t* rec, const uint8_t* k1s = nullptr) {
  if (k1s != nullptr) return Lin{rec + C13, k1s + S13, R2, KB2, RB2};
  return Lin{rec + C13, nullptr, R2, KB2, RB2, rec + C13 + C2 + K2_P13, K2_UNIT2};
}
// Tile i (0 .. K2_TILES - 1: w13's 48, then w2's 28) of a hi2-k2 record's scales into dst (S13 + S2 bytes, the
// hi2-k1 layout). Tiles write disjoint bytes: threads may share a record.
static inline void k2_unpack_record_tile(const uint8_t* rec, int i, uint8_t* dst) {
  if (i < K2_TILES13) k2_unpack_tile(rec + C13 + C2, K2_UNIT13, KB1 / 4, R1, i, dst);
  else k2_unpack_tile(rec + C13 + C2 + K2_P13, K2_UNIT2, KB2 / 4, R2, i - K2_TILES13, dst + S13);
}
static inline void k2_unpack_record(const uint8_t* rec, uint8_t* dst) {
  for (int i = 0; i < K2_TILES; ++i) k2_unpack_record_tile(rec, i, dst);
}
// A hi2-k1 record -> the hi2-k2 record (REC_BYTES_K2 bytes at dst). Returns the exceptions that did not fit (0 = the
// record is exact; otherwise its status words say where and it must not be used). Scalar: tests and the bench.
static inline long k2_encode_record(const uint8_t* k1, uint8_t* dst) {
  std::memset(dst, 0, (size_t)REC_BYTES_K2);
  std::memcpy(dst, k1, (size_t)(C13 + C2));
  uint32_t st[K2_TILES];
  long over = k2_encode_tensor(k1 + C13 + C2, KB1 / 4, R1, dst + C13 + C2, st);
  over += k2_encode_tensor(k1 + C13 + C2 + S13, KB2 / 4, R2, dst + C13 + C2 + K2_P13, st + K2_TILES13);
  std::memcpy(dst + K2_STATUS, st, sizeof(st));
  return over;
}
// The sum of a hi2-k2 record's status words (0 = usable).
static inline long k2_status(const uint8_t* rec) {
  long n = 0;
  for (int i = 0; i < K2_TILES; ++i) {
    uint32_t v;
    std::memcpy(&v, rec + K2_STATUS + 4 * i, 4);
    n += (long)v;
  }
  return n;
}

// Scale-tensor row of weight row r (the kernel layout's order; vLLM DeepGemmMegaMoEExperts._kernel_layout_shard).
static inline int scale_row(int r) { return 128 * (r / 128) + 4 * (r % 32) + (r % 128) / 32; }

static inline float f32_from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t bits_from_f32(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// Weight block scale 1.5 * 2^(sb - 127); sb 0 = an empty block (0).
static inline float wscale(uint32_t sb) {
  if (sb == 0) return 0.0f;
  if (sb > 254) sb = 254;
  return f32_from_bits((sb << 23) | 0x00400000u);
}
// Activation block scale 2^e from the stored exponent byte e + 128.
static inline float xscale(uint32_t eb) { return f32_from_bits(((eb - 1u) & 0xFFu) << 23); }
// Block exponent of a magnitude: the smallest e with amax * 2^-e <= 127, clamped to [emin, 120].
static inline int qexp(float amax, int emin) {
  const int e = (int)((bits_from_f32(amax) + 0x1FFFFu) >> 23) - 133;
  return e < emin ? emin : (e > 120 ? 120 : e);
}

// ---------------------------------------------------------------------------------------------------------------
// float32 pieces (NEON). The scalar twins in cpustage_test.cpp use the same operations in the same order.
// ---------------------------------------------------------------------------------------------------------------
static inline float32x4_t round_bf16(float32x4_t v) {            // nearest even, the result as float32
  uint32x4_t u = vreinterpretq_u32_f32(v);
  const uint32x4_t odd = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
  u = vaddq_u32(u, vaddq_u32(odd, vdupq_n_u32(0x7FFFu)));
  return vreinterpretq_f32_u32(vandq_u32(u, vdupq_n_u32(0xFFFF0000u)));
}

// exp for |x| <= 87 (clamped): n = rint(x log2 e), r = x - n ln 2 (two fused steps), a degree-5 polynomial (Cephes'
// coefficients) by fused Horner, scaled by 2^n. About 1 ulp.
static inline float32x4_t exp_ps(float32x4_t x) {
  x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(87.0f));
  const float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
  float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
  r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
  float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
  p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
  const float32x4_t r2 = vmulq_f32(r, r);
  float32x4_t y = vfmaq_f32(r, p, r2);
  y = vaddq_f32(y, vdupq_n_f32(1.0f));
  const int32x4_t ni = vcvtq_s32_f32(n);
  const float32x4_t p2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23));
  return vmulq_f32(y, p2);
}

struct Situ {
  float alpha, beta, inv_alpha, inv_beta;      // inv = 1.0f / x (float32 division), as MegaMoE's constants
};
static inline Situ make_situ(float alpha, float beta) {
  Situ s;
  s.alpha = alpha; s.beta = beta;
  s.inv_alpha = 1.0f / alpha;
  s.inv_beta = beta > 0.0f ? 1.0f / beta : 0.0f;
  return s;
}

// alpha tanh(g / alpha) sigmoid(g) * beta tanh(u / beta)   (beta 0: * u), in MegaMoE's order of operations.
static inline float32x4_t situ_ps(float32x4_t g, float32x4_t u, const Situ& s) {
  const float32x4_t one = vdupq_n_f32(1.0f), two = vdupq_n_f32(2.0f), m2 = vdupq_n_f32(-2.0f);
  const float32x4_t sig = vdivq_f32(one, vaddq_f32(one, exp_ps(vnegq_f32(g))));
  const float32x4_t eg = exp_ps(vmulq_f32(m2, vmulq_n_f32(g, s.inv_alpha)));
  const float32x4_t th = vsubq_f32(vmulq_f32(two, vdivq_f32(one, vaddq_f32(one, eg))), one);
  const float32x4_t gated = vmulq_f32(vmulq_n_f32(th, s.alpha), sig);
  if (s.beta > 0.0f) {
    const float32x4_t eu = exp_ps(vmulq_f32(m2, vmulq_n_f32(u, s.inv_beta)));
    const float32x4_t tu = vsubq_f32(vmulq_f32(two, vdivq_f32(one, vaddq_f32(one, eu))), one);
    u = vmulq_n_f32(tu, s.beta);
  }
  return vmulq_f32(gated, u);
}

// SiTU in two steps, for sparse jobs that rank neurons by the gate factor before they compute up:
// situ_ps(g, u) = situ_up_ps(situ_gate_ps(g), u), the same operations in the same order.
static inline float32x4_t situ_gate_ps(float32x4_t g, const Situ& s) {       // alpha tanh(g / alpha) sigmoid(g)
  const float32x4_t one = vdupq_n_f32(1.0f), two = vdupq_n_f32(2.0f), m2 = vdupq_n_f32(-2.0f);
  const float32x4_t sig = vdivq_f32(one, vaddq_f32(one, exp_ps(vnegq_f32(g))));
  const float32x4_t eg = exp_ps(vmulq_f32(m2, vmulq_n_f32(g, s.inv_alpha)));
  const float32x4_t th = vsubq_f32(vmulq_f32(two, vdivq_f32(one, vaddq_f32(one, eg))), one);
  return vmulq_f32(vmulq_n_f32(th, s.alpha), sig);
}
static inline float32x4_t situ_up_ps(float32x4_t gated, float32x4_t u, const Situ& s) {
  if (s.beta > 0.0f) {
    const float32x4_t one = vdupq_n_f32(1.0f), two = vdupq_n_f32(2.0f), m2 = vdupq_n_f32(-2.0f);
    const float32x4_t eu = exp_ps(vmulq_f32(m2, vmulq_n_f32(u, s.inv_beta)));
    const float32x4_t tu = vsubq_f32(vmulq_f32(two, vdivq_f32(one, vaddq_f32(one, eu))), one);
    u = vmulq_n_f32(tu, s.beta);
  }
  return vmulq_f32(gated, u);
}

// ---------------------------------------------------------------------------------------------------------------
// The integer core.
// ---------------------------------------------------------------------------------------------------------------
// r[2 i + j] += sum over k < 8 of a[8 i + k] * b[8 j + k]: two weight rows (a) x two rows (b), 8 inputs.
#if defined(__ARM_FEATURE_MATMUL_INT8) && !defined(CPUSTAGE_NO_I8MM)
static inline int32x4_t mmla(int32x4_t r, int8x16_t a, int8x16_t b) { return vmmlaq_s32(r, a, b); }
#else
static inline int32x4_t mmla(int32x4_t r, int8x16_t a, int8x16_t b) {      // the same block from two SDOTs
  static const uint8_t perm[16] = {0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7};
  const int32x4_t z = vdupq_n_s32(0);
  const int32x4_t d = vdotq_s32(z, a, b);                       // [a0l.b0l, a0h.b0h, a1l.b1l, a1h.b1h]
  const int32x4_t e = vdotq_s32(z, a, vextq_s8(b, b, 8));       // [a0l.b1l, a0h.b1h, a1l.b0l, a1h.b0h]
  const int32x4_t s = vpaddq_s32(d, e);                         // [a0.b0, a1.b1, a0.b1, a1.b0]
  return vaddq_s32(r, vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(s), vld1q_u8(perm))));
}
#endif

// Code values by nibble: a record byte holds four pairs c0..c3 from bit 0 (weights k = 4 i + 0..3); its low nibble is
// c0 | c1 << 2, its high nibble c2 | c3 << 2.
alignas(16) static const int8_t TBL_LO[16] = {1, 4, -1, -4, 1, 4, -1, -4, 1, 4, -1, -4, 1, 4, -1, -4};   // low pair
alignas(16) static const int8_t TBL_HI[16] = {1, 1, 1, 1, 4, 4, 4, 4, -1, -1, -1, -1, -4, -4, -4, -4};   // high pair

// 8 code bytes of each of two weight rows (one K-block: 32 weights per row) -> four planes; plane p holds, for
// i = 0..7, the weight of input 4 i + p of row 0 in byte i and of row 1 in byte 8 + i (an SMMLA operand).
static inline void decode_planes(const uint8_t* c0, const uint8_t* c1, int8x16_t& w0, int8x16_t& w1, int8x16_t& w2,
                                 int8x16_t& w3) {
  const int8x16_t tlo = vld1q_s8(TBL_LO), thi = vld1q_s8(TBL_HI);
  const uint8x16_t v = vcombine_u8(vld1_u8(c0), vld1_u8(c1));
  const uint8x16_t lo = vandq_u8(v, vdupq_n_u8(0x0F)), hi = vshrq_n_u8(v, 4);
  w0 = vqtbl1q_s8(tlo, lo); w1 = vqtbl1q_s8(thi, lo); w2 = vqtbl1q_s8(tlo, hi); w3 = vqtbl1q_s8(thi, hi);
}

// The block scales of two weight rows for the four K-blocks of one scale word each: a (row r0), b (row r0 + 1) ->
// sw[j] = {s(a_j), s(a_j), s(b_j), s(b_j)} as float32 (the lane order of an SMMLA result), s = wscale. Built on the
// bytes: the float bits of wscale(sb) are, low byte first, [0, 0, (sb & 1) << 7 | (sb != 0) << 6, sb >> 1] with sb
// clamped to 254 (0 for sb 0), so one table lookup per output vector places them.
alignas(16) static const uint8_t SCALE_IDX[4][16] = {
    {255, 255, 0, 8, 255, 255, 0, 8, 255, 255, 4, 12, 255, 255, 4, 12},
    {255, 255, 1, 9, 255, 255, 1, 9, 255, 255, 5, 13, 255, 255, 5, 13},
    {255, 255, 2, 10, 255, 255, 2, 10, 255, 255, 6, 14, 255, 255, 6, 14},
    {255, 255, 3, 11, 255, 255, 3, 11, 255, 255, 7, 15, 255, 255, 7, 15}};
static inline __attribute__((always_inline)) void scale_vectors(uint32_t a, uint32_t b, float32x4_t* sw) {
  const uint8x8_t v = vcreate_u8((uint64_t)a | ((uint64_t)b << 32));
  const uint8x8_t c = vmin_u8(v, vdup_n_u8(254));
  const uint8x8_t lo = vorr_u8(vshl_n_u8(c, 7), vand_u8(vtst_u8(v, v), vdup_n_u8(0x40)));
  const uint8x16_t t = vcombine_u8(lo, vshr_n_u8(c, 1));
  for (int j = 0; j < 4; ++j) sw[j] = vreinterpretq_f32_u8(vqtbl1q_u8(t, vld1q_u8(SCALE_IDX[j])));
}

// The block scales of weight rows r0 and r0 + 1 as sw[kb][4] (tests; the GEMV builds them inline).
static inline void pair_scales(const Lin& L, int r0, float* sw) {
  const uint8_t* s0 = L.scales + 4 * (size_t)scale_row(r0);
  const uint8_t* s1 = L.scales + 4 * (size_t)scale_row(r0 + 1);
  const size_t sq = (size_t)L.rows * 4;
  for (int q = 0; q < L.kb / 4; ++q) {
    uint32_t a, b;
    if (L.k2 != nullptr) {
      const int sr = scale_row(r0), rr = sr & (K2_UNIT_ROWS - 1);
      const uint8_t* un = L.k2 + (size_t)(sr / K2_UNIT_ROWS) * (size_t)L.unit;
      a = k2_patch(k2_word(un, rr, q), un, rr, q);
      b = k2_patch(k2_word(un, rr + 4, q), un, rr + 4, q);
    } else {
      std::memcpy(&a, s0 + q * sq, 4);
      std::memcpy(&b, s1 + q * sq, 4);
    }
    float32x4_t v[4];
    scale_vectors(a, b, v);
    for (int j = 0; j < 4; ++j) vst1q_f32(sw + 4 * (4 * q + j), v[j]);
  }
}

// Weight rows r0, r0 + 1 (r0 even) of linear L against NP row pairs. xop[p]: [kb][4 planes][16 B] (bytes 0..7 the
// pair's first row, 8..15 its second), xs4[p]: [kb][4] = {sa, sb, sa, sb}. acc[p] = {r0.a, r0.b, r1.a, r1.b}.
// pf: bytes ahead for the software prefetch of the codes (the next row pair of the same thread).
// MASKED (sparse jobs, linear 2): pl = one byte per K-block; bit p set = the block's plane p (its inputs 4 i + p) may
// hold a non-zero input. A plane without its bit is not read (its eight products are zero: the integer sum is the
// same), and a block with no bit at all is skipped: its term would be fma(+0, scale, acc) = acc, so the result keeps
// its bits (acc is never -0: it starts at +0 and every term is added in round-to-nearest).
// K2 (a hi2-k2 record read in place, L.k2): the scale words of the two rows come from the row bases and the 2-bit
// code bytes (weight row r0 + 1 has scale row scale_row(r0) + 4, in the same 128-row tile), with the tile's exception
// entries applied when it has any: the same words as the hi2-k1 record's, so the same result bits.
template <int NP, bool MASKED = false, bool K2 = false>
static inline __attribute__((always_inline)) void gemv_pair(const Lin& L, int r0, int pf, const int8_t* const* xop,
                                                            const float* const* xs4, float32x4_t* acc,
                                                            const uint8_t* pl = nullptr) {
  const uint8_t* c0 = L.codes + (size_t)r0 * (size_t)L.rowbytes;
  const uint8_t* c1 = c0 + L.rowbytes;
  [[maybe_unused]] const uint8_t* s0 = nullptr;
  [[maybe_unused]] const uint8_t* s1 = nullptr;
  [[maybe_unused]] const size_t sq = (size_t)L.rows * 4;
  // K2: the unit of the pair's scale rows, their row in it, its code bytes, the two bases, "the tile has exceptions"
  [[maybe_unused]] const uint8_t* un = nullptr;
  [[maybe_unused]] const uint8_t* kc = nullptr;
  [[maybe_unused]] int rr = 0;
  [[maybe_unused]] uint32_t ba = 0u, bb = 0u;
  [[maybe_unused]] bool exc = false;
  if constexpr (K2) {
    const int sr = scale_row(r0);
    un = L.k2 + (size_t)(sr / K2_UNIT_ROWS) * (size_t)L.unit;
    rr = sr & (K2_UNIT_ROWS - 1);
    ba = (uint32_t)un[rr] * 0x01010101u;
    bb = (uint32_t)un[rr + 4] * 0x01010101u;
    kc = un + K2_HEAD + rr;
    exc = k2_tile_has_exc(un, rr);
  } else {
    s0 = L.scales + 4 * (size_t)scale_row(r0);
    s1 = L.scales + 4 * (size_t)scale_row(r0 + 1);
  }
  float32x4_t a[NP];
  for (int p = 0; p < NP; ++p) a[p] = vdupq_n_f32(0.0f);
  int line = -1;                               // MASKED: the 64 B line of codes prefetched last
  for (int q = 0; q < L.kb / 4; ++q) {
    if constexpr (MASKED) {                    // K-blocks 4 q .. 4 q + 3: nothing to read in any of them
      uint32_t any;
      std::memcpy(&any, pl + 4 * q, 4);
      if (any == 0u) continue;
    }
    uint32_t wa, wb;
    if constexpr (K2) {
      wa = ba + k2_spread(kc[(size_t)q * K2_UNIT_ROWS]);
      wb = bb + k2_spread(kc[(size_t)q * K2_UNIT_ROWS + 4]);
      if (__builtin_expect(exc, 0)) {
        wa = k2_patch(wa, un, rr, q);
        wb = k2_patch(wb, un, rr + 4, q);
      }
    } else {
      std::memcpy(&wa, s0 + q * sq, 4);
      std::memcpy(&wb, s1 + q * sq, 4);
    }
    float32x4_t sw[4];
    scale_vectors(wa, wb, sw);
    for (int j = 0; j < 4; ++j) {
      const int b = 4 * q + j;
      if constexpr (MASKED) {
        const uint32_t pb = pl[b];
        if (pb == 0u) continue;
        if ((b >> 3) != line) {
          line = b >> 3;
          __builtin_prefetch(c0 + 64 * line + pf, 0, 3);
          __builtin_prefetch(c1 + 64 * line + pf, 0, 3);
        }
        // decode_planes, the planes in use only
        const int8x16_t tlo = vld1q_s8(TBL_LO), thi = vld1q_s8(TBL_HI);
        const uint8x16_t v = vcombine_u8(vld1_u8(c0 + 8 * b), vld1_u8(c1 + 8 * b));
        const uint8x16_t lo = vandq_u8(v, vdupq_n_u8(0x0F)), hi = vshrq_n_u8(v, 4);
        int8x16_t w0 = vdupq_n_s8(0), w1 = w0, w2 = w0, w3 = w0;
        if (pb & 1u) w0 = vqtbl1q_s8(tlo, lo);
        if (pb & 2u) w1 = vqtbl1q_s8(thi, lo);
        if (pb & 4u) w2 = vqtbl1q_s8(tlo, hi);
        if (pb & 8u) w3 = vqtbl1q_s8(thi, hi);
        for (int p = 0; p < NP; ++p) {
          const int8_t* x = xop[p] + 64 * b;
          int32x4_t d = vdupq_n_s32(0);
          if (pb & 1u) d = mmla(d, w0, vld1q_s8(x));
          if (pb & 2u) d = mmla(d, w1, vld1q_s8(x + 16));
          if (pb & 4u) d = mmla(d, w2, vld1q_s8(x + 32));
          if (pb & 8u) d = mmla(d, w3, vld1q_s8(x + 48));
          a[p] = vfmaq_f32(a[p], vcvtq_f32_s32(d), vmulq_f32(sw[j], vld1q_f32(xs4[p] + 4 * b)));
        }
        continue;
      }
      if ((b & 7) == 0) {
        __builtin_prefetch(c0 + 8 * b + pf, 0, 3);
        __builtin_prefetch(c1 + 8 * b + pf, 0, 3);
      }
      int8x16_t w0, w1, w2, w3;
      decode_planes(c0 + 8 * b, c1 + 8 * b, w0, w1, w2, w3);
      for (int p = 0; p < NP; ++p) {
        const int8_t* x = xop[p] + 64 * b;
        int32x4_t d = mmla(vdupq_n_s32(0), w0, vld1q_s8(x));
        d = mmla(d, w1, vld1q_s8(x + 16));
        d = mmla(d, w2, vld1q_s8(x + 32));
        d = mmla(d, w3, vld1q_s8(x + 48));
        a[p] = vfmaq_f32(a[p], vcvtq_f32_s32(d), vmulq_f32(sw[j], vld1q_f32(xs4[p] + 4 * b)));
      }
    }
  }
  for (int p = 0; p < NP; ++p) acc[p] = a[p];
}

static inline void gemv(const Lin& L, int r0, int pf, const int8_t* const* xop, const float* const* xs4, int np,
                        float32x4_t* acc) {
  if (L.k2 != nullptr) {
    switch (np) {
      case 1: gemv_pair<1, false, true>(L, r0, pf, xop, xs4, acc); break;
      case 2: gemv_pair<2, false, true>(L, r0, pf, xop, xs4, acc); break;
      case 3: gemv_pair<3, false, true>(L, r0, pf, xop, xs4, acc); break;
      default: gemv_pair<4, false, true>(L, r0, pf, xop, xs4, acc); break;
    }
    return;
  }
  switch (np) {
    case 1: gemv_pair<1>(L, r0, pf, xop, xs4, acc); break;
    case 2: gemv_pair<2>(L, r0, pf, xop, xs4, acc); break;
    case 3: gemv_pair<3>(L, r0, pf, xop, xs4, acc); break;
    default: gemv_pair<4>(L, r0, pf, xop, xs4, acc); break;
  }
}

// The same reading only the planes named per K-block (sparse jobs, linear 2).
static inline void gemv_masked(const Lin& L, int r0, int pf, const int8_t* const* xop, const float* const* xs4, int np,
                               float32x4_t* acc, const uint8_t* pl) {
  if (L.k2 != nullptr) {
    switch (np) {
      case 1: gemv_pair<1, true, true>(L, r0, pf, xop, xs4, acc, pl); break;
      case 2: gemv_pair<2, true, true>(L, r0, pf, xop, xs4, acc, pl); break;
      case 3: gemv_pair<3, true, true>(L, r0, pf, xop, xs4, acc, pl); break;
      default: gemv_pair<4, true, true>(L, r0, pf, xop, xs4, acc, pl); break;
    }
    return;
  }
  switch (np) {
    case 1: gemv_pair<1, true>(L, r0, pf, xop, xs4, acc, pl); break;
    case 2: gemv_pair<2, true>(L, r0, pf, xop, xs4, acc, pl); break;
    case 3: gemv_pair<3, true>(L, r0, pf, xop, xs4, acc, pl); break;
    default: gemv_pair<4, true>(L, r0, pf, xop, xs4, acc, pl); break;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// A job.
// ---------------------------------------------------------------------------------------------------------------
struct JobBufs {      // operands of one job (the pool owns one; ~530 KB)
  alignas(64) int8_t xop[PMAX * MAXPAIR][KB1 * 64];    // linear 1's inputs: one array per distinct row pair
  alignas(64) float xs4[PMAX * MAXPAIR][KB1 * 4];
  alignas(64) int8_t aop[PMAX][MAXPAIR][KB2 * 64];     // linear 2's inputs (the quantized intermediate) per pick
  alignas(64) float as4[PMAX][MAXPAIR][KB2 * 4];
  alignas(64) uint32_t nmask[PMAX][MASK_WORDS];        // sparse jobs: the masked picks' neurons (the job's own copy)
  alignas(64) uint8_t planes[PMAX][KB2];               // sparse jobs: per pick and unit, the planes of linear 2's
};                                                     //   K-block that hold a kept neuron (bit p: neurons 4 i + p)

struct Job {
  int T = 0, P = 0;
  uint32_t flags = CPUJOB_OUT_BF16;
  int emin = -100;
  Situ situ{4.0f, 25.0f, 0.25f, 0.04f};
  const uint8_t* rec[PMAX] = {};
  int fmt = FMT_K1;                  // the records' format (FMT_K1, FMT_K2)
  const uint8_t* k1s[PMAX] = {};     // FMT_K2: pick p's scales unpacked into the hi2-k1 layout (S13 + S2 bytes), or
                                     //   null = its packed scales are read in place
  int nrow[PMAX] = {};               // rows that use pick p
  int rows[PMAX][MAXT];              // their indices, ascending
  float w[PMAX][MAXT];               // routing weight by row index (0 = unused)
  const int8_t* xop[PMAX][MAXPAIR];  // linear 1's operand of each pick's row pair (shared between picks with the same
  const float* xs4[PMAX][MAXPAIR];   //   pair of rows)
  JobBufs* buf = nullptr;
  float* out = nullptr;              // [T][H] float32
  // Sparse jobs (cpustage_sparse.h; sparse_begin / sparse_and / sparse_end below). All zero = a full job.
  bool sparse = false;               // a pick is masked or the gate-first rule is on: the *_sparse steps run
  int gate_keep = 0;                 // gate first: neuron pairs kept per unit (1..15); 0 = off
  const uint32_t* nmask[PMAX] = {};  // pick p's neuron mask (MASK_WORDS words in buf), null = every neuron
  uint32_t umask[PMAX][UMASK_WORDS] = {};   // a masked pick's units with a neuron in the mask
  uint32_t l1_pairs = 0;                    // the job's linear-1 work: weight-row pairs read (3,072 per full pick),
                                            // over the picks that have rows (linear 2's: sparse_l2_work, after it ran)
};

// The two linears of pick p, in the job's record format.
static inline Lin lin1(const Job& J, int p) {
  return J.fmt == FMT_K2 ? lin1_k2(J.rec[p], J.k1s[p]) : lin1(J.rec[p]);
}
static inline Lin lin2(const Job& J, int p) {
  return J.fmt == FMT_K2 ? lin2_k2(J.rec[p], J.k1s[p]) : lin2(J.rec[p]);
}

// v [K] (K % 32 == 0) -> row-planar int8 q [K] and exponent bytes [K / 32] (the rule at the top). Scalar: the
// GB300 kernel does this for x in production; tests and the one-shot path use it.
static inline void quant_row(const float* v, int K, int emin, int8_t* q, uint8_t* eb) {
  for (int b = 0; b < K / 32; ++b) {
    float amax = 0.0f;
    for (int k = 0; k < 32; ++k) {
      const float m = std::fabs(v[32 * b + k]);
      if (m > amax) amax = m;
    }
    const int e = qexp(amax, emin);
    const float inv = f32_from_bits((uint32_t)(127 - e) << 23);
    for (int k = 0; k < 32; ++k) {
      long r = std::lrint(v[32 * b + k] * inv);
      if (r > 127) r = 127;
      if (r < -127) r = -127;
      q[32 * b + 8 * (k & 3) + (k >> 2)] = (int8_t)r;
    }
    eb[b] = (uint8_t)(e + 128);
  }
}

// Row-planar rows xa, xb (xb null: the pair has one row) -> an operand array op [kb][4][16] and scales s4 [kb][4].
static inline void build_pair(const int8_t* xa, const uint8_t* ea, const int8_t* xb, const uint8_t* eb, int kb,
                              int8_t* op, float* s4) {
  const int64x2_t z = vdupq_n_s64(0);
  for (int b = 0; b < kb; ++b) {
    const int64x2_t a0 = vreinterpretq_s64_s8(vld1q_s8(xa + 32 * b));
    const int64x2_t a1 = vreinterpretq_s64_s8(vld1q_s8(xa + 32 * b + 16));
    const int64x2_t b0 = xb != nullptr ? vreinterpretq_s64_s8(vld1q_s8(xb + 32 * b)) : z;
    const int64x2_t b1 = xb != nullptr ? vreinterpretq_s64_s8(vld1q_s8(xb + 32 * b + 16)) : z;
    vst1q_s8(op + 64 * b, vreinterpretq_s8_s64(vzip1q_s64(a0, b0)));          // plane 0: bytes 0..7 of both rows
    vst1q_s8(op + 64 * b + 16, vreinterpretq_s8_s64(vzip2q_s64(a0, b0)));     // plane 1: bytes 8..15
    vst1q_s8(op + 64 * b + 32, vreinterpretq_s8_s64(vzip1q_s64(a1, b1)));     // plane 2: bytes 16..23
    vst1q_s8(op + 64 * b + 48, vreinterpretq_s8_s64(vzip2q_s64(a1, b1)));     // plane 3: bytes 24..31
    const float sa = xscale(ea[b]), sb = xb != nullptr ? xscale(eb[b]) : 0.0f;
    s4[4 * b] = sa; s4[4 * b + 1] = sb; s4[4 * b + 2] = sa; s4[4 * b + 3] = sb;
  }
}

// The rows of each pick and linear 1's operands (one array per distinct pair of rows). xq [T][H] row-planar,
// xe [T][KB1]. J.T, J.P, J.w, J.buf are set.
static inline void prepare(Job& J, const int8_t* xq, const uint8_t* xe) {
  int key[PMAX * MAXPAIR], nb = 0;
  for (int p = 0; p < J.P; ++p) {
    int n = 0;
    for (int t = 0; t < J.T; ++t)
      if (J.w[p][t] != 0.0f) J.rows[p][n++] = t;
    J.nrow[p] = n;
    for (int q = 0; q < (n + 1) / 2; ++q) {
      const int ta = J.rows[p][2 * q], tb = 2 * q + 1 < n ? J.rows[p][2 * q + 1] : -1;
      const int k = 16 * ta + tb + 1;
      int i = 0;
      while (i < nb && key[i] != k) ++i;
      if (i == nb) {
        key[nb++] = k;
        build_pair(xq + (size_t)ta * H, xe + (size_t)ta * KB1, tb >= 0 ? xq + (size_t)tb * H : nullptr,
                   tb >= 0 ? xe + (size_t)tb * KB1 : nullptr, KB1, J.buf->xop[i], J.buf->xs4[i]);
      }
      J.xop[p][q] = J.buf->xop[i];
      J.xs4[p][q] = J.buf->xs4[i];
    }
  }
}

// Linear 1 + SiTU + routing weight + quantization for unit u (0..95): weight rows 64 u .. 64 u + 63 = gate and up of
// neurons 32 u .. 32 u + 31 = K-block u of linear 2, for every pick. Writes block u of the picks' linear-2 operands.
// act (optional, tests): [P][MAXT][32] the activations before quantization, by the pick's row position.
// [pb, pe): the picks to compute (default every pick; an anytime job runs one record at a time). Each pick's operands
// are its own, so a pick computed alone has the bits it has among others.
static inline void l1_block(const Job& J, int u, float* act = nullptr, int pb = 0, int pe = PMAX) {
  alignas(64) float g[MAXT][32], up[MAXT][32];
  const int pend = pe < J.P ? pe : J.P;
  for (int p = pb; p < pend; ++p) {
    const int nr = J.nrow[p], np = (nr + 1) / 2;
    if (nr == 0) continue;
    const Lin L = lin1(J, p);
    for (int rp = 0; rp < 32; ++rp) {
      const int r0 = 64 * u + 2 * rp;             // kernel rows r0, r0 + 1: gate (h < 4) or up of two neighbours
      float32x4_t acc[MAXPAIR];
      gemv(L, r0, 2 * RB1, J.xop[p], J.xs4[p], np, acc);
      const int h = rp & 7, n32 = 8 * (rp >> 3) + 2 * (h & 3);
      float (*dst)[32] = (h & 4) ? up : g;
      for (int q = 0; q < np; ++q) {
        dst[2 * q][n32] = vgetq_lane_f32(acc[q], 0);
        dst[2 * q + 1][n32] = vgetq_lane_f32(acc[q], 1);
        dst[2 * q][n32 + 1] = vgetq_lane_f32(acc[q], 2);
        dst[2 * q + 1][n32 + 1] = vgetq_lane_f32(acc[q], 3);
      }
    }
    for (int j = 0; j < nr; ++j) {
      const float wt = J.w[p][J.rows[p][j]];
      alignas(16) float a[32];
      float32x4_t mx = vdupq_n_f32(0.0f);
      for (int n = 0; n < 32; n += 4) {
        float32x4_t gv = vld1q_f32(&g[j][n]), uv = vld1q_f32(&up[j][n]);
        if (!(J.flags & CPUJOB_NO_BF16)) { gv = round_bf16(gv); uv = round_bf16(uv); }
        const float32x4_t av = vmulq_n_f32(situ_ps(gv, uv, J.situ), wt);
        vst1q_f32(a + n, av);
        mx = vmaxq_f32(mx, vabsq_f32(av));
      }
      if (act != nullptr) std::memcpy(act + ((size_t)p * MAXT + j) * 32, a, sizeof(a));
      const int e = qexp(vmaxvq_f32(mx), J.emin);
      const float inv = f32_from_bits((uint32_t)(127 - e) << 23);
      alignas(16) int32_t q32[32];
      for (int n = 0; n < 32; n += 4) {
        int32x4_t qi = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(a + n), inv));
        qi = vminq_s32(vmaxq_s32(qi, vdupq_n_s32(-127)), vdupq_n_s32(127));
        vst1q_s32(q32 + n, qi);
      }
      int8_t* op = J.buf->aop[p][j >> 1] + 64 * u;
      const int half = 8 * (j & 1);
      for (int n = 0; n < 32; ++n) op[16 * (n & 3) + (n >> 2) + half] = (int8_t)q32[n];
      const float s = xscale((uint32_t)(e + 128));
      float* s4 = J.buf->as4[p][j >> 1] + 4 * u;
      s4[j & 1] = s;
      s4[2 + (j & 1)] = s;
    }
    if (nr & 1) {                                 // the last pair has one row: its second half reads as zero
      int8_t* op = J.buf->aop[p][nr >> 1] + 64 * u;
      for (int pl = 0; pl < 4; ++pl) std::memset(op + 16 * pl + 8, 0, 8);
      float* s4 = J.buf->as4[p][nr >> 1] + 4 * u;
      s4[1] = 0.0f;
      s4[3] = 0.0f;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Sparse jobs (cpustage_sparse.h): masks and the gate-first rule.
// ---------------------------------------------------------------------------------------------------------------
static inline int popcount32(uint32_t v) { return __builtin_popcount(v); }
// bit 2 i set = neuron pair i of a unit (neurons 2 i, 2 i + 1) has a neuron in the unit's mask word m
static inline uint32_t pair_bits(uint32_t m) { return (m | (m >> 1)) & 0x55555555u; }
// bit p set = the unit's mask word m has a neuron 4 i + p: plane p of linear 2's K-block is read. (A neuron pair lies
// in planes 0 and 1 when its number in the unit is even, in planes 2 and 3 when it is odd: a mask whose kept pairs
// share that parity in a unit reads half the planes.)
static inline uint8_t plane_bits(uint32_t m) {
  return (uint8_t)(((m & 0x11111111u) != 0u ? 1u : 0u) | ((m & 0x22222222u) != 0u ? 2u : 0u) |
                   ((m & 0x44444444u) != 0u ? 4u : 0u) | ((m & 0x88888888u) != 0u ? 8u : 0u));
}

// Set-up of a job's sparse fields, after J.T, J.P, J.w and J.buf are set: sparse_begin, then sparse_and /
// sparse_and_units for every mask source of every pick (the pick's mask is their AND), then sparse_end.
static inline void sparse_begin(Job& J) {
  J.sparse = false;
  J.gate_keep = 0;
  J.l1_pairs = 0;
  for (int p = 0; p < PMAX; ++p) {
    J.nmask[p] = nullptr;
    for (int i = 0; i < UMASK_WORDS; ++i) J.umask[p][i] = 0xFFFFFFFFu;
  }
}
static inline void sparse_and(Job& J, int p, const uint32_t* m) {          // m: MASK_WORDS words (unaligned is fine)
  uint32_t* d = J.buf->nmask[p];
  if (J.nmask[p] == nullptr) {
    std::memcpy(d, m, sizeof(uint32_t) * MASK_WORDS);
    J.nmask[p] = d;
  } else {
    for (int i = 0; i < MASK_WORDS; ++i) {
      uint32_t v;
      std::memcpy(&v, m + i, 4);
      d[i] &= v;
    }
  }
}
static inline void sparse_and_units(Job& J, int p, const uint32_t* um) {   // um: UMASK_WORDS words
  uint32_t w[UMASK_WORDS], full[MASK_WORDS];
  std::memcpy(w, um, sizeof(w));
  for (int u = 0; u < MASK_WORDS; ++u) full[u] = ((w[u >> 5] >> (u & 31)) & 1u) ? 0xFFFFFFFFu : 0u;
  sparse_and(J, p, full);
}
// gate_keep: 1..15 = the gate-first rule with that many pairs per unit; 0 or CPUJOB_UNIT_PAIRS = off.
static inline void sparse_end(Job& J, int gate_keep) {
  J.gate_keep = gate_keep > 0 && gate_keep < CPUJOB_UNIT_PAIRS ? gate_keep : 0;
  bool any = J.gate_keep > 0;
  for (int p = 0; p < J.P; ++p) {
    bool used = false;
    for (int t = 0; t < J.T; ++t) used = used || J.w[p][t] != 0.0f;
    uint32_t pairs = 0;
    if (J.nmask[p] != nullptr) {
      any = true;
      for (int i = 0; i < UMASK_WORDS; ++i) J.umask[p][i] = 0u;
    }
    for (int u = 0; u < MASK_WORDS; ++u) {
      const uint32_t m = J.nmask[p] != nullptr ? J.nmask[p][u] : 0xFFFFFFFFu;
      J.buf->planes[p][u] = plane_bits(m);        // (the gate-first rule narrows it when it has ranked the unit)
      if (m == 0u) continue;
      if (J.nmask[p] != nullptr) J.umask[p][u >> 5] |= 1u << (u & 31);
      const int c = popcount32(pair_bits(m));                       // the unit's pairs with a gate row to read
      pairs += (uint32_t)(c + (J.gate_keep > 0 && J.gate_keep < c ? J.gate_keep : c));   // gate pairs + up pairs
    }
    if (used) J.l1_pairs += pairs;
  }
  J.sparse = any;
}
// A sparse job's linear-2 work, once its linear 1 has run: K-blocks read (96 per full pick) and planes read (384).
static inline void sparse_l2_work(const Job& J, uint32_t& units, uint32_t& planes) {
  units = 0;
  planes = 0;
  for (int p = 0; p < J.P; ++p) {
    if (J.nrow[p] == 0) continue;
    for (int u = 0; u < KB2; ++u) {
      const uint32_t b = J.buf->planes[p][u];
      units += b != 0u;
      planes += (uint32_t)popcount32(b);
    }
  }
}

// l1_block for a sparse job: unit u of every pick, restricted to the pick's mask word for the unit. A weight-row pair
// is read only if one of its two neurons is in the mask; with the gate-first rule the gate pairs come first, the
// unit's pairs are ranked by the largest |gate factor| of their masked-in neurons over the pick's rows (ties: lower
// pair first) and only the first gate_keep pairs' up rows are read. Every other neuron's activation is +0. A unit
// with an empty mask word is not touched: linear 2 skips its K-block (JobBufs::planes).
static inline void l1_block_sparse(const Job& J, int u, float* act = nullptr) {
  alignas(64) float g[MAXT][32], up[MAXT][32], gf[MAXT][32];
  for (int p = 0; p < J.P; ++p) {
    const int nr = J.nrow[p], np = (nr + 1) / 2;
    if (nr == 0) continue;
    const uint32_t m = J.nmask[p] != nullptr ? J.nmask[p][u] : 0xFFFFFFFFu;
    if (m == 0u) continue;
    const Lin L = lin1(J, p);
    const uint32_t pm = pair_bits(m);
    std::memset(g, 0, sizeof(float) * 32 * (size_t)nr);            // pairs that are not read stay at zero
    std::memset(up, 0, sizeof(float) * 32 * (size_t)nr);
    // the unit's weight-row pairs in memory order: rp = 8 j + h reads kernel rows 64 u + 2 rp, + 1 = gate (h < 4) or
    // up (h >= 4) of neurons n32 = 8 j + 2 (h & 3) and n32 + 1
    const auto read_pairs = [&](uint32_t pairs, int which) {       // which: 0 gate, 4 up, -1 both
      int list[32], n = 0;
      for (int rp = 0; rp < 32; ++rp) {
        const int h = rp & 7, n32 = 8 * (rp >> 3) + 2 * (h & 3);
        if ((which < 0 || (h & 4) == which) && ((pairs >> n32) & 1u)) list[n++] = rp;
      }
      for (int i = 0; i < n; ++i) {
        const int rp = list[i], r0 = 64 * u + 2 * rp;
        float32x4_t acc[MAXPAIR];
        gemv(L, r0, i + 1 < n ? 2 * (list[i + 1] - rp) * RB1 : 2 * RB1, J.xop[p], J.xs4[p], np, acc);
        const int h = rp & 7, n32 = 8 * (rp >> 3) + 2 * (h & 3);
        float (*dst)[32] = (h & 4) ? up : g;
        for (int q = 0; q < np; ++q) {
          dst[2 * q][n32] = vgetq_lane_f32(acc[q], 0);
          dst[2 * q + 1][n32] = vgetq_lane_f32(acc[q], 1);
          dst[2 * q][n32 + 1] = vgetq_lane_f32(acc[q], 2);
          dst[2 * q + 1][n32 + 1] = vgetq_lane_f32(acc[q], 3);
        }
      }
    };
    uint32_t keep = m;                                             // the neurons whose activation is kept
    if (J.gate_keep > 0) {
      read_pairs(pm, 0);
      float score[CPUJOB_UNIT_PAIRS];
      for (int i = 0; i < CPUJOB_UNIT_PAIRS; ++i) score[i] = 0.0f;
      for (int j = 0; j < nr; ++j)
        for (int n = 0; n < 32; n += 4) {
          float32x4_t gv = vld1q_f32(&g[j][n]);
          if (!(J.flags & CPUJOB_NO_BF16)) gv = round_bf16(gv);
          const float32x4_t f = situ_gate_ps(gv, J.situ);
          vst1q_f32(&gf[j][n], f);
          alignas(16) float a4[4];
          vst1q_f32(a4, vabsq_f32(f));
          for (int l = 0; l < 4; ++l)
            if (((m >> (n + l)) & 1u) && a4[l] > score[(n + l) >> 1]) score[(n + l) >> 1] = a4[l];
        }
      uint32_t kp = 0u;
      for (int i = 0; i < CPUJOB_UNIT_PAIRS; ++i) {
        if (!((pm >> (2 * i)) & 1u)) continue;
        int rank = 0;
        for (int c = 0; c < CPUJOB_UNIT_PAIRS; ++c)
          if (((pm >> (2 * c)) & 1u) && (score[c] > score[i] || (score[c] == score[i] && c < i))) ++rank;
        if (rank < J.gate_keep) kp |= 1u << (2 * i);
      }
      keep = m & (kp | (kp << 1));
      J.buf->planes[p][u] = plane_bits(keep);     // linear 2 reads the kept pairs' planes only
      read_pairs(kp, 4);
    } else {
      read_pairs(pm, -1);
    }
    alignas(16) uint32_t km[32];
    for (int n = 0; n < 32; ++n) km[n] = ((keep >> n) & 1u) ? 0xFFFFFFFFu : 0u;
    for (int j = 0; j < nr; ++j) {
      const float wt = J.w[p][J.rows[p][j]];
      alignas(16) float a[32];
      float32x4_t mx = vdupq_n_f32(0.0f);
      for (int n = 0; n < 32; n += 4) {
        float32x4_t uv = vld1q_f32(&up[j][n]);
        if (!(J.flags & CPUJOB_NO_BF16)) uv = round_bf16(uv);
        float32x4_t av;
        if (J.gate_keep > 0) {
          av = vmulq_n_f32(situ_up_ps(vld1q_f32(&gf[j][n]), uv, J.situ), wt);
        } else {
          float32x4_t gv = vld1q_f32(&g[j][n]);
          if (!(J.flags & CPUJOB_NO_BF16)) gv = round_bf16(gv);
          av = vmulq_n_f32(situ_ps(gv, uv, J.situ), wt);
        }
        av = vbslq_f32(vld1q_u32(km + n), av, vdupq_n_f32(0.0f));
        vst1q_f32(a + n, av);
        mx = vmaxq_f32(mx, vabsq_f32(av));
      }
      if (act != nullptr) std::memcpy(act + ((size_t)p * MAXT + j) * 32, a, sizeof(a));
      const int e = qexp(vmaxvq_f32(mx), J.emin);
      const float inv = f32_from_bits((uint32_t)(127 - e) << 23);
      alignas(16) int32_t q32[32];
      for (int n = 0; n < 32; n += 4) {
        int32x4_t qi = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(a + n), inv));
        qi = vminq_s32(vmaxq_s32(qi, vdupq_n_s32(-127)), vdupq_n_s32(127));
        vst1q_s32(q32 + n, qi);
      }
      int8_t* op = J.buf->aop[p][j >> 1] + 64 * u;
      const int half = 8 * (j & 1);
      for (int n = 0; n < 32; ++n) op[16 * (n & 3) + (n >> 2) + half] = (int8_t)q32[n];
      const float s = xscale((uint32_t)(e + 128));
      float* s4 = J.buf->as4[p][j >> 1] + 4 * u;
      s4[j & 1] = s;
      s4[2 + (j & 1)] = s;
    }
    if (nr & 1) {                                 // the last pair has one row: its second half reads as zero
      int8_t* op = J.buf->aop[p][nr >> 1] + 64 * u;
      for (int pl = 0; pl < 4; ++pl) std::memset(op + 16 * pl + 8, 0, 8);
      float* s4 = J.buf->as4[p][nr >> 1] + 4 * u;
      s4[1] = 0.0f;
      s4[3] = 0.0f;
    }
  }
}

// Linear 2 for weight row pairs [rp0, rp1) (output elements 2 rp, 2 rp + 1), every pick, the sum over picks, and the
// store of all T rows' elements. [pb, pe): the picks summed (default every pick; rows no pick in the range uses get +0).
static inline void l2_pairs(const Job& J, int rp0, int rp1, int pb = 0, int pe = PMAX) {
  const int pend = pe < J.P ? pe : J.P;
  for (int rp = rp0; rp < rp1; ++rp) {
    const int r0 = 2 * rp;
    float tmp[MAXT][2];
    for (int t = 0; t < J.T; ++t) { tmp[t][0] = 0.0f; tmp[t][1] = 0.0f; }
    for (int p = pb; p < pend; ++p) {
      const int nr = J.nrow[p], np = (nr + 1) / 2;
      if (nr == 0) continue;
      const int8_t* xo[MAXPAIR];
      const float* xs[MAXPAIR];
      for (int q = 0; q < np; ++q) { xo[q] = J.buf->aop[p][q]; xs[q] = J.buf->as4[p][q]; }
      float32x4_t acc[MAXPAIR];
      gemv(lin2(J, p), r0, 2 * RB2, xo, xs, np, acc);
      for (int q = 0; q < np; ++q) {
        float32x4_t y = acc[q];
        if (J.flags & CPUJOB_OUT_BF16) y = round_bf16(y);
        const int ta = J.rows[p][2 * q];
        tmp[ta][0] += vgetq_lane_f32(y, 0);
        tmp[ta][1] += vgetq_lane_f32(y, 2);
        if (2 * q + 1 < nr) {
          const int tb = J.rows[p][2 * q + 1];
          tmp[tb][0] += vgetq_lane_f32(y, 1);
          tmp[tb][1] += vgetq_lane_f32(y, 3);
        }
      }
    }
    for (int t = 0; t < J.T; ++t) {
      J.out[(size_t)t * H + r0] = tmp[t][0];
      J.out[(size_t)t * H + r0 + 1] = tmp[t][1];
    }
  }
}

// l2_pairs for a sparse job: every pick reads only the planes of each K-block that can hold a kept neuron
// (JobBufs::planes: all four for an unmasked pick's units).
static inline void l2_pairs_sparse(const Job& J, int rp0, int rp1) {
  for (int rp = rp0; rp < rp1; ++rp) {
    const int r0 = 2 * rp;
    float tmp[MAXT][2];
    for (int t = 0; t < J.T; ++t) { tmp[t][0] = 0.0f; tmp[t][1] = 0.0f; }
    for (int p = 0; p < J.P; ++p) {
      const int nr = J.nrow[p], np = (nr + 1) / 2;
      if (nr == 0) continue;
      const bool masked = J.nmask[p] != nullptr;
      if (masked && (J.umask[p][0] | J.umask[p][1] | J.umask[p][2]) == 0u) continue;   // nothing kept: +0 rows
      const int8_t* xo[MAXPAIR];
      const float* xs[MAXPAIR];
      for (int q = 0; q < np; ++q) { xo[q] = J.buf->aop[p][q]; xs[q] = J.buf->as4[p][q]; }
      float32x4_t acc[MAXPAIR];
      gemv_masked(lin2(J, p), r0, 2 * RB2, xo, xs, np, acc, J.buf->planes[p]);
      for (int q = 0; q < np; ++q) {
        float32x4_t y = acc[q];
        if (J.flags & CPUJOB_OUT_BF16) y = round_bf16(y);
        const int ta = J.rows[p][2 * q];
        tmp[ta][0] += vgetq_lane_f32(y, 0);
        tmp[ta][1] += vgetq_lane_f32(y, 2);
        if (2 * q + 1 < nr) {
          const int tb = J.rows[p][2 * q + 1];
          tmp[tb][0] += vgetq_lane_f32(y, 1);
          tmp[tb][1] += vgetq_lane_f32(y, 3);
        }
      }
    }
    for (int t = 0; t < J.T; ++t) {
      J.out[(size_t)t * H + r0] = tmp[t][0];
      J.out[(size_t)t * H + r0 + 1] = tmp[t][1];
    }
  }
}

// The whole job on the calling thread (tests, the bind-time self-check). (A job with unpacked scales, J.k1s, has
// them filled in by its caller: k2_unpack_record.)
static inline void run_serial(const Job& J) {
  if (J.sparse) {
    for (int u = 0; u < L1_BLOCKS; ++u) l1_block_sparse(J, u);
    l2_pairs_sparse(J, 0, L2_PAIRS);
    return;
  }
  for (int u = 0; u < L1_BLOCKS; ++u) l1_block(J, u);
  l2_pairs(J, 0, L2_PAIRS);
}

// ---------------------------------------------------------------------------------------------------------------
// Anytime jobs (cpustage_seg2.h, CPUJOB3_ANYTIME): the order of the candidates' records, and the running sums the
// pool publishes after each record.
// ---------------------------------------------------------------------------------------------------------------
constexpr int CMAX = CPUSEG3_CMAX, CAPMAX = CPUSEG3_CAPMAX;
static_assert(CAPMAX <= PMAX && MAXT <= 8, "an anytime job's records fit a job; a row mask fits a byte");
static inline uint8_t* seg_taken(uint8_t* seg, int s) { return seg + CPUSEG3_OFF_TAKEN + 128 * (size_t)s; }
static inline uint8_t* seg_cand(uint8_t* seg, int s) { return seg + CPUSEG3_OFF_CAND + (size_t)s * CPUSEG3_CAND_BYTES; }
static inline uint8_t* seg_prog(uint8_t* seg, int s) { return seg_done(seg, s) + CPUSEG3_PROG_OFF; }
static inline uint16_t* seg_prefix(uint8_t* seg, int s, int k) {         // prefix k (1-based): bf16 [T][H]
  return reinterpret_cast<uint16_t*>(seg + CPUSEG3_OFF_PREFIX +
                                     ((size_t)s * CAPMAX + (size_t)(k - 1)) * (size_t)CPUSEG3_PREFIX_BYTES);
}

// The records of an anytime job, in the order the pool computes them.
struct AnyOrder {
  int n = 0;                   // records: min(cap, distinct experts)
  int distinct = 0;            // distinct experts among the candidates
  int expert[CAPMAX];
  int32_t slot[CAPMAX];        // bank record
  float w[CAPMAX][MAXT];       // routing weight by row (0: the row does not use it; rows t >= T: 0)
  float value[CAPMAX];
};

// The candidates (a CpuCand3 at `cand`) of a call of T rows -> their records' order: the picks merged by expert (its
// weight in row t is its pick's w, else 0; its bank record the picks' slot), each expert's value
// v = sum over t < T, ascending, of roww[t] x (w x w) in float32 with every product and sum rounded on its own (the
// build has -ffp-contract=off), the experts by v descending, ties to the lower expert id, the first min(cap, experts).
// 0: ordered. 1: refused: n outside 1..CMAX, cap outside 1..CAPMAX, T outside 1..MAXT, a pick's row >= T, its slot
// outside [0, nrec), its expert >= mean_ne (mean_ne < 0: no table), a non-finite weight or row weight (t < T), an
// expert twice in one row or with two bank records, a value that is not a number.
static inline int any_order(const uint8_t* cand, int T, long long nrec, long long mean_ne, AnyOrder& O) {
  O.n = O.distinct = 0;
  uint32_t n, cap;
  std::memcpy(&n, cand + offsetof(CpuCand3, n), 4);
  std::memcpy(&cap, cand + offsetof(CpuCand3, cap), 4);
  if (n < 1u || n > (uint32_t)CMAX || cap < 1u || cap > (uint32_t)CAPMAX || T < 1 || T > MAXT) return 1;
  float roww[MAXT];
  std::memcpy(roww, cand + offsetof(CpuCand3, roww), sizeof(roww));
  for (int t = 0; t < T; ++t)
    if (!std::isfinite(roww[t])) return 1;
  int ex[CMAX], D = 0;
  int32_t sl[CMAX];
  uint8_t seen[CMAX];
  float wv[CMAX][MAXT];
  for (uint32_t i = 0; i < n; ++i) {
    CpuCandPick3 c;
    std::memcpy(&c, cand + offsetof(CpuCand3, c) + sizeof(CpuCandPick3) * (size_t)i, sizeof(c));
    if ((int)c.row >= T || c.slot < 0 || (long long)c.slot >= nrec || !std::isfinite(c.w)) return 1;
    if (mean_ne >= 0 && (long long)c.expert >= mean_ne) return 1;
    int d = 0;
    while (d < D && ex[d] != (int)c.expert) ++d;
    if (d == D) {
      ex[d] = (int)c.expert;
      sl[d] = c.slot;
      seen[d] = 0;
      for (int t = 0; t < MAXT; ++t) wv[d][t] = 0.0f;
      ++D;
    } else if (sl[d] != c.slot) {
      return 1;                                    // one expert, one bank record
    }
    if ((seen[d] >> c.row) & 1u) return 1;         // an expert at most once a row
    seen[d] = (uint8_t)(seen[d] | (1u << c.row));
    wv[d][c.row] = c.w;
  }
  float v[CMAX];
  for (int d = 0; d < D; ++d) {
    float a = 0.0f;
    for (int t = 0; t < T; ++t) {
      const float sq = wv[d][t] * wv[d][t];
      const float term = roww[t] * sq;
      a = a + term;
    }
    if (std::isnan(a)) return 1;
    v[d] = a;
  }
  bool used[CMAX] = {};
  const int K = (int)cap < D ? (int)cap : D;
  for (int k = 0; k < K; ++k) {
    int b = -1;
    for (int d = 0; d < D; ++d)
      if (!used[d] && (b < 0 || v[d] > v[b] || (v[d] == v[b] && ex[d] < ex[b]))) b = d;
    used[b] = true;
    O.expert[k] = ex[b];
    O.slot[k] = sl[b];
    O.value[k] = v[b];
    for (int t = 0; t < MAXT; ++t) O.w[k][t] = wv[b][t];
  }
  O.n = K;
  O.distinct = D;
  return 0;
}

// bfloat16 bits of v, nearest even (round_bf16's rule)
static inline uint16_t bf16_bits(float v) {
  uint32_t u = bits_from_f32(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// After linear 2 of record k on weight-row pairs [rp0, rp1) (l2_pairs with the pick range [k, k + 1) into J.out = Y:
// the record's output on its rows, +0 on the others): on every row t < T that uses the record (J.w[k][t] != 0),
// S += Y and, with the expert's mean row (bf16 [H]; null: none), M += w x mean, one product then one sum; then on
// every row t < T the prefix bf16(S - M). S, M, Y float32 [T][H] and the prefix bf16 [T][H], columns 2 rp0 ..
// 2 rp1 - 1 only. S starts at +0 and so is never -0: S + Y on a row is S + y bit for bit, the sum of a classic job.
static inline void any_rows(const Job& J, int k, int rp0, int rp1, float* S, float* M, const uint16_t* mean,
                            uint16_t* prefix) {
  const int c0 = 2 * rp0, c1 = 2 * rp1;
  for (int t = 0; t < J.T; ++t) {
    float* s = S + (size_t)t * H;
    float* m = M + (size_t)t * H;
    const float* y = J.out + (size_t)t * H;
    uint16_t* o = prefix + (size_t)t * H;
    const float w = J.w[k][t];
    int c = c0;
    if (w != 0.0f) {
      const float32x4_t wq = vdupq_n_f32(w);
      for (; c + 4 <= c1; c += 4) {
        const float32x4_t sv = vaddq_f32(vld1q_f32(s + c), vld1q_f32(y + c));
        vst1q_f32(s + c, sv);
        float32x4_t mv = vld1q_f32(m + c);
        if (mean != nullptr) {
          const float32x4_t e = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(mean + c)), 16));
          mv = vaddq_f32(mv, vmulq_f32(wq, e));
          vst1q_f32(m + c, mv);
        }
        vst1_u16(o + c, vshrn_n_u32(vreinterpretq_u32_f32(round_bf16(vsubq_f32(sv, mv))), 16));
      }
      for (; c < c1; ++c) {
        s[c] = s[c] + y[c];
        if (mean != nullptr) {
          const float p = w * f32_from_bits((uint32_t)mean[c] << 16);
          m[c] = m[c] + p;
        }
        o[c] = bf16_bits(s[c] - m[c]);
      }
    } else {
      for (; c + 4 <= c1; c += 4)
        vst1_u16(o + c, vshrn_n_u32(vreinterpretq_u32_f32(round_bf16(vsubq_f32(vld1q_f32(s + c), vld1q_f32(m + c)))), 16));
      for (; c < c1; ++c) o[c] = bf16_bits(s[c] - m[c]);
    }
  }
}

// Software prefetch of the scale words a thread will read for weight rows [r0, r1) of one linear (they sit in kb / 4
// separate planes of the record; rows of one 128-row group share 512 B per plane).
static inline void prefetch_scales(const Lin& L, int r0, int r1) {
  const int g0 = r0 / 128, g1 = (r1 + 127) / 128;
  if (L.k2 != nullptr) {                   // per tile: its 128 bases, its exception entries, 128 code bytes per quad
    for (int g = g0; g < g1; ++g) {
      const uint8_t* un = L.k2 + (size_t)(g >> 2) * (size_t)L.unit;
      const int o = (g & 3) * K2_TILE_ROWS;
      __builtin_prefetch(un + o, 0, 3);
      __builtin_prefetch(un + o + 64, 0, 3);
      __builtin_prefetch(un + K2_UNIT_ROWS, 0, 3);
      for (int q = 0; q < L.kb / 4; ++q) {
        __builtin_prefetch(un + K2_HEAD + (size_t)q * K2_UNIT_ROWS + o, 0, 3);
        __builtin_prefetch(un + K2_HEAD + (size_t)q * K2_UNIT_ROWS + o + 64, 0, 3);
      }
    }
    return;
  }
  for (int q = 0; q < L.kb / 4; ++q) {
    const uint8_t* p = L.scales + (size_t)q * (size_t)L.rows * 4;
    for (int g = g0; g < g1; ++g)
      for (int o = 0; o < 512; o += 64) __builtin_prefetch(p + (size_t)g * 512 + o, 0, 3);
  }
}

}  // namespace cpustage
