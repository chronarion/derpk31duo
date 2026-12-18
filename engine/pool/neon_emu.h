// Tests on hosts without NEON only: the Arm intrinsics cpustage.h uses, as scalar code with the same results (IEEE
// single precision, fused multiply-adds through fmaf, round-to-nearest-even conversions), so that the pool's library,
// its self-test and the Python tests of k31_engine/cpupool.py can run on an x86-64 machine (engine/pool/build.sh emu).
// The engine never uses this header: on aarch64 cpustage.h includes <arm_neon.h>. Build with -ffp-contract=off as the
// real one. Both forms of the 2 x 2 integer block exist here (vmmlaq_s32, and vdotq_s32 with -DCPUSTAGE_NO_I8MM).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#if !defined(CPUSTAGE_NO_I8MM) && !defined(__ARM_FEATURE_MATMUL_INT8)
#define __ARM_FEATURE_MATMUL_INT8 1
#endif

struct float32x4_t { float v[4]; };
struct int32x4_t { int32_t v[4]; };
struct uint32x4_t { uint32_t v[4]; };
struct int64x2_t { int64_t v[2]; };
struct int8x16_t { int8_t v[16]; };
struct uint8x16_t { uint8_t v[16]; };
struct uint8x8_t { uint8_t v[8]; };
struct uint16x4_t { uint16_t v[4]; };
struct uint8x16x4_t { uint8x16_t val[4]; };

namespace neon_emu {
template <typename D, typename S>
static inline D cast(const S& s) {
  static_assert(sizeof(D) == sizeof(S), "reinterpret between equal sizes");
  D d;
  std::memcpy(&d, &s, sizeof(D));
  return d;
}
// FMAX / FMIN on non-NaN operands: the larger / smaller, +0 above -0
static inline float fmax1(float a, float b) {
  if (a == 0.0f && b == 0.0f) return (std::signbit(a) && std::signbit(b)) ? -0.0f : 0.0f;
  return a > b ? a : b;
}
static inline float fmin1(float a, float b) {
  if (a == 0.0f && b == 0.0f) return (std::signbit(a) || std::signbit(b)) ? -0.0f : 0.0f;
  return a < b ? a : b;
}
}  // namespace neon_emu

#define NEON_EMU_MAP4(T, expr) \
  T r;                         \
  for (int i = 0; i < 4; ++i) r.v[i] = (expr); \
  return r
#define NEON_EMU_MAPN(T, n, expr) \
  T r;                            \
  for (int i = 0; i < (n); ++i) r.v[i] = (expr); \
  return r

// ---- construction, load, store
static inline float32x4_t vdupq_n_f32(float x) { NEON_EMU_MAP4(float32x4_t, x); }
static inline int32x4_t vdupq_n_s32(int32_t x) { NEON_EMU_MAP4(int32x4_t, x); }
static inline int8x16_t vdupq_n_s8(int8_t x) { NEON_EMU_MAPN(int8x16_t, 16, x); }
static inline uint32x4_t vdupq_n_u32(uint32_t x) { NEON_EMU_MAP4(uint32x4_t, x); }
static inline int64x2_t vdupq_n_s64(int64_t x) { NEON_EMU_MAPN(int64x2_t, 2, x); }
static inline uint8x16_t vdupq_n_u8(uint8_t x) { NEON_EMU_MAPN(uint8x16_t, 16, x); }
static inline uint8x8_t vdup_n_u8(uint8_t x) { NEON_EMU_MAPN(uint8x8_t, 8, x); }
static inline void vst4q_u8(uint8_t* p, uint8x16x4_t a) {       // interleaved: p[4 i + j] = a.val[j][i]
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 4; ++j) p[4 * i + j] = a.val[j].v[i];
}
static inline float32x4_t vld1q_f32(const float* p) { float32x4_t r; std::memcpy(r.v, p, 16); return r; }
static inline int32x4_t vld1q_s32(const int32_t* p) { int32x4_t r; std::memcpy(r.v, p, 16); return r; }
static inline uint32x4_t vld1q_u32(const uint32_t* p) { uint32x4_t r; std::memcpy(r.v, p, 16); return r; }
static inline int8x16_t vld1q_s8(const int8_t* p) { int8x16_t r; std::memcpy(r.v, p, 16); return r; }
static inline uint8x16_t vld1q_u8(const uint8_t* p) { uint8x16_t r; std::memcpy(r.v, p, 16); return r; }
static inline uint8x8_t vld1_u8(const uint8_t* p) { uint8x8_t r; std::memcpy(r.v, p, 8); return r; }
static inline uint16x4_t vld1_u16(const uint16_t* p) { uint16x4_t r; std::memcpy(r.v, p, 8); return r; }
static inline void vst1_u16(uint16_t* p, uint16x4_t a) { std::memcpy(p, a.v, 8); }
static inline void vst1q_f32(float* p, float32x4_t a) { std::memcpy(p, a.v, 16); }
static inline void vst1q_s32(int32_t* p, int32x4_t a) { std::memcpy(p, a.v, 16); }
static inline void vst1q_s8(int8_t* p, int8x16_t a) { std::memcpy(p, a.v, 16); }
static inline uint8x8_t vcreate_u8(uint64_t x) { uint8x8_t r; std::memcpy(r.v, &x, 8); return r; }   // little-endian
static inline uint8x16_t vcombine_u8(uint8x8_t lo, uint8x8_t hi) {
  uint8x16_t r;
  std::memcpy(r.v, lo.v, 8);
  std::memcpy(r.v + 8, hi.v, 8);
  return r;
}
static inline float vgetq_lane_f32(float32x4_t a, int lane) { return a.v[lane]; }

// ---- reinterpretation (bit patterns)
static inline int64x2_t vreinterpretq_s64_s8(int8x16_t a) { return neon_emu::cast<int64x2_t>(a); }
static inline int8x16_t vreinterpretq_s8_s64(int64x2_t a) { return neon_emu::cast<int8x16_t>(a); }
static inline uint8x16_t vreinterpretq_u8_s32(int32x4_t a) { return neon_emu::cast<uint8x16_t>(a); }
static inline int32x4_t vreinterpretq_s32_u8(uint8x16_t a) { return neon_emu::cast<int32x4_t>(a); }
static inline uint32x4_t vreinterpretq_u32_f32(float32x4_t a) { return neon_emu::cast<uint32x4_t>(a); }
static inline float32x4_t vreinterpretq_f32_u32(uint32x4_t a) { return neon_emu::cast<float32x4_t>(a); }
static inline float32x4_t vreinterpretq_f32_s32(int32x4_t a) { return neon_emu::cast<float32x4_t>(a); }
static inline float32x4_t vreinterpretq_f32_u8(uint8x16_t a) { return neon_emu::cast<float32x4_t>(a); }

// ---- float32
static inline float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { NEON_EMU_MAP4(float32x4_t, a.v[i] + b.v[i]); }
static inline float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { NEON_EMU_MAP4(float32x4_t, a.v[i] - b.v[i]); }
static inline float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { NEON_EMU_MAP4(float32x4_t, a.v[i] * b.v[i]); }
static inline float32x4_t vmulq_n_f32(float32x4_t a, float b) { NEON_EMU_MAP4(float32x4_t, a.v[i] * b); }
static inline float32x4_t vdivq_f32(float32x4_t a, float32x4_t b) { NEON_EMU_MAP4(float32x4_t, a.v[i] / b.v[i]); }
static inline float32x4_t vnegq_f32(float32x4_t a) { NEON_EMU_MAP4(float32x4_t, -a.v[i]); }
static inline float32x4_t vabsq_f32(float32x4_t a) { NEON_EMU_MAP4(float32x4_t, std::fabs(a.v[i])); }
static inline float32x4_t vmaxq_f32(float32x4_t a, float32x4_t b) {
  NEON_EMU_MAP4(float32x4_t, neon_emu::fmax1(a.v[i], b.v[i]));
}
static inline float32x4_t vminq_f32(float32x4_t a, float32x4_t b) {
  NEON_EMU_MAP4(float32x4_t, neon_emu::fmin1(a.v[i], b.v[i]));
}
static inline float vmaxvq_f32(float32x4_t a) {
  return neon_emu::fmax1(neon_emu::fmax1(a.v[0], a.v[1]), neon_emu::fmax1(a.v[2], a.v[3]));
}
// a + b * c and a - b * c, one rounding
static inline float32x4_t vfmaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) {
  NEON_EMU_MAP4(float32x4_t, std::fmaf(b.v[i], c.v[i], a.v[i]));
}
static inline float32x4_t vfmsq_f32(float32x4_t a, float32x4_t b, float32x4_t c) {
  NEON_EMU_MAP4(float32x4_t, std::fmaf(-b.v[i], c.v[i], a.v[i]));
}
static inline float32x4_t vrndnq_f32(float32x4_t a) { NEON_EMU_MAP4(float32x4_t, std::nearbyintf(a.v[i])); }
static inline int32x4_t vcvtq_s32_f32(float32x4_t a) { NEON_EMU_MAP4(int32x4_t, (int32_t)a.v[i]); }           // toward 0
static inline int32x4_t vcvtnq_s32_f32(float32x4_t a) { NEON_EMU_MAP4(int32x4_t, (int32_t)std::lrintf(a.v[i])); }
static inline float32x4_t vcvtq_f32_s32(int32x4_t a) { NEON_EMU_MAP4(float32x4_t, (float)a.v[i]); }
static inline float32x4_t vbslq_f32(uint32x4_t m, float32x4_t a, float32x4_t b) {
  const uint32x4_t ua = neon_emu::cast<uint32x4_t>(a), ub = neon_emu::cast<uint32x4_t>(b);
  uint32x4_t r;
  for (int i = 0; i < 4; ++i) r.v[i] = (ua.v[i] & m.v[i]) | (ub.v[i] & ~m.v[i]);
  return neon_emu::cast<float32x4_t>(r);
}

// ---- integers
static inline int32x4_t vaddq_s32(int32x4_t a, int32x4_t b) {
  NEON_EMU_MAP4(int32x4_t, (int32_t)((uint32_t)a.v[i] + (uint32_t)b.v[i]));
}
static inline uint32x4_t vaddq_u32(uint32x4_t a, uint32x4_t b) { NEON_EMU_MAP4(uint32x4_t, a.v[i] + b.v[i]); }
static inline uint32x4_t vandq_u32(uint32x4_t a, uint32x4_t b) { NEON_EMU_MAP4(uint32x4_t, a.v[i] & b.v[i]); }
static inline int32x4_t vmaxq_s32(int32x4_t a, int32x4_t b) { NEON_EMU_MAP4(int32x4_t, a.v[i] > b.v[i] ? a.v[i] : b.v[i]); }
static inline int32x4_t vminq_s32(int32x4_t a, int32x4_t b) { NEON_EMU_MAP4(int32x4_t, a.v[i] < b.v[i] ? a.v[i] : b.v[i]); }
static inline uint32x4_t vshrq_n_u32(uint32x4_t a, int n) { NEON_EMU_MAP4(uint32x4_t, a.v[i] >> n); }
static inline uint32x4_t vmovl_u16(uint16x4_t a) { NEON_EMU_MAP4(uint32x4_t, (uint32_t)a.v[i]); }
static inline uint32x4_t vshlq_n_u32(uint32x4_t a, int n) { NEON_EMU_MAP4(uint32x4_t, a.v[i] << n); }
static inline uint16x4_t vshrn_n_u32(uint32x4_t a, int n) { NEON_EMU_MAP4(uint16x4_t, (uint16_t)(a.v[i] >> n)); }
static inline int32x4_t vshlq_n_s32(int32x4_t a, int n) { NEON_EMU_MAP4(int32x4_t, (int32_t)((uint32_t)a.v[i] << n)); }
static inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) { NEON_EMU_MAPN(uint8x16_t, 16, (uint8_t)(a.v[i] & b.v[i])); }
static inline uint8x16_t vaddq_u8(uint8x16_t a, uint8x16_t b) { NEON_EMU_MAPN(uint8x16_t, 16, (uint8_t)(a.v[i] + b.v[i])); }
static inline uint8x16_t vshrq_n_u8(uint8x16_t a, int n) { NEON_EMU_MAPN(uint8x16_t, 16, (uint8_t)(a.v[i] >> n)); }
static inline uint8x8_t vand_u8(uint8x8_t a, uint8x8_t b) { NEON_EMU_MAPN(uint8x8_t, 8, (uint8_t)(a.v[i] & b.v[i])); }
static inline uint8x8_t vorr_u8(uint8x8_t a, uint8x8_t b) { NEON_EMU_MAPN(uint8x8_t, 8, (uint8_t)(a.v[i] | b.v[i])); }
static inline uint8x8_t vmin_u8(uint8x8_t a, uint8x8_t b) { NEON_EMU_MAPN(uint8x8_t, 8, a.v[i] < b.v[i] ? a.v[i] : b.v[i]); }
static inline uint8x8_t vtst_u8(uint8x8_t a, uint8x8_t b) { NEON_EMU_MAPN(uint8x8_t, 8, (uint8_t)((a.v[i] & b.v[i]) ? 0xFF : 0)); }
static inline uint8x8_t vshl_n_u8(uint8x8_t a, int n) { NEON_EMU_MAPN(uint8x8_t, 8, (uint8_t)(a.v[i] << n)); }
static inline uint8x8_t vshr_n_u8(uint8x8_t a, int n) { NEON_EMU_MAPN(uint8x8_t, 8, (uint8_t)(a.v[i] >> n)); }
static inline int64x2_t vzip1q_s64(int64x2_t a, int64x2_t b) { int64x2_t r = {{a.v[0], b.v[0]}}; return r; }
static inline int64x2_t vzip2q_s64(int64x2_t a, int64x2_t b) { int64x2_t r = {{a.v[1], b.v[1]}}; return r; }
static inline int32x4_t vpaddq_s32(int32x4_t a, int32x4_t b) {
  int32x4_t r = {{a.v[0] + a.v[1], a.v[2] + a.v[3], b.v[0] + b.v[1], b.v[2] + b.v[3]}};
  return r;
}
static inline int8x16_t vextq_s8(int8x16_t a, int8x16_t b, int n) {
  NEON_EMU_MAPN(int8x16_t, 16, i + n < 16 ? a.v[i + n] : b.v[i + n - 16]);
}
// table lookups: an index past the table gives 0
static inline int8x16_t vqtbl1q_s8(int8x16_t t, uint8x16_t idx) {
  NEON_EMU_MAPN(int8x16_t, 16, idx.v[i] < 16 ? t.v[idx.v[i]] : (int8_t)0);
}
static inline uint8x16_t vqtbl1q_u8(uint8x16_t t, uint8x16_t idx) {
  NEON_EMU_MAPN(uint8x16_t, 16, idx.v[i] < 16 ? t.v[idx.v[i]] : (uint8_t)0);
}
// r[i] += sum over k < 4 of a[4 i + k] * b[4 i + k]
static inline int32x4_t vdotq_s32(int32x4_t r, int8x16_t a, int8x16_t b) {
  for (int i = 0; i < 4; ++i)
    for (int k = 0; k < 4; ++k) r.v[i] += (int32_t)a.v[4 * i + k] * (int32_t)b.v[4 * i + k];
  return r;
}
// r[2 i + j] += sum over k < 8 of a[8 i + k] * b[8 j + k]
static inline int32x4_t vmmlaq_s32(int32x4_t r, int8x16_t a, int8x16_t b) {
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      for (int k = 0; k < 8; ++k) r.v[2 * i + j] += (int32_t)a.v[8 * i + k] * (int32_t)b.v[8 * j + k];
  return r;
}
