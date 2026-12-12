// K31_MERGE_CPU (docs/merge-cpu.md): a promoted expert's row from its two records, on a Grace core: the bytes that
// stager2.py's merge_kernel writes.
//   hi   the 2 high bits of every weight, four a byte (a hi2 record's code bytes)
//   lo   the 2 low bits likewise, then the scale bytes of w13 and w2 (a lo2 record)
//   out  w13's codes, w2's codes (4 bits a weight), w13's scales, w2's: four arrays; the scales as int32 words of four bytes
//        (as they come) or, sf6, 6-bit codes in the MegaMoE fork's layout 2 (12 bytes for the 16 of four rows)
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// n bytes of each record -> 2 n bytes: nibble k of a byte pair = (hi's code k) << 2 | (lo's)
static void expand(const uint8_t *hi, const uint8_t *lo, uint8_t *out, size_t n) {
  const uint8x16_t a = vdupq_n_u8(0x03), b = vdupq_n_u8(0x0C), c = vdupq_n_u8(0x30), d = vdupq_n_u8(0xC0);
  for (size_t i = 0; i < n; i += 64) {
    __builtin_prefetch(hi + i + 2048);
    __builtin_prefetch(lo + i + 2048);
    for (size_t j = i; j < i + 64; j += 16) {
      const uint8x16_t x = vld1q_u8(hi + j), y = vld1q_u8(lo + j);
      uint8x16x2_t o;
      o.val[0] = vorrq_u8(vorrq_u8(vshlq_n_u8(vandq_u8(x, a), 2), vandq_u8(y, a)),
                          vorrq_u8(vshlq_n_u8(vandq_u8(x, b), 4), vshlq_n_u8(vandq_u8(y, b), 2)));
      o.val[1] = vorrq_u8(vorrq_u8(vshrq_n_u8(vandq_u8(x, c), 2), vshrq_n_u8(vandq_u8(y, c), 4)),
                          vorrq_u8(vandq_u8(x, d), vshrq_n_u8(vandq_u8(y, d), 2)));
      vst2q_u8(out + 2 * j, o);
    }
  }
}

static inline uint32_t pack4(uint32_t w) {
  return (w & 0x3Fu) | ((w >> 2) & 0xFC0u) | ((w >> 4) & 0x3F000u) | ((w >> 6) & 0xFC0000u);
}

// the scale words of one tensor (n rows x kq K groups, word kq * n + P) into 6-bit codes (stager2.py's put16)
static void scales6(const uint8_t *in, uint8_t *out, int n, int kq_n, uint32_t e0w) {
  for (int kq = 0; kq < kq_n; kq++)
    for (int P = 0; P < n; P += 4) {
      uint32_t w[4], d[3];
      memcpy(w, in + ((size_t)kq * n + P) * 4, 16);
      const uint32_t p0 = pack4(w[0] - e0w), p1 = pack4(w[1] - e0w), p2 = pack4(w[2] - e0w), p3 = pack4(w[3] - e0w);
      d[0] = p0 | (p1 << 24);
      d[1] = (p1 >> 8) | (p2 << 16);
      d[2] = (p2 >> 16) | (p3 << 8);
      memcpy(out + ((size_t)(P >> 7) * kq_n + kq) * 384 + (size_t)((P & 127) >> 2) * 12, d, 12);
    }
}

extern "C" {

// c13, c2: code bytes of w13 and w2 in a record; n / kq: scale rows and K groups; e0: the 6-bit codes' offset
int cpumerge(const uint8_t *hi, const uint8_t *lo, uint8_t *o13, uint8_t *o2, uint8_t *os13, uint8_t *os2, size_t c13,
             size_t c2, int n13, int n2, int kq13, int kq2, int sf6, int e0) {
  if (c13 % 64 || c2 % 64 || n13 % 128 || n2 % 128) return 1;
  expand(hi, lo, o13, c13);
  expand(hi + c13, lo + c13, o2, c2);
  const uint8_t *s = lo + c13 + c2;
  const size_t s13 = (size_t)n13 * kq13 * 4, s2 = (size_t)n2 * kq2 * 4;
  if (sf6) {
    const uint32_t w = (uint32_t)e0 * 0x01010101u;
    scales6(s, os13, n13, kq13, w);
    scales6(s + s13, os2, n2, kq2, w);
  } else {
    memcpy(os13, s, s13);
    memcpy(os2, s + s13, s2);
  }
  return 0;
}

}  // extern "C"
