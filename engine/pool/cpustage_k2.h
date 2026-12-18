// derpk31pro Grace pool: records with packed block scales (format hi2-k2; k31_engine/recfmt.py is the reference).
//
// A hi2-k2 record holds the hi2-k1 record's code bytes at the same offsets; only the block scales are stored
// differently. For w13 then w2, the tensor's scale rows in units of 512 consecutive rows:
//     [512 base bytes]           base of scale row 512 u + r
//     [16 x uint32 entries]      exceptions: row in unit | K-block << 9 | stored byte << 16, unused 0xFFFFFFFF; the
//                                tile of rows 128 g .. 128 g + 127 owns entries 4 g .. 4 g + 3
//     [kq x 512 code bytes]      byte (q, r): the four K-blocks 4 q .. 4 q + 3 of row r, block j in bits 2 j, 2 j + 1;
//                                stored byte = base + code (an exception's code is 0)
// then one uint32 status word per tile (0 for a usable record) and zeros up to a multiple of 4096.
//
// The pool reads such a record in one of two ways, both giving the kernel the 4-byte scale word (K-blocks 4 q ..
// 4 q + 3 of one weight row) that the hi2-k1 record holds, so every result keeps its bits:
//   in place   k2_word(): base x 0x01010101 + the code byte's four fields spread to four bytes; a tile's exception
//              entries are looked at once per weight-row pair and patched in where one names the row
//   unpacked   k2_unpack_tile(): a tile's scales written in the hi2-k1 layout into a scratch buffer, which the
//              hi2-k1 kernels then read
// k2_encode() (scalar, canonical: the bytes recfmt.k1_to_k2 writes) is for the tests and the bench.
#pragma once
#include <cstdint>
#include <cstring>

namespace cpustage {

constexpr int K2_UNIT_ROWS = 512, K2_TILE_ROWS = 128, K2_EXC_TILE = 4;
constexpr int K2_EXC = K2_EXC_TILE * (K2_UNIT_ROWS / K2_TILE_ROWS);      // entries per unit: 16
constexpr int K2_HEAD = K2_UNIT_ROWS + 4 * K2_EXC;                      // bases + entries before a unit's code bytes: 576
constexpr uint32_t K2_EMPTY = 0xFFFFFFFFu;

constexpr int k2_unit_bytes(int kq) { return K2_HEAD + kq * K2_UNIT_ROWS; }

// The code byte of four K-blocks -> their four 2-bit offsets, one per byte (block j in byte j).
static inline uint32_t k2_spread(uint32_t c) {
  c = (c | (c << 12)) & 0x000F000Fu;
  return (c | (c << 6)) & 0x03030303u;
}

// The scale word of scale row `rr` (in its unit `un`) for K-block quad q, exceptions not applied.
static inline uint32_t k2_word(const uint8_t* un, int rr, int q) {
  return (uint32_t)un[rr] * 0x01010101u + k2_spread(un[K2_HEAD + (size_t)q * K2_UNIT_ROWS + rr]);
}

// True when the tile that holds scale row rr of unit `un` has an exception entry.
static inline bool k2_tile_has_exc(const uint8_t* un, int rr) {
  uint64_t a, b;
  const uint8_t* e = un + K2_UNIT_ROWS + 16 * (rr >> 7);
  std::memcpy(&a, e, 8);
  std::memcpy(&b, e + 8, 8);
  return (a & b) != ~0ull;
}

// The tile's entries applied to the word of (rr, q).
static inline uint32_t k2_patch(uint32_t w, const uint8_t* un, int rr, int q) {
  const uint8_t* e = un + K2_UNIT_ROWS + 16 * (rr >> 7);
  for (int i = 0; i < K2_EXC_TILE; ++i) {
    uint32_t v;
    std::memcpy(&v, e + 4 * i, 4);
    if (v == K2_EMPTY || (int)(v & 511u) != rr) continue;
    const int k = (int)((v >> 9) & 127u);
    if ((k >> 2) != q) continue;
    const int sh = 8 * (k & 3);
    w = (w & ~(0xFFu << sh)) | (((v >> 16) & 0xFFu) << sh);
  }
  return w;
}

// Tile `tile` (128 scale rows) of one tensor's packed section `sec` (units of `unit` bytes, kq K-block quads, `rows`
// scale rows in all) into the hi2-k1 layout at dst ([kq][rows][4]). Tiles write disjoint bytes.
static inline void k2_unpack_tile(const uint8_t* sec, int unit, int kq, int rows, int tile, uint8_t* dst) {
  const uint8_t* un = sec + (size_t)(tile >> 2) * (size_t)unit;
  const int r0 = (tile & 3) * K2_TILE_ROWS;                  // the tile's first row in its unit
  const size_t sq = (size_t)rows * 4;
  uint8_t* d0 = dst + (size_t)tile * K2_TILE_ROWS * 4;
  const uint8x16_t m3 = vdupq_n_u8(3);
  for (int q = 0; q < kq; ++q) {
    const uint8_t* cb = un + K2_HEAD + (size_t)q * K2_UNIT_ROWS + r0;
    uint8_t* d = d0 + (size_t)q * sq;
    for (int i = 0; i < K2_TILE_ROWS; i += 16) {
      const uint8x16_t b = vld1q_u8(un + r0 + i), c = vld1q_u8(cb + i);
      uint8x16x4_t o;
      o.val[0] = vaddq_u8(b, vandq_u8(c, m3));
      o.val[1] = vaddq_u8(b, vandq_u8(vshrq_n_u8(c, 2), m3));
      o.val[2] = vaddq_u8(b, vandq_u8(vshrq_n_u8(c, 4), m3));
      o.val[3] = vaddq_u8(b, vshrq_n_u8(c, 6));
      vst4q_u8(d + 4 * i, o);
    }
  }
  const uint8_t* e = un + K2_UNIT_ROWS + 16 * (tile & 3);
  for (int i = 0; i < K2_EXC_TILE; ++i) {
    uint32_t v;
    std::memcpy(&v, e + 4 * i, 4);
    if (v == K2_EMPTY) continue;
    const int rr = (int)(v & 511u), k = (int)((v >> 9) & 127u);
    if ((rr >> 7) != (tile & 3) || (k >> 2) >= kq) continue;          // an entry outside its tile: not this tile's
    dst[(size_t)(k >> 2) * sq + ((size_t)(tile >> 2) * K2_UNIT_ROWS + (size_t)rr) * 4 + (size_t)(k & 3)] =
        (uint8_t)(v >> 16);
  }
}

// One tensor's hi2-k1 scales src [kq][rows][4] -> its packed section dst (rows / 512 units) and one status word per
// tile (exceptions the tile could not hold). Canonical: a row's base is its lowest byte when the row spans at most
// four values, else the lowest s in [min, max - 3] whose window [s, s + 3] holds the most bytes; a tile's entries are
// sorted by (row, K-block). Returns the sum of the status words. Scalar (tests, the bench's bank).
static inline long k2_encode_tensor(const uint8_t* src, int kq, int rows, uint8_t* dst, uint32_t* status) {
  const int unit = k2_unit_bytes(kq), nk = 4 * kq;
  const size_t sq = (size_t)rows * 4;
  long over = 0;
  for (int t = 0; t < rows / K2_TILE_ROWS; ++t) status[t] = 0;
  for (int u = 0; u < rows / K2_UNIT_ROWS; ++u) {
    uint8_t* un = dst + (size_t)u * (size_t)unit;
    std::memset(un + K2_UNIT_ROWS, 0xFF, 4 * K2_EXC);
    int used[K2_UNIT_ROWS / K2_TILE_ROWS] = {0, 0, 0, 0};
    for (int rr = 0; rr < K2_UNIT_ROWS; ++rr) {
      const size_t row = (size_t)u * K2_UNIT_ROWS + (size_t)rr;
      uint8_t v[512];
      int lo = 255, hi = 0;
      for (int k = 0; k < nk; ++k) {
        v[k] = src[(size_t)(k >> 2) * sq + row * 4 + (size_t)(k & 3)];
        lo = v[k] < lo ? v[k] : lo;
        hi = v[k] > hi ? v[k] : hi;
      }
      int base = lo;
      if (hi - lo > 3) {
        int best = -1;
        for (int s = lo; s <= hi - 3; ++s) {
          int c = 0;
          for (int k = 0; k < nk; ++k) c += v[k] >= s && v[k] <= s + 3;
          if (c > best) { best = c; base = s; }
        }
      }
      un[rr] = (uint8_t)base;
      const int g = rr / K2_TILE_ROWS;
      for (int q = 0; q < kq; ++q) {
        uint32_t code = 0;
        for (int j = 0; j < 4; ++j) {
          const int k = 4 * q + j, off = (int)v[k] - base;
          if (off < 0 || off > 3) {
            if (used[g] < K2_EXC_TILE) {
              const uint32_t ent = (uint32_t)rr | ((uint32_t)k << 9) | ((uint32_t)v[k] << 16);
              std::memcpy(un + K2_UNIT_ROWS + 16 * g + 4 * used[g], &ent, 4);
              ++used[g];
            } else {
              ++status[(u * K2_UNIT_ROWS + rr) / K2_TILE_ROWS];
              ++over;
            }
          } else {
            code |= (uint32_t)off << (2 * j);
          }
        }
        un[K2_HEAD + (size_t)q * K2_UNIT_ROWS + rr] = (uint8_t)code;
      }
    }
  }
  return over;
}

}  // namespace cpustage
