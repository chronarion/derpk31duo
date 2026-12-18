// derpk31pro r13: the Grace pool's mailbox with a ring of job slots (UNCOMPILED; replaces r12/cpustage_seg.h when the
// pool serves late jobs). r12's segment has one request and one result because a layer's finish ended before the next
// layer's job was written. A late job (deadline: the next layer's attention end, ~145 us after its tag in a KDA layer,
// ~200 us before an MLA layer) is still running when the next layer publishes its own, so jobs and results get
// CPUSEG2_NSLOT slots, used round-robin by sequence number, and the pool runs them in order instead of abandoning the
// running one when the door changes.
//
//   GB300 (send kernel, one CTA):  seq = st->seq + 1; s = seq % NSLOT; writes JOB[s], XQ[s], XE[s], fence, then
//                                  DOOR = tag(seq, layer, rows) with st.release.sys; st->tag[s] = tag
//   pool thread 0:                 next = last_seq + 1 while next <= seq(DOOR): the job in slot next % NSLOT, checked
//                                  against its own header tag (JOB[s].tag == tag(next, ..): a slot overwritten by a job
//                                  NSLOT later is skipped), barriers as r12, rows into RES[s], DONE[s] = its tag (release)
//   GB300 (late_land, one CTA):    bounded wait for DONE[slot] == st->tag[slot]; rows from RES[slot]
//
// A job is dropped without rows when the door is already >= NSLOT - 1 jobs ahead of it (its landing has timed out).
// One class of job per layer and call in this version: `flags & CPUJOB2_ONTIME` marks a job whose rows the same
// layer's finish adds on time (r12's tier; at most CPUSEG_PMAX_ONTIME records), otherwise the rows are a late share.
// A layer that wants both sends two jobs (the on-time one first).
#pragma once
#include <stdint.h>

#if defined(__CUDACC__)
#define CPUSEG_FN __host__ __device__
#else
#define CPUSEG_FN
#endif

#define CPUSEG2_MAGIC 0x3253555043313343ull /* "C31CPUS2" */
#define CPUSEG_ST_ERROR 1ull

enum {
  CPUSEG_MAXT = 8,            // rows of a call
  CPUSEG2_PMAX = 8,           // records of a job (late jobs: up to 7 before an MLA layer)
  CPUSEG_PMAX_ONTIME = 4,
  CPUSEG_H = 3584,
  CPUSEG_KB = 112,
  CPUSEG2_NSLOT = 4,
};

enum {
  CPUSEG2_JOB_BYTES = 512,                                              // CpuJob2, padded
  CPUSEG2_X_BYTES = CPUSEG_MAXT * CPUSEG_H + CPUSEG_MAXT * CPUSEG_KB,   // int8 rows (row-planar) + exponent bytes: 29,568
  CPUSEG2_RES_BYTES = CPUSEG_MAXT * CPUSEG_H * 4,                       // float32 rows: 114,688
};

// Byte offsets; control words own whole 128 B lines (one writer per line).
enum {
  CPUSEG2_OFF_MAGIC = 0,
  CPUSEG2_OFF_DOOR = 128,                                   // u64 tag of the newest job (GB300 -> pool)
  CPUSEG2_OFF_STATE = 256,                                  // pool counters, as r12 (+56 u64 jobs dropped as stale)
  CPUSEG2_OFF_DONE = 512,                                   // NSLOT x 128 B: u64 done tag, u64 status (pool -> GB300)
  CPUSEG2_OFF_JOB = 4096,                                   // NSLOT x CPUSEG2_JOB_BYTES
  CPUSEG2_OFF_X = 8192,                                     // NSLOT x CPUSEG2_X_BYTES (rounded up to 32,768 each)
  CPUSEG2_X_STRIDE = 32768,
  CPUSEG2_OFF_RES = 8192 + CPUSEG2_NSLOT * 32768,           // 139,264: NSLOT x CPUSEG2_RES_BYTES
  CPUSEG2_OFF_END2 = 8192 + CPUSEG2_NSLOT * 32768 + CPUSEG2_NSLOT * 114688 + 57344,   // 655,360: the r13 segment's end
};

// ---- The anytime job (derpk31duo 1.9, design review 25 sections 1.2-1.6; CPUJOB3_ANYTIME in the header's flags). The
// post (late.cu late_post, one CTA) writes the header with n_pick 0 and the call's candidate picks into CAND[s] (per
// pick: its row, expert, bank record and routing weight; an expert at most once a row), the quantized rows into X[s]
// as before, then the door. The pool merges the picks by expert, orders the experts by value (the sum over rows t of
// roww[t] x w^2, ties to the lower expert id), and computes at most `cap` of them, one record after another with all
// its threads; after record k (1-based) it publishes
//     PREFIX[s][k - 1] = bf16(S_k - M_k)   [T][H] bf16, rows t < T
// S_k: the first k records' outputs, each rounded to bfloat16, summed in order in float32 (the same bits as a job of
// those k picks); M_k: their share of the on-time mean, the sum over the same records of w x mean[e] (float32, one
// product and one sum at a time; the layer's table, cpustage_set_mean; none: 0), and then the progress word
//     PROG[s] = (seq << 8) | (final << 7) | k          (release; final: no record follows)
// in the third u64 of DONE[s]'s line. The taker (late.cu late_take; later a proxy thread) reads PROG[s] once, copies
// PREFIX[s][k - 1] when it holds its job's seq with k >= 1 (zeros otherwise), and writes TAKEN[s] = (seq << 8) | k;
// the pool stops the job when it sees it (between records, and inside one at the next unit: that record is not
// published). DONE[s]'s tag is released when the job ends (taken, all records published, or refused), as before.
enum {
  CPUSEG3_CMAX = 128,                                       // candidate picks a job (8 rows x 16 picks)
  CPUSEG3_CAPMAX = 4,                                       // records a job at most
  CPUSEG3_CAND_BYTES = 2048,                                // CpuCand3, padded
  CPUSEG3_PREFIX_BYTES = CPUSEG_MAXT * CPUSEG_H * 2,        // bf16 rows: 57,344
  CPUSEG3_PROG_OFF = 16,                                    // PROG[s]: byte 16 of DONE[s]'s line (pool -> taker)
  CPUSEG3_OFF_TAKEN = CPUSEG2_OFF_END2,                     // NSLOT x 128 B: u64 taken word (taker -> pool)
  CPUSEG3_OFF_CAND = CPUSEG2_OFF_END2 + 4096,               // NSLOT x CPUSEG3_CAND_BYTES
  CPUSEG3_OFF_PREFIX = CPUSEG2_OFF_END2 + 16384,            // 671,744: NSLOT x CAPMAX x CPUSEG3_PREFIX_BYTES
  CPUSEG2_BYTES = 1638400,                                  // 25 x 64 KiB pages (PREFIX ends at 1,589,248)
};
#define CPUJOB3_ANYTIME 128u

struct CpuCandPick3 {
  uint8_t row;                              // t < T
  uint8_t pad;
  uint16_t expert;                          // the expert id (the mean table's row)
  int32_t slot;                             // its bank record
  float w;                                  // its routing weight in row t
};
struct CpuCand3 {
  uint32_t n;                               // candidate picks (1..CPUSEG3_CMAX)
  uint32_t cap;                             // records the pool may compute (1..CPUSEG3_CAPMAX)
  float roww[CPUSEG_MAXT];                  // the chance row t is kept (the value's row weight; 1 when unset)
  uint32_t pad[6];
  struct CpuCandPick3 c[CPUSEG3_CMAX];      // in pick order (row-major)
};                                           // 64 + 128 x 12 = 1,600 B

CPUSEG_FN static inline uint64_t cpuseg_prog(uint64_t seq, uint32_t k, uint32_t final_) {
  return (seq << 8) | ((uint64_t)(final_ ? 1u : 0u) << 7) | (uint64_t)(k & 0x7F);
}

CPUSEG_FN static inline uint64_t cpuseg_tag(uint64_t seq, uint32_t layer, uint32_t rows) {
  return (seq << 16) | ((uint64_t)(layer & 0xFF) << 8) | (rows & 0xFF);
}
CPUSEG_FN static inline uint64_t cpuseg_seq(uint64_t tag) { return tag >> 16; }

struct CpuJob2 {
  uint64_t tag;                             // this job's own tag (the pool checks it against the sequence it expects)
  uint32_t n_pick;                          // 1..CPUSEG2_PMAX records
  uint32_t n_rows;                          // T
  uint32_t layer;
  uint32_t flags;                           // CPUJOB_OUT_BF16 | CPUJOB_NO_BF16 (r12) | CPUJOB2_ONTIME
  float alpha, beta;
  int32_t e_min;
  uint32_t pad;
  int32_t slot[CPUSEG2_PMAX];               // bank record index of pick p
  float w[CPUSEG2_PMAX][CPUSEG_MAXT];       // routing weight of row t for pick p; 0 = the row does not use it
};                                           // 8 + 16 + 8 + 8 + 32 + 256 = 328 B
#define CPUJOB_OUT_BF16 1u
#define CPUJOB_NO_BF16 2u
#define CPUJOB2_ONTIME 4u

CPUSEG_FN static inline int cpuseg_planar(int k) { return (k & ~31) + 8 * (k & 3) + ((k & 31) >> 2); }

#ifdef __cplusplus
#define CPUSEG2_SA static_assert
#else
#define CPUSEG2_SA _Static_assert
#endif
CPUSEG2_SA(sizeof(struct CpuJob2) <= CPUSEG2_JOB_BYTES, "job header");
CPUSEG2_SA(CPUSEG2_X_BYTES <= CPUSEG2_X_STRIDE, "activation slot");
CPUSEG2_SA(CPUSEG2_OFF_RES + CPUSEG2_NSLOT * CPUSEG2_RES_BYTES <= CPUSEG2_OFF_END2, "segment size");
CPUSEG2_SA(CPUSEG2_BYTES % 65536 == 0, "whole 64 KiB pages");
CPUSEG2_SA(sizeof(struct CpuCandPick3) == 12 && sizeof(struct CpuCand3) <= CPUSEG3_CAND_BYTES, "candidate list");
CPUSEG2_SA(CPUSEG3_OFF_TAKEN + CPUSEG2_NSLOT * 128 <= CPUSEG3_OFF_CAND, "taken words");
CPUSEG2_SA(CPUSEG3_OFF_CAND + CPUSEG2_NSLOT * CPUSEG3_CAND_BYTES <= CPUSEG3_OFF_PREFIX, "candidate lists");
CPUSEG2_SA(CPUSEG3_OFF_PREFIX + CPUSEG2_NSLOT * CPUSEG3_CAPMAX * CPUSEG3_PREFIX_BYTES <= CPUSEG2_BYTES, "prefixes");
CPUSEG2_SA(CPUSEG3_OFF_PREFIX % 4096 == 0 && CPUSEG3_PREFIX_BYTES % 4096 == 0, "prefix rows page-aligned");
