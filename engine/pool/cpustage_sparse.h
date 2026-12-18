// derpk31pro Grace pool: sparse jobs. Optional fields of a job in the cpustage_seg2.h segment (that file is unchanged):
// the pool then computes only part of each record's 3,072 hidden neurons. Plain C, so that the GB300's send can read
// it too.
//
// A job is sparse when its flags carry one of the bits below. Every bit zero = a full job, as before: today's sender
// writes none of them, zeroes the job slot behind its header and sets `pad` to 0.
//
//   Masks. A neuron mask is CPUJOB_MASK_WORDS (96) uint32 words: bit (n & 31) of word (n >> 5) set = hidden neuron n
//   of the record is computed. A unit is 32 consecutive neurons (the 64 weight rows of linear 1 that the pool reads
//   as one piece = one K-block of linear 2); a unit mask is 3 words, bit (u & 31) of word (u >> 5) = unit u. A pick's
//   mask is the AND of every source its job names (a missing source = all ones):
//     CPUJOB_MASK_TABLE    row `slot` (the pick's bank record) of the layer's table (cpustage_set_masks); a layer
//                          without a table: all ones
//     CPUJOB_MASK_UNITS    uint32 [PMAX][3] at byte CPUJOB_OFF_UMASK of the job slot (after CpuJob2)
//     CPUJOB_MASK_NEURONS  uint32 [PMAX][96] at byte CPUSEG2_X_OFF_NMASK of the job's activation slot (after its
//                          exponent bytes)
//   Gate first. CPUJOB_GATE_KEEP: CpuJob2.pad = k (1..16; 16 = every pair, another value is refused). Per pick and
//   unit the pool computes the gate rows of the masked-in neurons, ranks the unit's 16 neuron pairs (neurons 2 i,
//   2 i + 1: the two share their weight-row pairs) by the largest |gate factor| of their masked-in neurons over the
//   pick's rows (ties: lower pair first), and computes the up rows of the first k pairs only.
//
// Arithmetic: a neuron that is masked out, or whose pair the gate-first rule drops, has the activation +0 on every
// row; everything else is the full job's arithmetic on that activation vector (the quantizer sees the zeros: a K-block
// of 32 zeros has the exponent byte e_min + 128 and contributes exactly nothing to linear 2). What the pool skips
// because of it does not change a bit of the result: weight-row pairs of linear 1 whose two neurons are both zero;
// in linear 2, K-blocks whose 32 neurons are, and inside a K-block the planes (neurons 4 i + p of the unit, p = 0..3)
// whose eight neurons are.
//
// What a mask saves (the full job: two thirds of its work in linear 1, one third in linear 2): linear 1 by the neuron
// pairs with a kept neuron; linear 2 by the units with one, and inside a unit by the planes with one. Pair i of a unit
// lies in planes 0 and 1 when i is even and in planes 2 and 3 when it is odd, so kept pairs of one parity leave half
// of the unit's planes to read.
#pragma once
#include <stdint.h>

#include "cpustage_seg2.h"

#define CPUJOB_MASK_TABLE 8u
#define CPUJOB_MASK_UNITS 16u
#define CPUJOB_MASK_NEURONS 32u
#define CPUJOB_GATE_KEEP 64u
#define CPUJOB_SPARSE_BITS (CPUJOB_MASK_TABLE | CPUJOB_MASK_UNITS | CPUJOB_MASK_NEURONS | CPUJOB_GATE_KEEP)

enum {
  CPUJOB_NEURONS = 3072,
  CPUJOB_UNITS = 96,
  CPUJOB_UNIT_PAIRS = 16,                    // neuron pairs of a unit
  CPUJOB_MASK_WORDS = 96,
  CPUJOB_UMASK_WORDS = 3,
  CPUJOB_OFF_UMASK = 328,                    // sizeof(CpuJob2)
  CPUSEG2_X_OFF_NMASK = CPUSEG2_X_BYTES,     // 29,568
};

CPUSEG2_SA((int)CPUJOB_OFF_UMASK >= (int)sizeof(struct CpuJob2), "unit masks follow the header");
CPUSEG2_SA((int)CPUJOB_OFF_UMASK + 4 * (int)CPUJOB_UMASK_WORDS * (int)CPUSEG2_PMAX <= (int)CPUSEG2_JOB_BYTES,
           "unit masks fit the job slot");
CPUSEG2_SA((int)CPUSEG2_X_OFF_NMASK + 4 * (int)CPUJOB_MASK_WORDS * (int)CPUSEG2_PMAX <= (int)CPUSEG2_X_STRIDE,
           "neuron masks fit the activation slot");
CPUSEG2_SA(32 * (int)CPUJOB_MASK_WORDS == (int)CPUJOB_NEURONS && 32 * (int)CPUJOB_UNITS == (int)CPUJOB_NEURONS,
           "mask geometry");
