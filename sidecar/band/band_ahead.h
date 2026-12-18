// K31_BAND_AHEAD_MODE (round 24 item 4(a)): the read-ahead's list by score instead of by recency. Plain C++ reference
// of what rtxband_svc.cu's poller computes with its threads (ACT_AHEAD at modes 1 and 2, the follower table's update
// beside a call, its reset when a slot is repacked); the kernel's lists must equal these (sidecar/tests/test_ahead_mode.py
// on the GPU, tests/test_ahead_mode_cpu.py against a Python model on the CPU). Mode 0 is today's list
// (rtxband_svc.cu's own loop, unchanged): the last step's call by rank, then the three before interleaved by rank.
//
// A layer's history: its last AH_DEPTH calls' work lists (store slots, heaviest first), newest first.
// mode 1  score(slot) = sum over the history's calls that hold it of AH_W[k] (k = 0 newest; 1024 x g^k, g = decay / 1024,
//         at most `depth` calls); candidates in the order (call k, rank r); a slot's key is its score << 9 | (511 - i),
//         i its first place in that order (a newer call, then a better rank, wins a tie); the list: the `most` largest
//         keys, largest first.
// mode 2  mode 1's candidates, then the followers of the last call's slots (the layer before): per slot f of it, its
//         AH_FOL entries (a slot of the next layer and a count, learned from the RTX's own calls); a follower's weight
//         = count x 1024 / n(f) (n(f): the times f was learned from); score = history x 1024 / (the largest history
//         score) + followers x 1024 / (the largest follower score) (the history part 0 when there is none); with no
//         follower at all, mode 1's score.
// The table: per store slot AH_FOL words (count << 16 | (next slot + 1); 0 = empty) and n(f). Learning, at a call of layer
// L whose call before was of layer L - 1 (the station's order: one call a layer a step at C1): for every slot f of that
// call, for every slot e of this one in order: a word with e counts one more (at most 0xFFFF); else the smallest count's
// word (the first such) becomes (that count + 1, e). Then n(f) + 1; at AH_AGE every count and n(f) halve. A slot that
// gets a new record (a repack) forgets its words and n.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define BANDAH_FN __host__ __device__
#else
#define BANDAH_FN
#endif

namespace bandah {

constexpr int AH_DEPTH = 8;            // calls of history a layer
constexpr int AH_MAXE = 16;            // experts a call (band_core.cuh's MAXE)
constexpr int AH_FOL = 8;              // follower words a slot
constexpr int AH_CAND = AH_DEPTH * AH_MAXE + AH_MAXE * AH_FOL;     // 256 candidates: history, then followers
constexpr uint32_t AH_AGE = 512;       // n(f) at which a slot's counts halve

// 1024 x g^k for k = 0 .. AH_DEPTH - 1, rounded (g = decay / 1024)
BANDAH_FN inline void ah_weights(int decay, int* w) {
  double g = decay / 1024.0, x = 1024.0;
  for (int k = 0; k < AH_DEPTH; k++) {
    w[k] = (int)(x + 0.5);
    x *= g;
  }
}

// Learning (see above): prev = the call before's slots (n_prev), cur = this call's (n_cur).
BANDAH_FN inline void ah_learn(uint32_t* fol, uint32_t* foln, const int* prev, int n_prev, const int* cur, int n_cur) {
  for (int a = 0; a < n_prev; a++) {
    uint32_t* wv = fol + (long long)prev[a] * AH_FOL;
    for (int b = 0; b < n_cur; b++) {
      const uint32_t tag = (uint32_t)(cur[b] + 1) & 0xFFFFu;
      int hit = -1, lo = 0;
      for (int j = 0; j < AH_FOL; j++) {
        if (hit < 0 && (wv[j] & 0xFFFFu) == tag && wv[j] != 0) hit = j;
        if ((wv[j] >> 16) < (wv[lo] >> 16)) lo = j;
      }
      if (hit >= 0) {
        if ((wv[hit] >> 16) < 0xFFFFu) wv[hit] += 1u << 16;
      } else {
        wv[lo] = (((wv[lo] >> 16) + 1u) << 16) | tag;
      }
    }
    uint32_t n = foln[prev[a]] + 1;
    if (n >= AH_AGE) {
      for (int j = 0; j < AH_FOL; j++) {
        const uint32_t c = (wv[j] >> 16) >> 1;
        wv[j] = c == 0 ? 0u : (c << 16) | (wv[j] & 0xFFFFu);
      }
      n >>= 1;
    }
    foln[prev[a]] = n;
  }
}

BANDAH_FN inline void ah_forget(uint32_t* fol, uint32_t* foln, int slot) {
  for (int j = 0; j < AH_FOL; j++) fol[(long long)slot * AH_FOL + j] = 0;
  foln[slot] = 0;
}

// The list (modes 1 and 2). hist: [AH_DEPTH][AH_MAXE] slots of the layer's last calls, newest first (hcnt[k] valid in
// call k; calls beyond `have` are empty); now: the last call's slots (the layer before, n_now; mode 2). Writes up to
// `most` slots into out, largest key first; returns how many.
BANDAH_FN inline int ah_list(int mode, const int (*hist)[AH_MAXE], const int* hcnt, int have, int depth, int decay,
                             const uint32_t* fol, const uint32_t* foln, const int* now, int n_now, int most, int* out) {
  int slot[AH_CAND], wt[AH_CAND];
  bool fromh[AH_CAND];
  int w[AH_DEPTH];
  ah_weights(decay, w);
  const int kmax = have < depth ? have : depth;
  for (int i = 0; i < AH_CAND; i++) { slot[i] = -1; wt[i] = 0; fromh[i] = i < AH_DEPTH * AH_MAXE; }
  for (int k = 0; k < kmax; k++)
    for (int r = 0; r < hcnt[k] && r < AH_MAXE; r++) { slot[k * AH_MAXE + r] = hist[k][r]; wt[k * AH_MAXE + r] = w[k]; }
  if (mode == 2 && fol != nullptr)
    for (int a = 0; a < n_now && a < AH_MAXE; a++) {
      const uint32_t n = foln[now[a]];
      for (int j = 0; j < AH_FOL; j++) {
        const uint32_t v = fol[(long long)now[a] * AH_FOL + j];
        if (v == 0 || n == 0) continue;
        const int i = AH_DEPTH * AH_MAXE + a * AH_FOL + j;
        slot[i] = (int)(v & 0xFFFFu) - 1;
        wt[i] = (int)(((v >> 16) * 1024u) / n);
      }
    }
  long long hs[AH_CAND], fs[AH_CAND];
  bool first[AH_CAND];
  long long hmax = 0, fmax = 0;
  for (int i = 0; i < AH_CAND; i++) {
    hs[i] = fs[i] = 0;
    first[i] = slot[i] >= 0;
    if (slot[i] < 0) continue;
    for (int j = 0; j < AH_CAND; j++) {
      if (slot[j] != slot[i]) continue;
      if (j < i) first[i] = false;
      if (fromh[j]) hs[i] += wt[j]; else fs[i] += wt[j];
    }
    if (first[i]) { if (hs[i] > hmax) hmax = hs[i]; if (fs[i] > fmax) fmax = fs[i]; }
  }
  long long key[AH_CAND];
  for (int i = 0; i < AH_CAND; i++) {
    key[i] = -1;
    if (!first[i]) continue;
    long long s = hs[i];
    if (mode == 2 && fmax > 0) s = (hmax > 0 ? hs[i] * 1024 / hmax : 0) + fs[i] * 1024 / fmax;
    if (s <= 0) continue;
    key[i] = (s << 9) | (511 - i);
  }
  int m = 0;
  for (; m < most; m++) {
    int best = -1;
    for (int i = 0; i < AH_CAND; i++)
      if (key[i] >= 0 && (best < 0 || key[i] > key[best])) best = i;
    if (best < 0) break;
    out[m] = slot[best];
    key[best] = -1;
  }
  return m;
}

}  // namespace bandah
