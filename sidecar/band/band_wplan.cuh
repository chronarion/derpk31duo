// RTX band of derpk31pro: a band call's plan by warps (K31_BAND_QSEND=4), for the hint's and the send's kernels
// (rtxband_fused.cu) and for the routing front's (engine/k31_engine/csrc/k31front.cu, K31_FRONT_HINT).
//
// The plan of a call: from its picks (expert, weight, the expert's band slot or -1), the distinct experts with a band
// slot, in the order of their largest weight (ties: lower id); the first `ne` of them are the call's work list. With
// K31_BAND_PRIOR (band_prior.cuh) a call with more than `ne` keeps those with the largest weight x the row's prior.
#pragma once
#include <cuda_runtime.h>

namespace bandplan {

constexpr int NE = 16, MT = 8, NPMAX = MT * 16;     // experts per call, rows per call, picks per call

struct WPlan {
  int e[NPMAX], b[NPMAX], eb[NPMAX];   // per pick: the expert, its band slot or -1, the expert if it has one (else -1)
  float w[NPMAX];
  int first[NPMAX], slot[NPMAX];       // a band pick's expert's first band pick; there: the expert's entry in the list
  int le[NPMAX], lb[NPMAX], lp[NPMAX], lkp[NPMAX];   // the list: expert, band slot, place in the work list, kept
  unsigned lsc[NPMAX], lk[NPMAX];      // ... its largest weight and weight x prior (bits in the floats' order)
  float pr[MT];
  int n;                               // the list's length (0 before plan())
};

__device__ __forceinline__ unsigned wp_bits(float v) {   // a float's bits in its order (0 is below every float)
  const unsigned b = __float_as_uint(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// The plan from the picks' e, b, eb, w (and pr, n = 0), behind a barrier: called by W warps, warp = 0 .. W - 1, with
// their barrier; ends with it.
template <int W, class Bar>
__device__ __forceinline__ void plan(WPlan& P, int NP, int ne, bool prior_on, int warp, Bar bar) {
  const int lane = threadIdx.x & 31;
  for (int i = warp; i < NP; i += W) {                     // pick i: its expert's first pick, its largest weights
    const int ei = P.eb[i];
    if (ei < 0) continue;
    int fj = NPMAX;
    unsigned sc = 0, kk = 0;
#pragma unroll
    for (int t = NPMAX / 32 - 1; t >= 0; t--) {
      const int j = lane + 32 * t;
      if (j < NP && P.eb[j] == ei) {
        const float wj = P.w[j];
        fj = j;
        sc = max(sc, wp_bits(wj));
        if (prior_on) kk = max(kk, wp_bits(wj * P.pr[j >> 4]));
      }
    }
    fj = __reduce_min_sync(0xffffffffu, fj);
    sc = __reduce_max_sync(0xffffffffu, sc);
    kk = __reduce_max_sync(0xffffffffu, kk);
    if (lane == 0) {
      P.first[i] = fj;
      if (fj == i) {
        const int s = atomicAdd(&P.n, 1);
        P.slot[i] = s;
        P.le[s] = ei; P.lb[s] = P.b[i]; P.lsc[s] = sc; P.lk[s] = kk;
      }
    }
  }
  bar();
  const int n = P.n;
  const bool cut = prior_on && n > ne;                     // B1: the cap keeps the largest weights x prior
  if (cut) {
    for (int s = warp; s < n; s += W) {
      const unsigned ks = P.lk[s];
      const int es = P.le[s];
      int pos = 0;
      for (int j = lane; j < n; j += 32) pos += P.lk[j] > ks || (P.lk[j] == ks && P.le[j] < es);
      pos = __reduce_add_sync(0xffffffffu, pos);
      if (lane == 0) P.lkp[s] = pos < ne;
    }
    bar();
  }
  for (int s = warp; s < n; s += W) {                      // the place: by largest weight, ties by lower id
    const unsigned ks = P.lsc[s];
    const int es = P.le[s];
    int pos = 0;
    for (int j = lane; j < n; j += 32)
      pos += (!cut || P.lkp[j]) && (P.lsc[j] > ks || (P.lsc[j] == ks && P.le[j] < es));
    pos = __reduce_add_sync(0xffffffffu, pos);
    if (lane == 0) P.lp[s] = cut && !P.lkp[s] ? NPMAX : pos;
  }
  bar();
}

// a pick's place in the work list (-1: no band record; ne and more: not served)
__device__ __forceinline__ int wplace(const WPlan& P, int i) { return P.b[i] >= 0 ? P.lp[P.slot[P.first[i]]] : -1; }

}  // namespace bandplan
