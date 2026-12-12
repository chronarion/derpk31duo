// K31_PROMPT_STATIC=1 (k31_engine/prompt_path.py): which row of MegaMoE's weights every pick of a prompt chunk takes, in
// one kernel and without waiting for the GPU: the host has fixed the order in which the layer's records are staged
// (`place`, by expert), so it need not ask which of them the chunk picked.
//
//   out[r][t][k]   round r's row of pick (t, k), or -1: in round 0 the expert's resident row, in its own round the
//                  staging row of its record (place - 128 r)
//   cut[t][k]      -1 for a pick nobody computes (the expert's mean stands in), else 0
//   slot[t][k]     the band slot of a pick that the RTX computes, else -1
// A pick (ids[t][k], -1 = none) of an expert with a resident row (row_map) takes that; else one whose expert has a record
// on the RTX (band_map) is the RTX's; else the record's place, if it has one.
//
// Build (build.sh): nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -shared -Xcompiler -fPIC
#include <cuda.h>
#include <cstdint>
#include <cuda_runtime.h>

namespace {
constexpr int E = 896, K = 16, ROWS = 128, TH = 512;

struct Args {                      // k31_engine/prompt_path.py _Plan has the same fields
  const void* ids;                 // [T][16]: the experts; int64 if wide, else int32
  const int32_t *row_map, *band_map;   // [896]; band_map may be null
  int32_t *out, *cut;              // [R][T][16], [T][16]
  int16_t* slot;                   // [T][16]; null without band_map
  int T, R, wide, pad;
};
struct Table { int16_t place[E]; };

template <typename I>
__global__ void __launch_bounds__(TH) k_prompt_plan(const Args a, const Table tb) {
  const I* ids = static_cast<const I*>(a.ids);
  const long long n = (long long)a.T * K;
  for (long long i = (long long)blockIdx.x * TH + threadIdx.x; i < n; i += (long long)gridDim.x * TH) {
    const long long e = (long long)ids[i];
    int nat = -1, pl = -1, c = 0, b = -1;
    if (e >= 0 && e < E) {
      nat = a.row_map[e];
      if (nat < 0) {
        nat = -1;
        if (a.band_map != nullptr) b = a.band_map[e];
        if (b < 0) {
          pl = tb.place[e];
          c = pl < 0 ? -1 : 0;
        }
      }
    }
#pragma unroll 1
    for (int r = 0; r < a.R; r++)
      a.out[(long long)r * n + i] = pl >= r * ROWS && pl < (r + 1) * ROWS ? pl - r * ROWS : r == 0 ? nat : -1;
    a.cut[i] = c;
    if (a.slot != nullptr) a.slot[i] = (int16_t)(b < 0 ? -1 : b);
  }
}
}  // namespace

extern "C" {
int promptplan_args_size(void) { return (int)sizeof(Args); }

int promptplan_launch(const void* args, const int16_t* place, void* stream) {
  const Args* a = static_cast<const Args*>(args);
  Table tb;
  for (int e = 0; e < E; e++) tb.place[e] = place[e];
  const int blocks = (a->T * K + TH - 1) / TH;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (a->wide) k_prompt_plan<int64_t><<<blocks, TH, 0, s>>>(*a, tb);
  else k_prompt_plan<int32_t><<<blocks, TH, 0, s>>>(*a, tb);
  return (int)cudaGetLastError();
}
}
