// K31_DSA_CHAIN part S (docs/dsa-chain.md 11): the DSA indexer's top-k, vLLM's IndexerSelect (specialized_decode/cutedsl/dsa/
// indexer.py in the kimi-k31 image) with fewer steps that wait for one another. A block per row picks the topk (2,048) keys of
// the largest logits, ties to the lowest key index, and writes the MLA cache's rows of their tokens in key order: vLLM's
// output, value for value.
//
// Inputs: the scorer's BF16 logits (a request's rows one after another, each of its tiles of 128 keys) and, per 8 keys (a
// "vector"), the largest logit's 16-bit order key. A row of at most topk keys takes them all and reads no logits.
//   1  a bound from below: the K-th largest of the vectors' largest keys (a histogram of 2,048 bins of 32 keys' values: the
//      bound is its bin's low end; if more than HOT vectors reach that, the value itself, from a histogram of the bin). A row
//      of fewer than 2 K vectors: the bin's low end from all its keys.
//   2  the vectors that hold a key at or above the bound, listed in order; their logits
//   3  a histogram of those keys above the bound, one value a bin: the threshold and how many of its ties to take
//   4  every thread's place in the output by a prefix sum, the rows
// vLLM's takes 11 to 15 us for long rows: two histograms more (the bound's and the threshold's low 5 bits), a list of the
// candidates, and a load of the block table for each of them, 32 at a time, one after another. Here the block ids lie in
// shared memory from the start. Rows that do not fit the lists (many equal logits) go over all their keys three times.
#include <stdint.h>
#include <cuda_runtime.h>

#define DEV __device__ __forceinline__

namespace dsas {

struct SelArgs {                               // k31_engine/dsas.py _Sel has the same fields
  const uint16_t *logits, *tops;               // the scorer's
  const int *ends;                             // [rows] each row's keys
  const int *table;                            // the MLA cache's block ids [request: pitch apart][page]
  int *out, *valid;                            // [rows][topk] rows of the MLA cache, -1 past the count; [rows] the counts
  int pitch, block_rows, rows, q, topk, shift; // a page is 1 << shift tokens
};

constexpr int BINS = 2048, FINE = 1024;        // 11-bit bins; values above the bound (the last bin open-ended)
constexpr int MAXV = 32768, HOT = 4096;        // vectors of a row; listed vectors
constexpr int PAGES = 64;

struct Ss {
  uint32_t hist[BINS];
  uint32_t fine[FINE];
  uint32_t scan[32];
  int pages[PAGES];
  int bin, above;                              // topdown's answer
  __align__(16) uint16_t tops[MAXV];
  uint16_t hot[HOT];
};

DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void sadd(uint32_t *p) {                   // a shared counter + 1 (its old value is not wanted)
  asm volatile("red.shared.add.u32 [%0], 1;" ::"r"((uint32_t)__cvta_generic_to_shared(p)) : "memory");
}
// four packed words of eight BF16 -> their order-preserving 16-bit keys; those at or past index `len` are 0
DEV void keys_of(const uint4 v, int vec, int len, uint32_t *k) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    k[i] = w[i] ^ (0x80008000u | ((w[i] >> 15 & 0x00010001u) * 0x7FFFu));
    const int at = vec * 8 + 2 * i;
    if (at + 1 >= len) k[i] = at >= len ? 0u : k[i] & 0xFFFFu;
  }
}
DEV uint32_t key_at(const uint32_t *k, int e) { return k[e >> 1] >> (16 * (e & 1)) & 0xFFFFu; }
DEV uint32_t warp_inclusive(uint32_t v, int lane) {
#pragma unroll
  for (int i = 0; i < 5; i++) {
    const uint32_t up = __shfl_up_sync(0xffffffffu, v, 1 << i);
    if (lane >= 1 << i) v += up;
  }
  return v;
}
// exclusive prefix of v over the block's threads in order; all: the sum over all of them. Synchronizes twice
template <int NW>
DEV uint32_t block_exclusive(Ss &sm, uint32_t v, int wid, int lane, uint32_t &all) {
  const uint32_t inc = warp_inclusive(v, lane);
  if (lane == 31) sm.scan[wid] = inc;
  __syncthreads();
  const uint32_t x = lane < NW ? sm.scan[lane] : 0u, s = warp_inclusive(x, lane);
  const uint32_t prior = __shfl_sync(0xffffffffu, s - x, wid);
  all = __shfl_sync(0xffffffffu, s, 31);
  __syncthreads();
  return prior + inc - v;
}
// sm.bin: the bin where the counts summed from the top bin down reach `need`, sm.above: the sum above it (-1: they never do)
template <int NW>
DEV void topdown(Ss &sm, const uint32_t *counts, int bins, uint32_t need, int tid, int wid, int lane) {
  const int per = bins > NW * 32 ? bins / (NW * 32) : 1, top = bins - 1 - per * tid;
  uint32_t mine = 0u, all;
  if (top >= 0)
    for (int i = 0; i < per; i++) mine += counts[top - i];
  if (tid == 0) sm.bin = -1;
  const uint32_t above = block_exclusive<NW>(sm, mine, wid, lane, all);
  if (above < need && above + mine >= need) {
    uint32_t run = above;
    for (int i = 0; i < per; i++) {
      const uint32_t c = counts[top - i];
      if (run + c >= need) {
        sm.bin = top - i;
        sm.above = (int)run;
        break;
      }
      run += c;
    }
  }
  __syncthreads();
}

template <int NW>
__global__ void __launch_bounds__(NW * 32, 1) k_dsa_select(const SelArgs a) {
  constexpr int NT = NW * 32, UT = 4, UH = HOT / NT;         // 16-byte loads in flight: the maxima's, the listed vectors'
  extern __shared__ __align__(16) uint8_t sm_[];
  Ss &sm = *reinterpret_cast<Ss *>(sm_);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int row = blockIdx.x, K = a.topk, req = row / a.q, len = a.ends[row], mask = (1 << a.shift) - 1;
  // ---------------------------------------------------------------- before the wait: what the scorer does not write
  long long before = 0;                                      // the scorer's tiles of the requests before
  for (int r = 0; r < req; r++) {
    const int e = a.ends[r * a.q + a.q - 1];
    before += e > K ? (e + 127) / 128 : 0;
  }
  const int last = a.ends[req * a.q + a.q - 1], tiles = last > K ? (last + 127) / 128 : 0;
  const long long el = before * 128 * a.q + (long long)(row % a.q) * tiles * 128;
  const uint16_t *lg = a.logits + el, *tp = a.tops + (el >> 3);
  if (tid < PAGES) sm.pages[tid] = tid << a.shift < len ? a.table[(long long)req * a.pitch + tid] : 0;
  for (int b = tid; b < BINS; b += NT) sm.hist[b] = 0u;
  for (int b = tid; b < FINE; b += NT) sm.fine[b] = 0u;
  __syncthreads();
  auto put = [&](int pos, int key) {
    a.out[(long long)row * K + pos] = sm.pages[key >> a.shift] * a.block_rows + (key & mask);
  };
  pdl_wait();
  if (len <= K) {                                            // every key, no logits
    for (int e = tid; e < K; e += NT) {
      if (e < len) put(e, e);
      else a.out[(long long)row * K + e] = -1;
    }
    if (tid == 0) a.valid[row] = max(len, 0);
    return;
  }
  const int V = (len + 7) / 8;
  const bool dense = V < 2 * K;                              // (too few vectors for a close bound: from all the keys)
  bool fits = V <= MAXV;
  int vid[UH], n = 0;                                        // this thread's vectors, in key order
  uint4 vec[UH];
  uint32_t low = 0u;
  if (fits && dense) {
    const int run = (V + NT - 1) / NT, l0 = min(tid * run, V), l1 = min(l0 + run, V);     // (V < 2 K = HOT: at most UH each)
    n = l1 - l0;
#pragma unroll
    for (int u = 0; u < UH; u++) {
      vid[u] = l0 + u;
      vec[u] = u < n ? ((const uint4 *)lg)[l0 + u] : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int u = 0; u < UH; u++)
      if (u < n) {
        uint32_t k[4];
        keys_of(vec[u], vid[u], len, k);
#pragma unroll
        for (int e = 0; e < 8; e++)
          if (vid[u] * 8 + e < len) sadd(&sm.hist[key_at(k, e) >> 5]);
      }
    __syncthreads();
    topdown<NW>(sm, sm.hist, BINS, (uint32_t)K, tid, wid, lane);
    low = (uint32_t)sm.bin << 5;
  } else if (fits) {
    const int chunks = (V + 7) / 8;
    for (int base = tid; base < chunks; base += NT * UT) {
      uint4 w[UT];
#pragma unroll
      for (int u = 0; u < UT; u++) w[u] = base + u * NT < chunks ? ((const uint4 *)tp)[base + u * NT] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int u = 0; u < UT; u++) {
        const int j = base + u * NT;
        if (j < chunks) {
          *(uint4 *)&sm.tops[j * 8] = w[u];
          const uint32_t x[4] = {w[u].x, w[u].y, w[u].z, w[u].w};
#pragma unroll
          for (int e = 0; e < 8; e++)
            if (j * 8 + e < V) sadd(&sm.hist[key_at(x, e) >> 5]);
        }
      }
    }
    __syncthreads();
    topdown<NW>(sm, sm.hist, BINS, (uint32_t)K, tid, wid, lane);
    low = (uint32_t)sm.bin << 5;
    const int run = (V + NT - 1) / NT, l0 = min(tid * run, V), l1 = min(l0 + run, V);
    uint32_t all, slot;
    for (int go = 0; go < 2; go++) {
      uint32_t cnt = 0u;
      for (int v = l0; v < l1; v++) cnt += sm.tops[v] >= low;
      slot = block_exclusive<NW>(sm, cnt, wid, lane, all);
      if (all <= (uint32_t)HOT || go) break;                 // (a uniform branch)
      const uint32_t need = (uint32_t)(K - sm.above);        // too many: the bound to its value, not its bin of 32
      for (int v = l0; v < l1; v++)
        if (sm.tops[v] >> 5 == low >> 5) sadd(&sm.fine[sm.tops[v] & 31u]);
      __syncthreads();
      topdown<NW>(sm, sm.fine, 32, need, tid, wid, lane);
      low |= (uint32_t)sm.bin;
      __syncthreads();                                       // (read by all before the counts are cleared)
      if (tid < 32) sm.fine[tid] = 0u;
      __syncthreads();
    }
    fits = all <= (uint32_t)HOT;
    if (fits) {
      for (int v = l0; v < l1; v++)
        if (sm.tops[v] >= low) sm.hot[slot++] = (uint16_t)v;
      __syncthreads();
      const int per = ((int)all + NT - 1) / NT, h0 = min(tid * per, (int)all), h1 = min(h0 + per, (int)all);
      n = h1 - h0;
#pragma unroll
      for (int u = 0; u < UH; u++) {
        vid[u] = u < n ? sm.hot[h0 + u] : 0;
        vec[u] = u < n ? ((const uint4 *)lg)[vid[u]] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  if (fits) {                                                // the threshold among the keys at or above the bound
#pragma unroll
    for (int u = 0; u < UH; u++)
      if (u < n) {
        uint32_t k[4];
        keys_of(vec[u], vid[u], len, k);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const uint32_t x = key_at(k, e);
          if (x >= low && vid[u] * 8 + e < len) sadd(&sm.fine[min(x - low, (uint32_t)(FINE - 1))]);
        }
      }
    __syncthreads();
    topdown<NW>(sm, sm.fine, FINE, (uint32_t)K, tid, wid, lane);
    fits = sm.bin >= 0 && sm.bin < FINE - 1;
  }
  uint32_t thr, take;
  if (fits) {
    thr = low + (uint32_t)sm.bin;
    take = (uint32_t)(K - sm.above);
    uint32_t na = 0u, nt = 0u, all;
#pragma unroll
    for (int u = 0; u < UH; u++)
      if (u < n) {
        uint32_t k[4];
        keys_of(vec[u], vid[u], len, k);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const uint32_t x = key_at(k, e);
          const bool in = vid[u] * 8 + e < len;
          na += in && x > thr;
          nt += in && x == thr;
        }
      }
    const uint32_t at = block_exclusive<NW>(sm, na << 16 | nt, wid, lane, all);
    uint32_t pa = at >> 16, pt = at & 0xFFFFu;
#pragma unroll
    for (int u = 0; u < UH; u++)
      if (u < n) {
        uint32_t k[4];
        keys_of(vec[u], vid[u], len, k);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const uint32_t x = key_at(k, e);
          const int key = vid[u] * 8 + e;
          if (key >= len) break;
          if (x > thr) put((int)(pa++ + min(pt, take)), key);
          else if (x == thr) {
            if (pt < take) put((int)(pa + pt), key);
            pt++;
          }
        }
      }
  } else {                                                   // over all the keys: 11 bits, then 5, then the rows
    __syncthreads();
    for (int b = tid; b < BINS; b += NT) sm.hist[b] = 0u;
    for (int b = tid; b < FINE; b += NT) sm.fine[b] = 0u;
    __syncthreads();
    for (int v = tid; v < V; v += NT) {
      uint32_t k[4];
      keys_of(((const uint4 *)lg)[v], v, len, k);
#pragma unroll
      for (int e = 0; e < 8; e++)
        if (v * 8 + e < len) sadd(&sm.hist[key_at(k, e) >> 5]);
    }
    __syncthreads();
    topdown<NW>(sm, sm.hist, BINS, (uint32_t)K, tid, wid, lane);
    const uint32_t hb = (uint32_t)sm.bin, above = (uint32_t)sm.above;
    for (int v = tid; v < V; v += NT) {
      uint32_t k[4];
      keys_of(((const uint4 *)lg)[v], v, len, k);
#pragma unroll
      for (int e = 0; e < 8; e++)
        if (v * 8 + e < len && key_at(k, e) >> 5 == hb) sadd(&sm.fine[key_at(k, e) & 31u]);
    }
    __syncthreads();
    topdown<NW>(sm, sm.fine, 32, (uint32_t)K - above, tid, wid, lane);
    thr = hb << 5 | (uint32_t)sm.bin;
    take = (uint32_t)(K - (int)above - sm.above);
    const int run = (V + NT - 1) / NT, l0 = min(tid * run, V), l1 = min(l0 + run, V);
    uint32_t na = 0u, nt = 0u, all;
    for (int v = l0; v < l1; v++) {
      uint32_t k[4];
      keys_of(((const uint4 *)lg)[v], v, len, k);
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const bool in = v * 8 + e < len;
        na += in && key_at(k, e) > thr;
        nt += in && key_at(k, e) == thr;
      }
    }
    uint32_t pa = block_exclusive<NW>(sm, na, wid, lane, all), pt = block_exclusive<NW>(sm, nt, wid, lane, all);
    for (int v = l0; v < l1; v++) {
      uint32_t k[4];
      keys_of(((const uint4 *)lg)[v], v, len, k);
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int key = v * 8 + e;
        const uint32_t x = key_at(k, e);
        if (key >= len) break;
        if (x > thr) put((int)(pa++ + min(pt, take)), key);
        else if (x == thr) {
          if (pt < take) put((int)(pa + pt), key);
          pt++;
        }
      }
    }
  }
  if (tid == 0) a.valid[row] = K;
}

}  // namespace dsas

using namespace dsas;

extern "C" {

int dsas_sel_size(void) { return (int)sizeof(SelArgs); }

// K31_CARVEOUT: the share (%) of an SM's 256 KB asked for as shared memory
int dsas_carveout(int pct) {
  const cudaError_t e = cudaFuncSetAttribute(k_dsa_select<32>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  return e != cudaSuccess ? (int)e : (int)cudaFuncSetAttribute(k_dsa_select<16>, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
}

// warps: 32 or 16 per block; prio: the launch's priority (0: none; -1: its blocks before other kernels')
int dsas_select(void *stream, const void *args, int warps, int pdl, int prio) {
  const SelArgs *a = (const SelArgs *)args;
  if (a->rows < 1 || a->q < 1 || a->rows % a->q || a->topk < 1 || 2 * a->topk > HOT || a->shift < 6) return 1;
  auto go = [&](auto kernel, int nt) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Ss));
    if (e != cudaSuccess) return (int)e;
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute at[2];
    int n = 0;
    if (pdl) {
      at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at[n++].val.programmaticStreamSerializationAllowed = 1;
    }
    if (prio) {
      at[n].id = cudaLaunchAttributePriority;
      at[n++].val.priority = prio;
    }
    cfg.gridDim = dim3(a->rows);
    cfg.blockDim = dim3(nt);
    cfg.dynamicSmemBytes = sizeof(Ss);
    cfg.stream = (cudaStream_t)stream;
    cfg.attrs = at;
    cfg.numAttrs = n;
    return (int)cudaLaunchKernelEx(&cfg, kernel, *a);
  };
  return warps == 16 ? go(k_dsa_select<16>, 512) : go(k_dsa_select<32>, 1024);
}

}  // extern "C"
