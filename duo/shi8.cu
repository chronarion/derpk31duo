// One station's shared expert (one of the two) in int8, for a decode call: docs/shared-i8.md, K31_SHARED_I8.
//
//   k_sh<GU>   act[t][n] = bf16( b tanh(g / b) sigmoid(g) * lb tanh(u / lb) ),  g = sg[n] (wg x[t])[n], u = su[n] (wu x[t])[n]
//   k_sh<!GU>  y[t][n]   = bf16( s[n] (w x[t])[n] )
//
// The weights are the k31i8 GEMV's packed codes (w8i.quantize, SPW 4): groups of 64 rows; per group the k-blocks of 32
// inputs, 2 KB each, in mma.sync m16n8k16 fragment order. A group's k-blocks may be a slice of a wider weight's (KBS =
// the whole weight's k-blocks per group; the pointer is at the slice's first k-block of group 0), so the down of one
// station's 3,072 units reads the whole down_proj's weight in place.
//
// A cluster of CS blocks owns one 64-row group; block r streams the r-th K slice (GU: half of its warps the gate's
// rows, half the up's), sums its warps' partials in warp order, and block 0 sums the cluster's in block order and
// writes the rows: no float atomics, the same bits every run. The slice of x is converted to f16 once per block into
// shared memory, so the mma loop never waits for x. One block per SM (NW 16: 512 threads, 74 registers: under 63% of its register file)
// and fewer blocks than SMs: the routing chain's one-block kernels keep SMs of their own beside it.
// The down may be a programmatic dependent of the gate/up (pdl): it fills its weight ring first and reads x (the
// act) after griddepcontrol.wait.
// The down may send its rows to the peer itself (K31_SHARED_I8_RING): each block stores them into the send slot too, and
// the last block to finish rings. A send kernel after it found no SM with registers left until MegaMoE's end (L13e: the
// rows left 40 us after they were done).
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

namespace {

constexpr int SPW = 4;                 // strips of 16 rows per group
constexpr int UNIT = 32 * SPW;         // uint4 per (group, k-block): 2 KB
constexpr int PD = 2;                  // k-blocks in flight per warp beside the one at work
constexpr int MAXT = 24;               // rows (tokens) per call: MT = 1 - 3 tiles of 8 (a decode batch's, K31_LS_MANY_HALF)
constexpr int XPAD = 4;                // words of padding per x row (the 8 rows of a B fragment on 8 bank groups)
constexpr int FR = SPW * 4 * 32;       // a group's accumulators: 64 rows x 8 columns

DEV uint16_t to_bf(float f) {
  __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *(uint16_t *)&h;
}
// a bf16 pair -> the f16 pair the mma takes (dense_i8.cu's bf2h2)
DEV uint32_t bf2h2(uint32_t v) {
  const half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u));
  return *(const uint32_t *)&h;
}
DEV void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 bytes -> (b0, b2) and (b1, b3) as f16x2, minus 128 (dense_i8.cu's dec_i8)
DEV void dec_i8(uint32_t w, uint32_t *a) {
  uint32_t h0, h1;
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h0) : "r"(w));
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h1) : "r"(w >> 8));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[0]) : "r"(h0), "r"(0x64806480u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[1]) : "r"(h1), "r"(0x64806480u));
}

DEV uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }

struct ShArgs {
  const uint4 *w0, *w1;      // the gate's (or the down's) codes; GU: the up's
  const float *s0, *s1;      // their rows' scales
  int kbs;                   // k-blocks per group in the stored weight
  const uint16_t *x;         // [T][K] bf16
  uint16_t *y;               // [T][N] bf16
  int T, N, K;
  float beta, lbeta;         // SiTU (the gate's and the up's tanh scales)
  struct Send {              // the down's message (lockstep.py: K31_SHARED_I8_RING): its rows also go into the call's
                             // send slot, and the last block to finish writes the trailer and rings; slot null: none
    uint16_t *slot;          // [T][N] bf16 (f32: FP32, and y is not written), then the 32-byte trailer {0, 0, the plan
                             // word, tag + 256 x *seq_ctr}
    uint8_t *bell;           // a ring-mode channel's doorbell (duolink.h duo_bell, then ring_k descriptors)
    unsigned long long *ringst;        // device: its rings so far, the proxy's ack as last read
    const unsigned long long *plan, *seq_ctr;
    unsigned *cnt, *status;            // cnt: device, blocks done (0 between calls)
    unsigned long long dst_base, timeout_ns;   // the slot's offset in the peer's region; a ring's wait for the proxy
    unsigned src_off, ring_k, tag, f32;
  } send;
};
static_assert(sizeof(ShArgs::Send) == 88, "ShArgs::Send: k31_engine/shhalf.py ShSend has the same 88 bytes");

DEV unsigned long long ld_sys(const void *p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_sys(void *p, unsigned long long v) {
  asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
// Word mode's ring (duolink.h: bit 31 of ring_k = DUO_RING_WORD, bit 30 = DUO_RING_ASYNC; duok.cu ring_word): one
// 64-bit store rings, {ring number mod 256, bytes / 16, the message's offset in both regions}. Before it the message is
// released at device scope (the NIC reads it through the GPU's bus interface, not from the host), or the word itself
// is an asynchronous release store at system scope.
DEV void ring_word(void *slot, unsigned long long r, unsigned long long len, unsigned long long off, bool as) {
  const unsigned long long w = ((r & 0xffull) << 56) | (((len >> 4) & 0xffffffull) << 32) | (off & 0xffffffffull);
  if (as) {
    asm volatile("st.async.release.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(w) : "memory");
  } else {
    asm volatile("fence.release.gpu;" ::: "memory");
    st_sys(slot, w);
  }
}
DEV unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

// The message's end (the last block's thread 0, every row stored): kdacore.cu's ring_bell / duok.cu's k_x_send_ring
DEV void ring_bell(const ShArgs::Send &m, unsigned long long payload) {
  uint8_t *tr = (uint8_t *)m.slot + payload;
  st_sys(tr, 0ull);
  st_sys(tr + 8, 0ull);
  st_sys(tr + 16, *(const volatile unsigned long long *)m.plan);
  st_sys(tr + 24, (unsigned long long)m.tag + *(const volatile unsigned long long *)m.seq_ctr * 256ull);
  const unsigned long long prev = m.ringst[0], k = m.ring_k & 0xffffu;   // (bits 31, 30: word mode)
  if (prev + 1 - m.ringst[1] > k) {          // descriptor prev % ring_k may be unread: the proxy's ack (one host read
    unsigned long long ack = ld_sys(m.bell + 24);                      // per ring_k rings while it keeps up)
    if (prev + 1 - ack > k) {
      atomicAdd(m.status + 4, 1u);           // [4] rings that waited for the proxy
      const unsigned long long t0 = gtime();
      while (prev + 1 - ack > k) {
        if (gtime() - t0 > m.timeout_ns) {
          atomicAdd(m.status + 3, 1u);       // [3] ... and gave up (that ring overwrites)
          break;
        }
        ack = ld_sys(m.bell + 24);
      }
    }
    m.ringst[1] = ack;
  }
  uint8_t *dd = m.bell + 64 + (size_t)(prev % k) * 16;
  if (m.ring_k & 0x80000000u) {              // word mode: one store rings (m.dst_base = m.src_off)
    ring_word(dd, prev + 1, payload + 32ull, m.src_off, (m.ring_k & 0x40000000u) != 0u);
  } else {
    st_sys(dd, (payload + 32ull) | ((unsigned long long)m.src_off << 32));
    st_sys(dd + 8, m.dst_base);
    __threadfence_system();                  // the message and the descriptor before the ring
    st_sys(m.bell, prev + 1);
  }
  m.ringst[0] = prev + 1;
}

constexpr int MAXKB = 1200;                                                   // K up to 38,400 (shared memory decides)

}  // namespace

// NW warps per block, CS blocks per cluster (group), GU: gate + up + SiTU, MT tiles of 8 rows (each weight fragment, read
// and decoded once, multiplies every tile: a tile's sums are the ones a call of its 8 rows alone makes, bit for bit)
template <int NW, int CS, bool GU, int MT>
__global__ void __launch_bounds__(NW * 32) k_sh(ShArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  namespace cg = cooperative_groups;
  cg::cluster_group cl = cg::this_cluster();
  const int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
  const int rank = CS > 1 ? (int)cl.block_rank() : 0, g = blockIdx.x / CS;
  const int T = a.T, N = a.N, K = a.K, kb_n = K / 32;
  const int s0 = kb_n * rank / CS, s1 = kb_n * (rank + 1) / CS, nkb = s1 - s0;   // this block's k-blocks of the slice
  constexpr int HW = GU ? NW / 2 : NW;                                           // warps per matrix
  const int hw = wid % HW;
  const bool up = GU && wid >= HW;
  const int ka = nkb * hw / HW, kz = nkb * (hw + 1) / HW;                        // this warp's, from s0
  // smem: the reduction buffers [NW][FR] floats, then x's slice as f16 pairs (T rows of XS words)
  float *red = (float *)sm;
  uint32_t *xs = (uint32_t *)(sm + (size_t)(NW + 2 * MT) * FR * 4);
  float *part = red + NW * FR;                                                   // [MT][2][FR] (GU: gate, up)
  const int XS = nkb * 16 + XPAD;
  // 1. the weight ring: the warp's first PD k-blocks (the codes never change: read before the wait below)
  const int n = kz - ka;
  const uint4 *pf = (up ? a.w1 : a.w0) + ((size_t)g * a.kbs + s0 + ka) * UNIT + lane;
  uint4 ring[PD][SPW];
#pragma unroll
  for (int i = 0; i < PD; i++) {
    if (i < n) {
#pragma unroll
      for (int s = 0; s < SPW; s++) ring[i][s] = __ldg(pf + s * 32);
    }
    pf += UNIT;
  }
  // 2. x: the block's slice of every row into shared memory (16-byte asynchronous copies: no registers held), then
  //    as f16 pairs in place
  asm volatile("griddepcontrol.wait;" ::: "memory");
  {
    const int rowv = nkb * 4, nv = T * rowv;                                     // uint4 (8 bf16) per row, in all
    for (int i = threadIdx.x; i < nv; i += blockDim.x)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(xs + (i / rowv) * XS + (i % rowv) * 4)),
                   "l"((const uint4 *)(a.x + (size_t)(i / rowv) * K + s0 * 32) + i % rowv)
                   : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {                         // (each thread its own copies)
      uint4 *p = (uint4 *)&xs[(i / rowv) * XS + (i % rowv) * 4];
      const uint4 v = *p;
      *p = make_uint4(bf2h2(v.x), bf2h2(v.y), bf2h2(v.z), bf2h2(v.w));
    }
  }
  __syncthreads();
  // 3. the warp's k-blocks
  float c[MT][SPW][4];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int s = 0; s < SPW; s++) c[t][s][0] = c[t][s][1] = c[t][s][2] = c[t][s][3] = 0.f;
  // (lanes of columns past T read row 0: their accumulators are never stored)
  const int xn = lane / 4;
  const uint32_t *xr[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) xr[t] = xs + (8 * t + xn < T ? 8 * t + xn : 0) * XS + lane % 4 + ka * 16;
  for (int done = 0; done < n; done += PD) {
#pragma unroll
    for (int j = 0; j < PD; j++) {
      if (done + j >= n) break;
      uint32_t b[MT][4];
#pragma unroll
      for (int t = 0; t < MT; t++) {
        b[t][0] = xr[t][0];
        b[t][1] = xr[t][4];
        b[t][2] = xr[t][8];
        b[t][3] = xr[t][12];
      }
#pragma unroll
      for (int s = 0; s < SPW; s++) {
        uint32_t aa[4];
        dec_i8(ring[j][s].x, aa);
        dec_i8(ring[j][s].y, aa + 2);
#pragma unroll
        for (int t = 0; t < MT; t++) mma16816(c[t][s], aa, b[t][0], b[t][1]);
        dec_i8(ring[j][s].z, aa);
        dec_i8(ring[j][s].w, aa + 2);
#pragma unroll
        for (int t = 0; t < MT; t++) mma16816(c[t][s], aa, b[t][2], b[t][3]);
      }
      if (done + j + PD < n) {
#pragma unroll
        for (int s = 0; s < SPW; s++) ring[j][s] = __ldg(pf + s * 32);
      }
      pf += UNIT;
#pragma unroll
      for (int t = 0; t < MT; t++) xr[t] += 16;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;");
  // 4. the block's sums (warps in order), a tile at a time, then the cluster's (blocks in order), the rows' epilogue on
  //    block 0
#pragma unroll
  for (int t = 0; t < MT; t++) {
    if (t) __syncthreads();                                                      // (red is free again)
#pragma unroll
    for (int s = 0; s < SPW; s++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[wid * FR + (s * 4 + e) * 32 + lane] = c[t][s][e];
    __syncthreads();
    for (int i = threadIdx.x; i < FR; i += blockDim.x) {
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int q = 0; q < HW; q++) {
        v0 += red[q * FR + i];
        if constexpr (GU) v1 += red[(q + HW) * FR + i];
      }
      part[2 * t * FR + i] = v0;
      if constexpr (GU) part[(2 * t + 1) * FR + i] = v1;
    }
  }
  if (CS > 1) cl.sync(); else __syncthreads();
  if (rank == 0) {
    for (int u = threadIdx.x; u < MT * FR; u += blockDim.x) {
      const int t = u / FR, i = u % FR, q = i / 32, l = i % 32, e = q % 4;
      const int row = g * 64 + (q / 4) * 16 + l / 4 + (e >= 2 ? 8 : 0), m = (l % 4) * 2 + (e & 1) + 8 * t;
      if (m >= T) continue;
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int r = 0; r < CS; r++) {
        const float *p = (CS > 1 ? cl.map_shared_rank(part, r) : part) + 2 * t * FR;
        v0 += p[i];
        if constexpr (GU) v1 += p[FR + i];
      }
      float o;
      if constexpr (GU) {
        const float gv = v0 * a.s0[row], uv = v1 * a.s1[row];
        o = a.beta * tanhf(gv / a.beta) / (1.f + __expf(-gv)) * (a.lbeta > 0.f ? a.lbeta * tanhf(uv / a.lbeta) : uv);
      } else {
        o = v0 * a.s0[row];
      }
      if constexpr (!GU) {
        if (a.send.f32) {
          reinterpret_cast<float *>(a.send.slot)[(size_t)m * N + row] = o;
          continue;
        }
      }
      const uint16_t v = to_bf(o);
      a.y[(size_t)m * N + row] = v;
      if constexpr (!GU) {
        if (a.send.slot != nullptr) a.send.slot[(size_t)m * N + row] = v;
      }
    }
  }
  if (CS > 1) cl.sync();
  if constexpr (!GU) {
    if (a.send.slot != nullptr && rank == 0) {        // the last group to finish sends the rows
      if (CS == 1) __syncthreads();                   // (every thread's rows before the count)
      if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(a.send.cnt, 1u) == (unsigned)(gridDim.x / CS) - 1u) {
          *a.send.cnt = 0u;
          __threadfence();
          ring_bell(a.send, (unsigned long long)T * N * (a.send.f32 ? 4 : 2));
        }
      }
    }
  }
}

namespace {

template <int NW, int CS, bool GU, int MT>
int launch_mt(cudaStream_t st, const ShArgs &a, int pdl) {
  const int kb_n = a.K / 32, nkb = (kb_n + CS - 1) / CS;
  const size_t smem = (size_t)(NW + 2 * MT) * FR * 4 + (size_t)a.T * (nkb * 16 + XPAD) * 4;
  if (smem > 224 * 1024) return -5;               // (more than an SM's shared memory: a larger cluster fits)
  auto kfn = k_sh<NW, CS, GU, MT>;
  if (cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return -3;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  int na = 0;
  if (CS > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = CS;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    na++;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.gridDim = dim3(a.N / 64 * CS, 1, 1);
  cfg.blockDim = dim3(NW * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = na;
  return cudaLaunchKernelEx(&cfg, kfn, a) == cudaSuccess ? 0 : -4;
}

// (more than 8 rows: 16 or 8 warps, clusters of up to 3 blocks)
template <int NW, int CS, bool GU>
int launch(cudaStream_t st, const ShArgs &a, int pdl) {
  if (a.T <= 8) return launch_mt<NW, CS, GU, 1>(st, a, pdl);
  if constexpr ((NW == 16 || NW == 8) && CS <= 3) {
    if (a.T <= 16) return launch_mt<NW, CS, GU, 2>(st, a, pdl);
    return launch_mt<NW, CS, GU, 3>(st, a, pdl);
  }
  return -2;
}

template <bool GU>
int pick(cudaStream_t st, const ShArgs &a, int nw, int cs, int pdl) {
  if (a.T < 1 || a.T > MAXT || a.N % 64 || a.K % 32 || a.K / 32 > MAXKB || a.K / 32 / cs < nw) return -1;
  if (nw == 16) {
    switch (cs) {
      case 1: return launch<16, 1, GU>(st, a, pdl);
      case 2: return launch<16, 2, GU>(st, a, pdl);
      case 3: return launch<16, 3, GU>(st, a, pdl);
    }
  } else if (nw == 8) {
    switch (cs) {
      case 1: return launch<8, 1, GU>(st, a, pdl);
      case 2: return launch<8, 2, GU>(st, a, pdl);
      case 3: return launch<8, 3, GU>(st, a, pdl);
      case 4: return launch<8, 4, GU>(st, a, pdl);
      case 5: return launch<8, 5, GU>(st, a, pdl);
      case 6: return launch<8, 6, GU>(st, a, pdl);
      case 7: return launch<8, 7, GU>(st, a, pdl);
      case 8: return launch<8, 8, GU>(st, a, pdl);
    }
  } else if (nw == 4) {
    switch (cs) {
      case 1: return launch<4, 1, GU>(st, a, pdl);
      case 2: return launch<4, 2, GU>(st, a, pdl);
      case 4: return launch<4, 4, GU>(st, a, pdl);
      case 5: return launch<4, 5, GU>(st, a, pdl);
      case 6: return launch<4, 6, GU>(st, a, pdl);
      case 7: return launch<4, 7, GU>(st, a, pdl);
      case 8: return launch<4, 8, GU>(st, a, pdl);
    }
  }
  return -2;
}

}  // namespace

extern "C" {

// act [T][N] = SiTU(gate, up) of N units: wg / wu the units' gate and up rows in a packed int8 weight (kbs k-blocks per
// group), sg / su their scales, x [T][K] bf16. nw x cs: 16 warps x (1, 2, 3) blocks, 8 x 1-8 or 4 x 1-8 per 64-row
// group. 0, or -1 (shape), -2 (no such nw x cs), -3 / -4 (CUDA), -5 (shared memory)
int shi8_gu(cudaStream_t st, const void *wg, const void *sg, const void *wu, const void *su, int kbs, const void *x,
            void *act, int T, int N, int K, float beta, float lbeta, int nw, int cs, int pdl) {
  ShArgs a{(const uint4 *)wg, (const uint4 *)wu, (const float *)sg, (const float *)su, kbs, (const uint16_t *)x,
           (uint16_t *)act, T, N, K, beta, lbeta, {}};
  return pick<true>(st, a, nw, cs, pdl);
}

// shi8_dn with the rows' message (send: an ShArgs::Send)
int shi8_dn_send(cudaStream_t st, const void *w, const void *s, int kbs, const void *x, void *y, int T, int N, int K,
                 int nw, int cs, int pdl, const void *send) {
  ShArgs a{(const uint4 *)w, nullptr, (const float *)s, nullptr, kbs, (const uint16_t *)x, (uint16_t *)y, T, N, K, 0.f,
           0.f, *static_cast<const ShArgs::Send *>(send)};
  if (!a.send.slot || !a.send.bell || !a.send.ringst || !a.send.plan || !a.send.seq_ctr || !a.send.cnt ||
      !a.send.status || (a.send.ring_k & 0xffffu) < 1 || (!y && !a.send.f32))
    return -1;
  return pick<false>(st, a, nw, cs, pdl);
}

// y [T][N] = w x: w at the slice's first k-block of group 0 (kbs k-blocks per group stored, K / 32 of them read)
int shi8_dn(cudaStream_t st, const void *w, const void *s, int kbs, const void *x, void *y, int T, int N, int K, int nw,
            int cs, int pdl) {
  ShArgs a{(const uint4 *)w, nullptr, (const float *)s, nullptr, kbs, (const uint16_t *)x, (uint16_t *)y, T, N, K, 0.f,
           0.f, {}};
  return pick<false>(st, a, nw, cs, pdl);
}

}  // extern "C"
