// derpk31duo (round 7, items 2 + 4): k31i8's int8 decode GEMV with MegaMoE's MXFP8 input rows in its epilogue, in a
// translation unit of its own so that dense_i8.cu (and every kernel the engine already serves) compiles exactly as
// before. The GEMV part is dense_i8_cl_kernel's (BF16 out, no low-rank term, no accumulate), copied with its helpers.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Tensor.h>
#include "util.cuh"
#define I8_CLUSTER

namespace {

// (copied from dense_i8.cu)
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dec_i8(uint32_t w, uint32_t* a)
{
    uint32_t h0, h1;
    asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h0) : "r"(w));
    asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h1) : "r"(w >> 8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(a[0]) : "r"(h0), "r"(0x64806480u));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(a[1]) : "r"(h1), "r"(0x64806480u));
}

template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ uint32_t bf2h2(uint32_t v)
{
    const half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u));
    return *reinterpret_cast<const uint32_t*>(&h);
}

constexpr int WPB = 8;

// fp32 division as Triton lowers '/' (prep's _quantize_fp8_groups): div.full.f32
__device__ __forceinline__ float div_full(float a, float b)
{
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static bool i8_cl_on() { static const bool on = [] { const char* e = getenv("EXL3_I8_CL"); return !e || atoi(e) != 0; }(); return on; }

#ifdef I8_CLUSTER
// derpk31duo (round 7, items 2 + 4: MegaMoE's inputs without vLLM's prep kernel, the x half): dense_i8_cl_kernel for
// BF16 out (no low-rank term, no accumulate; the same K slices, mma sequence, block sums and leader sum, so the same y
// bits) whose leader also writes MegaMoE's MXFP8 input rows from the BF16 results it stores. Per row m and 32-column
// group, vLLM's prep (prepare_megamoe._quantize_fp8_groups, UE8M0): amax = max |y| over the group, at least 1e-4;
// scale = amax / 448 and q = 1 / 2^e with div.full.f32, the instruction Triton 3.8 emits for prep's fp32 '/' (the PTX
// check of tests/test_noprep_cpu.py, part 4); e = the biased exponent of scale, + 1 if its
// mantissa is not 0, clamped to [1, 254]; codes = y * q rounded to e4m3 (cvt.rn.satfinite). xq: [>= M][N] codes, row
// stride xq_sm bytes; xsf: [>= M][N / 32] exponent bytes, row stride xsf_sm bytes (prep packs four groups per int32
// word, little-endian: byte g of a row is group g's). A leader owns 16 * SPW whole columns (SPW / 2 groups).

// One 32-value group as prep quantizes it (_quantize_fp8_groups, UE8M0): returns the exponent byte, writes 32 e4m3 codes
// (little-endian, four per word) into wd
__device__ __forceinline__ uint32_t mx_group(const __nv_bfloat16* g32, uint32_t* wd)
{
    float v[32];
    float amax = 0.f;
    #pragma unroll
    for (int j = 0; j < 32; ++j)
    {
        v[j] = __bfloat162float(g32[j]);
        amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = fmaxf(amax, 1.0e-4f);
    const uint32_t sb = __float_as_uint(div_full(amax, 448.0f));
    uint32_t ex = ((sb >> 23) & 0xFFu) + ((sb & 0x7FFFFFu) != 0u ? 1u : 0u);
    ex = ex < 1u ? 1u : (ex > 254u ? 254u : ex);
    const float inv = div_full(1.0f, __uint_as_float(ex << 23));
    #pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        uint32_t word = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            word |= (uint32_t) __nv_cvt_float_to_fp8(v[4 * k + j] * inv, __NV_SATFINITE, __NV_E4M3) << (8 * j);
        wd[k] = word;
    }
    return ex;
}

// tests only (tests/test_i8_mx.py): mx_group on given BF16 rows [M][N] -> xq / xsf, one thread per group
__global__ void mx_quant_kernel(const __nv_bfloat16* __restrict__ y, int M, int N, uint8_t* __restrict__ xq,
                                long long xq_sm, uint8_t* __restrict__ xsf, long long xsf_sm)
{
    const long long t = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const int ng = N / 32;
    if (t >= (long long) M * ng) return;
    const int m = (int) (t / ng), q = (int) (t % ng);
    uint32_t wd[8];
    const uint32_t ex = mx_group(y + (size_t) m * N + q * 32, wd);
    uint4* dq = reinterpret_cast<uint4*>(xq + m * xq_sm + q * 32);
    dq[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
    dq[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
    xsf[m * xsf_sm + q] = (uint8_t) ex;
}

template <int SPW, int PD>
__global__ void __launch_bounds__(WPB * 32) dense_i8_cl_mx_kernel
(
    const uint4* __restrict__ w,
    const float* __restrict__ scale,
    const half* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K,
    int lead_plain,
    uint8_t* __restrict__ xq, long long xq_sm,
    uint8_t* __restrict__ xsf, long long xsf_sm
)
{
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    const int CS = (int) cl.num_blocks(), rank = (int) cl.block_rank();
    const int g = blockIdx.x / CS;
    const int kb_n = K / 32, lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    const int lead = CS > 1 ? lead_plain : 8;
    auto cum = [&](int r) { return r == 0 ? 0 : lead + 8 * (r - 1); };      // in eighths
    const int W8 = cum(CS);
    const int s0 = (int) ((int64_t) kb_n * cum(rank) / W8), s1 = (int) ((int64_t) kb_n * cum(rank + 1) / W8);
    const int a = s0 + (s1 - s0) * wid / WPB, b = s0 + (s1 - s0) * (wid + 1) / WPB, n = b - a;
    __shared__ float red[WPB][SPW * 4][33];
    __shared__ float part[SPW * 4 * 32];
    __shared__ __nv_bfloat16 ob[8][16 * SPW];
    float c[SPW][4];
    #pragma unroll
    for (int s = 0; s < SPW; ++s) c[s][0] = c[s][1] = c[s][2] = c[s][3] = 0.f;
    if (n > 0)
    {
        const uint4* pf = w + ((size_t) g * kb_n + a) * 32 * SPW + lane;
        const uint4* const pend = pf + (size_t) n * 32 * SPW;
        uint4 ring[PD][SPW];
        #pragma unroll
        for (int i = 0; i < PD; ++i)
        {
            #pragma unroll
            for (int s = 0; s < SPW; ++s) ring[i][s] = pf < pend ? __ldg(pf + s * 32) : make_uint4(0, 0, 0, 0);
            pf += 32 * SPW;
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
        const int xn = lane / 4, kq = (lane % 4) * 2;
        const bool live = xn < M;
        const uint32_t* xr = (const uint32_t*) (x + (size_t) (live ? xn : 0) * K + kq);
        int kb = a;
        for (int done = 0; done < n; done += PD)
        {
            #pragma unroll
            for (int j = 0; j < PD; ++j)
            {
                if (done + j >= n) break;
                const bool more = pf < pend;
                uint32_t bb[4];
                #pragma unroll
                for (int t = 0; t < 2; ++t)
                {
                    const int k0 = kb * 32 + t * 16;
                    bb[2 * t] = live ? bf2h2(__ldg(xr + k0 / 2)) : 0u;
                    bb[2 * t + 1] = live ? bf2h2(__ldg(xr + k0 / 2 + 4)) : 0u;
                }
                #pragma unroll
                for (int s = 0; s < SPW; ++s)
                {
                    const uint32_t ww[4] = {ring[j][s].x, ring[j][s].y, ring[j][s].z, ring[j][s].w};
                    #pragma unroll
                    for (int t = 0; t < 2; ++t)
                    {
                        uint32_t aa[4];
                        dec_i8(ww[2 * t], aa); dec_i8(ww[2 * t + 1], aa + 2);
                        mma16816(c[s], aa, bb[2 * t], bb[2 * t + 1]);
                    }
                    if (more) ring[j][s] = __ldg(pf + s * 32);
                }
                pf += 32 * SPW;
                ++kb;
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;");
    #pragma unroll
    for (int s = 0; s < SPW; ++s)
        #pragma unroll
        for (int e = 0; e < 4; ++e) red[wid][s * 4 + e][lane] = c[s][e];
    __syncthreads();
    for (int i = threadIdx.x; i < SPW * 4 * 32; i += blockDim.x)
    {
        float v_ = 0.f;
        #pragma unroll
        for (int w_ = 0; w_ < WPB; ++w_) v_ += red[w_][i / 32][i % 32];
        part[i] = v_;
    }
    constexpr int PER = (SPW * 4 * 32 + WPB * 32 - 1) / (WPB * 32);
    float sc[PER];
    if (rank == 0)
    {
        #pragma unroll
        for (int u = 0; u < PER; ++u)
        {
            const int i = threadIdx.x + u * WPB * 32;
            sc[u] = 0.f;
            if (i < SPW * 4 * 32)
            {
                const int q = i / 32, l = i % 32, s = q / 4, e = q % 4;
                const int row = g * SPW * 16 + s * 16 + l / 4 + (e >= 2 ? 8 : 0), m = (l % 4) * 2 + (e & 1);
                if (m < M) sc[u] = scale[row];
            }
        }
    }
    cl.sync();
    if (rank == 0)
    {
        #pragma unroll
        for (int u = 0; u < PER; ++u)
        {
            const int i = threadIdx.x + u * WPB * 32;
            if (i >= SPW * 4 * 32) continue;
            const int q = i / 32, l = i % 32, s = q / 4, e = q % 4;
            const int rl = s * 16 + l / 4 + (e >= 2 ? 8 : 0), row = g * SPW * 16 + rl, m = (l % 4) * 2 + (e & 1);
            if (m >= M) continue;
            float v_ = 0.f;
            for (int r = 0; r < CS; ++r) v_ += *cl.map_shared_rank(&part[i], r);
            const __nv_bfloat16 o = cvt_out<__nv_bfloat16>(v_ * sc[u] + 0.f);
            y[(size_t) m * N + row] = o;
            ob[m][rl] = o;
        }
        __syncthreads();
        constexpr int NG = 16 * SPW / 32;
        for (int t = threadIdx.x; t < M * NG; t += blockDim.x)
        {
            const int m = t / NG, qg = t % NG;
            uint32_t wd[8];
            const uint32_t ex = mx_group(&ob[m][qg * 32], wd);
            const int col = g * SPW * 16 + qg * 32;
            uint4* dq = reinterpret_cast<uint4*>(xq + m * xq_sm + col);
            dq[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
            dq[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
            xsf[m * xsf_sm + col / 32] = (uint8_t) ex;
        }
    }
    cl.sync();
}

// derpk31duo (K31_MANY_NOPREP, docs/many-rows.md): dense_i8_cl_mx_kernel for 9 - 24 rows of a decode batch, MT tiles of 8
// rows: each weight fragment, read and decoded once, multiplies every tile (dense_i8_clm_kernel's loop); the leader writes
// every tile's BF16 rows and their MXFP8 rows as above. Built for two blocks an SM; its launch picks a cluster size that
// the GPU holds in one wave.
template <int SPW, int PD, int MT>
__global__ void __launch_bounds__(WPB * 32, 2) dense_i8_clm_mx_kernel
(
    const uint4* __restrict__ w,
    const float* __restrict__ scale,
    const half* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K,
    int lead_plain,
    uint8_t* __restrict__ xq, long long xq_sm,
    uint8_t* __restrict__ xsf, long long xsf_sm
)
{
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    const int CS = (int) cl.num_blocks(), rank = (int) cl.block_rank();
    const int g = blockIdx.x / CS;
    const int kb_n = K / 32, lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    const int lead = CS > 1 ? lead_plain : 8;
    auto cum = [&](int r) { return r == 0 ? 0 : lead + 8 * (r - 1); };      // in eighths
    const int W8 = cum(CS);
    const int s0 = (int) ((int64_t) kb_n * cum(rank) / W8), s1 = (int) ((int64_t) kb_n * cum(rank + 1) / W8);
    const int a = s0 + (s1 - s0) * wid / WPB, b = s0 + (s1 - s0) * (wid + 1) / WPB, n = b - a;
    __shared__ float red[WPB][SPW * 4][33];
    __shared__ float part[MT][SPW * 4 * 32];
    __shared__ __nv_bfloat16 ob[8 * MT][16 * SPW];
    float c[MT][SPW][4];
    #pragma unroll
    for (int r = 0; r < MT; ++r)
        #pragma unroll
        for (int s = 0; s < SPW; ++s) c[r][s][0] = c[r][s][1] = c[r][s][2] = c[r][s][3] = 0.f;
    if (n > 0)
    {
        const uint4* pf = w + ((size_t) g * kb_n + a) * 32 * SPW + lane;
        const uint4* const pend = pf + (size_t) n * 32 * SPW;
        uint4 ring[PD][SPW];
        #pragma unroll
        for (int i = 0; i < PD; ++i)
        {
            #pragma unroll
            for (int s = 0; s < SPW; ++s) ring[i][s] = pf < pend ? __ldg(pf + s * 32) : make_uint4(0, 0, 0, 0);
            pf += 32 * SPW;
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
        const int xn = lane / 4, kq = (lane % 4) * 2;
        bool live[MT];
        const uint32_t* xr[MT];
        #pragma unroll
        for (int r = 0; r < MT; ++r)
        {
            live[r] = xn + 8 * r < M;
            xr[r] = (const uint32_t*) (x + (size_t) (live[r] ? xn + 8 * r : 0) * K + kq);
        }
        int kb = a;
        for (int done = 0; done < n; done += PD)
        {
            #pragma unroll
            for (int j = 0; j < PD; ++j)
            {
                if (done + j >= n) break;
                const bool more = pf < pend;
                uint32_t bb[MT][4];
                #pragma unroll
                for (int r = 0; r < MT; ++r)
                    #pragma unroll
                    for (int t = 0; t < 2; ++t)
                    {
                        const int k0 = kb * 32 + t * 16;
                        bb[r][2 * t] = live[r] ? bf2h2(__ldg(xr[r] + k0 / 2)) : 0u;
                        bb[r][2 * t + 1] = live[r] ? bf2h2(__ldg(xr[r] + k0 / 2 + 4)) : 0u;
                    }
                #pragma unroll
                for (int s = 0; s < SPW; ++s)
                {
                    const uint32_t ww[4] = {ring[j][s].x, ring[j][s].y, ring[j][s].z, ring[j][s].w};
                    #pragma unroll
                    for (int t = 0; t < 2; ++t)
                    {
                        uint32_t aa[4];
                        dec_i8(ww[2 * t], aa); dec_i8(ww[2 * t + 1], aa + 2);
                        #pragma unroll
                        for (int r = 0; r < MT; ++r) mma16816(c[r][s], aa, bb[r][2 * t], bb[r][2 * t + 1]);
                    }
                    if (more) ring[j][s] = __ldg(pf + s * 32);
                }
                pf += 32 * SPW;
                ++kb;
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;");
    #pragma unroll
    for (int r = 0; r < MT; ++r)                 // a tile at a time through the same scratch
    {
        #pragma unroll
        for (int s = 0; s < SPW; ++s)
            #pragma unroll
            for (int e = 0; e < 4; ++e) red[wid][s * 4 + e][lane] = c[r][s][e];
        __syncthreads();
        for (int i = threadIdx.x; i < SPW * 4 * 32; i += blockDim.x)
        {
            float v_ = 0.f;
            #pragma unroll
            for (int w_ = 0; w_ < WPB; ++w_) v_ += red[w_][i / 32][i % 32];
            part[r][i] = v_;
        }
        __syncthreads();
    }
    cl.sync();
    if (rank == 0)
    {
        for (int u = threadIdx.x; u < MT * SPW * 4 * 32; u += blockDim.x)
        {
            const int r = u / (SPW * 4 * 32), i = u % (SPW * 4 * 32);
            const int q = i / 32, l = i % 32, s = q / 4, e = q % 4;
            const int rl = s * 16 + l / 4 + (e >= 2 ? 8 : 0), row = g * SPW * 16 + rl, m = (l % 4) * 2 + (e & 1) + 8 * r;
            if (m >= M) continue;
            float v_ = 0.f;
            for (int k = 0; k < CS; ++k) v_ += *cl.map_shared_rank(&part[r][i], k);
            const __nv_bfloat16 o = cvt_out<__nv_bfloat16>(v_ * scale[row] + 0.f);
            y[(size_t) m * N + row] = o;
            ob[m][rl] = o;
        }
        __syncthreads();
        constexpr int NG = 16 * SPW / 32;
        for (int t = threadIdx.x; t < M * NG; t += blockDim.x)
        {
            const int m = t / NG, qg = t % NG;
            uint32_t wd[8];
            const uint32_t ex = mx_group(&ob[m][qg * 32], wd);
            const int col = g * SPW * 16 + qg * 32;
            uint4* dq = reinterpret_cast<uint4*>(xq + m * xq_sm + col);
            dq[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
            dq[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
            xsf[m * xsf_sm + col / 32] = (uint8_t) ex;
        }
    }
    cl.sync();
}

template <int SPW, int PD, int MT>
void launch_mx_mt(const half* xp, const uint4* wp, const float* sp, __nv_bfloat16* yp, int M, int N, int K,
                  uint8_t* xq, long long xq_sm, uint8_t* xsf, long long xsf_sm, cudaStream_t stream)
{
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int groups = N / (16 * SPW), kb_n = K / 32;
    static const int lead_pl = [] { const char* e = getenv("EXL3_I8_CL_LEAD"); return e ? atoi(e) : 8; }();
    static const bool i8_pdl = [] { const char* e = getenv("EXL3_I8_PDL"); return e && atoi(e) != 0; }();
    int CS = std::min((sms * 2 + groups / 2) / groups, 2 * sms / groups);   // (one wave of two blocks an SM)
    CS = std::max(1, std::min(8, std::min(CS, kb_n / WPB)));
    cudaLaunchConfig_t cfg = {}; cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = dim3(groups * CS); cfg.blockDim = dim3(WPB * 32); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
    cfg.attrs = at; cfg.numAttrs = i8_pdl ? 2 : 1;
    auto kernel = dense_i8_clm_mx_kernel<SPW, PD, MT>;
    cuda_check(cudaLaunchKernelEx(&cfg, kernel, wp, sp, xp, yp, M, N, K, lead_pl, xq, xq_sm, xsf, xsf_sm));
}

template <int SPW, int PD>
void launch_mx(const half* xp, const uint4* wp, const float* sp, __nv_bfloat16* yp, int M, int N, int K,
               uint8_t* xq, long long xq_sm, uint8_t* xsf, long long xsf_sm, cudaStream_t stream)
{
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int groups = N / (16 * SPW), kb_n = K / 32;
    static const int cl_bps = [] { const char* e = getenv("EXL3_I8_CL_BPS"); return e ? atoi(e) : 2; }();
    static const int cs_lk = [] { const char* e = getenv("EXL3_I8_CL_CS_LK"); return e ? atoi(e) : 0; }();
    static const int lead_pl = [] { const char* e = getenv("EXL3_I8_CL_LEAD"); return e ? atoi(e) : 8; }();
    static const bool i8_pdl = [] { const char* e = getenv("EXL3_I8_PDL"); return e && atoi(e) != 0; }();
    int CS = (sms * cl_bps + groups / 2) / groups;             // launch()'s cluster path for the same N and K
    if (cs_lk > 0 && K >= 8192) CS = cs_lk;
    CS = std::max(1, std::min(8, std::min(CS, kb_n / WPB)));
    cudaLaunchConfig_t cfg = {}; cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = dim3(groups * CS); cfg.blockDim = dim3(WPB * 32); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
    cfg.attrs = at; cfg.numAttrs = i8_pdl ? 2 : 1;
    auto kernel = dense_i8_cl_mx_kernel<SPW, PD>;
    cuda_check(cudaLaunchKernelEx(&cfg, kernel, wp, sp, xp, yp, M, N, K, lead_pl, xq, xq_sm, xsf, xsf_sm));
}
#endif

}  // namespace

// derpk31duo (round 7, items 2 + 4): y [M, N] bf16 = x [M, K] bf16 @ dequant(w8, scale)^T for 1..8 rows, the same bits
// as dense_i8_rows (dense_i8_cl_kernel's launch), and MegaMoE's MXFP8 input rows of y as vLLM's prep writes them
// (9 - 24 rows, K31_MANY_NOPREP: dense_i8_clm_mx_kernel; SPW 4; y in its own sums' order):
// xq [>= M, N] float8_e4m3fn, xsf [>= M, N / 128] int32 (four UE8M0 exponent bytes per word)
void dense_i8_rows_mx
(
    const at::Tensor& x,
    const at::Tensor& w8,
    const at::Tensor& scale,
    at::Tensor& y,
    at::Tensor& xq,
    at::Tensor& xsf,
    int64_t spw
)
{
#ifdef I8_CLUSTER
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int K = (int) x.size(-1), M = (int) (x.numel() / K), N = (int) y.size(-1);
    TORCH_CHECK(i8_cl_on(), "dense_i8_rows_mx: needs the cluster-reduced kernels (EXL3_I8_CL unset or 1)");
    TORCH_CHECK(M >= 1 && M <= 24 && (M <= 8 || spw == 4), "dense_i8_rows_mx: 1..8 rows (9..24 with SPW 4), got ", M);
    TORCH_CHECK(x.dtype() == at::kBFloat16 && x.is_contiguous(), "dense_i8_rows_mx: x must be contiguous bf16");
    TORCH_CHECK(y.dtype() == at::kBFloat16 && y.is_contiguous() && y.numel() == (int64_t) M * N,
                "dense_i8_rows_mx: y must be a contiguous bf16 [M, N]");
    TORCH_CHECK(spw == 4 || spw == 2, "dense_i8_rows_mx: SPW 4 or 2 (whole 32-column groups per leader)");
    TORCH_CHECK(K % 32 == 0 && N % (16 * spw) == 0, "dense_i8_rows_mx: shape ", N, "x", K, " vs SPW ", spw);
    TORCH_CHECK(w8.numel() == (int64_t) N * K && scale.numel() == N, "dense_i8_rows_mx: weight / scale size");
    TORCH_CHECK(xq.element_size() == 1 && xq.dim() == 2 && xq.size(0) >= M && xq.size(1) == N && xq.stride(1) == 1,
                "dense_i8_rows_mx: xq must be [>= M, N] bytes, unit column stride");
    TORCH_CHECK(xsf.dtype() == at::kInt && xsf.dim() == 2 && xsf.size(0) >= M && xsf.size(1) * 128 == N &&
                xsf.stride(1) == 1, "dense_i8_rows_mx: xsf must be int32 [>= M, N / 128], unit column stride");
    TORCH_CHECK(xq.stride(0) % 16 == 0 && ((uintptr_t) xq.data_ptr()) % 16 == 0, "dense_i8_rows_mx: xq rows 16-byte aligned");
    const half* xp = (const half*) x.data_ptr();
    const uint4* wp = (const uint4*) w8.data_ptr();
    const float* sp = (const float*) scale.data_ptr();
    __nv_bfloat16* yp = (__nv_bfloat16*) y.data_ptr();
    uint8_t* qp = (uint8_t*) xq.data_ptr();
    uint8_t* fp = (uint8_t*) xsf.data_ptr();
    const long long qsm = xq.stride(0), fsm = xsf.stride(0) * 4;
    if (M > 16) launch_mx_mt<4, 2, 3>(xp, wp, sp, yp, M, N, K, qp, qsm, fp, fsm, stream);
    else if (M > 8) launch_mx_mt<4, 2, 2>(xp, wp, sp, yp, M, N, K, qp, qsm, fp, fsm, stream);
    else if (spw == 4) launch_mx<4, 2>(xp, wp, sp, yp, M, N, K, qp, qsm, fp, fsm, stream);
    else launch_mx<2, 4>(xp, wp, sp, yp, M, N, K, qp, qsm, fp, fsm, stream);
    cuda_check(cudaPeekAtLastError());
#else
    TORCH_CHECK(false, "dense_i8_rows_mx: built without I8_CLUSTER");
#endif
}

// tests only: the MX epilogue's quantization alone on BF16 rows y [M, N] (N a multiple of 128) -> xq, xsf as above
void dense_i8_mx_quant(const at::Tensor& y, at::Tensor& xq, at::Tensor& xsf)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int N = (int) y.size(-1), M = (int) (y.numel() / N);
    TORCH_CHECK(y.dtype() == at::kBFloat16 && y.is_contiguous() && N % 128 == 0, "dense_i8_mx_quant: y bf16 [M, N]");
    TORCH_CHECK(xq.element_size() == 1 && xq.size(0) >= M && xq.size(1) == N && xq.stride(1) == 1 &&
                xq.stride(0) % 16 == 0, "dense_i8_mx_quant: xq");
    TORCH_CHECK(xsf.dtype() == at::kInt && xsf.size(0) >= M && xsf.size(1) * 128 == N, "dense_i8_mx_quant: xsf");
    const long long n = (long long) M * (N / 32);
    mx_quant_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>((const __nv_bfloat16*) y.data_ptr(), M, N,
        (uint8_t*) xq.data_ptr(), xq.stride(0), (uint8_t*) xsf.data_ptr(), xsf.stride(0) * 4);
    cuda_check(cudaPeekAtLastError());
}
