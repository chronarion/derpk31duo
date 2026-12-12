// What decmoe.cu and mxproj.cu share: the tensor copies, tensor memory and tensor-core instructions of a pair of SMs
// (clusters of two blocks), shared-memory barriers, waits for words of other kernels.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>

#include <cute/arch/mma_sm100_desc.hpp>
#include <cutlass/float_subbyte.h>

#define DEV __device__ __forceinline__
#define HD __host__ __device__ __forceinline__

namespace tc {

DEV uint32_t su(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEV void mb_init(const uint64_t *b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n)); }
DEV void mb_expect(const uint64_t *b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
DEV void mb_arrive_lead(const uint64_t *b) { // at the pair's first CTA
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(a) : "r"(su(b)));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(a) : "memory");
}
// ... with everything this thread wrote before it seen by the pair (it waits for the thread's copies under way too)
DEV void mb_arrive_lead_rel(const uint64_t *b) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(a) : "r"(su(b)));
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(a) : "memory");
}
// (a wait that never ends would hold the GPU: after some seconds the kernel traps instead)
DEV void mb_wait(const uint64_t *b, uint32_t parity) {
  const uint32_t addr = su(b);
  for (uint32_t i = 0;; i++) {
    uint32_t ok;
#ifdef TC_WAIT_TIMED                         // (asleep until the barrier's event, 10 ms at most)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.b32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity), "r"(10000000u) : "memory");
    if (ok) return;
    if (i > 100u) asm volatile("trap;");
#else
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.b32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
    if (ok) return;
    if (i > 1u << 26) asm volatile("trap;");
#endif
  }
}
// true in one lane of a warp, all of whose lanes come here. The compiler knows this one: an instruction whose operands must
// be the same for the whole warp (tensor copies, tensor cores) gets no loop over the lanes behind it, as it does behind
// `lane == 0`
DEV bool elect() {
  uint32_t l = 0, p = 0;
  asm volatile("{\n .reg .b32 rx;\n .reg .pred px;\n elect.sync rx|px, %2;\n @px mov.s32 %1, 1;\n mov.s32 %0, rx;\n}\n"
               : "+r"(l), "+r"(p) : "r"(0xFFFFFFFFu));
  return p != 0;
}
DEV void cluster_sync() { asm volatile("barrier.cluster.arrive.aligned;\n barrier.cluster.wait.aligned;" ::: "memory"); }
// (the one for shared memory: the fence for all of memory waits for global memory too, some 400 ns)
DEV void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void fence_async_pair() { asm volatile("fence.proxy.async.shared::cluster;" ::: "memory"); }     // (seen by the pair's other CTA)
DEV void fence_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV uint32_t ld_acq(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV bool word_seen(const unsigned long long *p, unsigned long long want, unsigned long long ns) {
  unsigned long long v, t0 = 0;
  for (;;) {
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    if (v == want) return true;
    const unsigned long long t = gtime();
    if (t0 == 0) t0 = t;
    else if (t - t0 > ns) return false;
  }
}
DEV void red_add_rel(uint32_t *p, uint32_t v) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
DEV void red_add64(unsigned long long *p, unsigned long long v) { asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
// 16 bytes of memory at once: what a load sees is one store's
DEV uint4 ld16(const uint4 *p) {
  unsigned long long lo, hi;
  asm volatile("{\n .reg .b128 t;\n ld.relaxed.gpu.global.b128 t, [%2];\n mov.b128 {%0, %1}, t;\n}\n" : "=l"(lo), "=l"(hi) : "l"(p) : "memory");
  return make_uint4((uint32_t)lo, (uint32_t)(lo >> 32), (uint32_t)hi, (uint32_t)(hi >> 32));
}
DEV void st16(uint4 *p, uint4 v) {
  const unsigned long long lo = v.x | (unsigned long long)v.y << 32, hi = v.z | (unsigned long long)v.w << 32;
  asm volatile("{\n .reg .b128 t;\n mov.b128 t, {%1, %2};\n st.relaxed.gpu.global.b128 [%0], t;\n}\n" ::"l"(p), "l"(lo), "l"(hi) : "memory");
}
DEV void cp16(void *d, const void *s) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(d)), "l"(s) : "memory");
}
// a box of a tensor map into shared memory, its bytes counted at barrier b: of the pair's first CTA (G 2), or here (G 1).
// The weights are read once a call: their lines leave the L2 first
template <int G, bool FIRST_OUT>
DEV void tma(const CUtensorMap *tm, const void *dst, uint32_t c0, uint32_t c1, const uint64_t *b) {
  const uint64_t hint = FIRST_OUT ? 0x12F0000000000000ull : 0x1000000000000000ull;
  if constexpr (G == 2)
    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1, {%3, %4}], [%2], %5;" ::"r"(su(dst)), "l"(tm), "r"(su(b) & 0xFEFFFFFFu), "r"(c0), "r"(c1), "l"(hint)
                 : "memory");
  else
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1, {%3, %4}], [%2], %5;" ::"r"(su(dst)), "l"(tm), "r"(su(b)), "r"(c0), "r"(c1), "l"(hint) : "memory");
}
// ... of a map of three dimensions, into each CTA's own memory, its bytes counted at the pair's first CTA's barrier
DEV void tma3(const CUtensorMap *tm, const void *dst, uint32_t c0, uint32_t c1, uint32_t c2, const uint64_t *b) {
  asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%3, %4, %5}], [%2];" ::"r"(su(dst)), "l"(tm), "r"(su(b) & 0xFEFFFFFFu), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
// contiguous bytes (a multiple of 16) into shared memory, counted at barrier b
DEV void bulk(void *dst, const void *src, uint32_t bytes, const uint64_t *b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su(dst)), "l"(src), "r"(bytes), "r"(su(b))
               : "memory");
}
// tensor memory and tensor cores, both CTAs
DEV void tm_after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
DEV void tm_before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
template <bool SIX> DEV void tm_cp(uint32_t col, uint64_t desc) {   // 32 x 128 bits into 4 columns of each warp's 32 rows
  if constexpr (SIX) asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4.b8x16.b6x16_p32 [%0], %1;" ::"r"(col), "l"(desc));
  else asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" ::"r"(col), "l"(desc));
}
DEV void tm_mma(uint32_t col, uint64_t da, uint64_t db, uint32_t idesc, uint32_t sfa, uint32_t sfb, uint32_t acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
               " tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n}\n"
               ::"r"(col), "l"(da), "l"(db), "r"(idesc), "r"(sfa), "r"(sfb), "r"(acc));
}
DEV void tm_commit(const uint64_t *b) {      // an arrival at b in both CTAs once the tensor cores are done
  asm volatile("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n"
               " tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], lo;\n}\n"
               ::"r"(su(b)), "r"(3u) : "memory");
}
// 16 rows x 8 columns: lane l gets rows l / 4 and l / 4 + 8, columns 2 (l % 4) and the next
DEV void tm_ld4(uint32_t addr, uint32_t *v) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr) : "memory");
}
DEV void tm_ld8(uint32_t addr, uint32_t *v) { // lane l: row l, 8 columns
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
               : "r"(addr) : "memory");
}
DEV void tm_wait_ld() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
// descriptors of operands in shared memory: rows of 128 bytes in swizzled atoms of 8, and 32 x 128 bits of scales
DEV uint64_t op_desc(uint32_t addr) { return (uint64_t)((addr >> 4) & 0x3FFFu) | (64ull << 32) | (1ull << 46) | (2ull << 61); }
DEV uint64_t sf_desc(uint32_t addr) { return (uint64_t)((addr >> 4) & 0x3FFFu) | (8ull << 32) | (1ull << 46); }

static int map_of(CUtensorMap *out, int type, const void *p, cuuint64_t w, cuuint64_t h, cuuint64_t pitch, cuuint32_t bw,
                  cuuint32_t bh, CUtensorMapSwizzle sw) {
  typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                            const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static enc_t enc = [] {
    void *l = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return l ? (enc_t)dlsym(l, "cuTensorMapEncodeTiled") : (enc_t) nullptr;
  }();
  if (!enc) return -1;
  alignas(64) CUtensorMap t;
  const cuuint64_t dims[2] = {w, h}, st[1] = {pitch};
  const cuuint32_t box[2] = {bw, bh}, one[2] = {1, 1};
  const CUresult e = enc(&t, (CUtensorMapDataType)type, 2, const_cast<void *>(p), dims, st, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (e != CUDA_SUCCESS) return (int)e;
  *out = t;
  return 0;
}

// three dimensions of 16-bit values: w x h x d, pitches in bytes; boxes bw x bh x 1, their rows swizzled as op_desc reads them
static int map_of3(CUtensorMap *out, const void *p, cuuint64_t w, cuuint64_t h, cuuint64_t d, cuuint64_t pitch, cuuint64_t slice, cuuint32_t bw, cuuint32_t bh) {
  typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                            const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static enc_t enc = [] {
    void *l = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return l ? (enc_t)dlsym(l, "cuTensorMapEncodeTiled") : (enc_t) nullptr;
  }();
  if (!enc) return -1;
  alignas(64) CUtensorMap t;
  const cuuint64_t dims[3] = {w, h, d}, st[2] = {pitch, slice};
  const cuuint32_t box[3] = {bw, bh, 1}, one[3] = {1, 1, 1};
  const CUresult e = enc(&t, CU_TENSOR_MAP_DATA_TYPE_UINT16, 3, const_cast<void *>(p), dims, st, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE,
                         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (e != CUDA_SUCCESS) return (int)e;
  *out = t;
  return 0;
}

}  // namespace tc
