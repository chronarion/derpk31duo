// SENDT (12-17): how fast the RTX gets a band request's rows out of pinned host memory, by the way it reads them. The
// service's poller copies a request with one CTA of 256 threads, every load issued before any is used: 2.0 / 3.4 / 4.5 /
// 7.9 us at 1 / 3 / 5 / 8 rows (docs/rtx-answer.md 5), about 0.85 us a row of 3,696 B. Is that one SM's limit on loads
// in flight (more CTAs would cut it) or the link's (they would not)? And does one SM get more in flight with bulk copies
// (the tensor memory accelerator) of whole rows into shared memory?
// Every copy is timed from a common start: the CTAs of a launch arrive at a counter, CTA 0 takes the start time and
// releases them by a word in device memory; each CTA stamps its end after its stores. Per (form, CTAs, rows): 300
// copies, the medians of (the last CTA's end - the start); the copied bytes are checked against the source.
//   forms: "vol" ld.volatile.global.v4 (the poller's), on 1, 2, 4, 8 CTAs (the rows' 16-byte pieces in equal shares);
//          "dev" the same from device memory (the copy without the link), 1 CTA;
//          "bulk" cp.async.bulk of each row into shared memory, one mbarrier, then the stores, 1 CTA (last: a fault
//          there ends the program, the other lines are out by then)
//   nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -o hostread hostread.cu && ./hostread [reps]
// Prints "HOSTREAD <form> ctas <C> rows <T>: p50 <us> (p10 <us>, p90 <us>)" lines and "HOSTREAD: PASS" (every copy's
// bytes right, no CUDA error) or "HOSTREAD: FAILED ...".
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int ROW = 3696;              // a request row: 3,584 E4M3 bytes and 112 scale codes (band_mailbox.h ROW_IN)
constexpr int MAXT = 8, THREADS = 256, PER = 8, MAXC = 8;
constexpr int N16 = MAXT * ROW / 16;   // 1,848 pieces of 16 B at 8 rows
static_assert(PER * THREADS >= N16, "one CTA holds a whole request in registers");

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint4 ld_vol(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// ctl: [0] arrivals, [1] go, [2] start, [8 + c] CTA c's end
__device__ __forceinline__ void start_line(unsigned long long* ctl) {
  if (threadIdx.x == 0) {
    atomicAdd(&ctl[0], 1ull);
    if (blockIdx.x == 0) {
      while (*(volatile unsigned long long*)&ctl[0] < gridDim.x) {}
      ctl[2] = gtime();
      __threadfence();
      atomicExch(&ctl[1], 1ull);
    } else {
      while (*(volatile unsigned long long*)&ctl[1] == 0ull) {}
    }
  }
  __syncthreads();
}

__global__ void __launch_bounds__(THREADS) k_vol(const uint8_t* src, uint8_t* dst, int T, unsigned long long* ctl) {
  start_line(ctl);
  const int n = T * ROW / 16, C = gridDim.x, c = blockIdx.x;
  const int lo = (int)((long long)n * c / C), hi = (int)((long long)n * (c + 1) / C);
  uint4 v[PER];
#pragma unroll
  for (int j = 0; j < PER; j++) {      // every load before any store, as the poller does
    const int i = lo + threadIdx.x + j * THREADS;
    v[j] = make_uint4(0, 0, 0, 0);
    if (i < hi) v[j] = ld_vol(src + 16 * (size_t)i);
  }
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = lo + threadIdx.x + j * THREADS;
    if (i < hi) reinterpret_cast<uint4*>(dst)[i] = v[j];
  }
  __syncthreads();
  if (threadIdx.x == 0) ctl[8 + c] = gtime();
}

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__global__ void __launch_bounds__(THREADS) k_bulk(const uint8_t* src, uint8_t* dst, int T, unsigned long long* ctl) {
  __shared__ __align__(128) uint8_t rows_s[MAXT * ROW];
  __shared__ __align__(8) unsigned long long bar;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(&bar)), "r"(1));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  start_line(ctl);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(&bar)), "r"(T * ROW) : "memory");
    for (int g = 0; g < T; g++)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(sa(rows_s + g * ROW)), "l"(src + (size_t)g * ROW), "r"(ROW), "r"(sa(&bar)) : "memory");
  }
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}"
               ::"r"(sa(&bar)) : "memory");
  const int n = T * ROW / 16;
  for (int i = threadIdx.x; i < n; i += THREADS)
    reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(rows_s)[i];
  __syncthreads();
  if (threadIdx.x == 0) ctl[8 + blockIdx.x] = gtime();
}

bool cu(cudaError_t e, const char* what) {
  if (e != cudaSuccess) printf("HOSTREAD: FAILED (%s: %s)\n", what, cudaGetErrorString(e));
  return e == cudaSuccess;
}
}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 300;
  cudaDeviceProp pr;
  if (!cu(cudaGetDeviceProperties(&pr, 0), "properties")) return 1;
  printf("HOSTREAD device %s, %d SMs; %d copies a case\n", pr.name, pr.multiProcessorCount, reps);
  uint8_t *h = nullptr, *hd = nullptr, *src_d = nullptr, *dst = nullptr;
  unsigned long long* ctl = nullptr;
  const size_t bytes = (size_t)MAXT * ROW;
  if (!cu(cudaHostAlloc(&h, 65536, cudaHostAllocMapped | cudaHostAllocPortable), "host alloc") ||
      !cu(cudaHostGetDevicePointer(reinterpret_cast<void**>(&hd), h, 0), "host pointer") || !cu(cudaMalloc(&src_d, bytes), "device source") ||
      !cu(cudaMalloc(&dst, bytes), "destination") || !cu(cudaMalloc(&ctl, 16 * 8), "control"))
    return 1;
  for (size_t i = 0; i < 65536; i++) h[i] = (uint8_t)(i * 131 + 7);
  if (!cu(cudaMemcpy(src_d, h, bytes, cudaMemcpyHostToDevice), "device source copy")) return 1;
  std::vector<uint8_t> back(bytes);
  bool good = true;
  struct Case { const char* form; int ctas; };
  const Case cases[] = {{"vol", 1}, {"vol", 2}, {"vol", 4}, {"vol", 8}, {"dev", 1}, {"bulk", 1}};
  for (const Case& cs : cases) {
    for (int T : {1, 3, 5, 8}) {
      std::vector<double> us;
      int wrong = 0;
      for (int r = 0; r < reps + 5; r++) {
        if (!cu(cudaMemset(ctl, 0, 16 * 8), "control clear") || !cu(cudaMemset(dst, 0, bytes), "destination clear"))
          return 1;
        const uint8_t* s = strcmp(cs.form, "dev") == 0 ? src_d : hd;
        if (strcmp(cs.form, "bulk") == 0) k_bulk<<<1, THREADS>>>(s, dst, T, ctl);
        else k_vol<<<cs.ctas, THREADS>>>(s, dst, T, ctl);
        if (!cu(cudaDeviceSynchronize(), cs.form)) return 1;
        unsigned long long c[16];
        if (!cu(cudaMemcpy(c, ctl, sizeof(c), cudaMemcpyDeviceToHost), "control read")) return 1;
        unsigned long long end = 0;
        for (int k = 0; k < cs.ctas; k++) end = std::max(end, c[8 + k]);
        if (r >= 5) us.push_back((double)(end - c[2]) / 1000.0);
        if (r == 5 || r == reps + 4) {
          if (!cu(cudaMemcpy(back.data(), dst, (size_t)T * ROW, cudaMemcpyDeviceToHost), "destination read")) return 1;
          if (memcmp(back.data(), h, (size_t)T * ROW) != 0) wrong++;
        }
      }
      std::sort(us.begin(), us.end());
      const auto at = [&](double p) { return us[std::min(us.size() - 1, (size_t)(p * us.size()))]; };
      printf("HOSTREAD %s ctas %d rows %d: p50 %.2f us (p10 %.2f, p90 %.2f)%s\n", cs.form, cs.ctas, T, at(.5), at(.1),
             at(.9), wrong ? "  BYTES WRONG" : "");
      fflush(stdout);
      good &= wrong == 0;
    }
  }
  printf("HOSTREAD: %s\n", good ? "PASS" : "FAILED (bytes)");
  return good ? 0 : 1;
}
