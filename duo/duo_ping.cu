// duo_ping: latency of libduolink's paths (window G1).
//
// Two stations: B answers (start it first), A drives the plan, prints the results and appends JSON lines to --out.
//   duo_ping b --bind B_ADDRESS [--port 18800] [--host]
//   duo_ping a --peer B_ADDRESS [--port 18800] [--out FILE] [--host]
// One station with its GPU: the flag (a kernel's store into host memory, seen by a spinning core, answered), the
// NIC's loopback kernel to kernel (HBM -> HBM), HBM -> host memory and host memory -> HBM:
//   duo_ping one [--out FILE]
// One station, CPU only (no GPU): the NIC's loopback through the proxy, host memory at both ends:
//   duo_ping self [--out FILE]
//
// --host: no GPU at all; host memory stands in for HBM and a CPU loop for the kernel (B reflects each message,
// A writes, posts and checks with the CPU). --dev NAME, --dev2 NAME: the RDMA devices of the first and second cable
// (default mlx5_1, mlx5_0: a DGX Station's ConnectX-8 ports; duo/rdmaaddr.py --list shows them).
// Other options: --core N (the proxy's core), --core2 N (the CPU side of a test), --gid N (default 5), --n 20000, --warm 1000,
// --quick (2,000 messages), --only NAME[,NAME] (cases whose name starts with one of these), --timeout S.
//
// A message is a payload (a pattern of the message's seq) followed by a 16-byte trailer {seq, len, tag}; the
// receiver spins on the trailer's seq, then checks every payload word (words that arrive after the trailer are
// counted as late, words that never match as bad). Two-station times are half the round trip, as perftest reports.
#include <cuda_runtime.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "duolink.h"

// ------------------------------------------------------------------------------------------------------ layout
static constexpr uint32_t STRIDE = 256u << 10;   // one slot: payload + trailer, or two halves of 128 KiB
static constexpr uint32_t HALF = STRIDE / 2;
static constexpr uint64_t SEND_OFF = 0;           // GPU arena: two send slots
static constexpr uint64_t RECV_OFF = 2ull * STRIDE;   // two receive slots
static constexpr uint64_t LOOP_OFF = 4ull * STRIDE;   // two receive slots for the one-station loopback
static constexpr uint64_t ARENA = 8ull * STRIDE;      // 2 MiB
static constexpr uint64_t BELL_OFF = 0;           // host arena: doorbells (64 B each)
static constexpr uint64_t WORD_OFF = 4096;        // single words, one per 64-byte line
static constexpr uint64_t POLL_OFF = 8192;        // pull: where the peer's trailer is read to
static constexpr uint64_t HMAIL_OFF = 64ull << 10;               // two host mailbox slots (HBM -> host)
static constexpr uint64_t HSRC_OFF = HMAIL_OFF + 2ull * STRIDE;  // two host source slots (host -> HBM)
static constexpr uint64_t HARENA = 2ull << 20;
static constexpr int W_FLAG = 0, W_ACK = 1;
static constexpr int NST = 40000;                 // stamp rows
static constexpr uint32_t TAG_REQ = 0x100, TAG_REP = 0x200;
static constexpr uint32_t MAGIC = 0xd0a91e01;

struct Trailer {
  uint64_t seq;
  uint32_t len;
  uint32_t tag;
};

__host__ __device__ __forceinline__ uint4 pat(uint64_t seq, uint32_t tag, uint32_t j) {
  uint32_t s = (uint32_t)seq, h = (uint32_t)(seq >> 32);
  uint32_t a = s * 2654435761u ^ (j + 1u) * 40503u ^ tag * 97u;
  return make_uint4(a, j ^ h ^ 0x9e3779b9u, s + j * 7u + tag, ~a ^ s);
}
__host__ __device__ __forceinline__ bool eq4(uint4 a, uint4 b) {
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

// ------------------------------------------------------------------------------------------------------ kernels
#define DEV __device__ __forceinline__
DEV uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEV uint64_t ld_acq(const volatile void *p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_rlx64(volatile void *p, uint64_t v) { asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
DEV void st_rlx32(volatile void *p, uint32_t v) { asm volatile("st.relaxed.sys.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }

struct KArgs {
  uint8_t *hbm;          // the GPU arena
  uint8_t *host;         // the host arena (device-visible pointer)
  uint64_t *st;          // stamps, 5 per message (see each kernel)
  unsigned *res;         // [0] timeouts, [1] bad words, [2] late words, [3] max lag ns, [4] bad trailers
  uint64_t base;         // first seq
  int n;                 // messages, warm-up included
  uint32_t size;         // payload bytes of the whole message
  int halves;            // 1, or 2 (two links, each half with its own trailer)
  int push;              // 1: ring doorbells; 0: the peer reads the message (pull)
  int bell0;             // first doorbell
  uint64_t send_off, dst_off, wait_off;   // slot areas (slot s at + s * STRIDE)
  uint32_t tag_out, tag_in;
  int verify_first;      // echo: check the payload before answering
  int wait_ack;          // init: wait for the host word W_ACK instead of a trailer
  uint64_t timeout_ns;   // per wait
};

DEV void send_msg(const KArgs &a, uint64_t soff, uint64_t doff, uint64_t seq) {
  const uint32_t hp = a.size / a.halves, w = hp / 16;
  for (int h = 0; h < a.halves; h++) {
    uint4 *p = (uint4 *)(a.hbm + soff + (uint64_t)h * HALF);
    for (uint32_t j = threadIdx.x; j < w; j += blockDim.x) p[j] = pat(seq, a.tag_out + h, j);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    duo_bell *bells = (duo_bell *)(a.host + BELL_OFF) + a.bell0;
    for (int h = 0; h < a.halves; h++) {
      Trailer *t = (Trailer *)(a.hbm + soff + (uint64_t)h * HALF + hp);
      st_rlx32(&t->len, hp);
      st_rlx32(&t->tag, a.tag_out + h);
      if (a.push) st_rlx64(&t->seq, seq);
    }
    __threadfence_system();
    if (a.push) {
      for (int h = 0; h < a.halves; h++) {
        st_rlx32(&bells[h].len, hp + 16);
        st_rlx32(&bells[h].src_off, (uint32_t)(soff + (uint64_t)h * HALF));
        st_rlx64(&bells[h].dst_off, doff + (uint64_t)h * HALF);
      }
      __threadfence_system();
      for (int h = 0; h < a.halves; h++) st_rlx64(&bells[h].seq, seq);
    } else {
      for (int h = 0; h < a.halves; h++) st_rlx64(&((Trailer *)(a.hbm + soff + (uint64_t)h * HALF + hp))->seq, seq);
    }
  }
  __syncthreads();
}

// thread 0 spins on the trailer(s) (or the host word W_ACK); returns nonzero after a timeout
DEV int wait_msg(const KArgs &a, uint64_t woff, uint64_t seq, int *s_err, uint64_t *s_t, long long *s_k) {
  if (threadIdx.x == 0) {
    const uint32_t hp = a.size / a.halves;
    const uint64_t t_start = gtime();
    int err = 0;
    for (int h = 0; h < a.halves && !err; h++) {
      const volatile void *p = a.wait_ack ? (const volatile void *)(a.host + WORD_OFF + W_ACK * 64)
                                          : (const volatile void *)(a.hbm + woff + (uint64_t)h * HALF + hp);
      uint32_t spins = 0;
      while (ld_acq(p) != seq)
        if ((++spins & 255) == 0 && gtime() - t_start > a.timeout_ns) {
          err = 1;
          break;
        }
      if (a.wait_ack) break;
    }
    *s_t = gtime();
    *s_k = clock64();
    *s_err = err;
    if (err) atomicAdd(&a.res[0], 1u);
  }
  __syncthreads();
  return *s_err;
}

// every payload word against the pattern; a word that matches only later is late (its lag kept), never: bad
DEV void verify(const KArgs &a, uint64_t woff, uint64_t seq) {
  const uint32_t hp = a.size / a.halves, w = hp / 16;
  for (int h = 0; h < a.halves; h++) {
    const uint4 *p = (const uint4 *)(a.hbm + woff + (uint64_t)h * HALF);
    for (uint32_t j = threadIdx.x; j < w; j += blockDim.x) {
      const uint4 e = pat(seq, a.tag_in + h, j);
      uint4 v = __ldcg(p + j);
      if (eq4(v, e)) continue;
      bool ok = false;
      uint64_t dt = 0;
      if (*(volatile unsigned *)&a.res[1] < 64) {
        const uint64_t t0 = gtime();
        while ((dt = gtime() - t0) < 200000) {
          v = __ldcv(p + j);
          if (eq4(v, e)) {
            ok = true;
            break;
          }
        }
      }
      if (ok) {
        atomicAdd(&a.res[2], 1u);
        atomicMax(&a.res[3], (unsigned)dt);
      } else {
        atomicAdd(&a.res[1], 1u);
      }
    }
    if (threadIdx.x == 0) {
      const volatile Trailer *t = (const volatile Trailer *)(a.hbm + woff + (uint64_t)h * HALF + hp);
      if (t->len != hp || t->tag != a.tag_in + h) atomicAdd(&a.res[4], 1u);
    }
  }
  __syncthreads();
}

// A: send, wait for the answer, check it. Stamps: t0 start, t1 doorbell rung, t2 answer seen, k0, k2 (clock64)
__global__ void __launch_bounds__(1024) k_init(KArgs a) {
  __shared__ int s_err;
  __shared__ uint64_t s_t;
  __shared__ long long s_k;
  for (int i = 0; i < a.n; i++) {
    const uint64_t seq = a.base + i, so = (uint64_t)(i & 1) * STRIDE;
    const uint64_t t0 = gtime();
    const long long k0 = clock64();
    send_msg(a, a.send_off + so, a.dst_off + so, seq);
    const uint64_t t1 = gtime();
    if (wait_msg(a, a.wait_off + so, seq, &s_err, &s_t, &s_k)) break;
    if (threadIdx.x == 0) {
      uint64_t *s = a.st + 5ull * i;
      s[0] = t0;
      s[1] = t1;
      s[2] = s_t;
      s[3] = (uint64_t)k0;
      s[4] = (uint64_t)s_k;
    }
    if (!a.wait_ack) verify(a, a.wait_off + so, seq);
  }
}

// B: wait, answer, check. Stamps: t0 message seen, t1 answer's doorbell rung
__global__ void __launch_bounds__(1024) k_echo(KArgs a) {
  __shared__ int s_err;
  __shared__ uint64_t s_t;
  __shared__ long long s_k;
  for (int i = 0; i < a.n; i++) {
    const uint64_t seq = a.base + i, so = (uint64_t)(i & 1) * STRIDE;
    if (wait_msg(a, a.wait_off + so, seq, &s_err, &s_t, &s_k)) break;
    const uint64_t t0 = s_t;
    if (a.verify_first) verify(a, a.wait_off + so, seq);
    send_msg(a, a.send_off + so, a.dst_off + so, seq);
    if (threadIdx.x == 0) {
      uint64_t *s = a.st + 5ull * i;
      s[0] = t0;
      s[1] = gtime();
    }
    if (!a.verify_first) verify(a, a.wait_off + so, seq);
  }
}

// the flag: one thread stores seq into W_FLAG (host memory) and spins on W_ACK (host memory), which a core answers.
// Stamps: t0 before the store, t1 after it, t2 answer seen, k0, k2
__global__ void k_flag(KArgs a) {
  volatile uint64_t *flag = (volatile uint64_t *)(a.host + WORD_OFF + W_FLAG * 64);
  const volatile uint64_t *ack = (const volatile uint64_t *)(a.host + WORD_OFF + W_ACK * 64);
  for (int i = 0; i < a.n; i++) {
    const uint64_t seq = a.base + i;
    const uint64_t t0 = gtime();
    const long long k0 = clock64();
    st_rlx64(flag, seq);
    const uint64_t t1 = gtime();
    const uint64_t t_start = t1;
    uint32_t spins = 0;
    int err = 0;
    while (ld_acq(ack) != seq)
      if ((++spins & 255) == 0 && gtime() - t_start > a.timeout_ns) {
        err = 1;
        break;
      }
    if (err) {
      atomicAdd(&a.res[0], 1u);
      break;
    }
    uint64_t *s = a.st + 5ull * i;
    s[0] = t0;
    s[1] = t1;
    s[2] = gtime();
    s[3] = (uint64_t)k0;
    s[4] = (uint64_t)clock64();
  }
}

// host -> HBM: wait for the trailer in HBM, then store seq into W_FLAG for the core that wrote it. Stamps: t0
// trailer seen, t1 flag stored
__global__ void __launch_bounds__(1024) k_recvflag(KArgs a) {
  __shared__ int s_err;
  __shared__ uint64_t s_t;
  __shared__ long long s_k;
  volatile uint64_t *flag = (volatile uint64_t *)(a.host + WORD_OFF + W_FLAG * 64);
  for (int i = 0; i < a.n; i++) {
    const uint64_t seq = a.base + i, so = (uint64_t)(i & 1) * STRIDE;
    if (wait_msg(a, a.wait_off + so, seq, &s_err, &s_t, &s_k)) break;
    if (threadIdx.x == 0) {
      st_rlx64(flag, seq);
      uint64_t *s = a.st + 5ull * i;
      s[0] = s_t;
      s[1] = gtime();
    }
    verify(a, a.wait_off + so, seq);
  }
}

// ------------------------------------------------------------------------------------------------------ host
static void die(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fprintf(stderr, "duo_ping: ");
  vfprintf(stderr, fmt, ap);
  fprintf(stderr, "\n");
  va_end(ap);
  exit(1);
}
#define CK(x)                                                                        \
  do {                                                                               \
    cudaError_t e_ = (x);                                                            \
    if (e_ != cudaSuccess) die("%s: %s (line %d)", #x, cudaGetErrorString(e_), __LINE__); \
  } while (0)

static uint64_t rt_ns() {   // CLOCK_REALTIME: comparable with the GPU's globaltimer if the two agree
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
static void pin(int core) {
  if (core < 0) return;
  cpu_set_t cs;
  CPU_ZERO(&cs);
  CPU_SET(core, &cs);
  if (pthread_setaffinity_np(pthread_self(), sizeof cs, &cs))
    fprintf(stderr, "duo_ping: cannot pin to core %d (outside the allowed cores?)\n", core);
}

struct Opt {
  std::string role, peer, bind, out, only, dev = "mlx5_1", dev2 = "mlx5_0";
  int port = 18800, core = 6, core2 = 7, gid = 5, n = 20000, warm = 1000, timeout = 600;
  bool host = false;
};

struct Station {
  bool gpu = false;
  uint8_t *hbm = nullptr;      // GPU arena (host memory with --host)
  uint8_t *host = nullptr;     // host arena
  uint8_t *host_d = nullptr;   // its device-visible pointer
  duo_dev *dev[2] = {nullptr, nullptr};   // link 1 (mlx5_1), link 2 (mlx5_0)
  duo_mr amr[2], hmr[2];       // the arena and the host arena on each device
  duo_qp *qp[2] = {nullptr, nullptr};
  duo_remote rem[2];
  duo_qp *lq = nullptr;        // loopback (link 1's device)
  uint64_t *d_st = nullptr;
  unsigned *d_res = nullptr;
  cudaStream_t s = nullptr;
  char name[64] = "";
};

static void setup(Station &S, const Opt &o, int nlinks) {
  S.gpu = !o.host;
  if (S.gpu) {
    CK(cudaSetDevice(0));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    snprintf(S.name, sizeof S.name, "%.63s", p.name);
    char bus[32];
    CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0));
    printf("GPU: %s (%s)\n", p.name, bus);
    void *raw = nullptr;
    CK(cudaMalloc(&raw, ARENA + (2u << 20)));
    S.hbm = (uint8_t *)(((uintptr_t)raw + (2u << 20) - 1) & ~(uintptr_t)((2u << 20) - 1));
    CK(cudaMemset(S.hbm, 0, ARENA));
    CK(cudaHostAlloc((void **)&S.host, HARENA, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(S.host, 0, HARENA);
    CK(cudaHostGetDevicePointer((void **)&S.host_d, S.host, 0));
    CK(cudaMalloc((void **)&S.d_st, (size_t)NST * 5 * 8));
    CK(cudaMalloc((void **)&S.d_res, 64));
    CK(cudaStreamCreateWithFlags(&S.s, cudaStreamNonBlocking));
    CK(cudaDeviceSynchronize());
  } else {
    snprintf(S.name, sizeof S.name, "host memory");
    if (posix_memalign((void **)&S.hbm, 1 << 16, ARENA) || posix_memalign((void **)&S.host, 1 << 16, HARENA))
      die("posix_memalign");
    memset(S.hbm, 0, ARENA);
    memset(S.host, 0, HARENA);
    S.host_d = S.host;
  }
  const char *names[2] = {o.dev.c_str(), o.dev2.c_str()};
  for (int l = 0; l < nlinks; l++) {
    S.dev[l] = duo_dev_open(names[l], 1, o.gid);
    if (!S.dev[l]) die("%s", duo_err());
    int r = S.gpu ? duo_reg_gpu(S.dev[l], S.hbm, ARENA, &S.amr[l]) : duo_reg_host(S.dev[l], S.hbm, ARENA, &S.amr[l]);
    if (r || duo_reg_host(S.dev[l], S.host, HARENA, &S.hmr[l])) die("%s", duo_err());
    const uint8_t *g = duo_dev_gid(S.dev[l]);
    printf("link %d: %s, GID %u.%u.%u.%u, arena registered (%s)\n", l + 1, names[l], g[12], g[13], g[14], g[15],
           S.gpu ? "dma-buf" : "host");
  }
  fflush(stdout);
}

static int drain(duo_qp *q) {
  while (duo_inflight(q) > 0)
    if (duo_poll(q) < 0) return -1;
  return 0;
}

// ---- a C2C copy in the same process (host -> HBM, 1 GiB pinned buffers), on its own stream
struct Load {
  void *h = nullptr, *d = nullptr;
  cudaStream_t s = nullptr;
  std::thread th;
  std::atomic<int> stop{0};
  double gbs = 0;
  void start() {
    if (!h) {
      CK(cudaHostAlloc(&h, 1ull << 30, cudaHostAllocDefault));
      memset(h, 1, 1ull << 30);
      CK(cudaMalloc(&d, 1ull << 30));
      CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }
    stop.store(0);
    gbs = 0;
    th = std::thread([this] {
      uint64_t bytes = 0, t0 = rt_ns();
      while (!stop.load()) {
        for (int k = 0; k < 4; k++) CK(cudaMemcpyAsync(d, h, 1ull << 30, cudaMemcpyHostToDevice, s));
        CK(cudaStreamSynchronize(s));
        bytes += 4ull << 30;
      }
      gbs = bytes / ((rt_ns() - t0) * 1e-9) / 1e9;
    });
    sleep(2);
  }
  double end() {
    stop.store(1);
    th.join();
    return gbs;
  }
};

// ---- stats
struct St {
  double p50 = 0, p90 = 0, p99 = 0, p999 = 0, max = 0, mean = 0;
  int n = 0;
};
static St stats(std::vector<double> v) {
  St s;
  s.n = (int)v.size();
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
  s.p50 = q(0.5);
  s.p90 = q(0.9);
  s.p99 = q(0.99);
  s.p999 = q(0.999);
  s.max = v.back();
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / v.size();
  return s;
}

// ---- results: a human line and a JSON line
struct Out {
  std::string json;
  void kv(const char *k, double v) {
    char b[96];
    snprintf(b, sizeof b, "%s\"%s\": %.4f", json.empty() ? "" : ", ", k, v);
    json += b;
  }
  void ks(const char *k, const char *v) {
    std::string s(v);
    for (char &ch : s)
      if (ch == '"' || ch == '\\' || (unsigned char)ch < 32) ch = '\'';
    json += std::string(json.empty() ? "" : ", ") + "\"" + k + "\": \"" + s + "\"";
  }
  void st(const char *k, const St &s) {
    std::string p(k);
    kv((p + "_p50").c_str(), s.p50);
    kv((p + "_p90").c_str(), s.p90);
    kv((p + "_p99").c_str(), s.p99);
    kv((p + "_p999").c_str(), s.p999);
    kv((p + "_max").c_str(), s.max);
    kv((p + "_mean").c_str(), s.mean);
  }
};
static void emit(const Opt &o, Out &j) {
  if (o.out.empty()) return;
  FILE *f = fopen(o.out.c_str(), "a");
  if (!f) die("cannot open %s", o.out.c_str());
  fprintf(f, "{%s}\n", j.json.c_str());
  fclose(f);
}

static bool wanted(const Opt &o, const char *name) {
  if (o.only.empty()) return true;
  size_t a = 0;
  while (a <= o.only.size()) {
    size_t b = o.only.find(',', a);
    if (b == std::string::npos) b = o.only.size();
    std::string p = o.only.substr(a, b - a);
    if (!p.empty() && !strncmp(name, p.c_str(), p.size())) return true;
    a = b + 1;
  }
  return false;
}

// ---------------------------------------------------------------------------------------------- two stations
struct Hello {
  uint32_t magic;
  int32_t gpu;
  char host[48];
  char gpu_name[64];
};
struct Case {
  char name[40];
  int32_t kind;          // 0 end, 1 ping-pong
  int32_t size, halves, link, push, n, warm, load, verify_first, reflect;
  uint64_t base;
};
struct Reply {
  int32_t ok;
  uint32_t timeouts, bad, late, maxlag, badtrailer;
  double turn_p50, turn_p99, load_gbs;
  uint64_t posts;
  char msg[96];
};

static void io(int sock, const void *p, size_t n, bool wr) {
  // fixed-size records one way: write or read exactly n bytes
  const char *c = (const char *)p;
  size_t done = 0;
  while (done < n) {
    ssize_t k = wr ? write(sock, c + done, n - done) : read(sock, (char *)c + done, n - done);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) die("control socket: %s", k == 0 ? "closed by the peer" : strerror(errno));
    done += k;
  }
}

static KArgs kbase(Station &S, const Case &c, uint64_t timeout_ns) {
  KArgs a;
  memset(&a, 0, sizeof a);
  a.hbm = S.hbm;
  a.host = S.host_d;
  a.st = S.d_st;
  a.res = S.d_res;
  a.base = c.base;
  a.n = c.n + c.warm;
  a.size = c.size;
  a.halves = c.halves;
  a.push = c.push;
  a.bell0 = 0;
  a.timeout_ns = timeout_ns;
  return a;
}

static duo_proxy *start_proxy(Station &S, const Case &c, int core) {
  duo_chan ch[2];
  duo_bell *bells = (duo_bell *)(S.host + BELL_OFF);
  for (int h = 0; h < c.halves; h++) {
    int l = c.halves == 2 ? h : c.link - 1;
    ch[h] = {S.qp[l], &S.amr[l], S.rem[l].addr, S.rem[l].rkey, &bells[h]};
  }
  duo_proxy *p = duo_proxy_start(ch, c.halves, core);
  if (!p) die("%s", duo_err());
  return p;
}

// pull: read the peer's send-slot trailer until it shows the next seq, then read the message into our receive slot
struct Puller {
  std::thread th;
  std::atomic<int> stop{0};
  int err = 0;
  char msg[128] = "";
  void start(Station &S, const Case &c, int core) {
    th = std::thread([&S, c, core, this] {
      pin(core);
      const int l = c.link - 1;
      duo_qp *q = S.qp[l];
      const uint32_t hp = c.size;
      volatile Trailer *land = (volatile Trailer *)(S.host + POLL_OFF);
      for (int i = 0; i < c.n + c.warm && !err; i++) {
        const uint64_t seq = c.base + i, so = (uint64_t)(i & 1) * STRIDE;
        const uint64_t src = S.rem[l].addr + SEND_OFF + so;
        const uint64_t t_start = rt_ns();
        for (;;) {
          if (duo_read(q, &S.hmr[l], POLL_OFF, src + hp, S.rem[l].rkey, 16) || drain(q)) {
            err = 1;
            snprintf(msg, sizeof msg, "%s", duo_err());
            break;
          }
          if (land->seq == seq) break;
          if (stop.load() || rt_ns() - t_start > 20000000000ull) {
            err = 2;
            snprintf(msg, sizeof msg, "pull: message %d never came", i);
            break;
          }
        }
        if (err) break;
        if (duo_read(q, &S.amr[l], RECV_OFF + so, src, S.rem[l].rkey, hp + 16)) {
          err = 1;
          snprintf(msg, sizeof msg, "%s", duo_err());
        }
      }
      if (drain(q) && !err) {
        err = 1;
        snprintf(msg, sizeof msg, "%s", duo_err());
      }
    });
  }
  int join() {
    stop.store(1);
    th.join();
    return err;
  }
};

static void fill_pattern(uint8_t *p, uint64_t seq, uint32_t tag, uint32_t bytes) {
  uint4 *w = (uint4 *)p;
  for (uint32_t j = 0; j < bytes / 16; j++) w[j] = pat(seq, tag, j);
}
static uint32_t check_pattern(const uint8_t *p, uint64_t seq, uint32_t tag, uint32_t bytes) {
  const volatile uint4 *w = (const volatile uint4 *)p;
  uint32_t bad = 0;
  for (uint32_t j = 0; j < bytes / 16; j++) {
    uint4 v;
    v.x = w[j].x;
    v.y = w[j].y;
    v.z = w[j].z;
    v.w = w[j].w;
    if (!eq4(v, pat(seq, tag, j))) bad++;
  }
  return bad;
}
static bool spin_seq(const volatile uint64_t *p, uint64_t seq, double timeout_s) {
  const uint64_t t0 = rt_ns();
  uint32_t k = 0;
  while (__atomic_load_n(p, __ATOMIC_ACQUIRE) != seq)
    if ((++k & 4095) == 0 && rt_ns() - t0 > (uint64_t)(timeout_s * 1e9)) return false;
  return true;
}

// B --host: reflect each message back from the receive slot (payload and trailer as they came)
static void host_echo(Station &S, const Case &c, int core, Reply &r, std::vector<double> &turn) {
  pin(core);
  const uint32_t hp = c.size / c.halves;
  for (int i = 0; i < c.n + c.warm; i++) {
    const uint64_t seq = c.base + i, so = (uint64_t)(i & 1) * STRIDE;
    bool ok = true;
    for (int h = 0; h < c.halves && ok; h++)
      ok = spin_seq(&((volatile Trailer *)(S.hbm + RECV_OFF + so + (uint64_t)h * HALF + hp))->seq, seq, 20);
    if (!ok) {
      r.timeouts++;
      return;
    }
    const uint64_t t0 = rt_ns();
    for (int h = 0; h < c.halves; h++) {
      int l = c.halves == 2 ? h : c.link - 1;
      uint64_t off = RECV_OFF + so + (uint64_t)h * HALF;
      if (duo_write(S.qp[l], &S.amr[l], off, S.rem[l].addr + off, S.rem[l].rkey, hp + 16, 0)) {
        snprintf(r.msg, sizeof r.msg, "%s", duo_err());
        r.timeouts++;
        return;
      }
    }
    if (i >= c.warm) turn.push_back((rt_ns() - t0) * 1e-3);
  }
  for (int l = 0; l < 2; l++)
    if (S.qp[l] && drain(S.qp[l])) snprintf(r.msg, sizeof r.msg, "%s", duo_err());
}

// A --host: write, post, wait for the answer, check it (writes and checks are outside the timed part)
static void host_init(Station &S, const Case &c, int core, std::vector<double> &ow, Reply &r) {
  pin(core);
  const uint32_t hp = c.size / c.halves;
  const uint32_t tag_in = c.reflect ? TAG_REQ : TAG_REP;
  for (int i = 0; i < c.n + c.warm; i++) {
    const uint64_t seq = c.base + i, so = (uint64_t)(i & 1) * STRIDE;
    for (int h = 0; h < c.halves; h++) {
      uint8_t *m = S.hbm + SEND_OFF + so + (uint64_t)h * HALF;
      fill_pattern(m, seq, TAG_REQ + h, hp);
      Trailer *t = (Trailer *)(m + hp);
      t->len = hp;
      t->tag = TAG_REQ + h;
      t->seq = seq;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    const uint64_t t0 = rt_ns();
    for (int h = 0; h < c.halves; h++) {
      int l = c.halves == 2 ? h : c.link - 1;
      uint64_t off = (uint64_t)h * HALF + so;
      if (duo_write(S.qp[l], &S.amr[l], SEND_OFF + off, S.rem[l].addr + RECV_OFF + off, S.rem[l].rkey, hp + 16, 0))
        die("%s", duo_err());
    }
    bool ok = true;
    for (int h = 0; h < c.halves && ok; h++)
      ok = spin_seq(&((volatile Trailer *)(S.hbm + RECV_OFF + so + (uint64_t)h * HALF + hp))->seq, seq, 5);
    const uint64_t t2 = rt_ns();
    if (!ok) {
      r.timeouts++;
      return;
    }
    if (i >= c.warm) ow.push_back((t2 - t0) * 0.5e-3);
    for (int h = 0; h < c.halves; h++) {
      const uint8_t *m = S.hbm + RECV_OFF + so + (uint64_t)h * HALF;
      r.bad += check_pattern(m, seq, tag_in + h, hp);
      const volatile Trailer *t = (const volatile Trailer *)(m + hp);
      if (t->len != hp || t->tag != tag_in + h) r.badtrailer++;
    }
  }
  for (int l = 0; l < 2; l++)
    if (S.qp[l] && drain(S.qp[l])) die("%s", duo_err());
}

static int run_b(const Opt &o) {
  Station S;
  setup(S, o, 2);
  printf("B: waiting for A on %s:%d\n", o.bind.empty() ? "*" : o.bind.c_str(), o.port);
  fflush(stdout);
  int sock = duo_tcp_accept(o.bind.empty() ? nullptr : o.bind.c_str(), o.port, o.timeout);
  if (sock < 0) die("%s", duo_err());
  Hello me, peer;
  memset(&me, 0, sizeof me);
  me.magic = MAGIC;
  me.gpu = S.gpu;
  gethostname(me.host, sizeof me.host - 1);
  snprintf(me.gpu_name, sizeof me.gpu_name, "%s", S.name);
  if (duo_tcp_swap(sock, &me, &peer, sizeof me)) die("%s", duo_err());
  if (peer.magic != MAGIC) die("A runs another duo_ping version");
  for (int l = 0; l < 2; l++) {
    S.qp[l] = duo_qp_create(S.dev[l], 256);
    if (!S.qp[l] || duo_qp_connect(S.qp[l], sock, &S.amr[l], &S.rem[l])) die("%s", duo_err());
  }
  printf("B: connected to %s (%s), both links\n", peer.host, peer.gpu_name);
  fflush(stdout);
  Load load;
  std::vector<uint64_t> h_st((size_t)NST * 5);
  for (;;) {
    Case c;
    io(sock, &c, sizeof c, false);
    if (c.kind == 0) break;
    Reply r;
    memset(&r, 0, sizeof r);
    int32_t ready = 1;
    if (!S.gpu && (!c.push || c.load == 2)) {
      ready = 0;
      snprintf(r.msg, sizeof r.msg, "B runs on host memory: no pull, no load");
    }
    if (c.n + c.warm > NST) {
      ready = 0;
      snprintf(r.msg, sizeof r.msg, "too many messages");
    }
    if (!ready) {
      io(sock, &ready, 4, true);
      io(sock, &r, sizeof r, true);
      continue;
    }
    std::vector<double> turn;
    if (S.gpu) {
      if (c.load == 2) load.start();
      duo_proxy *px = nullptr;
      Puller pl;
      if (c.push) px = start_proxy(S, c, o.core);
      else pl.start(S, c, o.core);
      KArgs a = kbase(S, c, 20000000000ull);
      a.send_off = SEND_OFF;
      a.dst_off = RECV_OFF;
      a.wait_off = RECV_OFF;
      a.tag_out = TAG_REP;
      a.tag_in = TAG_REQ;
      a.verify_first = c.verify_first;
      CK(cudaMemsetAsync(S.d_res, 0, 64, S.s));
      CK(cudaMemsetAsync(S.d_st, 0, (size_t)(c.n + c.warm) * 40, S.s));
      k_echo<<<1, 1024, 0, S.s>>>(a);
      CK(cudaGetLastError());
      io(sock, &ready, 4, true);
      CK(cudaStreamSynchronize(S.s));
      if (px) {
        r.posts = duo_proxy_posts(px);
        if (duo_proxy_failed(px)) snprintf(r.msg, sizeof r.msg, "B's proxy failed");
        duo_proxy_stop(px);
      } else if (pl.join()) {
        snprintf(r.msg, sizeof r.msg, "%s", pl.msg);
      }
      if (c.load == 2) r.load_gbs = load.end();
      unsigned res[16];
      CK(cudaMemcpy(res, S.d_res, 64, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h_st.data(), S.d_st, (size_t)(c.n + c.warm) * 40, cudaMemcpyDeviceToHost));
      r.timeouts = res[0];
      r.bad = res[1];
      r.late = res[2];
      r.maxlag = res[3];
      r.badtrailer = res[4];
      for (int i = c.warm; i < c.n + c.warm; i++)
        if (h_st[5 * i + 1]) turn.push_back((h_st[5 * i + 1] - h_st[5 * i]) * 1e-3);
    } else {
      io(sock, &ready, 4, true);
      host_echo(S, c, o.core2, r, turn);
    }
    St t = stats(turn);
    r.ok = 1;
    r.turn_p50 = t.p50;
    r.turn_p99 = t.p99;
    io(sock, &r, sizeof r, true);
  }
  printf("B: done\n");
  return 0;
}

static std::vector<Case> plan_two(const Opt &o, bool a_gpu, bool b_gpu) {
  std::vector<Case> v;
  auto add = [&](const char *name, int size, int halves, int link, int push, int load, int vf) {
    if (!wanted(o, name)) return;
    if (!a_gpu && (!push || load == 1)) return;
    if (!b_gpu && (!push || load == 2)) return;
    Case c;
    memset(&c, 0, sizeof c);
    snprintf(c.name, sizeof c.name, "%s", name);
    c.kind = 1;
    c.size = size;
    c.halves = halves;
    c.link = link;
    c.push = push;
    c.n = o.n;
    c.warm = o.warm;
    c.load = load;
    c.verify_first = vf;
    c.reflect = !b_gpu;
    v.push_back(c);
  };
  add("order-143360", 143360, 1, 1, 1, 0, 1);
  add("l1-64", 64, 1, 1, 1, 0, 0);
  add("l1-18496", 18496, 1, 1, 1, 0, 0);
  add("l1-36864", 36864, 1, 1, 1, 0, 0);
  add("l1-73728", 73728, 1, 1, 1, 0, 0);
  add("l1-143360", 143360, 1, 1, 1, 0, 0);
  add("l2-36864", 36864, 1, 2, 1, 0, 0);
  add("l2-73728", 73728, 1, 2, 1, 0, 0);
  add("split-73728", 73728, 2, 0, 1, 0, 0);
  add("split-143360", 143360, 2, 0, 1, 0, 0);
  add("loadA-36864", 36864, 1, 1, 1, 1, 0);
  add("loadA-73728", 73728, 1, 1, 1, 1, 0);
  add("loadB-36864", 36864, 1, 1, 1, 2, 0);
  add("loadB-73728", 73728, 1, 1, 1, 2, 0);
  add("pull-18496", 18496, 1, 1, 0, 0, 0);
  add("pull-36864", 36864, 1, 1, 0, 0, 0);
  add("l1again-36864", 36864, 1, 1, 1, 0, 0);
  return v;
}

static int run_a(const Opt &o) {
  Station S;
  setup(S, o, 2);
  int sock = duo_tcp_connect(o.peer.c_str(), o.port, 120);
  if (sock < 0) die("%s", duo_err());
  Hello me, peer;
  memset(&me, 0, sizeof me);
  me.magic = MAGIC;
  me.gpu = S.gpu;
  gethostname(me.host, sizeof me.host - 1);
  snprintf(me.gpu_name, sizeof me.gpu_name, "%s", S.name);
  if (duo_tcp_swap(sock, &me, &peer, sizeof me)) die("%s", duo_err());
  if (peer.magic != MAGIC) die("B runs another duo_ping version");
  for (int l = 0; l < 2; l++) {
    S.qp[l] = duo_qp_create(S.dev[l], 256);
    if (!S.qp[l] || duo_qp_connect(S.qp[l], sock, &S.amr[l], &S.rem[l])) die("%s", duo_err());
  }
  printf("A (%s, %s) <-> B (%s, %s): both links connected\n", me.host, me.gpu_name, peer.host, peer.gpu_name);
  fflush(stdout);
  std::vector<Case> plan = plan_two(o, S.gpu, peer.gpu);
  Load load;
  std::vector<uint64_t> h_st((size_t)NST * 5);
  uint64_t next = 1000000;
  int stop_hits = 0;
  for (Case &c : plan) {
    c.base = next;
    next += c.n + c.warm + 64;
    if (c.load == 1) load.start();
    io(sock, &c, sizeof c, true);
    int32_t ready = 0;
    io(sock, &ready, 4, false);
    Reply r, mine;
    memset(&mine, 0, sizeof mine);
    if (!ready) {
      io(sock, &r, sizeof r, false);
      printf("%-16s refused by B: %s\n", c.name, r.msg);
      if (c.load == 1) load.end();
      continue;
    }
    std::vector<double> ow, ow_clk, send;
    double a_gbs = 0;
    if (S.gpu) {
      duo_proxy *px = nullptr;
      Puller pl;
      if (c.push) px = start_proxy(S, c, o.core);
      else pl.start(S, c, o.core);
      KArgs a = kbase(S, c, 2000000000ull);
      a.send_off = SEND_OFF;
      a.dst_off = RECV_OFF;
      a.wait_off = RECV_OFF;
      a.tag_out = TAG_REQ;
      a.tag_in = c.reflect ? TAG_REQ : TAG_REP;
      CK(cudaMemsetAsync(S.d_res, 0, 64, S.s));
      CK(cudaMemsetAsync(S.d_st, 0, (size_t)(c.n + c.warm) * 40, S.s));
      k_init<<<1, 1024, 0, S.s>>>(a);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(S.s));
      if (px) {
        if (duo_proxy_failed(px)) snprintf(mine.msg, sizeof mine.msg, "A's proxy failed");
        duo_proxy_stop(px);
      } else if (pl.join()) {
        snprintf(mine.msg, sizeof mine.msg, "%s", pl.msg);
      }
      unsigned res[16];
      CK(cudaMemcpy(res, S.d_res, 64, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h_st.data(), S.d_st, (size_t)(c.n + c.warm) * 40, cudaMemcpyDeviceToHost));
      mine.timeouts = res[0];
      mine.bad = res[1];
      mine.late = res[2];
      mine.maxlag = res[3];
      mine.badtrailer = res[4];
      int first = -1, last = -1;
      for (int i = c.warm; i < c.n + c.warm; i++) {
        const uint64_t *s = &h_st[5 * i];
        if (!s[2]) break;
        if (first < 0) first = i;
        last = i;
        ow.push_back((s[2] - s[0]) * 0.5e-3);
        send.push_back((s[1] - s[0]) * 1e-3);
      }
      if (first >= 0 && last > first) {   // clock64 cycles -> ns at this run's own rate
        const uint64_t *f = &h_st[5 * first], *l = &h_st[5 * last];
        double ns_per_clk = double(l[2] - f[0]) / double(l[4] - f[3]);
        for (int i = first; i <= last; i++) ow_clk.push_back((h_st[5 * i + 4] - h_st[5 * i + 3]) * ns_per_clk * 0.5e-3);
      }
    } else {
      host_init(S, c, o.core2, ow, mine);
    }
    if (c.load == 1) a_gbs = load.end();
    io(sock, &r, sizeof r, false);
    St w = stats(ow), wc = stats(ow_clk), sd = stats(send);
    const bool broken = mine.timeouts || r.timeouts || mine.bad || r.bad || mine.badtrailer || r.badtrailer ||
                        mine.msg[0] || r.msg[0] || w.n < c.n;
    printf("%-16s %6d B %s%s one way p50 %6.2f p90 %6.2f p99 %6.2f p99.9 %6.2f max %7.2f us (clk p50 %6.2f) | "
           "A send %.2f, B turn %.2f us | n %d | late %u/%u bad %u/%u%s%s%s\n",
           c.name, c.size, c.push ? "push" : "pull", c.halves == 2 ? " 2 links" : (c.link == 2 ? " link 2" : ""),
           w.p50, w.p90, w.p99, w.p999, w.max, wc.p50, sd.p50, r.turn_p50, w.n, mine.late, r.late, mine.bad, r.bad,
           c.load == 1 ? " | load on A" : (c.load == 2 ? " | load on B" : ""), broken ? " | BROKEN" : "",
           (mine.msg[0] || r.msg[0]) ? " (see below)" : "");
    if (c.load) printf("%16s C2C copy %.1f GB/s\n", "", c.load == 1 ? a_gbs : r.load_gbs);
    if (mine.msg[0]) printf("%16s A: %s\n", "", mine.msg);
    if (r.msg[0]) printf("%16s B: %s\n", "", r.msg);
    if (mine.timeouts || r.timeouts) printf("%16s timeouts: A %u, B %u\n", "", mine.timeouts, r.timeouts);
    fflush(stdout);
    if (!strcmp(c.name, "l1-36864") && (w.p50 > 13 || w.p999 > 60)) stop_hits++;
    Out j;
    j.ks("case", c.name);
    j.ks("a", me.host);
    j.ks("b", peer.host);
    j.ks("a_mem", S.gpu ? "hbm" : "host");
    j.ks("b_mem", peer.gpu ? "hbm" : "host");
    j.kv("size", c.size);
    j.kv("halves", c.halves);
    j.kv("link", c.link);
    j.kv("push", c.push);
    j.kv("load", c.load);
    j.kv("load_gbs", c.load == 1 ? a_gbs : r.load_gbs);
    j.kv("n", w.n);
    j.st("ow", w);
    j.kv("ow_clk_p50", wc.p50);
    j.kv("send_p50", sd.p50);
    j.kv("b_turn_p50", r.turn_p50);
    j.kv("b_turn_p99", r.turn_p99);
    j.kv("a_late", mine.late);
    j.kv("b_late", r.late);
    j.kv("a_maxlag_ns", mine.maxlag);
    j.kv("b_maxlag_ns", r.maxlag);
    j.kv("a_bad", mine.bad);
    j.kv("b_bad", r.bad);
    j.kv("bad_trailers", mine.badtrailer + r.badtrailer);
    j.kv("timeouts", mine.timeouts + r.timeouts);
    j.ks("a_msg", mine.msg);
    j.ks("b_msg", r.msg);
    j.kv("broken", broken);
    emit(o, j);
  }
  Case end;
  memset(&end, 0, sizeof end);
  io(sock, &end, sizeof end, true);
  printf("A: done%s\n", stop_hits ? " (STOP: 36 KB over 13 us median or p99.9 over 60 us)" : "");
  return 0;
}

// ------------------------------------------------------------------------------------------------ one station
static Case one_case(const Opt &o, const char *name, int size, uint64_t &next) {
  Case c;
  memset(&c, 0, sizeof c);
  snprintf(c.name, sizeof c.name, "%s", name);
  c.kind = 1;
  c.size = size;
  c.halves = 1;
  c.link = 1;
  c.push = 1;
  c.n = o.n;
  c.warm = o.warm;
  c.base = next;
  next += c.n + c.warm + 64;
  return c;
}

static void head(Out &j, const Station &S, const Case &c, const char *kind, int load, double gbs) {
  char h[48];
  gethostname(h, sizeof h - 1);
  j.ks("case", c.name);
  j.ks("kind", kind);
  j.ks("station", h);
  j.ks("mem", S.gpu ? "hbm" : "host");
  j.kv("size", c.size);
  j.kv("load", load);
  j.kv("load_gbs", gbs);
}

static int run_one(const Opt &o) {
  Station S;
  setup(S, o, 1);
  if (!S.gpu) die("one: needs the GPU (self is the CPU-only test)");
  S.lq = duo_qp_create(S.dev[0], 256);
  if (!S.lq || duo_qp_loopback(S.lq)) die("%s", duo_err());
  printf("one station: loopback queue pair on %s\n", o.dev.c_str());
  Load load;
  std::vector<uint64_t> h_st((size_t)NST * 5);
  uint64_t next = 5000000;
  unsigned res[16];
  auto fetch = [&](int n) {
    CK(cudaStreamSynchronize(S.s));
    CK(cudaMemcpy(res, S.d_res, 64, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_st.data(), S.d_st, (size_t)n * 40, cudaMemcpyDeviceToHost));
  };
  auto clear = [&](int n) {
    CK(cudaMemsetAsync(S.d_res, 0, 64, S.s));
    CK(cudaMemsetAsync(S.d_st, 0, (size_t)n * 40, S.s));
  };

  // the flag (G1.3): kernel store -> spinning core -> answer -> kernel; quiet and under the C2C copy
  for (int ld = 0; ld < 2; ld++) {
    Case c = one_case(o, ld ? "flag-load" : "flag", 8, next);
    if (!wanted(o, c.name)) continue;
    const int n = c.n + c.warm;
    if (ld) load.start();
    std::vector<uint64_t> c1(n), c2(n);
    int err = 0;
    clear(n);
    KArgs a = kbase(S, c, 2000000000ull);
    std::thread t([&] {
      pin(o.core2);
      volatile uint64_t *flag = (volatile uint64_t *)(S.host + WORD_OFF + W_FLAG * 64);
      volatile uint64_t *ack = (volatile uint64_t *)(S.host + WORD_OFF + W_ACK * 64);
      for (int i = 0; i < n; i++) {
        const uint64_t seq = c.base + i;
        if (!spin_seq(flag, seq, 20)) {
          err = 1;
          return;
        }
        c1[i] = rt_ns();
        __atomic_store_n(ack, seq, __ATOMIC_RELEASE);
        c2[i] = rt_ns();
      }
    });
    k_flag<<<1, 1, 0, S.s>>>(a);
    CK(cudaGetLastError());
    fetch(n);
    t.join();
    double gbs = ld ? load.end() : 0;
    std::vector<double> rtt, g2c, c2g, turn, store, rclk;
    for (int i = c.warm; i < n; i++) {
      const uint64_t *s = &h_st[5 * i];
      if (!s[2]) break;
      rtt.push_back((s[2] - s[0]) * 1e-3);
      store.push_back((s[1] - s[0]) * 1e-3);
      g2c.push_back(((double)c1[i] - (double)s[0]) * 1e-3);
      c2g.push_back(((double)s[2] - (double)c2[i]) * 1e-3);
      turn.push_back((c2[i] - c1[i]) * 1e-3);
    }
    St r = stats(rtt), x1 = stats(g2c), x2 = stats(c2g), tu = stats(turn), sto = stats(store);
    printf("%-16s round trip p50 %.2f p99 %.2f p99.9 %.2f max %.2f us; half %.2f | GPU->CPU %.2f, CPU->GPU %.2f "
           "(timers compared) | core turn %.2f, store %.2f | n %d%s%s\n",
           c.name, r.p50, r.p99, r.p999, r.max, r.p50 / 2, x1.p50, x2.p50, tu.p50, sto.p50, r.n,
           ld ? " | load" : "", (err || res[0]) ? " | TIMEOUT" : "");
    if (ld) printf("%16s C2C copy %.1f GB/s\n", "", gbs);
    Out j;
    head(j, S, c, "flag", ld, gbs);
    j.kv("n", r.n);
    j.st("rtt", r);
    j.kv("g2c_p50", x1.p50);
    j.kv("c2g_p50", x2.p50);
    j.kv("g2c_p99", x1.p99);
    j.kv("core_turn_p50", tu.p50);
    j.kv("store_p50", sto.p50);
    j.kv("timeouts", res[0] + err);
    emit(o, j);
    fflush(stdout);
  }

  // the NIC's loopback, kernel to kernel (HBM -> HBM through the proxy): G1.1's path without the wire
  struct K2K {
    const char *name;
    int size, load;
  };
  const K2K k2k[] = {{"k2k-64", 64, 0},          {"k2k-18496", 18496, 0},     {"k2k-36864", 36864, 0},
                     {"k2k-73728", 73728, 0},    {"k2k-143360", 143360, 0},   {"k2k-load-36864", 36864, 1},
                     {"k2k-load-73728", 73728, 1}};
  for (const K2K &k : k2k) {
    Case c = one_case(o, k.name, k.size, next);
    if (!wanted(o, c.name)) continue;
    const int n = c.n + c.warm;
    if (k.load) load.start();
    duo_bell *bells = (duo_bell *)(S.host + BELL_OFF);
    duo_chan ch = {S.lq, &S.amr[0], (uint64_t)S.amr[0].addr, S.amr[0].rkey, &bells[0]};
    duo_proxy *px = duo_proxy_start(&ch, 1, o.core);
    if (!px) die("%s", duo_err());
    clear(n);
    KArgs a = kbase(S, c, 2000000000ull);
    a.send_off = SEND_OFF;
    a.dst_off = LOOP_OFF;
    a.wait_off = LOOP_OFF;
    a.tag_out = a.tag_in = TAG_REQ;
    k_init<<<1, 1024, 0, S.s>>>(a);
    CK(cudaGetLastError());
    fetch(n);
    const int pfail = duo_proxy_failed(px);
    duo_proxy_stop(px);
    double gbs = k.load ? load.end() : 0;
    std::vector<double> ow, send;
    for (int i = c.warm; i < n; i++) {
      const uint64_t *s = &h_st[5 * i];
      if (!s[2]) break;
      ow.push_back((s[2] - s[0]) * 1e-3);
      send.push_back((s[1] - s[0]) * 1e-3);
    }
    St w = stats(ow), sd = stats(send);
    printf("%-16s %6d B one crossing p50 %6.2f p90 %6.2f p99 %6.2f p99.9 %6.2f max %7.2f us | send %.2f | n %d | "
           "late %u bad %u%s%s\n",
           c.name, c.size, w.p50, w.p90, w.p99, w.p999, w.max, sd.p50, w.n, res[2], res[1], k.load ? " | load" : "",
           (res[0] || pfail || res[1] || res[4]) ? " | BROKEN" : "");
    if (k.load) printf("%16s C2C copy %.1f GB/s\n", "", gbs);
    Out j;
    head(j, S, c, "k2k", k.load, gbs);
    j.kv("n", w.n);
    j.st("ow", w);
    j.kv("send_p50", sd.p50);
    j.kv("late", res[2]);
    j.kv("maxlag_ns", res[3]);
    j.kv("bad", res[1]);
    j.kv("bad_trailers", res[4]);
    j.kv("timeouts", res[0]);
    j.kv("proxy_failed", pfail);
    emit(o, j);
    fflush(stdout);
  }

  // HBM -> host memory through the NIC's loopback (G1.5, the band's request path). The core plays the proxy and
  // stamps: bell seen, post returned, the message's trailer seen in host memory; then it answers in W_ACK.
  for (int size : {18496, 36864, 73728}) {
    char nm[40];
    snprintf(nm, sizeof nm, "h2host-%d", size);
    Case c = one_case(o, nm, size, next);
    if (!wanted(o, c.name)) continue;
    const int n = c.n + c.warm;
    std::vector<uint64_t> cs(n), cp(n), ca(n);
    int err = 0;
    uint32_t cbad = 0;
    clear(n);
    KArgs a = kbase(S, c, 2000000000ull);
    a.send_off = SEND_OFF;
    a.dst_off = HMAIL_OFF;
    a.wait_off = 0;
    a.tag_out = a.tag_in = TAG_REQ;
    a.wait_ack = 1;
    std::thread t([&] {
      pin(o.core2);
      duo_bell *bell = (duo_bell *)(S.host + BELL_OFF);
      volatile uint64_t *ack = (volatile uint64_t *)(S.host + WORD_OFF + W_ACK * 64);
      for (int i = 0; i < n; i++) {
        const uint64_t seq = c.base + i, so = (uint64_t)(i & 1) * STRIDE;
        if (!spin_seq(&bell->seq, seq, 20)) {
          err = 1;
          return;
        }
        cs[i] = rt_ns();
        if (duo_write(S.lq, &S.amr[0], bell->src_off, (uint64_t)S.hmr[0].addr + HMAIL_OFF + so, S.hmr[0].rkey,
                      size + 16, 0)) {
          err = 2;
          return;
        }
        cp[i] = rt_ns();
        if (!spin_seq(&((volatile Trailer *)(S.host + HMAIL_OFF + so + size))->seq, seq, 5)) {
          err = 3;
          return;
        }
        ca[i] = rt_ns();
        __atomic_store_n(ack, seq, __ATOMIC_RELEASE);
        if (i < c.warm) cbad += check_pattern(S.host + HMAIL_OFF + so, seq, TAG_REQ, size);
      }
      if (drain(S.lq)) err = 4;
    });
    k_init<<<1, 1024, 0, S.s>>>(a);
    CK(cudaGetLastError());
    fetch(n);
    t.join();
    std::vector<double> rt, nic, post, flagx, arrx, send;
    for (int i = c.warm; i < n; i++) {
      const uint64_t *s = &h_st[5 * i];
      if (!s[2]) break;
      rt.push_back((s[2] - s[0]) * 1e-3);
      send.push_back((s[1] - s[0]) * 1e-3);
      nic.push_back((ca[i] - cs[i]) * 1e-3);
      post.push_back((cp[i] - cs[i]) * 1e-3);
      flagx.push_back(((double)cs[i] - (double)s[1]) * 1e-3);
      arrx.push_back(((double)ca[i] - (double)s[0]) * 1e-3);
    }
    St r = stats(rt), ni = stats(nic), po = stats(post), fx = stats(flagx), ax = stats(arrx), sd = stats(send);
    printf("%-16s %6d B bell seen -> in host memory p50 %.2f p99 %.2f p99.9 %.2f us (post %.2f) | kernel start -> "
           "in host memory %.2f (timers compared; send %.2f, flag %.2f) | kernel round trip %.2f | n %d | bad %u%s\n",
           c.name, size, ni.p50, ni.p99, ni.p999, po.p50, ax.p50, sd.p50, fx.p50, r.p50, r.n, cbad,
           (err || res[0]) ? " | BROKEN" : "");
    Out j;
    head(j, S, c, "h2host", 0, 0);
    j.kv("n", r.n);
    j.st("nic", ni);
    j.kv("send_p50", sd.p50);
    j.kv("post_p50", po.p50);
    j.kv("arrx_p50", ax.p50);
    j.kv("flagx_p50", fx.p50);
    j.st("rt", r);
    j.kv("bad", cbad);
    j.kv("timeouts", res[0] + (err ? 1 : 0));
    j.kv("err", err);
    emit(o, j);
    fflush(stdout);
  }

  // host memory -> HBM through the NIC's loopback (G1.5, the band's answer path). The core writes the message,
  // stamps, posts, and waits for the kernel's flag (W_FLAG) after the kernel saw the trailer in HBM.
  for (int size : {18496, 36864, 73728}) {
    char nm[40];
    snprintf(nm, sizeof nm, "host2h-%d", size);
    Case c = one_case(o, nm, size, next);
    if (!wanted(o, c.name)) continue;
    const int n = c.n + c.warm;
    std::vector<uint64_t> c0(n), c1(n);
    int err = 0;
    clear(n);
    KArgs a = kbase(S, c, 20000000000ull);
    a.wait_off = LOOP_OFF;
    a.tag_in = TAG_REQ;
    k_recvflag<<<1, 1024, 0, S.s>>>(a);
    CK(cudaGetLastError());
    std::thread t([&] {
      pin(o.core2);
      volatile uint64_t *flag = (volatile uint64_t *)(S.host + WORD_OFF + W_FLAG * 64);
      for (int i = 0; i < n; i++) {
        const uint64_t seq = c.base + i, so = (uint64_t)(i & 1) * STRIDE;
        uint8_t *m = S.host + HSRC_OFF + so;
        fill_pattern(m, seq, TAG_REQ, size);
        Trailer *tr = (Trailer *)(m + size);
        tr->len = size;
        tr->tag = TAG_REQ;
        tr->seq = seq;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        c0[i] = rt_ns();
        if (duo_write(S.lq, &S.hmr[0], HSRC_OFF + so, (uint64_t)S.amr[0].addr + LOOP_OFF + so, S.amr[0].rkey,
                      size + 16, 0)) {
          err = 2;
          return;
        }
        if (!spin_seq(flag, seq, 5)) {
          err = 3;
          return;
        }
        c1[i] = rt_ns();
      }
      if (drain(S.lq)) err = 4;
    });
    t.join();
    fetch(n);
    std::vector<double> rt, arrx, backx;
    for (int i = c.warm; i < n; i++) {
      const uint64_t *s = &h_st[5 * i];
      if (!s[0] || !c1[i]) break;
      rt.push_back((c1[i] - c0[i]) * 1e-3);
      arrx.push_back(((double)s[0] - (double)c0[i]) * 1e-3);
      backx.push_back(((double)c1[i] - (double)s[1]) * 1e-3);
    }
    St r = stats(rt), ax = stats(arrx), bx = stats(backx);
    printf("%-16s %6d B core post -> kernel saw it -> core saw the flag p50 %.2f p99 %.2f p99.9 %.2f us | post -> "
           "kernel saw it %.2f, flag back %.2f (timers compared) | n %d | late %u bad %u%s\n",
           c.name, size, r.p50, r.p99, r.p999, ax.p50, bx.p50, r.n, res[2], res[1],
           (err || res[0] || res[1] || res[4]) ? " | BROKEN" : "");
    Out j;
    head(j, S, c, "host2h", 0, 0);
    j.kv("n", r.n);
    j.st("rt", r);
    j.kv("arrx_p50", ax.p50);
    j.kv("backx_p50", bx.p50);
    j.kv("late", res[2]);
    j.kv("bad", res[1]);
    j.kv("bad_trailers", res[4]);
    j.kv("timeouts", res[0] + (err ? 1 : 0));
    j.kv("err", err);
    emit(o, j);
    fflush(stdout);
  }
  printf("one: done\n");
  return 0;
}

// CPU only: the core writes a message and rings the doorbell, the proxy posts the loopback write, the core waits
// for the trailer at the destination (host memory at both ends)
static int run_self(Opt o) {
  o.host = true;
  Station S;
  setup(S, o, 1);
  S.lq = duo_qp_create(S.dev[0], 256);
  if (!S.lq || duo_qp_loopback(S.lq)) die("%s", duo_err());
  pin(o.core2);
  uint64_t next = 9000000;
  for (int size : {64, 18496, 36864, 73728, 143360}) {
    char nm[40];
    snprintf(nm, sizeof nm, "self-%d", size);
    Case c = one_case(o, nm, size, next);
    if (!wanted(o, c.name)) continue;
    duo_bell *bell = (duo_bell *)(S.host + BELL_OFF);
    duo_chan ch = {S.lq, &S.amr[0], (uint64_t)S.amr[0].addr, S.amr[0].rkey, bell};
    duo_proxy *px = duo_proxy_start(&ch, 1, o.core);
    if (!px) die("%s", duo_err());
    std::vector<double> ow;
    uint32_t bad = 0, timeouts = 0;
    for (int i = 0; i < c.n + c.warm; i++) {
      const uint64_t seq = c.base + i, so = (uint64_t)(i & 1) * STRIDE;
      uint8_t *m = S.hbm + SEND_OFF + so;
      fill_pattern(m, seq, TAG_REQ, size);
      Trailer *t = (Trailer *)(m + size);
      t->len = size;
      t->tag = TAG_REQ;
      t->seq = seq;
      bell->len = size + 16;
      bell->src_off = (uint32_t)(SEND_OFF + so);
      bell->dst_off = LOOP_OFF + so;
      __atomic_thread_fence(__ATOMIC_RELEASE);
      const uint64_t t0 = rt_ns();
      __atomic_store_n(&bell->seq, seq, __ATOMIC_RELEASE);
      if (!spin_seq(&((volatile Trailer *)(S.hbm + LOOP_OFF + so + size))->seq, seq, 5)) {
        timeouts++;
        break;
      }
      const uint64_t t2 = rt_ns();
      if (i >= c.warm) ow.push_back((t2 - t0) * 1e-3);
      bad += check_pattern(S.hbm + LOOP_OFF + so, seq, TAG_REQ, size);
    }
    const int pfail = duo_proxy_failed(px);
    const uint64_t posts = duo_proxy_posts(px);
    duo_proxy_stop(px);
    St w = stats(ow);
    printf("%-16s %6d B doorbell -> proxy -> loopback -> seen p50 %6.2f p99 %6.2f p99.9 %6.2f max %7.2f us | n %d | "
           "posts %llu | bad %u%s\n",
           c.name, size, w.p50, w.p99, w.p999, w.max, w.n, (unsigned long long)posts, bad,
           (timeouts || pfail || bad) ? " | BROKEN" : "");
    Out j;
    head(j, S, c, "self", 0, 0);
    j.kv("n", w.n);
    j.st("ow", w);
    j.kv("bad", bad);
    j.kv("timeouts", timeouts);
    j.kv("proxy_failed", pfail);
    emit(o, j);
    fflush(stdout);
  }
  printf("self: done\n");
  return 0;
}

int main(int argc, char **argv) {
  Opt o;
  if (argc < 2) die("usage: duo_ping a|b|one|self [options] (see the head of duo_ping.cu)");
  o.role = argv[1];
  for (int i = 2; i < argc; i++) {
    std::string k = argv[i];
    auto val = [&]() -> const char * {
      if (i + 1 >= argc) die("%s needs a value", k.c_str());
      return argv[++i];
    };
    if (k == "--peer") o.peer = val();
    else if (k == "--bind") o.bind = val();
    else if (k == "--dev") o.dev = val();
    else if (k == "--dev2") o.dev2 = val();
    else if (k == "--port") o.port = atoi(val());
    else if (k == "--out") o.out = val();
    else if (k == "--only") o.only = val();
    else if (k == "--core") o.core = atoi(val());
    else if (k == "--core2") o.core2 = atoi(val());
    else if (k == "--gid") o.gid = atoi(val());
    else if (k == "--n") o.n = atoi(val());
    else if (k == "--warm") o.warm = atoi(val());
    else if (k == "--timeout") o.timeout = atoi(val());
    else if (k == "--quick") {
      o.n = 2000;
      o.warm = 100;
    } else if (k == "--host") o.host = true;
    else die("unknown option %s", k.c_str());
  }
  if (o.n + o.warm > NST) die("--n + --warm over %d", NST);
  if (o.role == "a" && o.peer.empty()) die("duo_ping a needs --peer (the other station's cable address)");
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (o.role == "a") return run_a(o);
  if (o.role == "b") return run_b(o);
  if (o.role == "one") return run_one(o);
  if (o.role == "self") return run_self(o);
  die("role must be a, b, one or self");
}
