// g2drv: window G2's driver on A, on the CPU with host memory (no GPU on A, so production can keep A's GPUs). For each
// send of the sequence it copies the request from reqs.bin into its send buffer, stamps its seq, posts one RDMA write
// into B's request slot (link 1) and spins on the answers' trailers in its landing buffers (the peer experts' rows,
// the shared experts' rows, as the request's mode asks), then keeps the answers. Writes times.bin (int64 per send:
// post, peer answer seen, shared answer seen; CLOCK_REALTIME ns, 0 = not asked), peer.bin and shared.bin (the
// answers, one per send) to --out.
//   g2drv --peer B_ADDRESS --port 18810 --req DIR --out DIR [--core 6] [--gid 5] [--connect-s 1800]
// B's service (duo/bsvc.py) listens; the sizes come from DIR/layout.txt (g2req.py's plan, written there by the window
// script: T req_bytes tr_off).
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <string>
#include <vector>

#include "duolink.h"

static void die(const char *m, const char *e = nullptr) {
  fprintf(stderr, "g2drv: %s%s%s\n", m, e ? ": " : "", e ? e : "");
  exit(1);
}
static uint64_t rt_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
static std::vector<char> slurp(const std::string &p) {
  FILE *f = fopen(p.c_str(), "rb");
  if (!f) die("cannot open", p.c_str());
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<char> b(n);
  if (n && fread(b.data(), 1, n, f) != (size_t)n) die("short read", p.c_str());
  fclose(f);
  return b;
}
static void spit(const std::string &p, const void *d, size_t n) {
  FILE *f = fopen(p.c_str(), "wb");
  if (!f || fwrite(d, 1, n, f) != n) die("cannot write", p.c_str());
  fclose(f);
}

static const uint32_t MAGIC = 0xd0a52d01;
static const int M_PEER = 1, M_SHARED = 2;
struct Hello {
  uint32_t magic, T, req_bytes, nseq;
  uint64_t a, b;   // A -> B: landing offsets (peer, shared); B -> A: request slot offset, its arena size
  uint64_t pad[4];
};

int main(int argc, char **argv) {
  std::string peer, req, out;
  int port = 18810, core = 6, gid = 5, connect_s = 1800;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i];
    if (i + 1 >= argc) die("missing value for", k.c_str());
    const char *v = argv[++i];
    if (k == "--peer") peer = v;
    else if (k == "--port") port = atoi(v);
    else if (k == "--req") req = v;
    else if (k == "--out") out = v;
    else if (k == "--core") core = atoi(v);
    else if (k == "--gid") gid = atoi(v);
    else if (k == "--connect-s") connect_s = atoi(v);
    else die("unknown option", k.c_str());
  }
  if (req.empty() || out.empty()) die("--req and --out are needed");
  if (peer.empty()) die("--peer is needed (the other station's cable address)");
  unsigned T = 0, req_bytes = 0, tr_off = 0;
  {
    FILE *f = fopen((req + "/layout.txt").c_str(), "r");
    if (!f || fscanf(f, "%u %u %u", &T, &req_bytes, &tr_off) != 3) die("cannot read layout.txt in", req.c_str());
    fclose(f);
  }
  std::vector<char> reqs = slurp(req + "/reqs.bin");
  std::vector<char> seqb = slurp(req + "/seq.bin");
  const size_t nreq = reqs.size() / req_bytes, nseq = seqb.size() / 8;
  if (reqs.size() % req_bytes || !nseq) die("reqs.bin / seq.bin sizes do not match layout.txt");
  const int32_t *seq = (const int32_t *)seqb.data();
  const size_t peer_bytes = (size_t)T * 3584 * 2, sh_bytes = (size_t)T * 7168 * 2;
  const uint64_t PEER_OFF = 0, SH_OFF = 256 << 10, LAND = 1 << 20;

  cpu_set_t cs;
  CPU_ZERO(&cs);
  CPU_SET(core, &cs);
  if (pthread_setaffinity_np(pthread_self(), sizeof cs, &cs)) fprintf(stderr, "g2drv: cannot pin to core %d\n", core);
  duo_dev *d = duo_dev_open("mlx5_1", 1, gid);
  if (!d) die(duo_err());
  void *sendb = nullptr, *land = nullptr;
  if (posix_memalign(&sendb, 1 << 16, (req_bytes + 65535) & ~65535u) || posix_memalign(&land, 1 << 16, LAND)) die("posix_memalign");
  memset(land, 0, LAND);
  duo_mr smr, lmr;
  if (duo_reg_host(d, sendb, (req_bytes + 65535) & ~65535u, &smr) || duo_reg_host(d, land, LAND, &lmr)) die(duo_err());
  int sock = duo_tcp_connect(peer.c_str(), port, connect_s);   // B accepts once its banks are loaded
  if (sock < 0) die(duo_err());
  Hello me, them;
  memset(&me, 0, sizeof me);
  me.magic = MAGIC;
  me.T = T;
  me.req_bytes = req_bytes;
  me.nseq = (uint32_t)nseq;
  me.a = PEER_OFF;
  me.b = SH_OFF;
  if (duo_tcp_swap(sock, &me, &them, sizeof me)) die(duo_err());
  if (them.magic != MAGIC || them.T != T || them.req_bytes != req_bytes || them.nseq != nseq)
    die("B's service runs another plan (T, request size or sequence length differ)");
  duo_qp *q = duo_qp_create(d, 256);
  duo_remote rem;
  if (!q || duo_qp_connect(q, sock, &lmr, &rem)) die(duo_err());
  const uint64_t req_dst = rem.addr + them.a;
  printf("g2drv: connected to B (request slot at +%llu of its %llu-byte arena); %zu requests, %zu sends; waiting for B\n",
         (unsigned long long)them.a, (unsigned long long)them.b, nreq, nseq);
  fflush(stdout);
  int32_t ready = 0;
  if (duo_tcp_swap(sock, &ready, &ready, 4) || ready != 1) die("B is not ready");
  printf("g2drv: B is ready\n");
  fflush(stdout);

  std::vector<uint64_t> times(nseq * 3, 0);
  std::vector<char> peer_out(nseq * peer_bytes), sh_out(nseq * sh_bytes);
  volatile uint64_t *ptr_tr = (volatile uint64_t *)((char *)land + PEER_OFF + peer_bytes);
  volatile uint64_t *sh_tr = (volatile uint64_t *)((char *)land + SH_OFF + sh_bytes);
  size_t done = 0, timeouts = 0;
  for (size_t k = 0; k < nseq; k++) {
    const int r = seq[2 * k], mode = seq[2 * k + 1];
    if (r < 0 || (size_t)r >= nreq) die("bad request index in seq.bin");
    const uint64_t s = k + 1;
    char *m = (char *)sendb;
    memcpy(m, reqs.data() + (size_t)r * req_bytes, req_bytes);
    memcpy(m + 16, &s, 8);                         // header seq
    uint32_t tl[2] = {tr_off, 0x5245};
    memcpy(m + tr_off + 8, tl, 8);
    memcpy(m + tr_off, &s, 8);                     // trailer seq: B's kernel waits on it
    __atomic_thread_fence(__ATOMIC_RELEASE);
    const uint64_t t0 = rt_ns();
    if (duo_write(q, &smr, 0, req_dst, rem.rkey, req_bytes, 0)) die(duo_err());
    bool need_p = mode & M_PEER, need_s = mode & M_SHARED;
    uint64_t tp = 0, ts = 0, spins = 0;
    while (need_p || need_s) {
      if (need_p && __atomic_load_n(ptr_tr, __ATOMIC_ACQUIRE) == s) {
        tp = rt_ns();
        need_p = false;
      }
      if (need_s && __atomic_load_n(sh_tr, __ATOMIC_ACQUIRE) == s) {
        ts = rt_ns();
        need_s = false;
      }
      if ((++spins & 4095) == 0 && rt_ns() - t0 > 5000000000ull) break;
    }
    if (need_p || need_s) {
      timeouts++;
      fprintf(stderr, "g2drv: send %zu (request %d, mode %d): no answer within 5 s\n", k, r, mode);
      break;
    }
    times[3 * k] = t0;
    times[3 * k + 1] = tp;
    times[3 * k + 2] = ts;
    if (mode & M_PEER) memcpy(peer_out.data() + k * peer_bytes, (char *)land + PEER_OFF, peer_bytes);
    if (mode & M_SHARED) memcpy(sh_out.data() + k * sh_bytes, (char *)land + SH_OFF, sh_bytes);
    done++;
    if ((k & 63) == 63 && duo_poll(q) < 0) die(duo_err());
  }
  while (duo_inflight(q) > 0)
    if (duo_poll(q) < 0) die(duo_err());
  int32_t fin[2] = {(int32_t)done, (int32_t)timeouts}, bfin[2];
  if (duo_tcp_swap(sock, fin, bfin, 8)) die(duo_err());
  spit(out + "/times.bin", times.data(), times.size() * 8);
  spit(out + "/peer.bin", peer_out.data(), peer_out.size());
  spit(out + "/shared.bin", sh_out.data(), sh_out.size());
  printf("g2drv: %zu of %zu sends answered, %zu timeouts; B reports %d answered\n", done, nseq, timeouts, bfin[0]);
  return timeouts ? 2 : 0;
}
