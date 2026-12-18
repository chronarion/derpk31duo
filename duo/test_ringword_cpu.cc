// duo/test_ringword_cpu.cc (driven by duo/test_ringword_cpu.py): round 12's proxy_word_test, kept with the tree.
// proxy_word_test (round 12): the proxy's word mode (patches/word-ring.patch, duo/duolink.cc) on the CPU alone. No NIC,
// no GPU: the queue pair is a fake whose post_send records what the proxy posts; a thread plays the send kernels by
// the protocol (credit by the proxy's ack, K rings at most ahead):
//   a plain ring      one store: the ring's word into slot (r - 1) % K
//   a ring by parts   every part's flag = the ring's word, in any order, with pauses; then the slot's word
// and the fake post stalls now and then, so the sender runs ahead of the proxy by whole rings. Pass: the proxy posted
// every ring exactly once, in order, with the ring's own offset and length (and some by their flags, some by the slot).
//   proxy_word_test [rings=3000000] [K=16] [parts%=50] [seed=1]
#include "duolink.cc"

#include <random>
#include <thread>

struct Rec {
  uint64_t off;
  uint32_t len;
};
static std::vector<Rec> g_posts;
static std::atomic<uint64_t> g_nposts{0};
static uint64_t g_dst;
static std::mt19937_64 g_rng(12345);
static int g_stall_every = 5000;

static int fake_post_send(struct ibv_qp *, struct ibv_send_wr *wr, struct ibv_send_wr **) {
  g_posts.push_back({wr->wr.rdma.remote_addr - g_dst, wr->sg_list[0].length});
  const uint64_t n = g_nposts.fetch_add(1) + 1;
  if (g_stall_every && n % (uint64_t)g_stall_every == 0) usleep(200 + (unsigned)(g_rng() % 600));   // the proxy falls behind
  return 0;
}
static int fake_poll_cq(struct ibv_cq *, int, struct ibv_wc *wc) {
  wc[0].status = IBV_WC_SUCCESS;                   // (every signaled post completes at once)
  return 1;
}

int main(int argc, char **argv) {
  const uint64_t N = argc > 1 ? strtoull(argv[1], nullptr, 0) : 3000000ull;
  const uint32_t K = argc > 2 ? (uint32_t)atoi(argv[2]) : 16u;
  const int parts_pct = argc > 3 ? atoi(argv[3]) : 50;
  const uint64_t seed = argc > 4 ? strtoull(argv[4], nullptr, 0) : 1ull;
  const uint32_t P = 3584;                         // bytes behind a flag (the lean bell's: H)
  struct ibv_context ctx;
  memset(&ctx, 0, sizeof ctx);
  ctx.ops.post_send = fake_post_send;
  ctx.ops.poll_cq = fake_poll_cq;
  struct ibv_qp fqp;
  memset(&fqp, 0, sizeof fqp);
  fqp.context = &ctx;
  struct ibv_cq fcq;
  memset(&fcq, 0, sizeof fcq);
  fcq.context = &ctx;
  duo_qp q;
  q.qp = &fqp;
  q.cq = &fcq;
  duo_mr mr;
  memset(&mr, 0, sizeof mr);
  mr.addr = (void *)0x100000000ull;
  mr.len = 1ull << 30;
  g_dst = 0x7000000000ull;
  const size_t stride = 64 + 16 * (size_t)K + 128;
  uint8_t *bells = nullptr;
  if (posix_memalign((void **)&bells, 64, 2 * stride + 64)) return 2;
  memset(bells, 0, 2 * stride + 64);
  // channel 0: word mode with part flags (the lean bell); channel 1: word mode, no parts (every other ring channel)
  duo_chan ch[2];
  memset(ch, 0, sizeof ch);
  for (int c = 0; c < 2; c++) {
    ch[c].qp = &q;
    ch[c].src = &mr;
    ch[c].dst_addr = g_dst;
    ch[c].rkey = 7;
    ch[c].bell = (duo_bell *)(bells + c * stride);
    ch[c].ring = K | DUO_RING_WORD;
    ch[c].part = c == 0 ? P : 0;
  }
  g_posts.reserve(2 * N + 16);
  duo_proxy *px = duo_proxy_start(ch, 2, -1);
  if (!px) { printf("proxy: %s\n", duo_err()); return 2; }
  // the senders: one thread per channel (a channel's rings come from one kernel at a time)
  std::vector<Rec> want[2];
  uint64_t by_flags_possible = 0;
  auto sender = [&](int c, uint64_t sd) {
    std::mt19937_64 rng(sd);
    uint64_t *slots = (uint64_t *)(bells + c * stride + 64), *flag = slots + 2 * K;
    const volatile uint64_t *ack = &ch[c].bell->ack;
    uint64_t acked = 0;
    for (uint64_t r = 1; r <= N; r++) {
      if (r - acked > K) {                           // the credit: slot (r - 1) % K is free once ring r - K was read
        while (r - (acked = __atomic_load_n(ack, __ATOMIC_ACQUIRE)) > K) {}
      }
      const bool by_parts = c == 0 && (int)(rng() % 100) < parts_pct;
      const uint32_t parts = by_parts ? 2 + (uint32_t)(rng() % 9) : 1 + (uint32_t)(rng() % 10);   // 2..10 flags
      const uint32_t len = by_parts ? parts * P + 32 : 48 + 16 * (uint32_t)(rng() % 4096);
      const uint64_t off = (rng() % 60000) * 4096ull;
      const uint64_t w = DUO_RING_WORDV(r, len, off);
      want[c].push_back({off, len});
      if (by_parts) {
        if (c == 0) by_flags_possible++;
        uint32_t order[16];
        for (uint32_t k = 0; k < parts; k++) order[k] = k;
        for (uint32_t k = parts - 1; k > 0; k--) std::swap(order[k], order[rng() % (k + 1)]);
        for (uint32_t k = 0; k < parts; k++) {
          __atomic_store_n(&flag[order[k]], w, __ATOMIC_RELEASE);
          if (rng() % 64 == 0) for (volatile int i = 0; i < 200; i++) {}
        }
        if (rng() % 8 == 0) for (volatile int i = 0; i < 2000; i++) {}     // (the ticket takes its time)
      }
      __atomic_store_n(&slots[2 * ((r - 1) % K)], w, __ATOMIC_RELEASE);
      if (rng() % 16 == 0) for (volatile int i = 0; i < 300; i++) {}       // (most rings back to back: the sender ahead)
    }
  };
  // one channel at a time shares g_posts' order per channel only if we split the records: run them one after another
  int fails = 0;
  for (int c = 0; c < 2; c++) {
    const uint64_t before = g_nposts.load();
    std::thread t(sender, c, seed * 1000003ull + c);
    t.join();
    const uint64_t t0 = time(nullptr);
    while (g_nposts.load() - before < N && time(nullptr) - t0 < 20) usleep(1000);
    usleep(50000);                                   // (anything the proxy would still post wrongly shows as extra posts)
    const uint64_t got = g_nposts.load() - before;
    uint64_t bad = 0, first_bad = 0;
    for (uint64_t i = 0; i < got && i < N; i++)
      if (g_posts[before + i].off != want[c][i].off || g_posts[before + i].len != want[c][i].len) {
        if (!bad) first_bad = i + 1;
        bad++;
      }
    const bool ok = got == N && bad == 0 && !duo_proxy_failed(px);
    printf("channel %d (%s): %llu rings, %llu posts, %llu wrong (first at ring %llu)%s\n", c, c == 0 ? "part flags" : "plain",
           (unsigned long long)N, (unsigned long long)got, (unsigned long long)bad, (unsigned long long)first_bad,
           ok ? ": PASS" : ": FAIL");
    if (!ok) fails++;
  }
  printf("posted by their flags: %llu of %llu rings by parts (the rest by the slot's word: the proxy was behind)\n",
         (unsigned long long)duo_proxy_parts(px), (unsigned long long)by_flags_possible);
  duo_proxy_stop(px);
  printf("PROXYWORD: %s (K %u, %d%% by parts, seed %llu)\n", fails ? "FAIL" : "ALL PASS", K, parts_pct, (unsigned long long)seed);
  return fails ? 1 : 0;
}
