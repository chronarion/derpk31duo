// duo/test_tearcard_cpu.cc (driven by duo/test_tearcard_cpu.py): 2.0's two additions to duo/duolink.cc on the CPU
// alone (no NIC, no GPU; the queue pair is duo/test_ringword_cpu.cc's fake, whose post_send records what the proxy posts):
//   tear   duo_proxy_tear (tests only): the n-th message to an offset leaves without its first `skip` bytes, every other
//          message whole; once; not when skip covers the message; n 0 disarms; duo_proxy_tears counts the tears
//   prm    the DEVX commands' inputs (QUERY_HCA_CAP, QUERY_QP) and the two bits' places in their outputs, derived again
//          from the field widths of rdma-core's providers/mlx5/mlx5_ifc.h: query_qp_out's qpc at bit 0xc0, its
//          data_in_order at 0x5a; query_hca_cap_out's capability at 0x80, cmd_hca_cap's qp_data_in_order at 0x62
//   card   duo_qp_card_order without a queue pair says so (and calls nothing of DEVX)
//   test_tearcard_cpu      (prints "TEARCARD CPU: ALL PASS")
#include "duolink.cc"

struct Rec {
  uint64_t src, dst;
  uint32_t len;
};
static std::vector<Rec> g_posts;
static std::atomic<uint64_t> g_n{0};
static uint64_t g_src, g_dst;
static int g_fails = 0;

static int fake_post_send(struct ibv_qp *, struct ibv_send_wr *wr, struct ibv_send_wr **) {
  g_posts.push_back({wr->sg_list[0].addr - g_src, wr->wr.rdma.remote_addr - g_dst, wr->sg_list[0].length});
  g_n.fetch_add(1);
  return 0;
}
static int fake_poll_cq(struct ibv_cq *, int, struct ibv_wc *wc) {
  wc[0].status = IBV_WC_SUCCESS;                   // (every signaled post completes at once)
  return 1;
}

static void check(const char *name, bool ok) {
  printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) g_fails++;
}

static bool zero_but(const uint8_t *p, size_t n, std::initializer_list<size_t> keep) {
  for (size_t i = 0; i < n; i++) {
    bool k = false;
    for (size_t j : keep) k |= i == j;
    if (!k && p[i] != 0) return false;
  }
  return true;
}

int main() {
  // ---- tear: one ring-mode channel of K descriptors (the lockstep's and the head's form), one message at a time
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
  g_src = 0x100000000ull;
  g_dst = 0x7000000000ull;
  const uint32_t K = 16;
  const size_t stride = 64 + 16 * (size_t)K + 128;
  uint8_t *bells = nullptr;
  if (posix_memalign((void **)&bells, 64, stride)) return 2;
  memset(bells, 0, stride);
  duo_chan ch;
  memset(&ch, 0, sizeof ch);
  ch.qp = &q;
  ch.src = &mr;
  ch.dst_addr = g_dst;
  ch.rkey = 7;
  ch.bell = (duo_bell *)bells;
  ch.ring = K;
  ch.part = 0;
  g_posts.reserve(64);
  duo_proxy *px = duo_proxy_start(&ch, 1, -1);
  if (!px) {
    printf("proxy: %s\n", duo_err());
    return 2;
  }
  duo_desc *dd = (duo_desc *)(bells + 64);
  uint64_t r = 0;
  auto ring = [&](uint32_t len, uint32_t src_off, uint64_t dst_off) {   // one message; wait until it is posted
    r++;
    const uint64_t before = g_n.load();
    dd[(r - 1) % K].len = len;
    dd[(r - 1) % K].src_off = src_off;
    dd[(r - 1) % K].dst_off = dst_off;
    __atomic_store_n((uint64_t *)&ch.bell->seq, r, __ATOMIC_RELEASE);
    const time_t t0 = time(nullptr);
    while (g_n.load() == before && time(nullptr) - t0 < 5) usleep(100);
  };
  const uint64_t OFF = 8192;
  ring(1000, 0, 4096);                             // 0: unarmed
  duo_proxy_tear(px, OFF, 64, 2);                  // the second message to OFF from now on
  ring(2048, 4096, OFF);                           // 1: the first to OFF: whole
  ring(512, 0, 0);                                 // 2: another offset: whole, not counted
  ring(2048, 4096, OFF);                           // 3: the second to OFF: torn
  ring(2048, 4096, OFF);                           // 4: whole again
  const uint64_t tears1 = duo_proxy_tears(px);
  duo_proxy_tear(px, OFF, 4096, 1);                // a skip of the whole message tears nothing
  ring(2048, 4096, OFF);                           // 5
  duo_proxy_tear(px, OFF, 64, 1);                  // armed, then disarmed
  duo_proxy_tear(px, OFF, 64, 0);
  ring(2048, 4096, OFF);                           // 6
  usleep(20000);
  const Rec want[7] = {{0, 4096, 1000}, {4096, OFF, 2048}, {0, 0, 512}, {4096 + 64, OFF + 64, 2048 - 64},
                       {4096, OFF, 2048}, {4096, OFF, 2048}, {4096, OFF, 2048}};
  bool same = g_n.load() == 7 && g_posts.size() == 7;
  for (size_t i = 0; same && i < 7; i++)
    same = g_posts[i].src == want[i].src && g_posts[i].dst == want[i].dst && g_posts[i].len == want[i].len;
  if (!same)
    for (size_t i = 0; i < g_posts.size(); i++)
      printf("  post %zu: src %llu dst %llu len %u\n", i, (unsigned long long)g_posts[i].src,
             (unsigned long long)g_posts[i].dst, g_posts[i].len);
  check("tear: the second message to the offset leaves without its first 64 bytes (source and destination 64 on), "
        "every other message whole, another offset not counted", same);
  check("tear: counted once; a skip of the whole message and a disarmed tear make none",
        tears1 == 1 && duo_proxy_tears(px) == 1 && !duo_proxy_failed(px));
  duo_proxy_stop(px);

  // ---- prm: the commands' inputs and the bits' places
  uint8_t in[PRM_IN];
  prm_query_qp_in(in, 0x123456);
  check("QUERY_QP's input: opcode 0x50b, qpn 0x123456 in bits 0x48-0x5f (bytes 9-11), the rest zero",
        in[0] == 0x05 && in[1] == 0x0b && in[9] == 0x12 && in[10] == 0x34 && in[11] == 0x56 &&
            zero_but(in, PRM_IN, {0, 1, 9, 10, 11}));
  prm_query_cap_in(in);
  check("QUERY_HCA_CAP's input: opcode 0x100, op_mod 1 (general capabilities, current), the rest zero",
        in[0] == 0x01 && in[1] == 0x00 && in[7] == 0x01 && zero_but(in, PRM_IN, {0, 7}));
  // the offsets again from mlx5_ifc.h's field widths
  const uint32_t qpc_at = 0x8 + 0x18 + 0x20 + 0x40 + 0x20 + 0x20;           // status, reserved, syndrome, reserved,
                                                                              // opt_param_mask, reserved_at_a0
  const uint32_t dio = 0x40 + 0x3 + 0x5 + 0x1 + 0x4 + 0x3 + 0x1 + 0x4 + 0x3 + 0x2;   // qpc dword 2: mtu .. ts_format
  const uint32_t cap_at = 0x8 + 0x18 + 0x20 + 0x40;                         // status, reserved, syndrome, reserved
  const uint32_t qdio = 0x60 + 0x2;                                           // dword 3: reserved_at_60[0x2]
  check("the bits' offsets as mlx5_ifc.h lays the fields out (qpc 0xc0 + 0x5a, capability 0x80 + 0x62; 272 and "
        "16 + 4,096 bytes of output)",
        qpc_at == PRM_QPC_AT && dio == PRM_QPC_DATA_IN_ORDER && cap_at == PRM_CAP_AT && qdio == PRM_CAP_QP_DATA_IN_ORDER &&
            PRM_QP_OUT == (size_t)((0xc0 + (0x800 - 0xc0) + 0x80) / 8) && PRM_CAP_OUT == (size_t)(16 + 0x8000 / 8));
  static uint8_t out[PRM_CAP_OUT];
  memset(out, 0, sizeof out);
  out[24 + 11] = 0x20;                             // qpc byte 11 (bit 0x5a = byte 11, bit 2 from the top)
  bool a = prm_bit(out, PRM_QPC_AT + PRM_QPC_DATA_IN_ORDER) == 1;
  memset(out, 0xff, sizeof out);
  out[24 + 11] = 0xff ^ 0x20;
  a = a && prm_bit(out, PRM_QPC_AT + PRM_QPC_DATA_IN_ORDER) == 0;
  check("qpc.data_in_order read from query_qp_out's byte 35, mask 0x20, and from nothing else", a);
  memset(out, 0, sizeof out);
  out[16 + 12] = 0x20;                             // capability byte 12 (bit 0x62 = byte 12, bit 2 from the top)
  bool b = prm_bit(out, PRM_CAP_AT + PRM_CAP_QP_DATA_IN_ORDER) == 1;
  memset(out, 0xff, sizeof out);
  out[16 + 12] = 0xff ^ 0x20;
  b = b && prm_bit(out, PRM_CAP_AT + PRM_CAP_QP_DATA_IN_ORDER) == 0;
  check("cmd_hca_cap.qp_data_in_order read from query_hca_cap_out's byte 28, mask 0x20, and from nothing else", b);

  // ---- card: no queue pair
  int qpc = 5, cap = 5;
  char how[64] = "x";
  const int got = duo_qp_card_order(nullptr, &qpc, &cap, how, (int)sizeof how);
  check("duo_qp_card_order without a queue pair: not read, both -1, said so",
        got == 0 && qpc == -1 && cap == -1 && strcmp(how, "no queue pair") == 0);

  printf("TEARCARD CPU: %s\n", g_fails ? "FAIL" : "ALL PASS");
  return g_fails ? 1 : 0;
}
