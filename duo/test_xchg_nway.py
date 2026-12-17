"""N-way lockstep exchange through the NIC loopback (duo_proxy_start_fanout + duok_x_send3 + duok_x_recv_n), simulating
N = 3 stations (A, B, C) and N = 4 stations on a single GB300 GPU:
  equal     out_A == out_B == out_C bit-for-bit for BF16 (wire=0) and int8 (wire=1), nch in (1, 4), including
            adversarial non-associative BF16 triples ((16384, -16384, 1), (1, 2^-8, 2^-8), signed zeros)
  n2_par    N = 2 duok_x_recv_n is bit-identical to existing duok_x_recv3
  desync    input-checksum mismatch and plan-word mismatch counted per peer; independent control bytes land in
            status[12 + 4 * p + (F & 3)] for each peer p in 0 .. N - 2
  timeout   withholding one peer's send trips status[0] and status[9] == F without hanging the GPU
   python3 -I duo/test_xchg_nway.py [T]       (mounts: /duo, /duo-src)                 ("XCHG NWAY: ALL PASS")"""
import ctypes
import os
import sys

sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

import duolink  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
H = 3584
RING_K = 16
NCH_MAX = 4
dev = torch.device("cuda")
lnk = duolink.Link("/duo")
dk, lk = lnk.dk, lnk.lk
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)


def canonical_bf16_ref(partials: list) -> torch.Tensor:
    acc = partials[0].float().clone()
    for p in partials[1:]:
        acc = acc + p.float()
    return acc.to(torch.bfloat16)


def run_mesh(n_ranks: int, core_base: int = 12):
    """Run a full N-station fan-out exchange test through NIC loopback QPs."""
    n_peers = n_ranks - 1
    slot_max = max(dk.duok_x_slot(T, H, n, w) for n in (1, 4) for w in (0, 1))
    reg = (NCH_MAX * slot_max + (1 << 16) - 1) >> 16 << 16
    stride_rank = n_ranks * reg                                       # per station: [send | land_0 | ... | land_{P-1}]
    arena = lnk.device_alloc(n_ranks * stride_rank)
    d1 = lnk.dev(os.environ.get("K31_DUO_DEV", ""), int(os.environ.get("K31_DUO_GID", "") or -1))
    mr = lnk.reg_gpu(d1, arena, n_ranks * stride_rank)
    mr_p = ctypes.pointer(mr)
    bell_stride = duolink.BELL_BYTES + duolink.DESC_BYTES * RING_K + duolink.FLAG_BYTES
    bells_h, bells_d = lnk.host_alloc(n_ranks * NCH_MAX * bell_stride)
    # One loopback QP per directed edge (src -> dst); station u's fan-out writes into dst's landing slot for u
    proxies = []
    qps = []
    for u in range(n_ranks):
        dests = []
        for dst in range(n_ranks):
            if dst == u:
                continue
            p_at_dst = u if u < dst else u - 1                        # u's peer index on station dst
            q = lnk.qp_loopback(d1)
            qps.append(q)
            dst_land = arena + dst * stride_rank + (1 + p_at_dst) * reg
            dests.append(duolink.Dest(q, mr_p, dst_land, mr.rkey))
        ch2 = [duolink.make_chan2(dests, bells_h + (u * NCH_MAX + c) * bell_stride, RING_K) for c in range(NCH_MAX)]
        proxies.append(lnk.proxy_fanout(ch2, core_base + u))

    g = torch.Generator(device=dev).manual_seed(31 + n_ranks)
    h = torch.randn((T, H), generator=g, device=dev).to(torch.bfloat16)
    partials = [(torch.randn((T, H), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in range(n_ranks)]
    # Plant adversarial non-associative BF16 values into row 0 cols 0..7
    if n_ranks == 3:
        adv = [
            (16384.0, -16384.0, 1.0),
            (1.0, 2.0 ** -8, 2.0 ** -8),
            (-0.0, -0.0, -0.0),
            (-0.0, 0.0, -0.0),
        ]
        for col, vals in enumerate(adv):
            for u in range(3):
                partials[u][0, col] = torch.tensor(vals[u], dtype=torch.bfloat16, device=dev)

    outs = [torch.empty((T, H), dtype=torch.bfloat16, device=dev) for _ in range(n_ranks)]
    cks = [torch.zeros(2, dtype=torch.int64, device=dev) for _ in range(n_ranks)]
    plans = [torch.zeros(1, dtype=torch.int64, device=dev) for _ in range(n_ranks)]
    ringst = [torch.zeros(2 * NCH_MAX, dtype=torch.int64, device=dev) for _ in range(n_ranks)]
    cnt = [torch.zeros(NCH_MAX, dtype=torch.int32, device=dev) for _ in range(n_ranks)]
    seq_ctr = torch.zeros(1, dtype=torch.int64, device=dev)
    st_words = 12 + 4 * n_peers
    status_h = []
    status_d = []
    status_t = []
    for _ in range(n_ranks):
        sh, sd = lnk.host_alloc(st_words * 4)
        status_h.append(sh)
        status_d.append(sd)
        status_t.append(torch.frombuffer((ctypes.c_int32 * st_words).from_address(sh), dtype=torch.int32))
    s_streams = [torch.cuda.Stream() for _ in range(n_ranks)]
    r_streams = [torch.cuda.Stream() for _ in range(n_ranks)]
    owner_base = 0x5EEDD0E5C0FFEE

    def step(nch: int, wire: int, f_num: int, h_list=None, ctls=None, plan_xor=None, skip_send=None):
        seq_ctr.fill_(f_num)
        for u in range(n_ranks):
            status_t[u].zero_()
            hu = h if h_list is None else h_list[u]
            assert dk.duok_cksum(torch.cuda.current_stream().cuda_stream, hu.data_ptr(), hu.numel(), cks[u].data_ptr()) == 0
            ctl = (0x10 + u) if ctls is None else ctls[u]
            px = 0 if plan_xor is None else plan_xor[u]
            w = ((owner_base ^ px) & 0x00FFFFFFFFFFFFFF) | ((ctl & 0xFF) << 56)
            plans[u].fill_(w - (1 << 64) if w >= (1 << 63) else w)
        torch.cuda.synchronize()
        tag = 1
        for u in range(n_ranks):
            if skip_send is not None and u in skip_send:
                continue
            send_off = u * stride_rank
            rc = dk.duok_x_send3(
                s_streams[u].cuda_stream, partials[u].data_ptr(), T, H, nch, wire,
                arena + send_off, send_off, bells_d + u * NCH_MAX * bell_stride, bell_stride, RING_K,
                ringst[u].data_ptr(), tag, cks[u].data_ptr(), plans[u].data_ptr(), None, seq_ctr.data_ptr(),
                0, cnt[u].data_ptr(), 500_000_000, status_d[u], 0, -1)
            assert rc == 0, rc
        for u in range(n_ranks):
            pb = [arena + u * stride_rank + (1 + p) * reg for p in range(n_peers)]
            ps = (ctypes.c_void_p * duolink.DUO_MAX_PEERS)(*pb)
            args = duolink.XRecvNArgs(
                peers=ps, own=partials[u].data_ptr(), my_cks=cks[u].data_ptr(), owner_p=plans[u].data_ptr(),
                out=outs[u].data_ptr(), stamps=None, status=status_d[u], seq_ctr=seq_ctr.data_ptr(),
                hsrc=None, nrows=None, dump=None, seq=tag, my_owner=0, timeout_ns=200_000_000, row0=0,
                T=T, H=H, nch=nch, wire=wire, hcols=0, dump_rows=0, stamp_mask=0, seq_col=-1,
                n_ranks=n_ranks, me=u)
            rc = dk.duok_x_recv_n(r_streams[u].cuda_stream, ctypes.byref(args))
            assert rc == 0, rc
        torch.cuda.synchronize()

    f = 10
    ref = canonical_bf16_ref(partials)
    for wire in (0, 1):
        for nch in (1, 4):
            f += 1
            step(nch, wire, f)
            all_eq = all(torch.equal(outs[0], outs[u]) for u in range(1, n_ranks))
            err = ((outs[0].float() - ref.float()).norm() / ref.float().norm()).item()
            clean = all(int(status_t[u][:4].sum()) == 0 for u in range(n_ranks))
            good = all_eq and clean and (torch.equal(outs[0], ref) if wire == 0 else err < 3e-2)
            check(f"N={n_ranks} wire={wire} nch={nch}: all ranks bit-equal={all_eq}, clean={clean}, "
                  f"{'ref bit-equal=' + str(torch.equal(outs[0], ref)) if wire == 0 else f'rel={err:.1e}'}", good)
            # Check per-peer control bytes landed in status[12 + 4 * p + (F & 3)]
            ctl_ok = True
            for u in range(n_ranks):
                prs = [r for r in range(n_ranks) if r != u]
                for p, r in enumerate(prs):
                    val = int(status_t[u][12 + 4 * p + (f & 3)]) & 0xFFFFFFFF
                    ctl_ok &= ((val >> 8) == (f & 0xFFFFFF)) and ((val & 0xFF) == (0x10 + r))
            check(f"N={n_ranks} wire={wire} nch={nch}: per-peer control bytes in status[12 + 4*p + (F&3)]", ctl_ok)

    # N=2 exact bit-parity with duok_x_recv3
    if n_ranks == 2:
        f += 1
        step(4, 0, f)
        out_legacy = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        rc = dk.duok_x_recv3(r_streams[0].cuda_stream, arena + reg, T, H, 4, 0, partials[0].data_ptr(), 1,
                             cks[0].data_ptr(), plans[0].data_ptr(), out_legacy.data_ptr(), None, 200_000_000,
                             status_d[0], seq_ctr.data_ptr(), None, 0, None, 0, None, 0, 0, -1)
        assert rc == 0, rc
        torch.cuda.synchronize()
        check("N=2 duok_x_recv_n bit-identical to duok_x_recv3", torch.equal(outs[0], out_legacy))

    # Desync: corrupt rank 1's input h -> ranks 0 and 2 count status[1] == nch
    f += 1
    h_bad = h.clone()
    h_bad[0, 17] = h_bad[0, 17] + 2.0
    step(4, 0, f, h_list=[h_bad if u == 1 else h for u in range(n_ranks)])
    check(f"N={n_ranks} input desync on rank 1 detected on all peers",
          all(int(status_t[u][1]) == 4 for u in range(n_ranks) if u != 1)
          and int(status_t[1][1]) == 4 * n_peers)

    # Plan desync: flip plan word on rank n_ranks - 1
    f += 1
    step(4, 0, f, plan_xor=[1 if u == n_ranks - 1 else 0 for u in range(n_ranks)])
    check(f"N={n_ranks} owner/plan desync on rank {n_ranks - 1} detected on all peers",
          all(int(status_t[u][2]) == 4 for u in range(n_ranks) if u != n_ranks - 1)
          and int(status_t[n_ranks - 1][2]) == 4 * n_peers)

    # Timeout: withhold rank n_ranks - 1's send
    f += 1
    step(1, 0, f, skip_send={n_ranks - 1})
    check(f"N={n_ranks} missing peer triggers status[0] timeout & status[9]==F without hanging",
          all(int(status_t[u][0]) >= 1 and int(status_t[u][9]) == f for u in range(n_ranks - 1)))

    for px in proxies:
        check(f"N={n_ranks} proxy clean (failed={lk.duo_proxy_failed(px)})", lk.duo_proxy_failed(px) == 0)
        lk.duo_proxy_stop(px)


for nr in (2, 3, 4):
    run_mesh(nr, core_base=12)

print("XCHG NWAY: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
