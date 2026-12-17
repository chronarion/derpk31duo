"""Single-GPU GB300 loopback tests for Part 3B & 3C (K31_LS_KDA_HEADS & K31_DSA_CHAIN_HEADS):
  1. i8rows.linear_n (k_i8_rows_n<1..3> & k_i8_rows_xa_n<2..3>):
     - N = 2 bit-identity vs legacy Wide.raw_at
     - N = 3 (uniform 32-head), N = 4 (odd nrb=3), N = 5 (uneven 24/16), N = 7 (nrb=1)
     - Both whole=False (F16 8-head messages) and whole=True (BF16 contiguous)
     - Cross-rank bit-identity y_0 == y_1 == ... == y_{N-1}, plan mismatch (status[2]), Rule 5 timeout
  2. mxproj.linear (mxproj_launch_heads) for N = 3 and uneven N = 5 vs full mxfp4dg.linear (when available)
  3. duok_x_gather_n for N = 3 and uneven N = 5: canonical [T, 12288] gather, per-peer control byte
     isolation in status[12 + 4*p + (F & 3)], plan mismatch, and Rule 5 timeout
  Run on GB300: python3 duo/test_kda_dsa_nway.py"""
import ctypes
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "engine"))

import duolink as DL  # noqa: E402
from k31_engine import i8rows, kdaheads, w8i  # noqa: E402

fails = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)
    if not cond:
        fails.append(name)


def _write_trailer(buf_u8: torch.Tensor, off_bytes: int, plan_word: int, seq: int) -> None:
    tr = buf_u8[off_bytes:off_bytes + 32].view(torch.uint64)
    tr[0] = 0
    tr[1] = 0
    tr[2] = plan_word & 0xFFFFFFFFFFFFFFFF
    tr[3] = seq & 0xFFFFFFFFFFFFFFFF


def test_i8rows_n(dev) -> None:
    N_OUT, K_IN = 7168, 12288
    torch.manual_seed(17)
    w_bf16 = (torch.randn(N_OUT, K_IN, device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    q, sc, spw = w8i.quantize(w_bf16.float())
    assert spw == 4
    wide = i8rows.Wide(q, sc, N_OUT, K_IN)
    st = torch.cuda.current_stream().cuda_stream

    # 1a. N = 2 bit-identity vs legacy raw_at (whole=True BF16 and whole=False F16 messages)
    for T in (1, 4, 8, 12, 20):
        x_full = (torch.randn(T, K_IN, device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        y_leg0 = torch.empty((T, N_OUT), dtype=torch.bfloat16, device=dev)
        y_leg1 = torch.empty((T, N_OUT), dtype=torch.bfloat16, device=dev)
        rc0 = wide.raw(x_full[:, :6144].contiguous(), x_full[:, 6144:].contiguous(), y_leg0, first=0, stream=st)
        rc1 = wide.raw(x_full[:, :6144].contiguous(), x_full[:, 6144:].contiguous(), y_leg1, first=1, stream=st)
        assert rc0 == 0 and rc1 == 0
        x0, x1 = x_full[:, :6144].contiguous(), x_full[:, 6144:].contiguous()
        ys = []
        for me in (0, 1):
            y = torch.empty((T, N_OUT), dtype=torch.bfloat16, device=dev)
            rc = wide.linear_n([x0.data_ptr(), x1.data_ptr()], [0, 0], [0, 6], [6, 6], [6144, 6144],
                               T, y.data_ptr(), 2, me, stream=st, meta=dict(xg=1024, tg=0, f16=0))
            assert rc == 0
            ys.append(y)
        torch.cuda.synchronize()
        check(f"i8rows_n N=2 T={T}: bit-identical to legacy raw_at on both ranks",
              torch.equal(ys[0], y_leg0) and torch.equal(ys[1], y_leg1) and torch.equal(ys[0], ys[1]))

    # 1b. N = 3, 4, 5, 7 (even & odd nrb, nrb=1) with F16 8-head message layout + trailers
    seq_ctr = torch.tensor([5], dtype=torch.int64, device=dev)
    plan = torch.tensor([0x00123456789ABCDE], dtype=torch.int64, device=dev)
    tag = 7
    seq = tag + 5 * 256
    for nr in (3, 4, 5, 7):
        ranges = [kdaheads.head_range(r, nr) for r in range(nr)]
        for T in (4, 12, 20):
            g = T * 1024 + 32
            x_f16 = (torch.randn(T, K_IN, device=dev, dtype=torch.float32) * 0.2).to(torch.float16)
            rank_bufs = []
            for h0, nh in ranges:
                m_r = nh // 8
                buf = torch.zeros(m_r * g, dtype=torch.float16, device=dev)
                buf_u8 = buf.view(torch.uint8)
                for m in range(m_r):
                    c0 = (h0 + 8 * m) * 128
                    buf[m * g:m * g + T * 1024].copy_(x_f16[:, c0:c0 + 1024].reshape(-1))
                    _write_trailer(buf_u8, m * 2 * g + T * 1024 * 2, 0x00123456789ABCDE, seq)
                rank_bufs.append(buf)
            ys = []
            status = torch.zeros(12 + 4 * (nr - 1), dtype=torch.int32, device=dev)
            for me in range(nr):
                xs = [b.data_ptr() for b in rank_bufs]
                trs = [0 if r == me else rank_bufs[r].data_ptr() + T * 1024 * 2 for r in range(nr)]
                rb0 = [h0 // 8 for h0, _ in ranges]
                nrb = [nh // 8 for _, nh in ranges]
                ldx = [1024] * nr
                y = torch.empty((T, N_OUT), dtype=torch.bfloat16, device=dev)
                rc = wide.linear_n(xs, trs, rb0, nrb, ldx, T, y.data_ptr(), nr, me, stream=st,
                                   meta=dict(xg=g, tg=2 * g, f16=1, seq_ctr=seq_ctr.data_ptr(),
                                             plan=plan.data_ptr(), tag=tag, timeout_ns=2_000_000_000,
                                             status=status.data_ptr()))
                assert rc == 0
                ys.append(y)
            torch.cuda.synchronize()
            eq = all(torch.equal(ys[0], ys[u]) for u in range(1, nr))
            check(f"i8rows_n N={nr} T={T} (F16 msgs, nrb={[nh // 8 for _, nh in ranges]}): all ranks bit-identical",
                  eq and int(status[0]) == 0 and int(status[2]) == 0,
                  f"status={status[:4].tolist()}")

    # 1c. Plan mismatch (status[2]) + Rule 5 timeout (status[0] >= 1, status[9] == F) on N = 3
    nr, T = 3, 4
    ranges = [kdaheads.head_range(r, nr) for r in range(nr)]
    g = T * 1024 + 32
    bufs = [torch.zeros(4 * g, dtype=torch.float16, device=dev) for _ in range(nr)]
    for r in range(nr):
        u8 = bufs[r].view(torch.uint8)
        pw = 0x00123456789ABCDE ^ (1 if r == 2 else 0)
        for m in range(4):
            _write_trailer(u8, m * 2 * g + T * 1024 * 2, pw, seq)
    status = torch.zeros(20, dtype=torch.int32, device=dev)
    y = torch.empty((T, N_OUT), dtype=torch.bfloat16, device=dev)
    rc = wide.linear_n([b.data_ptr() for b in bufs], [0, bufs[1].data_ptr() + T * 2048, bufs[2].data_ptr() + T * 2048],
                       [0, 4, 8], [4, 4, 4], [1024] * 3, T, y.data_ptr(), nr, 0, stream=st,
                       meta=dict(xg=g, tg=2 * g, f16=1, seq_ctr=seq_ctr.data_ptr(), plan=plan.data_ptr(),
                                 tag=tag, timeout_ns=2_000_000_000, status=status.data_ptr()))
    torch.cuda.synchronize()
    check("i8rows_n N=3 detects plan mismatch on peer 2 (status[2] == 1)", rc == 0 and int(status[2]) == 1)

    # Rule 5 timeout: peer 2 has stale seq
    bufs[2].zero_()
    status_to = torch.zeros(20, dtype=torch.int32, device=dev)
    rc = wide.linear_n([b.data_ptr() for b in bufs], [0, bufs[1].data_ptr() + T * 2048, bufs[2].data_ptr() + T * 2048],
                       [0, 4, 8], [4, 4, 4], [1024] * 3, T, y.data_ptr(), nr, 0, stream=st,
                       meta=dict(xg=g, tg=2 * g, f16=1, seq_ctr=seq_ctr.data_ptr(), plan=plan.data_ptr(),
                                 tag=tag, timeout_ns=5_000_000, status=status_to.data_ptr()))
    torch.cuda.synchronize()
    check("i8rows_n N=3 Rule 5 timeout sets status[0]==1 and status[9]==F and exits cleanly",
          rc == 0 and int(status_to[0]) == 1 and int(status_to[9]) == 5, f"status={status_to[:10].tolist()}")


def test_mxproj_heads(dev) -> None:
    from k31_engine import mxfp4dg, mxproj
    if not os.path.exists(mxproj.LIB):
        print(f"SKIP  mxproj_heads ({mxproj.LIB} not built)", flush=True)
        return
    NP, K, N_REAL = mxproj.NP, mxproj.K, 49152
    torch.manual_seed(23)
    w_bf16 = (torch.randn(N_REAL, K, device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    q, sft = mxfp4dg.prepare(w_bf16, pad=True)
    for T in (1, 4, 8, 16):
        x = (torch.randn(T, K, device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        ref = mxfp4dg.linear(x, q, sft, N_REAL)
        for nr in (3, 5):
            ok_all = True
            for r in range(nr):
                h0, nh = kdaheads.head_range(r, nr)
                got = mxproj.linear(x, q, sft, N_REAL, (h0, nh))
                # Check Q/K/V/G slices [h0*128 : (h0+nh)*128] within each 12288-col section
                for sec in range(4):
                    c0, c1 = sec * 12288 + h0 * 128, sec * 12288 + (h0 + nh) * 128
                    diff = (got[:, c0:c1].float() - ref[:, c0:c1].float()).abs().max().item()
                    if diff > 0.25:
                        ok_all = False
            check(f"mxproj_launch_heads N={nr} T={T}: Q/K/V/G slices match mxfp4dg.linear", ok_all)


def test_gather_n(dev) -> None:
    duo_dir = os.environ.get("K31_DUO_DIR", "/duo")
    if not os.path.exists(os.path.join(duo_dir, "libduok.so")):
        print(f"SKIP  duok_x_gather_n ({duo_dir}/libduok.so not found)", flush=True)
        return
    lnk = DL.Link(duo_dir)
    dk = lnk.dk
    st = torch.cuda.current_stream().cuda_stream
    seq_ctr = torch.tensor([11], dtype=torch.int64, device=dev)
    plan_low = 0x00ABCDEF12345678
    plan = torch.tensor([plan_low], dtype=torch.int64, device=dev)

    for nr in (3, 5):
        ranges = [kdaheads.head_range(r, nr) for r in range(nr)]
        col0_l = [h0 * 128 for h0, _ in ranges]
        cols_l = [nh * 128 for _, nh in ranges]
        for T in (4, 32):
            full_ref = (torch.randn(T, 96 * 128, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            tag = 1     # (seq & 127) == 1 -> records per-peer control byte
            seq = tag + 11 * 256
            slot_bytes = max(T * c * 2 + 64 for c in cols_l)
            peer_bufs = []
            for r in range(nr):
                b = torch.zeros(slot_bytes, dtype=torch.uint8, device=dev)
                sl = full_ref[:, col0_l[r]:col0_l[r] + cols_l[r]].contiguous()
                b[:T * cols_l[r] * 2].copy_(sl.view(torch.uint8).reshape(-1))
                ctl = (0x30 + r) & 0xFF
                _write_trailer(b, T * cols_l[r] * 2, (ctl << 56) | plan_low, seq)
                peer_bufs.append(b)
            ok_ranks = True
            ok_ctl = True
            for me in range(nr):
                own = full_ref[:, col0_l[me]:col0_l[me] + cols_l[me]].contiguous()
                out = torch.empty_like(full_ref)
                status = torch.zeros(12 + 4 * (nr - 1), dtype=torch.int32, device=dev)
                prs = [r for r in range(nr) if r != me]
                ps = (ctypes.c_void_p * DL.DUO_MAX_PEERS)(*[peer_bufs[r].data_ptr() for r in prs])
                ga = DL.GatherArgsN(
                    peers=ps, own=own.data_ptr(), owner_p=plan.data_ptr(), out=out.data_ptr(),
                    status=status.data_ptr(), seq_ctr=seq_ctr.data_ptr(), seq=tag, my_owner=0,
                    timeout_ns=2_000_000_000, col0=(ctypes.c_int * 8)(*col0_l), cols=(ctypes.c_int * 8)(*cols_l),
                    T=T, H_total=96 * 128, n_ranks=nr, me=me)
                rc = dk.duok_x_gather_n(st, ctypes.byref(ga))
                torch.cuda.synchronize()
                if rc != 0 or not torch.equal(out, full_ref) or int(status[0]) != 0 or int(status[2]) != 0:
                    ok_ranks = False
                for p, r in enumerate(prs):
                    w = int(status[12 + 4 * p + (11 & 3)]) & 0xFFFFFFFF
                    if (w >> 8) != 11 or (w & 0xFF) != ((0x30 + r) & 0xFF):
                        ok_ctl = False
            check(f"duok_x_gather_n N={nr} T={T}: canonical [T, 12288] exact + per-peer control bytes isolated",
                  ok_ranks and ok_ctl)

    # Rule 5 timeout on N = 3 gather: peer 2 times out -> its columns zeroed, own + peer 1 intact, status[0]==1, status[9]==11
    ranges = [kdaheads.head_range(r, 3) for r in range(3)]
    col0_l = [h0 * 128 for h0, _ in ranges]
    cols_l = [nh * 128 for _, nh in ranges]
    T, tag, seq = 4, 130, 130 + 11 * 256
    full_ref = torch.ones((T, 96 * 128), dtype=torch.bfloat16, device=dev)
    b1 = torch.zeros(T * 4096 * 2 + 64, dtype=torch.uint8, device=dev)
    b1[:T * 4096 * 2].copy_(full_ref[:, 4096:8192].contiguous().view(torch.uint8).reshape(-1))
    _write_trailer(b1, T * 4096 * 2, plan_low, seq)
    b2 = torch.zeros(T * 4096 * 2 + 64, dtype=torch.uint8, device=dev)   # never arrives
    out = torch.full_like(full_ref, 7.0)
    status = torch.zeros(20, dtype=torch.int32, device=dev)
    ps = (ctypes.c_void_p * DL.DUO_MAX_PEERS)(b1.data_ptr(), b2.data_ptr())
    ga = DL.GatherArgsN(
        peers=ps, own=full_ref[:, :4096].contiguous().data_ptr(), owner_p=plan.data_ptr(), out=out.data_ptr(),
        status=status.data_ptr(), seq_ctr=seq_ctr.data_ptr(), seq=tag, my_owner=0, timeout_ns=5_000_000,
        col0=(ctypes.c_int * 8)(*col0_l), cols=(ctypes.c_int * 8)(*cols_l), T=T, H_total=96 * 128, n_ranks=3, me=0)
    rc = dk.duok_x_gather_n(st, ctypes.byref(ga))
    torch.cuda.synchronize()
    check("duok_x_gather_n N=3 Rule 5 timeout zeros timed-out peer cols, keeps own+peer1, sets status[0]==1, status[9]==11",
          rc == 0 and int(status[0]) == 1 and int(status[9]) == 11
          and torch.equal(out[:, :8192], full_ref[:, :8192]) and float(out[:, 8192:].abs().max()) == 0.0,
          f"status={status[:10].tolist()}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("duo/test_kda_dsa_nway.py requires a CUDA GPU (GB300)")
    dev = torch.device("cuda:0")
    test_i8rows_n(dev)
    test_mxproj_heads(dev)
    test_gather_n(dev)
    print("KDA/DSA NWAY GPU: " + ("ALL PASS" if not fails else f"FAILED ({len(fails)}: {', '.join(fails)})"), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
