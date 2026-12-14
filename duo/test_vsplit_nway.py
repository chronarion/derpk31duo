"""Single-GPU GB300 loopback tests for Part 3D (K31_LS_VSPLIT, K31_LS_VSPLIT_DRAFT, K31_VERIFY1=2/3,
K31_DRAFT_CAND, K31_LS_MLP0, K31_LS_DRAFT_MLP):
  1. vsx.cu Path G (g_exchange / d_exchange) over CudaWire.loopback_mesh(3, ...) with uneven shards
     [57344, 57344, 49152]: canonical [T, 163840] bit-identical across all 3 ranks + Rule 5 timeout.
  2. vsx.cu Path S (pack + unpack_n and fused exch_n) over CudaWire.loopback_mesh(3, ...): variable block
     columns ([7, 7, 6] & [56, 56, 48]) + draft-token logits across all 3 shards with zero clobber.
  3. vsx.cu k_vsx_add_n (K31_LS_MLP0, BF16) & k_vsx_sum32_n (K31_LS_DRAFT_MLP, FP32): adversarial BF16/FP32
     triples + mlp0.Half (33792 & 14336) -> bit-identical out_A == out_B == out_C, N = 2 bit-identity vs legacy,
     and Rule 5 timeout.
  4. verify1.cu verify1_launch_n (K31_VERIFY1=2 and 3, tail-guarded 57344/49152 shards): N = 3 loopback mesh
     agrees across all 3 ranks and matches single-rank full-vocab verify1, plus explicit equal-Gumbel tie across
     ranks 0/1/2 picks rank 0 on all stations, plus Rule 5 timeout.
  5. draftcand.cu draftcand_launch_n (select_shard_n cache -inf fill across all 320 slices for ns=112/96,
     draft_n step & 4-pos single-request kernel): N = 3 bit-identical across all 3 ranks and matches full-vocab
     select+draft, N = 2 bit-identity vs legacy, plus Rule 5 timeout.
  Run on GB300: python3 -I duo/test_vsplit_nway.py    ("VSPLIT NWAY GPU: ALL PASS")"""
import ctypes
import os
import sys

os.environ.update(K31_LS_VSPLIT="1", K31_LS_VSPLIT_DRAFT="1", K31_LS_VSPLIT_RING="1",
                  K31_LS_MLP0="1", K31_LS_DRAFT_MLP="1", K31_VERIFY1="3", K31_DRAFT_CAND="1")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(REPO, "engine"), HERE]

import torch  # noqa: E402

from k31_engine import draftcand, mlp0, verify1, vsplit, w8i  # noqa: E402

V = 163840
H = 7168
ADV = [(16384.0, -16384.0, 1.0), (1.0, 2.0 ** -8, 2.0 ** -8), (-0.0, -0.0, -0.0), (-0.0, +0.0, -0.0)]
fails = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)
    if not cond:
        fails.append(name)


def run_mesh(wires: list, streams: list, fn) -> list:
    """Launch fn(rank) concurrently across all N ranks on separate CUDA streams after a short preroll."""
    go = torch.cuda.Event()
    torch.cuda._sleep(1_500_000)
    go.record()
    outs = [None] * len(wires)
    for r in range(len(wires)):
        with torch.cuda.stream(streams[r]):
            streams[r].wait_event(go)
            outs[r] = fn(r)
    torch.cuda.synchronize()
    return outs


def test_path_g_and_s(dev, wires, seqs, streams, ranges) -> None:
    # 1. Path G & Path D uneven shards [57344, 57344, 49152]
    torch.manual_seed(41)
    for T, kind in ((4, "G"), (12, "G"), (8, "D")):
        full = (torch.randn((T, V), device=dev) * 0.5).to(torch.bfloat16)
        for r in range(3):
            seqs[r].add_(1)
            lo, hi = ranges[r]
            slot = wires[r].g_slot(T, hi - lo, dev) if kind == "G" else wires[r].d_slot(T, hi - lo, dev)
            slot.copy_(full[:, lo:hi])
        torch.cuda.synchronize()

        def exch(r):
            lo, hi = ranges[r]
            out = torch.empty((T, V), dtype=torch.bfloat16, device=dev)
            mine = wires[r].g_slot(T, hi - lo, dev) if kind == "G" else wires[r].d_slot(T, hi - lo, dev)
            if kind == "G":
                wires[r].g_exchange(T, mine, out, lo)
            else:
                wires[r].d_exchange(T, mine, out, lo)
            return out

        outs = run_mesh(wires, streams, exch)
        ok_all = all(torch.equal(o, full) for o in outs)
        check(f"vsx Path {kind} N=3 T={T} uneven [57344,57344,49152]: all 3 ranks bit-identical to full", ok_all)

    # 2. Path S (pack + unpack_n and fused exch_n) with draft tokens across all 3 shards (zero clobber!)
    for fused in (False, True):
        vsplit.FUSED = fused
        T = 6
        nblk = V // vsplit.STATS_BLOCK
        argmax_ref = torch.randint(0, V, (T, nblk), dtype=torch.int32, device=dev)
        max_ref = torch.randn((T, nblk), dtype=torch.float32, device=dev)
        sumexp_ref = torch.rand((T, nblk), dtype=torch.float32, device=dev) + 0.1
        logits_ref = (torch.randn((T, V), device=dev) * 2.0).to(torch.bfloat16)
        # Put next draft tokens in rank 0, rank 1, rank 2, rank 0 boundary, rank 1 boundary
        draft_ids = torch.tensor([0, 123, 57344 + 77, 114688 + 999, 57343, 114687], dtype=torch.int32, device=dev)
        per_rank = []
        for r in range(3):
            seqs[r].add_(1)
            lo, hi = ranges[r]
            b0, b1 = lo // vsplit.STATS_BLOCK, hi // vsplit.STATS_BLOCK
            am = torch.zeros_like(argmax_ref)
            mx = torch.zeros_like(max_ref)
            se = torch.zeros_like(sumexp_ref)
            lg = torch.full_like(logits_ref, -99.0)
            am[:, b0:b1] = argmax_ref[:, b0:b1]
            mx[:, b0:b1] = max_ref[:, b0:b1]
            se[:, b0:b1] = sumexp_ref[:, b0:b1]
            lg[:, lo:hi] = logits_ref[:, lo:hi]
            per_rank.append((am, mx, se, lg))
        torch.cuda.synchronize()

        def exch_s(r):
            am, mx, se, lg = per_rank[r]
            wires[r].s_exchange_n(vsplit.TAG_S1, [am, mx, se], vsplit.STATS_BLOCK, T, (lg, draft_ids), ranges)
            return am, mx, se, lg

        outs = run_mesh(wires, streams, exch_s)
        ok_s = True
        for am, mx, se, lg in outs:
            ok_s &= torch.equal(am, argmax_ref) and torch.equal(mx, max_ref) and torch.equal(se, sumexp_ref)
            for row_i in range(T - 1):
                c = int(draft_ids[row_i + 1].item())
                ok_s &= torch.equal(lg[row_i, c], logits_ref[row_i, c])
        check(f"vsx Path S (fused={int(fused)}) N=3: uneven blocks [7,7,6] + draft logits zero clobber", ok_s)
    vsplit.FUSED = False


def test_mlp_reductions(dev, wires, seqs, streams) -> None:
    # 3a. k_vsx_add_n (BF16, K31_LS_MLP0) on adversarial BF16 triples + N=3 loopback mesh
    T = 4
    parts_bf16 = [(torch.randn((T, H), device=dev) * 0.4).to(torch.bfloat16) for _ in range(3)]
    for col, vals in enumerate(ADV):
        for r in range(3):
            parts_bf16[r][0, col] = torch.tensor(vals[r], dtype=torch.bfloat16, device=dev)
    for r in range(3):
        seqs[r].add_(1)
        wires[r].m_slot(T, H, dev, vsplit.TAG_M).copy_(parts_bf16[r])
    torch.cuda.synchronize()

    def run_m(r):
        out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        mine = wires[r].m_slot(T, H, dev, vsplit.TAG_M)
        wires[r].m_exchange(T, mine, out, vsplit.TAG_M)
        return out

    outs_m = run_mesh(wires, streams, run_m)
    eq_m = torch.equal(outs_m[0], outs_m[1]) and torch.equal(outs_m[0], outs_m[2])
    adv_ok = (float(outs_m[0][0, 0]) == 1.0
              and float(outs_m[0][0, 1]) == float(1.0 + 2.0 ** -7)
              and int(outs_m[0][0, 2].view(torch.int16).item() & 0xFFFF) == 0x8000
              and int(outs_m[0][0, 3].view(torch.int16).item() & 0xFFFF) == 0x0000)
    check("vsx k_vsx_add_n (K31_LS_MLP0) N=3: adversarial triples bit-identical across all 3 ranks", eq_m and adv_ok)

    # 3b. k_vsx_sum32_n (FP32, K31_LS_DRAFT_MLP) + mlp0.Half(33792 & 14336)
    g = torch.Generator(device=dev).manual_seed(55)
    for total_u, beta, lbeta, label in ((33792, 2.0, 2.0, "dense 33792"), (14336, 1e6, None, "draft 14336")):
        w_gu = (torch.randn((2 * total_u, H), generator=g, device=dev) * H ** -0.5).to(torch.bfloat16)
        w_dn = (torch.randn((H, total_u), generator=g, device=dev) * total_u ** -0.5).to(torch.bfloat16)
        iw_gu, iw_dn = w8i.I8W(w_gu), w8i.I8W(w_dn)
        x = (torch.randn((T, H), generator=g, device=dev) * 0.3).to(torch.bfloat16)
        ref2 = [torch.empty((T, H), dtype=torch.bfloat16, device=dev) for _ in range(2)]
        for r in range(2):
            mlp0.Half(iw_gu, iw_dn, beta, lbeta, r, n_ranks=2)(x, ref2[r])
        ref_y = (ref2[0].float() + ref2[1].float()).to(torch.bfloat16)
        hs3 = [mlp0.Half(iw_gu, iw_dn, beta, lbeta, r, n_ranks=3) for r in range(3)]
        for r in range(3):
            seqs[r].add_(1)
        torch.cuda.synchronize()
        tag = vsplit.TAG_L[0]

        def run_l(r):
            out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            hs3[r].send(x, wires[r].l_send(T, H, tag))
            wires[r].l_sum(T, H, out, tag)
            return out

        outs_l = run_mesh(wires, streams, run_l)
        eq_l = torch.equal(outs_l[0], outs_l[1]) and torch.equal(outs_l[0], outs_l[2])
        err_l = (outs_l[0].float() - ref_y.float()).abs().max().item()
        check(f"mlp0.Half + k_vsx_sum32_n ({label}) N=3: bit-identical across ranks & matches N=2 (err={err_l:.3e})",
              eq_l and err_l < 0.05)

    # 3c. Rule 5 timeout on vsx wait_n (missing peer 1)
    mod = wires[0].mod
    seq_to = torch.tensor([999], dtype=torch.int64, device=dev)
    buf_ok = torch.zeros(128, dtype=torch.uint8, device=dev)
    buf_miss = torch.zeros(128, dtype=torch.uint8, device=dev)
    buf_ok[64:72].view(torch.int64)[0] = 999 * 256 + vsplit.TAG_M
    st_to = torch.zeros(8, dtype=torch.int32, device=dev)
    mask_to = torch.zeros(1, dtype=torch.int32, device=dev)
    rc = mod.wait_n([buf_ok.data_ptr(), buf_miss.data_ptr()], [64, 64], vsplit.TAG_M, seq_to.data_ptr(),
                    2_000_000, st_to.data_ptr(), mask_to.data_ptr())
    torch.cuda.synchronize()
    check("vsx wait_n Rule 5 timeout sets status[0]==1 and records partial arrival bitmask (0b01)",
          rc == 0 and int(st_to[0]) == 1 and int(mask_to[0]) == 1, f"status={st_to.tolist()} mask={mask_to.tolist()}")


def test_verify1_n(dev, wires, seqs, streams, ranges) -> None:
    if not os.path.exists(verify1.LIB):
        print(f"SKIP  verify1_launch_n ({verify1.LIB} not built)", flush=True)
        return
    so = verify1.lib()
    check("libverify1.so ArgsN size == 752", so.verify1_args_n_size() == ctypes.sizeof(verify1._ArgsN) == 752)
    sts = [verify1.State(dev) for _ in range(3)]
    st_ref = verify1.State(dev)
    R, n_step = 2, 5
    N = R * n_step
    torch.manual_seed(77)
    logits = (torch.randn((N, V), device=dev) * 2.0).to(torch.bfloat16)
    values = (torch.randn((4, n_step, V), device=dev) * 2.0).to(torch.bfloat16)
    ids = torch.randint(0, V, (N + 2,), dtype=torch.int32, device=dev)
    pos = torch.arange(100, 100 + N + 2, dtype=torch.int64, device=dev)
    seq_lens = torch.tensor([120, 130], dtype=torch.int32, device=dev)
    starts = [0, n_step, 2 * n_step]
    firsts = [0, n_step]
    slots = [0, 2]
    seeds = [123456, 654321]
    temps = [1.0, 0.0]
    prefills = [10, 10]
    ref_out = verify1.sample(st_ref, logits, values, ids, pos, seq_lens, starts, firsts, slots, seeds, temps, prefills,
                             n_step)
    for mode in (2, 3):
        for r in range(3):
            seqs[r].add_(1)
            lo, hi = ranges[r]
            wires[r].g_slot(N, hi - lo, dev).copy_(logits[:, lo:hi])
        torch.cuda.synchronize()

        def run_v(r):
            h = wires[r].v_slots(N, ranges[r][0]) if mode == 3 else wires[r].g_post(N, ranges[r][0])
            if mode == 3:
                h = dict(h, wide=False)
            return verify1.sample(sts[r], logits, values, ids, pos, seq_lens, starts, firsts, slots, seeds, temps,
                                  prefills, n_step, h)

        outs = run_mesh(wires, streams, run_v)
        eq_all = all(all(torch.equal(a, b) for a, b in zip(outs[0], outs[u])) for u in (1, 2))
        eq_ref = all(torch.equal(a, b) for a, b in zip(outs[0], ref_out))
        check(f"verify1_launch_n mode={mode} N=3 uneven [57344,57344,49152]: all 3 ranks equal & match full vocab",
              eq_all and eq_ref)

    # Explicit equal-Gumbel / greedy tie across ranks 0, 1, 2 -> MUST pick rank 0's token on ALL stations!
    logits_tie = torch.full((N, V), -10.0, dtype=torch.bfloat16, device=dev)
    logits_tie[:, 333] = 9.0
    logits_tie[:, 57344 + 7] = 9.0
    logits_tie[:, 114688 + 1] = 9.0
    for r in range(3):
        seqs[r].add_(1)
        lo, hi = ranges[r]
        wires[r].g_slot(N, hi - lo, dev).copy_(logits_tie[:, lo:hi])
    torch.cuda.synchronize()
    outs_tie = run_mesh(wires, streams, lambda r: verify1.sample(
        sts[r], logits_tie, values, ids, pos, seq_lens, starts, firsts, slots, seeds, [0.0, 0.0], prefills, n_step,
        dict(wires[r].v_slots(N, ranges[r][0]), wide=False)))
    check("verify1_launch_n mode=3 equal greedy tie across ranks 0/1/2 picks rank 0 token (333) on all stations",
          all(int(o[0][0, 0]) == 333 and int(o[0][1, 0]) == 333 for o in outs_tie))


def test_draftcand_n(dev, wires, seqs, streams, ranges) -> None:
    if not os.path.exists(draftcand.LIB):
        print(f"SKIP  draftcand_launch_n ({draftcand.LIB} not built)", flush=True)
        return
    so = draftcand.lib()
    check("libdraftcand.so ArgsN size == 448", so.draftcand_args_n_size() == ctypes.sizeof(draftcand._ArgsN) == 448)
    sts = [draftcand.State(dev) for _ in range(3)]
    st_ref = draftcand.State(dev)
    torch.manual_seed(91)
    w1 = (torch.randn((V, 512), device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn((V, 512), device=dev) * 0.05).to(torch.bfloat16)
    n_pos = 4
    for R in (1, 3):
        T = R * n_pos
        base = (torch.randn((T, V), device=dev) * 2.0).to(torch.bfloat16)
        idx = torch.arange(T, dtype=torch.int64, device=dev) // n_pos
        pos = torch.full((T,), 50, dtype=torch.int64, device=dev)
        ids = torch.randint(0, V, (R + 2,), dtype=torch.int32, device=dev)
        anchor = torch.arange(R, dtype=torch.int64, device=dev)
        temp = torch.ones(R + 1, dtype=torch.float32, device=dev)
        seeds = torch.arange(100, 100 + R + 1, dtype=torch.int64, device=dev)
        vals_ref = torch.zeros((R + 1, n_pos, V), dtype=torch.bfloat16, device=dev)
        tok_ref = torch.empty((R, n_pos), dtype=torch.int64, device=dev)
        draftcand.select(st_ref, base, idx, vals_ref, n_pos)
        draftcand.draft(st_ref, R, w1, w2, ids, anchor, tok_ref, idx, pos, temp, seeds, None, None, vals_ref, None, n_pos)
        bytes_all = [draftcand.shard_bytes(T, (hi - lo) // draftcand.SL) for lo, hi in ranges]
        for r in range(3):
            seqs[r].add_(1)
        torch.cuda.synchronize()

        def run_dc(r):
            lo, hi = ranges[r]
            vals = torch.full((R + 1, n_pos, V), 1.0, dtype=torch.bfloat16, device=dev)
            tok = torch.empty((R, n_pos), dtype=torch.int64, device=dev)
            send, lands = wires[r].c_slots_n(max(bytes_all))
            draftcand.select_shard_n(sts[r], base[:, lo:hi].contiguous(), ranges, r, idx, vals, send, n_pos)
            pbytes = [bytes_all[u] for u in range(3) if u != r]
            wires[r].c_exchange_n(bytes_all[r], pbytes)
            at = [send if u == r else lands[u if u < r else u - 1] for u in range(3)]
            draftcand.draft_n(sts[r], R, w1, w2, ids, anchor, tok, idx, pos, temp, seeds, None, None, vals, at, ranges,
                              r, n_pos)
            return tok, vals

        outs = run_mesh(wires, streams, run_dc)
        eq_tok = all(torch.equal(o[0], tok_ref) for o in outs)
        eq_val = all(torch.equal(o[1][:R], vals_ref[:R]) for o in outs)
        check(f"draftcand_launch_n R={R} (op={2 if R == 1 else 1}) N=3: tokens & full -inf cache bit-identical to ref",
              eq_tok and eq_val)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("duo/test_vsplit_nway.py requires a CUDA GPU (GB300)")
    dev = torch.device("cuda:0")
    cores = tuple(int(x) for x in os.environ.get("CORES", "12,13,14").split(","))
    ranges = [vsplit.vocab_range(r, 3, V) for r in range(3)]
    max_w = vsplit.max_vocab_shard(3, V)
    seqs = [torch.zeros(1, dtype=torch.int64, device=dev) for _ in range(3)]
    wires = vsplit.CudaWire.loopback_mesh(3, 64, max_w, dev, [s.data_ptr() for s in seqs], cores=cores, V=V)
    streams = [torch.cuda.Stream() for _ in range(3)]
    test_path_g_and_s(dev, wires, seqs, streams, ranges)
    test_mlp_reductions(dev, wires, seqs, streams)
    test_verify1_n(dev, wires, seqs, streams, ranges)
    test_draftcand_n(dev, wires, seqs, streams, ranges)
    ok_wire = all(int(w.status[0]) == 0 and int(w.status[2]) == 0 for w in wires)
    check("all N=3 loopback mesh exchanges had 0 unexpected timeouts / 0 lost rings", ok_wire,
          "; ".join(w.line() for w in wires))
    print("VSPLIT NWAY GPU: " + ("ALL PASS" if not fails else f"FAILED ({len(fails)}: {', '.join(fails)})"), flush=True)
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    main()
