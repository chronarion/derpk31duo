"""Single-GPU GB300 loopback tests for Part 3E (K31_PROMPT_ROWS_SPLIT=dsa N-way via rowsx.py + prows.py,
reusing duo/ycx.cu untouched):
  1. N = 3 loopback mesh over duolink.proxy_fanout (3 ranks, 1 registered arena per rank, per-rank fland[N]):
     - T in (3072, 4096, 8192) split via prows.split_parts(T, 3) across both parities 0 & 1
     - Each rank fills its own [a_r, b_r) rows in Y[parity], checksums with ycx_sum, fans out via ycx_ring
       with flag_dst_off = fland + (me * 2 * Y_MAXB + pr * Y_MAXB + b) * 64, then awaits and checksums both
       peers via ycx_wait + ycx_sum(check=1) against fland[r][pr]
     - Every landed word matches sender pattern (ycx_check bad == 0), 0 timeouts, 0 checksum mismatches
  2. Checksum mismatch detection (status[1] == 1) when a peer's landed row is corrupted before ycx_sum(check=1)
  3. Rule 5 timeout (status[0] == 1, status[9] == F) when peer rank 2 never sends its flag records
  Run on GB300: python3 -I duo/test_prows_nway.py    ("PROWS NWAY GPU: ALL PASS")"""
import ctypes
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(REPO, "engine"), HERE]

import torch  # noqa: E402

import duolink  # noqa: E402
from k31_engine import prows, rowsx  # noqa: E402

HID, ROWB = rowsx.HID, rowsx.ROWB
RING_K = rowsx.RING_K
TBIG = 8192
TMO = 2_000_000_000
fails = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)
    if not cond:
        fails.append(name)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("duo/test_prows_nway.py requires a CUDA GPU (GB300)")
    dev = torch.device("cuda:0")
    nr = 3
    n_peers = nr - 1
    cores = tuple(int(x) for x in os.environ.get("CORES", "12,13,14").split(","))
    so, YRing, YSum, ymax = rowsx.lib()
    so.ycx_fill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_ulonglong]
    so.ycx_fill.restype = ctypes.c_int
    so.ycx_check.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_ulonglong,
                             ctypes.c_void_p]
    so.ycx_check.restype = ctypes.c_int
    fstride = int(so.ycx_flag_stride())
    ctas = int(so.ycx_sum_ctas())

    # Single registered arena holding 3 rank regions: [Y[0] | Y[1] | fsrc | fland[3]]
    yb = rowsx._al(TBIG * ROWB)
    y_off = (0, yb)
    rec_src = rowsx._al(2 * ymax * fstride)
    rec_land = rowsx._al(rowsx.fland_bytes(nr, ymax, fstride))
    fsrc = 2 * yb
    fland = fsrc + rec_src
    reg = rowsx._al(fland + rec_land)

    lnk0 = duolink.Link("/duo")
    d = lnk0.dev(os.environ.get("K31_DUO_DEV", ""), int(os.environ.get("K31_DUO_GID", "") or -1))
    arena = lnk0.device_alloc(nr * reg)
    mr = lnk0.reg_gpu(d, arena, nr * reg)
    mr_ptr = ctypes.pointer(mr)
    stride = duolink.BELL_BYTES + duolink.DESC_BYTES * RING_K + duolink.FLAG_BYTES
    bells_h, bells_d = lnk0.host_alloc(nr * stride)

    ranks = []
    for me in range(nr):
        lk = duolink.Link("/duo") if me else lnk0
        qs = [lk.qp_loopback(d) for _ in range(n_peers)]
        prs = [r for r in range(nr) if r != me]
        dests = [duolink.Dest(qs[p], mr_ptr, arena + dst_r * reg, mr.rkey) for p, dst_r in enumerate(prs)]
        ch2 = [duolink.make_chan2(dests, bells_h + me * stride, RING_K)]
        px = lk.proxy_fanout(ch2, cores[me])
        base = arena + me * reg
        torch.as_tensor(rowsx._Arr(base + fsrc, (rec_src + rec_land,), "|u1"), device=dev).zero_()
        ranks.append(dict(
            me=me, prs=prs, lk=lk, qs=qs, ch2=ch2, px=px, base=base, src_off0=me * reg,
            bell_d=bells_d + me * stride,
            ringst=torch.zeros(2, dtype=torch.int64, device=dev),
            part=torch.zeros(ymax * ctas * 2, dtype=torch.int64, device=dev),
            cnt=torch.zeros(ymax, dtype=torch.int32, device=dev),
            status=torch.zeros(20, dtype=torch.int32, device=dev),
            seq=torch.zeros(1, dtype=torch.int64, device=dev),
            bad=torch.zeros(1, dtype=torch.int64, device=dev),
            stream=torch.cuda.Stream(),
        ))

    # 1. N = 3 DSA prompt-row exchange across T in (3072, 4096, 8192) and parities 0 & 1
    fwd = 10
    for T in (3072, 4096, 8192):
        parts = prows.split_parts(T, nr)
        assert parts is not None
        nb = prows.n_blocks_parts(parts)
        blocks_by_rank = {r: prows.y_blocks(parts[r][0], parts[r][1], nb) for r in range(nr)}
        for parity in (0, 1):
            fwd += 1
            tag = prows.y_tag(parity + 2, False)
            # Fill each rank's own rows with deterministic pattern, poison peer rows first
            for r in range(nr):
                rk = ranks[r]
                rk["seq"].fill_(fwd)
                st = rk["stream"].cuda_stream
                for u in range(nr):
                    a_, b_ = parts[u]
                    seed = (100 * fwd + 17 + u) if u == r else 999999
                    rc = so.ycx_fill(st, rk["base"] + y_off[parity] + a_ * ROWB, (b_ - a_) * ROWB // 4, seed,
                                     a_ * ROWB // 4)
                    assert rc == 0
            torch.cuda.synchronize()
            go = torch.cuda.Event()
            torch.cuda._sleep(1_000_000)
            go.record()
            for r in range(nr):
                rk = ranks[r]
                with torch.cuda.stream(rk["stream"]):
                    rk["stream"].wait_event(go)
                    st = rk["stream"].cuda_stream
                    mine = blocks_by_rank[r]
                    src_rec = fsrc + parity * ymax * fstride
                    dst_rec = rowsx.fland_offset(fland, r, parity, 0, nr, ymax, fstride)
                    for b, (r0, r1) in enumerate(mine):
                        o, n = y_off[parity] + r0 * ROWB, (r1 - r0) * ROWB
                        s = YSum(base=rk["base"], recs=rk["base"] + src_rec, part=rk["part"].data_ptr(),
                                 cnt=rk["cnt"].data_ptr(), status=None, seq_ctr=rk["seq"].data_ptr(), key_base=0,
                                 nb=1, check=0, tag=tag, mtag=tag)
                        s.blk[0], s.off[0], s.len[0] = b, o, n
                        assert so.ycx_sum(st, ctypes.byref(s)) == 0
                        yr = YRing(bells=rk["bell_d"], ringst=rk["ringst"].data_ptr(), flag_src=rk["base"] + src_rec,
                                   stamps=None, status=rk["status"].data_ptr(), seq_ctr=rk["seq"].data_ptr(),
                                   timeout_ns=TMO, key_base=0, bell_stride=stride, ring_k=RING_K, nchan=1,
                                   b0=b, b1=b + 1, tag=tag)
                        yr.len[b], yr.src_off[b], yr.dst_off[b] = n, rk["src_off0"] + o, o
                        yr.flag_src_off[b] = rk["src_off0"] + src_rec + b * fstride
                        yr.flag_dst_off[b] = dst_rec + b * fstride
                        assert so.ycx_ring(st, ctypes.byref(yr)) == 0
                    for peer_r in rk["prs"]:
                        blks = blocks_by_rank[peer_r]
                        recs = rowsx.fland_offset(fland, peer_r, parity, 0, nr, ymax, fstride)
                        assert so.ycx_wait(st, rk["base"] + recs, 0, len(blks), rk["seq"].data_ptr(), tag, 0, TMO,
                                           rk["status"].data_ptr(), None) == 0
                        s = YSum(base=rk["base"], recs=rk["base"] + recs, part=rk["part"].data_ptr(),
                                 cnt=rk["cnt"].data_ptr(), status=rk["status"].data_ptr(), seq_ctr=rk["seq"].data_ptr(),
                                 key_base=0, nb=len(blks), check=1, tag=tag, mtag=tag)
                        for b, (r0, r1) in enumerate(blks):
                            s.blk[b], s.off[b], s.len[b] = b, y_off[parity] + r0 * ROWB, (r1 - r0) * ROWB
                        assert so.ycx_sum(st, ctypes.byref(s)) == 0
            torch.cuda.synchronize()
            ok_all = True
            for r in range(nr):
                rk = ranks[r]
                st = rk["stream"].cuda_stream
                rk["bad"].zero_()
                for u in range(nr):
                    a_, b_ = parts[u]
                    assert so.ycx_check(st, rk["base"] + y_off[parity] + a_ * ROWB, (b_ - a_) * ROWB // 4,
                                        100 * fwd + 17 + u, a_ * ROWB // 4, rk["bad"].data_ptr()) == 0
                torch.cuda.synchronize()
                ok_all &= int(rk["bad"].item()) == 0 and int(rk["status"][0]) == 0 and int(rk["status"][1]) == 0
            check(f"prows N=3 T={T} parity={parity} ({nb} blks/rank): all 3 ranks exact, 0 timeouts, 0 cksum errors",
                  ok_all)

    # 2. Checksum mismatch detection (corrupt 1 word in peer 1's landed rows on rank 0 -> status[1] == 1)
    rk0 = ranks[0]
    a1, b1 = prows.split_parts(8192, nr)[1]
    blks1 = prows.y_blocks(a1, b1, prows.n_blocks_parts(prows.split_parts(8192, nr)))
    recs1 = rowsx.fland_offset(fland, 1, 1, 0, nr, ymax, fstride)
    word_v = torch.as_tensor(rowsx._Arr(rk0["base"] + y_off[1] + a1 * ROWB, (1,), "<i4"), device=dev)
    word_v[0] ^= 0x12345678
    rk0["status"].zero_()
    s = YSum(base=rk0["base"], recs=rk0["base"] + recs1, part=rk0["part"].data_ptr(), cnt=rk0["cnt"].data_ptr(),
             status=rk0["status"].data_ptr(), seq_ctr=rk0["seq"].data_ptr(), key_base=0, nb=len(blks1), check=1,
             tag=prows.y_tag(3, False), mtag=prows.y_tag(3, False))
    for b, (r0, r1) in enumerate(blks1):
        s.blk[b], s.off[b], s.len[b] = b, y_off[1] + r0 * ROWB, (r1 - r0) * ROWB
    assert so.ycx_sum(rk0["stream"].cuda_stream, ctypes.byref(s)) == 0
    torch.cuda.synchronize()
    check("prows N=3 checksum mismatch detected on corrupted peer landing (status[1] == 1)", int(rk0["status"][1]) == 1)

    # 3. Rule 5 timeout when peer rank 2 never sends for a new forward F
    fwd += 1
    rk0["seq"].fill_(fwd)
    rk0["status"].zero_()
    recs2 = rowsx.fland_offset(fland, 2, 0, 0, nr, ymax, fstride)
    assert so.ycx_wait(rk0["stream"].cuda_stream, rk0["base"] + recs2, 0, 2, rk0["seq"].data_ptr(),
                       prows.y_tag(2, False), 0, 2_000_000, rk0["status"].data_ptr(), None) == 0
    torch.cuda.synchronize()
    check("prows N=3 Rule 5 timeout on missing peer 2 sets status[0] >= 1 and status[9] == F",
          int(rk0["status"][0]) >= 1 and int(rk0["status"][9]) == fwd, f"status={rk0['status'][:10].tolist()}")

    print("PROWS NWAY GPU: " + ("ALL PASS" if not fails else f"FAILED ({len(fails)}: {', '.join(fails)})"), flush=True)
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    main()
