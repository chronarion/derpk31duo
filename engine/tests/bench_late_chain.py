"""LCU (12-17; design review 25 section 5.2, the go of 09:0x): what the late tier's GB300 kernels cost the
engine's own kernels by holding SMs, piece by piece, with nothing waiting for them. Window LTB0 (the half-layer form,
the take looking once) read C1 -17.2%: the attention phase +28.7 us a layer and the MoE phase +18.1 us with under 1%
of jobs landed. a design review reads both as contention (a block holds its SM until it ends; the engine's big kernels fill their
SMs), the agent part of the attention's as the next layer's join waiting for the chain. Here the main stream is
test_kda_core.py's KDA attention at one conversation (in_proj -> the KDA core -> o_proj, 5 rows, the real kernels,
24 calls over six layers' own weights, in CUDA graphs: as bench_late_place.py), and the late pieces run on a side
stream forked where the engine forks them, each joined one call later (at the next call's end: the layer-and-a-half
form's slack), so that what shows is what they cost the attention's kernels, not a wait for them:
   none      the attention alone
   post_u    the post (late.plan and late_send, the real kernels, a call's picks and rows) forked right before in_proj,
             in_proj standing in for MegaMoE (a DeepGEMM kernel of 152 blocks, one an SM, as MegaMoE)
   post_b    the same forked behind in_proj (the side stream waits for an event after in_proj): beside the core
   take3     late_take (a done job: its rows over C2C from a pinned segment, the mean fix from the picks), late_usum,
             late_land (the real kernels, one block each) at the call's start
   recv8_10  the late message's receive (duok_x_recv3, its 8 blocks a chunk) polling 10 us (no rows come: its bound)
   recv8_20  the same 20 us
   recv1_10  the receive with one block a chunk (duok_x_recv_bpc(1); duok_x_blocks cannot go under eight) polling 10 us
   gemv      the landing's int8 GEMV (w8i.I8W, 3,584 -> 7,168, one wave) at the call's start
   gemv_b    the GEMV behind in_proj
   chain     the committed chain in order at the call's start: take, the receive polling 10 us with 8 blocks, usum,
             land, the GEMV
   chain_b   the rebuilt placement: take, the receive with 1 block polling 3 us, usum, land and the GEMV, all behind
             in_proj
   add       no side work; the join's late.add (35 blocks at 5 rows) and the fence on the main stream after o_proj
Per variant: the attention's us a call (median of three interleaved rounds, 30 replays each) and its price against none.
   engine/tests/run_unit.sh lcu bench_late_chain.py   (~5 minutes; needs engine/band/liblate.so, k31i8.so,
   libkdacore.so, and duo's libduok.so copied to build/t15: its held item does)

Predictions (registered 12-17 09:20, before the unit; anchors: LPU's chain 66-69 us, LTB0's +28.7 / +18.1 us a layer):
   none      66-69 us a call
   post_u    +6 to +15 us; post_b 0 to +3 us
   take3     +2 to +6 us
   recv8_10  +5 to +12 us; recv8_20 +10 to +22 us; recv1_10 0 to +4 us
   gemv      +4 to +8 us; gemv_b +1 to +4 us
   chain     +15 to +30 us; chain_b +3 to +8 us
   add       +1.5 to +3 us
Rules (registered):
   CONTENTION: chain at least +15 us -> the chain's kernels cost the attention by holding SMs (a design review's reading): the
        chain's rebuild before any two-station window; chain at most +8 us -> LTB0's attention price was mostly the
        join's wait: the layer-and-a-half build goes to window LTG3 as it is.
   POST: post_u at least +8 us -> the post behind MegaMoE (post_b's placement) is needed.
   KILL (a design review's, for the rebuilt forms): chain_b over +15 us, or post_b over +8 us -> no LTG3 until kernel stamps
        name the kernel.
"""
import ctypes
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_kda_core as kc  # noqa: E402  (its layers, chain and timing; its sections run only as __main__)
import torch  # noqa: E402

from k31_engine import late, latetier, mxfp4dg, w8i  # noqa: E402

dev, Q = kc.dev, kc.Q
H, N, K, E = late.H, 7168, late.K, late.E
CALLS = 24
DUOK = os.environ.get("LCU_DUOK", "/work/t15/libduok.so")
V, I32, U32, U64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64


def duok():
    dk = ctypes.CDLL(DUOK)
    dk.duok_x_recv3.argtypes = [V, V, I32, I32, I32, I32, V, U64, V, V, V, V, U64, V, V, V, I32, V,
                                ctypes.c_longlong, V, I32, U32, I32]
    dk.duok_x_recv3.restype = I32
    dk.duok_x_recv_bpc.argtypes = [I32]
    dk.duok_x_recv_bpc.restype = I32
    return dk


def main():
    t0 = time.time()
    lays = kc.big_layers()
    x, q, s = kc._BIG["x"], kc._BIG["q"], kc._BIG["s"]
    g = torch.Generator(device=dev).manual_seed(25)
    rnd = lambda *sh: torch.randn(sh, generator=g, device=dev)               # noqa: E731
    lib = latetier.Lib(latetier.LIB)
    lo = lib.layout
    dk = duok()
    side = torch.cuda.Stream()
    # the late tier's inputs, one set (the pieces' cost does not depend on the values)
    seg = torch.zeros(lo["bytes"], dtype=torch.uint8).pin_memory()          # (as the pool's segment: host memory)
    seg_d = seg.data_ptr()
    st = torch.zeros(16, dtype=torch.int64, device=dev)
    tag = (7 << 16) | (5 << 8) | Q                                           # (sequence 7, layer 5, Q rows)
    sl = 7 % lo["nslot"]
    seg[lo["done"] + 128 * sl:lo["done"] + 128 * sl + 8].view(torch.int64)[0] = tag
    seg[lo["state"]:lo["state"] + 8].view(torch.int64)[0] = 1                 # the pool runs
    rr = (rnd(Q, H) * 0.05).float().cpu()
    seg[lo["res"] + sl * lo["res_bytes"]:lo["res"] + sl * lo["res_bytes"] + Q * H * 4].view(torch.float32).copy_(rr.reshape(-1))
    tagbuf = torch.tensor([tag], dtype=torch.int64, device=dev)
    ids = torch.randint(0, E, (late.MAXT, K), generator=g, device=dev).to(torch.int32)
    wts = torch.rand((late.MAXT, K), generator=g, device=dev) * 0.3
    lmask = torch.full((late.MAXT, K), -1, dtype=torch.int32, device=dev)
    lmask[:, 3] = 0
    lmask[:, 7] = 1                                                          # two late picks a row
    cmean = (rnd(E, H) * 0.02).to(torch.bfloat16)
    cm = (lmask, ids, wts, cmean)
    vout = torch.zeros((late.MAXT, H), dtype=torch.bfloat16, device=dev)
    own = (rnd(Q, H) * 0.5).to(torch.bfloat16)
    peer = (rnd(Q, H) * 0.5).to(torch.bfloat16)
    ub = torch.zeros((late.MAXT, H), dtype=torch.bfloat16, device=dev)
    vsum = (rnd(Q, H) * 0.05).to(torch.bfloat16)
    gn = (1 + 0.1 * rnd(H)).to(torch.bfloat16)
    xl = torch.zeros((late.MAXT, H), dtype=torch.bfloat16, device=dev)
    coef = torch.zeros((late.MAXT, 4), dtype=torch.float32, device=dev)
    up = w8i.I8W((0.02 * rnd(N, H)).to(torch.bfloat16))
    z = torch.zeros((Q, N), dtype=torch.bfloat16, device=dev)
    yr = (rnd(Q, N) * 0.3).to(torch.bfloat16)
    zf = torch.zeros((late.MAXT, N), dtype=torch.float32, device=dev)
    land_buf = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)          # (no rows ever come: the receive polls to
    rx_out = torch.zeros((Q, H), dtype=torch.bfloat16, device=dev)          # its bound)
    rx_status = torch.zeros(16, dtype=torch.int32, device=dev)
    plan_word = torch.zeros(1, dtype=torch.int64, device=dev)
    row_map = torch.full((E,), -1, dtype=torch.int32, device=dev)
    row_map[: E // 2] = torch.arange(E // 2, dtype=torch.int32, device=dev)  # half the experts resident
    bank_map = torch.arange(E, dtype=torch.int32, device=dev)
    urows = torch.full((Q, K), -1, dtype=torch.int32, device=dev)
    lslot = torch.full((late.PMAX,), -1, dtype=torch.int32, device=dev)
    lw = torch.zeros((late.PMAX, late.MAXT), dtype=torch.float32, device=dev)
    lmask_p = torch.full((late.MAXT, K), -1, dtype=torch.int32, device=dev)
    cnt = torch.zeros(1, dtype=torch.int64, device=dev)
    xlat = (rnd(Q, H) * 0.5).to(torch.bfloat16)
    fence = torch.zeros(1, dtype=torch.int32, device=dev)
    print(f"LCU layers {len(lays)}, {CALLS} calls a graph, {Q} rows; liblate {latetier.LIB}; libduok {DUOK}", flush=True)

    def post():
        late.plan(ids[:Q], wts[:Q], row_map, bank_map, urows, 0, 16, 2, lslot, lw, lmask_p, cnt)
        lib.send(seg_d, st, lslot, lw, xlat, Q, 5, stream=torch.cuda.current_stream())

    def take3():
        st[1:2].copy_(tagbuf)
        lib.take(seg_d, st, None, vout, Q, 5, 0.0, stream=torch.cuda.current_stream(), cm=cm)
        lib.usum(own, peer, ub, Q, False, stream=torch.cuda.current_stream())
        lib.land(None, st, ub[:Q], vsum, None, gn, xl, coef, Q, 1e-5, 5, 0.0, stream=torch.cuda.current_stream())

    def recv(us, blocks):
        if dk.duok_x_recv_bpc(blocks) != blocks:
            raise RuntimeError(f"duok_x_recv_bpc({blocks}) not in force")
        rc = dk.duok_x_recv3(torch.cuda.current_stream().cuda_stream, land_buf.data_ptr(), Q, H, 1, 0, own.data_ptr(),
                             3, None, plan_word.data_ptr(), rx_out.data_ptr(), None, int(us * 1000), rx_status.data_ptr(),
                             None, None, 0, None, 0, None, 0, 0, -1)
        dk.duok_x_recv_bpc(0)                                  # (x_bpc's rule again: eight a chunk at these sizes)
        if rc:
            raise RuntimeError(f"duok_x_recv3: {rc}")

    def gemv():
        up(xl[:Q], z)

    def chain(rblocks, rus):
        st[1:2].copy_(tagbuf)
        lib.take(seg_d, st, None, vout, Q, 5, 0.0, stream=torch.cuda.current_stream(), cm=cm)
        recv(rus, rblocks)
        lib.usum(own, peer, ub, Q, False, stream=torch.cuda.current_stream())
        lib.land(None, st, ub[:Q], vsum, None, gn, xl, coef, Q, 1e-5, 5, 0.0, stream=torch.cuda.current_stream())
        gemv()

    SIDE = {"post_u": ("start", post), "post_b": ("behind", post), "take3": ("start", take3),
            "recv8_10": ("start", lambda: recv(10, 8)), "recv8_20": ("start", lambda: recv(20, 8)),
            "recv1_10": ("start", lambda: recv(10, 1)), "gemv": ("start", gemv), "gemv_b": ("behind", gemv),
            "chain": ("start", lambda: chain(8, 10)), "chain_b": ("behind", lambda: chain(1, 3))}

    def body_of(v):
        def body():
            main = torch.cuda.current_stream()
            evs = []
            for c in range(CALLS):
                lay = lays[c % len(lays)]
                where, work = SIDE.get(v, (None, None))
                if where == "start":
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        work()
                p = mxfp4dg.linear(x, lay.q4, lay.sf4, kc.N_IN)
                if where == "behind":
                    side.wait_stream(main)                     # (after in_proj: the side starts when in_proj has ended)
                    with torch.cuda.stream(side):
                        work()
                if where is not None:
                    e = torch.cuda.Event()
                    e.record(side)
                    evs.append(e)
                o = kc.fused(lay, p, q, s)
                lay.o(o, lay.y)
                if v == "add":                                  # the join's own work on the main stream
                    out = torch.empty((Q, N), dtype=torch.bfloat16, device=dev)
                    late.add(lay.y[:Q], zf[:Q], yr, coef, out=out)
                    fence.add_(1)
                if len(evs) >= 2:                               # the previous call's side work: joined a call later
                    main.wait_event(evs[-2])
            if evs:
                main.wait_event(evs[-1])
        return body

    variants = ("none", "post_u", "post_b", "take3", "recv8_10", "recv8_20", "recv1_10", "gemv", "gemv_b", "chain",
                "chain_b", "add")
    res = {v: [] for v in variants}
    for _ in range(3):                                          # three rounds, the variants interleaved
        for v in variants:
            res[v].append(kc.time_graph(body_of(v), CALLS)[0])
    base = statistics.median(res["none"])
    print(f"LCU none: {base:.2f} us a call ({', '.join(f'{u:.2f}' for u in res['none'])}; predicted 66-69)", flush=True)
    pred = {"post_u": "+6 to +15", "post_b": "0 to +3", "take3": "+2 to +6", "recv8_10": "+5 to +12",
            "recv8_20": "+10 to +22", "recv1_10": "0 to +4", "gemv": "+4 to +8", "gemv_b": "+1 to +4",
            "chain": "+15 to +30", "chain_b": "+3 to +8", "add": "+1.5 to +3"}
    price = {}
    for v in variants[1:]:
        m = statistics.median(res[v])
        price[v] = m - base
        print(f"LCU {v}: {m:.2f} us a call ({', '.join(f'{u:.2f}' for u in res[v])}); price {price[v]:+.2f} us "
              f"(predicted {pred[v]})", flush=True)
    c = price["chain"]
    print("LCU VERDICT: CONTENTION: " + (f"chain {c:+.2f} us a call, nothing waiting -> the chain's kernels cost the "
                                         "attention by holding SMs: the chain's rebuild before any two-station window"
                                         if c >= 15 else
                                         f"chain {c:+.2f} us a call -> LTB0's attention price was mostly the join's wait: "
                                         "the layer-and-a-half build goes to window LTG3 as it is" if c <= 8 else
                                         f"chain {c:+.2f} us a call: between the lines (8 to 15): both"), flush=True)
    print("LCU VERDICT: POST: " + (f"post_u {price['post_u']:+.2f} us beside the 152-block kernel -> the post goes behind "
                                   "MegaMoE" if price["post_u"] >= 8 else
                                   f"post_u {price['post_u']:+.2f} us: under 8, the launch point matters little")
          + f"; behind it {price['post_b']:+.2f} us", flush=True)
    kill = price["chain_b"] > 15 or price["post_b"] > 8
    print("LCU VERDICT: KILL: " + (f"the rebuilt placement still costs (chain_b {price['chain_b']:+.2f}, post_b "
                                   f"{price['post_b']:+.2f} us): no LTG3 until kernel stamps name the kernel" if kill else
                                   f"not met (chain_b {price['chain_b']:+.2f}, post_b {price['post_b']:+.2f} us)"), flush=True)
    print(f"LCU: DONE in {time.time() - t0:.0f} s; GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB; "
          f"receive status {rx_status.tolist()[:8]}", flush=True)


if __name__ == "__main__":
    main()
