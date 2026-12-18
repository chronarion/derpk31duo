"""K31_LATE's landing GEMV in a KDA layer's attention (round 24 section 5: "put the GEMV where the HBM is idle"). The late
tier's landing is one int8 GEMV a sending layer, z = up(xl): 3,584 -> 7,168, 25.7 MB of weights, beside the next layer's
attention, joined before that layer's MoE input. Here: test_kda_core.py's chain at one conversation (in_proj -> the KDA
core -> o_proj, 5 rows, 96 heads, the real kernels: mxfp4dg's in_proj, kdacore's core, w8i's o_proj; 24 calls over six
layers' own weights, in CUDA graphs) with the landing's GEMV (six layers' own 25.7 MB weights) on a side stream, forked
from the chain at one of four points and joined after o_proj, as the engine joins it:
   none   the chain alone
   A      forked before in_proj: beside it (the GEMV takes bandwidth from in_proj's 188 MB)
   B      forked behind in_proj's end: under the KDA core, whose HBM idles
   C      forked behind the core's end: beside o_proj
   D      forked behind o_proj: nothing left to hide it (the bound)
   Bf     B's fork and join with a one-block kernel instead of the GEMV: what the fork itself costs the chain (its event
          between in_proj and the core, where programmatic launch otherwise chains them)
and the GEMV alone (24 calls back to back). Per point: the chain's us per call against none (the price), and the share
of the GEMV's own time that hides (1 - price / alone).
   engine/tests/run_unit.sh lateplace bench_late_place.py      (~4 minutes; ~6 GB; engine/band/libkdacore.so, k31i8.so)

Predictions (registered 12-17 01:20, before the unit; anchors: test_kda_core's speed section on 1.7-1.8 trees, in_proj
alone 38.7-39.7 us, the chain 66.9-68.3 us, the core +7.4-9.6 us in the chain and 6.1-6.3 us alone):
   alone  the GEMV 5.0-6.5 us a call (25.7 MB at in_proj's 4.8 TB/s, five rows)
   none   66-69 us a call
   A      +4.0 to +6.0 us (hidden 0-25%): in_proj is bound by its bytes
   B      +1.0 to +3.0 us (hidden 50-85%): the core's ~8 us of idle HBM holds most of it; its 96 blocks leave the GEMV
          about 56 SMs, so the end can run into o_proj
   C      +4.0 to +6.0 us (hidden 0-25%): o_proj is bound by its bytes
   D      the GEMV's own time, +0.5 to +1.5 us more (a fork and a join on the chain)
   Bf     0 to +0.8 us (an event between in_proj and the core costs the programmatic launch between them)
Rule (registered): B at or under +2.0 us a call (60% or more hidden) and at least 2.0 us under A -> the landing's
placement behind in_proj's end is worth building for the late tier in KDA layers (69 of the 91 sending layers in every
layer, 42 of 56 in 36-91); else the placement does not pay and the price levers are the layer count and the bytes.
"""
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_kda_core as kc  # noqa: E402  (its layers, chain and timing; its sections run only as __main__)
import torch  # noqa: E402

from k31_engine import mxfp4dg, w8i  # noqa: E402

dev, Q = kc.dev, kc.Q
LAT_IN, LAT_OUT = 3584, 7168
CALLS = 24


def main():
    t0 = time.time()
    lays = kc.big_layers()
    x, q, s = kc._BIG["x"], kc._BIG["q"], kc._BIG["s"]
    ups = [w8i.I8W((0.02 * kc.randn(LAT_OUT, LAT_IN)).to(torch.bfloat16)) for _ in range(len(lays))]
    xl = (0.5 * kc.randn(Q, LAT_IN)).to(torch.bfloat16)
    zs = [torch.empty((Q, LAT_OUT), dtype=torch.bfloat16, device=dev) for _ in range(len(lays))]
    flag = torch.zeros(1, dtype=torch.int32, device=dev)
    side = torch.cuda.Stream()
    print(f"LATEPLACE layers {len(lays)}, {CALLS} calls a graph, {Q} rows; the side GEMV {LAT_IN} -> {LAT_OUT} int8 "
          f"({LAT_IN * LAT_OUT / 1e6:.1f} MB a layer)", flush=True)

    def body_of(where):
        def fork(main, i):
            side.wait_stream(main)
            with torch.cuda.stream(side):
                if where == "Bf":
                    flag.add_(1)
                else:
                    ups[i](xl, zs[i])

        def body():
            main = torch.cuda.current_stream()
            for c in range(CALLS):
                i = c % len(lays)
                lay = lays[i]
                if where == "A":
                    fork(main, i)
                p = mxfp4dg.linear(x, lay.q4, lay.sf4, kc.N_IN)
                if where in ("B", "Bf"):
                    fork(main, i)
                o = kc.fused(lay, p, q, s)
                if where == "C":
                    fork(main, i)
                lay.o(o, lay.y)
                if where == "D":
                    fork(main, i)
                if where != "none":
                    main.wait_stream(side)        # the join: the next layer's MoE input reads the landing
        return body
    alone = statistics.median([kc.time_graph(lambda: [ups[c % len(lays)](xl, zs[c % len(lays)]) for c in range(CALLS)],
                                             CALLS)[0] for _ in range(3)])
    print(f"LATEPLACE the GEMV alone: {alone:.2f} us a call (predicted 5.0-6.5)", flush=True)
    points = ("none", "A", "B", "C", "D", "Bf")
    res = {p: [] for p in points}
    for _ in range(3):                                   # three rounds, the points interleaved
        for p in points:
            res[p].append(kc.time_graph(body_of(p), CALLS)[0])
    base = statistics.median(res["none"])
    print(f"LATEPLACE chain none: {base:.2f} us a call ({', '.join(f'{v:.2f}' for v in res['none'])}; predicted 66-69)",
          flush=True)
    price = {}
    pred = {"A": "+4.0 to +6.0", "B": "+1.0 to +3.0", "C": "+4.0 to +6.0", "D": "the GEMV's own +0.5 to +1.5",
            "Bf": "0 to +0.8"}
    for p in points[1:]:
        m = statistics.median(res[p])
        price[p] = m - base
        hid = "" if p == "Bf" else f"; hidden {100 * (1 - price[p] / alone):.0f}% of the GEMV's {alone:.2f} us"
        print(f"LATEPLACE chain {p}: {m:.2f} us a call ({', '.join(f'{v:.2f}' for v in res[p])}); price {price[p]:+.2f} us"
              f"{hid} (predicted {pred[p]})", flush=True)
    ok = price["B"] <= 2.0 and price["A"] - price["B"] >= 2.0
    print("LATEPLACE VERDICT: " + (f"B {price['B']:+.2f} us a call ({100 * (1 - price['B'] / alone):.0f}% hidden), "
                                   f"{price['A'] - price['B']:.2f} us under A -> the landing behind in_proj's end is worth "
                                   "building for the KDA layers" if ok else
                                   f"B {price['B']:+.2f} us a call against A {price['A']:+.2f}: the placement does not pay "
                                   "(the price levers are the layer count and the bytes)"), flush=True)
    print(f"LATE PLACE: DONE in {time.time() - t0:.0f} s; GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB",
          flush=True)


if __name__ == "__main__":
    main()
