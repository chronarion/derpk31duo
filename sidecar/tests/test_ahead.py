"""K31_BAND_AHEAD (rtxband_svc.cu): the RTX reads the next layer's likely records into L2 between two calls. Driven from a
CPU thread (no GB300): calls of a step's layers, 180 us apart, 5-9 experts each, a share of them the experts of the same
layer's call one step before. Every row must equal the launched kernels' with and without it; the RTX's time per call is
printed for both, and the share of experts that were read ahead (which must be about the share that repeats).

    python tests/test_ahead.py --build /new --hi2 /dev/shm/L01.hi2 [--records 252]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from band.rtxband import HI2_REC, Band, LIB_SUFFIX  # noqa: E402
from band.service import Mailbox, Service, make_trace  # noqa: E402

LAYERS = 4                              # (63 records each: a call's experts repeat by chance in one of nine)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/work/build")
    ap.add_argument("--hi2", required=True)
    ap.add_argument("--records", type=int, default=252)
    ap.add_argument("--seg", default="/dev/shm/rtxband_ahead")
    a = ap.parse_args()
    dev = torch.device("cuda")
    mm = np.memmap(a.hi2, dtype=np.uint8, mode="r").reshape(-1, HI2_REC)
    n = a.records
    band = Band(os.path.join(a.build, f"librtxband{LIB_SUFFIX}.so"), n, dev)
    for i in range(0, n, 16):
        band.load(i, torch.from_numpy(np.ascontiguousarray(mm[i:min(n, i + 16)])))
    mb = Mailbox(os.path.join(a.build, "libbandhost.so"), a.seg, create=True)
    svc = Service(band, os.path.join(a.build, f"librtxband_svc{LIB_SUFFIX}.so"), mb)
    print(f"service kernel: {svc.regs} registers per thread", flush=True)
    ok = True
    trs = {(r, k): make_trace(band, n, 240, T=5, e_lo=5, e_hi=9, seed=11 + int(10 * r), layers=LAYERS, repeat=r)
           for r in (0.0, 0.25, 0.5, 1.0) for k in (1,)}
    torch.cuda.synchronize()
    seq = 1
    for ahead in (0, 12, 0, 12):
        svc.params.ahead = ahead
        svc.start()
        time.sleep(0.01)
        for (r, _k), t in trs.items():
            s0 = mb.state()
            ns, rows, late = mb.trace(t["calls"], t["rows"], None, 5, seq, period_us=180.0, layers=LAYERS)
            seq += len(ns)
            s1 = mb.state()
            good = late == 0 and bool((ns[:, 2] == 0).all()) and bool(np.array_equal(rows, t["ref"]))
            ok &= good
            d = np.sort(ns[2 * LAYERS:, 3]) / 1000.0
            hits, al = s1["ahead_hits"] - s0["ahead_hits"], s1["ahead_all"] - s0["ahead_all"]
            share = hits / al if al else 0.0
            if ahead and r in (0.0, 1.0):                # (only by chance / everything of the smaller call)
                ok &= share < 0.3 if r == 0.0 else share > 0.6
            print(f"ahead {ahead:2d}, {r:.0%} repeat: the RTX's time per call p50 {d[len(d) // 2]:.1f} us, p90 "
                  f"{d[int(0.9 * len(d))]:.1f}; read ahead {share:.0%}{'' if good else '  ROWS DIFFER OR LATE'}", flush=True)
        st = mb.state()
        ok &= st["error"] == 0
        svc.stop()
    print("AHEAD: " + ("ALL PASS" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
