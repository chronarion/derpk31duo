"""SENDT (12-17): where a band call's fixed time goes on the RTX, by the call's rows. Driven from a CPU
thread (no GB300), as test_lead.py: calls of T = 1, 3, 5, 8 rows with 4, 6 and 8 experts, one every 240 us, the call's
own hint 100 us ahead (every record in L2: the fixed path alone) and 8 us ahead (no read-ahead). Per (T, experts, lead)
the medians, over the calls after the first 5 that were sent on time, of the service's marks after it saw the tag:
released (the request copied to device memory and the call handed to the workers), the first worker at work, the last
unit's sum stored, done published; and the round trip as the sender sees it. The copy is "released": the poller copies
the work list and T rows of 3,696 B with every load issued before any is used (docs/rtx-answer.md 5 measured 2.0 / 3.4 /
4.5 / 7.9 us at 1 / 3 / 5 / 8 rows on 12-11). Prints "COPYMARKS ..." lines and "COPYMARKS RTX: PASS" (no timeouts, error
word 0) or FAILED.
    python3 tests/test_copy_marks.py --build /new --hi2 /dev/shm/L01.hi2 [--records 252] [--calls 120]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from band.rtxband import Band, HI2_REC, LIB_SUFFIX  # noqa: E402
from band.service import Mailbox, Service, make_trace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/work/build")
    ap.add_argument("--hi2", required=True)
    ap.add_argument("--records", type=int, default=252)
    ap.add_argument("--seg", default="/dev/shm/rtxband_copymarks")
    ap.add_argument("--calls", type=int, default=120)
    ap.add_argument("--rows", default="1,3,5,8")
    ap.add_argument("--experts", default="4,6,8")
    a = ap.parse_args()
    dev = torch.device("cuda")
    mm = np.memmap(a.hi2, dtype=np.uint8, mode="r").reshape(-1, HI2_REC)
    n = min(a.records, mm.shape[0])
    band = Band(os.path.join(a.build, f"librtxband{LIB_SUFFIX}.so"), n, dev)
    for i in range(0, n, 16):
        band.load(i, torch.from_numpy(np.ascontiguousarray(mm[i:min(n, i + 16)])))
    mb = Mailbox(os.path.join(a.build, "libbandhost.so"), a.seg, create=True)
    svc = Service(band, os.path.join(a.build, f"librtxband_svc{LIB_SUFFIX}.so"), mb)
    print(f"COPYMARKS service kernel: {svc.regs} registers per thread, {svc.per_sm} blocks a processor, {svc.sms} "
          f"processors; {n} records", flush=True)
    rows = [int(v) for v in a.rows.split(",")]
    exps = [int(v) for v in a.experts.split(",")]
    # every trace before the service starts (its CTAs hold every SM: make_trace's small kernels would wait behind it)
    trs = {(T, e): make_trace(band, n, a.calls, T=T, e_lo=e, e_hi=e, seed=100 + 10 * T + e, recall=1.0, reference=False)
           for T in rows for e in exps}
    torch.cuda.synchronize(dev)
    seq, hseq, late_all = 1, 1, 0
    svc.start()
    time.sleep(0.01)
    try:
        for (T, e), t in trs.items():
            for lead in (100.0, 8.0):
                ns, _, late = mb.trace(t["calls"], t["rows"], t["hints"], T, seq, period_us=240.0, hint_lead_us=lead,
                                       layers=92, hint_seq0=hseq, keep_rows=False)
                seq += len(ns)
                hseq += len(ns)
                late_all += late
                ok = np.abs(ns[:, 1]) <= 5000                 # sent on time (a host thread held off the CPU posts late)
                ok[:5] = False
                use = ns[ok] if ok.sum() >= 20 else ns[5:]

                def med(c):
                    return float(np.median(use[:, c])) / 1000.0
                print(f"COPYMARKS T {T} experts {e} hint {lead:5.1f} us ahead: released {med(4):5.2f} first worker "
                      f"{med(5):5.2f} last sum {med(6):6.2f} done {med(3):6.2f} us after the tag was seen; round trip "
                      f"{med(0):6.2f} us ({len(use)} calls)", flush=True)
    finally:
        svc.stop()
    st = mb.state()
    good = late_all == 0 and st["error"] == 0
    print(f"COPYMARKS RTX: {'PASS' if good else 'FAILED'} ({late_all} timeouts, error word {st['error']}, {st['calls']} "
          f"calls)", flush=True)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
