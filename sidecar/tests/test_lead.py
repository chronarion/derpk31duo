"""What a call of the RTX band waits for: the RTX's time per call (from its tag to its answer) by the number of experts and
by how long before the call its hint came (the hint names all of its experts). Driven from a CPU thread (no GB300).

    python tests/test_lead.py --build /new --hi2 /dev/shm/L01.hi2 [--records 252]

If the records' bytes bind, the answer comes a fixed time after the hint, whenever the call itself comes; if the workers
do, a fixed time after the call. Prints a table of both."""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from band.rtxband import HI2_REC, Band, LIB_SUFFIX  # noqa: E402
from band.service import Mailbox, Service, make_trace  # noqa: E402

LEADS = (0, 5, 8, 11, 15, 20, 30, 50, 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/work/build")
    ap.add_argument("--hi2", required=True)
    ap.add_argument("--records", type=int, default=252)
    ap.add_argument("--seg", default="/dev/shm/rtxband_lead")
    ap.add_argument("--calls", type=int, default=150)
    ap.add_argument("--arms", default="0,0,0", help="hint form (0 a list and its tag, 1 in the doorbell line), the workers "
                    "that issue its prefetches, pieces between two looks for something newer (0: the build's)")
    ap.add_argument("--experts", default="2,4,6,8,10,12")
    a = ap.parse_args()
    dev = torch.device("cuda")
    mm = np.memmap(a.hi2, dtype=np.uint8, mode="r").reshape(-1, HI2_REC)
    n = a.records
    band = Band(os.path.join(a.build, f"librtxband{LIB_SUFFIX}.so"), n, dev)
    for i in range(0, n, 16):
        band.load(i, torch.from_numpy(np.ascontiguousarray(mm[i:min(n, i + 16)])))
    mb = Mailbox(os.path.join(a.build, "libbandhost.so"), a.seg, create=True)
    svc = Service(band, os.path.join(a.build, f"librtxband_svc{LIB_SUFFIX}.so"), mb)
    print(f"LEAD service kernel: {svc.regs} registers per thread, {svc.per_sm} blocks a processor, {svc.sms} processors", flush=True)
    trs = {e: make_trace(band, n, a.calls, T=5, e_lo=e, e_hi=e, seed=5 + e, recall=1.0, reference=False)
           for e in (int(v) for v in a.experts.split(","))}
    torch.cuda.synchronize()
    seq, hseq = 1, 1
    late_all = errors = 0
    for arm in a.arms.split(";"):
        form, issuers, burst = (int(v) for v in arm.split(","))
        if form:
            mb.host.bandhost_hint_form(form)
        if hasattr(svc.params, "hint_issuers"):
            svc.params.hint_issuers, svc.params.hint_burst = issuers, burst
        svc.start()
        time.sleep(0.01)
        for e, t in trs.items():
            line = []
            for lead in LEADS:
                ns, _, late = mb.trace(t["calls"], t["rows"], t["hints"] if lead else None, 5, seq, period_us=240.0,
                                       hint_lead_us=float(lead), layers=92, hint_seq0=hseq, keep_rows=False)
                seq += len(ns)
                hseq += len(ns)
                late_all += late
                d = np.sort(ns[5:, 3]) / 1000.0
                rt = np.sort(ns[5:, 0]) / 1000.0
                line.append(f"{lead:3d}: {d[len(d) // 2]:5.1f} ({rt[len(rt) // 2]:5.1f})")
            print(f"LEAD form {form}, {issuers} issuers x {burst}, {e:2d} experts, RTX us a call by the hint's lead (round trip): "
                  + "  ".join(line), flush=True)
        errors += mb.state()["error"] != 0
        svc.stop()
        if form:
            mb.host.bandhost_hint_form(0)
    st = mb.state()
    print(f"LEAD {'DONE' if late_all == 0 and errors == 0 else 'FAILED'}: {late_all} late, {errors} errors, {st['calls']} calls, "
          f"{st['hints']} hints", flush=True)


main()
