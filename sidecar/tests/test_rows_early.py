"""K31_BAND_ROWS_EARLY on the RTX (1.10 item M3; docs/rtx-answer.md 17): the service kernel's poller copies a call's rows
into its slot's input when the sender announces them (band_mailbox.h DOOR_ROWS), and at the tag the work list alone.
Driven from a CPU thread (no GB300), as test_copy_marks.py: calls of T = 1, 3, 5, 8 rows with 6 experts, one every 240
us, the hint 100 us ahead. Per T, three runs of the same calls (results kept):
  plain     no announcement (today's path: the request copied at the tag)
  early     the rows 30 us ahead, announced; the work list's pad0 the announcement's key
  other     other bytes under the announcement, then the call's own rows with another key: the poller must copy them
            again at the tag (the case of a call that sent nothing and left its seq to the next one)
The three runs' result rows must be the same bits; the early run's "released" (the request copied, the call handed to
the workers, after the tag was seen) must be shorter: the work list alone. The calls' seq starts just under 2^32
(--seq0), so the first early run crosses it: the announcement carries the seq's low 32 bits, the poller the rest.
Prints "ROWSEARLY ..." lines and
"ROWSEARLY RTX: PASS" (no timeouts, error word 0, the same bits, early released at 5 rows at least 1 us under plain's) or
FAILED.
    K31_BAND_ROWS_EARLY=1 python3 tests/test_rows_early.py --build /new --hi2 /dev/shm/L01.hi2 [--records 252]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["K31_BAND_ROWS_EARLY"] = "1"                   # (the service reads it at its start)
from band.rtxband import Band, HI2_REC, LIB_SUFFIX  # noqa: E402
from band.service import Mailbox, Service, make_trace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/work/build")
    ap.add_argument("--hi2", required=True)
    ap.add_argument("--records", type=int, default=252)
    ap.add_argument("--seg", default="/dev/shm/rtxband_rowsearly")
    ap.add_argument("--calls", type=int, default=80)
    ap.add_argument("--rows", default="1,3,5,8")
    ap.add_argument("--lead", type=float, default=30.0)
    ap.add_argument("--seq0", type=int, default=(1 << 32) - 120)
    a = ap.parse_args()
    dev = torch.device("cuda")
    mm = np.memmap(a.hi2, dtype=np.uint8, mode="r").reshape(-1, HI2_REC)
    n = min(a.records, mm.shape[0])
    band = Band(os.path.join(a.build, f"librtxband{LIB_SUFFIX}.so"), n, dev)
    for i in range(0, n, 16):
        band.load(i, torch.from_numpy(np.ascontiguousarray(mm[i:min(n, i + 16)])))
    mb = Mailbox(os.path.join(a.build, "libbandhost.so"), a.seg, create=True)
    svc = Service(band, os.path.join(a.build, f"librtxband_svc{LIB_SUFFIX}.so"), mb)
    if not svc.rows_early:
        print("ROWSEARLY RTX: FAILED (the service did not take K31_BAND_ROWS_EARLY)", flush=True)
        sys.exit(1)
    rows = [int(v) for v in a.rows.split(",")]
    trs = {T: make_trace(band, n, a.calls, T=T, e_lo=6, e_hi=6, seed=300 + T, recall=1.0, reference=False) for T in rows}
    torch.cuda.synchronize(dev)
    seq, hseq, late_all, bad, rel5 = a.seq0, 1, 0, [], {}
    svc.start()
    time.sleep(0.01)
    try:
        for T, t in trs.items():
            out = {}
            for mode, name in ((0, "plain"), (1, "early"), (2, "other")):
                mb.rows_early(mode, a.lead)
                ns, res, late = mb.trace(t["calls"], t["rows"], t["hints"], T, seq, period_us=240.0, hint_lead_us=100.0,
                                         layers=92, hint_seq0=hseq, keep_rows=True)
                seq += len(ns)
                hseq += len(ns)
                late_all += late
                use = ns[5:]
                rel = float(np.median(use[:, 4])) / 1000.0
                out[name] = (res, rel)
                if T == 5:
                    rel5[name] = rel
                print(f"ROWSEARLY T {T} {name:5s}: released {rel:5.2f} first worker {np.median(use[:, 5]) / 1000:5.2f} "
                      f"done {np.median(use[:, 3]) / 1000:6.2f} us after the tag was seen; round trip "
                      f"{np.median(use[:, 0]) / 1000:6.2f} us ({len(use)} calls, {late} timeouts)", flush=True)
            mb.rows_early(0)
            for name in ("early", "other"):
                if not np.array_equal(out["plain"][0].view(np.uint32), out[name][0].view(np.uint32)):
                    bad.append((T, name, int((out["plain"][0].view(np.uint32) != out[name][0].view(np.uint32)).sum())))
    finally:
        mb.rows_early(0)
        svc.stop()
    st = mb.state()
    gain = rel5.get("plain", 0.0) - rel5.get("early", 0.0)
    good = late_all == 0 and st["error"] == 0 and not bad and gain >= 1.0
    print(f"ROWSEARLY RTX: {'PASS' if good else 'FAILED'} ({late_all} timeouts, error word {st['error']}, {st['calls']} "
          f"calls; differing results {bad[:4] or 'none'}; released at 5 rows plain {rel5.get('plain', float('nan')):.2f} -> "
          f"early {rel5.get('early', float('nan')):.2f} us, other {rel5.get('other', float('nan')):.2f})", flush=True)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
