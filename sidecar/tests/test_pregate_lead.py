"""Round 19 item 1, unit HINTU (a): what an earlier, imperfect hint is worth to a call of the RTX band. Driven from a CPU
thread (no GB300), as test_lead.py: calls of 5 rows with E experts (6, 8 and 10 by default), one every 240 us, and per call

  today     the call's own hint (all of its experts) HINT_LEAD us before the call (8: it leaves with the real picks)
  ahead r   a stand-in for the read-ahead between layers (K31_BAND_AHEAD: the RTX's own list once the last call is done):
            12 records AHEAD_LEAD (110) us before the call, a share r (0.40, 0.55, 0.70) of the call's own among them,
            then the call's own hint as today (1.9's read-ahead holds 0.39-0.49 of a C1 call's records: window DRD's
            band log, 12-15; round 24's item 4(a) aims higher)
  pre-gate  first an early hint PRE us before the call (40, 50, 60): 12 records, each of the call's experts in it with
            probability RECALL (0.85; the pre-gate's top 32 put 85-86% of the real picks in it), the rest records the call
            does not use, in the order of a stand-in predicted weight (the call's own experts drawn a little heavier);
            then the call's own hint HINT_LEAD us before the call, as today
  early only  the early hint at 50 us and no hint of the call's own (what the pre-gate alone gives)
  cached    the call's own hint 100 us ahead (every record in L2 before the call: the bound)

Per arm the median round trip (send -> done tag seen, as the GB300 sees it) and the RTX's own time (tag seen -> done), over
the calls the driver posted on time (each hint within 5 us of its lead before the call's due time, the call sent within 5
us of it; the first 5 calls left out): a driver thread held off the CPU posts late, and such calls measure the host.
The gain of an arm is today's median round trip less the arm's. Kill (round 19's): at 50 us the 8-expert call's answer
comes less than 8 us sooner than today's. Prints "HINTU RTX: PASS" (no timeouts or errors) or FAILED, the kill line, and
per expert count a line "HINTU GAINS e=E today=US arm=+US ..." for the window script.
Every trace is built before the service kernel starts (its CTAs hold every SM: make_trace's small kernels behind it never
ran, HINTU2's exit 137 on 12-14).

    python tests/test_pregate_lead.py --build /new --hi2 /dev/shm/L01.hi2 [--records 252] [--experts 6,8,10] [--calls 150]
        [--ahead 0.40,0.55,0.70] [--ahead-lead 110]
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

CAP = 12                                # records in the pre-gate's hint (the RTX's L2 holds about 12)
HINT_MAX = 16


def early_hints(own: np.ndarray, n_records: int, recall: float, cap: int, seed: int) -> np.ndarray:
    """own: int32 [n, 17] (count, the call's own store slots); -> [n, 17]: per call up to `cap` slots, each of the call's
    own slots kept with probability `recall`, filled with slots the call does not use, sorted by a stand-in weight
    (kept own slots U(0.25, 1), others U(0, 0.75))."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(own)
    for i in range(own.shape[0]):
        mine = [int(s) for s in own[i, 1:1 + own[i, 0]]]
        kept = [s for s in mine if rng.random() < recall][:cap]
        pool = [s for s in rng.permutation(n_records).tolist() if s not in mine]
        wrong = pool[:max(0, cap - len(kept))]
        sc = {s: rng.uniform(0.25, 1.0) for s in kept}
        sc.update({s: rng.uniform(0.0, 0.75) for s in wrong})
        lst = sorted(sc, key=lambda s: -sc[s])[:min(cap, HINT_MAX)]
        out[i, 0] = len(lst)
        out[i, 1:1 + len(lst)] = lst
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/work/build")
    ap.add_argument("--hi2", required=True)
    ap.add_argument("--records", type=int, default=252)
    ap.add_argument("--seg", default="/dev/shm/rtxband_pregate")
    ap.add_argument("--calls", type=int, default=150)
    ap.add_argument("--experts", default="6,8,10")
    ap.add_argument("--recall", type=float, default=0.85)
    ap.add_argument("--hint-lead", type=float, default=8.0)
    ap.add_argument("--pre", default="40,50,60")
    ap.add_argument("--ahead", default="0.40,0.55,0.70",
                    help="read-ahead stand-ins: shares of a call's records in a 12-record list posted --ahead-lead us before "
                         "it ('' for none)")
    ap.add_argument("--ahead-lead", type=float, default=110.0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    mm = np.memmap(a.hi2, dtype=np.uint8, mode="r").reshape(-1, HI2_REC)
    n = min(a.records, mm.shape[0])
    band = Band(os.path.join(a.build, f"librtxband{LIB_SUFFIX}.so"), n, dev)
    for i in range(0, n, 16):
        band.load(i, torch.from_numpy(np.ascontiguousarray(mm[i:min(n, i + 16)])))
    mb = Mailbox(os.path.join(a.build, "libbandhost.so"), a.seg, create=True)
    if not hasattr(mb.host, "bandhost_trace2"):
        print("HINTU RTX: FAILED (libbandhost.so has no bandhost_trace2: build the tree's sidecar)", flush=True)
        sys.exit(1)
    svc = Service(band, os.path.join(a.build, f"librtxband_svc{LIB_SUFFIX}.so"), mb)
    print(f"HINTU service kernel: {svc.regs} registers per thread, {svc.per_sm} blocks a processor, {svc.sms} processors; "
          f"{n} records; recall {a.recall}, early hints of {CAP}, the call's own hint {a.hint_lead:g} us ahead", flush=True)
    pres = [float(v) for v in a.pre.split(",")]
    aheads = [float(v) for v in a.ahead.split(",")] if a.ahead else []
    exps = [int(v) for v in a.experts.split(",")]
    seq, hseq, late_all, on_all = 1, 1, 0, True
    res = {}
    # every trace before the service kernel starts: its CTAs hold every SM, so make_trace's small kernels (the rows'
    # encoding, the work lists) would wait behind it for ever (HINTU2, 12-14 03:21: exit 137 at ut_hint.sh's 420 s)
    trs = {e: make_trace(band, n, a.calls, T=5, e_lo=e, e_hi=e, seed=40 + e, recall=1.0, reference=False) for e in exps}
    svc.start()
    time.sleep(0.01)
    try:
        for e in exps:
            t = trs[e]
            own = t["hints"]
            pre = early_hints(own, n, a.recall, CAP, seed=70 + e)
            got = np.concatenate([np.isin(own[i, 1:1 + own[i, 0]], pre[i, 1:1 + pre[i, 0]]) for i in range(len(own))])
            arms = [("today", None, own, 0.0, a.hint_lead)]
            # the read-ahead between layers (K31_BAND_AHEAD's list, posted by the RTX itself once the last call is done):
            # 12 records, a share r of the call's own among them, a long lead (the RTX idles ~100 us between two C1 calls)
            ahd = {r: early_hints(own, n, r, CAP, seed=90 + e + int(round(100 * r))) for r in aheads}
            arms += [(f"ahead {r:.2f}", ahd[r], own, a.ahead_lead, a.hint_lead) for r in aheads]
            arms += [(f"pre-gate {p:g}", pre, own, p, a.hint_lead) for p in pres]
            arms += [("early only 50", pre, None, 50.0, 0.0), ("cached", None, own, 0.0, 100.0)]
            for name, early, hints, el, hl in arms:
                ns, late = mb.trace2(t["calls"], t["rows"], early, hints, 5, seq, period_us=240.0, early_lead_us=el,
                                     hint_lead_us=hl, layers=92, hint_seq0=hseq)
                seq += len(ns)
                hseq += 2 * len(ns)
                late_all += late
                # a call counts when its hints went out at their leads before its due time and it was sent on time
                # (a host thread held off the CPU posts late: those calls measure the host, not the hint)
                ok = np.abs(ns[:, 1]) <= 5000
                if early is not None:
                    ok &= np.abs((ns[:, 9] - ns[:, 1]) / 1000 - el) <= 5
                if hints is not None:
                    ok &= np.abs((ns[:, 10] - ns[:, 1]) / 1000 - hl) <= 5
                ok[:5] = False
                use = ns[ok] if ok.sum() >= 20 else ns[5:]
                rt = np.sort(use[:, 0]) / 1000.0
                rtx = np.sort(use[:, 3]) / 1000.0
                res[(e, name)] = float(rt[len(rt) // 2])
                on_all &= bool(ok.sum() >= 0.8 * (len(ns) - 5))
                print(f"HINTU {e} experts, {name:>13}: round trip p50 {rt[len(rt) // 2]:6.1f} us (p10 {rt[len(rt) // 10]:5.1f}, "
                      f"p90 {rt[9 * len(rt) // 10]:5.1f}); RTX p50 {rtx[len(rtx) // 2]:5.1f} us; {int(ok.sum())} of "
                      f"{len(ns) - 5} calls on time{'' if ok.sum() >= 20 else ' (too few: all calls read)'}", flush=True)
            held = "".join(f"; the ahead {r:.2f} lists {100 * np.concatenate([np.isin(own[i, 1:1 + own[i, 0]], ahd[r][i, 1:1 + ahd[r][i, 0]]) for i in range(len(own))]).mean():.1f}%"
                           for r in aheads)
            print(f"HINTU {e} experts: the early hints held {100 * got.mean():.1f}% of the calls' records{held}; gains "
                  f"against today: " + ", ".join(f"{name} {res[(e, 'today')] - res[(e, name)]:+.1f} us"
                                                 for name, *_ in arms if name != "today"), flush=True)
            # one line for the window script's verdicts: us sooner than today's per arm (today's round trip first)
            print(f"HINTU GAINS e={e} today={res[(e, 'today')]:.2f} " + " ".join(
                f"{name.replace(' ', '_')}={res[(e, 'today')] - res[(e, name)]:+.2f}" for name, *_ in arms if name != "today"),
                flush=True)
    finally:
        svc.stop()
    st = mb.state()
    ok = late_all == 0 and st["error"] == 0
    print(f"HINTU RTX: {'PASS' if ok else 'FAILED'} ({late_all} timeouts, error word {st['error']}, {st['calls']} calls, "
          f"{st['hints']} hints taken; {'every arm kept its schedule for 80% of its calls or more' if on_all else 'SOME ARM KEPT ITS SCHEDULE FOR UNDER 80% OF ITS CALLS: the host thread was held off the CPU'})",
          flush=True)
    e8 = 8 if 8 in exps else max(exps)                  # (the kill is the 8-expert call's; 6,8,10 since HINTU19)
    if (e8, "today") in res and (e8, "pre-gate 50") in res:
        g = res[(e8, "today")] - res[(e8, "pre-gate 50")]
        print(f"HINTU KILL RULE (an {e8}-expert answer less than 8 us sooner at 50 us): gain {g:+.1f} us: "
              + ("KILL" if g < 8.0 else "passes"), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
