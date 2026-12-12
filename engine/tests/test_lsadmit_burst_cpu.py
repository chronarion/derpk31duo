"""lsadmit's control byte under a burst of commands, on the CPU: a station reports only 7 bits of how many commands it
has received, and the other rebuilds the count from them. A burst (hundreds of refused requests while a long prompt
chunk runs) must not make the rebuilt count wrong: each report moves at most lsadmit.REPORT_STEP past the last one.
  1. 300 commands reach A between two forwards, B gets them over 40 forwards: every forward, the count each station
     rebuilt for the other equals what the other reported, and both apply the same commands at the same forward.
  2. The same with three forwards in a row whose bytes neither station has (forwards without messages: heard(None)).
  3. Without the cap (REPORT_STEP = 1000) case 1's rebuilt counts go wrong: the check sees what it guards.
  python3 -I test_lsadmit_burst_cpu.py      ("LSADMIT BURST: ALL PASS")"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import lsadmit  # noqa: E402

fails = []


def check(name, cond, info=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {info}", flush=True)
    if not cond:
        fails.append(name)


def run(step: int, miss: set, burst: int = 300, forwards: int = 80):
    lsadmit.REPORT_STEP = step
    A, B = lsadmit.Admission(), lsadmit.Admission()
    for n in range(1, burst + 1):                       # the burst: all of it at A before forward 1
        A.receive(n, "add", f"k31c{n}-x")
    wrong, applied = [], {"A": [], "B": []}
    for f in range(1, forwards + 1):
        for n in range(1 + (f - 1) * burst // 40, 1 + min(burst, f * burst // 40)):   # B gets them over 40 forwards
            B.receive(n, "add", f"k31c{n}-x")
        ba, bb = A.report(f), B.report(f)
        A.heard(f, None if f in miss else bb)
        B.heard(f, None if f in miss else ba)
        if f not in miss and (A.peer.get(f) != B.own.get(f) or B.peer.get(f) != A.own.get(f)):
            wrong.append((f, A.own.get(f), B.peer.get(f), B.own.get(f), A.peer.get(f)))
        if f >= 3:                                      # (busy: forward f - 2's two counts)
            applied["A"].append([n for n, *_ in A.step(f, True)])
            applied["B"].append([n for n, *_ in B.step(f, True)])
    return wrong, applied, A, B


wrong, applied, A, B = run(31, set())
check("a burst of 300: the counts rebuilt from 7 bits equal the reported ones in every forward", not wrong, wrong[:3])
check("a burst of 300: both stations apply the same commands at the same forwards", applied["A"] == applied["B"])
check("a burst of 300: every command applied in the end", A.applied == 300 and B.applied == 300, f"{A.applied} / {B.applied}")
wrong, applied, A, B = run(31, {10, 11, 12})
check("three missed bytes in a row: the rebuilt counts right again after them", not wrong, wrong[:3])
check("three missed bytes in a row: the same commands at the same forwards", applied["A"] == applied["B"])
wrong, applied, A, B = run(1000, set())
check("without the cap the rebuilt counts go wrong (what the cap guards)", bool(wrong), f"{len(wrong)} wrong forwards")
print("LSADMIT BURST: " + ("ALL PASS" if not fails else f"FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
