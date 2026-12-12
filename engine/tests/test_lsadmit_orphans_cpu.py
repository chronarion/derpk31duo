"""lsadmit's orphans and end command, on the CPU (duo/sim's phases dropb and restart run the whole path):
  1. end with a gap: A has received commands 1-101 (101 adds a request X of a front that then died), B only 1-100; both
     get the new front's end command 165 (M 164): both then hold every number up to 165 and apply the same commands at
     the same forward; X's add and the end are applied in that order on A, so X ends before any batch.
  2. a request numbered at or below the end's M that comes later is not received again (it ends on arrival: schedule).
  3. orphan_split: in the lockstep the API server's aborts of numbered requests become marks, unnumbered ones go through;
     out of the lockstep (or with K31_LS_ORPHANS=0) everything is aborted at once.
  4. an epoch's start: requests numbered at or below its first command end on arrival (end_upto = cmd0 - 1).
  python3 -I test_lsadmit_orphans_cpu.py      ("LSADMIT ORPHANS: ALL PASS")"""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import duomode, lsadmit  # noqa: E402

fails = []


def check(name, cond, info=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {info}", flush=True)
    if not cond:
        fails.append(name)


A, B = lsadmit.Admission(), lsadmit.Admission()
for n in range(1, 101):
    A.receive(n, "add", f"k31c{n}-x")
    B.receive(n, "add", f"k31c{n}-x")
for adm in (A, B):                                      # (everything up to 100 applied in earlier forwards)
    adm.applied = 100
A.receive(101, "add", "k31c101-dead")
A.end_upto = B.end_upto = 100
for adm in (A, B):                                      # (what lsadmit.end hands the Admission)
    adm.receive(165, "end", "164")
check("end with a gap: both hold every number up to the end command", A.have == 165 and B.have == 165, f"{A.have} {B.have}")
for f in range(1, 3):                                   # two forwards' reports, then the busy rule from forward 3
    ra, rb = A.report(f), B.report(f)
    A.heard(f, rb)
    B.heard(f, ra)
sa, sb = [], []
for f in range(3, 12):
    ra, rb = A.report(f), B.report(f)
    A.heard(f, rb)
    B.heard(f, ra)
    sa.append([n for n, *_ in A.step(f, True)])
    sb.append([n for n, *_ in B.step(f, True)])
check("end with a gap: the same command numbers at the same forwards", sa == sb, f"{sa[:3]} / {sb[:3]}")
flat = [n for x in sa for n in x]
check("end with a gap: every number up to 165 applied, in order", flat == list(range(101, 166)), f"{flat[:3]}..{flat[-3:]}")
ka = [k for k in (A.kind.get(n) for n in range(101, 166)) if k]
check("end with a gap: (the applied commands leave the table)", not ka, ka[:2])
A.end_upto = B.end_upto = 164
A.receive(140, "add", "k31c140-late")
check("a later request numbered below the end is not received again", A.have == 165 and 140 not in A.got)

# 3. orphan_split
st = lsadmit.STATE
lsadmit.STATE = lsadmit.State(lambda: None)
duomode.ON = True
duomode.DUO.ls = types.SimpleNamespace(serving=True)
duomode.DUO.m.mode = duomode.LOCK
ids = ["chatcmpl-k31c7-abc-12345678", "chatcmpl-k31h-abcdefabcdef-1", "cmpl-k31c8-def-0-87654321"]
keep, now = lsadmit.orphan_split(ids)
check("in the lockstep: numbered requests marked, others aborted", keep == [ids[0], ids[2]] and now == [ids[1]], f"{keep} {now}")
duomode.DUO.m.mode = duomode.HOME
keep, now = lsadmit.orphan_split(ids)
check("out of the lockstep: everything aborted at once", not keep and now == ids, f"{keep} {now}")
duomode.DUO.m.want_epoch = (2, 500)
keep, now = lsadmit.orphan_split(ids)
check("an epoch pending: numbered requests marked", keep == [ids[0], ids[2]], f"{keep}")
duomode.DUO.m.want_epoch = None
duomode.DUO.m.mode = duomode.LOCK
lsadmit.ORPHANS = False
keep, now = lsadmit.orphan_split(ids)
check("K31_LS_ORPHANS=0: everything aborted at once", not keep and now == ids)
lsadmit.ORPHANS = True

# 4. an epoch's start
E = lsadmit.Admission()
E.reset(299)
check("an epoch from command 300: requests numbered 299 or lower end on arrival", E.end_upto == 299 and E.applied == 299)
lsadmit.STATE = st
print("LSADMIT ORPHANS: " + ("ALL PASS" if not fails else f"FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
