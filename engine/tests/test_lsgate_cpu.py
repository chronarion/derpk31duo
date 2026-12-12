"""lsgate (K31_LS_GATE): admission rules on plain objects, then vLLM's Scheduler patched with a stand-in schedule.
   python3 -I test_lsgate_cpu.py            ("LSGATE: ALL PASS")"""
import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import lsgate  # noqa: E402

fails = 0


def check(name, cond, info=""):
    global fails
    fails += not cond
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}")


class R:
    def __init__(self, rid):
        self.request_id = rid

    def __repr__(self):
        return self.request_id


ids = lambda rs: [r.request_id for r in rs]      # noqa: E731
g = [R(f"chatcmpl-k31g4-r7-{i:02d}-abcd1234") for i in (2, 0, 3, 1)]
check("a tag parsed", lsgate.group(g[0].request_id, 0) == ("k31g4-r7", 4))
check("an untagged id, no gate", lsgate.group("chatcmpl-xyz", 0) is None)
check("an untagged id, gate 2", lsgate.group("chatcmpl-xyz", 2) == ("", 2))
take, held = lsgate.admit(g[:3], 0, 0)
check("3 of 4: none admitted", take == [] and len(held) == 3)
take, held = lsgate.admit(g, 0, 0)
check("4 of 4: admitted in id order", ids(take) == sorted(ids(g)) and held == [], ids(take))
take, held = lsgate.admit(g, 1, 0)
check("running: held", take == [] and len(held) == 4)
a = [R("chatcmpl-k31g2-a-1-zz"), R("chatcmpl-k31g1-b-0-yy"), R("plain")]
take, held = lsgate.admit(a, 0, 0)
check("the first complete group, and the ungated", ids(take) == ["plain", "chatcmpl-k31g1-b-0-yy"], ids(take))
take, held = lsgate.admit([R("x1"), R("x2")], 0, 2)
check("an untagged group of 2", len(take) == 2)


class FakeQ(deque):
    def add_request(self, r):
        self.append(r)


class Sched:
    policy = "fcfs"

    def __init__(self):
        self.waiting, self.running = FakeQ(), []

    def schedule(self, throttle=False):                        # vLLM's: every waiting request starts
        out = list(self.waiting)
        self.waiting.clear()
        self.running += out
        return out


mod = type("M", (), {"Scheduler": Sched, "create_request_queue": staticmethod(lambda policy: FakeQ())})
lsgate.patch(mod)
s = Sched()
for r in g[:3]:
    s.waiting.add_request(r)
check("schedule: an incomplete group waits", s.schedule() == [] and len(s.waiting) == 3)
s.waiting.add_request(g[3])
out = s.schedule()
check("schedule: the whole group starts", ids(out) == sorted(ids(g)) and not s.waiting, ids(out))
late = R("chatcmpl-k31g1-late-0-q")
s.waiting.add_request(late)
check("schedule: a later group waits while one runs", s.schedule() == [] and list(s.waiting) == [late])
s.running.clear()
check("schedule: it starts when idle", s.schedule() == [late])
print("LSGATE: ALL PASS" if not fails else f"LSGATE: {fails} FAILED")
sys.exit(1 if fails else 0)
