"""duomode (K31_DUO_MODES): the mode of every forward, and the watch on the lockstep, on the CPU with stand-ins for the
lockstep's status words and vLLM's scheduler:
  - HOME until an epoch; the epoch's forwards counted from its number; a new epoch from inside the lockstep;
  - anything the kernels count since the epoch began (a receive or send that gave up, inputs that differ, and since 2.0
    plan words that differ), the sampling
    head's own exchange, or the front's word that the other station is gone takes the engine HOME, with every running
    request read again (reset_prefix_cache), before the next batch or the next output;
  - what was counted before the epoch does not; nothing happens in HOME; a prefix cache
    that cannot be reset (raises, or answers False) stops the engine, and an idle engine resets it too (1.9.1, H7);
  - the receive bound's floor: the epoch's grace, then POST /grace's.
   python3 -I test_duomode_cpu.py      ("DUOMODE: ALL PASS")"""
import os
import sys

os.environ["K31_DUO_MODES"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import duomode  # noqa: E402

fails = 0


def check(name, cond, info=""):
    global fails
    fails += not cond
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}", flush=True)


class Seq:
    v = 0

    def fill_(self, x):
        self.v = x


class Words(list):
    def tolist(self):
        return list(self)


class Ls:
    def __init__(self):
        self.status, self.seq, self.serving, self.role = Words([0] * 16), Seq(), True, "A"


class Sched:
    def __init__(self, running):
        self.running, self.resets, self.fail = running, [], False

    def reset_prefix_cache(self, reset_running_requests=False):
        self.resets.append(reset_running_requests)
        self.running = []
        if self.fail == "false":                           # (vLLM's answer when blocks are still held)
            return False
        if self.fail:
            raise RuntimeError("blocks still held")
        return True


class Wire:
    bad = None

    def failure(self):
        b, self.bad = self.bad, None
        return b


def engine(hold=0):
    duomode.WARM_MS = hold
    d = duomode.Duo()
    ls = Ls()
    ls.status[0], ls.status[1] = 3, 5                     # counted before any epoch (a unit, an earlier run)
    vs = type("Vs", (), {"wire": Wire()})()
    d.start(None, ls, None, vs)
    return d, ls, vs


def run(d, n=1):
    for _ in range(n):
        d.before_forward(None)


d, ls, vs = engine()
s = Sched(["r"])
run(d, 2)
check("HOME until an epoch", d.cur == duomode.HOME and not d.lock_now() and d.m.n["home"] == 2)
d.watch(s)
check("nothing is watched in HOME", s.resets == [])
d.epoch(1, 40)
s.running = []                                            # (the front starts an epoch only when nothing runs)
d.watch(s)
d.watch(s)
check("before an epoch: the prefix cache emptied, once (both stations start it alike)", s.resets == [False])
s.resets = []
run(d)
check("an epoch: LOCK, counted from its number", d.cur == duomode.LOCK and d.lock_now() and d.m.seq == 41 and
      ls.seq.v == 40)
check("its first forwards have a grace", ls.status[10] == duomode.GRACE_MS)
run(d, 2)
check("... then none", ls.status[10] == 0 and d.m.seq == 43)
d.watch(s)
check("what was counted before the epoch does not break it", d.m.mode == duomode.LOCK and s.resets == [])

for name, word in (("a receive that gave up", 0), ("a send that gave up", 3), ("inputs that differ", 1),
                   ("plan words that differ (2.0)", 2)):
    d, ls, vs = engine()
    s = Sched(["r1", "r2"])
    d.epoch(1, 10)
    run(d, 5)
    ls.status[word] += 1
    d.watch(s)
    ok = d.m.mode == duomode.HOME and not d.lock_now() and s.resets == [True]
    run(d)
    check(f"{name}: HOME, every running request read again", ok and d.cur == duomode.HOME and d.m.seq == 15, d.m.why)
    d.watch(s)
    check("... once", s.resets == [True])
    d.epoch(2, 99)
    run(d)
    d.watch(Sched(["r"]))
    check("... and the next epoch starts clean", d.m.mode == duomode.LOCK and d.m.seq == 100)

d, ls, vs = engine()
s = Sched(["r"])
vs.wire.bad = "a message of before"
d.epoch(1, 10)
run(d)
d.watch(s)
check("the sampling head's failure before the epoch does not break it", d.m.mode == duomode.LOCK)
vs.wire.bad = "lost"
d.watch(s)
check("... one after it does", d.m.mode == duomode.HOME and s.resets == [True], d.m.why)

d, ls, vs = engine()
s = Sched(["r"])
d.epoch(1, 10)
run(d, 3)
d.home()
check("the front's word that the other station is gone waits for the next batch", d.m.mode == duomode.LOCK)
d.watch(s)
check("... then HOME, read again", d.m.mode == duomode.HOME and s.resets == [True])

d, ls, vs = engine()
s = Sched([])
d.epoch(1, 10)
run(d, 3)
ls.status[0] += 1
d.watch(s)
check("an idle engine resets its prefix cache all the same (1.9.1, H7: a broken chunk's blocks of an ended request)",
      d.m.mode == duomode.HOME and s.resets == [True])

for name, how in (("raises", "raise"), ("says it could not", "false")):
    d, ls, vs = engine()
    s = Sched(["r"])
    s.fail = how
    d.epoch(1, 10)
    run(d, 3)
    ls.status[0] += 1
    try:
        d.watch(s)
        stopped = None
    except RuntimeError as ex:
        stopped = str(ex)
    check(f"a prefix cache that cannot be reset ({name}) stops the engine (1.9.1, H7)",
          stopped is not None and "could not be reset" in stopped and d.m.mode == duomode.HOME, stopped)

d, ls, vs = engine()
s = Sched([])
d.epoch(1, 10)
run(d, 3)
d.epoch(2, 70)
d.watch(s)
run(d)
check("a new epoch from inside the lockstep", d.m.mode == duomode.LOCK and d.m.epoch == 2 and d.m.seq == 71 and
      ls.seq.v == 70)

d, ls, vs = engine(hold=60000)
check("the warm-up's bound from the start", ls.status[10] == 60000)
d.epoch(1, 10)
run(d, 5)
check("... kept past the epoch's first forwards", ls.status[10] == 60000)
d.grace(0)
run(d)
check("... until POST /grace", ls.status[10] == 0 and d.state()["warm_ms"] == 0)
# the status words split: counted in the lockstep, or after this station left it (its receives in flight then give up
# and read stale slots: LC3e's A after the kill, 93 owner tables unlike; expected, never a fault)
d, ls, vs = engine()                                     # (3 timeouts and 5 inputs before serving: in neither)
s = Sched(["r"])
d.epoch(1, 10)
run(d, 3)
ls.status[4] += 2                                        # sends that waited, in the lockstep
ls.status[0] += 1                                        # the receive that gave up: the departure's own cause
d.watch(s)
ls.status[0] += 2                                        # after leaving: more receives give up,
ls.status[2] += 93                                       # and the stale slots' owner tables are unlike
t = d.state()["tally"]
check("the words in the lockstep and after leaving it apart", t == {"lockstep": [1, 0, 0, 0, 2],
                                                                     "after_leaving": [2, 0, 93, 0, 0]}, f"({t})")
d.epoch(2, 50)
run(d)
ls.status[4] += 1
t = d.state()["tally"]
check("... and the next epoch's add to the lockstep's", t == {"lockstep": [1, 0, 0, 0, 3],
                                                              "after_leaving": [2, 0, 93, 0, 0]}, f"({t})")

# K31_DUO_FAILOVER_KEEP=N: a lost station keeps the prefix cache less each running request's last N blocks per group;
# inputs that differ (and the sampling head's failure) still reset everything; anything odd falls back to the reset
class Km:
    def __init__(self, blocks):
        self.blocks, self.evicted = blocks, []

    def get_block_ids(self, rid):
        return self.blocks[rid]

    def evict_blocks(self, ids):
        self.evicted.append(set(ids))


class KSched(Sched):
    def __init__(self, running, blocks):
        super().__init__([type("R", (), {"request_id": r})() for r in running])
        self.kv_cache_manager, self.preempted, self.prev_step_scheduled_req_ids = Km(blocks), [], {"x"}

    def _preempt_request(self, req, ts, drop_stale_output=False):
        self.preempted.append((req.request_id, drop_stale_output))


blocks = {"a": ([1, 2, 3, 4, 5], [0, 0, 0, 6, 7, 8]), "b": ([9, 10], [0, 11])}
for name, word, keep in (("a receive that gave up", 0, True), ("a send that gave up", 3, True),
                         ("inputs that differ", 1, False), ("plan words that differ (2.0)", 2, False)):
    duomode.KEEP = 3
    d, ls, vs = engine()
    s = KSched(["a", "b"], blocks)
    d.epoch(1, 10)
    run(d, 5)
    ls.status[word] += 1
    d.watch(s)
    if keep:
        check(f"K31_DUO_FAILOVER_KEEP=3, {name}: HOME, the cache kept less the last 3 blocks of each running request in "
              "every group, both preempted (newest first, stale output dropped), no reset",
              d.m.mode == duomode.HOME and s.resets == [] and s.kv_cache_manager.evicted == [{3, 4, 5, 6, 7, 8, 9, 10, 11}]
              and s.preempted == [("b", True), ("a", True)] and s.running == [] and not s.prev_step_scheduled_req_ids,
              f"({s.kv_cache_manager.evicted}, {s.preempted}, {s.resets})")
    else:
        check(f"K31_DUO_FAILOVER_KEEP=3, {name}: the whole cache reset as before", d.m.mode == duomode.HOME
              and s.resets == [True] and s.kv_cache_manager.evicted == [] and s.preempted == [], f"({s.resets})")
d, ls, vs = engine()
s = KSched(["a"], blocks)
d.epoch(1, 10)
run(d, 2)
d.m.want_home = True
d.watch(s)
check("K31_DUO_FAILOVER_KEEP=3, the front's word that the other station is gone: kept", s.resets == []
      and s.preempted == [("a", True)])
d, ls, vs = engine()
s = KSched(["a"], blocks)
s.kv_cache_manager.get_block_ids = None                   # (something odd: the full reset)
d.epoch(1, 10)
run(d, 2)
ls.status[0] += 1
d.watch(s)
check("K31_DUO_FAILOVER_KEEP=3 that fails: the whole cache reset instead", s.resets == [True] and d.m.mode == duomode.HOME)
d, ls, vs = engine()
s = KSched(["a"], blocks)
d.epoch(1, 10)
run(d, 2)
d.m.want_epoch = (2, 50)
d.watch(s)
check("K31_DUO_FAILOVER_KEEP=3, a new epoch asked inside the lockstep: the whole cache reset (not a lost station)",
      s.resets == [True])
duomode.KEEP = 0

# vsplit CudaWire slot parity (vs.wire.n): a station that left LOCK one exchange ahead of its peer must not start the
# next epoch on the opposite slot parity; stub wires without .n stay unaffected
a, lsa, vsa = engine()
b, lsb, vsb = engine()
sa, sb = Sched(["r"]), Sched(["r"])
vsa.wire.n = {240: 0, 241: 0, 242: 0, 243: 0, 251: 0, 252: 0}
vsb.wire.n = {240: 0, 241: 0, 242: 0, 243: 0, 251: 0, 252: 0}
a.epoch(1, 10)
b.epoch(1, 10)
run(a, 2)
run(b, 2)
vsa.wire.n.update({240: 853, 241: 7, 242: 1, 243: 3, 251: 5, 252: 5})
vsb.wire.n.update({240: 854, 241: 8, 242: 0, 243: 2, 251: 6, 252: 6})
lsa.status[0] += 1
lsb.status[0] += 1
a.watch(sa)
b.watch(sb)
check("mismatched vsplit slot parities after leaving LOCK",
      a.m.mode == duomode.HOME and b.m.mode == duomode.HOME and (vsa.wire.n[240] & 1) != (vsb.wire.n[240] & 1))
a.epoch(2, 50)
b.epoch(2, 50)
run(a)
run(b)
zero = {240: 0, 241: 0, 242: 0, 243: 0, 251: 0, 252: 0}
check("next epoch resets vs.wire.n to 0 on both stations",
      a.m.mode == duomode.LOCK and b.m.mode == duomode.LOCK and vsa.wire.n == zero and vsb.wire.n == zero,
      f"(A={vsa.wire.n}, B={vsb.wire.n})")
d, ls, vs = engine()
d.epoch(1, 10)
run(d)
check("a wire without .n is unaffected by epoch begin", d.m.mode == duomode.LOCK and not hasattr(vs.wire, "n"))

# ---- 1.9.1 (H7): the device drained before the reset (forward n + 1 still running: a stand-in for torch.cuda), and an
# engine whose reset failed stays stopped
import torch  # noqa: E402

order = []


class OSched(Sched):
    def reset_prefix_cache(self, reset_running_requests=False):
        order.append("reset")
        return super().reset_prefix_cache(reset_running_requests)


saved = (torch.cuda.is_available, torch.cuda.is_initialized, torch.cuda.synchronize)
torch.cuda.is_available, torch.cuda.is_initialized = (lambda: True), (lambda: True)
torch.cuda.synchronize = lambda *a, **k: order.append("drain")
try:
    d, ls, vs = engine()
    s = OSched(["r"])
    d.epoch(1, 10)
    run(d, 3)
    ls.status[0] += 1
    d.watch(s)
    check("failover with forward n + 1 still on the device: drained, then the reset (1.9.1, H7)",
          order == ["drain", "reset"] and d.drained == 1 and d.m.mode == duomode.HOME, str(order))
finally:
    torch.cuda.is_available, torch.cuda.is_initialized, torch.cuda.synchronize = saved

d, ls, vs = engine()
s = Sched(["r"])
s.fail = "false"
d.epoch(1, 10)
run(d, 3)
ls.status[0] += 1
try:
    d.watch(s)
except RuntimeError:
    pass
try:
    d.watch(Sched([]))
    again = None
except RuntimeError as ex:
    again = str(ex)
check("an engine whose reset failed raises at every later watch (fail closed for good; 1.9.1, H7)",
      again is not None and "could not be reset" in again and d.dead is not None, again)


# ---- 1.9.1 (H8): every in-flight output of the broken epoch dropped, also a request vLLM preempted itself (waiting, a stale
# share not in drop mode: update_from_output would append the broken forward's tokens)
class Req:
    def __init__(self, inflight, stale=0, drop=False, done=False):
        self.num_in_flight_tokens, self.num_stale_output_tokens, self.drop_stale_output, self.done = inflight, stale, drop, done

    def is_finished(self):
        return self.done


class RSched(Sched):
    def __init__(self, running, reqs):
        super().__init__(running)
        self.requests = reqs

    def reset_prefix_cache(self, reset_running_requests=False):   # (as vLLM's: the running ones in drop mode)
        for r in self.running:
            r.num_stale_output_tokens, r.drop_stale_output = r.num_in_flight_tokens, True
        return super().reset_prefix_cache(reset_running_requests)


run_r, kv_r, done_r, idle_r = Req(10), Req(5, 5, False), Req(3, 3, False, done=True), Req(0)
d, ls, vs = engine()
s = RSched([run_r], {"run": run_r, "kv": kv_r, "done": done_r, "idle": idle_r})
d.epoch(1, 10)
run(d, 3)
ls.status[0] += 1
d.watch(s)
check("failover: the running request's in-flight output dropped (vLLM's reset), and a request vLLM preempted itself "
      "too (1.9.1, H8)", run_r.drop_stale_output and run_r.num_stale_output_tokens == 10 and kv_r.drop_stale_output
      and kv_r.num_stale_output_tokens == 5, (vars(run_r), vars(kv_r)))
check("... a finished request and one with nothing in flight untouched", not done_r.drop_stale_output and
      not idle_r.drop_stale_output and idle_r.num_stale_output_tokens == 0)
check("... and drop_inflight counts the newly marked only", duomode.drop_inflight(s) == 0)

print("DUOMODE: ALL PASS" if not fails else f"DUOMODE: {fails} FAILED")
sys.exit(1 if fails else 0)
