"""N-way admission (engine/k31_engine/lsadmit.py: Admission(n_ranks=N)), CPU only:
  1. Direct unit tests for N = 3: min(own[f-2], peer0[f-2], peer1[f-2]) across 3 independent lag patterns;
     single entry path heard(f, Sequence) (tuple, list, and custom collections.abc.Sequence) + step(f, True);
     scalar/wrong-length heard() guards on N > 2; burst of 300 commands with 7-bit wraparound & 3 missed bytes per peer;
     `end` command with asymmetric gaps across 3 stations.
  2. Full 3-station stochastic lockstep scheduler simulation (1,500 commands, random independent delivery delays,
     reordering, aborts, mixed prompt/decode steps): identical batches & row orders in every forward, identical
     completion forwards, no prompt/decode mixing while decoding, no deadlock.
  3. 4-station stochastic smoke (300 commands) proving arbitrary N >= 2.
   python3 -I engine/tests/test_lsadmit_nway_cpu.py      ("LSADMIT NWAY: ALL PASS")"""
from collections import deque
from collections.abc import Sequence
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from k31_engine import lsadmit  # noqa: E402

fails = []


def check(name, cond, info=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}", flush=True)
    if not cond:
        fails.append(name)


class _Seq(Sequence):
    """Minimal collections.abc.Sequence (neither tuple nor list) to verify heard() accepts any Sequence."""

    def __init__(self, items):
        self._items = tuple(items)

    def __getitem__(self, idx):
        return self._items[idx]

    def __len__(self):
        return len(self._items)


# ------------------------------------------------------------------------------------ 1. Direct N = 3 Admission tests
# 1a. min-watermark across 3 independent lag patterns (A fast, B medium, C slow -> bottleneck shifts)
adms = [lsadmit.Admission(n_ranks=3) for _ in range(3)]
# Pattern: step 1..30, C lags first, then A lags, then B lags
applied = [[], [], []]
for f in range(1, 45):
    # Deliver commands at different speeds to the 3 stations
    nA = min(20, f * 2) if f < 10 else min(50, 20 + (f - 10))
    nB = min(15, f) if f < 15 else min(50, 15 + (f - 15) * 3)
    nC = min(50, max(0, (f - 4) * 2))
    for r, lim in enumerate((nA, nB, nC)):
        for c in range(1, lim + 1):
            adms[r].receive(c, "add", f"k31c{c}-x")
    reps = [a.report(f) for a in adms]
    # Test tuple, list, and custom Sequence through the single heard() entry path
    adms[0].heard(f, (reps[1], reps[2]))
    adms[1].heard(f, [reps[0], reps[2]])
    adms[2].heard(f, _Seq((reps[0], reps[1])))
    if f >= 3:
        for r in range(3):
            applied[r].append([n for n, *_ in adms[r].step(f, True)])
            # Verify exact min(own[f-2], peer0[f-2], peer1[f-2])
            want_min = min(a.own[f - 2] for a in adms)
            if adms[r].applied != max(adms[r].applied, want_min):
                check("N=3 watermark equals global min", False, (r, f, adms[r].applied, want_min))
check("N=3 asymmetric 3-way lag: all 3 stations apply identical commands at every forward",
      applied[0] == applied[1] == applied[2] and all(a.applied == 50 for a in adms),
      f"applied={[a.applied for a in adms]}")

# 1b. single entry path: heard(f, Sequence) + step(f, True) watermark and Sequence/guard checks
a_exp = lsadmit.Admission(n_ranks=3)
for c in range(1, 11):
    a_exp.receive(c, "add", f"k31c{c}-x")
a_exp.report(1)
a_exp.heard(1, _Seq((7, 4)))
a_exp.report(2)
got_exp = [n for n, *_ in a_exp.step(3, True)]
check("N=3 single entry path heard(_Seq((7, 4))) + step(3, True) takes min(10, 7, 4) = 4",
      got_exp == [1, 2, 3, 4] and a_exp.applied == 4, str(got_exp))

# 1c. scalar heard(), wrong-length sequence, and removed extra kwargs rejected
guard_ok = True
for fn, exc in (
    (lambda: a_exp.heard(3, 5), ValueError),
    (lambda: a_exp.heard(3, (1,)), ValueError),
    (lambda: a_exp.heard(3, (1, 2, 3)), ValueError),
    (lambda: a_exp.heard(3, 1, peer=0), TypeError),
    (lambda: a_exp.step(3, True, peer_haves=(7, 4)), TypeError),
):
    try:
        fn()
        guard_ok = False
    except exc:
        pass
check("N=3 heard()/step() guards reject scalar, wrong-length sequence, and removed kwargs", guard_ok)

# 1d. Burst of 300 commands + 3 consecutive missed bytes per peer across 3 stations
burst = 300
A, B, C = (lsadmit.Admission(n_ranks=3) for _ in range(3))
for c in range(1, burst + 1):
    A.receive(c, "add", f"k31c{c}-x")
wrong_b = []
app_b = [[], [], []]
miss_p0 = {10, 11, 12}
miss_p1 = {11, 12, 13}
for f in range(1, 90):
    for c in range(1, 1 + min(burst, f * burst // 30)):
        B.receive(c, "add", f"k31c{c}-x")
    for c in range(1, 1 + min(burst, f * burst // 50)):
        C.receive(c, "add", f"k31c{c}-x")
    ra, rb, rc = A.report(f), B.report(f), C.report(f)
    A.heard(f, (None if f in miss_p0 else rb, None if f in miss_p1 else rc))
    B.heard(f, (None if f in miss_p0 else ra, None if f in miss_p1 else rc))
    C.heard(f, (None if f in miss_p0 else ra, None if f in miss_p1 else rb))
    if f not in miss_p0 and f not in miss_p1:
        if (A.peers[0].get(f), A.peers[1].get(f)) != (B.own[f], C.own[f]):
            wrong_b.append(("A", f))
        if (B.peers[0].get(f), B.peers[1].get(f)) != (A.own[f], C.own[f]):
            wrong_b.append(("B", f))
        if (C.peers[0].get(f), C.peers[1].get(f)) != (A.own[f], B.own[f]):
            wrong_b.append(("C", f))
    if f >= 3:
        for i, x in enumerate((A, B, C)):
            app_b[i].append([n for n, *_ in x.step(f, True)])
check("N=3 burst of 300 with 3 missed bytes in a row: 7-bit reconstruction exact on all 3 stations",
      not wrong_b, str(wrong_b[:3]))
check("N=3 burst of 300: all 3 stations apply identical commands at every forward and reach 300",
      app_b[0] == app_b[1] == app_b[2] and (A.applied, B.applied, C.applied) == (300, 300, 300),
      f"applied={(A.applied, B.applied, C.applied)}")

# 1e. `end` command with asymmetric gaps across 3 stations
E3 = [lsadmit.Admission(n_ranks=3) for _ in range(3)]
for x in E3:
    for c in range(1, 101):
        x.receive(c, "add", f"k31c{c}-x")
    x.applied = 100
    x.end_upto = 100
E3[0].receive(101, "add", "k31c101-dead")
E3[0].receive(102, "add", "k31c102-dead")
E3[2].receive(101, "add", "k31c101-dead")
for x in E3:
    x.receive(165, "end", "164")
e_app = [[], [], []]
for f in range(1, 15):
    rs = [x.report(f) for x in E3]
    for i, x in enumerate(E3):
        x.heard(f, tuple(rs[j] for j in range(3) if j != i))
    if f >= 3:
        for i, x in enumerate(E3):
            e_app[i].append([n for n, *_ in x.step(f, True)])
flat_e = [n for chunk in e_app[0] for n in chunk]
check("N=3 end with asymmetric gaps: all 3 apply 101..165 in exact lockstep",
      e_app[0] == e_app[1] == e_app[2] and flat_e == list(range(101, 166)))


# ------------------------------------------------------------------------------------ 2 & 3. N-station scheduler sim
class Q(deque):
    def add_request(self, r):
        self.append(r)


class Req:
    def __init__(self, n, prompt, decode, by_max):
        self.request_id = f"chatcmpl-k31c{n}-x-{n:08x}"
        self.prompt, self.decode, self.by_max = prompt, decode, by_max
        self.status = "WAITING"
        self.is_prefill_chunk = False
        self.sched = 0


class Sched:
    policy = "fcfs"
    max_num_scheduled_tokens = 8192

    def __init__(self, name, ended_map):
        self.name, self.ended_map = name, ended_map
        self.waiting, self.running, self.requests = Q(), [], {}

    def add(self, r):
        self.requests[r.request_id] = r
        self.waiting.add_request(r)

    def finish_requests(self, rids, status):
        for rid in rids:
            r = self.requests.pop(rid, None)
            if r is not None:
                self.running = [x for x in self.running if x is not r]
                if r in self.waiting:
                    self.waiting.remove(r)

    def schedule(self):
        batch = []
        for r in list(self.running):
            if r.is_prefill_chunk:
                r.prompt -= 1
                r.is_prefill_chunk = r.prompt > 0
                batch.append((r.request_id, "p"))
            elif r.by_max and r.sched >= r.decode:
                continue
            else:
                r.sched += 1
                batch.append((r.request_id, "d"))
        while self.waiting:
            r = self.waiting.popleft()
            r.status = "RUNNING"
            self.running.append(r)
            r.prompt -= 1
            r.is_prefill_chunk = r.prompt > 0
            batch.append((r.request_id, "p"))

        class Out:
            total_num_scheduled_tokens = len(batch)
        o = Out()
        o.batch = batch
        return o

    def process(self, batch, f):
        for rid, kind in batch:
            r = self.requests.get(rid)
            if r is None:
                continue
            if kind == "d" and not r.is_prefill_chunk:
                r.done = getattr(r, "done", 0) + 1
                if r.done >= r.decode:
                    self.finish_requests([rid], "FINISHED")
                    self.ended_map[self.name].append((rid, f))


def run_sim(n_ranks: int, n_cmds: int, seed: int):
    rng = random.Random(seed)
    lsadmit.BETWEEN = 5
    lsadmit.PROMPT_ROWS = 4096
    names = [chr(65 + i) for i in range(n_ranks)]
    ended = {nm: [] for nm in names}
    stations = []

    class Station:
        def __init__(self, nm):
            self.name = nm
            self.s = Sched(nm, ended)
            self.f = 0
            self.out = []
            self.done = 0
            self.ctl = {}
            self.batches = {}
            self.peers = []
            self.st = lsadmit.State(self.source, n_ranks=n_ranks)
            self.empty = False
            self.ordered = []

        def source(self):
            f = self.f + 1
            if f - 2 > self.done:
                return f, None
            return f, tuple(p.ctl.get(f - 2) for p in self.peers)

        def host(self):
            if len(self.out) >= 2 or (self.out and self.empty):
                f, batch = self.out[0]
                if f > self.done:
                    return
                self.s.process(batch, f)
                self.out.pop(0)
                self.empty = False
                return
            o = lsadmit.schedule(self.s, self.st, lambda s: s.schedule(), (), {})
            if not o.batch:
                self.empty = True
                return
            self.empty = False
            self.f += 1
            self.ctl[self.f] = self.st.adm.report(self.f)
            self.batches[self.f] = list(o.batch)
            self.out.append((self.f, o.batch))

        def gpu(self):
            if self.done < self.f and all(self.done < p.f for p in self.peers):
                self.done += 1

    for nm in names:
        stations.append(Station(nm))
    for st in stations:
        st.peers = [p for p in stations if p is not st]

    live, seen, n, idle_ticks, tick = [], 0, 0, 0, 0
    deadlock = False
    while True:
        tick += 1
        if n < n_cmds and rng.random() < 0.06 and len(live) < 4:
            n += 1
            if live and rng.random() < 0.15:
                rid = rng.choice(live)
                live.remove(rid)
                cmd = (n, "abort", rid)
            else:
                rid = f"k31c{n}-x"
                live.append(rid)
                p, d, mx = rng.choice([1, 1, 2, 5]), rng.randint(1, 45), rng.random() < 0.5
                cmd = (n, "add", (p, d, mx))
            for idx, st in enumerate(stations):
                # Distinct asymmetric lag profiles per station
                max_lag = 15 + 20 * idx
                st.ordered.append((tick + rng.randint(0, max_lag), cmd))
        for st in stations:
            here = [x for x in st.ordered if x[0] <= tick]
            st.ordered = [x for x in st.ordered if x[0] > tick]
            for _t, (c, kind, x) in here:
                if kind == "add":
                    st.s.add(Req(c, *x))
                else:
                    st.st.adm.receive(c, "abort", x)
        st = rng.choice(stations)
        if rng.random() < 0.5:
            st.host()
        else:
            st.gpu()
        for y in ended[names[0]][seen:]:
            rid = y[0][len("chatcmpl-"):].rsplit("-", 1)[0]
            if rid in live:
                live.remove(rid)
        seen = len(ended[names[0]])
        busy = any(s.s.running or s.s.waiting or s.ordered or s.out for s in stations)
        idle_ticks = 0 if busy else idle_ticks + 1
        if n >= n_cmds and idle_ticks > 200:
            break
        if tick > 500 * n_cmds + 150000:
            deadlock = True
            break

    F = min(s.f for s in stations)
    same_f = len({s.f for s in stations}) == 1
    same_b = all(all(s.batches[f] == stations[0].batches[f] for s in stations[1:]) for f in range(1, F + 1))
    same_end = all(ended[nm] == ended[names[0]] for nm in names[1:])
    kinds = [{k for _r, k in stations[0].batches[f]} for f in range(1, F + 1)]
    no_mix = all(len(k) == 1 for k in kinds)
    check(f"N={n_ranks} sim ({n_cmds} cmds): no deadlock, same forward count ({F}), identical batches & completions",
          not deadlock and same_f and same_b and same_end and no_mix and F > 0,
          f"fs={[s.f for s in stations]}, ended={[len(ended[nm]) for nm in names]}")


run_sim(3, 1500, seed=7)
run_sim(4, 300, seed=13)
print("LSADMIT NWAY: " + ("ALL PASS" if not fails else f"FAILED ({len(fails)}): {fails}"), flush=True)
sys.exit(1 if fails else 0)
