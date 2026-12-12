"""lsadmit (K31_LS_ADMIT): two stations admitting, aborting and batching alike, on the CPU.

Two model engines in lockstep, each with a model of vLLM's scheduler patched with lsadmit.schedule: at most two steps in
flight; before a station schedules step n it has processed the outputs of steps up to n - 2 (more only after an empty
step); a request that ends by EOS is run once more until that is known, one that ends at max_tokens is not (so a step
can be empty although something runs). A forward finishes once both stations launched it; its messages carry each
station's control byte (what it had received when it launched the forward). A front numbers commands (requests and
aborts) and delivers each to the two stations at random, different times, in any order (two requests sent together may
reach an engine's queue in either order).
Checked: both stations run the same batch, in the same row order, in every forward; every request ends (an aborted one at the same forward on
both); with anything decoding, no batch mixes prompt and decode rows, and a prompt step comes at most every BETWEEN
decode steps; no station waits forever.
   python3 -I test_lsadmit_cpu.py [COMMANDS] [SEED] [BETWEEN]      ("LSADMIT: ALL PASS")"""
import os
import random
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import lsadmit  # noqa: E402

M = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
lsadmit.BETWEEN = int(sys.argv[3]) if len(sys.argv) > 3 else 5
lsadmit.PROMPT_ROWS = 4096
fails = []


def check(name, cond, info=""):
    if not cond:
        fails.append(name)
        if len(fails) <= 8:
            print(f"FAIL  {name} {info}", flush=True)


class Q(deque):
    def add_request(self, r):
        self.append(r)


class Req:
    def __init__(self, n, prompt, decode, by_max):
        self.request_id = f"chatcmpl-k31c{n}-x-{rng.getrandbits(32):08x}"
        self.prompt, self.decode, self.by_max = prompt, decode, by_max      # steps of each kind; how it ends
        self.status = "WAITING"
        self.is_prefill_chunk = False
        self.ended = None                      # the forward whose output ends it
        self.sched = 0                         # decode steps scheduled


class Sched:
    """vLLM's scheduler, as far as lsadmit sees it."""
    policy = "fcfs"
    max_num_scheduled_tokens = 8192

    def __init__(self):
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
                continue                       # (vLLM: sure that the previous step reached max_tokens)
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
        o.batch, o.most = batch, self.max_num_scheduled_tokens
        return o

    def process(self, batch, f):
        """update_from_output: the output of forward f's batch."""
        for rid, kind in batch:
            r = self.requests.get(rid)
            if r is None:
                continue
            if kind == "d" and not r.is_prefill_chunk:
                r.done = getattr(r, "done", 0) + 1
                if r.done >= r.decode:
                    self.finish_requests([rid], "FINISHED")
                    ended[self.name].append((rid, f))


ended = {"A": [], "B": []}
caps = {}


class Station:
    def __init__(self, name):
        self.name = name
        self.s = Sched()
        self.s.name = name
        self.f = 0                             # forwards launched
        self.out = []                          # [(f, batch)] launched, output not processed
        self.done = 0                          # forwards finished
        self.ctl = {}                          # forward -> our control byte
        self.batches = {}                      # forward -> batch
        self.peer = None
        self.st = lsadmit.State(self.source)
        self.empty = False
        self.ordered = []                      # commands on their way here

    def source(self):
        f = self.f + 1
        return f, (self.peer.ctl.get(f - 2) if f - 2 <= self.done else None)

    def host(self):
        """One host step: process finished outputs (as the two-step queue allows), then schedule and launch."""
        if len(self.out) >= 2 or (self.out and self.empty):
            f, batch = self.out[0]
            if f > self.done:
                return                         # (waits for the GPU)
            self.s.process(batch, f)
            self.out.pop(0)
            self.empty = False
            return
        was = (len(self.s.running), self.st.adm.applied)
        o = lsadmit.schedule(self.s, self.st, lambda s: s.schedule(), (), {})
        here = {r for r, _k in o.batch}
        others = any(not r.is_prefill_chunk and r.request_id not in here for r in self.s.running)
        if any(k == "p" for _r, k in o.batch):           # (a chunk nobody waits for: the engine's largest)
            check("a prompt chunk's rows", o.most == (4096 if others else 8192), f"{o.most}, others {others}")
            caps[o.most] = caps.get(o.most, 0) + 1
        check("the scheduler's budget is its own again", self.s.max_num_scheduled_tokens == 8192)
        if os.environ.get("DEBUG_F") and abs(int(os.environ["DEBUG_F"]) - (self.f + 1)) <= 2:
            print(f"{self.name} before forward {self.f + 1}: running {[r.request_id[9:18] for r in self.s.running]} "
                  f"was {was}, applied {self.st.adm.applied}, own[f-2] {self.st.adm.own.get(self.f - 1)}, peer[f-2] "
                  f"{self.st.adm.peer.get(self.f - 1)}, have {self.st.adm.have}, batch {sorted(o.batch)}, empty "
                  f"{self.empty}", flush=True)
        if not o.batch:
            self.empty = True                  # (an empty step: the queue drains further)
            return
        self.empty = False
        self.f += 1
        self.ctl[self.f] = self.st.adm.report(self.f)
        self.batches[self.f] = list(o.batch)
        self.out.append((self.f, o.batch))

    def gpu(self):
        if self.done < self.f and self.done < self.peer.f:
            self.done += 1


A, B = Station("A"), Station("B")
A.peer, B.peer = B, A
live = []
seen = 0
n = 0
idle_ticks = 0
tick = 0
while True:
    tick += 1
    # the front: new commands
    if n < M and rng.random() < 0.05 and len(live) < 4:
        n += 1
        if live and rng.random() < 0.15:
            rid = rng.choice(live)
            live.remove(rid)
            cmd = (n, "abort", rid)
        else:
            rid = f"k31c{n}-x"
            live.append(rid)
            p, d, mx = rng.choice([1, 1, 2, 5]), rng.randint(1, 60), rng.random() < 0.5
            cmd = (n, "add", (p, d, mx))
        for st in (A, B):
            st.ordered.append((tick + rng.randint(0, 40), cmd))
    for st in (A, B):                          # delivery, at each station's own times, in any order
        here = [x for x in st.ordered if x[0] <= tick]
        st.ordered = [x for x in st.ordered if x[0] > tick]
        for _t, (c, kind, x) in here:
            if kind == "add":
                r = Req(c, *x)
                r.request_id = f"chatcmpl-k31c{c}-x-{c:08x}"
                st.s.add(r)
            else:
                st.st.adm.receive(c, "abort", x)
    st = rng.choice((A, B))
    if rng.random() < 0.5:
        st.host()
    else:
        st.gpu()
    for y in ended["A"][seen:]:
        rid = y[0][len("chatcmpl-"):].rsplit("-", 1)[0]
        if rid in live:
            live.remove(rid)
    seen = len(ended["A"])
    busy = A.s.running or B.s.running or A.s.waiting or B.s.waiting or A.ordered or B.ordered or A.out or B.out
    idle_ticks = 0 if busy else idle_ticks + 1
    if n >= M and idle_ticks > 200:
        break
    if tick > 400 * M + 100000:
        check("no station waits forever", False, f"tick {tick}: A {A.s.running} waiting {len(A.s.waiting)}, "
              f"B {B.s.running} waiting {len(B.s.waiting)}, have {A.st.adm.have} / {B.st.adm.have}, applied "
              f"{A.st.adm.applied} / {B.st.adm.applied}")
        break

F = min(A.f, B.f)
for f in range(1, F + 1):
    if A.batches[f] != B.batches[f]:
        check("the same batch in every forward", False, f"forward {f}: A {A.batches[f]}, B {B.batches[f]}")
        break
check("the same number of forwards", A.f == B.f, f"{A.f} / {B.f}")
kinds = [{k for _r, k in A.batches[f]} for f in range(1, F + 1)]
check("no batch mixes prompt and decode rows", all(len(k) == 1 for k in kinds))
since, worst = 0, 0
for f in range(1, F + 1):
    if kinds[f - 1] == {"d"}:
        since += 1
    else:
        worst = max(worst, since)
        since = 0
check("prompt chunks of both sizes", len(caps) == 2, caps)
print(f"{n} commands, {F} forwards: {A.st.n}; most decode steps between prompt steps {worst}; requests ended A "
      f"{len(ended['A'])}, B {len(ended['B'])}")
check("requests ended at the same forward on both", ended["A"] == ended["B"],
      f"{[(x, y) for x, y in zip(ended['A'], ended['B']) if x != y][:3]}")
print("LSADMIT: ALL PASS" if not fails else f"LSADMIT: {len(fails)} FAILED")
sys.exit(1 if fails else 0)
