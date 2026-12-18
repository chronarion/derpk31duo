"""K31_DRAFTS_HIST (rows by confidence, stage 1; k31_engine/drafts.py, docs/rows-confidence.md) without vLLM: a scheduler
fed a step's outcome two steps late, as vLLM's async scheduling feeds it, gives a one-conversation request 8 rows exactly
after two full steps in a row (t-2, t-3) and has the drafter draft 7, trimmed back to 4, when only t-3 was full; the
rule's arithmetic in tools/rows/rowsreplay.py (histV1) is the same; the switch off, unset, at two conversations, for an
agent request outside reasoning, and with no sampled tokens in the runner's output; two stations fed alike take the same
rows, fed one step apart they part.
   python3 engine/tests/test_drafts_hist_cpu.py     ("DRAFTS HIST: ALL PASS")"""
import os
import sys
import types

os.environ["K31_DRAFTS_BY"] = "7,3,4,3,2,2,2,2"
os.environ["K31_FLAGS_FILE"] = "/nonexistent"
os.environ.pop("K31_DRAFTS_HIST", None)
os.environ.pop("K31_DRAFTS_HIST_MIN", None)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import drafts, flags, toolmark  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}{f' ({detail})' if detail and not cond else ''}", flush=True)


OPEN, CLOSE = list(drafts.THINK_OPEN), list(drafts.THINK_CLOSE)


class Req:
    def __init__(self, rid, prompt, out=()):
        self.request_id, self.prompt_token_ids, self.output_token_ids = rid, list(prompt), list(out)
        self.spec_token_ids, self.is_prefill_chunk = [-1] * 4, False


def make_sched_class():
    class Sched:
        def __init__(self):
            self.dynamic_sd_lookup, self.num_spec_tokens, self.running, self.requests = [0, 7, 7, 7], 7, [], {}
            self.updates = 0

        def schedule(self):
            return [len(r.spec_token_ids) for r in self.running], list(self.dynamic_sd_lookup)

        def update_from_output(self, scheduler_output, model_runner_output):
            self.updates += 1
            return {}
    return Sched


def output(reqs_steps):
    """A finished step's (scheduler output, runner output): [(request id, drafts verified, kept)]."""
    so = types.SimpleNamespace(scheduled_spec_decode_tokens={rid: [-1] * d for rid, d, _ in reqs_steps})
    mro = types.SimpleNamespace(req_id_to_index={rid: i for i, (rid, _, _) in enumerate(reqs_steps)},
                                sampled_token_ids=[[5] * (k + 1) for _, _, k in reqs_steps])
    return so, mro


def run(s, req, conf, lag=2, mid=False):
    """Steps of one conversation through a patched scheduler under async scheduling: step u's outcome reaches the
    scheduler before schedule(u + lag). conf[u]: True keeps every draft of step u; False keeps one (mid: True keeps 5 of
    7 at 8 rows, every draft at 5). Returns [(rows verified, drafts the drafter made for the next step, trimmed?)]."""
    s.running, s.requests[req.request_id] = [req], req
    req.spec_token_ids = [-1] * 4
    out, done = [], []
    for u in range(len(conf)):
        if u >= lag:
            v = done[u - lag]
            s.update_from_output(*output([(req.request_id, v[0], v[1])]))
        have = len(req.spec_token_ids)
        counts, look = s.schedule()
        rows = 1 + counts[0]
        if conf[u]:
            kept = 5 if (mid and rows == 8) else rows - 1
        else:
            kept = 1
        done.append((rows - 1, kept))
        out.append((rows, look[1], counts[0] < have))
        req.spec_token_ids = [-1] * look[1]               # (vLLM: the next step's drafts, as many as the lookup asked)
    return out


def rule_v1(conf, mid=False, hmin=0):
    """tools/rows/rowsreplay.py's histV1 on the same outcomes: 8 rows when t-2 and t-3 were full; the drafter at 7 when
    t-2 (at schedule(t)) was full; full = every draft (hmin 0) or at least min(drafts, hmin)."""
    rows, full = [], []
    for u in range(len(conf)):
        f2 = full[u - 2] if u >= 2 else False
        f3 = full[u - 3] if u >= 3 else False
        r = 8 if (f2 and f3) else 5
        rows.append((r, 7 if f2 else 4))
        d = r - 1
        kept = (5 if (mid and r == 8) else d) if conf[u] else 1
        full.append(kept >= (d if hmin <= 0 else min(d, hmin)))
    return rows


drafts.PLAIN, drafts.SEG = 4, True                 # (the duo profile's copy build: one chat conversation at 4)
chat = Req("c1", [1, 2, 3] + OPEN)
check("the history's switch unset: nothing installed", not drafts.HIST_SET)
S0 = make_sched_class()
drafts.patch(types.SimpleNamespace(Scheduler=S0))
s0 = S0()
r0 = run(s0, chat, [True] * 12)
check("... a chat conversation keeps 5 rows however full its steps (today's rows)", all(x[0] == 5 and x[1] == 4 for x in r0))
check("... and the scheduler's output is not read", s0.updates == 10 and not hasattr(chat, "_k31_hist"))

# (PLAIN and SEG as above)
drafts.HIST_SET, drafts.HIST = True, 1
S1 = make_sched_class()
drafts.patch(types.SimpleNamespace(Scheduler=S1))
conf = [True, True, True, True, False, True, True, True, True, True, False, False, True, True, True, True, True, True]
s1 = S1()
c2 = Req("c2", [1, 2, 3] + OPEN)
got = run(s1, c2, conf)
want = rule_v1(conf)
check("K31_DRAFTS_HIST=1: 8 rows after two full steps (t-2, t-3), the drafter at 7 after one (t-2), as rowsreplay's histV1",
      [(x[0], x[1]) for x in got] == want, f"{[(x[0], x[1]) for x in got]} against {want}")
check("... the first 8-row step is step 3 (steps 0 and 1 full, seen at schedules 2 and 3)", got[3][0] == 8 and
      all(x[0] == 5 for x in got[:3]))
check("... a step after one that was not full is trimmed back to 5 rows (the drafter drafted 7)",
      any(x[2] and x[0] == 5 for x in got))
trims = sum(1 for x in got if x[2])
want_trims = sum(1 for u in range(1, len(want)) if want[u - 1][1] == 7 and want[u][0] == 5)
check(f"... trimmed steps as the replay's (the drafter at 7, the step at 5 rows): {trims}", trims == want_trims and
      drafts._HS["trimmed"] >= trims)
check("... the one-conversation steps are counted by rows and the step before",
      drafts._HS["n"] == len(conf) - 2 and any(k[0] == 8 for k in drafts._HS["kept"]), drafts.hist_line())
line = drafts.hist_line()
check("... and the log line says so", "8 rows after a full step" in line and "5 rows after a not full step" in line and
      "steps trimmed" in line, line)
# the replay that priced the rule (tools/rows/rowsreplay.py, window ROWS1) on the same outcomes: the same 8-row steps
# and the same drafting steps at 7 (its fullness drawn from chances of 0 or 1)
try:
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "rows"))
    import rowsreplay as RR
except ImportError as ex:
    check(f"the replay's histV1 (not imported: {ex})", False)
else:
    n = len(conf)
    cv = np.array([1.0 if c else 0.0 for c in conf])
    pr = {"E5_bv": np.full(n, 2.0), "E8_bv": np.full(n, 3.0), "S5_bv": np.repeat(cv[:, None], 4, 1),
          "S8_bv": np.repeat(cv[:, None], 7, 1)}
    v = RR.replay(None, pr, {g: g for g in range(n)}, {0: [(u, u) for u in range(n)]}, "histV1", F="all", reps=2)
    n8 = sum(1 for x in got if x[0] == 8)
    nd7 = sum(1 for x in got[:-1] if x[1] == 7)             # (the drafter's count in step u is step u + 1's)
    check(f"... the replay's histV1 makes the same 8-row steps ({n8}) and drafting steps at 7 ({nd7})",
          abs(v[1] * n - n8) < 1e-9 and abs(v[2] * n - nd7) < 1e-9, f"replay {v[1] * n:.0f} / {v[2] * n:.0f}")

# full = every draft: an 8-row step that keeps 5 of 7 ends the stretch; K31_DRAFTS_HIST_MIN=4 keeps it
s2 = S1()
c3 = Req("c3", [1, 2, 3] + OPEN)
conf2 = [True] * 14
got = run(s2, c3, conf2, mid=True)
check("an 8-row step keeping 5 of 7 is not full: the stretch ends, 8 rows again after two full 5-row steps",
      [(x[0], x[1]) for x in got] == rule_v1(conf2, mid=True) and [x[0] for x in got].count(8) < 8,
      f"{[x[0] for x in got]}")
flags._over["K31_DRAFTS_HIST_MIN"] = "4"
s3 = S1()
c4 = Req("c4", [1, 2, 3] + OPEN)
got = run(s3, c4, conf2, mid=True)
check("K31_DRAFTS_HIST_MIN=4 (the runtime flag): 5 of 7 kept is full, the stretch goes on",
      [(x[0], x[1]) for x in got] == rule_v1(conf2, mid=True, hmin=4) and all(x[0] == 8 for x in got[3:]),
      f"{[x[0] for x in got]}")
flags._over.clear()

# the runtime flag off: today's rows
flags._over["K31_DRAFTS_HIST"] = "0"
s4 = S1()
c5 = Req("c5", [1, 2, 3] + OPEN)
got = run(s4, c5, [True] * 10)
check("the runtime flag K31_DRAFTS_HIST=0: 5 rows, the drafter at 4 (the history still read)",
      all(x[0] == 5 and x[1] == 4 for x in got) and hasattr(c5, "_k31_hist"))
flags._over.clear()

# an agent request: 7 outside reasoning whatever its history; inside reasoning (SEG) the rule as for chat
ag = Req("a1", [1, 2] + list(toolmark.MARK) + [5] + OPEN, out=[11, 12] + CLOSE + [13])
s5 = S1()
got = run(s5, ag, [False] * 8)
check("an agent request outside reasoning keeps the table's 7 (8 rows) however its steps go",
      all(x[1] == 7 for x in got) and all(x[0] == 8 for x in got[1:]))
ar = Req("a2", [1, 2] + list(toolmark.MARK) + [5] + OPEN, out=[11, 12])
s6 = S1()
got = run(s6, ar, conf)
check("... one inside its think block: the history rule, as for chat", [(x[0], x[1]) for x in got] == rule_v1(conf))

# two conversations: the table's count; their steps are no history for one conversation later
s7 = S1()
x1, x2 = Req("m1", [1, 2] + OPEN), Req("m2", [1, 3] + OPEN)
s7.running, s7.requests = [x1, x2], {"m1": x1, "m2": x2}
x1.spec_token_ids = x2.spec_token_ids = [-1] * 3
for _ in range(3):
    s7.update_from_output(*output([("m1", 3, 3), ("m2", 3, 3)]))
    counts, look = s7.schedule()
check("two conversations: the table's 3 drafts each, and their full steps leave no history for one",
      counts == [3, 3] and look[2] == 3 and not drafts.last_full(x1) and x1._k31_hist == [3, 3, False, False])
s7.running = [x1]
x1.spec_token_ids = [-1] * 3
counts, look = s7.schedule()
check("... back at one conversation: 4 drafts until its own full step", look[1] == 4)

# no sampled tokens in the runner's output: off, with one warning, and today's rows
drafts._HS["off"] = ""
s8 = S1()
c6 = Req("c6", [1, 2, 3] + OPEN)
s8.running, s8.requests = [c6], {"c6": c6}
s8.update_from_output(types.SimpleNamespace(scheduled_spec_decode_tokens={"c6": [-1] * 4}), types.SimpleNamespace())
check("a runner's output without sampled tokens: the rule turns itself off", drafts._HS["off"] != "" and not drafts.hist())
c6._k31_hist = [4, 4, True, True]
counts, look = s8.schedule()
check("... and one conversation drafts as without it", look[1] == 4)
drafts._HS["off"] = ""

# a step's kept drafts from the runner's tokens: kept + 1 tokens a request, a placeholder (-1) not counted
so = types.SimpleNamespace(scheduled_spec_decode_tokens={"p": [-1] * 4, "q": [-1] * 7})
mro = types.SimpleNamespace(req_id_to_index={"p": 0, "q": 1}, sampled_token_ids=[[5, 6, -1, -1, -1], [1, 2, 3, 4, 5, 6, 7, 8]])
check("the outcome: kept = tokens - 1 (placeholders not counted), two requests in the step", drafts._outcome(so, mro) ==
      ({"p": (4, 1), "q": (7, 7)}, 2))

# two stations: fed the same outcomes at the same schedules they take the same rows; one step apart, they part
SA, SB = S1(), S1()
ca, cb = Req("x", [1, 2, 3] + OPEN), Req("x", [1, 2, 3] + OPEN)
ra, rb = run(SA, ca, conf), run(SB, cb, conf)
check("two stations fed alike: the same rows and drafter counts at every step", ra == rb)
SC = S1()
cc = Req("x", [1, 2, 3] + OPEN)
rc = run(SC, cc, conf, lag=3)
check("... a station that read its outputs a step later parts from them (the lockstep's input checks would see it)",
      [x[0] for x in rc] != [x[0] for x in ra])

# the history's decisions read only finished steps: the step's own drafts are never read
s9 = S1()
c7 = Req("c7", [1, 2, 3] + OPEN)
s9.running, s9.requests = [c7], {"c7": c7}
c7._k31_hist = [4, 4, True, True]
c7.spec_token_ids = [-1] * 7
k1 = s9.schedule()
c7.spec_token_ids = [123456] * 7
k2 = s9.schedule()
check("the count does not depend on the drafts' values (a step's rows are fixed before its draws)", k1 == k2 == ([7], [0, 7, 3, 4]))

# K31_DRAFTS_HIST=2 (no trim): the lookup asks for 7 after the last two seen steps were full (t-4, t-3 at schedule(t-1)),
# the trim never cuts it: 8 rows after t-4 and t-3 full, no drafting at 7 thrown away; rowsreplay's histV2
flags._over["K31_DRAFTS_HIST"] = "2"
s10 = S1()
c8 = Req("v2", [1, 2, 3] + OPEN)
got2 = run(s10, c8, conf)


def rule_v2(conf_):
    """rowsreplay's histV2: 8 rows when t-3 and t-4 were full (every draft kept: conf)."""
    rows = []
    for u in range(len(conf_)):
        rows.append(8 if (u >= 4 and conf_[u - 3] and conf_[u - 4]) else 5)
    return rows


check("K31_DRAFTS_HIST=2: 8 rows after t-4 and t-3 full, the drafter at 7 for those steps only, nothing trimmed",
      [x[0] for x in got2] == rule_v2(conf) and not any(x[2] for x in got2) and
      all((x[1] == 7) == (got2[u + 1][0] == 8) for u, x in enumerate(got2[:-1])), f"{[(x[0], x[1]) for x in got2]}")
try:
    import numpy as np
    import rowsreplay as RR
    n_ = len(conf)
    cv = np.array([1.0 if c else 0.0 for c in conf])
    pr = {"E5_bv": np.full(n_, 2.0), "E8_bv": np.full(n_, 3.0), "S5_bv": np.repeat(cv[:, None], 4, 1),
          "S8_bv": np.repeat(cv[:, None], 7, 1)}
    v = RR.replay(None, pr, {g: g for g in range(n_)}, {0: [(u, u) for u in range(n_)]}, "histV2", F="all", reps=2)
    n8 = sum(1 for x in got2 if x[0] == 8)
    check(f"... the replay's histV2 makes the same 8-row steps ({n8})", abs(v[1] * n_ - n8) < 1e-9 and abs(v[2] - v[1]) < 1e-9,
          f"replay {v[1] * n_:.0f}")
except ImportError as ex:
    check(f"the replay's histV2 (not imported: {ex})", False)
flags._over.clear()

# K31_DRAFTS_HIST_TAG (a window's parts): a new tag logs the counters so far under the old one and starts them again
logged = []
keep_log = drafts._LOG
drafts._LOG = logged.append
flags._over["K31_DRAFTS_HIST_TAG"] = "arm1"
sA = S1()
cA = Req("tagA", [1, 2, 3] + OPEN)
got = run(sA, cA, conf)
seg_n = drafts._HS["n"]
flags._over["K31_DRAFTS_HIST_TAG"] = "arm2"
sA.schedule()
check(f"a new tag logs the last part's counters ({seg_n} steps) and starts them again",
      seg_n == len(conf) - 2 and drafts._HS["n"] == 0 and drafts._HS["tag"] == "arm2" and
      any(x.startswith("K31_DRAFTS_HIST segment 'arm1': ") and f"{seg_n} one-conversation steps" in x for x in logged),
      f"{logged[-1:]}")
flags._over.clear()
drafts._LOG = keep_log
drafts.PLAIN, drafts.SEG, drafts.HIST_SET, drafts.HIST = 0, False, False, 0
print("DRAFTS HIST: " + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
