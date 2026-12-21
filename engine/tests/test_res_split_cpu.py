"""K31_RES_SPLIT, the split-phase planner (residency.py: _split_handoff, _split_decide, _split_commit, split_discard),
CPU only, on a stand-in residency holding what those methods read, and owner.Plan on synthetic integer scores:
  1. replay: the same recorded forwards (tokens, accepted counts, scores) through three forms of the decision tick:
     inline (today's statements of _tick_det's decision, repeated here), deferred (K31_RES_SPLIT=1: made at the next
     tick on the engine thread) and the helper (K31_RES_SPLIT_HELPER=1), with the scores' copies done early or late
     against the commit. Every logical plan step is the same, tick for tick: its tick, the credited tokens, the scores'
     fingerprint, the ordered decided swaps with universe and landing tick, the hash after it. The plan's hash after
     every tick's commit is the same; this station's queued swaps are the same, one tick later; the plan words published
     are the same values one tick later (S + 1); the counters end the same;
  2. the live check (K31_RES_SPLIT_CHECK=1): every decision stepped again on its copy, none differ; a copy made to
     differ is counted;
  3. failures: a decision whose copy fails fails its commit (helper and deferred alike), never an older result; a
     decision not committed is dropped by split_discard, and a dropped helper never steps a new plan;
  4. settings: K31_RES_SPLIT=2, K31_RES_SPLIT_HELPER=1 without K31_RES_SPLIT, and K31_RES_SPLIT=1 without K31_RES_PLAN
     or with P = 1 are refused at import (child processes);
  5. the engine's tick (its source): _tick_det commits before its landings, the plan's tick check, bookkeeping and the
     start of waiting swaps; hands off only decode decisions with the plan; keeps the inline step and the decision's rest
     (bank refills, band feed) out of a split decision; skips the early wait for them; holds the log line while a
     decision is out; start_serving and the mode switches drop a decision. (tests/test_res_split_served_cpu.py runs the
     engine's own tick, the band feed and the prompt sub-ticks under the served profile's settings.)
  python3 -I tests/test_res_split_cpu.py      (in the image, no GPU; "RES SPLIT CPU: ALL PASS")"""
import inspect
import os
import subprocess
import sys
import threading
import time

ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for _k, _v in (("K31_RES_DET", "3,3"), ("K31_RES_PLAN", "1"), ("K31_RES_SPLIT", "1"), ("K31_RES_SPLIT_HELPER", "0"),
               ("K31_RES_SPLIT_CHECK", "0"), ("K31_RES_PROMPT", "0"), ("K31_RES_PROMPT_NOW", "0"), ("K31_RES_TRACE", "0"),
               ("K31_RES_PLAN_TRACE", "0"), ("K31_RES_TICK_CHECK", "0"), ("K31_RES_SCORE_AGE", "1")):
    os.environ[_k] = _v                             # (the module's import-time settings)
sys.path.insert(0, ENGINE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from k31_engine import owner as O  # noqa: E402
from k31_engine import residency as R  # noqa: E402
from k31_engine import resmode as RM  # noqa: E402

torch.cuda.set_device = lambda d: None              # (the helper's initializer: no GPU here)
L, P, D, TICKS = 12, 3, 3, 240
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class RecPlan(O.Plan):
    """owner.Plan, each deciding step recorded: (tick, credited tokens, the scores' fingerprint, the ordered decided
    swaps (universe, layer, entrant, victim, landing tick), the hash after it). A deep copy records into its own list."""

    def step(self, ntok, scores=None, big=False, last=False):
        t = self.t
        out = super().step(ntok, scores, big=big, last=last)
        if scores is not None:
            self.rec.append((t, int(ntok), R._fingerprint(scores), [tuple(int(v) for v in x) for x in out["decided"]],
                             self.last_hash))
        return out


def setup():
    owners = O.Owners(list(range(1, L + 1)), 0.5)
    rng0 = np.random.default_rng(7)
    order = [rng0.permutation(O.E).tolist() for _ in range(L)]
    return owners, O.plan_start(owners, order, np.full(L, 40))


OWNERS, START = setup()


def new_plan():
    p = RecPlan(OWNERS, START, 0.1, np.ones(L), P=P, D=D, max_pending=20)
    p.rec = []
    return p


def forwards(seed, n=TICKS):
    """[(tokens accepted, the accepted count after it, scores after it)] of decode forwards of 1-5 accepted tokens."""
    rng = np.random.default_rng(seed)
    table = O.decay_table(8)
    score = np.zeros((L, O.E), dtype=np.int64)
    out, acc = [], 0
    for _ in range(n):
        tok = int(rng.integers(1, 6))
        np.right_shift(score * table[tok], O.SCORE_BITS, out=score)
        picks = rng.integers(0, O.E, size=(L, tok * 16))
        q = rng.integers(1, 1 << 12, size=picks.shape).astype(np.int64)
        for j in range(L):
            np.add.at(score[j], picks[j], q[j] * q[j])
        acc += tok
        out.append((tok, acc, score.copy()))
    return out


class Ev:
    """A score copy's event: ready `delay` s after its tick (the GPU still on the forward), or failing; synchronize()
    waits without the GIL (threading.Event.wait), as cudaEventSynchronize."""

    def __init__(self, delay=0.0, fail=False):
        self.ready, self.fail = threading.Event(), fail
        if delay <= 0:
            self.ready.set()
        else:
            threading.Timer(delay, self.ready.set).start()

    def synchronize(self):
        self.ready.wait()
        if self.fail:
            raise RuntimeError("the score copy failed")


CUR = [0]


def stand_in(plan):
    r = R.Residency.__new__(R.Residency)
    r.plan, r.dev, r.me = plan, 0, 0
    r.det_ring_step, r.ring, r.ring_ev = [-1] * R.RING, [None] * R.RING, [None] * R.RING
    r.PB, r.G, r.accepted = 0.0, 0, True
    r.det_tok = r.eager_tokens = r.acc_seen = r.n_acc = 0
    r.plan_wait, r.words, r.qlen, r.hashes = [], [], [], []
    r.plan_set = lambda h: r.words.append((CUR[0], h))
    r.split_out = None
    r.feed_bjobs, r.band_cmd, r.starts = [], None, []          # (_decide_rest: no refills, no band here)
    r._plan_start_waiting = lambda jobs, S, scores=None: r.starts.append(   # (no rows here: the decision's start,
        (S, None if scores is None else R._fingerprint(scores), len(r.plan_wait)))   #  its tick, scores and queue)
    return r


def inline_decide(r, S, prev):
    """_tick_det's inline decode decision (K31_RES_SCORE_WAIT=late), its statements in order."""
    r.ring_ev[prev].synchronize()
    sc, cnt, acc = r.ring[prev]
    scores = sc.numpy().copy()
    r.last_scores, r.last_stats = scores, cnt.numpy().copy()
    ntok = r.det_tok
    if r.accepted:
        a = int(acc[0])
        ntok, r.acc_seen = a - r.acc_seen + r.eager_tokens, a
        r.eager_tokens = 0
        r.n_acc += ntok
    r.det_tok = 0
    out = r.plan.step(ntok, scores, big=False, last=False)
    r.plan_wait += [(j, e, v, land) for (u, j, e, v, land) in out["decided"] if u == r.me]
    r._plan_start_waiting([], S, scores)
    r.plan_set(r.plan.last_hash)


def run(mode, fw, delays, pause=0.0):
    """The forwards through _tick_det's plan section (mode: inline / deferred / helper). Per tick, after its commit:
    the plan's tick and hash and the queue's length."""
    R.SPLIT_HELPER = mode == "helper"
    r = stand_in(new_plan())
    for S, (tok, a, scores) in enumerate(fw):
        CUR[0] = S
        dec = S > 0 and S % P == 0
        ssc = r._split_commit(S, [], [], [], []) if r.split_out is not None else None
        if r.plan.t != S:
            raise RuntimeError(f"{mode}: the plan at {r.plan.t}, the tick {S}")
        r.hashes.append(r.plan.hash())
        if not dec:
            r.plan.step(0, None)
        r.qlen.append((S, len(r.plan_wait), ssc is not None))
        if dec:
            prev = (S - 1) % R.RING
            if mode == "inline":
                inline_decide(r, S, prev)
            else:
                r._split_handoff(S, prev, S - 1, False, False)
        slot = S % R.RING                                        # (the tick's end: forward S's copy for the next decision)
        r.ring[slot] = (torch.from_numpy(scores.copy()), torch.zeros(4, dtype=torch.int64), torch.tensor([a]))
        r.ring_ev[slot] = Ev(delays[S % len(delays)])
        r.det_ring_step[slot] = S
        r.det_tok += tok
        if pause and S % 5 == 0:
            time.sleep(pause)                                    # (the helper sometimes done before the join)
    if r.split_out is not None:                                  # (the last decision: committed at a tick after the end)
        CUR[0] = len(fw)
        r._split_commit(len(fw), [], [], [], [])
        r.hashes.append(r.plan.hash())
    return r


# 1. the replay, three forms
fw = forwards(11)
ref = run("inline", fw, [0.0])
ndec = len(ref.plan.rec)
check("inline reference decides", ndec == (TICKS - 1) // P and any(x[3] for x in ref.plan.rec), f"({ndec} decisions)")
for mode, delays, pause in (("deferred", [0.0], 0.0), ("deferred", [0.0, 0.004, 0.0, 0.012], 0.0),
                            ("helper", [0.0], 0.0), ("helper", [0.0, 0.004, 0.0, 0.012], 0.0),
                            ("helper", [0.002, 0.0, 0.006], 0.003)):
    tag = f"{mode} {delays}{' pauses' if pause else ''}"
    r = run(mode, fw, delays, pause)
    check(f"{tag}: every logical step the same (tick, tokens, scores, ordered swaps, hash)", r.plan.rec == ref.plan.rec,
          f"({len(r.plan.rec)} / {ndec})")
    check(f"{tag}: the plan's hash after every tick's commit the same, and at the end",
          r.hashes[:TICKS] == ref.hashes[:TICKS] and (r.plan.t, r.plan.hash()) == (ref.plan.t, ref.plan.hash()))
    check(f"{tag}: the words the same values, published one tick later",
          [(t - 1, h) for t, h in r.words] == ref.words, f"({len(r.words)} words)")
    check(f"{tag}: this station's queue the same at every tick after its commit (a decision's swaps one tick later)",
          r.plan_wait == ref.plan_wait and [q[1] for q in r.qlen] == [q[1] for q in ref.qlen] and
          sum(q[2] for q in r.qlen) >= ndec - 1)
    check(f"{tag}: the counters the same", (r.acc_seen, r.n_acc, r.det_tok, r.eager_tokens) ==
          (ref.acc_seen, ref.n_acc, ref.det_tok, ref.eager_tokens))
    check(f"{tag}: each decision's swaps started as at its tick (its tick, its scores, the queue it left)",
          r.starts == ref.starts and len(r.starts) == ndec, f"({len(r.starts)} / {len(ref.starts)})")
    st = r.split_stats
    check(f"{tag}: every decision committed at the next tick", st[0] == ndec, f"({st[0]}; {st[1]} waited)")

# 2. the live check
R.SPLIT_CHECK = 1
for mode in ("deferred", "helper"):
    r = run(mode, fw, [0.0, 0.003])
    st = r.split_stats
    check(f"K31_RES_SPLIT_CHECK=1, {mode}: every decision stepped again, none differ", st[3] == ndec and st[4] == 0,
          f"({st[3]} checked, {st[4]} differ)")
R.SPLIT_HELPER = False
r = stand_in(new_plan())
for S in range(5):
    tok, a, sc = fw[S]
    CUR[0] = S
    if r.split_out is not None:
        r._split_commit(S, [], [], [], [])
    if S % P != 0 or S == 0:
        r.plan.step(0, None)
    else:
        r._split_handoff(S, (S - 1) % R.RING, S - 1, False, False)
        r.split_out[2].credit[0] += 3 * O.Plan.UNIT                # (the copy made to differ)
    r.ring[S % R.RING] = (torch.from_numpy(sc.copy()), torch.zeros(4, dtype=torch.int64), torch.tensor([a]))
    r.ring_ev[S % R.RING], r.det_ring_step[S % R.RING] = Ev(0.0), S
check("K31_RES_SPLIT_CHECK: a copy made to differ is counted", r.split_stats[3] == 1 and r.split_stats[4] == 1,
      f"({r.split_stats[3]} checked, {r.split_stats[4]} differ)")
R.SPLIT_CHECK = 0

# 3. failures and drops
for mode in ("deferred", "helper"):
    R.SPLIT_HELPER = mode == "helper"
    r = stand_in(new_plan())
    for S in range(3):
        r.plan.step(0, None)
        r.ring[S % R.RING] = (torch.from_numpy(fw[S][2].copy()), torch.zeros(4, dtype=torch.int64), torch.tensor([fw[S][1]]))
        r.ring_ev[S % R.RING], r.det_ring_step[S % R.RING] = Ev(fail=(S == 2)), S
    r._split_handoff(3, 2, 2, False, False)
    try:
        r._split_commit(4, [], [], [], [])
        got = "no error"
    except RuntimeError as ex:
        got = str(ex)
    check(f"{mode}: a decision whose copy fails fails its commit", "score copy failed" in got and r.split_out is None, got)
R.SPLIT_HELPER = True
r = stand_in(new_plan())
for S in range(3):
    r.plan.step(0, None)
    r.ring[S % R.RING] = (torch.from_numpy(fw[S][2].copy()), torch.zeros(4, dtype=torch.int64), torch.tensor([fw[S][1]]))
    r.ring_ev[S % R.RING], r.det_ring_step[S % R.RING] = Ev(0.05 if S == 2 else 0.0), S
old = r.plan
r._split_handoff(3, 2, 2, False, False)
r.plan = new_plan()                                              # (a mode switch's new plan, while the helper waits)
r.split_discard()
check("split_discard: the decision dropped, the new plan untouched, the old one stepped by its helper",
      r.split_out is None and r.plan.t == 0 and old.t == 4 and getattr(r, "n_split_drop", 0) == 1,
      f"(new plan at {r.plan.t}, old at {old.t})")
R.SPLIT_HELPER = False

# 4. settings refused at import
for env, want in (({"K31_RES_SPLIT": "2"}, "K31_RES_SPLIT=2"),
                  ({"K31_RES_SPLIT": "0", "K31_RES_SPLIT_HELPER": "1"}, "K31_RES_SPLIT_HELPER=1"),
                  ({"K31_RES_PLAN": "0"}, "K31_RES_SPLIT=1 needs K31_RES_PLAN=1"),
                  ({"K31_RES_DET": "1,3"}, "K31_RES_SPLIT=1 needs K31_RES_PLAN=1")):
    e = dict(os.environ, **env)
    p = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {ENGINE!r}); import k31_engine.residency"],
                       env=e, capture_output=True, text=True, timeout=300)
    check(f"refused at import: {env}", p.returncode != 0 and want in p.stderr, p.stderr.strip().splitlines()[-1][:160]
          if p.stderr.strip() else "(no error)")

# 5. the engine's tick, from its source
src = inspect.getsource(R.Residency._tick_det)
i_commit, i_land = src.find("self._split_commit(S, jobs, bjobs, bupd, band_upd)"), src.find("due = self._due(S)")
i_chk = src.find("if self.plan.t != S:")
i_book, i_start = src.find("self.plan.step(0, None)"), src.find("self._plan_start_waiting(jobs, S)")
check("_tick_det: the commit before the landings, the plan's tick check, its bookkeeping and the start of waiting swaps",
      0 < i_commit < i_land < i_chk < i_book < i_start, f"({i_commit}, {i_land}, {i_chk}, {i_book}, {i_start})")
i_split, i_hand = src.find("split = SPLIT and PLAN and ddec"), src.find("self._split_handoff(S, prev, src, big, last)")
i_inl, i_rest = src.find("if PLAN and not split:"), src.find("if not split:")
check("_tick_det: only decode decisions with the plan handed off, the inline step and the decision's rest kept out of "
      "them", 0 < i_split < i_hand < i_inl < i_rest and src.count("self.plan.step(ntok, scores, big=big, last=last)") == 1
      and "self._decide_rest(S, scores, ntok, bupd, band_upd, bjobs)" in src[i_rest:])
src_c = inspect.getsource(R.Residency._split_commit)
check("_split_commit: the decision's swaps started, then its bank refills and band feed, at the decision's tick",
      0 < src_c.find('self._plan_start_waiting(jobs, S0, res["scores"])') <
      src_c.find('self._decide_rest(S0, res["scores"], res["ntok"], bupd, band_upd, bjobs)'))
check("det_prompt_sub: a decision still out committed before the sub-tick's landings",
      0 < inspect.getsource(R.Residency.det_prompt_sub).find("self._split_commit(S, jobs, bjobs, bupd, band_upd, word=False)")
      < inspect.getsource(R.Residency.det_prompt_sub).find("ready = [k for k in self._due(S)"))
check("_tick_det: no early wait for a split decision", "not (ddec and (SCORE_WAIT_LATE or (SPLIT and PLAN)))" in src)
check("_tick_det: the log line held while a decision is out",
      'LOG_S and getattr(self, "split_out", None) is None' in src)
check("start_serving and the mode switches drop a decision",
      "self.split_discard()" in inspect.getsource(R.Residency.start_serving) and
      "res.split_discard()" in inspect.getsource(RM.set_mode) and "res.split_discard()" in inspect.getsource(RM.begin_epoch))

print("RES SPLIT CPU: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
