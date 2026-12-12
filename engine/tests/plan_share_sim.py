"""What the residency plan's exact tier serves at different periods, leads and drive speeds (docs/residency-plan.md;
L9f's 3,6/84 against L9e's 3,3/42), on a recorded pick stream (a reference pass's routing, route.pt: 16 picks per token
and MoE layer; calls of `--step` tokens, all accepted, one plan tick per call, as tests/test_plan_det.py). After a
warm-up, per universe: the share of picks whose expert is exact, the share of their w^2 (what a pick's error weighs),
and of each token's top pick.
  --cfg P,D,FLIGHT             the plan alone: every swap lands at its planned tick (members and leaving victims are
                               served exactly: plan.exact)
  --cfg P,D,FLIGHT,RATE,BUFS   a station behind the plan: its own waiting list (Residency._plan_start_waiting, with or
                               without the net difference: --no-net), BUFS read buffers, each held from its start to its
                               landing, and a drive that finishes RATE promotions a tick in start order (each at least
                               a tick); the served set is the station's rows
  python3 tests/plan_share_sim.py ROUTE --cfg 3,3,42 --cfg 3,6,84,13.4,96 [--no-net] [--passes 4] [--warm 3000]
(in the image, no GPU)"""
import argparse
import json
import os
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..")
sys.path.insert(0, ENG)
os.environ.setdefault("K31_RES_DET", "3,3")
from k31_engine import owner as O  # noqa: E402
from k31_engine import residency as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("route")
ap.add_argument("--cfg", action="append", default=[], help="P,D,flight[,rate,buffers] (repeatable)")
ap.add_argument("--no-net", action="store_true", help="waiting swaps replayed one by one, in order (as before _net)")
ap.add_argument("--no-gain", action="store_true", help="waiting swaps in decision order (no _by_gain)")
ap.add_argument("--passes", type=int, default=4)
ap.add_argument("--tokens", type=int, default=2048)
ap.add_argument("--step", type=int, default=5)
ap.add_argument("--promote", type=float, default=0.1)
ap.add_argument("--warm", type=int, default=3000)
a = ap.parse_args()
cfgs = [tuple(float(v) for v in c.split(",")) for c in (a.cfg or ["3,3,42", "3,6,84"])]
assert all(len(c) in (3, 5) for c in cfgs)
if a.no_gain:
    R._by_gain = lambda wait, scores, cw: wait


def start_in_order(ns, jobs, S, scores=None):
    """The start rule before _net (duo-r9 e7aa034): every waiting swap in decision order, a layer's after its earlier."""
    keep, held, nfree = [], set(), len(ns.free) - len(jobs)
    for item in ns.plan_wait:
        j, e, v, land = item
        if j in held:
            keep.append(item)
            continue
        if ns.resident[j, e]:
            ns.n_plan_drop += 1
            continue
        if not ns.resident[j, v] or ns.coming_m[j, e] or nfree <= 0:
            if nfree <= 0 or ns.coming_m[j, v] or ns.coming_m[j, e]:
                keep.append(item)
                held.add(j)
            else:
                ns.n_plan_drop += 1
            continue
        row = int(ns.row_of[j][v])
        ns.row_of[j][v] = -1
        ns.resident[j, v] = False
        ns.res[j].pop(row, None)
        ns.coming_m[j, e] = True
        jobs.append((j, e, row, v, max(land, S + 1)))
        if land <= S:
            ns.plan_late[(1, j, row)] = land
        nfree -= 1
    ns.plan_wait = keep

import torch  # noqa: E402

d = torch.load(a.route, map_location="cpu")                # (as tests/test_plan_det.py's load())
NW, T = d["shape"]
ids_all, w_all = d["ids"], d["w"]
moe = [i for i in range(ids_all.shape[0]) if bool(w_all[i].float().abs().sum() > 0)]
T = min(T, a.tokens)
IDS = ids_all[moe].view(len(moe), NW, d["shape"][1], 16)[:, :, :T].to(torch.int32).numpy()
W = w_all[moe].view(len(moe), NW, d["shape"][1], 16)[:, :, :T].float().numpy()
Lm, NW, T = IDS.shape[0], IDS.shape[1], IDS.shape[2]
rk = json.load(open(os.path.join(ENG, "..", "tools", "runner", "universes", "rank-pass1.json")))["layers"]
hm = json.load(open(os.path.join(ENG, "profiles", "hbm-map-256k-final-sf6.json")))
hm = hm.get("layers", hm)
cwf = json.load(open(os.path.join(ENG, "profiles", "credit-weights.json")))
cwf = cwf.get("layers", cwf)
slots = np.array([int(hm.get(str(i), 0)) for i in moe])
cw = np.array([float(cwf.get(str(i), 1.0)) for i in moe])
owners = O.Owners(moe, 0.5)
start = O.plan_start(owners, [rk[str(i)] for i in moe], slots)
own = np.stack([owners.owned(0), owners.owned(1)])
calls = []
rng0 = np.random.default_rng(0)
for p in range(a.passes):
    for c in rng0.permutation(NW).tolist():
        for t0 in range(0, T - a.step + 1, a.step):
            calls.append((c, t0))
table = O.decay_table(64)
FL = np.arange(Lm, dtype=np.int64)[:, None, None] * O.E
LJ = np.arange(Lm)[:, None, None]
print(f"{Lm} layers, {NW} conversations x {T} tokens, {len(calls)} calls; slots {int(slots.sum())} per station; "
      f"waiting swaps {'replayed' if a.no_net else 'netted'}", flush=True)


class Station:
    """One station's rows behind the plan: the engine's own start rule on its bookkeeping, a drive of `rate` promotions
    a tick, `bufs` read buffers."""

    def __init__(self, u, rate, bufs, plan):
        self.u, self.rate, self.q = u, rate, 0.0
        ns = types.SimpleNamespace()
        ns.resident = start[u].copy()
        ns.coming_m = np.zeros_like(ns.resident)
        ns.row_of = [np.where(ns.resident[j], np.cumsum(ns.resident[j]) - 1, -1).astype(np.int64) for j in range(Lm)]
        ns.res = [{int(r): int(e) for e, r in enumerate(ns.row_of[j]) if r >= 0} for j in range(Lm)]
        ns.free = list(range(int(bufs)))
        ns.plan_wait, ns.plan_late = [], {}
        ns.n_plan_wait = ns.n_plan_drop = ns.n_plan_net = 0
        ns.cw, ns.plan, ns.me = cw, plan, u
        ns._plan_stray = types.MethodType(R.Residency._plan_stray, ns)
        self.start_waiting = types.MethodType(start_in_order if a.no_net else R.Residency._plan_start_waiting, ns)
        self.ns = ns
        self.mapped = start[u].copy()                      # what its forwards serve from rows
        self.flight = []                                   # (landing tick, j, e, row, v)
        self.late = self.n = 0
        self.lag = self.backlog = 0

    def land(self, S):
        ns = self.ns
        keep = []
        for f in self.flight:
            if f[0] > S:
                keep.append(f)
                continue
            _, j, e, row, v, planned = f
            if ns.row_of[j][v] < 0:                        # (else promoted again into another row meanwhile)
                self.mapped[j, v] = False
            self.mapped[j, e] = True
            ns.row_of[j][e] = row
            ns.res[j][row] = e
            ns.resident[j, e] = True
            ns.coming_m[j, e] = False
            ns.free.append(0)
            self.n += 1
            self.late += S > planned
            self.lag += max(0, S - planned)
        self.flight = keep

    def begin(self, decided, S, scores):
        ns = self.ns
        jobs = []
        self.start_waiting(jobs, S)
        if decided:
            ns.plan_wait += [(j, e, v, land) for (uu, j, e, v, land) in decided if uu == self.u]
            self.start_waiting(jobs, S, scores)
        planned = {(j, row): v for (_, j, row), v in ns.plan_late.items()}   # (started past its landing tick)
        ns.plan_late.clear()
        for j, e, row, v, land in jobs:
            ns.free.pop()
            self.q = max(self.q + 1.0 / self.rate, S + 1.0)
            self.flight.append((max(land, int(np.ceil(self.q))), j, e, row, v, planned.get((j, row), land)))
        self.backlog = max(self.backlog, len(ns.plan_wait))


for cfg in cfgs:
    P, D, flight = (int(v) for v in cfg[:3])
    t0 = time.time()
    plan = O.Plan(owners, start, a.promote, cw, P=P, D=D, max_pending=flight)
    stn = [Station(u, cfg[3], cfg[4], plan) for u in (0, 1)] if len(cfg) == 5 else None
    score = np.zeros((Lm, O.E), dtype=np.int64)
    prev = score.copy()
    n_pk, n_ex, w_pk, w_ex, t_pk, t_ex = (np.zeros(2) for _ in range(6))
    for k, (c, t) in enumerate(calls):
        if stn:
            for s in stn:
                s.land(k)
        out = plan.step(a.step, prev if plan.need_scores() else None)
        if stn:
            for s in stn:
                s.begin(out["decided"], k, prev)
        ids = IDS[:, c, t:t + a.step]
        w = W[:, c, t:t + a.step]
        ok = ids >= 0
        e = np.where(ok, ids, 0)
        if k >= a.warm:
            w2 = w.astype(np.float64) ** 2
            top = w == w.max(axis=2, keepdims=True)
            for u in (0, 1):
                mine = ok & own[u][LJ, e]
                ex = mine & (stn[u].mapped if stn else plan.exact(u))[LJ, e]
                n_pk[u] += mine.sum()
                n_ex[u] += ex.sum()
                w_pk[u] += w2[mine].sum()
                w_ex[u] += w2[ex].sum()
                t_pk[u] += (mine & top).sum()
                t_ex[u] += (ex & top).sum()
        np.right_shift(score * table[a.step], O.SCORE_BITS, out=score)
        q = O.q_weights(w)
        flat = (FL + ids.astype(np.int64))[ok]
        score += np.bincount(flat, weights=(q * q)[ok].astype(np.float64), minlength=Lm * O.E).astype(
            np.int64).reshape(Lm, O.E)
        prev = score.copy()
    sh = lambda x, y: 100.0 * x / np.maximum(y, 1)                # noqa: E731
    msg = (f"{P},{D}/{flight}: decided {plan.n_decided[0]} / {plan.n_decided[1]}; exact share of picks A "
           f"{sh(n_ex[0], n_pk[0]):.2f}% B {sh(n_ex[1], n_pk[1]):.2f}%; of w^2 A {sh(w_ex[0], w_pk[0]):.2f}% B "
           f"{sh(w_ex[1], w_pk[1]):.2f}%; of top picks A {sh(t_ex[0], t_pk[0]):.2f}% B {sh(t_ex[1], t_pk[1]):.2f}%")
    if stn:
        msg += f"; a station of {cfg[3]:g} a tick and {int(cfg[4])} buffers: " + "; ".join(
            f"{'AB'[s.u]} landed {s.n}, late {s.late} (mean {s.lag / max(s.n, 1):.1f} ticks), backlog at most "
            f"{s.backlog}, at the end {len(s.ns.plan_wait)}, undone {s.ns.n_plan_net}, dropped {s.ns.n_plan_drop}"
            for s in stn)
    print(msg + f" ({time.time() - t0:.0f} s)", flush=True)
