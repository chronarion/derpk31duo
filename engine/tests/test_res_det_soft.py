"""CPU check of K31_RES_PLAN's realization with soft landings at short leads (K31_RES_DET=3,3 / 8,8 / 8,32): the plan
(owner.Plan) decides, and this station's bookkeeping runs through the engine's own Residency methods: _plan_start_waiting
(starts, waits, drops), _read_done / _band_state (soft readiness) and _det_land_promo (landings, the victim's unmap), on
a namespace like test_hand_feed.py's. The tick's landing loop and job submission are mirrored from _tick_det (sort
order, the soft rule, residency._last over the map writes). Reads finish after simulated delays (most within the lead,
a tail of late ones), optionally some fail. Every tick:
  1. the host's rows agree with themselves (resident <-> row_of <-> res), and the simulated device map with the host:
     every resident expert mapped to its row; a mapped expert that is not resident is the victim of a read in flight
     into that row (or, after a failed read, its old row); no row mapped twice in a layer;
  2. reads on time: the mapped set is the plan's exact set (members and leaving victims) after every tick;
  3. late reads without failures: nothing dropped, every late landing counted, and once the scores stop moving and the
     reads drain, the mapped set is the plan's exact set again;
  4. the soft band readiness: acknowledged -> lands, posted and not acknowledged -> waits, not yet posted -> waits,
     never posted -> lands;
  5. a station slower than the plan (L9f): its waiting swaps reduced to their net difference (residency._net: the same
     final set as applying them all), the largest gains first; the backlog stays bounded, the invariants of 1 hold every
     tick, and it ends at the plan's exact set once the plan stops.
  python3 tests/test_res_det_soft.py            (in the image, no GPU; "RES DET SOFT: ALL PASS")"""
import contextlib
import os
import sys
import types

import numpy as np

os.environ.setdefault("K31_RES_DET", "3,3")
os.environ["K31_HAND_FEED"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from k31_engine import owner as O  # noqa: E402
from k31_engine import residency as R  # noqa: E402

R.torch.cuda.stream = lambda s: contextlib.nullcontext()       # no GPU here: _det_land_promo's stream context only
E = 896
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------------------------------------------- _last
u = [(0, 5, -1), (0, 7, 3), (1, 5, 2), (0, 5, 9)]
check("_last keeps the last value per (layer, expert), at its first position",
      R._last(u) == [(0, 5, 9), (0, 7, 3), (1, 5, 2)], str(R._last(u)))
check("_last returns a list without repeats unchanged", R._last(u[:3]) is u[:3] or R._last(u[:3]) == u[:3])


# ----------------------------------------------------------------------------------------------- _net, _by_gain
w0 = [(0, 5, 1, 3), (1, 5, 1, 3), (0, 6, 2, 3)]
check("_net leaves independent swaps as they are", R._net(w0) is w0)
check("_net: an entrant evicted before its read is never read",
      R._net([(0, 5, 1, 3), (2, 9, 8, 3), (0, 6, 5, 6)]) == [(0, 6, 1, 6), (2, 9, 8, 3)],
      str(R._net([(0, 5, 1, 3), (2, 9, 8, 3), (0, 6, 5, 6)])))
check("_net: a victim promoted again before it left stays",
      R._net([(0, 5, 1, 3), (0, 1, 7, 6)]) == [(0, 5, 7, 3)], str(R._net([(0, 5, 1, 3), (0, 1, 7, 6)])))
check("_net: a swap and its reverse cancel", R._net([(0, 5, 1, 3), (3, 4, 2, 3), (0, 1, 5, 6)]) == [(3, 4, 2, 3)])
rng = np.random.default_rng(11)
ok = True
for _ in range(300):
    held = {j: set(range(10 * j, 10 * j + 6)) for j in range(3)}            # a plan's members, layer by layer
    at0 = {j: set(h) for j, h in held.items()}
    w = []
    for k in range(int(rng.integers(1, 30))):
        j = int(rng.integers(3))
        out = sorted(set(range(10 * j, 10 * j + 10)) - held[j])
        e, v = int(rng.choice(out)), int(rng.choice(sorted(held[j])))
        held[j] = held[j] - {v} | {e}
        w.append((j, e, v, 3 * k))
    n = R._net(list(w))
    got = {j: set(h) for j, h in at0.items()}
    for j, e, v, _ in n:                                       # each as the station applies it: e out, v in
        ok &= e not in got[j] and v in got[j]
        got[j] = got[j] - {v} | {e}
    ent, vic = {i[:2] for i in n}, {(i[0], i[2]) for i in n}
    ok &= got == held and len(n) <= len(w) and not ent & vic and len(ent) == len(n) == len(vic)
check("_net: 300 random histories: the same final sets, no swap depends on another", ok)
sc = np.array([[0, 10, 20, 30], [0, 100, 200, 5]], dtype=np.int64)
check("_by_gain: the largest weighted gain first",
      R._by_gain([(0, 1, 0, 3), (0, 3, 2, 3), (1, 2, 1, 3), (1, 3, 0, 3)], sc, np.array([8.0, 1.0])) ==
      [(1, 2, 1, 3), (0, 1, 0, 3), (0, 3, 2, 3), (1, 3, 0, 3)])


# ---------------------------------------------------------------------------------------------- the station
class Fut:
    def __init__(self, sim, ready, fail):
        self.sim, self.ready, self.fail = sim, ready, fail

    def done(self):
        return self.sim.S >= self.ready

    def result(self):
        if self.fail:
            raise OSError("simulated read failure")
        return None, 1


class Sim:
    def __init__(self, P, D, flight, me, seed, n=8, slots=24, buffers=48, late=0.25, tail=12, fail=0.0, rate=None,
                 land_max=0, prompt=None, every=0):
        self.rng = np.random.default_rng(seed)
        self.P, self.D, self.me, self.late, self.tail, self.fail = P, D, me, late, tail, fail
        self.land_max, self.most, self.worst = land_max, 0, 0   # K31_LAND_MAX; the most landings in a tick, the latest one
        self.rate, self.q, self.backlog = rate, 0.0, 0     # a drive of `rate` reads a tick, in order (None: no limit)
        layers = list(range(1, n + 1))
        self.o = O.Owners(layers, 0.5)
        order = [self.rng.permutation(E).tolist() for _ in layers]
        start = O.plan_start(self.o, order, [slots] * n)
        self.plan = O.Plan(self.o, start, 0.1, None, P=P, D=D, max_pending=flight, prompt=prompt)
        self.every, self.big = every, False                # (K31_RES_PROMPT: every `every`-th forward a prompt chunk)
        self.S = 0
        ns = types.SimpleNamespace()
        ns.resident = start[me].copy()
        ns.coming_m = np.zeros((n, E), dtype=bool)
        ns.row_of = [np.full(E, -1, dtype=np.int64) for _ in layers]
        ns.res = [{} for _ in layers]
        for j in range(n):
            for r, e in enumerate(np.nonzero(ns.resident[j])[0].tolist()):
                ns.row_of[j][e] = 128 + r                  # (resident rows after the staging rows, as served)
                ns.res[j][128 + r] = e
        ns.free = list(range(buffers))
        ns.flight, ns.bank_flight, ns.plan_wait, ns.plan_late = {}, {}, [], {}
        ns.n_late, ns.ticks_late, ns.n_plan_wait, ns.n_plan_drop = [0, 0, 0], [0, 0, 0], 0, 0
        ns.n_plan_net, ns.cw = 0, np.ones(n)
        ns.bank_ref = np.zeros((n, 400), dtype=np.int64)
        ns.bank_slot = np.full((n, E), -1, dtype=np.int64)
        ns.banded = np.zeros((n, E), dtype=bool)
        ns.band_slot = np.full((n, E), -1, dtype=np.int64)
        ns.band_cmd, ns.swap_wb, ns.merge_ok, ns.wb_free, ns.cpu_merge = None, False, False, [], False
        ns.st = [types.SimpleNamespace(mod=None, idx=L) for L in layers]
        ns.dev, ns.det_step, ns.n_done, ns.n_bytes, ns.n_read_err = None, 0, 0, 0, 0
        ns.write_expert = lambda mod, row, res, dev: None

        def read_error(kind, j, e, ex):
            ns.n_read_err += 1
        ns._read_error = read_error
        ns.det_apply = {}
        ns.plan, ns.me = self.plan, me
        ns._DET_ORDER = R.Residency._DET_ORDER
        for name in ("_plan_start_waiting", "_plan_stray", "_read_done", "_det_land_promo", "_due"):
            setattr(ns, name, types.MethodType(getattr(R.Residency, name), ns))
        self.ns = ns
        self.dmap = [{int(e): int(ns.row_of[j][e]) for e in np.nonzero(ns.resident[j])[0]} for j in range(n)]
        self.score = np.zeros((n, E), dtype=np.int64)
        self.hot = [self.rng.choice(E, 64, replace=False) for _ in layers]
        self.orphans = 0

    def scores_step(self, moving):
        n = len(self.hot)
        self.score = (self.score * 60000) >> 16
        if not moving:
            return
        for j in range(n):
            if self.rng.random() < 0.05:                   # the hot set drifts
                self.hot[j][self.rng.integers(64)] = self.rng.integers(E)
            ids = self.rng.choice(self.hot[j], 12)
            self.score[j, ids] += self.rng.integers(1, 1 << 30, size=12)

    def tick(self, moving=True, fast=False):
        ns, S = self.ns, self.S
        ns.det_step = S + 1
        upd, merged = [], []
        landed = 0
        for k in ns._due(S):                               # (mirrors _tick_det's landing loop, K31_RES_DET_SOFT)
            if k[0] in (0, 1, 2) and (not ns._read_done(k, None) or (k[0] == 1 and 0 < self.land_max <= landed)):
                ns.plan_late.setdefault(k, ns.det_apply[k])
                ns.det_apply[k] = S + 1
                continue
            del ns.det_apply[k]
            if k in ns.plan_late:
                i = (1, 0, 2)[k[0]]
                ns.n_late[i] += 1
                self.worst = max(self.worst, S - ns.plan_late[k])
                ns.ticks_late[i] += S - ns.plan_late.pop(k)
            landed += 1
            buf = ns.flight[(k[1], k[2])][2]
            ns._det_land_promo(k[1], k[2], None, merged, upd, [], [], [])
            if buf not in ns.free and buf not in merged:   # landed: the merge path returns its buffer after the merge
                merged.append(buf)                         # (this harness writes through write_expert, which does not)
        ns.free += merged
        self.most = max(self.most, landed)
        for j, e, v in R._last(upd):                       # the map writes, one per entry
            if v < 0:
                self.dmap[j].pop(e, None)
            else:
                self.dmap[j][e] = v
        jobs = []
        big = self.big
        if not self.plan.need_scores(big):
            self.plan.step(0, None)
            ns._plan_start_waiting(jobs, S)
        else:
            ns._plan_start_waiting(jobs, S)
            sc = self.score.copy()
            out = self.plan.step(12, sc, big=big)          # (the scores as of the tick before)
            ns.plan_wait += [(j, e, v, land) for (uu, j, e, v, land) in out["decided"] if uu == self.me]
            ns._plan_start_waiting(jobs, S, sc)
        self.backlog = max(self.backlog, len(ns.plan_wait))
        for job in jobs:                                   # (mirrors the submission)
            j, e_in, row, v_out = job[:4]
            buf = ns.free.pop()
            d = 1 if fast or self.rng.random() >= self.late else int(self.rng.integers(1, self.tail + self.D + 1))
            if self.rate:                                  # the drive is busy with the reads before
                self.q = max(self.q + 1.0 / self.rate, S + d)
                d = int(np.ceil(self.q)) - S
            fail = (not fast) and self.rng.random() < self.fail
            ns.flight[(j, row)] = (e_in, Fut(self, S + d, fail), buf, -1, v_out)
            ns.det_apply[(1, j, row)] = job[4]
        self.scores_step(moving)
        self.big = bool(self.every) and moving and S % self.every == self.every - 1   # this tick's forward: a chunk
        self.S += 1

    def check(self, exact_now):
        ns, n = self.ns, len(self.dmap)
        bad = []
        for j in range(n):
            res = set(np.nonzero(ns.resident[j])[0].tolist())
            ro = set(np.nonzero(ns.row_of[j] >= 0)[0].tolist())
            if res != ro:
                bad.append(f"layer {j}: resident != row_of")
            for e in res:
                if ns.res[j].get(int(ns.row_of[j][e])) != e:
                    bad.append(f"layer {j}: res[{ns.row_of[j][e]}] != {e}")
                if self.dmap[j].get(e) != int(ns.row_of[j][e]):
                    bad.append(f"layer {j}: resident {e} mapped to {self.dmap[j].get(e)}, row {ns.row_of[j][e]}")
            rows = list(self.dmap[j].values())
            if len(rows) != len(set(rows)):
                bad.append(f"layer {j}: a row mapped twice")
            for e, r in self.dmap[j].items():
                if e in res:
                    continue
                f = ns.flight.get((j, r))
                if f is None or f[4] != e:
                    if self.fail > 0:
                        continue                           # (a failed read's victim keeps its old row mapped)
                    bad.append(f"layer {j}: {e} mapped to row {r} without being resident or a victim in flight")
            if (ns.resident[j] & ~self.o.owned(self.me)[j]).any():
                bad.append(f"layer {j}: a peer expert resident")
        if exact_now:
            ex = self.plan.exact(self.me)
            for j in range(n):
                if set(self.dmap[j]) != set(np.nonzero(ex[j])[0].tolist()):
                    bad.append(f"layer {j}: mapped set != the plan's exact set")
        return bad


def run(name, P, D, flight, me, seed, late, fail=0.0, ticks=1500, rate=None, land_max=0, prompt=None, every=0,
        buffers=48):
    sim = Sim(P, D, flight, me, seed, late=late, fail=fail, rate=rate, land_max=land_max, prompt=prompt, every=every,
              buffers=buffers)
    bad, nb = [], 0
    for _ in range(ticks):
        sim.tick()
        b = sim.check(exact_now=(late == 0 and fail == 0 and not land_max))
        if b and not bad:
            bad = [f"tick {sim.S}: " + x for x in b[:3]]
        nb += len(b)
    for _ in range(400):                                   # scores frozen: the plan settles, the reads drain
        sim.tick(moving=False, fast=True)
        b = sim.check(exact_now=False)
        if b and not bad:
            bad = [f"drain tick {sim.S}: " + x for x in b[:3]]
        nb += len(b)
    ns = sim.ns
    drained = not ns.flight and not ns.plan_wait
    end = sim.check(exact_now=(fail == 0))
    nd = sim.plan.n_decided[me]
    detail = (f"decided {nd}, late landings {ns.n_late[0]} ({ns.ticks_late[0]} ticks), waits {ns.n_plan_wait}, "
              f"drops {ns.n_plan_drop}, failed reads {ns.n_read_err}, landed {ns.n_done}; drained {drained}")
    check(f"{name}: invariants every tick", nb == 0, "; ".join(bad) or detail)
    if fail == 0:
        check(f"{name}: nothing dropped, all drained, mapped set = plan's exact set at the end",
              ns.n_plan_drop == 0 and drained and not end, "; ".join(end[:3]))
        if rate:
            check(f"{name}: behind the plan, by a bounded backlog", ns.n_plan_net > 0 and sim.backlog <= 2 * 8 * 24,
                  f"at most {sim.backlog} waiting, {ns.n_plan_net} undone before their read, {detail}")
        elif land_max:
            check(f"{name}: no more land, and none waits for ever (20 ticks; in layer order up to 555)",
                  sim.most == land_max and 0 < sim.worst <= 20, f"the latest {sim.worst}; {detail}")
        elif late == 0:
            check(f"{name}: on time: no late landing, no wait", ns.n_late[0] == 0 and ns.n_plan_wait == 0, detail)
        else:
            check(f"{name}: late landings counted", ns.n_late[0] > 0, detail)
    else:
        check(f"{name}: failed reads dropped or restored, the rest drained", drained and ns.n_read_err > 0, detail)
        ex = sim.plan.exact(me)
        off = sum(len(set(sim.dmap[j]) ^ set(np.nonzero(ex[j])[0].tolist())) for j in range(len(sim.dmap)))
        check(f"{name}: a failed read costs its row only until the plan lets the expert go",
              ns.n_plan_drop <= ns.n_read_err and off <= ns.n_read_err // 2,
              f"{ns.n_plan_drop} swaps dropped after {ns.n_read_err} failed reads; {off} experts off the plan's set")
    return sim


for P, D, fl in ((3, 3, 42), (8, 8, 12), (8, 8, 48), (8, 32, 48), (4, 4, 44)):
    for me in (0, 1):
        run(f"{P},{D} flight {fl} station {'AB'[me]} on time", P, D, fl, me, seed=10 * P + D + me, late=0.0)
        run(f"{P},{D} flight {fl} station {'AB'[me]} late reads", P, D, fl, me, seed=100 + P + D + me, late=0.3)
run("3,3 flight 42 late reads and 1% failed reads", 3, 3, 42, 1, seed=7, late=0.3, fail=0.01)
for N in (3, 4):                                                             # K31_LAND_MAX (here ~2.3 a tick land)
    run(f"3,3 flight 42, at most {N} landings a tick", 3, 3, 42, 1, seed=5, late=0.0, land_max=N)
for P, D, fl, rate in ((3, 3, 42, 1.0), (3, 6, 84, 1.0), (3, 3, 42, 0.3)):   # (the plan decides ~2 a tick here)
    run(f"{P},{D} flight {fl}, a drive of {rate:g} reads a tick", P, D, fl, 1, seed=11, late=0.0001, rate=rate, ticks=4000)
# K31_RES_PROMPT: every 25th forward a prompt chunk; the tick after it decides with the prompt budget (300 pending, 6 a
# layer, lead 1): with read buffers for all of it and reads on time; with 48 buffers (the rest wait); with a slow drive
PR = (512, 300, 6, 1)
for me in (0, 1):
    run(f"3,3 flight 42 + prompt {PR} every 25, station {'AB'[me]}, buffers for all, on time", 3, 3, 42, me,
        seed=31 + me, late=0.0, prompt=PR, every=25, buffers=400)
run(f"3,3 flight 42 + prompt {PR} every 25, 48 buffers, late reads", 3, 3, 42, 1, seed=41, late=0.3, prompt=PR, every=25)
for rate in (1.0, 0.3):
    run(f"3,3 flight 42 + prompt {PR} every 25, a drive of {rate:g} reads a tick", 3, 3, 42, 1, seed=51, late=0.0001,
        rate=rate, ticks=4000, prompt=PR, every=25)

# the re-promoted victim: a victim whose leave is late, promoted again into another row that lands first
sim = Sim(3, 3, 42, 0, seed=3, late=0.0)
ns = sim.ns
j = 0
mem = np.nonzero(ns.resident[j])[0].tolist()
v, x = mem[0], mem[1]
e1 = int(np.nonzero(sim.o.owned(0)[j] & ~ns.resident[j])[0][0])
r1, r2 = int(ns.row_of[j][v]), int(ns.row_of[j][x])
jobs = []
ns.plan_wait = [(j, e1, v, 3)]                             # swap 1: e1 in, v out (its read will be late)
ns._plan_start_waiting(jobs, 0)
ns.plan_wait = [(j, v, x, 6)]                              # swap 2 (a later decision): v back in, x out
ns._plan_start_waiting(jobs, 3)
check("re-promotion: both swaps started", len(jobs) == 2 and ns.coming_m[j, v] and ns.coming_m[j, e1], str(jobs))
for jj, e_in, row, v_out, land in jobs:
    ns.flight[(jj, row)] = (e_in, Fut(sim, 0, False), ns.free.pop(), -1, v_out)
upd = []
ns._det_land_promo(j, r2, None, [], upd, [], [], [])       # swap 2 lands first: v into x's row
ns._det_land_promo(j, r1, None, [], upd, [], [], [])       # then swap 1, late: e1 into v's old row
last = {(a, b): c for a, b, c in R._last(upd)}
check("re-promotion: v stays mapped to its new row, e1 to v's old row, x unmapped",
      last.get((j, v)) == r2 and last.get((j, e1)) == r1 and last.get((j, x)) == -1 and ns.row_of[j][v] == r2,
      str(upd))
upd = []
sim2 = Sim(3, 3, 42, 0, seed=3, late=0.0)
ns2 = sim2.ns
jobs = []
ns2.plan_wait = [(j, e1, v, 3)]
ns2._plan_start_waiting(jobs, 0)
ns2.plan_wait = [(j, v, x, 6)]
ns2._plan_start_waiting(jobs, 3)
for jj, e_in, row, v_out, land in jobs:
    ns2.flight[(jj, row)] = (e_in, Fut(sim2, 0, False), ns2.free.pop(), -1, v_out)
ns2._det_land_promo(j, r1, None, [], upd, [], [], [])      # the other order in one tick: swap 1 first
ns2._det_land_promo(j, r2, None, [], upd, [], [], [])
last = {(a, b): c for a, b, c in R._last(upd)}
check("re-promotion, same tick, old swap first: the map's last word for v is its new row",
      last.get((j, v)) == r2 and last.get((j, e1)) == r1 and last.get((j, x)) == -1, str(upd))

# ------------------------------------------------------------------------------------- soft band readiness
bs = types.SimpleNamespace()
acks = []
bs.band_cmd = types.SimpleNamespace(poll=lambda: [acks.pop() for _ in range(len(acks))])
bs.det_acks = {}
bs.band_pending = {11: (0, 5, 3, -2, -1), 12: (0, 6, 4, -2, -1)}
bs.band_wait = [[None, 1, 9, 2, -2]]
bs.ring_copy = [(None, (None, 2, 4))]
bs.flight, bs.bank_flight = {}, {}
bs._band_post_ready = lambda: None
for name in ("_band_state", "_read_done"):
    setattr(bs, name, types.MethodType(getattr(R.Residency, name), bs))
acks.append((11, 1))
band = bs._band_state()
check("band: acknowledged entry lands", bs._read_done((2, 0, 5), band))
check("band: posted, not acknowledged, waits", not bs._read_done((2, 0, 6), band))
check("band: not yet posted (its event), waits", not bs._read_done((2, 1, 9), band))
check("band: in the ring copy, waits", not bs._read_done((2, 2, 4), band))
check("band: never posted (dropped), lands", bs._read_done((2, 3, 3), band))

print("RES DET SOFT: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
