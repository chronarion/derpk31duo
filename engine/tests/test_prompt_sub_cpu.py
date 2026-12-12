"""K31_RES_PROMPT_SUB (residency.det_prompt_sub, the realization-only sub-ticks inside a prompt forward), CPU only. A station
like test_res_det_soft.py's (the plan, owner.Plan with a prompt budget, decides at the forward ticks; this station's
bookkeeping runs through the engine's own Residency methods), whose prompt forwards have sub-ticks: every sub-tick calls the
engine's det_prompt_sub, which lands the promotions due by this forward whose reads are done and starts the plan's waiting
swaps; reads finish at fractional times inside forwards (a drive of RATE reads a forward). The station has 8 read buffers,
fewer than a prompt decision's swaps (as served: 96 for up to 768 pending), so swaps wait for buffers and the sub-ticks
start them. Run as window PB2 ran it (sub-ticks every 8 layers, a swap a sub-tick starts lands from the next forward on,
the host 1 sub-tick ahead of the GPU) and with K31_RES_PROMPT_SAME (every 4, landing in the same forward, 2 ahead). Checks:
  1. mid-forward landings: after every sub-tick and every tick the host's rows agree with themselves (resident <-> row_of
     <-> res) and with the simulated device map; a mapped expert that is not resident is a victim whose entrant is in
     flight into its row (victims keep their rows until the entrant lands); no row mapped twice; no peer expert held;
     the sub-ticks land most promotions (not the forward ticks), and at the end the mapped set is the plan's exact set;
     with K31_RES_PROMPT_SAME a buffer serves two promotions or more in some forwards and sub-ticks land reads that a
     sub-tick of the same forward started (never without it), and fewer promotions land late;
  2. the plan: two stations fed the same scores, one with a drive 10x slower (and different read delays), keep the same
     plan hash at every tick, with sub-ticks on (they decide nothing);
  3. stream order: a sub-tick that lands something queues, in order, the residency stream's wait for the forward's
     stream, the merges and map writes on it, an event after them, and the forward's stream waiting for that event; while
     a graph is captured, or with K31_RES_PROMPT_SUB=0 (the switch off), it queues nothing and changes nothing.
  python3 -I tests/test_prompt_sub_cpu.py            (in the image, no GPU; "PROMPT SUB CPU: PASS")"""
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

E = 896
fails = []
OPS = []                                                         # the queued GPU operations, in order
CAPTURING = [False]


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class FStream:
    def __init__(self, name):
        self.name = name

    def wait_stream(self, other):
        OPS.append(("wait_stream", self.name, other.name))

    def wait_event(self, ev):
        OPS.append(("wait_event", self.name, getattr(ev, "id", None)))


class FEvent:
    n = 0

    def __init__(self):
        FEvent.n += 1
        self.id = FEvent.n

    def record(self, stream=None):
        OPS.append(("record", stream.name if stream is not None else "main", self.id))

    def synchronize(self):
        OPS.append(("synchronize", self.id))


MAIN = FStream("main")
R.torch.cuda.stream = lambda s: contextlib.nullcontext()
R.torch.cuda.current_stream = lambda dev=None: MAIN
R.torch.cuda.Event = FEvent
R.torch.cuda.Stream = lambda dev=None: FStream("res")
R.torch.cuda.is_current_stream_capturing = lambda: CAPTURING[0]
R.RES_STREAM = 2
R.MERGE_BLOCKS = 8                                               # (the merge path as served: K31_MERGE's kernel, stubbed)
sys.modules["k31_engine.stager"] = types.SimpleNamespace(merge=lambda *a, **k: OPS.append(("merge", "res")))


class DPtr:
    def data_ptr(self):
        return 0


class Fut:
    def __init__(self, sim, ready):
        self.sim, self.ready = sim, ready

    def done(self):
        return self.sim.now >= self.ready

    def result(self):
        return None, 1


class Pool:
    def __init__(self, sim):
        self.sim = sim

    def submit(self, fn, j, e, buf, bslot, row, free):
        s = self.sim
        s.q = max(s.q, s.now) + 1.0 / s.rate                    # a drive of `rate` reads a forward, in order
        return Fut(s, s.q + s.drng.uniform(0, 0.3))


class Sim:
    def __init__(self, seed, dseed, me, rate, sub, n=8, slots=24, buffers=24, prompt=(512, 300, 6, 1), every=12):
        self.rng, self.drng = np.random.default_rng(seed), np.random.default_rng(dseed)
        self.rate, self.q, self.sub, self.every, self.me = rate, 0.0, sub, every, me
        layers = list(range(1, n + 1))
        self.o = O.Owners(layers, 0.5)
        order = [self.rng.permutation(E).tolist() for _ in layers]
        start = O.plan_start(self.o, order, [slots] * n)
        self.plan = O.Plan(self.o, start, 0.1, None, P=3, D=3, max_pending=42, prompt=prompt)
        self.S, self.now, self.big = 0, 0.0, False
        ns = types.SimpleNamespace()
        ns.resident = start[me].copy()
        ns.coming_m = np.zeros((n, E), dtype=bool)
        ns.row_of = [np.full(E, -1, dtype=np.int64) for _ in layers]
        ns.res = [{} for _ in layers]
        for j in range(n):
            for r, e in enumerate(np.nonzero(ns.resident[j])[0].tolist()):
                ns.row_of[j][e] = 128 + r
                ns.res[j][128 + r] = e
        ns.free = list(range(buffers))
        ns.buf_ev = [None] * buffers
        ns.flight, ns.bank_flight, ns.plan_wait, ns.plan_late = {}, {}, [], {}
        ns.n_late, ns.ticks_late, ns.n_plan_wait, ns.n_plan_drop = [0, 0, 0], [0, 0, 0], 0, 0
        ns.n_plan_net, ns.cw = 0, np.ones(n)
        ns.bank_ref = np.zeros((n, 400), dtype=np.int64)
        ns.bank_slot = np.full((n, E), -1, dtype=np.int64)
        ns.banded = np.zeros((n, E), dtype=bool)
        ns.band_slot = np.full((n, E), -1, dtype=np.int64)
        ns.band_cmd, ns.swap_wb, ns.merge_ok, ns.wb_free, ns.cpu_merge = None, False, True, [], False
        ns.bufs, ns.layout = [(DPtr(), DPtr()) for _ in range(buffers)], None
        ns.st = [types.SimpleNamespace(mod=None, idx=L) for L in layers]
        ns.dev, ns.det_step, ns.n_done, ns.n_bytes, ns.n_read_err = None, 0, 0, 0, 0
        ns.write_expert = lambda mod, row, res, dev: OPS.append(("merge", "res"))
        ns._read_error = lambda kind, j, e, ex: None
        ns.det_apply = {}
        ns.plan, ns.me = self.plan, me
        ns._DET_ORDER = R.Residency._DET_ORDER
        ns.G, ns.bank_map_wing, ns.rstream, ns.tick_ev, ns.sub_ev, ns.n_sub, ns.n_sub_land = 0, None, None, None, None, 0, 0
        ns.sub_evs = []
        ns.row_map, ns.bank_map, ns.band_map = "row_map", "bank_map", "band_map"
        ns.pool, ns._job = Pool(self), None
        ns._row_free = lambda gs: None
        ns._wb_start = lambda ev, items: None

        def write(tbl, upd, gs):
            OPS.append(("write", gs.name, tbl))
            if tbl == "row_map":
                for j, e, v in upd:
                    if v < 0:
                        self.dmap[j].pop(e, None)
                    else:
                        self.dmap[j][e] = v
        ns._write = write
        for name in ("_plan_start_waiting", "_plan_stray", "_read_done", "_det_land_promo", "_due", "det_prompt_sub"):
            setattr(ns, name, types.MethodType(getattr(R.Residency, name), ns))
        land = ns._det_land_promo
        self.uses = {}                                        # (forward, buffer) -> landings: a buffer's turns a forward

        def land_logged(j, row, *a):
            key = (self.S, ns.flight[(j, row)][2])
            self.uses[key] = self.uses.get(key, 0) + 1
            return land(j, row, *a)
        ns._det_land_promo = land_logged
        self.ns = ns
        self.dmap = [{int(e): int(ns.row_of[j][e]) for e in np.nonzero(ns.resident[j])[0]} for j in range(n)]
        self.score = np.zeros((n, E), dtype=np.int64)
        self.hot = [self.rng.choice(E, 64, replace=False) for _ in layers]
        self.n_tick_land = 0

    def scores_step(self, moving, prompt=False):
        self.score = (self.score * 60000) >> 16
        if not moving:
            return
        for j in range(len(self.hot)):
            if self.rng.random() < 0.05 or prompt:                # (a prompt moves the hot set more: a new text)
                self.hot[j][self.rng.integers(64, size=16 if prompt else 1)] = self.rng.integers(E, size=16 if prompt else 1)
            ids = self.rng.choice(self.hot[j], 48 if prompt else 12)
            self.score[j, ids] += self.rng.integers(1, 1 << 30, size=ids.size)

    def forward(self, moving=True):
        """One forward: (a prompt forward's sub-ticks), then the tick (mirrors _tick_det's landing loop and submission)."""
        ns, S = self.ns, self.S
        prompt = bool(self.every) and moving and S % self.every >= self.every - 4   # (four chunks in a row: a prompt)
        if prompt and self.sub:
            ns.det_step = S                                       # (this forward's tick)
            for layer in range(1, 8 * self.sub + 1):              # the forward's MoE layers (sub-ticks: R.PROMPT_SUB)
                self.now = S + layer / (8 * self.sub + 1)
                if ns.det_prompt_sub(layer, 1) or (layer % R.PROMPT_SUB == 0 if R.PROMPT_SUB else False):
                    bad = self.check()
                    if bad:
                        return [f"layer {layer} of forward {S}: " + x for x in bad[:3]]
        self.now = S + 1.0
        ns.det_step = S + 1
        ns.sub_ev, ns.sub_evs = None, []                          # (as _tick_det: the next forward's own chain)
        upd, merged = [], []
        for k in ns._due(S):                                      # (the tick's landing loop, K31_RES_DET_SOFT)
            if not ns._read_done(k, None):
                ns.plan_late.setdefault(k, ns.det_apply[k])
                ns.det_apply[k] = S + 1
                continue
            del ns.det_apply[k]
            if k in ns.plan_late:
                ns.n_late[0] += 1
                ns.ticks_late[0] += S - ns.plan_late.pop(k)
            buf = ns.flight[(k[1], k[2])][2]
            ns._det_land_promo(k[1], k[2], MAIN, merged, upd, [], [], [])
            if buf not in ns.free and buf not in merged:
                merged.append(buf)
            self.n_tick_land += 1
        ns.free += merged
        for j, e, v in R._last(upd):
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
            out = self.plan.step(12, self.score.copy(), big=big)
            ns.plan_wait += [(j, e, v, land) for (uu, j, e, v, land) in out["decided"] if uu == self.me]
            ns._plan_start_waiting(jobs, S, self.score.copy())
        for job in jobs:
            j, e_in, row, v_out = job[:4]
            buf = ns.free.pop()
            ns.flight[(j, row)] = (e_in, ns.pool.submit(None, j, e_in, buf, -1, row, None), buf, -1, v_out)
            ns.det_apply[(1, j, row)] = job[4]
        self.scores_step(moving, prompt)
        self.big = prompt
        self.S += 1
        return self.check()

    def check(self, exact_now=False):
        ns, bad = self.ns, []
        for j in range(len(self.dmap)):
            res = set(np.nonzero(ns.resident[j])[0].tolist())
            if res != set(np.nonzero(ns.row_of[j] >= 0)[0].tolist()):
                bad.append(f"layer {j}: resident != row_of")
            for e in res:
                if ns.res[j].get(int(ns.row_of[j][e])) != e or self.dmap[j].get(e) != int(ns.row_of[j][e]):
                    bad.append(f"layer {j}: resident {e} not at its row in res / the device map")
            rows = list(self.dmap[j].values())
            if len(rows) != len(set(rows)):
                bad.append(f"layer {j}: a row mapped twice")
            for e, r in self.dmap[j].items():
                if e in res:
                    continue
                f = ns.flight.get((j, r))
                if f is None or f[4] != e:
                    bad.append(f"layer {j}: {e} mapped to row {r} without being resident or a victim in flight")
            if (ns.resident[j] & ~self.o.owned(self.me)[j]).any():
                bad.append(f"layer {j}: a peer expert held")
        if exact_now:
            ex = self.plan.exact(self.me)
            for j in range(len(self.dmap)):
                if set(self.dmap[j]) != set(np.nonzero(ex[j])[0].tolist()):
                    bad.append(f"layer {j}: mapped set != the plan's exact set")
        return bad


def run(seed, dseed, me, rate, sub, forwards=900, buffers=8):
    sim = Sim(seed, dseed, me, rate, sub, buffers=buffers)
    bad, hashes = [], []
    for _ in range(forwards):
        b = sim.forward()
        hashes.append(sim.plan.hash())
        if b and not bad:
            bad = [f"forward {sim.S}: " + x for x in b[:3]]
    for _ in range(300):                                          # scores frozen, fast reads: everything lands
        sim.rate = 1e6
        b = sim.forward(moving=False)
        if b and not bad:
            bad = [f"drain {sim.S}: " + x for x in b[:3]]
    end = sim.check(exact_now=True)
    return sim, bad, end, hashes


# 1. mid-forward landings, 2. the plan with a slow drive: (sub-ticks every 8 layers, landing from the next forward on, the
# host 1 sub-tick ahead) as window PB2 ran it, and (every 4, K31_RES_PROMPT_SAME: landing in the same forward, 2 ahead)
landed_sub, late, same_fwd = {}, {}, {}
for SUBL, SAME, LAG in ((8, False, 1), (4, True, 2)):
    R.PROMPT_SUB, R.PROMPT_SAME, R.PROMPT_LAG = SUBL, SAME, LAG
    tag = f"every {SUBL}, same {int(SAME)}, lag {LAG}"
    for me in (0, 1):
        sim, bad, end, _ = run(5, 50 + me, me, rate=60.0, sub=11)
        ns = sim.ns
        landed_sub[(SUBL, me)] = sum(1 for v in sim.uses.values() if v > 1)   # (forward, buffer) pairs used twice or more
        late[(SUBL, me)] = ns.n_late[0]
        same_fwd[(SUBL, me)] = getattr(ns, "n_sub_same", 0)                  # (read and landed inside one forward)
        check(f"1. ({tag}) station {'AB'[me]}: invariants after every sub-tick and tick", not bad,
              "; ".join(bad) or f"sub-ticks {ns.n_sub}, landed at sub-ticks {ns.n_sub_land}, at ticks {sim.n_tick_land}")
        check(f"1. ({tag}) station {'AB'[me]}: the sub-ticks land the prompt's promotions; the end is the plan's exact set",
              ns.n_sub_land > sim.n_tick_land // 4 and ns.n_sub_land > 0 and not end and not ns.flight and not ns.plan_wait,
              f"sub-tick landings {ns.n_sub_land}, tick landings {sim.n_tick_land}; {end[:2]}")
    sa, ba, ea, ha = run(9, 70, 0, rate=60.0, sub=11)
    sb, bb, eb, hb = run(9, 71, 0, rate=6.0, sub=11)       # (below 8 buffers a forward: the drive, not the buffers, binds)
    nd = sum(x != y for x, y in zip(ha, hb))
    check(f"2. ({tag}) two stations (drives 60 and 6 reads a forward, other read delays): the same plan hash at every "
          f"tick", nd == 0 and len(ha) == len(hb) and not ba and not bb, f"{nd} of {len(ha)} differ")
    check(f"2. ({tag}) their realizations differ (the slow drive lands later)",
          (sa.ns.n_late, sa.ns.n_sub_land) != (sb.ns.n_late, sb.ns.n_sub_land),
          f"A late {sa.ns.n_late[0]} sub {sa.ns.n_sub_land}, B late {sb.ns.n_late[0]} sub {sb.ns.n_sub_land}")
check("1. landing in the same forward (every 4, same 1): a buffer serves two promotions or more in a forward, which landing "
      "from the next forward on (every 8) never does", all(landed_sub[(4, me)] > 0 == landed_sub[(8, me)] for me in (0, 1)),
      f"(forward, buffer) pairs with two landings or more: {landed_sub}")
check("1. landing in the same forward: the sub-ticks land promotions whose reads a sub-tick of the same forward started "
      "(the residency line's count), none without it", all(same_fwd[(4, me)] > 0 == same_fwd[(8, me)] for me in (0, 1)),
      f"{same_fwd}")
check("1. landing in the same forward: fewer promotions land late than landing from the next forward on",
      all(late[(4, me)] < late[(8, me)] for me in (0, 1)), f"late landings {late}")
R.PROMPT_SUB, R.PROMPT_SAME, R.PROMPT_LAG = 0, False, 1
sim0, bad0, end0, _ = run(5, 50, 0, rate=60.0, sub=0)
check("1. without sub-ticks the same stream lands at the ticks only (the reference)", sim0.ns.n_sub_land == 0 and not bad0
      and not end0, f"{bad0[:2]} {end0[:2]}")
R.PROMPT_SUB, R.PROMPT_SAME, R.PROMPT_LAG = 4, True, 2

# 3. stream order; capture; the switch off
sim = Sim(3, 33, 0, rate=1e6, sub=0)
for _ in range(400):                                             # up to a tick that leaves promotions in flight
    sim.forward()
    if any(k[0] == 1 for k in sim.ns.det_apply):
        break
ns = sim.ns
ns.det_step = max(a for k, a in ns.det_apply.items() if k[0] == 1)   # (a later forward's sub-tick: they are due)
sim.now = ns.det_step + 0.5                                      # (and their reads are done)
pending = [k for k in ns._due(ns.det_step) if k[0] == 1]
OPS.clear()
landed = ns.det_prompt_sub(8, 1)                                 # (layer 8 of first layer 1: a sub-tick)
ops = list(OPS)
ws = [i for i, o in enumerate(ops) if o[:3] == ("wait_stream", "res", "main")]
wr = [i for i, o in enumerate(ops) if o[0] in ("write", "merge")]
rec = [i for i, o in enumerate(ops) if o[0] == "record" and o[1] == "res"]
we = [i for i, o in enumerate(ops) if o[0] == "wait_event" and o[1] == "main"]
ok = landed > 0 and ws and wr and rec and we and ws[0] < min(wr) and max(wr) < rec[-1] < we[-1] and \
    ops[we[-1]][2] == ops[rec[-1]][2]
check("3. stream order: res waits for main, then merges and map writes on res, an event after them, main waits for it",
      ok, f"landed {landed} of {len(pending)} due; ops {[o[:2] for o in ops][:12]}")
ns.sub_ev, ns.sub_evs = None, []                                 # (a new forward: three sub-ticks, lag 2)
OPS.clear()
for layer in (4, 8, 12):
    ns.det_prompt_sub(layer, 1)
recs = [o[2] for o in OPS if o[0] == "record" and o[1] == "main"]
syncs = [o[1] for o in OPS if o[0] == "synchronize"]
check("3. the lag: the third sub-tick waits for the first's point, the first two wait for nothing",
      len(recs) == 3 and syncs == [recs[0]], f"points {recs}, waits {syncs}")
before = (dict(ns.det_apply), list(ns.free), {k: v[:1] for k, v in ns.flight.items()}, ns.n_sub)
OPS.clear()
CAPTURING[0] = True
r1 = ns.det_prompt_sub(16, 1)
CAPTURING[0] = False
check("3. while a graph is captured: nothing queued, nothing changed",
      r1 == 0 and not OPS and before == (dict(ns.det_apply), list(ns.free), {k: v[:1] for k, v in ns.flight.items()}, ns.n_sub))
R.PROMPT_SUB = 0
OPS.clear()
r2 = ns.det_prompt_sub(16, 1)
check("3. the switch off (K31_RES_PROMPT_SUB 0): nothing queued, nothing changed",
      r2 == 0 and not OPS and before == (dict(ns.det_apply), list(ns.free), {k: v[:1] for k, v in ns.flight.items()}, ns.n_sub))
print("PROMPT SUB CPU: " + ("PASS" if not fails else f"FAIL ({len(fails)})"), flush=True)
sys.exit(1 if fails else 0)
