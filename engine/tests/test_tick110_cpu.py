"""CPU check of 1.10's tick items (k31_engine/residency.py, K31_RES_DET's _tick_det), on test_bank_own_cpu.py's simulated
station (its K31_BANK_OWN form: rows, band, bank, the RTX band's feed and hand-feed, reads and band entries late or
failing, scores that drift like a conversation's), the engine's own Residency methods throughout:
  batch   K31_RES_TICK_BATCH (one merge launch a tick, one fused map write, the band index) against one merge launch a
          promotion with the band index, and that against 1.9's band search: the same station after every tick (the
          device maps and what every row holds), the same landing hash and counters; one merge launch a tick that
          merged, no expert twice in a fused map write, every mapped place holding its expert's weights
  wait    K31_RES_SCORE_WAIT=late against early (with K31_RES_PROMPT's early wait, as the duo runs): the same station after
          every tick and the same landing hash; on a decision tick the wait for the scores comes before its merges
          (early) or after them (late)
  caps    K31_LAND_DEC=2 / K31_LAND_DEC_BAND=3 with K31_LAND_MAX=4: a decode decision tick lands at most 2 promotions and 3
          band entries, the others at most 5 promotions; the caps bind and the station keeps up; _land_caps' table
  age     K31_RES_SCORE_AGE=2: every decode decision reads the scores snapshotted two ticks before (1: the tick before);
          the invariants hold; det_source's table
  python3 tests/test_tick110_cpu.py      (in the image, no GPU; "TICK110 CPU: ALL PASS")"""
import contextlib
import os
import sys
import types

os.environ["K31_RES_LOG_S"] = "1e9"
os.environ["K31_HAND_FEED"] = "1"
os.environ["K31_BAND_FEED"] = "0.4"
os.environ["K31_BAND_SWAP"] = "1"
os.environ["K31_ACCEPTED"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

TICKS = int(os.environ.get("T_TICKS", "4000"))
E, N, NROW, NBAND = 896, 5, 60, 110
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


NOW = [0]                                                       # the tick being run


class Event:
    """Recorded at tick t: done from tick t + lag on (lag 0: the GPU is always past it; synchronize() waits)."""
    lag = 0

    def __init__(self):
        self.t = None

    def record(self, s=None):
        self.t = NOW[0]

    def query(self):
        return self.t is not None and NOW[0] >= self.t + self.lag

    def synchronize(self):
        OPS.append(("sync", _tick_now(), getattr(self, "tag", None)))


class Stream:
    def __init__(self, *a, **k):
        pass

    def wait_stream(self, s):
        pass

    def wait_event(self, e):
        pass


MAIN = Stream()
torch.cuda.stream = lambda s: contextlib.nullcontext()
torch.cuda.Event = Event
torch.cuda.Stream = Stream
torch.cuda.current_stream = lambda dev=None: MAIN
stager = types.ModuleType("k31_engine.stager")
sys.modules["k31_engine.stager"] = stager
OPS = []                                                        # ("merge" / "sync", tick, tag): the wait's place in a tick


def _tick_now():
    return SIM[0].r.det_step - 1 if SIM[0] is not None else -1


# K31_RES_TICK_BATCH's kernels, simulated: merge_rows lands each record as the per-promotion merge does, scatter_maps
# writes its entries into the station's device maps (and counts an expert named twice in one table)
st2 = types.ModuleType("k31_engine.stager2")
st2.MROWS, st2.TABS = 64, 4
st2.active = lambda layout, mod=None: True
st2._row = lambda mod, row: ([("row", mod, row, k) for k in range(4)], False)


def _merge_rows(recs, layout, six, blocks=152):
    SIM[0].n_launch += 1
    if not 0 < len(recs) <= st2.MROWS:
        SIM[0].expect(False, f"merge_rows with {len(recs)} records")
    for hi, lo, bases in recs:
        if hi[1] != lo[1] or any(b[1:3] != bases[0][1:3] for b in bases):
            SIM[0].expect(False, f"merge_rows: a record's buffers or row starts disagree: {hi} {lo} {bases}")
        SIM[0].merge(hi, lo, bases[0][1], bases[0][2])


def _scatter(q_ptr, n, tables):
    SIM[0].scatter(q_ptr, n, tables)


st2.merge_rows, st2.scatter_maps = _merge_rows, _scatter
sys.modules["k31_engine.stager2"] = st2
from k31_engine import residency as R  # noqa: E402
from k31_engine import owner as O  # noqa: E402

hook = types.ModuleType("k31_engine.hook")                      # (residency imports small names from it)
hook.LAM, hook._STEPS, hook._DEF, hook._BAND = 0.97, [0], {"count": None}, {"gb": None}
sys.modules["k31_engine.hook"] = hook

SIM = [None]
stager.extract_hi2 = lambda mod, row, layout, buf, blocks=0: SIM[0].extract(mod, row, buf)
stager.merge = lambda hi, lo, mod, row, layout, blocks=0: SIM[0].merge(hi, lo, mod, row)


class Fut:
    def __init__(self, at, run, fail, out):
        self.at, self.run, self.fail, self.out, self.ran = at, run, fail, out, False

    def _go(self):
        if not self.ran:
            self.ran = True
            if not self.fail:
                self.run()

    def done(self):
        if NOW[0] >= self.at:
            self._go()
            return True
        return False

    def result(self):                                           # (waits: the read ends now at the latest)
        self._go()
        if self.fail:
            raise OSError("simulated read failure")
        return self.out


class Ptr:
    def __init__(self, p):
        self.p = p

    def data_ptr(self):
        return self.p


class Sim:
    """One station: N layers, its own half of the experts by the lockstep's owner table."""

    def __init__(self, seed, own_bank, det, fail=0.0, dup_fix=True, late=0.3, cpu=False, hand=True, batch=False):
        self.rng = np.random.default_rng(seed)
        self.fail, self.late = fail, late
        self.bad, self.dups, self.n_extract, self.n_merge, self.n_hi_drive = [], 0, 0, 0, 0
        self.lost = []                                          # band slots not accounted for (check 4)
        R.BANK_OWN = own_bank
        R.HAND_FEED = hand
        R.DET = det
        R.DET_SOFT = True
        R._last = _LAST if dup_fix else (lambda u: u)
        r = self.r = R.Residency.__new__(R.Residency)
        layers = list(range(1, N + 1))
        own = O.Owners(layers, 0.5)
        me = 1
        self.mine = own.table == me
        rank = [np.concatenate([p := self.rng.permutation(np.nonzero(self.mine[j])[0]),
                                self.rng.permutation(np.nonzero(~self.mine[j])[0])]) for j in range(N)]
        rows = [rank[j][:NROW] for j in range(N)]
        band = [rank[j][NROW:NROW + NBAND] for j in range(N)]
        G = [int(self.mine[j].sum()) if own_bank else 300 + 20 * j for j in range(N)]
        bank = [np.nonzero(self.mine[j])[0] if own_bank else rank[j][NROW + NBAND:NROW + NBAND + G[j]] for j in range(N)]
        self.row = [dict(zip(range(128, 128 + NROW), sorted(rows[j].tolist()))) for j in range(N)]   # row -> whose weights
        self.bank = [dict(enumerate(bank[j].tolist())) for j in range(N)]                     # slot -> whose record
        self.band = [dict(enumerate(band[j].tolist())) for j in range(N)]                     # band slot -> whose record
        self.buf, self.wb, self.ringrec = {}, {}, {}
        self.hidden = {}
        # ---- the Residency's state, as __init__ leaves it
        r.idx = layers
        r.st = [types.SimpleNamespace(idx=L, mod=j, bank=bank[j].tolist(), ring_ok=False,
                                      bank_cpu=[_BankSlot(self, j, s) for s in range(G[j])])
                for j, L in enumerate(layers)]
        r.P, r.dev, r.native, r.store, r.layout, r.merge_ok, r.k2 = 0.25, None, "", "", {"record_bytes": 1}, True, False
        r.cpu_merge, self.n_row = cpu, 0
        r.RL, r.n_wb_bad, r.write_expert = 1, 0, None
        nf = R.MAX_FLIGHT
        r.bufs = [(Ptr(("hi", b)), Ptr(("lo", b))) for b in range(nf)]
        r.buf_ev, r.free = [None] * nf, list(range(nf))
        r.PB, r.bank_own = 0.0 if own_bank else 0.2, own_bank
        r.Gl = np.array(G, dtype=np.int64)
        r.G = int(r.Gl.max())
        r.bank_slot = np.full((N, E), -1, dtype=np.int64)
        r.bank_owner = np.full((N, r.G), -1, dtype=np.int64)
        for j in range(N):
            for s, e in enumerate(bank[j].tolist()):
                r.bank_slot[j, e], r.bank_owner[j, s] = s, e
        r.bank_ref = np.zeros((N, r.G), dtype=np.int64)
        r.bank_gen = np.zeros((N, r.G), dtype=np.int64)
        r.bank_busy = np.zeros((N, r.G), dtype=bool)
        for j in range(N):
            r.bank_busy[j, r.Gl[j]:] = True
        r.bank_coming = np.zeros((N, E), dtype=bool)
        r.band_slot = np.full((N, E), -1, dtype=np.int64)
        for j in range(N):
            for s, e in enumerate(band[j].tolist()):
                r.band_slot[j, e] = s
        r.banded = r.band_slot >= 0
        r.band_pending, r.band_wait, r.ring_copy, r.feed_bjobs = {}, [], [], []
        r.band_coming = np.zeros((N, E), dtype=bool)
        r.band_ok = np.ones(N, dtype=bool)
        r.band_free = [[] for _ in range(N)]
        r.rec_ring, r.ring_free = object(), list(range(8))
        for k in ("n_bswap", "n_bswap_ok", "n_bswap_skip", "n_ring", "n_ring_drive", "n_ring_err", "n_handfree",
                  "n_handfeed", "n_handfeed_ok", "n_feed", "n_feed_ok", "n_feed_fail", "n_feed_refill", "n_feed_drop",
                  "n_bank", "n_wb", "n_wb_evict", "n_acc", "acc_seen", "eager_tokens", "ring_head", "ring_tail",
                  "n_done", "n_bytes", "n_read_err", "det_step", "det_tok", "n_tick", "tick_s", "n_done_log",
                  "bytes_log", "job_s", "n_plan_wait", "n_plan_drop", "n_plan_net", "ring_rows", "n_band_back",
                  "n_band_unfit", "n_band_err"):
            setattr(r, k, 0)
        r.cw, r.fcredit, r.bcredit, r.credit = np.ones(N), np.zeros(N), np.zeros(N), np.zeros(N)
        r.bank_flight, r.flight, r.wb_flight, r.wb_held = {}, {}, [], []
        r.row_map, r.bank_map, r.band_map, r.bank_map_wing, r.wing_mask = "row", "bank", "band", None, None
        r.skip, r.own_drain, r.hold, r.accepted, r.workers = ~self.mine, False, False, True, 8
        r.swap_wb = not own_bank
        nwb = 16 if r.swap_wb else 0
        r.wb_bufs, r.wb_free = [_Wb(b) for b in range(nwb)], list(range(nwb))
        r.wb_stream = Stream()
        r.last_scores = r.last_stats = r.rstream = r.tick_ev = r.plan = r.plan_set = None
        r.det_apply, r.det_ring_step, r.det_acks, r.det_log, r.plan_late = {}, [-1] * R.RING, {}, [], {}
        r.n_late, r.ticks_late, r.plan_wait, r.plan_trace = [0, 0, 0], [0, 0, 0], [], []
        r.score = torch.zeros((N, E), dtype=torch.float32)
        r.stats = torch.zeros((N, 6), dtype=torch.int32)
        r.acc = torch.zeros(1, dtype=torch.int64)
        mk = lambda: (torch.zeros((N, E)), torch.zeros((N, 6), dtype=torch.int32), torch.zeros(1, dtype=torch.int64))  # noqa: E731
        r.ring, r.snap = [mk() for _ in range(R.RING)], [mk() for _ in range(R.RING)]
        r.ring_ev, r.side = [None] * R.RING, Stream()
        r.row_of = [np.full(E, -1, dtype=np.int64) for _ in range(N)]
        r.res = []
        for j in range(N):
            for row, e in self.row[j].items():
                r.row_of[j][e] = row
            r.res.append(dict(self.row[j]))
        r.resident = np.stack([x >= 0 for x in r.row_of])
        r.coming_m = np.zeros_like(r.resident)
        r.Hl = np.full(N, NROW, dtype=np.int64)
        r.H = NROW
        r.t_log = 1e18
        r.batch, r.batch_maps, r._mq, r.land_hash, self.n_launch, self.ndup_fused = batch, None, None, 0, 0, 0
        if batch:                                               # (K31_RES_TICK_BATCH: small slots, so a tick splits)
            r.batch_maps = {"cap": 64, "pin": [None] * 4, "np": [np.zeros((64, 4), dtype=np.int32) for _ in range(4)],
                            "dev": [Ptr(("slot", k)) for k in range(4)], "ev": [None] * 4, "head": 0}
        r.pool = self
        r.band_cmd = self
        r._write = self.write_map
        r._read_error = self.read_error
        # ---- the device's maps
        self.dev = {"row": np.stack(r.row_of).copy(), "band": r.band_slot.copy(), "bank": r.bank_slot.copy()}
        if own_bank:
            self.dev["bank"][r.banded] = -1
        self.seq, self.cmds = 0, {}
        self.pop = np.stack([self.rng.permutation(E) for _ in range(N)])        # what the conversation picks, by rank
        self.w = 1.0 / np.arange(1, E + 1) ** 0.9
        self.w /= self.w.sum()

    # ---- what the Residency calls
    def read_error(self, what, j, e, ex):
        self.r.n_read_err += 1

    def lag(self):
        return 1 + (int(self.rng.integers(2, 25)) if self.rng.random() < self.late else int(self.rng.integers(0, 3)))

    def submit(self, fn, *a):
        name = fn.__name__
        failing = self.rng.random() < self.fail
        at = NOW[0] + self.lag()
        if name == "_job":
            j, e, buf, slot, row, free = a
            self.buf[buf] = None
            self.expect((free is not None) == r_cpu(self), "a row's job without the event its copies wait for")
            if r_cpu(self) and not failing:                     # (K31_MERGE_CPU: the copies may start at once)
                self.row[j][row] = None
            if slot >= 0:
                self.expect(self.bank[j].get(slot) == e, f"promotion of {j},{e}: bank slot {slot} holds {self.bank[j].get(slot)}")
            else:
                self.n_hi_drive += 1

            def run():
                if slot >= 0:
                    self.expect(self.bank[j].get(slot) == e, f"promotion of {j},{e}: bank slot {slot} changed under it")
                self.buf[buf] = e
                if r_cpu(self):
                    self.n_row += 1
                    self.row[j][row] = e
        elif name == "_bank_job":
            j, e, slot, _ev = a
            self.bank[j][slot] = None                           # being written from now on

            def run():
                self.bank[j][slot] = e
        elif name == "_ring_copy":
            j, b, row = a
            e = self.bank[j].get(b)
            self.ringrec[row] = None

            def run():
                self.expect(e is not None and self.bank[j].get(b) == e, f"ring copy of layer {j} slot {b} changed under it")
                self.ringrec[row] = e
        else:
            raise AssertionError(name)
        return Fut(at, run, failing, (Event(), 1) if name == "_job" else 1)

    def post(self, idx, e, slot, rec=0):
        self.seq += 1
        j = idx - 1
        self.expect(not (self.dev["band"][j] == slot).any(), f"band entry into slot {slot} of layer {j}, still mapped")
        if rec:
            self.expect(self.ringrec.get(rec - 1) == e, f"band entry of {j},{e}: the ring row holds {self.ringrec.get(rec - 1)}")
        self.band[j][slot] = None
        self.cmds[self.seq] = (NOW[0] + self.lag(), j, e, slot, self.rng.random() >= self.fail)
        return self.seq

    def poll(self):
        out = []
        for s, (at, j, e, slot, ok) in sorted(self.cmds.items()):
            if NOW[0] >= at:
                del self.cmds[s]
                if ok:
                    self.band[j][slot] = e
                out.append((s, 1 if ok else int(self.rng.integers(2, 4))))   # not entered: unfit (2) or failed (3)
        return out

    def in_flight(self):
        return len(self.cmds)

    def extract(self, j, row, wb):
        self.n_extract += 1
        self.wb[wb.b] = self.row[j].get(row)

    def merge(self, hi, lo, j, row):
        self.n_merge += 1
        OPS.append(("merge", _tick_now()))
        self.expect(self.buf.get(hi[1]) is not None, "merge of a buffer that was not read")
        self.row[j][row] = self.buf.get(hi[1])

    def scatter(self, q_ptr, n, tables):
        """stager2.scatter_maps, simulated: n entries (table, layer, expert, value) from the batch's pinned slot"""
        q = self.r.batch_maps["np"][q_ptr[1]][:n]
        seen = set()
        for t, j, e, v in q.tolist():
            if (t, j, e) in seen:
                self.ndup_fused += 1
                continue
            seen.add((t, j, e))
            self.dev[tables[t]][j, e] = v

    def write_map(self, table, upd, stream):
        keys = [(int(j), int(e)) for j, e, _ in upd]
        self.dups += len(keys) - len(set(keys))
        seen = set()
        for (j, e), (_, _, v) in zip(keys, upd):                # (an entry twice: the worst case, the first one stays)
            if (j, e) not in seen:
                self.dev[table][j, e] = v
                seen.add((j, e))

    # ---- checks
    def expect(self, ok, what):
        if not ok and len(self.bad) < 2000:
            self.bad.append((NOW[0], what))

    def forward(self):
        """What the next forward reads: every mapped place holds the expert it is mapped for."""
        for name, places in (("row", self.row), ("bank", self.bank), ("band", self.band)):
            m = self.dev[name]
            for j in range(N):
                es = np.nonzero(m[j] >= 0)[0]
                wrong = [int(e) for e in es.tolist() if places[j].get(int(m[j, e])) != e]
                if wrong:
                    self.expect(False, f"{name} map, layer {j}: {wrong[:3]} -> {[int(m[j, e]) for e in wrong[:3]]} holding "
                                       f"{[places[j].get(int(m[j, e])) for e in wrong[:3]]}")
        r = self.r
        for j in range(N):                                      # 4. each band slot mapped, free or in flight, once
            held = [int(x) for x in r.band_slot[j][r.band_slot[j] >= 0]] + [int(x) for x in r.band_free[j]] + \
                [int(w[3]) for w in r.band_wait if int(w[1]) == j] + \
                [int(v[2]) for v in r.band_pending.values() if int(v[0]) == j] + \
                [int(c[1][3]) for c in r.ring_copy if int(c[1][1]) == j]
            if sorted(held) != list(range(NBAND)) and len(self.lost) < 2000:
                self.lost.append((NOW[0], j, NBAND - len(set(held)), len(held) - len(set(held))))
        if r.bank_own:
            band, bank = self.dev["band"] >= 0, self.dev["bank"] >= 0
            self.expect(bool((bank == (self.mine & ~band)).all()), "the bank map is not the own experts outside the band")

    def step(self):
        rng, r = self.rng, self.r
        if rng.random() < 0.01:                                 # the conversation turns: some ranks change hands
            for j in range(N):
                k = rng.permutation(E)[:200]
                self.pop[j, np.sort(k)] = self.pop[j, k]
        tok = int(rng.integers(1, 5))
        sc = r.score.numpy()
        sc *= 0.5 ** (tok / 32)
        for j in range(N):
            e = self.pop[j, rng.choice(E, size=8 * tok, p=self.w)]
            e = e[self.mine[j, e]]
            np.add.at(sc[j], e, rng.random(e.size).astype(np.float32) ** 2)
        r.acc += tok
        NOW[0] += 1
        r.tick(5)
        self.forward()


def r_cpu(sim):
    return sim.r.cpu_merge


class _BankSlot:
    """st.bank_cpu[slot] as a write-back's copy target."""

    def __init__(self, sim, j, s):
        self.sim, self.j, self.s = sim, j, s

    def copy_(self, src, non_blocking=False):
        sim, j, s = self.sim, self.j, self.s
        sim.bank[j][s] = sim.wb[src.b]                          # (visible at once; the host maps it only once landed)


class _Wb:
    def __init__(self, b):
        self.b = b


_LAST = R._last


# ---------------------------------------------------------------------------------------------------- 1.10's tick
T = int(os.environ.get("T_TICKS", "1500"))
R.Residency._map_ok = staticmethod(lambda t: isinstance(t, str))   # (the simulated device maps are named, not tensors)
_SC = R.Residency._score_copy
SNAP = {}


def _tagged_score_copy(self, main, slot):
    _SC(self, main, slot)
    self.ring_ev[slot].tag = "score"                            # (the scores' wait: OPS's "sync" with this tag)
    SNAP[self.det_step - 1] = self.score.numpy().copy()         # (what tick S's snapshot holds)


R.Residency._score_copy = _tagged_score_copy
_SA = R.Residency._swaps_all
USED = []


def _swaps_all(self, scores, upd, jobs):
    USED.append((self.det_step - 1, np.array(scores, copy=True)))
    return _SA(self, scores, upd, jobs)


R.Residency._swaps_all = _swaps_all


def digest(sim):
    """The station after a tick, as the next forward sees it: the device maps and what every row holds."""
    rows = tuple(tuple(sorted(sim.row[j].items(), key=lambda x: x[0])) for j in range(N))
    return hash((sim.dev["row"].tobytes(), sim.dev["band"].tobytes(), sim.dev["bank"].tobytes(), rows))


def counters(sim):
    r = sim.r
    return (r.n_done, r.n_bswap_ok, r.n_handfeed_ok, r.n_feed_ok, r.n_band_back, r.n_read_err, tuple(r.n_late),
            tuple(r.ticks_late), sim.n_merge, sim.n_extract, len(r.det_log))


def go(seed, ticks=T, batch=False, index=True, wait="early", age=1, land=(16, 0, 0), prompt=False, late=0.3, fail=0.03):
    R.BAND_INDEX = index
    R.SCORE_WAIT_LATE = wait == "late"
    R.SCORE_AGE = age
    R.LAND_MAX, R.LAND_DEC, R.LAND_DEC_BAND = land
    R.RES_PROMPT = prompt
    NOW[0] = 0
    Event.lag = 0
    OPS.clear()
    SNAP.clear()
    USED.clear()
    sim = SIM[0] = Sim(seed, True, (3, 3), fail, late=late, batch=batch)
    dig = []
    for _ in range(ticks):
        sim.step()
        dig.append(digest(sim))
    return sim, dig, list(OPS), dict(SNAP), list(USED)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


# det_source and _land_caps, as tables
R.SCORE_AGE, R.RES_PROMPT = 1, False
check("det_source: a decode decision reads the forward before (age 1)",
      R.det_source(3, 3, 0, 0, now=False, rows=0, age=1) == (True, False, 2) and
      R.det_source(4, 3, 0, 0, now=False, rows=0, age=1) == (False, False, 3))
check("det_source: K31_RES_SCORE_AGE=2 reads the forward before that",
      R.det_source(3, 3, 0, 0, now=False, rows=0, age=2) == (True, False, 1) and
      R.det_source(6, 3, 0, 0, now=False, rows=0, age=2) == (True, False, 4) and
      R.det_source(1, 1, 0, 0, now=False, rows=0, age=2) == (False, False, -1))
check("det_source: prompt decisions keep their scores whatever the age",
      R.det_source(4, 3, 0, 600, now=False, rows=512, age=2) == (True, True, 3) and
      R.det_source(4, 3, 600, 0, now=True, rows=512, age=2) == (True, True, 4))
R.DET = (3, 3)
tab = []
for lm, ld, lb in ((16, 0, 0), (16, 8, 0), (0, 8, 0), (16, 8, 30), (16, 0, 30), (4, 2, 3), (16, 16, 0), (16, 20, 0)):
    R.LAND_MAX, R.LAND_DEC, R.LAND_DEC_BAND = lm, ld, lb
    tab.append((R.Residency._land_caps(None, True), R.Residency._land_caps(None, False)))
check("_land_caps: K31_LAND_MAX alone; a decision tick's caps and the others' raised one; no cap stays none",
      tab == [((16, 0), (16, 0)), ((8, 0), (20, 0)), ((8, 0), (0, 0)), ((8, 30), (20, 0)), ((16, 30), (16, 0)),
              ((2, 3), (5, 0)), ((16, 0), (16, 0)), ((20, 0), (16, 0))], str(tab))
R.DET = (1, 3)
R.LAND_MAX, R.LAND_DEC, R.LAND_DEC_BAND = 16, 8, 0
check("_land_caps: a tick that always decides keeps K31_LAND_MAX", R.Residency._land_caps(None, True) == (16, 0))

# batch: the fused form against the per-promotion form, both against 1.9's band search
sa, da, oa, _sn, _u = go(11)
sb, db, ob, _sn, _u = go(11, batch=True)
sc, dc, _o, _sn, _u = go(11, index=False)
i = first_diff(da, db)
check("batch: the same station after every tick as a merge launch a promotion (both with the band index)", i is None,
      f"first differs after tick {i}")
i = first_diff(da, dc)
check("the band index: the same station after every tick as 1.9's search (one merge launch a promotion)", i is None,
      f"first differs after tick {i}")
check("batch: the same landing hash in all three", sa.r.land_hash == sb.r.land_hash == sc.r.land_hash,
      f"{sa.r.land_hash:x} {sb.r.land_hash:x} {sc.r.land_hash:x}")
check("batch: the same counters in all three", counters(sa) == counters(sb) == counters(sc),
      f"{counters(sa)} / {counters(sb)} / {counters(sc)}")
merge_ticks = {t for op, t, *_ in ob if op == "merge"}
check("batch: one merge launch a tick that merged, none without", sb.n_launch == len(merge_ticks) and sb.n_launch > T // 8,
      f"{sb.n_launch} launches, {len(merge_ticks)} ticks merged")
check("batch: no expert twice in a fused map write, every mapped place holds its weights, every band slot once",
      sb.ndup_fused == 0 and sb.dups == 0 and not sb.bad and not sb.lost, f"{sb.ndup_fused} {sb.dups} {sb.bad[:3]} {sb.lost[:3]}")
check("batch: busy enough to mean something (promotions, band entries, failed reads)",
      sa.n_merge > T // 4 and sa.r.n_handfeed_ok + sa.r.n_feed_ok > T // 8 and sa.r.n_read_err > 0,
      f"{sa.n_merge} merges, {sa.r.n_handfeed_ok + sa.r.n_feed_ok} band entries, {sa.r.n_read_err} failed reads")

# wait: late against early (K31_RES_PROMPT's early wait on, as the duo's profile runs)
se, de, oe, _sn, _u = go(12, prompt=True, wait="early")
sl, dl, ol, _sn, _u = go(12, prompt=True, wait="late")
i = first_diff(de, dl)
check("wait: late leaves the station the same after every tick as early", i is None, f"first differs after tick {i}")
check("wait: the same landing hash and counters", se.r.land_hash == sl.r.land_hash and counters(se) == counters(sl),
      f"{counters(se)} / {counters(sl)}")


def wait_order(ops):
    """Per decision tick that merged: whether a 'score' wait came before its first merge."""
    out = {}
    for op in ops:
        S = op[1]
        if S <= 0 or S % 3:
            continue
        if op[0] == "merge" and S not in out:
            out[S] = False
        elif op[0] == "sync" and op[2] == "score" and S not in out:
            out[S] = None                                       # (seen before any merge of S: decided below)
        elif op[0] == "merge" and out.get(S) is None:
            out[S] = True
    return {S: v for S, v in out.items() if v is not None}


we, wl = wait_order(oe), wait_order(ol)
check("wait: early waits before a decision tick's merges, late after them",
      len(we) > T // 12 and all(we.values()) and len(wl) > T // 12 and not any(wl.values()),
      f"early: {sum(we.values())} of {len(we)} before; late: {sum(wl.values())} of {len(wl)} before")

# caps: K31_LAND_DEC=2, K31_LAND_DEC_BAND=3, K31_LAND_MAX=4 (the others' cap 5); reads on time, nothing failing
sk, dk, _o, _sn, _u = go(13, land=(4, 2, 3), late=0.0, fail=0.0)
dl_ = sk.r.det_log
dd = [x for x in dl_ if len(x) > 5 and x[5]]
do = [x for x in dl_ if not (len(x) > 5 and x[5])]
check("caps: a decode decision tick lands at most 2 promotions and 3 band entries, the others at most 5 promotions",
      bool(dd) and max(x[1] for x in dd) <= 2 and max(x[3] for x in dd) <= 3 and max((x[1] for x in do), default=0) <= 5,
      f"decision ticks {len(dd)}: most {max((x[1] for x in dd), default=0)} promotions, "
      f"{max((x[3] for x in dd), default=0)} band entries; the others most {max((x[1] for x in do), default=0)}")
check("caps: they bind (decision ticks at their cap)", sum(1 for x in dd if x[1] == 2) > len(dd) // 4 and
      getattr(sk.r, "n_defer_band", 0) > 0, f"{sum(1 for x in dd if x[1] == 2)} of {len(dd)} at 2 promotions, "
      f"{getattr(sk.r, 'n_defer_band', 0)} band entries put off")
S_end = sk.r.det_step
over = [S_end - 1 - a for k, a in sk.r.det_apply.items() if k[0] == 1]
check("caps: the station keeps up (no promotion more than two periods overdue; mean lateness under two ticks)",
      max(over, default=0) <= 6 and sk.r.ticks_late[0] <= 2 * max(sk.r.n_late[0], 1),
      f"most overdue {max(over, default=0)}, {sk.r.n_late[0]} late landings over {sk.r.ticks_late[0]} ticks")
check("caps: every mapped place holds its weights, every band slot once", not sk.bad and not sk.lost and sk.dups == 0,
      f"{sk.bad[:3]} {sk.lost[:3]}")

# age: K31_RES_SCORE_AGE=2
sg, dg, _o, sng, ug = go(14, age=2)
bad_age = [S for S, sc_ in ug if S - 2 not in sng or not np.array_equal(sc_, sng[S - 2])]
check("age: every decode decision read the snapshot of two ticks before", len(ug) > T // 6 and not bad_age,
      f"{len(ug)} decision rounds, {len(bad_age)} not from S - 2 (first {bad_age[:3]})")
check("age: every mapped place holds its weights, every band slot once", not sg.bad and not sg.lost and sg.dups == 0,
      f"{sg.bad[:3]} {sg.lost[:3]}")
s1, d1, _o, sn1, u1 = go(15)
bad1 = [S for S, sc_ in u1 if S - 1 not in sn1 or not np.array_equal(sc_, sn1[S - 1])]
check("age 1: every decode decision read the snapshot of the tick before", len(u1) > T // 6 and not bad1,
      f"{len(u1)} decision rounds, {len(bad1)} not from S - 1")
print("TICK110 CPU: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
