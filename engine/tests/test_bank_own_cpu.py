"""CPU check of K31_BANK_OWN (docs/bank-own.md): thousands of ticks of the engine's own Residency._tick and _tick_det on a
simulated station (rows, band, Grace bank, read buffers, write-back buffers, the sidecar's record ring, each knowing
whose weights it holds), with reads and band entries that are late or fail and scores that drift like a conversation's.
After every tick, as the next forward would see it:
  1. every device map entry (rows, bank, band) names a place that holds that expert's weights, completely written;
  2. K31_BANK_OWN: each own expert is in the bank map exactly when it is not in the band's; nothing was extracted,
     written back or refilled; every promotion's 2-bit record came from the bank;
  3. no map write names an expert twice (an indexed write with an entry twice is undefined);
  4. every band slot is mapped, free or held by one entry in flight, exactly once: a band entry that is not entered
     (unfit: status 2, or failed: status 3, both simulated) gives its slot back (residency._band_ack, 12-14: before, a
     feed's or a swap's slot was lost for good).
The exclusive bank of one station (K31_BANK_OWN=0) runs the same checks, as a control. K31_MERGE_CPU (docs/merge-cpu.md):
the jobs write the rows themselves, at any time from their submission on; the same checks. K31_HAND_FEED=0: promoted band
members hand their slot to the evicted expert (band swaps, victim -1) instead of freeing it; the same checks.
  python3 tests/test_bank_own_cpu.py            (in the image, no GPU; "BANK OWN: ALL PASS")"""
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
        pass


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

    def __init__(self, seed, own_bank, det, fail=0.0, dup_fix=True, late=0.3, cpu=False, hand=True):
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
        self.expect(self.buf.get(hi[1]) is not None, "merge of a buffer that was not read")
        self.row[j][row] = self.buf.get(hi[1])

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


def run(name, seed, own_bank, det, fail, ticks=TICKS, dup_fix=True, quiet=False, cpu=False, hand=True):
    if os.environ.get("T_ONLY") and os.environ["T_ONLY"] not in name:      # (T_ONLY=text: only the runs it names)
        return None, ""
    NOW[0] = 0
    Event.lag = 0 if det else 1
    sim = SIM[0] = Sim(seed, own_bank, det, fail, dup_fix, cpu=cpu, hand=hand)
    for _ in range(ticks):
        sim.step()
        if len(sim.bad) > 50 and not quiet:
            break
    r = sim.r
    d = (f"({NOW[0]} ticks: {sim.n_row if cpu else sim.n_merge} promotions, {r.n_handfeed_ok} + {r.n_feed_ok} band entries, {sim.n_extract} extracts, "
         f"{r.n_bank} refills, {sim.n_hi_drive} 2-bit halves from the drive, {r.n_read_err} failed reads, {sim.dups} "
         f"entries twice in a map write, {r.n_band_back} band entries not entered ({r.n_band_unfit} unfit, "
         f"{r.n_band_err} failed), {r.n_bswap_ok} entered)")
    if quiet:
        return sim, d
    check(f"{name}: every mapped place holds its expert's weights", not sim.bad, f"{d} {sim.bad[:4]}")
    check(f"{name}: busy enough to mean something", (sim.n_row if cpu else sim.n_merge) > ticks // 4 and
          (r.n_handfeed_ok + r.n_feed_ok if hand else r.n_bswap_ok) > ticks // 8)
    if cpu:
        check(f"{name}: no merge kernel", sim.n_merge == 0, str(sim.n_merge))
    check(f"{name}: no map write names an expert twice", sim.dups == 0, str(sim.dups))
    check(f"{name}: every band slot mapped, free or in flight, once, after every tick", not sim.lost,
          f"(ticks, layer, lost, twice): {sim.lost[:4]}")
    if fail > 0:
        check(f"{name}: entries not entered, both kinds (their slots came back)", r.n_band_unfit > 0 and r.n_band_err > 0,
              f"{r.n_band_unfit} unfit, {r.n_band_err} failed")
    if own_bank:
        check(f"{name}: no extract, no refill, no 2-bit half from the drive",
              sim.n_extract == 0 and r.n_bank == 0 and sim.n_hi_drive == 0 and not r.bank_busy[:, :min(r.Gl)].any(), d)
        check(f"{name}: the bank is as it started", all((r.bank_owner[j, :r.Gl[j]] == np.nonzero(sim.mine[j])[0]).all()
                                                      for j in range(N)) and int(r.bank_ref.min()) >= 0)
    return sim, d


for det in (None, (3, 3)):
    tag = "_tick_det 3,3" if det else "_tick"
    run(f"K31_BANK_OWN, {tag}", 1, True, det, 0.0)
    run(f"K31_BANK_OWN, {tag}, failing reads", 2, True, det, 0.03)
    run(f"K31_MERGE_CPU, {tag}", 5, True, det, 0.0, cpu=True)
    run(f"K31_MERGE_CPU, {tag}, failing reads", 6, True, det, 0.03, cpu=True)
    run(f"the exclusive bank, {tag} (control)", 3, False, det, 0.0)
    run(f"K31_HAND_FEED=0 (band swaps), {tag}, failing reads and entries", 7, True, det, 0.03, hand=False)
sim, d = run("", 4, False, None, 0.0, quiet=True, dup_fix=False) if not os.environ.get("T_ONLY") else (None, "")
if sim is not None:
    print(f"     (what _last() prevents in _tick: {sim.dups} experts named twice in one map write in {NOW[0]} ticks and {sim.n_merge} "
      f"promotions; with the first of the two taking effect, {len(sim.bad)} wrong map entries seen, first {sim.bad[:2]})")
print("BANK OWN: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
