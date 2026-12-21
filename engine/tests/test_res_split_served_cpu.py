"""K31_RES_SPLIT under the served quality profile's own settings. Window SPLIT's first arm (12-20 05:19) died at its first
decode decision: _split_handoff refused the band feed, which the duo's policy file turns on (K31_BAND_FEED=0.25 in
policy-duo-open36.json's "env", exported by k31.sh up) and which no CPU test had set. CPU only, the engine's own
Residency._tick_det, _split_handoff / _split_commit, _decide_rest and det_prompt_sub on a simulated station
(test_tick110_cpu.py's: rows, the RTX band with its feed and hand-feed, the bank, reads and band entries done, late or
failing) with the replicated plan (owner.Plan, K31_RES_PLAN's integer scores) and a conversation of answer steps and
prompts:
  0. the settings: engine/profiles/duo-quality.env sourced as k31.sh up sources it, with window SPLIT's arm settings in the
     caller's environment (ltg3.sh arm_env0 a4fHq: late_env 4 unitk, K31_LATE_NOPREP=1, the residency trace, the split's
     three switches), then the policy file's "env" object for what is still unset; residency.py imported with exactly
     those (its import-time refusals pass). The band feed must be on in them (else this test no longer covers the case);
  1. exact: inline (K31_RES_SPLIT=0), deferred, the helper and the helper with K31_RES_SPLIT_CHECK=1 on one conversation,
     every read and band entry done by the next tick, failures by the job (alike in every form): every plan step (tick,
     tokens, scores, prompt flags, ordered swaps, hash), every start of this station's swaps (tick, scores, the swaps
     with rows and landing ticks), every bank / band decision (_decide_rest: tick, tokens, scores, entries with slot,
     victim and landing tick, refills) the same and in the same order; the station (device maps, rows, band, bank,
     credits, jobs and entries in flight, the plan and its queue) the same after every tick but the hand-off ticks; the
     plan words the same, a hand-off's one tick later; every decision committed, some by a prompt sub-tick; the band
     feed and the hand-feed busy;
  2. served timing: reads and entries late by up to 24 ticks and failing (the realization's own draws): no error, after
     every tick every mapped place holds its expert and every band slot is accounted for once, the plan's steps the
     same in all forms (the plan reads nothing measured), the band feed busy in all;
  3. bank refills (K31_BANK_OWN=0 and its write-backs): a. by the scores (K31_BANK_PROMOTE > 0, as the duo after a
     station served alone): nothing is handed off (a refill's victim must be a slot no started promotion reads, and a
     hand-off tick's starts would take those references before the commit chose), the station the same after every tick;
     b. only after acknowledged band entries: a decode tick with such refills queued decides inline, the others hand off,
     all decisions as 1;
  4. the engine's source: no refusal left in the hand-off; the tick and the prompt sub-tick commit before their landings;
     no hand-off with bank refills to decide; the decision's rest at its tick inline or at the commit;
  5. the default mode: 0-2 again in a child run under engine/profiles/duo.env with window SPLITD's offLq settings (no
     late tier; the decision tick as duo.env's default column sets it, since 2.0 quality mode's: the late wait, the
     batched landings with the band index, the plan hash in native code).
  python3 tests/test_res_split_served_cpu.py      (in the image, no GPU; "RES SPLIT SERVED CPU: ALL PASS")"""
import contextlib
import inspect
import json
import os
import re
import subprocess
import sys
import types
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.normpath(os.path.join(HERE, ".."))
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------------------------------------- 0. the settings
# K31_SPLIT_TEST_PROFILE: duo-quality (this run, window SPLIT's a4fHq: late_env 4 unitk, F1, the trace, the split, the
# helper and the check) or duo (the default mode, window SPLITD's offLq: its cores and stamps, the trace, the split and the
# check; run as a child at the end, residency.py's settings being fixed at import)
PROFILE = os.environ.get("K31_SPLIT_TEST_PROFILE", "duo-quality")
ARMS = {"duo-quality": {"K31_LATE": "1", "K31_LATE_LAG": "2", "K31_LATE_ANY": "1", "K31_LATE_SLOTS": "4",
                        "K31_LATE_CAP": "4", "K31_LATE_POST": "unitk", "K31_LATE_LOG_S": "15", "K31_POOL_THREADS": "32",
                        "K31_LS_WORD": "0", "K31_LS_RECV_NOFENCE": "0", "K31_LS_STAMPS": "1", "K31_LS_STAMP_MASK": "31",
                        "K31_LATE_NOPREP": "1", "K31_RES_TRACE": "1", "K31_RES_TRACE_DUMP_S": "60",
                        "K31_RES_SPLIT": "1", "K31_RES_SPLIT_HELPER": "1", "K31_RES_SPLIT_CHECK": "1"},
        "duo": {"K31_LS_CORE": "20", "K31_LS_VSPLIT_CORE": "21", "K31_LS_STAMPS": "1", "K31_LS_STAMP_MASK": "31",
                "K31_RES_TRACE": "1", "K31_RES_TRACE_DUMP_S": "60", "K31_RES_SPLIT": "1", "K31_RES_SPLIT_CHECK": "1"}}
ARM = ARMS[PROFILE]
TAG = "" if PROFILE == "duo-quality" else f" ({PROFILE})"


def served_env() -> dict:
    """What k31.sh up gives station B's engine in the arm: config.env (no residency setting there), the profile with the
    arm's settings in the caller's environment (k31.sh applies the caller's again after the profile), then the policy
    file's "env" object for the names still unset."""
    sh = ('cd "$1" || exit 2; shift; for kv in "$@"; do export "$kv"; done; '
          '_caller=$(export -p | grep -E "^declare -x K31_[A-Z0-9_]*=" || true); '
          f'. profiles/{PROFILE}.env > /dev/null || exit 3; eval "$_caller"; env -0')
    p = subprocess.run(["bash", "-c", sh, "bash", ENGINE] + [f"{k}={v}" for k, v in ARM.items()],
                       env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8"}, capture_output=True,
                       timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"{PROFILE}.env: exit {p.returncode}: {p.stderr.decode()[-400:]}")
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    pol = env.get("K31_POLICY", "")
    path = ENGINE + pol[len("/engine"):] if pol.startswith("/engine/") else pol
    if not os.path.exists(path):
        raise RuntimeError(f"the profile's policy file {pol} ({path}) is missing")
    for k, v in json.load(open(path)).get("env", {}).items():
        env.setdefault(str(k), str(v))
    return env


ENV = served_env()
for _k in [k for k in os.environ if k.startswith("K31_")]:
    del os.environ[_k]
for _k, _v in ENV.items():
    if _k.startswith("K31_"):
        if _v.startswith("/engine/") and not os.path.exists(_v):
            _v = ENGINE + _v[len("/engine"):]           # (outside the image's /engine mount)
        os.environ[_k] = _v
show = ("K31_DUO_MODE K31_POLICY K31_BAND_FEED K31_BANK_OWN K31_HAND_FEED K31_RES_PLAN K31_RES_DET K31_RES_SCORE_WAIT "
        "K31_RES_TICK_BATCH K31_FNV_NATIVE K31_LS_WORD K31_RES_PROMPT K31_RES_PROMPT_NOW K31_RES_PROMPT_SUB "
        "K31_RES_PROMPT_SAME K31_RES_PROMPT_BESIDE K31_RES_STREAM K31_WB_LATE K31_LAND_MAX K31_MERGE_CPU K31_PROMOTE "
        "K31_PROMOTE_FLIGHT K31_BANK_PROMOTE K31_RES_SPLIT K31_RES_SPLIT_HELPER K31_RES_SPLIT_CHECK").split()
print(f"the served settings{TAG}: " + " ".join(f"{k}={ENV.get(k, '-')}" for k in show), flush=True)
col_note = ""
if PROFILE == "duo-quality":
    mode_ok = ENV.get("K31_DUO_MODE") == "quality"
else:                                                   # (the default mode: no late tier, duo.env's default column)
    # (the column duo.env gives a start without the late tier, read from the profile itself: word mode, the commit split
    #  and the decision tick's three levers; since 2.0 the tick's are quality mode's, late, 1, 1. The served settings
    #  must be exactly that column's)
    _col = re.search(r"^  \*\) _w=(\d+) _cs=(\d+) _rsw=(early|late) _rtb=([01]) _fnv=([01]) ;;$",
                     open(os.path.join(ENGINE, "profiles", "duo.env")).read(), re.M)
    _got = tuple(ENV.get(k) for k in ("K31_LS_WORD", "K31_COMMIT_SPLIT", "K31_RES_SCORE_WAIT", "K31_RES_TICK_BATCH",
                                      "K31_FNV_NATIVE"))
    mode_ok = _col is not None and _got == _col.groups() and ENV.get("K31_DUO_MODE", "") != "quality" and \
        ENV.get("K31_LATE", "0") in ("", "0")
    col_note = f"; word, commit split, tick {_got} against duo.env's default column {_col.groups() if _col else None}"
check(f"0. the served {PROFILE} profile runs the band feed (the policy file's env: the case that stopped window SPLIT)",
      float(ENV.get("K31_BAND_FEED", "0") or 0) > 0 and mode_ok,
      f"(K31_BAND_FEED={ENV.get('K31_BAND_FEED')} from {ENV.get('K31_POLICY')}{col_note})")

import numpy as np  # noqa: E402
import torch  # noqa: E402

NOW = [0]                                                       # (during tick S: S + 1)


class Event:
    """Done from the tick it is recorded in on (the GPU is always past it); synchronize() returns at once."""

    def __init__(self):
        self.t = None

    def record(self, s=None):
        self.t = NOW[0]

    def query(self):
        return self.t is not None and NOW[0] >= self.t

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
torch.cuda.is_current_stream_capturing = lambda: False
torch.cuda.set_device = lambda d: None                          # (the helper's initializer)
stager = types.ModuleType("k31_engine.stager")
sys.modules["k31_engine.stager"] = stager
st2 = types.ModuleType("k31_engine.stager2")                    # (K31_RES_TICK_BATCH's kernels, simulated)
st2.MROWS, st2.TABS = 64, 4
st2.active = lambda layout, mod=None: True
st2._row = lambda mod, row: ([("row", mod, row, k) for k in range(4)], False)
st2.merge_rows = lambda recs, layout, six, blocks=152: [SIM[0].merge(hi, lo, b[0][1], b[0][2]) for hi, lo, b in recs]
st2.scatter_maps = lambda q_ptr, n, tables: SIM[0].scatter(q_ptr, n, tables)
sys.modules["k31_engine.stager2"] = st2
sys.path.insert(0, ENGINE)
try:
    from k31_engine import residency as R  # noqa: E402
    imp = None
except RuntimeError as ex:                                      # (an import-time refusal of the served settings)
    imp = ex
check("0. residency.py imports with the served settings and the split, the helper and the check on", imp is None,
      f"({imp})" if imp else f"(BAND_FEED {R.BAND_FEED}, BANK_OWN {R.BANK_OWN}, HAND_FEED {R.HAND_FEED}, DET {R.DET}, "
      f"TICK_BATCH {R.TICK_BATCH}, BAND_INDEX {R.BAND_INDEX}, SCORE_WAIT_LATE {R.SCORE_WAIT_LATE}, PROMPT_NOW "
      f"{R.PROMPT_NOW}, PROMPT_SUB {R.PROMPT_SUB}, DET_SOFT {R.DET_SOFT}, MAX_FLIGHT {R.MAX_FLIGHT})")
if imp is not None:
    print(f"RES SPLIT SERVED CPU{TAG}: " + f"{len(fails)} FAILED: {fails}", flush=True)
    sys.exit(1)
from k31_engine import owner as O  # noqa: E402

hook = types.ModuleType("k31_engine.hook")                      # (residency imports small names from it)
hook.LAM, hook._STEPS, hook._DEF, hook._BAND = 0.97, [0], {"count": None}, {"gb": None}
sys.modules["k31_engine.hook"] = hook
R.Residency._map_ok = staticmethod(lambda t: isinstance(t, str))   # (the simulated device maps are named, not tensors)
stager.extract_hi2 = lambda mod, row, layout, buf, blocks=0: SIM[0].extract(mod, row, buf)
stager.merge = lambda hi, lo, mod, row, layout, blocks=0: SIM[0].merge(hi, lo, mod, row)
SERVED = {k: getattr(R, k) for k in ("BANK_OWN", "SPLIT", "SPLIT_HELPER", "SPLIT_CHECK")}
E, N, NROW, NBAND = 896, 5, 60, 110
TABLE = O.decay_table(512)
SIM = [None]


# ------------------------------------------------------------------------------- the records both forms are read by
_PS = O.Plan.step


def _plan_step(self, ntok, scores=None, big=False, last=False):
    t = self.t
    out = _PS(self, ntok, scores, big=big, last=last)
    if scores is not None and getattr(self, "rec", None) is not None:
        self.rec.append((t, int(ntok), R._fingerprint(scores), bool(big), bool(last),
                         [tuple(int(v) for v in x) for x in out["decided"]], self.last_hash))
    return out


O.Plan.step = _plan_step
_SW, _DR, _HO, _CM = (R.Residency._plan_start_waiting, R.Residency._decide_rest, R.Residency._split_handoff,
                      R.Residency._split_commit)


def _start_waiting(self, jobs, S, scores=None):
    n0 = len(jobs)
    _SW(self, jobs, S, scores)
    self.rec_sw.append((int(S), None if scores is None else R._fingerprint(scores),
                        [tuple(int(v) for v in x) for x in jobs[n0:]]))


def _decide_rest(self, S, scores, ntok, bupd, band_upd, bjobs):
    nw, nb = len(self.band_wait), len(bjobs)
    _DR(self, S, scores, ntok, bupd, band_upd, bjobs)
    ent = [tuple(int(x) for x in w[1:5]) + (int(self.det_apply.get((2, int(w[1]), int(w[2])), -1)),)
           for w in self.band_wait[nw:]]
    self.rec_dr.append((int(S), int(ntok), None if scores is None else R._fingerprint(scores), ent,
                        [tuple(int(x) for x in b[:3]) for b in bjobs[nb:]]))


def _handoff(self, S, prev, src, big, last):
    self.handoffs.append(int(S))
    return _HO(self, S, prev, src, big, last)


def _commit(self, S, jobs, bjobs, bupd, band_upd, word=True):
    nb = len(bjobs)
    out = _CM(self, S, jobs, bjobs, bupd, band_upd, word=word)
    self.commits.append((int(S), bool(word)))
    self.rec_bj.extend((int(S),) + tuple(int(x) for x in b) for b in bjobs[nb:])   # (the commit's refills, landing)
    return out


R.Residency._plan_start_waiting = _start_waiting
R.Residency._decide_rest = _decide_rest
R.Residency._split_handoff = _handoff
R.Residency._split_commit = _commit


# ------------------------------------------------------------------------------------------------ the station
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


class _BankSlot:
    """st.bank_cpu[slot] as a write-back's copy target."""

    def __init__(self, sim, j, s):
        self.sim, self.j, self.s = sim, j, s

    def copy_(self, src, non_blocking=False):
        self.sim.bank[self.j][self.s] = self.sim.wb[src.b]


class _Wb:
    def __init__(self, b):
        self.b = b


class Sim:
    """One station (B) of the duo: N layers, its half of the experts by the owner table, rows = its universe's start set,
    the band the next own experts in the shared rank order, the bank every own expert (K31_BANK_OWN) or a window of
    them; the plan of both universes. exact: every read and band entry done by the next tick, failures by the job (its
    kind, layer, expert and attempt), so every form realizes alike; else the served timing's random draws."""

    def __init__(self, seed, own_bank, exact, fail=0.0, late=0.0, pb=0.2):
        self.exact, self.fail, self.late = exact, fail, late
        self.rng = np.random.default_rng(seed)
        self.rrng = np.random.default_rng(seed + 7919)          # (the realization's own draws: served timing)
        self.att, self.bad, self.lost, self.dups, self.words = {}, [], [], 0, []
        self.n_extract = self.n_merge = 0
        R.BANK_OWN = own_bank
        r = self.r = R.Residency.__new__(R.Residency)
        layers = list(range(1, N + 1))
        own = O.Owners(layers, 0.5)
        me = 1
        self.mine = own.table == me
        order = [self.rng.permutation(E) for _ in range(N)]
        start = O.plan_start(own, order, np.full(N, NROW))
        mine_order = [[int(e) for e in order[j] if self.mine[j, e]] for j in range(N)]
        rows = [np.nonzero(start[me][j])[0] for j in range(N)]
        band = [mine_order[j][NROW:NROW + NBAND] for j in range(N)]
        G = [int(self.mine[j].sum()) if own_bank else 240 + 20 * j for j in range(N)]
        bank = [np.nonzero(self.mine[j])[0] if own_bank else
                np.array((mine_order[j] + [int(e) for e in order[j] if not self.mine[j, e]])[NROW + NBAND:NROW + NBAND + G[j]])
                for j in range(N)]
        self.row = [dict(zip(range(128, 128 + NROW), sorted(rows[j].tolist()))) for j in range(N)]
        self.bank = [dict(enumerate(bank[j].tolist())) for j in range(N)]
        self.band = [dict(enumerate(band[j])) for j in range(N)]
        self.buf, self.wb = {}, {}
        r.idx = layers
        r.st = [types.SimpleNamespace(idx=L, mod=j, bank=bank[j].tolist(), ring_ok=False,
                                      bank_cpu=[_BankSlot(self, j, s) for s in range(G[j])])
                for j, L in enumerate(layers)]
        r.P = float(os.environ.get("K31_PROMOTE", "0.1") or 0.1)
        r.dev, r.native, r.store, r.layout, r.merge_ok, r.k2 = None, "", "", {"record_bytes": 1}, True, False
        r.cpu_merge, r.RL, r.n_wb_bad, r.write_expert = R.MERGE_CPU, 1, 0, None
        nf = R.MAX_FLIGHT
        r.bufs = [(Ptr(("hi", b)), Ptr(("lo", b))) for b in range(nf)]
        r.buf_ev, r.free = [None] * nf, list(range(nf))
        r.PB = 0.0 if own_bank else pb
        r.bank_own = own_bank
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
            for s, e in enumerate(band[j]):
                r.band_slot[j, e] = s
        r.banded = r.band_slot >= 0
        r.band_pending, r.band_key, r.band_wait, r.ring_copy, r.feed_bjobs = {}, {}, [], [], []
        r.band_coming = np.zeros((N, E), dtype=bool)
        r.band_ok = np.ones(N, dtype=bool)
        r.band_free = [[] for _ in range(N)]
        r.rec_ring, r.ring_free = None, []                      # (K31_BAND_RING: off in the duo)
        for k in ("n_bswap", "n_bswap_ok", "n_bswap_skip", "n_ring", "n_ring_drive", "n_ring_err", "n_handfree",
                  "n_handfeed", "n_handfeed_ok", "n_feed", "n_feed_ok", "n_feed_fail", "n_feed_refill", "n_feed_drop",
                  "n_bank", "n_wb", "n_wb_evict", "n_acc", "acc_seen", "eager_tokens", "eager_total", "eager_mark",
                  "fwd_rows_prev", "ring_head", "ring_tail", "n_done", "n_bytes", "n_read_err", "det_step", "det_tok",
                  "n_tick", "tick_s", "n_done_log", "bytes_log", "job_s", "n_plan_wait", "n_plan_drop", "n_plan_net",
                  "ring_rows", "n_band_back", "n_band_unfit", "n_band_err", "n_sub", "n_sub_land"):
            setattr(r, k, 0)
        r.prompt_last = r.fwd_last_prev = False
        r.cw, r.fcredit, r.bcredit, r.credit = np.ones(N), np.zeros(N), np.zeros(N), np.zeros(N)
        r.bank_flight, r.flight, r.wb_flight, r.wb_held = {}, {}, [], []
        r.row_map, r.bank_map, r.band_map, r.bank_map_wing, r.wing_mask = "row", "bank", "band", None, None
        r.skip, r.own_drain, r.hold, r.accepted, r.workers = ~self.mine, False, False, True, 8
        r.swap_wb = not own_bank
        nwb = 16 if r.swap_wb else 0
        r.wb_bufs, r.wb_free = [_Wb(b) for b in range(nwb)], list(range(nwb))
        r.wb_stream = Stream()
        r.last_scores = r.last_stats = r.rstream = r.tick_ev = r.plan = r.split_out = None
        r.det_apply, r.det_ring_step, r.det_acks, r.det_log, r.plan_late = {}, [-1] * R.RING, {}, [], {}
        r.n_late, r.ticks_late, r.plan_wait, r.plan_trace = [0, 0, 0], [0, 0, 0], [], []
        r.score = torch.zeros((N, E), dtype=torch.int64)
        r.stats = torch.zeros((N, 6), dtype=torch.int32)
        r.acc = torch.zeros(1, dtype=torch.int64)
        mk = lambda: (torch.zeros((N, E), dtype=torch.int64), torch.zeros((N, 6), dtype=torch.int32),  # noqa: E731
                      torch.zeros(1, dtype=torch.int64))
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
        r.batch = R.TICK_BATCH
        r.batch_maps, r._mq, r.land_hash = None, None, 0
        if r.batch:                                             # (small slots, so a tick's writes split)
            r.batch_maps = {"cap": 64, "pin": [None] * 4, "np": [np.zeros((64, 4), dtype=np.int32) for _ in range(4)],
                            "dev": [Ptr(("slot", k)) for k in range(4)], "ev": [None] * 4, "head": 0}
        r.pool = self
        r.band_cmd = self
        r._write = self.write_map
        r._read_error = lambda what, j, e, ex: setattr(r, "n_read_err", r.n_read_err + 1)
        r.rec_sw, r.rec_dr, r.rec_bj, r.handoffs, r.commits = [], [], [], [], []
        r.plan_set = lambda h: self.words.append((r.det_step - 1, int(h)))
        r.plan_args = (own, start, me, 0)
        r._plan_build()                                         # (the plan of both universes, as start_serving builds it)
        r.plan.rec = []
        self.dev = {"row": np.stack(r.row_of).copy(), "band": r.band_slot.copy(), "bank": r.bank_slot.copy()}
        if own_bank:
            self.dev["bank"][r.banded] = -1
        self.seq, self.cmds = 0, {}

    # ---- what the Residency calls
    def draw(self, key):
        """(failing, ticks until done) of a job: by the job in exact runs, else the realization's draws."""
        if self.exact:
            n = self.att[key] = self.att.get(key, 0) + 1
            h = zlib.crc32(repr((key, n)).encode())
            return (h % 10000) < self.fail * 10000, 1
        late = self.rrng.random() < self.late
        return self.rrng.random() < self.fail, 1 + (int(self.rrng.integers(2, 25)) if late else int(self.rrng.integers(0, 3)))

    def submit(self, fn, *a):
        name = fn.__name__
        if name == "_job":
            j, e, buf, slot, row, free = a
            failing, lag = self.draw(("p", j, e))
            self.buf[buf] = None
            if slot >= 0:
                self.expect(self.bank[j].get(slot) == e, f"promotion of {j},{e}: bank slot {slot} holds {self.bank[j].get(slot)}")

            def run():
                if slot >= 0:
                    self.expect(self.bank[j].get(slot) == e, f"promotion of {j},{e}: bank slot {slot} changed under it")
                self.buf[buf] = e
        elif name == "_bank_job":
            j, e, slot, _ev = a
            failing, lag = self.draw(("b", j, e))
            self.bank[j][slot] = None                           # (being written from now on)

            def run():
                self.bank[j][slot] = e
        else:
            raise AssertionError(name)
        return Fut(NOW[0] + lag, run, failing, (Event(), 1) if name == "_job" else 1)

    def post(self, idx, e, slot, rec=0):
        self.seq += 1
        j = idx - 1
        self.expect(not (self.dev["band"][j] == slot).any(), f"band entry into slot {slot} of layer {j}, still mapped")
        self.band[j][slot] = None
        failing, lag = self.draw(("e", j, e))
        status = 1 if not failing else 2 + (zlib.crc32(repr((j, e, self.att.get(("e", j, e), 0))).encode()) & 1)
        self.cmds[self.seq] = (NOW[0] + lag, j, e, slot, status)
        return self.seq

    def poll(self):
        out = []
        for s, (at, j, e, slot, status) in sorted(self.cmds.items()):
            if NOW[0] >= at:
                del self.cmds[s]
                if status == 1:
                    self.band[j][slot] = e
                out.append((s, status))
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

    def scatter(self, q_ptr, n, tables):
        q = self.r.batch_maps["np"][q_ptr[1]][:n]
        seen = set()
        for t, j, e, v in q.tolist():
            if (t, j, e) in seen:
                self.dups += 1
                continue
            seen.add((t, j, e))
            self.dev[tables[t]][j, e] = v

    def write_map(self, table, upd, stream):
        keys = [(int(j), int(e)) for j, e, _ in upd]
        self.dups += len(keys) - len(set(keys))
        for (j, e), (_, _, v) in zip(keys, upd):
            self.dev[table][j, e] = v

    # ---- checks
    def expect(self, ok, what):
        if not ok and len(self.bad) < 200:
            self.bad.append((NOW[0] - 1, what))

    def places(self):
        """What the next forward reads: every mapped place holds the expert it is mapped for; every band slot is mapped,
        free or in flight, once."""
        for name, places in (("row", self.row), ("bank", self.bank), ("band", self.band)):
            m = self.dev[name]
            for j in range(N):
                es = np.nonzero(m[j] >= 0)[0]
                wrong = [int(e) for e in es.tolist() if places[j].get(int(m[j, e])) != e]
                if wrong:
                    self.expect(False, f"{name} map, layer {j}: {wrong[:3]} -> {[int(m[j, e]) for e in wrong[:3]]}")
        r = self.r
        for j in range(N):
            held = [int(x) for x in r.band_slot[j][r.band_slot[j] >= 0]] + [int(x) for x in r.band_free[j]] + \
                [int(w[3]) for w in r.band_wait if int(w[1]) == j] + \
                [int(v[2]) for v in r.band_pending.values() if int(v[0]) == j]
            if sorted(held) != list(range(NBAND)) and len(self.lost) < 200:
                self.lost.append((NOW[0] - 1, j, NBAND - len(set(held)), len(held) - len(set(held))))
        if r.bank_own:
            band, bank = self.dev["band"] >= 0, self.dev["bank"] >= 0
            self.expect(bool((bank == (self.mine & ~band)).all()), "the bank map is not the own experts outside the band")

    def digest(self):
        """The station after a tick, host and device, without what only timing changes (buffer numbers, acks, seqs,
        events, logs)."""
        r = self.r
        inflight = sorted([tuple(int(x) for x in w[1:5]) for w in r.band_wait] +
                          [tuple(int(x) for x in v[:4]) for v in r.band_pending.values()])
        h = (self.dev["row"].tobytes(), self.dev["band"].tobytes(), self.dev["bank"].tobytes(),
             tuple(tuple(sorted(self.row[j].items())) for j in range(N)),
             tuple(tuple(sorted((k, v) for k, v in self.bank[j].items() if r.bank_owner[j, k] >= 0)) for j in range(N)),
             r.resident.tobytes(), r.coming_m.tobytes(), r.banded.tobytes(), r.band_slot.tobytes(),
             r.band_coming.tobytes(), tuple(tuple(sorted(f)) for f in r.band_free), r.bank_slot.tobytes(),
             r.bank_owner.tobytes(), r.bank_busy.tobytes(), r.bank_coming.tobytes(), r.fcredit.tobytes(),
             r.bcredit.tobytes(), tuple(sorted(r.det_apply.items())), tuple(r.plan_wait), tuple(sorted(r.plan_late.items())),
             tuple(sorted((k, v[0], v[4]) for k, v in r.flight.items())),
             tuple(sorted((k, v[0]) for k, v in r.bank_flight.items())), tuple(inflight), len(r.free),
             tuple(r.feed_bjobs), r.plan.t, r.plan.hash(), tuple(r.n_late), tuple(r.ticks_late),
             (r.n_feed, r.n_feed_ok, r.n_feed_fail, r.n_handfeed, r.n_handfeed_ok, r.n_done, r.n_bank, r.n_read_err,
              r.n_band_back, r.n_feed_refill, r.n_wb))
        return zlib.crc32(repr(h).encode())

    def forward(self, f, i):
        """Forward i of the conversation, then its tick: the scores (decay and picks), the prompt rows (hook: eager
        totals, prompt_last), the prompt sub-ticks (prompt_path, K31_RES_PROMPT_SUB), the tick (hook: one a forward)."""
        kind, tok, rows, last, turn = f
        r = self.r
        rng = np.random.default_rng([CONV_SEED, i])
        pop = POPS[turn]
        m = tok * 16 if kind == "d" else 64 * 16
        sc = r.score.numpy()
        np.right_shift(sc * TABLE[tok if kind == "d" else min(rows, 512)], O.SCORE_BITS, out=sc)
        for j in range(N):
            ids = pop[j, rng.choice(E, size=m, p=W)]
            q = rng.integers(1 << 8, 1 << 14, size=m).astype(np.int64)
            np.add.at(sc[j], ids, q * q)
        NOW[0] += 1
        if kind == "d":
            r.acc += tok
            r.prompt_last = False
            ntok = 1 + 7                                        # (the step's scheduled rows: a token and its drafts)
        else:
            r.eager_tokens += rows
            r.eager_total += rows
            r.prompt_last = bool(last)
            ntok = rows
            if R.RES_PROMPT and R.PROMPT_SUB > 0:
                for L in r.idx:
                    r.det_prompt_sub(L, r.idx[0])
        r.tick(ntok)


CONV_SEED = 20261220
W = 1.0 / np.arange(1, E + 1) ** 0.9
W /= W.sum()
POPS = []


def conversation(n):
    """n forwards alike in every form: answer steps of 1-7 accepted tokens; prompts of 1-4 pieces of 600-3,000 rows (a
    last piece of 40-500 rows now and then), half of them starting at the forward right after a decode decision tick;
    the routing's popularity turns at each prompt."""
    rng = np.random.default_rng(CONV_SEED)
    pop = np.stack([rng.permutation(E) for _ in range(N)])
    POPS.clear()
    POPS.append(pop.copy())
    out = []
    while len(out) < n:
        for _ in range(int(rng.integers(25, 90))):
            out.append(("d", int(rng.integers(1, 8)), 0, False, len(POPS) - 1))
        if rng.random() < 0.5:
            while len(out) % 3 != 1:                            # (forward S + 1 after decode decision tick S)
                out.append(("d", int(rng.integers(1, 8)), 0, False, len(POPS) - 1))
        for j in range(N):
            k = rng.permutation(E)[:200]
            pop[j, np.sort(k)] = pop[j, k]
        POPS.append(pop.copy())
        npc = int(rng.integers(1, 5))
        for p in range(npc):
            rows = int(rng.integers(600, 3000))
            if p == npc - 1 and rng.random() < 0.3:
                rows = int(rng.integers(40, 500))
            out.append(("p", 0, rows, p == npc - 1, len(POPS) - 1))
    return out[:n]


def run(form, conv, own_bank=None, exact=True, fail=0.0, late=0.0, pb=0.2):
    """The conversation through one form of the tick: inline, deferred, helper, check (the helper with
    K31_RES_SPLIT_CHECK=1)."""
    R.SPLIT = form != "inline"
    R.SPLIT_HELPER = form in ("helper", "check")
    R.SPLIT_CHECK = 1 if form == "check" else 0
    NOW[0] = 0
    sim = SIM[0] = Sim(11, SERVED["BANK_OWN"] if own_bank is None else own_bank, exact, fail=fail, late=late, pb=pb)
    r = sim.r
    dig, err = [], None
    try:
        for i, f in enumerate(conv):
            sim.forward(f, i)
            sim.places()
            dig.append(None if getattr(r, "split_out", None) is not None else sim.digest())   # (a hand-off: not compared)
        if getattr(r, "split_out", None) is not None:           # (the last hand-off: committed by one more answer step)
            sim.forward(("d", 1, 0, False, conv[-1][4]), len(conv))
    except Exception as ex:                                     # noqa: BLE001 (reported as the form's failure)
        import traceback
        err = f"{type(ex).__name__}: {ex} | " + " / ".join(traceback.format_exc().strip().splitlines()[-4:])
    if getattr(r, "split_pool", None) is not None:
        r.split_pool.shutdown(wait=True)
    return sim, dig, err


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(tag, ref, sim, dig_ref, dig, need_sub=True):
    """A split form against inline on the same conversation, realized alike."""
    r0, r = ref.r, sim.r
    i = first_diff(r0.plan.rec, r.plan.rec)
    check(f"{tag}: every plan step the same (tick, tokens, scores, prompt flags, ordered swaps, hash)", i is None,
          f"({len(r.plan.rec)} / {len(r0.plan.rec)} steps{'' if i is None else f'; first differs: step {i}'})")
    i = first_diff(r0.rec_sw, r.rec_sw)
    check(f"{tag}: every start of this station's swaps the same (tick, scores, swaps with rows and landing ticks)",
          i is None, f"({sum(len(x[2]) for x in r.rec_sw)} swaps started in {len(r.rec_sw)} calls"
          f"{'' if i is None else f'; first differs: {r0.rec_sw[i] if i < len(r0.rec_sw) else None} / {r.rec_sw[i] if i < len(r.rec_sw) else None}'})")
    i = first_diff(r0.rec_dr, r.rec_dr)
    ne = sum(len(x[3]) for x in r.rec_dr)
    check(f"{tag}: every bank / band decision the same (tick, tokens, scores, entries with slot, victim and landing, "
          f"refills)", i is None, f"({len(r.rec_dr)} decisions, {ne} band entries, {sum(len(x[4]) for x in r.rec_dr)} "
          f"refills{'' if i is None else f'; first differs at {i}: {r0.rec_dr[i] if i < len(r0.rec_dr) else None} / {r.rec_dr[i] if i < len(r.rec_dr) else None}'})")
    n = min(len(dig_ref), len(dig))
    cmp_ = [k for k in range(n) if dig[k] is not None]
    bad = [k for k in cmp_ if dig[k] != dig_ref[k]]
    check(f"{tag}: the station the same after every tick but the hand-offs (maps, rows, band, bank, credits, jobs, "
          f"entries, plan, queue)", not bad and len(cmp_) >= n - len(r.handoffs) and len(cmp_) > n // 2,
          f"({len(cmp_)} ticks compared, {len(r.handoffs)} hand-offs{'' if not bad else f'; first differs after tick {bad[0]}'})")
    hs = set(r.handoffs)
    want = [(t + 1 if t in hs else t, h) for t, h in ref.words]
    check(f"{tag}: the plan words the same values, a hand-off's one tick later", sim.words[:len(want)] == want,
          f"({len(sim.words)} words, {len(hs)} a tick later)")
    st = getattr(r, "split_stats", [0] * 7)
    sub = sum(1 for _, w in r.commits if not w)
    check(f"{tag}: every hand-off committed at the next work (some by a prompt sub-tick), none dropped",
          st[0] == len(r.handoffs) == len(r.commits) and (sub > 0 or not need_sub) and getattr(r, "n_split_drop", 0) == 0,
          f"({st[0]} committed of {len(r.handoffs)} hand-offs, {sub} by a prompt sub-tick)")
    return ne


# ------------------------------------------------------------------------------ 1. exact, as the duo serves it
T = int(os.environ.get("T_TICKS", "900"))
CONV = conversation(T)
nprompt = sum(1 for k in range(1, T) if CONV[k][0] == "p" and CONV[k - 1][0] == "d" and (k - 1) % 3 == 0)
ref, dref, err = run("inline", CONV, fail=0.04)
check("1. inline: runs", err is None and not ref.bad and not ref.lost and ref.dups == 0,
      f"({err or ''}{ref.bad[:2]} {ref.lost[:2]}; {sum(1 for f in CONV if f[0] == 'p')} prompt forwards, {nprompt} "
      f"right after a decode decision tick)")
check("1. inline: the band feed and the hand-feed busy, reads and entries failing now and then",
      ref.r.n_feed_ok > 20 and ref.r.n_handfeed_ok > 0 and ref.r.n_read_err > 0 and ref.r.n_band_back > 0 and
      sum(len(x[3]) for x in ref.r.rec_dr) > 40 and len(ref.r.plan.rec) > T // 4,
      f"(feed {ref.r.n_feed} posted / {ref.r.n_feed_ok} entered, hand-feed {ref.r.n_handfeed_ok}, {ref.r.n_read_err} "
      f"failed reads, {ref.r.n_band_back} entries not entered, {len(ref.r.plan.rec)} plan decisions, "
      f"{ref.n_merge} merges)")
for form in ("deferred", "helper", "check"):
    sim, dig, err = run(form, CONV, fail=0.04)
    check(f"1. {form}: runs under the served settings (no refusal, no error)", err is None and not sim.bad and
          not sim.lost and sim.dups == 0, f"({err or ''}{sim.bad[:2]} {sim.lost[:2]})")
    if err is None:
        compare(f"1. {form}", ref, sim, dref, dig)
    if form == "check":
        st = getattr(sim.r, "split_stats", [0] * 7)
        check("1. check: K31_RES_SPLIT_CHECK=1 stepped every decision again, none differ", st[3] == st[0] > 0 and st[4] == 0,
              f"({st[3]} checked of {st[0]}, {st[4]} differ)")

# ------------------------------------------------------------------- 2. served timing: late and failing reads, entries
recs = {}
for form in ("inline", "deferred", "helper"):
    sim, dig, err = run(form, CONV, exact=False, fail=0.03, late=0.3)
    r = sim.r
    recs[form] = r.plan.rec
    check(f"2. {form}, reads and entries late and failing: no error, every mapped place holds its expert, every band "
          f"slot once", err is None and not sim.bad and not sim.lost and sim.dups == 0,
          f"({err or ''}{sim.bad[:2]} {sim.lost[:2]}; late landings {r.n_late} over {r.ticks_late} ticks)")
    check(f"2. {form}: the band feed busy", r.n_feed_ok > 10 and r.n_handfeed_ok + r.n_feed_ok > 20,
          f"(feed {r.n_feed} / {r.n_feed_ok} entered, hand-feed {r.n_handfeed_ok})")
check("2. the plan's steps the same in every form (it reads nothing measured)",
      recs["inline"] == recs["deferred"] == recs["helper"] and len(recs["inline"]) > T // 4,
      f"({len(recs['inline'])} / {len(recs['deferred'])} / {len(recs['helper'])} steps)")

if PROFILE == "duo-quality":                                 # (3 and 4: profile-independent, the main run only)
    # ----------------------------------------------------------- 3. bank refills (K31_BANK_OWN=0, the bank's write-backs)
    # 3a. refills by the scores (K31_BANK_PROMOTE > 0, as the duo after a station served alone): every decode decision stays
    #     inline (a refill's victim is a slot no started promotion reads, and a hand-off tick's starts would take those
    #     references before the commit chose), so the station is the same after every tick
    ref3, d3, err = run("inline", CONV, own_bank=False, fail=0.04)
    check("3a. inline, the bank refilled by the scores (K31_BANK_PROMOTE > 0, write-backs): runs, refills decided",
          err is None and not ref3.bad and not ref3.lost and ref3.r.n_bank > 20 and
          sum(len(x[4]) for x in ref3.r.rec_dr) > 20, f"({err or ''}{ref3.bad[:2]} {ref3.lost[:2]}; {ref3.r.n_bank} refills "
          f"landed, {ref3.r.n_wb} write-backs, {ref3.r.n_feed_refill} after band entries)")
    for form in ("deferred", "helper"):
        sim, dig, err = run(form, CONV, own_bank=False, fail=0.04)
        r = sim.r
        same = [x == y for x, y in zip(dig, d3)]
        check(f"3a. {form}, refills by the scores: nothing handed off, every decision and the station after every tick as "
              f"inline", err is None and not sim.bad and not sim.lost and not r.handoffs and all(same) and
              len(same) == len(d3) and r.plan.rec == ref3.r.plan.rec and r.rec_sw == ref3.r.rec_sw and
              r.rec_dr == ref3.r.rec_dr and sim.words == ref3.words,
              f"({err or ''}{sim.bad[:2]} {sim.lost[:2]}; {len(r.handoffs)} hand-offs, {sum(same)} of {len(d3)} ticks alike)")
    # 3b. no refills by the scores (K31_BANK_PROMOTE=0), refills after acknowledged band entries: a decode tick with such
    #     refills queued decides inline, the others hand off; all alike
    ref3, d3, err = run("inline", CONV, own_bank=False, fail=0.04, pb=0.0)
    ndec = sum(1 for x in ref3.r.plan.rec if not x[3])
    check("3b. inline, refills only after band entries (K31_BANK_PROMOTE=0): runs, such refills decided",
          err is None and not ref3.bad and not ref3.lost and ref3.r.n_feed_refill > 10,
          f"({err or ''}{ref3.bad[:2]} {ref3.lost[:2]}; {ref3.r.n_feed_refill} refills after band entries, {ndec} decode "
          f"decisions)")
    for form in ("deferred", "helper"):
        sim, dig, err = run(form, CONV, own_bank=False, fail=0.04, pb=0.0)
        r = sim.r
        check(f"3b. {form}: runs; decode decisions with refills queued inline, the others handed off",
              err is None and not sim.bad and not sim.lost and len(r.handoffs) < ndec and not r.rec_bj,
              f"({err or ''}{sim.bad[:2]} {sim.lost[:2]}; {len(r.handoffs)} of {ndec} decode decisions handed off, "
              f"{len(r.rec_bj)} refills from a commit)")
        if err is None:
            compare(f"3b. {form}", ref3, sim, d3, dig, need_sub=False)
    R.BANK_OWN = SERVED["BANK_OWN"]

    # ------------------------------------------------------------------------------------------- 4. the engine's source
    src_h = inspect.getsource(_HO)
    check("4. the hand-off refuses nothing (no band feed or bank test left in it)",
          "BAND_FEED" not in src_h and "self.PB" not in src_h and "raise RuntimeError(\"K31_RES_SPLIT" not in src_h)
    src_t = inspect.getsource(R.Residency._tick_det)
    i_c, i_d = src_t.find("self._split_commit(S, jobs, bjobs, bupd, band_upd)"), src_t.find("due = self._due(S)")
    i_r = src_t.find("if not split:")
    check("4. _tick_det: the commit before the tick's landings; no hand-off with bank refills to decide; the decision's rest "
          "inline only when not handed off",
          0 < i_c < i_d < i_r and "self._decide_rest(S, scores, ntok, bupd, band_upd, bjobs)" in src_t[i_r:] and
          "split = SPLIT and PLAN and ddec and not ((self.PB > 0 and self.G) or self.feed_bjobs)" in src_t,
          f"({i_c}, {i_d}, {i_r})")
    src_p = inspect.getsource(R.Residency.det_prompt_sub)
    i_c, i_d = src_p.find("self._split_commit(S, jobs, bjobs, bupd, band_upd, word=False)"), src_p.find("ready = [k for k in self._due(S)")
    check("4. det_prompt_sub: the commit before the sub-tick's landings, its word left to the tick", 0 < i_c < i_d, f"({i_c}, {i_d})")
    src_c = inspect.getsource(_CM)
    check("4. _split_commit: the decision's swaps started, then its bank / band decisions at the decision's tick",
          0 < src_c.find("self._plan_start_waiting(jobs, S0, res[\"scores\"])") <
          src_c.find("self._decide_rest(S0, res[\"scores\"], res[\"ntok\"], bupd, band_upd, bjobs)"))
for k, v in SERVED.items():
    setattr(R, k, v)
if PROFILE == "duo-quality":           # 5. the default mode (duo.env; window SPLITD's offLq): 0-2 in a run of their own
    p = subprocess.run([sys.executable, "-I", os.path.abspath(__file__)], capture_output=True, text=True, timeout=1500,
                       env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"),
                            "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "K31_SPLIT_TEST_PROFILE": "duo"})
    for line in (p.stdout + p.stderr).splitlines():
        print(f"  [duo] {line}", flush=True)
    last = [x for x in p.stdout.splitlines() if x.startswith("RES SPLIT SERVED CPU (duo): ")]
    check("5. the default mode (duo.env, window SPLITD's offLq): sections 0-2 pass with its own settings",
          p.returncode == 0 and bool(last) and last[-1].endswith("ALL PASS"),
          f"(exit {p.returncode}: {last[-1] if last else 'no final line'})")
print(f"RES SPLIT SERVED CPU{TAG}: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
