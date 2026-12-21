"""K31_RES_SPLIT's unit (CPU, no GPU): what the residency's decision costs the engine thread inline (today), deferred
(made at the next tick on the engine thread) and on a helper thread, with the real plan (owner.Plan) at the duo's size
(92 layers, 896 experts, two universes, ~101 rows a layer each, P,D = 3,3, 42 pending), the GPU simulated by timers and
the engine's other Python work by a calibrated busy loop:
  the GPU    forward k starts when it is launched and the GPU is free, and runs FWD ms; its score copy is ready at its end
             (a threading.Event set by a timer: a wait on it releases the GIL, as cudaEventSynchronize does)
  the host   per tick: wait until forward k - LEAD is done (the scheduler waits for an earlier step's tokens), launch
             forward k, the residency tick (TICK ms of Python, its decision in the form under test placed as _tick_det
             places it), then WORK ms of Python (the scheduler and the next inputs)
  decisions  every P-th tick S reads forward S - 1's scores: inline waits for them and steps the plan at S; deferred does
             both at S + 1, before the plan's bookkeeping; the helper waits and steps on its thread from S on, and S + 1
             joins it
Measured per form, WORK and GIL switch interval: steps a second, the GPU's idle a step (the host's cost to it), the
engine thread's Python a step beyond nominal (the busy loops' actual time against their calibration: the GIL's cost),
the plan step's time, the decisions that waited at S + 1. The forms' hashes are compared step for step (the same steps).
Registered limits (the design review's): a split form's extra engine-thread Python <= 0.20 ms a step; the helper earns
its thread only if it beats deferred by 0.10 ms a step or more.
  python3 -I tests/bench_res_split_gil.py [TICKS]   (in the image; K31_FNV_NATIVE=1 K31_HOST_LIB=... for the native hash)
Lines "RES SPLIT GIL ..." and a last "RES SPLIT GIL VERDICT ..." line."""
import importlib.util
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("k31_owner", os.path.join(HERE, "..", "k31_engine", "owner.py"))
O = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(O)

L, P, D, ROWS = 92, 3, 3, 101
FWD = float(os.environ.get("B_FWD_MS", "19.0")) / 1e3
TICK = float(os.environ.get("B_TICK_MS", "2.5")) / 1e3
LEAD = int(os.environ.get("B_LEAD", "2"))
WORKS = [float(w) / 1e3 for w in os.environ.get("B_WORK_MS", "3,6").split(",")]
SWITCH = [float(s) / 1e3 for s in os.environ.get("B_SWITCH_MS", "5,0.5").split(",")]
TICKS = int(sys.argv[1]) if len(sys.argv) > 1 else 450
LIM_GIL, LIM_HELPER = 0.20, 0.10


def calibrate():
    n, t0 = 2_000_000, time.perf_counter()
    _spin(n)
    return n / (time.perf_counter() - t0)


def _spin(n):
    x = 0
    for i in range(n):
        x += (i * i) & 7
    return x


RATE = calibrate()
SPIN = [0.0]                                           # the busy loops' actual seconds (this run)


def busy(sec):
    t0 = time.perf_counter()
    _spin(int(sec * RATE))
    SPIN[0] += time.perf_counter() - t0


def setup():
    owners = O.Owners(list(range(1, L + 1)), 0.5)
    rng = np.random.default_rng(7)
    order = [rng.permutation(O.E).tolist() for _ in range(L)]
    start = O.plan_start(owners, order, np.full(L, ROWS))
    rng = np.random.default_rng(11)
    table = O.decay_table(8)
    score = np.zeros((L, O.E), dtype=np.int64)
    pool = []
    for _ in range(24):                                # (24 forwards' scores, cycled: decode of 1-5 tokens a step)
        tok = int(rng.integers(1, 6))
        np.right_shift(score * table[tok], O.SCORE_BITS, out=score)
        picks = rng.integers(0, O.E, size=(L, tok * 16))
        q = rng.integers(1, 1 << 12, size=picks.shape).astype(np.int64)
        for j in range(L):
            np.add.at(score[j], picks[j], q[j] * q[j])
        pool.append(score.copy())
    return owners, start, pool


OWNERS, START, POOL = setup()


def run(form, work, switch):
    sys.setswitchinterval(switch)
    plan = O.Plan(OWNERS, START, 0.08, np.ones(L), P=P, D=D, max_pending=42)
    ev, ends, lock = {}, {}, threading.Lock()
    gpu = {"free": time.perf_counter(), "idle": 0.0}
    hashes, steps_s, waited = [], [], [0]
    pool = ThreadPoolExecutor(max_workers=1) if form == "helper" else None
    out = [None]                                       # (the decision handed off: its tick and future, or its tick)
    SPIN[0] = 0.0

    def launch(k):
        now = time.perf_counter()
        with lock:
            st = max(now, gpu["free"])
            if now > gpu["free"]:
                gpu["idle"] += now - gpu["free"]
            gpu["free"] = st + FWD
        e = threading.Event()
        ev[k] = e
        threading.Timer(max(0.0, st + FWD - now), e.set).start()

    def decide(S):
        ev[S - 1].wait()
        t0 = time.thread_time()
        plan.step(3, POOL[(S - 1) % len(POOL)])
        steps_s.append(time.thread_time() - t0)
        return plan.last_hash

    t_start = time.perf_counter()
    for k in range(TICKS):
        if k - LEAD in ev:
            ev[k - LEAD].wait()
        launch(k)
        busy(TICK / 2)                                 # (the landings)
        if out[0] is not None:                         # (the commit, before the plan's bookkeeping)
            S0, fut = out[0]
            out[0] = None
            if fut is None:
                w0 = time.perf_counter()
                hashes.append(decide(S0))
                waited[0] += (time.perf_counter() - w0) > 0.001 + steps_s[-1]
            else:
                waited[0] += not fut.done()
                hashes.append(fut.result())
        dec = k > 0 and k % P == 0
        if not dec:
            plan.step(0, None)
        elif form == "inline":
            hashes.append(decide(k))
        elif form == "deferred":
            out[0] = (k, None)
        else:
            out[0] = (k, pool.submit(decide, k))
        busy(TICK / 2)                                 # (the writes, the submissions, the score copy)
        busy(work)                                     # (the scheduler, the next inputs)
    if out[0] is not None:
        S0, fut = out[0]
        hashes.append(decide(S0) if fut is None else fut.result())
    ev[TICKS - 1].wait()
    wall = time.perf_counter() - t_start
    if pool is not None:
        pool.shutdown()
    nominal = TICKS * (TICK + work)
    return {"steps_s": TICKS / wall, "idle_ms": 1e3 * gpu["idle"] / TICKS, "gil_ms": 1e3 * (SPIN[0] - nominal) / TICKS,
            "step_ms": 1e3 * float(np.mean(steps_s)) if steps_s else 0.0, "waited": waited[0], "n": len(hashes),
            "hashes": hashes}


print(f"RES SPLIT GIL: the busy loop {RATE / 1e6:.1f} M iterations a second; FWD {FWD * 1e3:.1f} ms, TICK "
      f"{TICK * 1e3:.1f} ms, LEAD {LEAD}, {TICKS} ticks; the plan hash {'native' if O.native_on() else 'in Python'}",
      flush=True)
res = {}
for work in WORKS:
    for sw in SWITCH:
        for form in ("inline", "deferred", "helper"):
            r = run(form, work, sw)
            res[(work, sw, form)] = r
            print(f"RES SPLIT GIL WORK {work * 1e3:.0f} ms, switch {sw * 1e3:g} ms, {form}: {r['steps_s']:.2f} steps a "
                  f"second, GPU idle {r['idle_ms']:.3f} ms a step, the engine thread's Python {r['gil_ms']:+.3f} ms a step "
                  f"beyond nominal, the plan step {r['step_ms']:.2f} ms, {r['waited']} of {r['n']} decisions waited at "
                  f"the next tick", flush=True)
bad, notes = [], []
for (work, sw, form), r in res.items():
    ref = res[(work, sw, "inline")]
    if r["hashes"] != ref["hashes"]:
        bad.append(f"{form} at WORK {work * 1e3:.0f} / switch {sw * 1e3:g}: other hashes than inline")
    if form != "inline" and sw == SWITCH[0] and r["gil_ms"] - ref["gil_ms"] > LIM_GIL:
        bad.append(f"{form} at WORK {work * 1e3:.0f}: the engine thread's Python {r['gil_ms'] - ref['gil_ms']:+.3f} ms a step "
                   f"against inline (limit +{LIM_GIL:.2f})")
for work in WORKS:
    sw = SWITCH[0]
    i, d, h = (res[(work, sw, f)] for f in ("inline", "deferred", "helper"))
    gd = 1e3 / i["steps_s"] - 1e3 / d["steps_s"]
    gh = 1e3 / i["steps_s"] - 1e3 / h["steps_s"]
    notes.append(f"WORK {work * 1e3:.0f} ms: deferred {gd:+.3f} ms a step against inline, the helper {gh:+.3f} "
                 f"({'the helper earns its thread' if gh - gd >= LIM_HELPER else 'prefer deferred'})")
    print(f"RES SPLIT GIL STEP {notes[-1]}", flush=True)
print("RES SPLIT GIL VERDICT: " + ("PASS" if not bad else "FAIL: " + "; ".join(bad)) + " | " + "; ".join(notes), flush=True)
sys.exit(1 if bad else 0)
