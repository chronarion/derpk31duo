"""CPU gate of round 9 step 2's residency plan (k31_engine/owner.py: Plan, the integer scores; docs/residency-plan.md
predictions 1-3), on a recorded pick stream (a reference pass's routing, route.pt: 16 picks per token and MoE layer):
  1. two stations: this process (A) and a subprocess (B, another PYTHONHASHSEED) replay one pick stream as calls of 5
     tokens (all accepted), the integer scores from the unmasked picks, the plan stepped once per forward. Each station
     realizes its own universe with its own simulated read delays (0 to D + 12 ticks, a late read lands at the first
     tick after it: soft landing) and its own idle engine steps between forwards (the plan does not see either). Gate:
     the same plan hash at every tick (the decision hash per tick and the full hash every 64 ticks), 0 differences.
  2. the plan's decisions against Residency._swaps_all (the engine's own code) run on the same scores and state at
     sampled decision ticks: equal.
  3. integer against float scores (float64 w^2 sums decayed by 2^(-A/32), the same decision rule): the share of
     decisions with the same (universe, layer, entrant, victim), and how close the float scores were where they differ.
  With --prompt ROWS,PENDING,ROUNDS,LEAD (K31_RES_PROMPT, owner.Plan's prompt) and --chunk C: every --chunk-every K-th
  call is a prompt chunk of C tokens (one forward), and the tick after it decides with the prompt budget; station B's
  drive is --slow times slower (its reads land that much later): the plan hashes must still agree at every tick, the
  prompt decisions land at their own lead, and gates 2-3 check the period's decisions only.
  python3 tests/test_plan_det.py ROUTE [--passes N] [--tokens T]          (in the image, no GPU; "PLAN DET: ALL PASS")"""
import argparse
import copy
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..")
sys.path.insert(0, ENG)
from k31_engine import owner as O  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("route")
ap.add_argument("--passes", type=int, default=16)
ap.add_argument("--tokens", type=int, default=2048)
ap.add_argument("--step", type=int, default=5)
ap.add_argument("--P", type=int, default=8)
ap.add_argument("--D", type=int, default=32)
ap.add_argument("--promote", type=float, default=0.1)
ap.add_argument("--flight", type=int, default=48)
ap.add_argument("--role", default="A")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default="")
ap.add_argument("--gate2", type=int, default=200)          # decision ticks checked against Residency._swaps_all
ap.add_argument("--gate3", type=int, default=3000)         # decision ticks decided again with float scores
ap.add_argument("--prompt", default="")                     # K31_RES_PROMPT: rows,pending,rounds,lead
ap.add_argument("--chunk", type=int, default=0)             # prompt chunks of this many tokens
ap.add_argument("--chunk-every", type=int, default=16)      # every this many calls
ap.add_argument("--slow", type=float, default=1.0)          # station B's reads take this much longer
a = ap.parse_args()
PROMPT = tuple(int(x) for x in a.prompt.split(",")) if a.prompt else None
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def load():
    import torch
    d = torch.load(a.route, map_location="cpu")
    NW, T = d["shape"]
    ids_all, w_all = d["ids"], d["w"]
    moe = [i for i in range(ids_all.shape[0]) if bool(w_all[i].float().abs().sum() > 0)]
    T = min(T, a.tokens)
    ids = ids_all[moe].view(len(moe), NW, d["shape"][1], 16)[:, :, :T].to(torch.int32).numpy()
    w = w_all[moe].view(len(moe), NW, d["shape"][1], 16)[:, :, :T].float().numpy()
    return moe, ids, w


t_load = time.time()
moe, IDS, W = load()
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
calls = []                                              # (conversation, first token, tokens) in replay order
rng0 = np.random.default_rng(0)                         # the stream: one order for both stations
for p in range(a.passes):
    for c in rng0.permutation(NW).tolist():
        t0 = 0
        while t0 + a.step <= T:
            n = a.chunk if a.chunk and len(calls) % a.chunk_every == a.chunk_every - 1 and t0 + a.chunk <= T else a.step
            calls.append((c, t0, n))
            t0 += n
print(f"[{a.role}] {Lm} MoE layers, {NW} conversations x {T} tokens, {len(calls)} calls (ticks) in {a.passes} passes; "
      f"slots {int(slots.sum())} per station; loaded in {time.time() - t_load:.1f} s", flush=True)

# the session's constants are in the hash: stations configured apart differ from tick 0
h1 = O.Plan(owners, start, a.promote, cw, P=a.P, D=a.D, max_pending=a.flight).hash()
h2 = O.Plan(owners, start, a.promote, cw, P=a.P, D=a.D, max_pending=a.flight).hash()
h3 = O.Plan(owners, start, a.promote * 2, cw, P=a.P, D=a.D, max_pending=a.flight).hash()
h4 = O.Plan(owners, start, a.promote, cw, P=a.P, D=a.D, max_pending=a.flight + 1).hash()
check("the plan hash covers the session's constants (the same configuration: equal; another rate or cap: different)",
      h1 == h2 and h3 != h1 and h4 != h1)
if PROMPT:
    hp = O.Plan(owners, start, a.promote, cw, P=a.P, D=a.D, max_pending=a.flight, prompt=PROMPT).hash()
    hp2 = O.Plan(owners, start, a.promote, cw, P=a.P, D=a.D, max_pending=a.flight,
                 prompt=PROMPT[:1] + (PROMPT[1] + 1,) + PROMPT[2:]).hash()
    check("the prompt budget is in the hash (on against off, and another pending cap: different)",
          hp != h1 and hp2 != hp)
table = O.decay_table(max(64, a.chunk))
FL = np.arange(Lm, dtype=np.int64)[:, None, None] * O.E


def run(role_seed, idle_p, gate2=0, floats=0):
    """One station: the plan over the whole stream; returns per-tick decision hashes, full hashes every 64 ticks,
    the decisions, the realization's counters."""
    rng = np.random.default_rng(role_seed)
    plan = O.Plan(owners, start, a.promote, cw, P=a.P, D=a.D, max_pending=a.flight, prompt=PROMPT)
    score = np.zeros((Lm, O.E), dtype=np.int64)
    big = False                                         # the previous forward was a prompt chunk
    plead = []                                          # (decided tick, landing tick) of the prompt decisions
    fscore = np.zeros((Lm, O.E), dtype=np.float64) if floats else None
    lam = 2.0 ** (-1.0 / 32.0)
    prev = score.copy()                                 # the scores as of the tick before (the D2H ring)
    fprev = fscore.copy() if floats else None
    me = 0 if a.role == "A" else 1
    reads = {}                                          # (j, e) -> the tick its read is done (own universe)
    due = []                                            # (planned landing, j, e, v) not landed yet (realization)
    late = [0, 0]                                       # late landings, ticks late
    idle = 0
    hashes = np.zeros(len(calls), dtype=np.uint64)
    full = []
    decisions = []
    g2 = []
    g3 = [0, 0, [], 0, [], 0, [], [], 0, 0, []]       # universe-ticks compared, equal (dead victims equivalent),
                                                        # the differences' closeness, equal exactly, the first
                                                        # difference's float gain against the largest, and alike
                                                        # above the tail (gains >= 1e-3 of the largest)
    t_run = time.time()
    for k, (c, t0, n) in enumerate(calls):
        while rng.random() < idle_p:                    # idle engine steps: no forward, no tick
            idle += 1
        sc_in = prev if plan.need_scores(big) else None
        pbig = big and PROMPT is not None and plan.t > 0
        period = plan.t > 0 and plan.t % plan.P == 0 and not pbig
        snap, fsnap = [], []
        if gate2 and sc_in is not None and period and len(g2) < gate2:   # the state after the landings, before
            plan.on_decide = lambda pl, sc: snap.append((pl.members.copy(), pl.coming.copy(), pl.credit.copy(),
                                                         list(pl.pending), pl.tok))
        elif floats and sc_in is not None and period and g3[0] < 2 * floats:  # gate 3: the same state, float scores
            plan.on_decide = lambda pl, sc: fsnap.append(copy.deepcopy(pl))
        out = plan.step(n, sc_in, big=big)
        if pbig:
            plead += [(plan.t - 1, d[4]) for d in out["decided"]]
        plan.on_decide = None
        if snap:
            g2.append((snap[0], sc_in.copy(), [d for d in out["decided"]]))
        if fsnap:
            fp = fsnap[0]
            fp.on_decide = None
            for u in (0, 1):
                want = [d[:4] for d in out["decided"] if d[0] == u]
                got = [d[:4] for d in fp._decide(u, fprev, fp.tok)]
                g3[0] += 1
                # a victim whose integer score has decayed to 0 ties with every other such member (the lower id goes
                # first); the float score keeps a vanishing remainder that orders them: such victims are equivalent
                key = lambda ds: sorted((d[1], d[2], -1 if int(sc_in[d[1], d[3]]) == 0 else d[3]) for d in ds)  # noqa
                same_exact = got == want
                same_eq = key(got) == key(want)
                g3[1] += same_eq
                g3[3] += same_exact
                if not same_eq:
                    fg = lambda d: float(cw[d[1]]) * float(fprev[d[1], d[2]] - fprev[d[1], d[3]])  # noqa: E731
                    gmax = max([fg(d) for d in got] + [fg(d) for d in want] + [0.0])
                    for x, y in itertools.zip_longest(got, want):
                        if x != y:                      # the first difference's float gain, against the largest
                            g = max(abs(fg(z)) for z in (x, y) if z is not None)
                            g3[4].append(g / gmax if gmax > 0 else float("inf"))
                            break
                    hi = lambda ds: sorted(d[1:4] for d in ds if fg(d) >= 1e-3 * gmax)   # noqa: E731
                    g3[5] += hi(got) == hi(want)
                    # the swaps that differ: how many per decision, and where their float gains sit against the
                    # weakest swap the float decision took (its room's cut): ~1 = a tie at the cut, not a worse choice
                    sw_i, sw_f = {tuple(d[1:4]) for d in want}, {tuple(d[1:4]) for d in got}
                    only_f = [d for d in got if tuple(d[1:4]) not in sw_i]
                    only_i = [d for d in want if tuple(d[1:4]) not in sw_f]
                    g3[6].append((len(only_f) + len(only_i), len(got)))
                    cut = min([fg(d) for d in got] + [float("inf")])
                    for d in only_f + only_i:
                        g3[7].append(fg(d) / cut if 0 < cut < float("inf") else float("inf"))
                    lay_f, lay_i = {d[1] for d in only_f}, {d[1] for d in only_i}
                    g3[8] += len(lay_f & lay_i)               # layers where both swapped, other experts
                    g3[9] += len(lay_f ^ lay_i)               # layers only one of them swapped (the room's cut)
                    for d in only_i:                          # integer's own swaps: their entrant's and victim's
                        g3[10].append((float(fprev[d[1], d[2]]), float(fprev[d[1], d[3]]),   # float scores
                                       int(sc_in[d[1], d[2]]), int(sc_in[d[1], d[3]])))
                    for x, y in zip(got, want):         # how close the float scores of the first difference were
                        if x != y:
                            if x[1] == y[1]:            # the same layer: the two entrants (or the two victims)
                                col = 2 if x[2] != y[2] else 3
                                a_, b_ = fprev[x[1], x[col]], fprev[x[1], y[col]]
                                g3[2].append(abs(a_ - b_) / max(abs(a_), abs(b_), 1e-30))
                            break
        for (u, j, e, v, land) in out["decided"]:
            decisions.append((plan.t - 1, u, j, e, v))
            if u == me:                                 # this station reads its own entrants (B: --slow)
                slow = a.slow if a.role == "B" else 1.0
                reads[(j, e)] = plan.t - 1 + int(slow * rng.integers(0, a.D + 13))
                due.append((land, j, e, v))
        if due:                                         # soft landing: at the planned tick, or the first tick after
            keep = []                                   # the read
            for (land, j, e, v) in due:
                S = plan.t - 1
                done = reads.get((j, e), 0)
                if land <= S and done <= S:
                    if done > land:
                        late[0] += 1
                        late[1] += done - land
                    reads.pop((j, e), None)
                else:
                    keep.append((land, j, e, v))
            due = keep
        hashes[k] = plan.last_hash
        if k % 64 == 63:
            full.append(plan.hash())
        # this tick's forward: the call's picks (unmasked, all accepted) into the scores, for the next decision
        ids = IDS[:, c, t0:t0 + n]
        w = W[:, c, t0:t0 + n]
        np.right_shift(score * table[n], O.SCORE_BITS, out=score)
        big = n >= (PROMPT[0] if PROMPT else 1 << 30)
        q = O.q_weights(w)
        ok = ids >= 0
        flat = (FL + ids.astype(np.int64))[ok]
        score += np.bincount(flat, weights=(q * q)[ok].astype(np.float64), minlength=Lm * O.E).astype(
            np.int64).reshape(Lm, O.E)
        prev = score.copy()
        if floats:
            fscore *= lam ** n
            fscore += np.bincount(flat, weights=(w.astype(np.float64) ** 2)[ok], minlength=Lm * O.E).reshape(Lm, O.E)
            fprev = fscore.copy()
    return {"hashes": hashes, "full": np.array(full, dtype=np.uint64), "decisions": decisions, "late": late,
            "idle": idle, "g2": g2, "g3": g3, "s": time.time() - t_run, "n": plan.n_decided, "plead": plead,
            "nprompt": plan.n_prompt}


if a.out:                                               # (the subprocess: station B)
    r = run(a.seed, 0.3)
    np.savez(a.out, hashes=r["hashes"], full=r["full"], dec=np.array(r["decisions"], dtype=np.int64).reshape(-1, 5),
             late=np.array(r["late"]), idle=r["idle"])
    print(f"[B] {len(calls)} ticks in {r['s']:.1f} s; decided {r['n']}; late landings {r['late'][0]} "
          f"({r['late'][1]} ticks late); idle steps {r['idle']}", flush=True)
    sys.exit(0)

# 1. two stations
outB = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"plan-det-B-{os.getpid()}.npz")
env = dict(os.environ, PYTHONHASHSEED="12345")
pB = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), a.route, "--passes", str(a.passes),
                       "--tokens", str(a.tokens), "--role", "B", "--seed", "2", "--out", outB,
                       "--P", str(a.P), "--D", str(a.D), "--promote", str(a.promote), "--flight", str(a.flight),
                       "--prompt", a.prompt, "--chunk", str(a.chunk), "--chunk-every", str(a.chunk_every),
                       "--slow", str(a.slow)],
                      env=env)
rA = run(1, 0.1, gate2=a.gate2, floats=a.gate3)
print(f"[A] {len(calls)} ticks in {rA['s']:.1f} s; decided {rA['n']}; late landings {rA['late'][0]} "
      f"({rA['late'][1]} ticks late); idle steps {rA['idle']}", flush=True)
pB.wait(timeout=3600)
B = np.load(outB)
dA = np.array(rA["decisions"], dtype=np.int64).reshape(-1, 5)
nd = int((rA["hashes"] != B["hashes"]).sum())
if nd:
    bad = np.nonzero(rA["hashes"] != B["hashes"])[0]
    print(f"  first differing ticks {bad[:8].tolist()} (of {nd}); A {[hex(int(x)) for x in rA['hashes'][bad[:2]]]} "
          f"B {[hex(int(x)) for x in B['hashes'][bad[:2]]]}; just before: A {hex(int(rA['hashes'][bad[0] - 1]))} "
          f"B {hex(int(B['hashes'][bad[0] - 1]))}", flush=True)
nf = int((rA["full"] != B["full"]).sum()) if rA["full"].shape == B["full"].shape else -1
check(f"two stations (two processes, other hash seeds, own read delays and idle steps): the same plan hash at "
      f"every tick ({len(calls)} ticks) and the same full hash every 64 ticks", nd == 0 and nf == 0 and
      np.array_equal(dA, B["dec"]), f"{nd} tick hashes and {nf} full hashes differ; decisions {len(dA)} / "
      f"{len(B['dec'])}; A late {rA['late']}, B late {B['late'].tolist()}")
check("the realizations differ (read delays, idle steps), the plan does not see them",
      rA["late"] != B["late"].tolist() or rA["idle"] != int(B["idle"]), f"A {rA['late']}, B {B['late'].tolist()}")
if PROMPT:
    pl = rA["plead"]
    check(f"prompt decisions: {rA['nprompt']} ticks after a chunk decided ({len(pl)} swaps), each landing {PROMPT[3]} "
          f"tick(s) after it", rA["nprompt"] > 0 and len(pl) > 0 and all(l2 - t1 == PROMPT[3] for t1, l2 in pl),
          f"leads seen {sorted(set(l2 - t1 for t1, l2 in pl))[:5]}")
os.unlink(outB)

# 2. against Residency._swaps_all on the same scores and state
try:
    import torch  # noqa: F401
    from k31_engine import residency as R
    ok2, n2, msg2 = 0, 0, ""
    for (members, coming, credit, pending, tok), sc, decided in rA["g2"]:
        for u in (0, 1):
            f = type("F", (), {})()
            f._caps = lambda: (a.flight, 32)
            npend = sum(1 for p in pending if p[1] == u)
            f.flight = {i: None for i in range(npend)}
            f.free = list(range(a.flight))
            inc = (np.array([int(round(a.promote * x * 1024)) for x in cw.tolist()], dtype=np.int64) * tok)
            cr = np.minimum(credit[u] + inc, np.maximum(1024, inc) + 1024)
            f.credit = cr.astype(np.float64) / 1024.0
            f.band_slot = None
            f.resident = members[u].copy()
            f.coming_m = coming[u].copy()
            f.skip = ~owners.owned(u)
            f.cw = np.array([int(round(x * 1024)) for x in cw.tolist()], dtype=np.float64)
            f.row_of = [np.where(members[u][j], 0, -1) for j in range(Lm)]
            f.res = [dict() for _ in range(Lm)]
            jobs = []
            for _ in range(min(4, int(f.credit.max()))):
                n0 = len(jobs)
                R.Residency._swaps_all(f, sc, [], jobs)
                if len(jobs) == n0:
                    break
            got = [(j, e, v) for j, e, _row, v in jobs]
            want = [(j, e, v) for (uu, j, e, v, _l) in decided if uu == u]
            n2 += 1
            ok2 += got == want
            if got != want and not msg2:
                msg2 = f"first difference: universe {u}, engine {got[:4]}, plan {want[:4]}"
    check(f"the plan's decisions = Residency._swaps_all's on the same scores and state ({n2} universe-ticks)",
          ok2 == n2, msg2)
except ImportError as ex:
    check("the plan's decisions against Residency._swaps_all", False, f"residency.py did not import: {ex}")

# 3. integer against float scores on the same state (the integer plan's state at each sampled decision tick, decided
#    again from the float64 scores of the same picks, w^2 decayed by 2^(-1/32) per token): the same decisions?
n3, e3, close, x3, gfirst, hi3, ndiff, gcut, lay_both, lay_one, isw = rA["g3"]
close = np.array(close) if close else np.zeros(0)
gfirst = np.array(gfirst) if gfirst else np.zeros(0)
if gfirst.size:
    print(f"  where they differ ({gfirst.size}): the first difference's float gain against the decision's largest: median "
          f"{np.median(gfirst):.1e}, 90% {np.quantile(gfirst, 0.9):.1e}, {100.0 * float((gfirst < 1e-3).mean()):.1f}% under "
          f"1e-3; alike once swaps under 1e-3 of the largest gain are left out: {hi3} of {gfirst.size}", flush=True)
if ndiff:
    nd_ = np.array([x[0] for x in ndiff]); nt_ = np.array([x[1] for x in ndiff])
    gc_ = np.array(gcut)
    print(f"  the differing swaps: {nd_.sum()} in {nd_.size} universe-ticks (median {np.median(nd_):.0f}, max {nd_.max()} "
          f"of a median {np.median(nt_):.0f} decided); their float gain against the float decision's weakest swap: "
          f"median {np.median(gc_):.3f}, 10% {np.quantile(gc_, 0.1):.3f}, 90% {np.quantile(gc_, 0.9):.3f}; layers where "
          f"both swapped other experts {lay_both}, layers only one swapped {lay_one}", flush=True)
    iw = np.array(isw, dtype=np.float64) if isw else np.zeros((0, 4))
    if iw.size:
        zero = (iw[:, 2] == 0) | (iw[:, 3] == 0)
        print(f"  integer's own swaps the float decision did not take ({len(iw)}): entrant float score median "
              f"{np.median(iw[:, 0]):.2e}, victim {np.median(iw[:, 1]):.2e}; with an integer score of 0 on either side "
              f"{int(zero.sum())}; float victim > float entrant (a swap float scores call a loss) "
              f"{int((iw[:, 1] >= iw[:, 0]).sum())}", flush=True)
print(f"  integer against float scores, same state: {e3} of {n3} universe-ticks decide alike ({100.0 * e3 / max(n3, 1):.2f}%; "
      f"{x3} with the very same victims, the rest differ only in which zero-score member leaves)"
      + (f"; where they differ, the two candidates' float scores are within {np.median(close):.1e} relative (median), "
         f"{np.max(close):.1e} at most" if close.size else ""), flush=True)
check("integer scores decide as float scores do in >= 99% of decisions on the same state (prediction 3)",
      e3 >= 0.99 * n3, f"{100.0 * e3 / max(n3, 1):.2f}%")
print("PLAN DET: " + ("ALL PASS" if not fails else f"FAIL {fails}"), flush=True)
sys.exit(1 if fails else 0)
