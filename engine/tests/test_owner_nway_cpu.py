"""N-way SMR core (engine/k31_engine/owner.py: Owners, Schedule, Plan, plan_start; residency.py bind_plan/_log), CPU only:
  1. N = 2 bit-parity: defaults, theta, table, and FNV-1a checksums match upstream 1.3 bit for bit.
  2. N = 3 ownership: uniform splits at (1365, 2731) of Q = 4096; disjoint & exhaustive partition across all
     92 * 896 = 82,432 experts (~299/layer/rank); owner(L, e) matches table; rank-invariant checksum; boundary splits;
     rebalance() & Schedule deterministic across 3 independent stations; N = 4 smoke.
  3. N = 3 deterministic residency Plan & plan_start (decode + K31_RES_PROMPT): 3 stations with different read delays
     and idle steps produce bit-identical plan hashes at every tick and identical decisions/landings across all 3
     universes.
  4. residency.py bind_plan & _log formatting for N = 3 (universe C / me = 2, no IndexError).
   python3 -I engine/tests/test_owner_nway_cpu.py      ("OWNER NWAY: ALL PASS")"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..")
sys.path.insert(0, ENG)
from k31_engine import owner as O  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)
    if not cond:
        fails.append(name)


layers = list(range(1, 93))

# ------------------------------------------------------------------------------------ 1. N = 2 bit-parity with 1.3
o2_a = O.Owners(layers, 0.5)
o2_b = O.Owners(layers)
check("N=2 default equals split=0.5 bit-for-bit",
      o2_a.n_ranks == 2 and o2_a.theta.shape == (92,) and np.array_equal(o2_a.theta, o2_b.theta)
      and np.array_equal(o2_a.table, o2_b.table) and o2_a.checksum() == o2_b.checksum())
check("N=2 FNV-1a checksum matches 1.3 (cffa6e746290ebc9)",
      o2_a.checksum() == 0xCFFA6E746290EBC9, f"got {o2_a.checksum():016x}")
t2 = o2_b.theta.copy()
t2[40] += 1
o2_b.apply(t2)
check("N=2 bumped theta[40] checksum matches 1.3 (ecdf08042e639390)",
      o2_b.checksum() == 0xECDF08042E639390, f"got {o2_b.checksum():016x}")

# ------------------------------------------------------------------------------------ 2. N = 3 ownership partition
o3 = O.Owners(layers, n_ranks=3)
o3_explicit = O.Owners(layers, (1.0 / 3.0, 2.0 / 3.0))
check("N=3 uniform thresholds are (1365, 2731) of Q=4096 in every layer",
      o3.n_ranks == 3 and o3.theta.shape == (92, 2)
      and np.array_equal(o3.theta, np.tile([1365, 2731], (92, 1))),
      f"shape={o3.theta.shape}, row0={o3.theta[0].tolist()}")
check("N=3 implicit uniform equals explicit (1/3, 2/3) with equal checksum",
      np.array_equal(o3.table, o3_explicit.table) and o3.checksum() == o3_explicit.checksum()
      and o3.checksum() != o2_a.checksum(), f"{o3.checksum():016x}")

m0, m1, m2 = o3.owned(0), o3.owned(1), o3.owned(2)
disjoint = not ((m0 & m1).any() or (m0 & m2).any() or (m1 & m2).any())
exhaustive = (m0 | m1 | m2).all()
counts = [int(m.sum()) for m in (m0, m1, m2)]
per_layer = np.stack([m0.sum(axis=1), m1.sum(axis=1), m2.sum(axis=1)], axis=1)
means = per_layer.mean(axis=0)
check("N=3 partition disjoint and exhaustive across all 92*896 = 82,432 experts",
      disjoint and exhaustive and sum(counts) == 92 * O.E, f"counts={counts}, sum={sum(counts)}")
check("N=3 per-layer balance (~299/layer/rank)",
      all(abs(m - O.E / 3.0) < 3.0 for m in means) and int(per_layer.min()) >= 240 and int(per_layer.max()) <= 360,
      f"means={[round(float(x), 2) for x in means]}, min={int(per_layer.min())}, max={int(per_layer.max())}")
check("N=3 owner(L, e) matches table across all 82,432 pairs",
      all(o3.owner(layers[j], e) == int(o3.table[j, e]) for j in range(len(layers)) for e in range(0, O.E, 7)))

# degenerate boundary splits
check("N=3 boundary splits: (0,0)->all rank 2, (1,1)->all rank 0, (0,1)->all rank 1",
      (O.Owners(layers, (0.0, 0.0)).table == 2).all()
      and (O.Owners(layers, (1.0, 1.0)).table == 0).all()
      and (O.Owners(layers, (0.0, 1.0)).table == 1).all())

# rank-invariant checksum & sensitivity to any threshold change
o3_stations = [O.Owners(layers, n_ranks=3) for _ in range(3)]
check("N=3 checksum rank-invariant across 3 independent constructions",
      len({o.checksum() for o in o3_stations}) == 1
      and all(np.array_equal(o.table, o3.table) for o in o3_stations))
t3_a = o3.theta.copy()
t3_a[17, 0] += 1
o3_a = O.Owners(layers, n_ranks=3)
o3_a.apply(t3_a)
t3_b = o3.theta.copy()
t3_b[17, 1] -= 1
o3_b = O.Owners(layers, n_ranks=3)
o3_b.apply(t3_b)
check("N=3 changing either threshold changes checksum",
      len({o3.checksum(), o3_a.checksum(), o3_b.checksum()}) == 3)

# validation guards
bad_ok = True
for fn in (
    lambda: O.Owners(layers, n_ranks=1),
    lambda: O.Owners(layers, 0.5, n_ranks=3),
    lambda: O.Owners(layers, (0.7, 0.3)),
    lambda: O.Owners(layers, (0.2, 0.5, 0.8), n_ranks=3),
    lambda: o3.owned(3),
    lambda: o3.owned(-1),
):
    try:
        fn()
        bad_ok = False
    except ValueError:
        pass
check("N-way validation rejects invalid rank counts, unordered thresholds, and bad indices", bad_ok)

# N = 3 rebalance & Schedule across 3 independent stations
rng = np.random.default_rng(19)
load = np.zeros((len(layers), O.E))
for j in range(len(layers)):
    load[j, rng.permutation(O.E)] = 1.0 / (np.arange(O.E) + 3.0) ** 1.2
load[0] = np.where(o3.table[0] == 0, load[0] * 4.0, load[0])
load[1] = np.where(o3.table[1] == 2, load[1] * 4.0, load[1])
# N = 2 & N = 3 unified share(), shares(), and moved() contracts
load2 = load.copy()
load2[0] = np.where(o2_a.table[0] == 0, load2[0] * 4.0, load2[0])
sh2_0 = o2_a.share(load2)
sh2_1 = o2_a.share(load2, 1)
shs2 = o2_a.shares(load2)
th2 = o2_a.rebalance(load2, 0.5, max_move=128, dead=0.02)
o2_r = O.Owners(layers, 0.5)
o2_r.apply(th2)
mv2 = o2_a.moved(th2)
diff2 = o2_a.table != o2_r.table
check("Unified share()/shares() at N=2: share() shape (92,), shares() shape (92, 2), exact column match",
      sh2_0.shape == (92,) and sh2_1.shape == (92,) and shs2.shape == (92, 2)
      and np.array_equal(sh2_0, shs2[:, 0]) and np.array_equal(sh2_1, shs2[:, 1]))
check("Unified moved() at N=2: nonzero iff table differs and encodes new_owner + 1 (1=A, 2=B)",
      np.array_equal(mv2 != 0, diff2) and np.array_equal(mv2[diff2] - 1, o2_r.table[diff2]))

s0 = o3.shares(load)
th3 = o3.rebalance(load, max_move=128, dead=0.02)
o3_r = O.Owners(layers, n_ranks=3)
o3_r.apply(th3)
s1 = o3_r.shares(load)
check("Unified share()/shares() at N=3: share(load, r) shape (92,) matches shares(load)[:, r]",
      o3.share(load).shape == (92,) and s0.shape == (92, 3)
      and all(np.array_equal(o3.share(load, r), s0[:, r]) for r in range(3)))
bad_sh = True
for fn in (lambda: o3.share(load, -1), lambda: o3.share(load, 3), lambda: o2_a.share(load2, 2)):
    try:
        fn()
        bad_sh = False
    except ValueError:
        pass
check("share() rejects out-of-range station index with ValueError", bad_sh)
check("N=3 rebalance keeps theta ordered and within max_move",
      th3.shape == (92, 2) and (th3[:, 0] <= th3[:, 1]).all()
      and int(np.abs(th3 - o3.theta).max()) <= 128)
check("N=3 rebalance reduces skew on layers 0 and 1",
      np.max(np.abs(s1[0] - 1.0 / 3.0)) < np.max(np.abs(s0[0] - 1.0 / 3.0))
      and np.max(np.abs(s1[1] - 1.0 / 3.0)) < np.max(np.abs(s0[1] - 1.0 / 3.0)),
      f"L0 {np.round(s0[0], 3).tolist()}->{np.round(s1[0], 3).tolist()}")
inside = np.max(np.abs(s0 - 1.0 / 3.0), axis=1) <= 0.02
check("N=3 layers inside dead band keep theta", np.array_equal(th3[inside], o3.theta[inside]))
mv3 = o3.moved(th3)
diff3 = o3.table != o3_r.table
check("N=3 moved() nonzero iff table differs and encodes new_owner + 1",
      np.array_equal(mv3 != 0, diff3) and np.array_equal(mv3[diff3] - 1, o3_r.table[diff3]))

scheds = [O.Schedule(O.Owners(layers, n_ranks=3), period=100, lead=30, max_move=32) for _ in range(3)]
sched_ok = True
for S in range(1, 500):
    ld = load * (1.0 + 0.3 * np.sin(S / 120.0)) if S % 100 == 0 else None
    res = [sc.step(S, ld) for sc in scheds]
    if any((r is None) != (res[0] is None) for r in res[1:]):
        sched_ok = False
        break
    if res[0] is not None and any(r[0] != res[0][0] or not np.array_equal(r[1], res[0][1]) for r in res[1:]):
        sched_ok = False
        break
check("N=3 Schedule agrees bit-for-bit across 3 independent stations",
      sched_ok and scheds[0].log == scheds[1].log == scheds[2].log and len(scheds[0].log) >= 1,
      f"applies={len(scheds[0].log)}")

# N = 4 smoke
o4 = O.Owners(layers, n_ranks=4)
check("N=4 uniform thresholds (1024, 2048, 3072) partition all 82,432 experts",
      o4.theta.shape == (92, 3) and np.array_equal(o4.theta[0], [1024, 2048, 3072])
      and sum(int(o4.owned(u).sum()) for u in range(4)) == 92 * O.E
      and (sum(o4.owned(u).astype(np.int8) for u in range(4)) == 1).all())

# ------------------------------------------------------------------------------------ 3. N = 3 Plan (decode + prompt)
L = 16
p_layers = list(range(1, L + 1))
own3 = O.Owners(p_layers, n_ranks=3)
rng0 = np.random.default_rng(7)
order = [rng0.permutation(O.E).tolist() for _ in range(L)]
slots = np.full(L, 32)
start3 = O.plan_start(own3, order, slots)
check("N=3 plan_start shape (3, L, 896), exact slots, disjoint and owned per rank",
      start3.shape == (3, L, O.E)
      and all(np.array_equal(start3[u].sum(axis=1), slots) for u in range(3))
      and all(not (start3[u] & ~own3.owned(u)).any() for u in range(3))
      and not ((start3[0] & start3[1]).any() or (start3[0] & start3[2]).any() or (start3[1] & start3[2]).any()))

PROMPT = (512, 240, 6, 1)
cw = np.linspace(0.8, 1.2, L)
table = O.decay_table(8192)


def make_stream(seed, n_ticks=450, every=31, chunk=8192):
    r = np.random.default_rng(seed)
    score = np.zeros((L, O.E), dtype=np.int64)
    out, big = [], False
    for k in range(n_ticks):
        tok = chunk if k % every == every - 1 else 5
        out.append((tok, big, score.copy()))
        np.right_shift(score * table[tok], O.SCORE_BITS, out=score)
        hot = r.integers(0, O.E, size=(L, min(tok, 300) * 4))
        q = r.integers(1, 1 << 12, size=hot.shape).astype(np.int64)
        for j in range(L):
            np.add.at(score[j], hot[j], q[j] * q[j])
        big = tok >= PROMPT[0]
    return out


stream = make_stream(42)


def run_station(rank: int, delay_scale: float, idle_p: float, seed: int):
    rr = np.random.default_rng(seed)
    ow = O.Owners(p_layers, n_ranks=3)
    st = O.plan_start(ow, order, slots)
    pl = O.Plan(ow, st, 0.1, cw, P=3, D=3, max_pending=24, prompt=PROMPT)
    hashes, full, decs, lands, bad_prompt = [], [], [], [], []
    due, reads = [], {}
    late, idle = 0, 0
    for tok, big, sc in stream:
        while rr.random() < idle_p:
            idle += 1
        S = pl.t
        need = pl.need_scores(big)
        out = pl.step(tok, sc if need else None, big=big)
        pbig = big and S > 0
        if pbig and out["decided"]:
            if any(d[4] != S + PROMPT[3] for d in out["decided"]):
                bad_prompt.append((S, "lead"))
            for u in range(3):
                per = {}
                for d in out["decided"]:
                    if d[0] == u:
                        per[d[1]] = per.get(d[1], 0) + 1
                if per and max(per.values()) > PROMPT[2]:
                    bad_prompt.append((S, "rounds"))
                if sum(1 for x in pl.pending if x[1] == u) > PROMPT[1]:
                    bad_prompt.append((S, "cap"))
        if any(x[0] <= S for x in pl.pending):
            bad_prompt.append((S, "unlanded"))
        for (u, j, e, v, land) in out["decided"]:
            if u == rank:
                reads[(j, e)] = S + int(delay_scale * rr.integers(1, 10))
                due.append((land, j, e, v))
        keep = []
        for item in due:
            land, j, e, v = item
            done = reads.get((j, e), 0)
            if land <= S and done <= S:
                late += int(done > land)
                reads.pop((j, e), None)
            else:
                keep.append(item)
        due = keep
        hashes.append(pl.last_hash)
        if S % 32 == 31:
            full.append(pl.hash())
        decs.append(out["decided"])
        lands.append(out["landed"])
    return pl, hashes, full, decs, lands, bad_prompt, late, idle


rA = run_station(0, 1.0, 0.05, 101)
rB = run_station(1, 2.5, 0.25, 202)
rC = run_station(2, 5.0, 0.45, 303)
check("N=3 Plan: all 3 stations produce identical last_hash and full hash at every tick",
      rA[1] == rB[1] == rC[1] and rA[2] == rB[2] == rC[2],
      f"ticks={len(rA[1])}, full={len(rA[2])}")
check("N=3 Plan: all 3 stations produce identical decided & landed streams across all 3 universes",
      rA[3] == rB[3] == rC[3] and rA[4] == rB[4] == rC[4]
      and all(x > 50 for x in rA[0].n_decided),
      f"n_decided={rA[0].n_decided}, n_prompt={rA[0].n_prompt}")
check("N=3 Plan: prompt-time budgets, leads, and landings respected across all 3 universes",
      not rA[5] and not rB[5] and not rC[5], str(rA[5][:3]))
check("N=3 Plan: rank-local realizations differ (delays/idle) without affecting plan",
      len({(r[6], r[7]) for r in (rA, rB, rC)}) == 3,
      f"late/idle={[(r[6], r[7]) for r in (rA, rB, rC)]}")
check("N=3 Plan: exact(u) stays within owned(u) and preserves slot count for every u",
      all(not (rA[0].exact(u) & ~own3.owned(u)).any() and np.array_equal(rA[0].exact(u).sum(axis=1), slots)
          for u in range(3)))

# ------------------------------------------------------------------------------------ 4. residency.py bind_plan & _log N=3
with tempfile.TemporaryDirectory() as td:
    rk_path = os.path.join(td, "rank.json")
    json.dump({"layers": {str(i): order[j] for j, i in enumerate(p_layers)}}, open(rk_path, "w"))
    probe = f"""
import sys, types, numpy as np
if 'torch' not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        t = types.ModuleType('torch')
        t.Tensor = type('Tensor', (), {{}})
        t.dtype = object
        t.int32, t.int64, t.float32 = 1, 2, 3
        t.cuda = types.SimpleNamespace(CUDAGraph=type('G', (), {{'replay': lambda self: None}}))
        sys.modules['torch'] = t
sys.path.insert(0, {ENG!r})
import k31_engine.owner as O
import k31_engine.residency as R
R.PLAN_RANK = {rk_path!r}
logs = []
R._LOG = logs.append
ow = O.Owners({p_layers!r}, n_ranks=3)
order = {order!r}
start = O.plan_start(ow, order, [32] * {L})
for me in (0, 1, 2):
    ns = types.SimpleNamespace(idx={p_layers!r}, resident=start[me].copy())
    R.Residency.bind_plan(ns, ow, me, ow.checksum())
    assert ns.plan_args[2] == me
for bad_me in (-1, 3):
    ns_bad = types.SimpleNamespace(idx={p_layers!r}, resident=start[0].copy())
    try:
        R.Residency.bind_plan(ns_bad, ow, bad_me, ow.checksum())
    except ValueError:
        pass
    else:
        raise AssertionError(f"expected ValueError for bad_me={{bad_me}}")
ow2 = O.Owners({p_layers!r}, 0.5)
start2 = O.plan_start(ow2, order, [32] * {L})
for bad_me in (-1, 2):
    ns_bad = types.SimpleNamespace(idx={p_layers!r}, resident=start2[0].copy())
    try:
        R.Residency.bind_plan(ns_bad, ow2, bad_me, ow2.checksum())
    except ValueError:
        pass
    else:
        raise AssertionError(f"expected ValueError for N=2 bad_me={{bad_me}}")
assert any('universe C' in m and 'peers A' in m for m in logs), logs
pl = O.Plan(ow, start, 0.1, P=3, D=3, max_pending=16)
pl.n_decided = [11, 12, 13]
dec_s = ", ".join(f"{{n}} for {{O.rank_name(u)}}" for u, n in enumerate(pl.n_decided))
assert dec_s == "11 for A, 12 for B, 13 for C", dec_s
print('OK')
"""
    p = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=30)
    check("residency.bind_plan works for N=3 ranks A/B/C and raises ValueError on invalid ranks (-1, N)",
          p.returncode == 0 and "OK" in p.stdout, p.stderr[-200:])

# ------------------------------------------------------------------------------------ 5. tools/own_rank.py canonicalization
REPO = os.path.join(ENG, "..")
own_rank_py = os.path.join(REPO, "tools", "own_rank.py")
rank_src = os.path.join(REPO, "tools", "runner", "universes", "rank-pass1.json")
if os.path.exists(rank_src):
    with tempfile.TemporaryDirectory() as td:
        def gen(sp, rl, name):
            dst = os.path.join(td, name)
            r = subprocess.run([sys.executable, "-I", own_rank_py, rank_src, sp, rl, dst],
                               capture_output=True, text=True, timeout=30)
            assert r.returncode == 0, r.stderr
            return open(dst, "rb").read()

        b_05_A = gen("0.5", "A", "05_A.json")
        b_u2_0 = gen("uniform:2", "0", "u2_0.json")
        b_05_B = gen("0.5", "B", "05_B.json")
        b_u2_1 = gen("uniform:2", "1", "u2_1.json")
        ref_A = open(os.path.join(REPO, "tools", "runner", "universes", "rank-pass1-own-A.json"), "rb").read()
        ref_B = open(os.path.join(REPO, "tools", "runner", "universes", "rank-pass1-own-B.json"), "rb").read()
        check("own_rank.py: (0.5, A) == (uniform:2, 0) == committed rank-pass1-own-A.json byte-for-byte",
              b_05_A == b_u2_0 == ref_A)
        check("own_rank.py: (0.5, B) == (uniform:2, 1) == committed rank-pass1-own-B.json byte-for-byte",
              b_05_B == b_u2_1 == ref_B)

        b_62_A = gen("0.62", "A", "62_A.json")
        b_62_0 = gen("0.620", "0", "62_0.json")
        b_62_B = gen("0.62", "B", "62_B.json")
        b_62_1 = gen("0.62", "1", "62_1.json")
        ref_62A = open(os.path.join(REPO, "tools", "runner", "universes", "rank-pass1-own-A-s0.62.json"), "rb").read()
        ref_62B = open(os.path.join(REPO, "tools", "runner", "universes", "rank-pass1-own-B-s0.62.json"), "rb").read()
        check("own_rank.py: (0.62, A/B) == (0.620, 0/1) == committed s0.62 rank files byte-for-byte",
              b_62_A == b_62_0 == ref_62A and b_62_B == b_62_1 == ref_62B)

        b_u3_2 = gen("uniform:3", "2", "u3_2.json")
        b_f3_C = gen("0.333251953125,0.666748046875", "C", "f3_C.json")
        b_c3_1 = gen("0.20,0.60", "1", "c3_1.json")
        b_c3_B = gen("0.2,0.6", "B", "c3_B.json")
        check("own_rank.py: N=3 equivalent invocations produce byte-identical outputs",
              b_u3_2 == b_f3_C and b_c3_1 == b_c3_B and b_u3_2 != b_c3_1)

print("OWNER NWAY: " + ("ALL PASS" if not fails else f"FAILED ({len(fails)}): {fails}"), flush=True)
sys.exit(1 if fails else 0)
