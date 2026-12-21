"""CPU check of K31_FNV_NATIVE (owner.fnv64 by libk31host.so's k31_fnv64, k31_engine/csrc/k31host.cc): the library built
here with g++ as build.sh builds it; its known answers against the Python loop; random arrays of every length around the
8-byte words and their tails, several arrays of several dtypes in a row; the plan's own hash (owner.Plan) at every tick
of a few hundred with decisions, both ways, and K31_RES_SCORE_AGE's mark in it; the fallbacks (the switch off, no
library, a library that answers wrong: the Python loop serves, with the same values); the time of both on ~48 KB.
  python3 tests/test_fnv_native_cpu.py      (in the image: g++, numpy; "FNV NATIVE CPU: ALL PASS")"""
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from k31_engine import owner as O  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def fresh(on, path):
    """owner's native form looked up again with these settings"""
    os.environ["K31_FNV_NATIVE"] = "1" if on else "0"
    os.environ["K31_HOST_LIB"] = path
    O._NAT["tried"], O._NAT["lib"] = False, None


tmp = tempfile.mkdtemp(prefix="fnv-")
lib = os.path.join(tmp, "libk31host.so")
src = os.path.join(HERE, "..", "k31_engine", "csrc", "k31host.cc")
r = subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-o", lib, src],
                   capture_output=True, text=True)
check("k31host.cc builds with g++ as build.sh builds it (no warnings)", r.returncode == 0, r.stderr[-400:])

fresh(True, lib)
check("the native form is on (its known answers match the Python loop)", O.native_on())
rng = np.random.default_rng(5)
bad = []
for n in list(range(0, 70)) + [127, 128, 129, 1000, 4096, 4097, 65539]:
    a = rng.integers(0, 256, size=n, dtype=np.uint8)
    if O.fnv64(a) != O.fnv64(a, python=True):
        bad.append(n)
check("random bytes, every length 0-69 and some longer: the same hash both ways", not bad, f"differ at {bad[:5]}")
arrs = [np.array([3, -1, 1 << 62], dtype="<i8"), np.packbits(rng.integers(0, 2, size=(2, 92, 896)).astype(bool)),
        rng.integers(0, 256, size=13, dtype=np.uint8), rng.integers(-5, 5, size=(7, 3)).astype(np.int32),
        np.zeros(0, dtype=np.int64), rng.random(11)]
check("several arrays of several dtypes in a row: the same hash both ways", O.fnv64(*arrs) == O.fnv64(*arrs, python=True))
check("the hash runs on from one array to the next, in order", O.fnv64(arrs[0], arrs[2]) != O.fnv64(arrs[2], arrs[0])
      and O.fnv64(arrs[0], arrs[2]) == O.fnv64(arrs[0], arrs[2], python=True))

# the plan's hash at every tick, both ways (owner.Plan.step's decisions on drifting integer scores)
layers = list(range(1, 13))
own = O.Owners(layers, 0.5)
order = [rng.permutation(896).tolist() for _ in layers]
start = O.plan_start(own, order, [40] * len(layers))
class PyPlan(O.Plan):
    """the same plan with every hash by the Python loop"""

    def hash(self, python=False):
        return O.Plan.hash(self, python=True)


pl = O.Plan(own, start, 0.1, None, P=3, D=3, max_pending=42)
pp = PyPlan(own, start, 0.1, None, P=3, D=3, max_pending=42)
sc = np.zeros((len(layers), 896), dtype=np.int64)
diff, decided = 0, 0
for t in range(300):
    sc = (sc * 60000) >> 16
    for j in range(len(layers)):
        ids = rng.choice(896, 24)
        sc[j, ids] += rng.integers(1, 1 << 30, size=24)
    if pl.need_scores():
        out = pl.step(7, sc.copy())
        pp.step(7, sc.copy())
    else:
        out = pl.step(0, None)
        pp.step(0, None)
    decided += len(out["decided"])
    diff += int(pl.last_hash != pp.last_hash) + int(pl.hash() != pl.hash(python=True))
check("the plan's hash at every tick of 300 (with decisions): the same both ways", diff == 0 and decided > 100,
      f"{diff} differ, {decided} swaps decided")
check("the plan keeps its decision's hash times (hash_ns)", pl.hash_ns[1] >= pl.hash_ns[0] > 0, str(pl.hash_ns))
h1 = O.Plan(own, start, 0.1, None, P=3, D=3, max_pending=42).hash()
h1b = O.Plan(own, start, 0.1, None, P=3, D=3, max_pending=42, age=1).hash()
h2 = O.Plan(own, start, 0.1, None, P=3, D=3, max_pending=42, age=2).hash()
check("K31_RES_SCORE_AGE: age 1 leaves the hash as it was, age 2 marks it", h1 == h1b and h2 != h1)


# K31_RES_TICK_CHECK's live check (RESTK's a4fTq, 12-19: 758 plan hashes checked, 758 differed): compared after step()
# returned, the hash read the next tick's count; the plan's own check (check_py) compares on the same state, in step
def run_plan(p, seed, n=300):
    """n ticks of p on drifting integer scores; (decisions, decisions whose hash differs from a Python one made after
    step() returned)"""
    r_ = np.random.default_rng(seed)
    s_ = np.zeros((len(layers), 896), dtype=np.int64)
    nd = na = 0
    for _ in range(n):
        s_ = (s_ * 60000) >> 16
        for j in range(len(layers)):
            s_[j, r_.choice(896, 24)] += r_.integers(1, 1 << 30, size=24)
        if p.need_scores():
            p.step(7, s_.copy())
            nd += 1
            na += int(p.hash(python=True) != p.last_hash)
        else:
            p.step(0, None)
    return nd, na


pc = O.Plan(own, start, 0.1, None, P=3, D=3, max_pending=42)
pc.check_py = 4
nd, na = run_plan(pc, 11)
check("the live check in the plan's step: every 4th decision's hash again by the Python loop, the same state, 0 differ",
      O.native_on() and nd > 50 and getattr(pc, "n_py_checked", 0) == nd // 4 and getattr(pc, "n_py_bad", 0) == 0,
      f"{getattr(pc, 'n_py_checked', 0)} checked of {nd} decisions, {getattr(pc, 'n_py_bad', 0)} differ")
check("the old comparison, after step() returned: every one differs (the hash holds the next tick's count)", na == nd,
      f"{na} of {nd}")


class BadPlan(O.Plan):
    """a plan whose native hash answers wrong: the check has to see it"""

    def hash(self, python=False):
        h = O.Plan.hash(self, python=python)
        return h if python else h ^ 1


pb = BadPlan(own, start, 0.1, None, P=3, D=3, max_pending=42)
pb.check_py = 1
nd, _na = run_plan(pb, 12, 60)
check("a hash that differs is counted, every one", nd > 10 and getattr(pb, "n_py_checked", 0) == nd and
      getattr(pb, "n_py_bad", 0) == nd, f"{getattr(pb, 'n_py_bad', 0)} of {getattr(pb, 'n_py_checked', 0)}")
po = O.Plan(own, start, 0.1, None, P=3, D=3, max_pending=42)
nd, _na = run_plan(po, 13, 60)
check("without check_py no second hash (the plan as it was)", nd > 10 and not hasattr(po, "n_py_checked"))
os.environ["K31_RES_TICK_CHECK"] = "4"
from k31_engine import residency as R  # noqa: E402
rs = object.__new__(R.Residency)
rs.plan = O.Plan(own, start, 0.1, None, P=3, D=3, max_pending=42)
R.Residency._check_hash(rs)
c1 = rs.plan.check_py
rs.plan.check_py = 7                                         # (set once: a later call leaves it)
R.Residency._check_hash(rs)
nd, _na = run_plan(rs.plan, 14, 60)
check("residency's _check_hash hands K31_RES_TICK_CHECK to the plan before its decisions, once; the counts the line reads",
      R.TICK_CHECK == 4 and c1 == 4 and rs.plan.check_py == 7 and getattr(rs.plan, "n_py_checked", 0) == nd // 7 and
      getattr(rs.plan, "n_py_bad", 0) == 0, f"{c1} {rs.plan.check_py} {getattr(rs.plan, 'n_py_checked', 0)} of {nd}")

# the fallbacks: the same values from the Python loop
fresh(False, lib)
check("K31_FNV_NATIVE=0: the Python loop", not O.native_on() and O.fnv64(*arrs) == O.fnv64(*arrs, python=True))
fresh(True, os.path.join(tmp, "missing.so"))
check("no library: the Python loop", not O.native_on() and O.fnv64(*arrs) == O.fnv64(*arrs, python=True))
wrong = os.path.join(tmp, "wrong.cc")
with open(wrong, "w") as f:
    f.write('#include <cstdint>\nextern "C" uint64_t k31_fnv64(uint64_t h, const void* p, uint64_t n) '
            '{ (void)p; return h ^ n; }\n')
badlib = os.path.join(tmp, "libwrong.so")
r = subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-o", badlib, wrong], capture_output=True, text=True)
fresh(True, badlib)
check("a library that answers wrong is refused at first use: the Python loop",
      r.returncode == 0 and not O.native_on() and O.fnv64(*arrs) == O.fnv64(*arrs, python=True))

# the time of both on the plan's ~48 KB
fresh(True, lib)
big = rng.integers(0, 256, size=48 * 1024, dtype=np.uint8)
t0 = time.perf_counter()
for _ in range(5):
    O.fnv64(big, python=True)
t1 = time.perf_counter()
for _ in range(50):
    O.fnv64(big)
t2 = time.perf_counter()
py_us, nat_us = 1e6 * (t1 - t0) / 5, 1e6 * (t2 - t1) / 50
print(f"     48 KB: the Python loop {py_us:.0f} us, the native one {nat_us:.1f} us", flush=True)
check("the native form is at least 20 times faster on 48 KB", O.native_on() and nat_us * 20 < py_us,
      f"{py_us:.0f} against {nat_us:.1f} us")
print("FNV NATIVE CPU: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
