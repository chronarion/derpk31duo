"""owner.py (the sharded lockstep's expert ownership), CPU only:
  hash       u(L, e) against a plain-integer murmur3 finalizer for sampled (layer, expert) pairs
  split      at 0.5 each layer's table gives A about half the experts; theta 0 / Q give all to B / A
  same       two independently built tables (as two stations build them) are byte-equal with equal checksums; any
             theta change changes the checksum
  rebalance  a skewed load (hot experts, one layer heavily on A) moves theta towards the target share within
             max_move, a layer inside the dead band keeps theta, moved() is exactly the table's difference
  schedule   two schedules fed the same loads decide and apply at the named steps with the same checksums
   python3 -I test_owner.py           (/engine on sys.path)                                  ("OWNER: ALL PASS")"""
import sys

sys.path.insert(0, "/engine")
import numpy as np  # noqa: E402

from k31_engine import owner  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def fmix_py(x):
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x ^= x >> 16
    return x


layers = list(range(1, 93))
o = owner.Owners(layers, 0.5)
rng = np.random.default_rng(5)
pairs = [(int(rng.integers(0, len(layers))), int(rng.integers(0, owner.E))) for _ in range(500)]
check("u(L, e) equals the plain-integer finalizer on 500 pairs",
      all(int(o.u[j, e]) == fmix_py(((layers[j] << 10) | e) ^ owner.SEED) for j, e in pairs))
sA = (o.table == 0).mean(axis=1)
check(f"split 0.5: A owns {100 * sA.min():.1f}-{100 * sA.max():.1f}% of a layer's experts (mean {100 * sA.mean():.1f}%)",
      abs(sA.mean() - 0.5) < 0.01 and sA.min() > 0.42 and sA.max() < 0.58)
check("split 0 / 1: every expert on B / on A",
      (owner.Owners(layers, 0.0).table == 1).all() and (owner.Owners(layers, 1.0).table == 0).all())
o2 = owner.Owners(layers, 0.5)
check(f"two stations' tables byte-equal, checksums equal ({o.checksum():016x})",
      np.array_equal(o.table, o2.table) and o.checksum() == o2.checksum())
t = o2.theta.copy()
t[40] += 1
o2.apply(t)
check(f"one layer's theta one step up: the checksum changes ({o2.checksum():016x})", o2.checksum() != o.checksum())

# a skewed load: Zipf-like per layer by a random order of experts; layer 0 made heavy on A's side
load = np.zeros((len(layers), owner.E))
for j in range(len(layers)):
    load[j, rng.permutation(owner.E)] = 1.0 / (np.arange(owner.E) + 3.0) ** 1.2
load[0] = np.where(o.table[0] == 0, load[0] * 4.0, load[0])
s0 = o.share(load)
th = o.rebalance(load, 0.5, max_move=128, dead=0.02)
o3 = owner.Owners(layers, 0.5)
o3.apply(th)
s1 = o3.share(load)
moved_layers = int((th != o.theta).sum())
check(f"rebalance: layer 0's share {s0[0]:.3f} -> {s1[0]:.3f} (target 0.5, within 128 steps: "
      f"theta {o.theta[0]} -> {th[0]})", abs(s1[0] - 0.5) < abs(s0[0] - 0.5) and abs(int(th[0]) - int(o.theta[0])) <= 128)
inside = np.abs(s0 - 0.5) <= 0.02
check(f"layers inside the dead band keep theta ({int(inside.sum())} of {len(layers)}); {moved_layers} layers move",
      np.array_equal(th[inside], o.theta[inside]))
worse = (np.abs(s1 - 0.5) > np.abs(s0 - 0.5) + 1e-12) & ~inside
check(f"no moved layer ends farther from the target ({int(worse.sum())})", not worse.any())
mv = o.moved(th)
diff = o.table != o3.table
check(f"moved(): {int((mv == 1).sum())} experts to A, {int((mv == 2).sum())} to B, exactly where the tables differ",
      np.array_equal(mv != 0, diff) and np.array_equal(mv == 1, diff & (o3.table == 0))
      and np.array_equal(mv == 2, diff & (o3.table == 1)))
th2 = o.rebalance(load, 0.5, max_move=128, dead=0.02)
check("rebalance twice on the same load: the same theta", np.array_equal(th, th2))

# schedules on two "stations", fed the same loads
sa = owner.Schedule(owner.Owners(layers, 0.5), period=100, lead=30, max_move=32)
sb = owner.Schedule(owner.Owners(layers, 0.5), period=100, lead=30, max_move=32)
events = []
for S in range(1, 1000):
    ld = load * (1.0 + 0.3 * np.sin(S / 150.0)) if S % 100 == 0 else None
    ra, rb = sa.step(S, ld), sb.step(S, ld)
    if ra is not None:
        events.append((S, ra[0]))
    if (ra is None) != (rb is None) or (ra is not None and (ra[0] != rb[0] or not np.array_equal(ra[1], rb[1]))):
        check(f"schedules disagree at step {S}", False)
        break
kinds = [k for _, k in events]
check(f"schedules: {kinds.count('decide')} decisions at steps % 100 == 0, {kinds.count('apply')} applies 30 steps "
      f"later; both logs equal",
      sa.log == sb.log and all(S % 100 == 0 for S, k in events if k == "decide")
      and all(S % 100 == 30 for S, k in events if k == "apply") and kinds.count("decide") >= 1)
print("OWNER: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
