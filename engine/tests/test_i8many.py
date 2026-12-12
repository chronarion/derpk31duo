"""K31_I8_MANY (csrc/i8many.cu, w8i.many; docs/between-many.md "Many rows"): the int8 GEMV of 9 - 40 rows on grids of one wave, against the
served one (dense_i8_rows).
  bits    on the old grid the served one's; on the new ones close to them, the same every time, eager and from a graph; added to rows
  times   the drafter's five layers' linears (2 GB of weights: none is in the L2), a head's half, single shapes of the target's layers
  engine/tests/run_unit.sh i8many test_i8many.py           ("I8MANY: ALL PASS"; under 1 minute, ~10 GB of HBM; WAVES=1,2)"""
import ctypes
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import w8i  # noqa: E402

dev = torch.device("cuda")
gen = torch.Generator(device=dev).manual_seed(5)
randn = lambda *s: torch.randn(*s, device=dev, generator=gen)                              # noqa: E731
WAVES = [int(v) for v in os.environ.get("WAVES", "1,2,3").split(",")]       # 1 one wave, 2 ... with x shared, 3 by tensor copies
served = w8i._lib().dense_i8_rows
fails = []


def check(name, ok, why=""):
    if not ok:
        fails.append(name)
        print(f"FAIL {name}: {why}", flush=True)


def call(wave, w, x, y, acc=0):
    if wave >= 0:
        return w8i.many(x, w, y, acc, wave)
    for r in range(0, x.shape[0], 32):
        served(x[r:r + 32], w.q, w.s, y[r:r + 32], w.spw, acc, 1)


def us(fn, reps=15):
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(2_000_000)                         # (~1 ms: the launches queue up behind it)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts[3:])


name = lambda w: ("served", "old grid", "one wave", "x shared", "tensor copies")[w + 1]                   # noqa: E731
SHAPES = [(8192, 7168), (7168, 6144), (28672, 7168), (7168, 14336)]
ws = [(s, w8i.I8W(randn(*s).mul_(0.02).to(torch.bfloat16))) for _ in range(5) for s in SHAPES]
half = [w8i.I8W(randn(81920, 7168).mul_(0.02).to(torch.bfloat16)) for _ in range(2)]
single = {s: [w8i.I8W(randn(*s).mul_(0.02).to(torch.bfloat16)) for _ in range(max(2, 220_000_000 // (s[0] * s[1])))]
          for s in ((3584, 7168), (7168, 3584), (7168, 6144), (12288, 7168), (7168, 12288))}
xs = {k: randn(40, k).to(torch.bfloat16) for k in {s[1] for s in SHAPES} | {s[1] for s in single}}
ys = {n: tuple(torch.empty(40, n, dtype=torch.bfloat16, device=dev) for _ in range(2))
      for n in {s[0] for s in SHAPES} | {s[0] for s in single} | {81920}}

for s, w in ws[:4] + [((81920, 7168), half[0])] + [(s, v[0]) for s, v in single.items()]:
    for T in (9, 12, 15, 16, 17, 20, 24, 30, 32, 40):
        x, (a, b) = xs[s[1]][:T], ys[s[0]]
        call(-1, w, x, a[:T])
        for wave in [0] + WAVES:
            at = f"{s[0]} x {s[1]}, {T} rows, {name(wave)}"
            b.fill_(7)
            call(wave, w, x, b[:T])
            check(at + ": no other rows", bool((b[T:] == 7).all()))
            if wave == 0:
                check(at + ": the served bits", torch.equal(a[:T], b[:T]))
                continue
            e = float((a[:T].float() - b[:T].float()).norm() / a[:T].float().norm())
            check(at + ": close", e < 1e-4, f"{e:.1e}")
            one = b[:T].clone()
            for _ in range(5):
                call(wave, w, x, b[:T])
                check(at + ": the same again", torch.equal(one, b[:T]))
            if T in (16, 20, 24):
                base = randn(T, s[0]).to(torch.bfloat16)
                got = base.clone()
                call(wave, w, x, got, 1)
                check(at + ": added", torch.equal(got, (base + one)))
so = w8i.many_lib()
so.i8many_grid.restype = so.i8many_grid_s.restype = ctypes.c_int
print("I8MANY grids (groups a block * 100 + cluster size; with x shared at 16 and 24 rows): " + ", ".join(
    f"{n} x {k}: {so.i8many_grid(n, k, 152, 0)} -> {so.i8many_grid(n, k, 152, 1)}; {so.i8many_grid_s(n, k, 2, 152)}, "
    f"{so.i8many_grid_s(n, k, 3, 152)}; T {so.i8many_grid_t(n, k, 152)}" for n, k in SHAPES + list(single) + [(81920, 7168)]), flush=True)
print(f"I8MANY bits: {'as they should be' if not fails else 'WRONG'}", flush=True)


def layers5(wave, T):
    for s, w in ws:
        call(wave, w, xs[s[1]][:T], ys[s[0]][0][:T])


for T in (4, 8, 12, 16, 24, 32, 40):
    out = []
    for wave in ([-1] + WAVES + [-1] + WAVES) if T > 8 else ([-1, 3, -1, 3] if 3 in WAVES else []):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            layers5(wave, T)
        g.replay()
        torch.cuda.synchronize()
        out.append(f"{name(wave)} {us(g.replay):.0f}")
        del g
    print(f"I8MANY five layers' linears, {T} rows, us: " + ", ".join(out), flush=True)
if 3 in WAVES:                                                      # (up to 8 rows: form T against dense_i8, the bits)
    for s, w in ws[:4]:
        for T in (1, 4, 5, 8):
            a, b = ys[s[0]]
            call(-1, w, xs[s[1]][:T], a[:T])
            call(3, w, xs[s[1]][:T], b[:T])
            e = float((a[:T].float() - b[:T].float()).norm() / a[:T].float().norm())
            check(f"{s[0]} x {s[1]}, {T} rows, tensor copies: close", e < 1e-4, f"{e:.1e}")
for T in (16, 24):
    print(f"I8MANY a head's half, {T} rows, us: " + ", ".join(
        f"{name(wave)} {us(lambda: [call(wave, w, xs[7168][:T], ys[81920][0][:T]) for w in half]) / 2:.0f}" for wave in [-1] + WAVES),
        flush=True)
for s, v in single.items():
    for T in (16, 24):
        print(f"I8MANY {s[0]} x {s[1]}, {T} rows, us a call: " + ", ".join(
            f"{name(wave)} {us(lambda: [call(wave, w, xs[s[1]][:T], ys[s[0]][0][:T]) for w in v]) / len(v):.1f}"
            for wave in [-1] + WAVES) + f" (the HBM at 6.5 TB/s: {s[0] * s[1] / 6.5e6:.1f})", flush=True)
TAG = "I8MANY" if WAVES == [1] else f"I8MANY FORMS {','.join(map(str, WAVES))}"     # (K31_I8_MANY is form 1 alone)
print(f"{TAG}: " + ("ALL PASS" if not fails else f"FAILED: {len(fails)}"), flush=True)
