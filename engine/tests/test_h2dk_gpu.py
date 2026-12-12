"""K31_H2D_KERNEL (docs/small-copies.md) on one GPU: h2dk.upload against vLLM's async_tensor_h2d (the same values, with
and without `out`, over a ring of slots, while big copies run), residency._write from its pinned buffer in place, and how
long one small upload takes with eight 9 MB copies queued ahead of it, each way.
  python3 tests/test_h2dk_gpu.py            (seconds; "H2DK: ALL PASS")"""
import os
import sys
import time
import types

os.environ["K31_H2D_KERNEL"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from vllm.utils.torch_utils import async_tensor_h2d as orig  # noqa: E402

from k31_engine import h2dk, residency  # noqa: E402

dev = torch.device("cuda:0")
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


big = [(torch.empty(9_300_000, dtype=torch.uint8, pin_memory=True), torch.empty(9_300_000, dtype=torch.uint8, device=dev),
        torch.cuda.Stream(dev)) for _ in range(8)]


def load():
    for h, d, s in big:
        with torch.cuda.stream(s):
            d.copy_(h, non_blocking=True)


rng = np.random.default_rng(0)
bad, kept = 0, []
for i in range(2000):
    if i % 20 == 0:
        load()
    n = int(rng.integers(1, 200))
    src = rng.integers(-1000, 1 << 30, size=n)
    kind = i % 4
    if kind == 0:
        a, dt, out = src.astype(np.int32), torch.int64, None
    elif kind == 1:
        a, dt, out = src.astype(np.int32), None, None
    elif kind == 2:
        a, dt, out = src.astype(np.int32), None, torch.zeros(n, dtype=torch.int32, device=dev)
    else:
        a, dt, out = (src / 7).astype(np.float32), None, None
    got = h2dk.upload(orig, a, device=dev if out is None else None, dtype=dt, out=out)
    kept.append((got, orig(a, device=dev, dtype=dt), out))
    a[:] = 0                                                    # (the caller's array may change at once)
    if len(kept) == 100:
        torch.cuda.synchronize()
        bad += sum(not (torch.equal(x, y) and x.dtype == y.dtype and (o is None or o is x)) for x, y, o in kept)
        kept = []
check("2,000 uploads equal vLLM's", bad == 0, f"({bad} differ; {h2dk._S['n']} by kernels)")
check("they went by kernels", h2dk._S["n"] == 2000)
calls = []
o = lambda data, device=None, dtype=None, out=None: calls.append(1) or orig(data, device=device, dtype=dtype, out=out)  # noqa: E731
h2dk.upload(o, np.zeros(5000, dtype=np.int32), device=dev)
h2dk.upload(o, [1, 2, 3], device=dev, dtype=torch.int32)
h2dk.upload(o, np.zeros(3, dtype=bool), device=dev)
check("large arrays, lists and other types keep vLLM's path", len(calls) == 3)

# residency._write: an indexed write from the pinned buffer in place
ns = types.SimpleNamespace(upd_head=0, dev=dev)
ns.upd_pin = [torch.zeros((64, 3), dtype=torch.int64, pin_memory=True) for _ in range(8)]
ns.upd_ev = [None] * 8
ns._write = types.MethodType(residency.Residency._write, ns)
tabs = []
for views in (None, [h2dk.view(p) for p in ns.upd_pin]):
    ns.upd_view, ns.upd_head, ns.upd_ev = views, 0, [None] * 8
    tab = torch.full((92, 896), -1, dtype=torch.int32, device=dev)
    g = np.random.default_rng(5)
    for _ in range(300):
        n = int(g.integers(1, 150))                             # (more than a buffer's 64 rows: in pieces)
        keys = g.choice(92 * 896, size=n, replace=False)
        ns._write(tab, [(int(k) // 896, int(k) % 896, int(g.integers(0, 500))) for k in keys], torch.cuda.current_stream())
    torch.cuda.synchronize()
    tabs.append(tab)
check("residency map writes: the same table", torch.equal(*tabs), f"({int((tabs[0] >= 0).sum())} entries written)")

a = np.arange(9, dtype=np.int32)
t = {}
for name, f in (("vLLM's copy", lambda: orig(a, device=dev)), ("by kernel", lambda: h2dk.upload(orig, a, device=dev))):
    for loaded in (False, True):
        x = []
        for _ in range(60):
            torch.cuda.synchronize()
            if loaded:
                load()
            ev = torch.cuda.Event()
            t0 = time.perf_counter()
            f()
            ev.record()
            while not ev.query():
                pass
            x.append(1e6 * (time.perf_counter() - t0))
        t[name, loaded] = sorted(x)
for (name, loaded), x in t.items():
    print(f"  {name}{', eight 9 MB copies queued ahead' if loaded else ''}: {x[30]:.1f} us at the median, {x[54]:.1f} p90",
          flush=True)
check("a small upload passes the big copies", t["by kernel", True][30] < 60 and
      t["by kernel", True][30] < 0.5 * t["vLLM's copy", True][30])
print("H2DK: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
