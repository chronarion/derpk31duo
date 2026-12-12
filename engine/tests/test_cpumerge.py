"""K31_MERGE_CPU without a GPU (docs/merge-cpu.md): csrc/cpumerge.cc's row against the records' codes put together in
numpy and sf6.py's 6-bit scales, records of the served shape; the time of one row on one core.
  python3 tests/test_cpumerge.py             (in the image, no GPU; seconds; "CPU MERGE: ALL PASS")"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from k31_engine import cpumerge as M  # noqa: E402
from k31_engine import sf6  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


N13, N2, KQ13, KQ2 = 6144, 3584, 28, 24
LAYOUT = {"native_bytes": {"w13": N13 * KQ13 * 64, "w2": N2 * KQ2 * 64, "w13s": N13 * KQ13 * 4, "w2s": N2 * KQ2 * 4}}
sh, sh6 = M.Shape(LAYOUT, False), M.Shape(LAYOUT, True)
g = sh.g
rng = np.random.default_rng(1)
codes = g["codes"]
hi = torch.from_numpy(rng.integers(0, 256, g["k1_bytes"], dtype=np.uint8))
lo = torch.from_numpy(rng.integers(0, 256, g["k1_bytes"], dtype=np.uint8))
lo[codes:codes + g["s13"] + g["s2"]] = torch.from_numpy(
    rng.integers(sf6.E0, sf6.E0 + 64, g["s13"] + g["s2"], dtype=np.uint8))       # scale bytes 6-bit codes hold
x, y = hi.numpy()[:codes].astype(np.uint32), lo.numpy()[:codes].astype(np.uint32)
w = np.zeros(codes, dtype=np.uint32)
for k in range(4):
    w |= ((((x >> (2 * k)) & 3) << 2) | ((y >> (2 * k)) & 3)) << (4 * k)
want = w.astype("<u2").view(np.uint8)                                             # (nibble k of a record byte's two bytes)
sc = lo[codes:codes + g["s13"] + g["s2"]]
for tag, s in (("plain", sh), ("6-bit", sh6)):
    out = torch.full((s.bytes + 64,), 0x5A, dtype=torch.uint8)
    s.merge(hi.data_ptr(), lo.data_ptr(), out.data_ptr())
    ok = np.array_equal(out.numpy()[:2 * codes], want) and bool((out[s.bytes:] == 0x5A).all())
    if tag == "plain":
        ok &= torch.equal(out[2 * codes:s.bytes], sc)
    else:
        at = 2 * codes
        for n, kq, a, size in ((N13, KQ13, 0, s.sizes[2]), (N2, KQ2, g["s13"], s.sizes[3])):
            t = sc[a:a + n * kq * 4].contiguous().view(torch.int32).view(1, kq, n).permute(0, 2, 1)
            ok &= torch.equal(out[at:at + size], sf6.encode(t)[0])
            at += size
    check(f"the row's bytes, {tag} scales", ok)
buf = [torch.empty(sh6.bytes, dtype=torch.uint8) for _ in range(2)]
recs = [(hi.clone(), lo.clone()) for _ in range(6)]
for b in buf:
    b.fill_(0)
ts = []
for i in range(24):
    a, b = recs[i % 6]
    t0 = time.perf_counter()
    sh6.merge(a.data_ptr(), b.data_ptr(), buf[i % 2].data_ptr())
    ts.append(1e3 * (time.perf_counter() - t0))
print(f"one row on this core: {sorted(ts)[len(ts) // 2]:.2f} ms ({sh6.bytes / 1e6:.1f} MB)", flush=True)
check("gate: under 5 ms", sorted(ts)[len(ts) // 2] < 5.0)
print("CPU MERGE: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
