"""K31_MERGE_CPU on real records (docs/merge-cpu.md; window PB1, 12-12): csrc/cpumerge.cc's row (6-bit scale rows, as served)
against the same records put together in numpy (test_cpumerge.py's reference: nibble k of a record byte = hi's two bits
over lo's two bits; the scales from lo2, sf6.encode), for experts of several layers read from a hi2-k2 store (hi2-k2 codes,
lo2 in the hi2-k1 layout). CPU only.
  python3 tests/test_cpumerge_real.py STORE [N]      (N experts a layer, default 3; "CPU MERGE REAL: ALL PASS")"""
import os
import sys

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


store = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
N13, N2, KQ13, KQ2 = 6144, 3584, 28, 24
LAYOUT = {"native_bytes": {"w13": N13 * KQ13 * 64, "w2": N2 * KQ2 * 64, "w13s": N13 * KQ13 * 4, "w2s": N2 * KQ2 * 4}}
sh6 = M.Shape(LAYOUT, True)
g = sh6.g
codes = g["codes"]
n_checked = 0
for L in (1, 2, 30, 61, 92):
    fh, fl = os.path.join(store, f"L{L:02d}.hi2"), os.path.join(store, f"L{L:02d}.lo2")
    if not (os.path.exists(fh) and os.path.exists(fl)):
        continue
    R, RL = os.path.getsize(fh) // 896, os.path.getsize(fl) // 896
    if RL != g["k1_bytes"] or R < codes:
        check(f"layer {L}: record sizes", False, f"hi2 {R}, lo2 {RL} against codes {codes}, k1 {g['k1_bytes']}")
        continue
    rng = np.random.default_rng(L)
    got_n = 0
    for e in rng.permutation(896).tolist():
        if got_n >= N:
            break
        hi = np.fromfile(fh, dtype=np.uint8, count=R, offset=e * R)
        lo = np.fromfile(fl, dtype=np.uint8, count=RL, offset=e * RL)
        if not hi[:codes].any() or not lo[:codes].any():
            continue                                          # (an expert this store half does not hold)
        got_n += 1
        x, y = hi[:codes].astype(np.uint32), lo[:codes].astype(np.uint32)
        w = np.zeros(codes, dtype=np.uint32)
        for k in range(4):
            w |= ((((x >> (2 * k)) & 3) << 2) | ((y >> (2 * k)) & 3)) << (4 * k)
        want = w.astype("<u2").view(np.uint8)
        sc = torch.from_numpy(lo[codes:codes + g["s13"] + g["s2"]].copy())
        ht, lt = torch.from_numpy(hi.copy()), torch.from_numpy(lo.copy())
        out = torch.full((sh6.bytes + 64,), 0x5A, dtype=torch.uint8)
        sh6.merge(ht.data_ptr(), lt.data_ptr(), out.data_ptr())
        ok = np.array_equal(out.numpy()[:2 * codes], want) and bool((out[sh6.bytes:] == 0x5A).all())
        at = 2 * codes
        for n, kq, a, size in ((N13, KQ13, 0, sh6.sizes[2]), (N2, KQ2, g["s13"], sh6.sizes[3])):
            t = sc[a:a + n * kq * 4].contiguous().view(torch.int32).view(1, kq, n).permute(0, 2, 1)
            ok &= torch.equal(out[at:at + size], sf6.encode(t)[0])
            at += size
        n_checked += 1
        if not ok:
            check(f"layer {L} expert {e}: the Grace core's row = the numpy reference", False)
check(f"{n_checked} real experts: the Grace core's rows equal the reference byte for byte", n_checked > 0 and not fails)
print("CPU MERGE REAL: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
sys.exit(1 if fails else 0)
