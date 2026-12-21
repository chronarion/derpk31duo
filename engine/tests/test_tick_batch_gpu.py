"""K31_RES_TICK_BATCH on one GPU (1.10's tick item (b); k31_engine/stager2.py): merge_rows (a tick's promotions in one
launch) against merge_fast record by record, and scatter_maps (a tick's map writes in one launch) against indexed
writes, byte for byte, on random records of the served shape, plain and 6-bit scale rows:
  rows     1, 3, 16 and 64 records, 152 and 608 blocks: every row byte the same as merge_fast's, the 64 guard bytes after
           each row untouched (nothing written past a row)
  maps     1 to 4 int32 [92, 896] tables, entries read in place from pinned memory (and from device memory): the same
           tables as one indexed write per table
  time     16 records: one merge_rows launch against 16 merge_fast launches (GPU time, and the host's time a call)
  python3 tests/test_tick_batch_gpu.py      (one GB300, a few minutes, most of it the compiler; "TICK BATCH GPU: ALL PASS")"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from k31_engine import stager2 as S  # noqa: E402

dev = torch.device("cuda:0")
g = torch.Generator(device=dev).manual_seed(11)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


N13, N2, KQ13, KQ2 = 6144, 3584, 28, 24
C13, C2 = N13 * KQ13 * 128 // 4, N2 * KQ2 * 128 // 4
S13, S2 = N13 * KQ13 * 4, N2 * KQ2 * 4
geo = lambda six: [0, six, N13, N2, KQ13, KQ2, C13 // S.CHUNK, C2 // S.CHUNK, S13 // S.CHUNK, S2 // S.CHUNK, S.CHUNK,   # noqa: E731
                   S.CHUNK]
m = S._module()
rec = lambda: torch.randint(0, 256, (C13 + C2 + S13 + S2,), dtype=torch.uint8, device=dev, generator=g)    # noqa: E731
SIZES = (2 * C13, 2 * C2, S13, S2)
GUARD = 64


class Row:
    def __init__(self):
        self.t = [torch.full((n + GUARD,), 0xA5, dtype=torch.uint8, device=dev) for n in SIZES]

    def bases(self):
        return [x.data_ptr() for x in self.t]

    def guards_ok(self):
        return all(bool((x[n:] == 0xA5).all()) for x, n in zip(self.t, SIZES))


check("the kernels' constants as the residency takes them", S.MROWS == 64 and S.TABS == 4)
for six in (0, 1):
    for n in (1, 3, 16, 64):
        for blocks in (152, 608):
            his, los = [rec() for _ in range(n)], [rec() for _ in range(n)]
            ref, new = [Row() for _ in range(n)], [Row() for _ in range(n)]
            for hi, lo, r in zip(his, los, ref):
                m.merge_fast(hi.data_ptr(), lo.data_ptr(), r.bases(), geo(six), 152)
            m.merge_rows([h.data_ptr() for h in his], [x.data_ptr() for x in los],
                         [b for r in new for b in r.bases()], geo(six), blocks)
            torch.cuda.synchronize()
            same = all(torch.equal(a, b) for ra, rb in zip(ref, new) for a, b in zip(ra.t, rb.t))
            wrote = all(not torch.equal(r.t[0][:4096], torch.full((4096,), 0xA5, dtype=torch.uint8, device=dev))
                        for r in new)
            check(f"merge_rows: merge_fast's bytes, {'6-bit' if six else 'plain'} scales, {n} records, {blocks} blocks",
                  same and wrote and all(r.guards_ok() for r in new))
            del his, los, ref, new
torch.cuda.empty_cache()

# scatter_maps against indexed writes
from k31_engine import h2dk  # noqa: E402

rng = np.random.default_rng(3)
for nt in (1, 2, 4):
    for where in ("pinned", "device"):
        tabs = [torch.randint(-1, 400, (92, 896), dtype=torch.int32, device=dev, generator=g) for _ in range(nt)]
        want = [t.clone() for t in tabs]
        ent = []
        for k in range(nt):
            ix = rng.permutation(92 * 896)[:int(rng.integers(1, 3000))]
            val = rng.integers(-1, 900, size=ix.size)
            ent.append(np.stack([np.full(ix.size, k), ix // 896, ix % 896, val], axis=1).astype(np.int32))
            a = torch.from_numpy(ent[-1].astype(np.int64)).to(dev)
            want[k][a[:, 1], a[:, 2]] = a[:, 3].to(torch.int32)
        q = np.concatenate(ent)[rng.permutation(sum(e.shape[0] for e in ent))].copy()
        if where == "pinned":
            pin = torch.from_numpy(q).pin_memory()
            src = h2dk.view(pin)
        else:
            src = torch.from_numpy(q).to(dev)
        S.scatter_maps(src.data_ptr(), q.shape[0], tabs)
        torch.cuda.synchronize()
        check(f"scatter_maps: the indexed writes' tables, {nt} table(s), {q.shape[0]} entries from {where} memory",
              all(torch.equal(a, b) for a, b in zip(tabs, want)))

# time: 16 records
n = 16
his, los = [rec() for _ in range(n)], [rec() for _ in range(n)]
rows = [Row() for _ in range(n)]
e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
for _ in range(3):                                           # (warm)
    for hi, lo, r in zip(his, los, rows):
        m.merge_fast(hi.data_ptr(), lo.data_ptr(), r.bases(), geo(1), 152)
    m.merge_rows([h.data_ptr() for h in his], [x.data_ptr() for x in los], [b for r in rows for b in r.bases()], geo(1),
                 152)
torch.cuda.synchronize()
t0 = time.perf_counter()
e0.record()
for hi, lo, r in zip(his, los, rows):
    m.merge_fast(hi.data_ptr(), lo.data_ptr(), r.bases(), geo(1), 152)
e1.record()
t1 = time.perf_counter()
m.merge_rows([h.data_ptr() for h in his], [x.data_ptr() for x in los], [b for r in rows for b in r.bases()], geo(1), 152)
e2.record()
t2 = time.perf_counter()
torch.cuda.synchronize()
print(f"     16 records: merge_fast x 16 {e0.elapsed_time(e1) * 1e3:.0f} us on the GPU ({(t1 - t0) * 1e6:.0f} us on the "
      f"host), merge_rows {e1.elapsed_time(e2) * 1e3:.0f} us ({(t2 - t1) * 1e6:.0f} us on the host)", flush=True)
print("TICK BATCH GPU: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
sys.exit(1 if fails else 0)
