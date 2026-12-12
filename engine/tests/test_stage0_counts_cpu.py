"""CPU check of round 9 stage 0's per-call own-pick counts (unitk.plan's cnt, defer.cut_mean's cnt; K31_LS_STAMPS),
Triton's interpreter on CPU tensors, against counts computed in Python from the same call:
  1. on a latched forward ((step & mask) == 0): unitk writes [own picks, distinct experts from HBM rows, distinct staged
     experts, 0, 0, cut picks, MegaMoE's distinct rows, step x 256 + tag] and the step cell; the cut-mean then adds the
     band-served picks (the send's served flags) and the mean picks (cut, not served) to columns 3 and 4;
  2. the forward's first call (cinc 1: the counter is advanced after it) latches on step = counter + 1;
  3. on other forwards nothing is written but the step cell; the call's rows are the same with and without cnt.
  python3 tests/test_stage0_counts_cpu.py      (in the image, no GPU)                 ("STAGE0 CPU: ALL PASS")"""
import os
import sys

os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
import triton.language as tl  # noqa: E402

tl.extra.cuda.gdc_wait = lambda *a, **k: None               # (PDL: no interpreter form)
tl.extra.cuda.gdc_launch_dependents = lambda *a, **k: None
from k31_engine import defer, unitk  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


g = torch.Generator().manual_seed(77)
T, K, E, S = 5, 16, 896, 16          # the served layout: staging slots first (group 1: rows 16-31), resident rows after
ids = torch.stack([torch.randperm(64, generator=g)[:K] for _ in range(T)]).to(torch.int32)   # repeats across rows
own = torch.rand(E, generator=g) < 0.5
ids = torch.where(own[ids.long()], ids, torch.full_like(ids, -1))                           # the station's own picks
w = torch.rand((T, K), generator=g)
row_map = torch.where(torch.rand(E, generator=g) < 0.4, 128 + torch.arange(E, dtype=torch.int32),
                      torch.full((E,), -1, dtype=torch.int32))          # (resident rows from 128 on, past the slots)
bank_map = torch.where(torch.rand(E, generator=g) < 0.7, torch.arange(E, dtype=torch.int32),
                       torch.full((E,), -1, dtype=torch.int32))
mask, tag = 127, 7


def run(counter, inc, with_cnt=True):
    row = torch.full((8,), -5, dtype=torch.int64)
    cell = torch.full((1,), -9, dtype=torch.int64)
    seq = torch.tensor([counter], dtype=torch.int64)
    cnt = (row, seq, mask, inc, tag, cell) if with_cnt else None
    out, stage = unitk.plan(ids.clone(), w.clone(), row_map, bank_map, 3, S, cnt=cnt)
    if with_cnt:
        served = (torch.rand((T, K), generator=torch.Generator().manual_seed(3)) < 0.3).to(torch.int32)
        msum = torch.zeros((T, 256), dtype=torch.float32)
        mean = torch.rand((E, 256), generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
        defer.cut_mean_pre(msum, out, ids, w, mean, served=served, cnt=(row, cell, mask, 0))
        return out, stage, row, cell, served
    return out, stage, None, None, None


# 1. a latched forward (counter 255 + 1 = 256, 256 & 127 == 0) on the forward's first call (inc 1)
out, stage, row, cell, served = run(255, 1)
valid = ids >= 0
res = valid & (row_map[ids.clamp_min(0).long()] >= 0) & (out >= 0)           # served from a resident row
stg = valid & (row_map[ids.clamp_min(0).long()] < 0) & (out >= S) & (out < S + 16)
cut = valid & (out < 0)
want = [int(valid.sum()), len(set(ids[res].tolist())), len(set(out[stg].tolist())),
        int((cut & (served != 0)).sum()), int((cut & (served == 0)).sum()), int(cut.sum()),
        len(set(ids[res].tolist())) + len(set(out[stg].tolist())), 256 * 256 + tag]
check("a latched call: [own, exact, staged, band, mean, cut, MegaMoE rows, sequence] as counted from the call",
      row.tolist() == want and want[1] > 0 and want[2] > 0, f"got {row.tolist()}, want {want}")
check("the step cell holds the call's step (the counter + 1 on the forward's first call)", int(cell) == 256)
out2, stage2, _, _, _ = run(255, 1, with_cnt=False)
check("the call's rows and stage list are the same with and without the counts", torch.equal(out, out2) and
      torch.equal(stage, stage2))
# 2. a later call of the same forward (inc 0, the counter already 256)
_, _, row, cell, _ = run(256, 0)
check("a later call of the latched forward latches on the counter itself", int(row[7]) == 256 * 256 + tag and
      int(cell) == 256)
# 3. an unlatched forward: nothing but the step cell
_, _, row, cell, _ = run(300, 0)
check("an unlatched forward writes nothing to the row, only the step cell", row.tolist() == [-5] * 8 and int(cell) == 300)
print("STAGE0 CPU: " + ("ALL PASS" if not fails else f"FAIL {fails}"), flush=True)
sys.exit(1 if fails else 0)
