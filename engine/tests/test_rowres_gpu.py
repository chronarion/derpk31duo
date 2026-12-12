"""unitk's per-row resident caps (K31_RES_ROWS, rowres) and its count of distinct MegaMoE rows (K31_MM_COUNT, dist), on
a GPU, against the same kernel without them on the same random calls:
  - rowres: every pick keeps the row the plan without rowres gave it, except resident picks of rank >= rowres[t] (row
    t of the call), which are cut (-1); the stage list is unchanged; rowres all 16 = the plan without it, bit for bit
  - dist: stats[4] grows by the number of distinct rows >= 0 in the call's output, stats[5] by one per call (and
    neither without dist); stats[0] counts the resident picks the call kept, stats[3] all its picks
Calls of 1, 5, 7, 8 and 16 rows, resident caps 16 and 6, with and without ALLROWS (K31_STAGE_ALL), 40 random calls
each. Prints "ROWRES GPU: ALL PASS" (exit 0) or the first differences.
   python3 -I test_rowres_gpu.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import unitk  # noqa: E402

dev = torch.device("cuda")
g = torch.Generator(device="cpu").manual_seed(7)
ok = True
E, K = 896, 16


def call(T):
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).to(torch.int32)
    w = torch.rand((T, K), generator=g)
    return ids.to(dev), w.to(dev)


row_map = torch.full((E,), -1, dtype=torch.int32)
res = torch.randperm(E, generator=g)[:300]
row_map[res] = torch.arange(128, 128 + 300, dtype=torch.int32)
bank_map = torch.full((E,), -1, dtype=torch.int32)
rest = torch.tensor(sorted(set(range(E)) - set(res.tolist())))
bank_map[rest[:400]] = torch.arange(400, dtype=torch.int32)
row_map, bank_map = row_map.to(dev), bank_map.to(dev)
n_checked = 0
for T in (1, 5, 7, 8, 16):
    for resmax in (16, 6):
        for allrows in (False, True):
            for i in range(40):
                ids, w = call(T)
                caps = torch.randint(1, 17, (16,), generator=g, dtype=torch.int32)
                rr = caps.to(dev)
                st0 = torch.zeros(6, dtype=torch.int32, device=dev)
                st1 = torch.zeros(6, dtype=torch.int32, device=dev)
                sc0 = torch.zeros(896, dtype=torch.float32, device=dev)
                sc1 = torch.zeros(896, dtype=torch.float32, device=dev)
                o0, s0 = unitk.plan(ids, w, row_map, bank_map, 3, 0, score=sc0, stats=st0, resmax=resmax, allrows=allrows)
                o1, s1 = unitk.plan(ids, w, row_map, bank_map, 3, 0, score=sc1, stats=st1, resmax=resmax, allrows=allrows,
                                    rowres=rr, dist=True)
                torch.cuda.synchronize()
                rank = (w[:, None, :] > w[:, :, None]).sum(-1) + ((w[:, None, :] == w[:, :, None]) &
                                                                  (torch.arange(K, device=dev)[None, None, :] <
                                                                   torch.arange(K, device=dev)[None, :, None])).sum(-1)
                nat = row_map[ids.long()]
                cut = (nat >= 0) & (o0 == nat) & (rank >= rr[:T, None])
                want = torch.where(cut, torch.full_like(o0, -1), o0)
                d = o1[o1 >= 0]
                good = torch.equal(o1, want) and torch.equal(s0, s1) and int(st0[3]) == int(st1[3]) == T * K \
                    and int(st1[4]) == int(torch.unique(d).numel()) and int(st1[5]) == 1 and int(st0[4]) == int(st0[5]) == 0
                # the counts of picks with rowres: resident = served resident picks of o1
                good = good and int(st1[0]) == int(((nat >= 0) & (o1 == nat)).sum())
                if rr.min() >= 16:
                    good = good and torch.equal(o0, o1)
                n_checked += 1
                if not good:
                    ok = False
                    print(f"FAIL T={T} resmax={resmax} allrows={allrows} call {i}: rows equal {torch.equal(o1, want)}, "
                          f"stage equal {torch.equal(s0, s1)}, stats {st0.tolist()} / {st1.tolist()}, distinct "
                          f"{torch.unique(d).numel()}")
                    break
# rowres all 16: the same bits as without
ids, w = call(5)
o0, _ = unitk.plan(ids, w, row_map, bank_map, 3, 0)
o1, _ = unitk.plan(ids, w, row_map, bank_map, 3, 0, rowres=torch.full((16,), 16, dtype=torch.int32, device=dev))
ok = ok and torch.equal(o0, o1)
print(f"{n_checked} random calls checked")
print("ROWRES GPU: ALL PASS" if ok else "ROWRES GPU: FAILED")
sys.exit(0 if ok else 1)
