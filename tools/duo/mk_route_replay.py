"""The picks for the timing-only route replay (K31_V_ROUTE, engine/k31_engine/vstub.py): one decode step of ROWS rows
per MoE layer, taken from the reference pass's routes (ids and weights [93, tokens, 16], 2,048-token sequences) as
ROWS consecutive tokens of one sequence. Of WINDOWS random windows deep in their sequences (positions 1,024-2,047 of
SEQS random sequences), the one whose count of distinct resident experts per MoE call (picks under the layer's
resident cap, in the profile's GPU-memory map) is nearest the median, so the replayed step asks MegaMoE for a typical
amount of work.
   python3 -I mk_route_replay.py ROUTE.pt RANK.json HBM_MAP.json POLICY.json OUT.pt [--rows 5] [--windows 4000]
      [--seqs 32] [--seed 1]
OUT: {"ids": int32 [92, ROWS, 16], "w": float32 [92, ROWS, 16], "layers": [1..92], "note": ...}."""
import argparse
import json
import os
import random
import statistics
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "engine"))
from k31_engine import policy  # noqa: E402

a = argparse.ArgumentParser()
for x in ("route", "rank", "hbm_map", "policy", "out"):
    a.add_argument(x)
a.add_argument("--rows", type=int, default=5)
a.add_argument("--windows", type=int, default=4000)
a.add_argument("--seqs", type=int, default=32)
a.add_argument("--seed", type=int, default=1)
args = a.parse_args()
S, E, LAYERS = 2048, 896, list(range(1, 93))
d = torch.load(args.route, mmap=True, map_location="cpu", weights_only=False)
ids_all, w_all = d["ids"], d["w"]
nseq = ids_all.shape[1] // S
rank = json.load(open(args.rank))
rank = rank.get("layers", rank)
counts = json.load(open(args.hbm_map))
counts = counts.get("layers", counts)
res = torch.zeros((93, E), dtype=torch.bool)
for L in LAYERS:
    res[L, torch.tensor([int(e) for e in rank[str(L)][:int(counts[str(L)])]])] = True
pol = policy.load(args.policy)
cap = torch.tensor([16] + [int(pol[L].resmax) if L in pol else 16 for L in LAYERS])
rng = random.Random(args.seed)
seqs = sorted(rng.sample(range(nseq), min(args.seqs, nseq)))
# the chosen sequences' routes, all layers (each layer's slice of a sequence is contiguous)
I = torch.stack([torch.cat([ids_all[L, s * S:(s + 1) * S] for s in seqs]) for L in range(93)]).long()   # [93, n*S, 16]
Wt = torch.stack([torch.cat([w_all[L, s * S:(s + 1) * S] for s in seqs]) for L in range(93)]).float()


def stats(t0):
    """(distinct resident experts per call summed over the MoE layers, resident share of the picks under the cap)."""
    ids = I[1:, t0:t0 + args.rows]                    # [92, R, 16]
    w = Wt[1:, t0:t0 + args.rows]
    rk = (w[..., None, :] > w[..., :, None]).sum(-1)  # rank within the token by weight (0 = strongest)
    under = rk < cap[1:, None, None]
    rmask = torch.gather(res[1:], 1, ids.reshape(92, -1)).view_as(ids)
    sel = under & rmask
    onehot = torch.zeros((92, E), dtype=torch.int32)
    onehot.scatter_add_(1, ids.reshape(92, -1), sel.reshape(92, -1).int())
    return int((onehot > 0).sum()), float(sel.sum()) / max(1, int(under.sum()))


cands = []
for _ in range(args.windows):
    k = rng.randrange(len(seqs))
    p = rng.randrange(1024, S - args.rows)
    t0 = k * S + p
    n, f = stats(t0)
    cands.append((n, f, k, p, t0))
med = statistics.median(c[0] for c in cands)
best = min(cands, key=lambda c: (abs(c[0] - med), c[3]))
n, f, k, p, t0 = best
out = {"ids": I[1:, t0:t0 + args.rows].to(torch.int32).contiguous(), "w": Wt[1:, t0:t0 + args.rows].to(torch.float32).contiguous(),
       "layers": LAYERS,
       "note": f"reference routes {os.path.basename(os.path.dirname(args.route))}/{os.path.basename(args.route)}, "
               f"sequence {seqs[k]} tokens {p}-{p + args.rows - 1}: {n / 92:.2f} distinct resident experts per call "
               f"(median of {len(cands)} windows {med / 92:.2f}, range {min(c[0] for c in cands) / 92:.2f}-"
               f"{max(c[0] for c in cands) / 92:.2f}); {100 * f:.1f}% of the picks under the resident caps resident"}
torch.save(out, args.out)
print(out["note"])
