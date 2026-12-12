"""K31_PROMPT_STATIC (prompt_path.plan_static, csrc/promptplan.cu) against a plain reading of its rule, on any GPU: every
pick's row in every round, the picks nobody computes, the RTX's slots; and against plan_rounds on the same maps (the same
picks served from the same records, whatever the round). Then its time at 4,096 and 8,192 rows.

    K31_PROMPT_PLAN_LIB=.../libpromptplan.so python3 test_prompt_static.py        ("PROMPT STATIC: ALL PASS")"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
from k31_engine import prompt_path as pp  # noqa: E402

E, K, R = 896, 16, 128
dev = torch.device("cuda")
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def case(rng, T, nrow, nband, nbank, own_half, wide, band_on=True):
    """ids [T, 16] (-1: another station's), maps and the host's staging order."""
    perm = rng.permutation(E)
    row_map, band_map, places = np.full(E, -1, np.int32), np.full(E, -1, np.int32), np.full(E, -1, np.int16)
    row_map[perm[:nrow]] = 128 + rng.permutation(nrow)
    band_map[perm[nrow:nrow + nband]] = 1000 + rng.permutation(nband)
    bank = perm[nrow + nband:nrow + nband + nbank]
    places[bank] = rng.permutation(nbank).astype(np.int16)
    # (an expert that the host still lists and the GPU already has in a row, or on the RTX: the GPU's word counts)
    places[perm[:3]] = -1
    if nbank > 4:
        places[perm[1]] = places[bank[0]]
        places[bank[0]] = -1
    ids = np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.int64 if wide else np.int32)
    if own_half:
        ids[rng.random(ids.shape) < 0.5] = -1
    return ids, row_map, band_map if band_on else None, places


def want(ids, row_map, band_map, places, rounds):
    i = np.maximum(ids, 0)
    valid = ids >= 0
    nat = np.where(valid, row_map[i], -1)
    b = np.where(valid & (nat < 0), band_map[i], -1) if band_map is not None else np.full(ids.shape, -1)
    pl = np.where(valid & (nat < 0) & (b < 0), places[i], -1)
    rows = np.stack([np.where((pl >= r * R) & (pl < (r + 1) * R), pl - r * R, nat if r == 0 else -1) for r in range(rounds)])
    cut = np.where(valid & (nat < 0) & (b < 0) & (pl < 0), -1, 0)
    return rows, cut, b


rng = np.random.default_rng(5)
bad, n = [], 0
for rep in range(60):
    T = int(rng.choice([1, 17, 500, 2048, 4096, 8192]))
    nrow, nband, nbank = int(rng.integers(0, 160)), int(rng.integers(0, 120)), int(rng.integers(0, 500))
    wide, half, band_on = bool(rep & 1), bool(rep & 2), rep % 5 != 4
    ids, rm, bm, pl = case(rng, T, nrow, nband, nbank, half, wide, band_on)
    rounds = max(1, -(-nbank // R))
    t = lambda a: None if a is None else torch.from_numpy(a).to(dev)      # noqa: E731
    rows, cut, slot = pp.plan_static(t(ids), t(rm), t(bm), pl, rounds)
    wr, wc, wb = want(ids, rm, bm, pl, rounds)
    good = np.array_equal(rows.cpu().numpy(), wr) and np.array_equal(cut.cpu().numpy(), wc) and \
        (slot is None if bm is None else np.array_equal(slot.cpu().numpy(), wb))
    n += 1
    if not good:
        bad.append((T, nrow, nband, nbank, wide, half, band_on))
check(f"{n} cases of 1 to 8,192 rows: rows per round, cut picks, the RTX's slots as the rule says", not bad)
if bad:
    print("      ", bad[:4])

# against plan_rounds: the same maps, every record in slot order
bad = 0
for rep in range(12):
    T = int(rng.choice([300, 4096]))
    ids, rm, bm, _ = case(rng, T, 100, 60, 0, True, rep & 1)
    free = [e for e in rng.permutation(E) if rm[e] < 0 and bm[e] < 0]
    G = int(rng.integers(150, 400))
    bank_map = np.full(E, -1, np.int32)
    bank_map[free[:G]] = rng.permutation(G)
    slots = np.sort(bank_map[bank_map >= 0])
    pl = np.full(E, -1, np.int16)
    pl[bank_map >= 0] = np.searchsorted(slots, bank_map[bank_map >= 0]).astype(np.int16)
    w = torch.rand(T, K, device=dev)
    kept, nk, place, nat, isb, cut0 = pp.plan_rounds(t(ids), w, t(rm), t(bank_map), t(bm), G, 4, mode="all", ranks=16)
    rounds = max(1, -(-G // R))
    rows, cut, slot = pp.plan_static(t(ids), t(rm), t(bm), pl, rounds)
    rec_d = torch.where(place >= 0, kept[place.clamp_min(0)], torch.full_like(place, -1))          # record of each pick
    sl = t(slots.astype(np.int64))
    rec_s = torch.full_like(rec_d, -1)
    for r in range(rounds):
        m = (rows[r] >= 0) & (rows[r] < R)
        rec_s = torch.where(m, sl[(rows[r].long() + r * R).clamp(0, len(slots) - 1)], rec_s)
    bad += not (torch.equal(rec_d, rec_s) and torch.equal(cut != 0, cut0) and torch.equal(slot >= 0, isb) and
                torch.equal(torch.where(rows[0] >= R, rows[0].long(), torch.full_like(nat, -1)), nat))
check("12 cases: the same picks from the same records, rows and RTX slots as plan_rounds' dynamic plan", bad == 0)

for T in (4096, 8192):
    ids, rm, bm, pl = case(rng, T, 105, 59, 225, True, False)
    a = [torch.from_numpy(x).to(dev) for x in (ids, rm, bm)]
    bank_map = t(pl.astype(np.int32))
    w = torch.rand(T, K, device=dev)
    for name, f in (("plan_static", lambda: pp.plan_static(a[0], a[1], a[2], pl, 2)),
                    ("plan_rounds", lambda: pp.plan_rounds(a[0], w, a[1], bank_map, a[2], 400, 4, mode="all", ranks=16))):
        for _ in range(5):
            f()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            f()
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        print(f"      {T} rows, {name}: {1e6 * (t1 - t0) / 50:.0f} us of the host, {1e6 * (t2 - t0) / 50:.0f} us in all", flush=True)
print("PROMPT STATIC: " + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
