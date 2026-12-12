"""K31_PROMPT_BAND_KEEP (celane.band_keep / kept_slots / kept_map, prompt_path's NOBAND branch), CPU only.

A NOBAND static chunk keeps the band slots whose hash falls below f on the RTX and stages every other band expert's bank
record with the rest. The host decides the staging order (celane.Pool.mapped / order, from the residency's band_slot),
the device the plan's band map (kept_map, from st.band_map); csrc/promptplan.cu's rule (here in Python, as
tests/test_prompt_static.py checks it against the kernel) then sends each pick to its resident row, the RTX or its
staged row. For random layers (residents, band slots, the other station's experts, banks with K31_BANK_OWN) and
f in 0, 0.25, 0.5, 0.75, 1:
  1. the host's kept set equals the device map's (no sync needed between them);
  2. every pick of this station is served exactly once: a resident row, a kept band slot, or the staged row of its
     record's place; none is cut; nothing of the other station's is staged;
  3. f = 0 is plain NOBAND (no band map, every band record staged), f = 1 the band as without NOBAND (the same staging
     order as the plain static plan, the same band map);
  4. the kept share of the band's slots is near f (within 0.08 over a few hundred slots).
Run in the engine image (from the repository root):
    docker run --rm --network none --cpuset-cpus 60 --user $(id -u):$(id -g) -e HOME=/tmp \\
        -v "$PWD/engine":/engine:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 /engine/tests/test_band_keep_cpu.py
Exit 0 and "BAND KEEP CPU: PASS" = all cases agree.
"""
import os
import random
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
from k31_engine import celane  # noqa: E402
from k31_engine import flags  # noqa: E402

E, K, R = 896, 16, 128
fails = []


def check(name, ok, detail=""):
    if not ok:
        print(f"FAIL {name} {detail}", flush=True)
        fails.append(name)


def plan_ref(ids, row_map, band_map, places, rounds):
    """csrc/promptplan.cu's rule: (rows [rounds, T, K], cut [T, K], slot [T, K] or None)."""
    T = ids.shape[0]
    rows = np.full((rounds, T, K), -1, dtype=np.int64)
    cut = np.zeros((T, K), dtype=np.int64)
    slot = np.full((T, K), -1, dtype=np.int64) if band_map is not None else None
    for t in range(T):
        for k in range(K):
            e = int(ids[t, k])
            if e < 0:
                continue
            nat = int(row_map[e])
            if nat >= 0:
                rows[0, t, k] = nat
                continue
            b = int(band_map[e]) if band_map is not None else -1
            if b >= 0:
                slot[t, k] = b
                continue
            pl = int(places[e])
            if pl < 0:
                cut[t, k] = -1
            elif pl // R < rounds:
                rows[pl // R, t, k] = pl % R
    return rows, cut, slot


def world(rng):
    """One layer: (st, the residency, this station's experts)."""
    perm = list(range(E))
    rng.shuffle(perm)
    mine = np.zeros(E, dtype=bool)
    mine[perm[:E // 2]] = True                       # (the lockstep's split: the other half is the peer's)
    own = [e for e in perm if mine[e]]
    n_res, n_band = rng.randint(20, 120), rng.randint(60, 260)
    resident = np.zeros(E, dtype=bool)
    resident[own[:n_res]] = True
    row_map = torch.full((E,), -1, dtype=torch.int32)
    for i, e in enumerate(own[:n_res]):
        row_map[e] = i
    slots = list(range(rng.randint(n_band, 2 * n_band)))
    rng.shuffle(slots)
    band_slot = np.full(E, -1, dtype=np.int32)
    for i, e in enumerate(own[n_res:n_res + n_band]):
        band_slot[e] = slots[i]
    banks = list(range(len(own) + rng.randint(0, 40)))
    rng.shuffle(banks)
    bank_owner = np.full(len(banks), -1, dtype=np.int64)
    for i, e in enumerate(own):                      # (K31_BANK_OWN: every own expert has a bank record)
        bank_owner[banks[i]] = e
    r = types.SimpleNamespace(idx=[5], bank_owner=bank_owner[None, :], bank_gen=np.zeros((1, len(banks)), np.int64),
                              bank_own=True, resident=resident[None, :], banded=(band_slot >= 0)[None, :],
                              band_slot=band_slot[None, :], skip=(~mine)[None, :])
    st = types.SimpleNamespace(idx=5, bank_n=len(banks), bank=list(range(len(banks))), row_map=row_map,
                               band_map=torch.from_numpy(band_slot.copy()))
    return st, r, np.array(own)


def picks(rng, own, T):
    """[T, K] picks of this station's experts (4-16 distinct a row, -1 pads)."""
    ids = np.full((T, K), -1, dtype=np.int64)
    for t in range(T):
        n = rng.randint(4, K)
        ids[t, :n] = rng.sample(list(own), n)
    return ids


def case(seed, keep):
    rng = random.Random(seed * 101 + int(keep * 100))
    st, r, own = world(rng)
    flags._over["K31_PROMPT_BAND_KEEP"] = str(keep)
    pool = types.SimpleNamespace(mapped=celane.Pool.mapped)
    cand, places = celane.Pool.order(pool, st, [r], True)
    use_band = celane.band_keep() > 0.0
    bmap = celane.kept_map(st.band_map, celane.band_keep()) if use_band else None
    tag = f"seed {seed} keep {keep}"
    # 1. the host's kept set = the device map's
    host_kept = celane.kept_slots(r.band_slot[0], keep) if keep > 0 else np.zeros(E, dtype=bool)
    dev_kept = (bmap.numpy() >= 0) if bmap is not None else np.zeros(E, dtype=bool)
    check(f"host and device keep the same slots ({tag})", np.array_equal(host_kept, dev_kept),
          f"{int((host_kept != dev_kept).sum())} differ")
    if bmap is not None:
        check(f"kept slots unchanged ({tag})", bool((bmap.numpy()[dev_kept] == r.band_slot[0][dev_kept]).all()))
    # 2. every own pick served once
    T = rng.choice([64, 257, 512])
    ids = picks(rng, own, T)
    rounds = max(1, -(-len(cand) // R))
    rows, cut, slot = plan_ref(ids, st.row_map.numpy(), bmap.numpy() if bmap is not None else None, places, rounds)
    staged_e = set(int(r.bank_owner[0, b]) for b in cand)
    bad = []
    for t in range(T):
        for k in range(K):
            e = int(ids[t, k])
            if e < 0:
                continue
            served = []
            if rows[0, t, k] >= 0 and r.resident[0, e]:
                served.append("row")
            if slot is not None and slot[t, k] >= 0:
                served.append("band")
                if slot[t, k] != r.band_slot[0, e] or not host_kept[e]:
                    bad.append((t, k, e, "band slot"))
            st_rows = [q for q in range(rounds) if rows[q, t, k] >= 0 and not (q == 0 and r.resident[0, e])]
            if st_rows:
                served.append("staged")
                q = st_rows[0]
                if len(st_rows) != 1 or places[e] != q * R + rows[q, t, k] or e not in staged_e:
                    bad.append((t, k, e, "staged row"))
            if cut[t, k] < 0:
                served.append("cut")
            if len(served) != 1 or served == ["cut"]:
                bad.append((t, k, e, served))
            want = "row" if r.resident[0, e] else ("band" if host_kept[e] else "staged")
            if served != [want]:
                bad.append((t, k, e, f"{served} wanted {want}"))
    check(f"every own pick served once ({tag})", not bad, f"{bad[:3]}")
    check(f"nothing of the peer's staged ({tag})", all(not r.skip[0, e] for e in staged_e))
    check(f"no kept band expert staged, every moved one ({tag})",
          all(not host_kept[e] for e in staged_e) and
          all((e in staged_e) for e in np.nonzero(r.banded[0] & ~host_kept & ~r.resident[0])[0]))
    # 3. the ends
    if keep == 0.0:
        check(f"f = 0: no band map ({tag})", bmap is None)
    if keep == 1.0:
        flags._over.pop("K31_PROMPT_BAND_KEEP", None)
        c0, p0 = celane.Pool.order(pool, st, [r], False)
        check(f"f = 1: the plain static order and band map ({tag})",
              c0 == cand and np.array_equal(p0, places) and torch.equal(bmap, st.band_map))
    # 4. the kept share
    nb = int(r.banded[0].sum())
    share = float(host_kept.sum()) / max(1, nb)
    return share, nb


def main():
    shares = {}
    for keep in (0.0, 0.25, 0.5, 0.75, 1.0):
        got = [case(seed, keep) for seed in range(12)]
        tot = sum(n for _, n in got)
        shares[keep] = sum(s * n for s, n in got) / max(1, tot)
        check(f"kept share near {keep}", abs(shares[keep] - keep) <= 0.08, f"{shares[keep]:.3f} over {tot} slots")
    flags._over.pop("K31_PROMPT_BAND_KEEP", None)
    print("kept shares: " + ", ".join(f"f {k}: {v:.3f}" for k, v in shares.items()), flush=True)
    print("BAND KEEP CPU: " + ("PASS" if not fails else f"FAIL ({len(fails)})"), flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
