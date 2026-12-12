"""The acceptance ledger's table (round 7, item 5; engine/k31_engine/ledger.py, K31_ACC_LEDGER=<path>): per text kind
and draft position i, the rows, the verifier's acceptance rate (conditional: rows whose earlier drafts were all kept),
and E_q[min(1, p / q)] at the drafted token = sum_x min(p(x), q(x)), the token-level acceptance; 1 minus it is what a
better-fitting drafter can still gain at that position. Also the unconditional rate per position (as the README's
0.69 / 0.43 / 0.24 / 0.14) and the mean accepted drafts per verified step.
   python3 -I ledger_sum.py LEDGER [--from-step N]"""
import json
import os
import sys

import numpy as np

COLS = ("step", "slot", "pos", "i", "logp", "logq", "acc", "kind")


def read(path):
    a = np.fromfile(path, dtype="<f4")
    return a[:a.size // len(COLS) * len(COLS)].reshape(-1, len(COLS))


def main():
    path = sys.argv[1]
    s0 = float(sys.argv[sys.argv.index("--from-step") + 1]) if "--from-step" in sys.argv else -1.0
    a = read(path)
    a = a[a[:, 0] >= s0]
    names = {}
    try:
        names = {int(k): v for k, v in json.load(open(path + ".kinds.json")).items()}
    except (OSError, ValueError):
        pass
    if a.size == 0:
        print(f"{path}: no rows")
        return
    # a step's rows of one request: (step, slot); position i's row is "conditional" when all earlier drafts were kept
    key = a[:, 0].astype(np.int64) * 65536 + a[:, 1].astype(np.int64)
    order = np.lexsort((a[:, 3], key))
    a, key = a[order], key[order]
    acc = a[:, 6] > 0.5
    prev_all = np.ones(len(a), dtype=bool)
    for j in range(1, len(a)):
        if key[j] == key[j - 1]:
            prev_all[j] = prev_all[j - 1] and acc[j - 1]
    ratio = np.exp(np.clip(a[:, 4] - a[:, 5], -60, 60))
    tok = np.minimum(1.0, ratio)
    fin = np.isfinite(a[:, 4]) & np.isfinite(a[:, 5])
    kinds = sorted(set(a[:, 7].astype(int).tolist()))
    print(f"{path}: {len(a)} draft rows, {len(np.unique(key))} verified request steps, {len(kinds)} kinds")
    for kd in kinds + [None]:
        m = np.ones(len(a), dtype=bool) if kd is None else (a[:, 7].astype(int) == kd)
        label = "all" if kd is None else names.get(kd, str(kd))
        print(f"== {label}")
        print("  i  rows    uncond  cond(acc|prefix kept)  E_q[min(1,p/q)] at the draft (cond rows)  headroom")
        for i in range(int(a[m, 3].max()) + 1):
            mi = m & (a[:, 3] == i)
            mc = mi & prev_all
            if not mi.any():
                continue
            un = acc[mi].mean()
            cd = acc[mc].mean() if mc.any() else float("nan")
            tk = tok[mc & fin].mean() if (mc & fin).any() else float("nan")
            print(f"  {i}  {int(mi.sum()):6d}  {un:6.3f}  {cd:6.3f}                 {tk:6.3f}                                "
                  f"{1 - tk:6.3f}")
        steps = np.unique(key[m])
        per = np.array([acc[m & (key == s)].sum() for s in steps[:20000]])
        print(f"  accepted drafts per verified step: mean {per.mean():.3f} (+1 = tokens per step {per.mean() + 1:.3f})")


if __name__ == "__main__":
    main()
