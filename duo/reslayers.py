"""Stations' per-layer expert load by tier, from the residency's counters (K31_RES_LAYER_DUMP=1:
res-layers-A.npz / res-layers-B.npz [/ res-layers-C.npz ...], counters since start; numpy, so run it in the serving image).

Per layer and station: picks (this station's own after the lockstep's mask), the share computed exact from resident
rows, exact from staged bank rows, by the RTX band, and as the mean (cut picks the band did not serve); MegaMoE's
distinct experts per call (the GB300's exact work per call). Then the imbalance: B/A for two stations, or max/min
across N >= 3 stations, per layer and overall.
   python3 -I reslayers.py res-layers-A.npz res-layers-B.npz [res-layers-C.npz ...]"""
import os
import re
import sys

import numpy as np


def load(path):
    z = np.load(path)
    st = z["stats"].astype(np.float64)                       # [layers, 6]: resident, staged, cut, picks, MM rows, calls
    band = z["band"].astype(np.float64) if "band" in z.files else np.zeros((st.shape[0], 3))
    n = min(st.shape[0], band.shape[0])
    return st[:n], band[:n], float(z["t"][0]) if "t" in z.files else 0.0


def infer_role(path: str, idx: int) -> str:
    m = re.search(r"res-layers-([A-H])(?:\.|-|$)", os.path.basename(path))
    return m.group(1) if m else chr(ord("A") + idx)


def main() -> int:
    paths = sys.argv[1:]
    if len(paths) < 2:
        raise SystemExit("usage: reslayers.py res-layers-A.npz res-layers-B.npz [res-layers-C.npz ...]")
    if len(paths) == 2:
        (sa, ba, ta), (sb, bb, tb) = load(paths[0]), load(paths[1])
        n = min(sa.shape[0], sb.shape[0])
        print(f"counters at A {ta:.0f}, B {tb:.0f} (unix s); layers {n}")
        print("layer | A picks  res%  stg%  band%  mean%  MM/call | B picks  res%  stg%  band%  mean%  MM/call | B/A picks  B/A MM")
        tot = {"A": np.zeros(6), "B": np.zeros(6)}
        for j in range(n):
            row = []
            for who, st, band in (("A", sa, ba), ("B", sb, bb)):
                res, stg, cut, picks, mm, calls = st[j]
                if picks <= 0:
                    row.append(None)
                    continue
                tot[who] += st[j]
                bandp = min(band[j, 0], cut)
                row.append((picks, 100 * res / picks, 100 * stg / picks, 100 * bandp / picks, 100 * (cut - bandp) / picks,
                            mm / calls if calls else float("nan")))
            if row[0] is None and row[1] is None:
                continue
            cells = []
            for r in row:
                cells.append(" " * 44 if r is None else
                             f"{r[0]:8.0f} {r[1]:5.1f} {r[2]:5.1f} {r[3]:6.1f} {r[4]:6.1f} {r[5]:8.2f}")
            ratio = (f"{row[1][0] / row[0][0]:9.2f} {row[1][5] / row[0][5]:7.2f}"
                     if row[0] is not None and row[1] is not None and row[0][0] > 0 and row[0][5] > 0 else "")
            print(f"{j:5d} | {cells[0]} | {cells[1]} | {ratio}")
        for who in ("A", "B"):
            res, stg, cut, picks, mm, calls = tot[who]
            if picks > 0:
                print(f"{who} overall: {picks:.0f} picks; resident {100 * res / picks:.1f}%, staged {100 * stg / picks:.1f}%, "
                      f"cut {100 * cut / picks:.1f}%; MegaMoE experts per call {mm / max(calls, 1):.2f}")
        return 0

    raw_roles = [infer_role(p, i) for i, p in enumerate(paths)]
    roles = raw_roles if len(set(raw_roles)) == len(raw_roles) else [chr(ord("A") + i) for i in range(len(paths))]
    loaded = [load(p) for p in paths]
    n = min(st.shape[0] for st, _, _ in loaded)
    print("counters at " + ", ".join(f"{r} {t:.0f}" for r, (_, _, t) in zip(roles, loaded)) + f" (unix s); layers {n}")
    print("layer | " + " | ".join(f"{r} picks  res%  stg%  band%  mean%  MM/call" for r in roles)
          + " | max/min picks  max/min MM")
    tot = {r: np.zeros(6) for r in roles}
    for j in range(n):
        row = []
        for who, (st, band, _) in zip(roles, loaded):
            res, stg, cut, picks, mm, calls = st[j]
            if picks <= 0:
                row.append(None)
                continue
            tot[who] += st[j]
            bandp = min(band[j, 0], cut)
            row.append((picks, 100 * res / picks, 100 * stg / picks, 100 * bandp / picks, 100 * (cut - bandp) / picks,
                        mm / calls if calls else float("nan")))
        if all(r is None for r in row):
            continue
        cells = [
            " " * 44 if r is None else f"{r[0]:8.0f} {r[1]:5.1f} {r[2]:5.1f} {r[3]:6.1f} {r[4]:6.1f} {r[5]:8.2f}"
            for r in row
        ]
        if all(r is not None for r in row):
            ps = [r[0] for r in row]
            ms = [r[5] for r in row]
            if min(ps) > 0 and min(ms) > 0:
                ratio = f"{max(ps) / min(ps):13.2f} {max(ms) / min(ms):10.2f}"
            else:
                ratio = ""
        else:
            ratio = ""
        print(f"{j:5d} | " + " | ".join(cells) + f" | {ratio}")
    ov_picks, ov_mm = [], []
    for who in roles:
        res, stg, cut, picks, mm, calls = tot[who]
        if picks > 0:
            mpc = mm / max(calls, 1)
            ov_picks.append(picks)
            ov_mm.append(mpc)
            print(f"{who} overall: {picks:.0f} picks; resident {100 * res / picks:.1f}%, staged {100 * stg / picks:.1f}%, "
                  f"cut {100 * cut / picks:.1f}%; MegaMoE experts per call {mpc:.2f}")
    if len(ov_picks) == len(roles) and min(ov_picks) > 0 and min(ov_mm) > 0:
        print(f"overall imbalance (max/min across {len(roles)} stations): picks {max(ov_picks) / min(ov_picks):.2f}, "
              f"MegaMoE experts per call {max(ov_mm) / min(ov_mm):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
