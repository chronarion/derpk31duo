"""The resident-row map (K31_HBM_MAP) for a row budget: rows per MoE layer, every count one of a fixed set (DeepGEMM
compiles an expert kernel per count, ~3 s each the first time), shaped like a source map's per-layer counts.

  python3 -I hbmmap.py --shape SHAPE.json --base BASE.json --total N --out OUT.json [--note TEXT]
      the base map plus rows up to N in all: each step moves one layer to the next count of the set (the base map's own
      counts), the layer furthest below its share of N in the source shape first (share - count, largest first; ties
      to the lower layer); a step that would pass N is skipped. Every other layer keeps the base map's count, so the
      only difference from the base is the added rows.
  python3 -I hbmmap.py --shape SHAPE.json --counts BASE.json --total N --out OUT.json
      a map from scratch: each layer the largest count of the set at most its share of N, then the same steps.
  --room RANK.json,BAND.json,BANK.json[,RANK2.json...] (with N_BAND, N_BANK the profile's K31_BAND_N / K31_BANK for layers
      a map does not name): no layer gets more rows than its ranked experts leave beside the band's and the bank's
      counts, the engine's start-up rule with K31_BANK_EXCL=1 (hook.py: rows + band + bank <= the layer's ranked experts;
      a map past it stops the engine's start). Every rank file given must allow it (the duo's two stations).
  --own-ranks N [--split SPLIT] [--subtract MAP.json]: cap every layer at min_u count(own.table[j] == u) across all N
      ranks of owner.Owners(layers, split, n_ranks=N) (minus MAP[layer] if --subtract is given, e.g. for band maps that
      keep hbm + band <= min_own). Any layer of --base above the cap is clamped to the largest allowed discrete count
      and its overflow rows are redistributed to preserve --total.
  --range LO:HI: use contiguous integer counts LO..HI (e.g. 1:216 for RTX band maps) instead of a discrete set.
A map file: {"note", "total", "layers": {"<layer>": rows}}."""
import argparse
import importlib.util
import json
import os


def load(path):
    d = json.load(open(path))
    return {int(k): int(v) for k, v in d.get("layers", d).items()}


def _load_owner():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("k31_owner", os.path.join(here, "..", "..", "engine", "k31_engine", "owner.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def own_cap(layers: list, n_ranks: int, split_raw: str = "", subtract: dict = None) -> dict:
    """Per layer, min_u count(own.table[j] == u) across u in 0..n_ranks-1 (optionally minus subtract[layer])."""
    ow = _load_owner()
    s = (split_raw or "").strip()
    if not s or s.lower() == "uniform":
        split = 0.5 if n_ranks == 2 else None
    elif "," in s:
        split = [float(x) for x in s.split(",")]
    else:
        split = float(s)
    own = ow.Owners(sorted(layers), split=split, n_ranks=n_ranks)
    out = {}
    for j, L in enumerate(own.layers):
        c = min(int((own.table[j] == u).sum()) for u in range(n_ranks))
        if subtract is not None:
            c = max(0, c - int(subtract.get(L, 0)))
        out[L] = c
    return out


def _polish_exact(cur: dict, share: dict, counts: list, total: int, cap: dict = None, floor: dict = None) -> dict:
    """If discrete steps stopped slightly short of `total`, find a single (step-down, step-up) swap that hits `total`
    exactly while respecting `cap` and `floor` and minimizing squared error against `share`."""
    rem = total - sum(cur.values())
    if rem <= 0:
        return cur
    idx = {c: i for i, c in enumerate(counts)}
    best = None
    for kd in sorted(cur):
        id_ = idx[cur[kd]]
        if id_ == 0:
            continue
        cd = counts[id_ - 1]
        if floor is not None and cd < floor[kd]:
            continue
        drop = cur[kd] - cd
        need_gain = rem + drop
        for ku in sorted(cur):
            if ku == kd:
                continue
            iu = idx[cur[ku]]
            for cu in counts[iu + 1:]:
                if cu - cur[ku] > need_gain:
                    break
                if cu - cur[ku] == need_gain and (cap is None or cu <= cap[ku]):
                    delta_err = ((cd - share[kd]) ** 2 - (cur[kd] - share[kd]) ** 2) + \
                                ((cu - share[ku]) ** 2 - (cur[ku] - share[ku]) ** 2)
                    cand = (round(delta_err, 9), kd, ku, cd, cu)
                    if best is None or cand < best:
                        best = cand
    if best is None:
        return cur
    out = dict(cur)
    out[best[1]] = best[3]
    out[best[2]] = best[4]
    return out


def grow(cur: dict, share: dict, counts: list, total: int, cap: dict = None) -> dict:
    cur = dict(cur)
    while True:
        s = sum(cur.values())
        best = None
        for k in sorted(cur):
            nxt = [c for c in counts if c > cur[k]]
            if not nxt or s - cur[k] + nxt[0] > total or (cap is not None and nxt[0] > cap[k]):
                continue
            gap = share[k] - cur[k]
            if best is None or gap > best[0]:
                best = (gap, k, nxt[0])
        if best is None:
            return cur
        cur[best[1]] = best[2]


def build(shape: dict, counts: list, total: int, base: dict = None, cap: dict = None, clamp_base: bool = False,
          exact: bool = False) -> dict:
    tot = sum(shape.values())
    share = {k: shape[k] * total / tot for k in shape}
    floor = None
    if base is None:
        base = {k: max([c for c in counts if c <= min(share[k], cap[k] if cap else share[k])] or [counts[0]])
                for k in shape}
    elif cap is not None:
        if clamp_base:
            base = {k: max([c for c in counts if c <= min(base[k], cap[k])] or [counts[0]]) for k in base}
            floor = dict(base)
        else:
            over = {k: (base[k], cap[k]) for k in base if base[k] > cap[k]}
            assert not over, f"the base map is past the room in layers {over}"
    out = grow(base, share, counts, total, cap)
    if exact and sum(out.values()) < total:
        out = _polish_exact(out, share, counts, total, cap, floor=floor)
    return out


def room(spec: str, n_band: int, n_bank: int) -> dict:
    """Per layer, the rows a map may hold: ranked experts - band - bank (the least over the rank files given)."""
    files = spec.split(",")
    band, bank = load(files[1]), load(files[2])
    out = {}
    for f in [files[0]] + files[3:]:
        rk = json.load(open(f))
        rk = rk.get("layers", rk)
        for k, v in rk.items():
            k = int(k)
            r = len(v) - band.get(k, n_band) - bank.get(k, n_bank)
            out[k] = min(out.get(k, r), r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--counts", default="")
    ap.add_argument("--range", default="", help="LO:HI contiguous integer counts (e.g. 1:216 for band maps)")
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--room", default="")
    ap.add_argument("--own-ranks", type=int, default=0)
    ap.add_argument("--split", default="")
    ap.add_argument("--subtract", default="", help="subtract this map from --own-ranks cap (e.g. HBM map for band)")
    ap.add_argument("--exact", action="store_true", help="polish a 1-swap adjustment if discrete steps stop short of --total")
    ap.add_argument("--n-band", type=int, default=118)
    ap.add_argument("--n-bank", type=int, default=400)
    a = ap.parse_args()
    shape = load(a.shape)
    base = load(a.base) if a.base else None
    if a.range:
        lo, hi = (int(x) for x in a.range.split(":", 1))
        counts = list(range(lo, hi + 1))
    else:
        counts = sorted(set((base or load(a.counts)).values()))
    cap = room(a.room, a.n_band, a.n_bank) if a.room else None
    if a.own_ranks > 0:
        sub = load(a.subtract) if a.subtract else None
        oc = own_cap(list(shape), a.own_ranks, a.split, subtract=sub)
        cap = oc if cap is None else {k: min(cap[k], oc[k]) for k in shape}
    m = build(shape, counts, a.total, base, cap, clamp_base=a.own_ranks > 0, exact=a.exact or a.own_ranks > 0)
    assert set(m) == set(shape) and set(m.values()) <= set(counts)
    assert cap is None or all(m[k] <= cap[k] for k in m), "past the room"
    out = {"note": a.note, "total": sum(m.values()), "layers": {str(k): m[k] for k in sorted(m)}}
    json.dump(out, open(a.out, "w"), indent=0)
    print(f"{a.out}: {out['total']} rows, {len(set(m.values()))} counts"
          + (f"; {sum(1 for k in m if m[k] != base[k])} layers differ from the base's {sum(base.values())}" if base else ""))


if __name__ == "__main__":
    main()
