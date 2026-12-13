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
A map file: {"note", "total", "layers": {"<layer>": rows}}."""
import argparse
import json


def load(path):
    d = json.load(open(path))
    return {int(k): int(v) for k, v in d.get("layers", d).items()}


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


def build(shape: dict, counts: list, total: int, base: dict = None, cap: dict = None) -> dict:
    tot = sum(shape.values())
    share = {k: shape[k] * total / tot for k in shape}
    if base is None:
        base = {k: max([c for c in counts if c <= min(share[k], cap[k] if cap else share[k])] or [counts[0]])
                for k in shape}
    if cap is not None:
        over = {k: (base[k], cap[k]) for k in base if base[k] > cap[k]}
        assert not over, f"the base map is past the room in layers {over}"
    return grow(base, share, counts, total, cap)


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
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--room", default="")
    ap.add_argument("--n-band", type=int, default=118)
    ap.add_argument("--n-bank", type=int, default=400)
    a = ap.parse_args()
    shape = load(a.shape)
    base = load(a.base) if a.base else None
    counts = sorted(set((base or load(a.counts)).values()))
    cap = room(a.room, a.n_band, a.n_bank) if a.room else None
    m = build(shape, counts, a.total, base, cap)
    assert set(m) == set(shape) and set(m.values()) <= set(counts)
    assert cap is None or all(m[k] <= cap[k] for k in m), "past the room"
    out = {"note": a.note, "total": sum(m.values()), "layers": {str(k): m[k] for k in sorted(m)}}
    json.dump(out, open(a.out, "w"), indent=0)
    print(f"{a.out}: {out['total']} rows, {len(set(m.values()))} counts"
          + (f"; {sum(1 for k in m if m[k] != base[k])} layers above the base's {sum(base.values())}" if base else ""))


if __name__ == "__main__":
    main()
