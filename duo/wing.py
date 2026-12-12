"""The wing map: which experts each station computes exactly, per MoE layer, in the ranking the engine uses.

  A (home)  the first n_A(L) ranked experts of layer L: the profile's GPU-memory map (K31_HBM_MAP)
  B (wing)  the next n_B(L) ranked experts, exact rows in B's GPU memory (14,243 in all by default)
  band      the next n_band(L) after those, 2-bit records on A's RTX (10,869 in all by default)
  bank      the rest (2-bit records in A's host memory, or the mean substitute)

n_B and n_band follow the per-layer shape of the profile's band map (the same marginal-value sizing as the GPU-memory
map, for the tier after it), scaled to their totals, and capped by what the layer has left (largest remainders first,
so the totals are exact). n_B(L) is a multiple of --step (32): MegaMoE's kernel is compiled per expert count, so B's
92 banks come in a few sizes (the total is rounded down to a multiple of the step).

  python3 -I wing.py --rank RANK.json --hbm HBM_MAP.json --shape BAND_MAP.json [--b 14243] [--band 10869] [--step 32]
      --out WING.json
WING.json: {"note", "totals": {"a", "b", "band"}, "layers": {"L": {"a": [...], "b": [...], "band": [...]}}} (expert
ids, rank order)."""
import argparse
import json


def counts(L):
    return L.get("layers", L)


def scaled(shape: dict, total: int, room: dict) -> dict:
    """Integers proportional to shape[L], summing to total, each at most room[L] (largest remainders first)."""
    keys = sorted(shape, key=int)
    out = {k: 0 for k in keys}
    left, active = total, [k for k in keys if room[k] > 0]
    while left > 0 and active:
        s = sum(shape[k] for k in active)
        want = {k: left * shape[k] / s for k in active}
        base = {k: min(int(want[k]), room[k] - out[k]) for k in active}
        for k in active:
            out[k] += base[k]
        left -= sum(base.values())
        rem = sorted(active, key=lambda k: (want[k] - int(want[k]), shape[k]), reverse=True)
        for k in rem:
            if left == 0:
                break
            if out[k] < room[k]:
                out[k] += 1
                left -= 1
        active = [k for k in active if out[k] < room[k]]
    if left:
        raise SystemExit(f"wing: {left} of {total} do not fit in the layers' remaining experts")
    return out


def build(rank: dict, hbm: dict, shape: dict, nb: int, nband: int, step: int = 32) -> dict:
    rank, hbm, shape = counts(rank), counts(hbm), counts(shape)
    layers = sorted(rank, key=int)
    a = {k: int(hbm[k]) for k in layers}
    room_b = {k: len(rank[k]) - a[k] for k in layers}
    nb = nb // step * step
    units = scaled({k: int(shape[k]) for k in layers}, nb // step, {k: room_b[k] // step for k in layers})
    b = {k: units[k] * step for k in layers}
    room_band = {k: room_b[k] - b[k] for k in layers}
    band = scaled({k: int(shape[k]) for k in layers}, nband, room_band)
    out = {}
    for k in layers:
        r = [int(e) for e in rank[k]]
        out[k] = {"a": r[:a[k]], "b": r[a[k]:a[k] + b[k]], "band": r[a[k] + b[k]:a[k] + b[k] + band[k]]}
    return {"totals": {"a": sum(a.values()), "b": nb, "band": nband}, "step": step, "layers": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", required=True)
    ap.add_argument("--hbm", required=True)
    ap.add_argument("--shape", required=True)
    ap.add_argument("--b", type=int, default=14243)
    ap.add_argument("--band", type=int, default=10869)
    ap.add_argument("--step", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine-rank", help="also write A's rank file for the wing: per layer A's experts, the band's, "
                                          "B's, then the rest (the engine's band and bank follow the order)")
    ap.add_argument("--engine-band", help="also write A's band map for the wing (records per layer, K31_BAND_MAP)")
    a = ap.parse_args()
    w = build(json.load(open(a.rank)), json.load(open(a.hbm)), json.load(open(a.shape)), a.b, a.band, a.step)
    nb = [len(v["b"]) for v in w["layers"].values()]
    w["note"] = (f"wing map from {a.rank}: A = the first rows of {a.hbm} ({w['totals']['a']}); B = the next "
                 f"{w['totals']['b']} ({min(nb)} to {max(nb)} per layer in multiples of {a.step}, {len(set(nb))} sizes, "
                 f"shaped like {a.shape}); A's band = the next {a.band}")
    json.dump(w, open(a.out, "w"))
    print(w["note"])
    if a.engine_rank:              # A's resident rows, then the band, then B's experts (A's bank takes them next: the
        rank = counts(json.load(open(a.rank)))   # prompt path's 2-bit records), then the rest
        out = {}
        for k, v in w["layers"].items():
            first = v["a"] + v["band"] + v["b"]
            seen = set(first)
            out[k] = first + [int(e) for e in rank[k] if int(e) not in seen]
            assert len(out[k]) == len(rank[k]) and len(set(out[k])) == len(out[k])
        json.dump({"layers": out, "source": f"{a.rank} reordered for the wing ({a.out}): per layer A's resident "
                                            f"experts, A's band, B's experts, then the rest in rank order"},
                  open(a.engine_rank, "w"))
        print(f"A's rank file for the wing: {a.engine_rank}")
    if a.engine_band:
        bl = {k: len(v["band"]) for k, v in w["layers"].items()}
        json.dump({"note": f"RTX band records per MoE layer for the wing (K31_BAND_MAP): the {sum(bl.values()):,} experts "
                           f"after B's in {a.out}, shaped like {a.shape}", "total": sum(bl.values()), "layers": bl},
                  open(a.engine_band, "w"))
        print(f"A's band map for the wing: {a.engine_band} ({sum(bl.values())} records)")


if __name__ == "__main__":
    main()
