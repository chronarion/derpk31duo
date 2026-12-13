"""A station's rank file for the sharded lockstep: per MoE layer, the experts this station owns first (in the rank
file's usage order), then the peer's. Pointed at by K31_RANK (the engine and the RTX band sidecar read the same file),
it starts the station's HBM rows, band and bank from its own universe's hottest experts with the profile's per-layer
counts, instead of the one-station hot set (L6: B started with 10,016 peer experts in its rows, promotions took
minutes to replace them). The owner table is lockstep.py's (k31_engine/owner.py, the same split).
   python3 -I tools/own_rank.py RANK.json SPLIT ROLE OUT.json        (needs numpy: run it in the serving image)
   SPLIT: 0.5 for N = 2; comma-separated cumulative fractions (e.g. 0.333251953125,0.666748046875) or uniform:N for N >= 2
   ROLE:  A, B, C, ... (or integer rank 0 .. N - 1)"""
import importlib.util
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("k31_owner", os.path.join(here, "..", "engine", "k31_engine", "owner.py"))
owner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(owner)


def _parse_split(raw: str):
    if raw.startswith("uniform:"):
        return None, int(raw.split(":", 1)[1])
    if "," in raw:
        vals = [float(x) for x in raw.split(",")]
        return vals, len(vals) + 1
    return float(raw), 2


def _parse_role(role: str, n_ranks: int) -> int:
    if role.isdigit():
        me = int(role)
    elif len(role) == 1 and "A" <= role <= "Z":
        me = ord(role) - ord("A")
    else:
        raise SystemExit(f"role {role!r}: expected A..{chr(64 + n_ranks)} or 0..{n_ranks - 1}")
    if not 0 <= me < n_ranks:
        raise SystemExit(f"role {role!r} out of range for n_ranks={n_ranks}")
    return me


def main() -> int:
    src, split_s, role, dst = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    split, n_ranks = _parse_split(split_s)
    me = _parse_role(role, n_ranks)
    raw = json.load(open(src))
    keys = sorted(raw["layers"], key=int)
    own = owner.Owners([int(k) for k in keys], split=split, n_ranks=n_ranks)
    out = {k: v for k, v in raw.items() if k != "layers"}
    sp_desc = f"split {split:g}" if isinstance(split, float) else (f"uniform N={n_ranks}" if split is None else f"split {split_s}")
    out["source"] = f"{raw.get('source', os.path.basename(src))}; own universe of station {role} first ({sp_desc}, " \
                    f"owner table {own.checksum():016x})"
    out["layers"] = {}
    mine_n = []
    for j, k in enumerate(keys):
        v = [int(e) for e in raw["layers"][k]]
        mine = [e for e in v if int(own.table[j][e]) == me]
        out["layers"][k] = mine + [e for e in v if int(own.table[j][e]) != me]
        mine_n.append(len(mine))
    json.dump(out, open(dst, "w"))
    print(f"{dst}: {len(keys)} layers, station {role} owns {min(mine_n)}-{max(mine_n)} experts per layer "
          f"({sum(mine_n)} in all), owner table {own.checksum():016x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
