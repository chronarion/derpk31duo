"""A station's rank file for the sharded lockstep: per MoE layer, the experts this station owns first (in the rank
file's usage order), then the peer's. Pointed at by K31_RANK (the engine and the RTX band sidecar read the same file),
it starts the station's HBM rows, band and bank from its own universe's hottest experts with the profile's per-layer
counts, instead of the one-station hot set (L6: B started with 10,016 peer experts in its rows, promotions took
minutes to replace them). The owner table is lockstep.py's (k31_engine/owner.py, the same split).
   python3 -I tools/own_rank.py RANK.json SPLIT A|B OUT.json        (needs numpy: run it in the serving image)"""
import importlib.util
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("k31_owner", os.path.join(here, "..", "engine", "k31_engine", "owner.py"))
owner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(owner)


def main() -> int:
    src, split, role, dst = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
    if role not in ("A", "B"):
        raise SystemExit("role: A or B")
    me = 0 if role == "A" else 1
    raw = json.load(open(src))
    keys = sorted(raw["layers"], key=int)
    own = owner.Owners([int(k) for k in keys], split)
    out = {k: v for k, v in raw.items() if k != "layers"}
    out["source"] = f"{raw.get('source', os.path.basename(src))}; own universe of station {role} first (split {split:g}, " \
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
