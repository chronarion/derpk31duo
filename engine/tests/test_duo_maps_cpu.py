"""Every resident-row map a profile of this tree can choose, against the engine's start-up rule; no GPU, no image. With
K31_BANK_EXCL=1 a layer's resident rows (K31_HBM_MAP) + its RTX band records (K31_BAND_MAP, or K31_BAND_N; none when
K31_BAND_N=0) + its bank records (K31_BANK_MAP, or K31_BANK) must not pass the experts its rank file lists: hook.py's
rowmap raises otherwise and the engine does not start (RW's arm R, 12-12). Each profile in engine/profiles is read by
bash as k31.sh reads it, with CONTEXT unset and with CONTEXT=1M; the rank files are the profile's K31_RANK, and for duo.env
both stations' (duo.sh sets rank-pass1-own-A / -B.json). Every other hbm-map-duo*.json in engine/profiles (maps kept but
not chosen, such as hbm-map-duo-9656.json) is checked as duo.env would use it. Also: each duo map keeps 1.2's 18 row
counts (one expert kernel each) and its note's total.
  python3 -I engine/tests/test_duo_maps_cpu.py        ("DUO MAPS CPU: ALL PASS")"""
import json
import os
import subprocess
import sys

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
P = os.path.join(R, "engine", "profiles")
U = os.path.join(R, "tools", "runner", "universes")
VARS = ("K31_HBM_MAP", "K31_BAND_MAP", "K31_BAND_N", "K31_BANK_MAP", "K31_BANK", "K31_BANK_EXCL", "K31_RANK")
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def layers(path):
    d = json.load(open(path))
    return {int(k): int(v) for k, v in d.get("layers", d).items()}


def local(path):
    """A path as the container sees it (/engine/profiles, /rank) -> this tree's."""
    if path.startswith("/engine/profiles/"):
        return os.path.join(P, path[len("/engine/profiles/"):])
    if path.startswith("/rank/"):
        return os.path.join(U, path[len("/rank/"):])
    return path


def resolve(profile, context):
    """The profile's settings as bash leaves them after sourcing it (k31.sh's way: from engine/profiles)."""
    env = {k: v for k, v in os.environ.items() if k not in VARS and k != "CONTEXT"}
    if context:
        env["CONTEXT"] = context
    out = subprocess.run(["bash", "-c", f". ./{profile} > /dev/null 2>&1; " + "; ".join(f'echo "{v}=${{{v}:-}}"' for v in VARS)],
                         cwd=P, env=env, capture_output=True, text=True, timeout=30).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


counts = sorted(set(layers(os.path.join(P, "hbm-map-duo.json")).values()))
DUO = {}
seen = set()
for profile in sorted(f for f in os.listdir(P) if f.endswith(".env")):
    for context in ("", "1M"):
        s = resolve(profile, context)
        if not s.get("K31_HBM_MAP"):
            continue
        hbm = local(s["K31_HBM_MAP"])
        band_n = int(s.get("K31_BAND_N") or 0)
        band = layers(local(s["K31_BAND_MAP"])) if s.get("K31_BAND_MAP") and band_n else {}
        bank_n = int(s.get("K31_BANK") or 400)
        bank = layers(local(s["K31_BANK_MAP"])) if s.get("K31_BANK_MAP") else {}
        ranks = ([os.path.join(U, f"rank-pass1-own-{r}.json") for r in ("A", "B")] if profile == "duo.env"
                 else [local(s.get("K31_RANK") or "/rank/rank-native.json")])
        if profile == "duo.env":
            DUO.update(band_n=band_n, band=band, bank_n=bank_n, bank=bank, ranks=ranks, excl=s.get("K31_BANK_EXCL"))
        key = (os.path.basename(hbm), tuple(ranks), band_n, s.get("K31_BAND_MAP"), bank_n, s.get("K31_BANK_MAP"))
        if key in seen:
            continue
        seen.add(key)
        rows = layers(hbm)
        tag = f"{profile}{' CONTEXT=1M' if context else ''}: {os.path.basename(hbm)}"
        if s.get("K31_BANK_EXCL") != "1":
            print(f"SKIP {tag}: K31_BANK_EXCL is not 1 (no start-up rule)")
            continue
        for rf in ranks:
            rank = json.load(open(rf))["layers"]
            over = []
            for k, v in rank.items():
                h = rows.get(int(k), 0)
                nb = band.get(int(k), band_n) if band_n else 0
                g = bank.get(int(k), bank_n)
                if h + nb + g > len(v):
                    over.append((int(k), h, nb, g, len(v)))
            check(f"{tag}, {os.path.basename(rf)}: rows + band + bank within every layer's ranked experts", not over,
                  str(over[:4]))
        if os.path.basename(hbm).startswith("hbm-map-duo"):
            total = json.load(open(hbm)).get("total")
            check(f"{tag}: total {sum(rows.values())} as its note says, on 1.2's 18 counts",
                  sum(rows.values()) == total and set(rows.values()) <= set(counts))
check("duo.env's map was checked (hbm-map-duo.json, with CONTEXT unset and CONTEXT=1M)", "hbm-map-duo.json" in {k[0] for k in seen})
for f in sorted(f for f in os.listdir(P) if f.startswith("hbm-map-duo") and f.endswith(".json")):
    if f in {k[0] for k in seen} or not DUO or DUO["excl"] != "1":
        continue
    rows = layers(os.path.join(P, f))
    for rf in DUO["ranks"]:
        rank = json.load(open(rf))["layers"]
        over = [(int(k), rows.get(int(k), 0)) for k, v in rank.items()
                if rows.get(int(k), 0) + (DUO["band"].get(int(k), DUO["band_n"]) if DUO["band_n"] else 0)
                + DUO["bank"].get(int(k), DUO["bank_n"]) > len(v)]
        check(f"{f} (kept, not chosen) as duo.env would use it, {os.path.basename(rf)}: within every layer's ranked experts",
              not over, str(over[:4]))
    total = json.load(open(os.path.join(P, f))).get("total")
    check(f"{f}: total {sum(rows.values())} as its note says, on 1.2's 18 counts",
          sum(rows.values()) == total and set(rows.values()) <= set(counts))
print("DUO MAPS CPU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
