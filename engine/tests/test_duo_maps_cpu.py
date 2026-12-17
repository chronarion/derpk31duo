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
import types

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
P = os.path.join(R, "engine", "profiles")
U = os.path.join(R, "tools", "runner", "universes")
VARS = ("K31_HBM_MAP", "K31_BAND_MAP", "K31_BAND_N", "K31_BANK_MAP", "K31_BANK", "K31_BANK_EXCL", "K31_BANK_OWN",
        "K31_RANK", "K31_LS_RANKS", "K31_LS_SPLIT", "K31_PROMPT_ROWS_SPLIT", "K31_LS_DEV2")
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


def resolve_rc(profile, context="", extra=None):
    """(exit_code, env_dict, stdout+stderr) of sourcing `profile` in bash (k31.sh's way: from engine/profiles)."""
    env = {k: v for k, v in os.environ.items() if k not in VARS and k not in ("CONTEXT", "K31_LS", "K31_PROMPT_PIECE")}
    if context:
        env["CONTEXT"] = context
    if extra:
        env.update(extra)
    r = subprocess.run(["bash", "-c", f". ./{profile}; " + "; ".join(f'echo "{v}=${{{v}:-}}"' for v in VARS)],
                       cwd=P, env=env, capture_output=True, text=True, timeout=30)
    vals = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    return r.returncode, vals, r.stdout + r.stderr


def resolve(profile, context):
    """The profile's settings as bash leaves them after sourcing it (k31.sh's way: from engine/profiles)."""
    _, vals, _ = resolve_rc(profile, context)
    return vals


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
        if profile == "duo.env":
            ranks = [os.path.join(U, f"rank-pass1-own-{r}.json") for r in ("A", "B")]
        elif profile == "trio.env":
            ranks = [os.path.join(U, f"rank-pass1-own-trio-{r}.json") for r in ("A", "B", "C")]
        else:
            ranks = [local(s.get("K31_RANK") or "/rank/rank-native.json")]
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

# ---- trio.env, hbm-map-trio.json, band-map-trio.json, rank-pass1-own-trio-{A,B,C}.json, hook._rowmap BANK_OWN=1
check("trio.env's map was checked (hbm-map-trio.json, with CONTEXT unset and CONTEXT=1M)",
      "hbm-map-trio.json" in {k[0] for k in seen})
for ctx in ("", "1M"):
    rc_t, st, out_t = resolve_rc("trio.env", ctx)
    check(f"trio.env{' CONTEXT=1M' if ctx else ''}: core N=3 defaults",
          rc_t == 0 and st.get("K31_LS_RANKS") == "3" and st.get("K31_LS_SPLIT") == "uniform:3"
          and st.get("K31_HBM_MAP") == "/engine/profiles/hbm-map-trio.json"
          and st.get("K31_BAND_MAP") == "/engine/profiles/band-map-trio.json"
          and st.get("K31_BANK_MAP") == "" and st.get("K31_BANK") == "300" and st.get("K31_BANK_OWN") == "1"
          and st.get("K31_PROMPT_ROWS_SPLIT") == "dsa" and st.get("K31_LS_DEV2") == ""
          and st.get("K31_RANK") == "/rank/rank-pass1-own-trio-A.json",
          f"rc={rc_t} st={st}")

for r in ("A", "B", "C"):
    rc_r, sr, _ = resolve_rc("trio.env", "", {"K31_LS": r})
    check(f"trio.env K31_LS={r}: resolves rank-pass1-own-trio-{r}.json",
          rc_r == 0 and sr.get("K31_RANK") == f"/rank/rank-pass1-own-trio-{r}.json", str(sr.get("K31_RANK")))
rc_ov, sov, _ = resolve_rc("trio.env", "", {"K31_LS": "B", "K31_RANK": "/rank/custom.json"})
check("trio.env: caller K31_RANK override preserved", rc_ov == 0 and sov.get("K31_RANK") == "/rank/custom.json")

# fail-closed guards in trio.env
rc_d2, _, out_d2 = resolve_rc("trio.env", "", {"K31_LS_DEV2": "mlx5_0"})
check("trio.env rejects K31_LS_DEV2", rc_d2 != 0 and "K31_LS_PEERS" in out_d2, out_d2.strip())
for bad_prs in ("1", "kda", "bogus"):
    rc_p, _, out_p = resolve_rc("trio.env", "", {"K31_PROMPT_ROWS_SPLIT": bad_prs})
    check(f"trio.env rejects K31_PROMPT_ROWS_SPLIT={bad_prs}", rc_p != 0 and "N > 2" in out_p, out_p.strip())
for off_prs in ("0", "off", "none", "false"):
    rc_p, sp, _ = resolve_rc("trio.env", "", {"K31_PROMPT_ROWS_SPLIT": off_prs})
    check(f"trio.env accepts K31_PROMPT_ROWS_SPLIT={off_prs} -> 0",
          rc_p == 0 and sp.get("K31_PROMPT_ROWS_SPLIT") == "0", str(sp.get("K31_PROMPT_ROWS_SPLIT")))
rc_16k, _, out_16k = resolve_rc("trio.env", "1M", {"K31_PROMPT_PIECE": "16384"})
check("trio.env rejects K31_PROMPT_PIECE=16384 with CONTEXT=1M", rc_16k != 0, out_16k.strip())

# verify hbm-map-trio.json (9,354), band-map-trio.json (11,170), and rank-pass1-own-trio-{A,B,C}.json ownership bounds
hbm_trio_raw = json.load(open(os.path.join(P, "hbm-map-trio.json")))
band_trio_raw = json.load(open(os.path.join(P, "band-map-trio.json")))
hbm_trio = {int(k): int(v) for k, v in hbm_trio_raw["layers"].items()}
band_trio = {int(k): int(v) for k, v in band_trio_raw["layers"].items()}
check("hbm-map-trio.json total == 9354 matching note",
      sum(hbm_trio.values()) == 9354 and hbm_trio_raw.get("total") == 9354, str(sum(hbm_trio.values())))
check("band-map-trio.json total == 11170 matching note",
      sum(band_trio.values()) == 11170 and band_trio_raw.get("total") == 11170, str(sum(band_trio.values())))

try:                                     # (the owner table and hook._rowmap need numpy; a host's python may lack it,
    import numpy  # noqa: F401            # as the gates' host step runs this test: the suite's run in the image covers
except ImportError:                      # what follows)
    print("SKIP the trio owner table, rank files and hook._rowmap checks: no numpy here (the suite's run in the image "
          "covers them)")
    print("DUO MAPS CPU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
    sys.exit(1 if fails else 0)
sys.path.insert(0, os.path.join(R, "engine"))
from k31_engine import owner as _owner  # noqa: E402

base_rank = json.load(open(os.path.join(U, "rank-pass1.json")))["layers"]
own3 = _owner.Owners(list(range(1, 93)), split=None, n_ranks=3)
check("trio uniform:3 owner table checksum == a94b0bced444fe28",
      f"{own3.checksum():016x}" == "a94b0bced444fe28", f"{own3.checksum():016x}")
want_totals = {"A": 27543, "B": 27307, "C": 27582}
got_totals = {}
for u, r in enumerate(("A", "B", "C")):
    rf = os.path.join(U, f"rank-pass1-own-trio-{r}.json")
    raw_r = json.load(open(rf))
    over_own = []
    bad_prefix = []
    tot_u = 0
    for j, L in enumerate(range(1, 93)):
        k = str(L)
        mine = [int(e) for e in base_rank[k] if int(own3.table[j][int(e)]) == u]
        tot_u += len(mine)
        got_list = [int(e) for e in raw_r["layers"][k]]
        if got_list[:len(mine)] != mine or len(got_list) != 896:
            bad_prefix.append(L)
        if hbm_trio[L] + band_trio[L] > len(mine):
            over_own.append((L, hbm_trio[L], band_trio[L], len(mine)))
    got_totals[r] = tot_u
    check(f"rank-pass1-own-trio-{r}.json: {tot_u} owned experts in prefix, checksum in source, 0 hbm+band overflows",
          tot_u == want_totals[r] and not bad_prefix and not over_own and "a94b0bced444fe28" in raw_r.get("source", ""),
          f"tot={tot_u} bad_prefix={bad_prefix[:3]} over_own={over_own[:3]}")
check("trio owned experts sum across A+B+C == 82432 (92 * 896)", sum(got_totals.values()) == 82432, str(got_totals))

# verify hook._rowmap K31_BANK_OWN=1 ignores unused K31_BANK_MAP while K31_BANK_OWN=0 still enforces h + nb + g <= len(v)
if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        _t = types.ModuleType("torch")
        _t.Tensor = type("Tensor", (), {})
        _t.dtype = object
        _t.tensor = lambda *a, **kw: None
        _t.no_grad = lambda: (lambda f: f)
        _t.int8, _t.int32, _t.int64, _t.float32, _t.bfloat16, _t.uint8, _t.float16, _t.float8_e4m3fn = range(8)
        _t.nn = types.ModuleType("torch.nn")
        _t.nn.functional = types.ModuleType("torch.nn.functional")
        _t.cuda = types.SimpleNamespace(CUDAGraph=type("G", (), {"replay": lambda self: None}),
                                        is_current_stream_capturing=lambda: False)
        sys.modules["torch"] = _t
        sys.modules["torch.nn"] = _t.nn
        sys.modules["torch.nn.functional"] = _t.nn.functional
if "triton" not in sys.modules:
    try:
        import triton  # noqa: F401
    except ImportError:
        _tr = types.ModuleType("triton")
        _tr.jit = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
        _tl = types.ModuleType("triton.language")
        _tl.constexpr = object
        _te = types.ModuleType("triton.language.extra")
        _tc = types.ModuleType("triton.language.extra.cuda")
        _tc.globaltimer = lambda: 0
        _tr.language, _tl.extra, _te.cuda = _tl, _te, _tc
        for _k, _v in (("triton", _tr), ("triton.language", _tl), ("triton.language.extra", _te),
                       ("triton.language.extra.cuda", _tc)):
            sys.modules[_k] = _v

_hook_env = {
    "K31_LS": "A", "K31_LS_RANKS": "3", "K31_LS_SPLIT": "uniform:3",
    "K31_MODE": "staged", "K31_PROMOTE": "0.1", "K31_BANK_EXCL": "1", "K31_BANK_OWN": "1",
    "K31_BAND": "/dev/shm/dummy", "K31_BAND_N": "118",
    "K31_HBM_MAP": os.path.join(P, "hbm-map-trio.json"),
    "K31_BAND_MAP": os.path.join(P, "band-map-trio.json"),
    "K31_BANK_MAP": os.path.join(P, "bank-map-256k-k2-sf6.json"),
    "K31_RANK": os.path.join(U, "rank-pass1-own-trio-A.json"),
}
_saved_env = {k: os.environ.get(k) for k in _hook_env}
os.environ.update(_hook_env)
try:
    from k31_engine import hook as _hook  # noqa: E402
    _hook._rowmap_cache.clear()
    rm = _hook._rowmap()
    check("hook._rowmap K31_BANK_OWN=1 succeeds with trio maps even when K31_BANK_MAP is set",
          len(rm) == 92 and sum(len(v["hbm"]) for v in rm.values()) == 9354
          and sum(len(v["band"]) for v in rm.values()) == 11170
          and sum(len(v["bank"]) for v in rm.values()) == 27543)
    _hook._rowmap_cache.clear()
    _hook.BANK_OWN = False
    try:
        _hook._rowmap()
        check("hook._rowmap K31_BANK_OWN=0 still enforces h + nb + g <= len(v)", False)
    except RuntimeError as ex:
        check("hook._rowmap K31_BANK_OWN=0 still enforces h + nb + g <= len(v)", "exceed its 896" in str(ex), str(ex))
    _hook._rowmap_cache.clear()
    _hook.BANK_OWN = True
    _hook.BAND_MAP_PATH = ""
    _hook.BAND_N = 800
    try:
        _hook._rowmap()
        check("hook._rowmap K31_BANK_OWN=1 still enforces h + nb <= len(v)", False)
    except RuntimeError as ex:
        check("hook._rowmap K31_BANK_OWN=1 still enforces h + nb <= len(v)", "exceed its 896" in str(ex), str(ex))
finally:
    for k, v in _saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

print("DUO MAPS CPU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
