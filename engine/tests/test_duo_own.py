"""K31_DUO_OWN=1 (B1, round 6): this station's residency never brings the peer's universe in. CPU only, on the wing's
real start state (tools/runner/universes/rank-wing.json with the served maps, as hook.py's rowmap builds it: rows,
then the RTX band, then the exclusive bank) and the peer's universe (engine/profiles/vtest/wing-14240.json, "b"):

  ticks of the three candidate lists (residency.Residency._swaps_all, _band_feed with free slots and score-fed
  entries, _bank_swaps), every job landing at once, on scores built from recorded decode picks (a K31_V_ROUTE_REC
  step dump directory, when given) or from the rank order with noise, then the same with the peer's experts scored
  far above all others (adversarial):
    masks on   no peer expert ever enters this station's rows, band or bank (nor is coming); the lists still move
    masks off  (the control) peer experts do enter: the test can see a violation
  request 2: on the same picks, the picks request 2 names (the peer's map, minus what this station holds in its live
  row and band maps, as duok.cu's k_req_peer selects) are every pick of the peer's map with masks on

The bank starts with the peer's experts in it (the rank order puts them right after the band): with masks on they
stay (no refill takes them in, none takes their slots first); their count is printed. With K31_DUO_OWN_DRAIN=1 their
slots are the first refill victims: the count must fall every tick that refills, and nothing of the peer's comes in.
   python3 -I test_duo_own.py [STEP_DUMP_DIR]        (/engine on sys.path, the repo at /repo)   ("B1: ALL PASS")"""
import glob
import json
import os
import sys
import types

os.environ["K31_HAND_FEED"] = "1"
os.environ["K31_BAND_FEED"] = "0.25"
sys.path.insert(0, "/engine")
import numpy as np  # noqa: E402

from k31_engine import residency  # noqa: E402

REPO = os.environ.get("REPO", "/repo")
DUMP = sys.argv[1] if len(sys.argv) > 1 else ""
rank = json.load(open(f"{REPO}/tools/runner/universes/rank-wing.json"))["layers"]
cnt = lambda p: {int(k): int(v) for k, v in json.load(open(p))["layers"].items()}      # noqa: E731
hbm = cnt(f"{REPO}/engine/profiles/hbm-map-256k-final-sf6.json")
band = cnt(f"{REPO}/engine/profiles/vtest/band-map-wing.json")
bank = cnt(f"{REPO}/engine/profiles/bank-map-256k-k2-sf6.json")
wing = {int(k): v["b"] for k, v in json.load(open(f"{REPO}/engine/profiles/vtest/wing-14240.json"))["layers"].items()}
layers = sorted({int(k) for k in rank} & set(wing) & set(hbm))
n = len(layers)
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def start_state(own: bool, drain: bool = False):
    """A fake Residency with the wing's start state: rows, band and bank as hook.py's rowmap gives them."""
    ns = types.SimpleNamespace()
    G = max(bank[L] for L in layers)
    ns.resident = np.zeros((n, 896), dtype=bool)
    ns.row_of = [np.full(896, -1, dtype=np.int64) for _ in layers]
    ns.res = [{} for _ in layers]
    ns.band_slot = np.full((n, 896), -1, dtype=np.int64)
    ns.bank_slot = np.full((n, 896), -1, dtype=np.int64)
    ns.bank_owner = np.full((n, G), -1, dtype=np.int64)
    ns.bank_busy = np.zeros((n, G), dtype=bool)
    ns.skip_all = np.zeros((n, 896), dtype=bool)
    for j, L in enumerate(layers):
        v = [int(e) for e in rank[str(L)]]
        h, nb, g = hbm[L], band[L], bank[L]
        for r, e in enumerate(v[:h]):
            ns.resident[j, e] = True
            ns.row_of[j][e] = r
            ns.res[j][r] = e
        ns.band_slot[j, v[h:h + nb]] = np.arange(nb)
        bk = sorted(v[h + nb:h + nb + g])
        ns.bank_slot[j, bk] = np.arange(len(bk))
        ns.bank_owner[j, :len(bk)] = bk
        ns.bank_busy[j, g:] = True
        ns.skip_all[j, wing[L]] = True
    ns.banded = ns.band_slot >= 0
    ns.coming_m = np.zeros((n, 896), dtype=bool)
    ns.band_coming = np.zeros((n, 896), dtype=bool)
    ns.bank_coming = np.zeros((n, 896), dtype=bool)
    ns.band_ok = np.ones(n, dtype=bool)
    ns.band_free = [[] for _ in layers]
    ns.band_wait, ns.ring_copy = [], []
    ns.band_cmd = types.SimpleNamespace(in_flight=lambda: 0)
    ns._band_busy = types.MethodType(residency.Residency._band_busy, ns)
    ns.bank_ref = np.zeros_like(ns.bank_busy, dtype=np.int64)
    ns.bank_flight, ns.flight = {}, {}
    ns.free = list(range(64))
    ns._caps = lambda: (64, 64)
    ns.cw = np.ones(n)
    ns.credit, ns.fcredit, ns.bcredit = np.zeros(n), np.zeros(n), np.zeros(n)
    ns.n_feed = ns.n_handfeed = 0
    ns.skip = ns.skip_all.copy() if own else None
    ns.own_drain = own and drain
    return ns


def picks_from_dumps():
    """[(layer j, ids [T, 16], w [T, 16])] per recorded step, from a K31_V_ROUTE_REC step dump directory."""
    import torch
    steps = []
    for f in sorted(glob.glob(os.path.join(DUMP, "step-*.pt"))):
        d = torch.load(f, weights_only=False)
        Ls = [int(L) for L in d["layers"]]
        steps.append([(layers.index(L), d["ids"][i].long().numpy(), d["w"][i].float().numpy())
                      for i, L in enumerate(Ls) if L in layers])
    return steps


def picks_synthetic(rng, nsteps=40):
    """Picks drawn by the rank order (a Zipf-like weight on rank), 5 rows of 16 per layer and step."""
    steps = []
    p = 1.0 / (np.arange(896) + 8.0) ** 1.1
    p /= p.sum()
    for _ in range(nsteps):
        st = []
        for j, L in enumerate(layers):
            order = np.asarray([int(e) for e in rank[str(L)]], dtype=np.int64)
            ids = np.stack([order[rng.choice(896, 16, replace=False, p=p)] for _ in range(5)])
            w = rng.random((5, 16)).astype(np.float32)
            st.append((j, ids, w / w.sum(1, keepdims=True)))
        steps.append(st)
    return steps


def run(own: bool, steps, adversarial: bool, ticks: int = 60, lam: float = 0.98, drain: bool = False):
    ns = start_state(own, drain)
    bank0 = ns.skip_all & (ns.bank_slot >= 0)
    scores = np.zeros((n, 896), dtype=np.float32)
    moves = {"swap": 0, "feed": 0, "hand": 0, "bank": 0}
    worst = {"rows": 0, "band": 0, "bank_new": 0, "coming": 0}
    for t in range(ticks):
        scores *= lam
        for j, ids, w in steps[t % len(steps)]:
            np.add.at(scores[j], ids[ids >= 0], (w[ids >= 0] ** 2))
        S = scores.copy()
        if adversarial:
            S = np.where(ns.skip_all, S + 1e3 * (S.max() + 1.0), S)
        ns.credit[:], ns.fcredit[:], ns.bcredit[:] = 1, 1, 1
        # hand feed's free slots: a band slot freed when its expert is promoted to a row (here: the first such)
        jobs, upd = [], []
        residency.Residency._swaps_all(ns, S, upd, jobs)
        for j, e, row, v in jobs:
            ns.resident[j, e], ns.coming_m[j, e] = True, False
            ns.row_of[j][e] = row
            ns.res[j][row] = e
            if ns.band_slot[j, e] >= 0:                  # a band member promoted: its slot is free for hand feed
                ns.band_free[j].append(int(ns.band_slot[j, e]))
                ns.band_slot[j, e], ns.banded[j, e] = -1, False
            b = int(ns.bank_slot[j, e])
            if b >= 0:                                   # K31_BANK_EXCL: the evicted expert's record takes the slot
                ns.bank_slot[j, e] = -1
                ns.bank_owner[j, b] = v
                ns.bank_slot[j, v] = b
        moves["swap"] += len(jobs)
        h0 = ns.n_handfeed
        band_upd = []
        residency.Residency._band_feed(ns, S, band_upd)
        moves["hand"] += ns.n_handfeed - h0
        moves["feed"] += len(band_upd)
        for w_ in ns.band_wait:
            j, e, slot = w_[1], w_[2], w_[3]
            ns.band_slot[j, e], ns.banded[j, e], ns.band_coming[j, e] = slot, True, False
        ns.band_wait = []
        bjobs, bupd = [], []
        residency.Residency._bank_swaps(ns, S, bupd, bjobs)
        for j, e, slot in bjobs:
            ns.bank_owner[j, slot] = e
            ns.bank_slot[j, e] = slot
            ns.bank_busy[j, slot], ns.bank_coming[j, e] = False, False
        moves["bank"] += len(bjobs)
        sk = ns.skip_all
        worst["rows"] = max(worst["rows"], int((sk & ns.resident).sum()))
        worst["band"] = max(worst["band"], int((sk & ns.banded).sum()))
        worst["bank_new"] = max(worst["bank_new"], int((sk & (ns.bank_slot >= 0) & ~bank0).sum()))
        worst["coming"] = max(worst["coming"], int((sk & (ns.coming_m | ns.band_coming | ns.bank_coming)).sum()))
    # request 2 on the steps' picks: the peer map's picks this station does not hold (live rows and band)
    named = total = 0
    for st in steps:
        for j, ids, w in st:
            e = ids[ids >= 0]
            pm = ns.skip_all[j, e]
            total += int(pm.sum())
            named += int((pm & ~ns.resident[j, e] & ~(ns.band_slot[j, e] >= 0)).sum())
    return moves, worst, named, total, int((ns.skip_all & (ns.bank_slot >= 0)).sum()), int(bank0.sum())


print(f"{n} MoE layers; this station: {sum(hbm[L] for L in layers)} rows, {sum(band[L] for L in layers)} band, "
      f"{sum(bank[L] for L in layers)} bank records; the peer's universe {sum(len(wing[L]) for L in layers)}", flush=True)
s0 = start_state(True)
check("the start state holds no peer expert in rows or band (the wing's maps by construction)",
      not (s0.skip_all & s0.resident).any() and not (s0.skip_all & s0.banded).any())
rng = np.random.default_rng(1)
sources = [("synthetic picks (rank order)", picks_synthetic(rng))]
if DUMP:
    rec = picks_from_dumps()
    if rec:
        sources.insert(0, (f"recorded picks ({len(rec)} steps of {DUMP})", rec))
    else:
        check(f"recorded picks in {DUMP}", False)
for name, steps in sources:
    for adv in (False, True):
        tag = f"{name}{', peer experts scored highest' if adv else ''}"
        mv, wo, named, total, bank_end, bank_start = run(True, steps, adv)
        check(f"masks on, {tag}: moves {mv}; peer experts in rows / band / new in bank / coming at most "
              f"{wo['rows']} / {wo['band']} / {wo['bank_new']} / {wo['coming']}",
              wo == {"rows": 0, "band": 0, "bank_new": 0, "coming": 0} and mv["swap"] + mv["bank"] > 0)
        check(f"masks on, {tag}: request 2 names {named} of {total} picks of the peer's map", named == total)
        print(f"      (the peer's experts holding bank slots: {bank_start} at the start, {bank_end} at the end)",
              flush=True)
        mv, wo, named, total, bank_end, bank_start = run(True, steps, adv, drain=True)
        check(f"masks on + drain, {tag}: the peer's bank records {bank_start} -> {bank_end} in 60 ticks "
              f"({mv['bank']} refills); peer experts in rows / band / new in bank / coming at most {wo['rows']} / "
              f"{wo['band']} / {wo['bank_new']} / {wo['coming']}; request 2 names {named} of {total}",
              bank_end < bank_start and bank_start - bank_end >= min(mv["bank"], bank_start) * 0.95
              and wo == {"rows": 0, "band": 0, "bank_new": 0, "coming": 0} and named == total)
        if adv:
            mv, wo, named, total, _, _ = run(False, steps, adv)
            check(f"masks off (control), {tag}: peer experts enter (rows / band / new in bank {wo['rows']} / "
                  f"{wo['band']} / {wo['bank_new']}); request 2 names {named} of {total}",
                  wo["rows"] + wo["band"] + wo["bank_new"] > 0 and named < total)
print("B1: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
