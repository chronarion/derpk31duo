"""K31_RES_PROMPT_PRICE (owner.Plan's price order, plast.PromptEnds, residency.price_table), CPU only, on synthetic
integer scores of 92 layers x 896 experts:
  1. the table (engine/profiles/price-prompt-2bit.json): 92 integers in 1 .. 2^19 - 1, the sensitivity study's g_2bit
     scaled to a mean of 1,024 (recomputed here from docs/sensitivity/data/model2.json), layers 48-92 87.4% of it;
     residency.price_table reads it and refuses a missing layer, a zero, a float;
  2. off (no table) the plan is today's: the hash by today's formula, the same decisions and words as a plan built
     without the argument; a table but no prompt tick: the same decisions (only the hash's constants differ);
  3. the order: Plan.price_candidates against an independent model (per layer the k-th best entrant against the k-th
     worst member while the entrant scores more, within the credit; value price x gain; value down, then layer, then k;
     the room) on 300 random states, with and without a shelf: equal, candidate for candidate;
  4. a price decision: several swaps a layer, as many as the room allows, most of them in layers 48-92 with the study's
     table (rounds would give every layer the same), each within its layer's credit, applied as decided;
  5. a prompt's last decision (last=True) and every decode decision: the rule of rounds, the same swaps as a plan without
     the table;
  6. two processes (this one and a child with another PYTHONHASHSEED): decode steps and prompts of four pieces whose
     fourth decides last, the same plan word at every tick;
  7. configured apart: a table on one station and none (or another table) on the other differ from the first tick;
  8. the shelf's hook: shelf experts are never a price decision's entrants; the mask joins the hash, and removing it
     gives the hash back;
  9. plast.PromptEnds on scheduler outputs: the piece that leaves fewer than 512 rows of its prompt is the last (after
     a prefix hit too, and for 4,096-row pieces beside answers), the rest after it and short pieces decide nothing, an
     unknown request counts as last, finished requests are forgotten.
  python3 -I tests/test_plan_price_cpu.py            (in the image, no GPU; "PLAN PRICE CPU: PASS")"""
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, ".."))
for _k, _v in (("K31_RES_DET", "3,3"), ("K31_RES_PLAN", "0"), ("K31_RES_PROMPT", "0"), ("K31_RES_PROMPT_NOW", "0"),
               ("K31_RES_PROMPT_PRICE", "")):
    os.environ[_k] = _v                             # (residency's import-time settings)
from k31_engine import owner as O  # noqa: E402
from k31_engine import plast  # noqa: E402

LAYERS = list(range(1, 93))
NL = len(LAYERS)
P, D, PEND = 3, 3, 42
PROMPT = (512, 768, 10, 1)
TABLE = os.path.join(REPO, "engine", "profiles", "price-prompt-2bit.json")
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


PRICE = np.array([json.load(open(TABLE))["layers"][str(i)] for i in LAYERS], dtype=np.int64)
OWNERS = O.Owners(LAYERS, 0.5)
_rng = np.random.default_rng(7)
START = O.plan_start(OWNERS, [_rng.permutation(O.E).tolist() for _ in LAYERS], np.full(NL, 100))


def plan(price=PRICE, prompt=PROMPT, now=True):
    return O.Plan(OWNERS, START, 0.1, np.ones(NL), P=P, D=D, max_pending=PEND, prompt=prompt, now=now, price=price)


def forwards(seed, n=200, every=20, pieces=4, piece=8192):
    """[(tokens, prompt rows, last, scores after the forward)]: decode steps of 5 tokens and, every `every` steps, a
    prompt of `pieces` pieces (the last of them leaves fewer than 512 rows: last=True)."""
    rng = np.random.default_rng(seed)
    table = O.decay_table(piece)
    score = np.zeros((NL, O.E), dtype=np.int64)
    out, k = [], 0
    while len(out) < n:
        steps = [piece] * pieces if k % every == every - 1 else [5]
        for i, tok in enumerate(steps):
            np.right_shift(score * table[tok], O.SCORE_BITS, out=score)
            picks = rng.integers(0, O.E, size=(NL, min(tok, 256) * 8))
            q = rng.integers(1, 1 << 12, size=picks.shape).astype(np.int64)
            for j in range(NL):
                np.add.at(score[j], picks[j], q[j] * q[j])
            out.append((tok, tok if tok > 16 else 0, tok > 16 and i == len(steps) - 1, score.copy()))
            if len(out) == n:
                break
        k += 1
    return out


def run(fw, price=PRICE, give_last=True):
    """Steps a plan as Residency._tick_det does with K31_RES_PROMPT_NOW=1 (a prompt forward's tick decides from its own
    scores). -> (plan, words, [(tick, big, last, decided)])"""
    p = plan(price)
    words, decs = [], []
    for S, (tok, rows, last, sc) in enumerate(fw):
        big = S > 0 and rows >= PROMPT[0]
        if big or (S > 0 and S % P == 0):
            out = p.step(tok, sc, big=big, last=last and give_last)
            decs.append((S, big, last, out["decided"]))
        else:
            p.step(0, None)
        words.append(p.hash())
    return p, words, decs


if len(sys.argv) > 1 and sys.argv[1] == "--child":
    _, w, _ = run(forwards(int(sys.argv[2])))
    print(json.dumps([format(x, "016x") for x in w]))
    sys.exit(0)

# 1. the table
m = json.load(open(os.path.join(REPO, "docs", "sensitivity", "data", "model2.json")))
g = m["g_2bit"]
want = np.array([int(round(g[i] / sum(g[1:93]) * 92 * 1024)) for i in LAYERS])
check("1. the table: 92 integers, the study's g_2bit at a mean of 1,024, layers 48-92 87.4% of it",
      (PRICE == want).all() and PRICE.min() > 0 and PRICE.max() < O.PRICE_MAX and abs(PRICE.mean() - 1024) < 1
      and round(100 * PRICE[47:].sum() / PRICE.sum(), 1) == 87.4,
      f"({PRICE.min()}-{PRICE.max()}, mean {PRICE.mean():.1f}, 48-92 {100 * PRICE[47:].sum() / PRICE.sum():.1f}%)")
from k31_engine import residency as R  # noqa: E402
got = R.price_table(TABLE, LAYERS)
bad = []
with tempfile.TemporaryDirectory() as d:
    for name, edit in (("missing", lambda t: t.pop("92")), ("zero", lambda t: t.update({"5": 0})),
                       ("float", lambda t: t.update({"5": 1.5})), ("bool", lambda t: t.update({"5": True})),
                       ("large", lambda t: t.update({"5": O.PRICE_MAX}))):
        t = dict(json.load(open(TABLE))["layers"])
        edit(t)
        f = os.path.join(d, f"{name}.json")
        json.dump({"layers": t}, open(f, "w"))
        try:
            R.price_table(f, LAYERS)
            bad.append(name)
        except ValueError:
            pass
check("1. residency.price_table reads the file in the layers' order and refuses a missing layer, 0, a float, a bool, "
      "2^19", (got == PRICE).all() and not bad, f"(accepted: {bad})")

# 2. off
fw = forwards(11)
p0, w0, d0 = run(fw, None)
q0 = O.Plan(OWNERS, START, 0.1, np.ones(NL), P=P, D=D, max_pending=PEND, prompt=PROMPT, now=True)
pend = np.array(q0.pending, dtype=np.int64).reshape(-1, 5)
const = np.array([P, D, PEND, q0.rounds] + list(PROMPT) + [1], dtype="<i8")
old = O.fnv64(np.array([q0.t, q0.epoch], dtype="<i8"), const, q0.inc.astype("<i8"), q0.cwi.astype("<i8"),
              np.packbits(q0.members), np.packbits(q0.coming), q0.credit.astype("<i8"), pend.astype("<i8"))
_, w0b, d0b = run(fw, None, give_last=False)
check("2. no table: the hash by today's formula; last flags change nothing; the words of a plan built without the "
      "argument", q0.hash() == old == plan(None).hash() and w0 == w0b and [x[3] for x in d0] == [x[3] for x in d0b])
quiet = [(t, 0, False, s) for (t, _, _, s) in fw]                # (the same scores, no prompt tick)
_, _, da = run(quiet, PRICE)
_, _, db = run(quiet, None)
check("2. a table but no prompt tick: the same decisions as without it (only the hash's constants differ)",
      [x[3] for x in da] == [x[3] for x in db] and plan(PRICE).hash() != plan(None).hash())


# 3. the order against an independent model
def model(p, u, scores, room, shelf=None):
    out = []
    for j in range(NL):
        if p.credit[u, j] < p.UNIT:
            continue
        row = [int(x) for x in scores[j]]
        ent = [e for e in range(O.E) if p.owned[u, j, e] and not p.members[u, j, e] and not p.coming[u, j, e]
               and not (shelf is not None and shelf[u, j, e])]
        mem = [e for e in range(O.E) if p.members[u, j, e]]
        ent.sort(key=lambda e: (-row[e], e))
        mem.sort(key=lambda e: (row[e], e))
        m_ = min(len(ent), len(mem), int(p.credit[u, j]) // p.UNIT, room)
        for k in range(m_):
            if row[ent[k]] <= row[mem[k]]:
                break
            out.append((int(p.price[j]) * (row[ent[k]] - row[mem[k]]), j, k, ent[k], mem[k]))
    out.sort(key=lambda c: (-c[0], c[1], c[2]))
    return out[:room]


rng = np.random.default_rng(3)
diff, n_st, n_multi = [], 0, 0
for trial in range(300):
    p = plan()
    p.credit = rng.integers(0, 6 * p.UNIT, size=p.credit.shape).astype(np.int64)
    for u in (0, 1):                                   # a few members moved out and in, some coming
        for j in rng.choice(NL, 8, replace=False):
            mem = np.nonzero(p.members[u, j])[0]
            p.members[u, j, rng.choice(mem, 3, replace=False)] = False
            free = np.nonzero(p.owned[u, j] & ~p.members[u, j])[0]
            p.coming[u, j, rng.choice(free, 2, replace=False)] = True
    sc = rng.integers(0, 1 << 20, size=(NL, O.E)).astype(np.int64)
    sc[rng.integers(0, NL, 30), rng.integers(0, O.E, 30)] = 777          # (ties)
    shelf = (rng.random((2, NL, O.E)) < 0.1) if trial % 2 else None
    room = int(rng.choice([1, 5, 50, 300, 768, 5000]))
    for u in (0, 1):
        a = [(int(v), j, k, e, w) for v, j, k, e, w in p.price_candidates(u, sc, room, shelf)]
        b = model(p, u, sc, room, shelf)
        n_st += 1
        n_multi += int(len({c[1] for c in a}) < len(a))
        if a != b:
            diff.append((trial, u, len(a), len(b)))
check(f"3. price_candidates equals the independent model ({n_st} states, a shelf in half of them; several swaps a layer "
      f"in {n_multi})", not diff and n_multi > 0, f"({diff[:3]})")

# 4. a price decision
p = plan()
sc = fw[20][3]                                         # (the scores after a prompt's second piece)
p.credit[:] = 0
p.t = 1
out = p.step(8192, sc, big=True, last=False)
mine = [x for x in out["decided"] if x[0] == 0]
cnt = np.bincount([x[1] for x in mine], minlength=NL)
q = plan(None)
q.t = 1
q.credit[:] = 0
ref = [x for x in q.step(8192, sc, big=True, last=False)["decided"] if x[0] == 0]
rcnt = np.bincount([x[1] for x in ref], minlength=NL)
ok_apply = all(p.coming[0, j, e] and not p.members[0, j, v] and p.leaving[0, j, v] for (_, j, e, v, _) in mine)
check(f"4. a price decision: {len(mine)} swaps (the room {PROMPT[1]}), up to {cnt.max()} a layer, "
      f"{100 * cnt[47:].sum() / max(1, cnt.sum()):.0f}% in layers 48-92 (rounds: {100 * rcnt[47:].sum() / max(1, rcnt.sum()):.0f}%, "
      f"at most {rcnt.max()} a layer); applied as decided",
      len(mine) == PROMPT[1] and cnt.max() > PROMPT[2] and cnt[47:].sum() > 0.8 * cnt.sum()
      and rcnt.max() <= PROMPT[2] and ok_apply and p.n_price == 1)

# 5. the last decision and decode decisions keep the rounds
p, q = plan(), plan(None)
same, n_cmp = True, 0
for S, (tok, rows, last, sc) in enumerate(fw[:120]):
    big = S > 0 and rows >= PROMPT[0]
    if big or (S > 0 and S % P == 0):
        if last or not big:                            # (decode and last decisions from the same state)
            q.members, q.coming, q.leaving = p.members.copy(), p.coming.copy(), p.leaving.copy()
            q.credit, q.pending, q.t, q.tok = p.credit.copy(), list(p.pending), p.t, p.tok
            a = p.step(tok, sc, big=big, last=last)["decided"]
            b = q.step(tok, sc, big=big, last=last)["decided"]
            same &= a == b
            n_cmp += 1
        else:
            p.step(tok, sc, big=True, last=False)
    else:
        p.step(0, None)
check(f"5. a prompt's last decision and the decode decisions: the rounds' swaps, as without the table ({n_cmp} "
      f"decisions, {p.n_last} of them last, {p.n_price} by price)", same and p.n_last >= 3 and p.n_price >= 6)

# 6. two processes
_, words, decs = run(fw)
env = dict(os.environ, PYTHONHASHSEED="12345")
r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", "11"], capture_output=True, text=True,
                   env=env, timeout=900)
theirs = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else []
mine = [format(x, "016x") for x in words]
check(f"6. a child process's plan words equal this process's at every tick ({len(mine)} ticks, "
      f"{sum(1 for d in decs if d[1] and not d[2])} price decisions, {sum(1 for d in decs if d[1] and d[2])} last)",
      mine == theirs, f"({sum(a != b for a, b in zip(mine, theirs))} differ; rc {r.returncode}; {r.stderr.strip()[-300:]})")

# 7. configured apart
other = PRICE.copy()
other[60] += 1
_, wa, _ = run(fw[:3], PRICE)
_, wb, _ = run(fw[:3], None)
_, wc, _ = run(fw[:3], other)
check("7. a table on one station and none, or another table, on the other: different words from the first tick",
      wa[0] != wb[0] and wa[0] != wc[0] and all(x != y for x, y in zip(wa, wb)))

# 8. the shelf's hook
p = plan()
h0 = p.hash()
shelf = np.zeros((2, NL, O.E), dtype=bool)
sc = fw[20][3]
for u in (0, 1):
    for j in range(NL):
        free = np.nonzero(p.owned[u, j] & ~p.members[u, j])[0]
        top = free[np.argsort(-sc[j][free], kind="stable")][:20]
        shelf[u, j, top] = True                        # (the best entrants: they would be chosen first)
p.set_shelf(shelf)
h1 = p.hash()
p.t = 1
out = p.step(8192, sc, big=True, last=False)["decided"]
on_shelf = [x for x in out if shelf[x[0], x[1], x[2]]]
p2 = plan()
p2.set_shelf(shelf)
p2.set_shelf(None)
check(f"8. shelf experts are never a price decision's entrants ({len(out)} swaps, {len(on_shelf)} of shelf experts); "
      "the mask joins the hash; removing it gives the hash back", not on_shelf and len(out) > 0 and h1 != h0
      and p2.hash() == h0)


# 9. plast.PromptEnds
def so(new=(), cached=(), nst=None, finished=()):
    return types.SimpleNamespace(
        scheduled_new_reqs=[types.SimpleNamespace(req_id=r, prompt_token_ids=[0] * n, num_computed_tokens=c)
                            for r, n, c in new],
        scheduled_cached_reqs=types.SimpleNamespace(req_ids=[r for r, _ in cached], num_computed_tokens=[c for _, c in cached]),
        num_scheduled_tokens=dict(nst or {}), finished_req_ids=set(finished))


pe = plast.PromptEnds(512)
seq = [pe.update(so(new=[("a", 27365, 0)], nst={"a": 8192})), pe.update(so(cached=[("a", 8192)], nst={"a": 8192})),
       pe.update(so(cached=[("a", 16384)], nst={"a": 8192})), pe.update(so(cached=[("a", 24576)], nst={"a": 2752})),
       pe.update(so(cached=[("a", 27328)], nst={"a": 37}))]
hit = [pe.update(so(new=[("b", 26000, 16384)], nst={"b": 8192})), pe.update(so(cached=[("b", 24576)], nst={"b": 1360}))]
side = [pe.update(so(new=[("c", 9000, 0)], nst={"c": 4096, "x": 1})), pe.update(so(cached=[("c", 4096)], nst={"c": 4096})),
        pe.update(so(cached=[("c", 8192)], nst={"c": 768}))]
unk = pe.update(so(cached=[("z", 4096)], nst={"z": 4096}))
pe.update(so(finished={"a", "b"}))
check("9. PromptEnds: 27,365 tokens in 8,192 x 3, 2,752, 37: only the 2,752 piece is last (the 37 decide nothing); "
      "after a 16,384-token hit the 8,192 piece leaves 1,424 and the 1,360 piece is last; 4,096-row pieces of 9,000: "
      "the second leaves 808, the 768 piece is last; an unknown request counts as last; finished ones are forgotten",
      seq == [False, False, False, True, False] and hit == [False, True] and side == [False, False, True]
      and unk is True and "a" not in pe.n and "b" not in pe.n and "c" in pe.n,
      f"({seq} {hit} {side} {unk} {sorted(pe.n)})")
pe2 = plast.PromptEnds(512)
two = pe2.update(so(new=[("d", 9000, 0), ("e", 600, 0)], nst={"d": 8192, "e": 600}))
check("9. two prompts in one forward: last when either leaves fewer than 512 rows", two is True)


# 10. residency's switch at import: unset, empty or 0 is off (duo.env's way off since 1.6, where the profile sets the
# table by default); a path is on, with K31_RES_PLAN and K31_RES_PROMPT only
def price_file(value, plan="1", prompt="1"):
    env = {k: v for k, v in os.environ.items() if k != "K31_RES_PROMPT_PRICE"}
    env.update(K31_RES_PLAN=plan, K31_RES_PROMPT=prompt)
    if value is not None:
        env["K31_RES_PROMPT_PRICE"] = value
    r = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                        "from k31_engine import residency as R; print(repr(R.PRICE_FILE))", os.path.join(HERE, "..")],
                       capture_output=True, text=True, env=env, timeout=600)
    return r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else f"rc {r.returncode}: {r.stderr[-200:]}"


sw = {k: price_file(v) for k, v in (("unset", None), ("empty", ""), ("zero", "0"), ("path", TABLE))}
sw["noplan"] = price_file(TABLE, plan="0", prompt="0")      # (K31_RES_PROMPT needs K31_RES_PLAN: residency refuses it alone)
check("10. K31_RES_PROMPT_PRICE unset, empty or 0: off; a table: on, and only with K31_RES_PLAN and K31_RES_PROMPT",
      sw["unset"] == "''" and sw["empty"] == "''" and sw["zero"] == "''" and sw["path"] == repr(TABLE)
      and sw["noplan"] == "''", f"({sw})")

print("PLAN PRICE CPU: " + ("PASS" if not fails else f"FAIL ({len(fails)})"), flush=True)
sys.exit(1 if fails else 0)
