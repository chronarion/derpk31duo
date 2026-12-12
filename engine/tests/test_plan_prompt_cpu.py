"""K31_RES_PROMPT (owner.Plan's prompt budget), CPU only, on synthetic integer scores:
  1. two plans fed the same ticks (decode forwards of 5 tokens, prompt chunks of 8,192) and the same scores keep the same
     hash at every tick; the prompt constants are in the hash (on / off and each value);
  2. the tick after a prompt chunk decides whatever its place in the period, with the prompt budget: its swaps land at its
     own lead, at most `rounds` a layer and universe, at most `pending` pending per universe after it; the period's ticks
     keep max_pending and D; nothing else decides;
  3. off (prompt=None, or big never set) the plan decides exactly as before: the same hash sequence with big flags given
     and not given;
  4. landings: every swap lands at its tick, in decision order, also when a prompt swap (lead 1) lands before older
     period swaps (lead 3): no swap stays pending past its landing tick.
  python3 -I tests/test_plan_prompt_cpu.py            (in the image, no GPU; "PLAN PROMPT CPU: PASS")"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import owner as O  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


L = 12
layers = list(range(1, L + 1))
owners = O.Owners(layers, 0.5)
rng0 = np.random.default_rng(7)
order = [rng0.permutation(O.E).tolist() for _ in range(L)]
start = O.plan_start(owners, order, np.full(L, 40))
cw = np.ones(L)
PROMPT = (512, 300, 6, 1)


def ticks(seed, n=600, every=37, chunk=8192):
    """[(ntok, big, scores or None)]: a decode stream with a prompt chunk every `every` forwards (scores: the picks so far)."""
    rng = np.random.default_rng(seed)
    score = np.zeros((L, O.E), dtype=np.int64)
    out, big = [], False
    table = O.decay_table(chunk)
    for k in range(n):
        tok = chunk if k % every == every - 1 else 5
        out.append((tok, big, score.copy()))
        np.right_shift(score * table[tok], O.SCORE_BITS, out=score)
        hot = rng.integers(0, O.E, size=(L, min(tok, 400) * 4))
        q = rng.integers(1, 1 << 12, size=hot.shape).astype(np.int64)
        for j in range(L):
            np.add.at(score[j], hot[j], q[j] * q[j])
        big = tok >= PROMPT[0]
    return out


def run(stream, prompt, give_big=True):
    p = O.Plan(owners, start, 0.1, cw, P=3, D=3, max_pending=20, prompt=prompt)
    hashes, log = [], []
    for tok, big, sc in stream:
        S = p.t
        b = big if give_big else False
        need = p.need_scores(b)
        out = p.step(tok, sc if need else None, big=b)
        pb = b and prompt is not None and S > 0
        log.append((S, pb, S > 0 and S % 3 == 0, out, [(x[0], x[1]) for x in p.pending]))
        hashes.append(p.last_hash if (need or out["decided"]) else p.hash())
    return p, hashes, log


st = ticks(11)
pa, ha, la = run(st, PROMPT)
pb_, hb, lb = run(st, PROMPT)
check("1. two plans, the same ticks and scores: the same hash at every tick", ha == hb, f"{sum(x != y for x, y in zip(ha, hb))} differ")
h_off = O.Plan(owners, start, 0.1, cw, P=3, D=3, max_pending=20).hash()
h_on = O.Plan(owners, start, 0.1, cw, P=3, D=3, max_pending=20, prompt=PROMPT).hash()
alt = [O.Plan(owners, start, 0.1, cw, P=3, D=3, max_pending=20,
              prompt=PROMPT[:i] + (PROMPT[i] + 1,) + PROMPT[i + 1:]).hash() for i in range(4)]
check("1. the prompt constants are in the hash (off / on / each value changed)", h_off != h_on and len(set(alt + [h_on])) == 5)

bad, n_prompt, n_period = [], 0, 0
for S, pbig, period, out, pend in la:
    dec = out["decided"]
    if dec and not (pbig or period):
        bad.append((S, "decided off any decision tick"))
    if pbig and dec:
        n_prompt += 1
        if any(d[4] != S + PROMPT[3] for d in dec):
            bad.append((S, "a prompt swap's lead"))
        for u in (0, 1):
            per = {}
            for d in dec:
                if d[0] == u:
                    per[d[1]] = per.get(d[1], 0) + 1
            if per and max(per.values()) > PROMPT[2]:
                bad.append((S, f"more than {PROMPT[2]} a layer"))
            if sum(1 for x in pend if x[1] == u) > PROMPT[1]:
                bad.append((S, "pending over the prompt cap"))
    elif period and dec:
        n_period += 1
        if any(d[4] != S + 3 for d in dec):
            bad.append((S, "a period swap's lead"))
        for u in (0, 1):
            if sum(1 for x in pend if x[1] == u) > max(20, PROMPT[1]):
                bad.append((S, "pending over the caps"))
check(f"2. prompt ticks decide off-cycle with their own budget ({n_prompt} prompt decisions, {n_period} period ones)",
      not bad and n_prompt > 5 and n_period > 5, f"{bad[:3]}")
check("2. a prompt decision decides more than a period one can (its cap and rounds)",
      max(len(x[3]["decided"]) for x in la if x[1]) > 20)

_, h0, _ = run(st, None)
_, h1, _ = run(st, None, give_big=False)
check("3. off: big flags change nothing (prompt=None, with and without them: the same hash sequence)", h0 == h1)
p_off, h3, l3 = run(st, None)
p_nb, h4, l4 = run(st, PROMPT, give_big=False)
same_dec = [x[3]["decided"] for x in l3] == [x[3]["decided"] for x in l4]
check("3. prompt set but never big: the same decisions as off (only the hash's constants differ)", same_dec)

late = []
for S, pbig, period, out, pend in la:
    for x in pend:
        if x[0] <= S:
            late.append((S, x))
check("4. every swap lands at its tick (none pending past it), prompt swaps before older period ones included",
      not late, f"{late[:3]}")
mixed = any(any(x[0] < pend[0][0] for x in pend[1:]) for S, pbig, period, out, pend in la if len(pend) > 1)
check("4. the stream had prompt swaps landing before older period swaps", mixed)
print("PLAN PROMPT CPU: " + ("PASS" if not fails else f"FAIL ({len(fails)})"), flush=True)
sys.exit(1 if fails else 0)
