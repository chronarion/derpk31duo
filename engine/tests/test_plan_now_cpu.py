"""K31_RES_PROMPT_NOW (residency.det_source, owner.Plan(now=...)), CPU only, on synthetic integer scores:
  1. det_source's rule: without the switch a tick decides every P ticks and after a prompt forward, from the forward
     before it; with it the tick of a prompt forward decides from its own forward, with the prompt budget, and the tick
     after a prompt forward is a plain tick again;
  2. two processes (this one and a child with another PYTHONHASHSEED) step a plan through the same ticks (decode steps
     of 5 tokens, prompts in pieces of 8,192 and of 16,384 rows) with the switch on, feeding each tick the scores the rule
     names: the same plan word (the hash) at every tick; with the switch off as well;
  3. two stations configured apart (one with the switch, one without) differ from the first tick (the switch is in the
     hash), and so does a child run with the other setting; off, the hash is the one before the switch existed;
  4. one forward sooner: an expert that only prompt piece k makes hot is decided at tick k with the switch and at tick
     k + 1 without it, and its swap lands one tick sooner; with the switch the first piece of a prompt decides at its own
     tick (piece 1 then reads what piece 0 picked).
  python3 -I tests/test_plan_now_cpu.py            (in the image, no GPU; "PLAN NOW CPU: PASS")"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
for _k, _v in (("K31_RES_DET", "3,3"), ("K31_RES_PLAN", "0"), ("K31_RES_PROMPT", "0"), ("K31_RES_PROMPT_NOW", "0")):
    os.environ[_k] = _v                             # (the module's import-time settings: det_source takes its own here)
from k31_engine import owner as O  # noqa: E402
from k31_engine import residency as R  # noqa: E402

L = 12
P, D = 3, 3
PROMPT = (512, 300, 6, 1)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def setup():
    owners = O.Owners(list(range(1, L + 1)), 0.5)
    rng0 = np.random.default_rng(7)
    order = [rng0.permutation(O.E).tolist() for _ in range(L)]
    return owners, O.plan_start(owners, order, np.full(L, 40))


OWNERS, START = setup()


def plan(now, prompt=PROMPT):
    return O.Plan(OWNERS, START, 0.1, np.ones(L), P=P, D=D, max_pending=20, prompt=prompt, now=now)


def forwards(seed, n=420, every=29, piece=8192, pieces=4, hot=None):
    """[(tokens, prompt rows, scores after the forward)]: decode steps of 5 tokens and, after every `every - 1` of them, a
    prompt of `pieces` pieces of `piece` rows. hot = (k, layer, expert): that expert scores nothing but in forward k,
    where it scores more than any other pick can."""
    rng = np.random.default_rng(seed)
    table = O.decay_table(piece)
    score = np.zeros((L, O.E), dtype=np.int64)
    out, k = [], 0
    while len(out) < n:
        for tok in ([piece] * pieces if k % every == every - 1 else [5]):
            np.right_shift(score * table[min(tok, piece)], O.SCORE_BITS, out=score)
            picks = rng.integers(0, O.E, size=(L, min(tok, 400) * 4))
            q = rng.integers(1, 1 << 12, size=picks.shape).astype(np.int64)
            for j in range(L):
                np.add.at(score[j], picks[j], q[j] * q[j])
            if hot is not None:
                score[hot[1], hot[2]] = (1 << 40) if len(out) == hot[0] else 0
            out.append((tok, tok if tok > 16 else 0, score.copy()))
            if len(out) == n:
                break
        k += 1
    return out


def run(fw, now, prompt=PROMPT):
    """Steps a plan through the forwards as Residency._tick_det does: det_source names the tick's decision and its
    scores; the tokens a decision credits are those of the forwards whose scores it reads. -> (plan, words, decisions)"""
    p = plan(now, prompt)
    words, decs, det_tok, prev_rows = [], [], 0, 0
    for S, (tok, rows, _after) in enumerate(fw):
        dec, big, src = R.det_source(S, P, rows, prev_rows, now=now, rows=prompt[0] if prompt else 0)
        prev_rows = rows
        if dec:
            ntok = det_tok + (tok if src == S else 0)
            det_tok = 0 if src == S else tok
            out = p.step(ntok, fw[src][2], big=big)
            decs.append((S, big, src, out["decided"]))
        else:
            p.step(0, None)
            det_tok += tok
        words.append(p.hash())
    return p, words, decs


def child(argv):
    now, piece, seed = argv[0] == "1", int(argv[1]), int(argv[2])
    _, words, _ = run(forwards(seed, piece=piece), now)
    print(json.dumps([format(w, "016x") for w in words]))


if len(sys.argv) > 1 and sys.argv[1] == "--child":
    child(sys.argv[2:])
    sys.exit(0)

# 1. the rule
seq = [(S, rows) for S, rows in enumerate([0, 5, 8192, 8192, 8192, 4000, 0, 0, 8192, 0, 0, 0, 0])]
old, new = [], []
prev = 0
for S, rows in seq:
    old.append(R.det_source(S, P, rows, prev, now=False, rows=512))
    new.append(R.det_source(S, P, rows, prev, now=True, rows=512))
    prev = rows
exp_old = [(S > 0 and (S % P == 0 or (S > 0 and seq[S - 1][1] >= 512)), S > 0 and seq[S - 1][1] >= 512, S - 1)
           for S, _ in seq]
exp_new = [(True, True, S) if S > 0 and rows >= 512 else (S > 0 and S % P == 0, False, S - 1) for S, rows in seq]
check("1. without the switch: decide every P ticks and after a prompt forward, from the forward before", old == exp_old,
      f"({old})")
check("1. with it: a prompt forward's tick decides from its own forward with the prompt budget; the next tick is plain",
      new == exp_new, f"({new})")
check("1. no prompt rows configured: the period alone, with or without the switch",
      all(R.det_source(S, P, rows, 9000, now=nw, rows=0) == (S > 0 and S % P == 0, False, S - 1)
          for S, rows in seq for nw in (False, True)))

# 2. two processes, the same plan words
env = dict(os.environ, PYTHONHASHSEED="12345")
for now in (True, False):
    for piece in (8192, 16384):
        _, words, decs = run(forwards(11, piece=piece), now)
        r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", "1" if now else "0", str(piece),
                            "11"], capture_output=True, text=True, env=env, timeout=600)
        theirs = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else []
        mine = [format(w, "016x") for w in words]
        n_prompt = sum(1 for d in decs if d[1])
        check(f"2. switch {'on' if now else 'off'}, pieces of {piece}: the child's plan words equal this process's at "
              f"every tick ({len(mine)} ticks, {n_prompt} prompt decisions)",
              mine == theirs and n_prompt > 10, f"({sum(a != b for a, b in zip(mine, theirs))} differ; rc {r.returncode}; "
              f"{r.stderr.strip()[-200:]})")

# 3. configured apart
fw = forwards(11)
_, w_on, _ = run(fw, True)
_, w_off, _ = run(fw, False)
check("3. one station with the switch, one without: their words differ from the first tick",
      w_on[0] != w_off[0] and all(a != b for a, b in zip(w_on, w_off)))
r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", "0", "8192", "11"], capture_output=True,
                   text=True, env=env, timeout=600)
theirs = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else []
check("3. a child without the switch against this process with it: different words",
      theirs and theirs[0] != format(w_on[0], "016x"))
p0 = plan(False)
pend = np.array(p0.pending, dtype=np.int64).reshape(-1, 5)
const = np.array([P, D, 20, p0.rounds] + list(PROMPT), dtype="<i8")
before = O.fnv64(np.array([p0.t, p0.epoch], dtype="<i8"), const, p0.inc.astype("<i8"), p0.cwi.astype("<i8"),
                 np.packbits(p0.members), np.packbits(p0.coming), p0.credit.astype("<i8"), pend.astype("<i8"))
check("3. off: the hash as before the switch existed; without prompt decisions the switch is ignored",
      p0.hash() == before and plan(True, None).hash() == plan(False, None).hash() != plan(True).hash())

# 4. one forward sooner
base = forwards(5)
k = [i for i in range(1, len(base)) if base[i][1] > 0 and base[i - 1][1] == 0][2]   # the third prompt's first piece
u = 0
X = [e for e in range(O.E) if OWNERS.owned(u)[0, e] and not START[u, 0, e]][0]
fw = forwards(5, hot=(k, 0, X))
first = {}
lands = {}
for now in (True, False):
    _, _, decs = run(fw, now)
    for S, big, src, dd in decs:
        for (uu, j, e, v, land) in dd:
            if uu == u and j == 0 and e == X and now not in first:
                first[now], lands[now] = S, land
check(f"4. an expert only piece {k} makes hot: decided at tick {k} with the switch, {k + 1} without",
      first.get(True) == k and first.get(False) == k + 1, f"({first})")
check("4. and its swap lands one tick sooner", lands.get(True) == k + PROMPT[3] and lands.get(False) == k + 1 + PROMPT[3],
      f"({lands})")
_, _, decs = run(fw, True)
check("4. with the switch the first piece of a prompt decides at its own tick, from its own scores",
      any(S == k and big and src == k for S, big, src, _ in decs))

print("PLAN NOW CPU: " + ("PASS" if not fails else f"FAIL ({len(fails)})"), flush=True)
sys.exit(1 if fails else 0)
