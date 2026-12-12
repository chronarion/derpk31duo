"""CPU check of K31_NOPREP_UNITK's unitk change (k31_engine/unitk.py, mm=...), no GPU: unitk's Triton kernel in
Triton's CPU interpreter (TRITON_INTERPRET=1, PDL calls stubbed), on random calls (T 1-16, experts repeated across
rows, an invalid pick, ties, strong 1-4, three residency modes, with and without a padding mask): with mm given,
(1) the row ids, stage list, residency scores / counts / pending rows are those of the same call without mm, and
(2) the index half is what vLLM's prep kernel (_store_topk) writes from those row ids and weights: int64 ids and
float32 weights for rows < T, padding rows -1 / 0.0, rows >= T untouched.
  python3 tests/test_unitk_mm_cpu.py      (in the image: torch on CPU)"""
import os
import random
import sys

os.environ.setdefault("TRITON_INTERPRET", "1")
import torch  # noqa: E402
import triton.language as tl  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
tl.extra.cuda.gdc_wait = lambda *a, **k: None
tl.extra.cuda.gdc_launch_dependents = lambda *a, **k: None
from k31_engine import unitk  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


E, K = 896, 16
rng = random.Random(12)
bad_same, bad_idx, n = 0, 0, 0
for trial in range(60):
    T = rng.choice([1, 2, 3, 5, 8, 9, 13, 16])
    strong = rng.randrange(1, 5)
    perm = list(range(E))
    rng.shuffle(perm)
    row_map = [-1] * E
    bank_map = [-1] * E
    for j, e in enumerate(perm[:rng.randrange(0, 400)]):
        row_map[e] = 128 + j
    for j, e in enumerate(perm[400:400 + rng.randrange(0, 450)]):
        bank_map[e] = j
    pool = rng.choice([20, 40, 120, E])
    ids = [rng.sample(range(pool), K) for _ in range(T)]
    if trial % 7 == 3:
        ids[0][5] = -1
    w = [[rng.choice([0.125, 0.25, 0.375, 0.5, rng.random()]) for _ in range(K)] for _ in range(T)]
    S = 16 * (trial % 8)
    mode = trial % 3
    pad = None
    if trial % 2 and T > 1:
        pad = torch.zeros(T, dtype=torch.bool)
        pad[-1] = True

    def run(with_mm):
        kw = {}
        if mode:
            kw.update(score=torch.linspace(0, 1, E, dtype=torch.float32), stats=torch.zeros(4, dtype=torch.int32),
                      lam=0.97)
        if mode == 2:
            kw["pend"] = (torch.full((16, 16), -7, dtype=torch.int32), torch.full((16, 16), -7.0),
                          torch.zeros(1, dtype=torch.int32))
        mm = None
        if with_mm:
            mm = (torch.full((16, K), 99, dtype=torch.int64), torch.full((16, K), 9.5, dtype=torch.float32), pad)
        out, stage = unitk.plan(torch.tensor(ids, dtype=torch.int32), torch.tensor(w, dtype=torch.float32),
                                torch.tensor(row_map, dtype=torch.int32), torch.tensor(bank_map, dtype=torch.int32),
                                strong, S, resmax=16, mm=mm, **kw)
        return out, stage, kw, mm

    o0, s0, k0, _ = run(False)
    o1, s1, k1, mm = run(True)
    same = torch.equal(o0, o1) and torch.equal(s0, s1)
    for key in ("score", "stats"):
        if key in k0:
            same = same and torch.equal(k0[key], k1[key])
    if "pend" in k0:
        same = same and all(torch.equal(a, b) for a, b in zip(k0["pend"], k1["pend"]))
    bad_same += not same
    ti, tw, _ = mm
    padr = pad if pad is not None else torch.zeros(T, dtype=torch.bool)
    want_i = torch.where(padr[:, None], torch.full_like(o1, -1), o1).to(torch.int64)
    want_w = torch.where(padr[:, None], torch.zeros(T, K), torch.tensor(w, dtype=torch.float32))
    ok = torch.equal(ti[:T], want_i) and torch.equal(tw[:T].view(torch.int32), want_w.view(torch.int32)) and \
        bool((ti[T:] == 99).all()) and bool((tw[T:] == 9.5).all())
    bad_idx += not ok
    n += 1
check(f"with mm: row ids, stage list and residency inputs as without ({n} calls)", bad_same == 0, f"({bad_same} differ)")
check(f"the index half as vLLM's prep writes it (int64 ids, float32 weights, padding -1 / 0.0, rows >= T untouched; "
      f"{n} calls)", bad_idx == 0, f"({bad_idx} differ)")
print(f"UNITK MM CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
