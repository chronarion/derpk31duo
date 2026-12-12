"""CPU check of K31_SCORE_INT (unitk.plan's integer pending weights with `psrc`, unitk.commit's integer path; round 9's
replicated residency plan), Triton's interpreter on CPU tensors, against owner.score_step (the numpy reference):
  1. plan(): with psrc (the ids before the lockstep's mask), the pending buffer holds every pick's id, the peer's
     included, and q^2 = min(floor(w x 2^16), 2^18)^2 as int64; the call's own plan (rows) is the same as without psrc;
  2. commit(): the int64 scores = owner.score_step's (decay (score x c[A]) >> 16, then + q^2 per accepted pick), exactly,
     over 40 random steps with 1-4 requests, rows past each request's accepted count, cut picks, weights above 1;
  3. a permutation of the accepted rows gives the same scores (integer adds commute), and the credit counter is the
     float path's.
  python3 tests/test_score_int_cpu.py      (in the image, no GPU)                     ("SCORE INT CPU: ALL PASS")"""
import os
import sys

os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import triton.language as tl  # noqa: E402

# PDL's instructions have no interpreter form (without the launch attribute they are no-ops on the GPU too)
tl.extra.cuda.gdc_wait = lambda *a, **k: None
tl.extra.cuda.gdc_launch_dependents = lambda *a, **k: None
from k31_engine import owner as O  # noqa: E402
from k31_engine import unitk  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


g = torch.Generator().manual_seed(31)
R, K = 16, 16

# 1. plan() fills the pending buffer from psrc, with integer weights
T = 6
ids_full = torch.randint(0, 896, (T, K), generator=g, dtype=torch.int32)
w = torch.rand((T, K), generator=g) * 1.2                          # (some weights above 1)
w[0, 0] = 5.0                                                      # (one above the clamp: q = 2^18)
mine = torch.rand(896, generator=g) < 0.5
masked = torch.where(mine[ids_full.long()], ids_full, torch.full_like(ids_full, -1))
row_map = torch.where(torch.rand(896, generator=g) < 0.3, torch.arange(896, dtype=torch.int32),
                      torch.full((896,), -1, dtype=torch.int32))
bank_map = torch.arange(896, dtype=torch.int32)
score = torch.zeros(896, dtype=torch.int64)
stats = torch.zeros(6, dtype=torch.int32)
pid = torch.full((R, K), -1, dtype=torch.int32)
pw = torch.zeros((R, K), dtype=torch.int64)
pt = torch.zeros(1, dtype=torch.int32)
out_a, stage_a = unitk.plan(masked.clone(), w.clone(), row_map, bank_map, 3, 4000, score=score, stats=stats,
                            pend=(pid, pw, pt), psrc=ids_full.clone())
pid_b = torch.full((R, K), -1, dtype=torch.int32)
pw_b = torch.zeros((R, K), dtype=torch.float32)
out_b, stage_b = unitk.plan(masked.clone(), w.clone(), row_map, bank_map, 3, 4000, score=torch.zeros(896),
                            stats=torch.zeros(6, dtype=torch.int32), pend=(pid_b, pw_b, torch.zeros(1, dtype=torch.int32)))
q = torch.from_numpy(O.q_weights(w.numpy()))
check("plan(psrc): the pending ids are every pick's (the peer's included)", torch.equal(pid[:T], ids_full))
check("plan(psrc): the pending weights are min(floor(w x 2^16), 2^18)^2 as int64", torch.equal(pw[:T], q * q),
      f"(the clamped pick: {int(pw[0, 0])} = 2^36: {int(pw[0, 0]) == 1 << 36})")
check("plan(psrc): the call's rows and stage list are the plan's without psrc", torch.equal(out_a, out_b) and
      torch.equal(stage_a, stage_b))
check("plan(psrc): the pending row count", int(pt) == T)

# 2. commit() = owner.score_step over random steps
L = 3
rng = np.random.default_rng(5)
sc_k = torch.zeros((L, 896), dtype=torch.int64)
sc_r = np.zeros((L, 896), dtype=np.int64)
acc_k = torch.zeros(1, dtype=torch.int64)
acc_f = torch.zeros(1, dtype=torch.int64)
table = O.decay_table(R)
ok_all, n_steps, first_bad = True, 40, ""
for s in range(n_steps):
    nreq = int(rng.integers(1, 5))
    rows = rng.integers(1, 5, size=nreq)
    while rows.sum() > R:
        rows = rows - (rows > 1)
    qsl = np.concatenate([[0], np.cumsum(rows)]).astype(np.int32)
    ns = np.array([int(rng.integers(0, r + 1)) for r in rows], dtype=np.int32)
    Tn = int(qsl[-1])
    ids = rng.integers(0, 896, size=(L, Tn, K)).astype(np.int32)
    ids[rng.random((L, Tn, K)) < 0.05] = -1                      # cut picks
    ww = (rng.random((L, Tn, K)) * 1.1).astype(np.float32)
    pidL = torch.full((L, R, K), -1, dtype=torch.int32)
    pwL = torch.zeros((L, R, K), dtype=torch.int64)
    qq = O.q_weights(ww)
    pidL[:, :Tn] = torch.from_numpy(ids)
    pwL[:, :Tn] = torch.from_numpy(np.where(ids >= 0, qq * qq, 0))
    ptL = torch.full((L,), Tn, dtype=torch.int32)
    unitk.commit(sc_k, pidL, pwL, ptL, torch.from_numpy(qsl), torch.from_numpy(ns), nreq, 2 ** (-1 / 32), acc_k)
    # the reference: accepted rows are row t of request r with t - qsl[r] < ns[r]
    acc_rows = np.zeros(Tn, dtype=bool)
    for r in range(nreq):
        acc_rows[qsl[r]:qsl[r] + ns[r]] = True
    A = int(ns.sum())
    O.score_step(sc_r, np.where(acc_rows[None, :, None], ids, -1), ww, A, table)
    if not np.array_equal(sc_k.numpy(), sc_r):
        ok_all = False
        first_bad = first_bad or f"step {s}: {int(np.abs(sc_k.numpy() - sc_r).max())} off"
    pf = torch.zeros((L, R, K), dtype=torch.float32)
    unitk.commit(torch.zeros((L, 896)), pidL.clone(), pf, torch.full((L,), Tn, dtype=torch.int32),
                 torch.from_numpy(qsl), torch.from_numpy(ns), nreq, 2 ** (-1 / 32), acc_f)
check(f"commit(): the int64 scores = owner.score_step's, exactly, over {n_steps} steps", ok_all, first_bad)
check("commit(): the credit counter (accepted tokens) is the float path's", int(acc_k) == int(acc_f),
      f"({int(acc_k)} / {int(acc_f)})")
print(f"  largest score after {n_steps} steps: 2^{np.log2(max(1, int(sc_r.max()))):.1f}", flush=True)

# 3. a permutation of the accepted rows: the same scores
sc1 = torch.zeros((1, 896), dtype=torch.int64)
sc2 = torch.zeros((1, 896), dtype=torch.int64)
ids = torch.randint(0, 64, (1, 12, K), generator=g, dtype=torch.int32)    # (many repeats)
qq = torch.from_numpy(O.q_weights(torch.rand((1, 12, K), generator=g).numpy()))
pw1 = torch.zeros((1, R, K), dtype=torch.int64)
pid1 = torch.full((1, R, K), -1, dtype=torch.int32)
pid1[:, :12], pw1[:, :12] = ids, qq * qq
perm = torch.randperm(12, generator=g)
pid2, pw2 = pid1.clone(), pw1.clone()
pid2[:, :12], pw2[:, :12] = pid1[:, :12][:, perm], pw1[:, :12][:, perm]
qsl = torch.tensor([0, 12], dtype=torch.int32)
ns = torch.tensor([12], dtype=torch.int32)
unitk.commit(sc1, pid1, pw1, torch.tensor([12], dtype=torch.int32), qsl, ns, 1, 0.98, torch.zeros(1, dtype=torch.int64))
unitk.commit(sc2, pid2, pw2, torch.tensor([12], dtype=torch.int32), qsl, ns, 1, 0.98, torch.zeros(1, dtype=torch.int64))
check("the accepted rows in another order: the same scores", torch.equal(sc1, sc2))
print("SCORE INT CPU: " + ("ALL PASS" if not fails else f"FAIL {fails}"), flush=True)
sys.exit(1 if fails else 0)
