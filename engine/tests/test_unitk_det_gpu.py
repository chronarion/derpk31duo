"""Which of unitk.plan's outputs vary from run to run, and why (X0's rerun, 12-10: "VARIES plan+mm T5 (rows, stage,
score, counters, index half)" on both GB300s, 16-21 of 50 runs; plan without mm 0 of 50). On the GPU, the same inputs
as duo/test_c1.py's op (T 5, every expert picked by two rows, so the residency score's float atomics meet), REPS runs
each, a digest per field against the first run:
  plan          (rows, stage, score, counters), as test_c1's plan op
  plan+mm       the same with MegaMoE's index half (K31_NOPREP_UNITK)
  plan+mm ACC   the served form (K31_ACCEPTED: the picks go to the pending buffer, no score atomics in unitk)
  commit        unitk.commit: the accepted rows' squared weights into the score (served; float atomics again)
  commit DET    unitk.commit with K31_SCORE_DET's per-expert in-program sum (one add per distinct expert): 0 of REPS
  commit INT    K31_SCORE_INT (round 9): plan(psrc) into int64 pending weights, the integer commit: 0 of REPS, and
                equal to owner.score_step (the numpy reference) once
Expected from the code: only the score varies (float atomic adds in arrival order, 8 warps, one program); rows, stage
and the index half are plain stores of values computed without atomics; the counters are integer atomics.
   python3 tests/test_unitk_det_gpu.py      (in the image, a GB300)"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import unitk  # noqa: E402

REPS = int(os.environ.get("REPS", "50"))
dev = torch.device("cuda")
T, E = 5, 896
g = torch.Generator().manual_seed(50)
ids0 = torch.randint(0, E, (T, 16), generator=g, dtype=torch.int32)
ids0[:, 8:] = ids0[:, :8].flip(0)                          # experts picked by several rows (the score's atomics)
w0 = torch.rand((T, 16), generator=g)
row_map = torch.full((E,), -1, dtype=torch.int32)
row_map[torch.randperm(E, generator=g)[:120]] = torch.arange(120, dtype=torch.int32)
bank_map = torch.full((E,), -1, dtype=torch.int32)
bank_map[torch.randperm(E, generator=g)[:500]] = torch.arange(500, dtype=torch.int32)
score0 = torch.rand((E,), generator=g)
ids0, w0, row_map, bank_map, score0 = (t.to(dev) for t in (ids0, w0, row_map, bank_map, score0))


def dg(t):
    return hashlib.md5(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:12]


def plan(mm=False, acc=False):
    sc, stt = score0.clone(), torch.zeros(6, dtype=torch.int32, device=dev)
    ti = torch.zeros(16, 16, dtype=torch.int64, device=dev)
    tw = torch.zeros(16, 16, dtype=torch.float32, device=dev)
    pend = None
    if acc:
        pend = (torch.full((16, 16), -1, dtype=torch.int32, device=dev), torch.zeros(16, 16, device=dev),
                torch.zeros(1, dtype=torch.int32, device=dev))
    kw = {"mm": (ti, tw, None)} if mm else {}                # (mm: duo-fc's planner only)
    rows, stage = unitk.plan(ids0, w0, row_map, bank_map, 4, 120, score=sc, lam=0.98, stats=stt, pend=pend, **kw)
    out = {"rows": rows, "stage": stage, "score": sc, "counters": stt}
    if mm:
        out["index half"] = torch.cat([ti.view(torch.int32).flatten(), tw.view(torch.int32).flatten()])
    if acc:
        out["pending"] = torch.cat([pend[0].flatten(), pend[1].view(torch.int32).flatten(), pend[2]])
    return out


def commit_once(det=False):
    L, R = 2, 16
    sc = score0.repeat(L, 1).contiguous()
    pid = torch.full((L, R, 16), -1, dtype=torch.int32, device=dev)
    pw = torch.zeros((L, R, 16), device=dev)
    pid[:, :T] = ids0
    pw[:, :T] = w0 * w0
    pt = torch.full((L,), T, dtype=torch.int32, device=dev)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=dev)
    ns = torch.tensor([T], dtype=torch.int32, device=dev)
    accn = torch.zeros(1, dtype=torch.int64, device=dev)
    unitk.commit(sc, pid, pw, pt, qsl, ns, 1, 0.98, accn, det=det)
    return {"score": sc, "credit": accn}


def commit_int_once():
    """K31_SCORE_INT (round 9): int64 scores and q^2 pending weights from plan(psrc=...), then the integer commit."""
    L, R = 2, 16
    sc = torch.zeros((L, E), dtype=torch.int64, device=dev)
    pid = torch.full((L, R, 16), -1, dtype=torch.int32, device=dev)
    pw = torch.zeros((L, R, 16), dtype=torch.int64, device=dev)
    pt = torch.zeros((L,), dtype=torch.int32, device=dev)
    masked = torch.where(ids0 % 2 == 0, ids0, torch.full_like(ids0, -1))      # (a station's own picks)
    for j in range(L):
        unitk.plan(masked, w0, row_map, bank_map, 4, 120, score=sc[j], lam=0.98,
                   stats=torch.zeros(6, dtype=torch.int32, device=dev), pend=(pid[j], pw[j], pt[j:j + 1]), psrc=ids0)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=dev)
    ns = torch.tensor([T], dtype=torch.int32, device=dev)
    accn = torch.zeros(1, dtype=torch.int64, device=dev)
    unitk.commit(sc, pid, pw, pt, qsl, ns, 1, 0.98, accn)
    return {"score": sc, "credit": accn, "pending ids": pid}


fails = []
# the integer commit against owner.score_step (the numpy reference), once
try:
    import numpy as np
    from k31_engine import owner as _ow
    got = commit_int_once()["score"].cpu().numpy()
    ref = np.zeros((2, E), dtype=np.int64)
    _ow.score_step(ref, np.broadcast_to(ids0.cpu().numpy()[None], (2, T, 16)), np.broadcast_to(
        w0.cpu().numpy()[None], (2, T, 16)), T, _ow.decay_table(16))
    same = bool(np.array_equal(got, ref))
    print(f"UDET commit INT against owner.score_step: {'equal' if same else 'DIFFERENT'}", flush=True)
    if not same:
        fails.append("commit INT reference")
except Exception as e:                                     # noqa: BLE001
    print(f"UDET commit INT reference: {type(e).__name__}: {str(e)[:200]}", flush=True)
    fails.append("commit INT reference")
import inspect  # noqa: E402
HAS_MM = "mm" in inspect.signature(unitk.plan).parameters          # (K31_NOPREP_UNITK's index half: duo-fc only)
cases = [("plan", lambda: plan())]
if HAS_MM:
    cases += [("plan+mm", lambda: plan(mm=True)), ("plan+mm ACC", lambda: plan(mm=True, acc=True))]
cases += [("commit", commit_once), ("commit DET", lambda: commit_once(det=True)), ("commit INT", commit_int_once)]
for name, fn in cases:
    try:
        ref = {k: dg(v) for k, v in fn().items()}
    except Exception as e:                                 # noqa: BLE001
        print(f"UDET {name}: {type(e).__name__}: {str(e)[:160]}", flush=True)
        fails.append(name)
        continue
    diff = {k: 0 for k in ref}
    for _ in range(REPS):
        torch.cuda.synchronize()
        cur = {k: dg(v) for k, v in fn().items()}
        for k in ref:
            diff[k] += cur[k] != ref[k]
    print(f"UDET {name:12s}: " + ", ".join(f"{k} {n} of {REPS}" for k, n in diff.items()), flush=True)
print("UDET: DONE", flush=True)
sys.exit(1 if fails else 0)
