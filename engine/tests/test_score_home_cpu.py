"""CPU check of hook._score_picks, no GPU: an eager MoE call's picks into the layer's residency scores, in the lockstep
(residency.PLAN on) and alone (HOME: resmode.set_mode sets residency.PLAN = False), with integer scores (K31_SCORE_INT,
as K31_RES_PLAN allocates them) and with float ones.
  1. int64 scores, the plan on and off: no error, and the same scores as unitk.score_add_int (window LC3: both engines
     stopped at their first eager call after leaving the lockstep, a float decay of int64 scores).
  2. float32 scores: decay by LAM ** T and w^2 added, as before.
  3. The ids before the owner mask (psrc) are the ones scored when given.
  python3 tests/test_score_home_cpu.py      (in the image: torch on CPU; /engine on sys.path)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import hook, residency, unitk  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class St:
    def __init__(self, dtype):
        self.score = torch.zeros(896, dtype=dtype)


g = torch.Generator().manual_seed(11)
T, K = 37, 16
ids = torch.randint(0, 896, (T, K), generator=g)
ids[3, 5] = -1                                           # a pick the router left out
w = torch.rand(T, K, generator=g)
valid = ids >= 0
picks = ids.long().clamp_min(0)
masked = torch.where(torch.rand(T, K, generator=g) < 0.5, ids, torch.full_like(ids, -1))   # another station's half

for plan in (True, False):
    residency.PLAN = plan
    st = St(torch.int64)
    st.score += 123456789                                # (scores from earlier steps)
    ref = st.score.clone()
    unitk.score_add_int(ref, ids, w, T)
    try:
        hook._score_picks(st, ids, w, T, picks, valid)
        err = None
    except Exception as ex:                              # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"
    check(f"int64 scores, plan {'on' if plan else 'off (HOME)'}: no error", err is None, err or "")
    check(f"int64 scores, plan {'on' if plan else 'off (HOME)'}: unitk's integer decay and q^2",
          err is None and torch.equal(st.score, ref) and st.score.dtype == torch.int64)
    st = St(torch.int64)
    ref = st.score.clone()
    unitk.score_add_int(ref, ids, w, T)
    hook._score_picks(st, masked, w, T, masked.long().clamp_min(0), masked >= 0, psrc=ids)
    check(f"int64 scores, plan {'on' if plan else 'off'}: the ids before the mask (psrc) are scored", torch.equal(st.score, ref))

    st = St(torch.float32)
    st.score += 0.5
    ref = st.score.clone() * (hook.LAM ** T)
    ref.index_add_(0, picks.reshape(-1), torch.where(valid, w.float() ** 2, 0.0).reshape(-1))
    hook._score_picks(st, ids, w, T, picks, valid)
    check(f"float32 scores, plan {'on' if plan else 'off'}: decay by LAM ** T, w^2 added", torch.allclose(st.score, ref, rtol=0, atol=0))

print("SCORE HOME CPU: " + ("ALL PASS" if not fails else f"FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
