"""CPU check of K31_SCORE_DET (unitk.commit(det=True); the requirement from 12-10's X0 rerun: residency scores that both
stations compute bit for bit), Triton's interpreter on CPU tensors: two layers' pending rows (experts picked by
several rows, cut picks, rows past the accepted count), and
  1. the deterministic commit's score = the decayed score + each expert's accepted squared weights (float32, to 1e-6
     relative), the same as the atomic commit's within rounding;
  2. the promotion credit (accepted tokens) is the atomic commit's;
  3. the deterministic commit repeats bit for bit (the GPU check, tests/test_unitk_det_gpu.py, runs it 50 times).
  python3 tests/test_score_det_cpu.py      (in the image, no GPU)"""
import os
import sys

os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from k31_engine import unitk  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


g = torch.Generator().manual_seed(9)
L, R, K, T = 2, 16, 16, 7
score0 = torch.rand((L, 896), generator=g)
pid = torch.full((L, R, K), -1, dtype=torch.int32)
pw = torch.zeros((L, R, K))
base = torch.randint(0, 896, (T, K), generator=g, dtype=torch.int32)
base[:, 8:] = base[:, :8].flip(0)                 # every expert picked by two rows
base[2, 3] = -1                                   # a cut pick
for j in range(L):
    pid[j, :T] = base
    pw[j, :T] = torch.rand((T, K), generator=g)
pw[pid < 0] = 0.0
pt = torch.full((L,), T, dtype=torch.int32)
qsl = torch.tensor([0, T], dtype=torch.int32)
ns = torch.tensor([T - 2], dtype=torch.int32)    # the last two rows not accepted
lam = 0.98


def run(det, pid_, pw_):
    sc = score0.clone()
    acc = torch.zeros(1, dtype=torch.int64)
    unitk.commit(sc, pid_.clone(), pw_.clone(), pt.clone(), qsl, ns, 1, lam, acc, det=det)
    return sc, acc


A = int(ns.sum())
ref = score0.numpy().astype(np.float32) * np.float32(2.0 ** (A * np.log2(lam)))
for j in range(L):
    for t in range(A):
        for k in range(K):
            e = int(pid[j, t, k])
            if e >= 0:
                ref[j, e] += np.float32(pw[j, t, k])
sd, ad = run(True, pid, pw)
sa, aa = run(False, pid, pw)
err_d = float(np.max(np.abs(sd.numpy() - ref) / np.maximum(np.abs(ref), 1e-6)))
err_a = float(np.max(np.abs(sa.numpy() - ref) / np.maximum(np.abs(ref), 1e-6)))
check("deterministic commit = decayed score + per-expert accepted w^2 (and = the atomic commit within rounding)",
      err_d < 1e-6 and err_a < 1e-6, f"(max rel err det {err_d:.1e}, atomic {err_a:.1e})")
check("promotion credit unchanged", int(ad) == int(aa) == A * L // L, f"({int(ad)} / {int(aa)}, accepted {A})")
perm = torch.randperm(A, generator=g)
pid2, pw2 = pid.clone(), pw.clone()
pid2[:, :A], pw2[:, :A] = pid[:, :A][:, perm], pw[:, :A][:, perm]
sd2, _ = run(True, pid2, pw2)
same = bool(torch.equal(sd.view(torch.int32), sd2.view(torch.int32)))
diff = float((sd - sd2).abs().max())
print(f"INFO the accepted rows permuted: {'bit-equal' if same else f'max diff {diff:.1e}'} (one add per expert; the "
      f"in-program sum runs in pick-slot order, so a permutation may round differently: determinism is the same bits "
      f"for the same inputs)", flush=True)
sd3, _ = run(True, pid, pw)
check("the deterministic commit repeats bit for bit", bool(torch.equal(sd.view(torch.int32), sd3.view(torch.int32))))
print(f"SCORE DET CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
