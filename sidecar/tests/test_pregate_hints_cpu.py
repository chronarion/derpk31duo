"""test_pregate_lead.py's early hints (round 19 item 1's unit HINTU), CPU only: over 2,000 calls of 6 and of 8 experts,
recall 0.85, cap 12, from 252 records:
  1. every list has at most 12 slots and no slot twice;
  2. the share of a call's own slots that are in its early hint is 0.85 (+- 0.02);
  3. every other slot of a list is one the call does not use, and a list is 12 long when the call keeps fewer than 12;
  4. the same seed gives the same lists; recall 1.0 keeps every own slot, recall 0 none.
    python3 tests/test_pregate_hints_cpu.py      (in the image; no GPU)
Prints "PREGATE HINTS CPU: ALL PASS" or the failures."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pregate_lead import early_hints  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def own_lists(n, e, records, seed):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, 17), np.int32)
    for i in range(n):
        a[i, 0] = e
        a[i, 1:1 + e] = rng.permutation(records)[:e]
    return a


for e in (6, 8):
    own = own_lists(2000, e, 252, 10 + e)
    pre = early_hints(own, 252, 0.85, 12, seed=20 + e)
    lens = pre[:, 0]
    dup = sum(len(set(pre[i, 1:1 + lens[i]].tolist())) != lens[i] for i in range(len(pre)))
    check(f"1. {e} experts: at most 12 slots a list, none twice", int(lens.max()) <= 12 and dup == 0,
          f"(longest {int(lens.max())}, {dup} lists with a repeat)")
    kept = np.concatenate([np.isin(own[i, 1:1 + e], pre[i, 1:1 + lens[i]]) for i in range(len(own))])
    check(f"2. {e} experts: the share of own slots in the early hint", abs(kept.mean() - 0.85) <= 0.02,
          f"({kept.mean():.3f})")
    ok3 = all(lens[i] == 12 for i in range(len(pre)))
    check(f"3. {e} experts: lists filled to 12 with slots the call does not use", ok3)
    again = early_hints(own, 252, 0.85, 12, seed=20 + e)
    allk = early_hints(own, 252, 1.0, 12, seed=1)
    none = early_hints(own, 252, 0.0, 12, seed=1)
    k1 = np.concatenate([np.isin(own[i, 1:1 + e], allk[i, 1:1 + allk[i, 0]]) for i in range(len(own))])
    k0 = np.concatenate([np.isin(own[i, 1:1 + e], none[i, 1:1 + none[i, 0]]) for i in range(len(own))])
    check(f"4. {e} experts: the same seed, the same lists; recall 1 keeps all, recall 0 none",
          np.array_equal(again, pre) and bool(k1.all()) and not bool(k0.any()))
print("PREGATE HINTS CPU: " + ("ALL PASS" if not fails else "FAILED: " + "; ".join(fails)), flush=True)
sys.exit(1 if fails else 0)
