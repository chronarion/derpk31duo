"""K31_LEAN_ENDS on one GPU (docs/lean-ends.md): a state computed into a view of its output buffer, then copied onto itself, is one
graph node (the copy launches nothing); leanends.whole on made-up batches.
  python3 tests/test_leanends.py             (seconds; "LEAN ENDS: ALL PASS")"""
import os
import sys
import types
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from k31_engine import leanends as E  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def batch(n, scheduled, logits):
    cu, qsl = np.concatenate([[0], np.cumsum(logits)]), np.concatenate([[0], np.cumsum(scheduled)])
    return types.SimpleNamespace(num_reqs=n, cu_num_logits_np=cu, query_start_loc_np=qsl,
                                 logits_indices=torch.zeros(int(cu[-1])))


check("every row sampled", E.whole(batch(1, [5], [5])) and E.whole(batch(2, [5, 4], [5, 4])))
check("a prompt chunk among them", not E.whole(batch(2, [5, 900], [5, 1])) and not E.whole(batch(1, [64], [1])))
dev = torch.device("cuda:0")
bufs = [torch.zeros((40, 7168), dtype=torch.bfloat16, device=dev) for _ in range(5)]
mgr = types.SimpleNamespace(aux_hidden_states=bufs)
layers = [76, 80, 84, 88, 92]
a, b = (torch.randn(5, 7168, device=dev).to(torch.bfloat16) for _ in range(2))
check("no buffer outside a capture", E.buffer(mgr, layers, 75, a) is None)
G = torch.cuda.CUDAGraph()
with torch.cuda.graph(G):
    got = E.buffer(mgr, layers, 79, a)
    torch.add(a, b, out=got)
    none = E.buffer(mgr, layers, 80, a)
a.copy_(torch.randn_like(a))
G.replay()
torch.cuda.synchronize()
check("computed into its buffer by the graph", got is not None and none is None and
      torch.equal(bufs[1][:5], a + b) and not bool(bufs[1][5:].any()) and not bool(bufs[0].any()))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    H = torch.cuda.CUDAGraph()
    with torch.cuda.graph(H):
        bufs[1][:5] = got
check("a copy onto itself launches nothing (an empty graph)", any("empty" in str(x.message) for x in w), str([str(x.message)[:60] for x in w]))
print("LEAN ENDS: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
