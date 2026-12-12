"""K31_CRUMBS (crumbs.py) on a GPU: Triton kernels and a graph on two streams, then one that loads through a wild address (it kills this
process's CUDA context on purpose; its Xid line in the kernel log is meant): the report must name it.   python3 tests/test_crumbs.py"""
import os
import sys
import time
import types
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from k31_engine import crumbs  # noqa: E402


@triton.jit
def good_kernel(p, n, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(p + o, tl.load(p + o, mask=o < n) + 1, mask=o < n)


@triton.jit
def bad_kernel(p, idx, out):
    i = tl.load(idx)
    tl.store(out, tl.load(p + i))


dev = torch.device("cuda:0")
x, y, out = (torch.zeros(1 << 20, device=dev) for _ in range(3))
idx = torch.tensor([0x3f803f803f803f80], dtype=torch.int64, device=dev)
good_kernel[(1024,)](x, x.numel(), B=1024)
bad_kernel[(1,)](x, torch.zeros(1, dtype=torch.int64, device=dev), out)     # (compiled; a right index)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    y.add_(1)
torch.cuda.synchronize()
crumbs.install()
side = torch.cuda.Stream()


def step():
    good_kernel[(1024,)](x, x.numel(), B=1024)
    g.replay()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        good_kernel[(1024,)](y, y.numel(), B=1024)


for k in range(200):
    step()
torch.cuda.synchronize()
r = crumbs.report()
ok1 = sum("nothing behind it" in line for line in r) == 2 and crumbs._S["bad"] == 0
print(f"{'PASS' if ok1 else 'FAIL'} 200 steps on two streams: every number arrived: {r}", flush=True)
t0 = time.perf_counter()
for k in range(1000):
    crumbs.mark("x")
t1 = time.perf_counter()
torch.cuda.synchronize()
print(f"a mark: {1e3 * (t1 - t0):.2f} us of the host's, {1e3 * (time.perf_counter() - t0):.2f} us in all", flush=True)
kept = deque(maxlen=3)
for k in range(1, 9):
    with torch.cuda.stream(side):
        b = types.SimpleNamespace(idx_mapping=torch.tensor([k], device=dev), cu_num_logits=torch.tensor([0, 5], dtype=torch.int32, device=dev),
                                  expanded_idx_mapping=torch.full((5,), k, dtype=torch.int64, device=dev),
                                  expanded_local_pos=torch.arange(5, dtype=torch.int32, device=dev))
    kept.append((b, None))
    if k == 7:
        kept[0][0].expanded_idx_mapping[3] = 77
        side.wait_stream(torch.cuda.current_stream())
    crumbs.guard(kept, side)
torch.cuda.synchronize()
ok3 = int(crumbs._G["total"]) == 1 and 77 in crumbs._G["seen"].tolist()
print(f"{'PASS' if ok3 else 'FAIL'} a kept batch's changed value is counted: {int(crumbs._G['total'])}, {crumbs._G['seen'][:13].tolist()}", flush=True)
step()
with torch.cuda.stream(side):
    bad_kernel[(1,)](x, idx, out)
for k in range(3):
    step()
try:
    torch.cuda.synchronize()
    print("FAIL the bad kernel did not fail", flush=True)
except Exception as e:                                   # noqa: BLE001
    r = crumbs.report()
    for line in r:
        print("   ", line, flush=True)
    ok2 = any("behind it: #" in line and line.split("behind it: #")[1].split(" ", 1)[1].split(",")[0].endswith("bad_kernel") for line in r)
    print(f"{'PASS' if ok2 else 'FAIL'} the report names the kernel that failed ({str(e)[:60]!r})", flush=True)
    print("CRUMBS: " + ("ALL PASS" if ok1 and ok2 and ok3 else "FAIL"), flush=True)
os._exit(0)
