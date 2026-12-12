"""Do a profiler's start and a kernel that waits for tens of milliseconds get along? The lockstep's two crashes (12-11, L15c and L15e) came
0.4 s after both stations' profilers started, in the station whose GPU waited in k_vsx_wait for the other's message (the other's
host was frozen for 20 - 35 ms by its profiler). Here, on one GB300: a captured graph of small kernels per step, a one-thread
kernel that spins until a host thread writes its number (after 0.2 ms, or 35 ms in one step of eight), ten small Triton kernels behind it that index by
int64 values (as the sampler's), twelve threads that upload records; the torch profiler on for CYCLES x SEC seconds. A crash says it is the
profiler and the waiting kernel alone. And canaries: device and pinned host memory allocated while the profiler runs, with a pattern in
it: what changes there was written by something else.   python3 tests/test_spin_prof.py      [CYCLES=8 SEC=1.5 PROF=1 LONG=35]"""
import ctypes
import os
import sys
import threading
import time
from collections import deque

import torch
import triton
import triton.language as tl
from torch.profiler import ProfilerActivity, profile

CYCLES, SEC, PROF, LONG = int(os.environ.get("CYCLES", 8)), float(os.environ.get("SEC", 1.5)), os.environ.get("PROF", "1") == "1", \
    float(os.environ.get("LONG", 35)) / 1e3
so = ctypes.CDLL(os.environ.get("SPIN_LIB", "/out/libspin.so"))
so.spin_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]
so.canary_new.restype, so.canary_new.argtypes = ctypes.c_void_p, [ctypes.c_uint64]
so.canary_free.argtypes = [ctypes.c_void_p]
so.canary_look.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_ulonglong)]
CB = 4 << 20
dev = torch.device("cuda:0")


@triton.jit
def sampler_like(idx_ptr, cu_ptr, tab_ptr, out_ptr):
    r = tl.load(idx_ptr).to(tl.int64)
    a = tl.load(cu_ptr)
    b = tl.load(cu_ptr + 1)
    s = 0.0
    for i in range(a, b):
        s += tl.load(tab_ptr + r * 1000 + i)
    tl.store(out_ptr, s)


small = [torch.zeros(4096, device=dev) for _ in range(8)]
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    for k in range(2400):
        small[k % 8].add_(1)
tab, out, ok = torch.ones(100000, device=dev), torch.zeros(1, device=dev), torch.zeros(1, dtype=torch.int32, device=dev)
flag = torch.zeros(8, dtype=torch.int64, pin_memory=True)
main, side = torch.cuda.current_stream(), torch.cuda.Stream()
stop = [False]
todo: deque = deque()


def release():
    """The peer: step n's message arrives after its delay."""
    while not stop[0]:
        if todo:
            n, t = todo[0]
            if time.perf_counter() >= t:
                todo.popleft()
                flag[0] = n
            else:
                time.sleep(2e-5)
        else:
            time.sleep(2e-5)


def loader():
    s = torch.cuda.Stream()
    src = torch.empty(9 << 20, dtype=torch.uint8, pin_memory=True)
    dst = torch.empty(9 << 20, dtype=torch.uint8, device=dev)
    while not stop[0]:
        with torch.cuda.stream(s):
            dst.copy_(src, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
        ev.synchronize()
        time.sleep(0.004)


for f in [release] + [loader] * 12:
    threading.Thread(target=f, daemon=True).start()
flight: deque = deque()
n = 0


def step():
    global n
    n += 1
    g.replay()
    with torch.cuda.stream(side):                      # (the step's small tensors from a side stream, as a moved preparation's)
        idx = torch.full((1,), 1, dtype=torch.int64, device=dev)
        cu = torch.tensor([0, 5], dtype=torch.int32).pin_memory().to(dev, non_blocking=True)
    main.wait_stream(side)
    todo.append((n, time.perf_counter() + (LONG if n % 8 == 0 else 2e-4) + 0.015))
    rc = so.spin_launch(main.cuda_stream, flag.data_ptr(), n, 2_000_000_000, ok.data_ptr())
    assert rc == 0, rc
    for _ in range(10):
        sampler_like[(1,)](idx, cu, tab, out, num_warps=1)
    ev = torch.cuda.Event(blocking=True)
    ev.record()
    flight.append((ev, idx, cu))
    if len(flight) >= 2:
        flight.popleft()[0].synchronize()


for _ in range(20):
    step()
torch.cuda.synchronize()
nbad = 0
for c in range(CYCLES):
    if PROF:
        p = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        p.start()
    t0, k, worst = time.time(), 0, 0.0
    can, pins, small_ = [], [], []
    while time.time() - t0 < SEC:
        t = time.time()
        step()
        worst = max(worst, time.time() - t)
        k += 1
        if k % 6 == 0 and len(can) < 40:
            can.append(so.canary_new(CB))
            pins.append(torch.full((CB // 8,), 0x5AA5C33C0FF0A55A, dtype=torch.int64, pin_memory=True))
        with torch.cuda.stream(side):
            small_.append(torch.full((8,), 7, dtype=torch.int64, device=dev))
    if PROF:
        p.stop()
        del p
    torch.cuda.synchronize()
    res = (ctypes.c_ulonglong * 15)()
    bad = []
    for q in can:
        assert so.canary_look(q, CB, res) == 0
        if res[0]:
            bad.append(f"device, {res[0]} values: " + " ".join(f"{res[1 + i]:x}@{res[8 + i]:x}" for i in range(min(7, int(res[0])))))
    for q in pins:
        w = (q != 0x5AA5C33C0FF0A55A).nonzero().view(-1)
        if w.numel():
            bad.append(f"host, {w.numel()} values: " + " ".join(f"{int(q[i]) & (1 << 64) - 1:x}@{int(i) * 8:x}" for i in w[:7]))
    sm = torch.stack(small_)
    w = (sm != 7).nonzero()
    if w.numel():
        bad.append(f"small tensors, {w.shape[0]} values: " + " ".join(f"{int(sm[i, j]) & (1 << 64) - 1:x}" for i, j in w[:7].tolist()))
    nbad += len(bad)
    print(f"cycle {c}: {k} steps, the longest {1e3 * worst:.0f} ms; waits given up {int(1 - ok[0])}; {len(can)} canaries, "
          f"{'none changed' if not bad else 'CHANGED: ' + '; '.join(bad[:3])}", flush=True)
    for q in can:
        so.canary_free(q)
print(f"SPIN PROF: no fault, {nbad} canaries changed", flush=True)
stop[0] = True
os._exit(0)
