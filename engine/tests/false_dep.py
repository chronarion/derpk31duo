"""Does a stream's copy (or kernel) wait for another stream's, which itself waits for a kernel of its own stream? The
streams share the GPU's work queues (8 for launches and 8 for copies unless CUDA_DEVICE_MAX_CONNECTIONS and
CUDA_DEVICE_MAX_COPY_CONNECTIONS say otherwise), and a queue runs its entries in the order they were submitted. In S4's
trace the drafter's small uploads (main stream) started right after the residency's map uploads (another stream), which
waited for that stream's merges: 1.4 ms late, in half of the steps with a burst of promotions.

Each trial: stream X gets a kernel of 1 ms and behind it work that so has to wait (an upload, a download, a kernel);
then stream M gets one small piece of work of its own. Late: M's took over 0.5 ms. Printed per pair of kinds: the late
share, over fixed and random pairs of streams.
   python3 -I false_dep.py LIB      (environment as given; about 10 s)"""
import ctypes
import os
import random
import sys
import time

import torch

lib = ctypes.CDLL(sys.argv[1])
P = ctypes.c_void_p
lib.fd_spin.argtypes = [P, ctypes.c_longlong, P]
lib.fd_h2d.argtypes = lib.fd_d2h.argtypes = [P, P, P, ctypes.c_size_t]
N = int(os.environ.get("N", "40"))                            # streams besides the default one
R = int(os.environ.get("R", "60"))                            # trials per case
BUSY = int(os.environ.get("BUSY", "0"))                       # us of M's own kernel ahead of its work
COUNTS = [int(v) for v in os.environ.get("COUNTS", "1,2,3,4,8,12,16,24,40").split(",") if int(v) <= N]
dev = torch.device("cuda:0")
torch.zeros(1, device=dev)
S = [torch.cuda.Stream(dev) for _ in range(N)]
main = torch.cuda.default_stream(dev)
out = torch.zeros(1024, dtype=torch.int32, device=dev)
small_h = [torch.zeros(4096, dtype=torch.uint8, pin_memory=True) for _ in range(N + 1)]
small_d = [torch.zeros(4096, dtype=torch.uint8, device=dev) for _ in range(N + 1)]
big_h = [torch.zeros(9_300_000, dtype=torch.uint8, pin_memory=True) for _ in range(N + 1)]
big_d = [torch.zeros(9_300_000, dtype=torch.uint8, device=dev) for _ in range(N + 1)]


def spin(s, us):
    assert lib.fd_spin(s.cuda_stream, int(us * 1000), out.data_ptr()) == 0


def h2d(s, i, big=False):
    d, h = (big_d, big_h) if big else (small_d, small_h)
    assert lib.fd_h2d(s.cuda_stream, d[i].data_ptr(), h[i].data_ptr(), d[i].numel()) == 0


def d2h(s, i, big=False):
    d, h = (big_d, big_h) if big else (small_d, small_h)
    assert lib.fd_d2h(s.cuda_stream, h[i].data_ptr(), d[i].data_ptr(), d[i].numel()) == 0


WORK = {"h2d": lambda s, i: h2d(s, i), "H2D 9 MB": lambda s, i: h2d(s, i, True), "d2h": lambda s, i: d2h(s, i),
        "D2H 9 MB": lambda s, i: d2h(s, i, True), "kernel": lambda s, i: spin(s, 1)}


def trial(X, M, xs, m, hold=1000):
    """us from M's launch to its end, as the host sees it; X's work behind a kernel of `hold` us. BUSY=us: M's work has
    a kernel of its own stream of that long ahead of it (as a step's always has), and X's is three pieces with kernels
    between them (as the residency's map writes)."""
    torch.cuda.synchronize()
    for x, kind in xs:
        spin(S[x], hold)
        for _ in range(3 if BUSY else 1):
            WORK[kind](S[x], x)
            if BUSY:
                spin(S[x], 1)
    ev = torch.cuda.Event()
    t0 = time.perf_counter()
    if BUSY:
        spin(M, BUSY)
    WORK[m](M, N)
    if BUSY:
        spin(M, 1)
    ev.record(M)
    while not ev.query():
        if time.perf_counter() - t0 > 0.02:
            break
    return 1e6 * (time.perf_counter() - t0)


rnd = random.Random(1)
for i, s in enumerate(S):                                     # every stream has done every kind once
    for k in WORK:
        WORK[k](s, i)
for k in WORK:
    WORK[k](main, N)
torch.cuda.synchronize()
env = {k: v for k, v in os.environ.items() if "CONNECTIONS" in k}
print("connections:", env or "default", f"busy {BUSY} us" if BUSY else "", flush=True)
for m in ("h2d", "d2h", "kernel"):
    print(f"  M = {m} on the default stream; nothing else: "
          f"{sorted(trial(0, main, [], m) for _ in range(9))[4]:.0f} us", flush=True)
    for kind in ("h2d", "H2D 9 MB", "d2h", "D2H 9 MB", "kernel"):
        row = []
        for nx in COUNTS:
            late = sum(trial(None, main, [(x, kind) for x in rnd.sample(range(N), nx)], m) > 500 for _ in range(R))
            row.append(f"{nx}: {100 * late / R:.0f}%")
        fixed = sum(trial(None, main, [(3, kind)], m) > 500 for _ in range(R))
        pair = sum(trial(None, S[5], [(3, kind)], m) > 500 for _ in range(R))
        print(f"    late behind that many streams' waiting {kind:9s} " + "; ".join(row) +
              f"; always the same one: {100 * fixed / R:.0f}%; a pair of other streams {100 * pair / R:.0f}%", flush=True)
