"""Diagnostic: two stations in one process (as test_ls.py), one forward of LAYERS layers with CALLS calls per layer (B may
start B_DELAY_CYCLES late: A's receives then poll long before B's writes), then: which (layer, call) sums came out
wrong, the doorbells (value, ack) and the proxies' post counts, the delivery times (each chunk's ring on one station
against its first sight on the other, GPU timer), the timeline of the first wrong calls and where A's landing slots
stand after the run (a late write or none).
MODE threads (default): each station launches from its own thread, as two engines do. MODE one: one thread launches A's
whole forward, then B's (the harness before 12-10 13:00, a control): a stream holds about 1024 pending operations (256
exchanges), so the thread blocks in A's launches while A's receives wait for B's sends, which it has not launched yet.
   python3 -I probe_calls.py [ADDR] [LAYERS] [CALLS] [B_DELAY_CYCLES] [MODE]     (mounts as test_ls.py's)"""
import ctypes
import os
import struct
import sys
import threading
import time

os.environ.setdefault("K31_LS_TIMEOUT_MS", "300")         # a lost call costs 0.3 s, not 2
os.environ["K31_LS_STAMPS"] = "1"                                 # ring times and first sights per (layer, call)
os.environ["K31_LS_STAMP_MASK"] = "0"                             # (every forward: no latch)
sys.path.insert(0, "/engine")
sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

from k31_engine import lockstep  # noqa: E402

ADDR = sys.argv[1] if len(sys.argv) > 1 else __import__("rdmaaddr").here_addr()   # (this station's cable address)
NL = int(sys.argv[2]) if len(sys.argv) > 2 else 2
K = int(sys.argv[3]) if len(sys.argv) > 3 else 2
DELAY = int(sys.argv[4]) if len(sys.argv) > 4 else 0
MODE = sys.argv[5] if len(sys.argv) > 5 else "threads"
T = 5
dev = torch.device("cuda")
layers = list(range(1, 93))
box = {}


def make_b():
    box["B"] = lockstep.LockStep(layers, dev, role="B", peer=f"{ADDR}:18891", split=0.5, wire=0, nch=4, core=13)


th = threading.Thread(target=make_b)
th.start()
time.sleep(1.0)
A = lockstep.LockStep(layers, dev, role="A", peer=f"{ADDR}:18891", split=0.5, wire=0, nch=4, core=12)
th.join()
B = box["B"]
cu = ctypes.CDLL("libcuda.so.1")


def attr(a: int):
    v = ctypes.c_int(-1)
    r = cu.cuDeviceGetAttribute(ctypes.byref(v), a, torch.cuda.current_device())
    return v.value if r == 0 else f"error {r}"


print(f"GPUDirect RDMA: supported {attr(116)}, flush options {attr(117)} (bit 0 host flush, bit 1 memops), writes "
      f"ordering {attr(118)} (0 none: a kernel may need a flush to see a remote write's bytes in order; 100 in order "
      f"for this GPU's kernels; 200 for all devices)", flush=True)
A.start_serving()
B.start_serving()
g = torch.Generator(device=dev).manual_seed(3)
h = torch.randn((K * T, 7168), generator=g, device=dev).to(torch.bfloat16)
C = {w: [(torch.randn((K * T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in range(NL)] for w in "AB"}
sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
ST = {"A": (A, sA), "B": (B, sB)}
# a warm-up forward of one exchange per station, so that every kernel of the timed forward is loaded: CUDA loads a
# kernel at its first launch, and loading one can wait for all work on the GPU (the 12:15 probe: B's first sleep
# waited for A's receives, which waited for B: every receive of A timed out)
torch.cuda._sleep(1)
for who in "AB":
    ls, st = ST[who]
    with torch.cuda.stream(st):
        ls.step(T)
        ls.exchange(layers[0], C[who][0][:T], h[:T])
torch.cuda.synchronize()
print(f"warm-up: status A {A.status.tolist()} B {B.status.tolist()}", flush=True)
for ls in (A, B):
    ls.status.zero_()
    ls.stamps_s.zero_()
    ls.stamps_r.zero_()
torch.cuda.synchronize()


def bells(ls):
    out = []
    for c in range(ls.nch):
        v = (ctypes.c_uint64 * 8).from_address(ls.bells_h + c * ls.bell_stride)
        out.append((v[0], v[3]))                              # (value, ack)
    return out


postsA0, postsB0 = A.lnk.lk.duo_proxy_posts(A.proxy), B.lnk.lk.duo_proxy_posts(B.proxy)
print(f"before: bells A {bells(A)} B {bells(B)}; posts A {postsA0} B {postsB0}", flush=True)
outs = {"A": [], "B": []}
errs = []


def work(who):
    try:
        ls, st = ST[who]
        with torch.cuda.stream(st):
            if who == "B" and DELAY:
                torch.cuda._sleep(DELAY)
            ls.step(K * T)
            for i, L in enumerate(layers[:NL]):
                for k in range(K):
                    outs[who].append(ls.exchange(L, C[who][i][k * T:(k + 1) * T], h[k * T:(k + 1) * T], row0=k * T,
                                                 call=k))
    except Exception as ex:  # noqa: BLE001
        errs.append(ex)


t_run = time.time()
if MODE == "one":
    work("A")
    work("B")
else:
    ths = [threading.Thread(target=work, args=(w,)) for w in "AB"]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
if errs:
    raise errs[0]
torch.cuda.synchronize()
print(f"the forward ({MODE}: {'one thread launches A, then B' if MODE == 'one' else 'a thread per station'}, B "
      f"{DELAY} cycles late) took {time.time() - t_run:.2f} s", flush=True)
print(f"after: bells A {bells(A)} B {bells(B)}; posts A {A.lnk.lk.duo_proxy_posts(A.proxy) - postsA0} "
      f"B {B.lnk.lk.duo_proxy_posts(B.proxy) - postsB0} (expected {NL * K * A.nch} each)", flush=True)
print(f"status A {A.status.tolist()} B {B.status.tolist()}; counters A {int(A.seq)} B {int(B.seq)}", flush=True)
bad = []
for i in range(NL):
    for k in range(K):
        n = i * K + k
        ref = (C["A"][i][k * T:(k + 1) * T].float() + C["B"][i][k * T:(k + 1) * T].float()).to(torch.bfloat16)
        okA, okB = torch.equal(outs["A"][n], ref), torch.equal(outs["B"][n], ref)
        if not (okA and okB):
            bad.append((i, k, okA, okB))
print(f"(layer, call) pairs with a wrong sum: {len(bad)} of {NL * K}; first: {bad[:12]}", flush=True)
# the GPU global timer (both stations in this process, one GPU): each chunk's ring on the sender against its first
# sight on the receiver; the receiver's own ring of the same slot comes just before its receive starts polling, so
# (sender's ring - receiver's own ring) is how long the receiver had polled before the write was rung
sa, sb = A.stamps_s.cpu(), B.stamps_s.cpu()
ra, rb = A.stamps_r.cpu(), B.stamps_r.cpu()
for d, snd, own, seen in (("B to A", sb, sa, ra), ("A to B", sa, sb, rb)):
    lat, lead = [], []
    for i in range(NL):
        for k in range(K):
            slot = i * lockstep.CALLS + k
            for c in range(A.nch):
                if int(snd[slot, c]) and int(seen[slot, c]) and int(own[slot, c]):
                    lat.append((int(seen[slot, c]) - int(snd[slot, c])) / 1e3)
                    lead.append((int(snd[slot, c]) - int(own[slot, c])) / 1e3)
    if lat:
        lat.sort()
        early = [x for x in lead if x > 0]
        print(f"delivery {d}: {len(lat)} chunks seen; first sight after the ring p50 {lat[len(lat) // 2]:.1f} us, max "
              f"{lat[-1]:.1f} us; the receiver polled before the ring in {len(early)} (up to "
              f"{max(early, default=0.0):.0f} us, {sum(x > 1000 for x in early)} over 1 ms)", flush=True)
    else:
        print(f"delivery {d}: no chunk both rung and seen", flush=True)
nz = [int(v) for v in (sa[sa > 0].tolist() + sb[sb > 0].tolist())]
t0 = min(nz) if nz else 0
us = lambda v: f"{(int(v) - t0) / 1e3:.1f}" if int(v) else "never"  # noqa: E731
for i, k, okA, okB in bad[:6] + [(NL - 1, K - 1, True, True)]:
    slot = i * lockstep.CALLS + k
    print(f"  layer {i} call {k}: B rang chunks at {[us(v) for v in sb[slot, :A.nch]]}, A first saw them at "
          f"{[us(v) for v in ra[slot, :A.nch]]}; A rang at {[us(v) for v in sa[slot, :A.nch]]}, B saw at "
          f"{[us(v) for v in rb[slot, :A.nch]]}", flush=True)
# where A's landing stands now (after its receives gave up): did B's writes land late (this forward's step), or never?
if bad:
    host = torch.empty(A.region, dtype=torch.uint8)
    assert A.dk.duok_d2h(host.data_ptr(), A.arena + A.region, A.region) == 0
    raw = host.numpy().tobytes()
    xs = int(A.dk.duok_x_slot(T, 3584, A.nch, 0))
    pay = T * (3584 // A.nch) * 2
    landed = []
    for i, k, okA, okB in bad[:6]:
        base = (i * lockstep.CALLS + k) * A.per_layer
        vals = [struct.unpack_from("<Q", raw, base + c * xs + pay + 24)[0] for c in range(A.nch)]
        landed.append((i, k, [f"{v >> 8}/{v & 255}" for v in vals]))
    print(f"A's landing trailers now for the first wrong calls (step/tag; this forward is step {int(A.seq)}): "
          f"{landed}", flush=True)
