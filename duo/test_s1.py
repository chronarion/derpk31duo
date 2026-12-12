"""S1 (docs/release-routed-specs.md): the lockstep's receive and send kernels with a control byte in every message, and
with a station that stops sending. Both stations in one process on one GB300, as test_ls.py (B listens, A dials, through
the NIC); the receive's bound is 100 ms. For each way a layer's sum is received (sum: k_x_recv's chunks; up: the staged
up-projection after a send kernel; lean: the band finish sends; ahead: K31_LS_UP_AHEAD, the receive launched before its
station's own partial is complete):
  byte      each station's control byte is recorded for the peer, forward by forward; no owner-table mismatch counted
  silent    B leaves out its messages from layer 41 on: A's forward takes one bound (not 52), status [9] holds the
            forward's number, the give-up is counted once, and every layer of A's is bit for bit what a peer with zero
            partials gives; B's 40 layers are right and it waits for nothing; the next forward pairs again
then
  graphs    the same from a CUDA graph with B gone for the whole forward; paired again after B's counter is set
  grace     status [10] = 2,000 ms: a message half a second late is waited for; without it, A gives up
   python3 -I test_s1.py [ADDR] [T]          (mounts as ut.sh's: /duo, /duo-src, /engine)        ("S1: ALL PASS")
   python3 -I test_s1.py [ADDR] [T] timing   the time per layer only (runs on kernels without S1 too)  ("TIMING ...")"""
import os
import sys
import threading
import time
import types

TIMING = "timing" in sys.argv[1:]
argv = [a for a in sys.argv[1:] if a != "timing"]
os.environ["K31_LS_TIMEOUT_MS"] = "5000" if TIMING else "100"
os.environ["K31_LS_UPST"] = "1"
os.environ["K31_LS_LEAN"] = "1"
os.environ["K31_LS_DUMPS"] = "0"
sys.path.insert(0, "/engine")
sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

from k31_engine import band, lockstep, w8i  # noqa: E402

ADDR = argv[0] if argv else __import__("rdmaaddr").here_addr()   # (this station's cable address)
T = int(argv[1]) if len(argv) > 1 else 5
PORT = int(os.environ.get("PORT", "18893"))
LIB = os.environ.get("BAND_LIB", "/engine/band/librtxband_fused_j.so")
BOUND = float(os.environ["K31_LS_TIMEOUT_MS"])
SLACK = 150.0                                                # ms over the bound: 92 layers' launches and short polls
EPS = 1e-5
KINDS = ("sum", "up", "lean", "ahead")
dev = torch.device("cuda")
layers = list(range(1, 93))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


box = {}


def make_b():
    try:
        box["B"] = lockstep.LockStep(layers, dev, role="B", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4, core=13)
    except Exception as ex:                                  # noqa: BLE001
        box["err"] = ex


th = threading.Thread(target=make_b)
th.start()
time.sleep(1.0)
A = lockstep.LockStep(layers, dev, role="A", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4, core=12)
th.join()
if "err" in box:
    raise box["err"]
B = box["B"]
torch.cuda._sleep(1)                                         # (the sleep kernel loaded: test_ls.py's note)
torch.cuda.synchronize()
A.start_serving()
B.start_serving()


def fused():
    """band.Fused on an empty band state in device memory (test_lean.py): its finish adds no RTX rows."""
    seg = torch.zeros(64, dtype=torch.uint8, device=dev)
    st = torch.zeros(20, dtype=torch.int64, device=dev)
    fz = band.Fused(LIB, types.SimpleNamespace(seg=seg.data_ptr(), st=st, timeout_ns=1_000_000))
    fz._keep = seg
    return fz


g = torch.Generator(device=dev).manual_seed(9)
rnd = lambda *s: torch.randn(s, generator=g, device=dev)                                        # noqa: E731
h = rnd(T, 7168).to(torch.bfloat16)
CA = [(rnd(T, 3584) * 0.5).to(torch.bfloat16) for _ in layers]
CB = [(rnd(T, 3584) * 0.5).to(torch.bfloat16) for _ in layers]
MA = [rnd(T, 3584) * 0.1 for _ in layers]                    # the cut-mean sums the finish adds (float32)
MB = [rnd(T, 3584) * 0.1 for _ in layers]
Wup = w8i.I8W((rnd(7168, 3584) * 3584 ** -0.5).to(torch.bfloat16))
gn = (1 + 0.1 * rnd(3584)).to(torch.bfloat16)
shared = (rnd(T, 7168) * 0.3).to(torch.bfloat16)
ST = {"A": (A, torch.cuda.Stream(), fused()), "B": (B, torch.cuda.Stream(), fused())}


def layer(kind, ls, fz, L, c, m, spin=0):
    """one MoE layer's exchange; returns (its result, this station's partial as sent)"""
    if kind == "sum":
        return ls.exchange(L, c, h), c
    if kind == "up":
        return ls.exchange_up(L, c, h, shared, gn, Wup, EPS), c
    ls.cksum_early(L, h, row0=0, call=0)
    if spin:                                                 # MegaMoE's place: the finish never waits for the checksum
        torch.cuda._sleep(spin)
    r = ls.lean_send(L, 0, 0, T)
    if r is None:
        raise RuntimeError(f"layer {L}: lean_send declined")
    torch.cuda.current_stream().wait_event(r[1])
    out = c.clone()
    if kind == "ahead":                                      # (nothing between the two launches)
        fz.finish(out, msum=m, ls=r[0], ahead=True)
        return ls.exchange_lean(L, out, h, shared, gn, Wup, EPS, own_done=fz.gb.st.data_ptr() + 8 * 18), out
    fz.finish(out, msum=m, ls=r[0])
    return ls.exchange_lean(L, out, h, shared, gn, Wup, EPS), out


def forward(kind, pa=None, pb=None, until_b=92, late_b=None):
    """One forward of 92 layers on both stations, each from its own thread. pa / pb: the partials (default CA / CB).
    until_b: B's last layer (its others left out); late_b = (layer, seconds): B's pause before that layer's launch.
    Returns ({"A": results, "B": ...}, {"A": partials sent, ...}, A's milliseconds)."""
    outs, sent, ms, errs = {"A": [], "B": []}, {"A": [], "B": []}, {}, []
    parts = {"A": (pa or CA, MA), "B": (pb or CB, MB)}

    def work(who):
        ls, st, fz = ST[who]
        try:
            with torch.cuda.stream(st):
                t0 = time.time()
                ls.step(T)
                for L, c, m in zip(layers, *parts[who]):
                    if who == "B" and L > until_b:
                        break
                    if who == "B" and late_b and L == late_b[0]:
                        time.sleep(late_b[1])
                    o, s = layer(kind, ls, fz, L, c, m)
                    outs[who].append(o)
                    sent[who].append(s)
                st.synchronize()
                ms[who] = (time.time() - t0) * 1e3
        except Exception as ex:                              # noqa: BLE001
            errs.append(ex)
    ths = [threading.Thread(target=work, args=(w,)) for w in "AB"]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errs:
        raise errs[0]
    torch.cuda.synchronize()
    return outs, sent, ms["A"]


def reset():
    torch.cuda.synchronize()
    A.status.zero_()
    B.status.zero_()


def capture(kind, spin=0):
    """each station's 92 layers in a CUDA graph; returns (graphs, results)"""
    grs, bufs = {}, {}
    for who in "AB":
        ls, st, fz = ST[who]
        grs[who], bufs[who] = torch.cuda.CUDAGraph(), [torch.zeros_like(h if kind != "sum" else CA[0]) for _ in layers]
        C, M = (CA, MA) if who == "A" else (CB, MB)
        with torch.cuda.graph(grs[who], stream=st):
            for L, c, m, o in zip(layers, C, M, bufs[who]):
                o.copy_(layer(kind, ls, fz, L, c, m, spin=spin)[0])
    return grs, bufs


def replay(grs, who):
    ls, st, _ = ST[who]
    with torch.cuda.stream(st):
        ls.step(T)
        grs[who].replay()


if TIMING:
    res = []
    for kind in ("sum", "lean", "ahead"):
        grs, bufs = capture(kind, spin=0 if kind == "sum" else 20_000)
        ts = []
        for i in range(320):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            replay(grs, "A")
            replay(grs, "B")
            torch.cuda.synchronize()
            if i >= 20:
                ts.append((time.perf_counter() - t0) * 1e6 / 92)
        ts.sort()
        res.append(f"{kind} {ts[len(ts) // 2]:.3f}")
        same = all(torch.equal(a, b) for a, b in zip(bufs["A"], bufs["B"]))
        if not same:
            print(f"FAIL  {kind}: A != B", flush=True)
    print(f"TIMING us per layer, 92 layers from graphs, both stations on this GPU (p50 of 300): {', '.join(res)}; "
          f"status A {A.status[:5].tolist()} B {B.status[:5].tolist()}", flush=True)
    os._exit(0)

for kind in KINDS:                                           # every kernel loaded before anything is checked
    forward(kind)
for n, kind in enumerate(KINDS):
    reset()
    # the control byte: two forwards with different bytes; both are on record after the second
    a1, b1, a2, b2 = 0x2A + n, 0x91 + n, 0xC0 + n, 0x05 + n
    for a, b in ((a1, b1), (a2, b2)):
        A.set_ctl(a)
        B.set_ctl(b)
        torch.cuda.synchronize()
        outs, sent, _ = forward(kind)
    F = int(A.seq.item())
    got = (A.peer_byte(F - 1), B.peer_byte(F - 1), A.peer_byte(F), B.peer_byte(F))
    eq = all(torch.equal(a, b) for a, b in zip(outs["A"], outs["B"]))
    check(f"{kind}: control bytes {got} (sent {(b1, a1, b2, a2)}); the forward before them unrecorded "
          f"{A.peer_byte(F - 2) is None}; owner mismatches {int(A.status[2])} / {int(B.status[2])}; A == B {eq}",
          got == (b1, a1, b2, a2) and A.peer_byte(F - 2) is None and int(A.status[2]) == 0 and int(B.status[2]) == 0
          and int(A.status[1]) == 0 and int(A.status[0]) == 0 and eq)
    A.set_ctl(0)
    B.set_ctl(0)
    reset()
    # B silent from layer 41 on
    outs, sent, ms = forward(kind, until_b=40)
    F = int(A.seq.item())
    sa, sb = A.status.tolist(), B.status.tolist()
    ref, _, _ = forward("sum" if kind == "sum" else "up", pa=sent["A"],
                        pb=sent["B"] + [torch.zeros_like(c) for c in CB[40:]])
    alone = sum(torch.equal(a, r) for a, r in zip(outs["A"], ref["A"]))
    bfine = sum(torch.equal(b, r) for b, r in zip(outs["B"], ref["A"]))
    pair = all(torch.equal(a, b) for a, b in zip(ref["A"], ref["B"]))
    check(f"{kind}: B silent from layer 41: A's forward {ms:.0f} ms (the bound {BOUND:.0f}); status [9] {sa[9]} = "
          f"forward {F}; give-ups counted {sa[0]}; A's layers as with zero partials from B {alone} of 92; B's 40 right "
          f"{bfine}, its give-ups {sb[0]}", BOUND <= ms < BOUND + SLACK and sa[9] == F and sa[0] == 1 and alone == 92
          and bfine == 40 and sb[0] == 0 and sb[9] == 0)
    check(f"{kind}: the next forward pairs {pair}; A's give-ups still {int(A.status[0])}, B's {int(B.status[0])}",
          pair and int(A.status[0]) == 1 and int(B.status[0]) == 0)
# from graphs: B gone for a whole forward
for kind in ("sum", "ahead"):
    reset()
    grs, bufs = capture(kind)
    replay(grs, "A")
    replay(grs, "B")
    torch.cuda.synchronize()
    pair = all(torch.equal(a, b) for a, b in zip(bufs["A"], bufs["B"])) and int(A.status[0]) + int(B.status[0]) == 0
    reset()
    t0 = time.time()
    replay(grs, "A")
    ST["A"][1].synchronize()
    ms = (time.time() - t0) * 1e3
    F = int(A.seq.item())
    lone = [o.clone() for o in bufs["A"]]
    sa = A.status.tolist()
    B.seq.copy_(A.seq)                                       # (an epoch's start: both counters set alike)
    torch.cuda.synchronize()
    own = CA
    if kind != "sum":                                        # the partial as A's finish leaves it
        own = [c.clone() for c in CA]
        for o, m in zip(own, MA):
            ST["A"][2].finish(o, msum=m)
    ref, _, _ = forward("sum" if kind == "sum" else "up", pa=own, pb=[torch.zeros_like(c) for c in CB])
    alone = sum(torch.equal(a, r) for a, r in zip(lone, ref["A"]))
    check(f"{kind} from a graph: paired {pair}; B gone: A's replay {ms:.0f} ms, status [9] {sa[9]} = forward {F}, "
          f"give-ups counted {sa[0]}, A's layers as with zero partials from B {alone} of 92",
          pair and BOUND <= ms < BOUND + SLACK and sa[9] == F and sa[0] == 1 and alone == 92)
    reset()
    replay(grs, "A")
    replay(grs, "B")
    torch.cuda.synchronize()
    pair = all(torch.equal(a, b) for a, b in zip(bufs["A"], bufs["B"]))
    check(f"{kind} from a graph, B back: A == B {pair}; give-ups {int(A.status[0])} / {int(B.status[0])}",
          pair and int(A.status[0]) + int(B.status[0]) == 0)
# the grace
reset()
A.status[10] = B.status[10] = 2000
outs, sent, ms = forward("sum", late_b=(20, 0.5))
eq = all(torch.equal(a, b) for a, b in zip(outs["A"], outs["B"]))
check(f"a 2 s grace: B's layer 20 half a second late is waited for: A's forward {ms:.0f} ms, give-ups "
      f"{int(A.status[0])} / {int(B.status[0])}, A == B {eq}", eq and int(A.status[0]) == 0 and int(B.status[0]) == 0)
reset()
outs, sent, ms = forward("sum", late_b=(20, 0.5))
check(f"without it A gives up: give-ups {int(A.status[0])} / {int(B.status[0])}, A's forward {ms:.0f} ms",
      int(A.status[0]) == 1 and int(B.status[0]) == 0)
reset()
outs, sent, ms = forward("sum")
eq = all(torch.equal(a, b) for a, b in zip(outs["A"], outs["B"]))
check(f"and the next forward pairs: A == B {eq}, give-ups {int(A.status[0])} / {int(B.status[0])}",
      eq and int(A.status[0]) + int(B.status[0]) == 0)
print("S1: ALL PASS" if ok else "S1: FAILED", flush=True)
os._exit(0 if ok else 1)
