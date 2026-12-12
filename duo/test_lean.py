"""K31_LS_LEAN (docs/lean-x2.md) on one GB300 through the NIC, both stations in one process (as test_ls.py): each
station's band finish (band_finish_ls in librtxband_fused_j.so, with an empty band state: no RTX rows, the cut-mean
sum added) writes the call's finished partial into its send slot and rings its doorbell; the staged up-projection
(k_up_rows) is the receiver.
  finish    the finish's out equals band_finish_bf16's on the same rows (the send changes nothing it writes), with the
            cut-mean sum and without it (the finish's copy path)
  lean      92 layers on both stations: A == B, and both == exchange_up's result on the same finished partials (L9b's
            path: the same consumer, a send kernel instead of the finish's ring)
  graphs    the same 92 layers captured on each station (early checksum, finish, receive), 5 replays: A == B, == eager
  fallback  exchange_lean without the up-projection's operands: bf16(C_A + C_B) through a one-chunk receive
  desync    a changed word of h on B: input checksum mismatches counted on both receivers
  stamps    the phase stamps (every forward here): answer known -> ring (the finish's own send), and A's ring -> B's
            sight of it (one GPU: one clock) where B was already waiting
  timing    92 lean layers from graphs, both ways: us per layer, against 92 exchange_up layers
  ahead     K31_LS_UP_AHEAD: the finish on the forward's stream lets k_up_rows launch at its first instruction; k_up_rows
            stages its weights and polls the finish's word: the same bits as lean, eager and from graphs, and the stamps
            (launch against the finish's start and ring). With a late RTX answer (its tag written LATE_US after the
            call starts) as well, where the finish waits and k_up_rows is already resident
Each station launches from its own thread, as two engines do (test_ls.py).
   python3 -I test_lean.py [ADDR] [T]      (mounts as ut.sh's: /duo, /duo-src, /engine)    ("LEAN: ALL PASS")"""
import ctypes
import os
import sys
import threading
import time
import types

os.environ["K31_LS_UPST"] = "1"
os.environ["K31_LS_LEAN"] = "1"
os.environ["K31_LS_STAMPS"] = "1"
os.environ["K31_LS_STAMP_MASK"] = "0"                              # every forward is stamped here
os.environ["K31_LS_STAMP_DUMP_S"] = "0"                            # (no snapshot files)
os.environ["K31_LS_DUMP_DIR"] = "/tmp/lsdump-lean"
os.makedirs("/tmp/lsdump-lean", exist_ok=True)
sys.path.insert(0, "/engine")
sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

from k31_engine import band, lockstep, w8i  # noqa: E402

ADDR = sys.argv[1] if len(sys.argv) > 1 else __import__("rdmaaddr").here_addr()   # (this station's cable address)
T = int(sys.argv[2]) if len(sys.argv) > 2 else 5
PORT = int(os.environ.get("PORT", "18892"))
LIB = os.environ.get("BAND_LIB", "/engine/band/librtxband_fused_j.so")
dev = torch.device("cuda")
layers = list(range(1, 1 + int(os.environ.get("LAYERS", "92"))))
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
bad = lambda X: int(X.status[:4].sum())  # noqa: E731
A = lockstep.LockStep(layers, dev, role="A", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4, core=12)
th.join()
if "err" in box:
    raise box["err"]
B = box["B"]
torch.cuda._sleep(1)                                         # (load the sleep kernel now: test_ls.py's note)
torch.cuda.synchronize()
A.start_serving()
B.start_serving()


OFF_RES, RES_BYTES, RES_ROWS = band.SEG_BYTES - band.NSLOT * 131072, 131072, 128     # band_mailbox.h


def fused(added: bool = False, seed: int = 0):
    """band.Fused on a band state in device memory. Empty (tag 0): the finish adds no RTX rows and reads nothing of the
    mailbox. added: a call tagged (seq 1, T rows) whose result slot is done with float32 rows (the served path: the
    finish adds the RTX's rows, then the cut-mean sum, in one rounding)."""
    seg = torch.zeros(band.SEG_BYTES if added else 64, dtype=torch.uint8, device=dev)
    st = torch.zeros(20, dtype=torch.int64, device=dev)
    if added:
        tag = (1 << 16) | T
        st[1] = tag
        res = OFF_RES + 1 * RES_BYTES
        seg[res:res + 8].view(torch.int64)[0] = tag
        seg[256:264].view(torch.int64)[0] = 1              # (OFF_STATE: the service runs: a finish waits for a late answer)
        rows = (torch.randn((T, 3584), generator=torch.Generator(device=dev).manual_seed(100 + seed), device=dev) * 0.2)
        seg[res + RES_ROWS:res + RES_ROWS + T * 3584 * 4].view(torch.float32).copy_(rows.reshape(-1))
    gb = types.SimpleNamespace(seg=seg.data_ptr(), st=st, timeout_ns=1_000_000)
    fz = band.Fused(LIB, gb)
    fz._keep = (gb, seg)
    return fz


fA, fB = fused(), fused()
check(f"{LIB} has band_finish_ls (LsSend {lockstep.ctypes.sizeof(lockstep._LsSend)} bytes)", fA.has_ls and fB.has_ls)
g = torch.Generator(device=dev).manual_seed(11)
sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
h = torch.randn((T, 7168), generator=g, device=dev).to(torch.bfloat16)
CA = [(torch.randn((T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
CB = [(torch.randn((T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
MA = [torch.randn((T, 3584), generator=g, device=dev) * 0.1 for _ in layers]       # the cut-mean sums (float32)
MB = [torch.randn((T, 3584), generator=g, device=dev) * 0.1 for _ in layers]
Wup = w8i.I8W((torch.randn((7168, 3584), generator=g, device=dev) * 3584 ** -0.5).to(torch.bfloat16))
gn = (1 + 0.1 * torch.randn((3584,), generator=g, device=dev)).to(torch.bfloat16)
shared = (torch.randn((T, 7168), generator=g, device=dev) * 0.3).to(torch.bfloat16)
EPS = 1e-5
ST = {"A": (A, sA, fA, CA, MA), "B": (B, sB, fB, CB, MB)}


def both(work):
    errs = []

    def run(who):
        try:
            work(who)
        except Exception as ex:  # noqa: BLE001
            errs.append(ex)
    ths = [threading.Thread(target=run, args=(w,)) for w in "AB"]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errs:
        raise errs[0]


MM_SPIN = int(os.environ.get("MM_SPIN", "100000"))         # GPU cycles: MegaMoE's place between the checksum and finish


AHEAD = [False]                                              # K31_LS_UP_AHEAD's order in lean_layer: a layer's first
#                                                              call only, as hook.py does ("all": every call)


def lean_layer(ls, fz, L, c, m, hh, outs=None, fin=None, up=True, spin=0, call=0):
    """one lean call: early checksum, the finish (sends), the receive; returns y (or the summed partial: up=False).
    spin: a stand-in for MegaMoE on the forward's stream between the checksum's start and the finish (the engine's
    early checksum runs beside the router and MegaMoE, so the finish never waits for it)"""
    ls.cksum_early(L, hh, row0=0, call=call)
    if spin:
        torch.cuda._sleep(spin)
    r = ls.lean_send(L, call, 0, T)
    if r is None:
        raise RuntimeError(f"layer {L}: lean_send declined")
    torch.cuda.current_stream().wait_event(r[1])
    out = c.clone()
    if up and (AHEAD[0] == "all" or AHEAD[0] and call == 0):  # nothing between the two launches
        fz.finish(out, msum=m, ls=r[0], ahead=True)
        if fin is not None:
            fin.append(out)
        return ls.exchange_lean(L, out, hh, shared, gn, Wup, EPS, call=call, own_done=fz.gb.st.data_ptr() + 8 * 18)
    fz.finish(out, msum=m, ls=r[0])
    if fin is not None:
        fin.append(out)
    if up:
        return ls.exchange_lean(L, out, hh, shared, gn, Wup, EPS, call=call)
    return ls.exchange_lean(L, out, hh, call=call)


def forward_lean(hA=h, hB=h, up=True, ms=True):
    outs, fins = {"A": [], "B": []}, {"A": [], "B": []}
    hs = {"A": hA, "B": hB}

    def work(who):
        ls, st, fz, C, M = ST[who]
        with torch.cuda.stream(st):
            ls.step(T)
            for L, c, m in zip(layers, C, M):
                outs[who].append(lean_layer(ls, fz, L, c, m if ms else None, hs[who], fin=fins[who], up=up))
    both(work)
    torch.cuda.synchronize()
    return outs, fins


def forward_up(fins):
    """L9b's path on the same finished partials: exchange_up (a send kernel, then k_up_rows)"""
    outs = {"A": [], "B": []}

    def work(who):
        ls, st, fz, C, M = ST[who]
        with torch.cuda.stream(st):
            ls.step(T)
            for L, f in zip(layers, fins[who]):
                ls.cksum_early(L, h, row0=0, call=0)
                outs[who].append(ls.exchange_up(L, f, h, shared, gn, Wup, EPS))
    both(work)
    torch.cuda.synchronize()
    return outs


# ONLY=prof: the receive's launched-ahead forms under torch.profiler (its trace started between replays of their graphs,
# as the windows do; L15c's A died 0.4 s after its trace began). ONLY=sani: the same forms, eager and from graphs, for a
# run under compute-sanitizer
if os.environ.get("ONLY") in ("prof", "sani"):
    AHEAD[0] = True
    prof = os.environ["ONLY"] == "prof"
    bufA = [torch.zeros_like(shared) for _ in layers]
    bufB = [torch.zeros_like(shared) for _ in layers]
    for w, trig in ((1, 0), (3, 0), (3, 1)):
        A.up.duo_up_warm(w)
        A.up.duo_up_trig(trig)
        o_, _ = forward_lean()
        check(f"up_warm {w}, trigger {trig}: A == B eager; status A {A.status.tolist()} B {B.status.tolist()}",
              all(torch.equal(a, b) for a, b in zip(o_["A"], o_["B"])) and bad(A) == 0 and bad(B) == 0)
        gr_ = {"A": torch.cuda.CUDAGraph(), "B": torch.cuda.CUDAGraph()}
        for who, buf in (("A", bufA), ("B", bufB)):
            ls, st, fz, C, M = ST[who]
            with torch.cuda.graph(gr_[who], stream=st):
                for L, c, m, o in zip(layers, C, M, buf):
                    o.copy_(lean_layer(ls, fz, L, c, m, h, spin=MM_SPIN))

        def replays(n):
            good_ = 0
            for _ in range(n):
                for X, sX, w_ in ((A, sA, "A"), (B, sB, "B")):
                    with torch.cuda.stream(sX):
                        X.step(T)
                        gr_[w_].replay()
                torch.cuda.synchronize()
                good_ += all(torch.equal(a, r) and torch.equal(b, r) for a, b, r in zip(bufA, bufB, o_["A"]))
            return good_
        n_ = 4 if prof else 1
        good = replays(n_)
        for _ in range(4 if prof else 0):
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
                good += replays(8)
            good += replays(2)
        want = n_ + (40 if prof else 0)
        check(f"up_warm {w}, trigger {trig}: {good} of {want} graph replays{', 32 of them traced' if prof else ''}; status A "
              f"{A.status.tolist()} B {B.status.tolist()}", good == want and bad(A) == 0 and bad(B) == 0)
    print("LEAN: " + ("ALL PASS" if ok else "FAILED"), flush=True)
    sys.stdout.flush()
    os._exit(0 if ok else 1)
# finish: the send changes nothing the finish writes (with the cut-mean sum: the stores folded into the add; without
# it: the copy after an empty band's no-op)
outs, fins = forward_lean()
ref_fin = {}
for who in "AB":
    ls, st, fz, C, M = ST[who]
    rf = []
    for c, m in zip(C, M):
        o = c.clone()
        fz.finish(o, msum=m)                                  # band_finish_bf16
        rf.append(o)
    ref_fin[who] = rf
torch.cuda.synchronize()
same = all(torch.equal(a, b) for who in "AB" for a, b in zip(fins[who], ref_fin[who]))
check(f"finish with the send: out == band_finish_bf16's in {sum(torch.equal(a, b) for who in 'AB' for a, b in zip(fins[who], ref_fin[who]))} of 184; "
      f"status A {A.status.tolist()} B {B.status.tolist()}", same and bad(A) == 0 and bad(B) == 0)
eq = all(torch.equal(a, b) for a, b in zip(outs["A"], outs["B"]))
ups = forward_up(fins)
eqA = all(torch.equal(a, b) for a, b in zip(outs["A"], ups["A"]))
eqB = all(torch.equal(a, b) for a, b in zip(outs["B"], ups["B"]))
check(f"lean, 92 layers: A == B {eq}; == exchange_up's on the same partials: A {eqA}, B {eqB}; status A "
      f"{A.status.tolist()} B {B.status.tolist()}", eq and eqA and eqB and bad(A) == 0 and bad(B) == 0)
# without the cut-mean sum: an empty band's finish writes nothing; the slot gets out by the copy path
outs2, fins2 = forward_lean(ms=False)
same2 = all(torch.equal(f, c) for who in "AB" for f, c in zip(fins2[who], ST[who][3]))
eq2 = all(torch.equal(a, b) for a, b in zip(outs2["A"], outs2["B"]))
ups2 = forward_up(fins2)
eq2u = all(torch.equal(a, b) for who in "AB" for a, b in zip(outs2[who], ups2[who]))
check(f"lean without the cut-mean sum (the copy path): out unchanged {same2}; A == B {eq2}; == exchange_up's {eq2u}",
      same2 and eq2 and eq2u and bad(A) == 0 and bad(B) == 0)
# the served path: the RTX's rows ADDED (a done result slot), then the cut-mean sum, as L10's calls finished
fA_e, fB_e = fA, fB
fA, fB = fused(added=True, seed=1), fused(added=True, seed=2)
ST["A"] = (A, sA, fA, CA, MA)
ST["B"] = (B, sB, fB, CB, MB)
outs4, fins4 = forward_lean()
ref4 = {}
for who in "AB":
    ls, st, fz, C, M = ST[who]
    rf = []
    for c, m in zip(C, M):
        o = c.clone()
        fz.finish(o, msum=m)                                  # band_finish_bf16 on the same state
        rf.append(o)
    ref4[who] = rf
torch.cuda.synchronize()
n4 = sum(torch.equal(a, b) for who in "AB" for a, b in zip(fins4[who], ref4[who]))
added = [int(f.gb.st[8].item()) for f in (fA, fB)]            # GbState.n_added
moved = all(not torch.equal(a, c) for a, c in zip(fins4["A"][:4], CA[:4]))
ups4 = forward_up(fins4)
eq4 = all(torch.equal(a, b) for a, b in zip(outs4["A"], outs4["B"]))
eq4u = all(torch.equal(a, b) for who in "AB" for a, b in zip(outs4[who], ups4[who]))
check(f"the served path (the RTX's rows added, then the cut-mean): the finish with its send == band_finish_bf16 in {n4} "
      f"of 184 (rows added: {added}, out moved {moved}); A == B {eq4}; == exchange_up's on the same partials {eq4u}",
      n4 == 184 and min(added) > 0 and moved and eq4 and eq4u and bad(A) == 0 and bad(B) == 0)
fA, fB = fA_e, fB_e
ST["A"] = (A, sA, fA, CA, MA)
ST["B"] = (B, sB, fB, CB, MB)
# fallback: no up-projection operands: bf16(C_A + C_B) from a one-chunk receive
outs3, fins3 = forward_lean(up=False)
eq3 = all(torch.equal(a, b) for a, b in zip(outs3["A"], outs3["B"]))
ref3 = all(torch.equal(a, (fa.float() + fb.float()).to(torch.bfloat16))
           for a, fa, fb in zip(outs3["A"], fins3["A"], fins3["B"]))
check(f"fallback (one-chunk receive, the caller's transform): A == B {eq3}, == bf16(C_A + C_B) {ref3}", eq3 and ref3
      and bad(A) == 0 and bad(B) == 0)
# graphs: each station's 92 lean layers captured, 5 replays
gA, gB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
bufA = [torch.zeros_like(shared) for _ in layers]
bufB = [torch.zeros_like(shared) for _ in layers]
for who, gr, buf in (("A", gA, bufA), ("B", gB, bufB)):
    ls, st, fz, C, M = ST[who]
    with torch.cuda.graph(gr, stream=st):
        for L, c, m, o in zip(layers, C, M, buf):
            o.copy_(lean_layer(ls, fz, L, c, m, h, spin=MM_SPIN))
good = 0
for _ in range(5):
    with torch.cuda.stream(sA):
        A.step(T)
        gA.replay()
    with torch.cuda.stream(sB):
        B.step(T)
        gB.replay()
    torch.cuda.synchronize()
    good += all(torch.equal(a, b) for a, b in zip(bufA, bufB)) and all(torch.equal(a, b) for a, b in
                                                                         zip(bufA, outs["A"]))
check(f"5 forwards of 92 lean layers from CUDA graphs: {good} of 5 with A == B == eager; status A {A.status.tolist()} "
      f"B {B.status.tolist()}", good == 5 and bad(A) == 0 and bad(B) == 0)
# desync: B's h differs in a real row: both receivers count it
A.status.zero_()
B.status.zero_()
h2 = h.clone()
h2[1, 7] += 1.0
forward_lean(hA=h, hB=h2)
check(f"desync: B's h changed -> input checksum mismatches A {int(A.status[1])}, B {int(B.status[1])} (92 each)",
      int(A.status[1]) == 92 and int(B.status[1]) == 92)
A.status.zero_()
B.status.zero_()
# stamps (every forward here): the finish's own send, and the transit where the receiver already waited
forward_lean()
pa, pb = A.stamps_p.cpu(), B.stamps_p.cpu()
rows = [j * lockstep.CALLS for j in range(1, len(layers))]
ring = sorted([float(pa[k, 3] - pa[k, 12]) / 1e3 for k in rows] + [float(pb[k, 3] - pb[k, 12]) / 1e3 for k in rows])
add = sorted([float(pa[k, 12] - pa[k, 2]) / 1e3 for k in rows] + [float(pb[k, 12] - pb[k, 2]) / 1e3 for k in rows])
tr = [float(pb[k, 6] - pa[k, 3]) / 1e3 for k in rows if pb[k, 4] < pa[k, 3]]        # B's receive started before A rang
tr += [float(pa[k, 6] - pb[k, 3]) / 1e3 for k in rows if pa[k, 4] < pb[k, 3]]
tr.sort()
seqok = all(int(pa[k, 15]) == int(pb[k, 15]) and int(pa[k, 15]) > 0 for k in rows)
q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")  # noqa: E731
check(f"stamps: the last row stored -> ring p50 {q(ring, 0.5):.2f} / p90 {q(ring, 0.9):.2f} us (registered: 1.5 or less; "
      f"answer known -> every row stored p50 {q(add, 0.5):.2f}); "
      f"ring -> the peer's sight p50 {q(tr, 0.5):.2f} us over {len(tr)} waited receives; sequences paired {seqok}",
      seqok and q(ring, 0.5) <= 1.5)
# timing: 92 lean layers from graphs, both ways, against 92 layers of L9b's path from graphs (the same finish without
# its send, then exchange_up: checksum join, send kernel, k_up_rows)
gUA, gUB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
for who, gr in (("A", gUA), ("B", gUB)):
    ls, st, fz, C, M = ST[who]
    with torch.cuda.graph(gr, stream=st):
        for L, c, m in zip(layers, C, M):
            ls.cksum_early(L, h, row0=0, call=0)
            torch.cuda._sleep(MM_SPIN)
            o = c.clone()
            fz.finish(o, msum=m)
            ls.exchange_up(L, o, h, shared, gn, Wup, EPS)


def timed(ga, gb, n=50):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(sA):
            A.step(T)
            ga.replay()
        with torch.cuda.stream(sB):
            B.step(T)
            gb.replay()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6 / 92)
    ts.sort()
    return ts[len(ts) // 2], ts[int(len(ts) * 0.9)]


tl, tu = timed(gA, gB), timed(gUA, gUB)
print(f"      92 layers from graphs, both ways, each with a {MM_SPIN}-cycle MegaMoE stand-in: lean {tl[0]:.2f} us per layer "
      f"(p90 {tl[1]:.2f}: the finish with its send, the receive); L9b's path {tu[0]:.2f} (p90 {tu[1]:.2f}: the finish, "
      f"a send kernel, the receive)", flush=True)
check(A.line() + " | " + B.line(), bad(A) == 0 and bad(B) == 0)
# ahead (K31_LS_UP_AHEAD): the same bits as lean, eager and from graphs; the stamps
AHEAD[0] = True
outs5, fins5 = forward_lean()
same5 = all(torch.equal(a, b) for who in "AB" for a, b in zip(outs5[who], outs["A"]))
check(f"ahead, eager: both stations' 92 layers == lean's {same5}; status A {A.status.tolist()} B {B.status.tolist()}",
      same5 and bad(A) == 0 and bad(B) == 0)
gHA, gHB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
for who, gr, buf in (("A", gHA, bufA), ("B", gHB, bufB)):
    ls, st, fz, C, M = ST[who]
    with torch.cuda.graph(gr, stream=st):
        for L, c, m, o in zip(layers, C, M, buf):
            o.copy_(lean_layer(ls, fz, L, c, m, h, spin=MM_SPIN))
good = 0
for _ in range(5):
    for o in bufA + bufB:
        o.zero_()
    with torch.cuda.stream(sA):
        A.step(T)
        gHA.replay()
    with torch.cuda.stream(sB):
        B.step(T)
        gHB.replay()
    torch.cuda.synchronize()
    good += all(torch.equal(a, b) for a, b in zip(bufA, bufB)) and all(torch.equal(a, b) for a, b in
                                                                         zip(bufA, outs["A"]))
check(f"ahead, 5 forwards of 92 layers from CUDA graphs: {good} of 5 with A == B == lean's; status A "
      f"{A.status.tolist()} B {B.status.tolist()}", good == 5 and bad(A) == 0 and bad(B) == 0)


def phases_of(ls, n=None):
    """p50 over layers 1 .. n - 1 of the stamps' differences, us"""
    p = ls.stamps_p.cpu()
    f = lambda i, j: q(sorted(float(p[k, i] - p[k, j]) / 1e3 for k in rows[:n]), 0.5)  # noqa: E731
    return f"launch - finish start {f(4, 1):+.2f}, weights in - launch {f(13, 4):.2f}, own seen - ring {f(11, 3):+.2f}, " \
           f"x ready - ring {f(5, 3):+.2f}, peer seen - ring {f(6, 3):+.2f}, end - ring {f(8, 3):+.2f}"


print(f"      ahead's stamps from graphs (p50, us): A {phases_of(A)}; B {phases_of(B)}", flush=True)
th_ = timed(gHA, gHB)
print(f"      ahead, 92 layers from graphs, both ways: {th_[0]:.2f} us per layer (p90 {th_[1]:.2f}) against lean's "
      f"{tl[0]:.2f}", flush=True)
# the receive's other forms launched ahead: K31_LS_UP_WARM=2 (the norm's scale in the epilogue) and 3 (k_up_land), which
# must give the same bits; twice each
AHEAD[0] = True
ref_w, tag = None, "identity form (2), k_up_land (3)"
for w, ev_first, trig in ((2, 0, 0), (3, 0, 0), (3, 1, 0), (3, 0, 1), (3, 0, 0)):      # (K31_LS_UP_EVICT, K31_LS_UP_TRIG)
    A.up.duo_up_warm(w)
    A.up.duo_up_evict(ev_first)
    A.up.duo_up_trig(trig)
    out_w, _ = forward_lean()
    eq = all(torch.equal(a, b) for a, b in zip(out_w["A"], out_w["B"]))
    ref_w = ref_w or [o.clone() for o in out_w["A"]]
    same = all(torch.equal(a, b) for a, b in zip(out_w["A"], ref_w))
    gwA, gwB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    for who, gr, buf in (("A", gwA, bufA), ("B", gwB, bufB)):
        ls, st, fz, C, M = ST[who]
        with torch.cuda.graph(gr, stream=st):
            for L, c, m, o in zip(layers, C, M, buf):
                o.copy_(lean_layer(ls, fz, L, c, m, h, spin=MM_SPIN))
    good = 0
    for _ in range(4):
        for o in bufA + bufB:
            o.zero_()
        for X, sX, gr in ((A, sA, gwA), (B, sB, gwB)):
            with torch.cuda.stream(sX):
                X.step(T)
                gr.replay()
        torch.cuda.synchronize()
        good += all(torch.equal(a, r) and torch.equal(b, r) for a, b, r in zip(bufA, bufB, ref_w))
    tw = timed(gwA, gwB)
    print(f"      up_warm {w}{', evict first' if ev_first else ''}{', early trigger' if trig else ''}: stamps from graphs (p50, us): A {phases_of(A)}; B {phases_of(B)}; {tw[0]:.2f} us per layer "
          f"(p90 {tw[1]:.2f})", flush=True)
    check(f"up_warm {w}: A == B {eq}, the identity form's bits {same}, {good} of 4 graph replays; status A "
          f"{A.status.tolist()} B {B.status.tolist()}", eq and same and good == 4 and bad(A) == 0 and bad(B) == 0)
# k_up_land launched before this station's shared rows exist (s_done): a one-block kernel that is on its SM from the
# layer's start brings them (garbage until then) and sets the word SO_US later: before the peer's partial can land, about
# with it, long after it. (A kernel launched behind k_up_land could never run: its 150 blocks fill the GPU.)
A.up.duo_up_warm(3)
late = ctypes.CDLL(os.environ.get("LATE_LIB", "/t15/late_word.so"))
late.late_word.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 2 + [ctypes.c_ulonglong] * 2
for so_us in ((10, 100, 300) if T <= 6 else ()):             # (k_up_land takes up to 6 rows)
    word = {who: torch.zeros(len(layers), dtype=torch.int64, device=dev) for who in "AB"}
    buf_s = {who: [torch.full_like(shared, 99.0) for _ in layers] for who in "AB"}
    side = {"A": torch.cuda.Stream(), "B": torch.cuda.Stream()}

    def late_own(ls, st, fz, who, j, L, c, m):
        if j == 0:                                           # (the forward's counter now, as LockStep.begin)
            ls.seq.add_(1)
            ls.begun = True
        side[who].wait_stream(st)
        rc = late.late_word(side[who].cuda_stream, buf_s[who][j].data_ptr(), shared.data_ptr(), shared.numel(),
                            word[who].data_ptr() + 8 * j, ls.seq.data_ptr(), j + 1, so_us * 1000)
        assert rc == 0, rc
        ls.cksum_early(L, h, row0=0, call=0)
        torch.cuda._sleep(MM_SPIN)
        r = ls.lean_send(L, 0, 0, T)
        st.wait_event(r[1])
        out = c.clone()
        fz.finish(out, msum=m, ls=r[0], ahead=True)
        y = ls.exchange_lean(L, out, h, buf_s[who][j], gn, Wup, EPS, own_done=fz.gb.st.data_ptr() + 8 * 18,
                             s_done=word[who].data_ptr() + 8 * j)
        st.wait_stream(side[who])
        return y
    gwA, gwB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    for who, gr, buf in (("A", gwA, bufA), ("B", gwB, bufB)):
        ls, st, fz, C, M = ST[who]
        with torch.cuda.graph(gr, stream=st):
            for j, (L, c, m, o) in enumerate(zip(layers, C, M, buf)):
                o.copy_(late_own(ls, st, fz, who, j, L, c, m))
    good = 0
    for _ in range(4):
        for o in bufA + bufB:
            o.zero_()
        for w_ in "AB":
            word[w_].zero_()
            for o in buf_s[w_]:
                o.fill_(99.0)
        for X, sX, gr in ((A, sA, gwA), (B, sB, gwB)):
            with torch.cuda.stream(sX):
                X.step(T)
                gr.replay()
        torch.cuda.synchronize()
        good += all(torch.equal(a, r) and torch.equal(b, r) for a, b, r in zip(bufA, bufB, ref_w))
        if bad(A) or bad(B):
            break                                            # (a wait that gives up takes 5 s)
    check(f"k_up_land before its own shared rows ({so_us} us late): the same bits in {good} of 4 graph replays; "
          f"status A {A.status.tolist()} B {B.status.tolist()}", good == 4 and bad(A) == 0 and bad(B) == 0)
A.up.duo_up_warm(int(os.environ.get("K31_LS_UP_WARM", "0")))
if os.environ.get("ONLY") == "warm":
    print("LEAN: " + ("ALL PASS" if ok else "FAILED"), flush=True)
    sys.stdout.flush()
    os._exit(0 if ok else 1)
# a late answer: the RTX's tag lands LATE_US after the call starts (a side stream), the finish waits for it, and
# k_up_rows is resident meanwhile; eager, against the non-ahead path on the same setting
LATE = int(float(os.environ.get("LATE_US", "300")) * 1500)      # GPU cycles (about 1,500 per us)
fA, fB = fused(added=True, seed=1), fused(added=True, seed=2)
ST["A"] = (A, sA, fA, CA, MA)
ST["B"] = (B, sB, fB, CB, MB)
late_s = {"A": torch.cuda.Stream(), "B": torch.cuda.Stream()}
TAG = (1 << 16) | T
RES1 = OFF_RES + 1 * RES_BYTES


def forward_late(n=12, calls=1):
    res = {"A": [], "B": []}

    def work(who):
        ls, st, fz, C, M = ST[who]
        tagw = fz._keep[1][RES1:RES1 + 8].view(torch.int64)
        with torch.cuda.stream(st):
            ls.step(T)
            for i, L in list(enumerate(layers))[:n]:
                for q in range(calls):                       # (a split batch: several calls of a layer, one sequence)
                    tagw.zero_()
                    late_s[who].wait_stream(st)
                    with torch.cuda.stream(late_s[who]):
                        torch.cuda._sleep(LATE)
                        tagw.fill_(TAG)
                    res[who].append(lean_layer(ls, fz, L, C[i + q], M[i + q], h, call=q))
                    st.wait_stream(late_s[who])
    both(work)
    torch.cuda.synchronize()
    return res


AHEAD[0] = False
ref6 = forward_late()
AHEAD[0] = True
r6 = forward_late()
same6 = all(torch.equal(a, b) for who in "AB" for a, b in zip(r6[who], ref6[who]))
print(f"      ahead with a late answer, stamps (p50, us): A {phases_of(A, 11)}; B {phases_of(B, 11)}", flush=True)
check(f"ahead with the RTX's answer {LATE} cycles late, 12 layers: == the path that waits {same6}; rows added "
      f"{[int(f.gb.st[8].item()) for f in (fA, fB)]}, timed out {[int(f.gb.st[9].item()) for f in (fA, fB)]}; status A "
      f"{A.status.tolist()} B {B.status.tolist()}", same6 and bad(A) == 0 and bad(B) == 0)
AHEAD[0] = False
ref7, ref8 = forward_late(8, 3), forward_late(8, 3)          # (twice: the reference against itself)
for mode, name in ((True, "only the first call ahead (hook.py's rule)"), ("all", "every call ahead (a diagnosis)")):
    AHEAD[0] = mode
    n9 = [int(f.gb.st[9].item()) for f in (fA, fB)]
    r7 = forward_late(8, 3)
    d7 = [(w, i // 3, i % 3) for w in "AB" for i, (a, b) in enumerate(zip(r7[w], ref7[w])) if not torch.equal(a, b)]
    c7 = [(w, i // 3, i % 3) for w in "AB" for i, (a, b) in enumerate(zip(ref8[w], ref7[w])) if not torch.equal(a, b)]
    ab = [sum(torch.equal(a, b) for a, b in zip(x["A"], x["B"])) for x in (ref7, r7)]
    good = not d7 and bad(A) == 0 and bad(B) == 0
    line = (f"three calls per layer (a split batch: one sequence per layer), the answers {LATE} cycles late, {name}: == the "
            f"path that waits {not d7}; of 48 results unlike it (station, layer, call): {d7[:12]} (the waiting path against "
            f"itself: {c7[:6]}); A == B in {ab[0]} of 24 waiting, {ab[1]} ahead; calls timed out "
            f"{[int(f.gb.st[9].item()) - n for f, n in zip((fA, fB), n9)]}; status A {A.status.tolist()} B {B.status.tolist()}")
    if mode == "all":
        print(f"      {line}", flush=True)
    else:
        check("ahead, " + line, good)
print("LEAN: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
