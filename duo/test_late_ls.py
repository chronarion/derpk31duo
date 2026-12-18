"""K31_LATE's lockstep form (docs/late-tier.md, latetier.LsTier) on one GB300 through the NIC, both stations in one process
(as test_lean.py), with the release's lean call: band_finish_parts sends the partial in the flow layout, k_up_flow is the
receiver, launched ahead (K31_LS_UP_WARM=4, K31_FIN_PARTS=1).
  yr       the receiver told to keep y_r (duo_up_set_yr): its y the same bits as without it, y == bf16(shared + y_r) bit
           for bit (y_r is the bf16 o of y's formula), A's y_r == B's, y_r against up(rms_norm(bf16(C_A + C_B)))
  old      (OLD_UPST=the f8eb5e9 receiver's libupst.so, built without y_r) the same 92 layers through it: y the same bits
           (off = today's receiver)
  usum     late_usum from each station's finished partial and the peer's partial as it landed (flow layout): the
           receiver's u, bf16(C_A + C_B), bit for bit, on both stations
  chain    late_take on a stand-in pool segment (device memory) per station: a done job gives bf16(rows - mfix), a job
           past the bound (K31_LATE_BOUND_US) or no job gives zeros; the late message both ways (LockStep.late_send /
           late_recv: bf16(v_A + v_B) on both); late_land from device rows; z = up(xl). Cases: both done, A late, B late,
           neither, no job on A: A == B bit for bit everywhere, the sum what each station sent, the counters, and
           z + cb y_r against up(norm(u + v)) - up(norm(u)) through the same GEMV. The takes alternate the state's two
           tag words by layer (tag, tag2: K31_LATE_LAG=2's slots): both cleared after, and the per-layer counts
           (taken, landed) as the case says
  graphs   the chain captured per station in two phases (takes and sends; receives, sums and landings), 5 replays with
           the pools' cases changed between them: the same bits as eager
One thread launches both stations' work on their own streams: the lean calls layer by layer with both finishes (the
senders) before either receiver, the late chain in two phases (every take and send, then every receive): both
stations share one GPU here, and a receive spinning there must not keep the peer's sender from running.
   python3 -I test_late_ls.py [ADDR] [T]     (mounts as ut.sh's: /duo, /duo-src, /engine; /old for OLD_UPST)
                                                                                                  ("LATE LS: ALL PASS")"""
import ctypes
import os
import sys
import threading
import time
import types

os.environ["K31_LS_UPST"] = "1"
os.environ["K31_LS_LEAN"] = "1"
os.environ["K31_LATE"] = "1"                                       # (the lockstep's late slot and doorbell)
os.environ["K31_FIN_PARTS"] = "1"                                  # (the release's lean send and receive)
os.environ["K31_LS_UP_WARM"] = "4"
os.environ.setdefault("K31_LATE_BOUND_US", "45")
sys.path.insert(0, "/engine")
sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

from k31_engine import band, late, latetier, lockstep, w8i  # noqa: E402

ADDR = sys.argv[1] if len(sys.argv) > 1 else __import__("rdmaaddr").here_addr()   # (this station's cable address)
T = int(sys.argv[2]) if len(sys.argv) > 2 else 5
PORT = int(os.environ.get("PORT", "18897"))
LIB = os.environ.get("BAND_LIB", "/engine/band/librtxband_fused_j.so")
OLD = os.environ.get("OLD_UPST", "")
dev = torch.device("cuda")
layers = list(range(1, 93))
H, N, MT = late.H, 7168, late.MAXT
BOUND = latetier.BOUND_US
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
check(f"the late slot: {A.lt_slot} B a (layer, call), region {A.lt_region} B; hello flags {A.flags} with 512; digest "
      f"{A.late_digest} on both; the receiver's library takes y_r", A.flags & 512 and A.late_digest == B.late_digest == 0
      and hasattr(A.up, "duo_up_set_yr") and A.up_flow and B.up_flow)
torch.cuda._sleep(1)                                         # (load the sleep kernel now: test_ls.py's note)
torch.cuda.synchronize()
A.start_serving()
B.start_serving()


def fused():
    """band.Fused on an empty band state (no RTX rows): its finish adds the cut-mean sum and sends in parts, flow layout."""
    seg = torch.zeros(64, dtype=torch.uint8, device=dev)
    st = torch.zeros(24, dtype=torch.int64, device=dev)
    gb = types.SimpleNamespace(seg=seg.data_ptr(), st=st, timeout_ns=1_000_000)
    fz = band.Fused(LIB, gb)
    fz._keep = (gb, seg)
    fz.fin_parts, fz.flow = True, True
    return fz


fA, fB = fused(), fused()
check(f"{LIB} has the finish in parts", fA.has_fin_parts and fB.has_fin_parts)
g = torch.Generator(device=dev).manual_seed(31)
sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
h = torch.randn((T, N), generator=g, device=dev).to(torch.bfloat16)
CA = [(torch.randn((T, H), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
CB = [(torch.randn((T, H), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
MA = [torch.randn((T, H), generator=g, device=dev) * 0.1 for _ in layers]       # the cut-mean sums (float32)
MB = [torch.randn((T, H), generator=g, device=dev) * 0.1 for _ in layers]
Wb = (torch.randn((N, H), generator=g, device=dev) * H ** -0.5).to(torch.bfloat16)
Wup = w8i.I8W(Wb)
gn = (1 + 0.1 * torch.randn((H,), generator=g, device=dev)).to(torch.bfloat16)
shared = (torch.randn((T, N), generator=g, device=dev) * 0.3).to(torch.bfloat16)
EPS = 1e-5
ST = {"A": [A, sA, fA, CA, MA], "B": [B, sB, fB, CB, MB]}


def forward(yrs=None):
    """92 lean calls on both stations as served (early checksum, the finish in parts sending the flow layout, k_up_flow
    launched right behind it on the same stream): from one thread, layer by layer, both stations' finishes before
    either receiver (one GPU here for both: a receiver spinning on its SMs must not keep the peer's finish, its sender,
    from running)"""
    ys, fins = {"A": [], "B": []}, {"A": [], "B": []}
    for w in "AB":
        with torch.cuda.stream(ST[w][1]):
            ST[w][0].step(T)
    for j, L in enumerate(layers):
        outs = {}
        for w in "AB":
            ls, st, fz, C, M = ST[w]
            with torch.cuda.stream(st):
                ls.cksum_early(L, h, row0=0, call=0)
                r = ls.lean_send(L, 0, 0, T)
                if r is None:
                    raise RuntimeError(f"layer {L}: lean_send declined")
                st.wait_event(r[1])
                outs[w] = C[j].clone()
                fz.finish(outs[w], msum=M[j], ls=r[0], ahead=True)
        for w in "AB":
            ls, st, fz, C, M = ST[w]
            with torch.cuda.stream(st):
                if yrs is not None:
                    ls.up.duo_up_set_yr(yrs[w][j].data_ptr())          # (host only: nothing launched in between)
                ys[w].append(ls.exchange_lean(L, outs[w], h, shared, gn, Wup, EPS, own_done=fz.gb.st.data_ptr() + 8 * 18))
                fins[w].append(outs[w])
    torch.cuda.synchronize()
    return ys, fins


def bf16_sum(a, b):
    return (a.float() + b.float()).to(torch.bfloat16)


def eqb(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


# ------------------------------------------------------------------------------------------------------- yr
y0, f0 = forward()
check(f"92 lean layers (flow layout, k_up_flow ahead): A == B; status A {A.status.tolist()} B {B.status.tolist()}",
      all(eqb(a, b) for a, b in zip(y0["A"], y0["B"])) and bad(A) == 0 and bad(B) == 0)
yrs = {w: [torch.full((T, N), 7.0, dtype=torch.bfloat16, device=dev) for _ in layers] for w in "AB"}
y1, f1 = forward(yrs)
same = all(eqb(a, b) for w in "AB" for a, b in zip(y0[w], y1[w]))
form = all(eqb(y, bf16_sum(shared, r)) for w in "AB" for y, r in zip(y1[w], yrs[w]))
ab = all(eqb(a, b) for a, b in zip(yrs["A"], yrs["B"]))
u_ref = [bf16_sum(a, b) for a, b in zip(f1["A"], f1["B"])]
errs = []
for u, r in zip(u_ref, yrs["A"]):
    xn = (u.float() * torch.rsqrt(u.float().pow(2).mean(-1, keepdim=True) + EPS)).to(torch.bfloat16) * gn
    ref = Wup(xn.to(torch.bfloat16), torch.empty((T, N), dtype=torch.float32, device=dev))
    errs.append(float((r.float() - ref).norm() / ref.norm()))
check(f"y_r kept: y the same bits as without it {same}, y == bf16(shared + y_r) {form}, A's y_r == B's {ab}; y_r against "
      f"up(rms_norm(bf16(C_A + C_B))): rel. error max {max(errs):.2e}; status A {A.status.tolist()} B {B.status.tolist()}",
      same and form and ab and max(errs) < 2e-2 and bad(A) == 0 and bad(B) == 0)
kept = [r.clone() for w in "AB" for r in yrs[w]]
forward()                                                    # (no y_r given: the library's pointer was taken)
check("the y_r pointer is taken by one launch: a forward without it stores nothing",
      all(eqb(a, b) for a, b in zip(kept, [r for w in "AB" for r in yrs[w]])))

# ------------------------------------------------------------------------------------------------------- old
if OLD:
    V, I32, U64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong
    old = ctypes.CDLL(OLD)
    old.duo_up_staged4.restype = I32
    old.duo_up_staged4.argtypes = [V, V, V, V, V, V, V, V, ctypes.c_float, I32, I32, I32, U64, V, V, ctypes.c_longlong,
                                   V, V, V, V, ctypes.c_uint32, I32, V, V]
    for fn in ("duo_up_warm", "duo_up_evict", "duo_up_trig"):
        getattr(old, fn).restype, getattr(old, fn).argtypes = None, [I32]
    old.duo_up_warm(4)
    old.duo_up_evict(0)
    old.duo_up_trig(0)
    new = A.up
    A.up = B.up = old
    yo, fo = forward()
    A.up = B.up = new
    check(f"the {os.environ.get('OLD_REV', 'f8eb5e9')} receiver ({OLD}, no y_r) on the same 92 layers: y the same bits as this one's "
          f"{all(eqb(a, b) for w in 'AB' for a, b in zip(y0[w], yo[w]))}, the finished partials too; status A "
          f"{A.status.tolist()} B {B.status.tolist()}",
          all(eqb(a, b) for w in "AB" for a, b in zip(y0[w], yo[w])) and
          all(eqb(a, b) for w in "AB" for a, b in zip(f0[w], fo[w])) and bad(A) == 0 and bad(B) == 0)
    y1, f1 = forward(yrs)                                    # (the landing slots: this library's last forward again)
else:
    print("note  OLD_UPST not given: the old receiver is not compared", flush=True)

# ------------------------------------------------------------------------------------------------------- usum
lib = latetier.Lib(os.environ.get("K31_LATE_LIB", "/engine/band/liblate.so"))
ub = {w: torch.zeros((MT, H), dtype=torch.bfloat16, device=dev) for w in "AB"}
ok_u = True
for j, L in enumerate(layers):
    for w in "AB":
        ls, st = ST[w][0], ST[w][1]
        lib.usum(f1[w][j], ls.lean_landing(L, 0), ub[w], T, True, stream=st)
    torch.cuda.synchronize()
    ok_u &= eqb(ub["A"][:T], u_ref[j]) and eqb(ub["B"][:T], u_ref[j])
check("late_usum from the finished partial and the peer's flow slot as it landed: bf16(C_A + C_B) on both stations, "
      "92 layers", ok_u)


# ------------------------------------------------------------------------------------------------------- chain
lo = lib.layout
NSL = lo["nslot"]
gen = torch.Generator(device=dev).manual_seed(57)


class Station:
    """a station's late tier state for the chain: a stand-in pool segment (device memory), the state, its buffers"""

    def __init__(self, who):
        self.who = who
        self.ls, self.st = ST[who][0], ST[who][1]
        self.seg = torch.zeros(lo["bytes"], dtype=torch.uint8, device=dev)
        self.state = torch.zeros(16, dtype=torch.int64, device=dev)
        self.seg[lo["state"]:lo["state"] + 8].view(torch.int64)[0] = 1                    # the pool runs
        self.mfix = [torch.randn((MT, H), generator=gen, device=dev) * 0.01 for _ in layers]
        self.rows = [torch.randn((T, H), generator=gen, device=dev) * 0.05 for _ in layers]
        self.tagbuf = torch.zeros(len(layers), dtype=torch.int64, device=dev)   # the post's tag per layer (0: no job)
        self.donebuf = torch.zeros(len(layers), dtype=torch.int64, device=dev)  # the pool's done word per layer
        self.zero = torch.zeros(1, dtype=torch.int64, device=dev)
        self.lcount = torch.zeros((128, 2), dtype=torch.int64, device=dev)             # per layer: taken, landed
        self.wup = w8i.I8W(Wb)                               # (its own GEMV scratch: the stations' streams run at once)
        self.vout = [torch.zeros((MT, H), dtype=torch.bfloat16, device=dev) for _ in layers]
        self.vsum = [torch.zeros((MT, H), dtype=torch.bfloat16, device=dev) for _ in layers]
        self.u = [torch.zeros((MT, H), dtype=torch.bfloat16, device=dev) for _ in layers]
        self.xl = [torch.zeros((MT, H), dtype=torch.bfloat16, device=dev) for _ in layers]
        self.coef = [torch.zeros((MT, 4), dtype=torch.float32, device=dev) for _ in layers]
        self.z = [torch.zeros((MT, N), dtype=torch.float32, device=dev) for _ in layers]
        self.base = 1024 if who == "A" else 8192            # job sequence numbers: layer j's is base + j (slot j % NSL)

    def jobs(self, case):
        """case done / late / none for every layer: the tags the posts would leave and the done words the pool would
        write (the device buffers phase1 copies from: graphs replay them)"""
        self.case = case
        self.base += ((len(layers) + NSL - 1) // NSL) * NSL
        tags = [((self.base + j) << 16) | (L << 8) | T for j, L in enumerate(layers)]
        self.tagbuf.copy_(torch.tensor([t if case != "none" else 0 for t in tags], dtype=torch.int64))
        self.donebuf.copy_(torch.tensor([t if case == "done" else 0 for t in tags], dtype=torch.int64))

    def phase1(self, j, L):
        """layer j: the stand-in pool's rows, status and done word in the job's slot (j % NSL), the post's tag, then
        late_take and the late message"""
        sl = (self.base + j) % NSL
        d, r = lo["done"] + 128 * sl, lo["res"] + sl * lo["res_bytes"]
        self.seg[r:r + T * H * 4].view(torch.float32).copy_(self.rows[j].reshape(-1))
        self.seg[d + 8:d + 16].view(torch.int64).copy_(self.zero)
        self.seg[d:d + 8].view(torch.int64).copy_(self.donebuf[j:j + 1])
        slot = j & 1                                         # (the state's tag, or tag2 for an odd layer's job)
        wd = (1, 13)[slot]                                    # (LateState's words: tag 1, tag2 13)
        self.state[wd:wd + 1].copy_(self.tagbuf[j:j + 1])
        lib.take(self.seg.data_ptr(), self.state, self.mfix[j], self.vout[j], T, L, BOUND, stream=self.st, slot=slot,
                 lcount=self.lcount)
        self.ls.late_send(L, 0, self.vout[j][:T], self.st)

    def phase2(self, j, L, fin):
        self.ls.late_recv(L, 0, self.vout[j][:T], self.vsum[j][:T], self.st)
        lib.usum(fin, self.ls.lean_landing(L, 0), self.u[j], T, True, stream=self.st)
        lib.land(None, self.state, self.u[j][:T], self.vsum[j][:T], None, gn, self.xl[j], self.coef[j], T, EPS, L, 0.0,
                 stream=self.st)
        self.wup(self.xl[j][:T], self.z[j][:T])

    def want_vout(self, j):
        if self.case != "done":
            return torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
        return (self.rows[j] - self.mfix[j][:T]).to(torch.bfloat16)


SA, SB = Station("A"), Station("B")
SS = {"A": SA, "B": SB}


def chain_eager():
    for w in "AB":                                           # (a new forward's number for the messages)
        with torch.cuda.stream(SS[w].st):
            SS[w].ls.seq.add_(1)
    for j, L in enumerate(layers):                           # phase 1 (both stations' takes and sends)
        for w in "AB":
            with torch.cuda.stream(SS[w].st):
                SS[w].phase1(j, L)
    for j, L in enumerate(layers):                           # phase 2
        for w in "AB":
            with torch.cuda.stream(SS[w].st):
                SS[w].phase2(j, L, f1[w][j])
    torch.cuda.synchronize()


def cmp_chain(name):
    good = True
    nz = 0
    rel = []
    for j in range(len(layers)):
        a, b = SA, SB
        same = all(eqb(x[j][:T], y[j][:T]) for x, y in ((a.vsum, b.vsum), (a.u, b.u), (a.xl, b.xl))) and \
            torch.equal(a.coef[j][:T], b.coef[j][:T]) and torch.equal(a.z[j][:T], b.z[j][:T])
        sent = eqb(a.vout[j][:T], a.want_vout(j)) and eqb(b.vout[j][:T], b.want_vout(j))
        vs = eqb(a.vsum[j][:T], bf16_sum(a.want_vout(j), b.want_vout(j)))
        good &= same and sent and vs and eqb(a.u[j][:T], u_ref[j])
        has = a.coef[j][:T, 0] > 0
        nz += int(has.sum())
        if bool(has.any()):                                  # the correction against the definition, through the GEMV
            u = a.u[j][:T].float()
            v = a.vsum[j][:T].float()

            def up_norm(x):
                xn = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)).to(torch.bfloat16) * gn
                return Wup(xn.to(torch.bfloat16), torch.empty((T, N), dtype=torch.float32, device=dev))
            d = (up_norm(u + v) - up_norm(u))[has]
            got = (a.z[j][:T] + a.coef[j][:T, 1:2] * yrs["A"][j].float())[has]
            rel.append(float((got - d).norm() / d.norm().clamp_min(1e-12)))
    check(f"{name}: A == B (sum, u, xl, coefficients, z), each station sent its rows less its mean share or zeros, the "
          f"sum is theirs; {nz} rows with a share; z + cb y_r against up(norm(u + v)) - up(norm(u)): rel. error max "
          f"{max(rel) if rel else 0:.2e}; status A {A.status.tolist()} B {B.status.tolist()}",
          good and (not rel or max(rel) < 5e-2) and bad(A) == 0 and bad(B) == 0)


for ca, cb in (("done", "done"), ("late", "done"), ("done", "late"), ("late", "late"), ("none", "done")):
    SA.jobs(ca)
    SB.jobs(cb)
    s0 = {w: SS[w].state.clone() for w in "AB"}
    lc0 = {w: SS[w].lcount.clone() for w in "AB"}
    t0 = time.time()
    chain_eager()
    dt = time.time() - t0
    cnt = {w: (SS[w].state - s0[w]).tolist() for w in "AB"}
    want = {"done": 4, "late": 5, "none": 7}                 # STATE_WORDS: n_added 4, n_timeout 5, n_empty 7
    lcw = {"done": [1, 1], "late": [1, 0], "none": [0, 0]}   # per layer: taken, landed
    counted = all(cnt[w][want[c]] == len(layers) and int(SS[w].state[1]) == 0 and int(SS[w].state[13]) == 0 and
                  all((SS[w].lcount[L] - lc0[w][L]).tolist() == lcw[c] for L in layers)
                  for w, c in (("A", ca), ("B", cb)))
    cmp_chain(f"chain, A {ca}, B {cb} ({dt * 1e3:.0f} ms for 92 layers; the takes counted {counted})")
    ok &= counted

# ------------------------------------------------------------------------------------------------------- graphs
SA.jobs("done")
SB.jobs("late")
graphs = {}
for w in "AB":
    S_ = SS[w]
    g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=S_.st):
        S_.ls.seq.add_(1)
        for j, L in enumerate(layers):
            S_.phase1(j, L)
    with torch.cuda.graph(g2, stream=S_.st):
        for j, L in enumerate(layers):
            S_.phase2(j, L, f1[w][j])
    graphs[w] = (g1, g2)
torch.cuda.synchronize()
good = True
for rep, (ca, cb) in enumerate((("done", "late"), ("late", "done"), ("done", "done"), ("late", "late"), ("done", "late"))):
    SA.jobs(ca)
    SB.jobs(cb)
    torch.cuda.synchronize()
    for w in "AB":
        graphs[w][0].replay()
    for w in "AB":
        graphs[w][1].replay()
    torch.cuda.synchronize()
    eager = {w: [(SS[w].vsum[j][:T].clone(), SS[w].z[j][:T].clone()) for j in range(len(layers))] for w in "AB"}
    for w, c in (("A", ca), ("B", cb)):
        good &= all(eqb(SS[w].vout[j][:T], SS[w].want_vout(j)) for j in range(len(layers)))
    good &= all(eqb(SA.vsum[j][:T], SB.vsum[j][:T]) and torch.equal(SA.z[j][:T], SB.z[j][:T]) and
                torch.equal(SA.coef[j][:T], SB.coef[j][:T]) and eqb(SA.u[j][:T], u_ref[j]) for j in range(len(layers)))
    chain_eager()                                            # the same case eagerly: the same bits
    good &= all(eqb(SS[w].vsum[j][:T], eager[w][j][0]) and torch.equal(SS[w].z[j][:T], eager[w][j][1])
                for w in "AB" for j in range(len(layers)))
check(f"graphs: the chain captured per station in two phases, 5 replays with the pools' cases changed between them: "
      f"each station's rows or zeros as its pool did, A == B everywhere, the same bits as eager; status A "
      f"{A.status.tolist()} B {B.status.tolist()}", good and bad(A) == 0 and bad(B) == 0)
check(f"late messages sent: A {A.lt_sent}, B {B.lt_sent}; {A.line()[:160]}", A.lt_sent == B.lt_sent > 0)
print("LATE LS: ALL PASS" if ok else "LATE LS: FAILED", flush=True)
sys.exit(0 if ok else 1)
