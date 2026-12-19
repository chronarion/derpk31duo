"""latetier.LsTier (K31_LATE with K31_LS, docs/late-tier.md) end to end on the CPU, two stations in one process: late.cu's
kernels compiled for the host (build_late.sh emu), the Triton kernels in Triton's interpreter, each station's own
stand-in pool (late_fakepool.py) and bank map (the experts it owns, as K31_BANK_OWN gives), a stand-in lockstep (the
late message: a dict both stations' threads meet at, summed as k_x_recv sums; the lean slot: the peer's partial in the
flow layout), and the receiver's y_r written as k_up_flow writes it. Checks, exit 0 = PASS:
  S1 the lean receiver's path, post -> arm -> after_receiver -> join, both pools done: the two stations' joined
     outputs bit for bit equal; the landed delta against up(norm(u + v)) - up(norm(u)) in float64, v = both stations'
     rows less their mean shares
  S2 the same with A's job dropped by its pool: A sends zeros and lands B's rows with B; both equal; the delta B's
     rows' alone; the counters (A a timeout, B a landing)
  S3 the transform's path, post -> rot -> join (u the transform's input): both stations equal, and equal to S1's
     joined outputs (the same rows, u and y)
  S4 a split batch's call posts nothing (nothing armed, no message); without the lockstep this forward (HOME) the
     single-station form: no message, the station's own rows
  S5 start-up's eager warm-up (the lockstep not live): nothing armed, no message, the single station's form
  S6 a block-end landing (layer 11 ends an AttnRes block): layer 12's join adds the share into the saved block
     res[:, 1, :] on both stations, A == B bit for bit, the attention output and the other blocks untouched, and its
     plain kernel (the fence) follows the add, at a block end only (window LTF: the MoE input mix read the block
     while the add still wrote it). The race itself needs the GPU; this checks the order and the bits.
  S7 K31_LATE_MISS_RANK's station: its take asks for no layer's job, so it sends zeros though its pool served; both
     stations land the other's rows alone, A == B bit for bit; the missing station counts "no job"
  S8 K31_LATE_LAG=2 (the layer-and-a-half form): layers 4, 5 and 6 post, each layer's u and y_r its own; job 4's chain
     runs at 5's receiver and lands at 6's join, job 5's at 6's receiver and 7's join, into the attention outputs: A == B
     bit for bit, each landing against its own job's float64 definition; the per-layer counts (taken, landed)
  S9 the same at a block's end: jobs 10 and 11 land at 12 and 13 into the stored block res[:, 1] (the runner's
     stored_at = 12), the attention outputs and the other blocks untouched, A == B, two fences
  S10 the two tag words: after layers 4 and 5 posted, the state's tag holds job 4's and tag2 job 5's; job 4's take
     clears tag alone
  S11 the last layers: with the last MoE layer 7, layer 6 posts no job (nothing lands past 7) and 7's join leaves
     nothing open (every forward ends with the late stream joined)
    docker run --rm -v "$PWD":/w -w /w -e PYTHONPATH=/w/engine --entrypoint python3 vllm/vllm-openai:kimi-k31 \\
        engine/tests/test_late_lstier_cpu.py                                                   ("LATE LSTIER CPU: PASS")
"""
import contextlib
import os
import sys
import threading
import time
import types

os.environ["TRITON_INTERPRET"] = "1"
os.environ["K31_LATE_BOUND_US"] = "300000"        # (the stand-in pool is a Python thread: a missed job waits 0.3 s)
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from k31_engine import late, latetier  # noqa: E402
import late_fakepool as fp  # noqa: E402
import late_testlib as tl_  # noqa: E402

EMU = os.environ.get("LATE_EMU_LIB", "build/late/liblate_emu.so")
if not os.path.exists(EMU):
    print(f"LATE LSTIER CPU: SKIPPED ({EMU} is not built: engine/k31_engine/csrc/build_late.sh emu)")
    sys.exit(0)
torch.set_num_threads(1)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


class _St:                                   # torch.cuda stand-ins: everything runs in order on the CPU
    cuda_stream = 0

    def wait_stream(self, s):
        pass

    def wait_event(self, e):
        pass


class _Ev:
    def record(self, stream=None):
        pass

    def query(self):
        return True


torch.cuda.Stream = lambda *a, **k: _St()
torch.cuda.Event = lambda *a, **k: _Ev()
torch.cuda.stream = lambda s: contextlib.nullcontext()
torch.cuda.current_stream = lambda *a, **k: _St()
torch.Tensor.pin_memory = lambda self, *a, **k: self
NS = _St()
lib = latetier.Lib(EMU)
H, MT, FKB = late.H, late.MAXT, 16


class _Norm:                                  # vLLM's RMSNorm: (x * rsqrt(mean(x^2) + eps)) * weight in float32
    def __init__(self, w, eps):
        self.weight, self.variance_epsilon = w, eps

    def __call__(self, x):
        xf = x.float()
        return ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)) *
                self.weight.float()).to(x.dtype)


class _I8:                                    # stand-in for w8i.I8W: y = x @ W^T
    def __init__(self, W):
        self.W = W

    def __call__(self, x, out=None):
        y = x.float() @ self.W.t()
        if out is None:
            return y.to(torch.bfloat16)
        out.copy_(y)
        return out


class _Up:
    def __init__(self, W):
        self._k31_i8 = (_I8(W), W.shape[0])

    def __call__(self, x):
        return self._k31_i8[0](x), None


class _Rot:
    def __init__(self, W, gw, eps):
        self.norm, self.up_proj = _Norm(gw, eps), _Up(W)


def flow_pack(rows: torch.Tensor) -> np.ndarray:
    """[T, 3584] bf16 in the lean slot's flow layout (as test_late_ls_cpu.py builds it from rtxband_fused.cu's rule)"""
    T = rows.shape[0]
    chunk = T * FKB * 64 + 16
    out = np.zeros(7 * chunk + 64, dtype=np.uint8)
    w = rows.contiguous().view(torch.int32).numpy().reshape(T, H // 2)
    for t in range(T):
        for kb in range(H // 32):
            base = (kb // FKB) * chunk + ((kb % FKB) * T + t) * 64
            for q in range(4):
                for k in range(4):
                    out[base + 16 * q + 4 * k:base + 16 * q + 4 * k + 4] = \
                        np.frombuffer(np.int32(w[t, kb * 16 + 4 * k + q]).tobytes(), np.uint8)
    return out


KLOCK = threading.Lock()


class _Serial:
    """the emulated kernels one at a time: late_emu.h runs one block at a time (its barriers and __shared__ are
    process-wide), and the two stations' threads share it here (a receive's wait for the peer is outside the lock)"""

    def __init__(self, lib_):
        self._lib = lib_

    def __getattr__(self, name):
        a = getattr(self._lib, name)
        if not callable(a):
            return a

        def f(*args, **kw):
            with KLOCK:
                return a(*args, **kw)
        return f


class Wire:
    """the late messages in flight: (receiver, layer, call) -> the rows its peer sent"""

    def __init__(self):
        self.cv = threading.Condition()
        self.msgs = {}


class FakeLs:
    """the lockstep's late slot and lean landing for one station (the parts LsTier uses)"""

    def __init__(self, me, wire, landing):
        self.me, self.peer, self.wire = me, ("B" if me == "A" else "A"), wire
        self.landing = landing
        self.yr = None
        self.sent = 0
        self.serving = True
        self.up = types.SimpleNamespace(duo_up_set_yr=self._set_yr)

    def _set_yr(self, p):
        self.yr = p

    def live(self):
        return self.serving

    def lean_landing(self, idx, call):
        return self.landing.ctypes.data

    def late_slot(self, idx, call):                 # (K31_LATE_SENDFUSE: the take writes the message's rows here)
        if not hasattr(self, "slots"):
            self.slots = {}
        b = self.slots.setdefault((idx, call), torch.full((late.MAXT, H), float("nan")).bfloat16())
        return b.data_ptr()

    def late_send(self, idx, call, v, stream, fused=False):
        m = self.slots[(idx, call)][:v.shape[0]].clone() if fused else v.clone()   # (fused: what the slot holds)
        with self.wire.cv:
            self.wire.msgs[(self.peer, idx, call)] = m
            self.wire.cv.notify_all()
        self.sent += 1
        self.fused = getattr(self, "fused", 0) + int(fused)
        self.last_sent = getattr(self, "last_sent", {})
        self.last_sent[(idx, call)] = m

    def late_recv(self, idx, call, v_own, out, stream):
        with self.wire.cv:
            if not self.wire.cv.wait_for(lambda: (self.me, idx, call) in self.wire.msgs, timeout=60):
                raise RuntimeError(f"{self.me}: no late message for layer {idx}")
            peer = self.wire.msgs.pop((self.me, idx, call))
        out.copy_((v_own.float() + peer.float()).to(torch.bfloat16))     # (k_x_recv: one float add, one rounding)


class _Layer:
    pass


g = torch.Generator().manual_seed(91)
T, L, EPS = 5, 4, 1e-6
gwt = (torch.rand(H, generator=g) * 1.5 + 0.25).bfloat16()
Wup = torch.randn(7168, H, generator=g) * 0.01
rot = _Rot(Wup, gwt, EPS)
row, bmap, _ = tl_.rand_maps(g, 200, 400)
cut_mean = (torch.randn(late.E, H, generator=g) * 0.02).bfloat16()
bnk = torch.nonzero(bmap >= 0).flatten()
res_ids = torch.nonzero(row >= 0).flatten()
ids = torch.stack([torch.cat([bnk[torch.randperm(len(bnk), generator=g)[:6]],
                              res_ids[torch.randperm(len(res_ids), generator=g)[:10]]]) for _ in range(T)]).to(torch.int32)
w = torch.rand(T, 16, generator=g) * 0.3 + 0.01
rows_u = torch.where(row[ids.long()] >= 0, row[ids.long()], -1).to(torch.int32)
x = (torch.randn(T, H, generator=g) * 0.5).bfloat16()                 # the call's latent rows (replicated)
fin = {"A": (torch.randn(T, H, generator=g) * 0.5).bfloat16(), "B": (torch.randn(T, H, generator=g) * 0.5).bfloat16()}
u = (fin["A"].float() + fin["B"].float()).bfloat16()                  # the receiver's u
y_r = rot.up_proj(rot.norm(u))[0]                                     # the receiver's routed output (bf16)
shared = (torch.randn(T, 7168, generator=g) * 0.2).bfloat16()
attn = (torch.randn(T, 7168, generator=g) * 0.4).bfloat16()
res = torch.zeros(T, 8, 7168, dtype=torch.bfloat16)
owner = (torch.arange(late.E) % 2)                                    # expert e: A's when even
nrec = int(bmap.max()) + 1


class _Bank(dict):
    shape = (nrec, late.REC_BYTES)

    def __missing__(self, k):
        v = tl_.synth_records(1, 2000 + k)[0]
        self[k] = v
        return v


BANK = _Bank()                                                        # (record k is the same expert on either station)


def station(who):
    s = types.SimpleNamespace(who=who)
    s.lay = _Layer()
    s.lay.idx, s.lay.row_map, s.lay.band_map, s.lay.cut_mean = L, row, None, cut_mean
    s.lay.bank_map = torch.where(owner == (0 if who == "A" else 1), bmap, torch.full_like(bmap, -1))
    s.seg = latetier.Segment(lib)
    s.tier = latetier.LsTier(torch.device("cpu"), _Serial(lib), s.seg, None)
    s.tier.cfg = {L: (4, 0, 16, 1e6), L + 1: (4, 0, 16, 1e6)}
    return s


WIRE = Wire()
S = {w_: station(w_) for w_ in "AB"}
for w_ in "AB":
    S[w_].ls = FakeLs(w_, WIRE, flow_pack(fin["B" if w_ == "A" else "A"]))
    S[w_].tier.attach(S[w_].ls, (lambda ls_: (lambda: ls_))(S[w_].ls))


def post_both(drop=()):
    pools = {}
    for w_ in "AB":
        s = S[w_]
        pools[w_] = fp.FakePool(s.seg, {L: BANK})
        if w_ in drop:
            pools[w_].drop.add(int(s.tier.st[0]) + 1)
        pools[w_].start()
        s.tier.post(s.lay, x, ids, w, rows_u, NS)
    for w_ in "AB":
        if w_ not in drop and not pools[w_].wait_served(1):
            raise RuntimeError(f"{w_}'s pool did not serve")
    return pools


def in_threads(fn):
    errs = []

    def run(w_):
        try:
            fn(w_)
        except Exception as ex:  # noqa: BLE001
            errs.append(ex)
    ths = [threading.Thread(target=run, args=(w_,)) for w_ in "AB"]
    for t_ in ths:
        t_.start()
    for t_ in ths:
        t_.join()
    if errs:
        raise errs[0]


def reference(drop=()):
    """v = the sum of the stations' rows less their mean shares (float64, a dropped station adds nothing); delta"""
    v = torch.zeros(T, H, dtype=torch.float64)
    for w_ in "AB":
        if w_ in drop:
            continue
        s = S[w_]
        lslot, lw, lmask, _ = late.plan_reference(ids, w, row, s.lay.bank_map, rows_u, 0, 16, 4)
        rows_p = torch.from_numpy(s.seg.rows(int(s.tier.st[0]) % 4, T).copy()).double()
        v += rows_p - late.mean_reference(lmask, ids, w, cut_mean)
    return v, late.delta_reference(u.float(), v.float(), gwt.float(), EPS, Wup)


def joined():
    return {w_: S[w_].tier.join(L + 1, attn.clone(), res.clone()) for w_ in "AB"}


def receiver_path(drop=()):
    pools = post_both(drop)
    armed = True
    for w_ in "AB":
        s = S[w_]
        armed &= bool(s.tier.arm(L, T)) and s.ls.yr == s.tier.yr.data_ptr()
        s.tier.yr[:T].copy_(y_r)                             # (what k_up_flow stores at the armed pointer)
    in_threads(lambda w_: S[w_].tier.after_receiver(L, fin[w_], rot, rot.up_proj._k31_i8, True, NS))
    for p in pools.values():
        p.stop()
    v, dref = reference(drop)
    snap = {w_: (S[w_].tier.z[:T].clone(), S[w_].tier.coef[:T].clone()) for w_ in "AB"}
    return armed, joined(), snap, dref


# S1
before = {w_: dict(S[w_].tier.counters()) for w_ in "AB"}
armed, out1, snap1, dref1 = receiver_path()
z, cf = snap1["A"]
d32 = z + cf[:, 1:2] * y_r.float()
r1 = rel(torch.where(cf[:, :1] > 0, d32, torch.zeros_like(d32)), dref1)
same1 = torch.equal(out1["A"].view(torch.int16), out1["B"].view(torch.int16)) and \
    all(torch.equal(snap1["A"][k], snap1["B"][k]) for k in range(2))
check("S1 the receiver's path, both pools done: A == B bit for bit (joined outputs, z, coefficients)",
      armed and same1 and r1 < 3e-2 and S["A"].ls.sent == S["B"].ls.sent == 1,
      f"(armed {armed}; delta against the float64 definition rel {r1:.1e}; {int((cf[:, 0] > 0).sum())} rows with a share)")

# S2: A's job dropped
armed2, out2, snap2, dref2 = receiver_path(drop=("A",))
z2, cf2 = snap2["A"]
d2 = z2 + cf2[:, 1:2] * y_r.float()
r2 = rel(torch.where(cf2[:, :1] > 0, d2, torch.zeros_like(d2)), dref2)
cA, cB = S["A"].tier.counters(), S["B"].tier.counters()
cnt = (cA["n_timeout"] - before["A"]["n_timeout"] == 1 and cA["n_added"] - before["A"]["n_added"] == 1 and
       cB["n_added"] - before["B"]["n_added"] == 2)
same2 = torch.equal(out2["A"].view(torch.int16), out2["B"].view(torch.int16)) and \
    all(torch.equal(snap2["A"][k], snap2["B"][k]) for k in range(2))
check("S2 A's job dropped: A sends and lands zeros, B its rows; A == B bit for bit; the delta B's rows' alone",
      armed2 and same2 and r2 < 3e-2 and cnt, f"(rel {r2:.1e}; counters A {cA['n_added']} added / {cA['n_timeout']} "
      f"timeouts, B {cB['n_added']} added)")

# S3: the transform's path (u the transform's input), the same rows as S1
pools = post_both()
outs = {}
in_threads(lambda w_: outs.__setitem__(w_, S[w_].tier.rot(rot, u, shared.clone(), lambda: None)))
for p in pools.values():
    p.stop()
out3 = joined()
y_on = (shared.float() + y_r.float()).bfloat16()
check("S3 the transform's path: A == B bit for bit, equal to S1's joined outputs; the on-time output shared + y",
      torch.equal(out3["A"].view(torch.int16), out3["B"].view(torch.int16)) and
      torch.equal(out3["A"].view(torch.int16), out1["A"].view(torch.int16)) and
      all(torch.equal(outs[w_], y_on) for w_ in "AB"))

# S4: a split batch's call; HOME
sent0 = S["A"].ls.sent
s = S["A"]
s.tier.post(s.lay, x, ids, w, rows_u, NS, call=1, sub=True)
nothing = s.tier.sent is None and not s.tier.arm(L, T)
s.tier.ls_now = lambda: None                                          # HOME: no lockstep this forward
pool = fp.FakePool(s.seg, {L: BANK})
pool.start()
s.tier.post(s.lay, x, ids, w, rows_u, NS)
pool.wait_served(1)
home = s.tier.rot(rot, u, shared.clone(), lambda: None)
pool.stop()
got = s.tier.join(L + 1, attn.clone(), res.clone())
check("S4 a split batch's call posts nothing and arms nothing; HOME: the single-station form (no message, own rows)",
      nothing and home is not None and S["A"].ls.sent == sent0 and got is not None)

# S5: start-up's eager warm-up (the lockstep not live yet): the single station's form, no message, nothing armed
s = S["B"]
s.ls.serving = False
sent0 = s.ls.sent
pool = fp.FakePool(s.seg, {L: BANK})
pool.start()
s.tier.post(s.lay, x, ids, w, rows_u, NS)
pool.wait_served(1)
unarmed = not s.tier.arm(L, T)
warm = s.tier.rot(rot, u, shared.clone(), lambda: None)
pool.stop()
got5 = s.tier.join(L + 1, attn.clone(), res.clone())
check("S5 start-up's warm-up (not live): nothing armed, no message, the single station's form",
      unarmed and warm is not None and s.ls.sent == sent0 and got5 is not None)

# S6 (window LTF): a block-end landing. Layer 11 ends an AttnRes block, so layer 12's join adds the share into the
# saved block res[:, 1, :] (its attention output passes on untouched), then launches its plain kernel (the fence)
# before the MoE input mix can read that block. Both stations' blocks bit for bit equal, the share on rows with one,
# the other blocks untouched; the fence after the add, at a block end only (S1-S5 joined at layer 5: no fence).
LB = 11
S["A"].tier.ls_now = (lambda ls_: (lambda: ls_))(S["A"].ls)          # (S4 left A in HOME, S5 left B not live)
S["B"].ls.serving = True
fence_before = {w_: int(S[w_].tier.fence[0]) for w_ in "AB"}
pools = {}
for w_ in "AB":
    s = S[w_]
    s.lay.idx = LB
    s.tier.cfg[LB] = (4, 0, 16, 1e6)
    pools[w_] = fp.FakePool(s.seg, {LB: BANK})
    pools[w_].start()
    s.tier.post(s.lay, x, ids, w, rows_u, NS)
for w_ in "AB":
    if not pools[w_].wait_served(1):
        raise RuntimeError(f"{w_}'s pool did not serve (S6)")
armed6 = True
for w_ in "AB":
    armed6 &= bool(S[w_].tier.arm(LB, T))
    S[w_].tier.yr[:T].copy_(y_r)
in_threads(lambda w_: S[w_].tier.after_receiver(LB, fin[w_], rot, rot.up_proj._k31_i8, True, NS))
for p in pools.values():
    p.stop()
res6 = (torch.randn(T, 8, 7168, generator=g) * 0.3).bfloat16()
_add0, cur = late.add, {}


def _add_seen(dst, z_, y_, coef, out=None, pdl=None):            # the station's fence count when its add launches
    cur["seen"].append(int(cur["tier"].fence[0]))
    return _add0(dst, z_, y_, coef, out=out, pdl=pdl)


late.add = _add_seen
blk6, fence_ok, untouched = {}, True, True
for w_ in "AB":                                                   # (no message in a join: one station after the other)
    s = S[w_]
    a_, r_ = attn.clone(), res6.clone()
    cur["tier"], cur["seen"] = s.tier, []
    f0 = int(s.tier.fence[0])
    got = s.tier.join(LB + 1, a_, r_)
    fence_ok &= int(s.tier.fence[0]) == f0 + 1 and cur["seen"] == [f0]
    untouched &= got is a_ and torch.equal(a_.view(torch.int16), attn.view(torch.int16))
    blk6[w_] = r_
late.add = _add0
z6, cf6 = S["A"].tier.z[:T].clone(), S["A"].tier.coef[:T].clone()
share6 = z6 + cf6[:, 1:2] * y_r.float()
want6 = torch.where(cf6[:, :1] > 0, (res6[:, 1].float() + share6).bfloat16(), res6[:, 1])
same6 = torch.equal(blk6["A"].view(torch.int16), blk6["B"].view(torch.int16))
others6 = all(torch.equal(blk6[w_][:, k].view(torch.int16), res6[:, k].view(torch.int16)) for w_ in "AB" for k in range(8)
              if k != 1)
exact6 = torch.equal(blk6["A"][:, 1].view(torch.int16), want6.view(torch.int16))
val6 = exact6 or torch.allclose(blk6["A"][:, 1].float(), want6.float(), rtol=2.0 ** -7, atol=1e-6)   # (one BF16 step)
moved6 = int((blk6["A"][:, 1].view(torch.int16) != res6[:, 1].view(torch.int16)).any(-1).sum())
no_fence_before = all(v == 0 for v in fence_before.values())
check("S6 a block-end landing: the share into the saved block res[:, 1] on both stations, A == B bit for bit, the other "
      "blocks and the attention output untouched; the fence after the add, only at a block end",
      armed6 and same6 and others6 and untouched and fence_ok and no_fence_before and val6 and moved6 > 0,
      f"(armed {armed6}; the block equal to its float32 sum with the share {'bit for bit' if exact6 else 'within a BF16 step'}"
      f" ({val6}), {moved6} of {T} rows changed, {int((cf6[:, 0] > 0).sum())} with a share; fence before S6 "
      f"{fence_before}, after the add {fence_ok})")

# S7: K31_LATE_MISS_RANK=B's station (window LTG2's missB): B's take asks for no layer's job, so it sends zeros although
# its pool served the job; A sends its rows; both stations land A's rows alone, bit for bit equal; B counts "no job"
for w_ in "AB":
    S[w_].lay.idx = L
S["B"].tier.miss = True
c7 = {w_: dict(S[w_].tier.counters()) for w_ in "AB"}
armed7, out7, snap7, dref7 = receiver_path()
S["B"].tier.miss = False
z7, cf7 = snap7["A"]
d7 = z7 + cf7[:, 1:2] * y_r.float()
_, dref_a = reference(drop=("B",))                                             # A's rows alone
r7 = rel(torch.where(cf7[:, :1] > 0, d7, torch.zeros_like(d7)), dref_a)
cA7, cB7 = S["A"].tier.counters(), S["B"].tier.counters()
cnt7 = (cB7["n_empty"] - c7["B"]["n_empty"] == 1 and cB7["n_added"] == c7["B"]["n_added"] and
        cA7["n_added"] - c7["A"]["n_added"] == 1)
same7 = torch.equal(out7["A"].view(torch.int16), out7["B"].view(torch.int16)) and \
    all(torch.equal(snap7["A"][k], snap7["B"][k]) for k in range(2))
check("S7 the missing station's take (K31_LATE_MISS_RANK): B sends zeros though its pool served; A == B bit for bit, the "
      "delta A's rows' alone; B counts no job", armed7 and same7 and r7 < 3e-2 and cnt7,
      f"(rel {r7:.1e}; B no job +{cB7['n_empty'] - c7['B']['n_empty']}, added +{cB7['n_added'] - c7['B']['n_added']}; "
      f"A added +{cA7['n_added'] - c7['A']['n_added']})")

# ---- K31_LATE_LAG=2 (S8-S11): the layer-and-a-half form on both stations
def lag2_reset(last_moe=91):
    for w_ in "AB":
        t = S[w_].tier
        t.lag, t.last_moe, t.miss = 2, last_moe, False
        t.two = latetier.STREAMS == 2                # (K31_LATE_STREAMS: as LsTier sets it for K31_LATE_LAG=2: S_land,
        if t.two and t.stream2 is t.stream:          #  the rows sent from their slot)
            t.stream2 = torch.cuda.Stream()
        t.posted.clear()
        t.pend2.clear()
        t.lcount.zero_()
        t.ls_now = (lambda ls_: (lambda: ls_))(S[w_].ls)
        S[w_].ls.serving = True


def fin_of(L):                               # each layer's partials (so a slot taken for another layer's shows)
    return {w_: (fin[w_].float() * (1.0 + 0.07 * (L % 9))).bfloat16() for w_ in "AB"}


def u_of(L):
    f = fin_of(L)
    return (f["A"].float() + f["B"].float()).bfloat16()


def yr_of(L):
    return rot.up_proj(rot.norm(u_of(L)))[0]


LAYS = (4, 5, 6, 7, 10, 11, 12, 13)
pools2 = {}
for w_ in "AB":
    for L_ in LAYS:
        S[w_].tier.cfg[L_] = (4, 0, 16, 1e6)
    pools2[w_] = fp.FakePool(S[w_].seg, {L_: BANK for L_ in LAYS})
    pools2[w_].start()
seqs = {w_: {} for w_ in "AB"}


def post2(L):
    for w_ in "AB":
        s_ = S[w_]
        s_.lay.idx = L
        n0 = len(pools2[w_].served)
        s_.tier.post(s_.lay, x, ids, w, rows_u, NS)
        if L in s_.tier.posted:
            seqs[w_][L] = int(s_.tier.st[0])
            if not pools2[w_].wait_served(n0 + 1):
                raise RuntimeError(f"{w_}'s pool did not serve job {L}")


def receive2(L):
    """arm(L), the receiver's y_r into the armed slot, after_receiver(L) (in threads: a chain exchanges messages)"""
    armed_ = {}
    for w_ in "AB":
        t = S[w_].tier
        S[w_].ls.landing = flow_pack(fin_of(L)["B" if w_ == "A" else "A"])
        S[w_].ls.yr = None
        armed_[w_] = bool(t.arm(L, T))
        if armed_[w_] and S[w_].ls.yr is not None:          # (what k_up_flow stores at the armed pointer)
            sl = t.posted[L]["slot"]
            assert S[w_].ls.yr == t.yr2[sl].data_ptr()
            t.yr2[sl][:T].copy_(yr_of(L))
    in_threads(lambda w_: S[w_].tier.after_receiver(L, fin_of(L)[w_], rot, rot.up_proj._k31_i8, True, NS)
               if armed_[w_] else None)
    return armed_


def ref2(J):
    """job J's landing (float64 definition): v = both stations' rows of their job J less their mean shares"""
    v = torch.zeros(T, H, dtype=torch.float64)
    for w_ in "AB":
        s_ = S[w_]
        lslot, lw, lmask, _ = late.plan_reference(ids, w, row, s_.lay.bank_map, rows_u, 0, 16, 4)
        rows_p = torch.from_numpy(s_.seg.rows(seqs[w_][J] % 4, T).copy()).double()
        v += rows_p - late.mean_reference(lmask, ids, w, cut_mean)
    return late.delta_reference(u_of(J).float(), v.float(), gwt.float(), EPS, Wup)


# S8 and S10 (the engine's order within a layer: the join at its _post_attn_norm, then the post after unitk, then
# the receiver)
lag2_reset()
post2(4)
rec4 = receive2(4)                            # job 4: its u and y_r into slot 0; no chain yet
nothing5 = {w_: S[w_].tier.join(5, attn.clone(), res.clone()) for w_ in "AB"}
post2(5)
tw = {w_: (int(S[w_].tier.st[1]), int(S[w_].tier.st[13])) for w_ in "AB"}      # (tag, tag2) after 4 and 5 posted
tags_ok = all(((tw[w_][0] >> 8) & 0xFF) == 4 and ((tw[w_][1] >> 8) & 0xFF) == 5 for w_ in "AB")
rec5 = receive2(5)                            # job 4's chain (its take: slot 0), then 5's u and y_r into slot 1
cleared = all(int(S[w_].tier.st[1]) == 0 and int(S[w_].tier.st[13]) == tw[w_][1] for w_ in "AB")
check("S10 the two tag words: tag job 4's and tag2 job 5's after both posted; job 4's take clears tag alone",
      tags_ok and cleared, f"(tag / tag2 layers {[((x_ >> 8) & 255, (y_ >> 8) & 255) for x_, y_ in tw.values()]})")


def landed(at):
    """join(at) on both stations; the share it added (out - attn, float32 before nothing: z + cb y on rows with one)"""
    o = {w_: S[w_].tier.join(at, attn.clone(), res.clone()) for w_ in "AB"}
    zc = (S["A"].tier.z[:T].clone(), S["A"].tier.coef[:T].clone())
    return o, zc


out6, zc6 = landed(6)                         # job 4 lands here
post2(6)
rec6 = receive2(6)                            # job 5's chain, 6's u and y_r into slot 0
out7, zc7 = landed(7)                         # job 5 lands here
same8 = all(torch.equal(o["A"].view(torch.int16), o["B"].view(torch.int16)) for o in (out6, out7))
untouched5 = all(torch.equal(v_.view(torch.int16), attn.view(torch.int16)) for v_ in nothing5.values())
r8 = []
for (z_, cf_), J in ((zc6, 4), (zc7, 5)):
    d_ = z_ + cf_[:, 1:2] * yr_of(J).float()
    r8.append(rel(torch.where(cf_[:, :1] > 0, d_, torch.zeros_like(d_)), ref2(J)))
lc = S["A"].tier.lcount.tolist()
counts8 = lc[4] == [1, 1] and lc[5] == [1, 1] and lc[6] == [0, 0]
check("S8 the layer-and-a-half form: job 4 lands at 6's join, job 5 at 7's (5's join adds nothing), A == B bit for "
      "bit, each landing against its own job's definition; per-layer counts", all(rec4.values()) and all(rec5.values())
      and all(rec6.values()) and same8 and untouched5 and max(r8) < 3e-2 and counts8 and 6 in S["A"].tier.posted,
      f"(rel {r8[0]:.1e} / {r8[1]:.1e}; counts 4 {lc[4]}, 5 {lc[5]}, 6 {lc[6]}; job 6 waits for 7's receiver)")

# S9: a block's end (jobs 10 and 11 into the stored block 1 at 12 and 13)
lag2_reset()
post2(10)
receive2(10)
S["A"].tier.join(11, attn.clone(), res.clone())
S["B"].tier.join(11, attn.clone(), res.clone())
post2(11)
receive2(11)                                  # job 10's chain
f0 = {w_: int(S[w_].tier.fence[0]) for w_ in "AB"}
res9 = (torch.randn(T, 8, 7168, generator=g) * 0.3).bfloat16()
r9 = {w_: res9.clone() for w_ in "AB"}
a12 = {w_: attn.clone() for w_ in "AB"}
o12 = {w_: S[w_].tier.join(12, a12[w_], r9[w_]) for w_ in "AB"}           # job 10 into res[:, 1] (12 >= stored_at 12)
z10, cf10 = S["A"].tier.z[:T].clone(), S["A"].tier.coef[:T].clone()
blk10 = {w_: r9[w_][:, 1].clone() for w_ in "AB"}
receive2(12)                                  # job 11's chain (12 posted nothing: the previous job's alone)
a13 = {w_: attn.clone() for w_ in "AB"}
o13 = {w_: S[w_].tier.join(13, a13[w_], r9[w_]) for w_ in "AB"}           # job 11 into res[:, 1] (13 > 12)
z11, cf11 = S["A"].tier.z[:T].clone(), S["A"].tier.coef[:T].clone()


def block_ok(before, after, z_, cf_, J):
    """the stored block after a landing: its float32 sum with the share, within one BF16 step; the share itself
    against job J's definition"""
    sh_ = z_ + cf_[:, 1:2] * yr_of(J).float()
    want = torch.where(cf_[:, :1] > 0, (before.float() + sh_).bfloat16(), before)
    near = torch.equal(after.view(torch.int16), want.view(torch.int16)) or \
        torch.allclose(after.float(), want.float(), rtol=2.0 ** -7, atol=1e-6)
    return near, rel(torch.where(cf_[:, :1] > 0, sh_, torch.zeros_like(sh_)), ref2(J))


ok10, d10 = block_ok(res9[:, 1], blk10["A"], z10, cf10, 10)
ok11, d11 = block_ok(blk10["A"], r9["A"][:, 1], z11, cf11, 11)
same9 = torch.equal(r9["A"].view(torch.int16), r9["B"].view(torch.int16))
others9 = all(torch.equal(r9[w_][:, k].view(torch.int16), res9[:, k].view(torch.int16)) for w_ in "AB" for k in range(8)
              if k != 1)
untouched9 = all(o12[w_] is a12[w_] and o13[w_] is a13[w_] and torch.equal(a12[w_].view(torch.int16), attn.view(torch.int16))
                 and torch.equal(a13[w_].view(torch.int16), attn.view(torch.int16)) for w_ in "AB")
fences9 = all(int(S[w_].tier.fence[0]) == f0[w_] + 2 for w_ in "AB")
check("S9 a block's end: jobs 10 and 11 land at 12 and 13 into the stored block res[:, 1]; A == B; the attention outputs "
      "and the other blocks untouched; two fences", same9 and others9 and untouched9 and fences9 and ok10 and ok11 and
      max(d10, d11) < 3e-2, f"(the block within a BF16 step of its float32 sum {ok10} / {ok11}; the shares against "
      f"their jobs' definitions rel {d10:.1e} / {d11:.1e})")

# S11: the last layers
lag2_reset(last_moe=7)
post2(5)
receive2(5)
S["A"].tier.join(6, attn.clone(), res.clone())
S["B"].tier.join(6, attn.clone(), res.clone())
post2(6)                                      # 6 + 2 > 7: no job
no6 = all(6 not in S[w_].tier.posted for w_ in "AB")
receive2(6)                                   # job 5's chain (the previous job's alone)
o7 = {w_: S[w_].tier.join(7, attn.clone(), res.clone()) for w_ in "AB"}
closed = all(not S[w_].tier.posted and not S[w_].tier.pend2 for w_ in "AB")
check("S11 the last layers: layer 6 posts nothing with the last MoE layer 7; 7's join lands job 5 and leaves nothing "
      "open", no6 and closed and torch.equal(o7["A"].view(torch.int16), o7["B"].view(torch.int16)))
for p_ in pools2.values():
    p_.stop()

# ---- K31_LATE_ANY (S12, S13): the anytime job at a layer and a half. The post marks every candidate (late_post), the
# pool publishes prefixes record by record with its mean share in them (the stand-in's anytime path), the take copies
# the prefix it finds (late_takep). S13: the same job landed behind 6's in_proj (K31_LATE_LAND=attn)
latetier.ANY, latetier.POST_AT, latetier.CAP = True, "unitk", 4
for w_ in "AB":
    pools2[w_] = fp.FakePool(S[w_].seg, {L_: BANK for L_ in LAYS}, means={L_: cut_mean for L_ in LAYS})
    pools2[w_].start()


def any_run(land_at):
    latetier.LAND_AT = land_at
    lag2_reset()
    for w_ in "AB":
        S[w_].tier.land_pend.clear()
        S[w_].tier.lhist.zero_()
        S[w_].tier.kda_layers = {6, 7}
    post2(4)
    receive2(4)
    for w_ in "AB":
        S[w_].tier.join(5, attn.clone(), res.clone())
    post2(5)
    receive2(5)                                   # job 4: its take and message (and with "recv" its landing)
    pend = {w_: 4 in S[w_].tier.land_pend for w_ in "AB"}
    if land_at == "attn":
        in_threads(lambda w_: S[w_].tier.attn_hook(6, NS))
    o, zc = landed(6)
    ks = {w_: len(pools2[w_].orders[seqs[w_][4]]) for w_ in "AB"}
    v = torch.zeros(T, H)
    for w_ in "AB":
        v += torch.from_numpy(S[w_].seg.prefix(seqs[w_][4] % 4, ks[w_], T).copy()).view(torch.bfloat16).float()
    ref = late.delta_reference(u_of(4).float(), v, gwt.float(), EPS, Wup)
    z_, cf_ = zc
    d_ = z_ + cf_[:, 1:2] * yr_of(4).float()
    r_ = rel(torch.where(cf_[:, :1] > 0, d_, torch.zeros_like(d_)), ref)
    lh = S["A"].tier.lhist[4].tolist()
    return o, r_, ks, pend, lh


o12, r12, k12, pend12, lh12 = any_run("recv")
same12 = torch.equal(o12["A"].view(torch.int16), o12["B"].view(torch.int16))
check("S12 the anytime job: the take lands the pool's last prefix (every candidate posted, ordered and capped by the "
      "pool, its mean share in the prefix); A == B bit for bit; the landing against the definition with v = both "
      "stations' prefixes; the take's histogram", same12 and r12 < 3e-2 and min(k12.values()) >= 1 and
      not any(pend12.values()) and lh12[0] == 1 and lh12[1 + k12["A"]] == 1,
      f"(records A {k12['A']} B {k12['B']}; rel {r12:.1e}; layer 4's histogram {lh12[:6]})")
o13, r13, k13, pend13, _lh13 = any_run("attn")
same13 = torch.equal(o13["A"].view(torch.int16), o13["B"].view(torch.int16)) and \
    torch.equal(o13["A"].view(torch.int16), o12["A"].view(torch.int16))
check("S13 K31_LATE_LAND=attn: job 4 taken and sent at 5's receiver, received and landed behind 6's in_proj (attn_hook); "
      "the same bits as S12", same13 and all(pend13.values()) and r13 < 3e-2 and
      all(not S[w_].tier.land_pend for w_ in "AB"), f"(rel {r13:.1e})")


def any_prefix_ref(J, ks):
    """job J's landing against its definition: v = each station's prefix of ks[w] records (none: zeros)"""
    v = torch.zeros(T, H)
    for w_ in "AB":
        if ks[w_] >= 1:
            v += torch.from_numpy(S[w_].seg.prefix(seqs[w_][J] % 4, ks[w_], T).copy()).view(torch.bfloat16).float()
    return late.delta_reference(u_of(J).float(), v, gwt.float(), EPS, Wup)


# S14: the stations take different prefixes (B's pool slow: none of its records done when the take looks)
latetier.LAND_AT = "recv"
lag2_reset()
for w_ in "AB":
    S[w_].tier.lhist.zero_()
pools2["B"].rec_delay_s = 8.0
nB0 = len(pools2["B"].served)
for L_ in (4, 5):
    for w_ in "AB":
        s_ = S[w_]
        s_.lay.idx = L_
        n0 = len(pools2[w_].served)
        s_.tier.post(s_.lay, x, ids, w, rows_u, NS)
        seqs[w_][L_] = int(s_.tier.st[0])
        if w_ == "A" and not pools2[w_].wait_served(n0 + 1):
            raise RuntimeError("A's pool did not serve")
    if L_ == 4:
        receive2(4)
        for w_ in "AB":
            S[w_].tier.join(5, attn.clone(), res.clone())
receive2(5)                                       # job 4 taken: A at its last prefix, B at none
o14, zc14 = landed(6)
kk = {w_: [k_ for k_ in range(5) if int(S[w_].tier.lhist[4][1 + k_]) == 1] for w_ in "AB"}
k14 = {w_: (kk[w_][0] if kk[w_] else -1) for w_ in "AB"}
d14 = zc14[0] + zc14[1][:, 1:2] * yr_of(4).float()
r14 = rel(torch.where(zc14[1][:, :1] > 0, d14, torch.zeros_like(d14)), any_prefix_ref(4, k14))
check("S14 the stations take different prefixes (A its last, B none: its pool is slow): A == B bit for bit, each lands "
      "both stations' prefixes; B's taken word stops its pool", torch.equal(o14["A"].view(torch.int16),
                                                                       o14["B"].view(torch.int16))
      and k14["A"] >= 1 and k14["B"] == 0 and r14 < 3e-2, f"(k A {k14['A']} B {k14['B']}; rel {r14:.1e})")
pools2["B"].rec_delay_s = 0.0
pools2["B"].wait_served(nB0 + 2)                  # (its job 4 ends after the pause it was in, then job 5 runs)
stopped = any(q_ == seqs["B"][4] for q_, _st in pools2["B"].served) and \
    not any(q_ == seqs["B"][4] for q_, _k in pools2["B"].published)

# S15: K31_LATE_TAKE=full:2 (a test mode): the take waits for the final prefix; both stations land exactly 2 records
latetier.TAKE, latetier.CAP = "full:2", 2
o15, r15, k15, _pend15, lh15 = any_run("recv")
check("S15 K31_LATE_TAKE=full:2: each take waits for its pool's final prefix, both land exactly two records, A == B bit "
      "for bit; and S14's slow pool never published job 4 after its take", torch.equal(o15["A"].view(torch.int16),
                                                                                    o15["B"].view(torch.int16))
      and k15 == {"A": 2, "B": 2} and lh15[3] == 1 and r15 < 3e-2 and stopped,
      f"(records {k15}; rel {r15:.1e}; B's job 4 unpublished after its take {stopped})")

# S16: K31_LATE_ORACLE (window LTG3's a0, timing only): the post rings no door, every take lands one record from the
# slot's first prefix rows (here different filler on the two stations): A == B bit for bit, each landing both fillers
latetier.TAKE, latetier.CAP, latetier.ORACLE, latetier.LAND_AT = "timed", 4, True, "recv"
fills = {}
for w_, sd in (("A", 41), ("B", 42)):
    gf = torch.Generator().manual_seed(sd)
    fills[w_] = {}
    for sl in range(4):
        fills[w_][sl] = (torch.randn(MT, H, generator=gf) * 0.02).bfloat16()
        S[w_].seg.prefix(sl, 1, MT)[:] = fills[w_][sl].view(torch.int16).numpy()
lag2_reset()
for w_ in "AB":
    S[w_].tier.lhist.zero_()
served0 = {w_: len(pools2[w_].served) for w_ in "AB"}
for L_ in (4, 5):
    for w_ in "AB":
        s_ = S[w_]
        s_.lay.idx = L_
        s_.tier.post(s_.lay, x, ids, w, rows_u, NS)
        seqs[w_][L_] = int(s_.tier.st[0])
    if L_ == 4:
        receive2(4)
        for w_ in "AB":
            S[w_].tier.join(5, attn.clone(), res.clone())
receive2(5)                                       # job 4 taken at k = 1 from the filler, on both stations
o16, zc16 = landed(6)
v16 = sum(fills[w_][seqs[w_][4] % 4][:T].float() for w_ in "AB")
ref16 = late.delta_reference(u_of(4).float(), v16, gwt.float(), EPS, Wup)
d16 = zc16[0] + zc16[1][:, 1:2] * yr_of(4).float()
r16 = rel(torch.where(zc16[1][:, :1] > 0, d16, torch.zeros_like(d16)), ref16)
time.sleep(0.3)
quiet = all(len(pools2[w_].served) == served0[w_] for w_ in "AB")
lh16 = S["A"].tier.lhist[4].tolist()
check("S16 K31_LATE_ORACLE: no door rung (the pools served nothing), every take lands one record of its own filler, both "
      "stations land both fillers, A == B bit for bit", torch.equal(o16["A"].view(torch.int16), o16["B"].view(torch.int16))
      and quiet and r16 < 3e-2 and lh16[0] == 1 and lh16[2] == 1, f"(rel {r16:.1e}; layer 4's histogram {lh16[:6]})")
latetier.ANY, latetier.LAND_AT, latetier.TAKE, latetier.CAP, latetier.ORACLE = False, "recv", "timed", 4, False
for p_ in pools2.values():
    p_.stop()

# S17: K31_LATE_OPERAND (the join's add off the main stream), the classic jobs landed behind L + 2's in_proj: "block"
# adds jobs 10 and 11 into the stored block res[:, 1] there (the join's own add, the same bits, no fence); "all" also
# adds job 4 into the running sum layer 6's MoE input mix adds its attention output to in place. Each join adds nothing.
for w_ in "AB":
    pools2[w_] = fp.FakePool(S[w_].seg, {L_: BANK for L_ in LAYS})
    pools2[w_].next = int(S[w_].tier.st[0]) + 1                 # (S16's jobs were written but never announced)
    pools2[w_].start()
latetier.LAND_AT = "attn"
ok17, notes17 = True, []
_ladd = late.add                                                # (Triton's interpreter is not thread-safe: the two


def _ladd_one(*a, **k):                                         # stations' attn_hook threads add one at a time)
    with KLOCK:
        return _ladd(*a, **k)


late.add = _ladd_one
for mode in ("block", "all"):
    latetier.OPERAND = mode
    lag2_reset()
    for w_ in "AB":
        S[w_].tier.kda_layers = {6, 12, 13}
        S[w_].tier.land_pend.clear()
        S[w_].tier.n_operand = 0
    # job 4 at 6: the running sum ("all"), or the join's add into the attention output ("block")
    post2(4)
    receive2(4)
    for w_ in "AB":
        S[w_].tier.join(5, attn.clone(), res.clone())
    post2(5)
    receive2(5)
    pre6 = (torch.randn(T, 7168, generator=torch.Generator().manual_seed(61)) * 0.3).bfloat16()
    ps6 = {w_: pre6.clone() for w_ in "AB"}
    for w_ in "AB":
        S[w_].tier.note_ops(6, ps6[w_], res.clone(), False)
    in_threads(lambda w_: S[w_].tier.attn_hook(6, NS))
    zc6 = (S["A"].tier.z[:T].clone(), S["A"].tier.coef[:T].clone())
    f6 = {w_: int(S[w_].tier.fence[0]) for w_ in "AB"}
    o6 = {w_: S[w_].tier.join(6, attn.clone(), res.clone()) for w_ in "AB"}
    if any(int(S[w_].tier.fence[0]) != f6[w_] + (1 if mode == "all" else 0) for w_ in "AB"):
        ok17 = False                                           # (an operand join launches LTF's fence; the join's
        notes17.append(f"{mode} job 4 at 6: fence {f6} -> "      #  own add into the attention output does not)
                       f"{ {w_: int(S[w_].tier.fence[0]) for w_ in 'AB'} }")
    want6 = pre6.clone()
    late.add(want6, zc6[0], yr_of(4), zc6[1])                   # (the same add, in place, for the reference)
    if mode == "all":
        c = (torch.equal(ps6["A"].view(torch.int16), ps6["B"].view(torch.int16)),
             torch.equal(ps6["A"].view(torch.int16), want6.view(torch.int16)),
             all(torch.equal(o6[w_].view(torch.int16), attn.view(torch.int16)) for w_ in "AB"))
    else:
        c = (all(torch.equal(ps6[w_].view(torch.int16), pre6.view(torch.int16)) for w_ in "AB"),
             torch.equal(o6["A"].view(torch.int16), o6["B"].view(torch.int16)),
             not torch.equal(o6["A"].view(torch.int16), attn.view(torch.int16)))
    if not all(c):
        ok17 = False
        notes17.append(f"{mode} job 4 at 6: {c} (diff {float((ps6['A'].float() - want6.float()).abs().max()):.3g})")
    # jobs 10 and 11 at 12 and 13: the stored block res[:, 1] (both modes)
    lag2_reset()
    for w_ in "AB":
        S[w_].tier.land_pend.clear()
    post2(10)
    receive2(10)
    for w_ in "AB":
        S[w_].tier.join(11, attn.clone(), res.clone())
    post2(11)
    receive2(11)
    res17 = (torch.randn(T, 8, 7168, generator=torch.Generator().manual_seed(62)) * 0.3).bfloat16()
    r17 = {w_: res17.clone() for w_ in "AB"}
    f0 = {w_: int(S[w_].tier.fence[0]) for w_ in "AB"}
    for w_ in "AB":
        S[w_].tier.note_ops(12, pre6.clone(), r17[w_], True)
    in_threads(lambda w_: S[w_].tier.attn_hook(12, NS))
    z10, c10 = S["A"].tier.z[:T].clone(), S["A"].tier.coef[:T].clone()
    o12 = {w_: S[w_].tier.join(12, attn.clone(), r17[w_]) for w_ in "AB"}
    want12 = res17.clone()
    late.add(want12[:, 1, :], z10, yr_of(10), c10)
    c = (all(torch.equal(r17[w_].view(torch.int16), want12.view(torch.int16)) for w_ in "AB"),
         all(torch.equal(o12[w_].view(torch.int16), attn.view(torch.int16)) for w_ in "AB"),
         all(int(S[w_].tier.fence[0]) == f0[w_] + 1 for w_ in "AB"))       # (LTF's fence after the operand join)
    if not all(c):
        ok17 = False
        notes17.append(f"{mode} job 10 at 12: {c} (diff {float((r17['A'].float() - want12.float()).abs().max()):.3g})")
    n_op = {w_: S[w_].tier.n_operand for w_ in "AB"}
    if n_op["A"] != n_op["B"] or n_op["A"] != (2 if mode == "all" else 1):
        ok17 = False
        notes17.append(f"{mode}: operand adds {n_op}")
check("S17 K31_LATE_OPERAND: the share added behind L + 2's in_proj into its operand (the stored block: the join's own "
      "bits; 'all': the running sum, the same add), A == B bit for bit, each join adding nothing but LTF's fence",
      ok17, f"({'; '.join(notes17)})" if notes17 else "")
latetier.OPERAND, latetier.LAND_AT = "0", "recv"

# ---- S18 K31_LATE_STREAMS=2 (window LTG3b's a0 floor): a job's landing on S_land after only its take (the event the
# late stream records right after it) and main: never behind its send or the u sum (no wait for the whole late stream),
# behind L + 2's in_proj (KDA) and at L + 1's receiver (else); the landed rows as with one stream, A == B


class _LogSt(_St):
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, s):
        self.log.append((self.name, "stream", getattr(s, "name", "main")))

    def wait_event(self, e):
        self.log.append((self.name, "event", getattr(e, "src", None)))


class _LogEv(_Ev):
    def record(self, stream=None):
        self.src = getattr(stream, "name", "main")


ev0 = torch.cuda.Event
torch.cuda.Event = lambda *a, **k: _LogEv()
ok18, notes18, logs = True, [], {w_: [] for w_ in "AB"}
latetier.LAND_AT = "attn"
lag2_reset()
for w_ in "AB":
    t_ = S[w_].tier
    t_.stream, t_.stream2 = _LogSt("take", logs[w_]), _LogSt("land", logs[w_])
    t_.land_pend.clear()
    t_.kda_layers = {6}                           # job 4 lands behind 6's in_proj; job 5 (7: no KDA) at 6's receiver
post2(4)
receive2(4)
for w_ in "AB":
    S[w_].tier.join(5, attn.clone(), res.clone())
post2(5)
receive2(5)
deferred = {w_: 4 in S[w_].tier.land_pend and S[w_].tier.land_pend[4][2] is not None for w_ in "AB"}
in_threads(lambda w_: S[w_].tier.attn_hook(6, NS))
o18, zc18 = landed(6)
post2(6)
receive2(6)                                       # job 5's take, message and landing (S_land, here)
for w_ in "AB":
    lg_ = logs[w_]
    land = [x for x in lg_ if x[0] == "land"]
    c = (deferred[w_], ("land", "stream", "main") in land, sum(1 for x in land if x == ("land", "event", "take")) >= 2,
         not any(x == ("land", "stream", "take") for x in land), 5 in S[w_].tier.pend2)
    if not all(c):
        ok18 = False
        notes18.append(f"{w_}: {c} {land[:6]}")
if not torch.equal(o18["A"].view(torch.int16), o18["B"].view(torch.int16)):
    ok18 = False
    notes18.append("job 4's landing differs between A and B")
torch.cuda.Event = ev0
check("S18 K31_LATE_STREAMS=2: each landing on S_land waits for its take's event and main only (never the late stream "
      "as a whole: its send, the u sum), behind L + 2's in_proj and at L + 1's receiver; A == B", ok18,
      f"({'; '.join(notes18)})" if notes18 else "")

# ---- S19 K31_LATE_SENDFUSE=1: the take writes the message's rows into the late send slot too and the send only rings
# (the FakeLs's slot starts as NaN: a row the take did not write would land as NaN): each station's message is exactly
# the rows it lands as its own (vout2 of the job's slot), A == B; S18's jobs again with the switch on
latetier.SENDFUSE, latetier.ANY = True, True          # (the fused send is the anytime take's: S17 left ANY off)
ok19, notes19 = True, []
lag2_reset()
for w_ in "AB":
    t_ = S[w_].tier
    t_.land_pend.clear()
    t_.kda_layers = {6}
    S[w_].ls.fused = 0
post2(4)
sl4 = {w_: S[w_].tier.posted[4]["slot"] for w_ in "AB" if 4 in S[w_].tier.posted}
receive2(4)
for w_ in "AB":
    S[w_].tier.join(5, attn.clone(), res.clone())
post2(5)
receive2(5)                                       # job 4's take into vout2 and the slot, its ring-only send
in_threads(lambda w_: S[w_].tier.attn_hook(6, NS))
o19, _ = landed(6)
for w_ in "AB":
    m_ = getattr(S[w_].ls, "last_sent", {}).get((4, 0))
    c = (len(sl4) == 2, S[w_].ls.fused >= 1, m_ is not None and not bool(torch.isnan(m_.float()).any()),
         m_ is not None and w_ in sl4 and torch.equal(m_.view(torch.int16), S[w_].tier.vout2[sl4[w_]][:T].view(torch.int16)))
    if not all(c):
        ok19 = False
        notes19.append(f"{w_}: {c}")
if not torch.equal(o19["A"].view(torch.int16), o19["B"].view(torch.int16)):
    ok19 = False
    notes19.append("job 4's landing differs between A and B")
latetier.SENDFUSE, latetier.ANY = False, False
check("S19 K31_LATE_SENDFUSE=1: the take's rows written into the send slot too, the send ringing them alone: each "
      "message the rows its station lands as its own (no NaN of the unwritten slot), A == B", ok19,
      f"({'; '.join(notes19)})" if notes19 else "")

# ---- S21 the forward's end joins every late stream it forked (window LTG3c's a0, 12-17: "capturing stream has unjoined
# work": with two streams the landings' events cover the late stream only up to each take, so the last job's send was
# never joined). With the last MoE layer 7 (jobs 4 and 5; 4 behind 6's in_proj, 5 at 6's receiver on S_land): 7's join
# waits for both late streams on main and forgets them; a forward whose calls are all a split batch's (no job) forks
# neither and its end waits for neither (a stream outside a capture must not be waited for in it); a new forward
# forgets a fork an aborted one left. The capture itself needs the GPU (engine/tests/test_late_capture.py).
ok21, notes21, log21 = True, [], {w_: [] for w_ in "AB"}
cur0 = torch.cuda.current_stream
torch.cuda.Event = lambda *a, **k: _LogEv()
latetier.LAND_AT = "attn"
lag2_reset(last_moe=7)
for w_ in "AB":
    t_ = S[w_].tier
    t_.stream, t_.stream2 = _LogSt("take", log21[w_]), _LogSt("land", log21[w_])
    t_.land_pend.clear()
    t_.kda_layers = {6}
    t_.used = []
    t_.cur = -1


def main21(w_):
    return _LogSt("main", log21[w_])


def join21(at):
    o = {}
    for w_ in "AB":
        torch.cuda.current_stream = (lambda m_: (lambda *a, **k: m_))(main21(w_))
        o[w_] = S[w_].tier.join(at, attn.clone(), res.clone())
    torch.cuda.current_stream = cur0
    return o


post2(4)
receive2(4)
join21(5)
post2(5)
receive2(5)                                       # job 4's take and send on S_take; its landing behind 6's in_proj
in_threads(lambda w_: S[w_].tier.attn_hook(6, NS))
join21(6)
post2(6)                                          # 6 + 2 > 7: no job
receive2(6)                                       # job 5's take and send; its landing at once on S_land (7: no KDA)
used_before = {w_: sorted(getattr(s_, "name", "?") for s_ in S[w_].tier.used) for w_ in "AB"}
mark = {w_: len(log21[w_]) for w_ in "AB"}
o21 = join21(7)
for w_ in "AB":
    end = [x for x in log21[w_][mark[w_]:] if x[0] == "main" and x[1] == "stream"]
    c = (used_before[w_] == ["land", "take"], ("main", "stream", "take") in end, ("main", "stream", "land") in end,
         S[w_].tier.used == [], not S[w_].tier.posted and not S[w_].tier.pend2 and not S[w_].tier.land_pend)
    if not all(c):
        ok21 = False
        notes21.append(f"{w_}: {c} (forked {used_before[w_]}, main's waits at 7 {end})")
if not torch.equal(o21["A"].view(torch.int16), o21["B"].view(torch.int16)):
    ok21 = False
    notes21.append("layer 7's output differs between A and B")
# a forward of split calls only: nothing forked, the end waits for no late stream
lag2_reset(last_moe=7)
for w_ in "AB":
    S[w_].tier.used = []
    S[w_].tier.cur = -1
mark = {w_: len(log21[w_]) for w_ in "AB"}
for L_ in (4, 5, 6):
    for w_ in "AB":
        s_ = S[w_]
        s_.lay.idx = L_
        s_.tier.post(s_.lay, x, ids, w, rows_u, main21(w_), call=0, sub=True)
o21s = join21(7)
for w_ in "AB":
    waits = [x for x in log21[w_][mark[w_]:] if x[0] == "main" and x[1] == "stream"]
    if waits or S[w_].tier.used:
        ok21 = False
        notes21.append(f"{w_}: split calls only, main waited for {waits}")
# an aborted forward's fork is forgotten when the next forward starts (its first post is of an earlier layer)
S["A"].tier.used = [S["A"].tier.stream]
S["A"].tier.cur = 6
S["A"].lay.idx = 4
S["A"].tier.post(S["A"].lay, x, ids, w, rows_u, main21("A"), call=0, sub=True)
if S["A"].tier.used:
    ok21 = False
    notes21.append("a new forward kept the aborted one's fork")
torch.cuda.Event = ev0
latetier.LAND_AT = "recv"
check("S21 the forward's end joins both late streams it forked (the last job's send on S_take, its landing on S_land) "
      "and forgets them; a forward without late work waits for neither; a new forward forgets an aborted one's fork",
      ok21, f"({'; '.join(notes21)})" if notes21 else "")
latetier.LAND_AT = "recv"

# ---- S22 F1 (12-17): the anytime tier keeps noprep's path, and under K31_HQ the routing front runs on the merged
# kernel's aux stream, which main does not wait for by an event (K31_HQ_CHAIN: the stager waits for the front's word).
# So the anytime post waits for the front's event on the late stream before its kernel, at both post points (at the
# call, K31_LATE_POST=unitk, and behind MegaMoE's launch, =moe); a post given no such event waits for main only; the
# single station's form (HOME, warm-up) waits for it too.
ok22, notes22, log22 = True, [], {w_: [] for w_ in "AB"}
torch.cuda.Event = lambda *a, **k: _LogEv()
ANY0, POST0 = latetier.ANY, latetier.POST_AT
latetier.ANY = True
lag2_reset(last_moe=91)
for w_ in "AB":
    t_ = S[w_].tier
    t_.stream, t_.stream2 = _LogSt("take", log22[w_]), _LogSt("land", log22[w_])
    t_.used, t_.cur, t_.post_pend = [], -1, None
    t_.lib.post = (lambda lg_: (lambda *a, **k: lg_.append(("take", "post", None))))(log22[w_])
fev22 = _LogEv()
fev22.record(_LogSt("front", []))                 # (its src: "front")
for L_, pa_, fe_ in ((10, "unitk", fev22), (11, "moe", fev22), (12, "unitk", None)):
    latetier.POST_AT = pa_
    for w_ in "AB":
        s_, t_ = S[w_], S[w_].tier
        s_.tier.cfg[L_] = (4, 0, 16, 1e6)
        m0 = len(log22[w_])
        s_.lay.idx = L_
        t_.post(s_.lay, x, ids, w, rows_u, _LogSt("main", log22[w_]), front_ev=fe_)
        if pa_ == "moe":
            t_.post_launch(_LogSt("main", log22[w_]))
        seg_ = log22[w_][m0:]
        i_ev = next((i for i, e in enumerate(seg_) if e == ("take", "event", "front")), None)
        i_post = next((i for i, e in enumerate(seg_) if e == ("take", "post", None)), None)
        i_main = next((i for i, e in enumerate(seg_) if e == ("take", "stream", "main")), None)
        good = (i_post is not None and i_main is not None and i_main < i_post and
                ((fe_ is not None and i_ev is not None and i_ev < i_post) or (fe_ is None and i_ev is None)))
        if not good:
            ok22 = False
            notes22.append(f"{w_} layer {L_} post {pa_} front_ev {'given' if fe_ is not None else 'none'}: {seg_}")
        t_.posted.pop(L_, None)
for w_ in "AB":
    del S[w_].tier.lib.post                       # (the instance's stand-in: _Serial's own lookup again)
# the single station's form (Tier.post, through LsTier.post when the lockstep is not live): the front's event first
latetier.ANY = False
t_ = S["A"].tier
lg_ = []
t_.stream = _LogSt("take", lg_)
t_.ls_now = lambda: None                          # (HOME: no lockstep this forward)
t_.lib.send = lambda *a, **k: lg_.append(("take", "send", None))
S["A"].lay.idx = 13
S["A"].tier.cfg[13] = (4, 0, 16, 1e6)
t_.post(S["A"].lay, x, ids, w, rows_u, _LogSt("main", lg_), front_ev=fev22)
i_ev = next((i for i, e in enumerate(lg_) if e == ("take", "event", "front")), None)
i_snd = next((i for i, e in enumerate(lg_) if e == ("take", "send", None)), None)
if i_ev is None or i_snd is None or i_ev > i_snd:
    ok22 = False
    notes22.append(f"the single station's post: {lg_}")
del t_.lib.send
t_.sent = None
t_.ls_now = (lambda ls_: (lambda: ls_))(S["A"].ls)
latetier.ANY, latetier.POST_AT = ANY0, POST0
torch.cuda.Event = ev0
check("S22 F1: the anytime post waits for the routing front's event on the late stream before its kernel, at the "
      "call and behind MegaMoE's launch; without the event it waits for main only; the single station's post too",
      ok22, f"({'; '.join(notes22)})" if notes22 else "")

# ---- S23 F1's switch at noprep's bind (CPU: the clash decision only, on a model with no MoE layer): K31_LATE_NOPREP=1
# with the anytime tier keeps noprep's path (no clash line; the bind goes on to the MoE layers); without the switch, or
# with the classic late job, the clash turns it off as before.
from k31_engine import noprep as _np  # noqa: E402
ok23, notes23 = True, []
env0 = {k: os.environ.get(k) for k in ("K31_LATE", "K31_LATE_ANY", "K31_LATE_NOPREP", "K31_CPU_STAGE")}
st0 = (_np.ACTIVE[0], _np.STAGE_ALL, _np.UNITK)
for late_, any_, nop_, kept in (("1", "1", "1", True), ("1", "1", "0", False), ("1", "0", "1", False),
                                ("0", "0", "0", True)):
    os.environ.update({"K31_LATE": late_, "K31_LATE_ANY": any_, "K31_LATE_NOPREP": nop_, "K31_CPU_STAGE": "0"})
    _np.ACTIVE[0], _np.STAGE_ALL, _np.UNITK = True, False, False
    lg23 = []
    _np.bind(torch.nn.Module(), torch.device("cpu"), log=lg23.append)
    clashed = any("extends unitk's plan" in m for m in lg23)
    went_on = any("no MoE layer can take the path" in m for m in lg23)
    said_keep = any("K31_LATE_NOPREP=1: the anytime late tier keeps the path" in m for m in lg23)
    want_keep_line = late_ == "1" and kept
    if clashed == kept or went_on != kept or said_keep != want_keep_line:
        ok23 = False
        notes23.append(f"K31_LATE={late_} ANY={any_} NOPREP={nop_}: clash {clashed}, went on {went_on}, "
                       f"keep line {said_keep} ({lg23})")
for k, v in env0.items():
    if v is None:
        os.environ.pop(k, None)
    else:
        os.environ[k] = v
_np.ACTIVE[0], _np.STAGE_ALL, _np.UNITK = st0
check("S23 F1's switch: K31_LATE_NOPREP=1 with the anytime tier keeps noprep's path at its bind; without it, or with "
      "the classic late job, the clash turns it off as before", ok23, f"({'; '.join(notes23)})" if notes23 else "")

# ---- S24 K31_LATE_STAGER (12-18, the late tier's speed plan #1; window JOINU3: 5.1 us a delta join): a delta join's add
# as a stager on the main stream (late.stage_add) instead of main's wait for the landing's event and late.add. S_land
# releases the job's flag with the forward's number (late.release: the lockstep's seq) right after the landing GEMV; the
# join launches the stager with that flag and seq and does not wait for the event; a block's end keeps the event wait,
# the in-place add and the fence; the job's tensors stay kept until the forward's last layer. First the stager's add
# alone (Triton's interpreter: sync=False) against late.add bit for bit; then both forms over the same jobs: the joins'
# bits equal, A == B, and the order of the calls on main and S_land.
ok24, notes24 = True, []
g24 = torch.Generator().manual_seed(24)
for T_ in (1, 5, 8):                              # (a) the add: rows with and without a share
    d_ = (torch.randn(T_, 7168, generator=g24) * 0.4).bfloat16()
    z_ = (torch.randn(T_, 7168, generator=g24) * 0.2).bfloat16()
    y_ = (torch.randn(T_, 7168, generator=g24) * 0.3).bfloat16()
    c_ = torch.zeros(late.MAXT, 4)
    c_[:T_, 1] = 0.37
    c_[:(T_ + 1) // 2, 0] = 1.0
    want_ = late.add(d_, z_, y_, c_, out=torch.empty_like(d_))         # (late.add is _ladd_one here: it takes KLOCK)
    got_ = [late.stage_add(d_, z_, y_, c_, torch.empty_like(d_), torch.zeros(1, dtype=torch.int64),
                           torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int32), rows=r_, sync=False)
            for r_ in (False, True)]                                     # (one thread here: no lock needed)
    for r_, a_ in zip(("56 programs", "a program a row"), got_):
        if not torch.equal(a_.view(torch.int16), want_.view(torch.int16)):
            ok24 = False
            notes24.append(f"the stager's add ({r_}) at {T_} rows differs from late.add")
calls24 = {w_: [] for w_ in "AB"}
rel0, stg0 = late.release, late.stage_add


def _who24(flag):
    for w_ in "AB":
        b_ = S[w_].tier.jflag
        if b_.data_ptr() <= flag.data_ptr() < b_.data_ptr() + 8 * b_.numel():
            return w_, (flag.data_ptr() - b_.data_ptr()) // 8
    return "?", -1


def _rel24(flag, seq):                            # (S_land's release: logged, then the flag written as the kernel does)
    w_, j_ = _who24(flag)
    with KLOCK:
        calls24[w_].append(("land", "release", j_, int(seq[0])))
        flag.copy_(seq)


def _stg24(dst, z, y, coef, out, flag, seq, err, tmo_us=1e5, rows=False, sync=True, carve=False, pst=None):
    w_, j_ = _who24(flag)
    with KLOCK:
        calls24[w_].append(("main", "stage", j_, int(seq[0]), int(flag[0])))
        return stg0(dst, z, y, coef, out, flag, seq, err, tmo_us=tmo_us, rows=rows, sync=False, pst=pst)


def join24(w_, at, a_, r_):
    cs0 = torch.cuda.current_stream
    torch.cuda.current_stream = lambda *a, **k: _LogSt("main", calls24[w_])
    try:
        return S[w_].tier.join(at, a_, r_)
    finally:
        torch.cuda.current_stream = cs0


def run24(form, seq):
    """jobs 4 and 5 (delta joins at 6 and 7, 7 the forward's last layer), then jobs 10 and 11 (job 10 into the stored
    block at 12): the joins' outputs, the stored block after 12's join, the fences, the kept jobs before and after"""
    latetier.STAGER = form
    for w_ in "AB":
        calls24[w_].clear()
    lag2_reset(last_moe=7)
    for w_ in "AB":
        t_ = S[w_].tier
        t_.stream2 = _LogSt("land", calls24[w_])
        t_.land_pend.clear()
        t_.kept = []
        S[w_].ls.seq = torch.tensor([seq], dtype=torch.int64)
    post2(4)
    receive2(4)
    for w_ in "AB":
        join24(w_, 5, attn.clone(), res.clone())
    post2(5)
    receive2(5)                                   # job 4's chain and landing (on S_land)
    o6_ = {w_: join24(w_, 6, attn.clone(), res.clone()) for w_ in "AB"}           # job 4: a delta join
    kept6 = {w_: len(S[w_].tier.kept) for w_ in "AB"}
    post2(6)
    receive2(6)                                   # job 5's chain and landing
    o7_ = {w_: join24(w_, 7, attn.clone(), res.clone()) for w_ in "AB"}           # job 5, the forward's last layer
    kept7 = {w_: len(S[w_].tier.kept) for w_ in "AB"}
    lag2_reset(last_moe=13)
    for w_ in "AB":
        S[w_].tier.stream2 = _LogSt("land", calls24[w_])
        S[w_].tier.land_pend.clear()
    post2(10)
    receive2(10)
    for w_ in "AB":
        join24(w_, 11, attn.clone(), res.clone())
    post2(11)
    receive2(11)                                  # job 10's chain and landing
    r12 = {w_: (torch.randn(T, 8, 7168, generator=torch.Generator().manual_seed(64)) * 0.3).bfloat16() for w_ in "AB"}
    f12 = {w_: int(S[w_].tier.fence[0]) for w_ in "AB"}
    o12_ = {w_: join24(w_, 12, attn.clone(), r12[w_]) for w_ in "AB"}           # job 10: into the stored block
    fen = {w_: int(S[w_].tier.fence[0]) - f12[w_] for w_ in "AB"}
    lag2_reset()
    return o6_, o7_, o12_, r12, fen, kept6, kept7, {w_: list(calls24[w_]) for w_ in "AB"}


ev24 = torch.cuda.Event
torch.cuda.Event = lambda *a, **k: _LogEv()
STR24, LAND24, OP24 = latetier.STREAMS, latetier.LAND_AT, latetier.OPERAND
latetier.STREAMS, latetier.LAND_AT, latetier.OPERAND = 2, "recv", "0"
late.release, late.stage_add = _rel24, _stg24
try:
    E_ = run24("0", 7)                            # today's form: main waits for the landing's event, late.add
    G_ = run24("1", 8)                            # the stager
finally:
    late.release, late.stage_add = rel0, stg0
    latetier.STAGER, latetier.STREAMS, latetier.LAND_AT, latetier.OPERAND = "0", STR24, LAND24, OP24
    torch.cuda.Event = ev24
for i_, nm_ in ((0, "job 4 at 6"), (1, "job 5 at 7"), (2, "job 10 at 12 (its output)"), (3, "job 10 at 12 (the block)")):
    for w_ in "AB":
        if not torch.equal(E_[i_][w_].view(torch.int16), G_[i_][w_].view(torch.int16)):
            ok24 = False
            notes24.append(f"{w_} {nm_}: the stager's form differs from the event's")
    if not torch.equal(G_[i_]["A"].view(torch.int16), G_[i_]["B"].view(torch.int16)):
        ok24 = False
        notes24.append(f"{nm_}: A and B differ under the stager")
if not torch.equal(G_[0]["A"].view(torch.int16), E_[0]["A"].view(torch.int16)) or \
        torch.equal(G_[0]["A"].view(torch.int16), attn.view(torch.int16)):
    ok24 = False
    notes24.append("job 4's delta join added nothing")
for w_ in "AB":
    ce, cg = E_[7][w_], G_[7][w_]
    rel_g = [c for c in cg if c[1] == "release"]
    stg_g = [c for c in cg if c[1] == "stage"]
    i_rel4 = next((i for i, c in enumerate(cg) if c[:3] == ("land", "release", 4)), None)
    i_stg4 = next((i for i, c in enumerate(cg) if c[:3] == ("main", "stage", 4)), None)
    i_rel5 = next((i for i, c in enumerate(cg) if c[:3] == ("land", "release", 5)), None)
    i_w5 = next((i for i, c in enumerate(cg) if i_stg4 is not None and i > i_stg4 and c == ("land", "event", "main")),
                None)                         # (a review, late-7: the next landing waits for the stager by an event)
    c_ = (not any(c[1] in ("release", "stage") for c in ce),                    # the event form: neither
          sum(1 for c in ce if c == ("main", "event", "land")) >= 3,             # ... and main waits for each landing
          [c[2] for c in rel_g] == [4, 5, 10] and all(c[3] == 8 for c in rel_g),  # releases after each landing's GEMV
          [c[2] for c in stg_g] == [4, 5] and all(c[3] == 8 and c[4] == 8 for c in stg_g),   # stagers: delta joins only
          i_rel4 is not None and i_stg4 is not None and i_rel4 < i_stg4,
          i_w5 is not None and i_rel5 is not None and i_w5 < i_rel5,             # job 5's landing after 4's stager event
          sum(1 for c in cg if c == ("main", "event", "land")) == 1,             # the block end's wait alone
          E_[4][w_] == 1 and G_[4][w_] == 1,                                     # the block end's fence, both forms
          E_[5][w_] == 0 and E_[6][w_] == 0 and G_[5][w_] == 1 and G_[6][w_] == 0)   # kept: job 4, then cleared at 7
    if not all(c_):
        ok24 = False
        notes24.append(f"{w_}: {c_} {cg[:12]}")
check("S24 K31_LATE_STAGER: S_land releases each job's flag with the forward's number after its landing GEMV; a delta "
      "join is the stager (no wait for the landing's event), the same bits as late.add's (alone, and both forms over "
      "the same jobs), A == B; a block's end keeps the wait, the in-place add and the fence; the stager's jobs are kept "
      "until the forward's last layer", ok24, f"({'; '.join(notes24)})" if notes24 else "")
for p_ in pools2.values():
    p_.stop()

print("LATE LSTIER CPU: " + ("PASS" if not fails else f"FAIL ({', '.join(fails)})"), flush=True)
sys.exit(0 if not fails else 1)
