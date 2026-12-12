"""K31_LS_SHARED_HALF with the lockstep (docs/shared-halves.md prediction 3), both stations in one process through the
NIC (as test_lean.py): each station computes its shared expert of a shared MLP of Kimi K3.1's shape (random weights,
quantized as the engine does) with LockStep.shared_half, which sends its rows as the second message; the lean path
(band_finish_ls, then k_up_rows with the peer's rows from the Xs slot) gives y.
  lean+xs   92 layers: A == B bit for bit; against the whole shared MLP + up(norm(C_A + C_B)): max rel. diff < 1e-2
  fallback  recv_shared (the peer's rows summed with ours outside k_up_rows) == the sum k_up_rows adds
  graphs    the same 92 layers from CUDA graphs, 3 replays: A == B == eager
K31_SHARED_I8=1: the int8 halves; with K31_SHARED_I8_RING=1 the down's last block sends the rows. K31_LS_UP_WARM=1: the
receive is k_up_ahead (K31_LS_UP_AHEAD's, with the dry pass).
Both stations share one GPU here, so each forward runs in two phases (every send, then every receive; graphs per
phase): a receive spinning on one station's SMs must never wait for work the other station still has to run there.
   python3 -I test_shhalf_ls.py [ADDR] [T]        (mounts as ut.sh's: /duo, /duo-src, /engine)  ("SHLS: ALL PASS")"""
import os
import sys
import threading
import time
import types

os.environ["K31_LS_UPST"] = "1"
os.environ["K31_LS_LEAN"] = "1"
os.environ["K31_LS_SHARED_HALF"] = "1"
sys.path.insert(0, "/engine")
sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

from k31_engine import band, lockstep, w8a16, w8i  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8  # noqa: E402

ADDR = sys.argv[1] if len(sys.argv) > 1 else __import__("rdmaaddr").here_addr()   # (this station's cable address)
T = int(sys.argv[2]) if len(sys.argv) > 2 else 5
PORT = int(os.environ.get("PORT", "18894"))
LIB = os.environ.get("BAND_LIB", "/engine/band/librtxband_fused_j.so")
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
bad = lambda X: int(X.status[:4].sum())  # noqa: E731
A = lockstep.LockStep(layers, dev, role="A", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4, core=12)
th.join()
if "err" in box:
    raise box["err"]
B = box["B"]
torch.cuda._sleep(1)
torch.cuda.synchronize()
A.start_serving()
B.start_serving()
g = torch.Generator(device=dev).manual_seed(13)
HD, I2, I = 7168, 12288, 6144


def situ(x):
    out = torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype, device=x.device)
    torch.ops._C.situ_and_mul(out, x, 1.0, -1.0)
    return out


I8 = os.environ.get("K31_SHARED_I8", "0") == "1"           # the int8 halves (docs/shared-i8.md; K31_SHARED_I8_RING too)
BETA, LBETA = 4.0, 25.0


def shared_mlp():
    """one layer's shared MLP stand-in, quantized as the engine (fp8c gate/up, Marlin W8A16 down; I8: int8 rows)"""
    w = (torch.randn((I2, HD), generator=g, device=dev) * HD ** -0.5).to(torch.bfloat16)
    if I8:
        d = (torch.randn((HD, I), generator=g, device=dev) * I ** -0.5).to(torch.bfloat16)
        m = torch.nn.Module()
        m.gate_up_proj, m.down_proj = torch.nn.Module(), torch.nn.Module()
        m.gate_up_proj._k31_i8, m.down_proj._k31_i8 = (w8i.I8W(w),), (w8i.I8W(d),)
        m.act_fn = types.SimpleNamespace(beta=BETA, linear_beta=LBETA)
        m.ref = (w, d)
        return m
    wb = w.float().view(I2 // 128, 128, HD // 128, 128)
    sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(I2, HD).contiguous()
    q, sc = w8a16.quantize((torch.randn((HD, I), generator=g, device=dev) * I ** -0.5).to(torch.bfloat16))
    m = torch.nn.Module()
    m.gate_up_proj, m.down_proj = torch.nn.Module(), torch.nn.Module()
    m.gate_up_proj._k31_c8 = (wq, sw.contiguous(), I2)
    m.down_proj._k31_w8 = (w8a16.MarlinW(q, sc), None, HD)
    m.act_fn = situ
    return m


MLPS = [shared_mlp() for _ in range(4)]                       # (4 distinct weight sets, cycled over the layers)


def whole(m, hh):
    if I8:
        w, d = (v.float() for v in m.ref)
        gt, u = (hh.float() @ w.T).chunk(2, dim=1)
        z = BETA * torch.tanh(gt / BETA) * torch.sigmoid(gt) * LBETA * torch.tanh(u / LBETA)
        return (z @ d.T).to(torch.bfloat16)
    wq, sw, _ = m.gate_up_proj._k31_c8
    xq, sx = per_token_group_quant_fp8(hh, 128, column_major_scales=True, use_ue8m0=False)
    return m.down_proj._k31_w8[0](situ(ops.cutlass_scaled_mm(xq, wq.t(), sx, sw.t(), torch.bfloat16)))


def fused():
    gb = types.SimpleNamespace(seg=torch.zeros(64, dtype=torch.uint8, device=dev).data_ptr(),
                               st=torch.zeros(20, dtype=torch.int64, device=dev), timeout_ns=1_000_000)
    fz = band.Fused(LIB, gb)
    fz._keep = gb
    return fz


fA, fB = fused(), fused()
h = torch.randn((T, HD), generator=g, device=dev).to(torch.bfloat16)
CA = [(torch.randn((T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
CB = [(torch.randn((T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
Wup = w8i.I8W((torch.randn((HD, 3584), generator=g, device=dev) * 3584 ** -0.5).to(torch.bfloat16))
gn = (1 + 0.1 * torch.randn((3584,), generator=g, device=dev)).to(torch.bfloat16)
EPS = 1e-5
ST = {"A": (A, torch.cuda.Stream(), fA, CA), "B": (B, torch.cuda.Stream(), fB, CB)}
side = {"A": torch.cuda.Stream(), "B": torch.cuda.Stream()}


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


def send_part(ls, fz, L, c, s_side, out):
    """phase 1 of one call, as moe_shared_side runs it up to the exchange: begin, this station's half on the side stream
    (it sends its rows), the early checksum, the finish's send into `out`; the side stream joined back (its rows are
    this station's own: no peer data). Returns S_own."""
    main = torch.cuda.current_stream()
    ls.begin(L, 0, T)
    s_side.wait_stream(main)
    with torch.cuda.stream(s_side):
        s_own = ls.shared_half(MLPS[L % 4], L, 0, h)
        ev = torch.cuda.Event()
        ev.record(s_side)
    ls.cksum_early(L, h, row0=0, call=0)
    r = ls.lean_send(L, 0, 0, T)
    if r is None:
        raise RuntimeError(f"layer {L}: lean_send declined")
    main.wait_event(r[1])
    out.copy_(c)
    fz.finish(out, ls=r[0])
    if ls.lean_take(L, 0) is not True:
        raise RuntimeError("lean_take")
    main.wait_event(ev)
    return s_own


def recv_part(ls, L, out, s_own, fallback=False):
    """phase 2 of one call: the receive with the peer's half (k_up_rows), or (fallback) recv_shared, then the routed
    receive and the transform"""
    if fallback:
        sh = ls.recv_shared(L, 0, s_own)
        s = ls.exchange_lean(L, out, h)                       # bf16(C_A + C_B)
        x = torch.empty_like(s)
        ops.rms_norm(x, s, gn, EPS)
        y = sh.clone()
        assert Wup.addto(x, y)
        return y, sh
    od = 0
    if WARM:                                                  # (the word the band finish writes: the call's sequence)
        w = ODW[ls.me][ls.j[L]]
        w.copy_(ls.seq.view(-1)[:1] * 256 + ls.j[L] + 1)
        od = w.data_ptr()
    return ls.exchange_lean(L, out, h, s_own, gn, Wup, EPS, xs=True, own_done=od), None


# One GPU holds both stations here, so a forward runs in two phases: every call's sends (halves and finishes) on both
# stations, then every receive. Run as one forward per station, A's k_up_rows (150 CTAs, one per SM) would spin on
# its SMs for B's shared half, which needs those SMs (UT11: A 450-2400 timeouts, B 0). Two GPUs never share SMs. The
# receives recompute the checksum of h on their own stream (cks_pending cleared after phase 1: the early checksum's
# join is test_lean's case, and a graph cannot wait on an event recorded in another capture).
WARM = os.environ.get("K31_LS_UP_WARM", "0") in ("1", "2", "3")   # the receive as K31_LS_UP_AHEAD launches it (k_up_ahead)
ODW = [[torch.zeros(1, dtype=torch.int64, device=dev) for _ in layers] for _ in range(2)]
OUTB = {w: [torch.empty((T, 3584), dtype=torch.bfloat16, device=dev) for _ in layers] for w in "AB"}
SOWN = {"A": [None] * len(layers), "B": [None] * len(layers)}


def phase1(who):
    ls, st, fz, C = ST[who]
    for i, (L, c) in enumerate(zip(layers, C)):
        SOWN[who][i] = send_part(ls, fz, L, c, side[who], OUTB[who][i])
    ls.cks_pending = None


def phase2(who, fallback=False):
    ls, st, fz, C = ST[who]
    return [recv_part(ls, L, OUTB[who][i], SOWN[who][i], fallback) for i, L in enumerate(layers)]


def forward(fallback=False):
    outs = {}

    def p1(who):
        ls, st, fz, C = ST[who]
        with torch.cuda.stream(st):
            ls.step(T)
            phase1(who)

    def p2(who):
        ls, st, fz, C = ST[who]
        with torch.cuda.stream(st):
            outs[who] = phase2(who, fallback)
    both(p1)
    torch.cuda.synchronize()
    both(p2)
    torch.cuda.synchronize()
    return outs


LIM = 3e-2 if I8 else 1e-2                                   # (int8 rows against BF16 weights)
outs = forward()
eq = all(torch.equal(a[0], b[0]) for a, b in zip(outs["A"], outs["B"]))
md = 0.0
for L, (ya, _), ca, cb in zip(layers, outs["A"], CA, CB):
    s_ = (ca.float() + cb.float()).to(torch.bfloat16)
    x_ = torch.empty_like(s_)
    ops.rms_norm(x_, s_, gn, EPS)
    ref = whole(MLPS[L % 4], h)
    assert Wup.addto(x_, ref)
    md = max(md, ((ya.float() - ref.float()).abs().max() / ref.float().abs().max()).item())
check(f"lean + shared halves, 92 layers: A == B {eq}; against the whole shared MLP + up(norm(C_A + C_B)) max rel. diff "
      f"{md:.2e} (limit {LIM:.0e}); sent halves A {A.xs_sent} B {B.xs_sent}; status A {A.status.tolist()} B "
      f"{B.status.tolist()}", eq and md < LIM and bad(A) == 0 and bad(B) == 0)
fo = forward(fallback=True)
eqf = all(torch.equal(a[0], b[0]) for a, b in zip(fo["A"], fo["B"]))
eqs = all(torch.equal(a[1], b[1]) for a, b in zip(fo["A"], fo["B"]))
mdf = max(((a[0].float() - b[0].float()).abs().max() / b[0].float().abs().max()).item() for a, b in
          zip(fo["A"], outs["A"]))
check(f"fallback (recv_shared, the routed receive, the transform): A == B {eqf}, the shared sums A == B {eqs}; against "
      f"k_up_rows' y max rel. diff {mdf:.2e} (the norm's sum order: under 1e-2)", eqf and eqs and mdf < 1e-2
      and bad(A) == 0 and bad(B) == 0)
# graphs: each station's two phases captured as two graphs (sends, receives); a forward replays both stations' sends,
# waits, then both stations' receives. Every buffer a graph reads or writes outlives both graphs (OUTB, SOWN, buf).
g1 = {"A": torch.cuda.CUDAGraph(), "B": torch.cuda.CUDAGraph()}
g2 = {"A": torch.cuda.CUDAGraph(), "B": torch.cuda.CUDAGraph()}
buf = {w: [torch.zeros((T, HD), dtype=torch.bfloat16, device=dev) for _ in layers] for w in "AB"}
for who in "AB":
    ls, st, fz, C = ST[who]
    with torch.cuda.graph(g1[who], stream=st):
        phase1(who)
    with torch.cuda.graph(g2[who], stream=st):
        for o, (y, _) in zip(buf[who], phase2(who)):
            o.copy_(y)
good = 0
for _ in range(3):
    for who in "AB":
        ls, st, fz, C = ST[who]
        with torch.cuda.stream(st):
            ls.step(T)
            g1[who].replay()
    torch.cuda.synchronize()
    for who in "AB":
        ls, st, fz, C = ST[who]
        with torch.cuda.stream(st):
            g2[who].replay()
    torch.cuda.synchronize()
    good += all(torch.equal(a, b) for a, b in zip(buf["A"], buf["B"])) and \
        all(torch.equal(a, b[0]) for a, b in zip(buf["A"], outs["A"]))
check(f"3 forwards from CUDA graphs (two phases each): {good} of 3 with A == B == eager; status A {A.status.tolist()} B "
      f"{B.status.tolist()}", good == 3 and bad(A) == 0 and bad(B) == 0)
check(A.line() + " | " + B.line(), bad(A) == 0 and bad(B) == 0)
print("SHLS: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
