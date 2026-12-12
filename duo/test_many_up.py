"""K31_LS_MANY_UP through the NIC, both stations in one process (as test_joint_lean.py, whose joint finish sends the
partial): the end of a decode batch's MoE layer in one kernel (LockStep.exchange_up_many: duo/upmany.cu) against the
exchange, vLLM's rms_norm and the int8 up-projection adding the shared rows (three kernels):
  bits      92 layers, 2, 3 and 4 blocks of 5 rows (MU_BLOCKS: the blocks' rows, e.g. "8,7;8,8,2;8,8,5;8,8,8": the release's
            calls of 8 rows at 15, 18, 21 and 24 rows): A == B bit for bit; against the three kernels within 1e-2; status clean
  (both stations share this GPU: a layer's two sends go before its two ends; graphs and times: the one-GPU unit,
  engine/tests/test_upmany_gpu.py)
   python3 -I test_many_up.py [ADDR]      (mounts as ut.sh's: /duo, /duo-src, /engine; K31_UPMANY_LIB)  ("MANY UP: ALL PASS")"""
import os
import sys
import threading
import time
import types

os.environ["K31_LS_JOINT_LEAN"] = "1"
os.environ["K31_LS_MANY_UP"] = "1"
os.environ["K31_I8_BIG_M"] = "64"                           # (the reference's GEMV adds above 16 rows too)
sys.path.insert(0, "/engine")
sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

from k31_engine import band, lockstep, upmany, w8i  # noqa: E402
import vllm._custom_ops  # noqa: E402,F401  (torch.ops._C)

ADDR = sys.argv[1] if len(sys.argv) > 1 else __import__("rdmaaddr").here_addr()   # (this station's cable address)
PORT = int(os.environ.get("PORT", "18898"))
LIB = os.environ.get("BAND_LIB", "/engine/band/librtxband_fused_j.so")
BLOCKS = [[int(x) for x in b.split(",")] for b in os.environ.get("MU_BLOCKS", "5,5;5,5,5;5,5,5,5").split(";")]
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
bad = lambda X: int(X.status[:4].sum())  # noqa: E731
torch.cuda._sleep(1)
torch.cuda.synchronize()
A.start_serving()
B.start_serving()

# band_mailbox.h / band_gb300.cuh
SEG, OFF_STATE, OFF_RES, RES_BYTES, RES_ROWS, NSLOT = 659456, 256, 659456 - 4 * 131072, 131072, 128, 4
W_IDX, W_ADDED, W_TIMEOUT, W_ERROR, W_EMPTY, W_PAD0 = 2, 8, 9, 10, 11, 17
WORD = {"added": W_ADDED, "empty": W_EMPTY, "error": W_ERROR, "never": W_TIMEOUT}


def fused(kinds, seed=0, host=False, rows_of=None):
    """A band.Fused whose blocks' calls (seq 1 ..) are as kinds[j] says (rows_of[j] rows each, default 5), and the joint
    buffers with their tags."""
    seg = torch.zeros(SEG, dtype=torch.uint8, pin_memory=True) if host else torch.zeros(SEG, dtype=torch.uint8, device=dev)
    st = torch.zeros(20, dtype=torch.int64, device=dev)
    seg[OFF_STATE:OFF_STATE + 8].view(torch.int64)[0] = 1
    jb = band.joint_buffers(dev)
    for j, kind in enumerate(kinds):
        if kind == "empty":
            continue
        seq = j + 1
        R = rows_of[j] if rows_of else 5
        tag = (seq << 16) | R
        jb["tags"][j] = tag
        res = OFF_RES + (seq % NSLOT) * RES_BYTES
        rows = torch.randn((R, 3584), generator=torch.Generator().manual_seed(100 * seed + j)) * 0.2
        seg[res + RES_ROWS:res + RES_ROWS + R * 3584 * 4].view(torch.float32).copy_(rows.reshape(-1))
        if kind == "error":
            seg[res + 8:res + 16].view(torch.int64)[0] = 1
        if kind != "never":
            seg[res:res + 8].view(torch.int64)[0] = tag
    gb = types.SimpleNamespace(seg=seg.data_ptr(), st=st, timeout_ns=20_000 if "never" in kinds else 1_000_000)
    fz = band.Fused(LIB, gb)
    fz._keep = (gb, seg)
    return fz, jb


f0, _ = fused(["empty"])
check(f"{LIB} has the joint finish by rows", f0.has_joint and f0.has_joint_rows)
g = torch.Generator(device=dev).manual_seed(11)
sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
TM = max(sum(b) for b in BLOCKS)
h = torch.randn((TM, 7168), generator=g, device=dev).to(torch.bfloat16)
CA = [(torch.randn((TM, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
CB = [(torch.randn((TM, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
MA = [torch.randn((TM, 3584), generator=g, device=dev) * 0.1 for _ in layers]
MB = [torch.randn((TM, 3584), generator=g, device=dev) * 0.1 for _ in layers]
ST = {"A": [A, sA, None, CA, MA], "B": [B, sB, None, CB, MB]}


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


IW = w8i.I8W((torch.randn((7168, 3584), generator=g, device=dev) * 3584 ** -0.5).to(torch.bfloat16))
GN = (1 + 0.2 * torch.randn(3584, generator=g, device=dev)).to(torch.bfloat16)
SH = [(torch.randn((TM, 7168), generator=g, device=dev) * 0.1).to(torch.bfloat16) for _ in layers]
EPS = 1e-6


def cuts(blocks):
    e = [sum(blocks[:j + 1]) for j in range(len(blocks))]
    return [(b - r, b) for b, r in zip(e, blocks)]


def finish(ls, fzj, L, c, m, blocks, spin=0):
    """The joint finish that sends (as test_joint_lean.py's layer, lean): this station's finished partial."""
    fz, jb = fzj
    T = sum(blocks)
    ls.cksum_early(L, h[:T], row0=0, call=0)
    if spin:
        torch.cuda._sleep(spin)
    out = c[:T].clone()
    cut = cuts(blocks)
    r = ls.joint_send(L, T)
    if r is None:
        raise RuntimeError(f"layer {L}: joint_send declined")
    torch.cuda.current_stream().wait_event(r[1])
    fz.finish_joint_rows([(out[a:b], m[a:b]) for a, b in cut], jb, ls=r[0])
    return out


def end(ls, L, out, T, new):
    """The layer's end at this station after both finishes have sent: one kernel, or the receive, the norm and the GEMV."""
    z = SH[L - 1][:T].clone()
    if new:
        y = ls.exchange_up_many(L, out, h[:T], z, GN, IW, EPS)
        if y is None:
            raise RuntimeError(f"layer {L}: exchange_up_many declined")
        return y
    s = ls.exchange(L, out, h[:T], row0=0, call=0)
    x = torch.empty_like(s)
    torch.ops._C.rms_norm(x, s, GN, EPS)
    if not IW.addto(x, z):
        raise RuntimeError("the GEMV did not add")
    return z


def forward(blocks, new):
    """Both stations on this GPU: a layer's two finishes (the sends) before its two ends, from one thread: the kernel of one
    kernel takes every SM while it waits, and must never wait for the other station's finish behind it."""
    outs = {"A": [], "B": []}
    for who in "AB":
        ls, st = ST[who][0], ST[who][1]
        with torch.cuda.stream(st):
            ls.step(sum(blocks))
    for i, L in enumerate(layers):
        fin = {}
        for who in "AB":
            ls, st, fzj, C, M = ST[who]
            with torch.cuda.stream(st):
                fin[who] = finish(ls, fzj, L, C[i], M[i], blocks)
        ev = {}
        for who in "AB":
            ev[who] = torch.cuda.Event()
            ev[who].record(ST[who][1])
        for who in "AB":                                   # (both sends queued before either end)
            ST[who][1].wait_event(ev["B" if who == "A" else "A"])
        for who in "AB":
            ls, st = ST[who][0], ST[who][1]
            with torch.cuda.stream(st):
                outs[who].append(end(ls, L, fin[who], sum(blocks), new))
    torch.cuda.synchronize()
    return outs


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


for blocks in BLOCKS:
    nb = len(blocks)
    ST["A"][2], ST["B"][2] = fused(["added"] * nb, 1, rows_of=blocks), fused(["added"] * nb, 2, rows_of=blocks)
    old = forward(blocks, False)
    new = forward(blocks, True)
    eq = sum(torch.equal(a, b) for a, b in zip(new["A"], new["B"]))
    far = max(rel(a, b) for a, b in zip(new["A"], old["A"]))
    check(f"{nb} blocks ({sum(blocks)} rows: {blocks}), 92 layers: A == B in {eq} of 92; against the three kernels at most {far:.1e}; status A "
          f"{A.status[:4].tolist()} B {B.status[:4].tolist()}", eq == 92 and far < 1e-2 and bad(A) == 0 and bad(B) == 0)
check(A.line() + " | " + B.line(), bad(A) == 0 and bad(B) == 0)
print("MANY UP: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
