"""K31_LS_JOINT_LEAN on one GB300 through the NIC, both stations in one process (as test_fin_rows.py): a decode batch of
several requests, whose joint band finish (band_finish_joint_rows) sends the partial, against the joint finish and
exchange()'s own send:
  bits      92 layers on both stations, 2, 3, 4 and 5 blocks of 5 rows (JL_R); every block's RTX answer there, or one block empty,
            refused or never answered, with and without the cut-mean sums: the finished rows and the sums equal the old
            way's bit for bit, A == B, the state block's counters right
  graphs    92 layers captured on each station, 5 replays: A == B == eager
  timing    92 layers from graphs, both ways, the result segment in host memory
   python3 -I test_joint_lean.py [ADDR]      (mounts as ut.sh's: /duo, /duo-src, /engine)    ("JOINT LEAN: ALL PASS")"""
import os
import sys
import threading
import time
import types

os.environ["K31_LS_JOINT_LEAN"] = "1"
sys.path.insert(0, "/engine")
sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

from k31_engine import band, lockstep  # noqa: E402

ADDR = sys.argv[1] if len(sys.argv) > 1 else __import__("rdmaaddr").here_addr()   # (this station's cable address)
PORT = int(os.environ.get("PORT", "18893"))
LIB = os.environ.get("BAND_LIB", "/engine/band/librtxband_fused_j.so")
R = int(os.environ.get("JL_R", "5"))                         # rows per block (JL_R=8: the 8-row calls of a 40-row step)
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
SEG, OFF_STATE, RES_BYTES, RES_ROWS, NSLOT = band.SEG_BYTES, 256, 131072, 128, band.NSLOT   # band_mailbox.h
OFF_RES = SEG - NSLOT * RES_BYTES
W_IDX, W_ADDED, W_TIMEOUT, W_ERROR, W_EMPTY, W_PAD0 = 2, 8, 9, 10, 11, 17
WORD = {"added": W_ADDED, "empty": W_EMPTY, "error": W_ERROR, "never": W_TIMEOUT}


def fused(kinds, seed=0, host=False):
    """A band.Fused whose blocks' calls (seq 1 ..) are as kinds[j] says, and the joint buffers with their tags."""
    seg = torch.zeros(SEG, dtype=torch.uint8, pin_memory=True) if host else torch.zeros(SEG, dtype=torch.uint8, device=dev)
    st = torch.zeros(20, dtype=torch.int64, device=dev)
    seg[OFF_STATE:OFF_STATE + 8].view(torch.int64)[0] = 1
    jb = band.joint_buffers(dev)
    for j, kind in enumerate(kinds):
        if kind == "empty":
            continue
        seq = j + 1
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
TM = band.NSLOT * R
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


def layer(ls, fzj, L, c, m, nb, lean, fin=None, spin=0):
    fz, jb = fzj
    T = nb * R
    hh = h[:T]
    ls.cksum_early(L, hh, row0=0, call=0)
    if spin:
        torch.cuda._sleep(spin)
    out = c[:T].clone()
    cut = [(a, a + R) for a in range(0, T, R)]
    if lean:
        r = ls.joint_send(L, T)
        if r is None:
            raise RuntimeError(f"layer {L}: joint_send declined")
        torch.cuda.current_stream().wait_event(r[1])
        fz.finish_joint_rows([(out[a:b], m[a:b] if m is not None else None) for a, b in cut], jb, ls=r[0])
    else:
        fz.finish_joint([(out[a:b], m[a:b] if m is not None else None, None) for a, b in cut], jb)
    if fin is not None:
        fin.append(out)
    return ls.exchange(L, out, hh, row0=0, call=0)


def forward(nb, lean, ms=True):
    outs, fins = {"A": [], "B": []}, {"A": [], "B": []}

    def work(who):
        ls, st, fzj, C, M = ST[who]
        with torch.cuda.stream(st):
            ls.step(nb * R)
            for L, c, m in zip(layers, C, M):
                outs[who].append(layer(ls, fzj, L, c, m if ms else None, nb, lean, fin=fins[who]))
    both(work)
    torch.cuda.synchronize()
    return outs, fins


for nb in (2, 3, 4, 5):
    for odd in (None, "empty", "error", "never"):
        for at in ((nb - 1,) if odd else (0,)):
            kinds = ["added"] * nb
            if odd:
                kinds[at] = odd
            for ms in (True, False):
                ST["A"][2], ST["B"][2] = fused(kinds, 1), fused(kinds, 2)
                o1, f1 = forward(nb, False, ms)
                s1 = [ST[w][2][0].gb.st.cpu() for w in "AB"]
                o2, f2 = forward(nb, True, ms)
                s2 = [ST[w][2][0].gb.st.cpu() for w in "AB"]
                nf = sum(torch.equal(a, b) for w in "AB" for a, b in zip(f1[w], f2[w]))
                no = sum(torch.equal(a, b) for w in "AB" for a, b in zip(o1[w], o2[w]))
                eq = all(torch.equal(a, b) for a, b in zip(o2["A"], o2["B"]))
                want = {w: 92 * sum(k == n for k in kinds) for n, w in WORD.items()}
                cnt = all(int(b[w] - a[w]) == v for a, b in zip(s1, s2) for w, v in want.items()) and \
                    all(int(b[W_IDX] - a[W_IDX]) == 92 * nb and int(b[W_PAD0]) == 0 for a, b in zip(s1, s2))
                tags = all(int(ST[w][2][1]["count"].abs().sum()) == 0 for w in "AB")
                check(f"{nb} blocks, {'all there' if not odd else f'block {at} {odd}'}{', the cut-mean sums' if ms else ''}: "
                      f"finished rows equal in {nf} of 184, the sums in {no} of 184, A == B {eq}; counters {cnt and tags}",
                      nf == 184 and no == 184 and eq and cnt and tags and bad(A) == 0 and bad(B) == 0)

for nb in (2, 4, 5):
    ST["A"][2], ST["B"][2] = fused(["added"] * nb, 1), fused(["added"] * nb, 2)
    outs, _ = forward(nb, True)
    grs, bufs = {}, {}
    for who in "AB":
        ls, st, fzj, C, M = ST[who]
        grs[who] = torch.cuda.CUDAGraph()
        bufs[who] = [torch.zeros((nb * R, 3584), dtype=torch.bfloat16, device=dev) for _ in layers]
        with torch.cuda.graph(grs[who], stream=st):
            for L, c, m, o in zip(layers, C, M, bufs[who]):
                o.copy_(layer(ls, fzj, L, c, m, nb, True, spin=60000))
    good = 0
    for _ in range(5):
        for X, s, w in ((A, sA, "A"), (B, sB, "B")):
            with torch.cuda.stream(s):
                X.step(nb * R)
                grs[w].replay()
        torch.cuda.synchronize()
        good += all(torch.equal(a, b) for a, b in zip(bufs["A"], bufs["B"])) and \
            all(torch.equal(a, b) for a, b in zip(bufs["A"], outs["A"]))
    check(f"{nb} blocks, 5 forwards of 92 layers from CUDA graphs: {good} of 5 with A == B == eager; status A "
          f"{A.status.tolist()} B {B.status.tolist()}", good == 5 and bad(A) == 0 and bad(B) == 0)

SPIN = int(os.environ.get("MM_SPIN", "60000"))
for nb in (2, 3, 4, 5):
    g2 = {}
    for lean in (False, True):
        ST["A"][2], ST["B"][2] = fused(["added"] * nb, 1, host=True), fused(["added"] * nb, 2, host=True)
        forward(nb, lean)
        grs = {}
        for who in "AB":
            ls, st, fzj, C, M = ST[who]
            grs[who] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(grs[who], stream=st):
                for L, c, m in zip(layers, C, M):
                    layer(ls, fzj, L, c, m, nb, lean, spin=SPIN)
        g2[lean] = (grs, ST["A"][2], ST["B"][2])
    ts = {False: [], True: []}
    for k in range(40):
        for lean in (False, True):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for X, s, w in ((A, sA, "A"), (B, sB, "B")):
                with torch.cuda.stream(s):
                    X.step(nb * R)
                    g2[lean][0][w].replay()
            torch.cuda.synchronize()
            ts[lean].append((time.perf_counter() - t0) * 1e6 / 92)
    md = {k: sorted(v)[len(v) // 2] for k, v in ts.items()}
    print(f"      {nb} blocks: us a layer from graphs, both stations on this GPU, each with a {SPIN}-cycle MegaMoE stand-in: "
          f"finish, send, receive {md[False]:.2f}; the finish sends {md[True]:.2f}", flush=True)
check(A.line() + " | " + B.line(), bad(A) == 0 and bad(B) == 0)
print("JOINT LEAN: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
