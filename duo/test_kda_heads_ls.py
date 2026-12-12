"""K31_LS_KDA_HEADS with the lockstep (docs/kda-heads.md), both stations in one process on one GB300, through the NIC:
each station computes its 48 heads of a KDA layer of Kimi K3.1's shape (random weights; in_proj by heads through the
overlay of DeepGEMM's kernel header, the core, which sends the rows), then o_proj over its own rows and the peer's from
the landing slot.
  short     LAYERS layers, T = 1 to 24 rows (5 per request): A == B == one station's whole layer, bit for bit; the stations'
            own heads' convolution states and verify records those of the whole layer
  long      14 rows (3 requests): the whole in_proj, the core on the station's heads, LockStep.kda_exchange: A == B ==
            the whole layer up to o_proj's input rows (calls of more rows than a message holds)
  graphs    the short path from CUDA graphs (5 and 20 rows), 3 replays on new inputs: A == B == eager
Both stations share one GPU here, so the short path runs in two phases (every send, then every o_proj): an o_proj that
waits for the peer holds every SM the peer's own work would need.
   python3 -I test_kda_heads_ls.py [ADDR]     (duo/ut_kh.sh runs it)      ("KDA HEADS: ALL PASS")"""
import os
import sys
import threading
import time
import types

for k in ("K31_LS_KDA_HEADS", "K31_KDA_CORE", "K31_MXFP4_PAD", "K31_PDL", "K31_I8_PDL"):
    os.environ[k] = "1"
os.environ["K31_LS_UPST"] = os.environ["K31_LS_LEAN"] = os.environ["K31_LS_SHARED_HALF"] = "0"
for p in ("/engine/tests", "/engine", "/duo-src"):
    sys.path.insert(0, p)
import torch  # noqa: E402

import test_kda_core as U  # noqa: E402  (the KDA layer's operands and the four kernels' reference)
from k31_engine import i8rows, kdaheads, lockstep, mxfp4dg, w8i  # noqa: E402

ADDR = sys.argv[1] if len(sys.argv) > 1 else __import__("rdmaaddr").here_addr()   # (this station's cable address)
PORT = int(os.environ.get("PORT", "18894"))
LAYERS = int(os.environ.get("LAYERS", "4"))
dev, check, DIM, K, H, HID = U.dev, U.check, U.DIM, U.K, U.H, U.HID
HALF, N_IN = DIM // 2, U.N_IN

box = {}


def make_b():
    try:
        box["B"] = lockstep.LockStep(list(range(1, 93)), dev, role="B", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4,
                                     core=13)
    except Exception as ex:                                  # noqa: BLE001
        box["err"] = ex


th = threading.Thread(target=make_b)
th.start()
time.sleep(1.0)
A = lockstep.LockStep(list(range(1, 93)), dev, role="A", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4, core=12)
th.join()
if "err" in box:
    raise box["err"]
B = box["B"]
torch.cuda._sleep(1)
torch.cuda.synchronize()
kdaheads._S["ls"] = A                                         # (only its station number, for a log line)
A.start_serving()
B.start_serving()
status = lambda: (A.status.tolist()[:4], B.status.tolist()[:4])  # noqa: E731


class Proj:
    """in_proj as the engine's layers hold it: the weight, and a call that computes every row of it."""

    def __init__(self, q4, sf4):
        self._k31_dg4 = (q4, sf4, N_IN)

    def __call__(self, x):
        q4, sf4, n = self._k31_dg4
        return mxfp4dg.linear(x, q4, sf4, n), None


class Both:
    """One KDA layer: its operands, and the states of one whole station and of stations A and B."""

    def __init__(self, idx):
        self.idx = idx
        self.whole = U.Layer(slots=6, reqs=5)
        self.st = {"A": self.whole.twin(), "B": self.whole.twin()}
        w = (0.02 * U.randn(N_IN, HID)).to(torch.bfloat16)
        self.q4, self.sf4 = mxfp4dg.prepare(w)
        self.o = w8i.I8W((0.02 * U.randn(HID, DIM)).to(torch.bfloat16))
        self.wide = i8rows.Wide(self.o.q, self.o.s, HID, DIM)
        mod = lambda **kw: types.SimpleNamespace(**kw)        # noqa: E731
        self.mods = {}
        for who in "AB":
            o_proj = mod(_k31_i8=(self.o, HID))
            self.mods[who] = mod(prefix=f"model.layers.{idx}.self_attn", in_proj_qkvgfab=Proj(self.q4, self.sf4),
                                 o_proj=o_proj)

    def projected(self, x):
        """in_proj's rows of every head as the two stations' kernels compute them (a tile that one of them splits is
        summed in another order than the whole call's: one value in 100,000 differs by a BF16 step)"""
        p = mxfp4dg.linear(x, self.q4, self.sf4, N_IN).clone()
        if mxfp4dg.heads_rows(x.shape[0], 0) is not None:
            for e in (0, 1):
                mine = mxfp4dg.linear(x, self.q4, self.sf4, N_IN, heads=e)
                for s in range(4):
                    p[:, s * DIM + e * HALF: s * DIM + (e + 1) * HALF] = mine[:, s * DIM + e * HALF: s * DIM + (e + 1) * HALF]
        return p

    def reference(self, x, qsl, slots):
        """one station, every head: (o_proj's input rows, its output)"""
        p = self.projected(x)
        o = U.fused(self.whole, p, qsl, slots)
        y = torch.empty((x.shape[0], HID), dtype=torch.bfloat16, device=dev)
        rc = self.wide.raw(o[:, :HALF], o[:, HALF:], y, stream=torch.cuda.current_stream().cuda_stream)
        assert rc == 0
        return o, y


ls = [Both(3 + i) for i in range(LAYERS)]
LS = {"A": A, "B": B}
ST = {"A": torch.cuda.Stream(), "B": torch.cuda.Stream()}


def metadata(qsl, slots):
    return types.SimpleNamespace(num_spec_decodes=len(slots), spec_query_start_loc=qsl,
                                 spec_state_indices_tensor=slots.view(-1, 1))


def advance():
    for X in (A, B):
        X.seq.add_(1)                                         # (a forward begins)
    torch.cuda.synchronize()


def phases(T, xs, m):
    """every layer's send on both stations, then every o_proj: {who: [y per layer]}"""
    torch.cuda.synchronize()
    for who in "AB":
        with torch.cuda.stream(ST[who]):
            for b, x in zip(ls, xs):
                kdaheads.send(LS[who], b.mods[who], x, m, b.st[who].kda())
    torch.cuda.synchronize()
    time.sleep(0.01)                                          # (the NIC's writes)
    out = {}
    for who in "AB":
        with torch.cuda.stream(ST[who]):
            out[who] = [kdaheads.receive(LS[who], b.mods[who], T, dev) for b in ls]
    torch.cuda.synchronize()
    return out


def own_parts(b, who, slot, req):
    """what a station wrote for its own heads: (convolution state, record keys and gates, corrections)"""
    e = 0 if who == "A" else 1
    L = b.st[who] if who in b.st else b.whole
    h = slice(48 * e, 48 * e + 48)
    ch = torch.cat([torch.arange(s * DIM + e * HALF, s * DIM + (e + 1) * HALF) for s in range(3)]).to(dev)
    return lambda X: (X.conv[slot][:, ch], X.rec.key_gate[req][h], X.rec.correction[req][h]), L


def sec_short():
    for T in (5, 6, 3, 1, 10, 14, 15, 20, 24):
        cuts = list(range(0, T, 5)) + [T]                     # (5 rows per request)
        slots = list(range(1, len(cuts)))
        qsl, sl = U.i32(cuts), U.i32(slots)
        m = metadata(qsl, sl)
        xs = [(0.5 * U.randn(T, HID)).to(torch.bfloat16) for _ in ls]
        refs = [b.reference(x, qsl, sl) for b, x in zip(ls, xs)]
        advance()
        out = phases(T, xs, m)
        ab = all(torch.equal(x, y) for x, y in zip(out["A"], out["B"]))
        rf = all(torch.equal(x, r[1]) for x, r in zip(out["A"], refs))
        check(f"short, {T} rows: A == B", ab)
        check(f"short, {T} rows: A == one station's whole layer", rf,
              "" if rf else f"max |diff| {max(float((x.float() - r[1].float()).abs().max()) for x, r in zip(out['A'], refs)):.2e}")
        good = True
        for b in ls:
            for who in "AB":
                for req, slot in enumerate(slots):
                    get, L = own_parts(b, who, slot, req)
                    good &= all(torch.equal(u, v) for u, v in zip(get(L), get(b.whole)))
        check(f"short, {T} rows: the stations' own states and records are the whole layer's", good)
        check(f"short, {T} rows: no timeout, mismatch or lost ring", not any(sum(s[:4]) for s in status()), str(status()))


def sec_long():
    qsl, sl = U.i32([0, 5, 10, 14]), U.i32([1, 2, 3])
    m, T = metadata(qsl, sl), 14
    b = ls[0]
    x = (0.5 * U.randn(T, HID)).to(torch.bfloat16)
    o, _ = b.reference(x, qsl, sl)
    advance()
    res, errs = {}, []

    def run(who):
        try:
            e = 0 if who == "A" else 1
            with torch.cuda.stream(ST[who]):
                own = torch.empty((T, HALF), dtype=torch.bfloat16, device=dev)
                p = b.projected(x)
                b.st[who].kda().launch(p, qsl, sl, own, 48 * e, 48)
                peer = LS[who].kda_exchange(b.idx, own)
                res[who] = torch.cat((own, peer) if e == 0 else (peer, own), 1)
                torch.cuda.current_stream().synchronize()
        except Exception as ex:                               # noqa: BLE001
            errs.append(ex)
    ths = [threading.Thread(target=run, args=(w,)) for w in "AB"]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errs:
        raise errs[0]
    check("long, 14 rows: A == B == the whole layer's rows", torch.equal(res["A"], res["B"]) and torch.equal(res["A"], o))
    check("long: no timeout, mismatch or lost ring", not any(sum(s[:4]) for s in status()), str(status()))


def sec_graphs(T):
    n = T // 5
    qsl, sl = U.i32(list(range(0, T + 1, 5))), U.i32(list(range(1, n + 1)))
    m = metadata(qsl, sl)
    xs = [torch.empty((T, HID), dtype=torch.bfloat16, device=dev) for _ in ls]
    for x in xs:
        x.copy_(0.5 * U.randn(T, HID))
    gs, gr, ys = {}, {}, {}
    for who in "AB":
        gs[who], gr[who] = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(gs[who], stream=ST[who]):
            for b, x in zip(ls, xs):
                kdaheads.send(LS[who], b.mods[who], x, m, b.st[who].kda())
        with torch.cuda.graph(gr[who], stream=ST[who]):
            ys[who] = [kdaheads.receive(LS[who], b.mods[who], T, dev) for b in ls]
    ok_ab = ok_ref = True
    for _ in range(3):
        for x in xs:
            x.copy_(0.5 * U.randn(T, HID))
        refs = [b.reference(x, qsl, sl)[1] for b, x in zip(ls, xs)]
        advance()
        for who in "AB":
            gs[who].replay()
        torch.cuda.synchronize()
        time.sleep(0.01)
        for who in "AB":
            gr[who].replay()
        torch.cuda.synchronize()
        ok_ab &= all(torch.equal(x, y) for x, y in zip(ys["A"], ys["B"]))
        ok_ref &= all(torch.equal(x, r) for x, r in zip(ys["A"], refs))
    check(f"graphs of {T} rows, 3 replays: A == B", ok_ab)
    check(f"graphs of {T} rows, 3 replays: A == one station's whole layer", ok_ref)
    check(f"graphs of {T} rows: no timeout, mismatch or lost ring", not any(sum(s[:4]) for s in status()), str(status()))


sec_short()
sec_long()
sec_graphs(5)
sec_graphs(20)
print(f"A {A.line()}", flush=True)
print("KDA HEADS: " + ("ALL PASS" if not U.fails else "FAILED: " + ", ".join(U.fails)), flush=True)
os._exit(1 if U.fails else 0)
