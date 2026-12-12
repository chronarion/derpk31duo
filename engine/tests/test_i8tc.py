"""K31_I8_TC's unit on the GB300 (docs/many-rows.md): i8tc.cu against float64 and dense_i8_rows on the same weights and rows:
the output, its bits over repeats, the added form; and the time of one call of either, from CUDA graphs, over enough copies
of a weight that none is in the L2.
up: the lockstep's receive that ends in the up-projection (K31_LS_MANY_UP) with the peer's message made here: the rows
against float64, the checks and bounds of the wait, from a graph, its time. half: a station's shared expert of a decode
batch (shhalf.HalfTC) against float64, its time against both experts on the GEMV.
latent: the latent down-projection with MegaMoE's input rows against vLLM's prep kernel's on the same rows.
   engine/tests/run_unit.sh i8tc test_i8tc.py [SECTIONS=out,repeat,up,half,latent,time,stamps] [SHAPES=3584x7168,...] [ROWS=16,24]
Exit 0 and "I8TC: ALL PASS"."""
import os
import sys
import types

os.environ.setdefault("EXL3_I8_PDL", "1")
os.environ.setdefault("K31_I8_PDL", "1")
os.environ["K31_I8_TC"] = os.environ["K31_LS_MANY_UP"] = os.environ["K31_LS_MANY_HALF"] = "1"
sys.path.insert(0, "/engine")
import torch  # noqa: E402

from k31_engine import i8tc, w8i  # noqa: E402

dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(int(os.environ.get("SEED", "0")))
SECTIONS = os.environ.get("SECTIONS", "out,repeat,up,half,latent,time,stamps").split(",")
SHAPES = [tuple(int(v) for v in s.split("x")) for s in os.environ.get("SHAPES", "3584x7168,7168x3584,7168x6144,12288x7168").split(",")]
ROWS = [int(v) for v in os.environ.get("ROWS", "16,24").split(",")]
i8tc.ON = True
bad = 0


def check(name, ok, more=""):
    global bad
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {more}", flush=True)


def weight(N, K):
    """A w8i.I8W with random codes (their packed order: any) and scales."""
    w = object.__new__(w8i.I8W)
    w.N, w.K, w.spw, w.rows, w.shape, w.nbytes = N, K, 4, w8i.ROWS, (N, K), N * K
    w.q = (torch.randn(N * K, device=dev, generator=g) * 30 + 128).round().clamp_(0, 255).to(torch.uint8)
    w.s = 1e-3 * (0.5 + torch.rand(N, device=dev, generator=g))
    w.y32 = torch.zeros(8 * N, dtype=torch.float32, device=dev)
    w.ctr = torch.zeros(max(1, N // 16), dtype=torch.int32, device=dev)
    return w


def rows(T, K):
    return (torch.randn(T, K, device=dev, generator=g) * torch.exp(torch.randn(T, 1, device=dev, generator=g))).to(torch.bfloat16)


def gemv(x, w, out, acc=0):
    w8i._lib().dense_i8_rows(x, w.q, w.s, out, w.spw, acc, 1)


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def outputs():
    for N, K in SHAPES:
        w = weight(N, K)
        codes = w8i.unpack(w.q, N, K, 4).float() - 128
        for T in (16, 24, 9, 17, 32, 5, 8, 1):
            if i8tc.ring(N, K, T) == 0:                  # (more of x than fits an SM: such calls stay on the GEMV)
                continue
            x = rows(T, K)
            ref = ((x.double() @ codes.double().T) * w.s.double())
            y = torch.full((T, N), float("nan"), dtype=torch.bfloat16, device=dev)
            i8tc.run(x, w, y)
            same = True
            for _ in range(8):
                z = torch.full((T, N), float("nan"), dtype=torch.bfloat16, device=dev)
                i8tc.run(x, w, z)
                same &= bool(torch.equal(y.view(torch.int16), z.view(torch.int16)))
            b = torch.empty_like(y)
            gemv(x, w, b)
            base = rows(T, N)
            p, q = base.clone(), base.clone()
            i8tc.run(x, w, p, acc=1)
            gemv(x, w, q, acc=1)
            e, eg, ea = rel(y, ref), rel(b, ref), rel(p, q)
            eq = float((y.view(torch.int16) == b.view(torch.int16)).float().mean())
            ok = bool(torch.isfinite(y).all()) and same and e < max(1.2 * eg, 3e-3) and ea < 3e-3
            check(f"{N} x {K}, {T} rows", ok, f"from float64 {e:.1e} (the GEMV {eg:.1e}); {100 * eq:.1f}% of the GEMV's bits; repeats "
                                             f"equal {same}; added to rows {ea:.1e}")
        del w, codes
        torch.cuda.empty_cache()


class Peer:
    """What the kernel's receive reads of the lockstep, in device memory: the landing slot, the forward's number, the
    stations' checksums and plan word, the status."""
    TAG = 129

    def __init__(self, T, K):
        self.T, self.K, n = T, K, T * K * 2
        self.slot = torch.zeros(n + 32, dtype=torch.uint8, device=dev)
        self.rows = self.slot[:n].view(torch.bfloat16).view(T, K)
        self.trailer = self.slot[n:].view(torch.int64)
        self.seq = torch.tensor([7], dtype=torch.int64, device=dev)
        self.cks = torch.tensor([1234567, -89], dtype=torch.int64, device=dev)
        self.plan = torch.tensor([(3 << 56) | 0x5AAAAA], dtype=torch.int64, device=dev)
        self.status = torch.zeros(16, dtype=torch.int32, device=dev)

    def send(self, fwd=None, cks=None, plan=None):
        fwd = int(self.seq[0]) if fwd is None else fwd
        t = self.cks.tolist() if cks is None else cks
        self.trailer.copy_(torch.tensor([*t, (0x15 << 56) | 0x5AAAAA if plan is None else plan, self.TAG + 256 * fwd], device=dev))

    def up(self, own, g_, y, w, eps=1e-5, timeout_ns=3_000_000_000, stamps=None, half=None):
        i8tc.run_up(own, self.slot.data_ptr(), g_, y, w, eps, self.cks, self.plan, self.seq, self.TAG, self.status.data_ptr(),
                    timeout_ns, stamps, half)


def ups():
    N, K = 7168, 3584
    w = weight(N, K)
    codes = (w8i.unpack(w.q, N, K, 4).float() - 128).double()
    for T in (16, 24, 9, 17, 32):
        pr = Peer(T, K)
        own, g_ = rows(T, K), (1 + 0.2 * torch.randn(K, device=dev, generator=g)).to(torch.bfloat16)
        pr.rows.copy_(rows(T, K))
        sh = rows(T, N) * 0.1

        def want(both=True):
            s = (own.float() + (pr.rows.float() if both else 0)).to(torch.bfloat16).double()
            x = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-5) * g_.double()
            return sh.double() + (x @ codes.T) * w.s.double()
        pr.send()
        y = sh.clone()
        pr.up(own, g_, y, w)
        torch.cuda.synchronize()
        e = rel(y, want())
        st = pr.status.tolist()
        same = True
        for _ in range(6):
            z = sh.clone()
            pr.up(own, g_, z, w)
            same &= bool(torch.equal(y.view(torch.int16), z.view(torch.int16)))
        ok = e < 4e-3 and same and st[:3] == [0, 0, 0] and st[12 + 3] == (7 << 8 | 0x15)
        check(f"receive, {T} rows", ok, f"from float64 {e:.1e}; repeats equal {same}; status {st}")
        # from a graph: the forward's number moves on, the message comes after the kernel has begun to wait
        z = sh.clone()
        gr = torch.cuda.CUDAGraph()
        pr.send()
        with torch.cuda.graph(gr):
            pr.up(own, g_, z, w)
        side, eq = torch.cuda.Stream(), True
        for f in (8, 9, 10):
            pr.seq.fill_(f)
            z.copy_(sh)
            torch.cuda.synchronize()
            gr.replay()
            with torch.cuda.stream(side):
                torch.cuda._sleep(200000)
                pr.send(f)
            torch.cuda.synchronize()
            eq &= bool(torch.equal(y.view(torch.int16), z.view(torch.int16)))
        # the peer's half of the shared rows as a second message
        other = rows(T, N) * 0.1
        slot = torch.zeros(T * N * 2 + 32, dtype=torch.uint8, device=dev)
        slot[:T * N * 2].view(torch.bfloat16).view(T, N).copy_(other)
        slot[T * N * 2:].view(torch.int64).copy_(torch.tensor([0, 0, 0, pr.TAG + 256 * 10], device=dev))
        z = sh.clone()
        pr.up(own, g_, z, w, half=slot.data_ptr())
        torch.cuda.synchronize()
        eh = rel(z, want() + other.double())
        check(f"receive, {T} rows, with the peer's half of the shared rows", eh < 4e-3, f"from float64 {eh:.1e}")
        # a message whose checksums and plan word differ; one that never comes: this station's rows alone
        pr.status.zero_()
        pr.send(cks=[1, 2], plan=0x777)
        z = sh.clone()
        pr.up(own, g_, z, w)
        torch.cuda.synchronize()
        a = pr.status.tolist()
        pr.seq.fill_(11)
        z = sh.clone()
        pr.up(own, g_, z, w, timeout_ns=2_000_000)
        torch.cuda.synchronize()
        b, lone = pr.status.tolist(), rel(z, want(False))
        ok = eq and a[1] == 1 and a[2] == 1 and b[0] == 1 and b[9] == 11 and lone < 4e-3
        check(f"receive, {T} rows, from a graph, late, wrong, lost", ok, f"replays equal {eq}; wrong {a[:10]}; lost {b[:10]}, rows {lone:.1e}")
        if T in ROWS:
            pr.seq.fill_(7)
            pr.send()
            ws = [weight(N, K) for _ in range(24)]
            t = timed(lambda i: pr.up(own, g_, z, ws[i % 24]))
            q = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
            t2 = timed(lambda i: gemv(own, ws[i % 24], q, 1))
            print(f"I8TC the receive with the peer's message there, {T} rows: {t:.1f} us a call; the GEMV's product and add alone {t2:.1f}", flush=True)
            del ws
            torch.cuda.empty_cache()


class _Mlp:
    class act_fn:
        beta, linear_beta = 4.0, 25.0


def halves():
    from k31_engine import shhalf
    m = _Mlp()
    m.gate_up_proj, m.down_proj = types.SimpleNamespace(), types.SimpleNamespace()
    gu, dn = weight(12288, 7168), weight(7168, 6144)
    m.gate_up_proj._k31_i8, m.down_proj._k31_i8 = (gu,), (dn,)
    W, D = (w8i.unpack(gu.q, 12288, 7168, 4).float() - 128), (w8i.unpack(dn.q, 7168, 6144, 4).float() - 128)
    hf = [shhalf.HalfTC(m, e) for e in (0, 1)]
    for T in (16, 24, 9, 32):
        h = rows(T, 7168)
        z = (h.double() @ W.double().T) * gu.s.double()
        gv, uv = z[:, :6144], z[:, 6144:]
        act = 4 * torch.tanh(gv / 4) * torch.sigmoid(gv) * 25 * torch.tanh(uv / 25)
        e_, same = [], True
        for e in (0, 1):
            want = (act[:, 3072 * e:3072 * (e + 1)] @ D.double()[:, 3072 * e:3072 * (e + 1)].T) * dn.s.double()
            y = hf[e](h)
            e_.append(rel(y, want))
            same &= all(bool(torch.equal(y.view(torch.int16), hf[e](h).view(torch.int16))) for _ in range(4))
        check(f"a shared expert, {T} rows", max(e_) < 5e-3 and same, f"from float64 {e_[0]:.1e}, {e_[1]:.1e}; repeats equal {same}")
        if T in ROWS:
            a, y = torch.empty((T, 12288), dtype=torch.bfloat16, device=dev), torch.empty((T, 7168), dtype=torch.bfloat16, device=dev)
            g6 = [weight(12288, 7168) for _ in range(4)]
            d6 = [weight(7168, 6144) for _ in range(4)]
            hs = []
            for i in range(4):
                mm = _Mlp()
                mm.gate_up_proj, mm.down_proj = types.SimpleNamespace(_k31_i8=(g6[i],)), types.SimpleNamespace(_k31_i8=(d6[i],))
                hs.append(shhalf.HalfTC(mm, 0))

            def both(i):
                gemv(h, g6[i % 4], a)
                gemv(a[:, :6144].contiguous(), d6[i % 4], y)
            print(f"I8TC a shared expert of two, {T} rows: {timed(lambda i: hs[i % 4](h)):.1f} us; both on the GEMV "
                  f"{timed(both):.1f}", flush=True)
            del g6, d6, hs
            torch.cuda.empty_cache()


def latents():
    from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs
    w = weight(3584, 7168)
    for T in (16, 24, 9, 32):
        x = rows(T, 7168)
        x[1] *= 0
        x[2] *= 1e-6
        y, z = (torch.empty((T, 3584), dtype=torch.bfloat16, device=dev) for _ in range(2))
        mk = lambda: (torch.zeros(T, 3584, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn),       # noqa: E731
                      torch.zeros(T, 28, dtype=torch.int32, device=dev))
        (xq, xsf), (xr, xsr) = mk(), mk()
        i8tc.latent(x, w, y, xq, xsf)
        i8tc.run(x, w, z)
        prepare_megamoe_inputs(y, torch.zeros(T, 16, device=dev), torch.zeros(T, 16, dtype=torch.int64, device=dev), xr, xsr,
                               torch.zeros(T, 16, dtype=torch.int64, device=dev), torch.zeros(T, 16, device=dev))
        same = torch.equal(y, z)
        dq = int((xq.view(torch.uint8) != xr.view(torch.uint8)).sum())
        ds = int((xsf.contiguous().view(torch.uint8) != xsr.contiguous().view(torch.uint8)).sum())
        check(f"latent rows and MegaMoE's input, {T} rows", bool(same) and dq == 0 and ds == 0,
              f"rows equal {bool(same)}; codes that differ {dq}, scales {ds}")


def repeats():
    """How often a call differs from the GEMV's bits by more than a step, and where: by x's row (the pair's first SM holds the
    first 8 or 16) and by the 128 output rows (even: the pair's first SM's)."""
    for N, K, T in ((3584, 7168, 16), (7168, 3584, 16), (7168, 6144, 24)):
        w, bad_, rows_, cols_ = weight(N, K), 0, set(), set()
        b = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
        n = int(os.environ.get("REPEATS", "300"))
        for _ in range(n):
            x = rows(T, K)
            y = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
            i8tc.run(x, w, y)
            gemv(x, w, b)
            d = (y.float() - b.float()).abs() > 0.05 * b.float().abs().mean(1, keepdim=True)
            d |= ~torch.isfinite(y)
            if bool(d.any()):
                bad_ += 1
                rows_ |= set(torch.nonzero(d.any(1)).flatten().tolist())
                cols_ |= set(torch.nonzero(d.view(T, -1, 128).any(0).any(-1)).flatten().tolist())
        check(f"{N} x {K}, {T} rows, {n} times on new rows", bad_ == 0, f"{bad_} wrong; rows of x {sorted(rows_)}; output by 128 "
              f"{sorted(cols_)[:24]}")


def timed(fn, reps=24, replays=10):
    fn(0)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for i in range(reps):
            fn(i)
    gr.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(replays):
        gr.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / (replays * reps)


def times():
    for N, K in SHAPES:
        ws = [weight(N, K) for _ in range(max(2, -(-(512 << 20) // (N * K))))]
        for T in ROWS:
            x, y = rows(T, K), torch.empty((T, N), dtype=torch.bfloat16, device=dev)
            a = timed(lambda i: gemv(x, ws[i % len(ws)], y))
            out = []
            for ring in (int(v) for v in os.environ.get("RINGS", "8").split(",")):
                i8tc.RING = ring
                r = i8tc.ring(N, K, T, ring)
                if r == 0:
                    continue
                out.append(f"ring {r}: {timed(lambda i: i8tc.run(x, ws[i % len(ws)], y)):.1f}")
            i8tc.RING = 8
            print(f"I8TC {N} x {K}, {T} rows, us a call: the GEMV {a:.1f}; the tensor cores, {', '.join(out)} "
                  f"(the HBM at 6.5 TB/s: {N * K / 6.5e6:.1f})", flush=True)
        del ws
        torch.cuda.empty_cache()


def stamps():
    FL = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    NAMES = ["entry", "x there", "first stage there", "last product asked", "last product done", "a tile out", "end"]
    for N, K in SHAPES:
        w = weight(N, K)
        for T in ROWS:
            if i8tc.ring(N, K, T) == 0:
                continue
            x, y = rows(T, K), torch.empty((T, N), dtype=torch.bfloat16, device=dev)
            ST = torch.zeros((152, 8), dtype=torch.int64, device=dev)
            med = []
            for rep in range(8):
                ST.zero_()
                FL.fill_(rep)
                torch.cuda.synchronize()
                i8tc.run(x, w, y, stamps=ST.data_ptr())
                torch.cuda.synchronize()
                s = ST.cpu()
                t0 = int(s[:, 0].min())
                med.append([[(int(v) - t0) / 1e3 for v in s[:, i] if int(v)] for i in range(7)])
            med.sort(key=lambda m: max(m[6]))
            m = med[len(med) // 2]
            print(f"I8TC {N} x {K}, {T} rows, cold, alone; us after the first block's start (min/median/max): " + "; ".join(
                f"{n} {min(v):.1f}/{sorted(v)[len(v) // 2]:.1f}/{max(v):.1f}" for n, v in zip(NAMES, m) if v), flush=True)
        del w


if "out" in SECTIONS:
    outputs()
if "repeat" in SECTIONS:
    repeats()
if "up" in SECTIONS:
    ups()
if "half" in SECTIONS:
    halves()
if "latent" in SECTIONS:
    latents()
if "time" in SECTIONS:
    times()
if "stamps" in SECTIONS:
    stamps()
print(f"I8TC: {'ALL PASS' if not bad else f'{bad} FAILED'}", flush=True)
sys.exit(1 if bad else 0)
