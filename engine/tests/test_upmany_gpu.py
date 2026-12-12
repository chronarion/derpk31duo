"""K31_LS_MANY_UP's kernel on one GB300 (docs/many-rows.md; duo/upmany.cu): the end of a decode batch's MoE layer for 9 - 24
rows, with the peer's message made here (its landing slot, trailer, forward counter, status words as the lockstep's):
  the rows against float64 (sh + up(rms_norm(bf16(own + peer)))), the same bits in repeats; from a CUDA graph with the
  forward's number moving on and the message landing after the kernel began to wait; a message whose checksums and plan
  word differ (counted); one that never comes (one timeout, this station's partial alone); the time of a call with the
  message there, against today's three kernels (the sum, vLLM's rms_norm, the GEMV adding: dense_i8_rows)
   engine/tests/run_unit.sh upmany test_upmany_gpu.py K31_UPMANY_LIB=/out/duo/libupmany.so     ("UPMANY: ALL PASS")
K31_UPMANY_REF=/out/duo/libupmany2.so: also the same calls through that library, bit for bit (its form's own bits)."""
import os
import sys

os.environ.setdefault("EXL3_I8_PDL", "1")
os.environ["K31_LS_MANY_UP"] = "1"
sys.path.insert(0, "/engine")
import torch  # noqa: E402

import vllm._custom_ops  # noqa: E402,F401  (torch.ops._C)
from k31_engine import upmany, w8i  # noqa: E402

dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(5)
N, K, TAG = 7168, 3584, 129
ROWS = [int(v) for v in os.environ.get("ROWS", "16,24,9,17").split(",")]
bad = 0


def check(name, ok, more=""):
    global bad
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {more}", flush=True)


def weight():
    w = object.__new__(w8i.I8W)
    w.N, w.K, w.spw, w.rows, w.shape, w.nbytes = N, K, 4, w8i.ROWS, (N, K), N * K
    w.q = (torch.randn(N * K, device=dev, generator=g) * 30 + 128).round().clamp_(0, 255).to(torch.uint8)
    w.s = 1e-3 * (0.5 + torch.rand(N, device=dev, generator=g))
    w.y32 = torch.zeros(8 * N, dtype=torch.float32, device=dev)
    w.ctr = torch.zeros(N // 16, dtype=torch.int32, device=dev)
    return w


def rows(T, n):
    return (torch.randn(T, n, device=dev, generator=g) * torch.exp(torch.randn(T, 1, device=dev, generator=g))).to(torch.bfloat16)


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


class Peer:
    """The lockstep's side of the receive: the landing slot, the forward's number, this station's checksums and plan word,
    the status words."""

    def __init__(self, T):
        self.T, n = T, T * K * 2
        self.slot = torch.zeros(n + 32, dtype=torch.uint8, device=dev)
        self.rows = self.slot[:n].view(torch.bfloat16).view(T, K)
        self.trailer = self.slot[n:].view(torch.int64)
        self.seq = torch.tensor([7], dtype=torch.int64, device=dev)
        self.cks = torch.tensor([1234567, -89], dtype=torch.int64, device=dev)
        self.plan = torch.tensor([(3 << 56) | 0x5AAAAA], dtype=torch.int64, device=dev)
        self.status = torch.zeros(16, dtype=torch.int32, device=dev)
        self.made = {}
        self.cks_host = [1234567, -89]

    def send(self, fwd=None, cks=None, plan=None):
        """The trailer, by one copy on the device from a tensor made beforehand (no allocation or copy from the host,
        which may wait for the device while the kernel waits for this very trailer)."""
        fwd = int(self.seq[0]) if fwd is None else fwd
        t = self.cks_host if cks is None else cks
        key = (fwd, tuple(t), plan)
        if key not in self.made:
            self.made[key] = torch.tensor([*t, (0x15 << 56) | 0x5AAAAA if plan is None else plan, TAG + 256 * fwd], device=dev)
        self.trailer.copy_(self.made[key])

    def prepare(self, fwds):
        for f in fwds:
            self.send(f)

    def up(self, own, g_, y, w, timeout_ns=3_000_000_000, half=None, stamps=None):
        upmany.run(own, self.slot.data_ptr(), g_, y, w, 1e-5, self.cks, self.plan, self.seq, TAG, self.status.data_ptr(),
                   timeout_ns, s_peer=half, stamps=stamps)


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


w = weight()
codes = (w8i.unpack(w.q, N, K, 4).float() - 128).double()


def where(a, b):
    """Which rows and output strips of two results differ, and by how much."""
    d = (a.float() - b.float()).abs()
    bad = (a.view(torch.int16) != b.view(torch.int16))
    if not bool(bad.any()):
        return "equal"
    rows_ = sorted(set(bad.nonzero()[:, 0].tolist()))
    strips = sorted(set((bad.nonzero()[:, 1] // 16).tolist()))
    return (f"{int(bad.sum())} values differ, rows {rows_[:24]}, strips {strips[:12]}{'...' if len(strips) > 12 else ''} "
            f"({len(strips)} of 448), max |diff| {float(d.max()):.2e} against max |y| {float(b.float().abs().max()):.2e}")


if os.environ.get("DIAG"):                                 # the 16-row graph replay that differed: where, and when
    for T in [int(v) for v in os.environ["DIAG"].split(",")]:
        pr = Peer(T)
        own, g_ = rows(T, K), (1 + 0.2 * torch.randn(K, device=dev, generator=g)).to(torch.bfloat16)
        pr.rows.copy_(rows(T, K))
        sh = rows(T, N) * 0.1
        side = torch.cuda.Stream()
        out = {}
        pr.prepare((7, 8, 9, 10, 11))
        pr.seq.fill_(7)
        for pdl in (True, False):
            upmany.PDL = pdl
            pr.seq.fill_(7)
            pr.send()
            y = sh.clone()
            pr.up(own, g_, y, w)
            torch.cuda.synchronize()
            # eager, the message late
            pr.seq.fill_(8)
            z = sh.clone()
            pr.up(own, g_, z, w)
            with torch.cuda.stream(side):
                torch.cuda._sleep(200000)
                pr.send(8)
            torch.cuda.synchronize()
            out["eager late"] = where(z, y)
            # a graph, the message there, then late
            zg = sh.clone()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                pr.up(own, g_, zg, w)
            pr.seq.fill_(8)
            zg.copy_(sh)
            torch.cuda.synchronize()
            gr.replay()
            torch.cuda.synchronize()
            out["graph there"] = where(zg, y)
            for f in (9, 10, 11):
                pr.seq.fill_(f)
                zg.copy_(sh)
                torch.cuda.synchronize()
                gr.replay()
                with torch.cuda.stream(side):
                    torch.cuda._sleep(200000)
                    pr.send(f)
                torch.cuda.synchronize()
                out[f"graph late {f}"] = where(zg, y)
            for k, v in out.items():
                print(f"UPMANY DIAG {T} rows, programmatic launch {pdl}, {k}: {v}", flush=True)
        upmany.PDL = True
    print("UPMANY DIAG: DONE", flush=True)
    sys.exit(0)
# (torch's sleep kernel loaded now: its first launch loads its module, which waited for the kernel that waits for the message
# it was to let through: that wait then timed out, and the 16-row graph check failed, 12-11 11:27)
torch.cuda._sleep(1000)
torch.cuda.synchronize()
for T in ROWS:
    pr = Peer(T)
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
    check(f"{T} rows", ok, f"from float64 {e:.1e}; repeats equal {same}; status {st}")
    # from a graph: the forward's number moves on, the message lands after the kernel has begun to wait
    pr.prepare((8, 9, 10))
    pr.seq.fill_(7)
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
    # the peer's half of the shared rows as a second message (K31_LS_MANY_HALF)
    other = rows(T, N) * 0.1
    slot = torch.zeros(T * N * 2 + 32, dtype=torch.uint8, device=dev)
    slot[:T * N * 2].view(torch.bfloat16).view(T, N).copy_(other)
    slot[T * N * 2:].view(torch.int64).copy_(torch.tensor([0, 0, 0, TAG + 256 * int(pr.seq[0])], device=dev))
    z = sh.clone()
    pr.up(own, g_, z, w, half=slot.data_ptr())
    torch.cuda.synchronize()
    eh = rel(z, want() + other.double())
    check(f"{T} rows, with the peer's half of the shared rows", eh < 4e-3, f"from float64 {eh:.1e}")
    # a message whose checksums and plan word differ; one that never comes: this station's partial alone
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
    check(f"{T} rows, from a graph, late, wrong, lost", ok, f"replays equal {eq}; wrong {a[:10]}; lost {b[:10]}, rows {lone:.1e}")
    if T in (16, 24):
        pr.seq.fill_(7)
        pr.send()
        ws = [weight() for _ in range(12)]
        t = timed(lambda i: pr.up(own, g_, z, ws[i % 12]))
        q, s2, x2 = (torch.empty((T, n), dtype=torch.bfloat16, device=dev) for n in (N, K, K))

        def today(i):
            torch.add(own, pr.rows, out=s2)
            torch.ops._C.rms_norm(x2, s2, g_, 1e-5)
            w8i._lib().dense_i8_rows(x2, ws[i % 12].q, ws[i % 12].s, q, 4, 1, 1)
        t2 = timed(today)
        print(f"UPMANY {T} rows, the message there, us a call: this kernel {t:.1f}; the sum, vLLM's rms_norm and the GEMV adding "
              f"{t2:.1f}", flush=True)
        # block 0's own clock, one call alone (cold weights): start, first chunk there, trailer seen, x there, products, end
        st = torch.zeros(8, dtype=torch.int64, device=dev)
        for k in range(3):
            st.zero_()
            pr.up(own, g_, z, ws[k], stamps=st)
            torch.cuda.synchronize()
        v = [int(u) for u in st.tolist()]
        d = lambda k: (v[k] - v[0]) / 1e3 if v[k] else float("nan")  # noqa: E731
        print(f"UPMANY {T} rows, block 0, us after its start: trailer {d(2):.2f}, s {d(6):.2f}, x there {d(3):.2f}, "
              f"first chunk {d(1):.2f}, products done {d(4):.2f}, warps' sums {d(7):.2f}, end {d(5):.2f}; the message to the "
              f"end {(v[5] - v[2]) / 1e3:.2f}", flush=True)
        del ws
        torch.cuda.empty_cache()
REF = os.environ.get("K31_UPMANY_REF", "")
if REF:                                                    # another form's library on the same calls: the same bits
    def through(path, fn):
        saved = upmany._S["lib"], upmany.LIB
        upmany._S["lib"], upmany.LIB = None, path
        try:
            return fn()
        finally:
            upmany._S["lib"], upmany.LIB = saved
    for T in ROWS:
        pr = Peer(T)
        own, g_ = rows(T, K), (1 + 0.2 * torch.randn(K, device=dev, generator=g)).to(torch.bfloat16)
        pr.rows.copy_(rows(T, K))
        sh = rows(T, N) * 0.1
        pr.seq.fill_(7)
        pr.send()
        z1, z2 = sh.clone(), sh.clone()
        pr.up(own, g_, z1, w)
        through(REF, lambda: pr.up(own, g_, z2, w))
        torch.cuda.synchronize()
        check(f"{T} rows: this library's rows = {REF}'s, bit for bit", torch.equal(z1.view(torch.int16), z2.view(torch.int16)),
              where(z1, z2))
print("UPMANY: " + ("ALL PASS" if bad == 0 else f"{bad} FAILED"), flush=True)
sys.exit(1 if bad else 0)
