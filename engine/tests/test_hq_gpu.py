"""K31_HQ's kernel (duo/hq.cu) on one GB300:
  bits    T = 1 .. 8 rows: the logits against float32 arithmetic (relative 1e-5), the latent rows and the shared half's act
          within 2 BF16 steps of dense_i8's and shi8.cu's, MegaMoE's MXFP8 rows those of the latent rows bit for bit,
          h's checksum, the two words; 30 runs of a call: the same bits
  times   20 layers' weights in turn (cold: not in the L2), from CUDA graphs: the logits, the latent rows and the end
          after h, medians over 60 forwards; with the shared half's down behind it (a Kineto trace)
   python3 -I tests/test_hq_gpu.py [T]          (mounts: /engine, /duo)     ("HQ: ALL PASS")"""
import os
import statistics
import sys
import types

sys.path.insert(0, "/engine")
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
os.environ["K31_SHARED_I8"] = "1"
os.environ.update(K31_STAGER_STAGES="3", K31_CARVEOUT="1")
os.environ.setdefault("K31_PDL", "1")
os.environ["K31_MEGAMOE_NOPREP"], os.environ["K31_NOPREP_FRONT"], os.environ["K31_STAGE_ALL"] = "1", "1", "1"
import torch  # noqa: E402

from k31_engine import hq, shhalf, w8i  # noqa: E402

T0 = int(sys.argv[1]) if len(sys.argv) > 1 else 5
LY = int(os.environ.get("NL", "20"))
E, H, LAT, I = 896, 7168, 3584, 6144
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(5)
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


rnd = lambda n, k: (torch.randn(n, k, device=dev, generator=g) * k ** -0.5).to(torch.bfloat16)  # noqa: E731
src = (torch.randn(8, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
WR = [rnd(E, H) for _ in range(2)]
PR = [hq.pack_router(WR[l % 2]).clone() for l in range(LY)]
LD = [w8i.I8W(rnd(LAT, H)) for _ in range(LY)]
HF = []
for l in range(LY):
    m = types.SimpleNamespace(gate_up_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(rnd(2 * I, H)),)),
                              down_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(rnd(H, I)),)),
                              act_fn=types.SimpleNamespace(beta=4.0, linear_beta=25.0))
    HF.append(shhalf.HalfI8(m, l % 2))
ctr = torch.zeros(1, dtype=torch.int64, device=dev)
word = torch.zeros(2, dtype=torch.int64, device=dev)
WORDS = (word.data_ptr() + 8, ctr.data_ptr(), 9)
hq.lib()
_, FXS, CNTB, PARTS = hq._LIB["layout"]


def take(acc, T):
    """The router's sums of T rows as float32 (checked complete), cleared."""
    v = acc[:T].clone()
    full = bool(((v & ((1 << CNTB) - 1)) == PARTS).all()) and not acc[T:].any()
    acc[:T] = 0
    return (v >> CNTB).double().mul(2.0 ** -FXS).float(), full


def steps(a, b):
    """the largest distance of two BF16 tensors in steps"""
    def k(t):
        i = t.contiguous().view(torch.int16).int()
        return torch.where(i < 0, -(i & 0x7FFF), i)
    return int((k(a) - k(b)).abs().max())


def act_of(hf, x):
    """duo/shi8.cu's gate/up"""
    T = x.shape[0]
    out = torch.empty((T, shhalf.U), dtype=torch.bfloat16, device=dev)
    rc = shhalf._lib().shi8_gu(torch.cuda.current_stream().cuda_stream, hf.wg, hf.sg, hf.wu, hf.su, hf.kg, x.data_ptr(),
                               out.data_ptr(), T, shhalf.U, H, hf.beta, hf.lbeta, 16, 2, 0)
    assert rc == 0, rc
    return out


def cksum(x):
    w = x.contiguous().view(torch.int16).long().reshape(-1) & 0xFFFF
    i = torch.arange(1, w.numel() + 1, device=dev)
    M = 1 << 64
    return [int(w.sum()) % M, int((w * i).sum()) % M]


worst, sy, sa, mx_ok, ck_ok, w_ok, full, rly, rla, rld = 0.0, 0, 0, True, True, True, True, 0.0, 0.0, 0.0
for T in range(1, 9):
    for l in range(4):
        x = src[:T].contiguous() * (1.0 + l)
        xq = torch.zeros(16, LAT, dtype=torch.uint8, device=dev)
        xs = torch.zeros(16, LAT // 128, dtype=torch.int32, device=dev)
        ck = torch.zeros(2, dtype=torch.int64, device=dev)
        ctr.add_(1)
        acc, y, act = hq.launch(x, PR[l], LD[l], HF[l], xq, xs, cks=ck, words=WORDS, pdl=False)
        lg, f = take(acc, T)
        full &= f
        ref = x.float() @ WR[l % 2].float().t()
        worst = max(worst, ((lg - ref).norm(dim=1) / ref.norm(dim=1)).max().item())
        y2 = torch.empty_like(y)
        LD[l](x, y2)
        sy = max(sy, steps(y, y2))
        sa = max(sa, steps(act, act_of(HF[l], x)))
        xq2, xs2 = torch.zeros_like(xq), torch.zeros_like(xs)
        w8i._lib().dense_i8_mx_quant(y, xq2, xs2)
        mx_ok &= torch.equal(xq, xq2) and torch.equal(xs, xs2)
        ck_ok &= [int(v) % (1 << 64) for v in ck.tolist()] == cksum(x)
        s = 9 + 256 * int(ctr[0])
        w_ok &= word.tolist() == [0, s]
        rel = ((y.float() - y2.float()).norm() / y2.float().norm()).item()
        a2 = act_of(HF[l], x)
        rea = ((act.float() - a2.float()).norm() / a2.float().norm()).item()
        rly, rla = max(rly, rel), max(rla, rea)
        d1, d2 = hq.down(HF[l], act, pdl=False), torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        assert shhalf._lib().shi8_dn(torch.cuda.current_stream().cuda_stream, HF[l].wd, HF[l].sd, HF[l].kd, act.data_ptr(),
                                     d2.data_ptr(), T, H, shhalf.U, 16, 1, 0) == 0
        rld = max(rld, ((d1.float() - d2.float()).norm() / d2.float().norm()).item())
_, cnt = hq.scratch(dev)
check(f"logits against float32: max rel. {worst:.1e}; the sums complete {full}", worst < 1e-5 and full)
check(f"latent rows against dense_i8's: rel. {rly:.1e} (at most {sy} BF16 steps apart); act against shi8.cu's: {rla:.1e} "
      f"({sa}); the down against shi8.cu's {rld:.1e}", rly < 2e-3 and rla < 3e-3 and rld < 3e-3)
check(f"MXFP8 rows those of the latent rows {mx_ok}; checksums {ck_ok}; words {w_ok}; counters back to 0 {int(cnt.abs().sum()) == 0}",
      mx_ok and ck_ok and w_ok and int(cnt.abs().sum()) == 0)
x = src[:T0].contiguous()
xq, xs = torch.zeros(16, LAT, dtype=torch.uint8, device=dev), torch.zeros(16, LAT // 128, dtype=torch.int32, device=dev)


def once():
    acc, y, act = hq.launch(x, PR[0], LD[0], HF[0], xq, xs, pdl=False)
    r = [acc.clone(), y.clone(), act.clone()]
    acc.zero_()
    return r


r0 = once()
check("30 runs: the same bits", all(all(torch.equal(a, b) for a, b in zip(r0, once())) for _ in range(30)))

# times on cold weights
tm = torch.zeros(4 * 4096, dtype=torch.int64, device=dev)
HS = [torch.empty(T0, H, dtype=torch.bfloat16, device=dev) for _ in range(LY)]
keep = []


def fwd(down, ring):                                  # down: 0 none, 1 shi8.cu's, 2 hq.cu's
    for l in range(LY):
        ctr.add_(1)
        torch.mul(src[:T0], 1.0, out=HS[l])
        acc, y, act = hq.launch(HS[l], PR[l], LD[l], HF[l], xq, xs, words=WORDS, times=tm.data_ptr(), ring=ring)
        keep.extend([y, act])
        if down == 2:
            keep.append(hq.down(HF[l], act, pdl=True))
        elif down:
            o = torch.empty((T0, H), dtype=torch.bfloat16, device=dev)
            hf = HF[l]
            rc = shhalf._lib().shi8_dn(torch.cuda.current_stream().cuda_stream, hf.wd, hf.sd, hf.kd, act.data_ptr(),
                                       o.data_ptr(), T0, H, shhalf.U, 16, 1, 1)
            assert rc == 0, rc
            keep.append(o)


q = lambda v: statistics.median(v)  # noqa: E731
for down, ring in ((0, hq.RING), (2, hq.RING)):
    fwd(down, ring)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fwd(down, ring)
    for _ in range(3):
        gr.replay()
    torch.cuda.synchronize()
    tm.zero_()
    n0 = int(ctr[0])
    for _ in range(60):
        gr.replay()
    torch.cuda.synchronize()
    v = tm.view(-1, 4).cpu()
    rows = [v[k % 4096].tolist() for k in range(n0 + 1, n0 + 1 + 60 * LY)]
    d = [[(r[i] - r[0]) / 1e3 for i in (1, 2, 3)] for r in rows if min(r) > 0]
    print(f"HQ cold, T {T0}, ring {ring}{('', ", shi8's down behind it", ", its down behind it")[down]} ({len(d)} calls), us after h: router "
          f"{q([r[0] for r in d]):.1f}, latent rows {q([r[1] for r in d]):.1f}, end {q([r[2] for r in d]):.1f} (p90 "
          f"{sorted(r[2] for r in d)[int(0.9 * len(d))]:.1f})", flush=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            gr.replay()
            torch.cuda.synchronize()
    ev = sorted((e.start_ns(), e.start_ns() + e.duration_ns(), e.name()) for e in prof.profiler.kineto_results.events()
                if e.duration_ns() > 0 and ("k_hq" in e.name() or "k_sh" in e.name()))
    hqs = [i for i, e in enumerate(ev) if "k_hq(" in e[2] or e[2].startswith("k_hq") and "k_hqd" not in e[2]]
    if down:
        dd = [((ev[i + 1][0] - ev[i][0]) / 1e3, (ev[i + 1][1] - ev[i][0]) / 1e3) for i in hqs
              if i + 1 < len(ev) and ("k_sh" in ev[i + 1][2] or "k_hqd" in ev[i + 1][2])]
        print(f"HQ trace: k_hq {q([(ev[i][1] - ev[i][0]) / 1e3 for i in hqs]):.1f} us; the down {q([a for a, _ in dd]):.1f} -> "
              f"{q([b for _, b in dd]):.1f}", flush=True)
    else:
        print(f"HQ trace: k_hq {q([(ev[i][1] - ev[i][0]) / 1e3 for i in hqs]):.1f} us", flush=True)

# the routing front beside the kernel: does its block (and a 48-block stand-in for the stager) find room next to one of the 152?
from k31_engine import noprep  # noqa: E402

row = torch.full((E,), -1, dtype=torch.int32, device=dev)
row[:300] = torch.arange(300, dtype=torch.int32, device=dev)
bank = torch.full((E,), -1, dtype=torch.int32, device=dev)
bias = torch.zeros(E, device=dev)
pend = (torch.zeros(16, 16, dtype=torch.int32, device=dev), torch.zeros(16, 16, dtype=torch.int64, device=dev),
        torch.zeros(1, dtype=torch.int32, device=dev))
stats, ti = torch.zeros(4, dtype=torch.int32, device=dev), torch.zeros(16, 16, dtype=torch.int64, device=dev)
tw = torch.zeros(16, 16, device=dev)
aux = torch.cuda.Stream()


def fwd2(early):
    main = torch.cuda.current_stream()
    for l in range(LY):
        ctr.add_(1)
        if early:                                     # the front first (it polls), then h and the kernel
            aux.wait_stream(main)
        torch.mul(src[:T0], 1.0, out=HS[l])
        if not early:
            aux.wait_stream(main)
        acc, y, act = hq.launch(HS[l], PR[l], LD[l], HF[l], xq, xs, words=WORDS, times=tm.data_ptr())
        with torch.cuda.stream(aux):
            r = noprep.front_kernel(T0, row, bank, 3, 428, 16, ti, tw, None, bias, True, 1.0, stats=stats, pend=pend,
                                    psrc=False, acc=(acc, hq.layout()))
        keep.extend([y, act, *r])
        main.wait_stream(aux)


hq.scratch(dev)[0].zero_()
for early, arm in ((False, "today"), (False, "carveout 100"), (True, "carveout 100")):
    pct = 100 if arm == "carveout 100" else -1
    assert hq.lib().hq_carveout(pct) == 0 and noprep._flib().k31_front_carveout(pct) == 0
    fwd2(early)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fwd2(early)
    for _ in range(3):
        gr.replay()
    torch.cuda.synchronize()
    tm.zero_()
    n0 = int(ctr[0])
    for _ in range(60):
        gr.replay()
    torch.cuda.synchronize()
    v = tm.view(-1, 4).cpu()
    rows = [v[k % 4096].tolist() for k in range(n0 + 1, n0 + 1 + 60 * LY)]
    d = [[(r[i] - r[0]) / 1e3 for i in (1, 2, 3)] for r in rows if min(r) > 0]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            gr.replay()
            torch.cuda.synchronize()
    ev = sorted((e.start_ns(), e.start_ns() + e.duration_ns(), e.name()) for e in prof.profiler.kineto_results.events()
                if e.duration_ns() > 0 and ("k_hq" in e.name() or "front_kernel" in e.name()))
    h, f = [e for e in ev if "k_hq" in e[2]], [e for e in ev if "front_kernel" in e[2]]
    m_ = min(len(h), len(f))
    print(f"HQ + the front ({'first' if early else 'after h'}; {arm}), T {T0}: us after h: router {q([r[0] for r in d]):.1f}, end "
          f"{q([r[2] for r in d]):.1f} (p90 {sorted(r[2] for r in d)[int(0.9 * len(d))]:.1f}); trace, from k_hq's start: "
          f"k_hq's end {q([(a[1] - a[0]) / 1e3 for a in h]):.1f}, the front {q([(b[0] - a[0]) / 1e3 for a, b in zip(h[:m_], f[:m_])]):.1f} -> "
          f"{q([(b[1] - a[0]) / 1e3 for a, b in zip(h[:m_], f[:m_])]):.1f}; sums left {int((hq.scratch(dev)[0] != 0).sum())}", flush=True)

# K31_HQ_CHAIN: main: the kernel, the stager (behind the front's word; nothing to stage), then MegaMoE's stand-in (the half's
# down, a programmatic dependent of the stager alone, on the kernel's act): its output that of the act computed alone
from k31_engine import stager2  # noqa: E402

sm2, slut = stager2._module(), stager2._lut(dev)
geo = [0, 1, 6144, 3584, 28, 24, 336, 168, 42, 21, 16384, 16384]
none = torch.empty(0, dtype=torch.int32, device=dev)
aux2 = torch.cuda.Stream(priority=-1)
fw = torch.zeros(1, dtype=torch.int64, device=dev)
assert hq.lib().hq_carveout(100) == 0 and noprep._flib().k31_front_carveout(100) == 0


def fwd3(early):
    main, out = torch.cuda.current_stream(), []
    for l in range(LY):
        ctr.add_(1)
        if early:
            aux2.wait_stream(main)
        torch.mul(src[:T0], 1.0 + 0.1 * l, out=HS[l])
        if not early:
            aux2.wait_stream(main)
        acc, y, act = hq.launch(HS[l], PR[l], LD[l], HF[l], xq, xs, words=WORDS, times=tm.data_ptr(), early=True)
        with torch.cuda.stream(aux2):
            r = noprep.front_kernel(T0, row, bank, 3, 428, 16, ti, tw, None, bias, True, 1.0, stats=stats, pend=pend,
                                    psrc=False, acc=(acc, hq.layout()), done=(fw.data_ptr(), ctr.data_ptr(), 9))
        sm2.stage(0, 0, r[3], none, [0] * 4, [0] * 4, [0] * 4, 0, 0, geo, slut, 48, [fw.data_ptr(), ctr.data_ptr(), 9])
        o = hq.down(HF[l], act, pdl=True)
        out.append(o)
        keep.extend([y, act, *r, o])
        main.wait_stream(aux2)
    return out


refs = []
for l in range(LY):
    x = torch.mul(src[:T0], 1.0 + 0.1 * l)
    ctr.add_(1)
    acc, y, act = hq.launch(x, PR[l], LD[l], HF[l], xq, xs, pdl=False)
    acc.zero_()
    refs.append(hq.down(HF[l], act, pdl=False))
torch.cuda.synchronize()
for early in (False, True):
    fwd3(early)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        outs = fwd3(early)
    good = 0
    for _ in range(20):
        for o in outs:
            o.zero_()
        gr.replay()
        torch.cuda.synchronize()
        good += all(torch.equal(a, b) for a, b in zip(outs, refs))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            gr.replay()
            torch.cuda.synchronize()
    ev = sorted((e.start_ns(), e.start_ns() + e.duration_ns(), e.name()) for e in prof.profiler.kineto_results.events()
                if e.duration_ns() > 0)
    pick = lambda w, nw="\0": [e for e in ev if w in e[2] and nw not in e[2]]   # noqa: E731
    h, f, g_, dn = pick("k_hq", "k_hqd"), pick("front_kernel"), pick("stage_kernel"), pick("k_hqd")
    rel = lambda v, i: q([(b[i] - a[0]) / 1e3 for a, b in zip(h, v)])   # noqa: E731
    check(f"chain (the front {'first' if early else 'after h'}): the stand-in's rows right in {good} of 20 replays", good == 20)
    print(f"      from k_hq's start (us): its end {rel(h, 1):.1f}; the front {rel(f, 0):.1f} -> {rel(f, 1):.1f}; the stager "
          f"{rel(g_, 0):.1f} -> {rel(g_, 1):.1f}; the stand-in {rel(dn, 0):.1f} -> {rel(dn, 1):.1f}", flush=True)
    if hasattr(noprep._flib(), "k31_front_stamps"):    # (K31_FRONT_LIB: a build with -DFRONT_STAMPS)
        import ctypes
        tm.zero_()
        n0 = int(ctr[0])
        for _ in range(60):
            gr.replay()
        torch.cuda.synchronize()
        buf = (ctypes.c_ulonglong * (4096 * 8))()
        assert noprep._flib().k31_front_stamps(buf) == 0
        fs, v = torch.frombuffer(buf, dtype=torch.int64).view(4096, 8), tm.view(-1, 4).cpu()
        rows = [(v[k % 4096], fs[k % 4096]) for k in range(n0 + 1, n0 + 1 + 60 * LY)]
        rows = [(a, b) for a, b in rows if int(a.min()) > 0]
        md = lambda i: q([(int(b[i]) - int(a[0])) / 1e3 for a, b in rows])   # noqa: E731
        kq = lambda i: q([(int(a[i]) - int(a[0])) / 1e3 for a, b in rows])   # noqa: E731
        print(f"      after h (us): the kernel's router sums {kq(1):.1f}, its end {kq(3):.1f}; the front starts {md(0):.1f}, dry "
              f"pass done {md(1):.1f}, its own sums in {md(2):.1f}, all scored {md(3):.1f}, top 16 {md(4):.1f}, the word "
              f"{md(5):.1f}, end {md(7):.1f} (the band's plan, if any, {md(6):.1f})", flush=True)


# K31_HQ_DOWN: the half's down between the merged kernel and the stager, each the programmatic dependent of the one before; then
# MegaMoE's stand-in (the down of the same act once more): both right, and how soon after the kernel's end the stand-in starts
def fwd4(down):
    main, out = torch.cuda.current_stream(), []
    for l in range(LY):
        ctr.add_(1)
        aux2.wait_stream(main)
        torch.mul(src[:T0], 1.0 + 0.1 * l, out=HS[l])
        acc, y, act = hq.launch(HS[l], PR[l], LD[l], HF[l], xq, xs, words=WORDS, times=tm.data_ptr(), early=True)
        if down:
            out.append(hq.down(HF[l], act, pdl=True, early=2))
        with torch.cuda.stream(aux2):
            r = noprep.front_kernel(T0, row, bank, 3, 428, 16, ti, tw, None, bias, True, 1.0, stats=stats, pend=pend,
                                    psrc=False, acc=(acc, hq.layout()), done=(fw.data_ptr(), ctr.data_ptr(), 9))
        sm2.stage(0, 0, r[3], none, [0] * 4, [0] * 4, [0] * 4, 0, 0, geo, slut, 48, [fw.data_ptr(), ctr.data_ptr(), 9])
        o = hq.down(HF[l], act, pdl=True)
        out.append(o)
        keep.extend([y, act, *r, *out[-2:]])
        main.wait_stream(aux2)
    return out


for down in (False, True):
    fwd4(down)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        outs = fwd4(down)
    want = [r for r in refs for _ in range(1 + down)]
    good = 0
    for _ in range(20):
        for o in outs:
            o.zero_()
        gr.replay()
        torch.cuda.synchronize()
        good += len(outs) == len(want) and all(torch.equal(a, b) for a, b in zip(outs, want))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            gr.replay()
            torch.cuda.synchronize()
    ev = sorted((e.start_ns(), e.start_ns() + e.duration_ns(), e.name()) for e in prof.profiler.kineto_results.events()
                if e.duration_ns() > 0)
    h, f, g_, dn = pick("k_hq", "k_hqd"), pick("front_kernel"), pick("stage_kernel"), pick("k_hqd")
    d1, dn = (dn[0::2], dn[1::2]) if down else (dn, dn)
    check(f"{'K31_HQ_DOWN' if down else 'the chain without it'}: the rows right in {good} of 20 replays", good == 20)
    print(f"      from k_hq's start (us): its end {rel(h, 1):.1f}; the front {rel(f, 0):.1f} -> {rel(f, 1):.1f}; the stager "
          f"{rel(g_, 0):.1f} -> {rel(g_, 1):.1f};" + (f" the down {rel(d1, 0):.1f} -> {rel(d1, 1):.1f};" if down else "") +
          f" the stand-in {rel(dn, 0):.1f} -> {rel(dn, 1):.1f}", flush=True)
print(f"HQ, form {hq.FORM}: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
