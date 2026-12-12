"""K31_AR_MX8 (armx8.py: the AttnRes before a KDA layer that also writes in_proj's MXFP8 input) on one GB300 against the
two kernels it replaces (attnres7.run, then mxfp4dg._mx8): rows, prefixes, saved blocks, codes and scales bit for bit
over every number of saved blocks, 1-24 rows, block writes and paddings; then a layer's chain for 5, 10 and 20 rows:
o_proj (i8rows.cu), the AttnRes, the quantizer, the KDA in_proj by heads, with either.
   HEADS=1 bash tests/run_unit.sh armx8 test_armx8.py K31_MXFP4_PAD=1 ...            ("ARMX8: ALL PASS")"""
import os
import statistics
import sys

sys.path.insert(0, "/engine")
os.environ.update(K31_AR_MX8="1", K31_ATTNRES7="1", K31_PDL="1", K31_I8_PDL="1", K31_MXFP4_PAD="1")
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
import torch  # noqa: E402

from k31_engine import armx8, attnres7, mxfp4dg  # noqa: E402

H = 7168
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(5)
ok = True


def check(name, cond, what=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {what}", flush=True)


def rnd(*shape, s=1.0):
    return (torch.randn(shape, device=dev, generator=g) * s).to(torch.bfloat16)


nw, qw, ow = rnd(H, s=0.3) + 1, rnd(H, s=0.02), rnd(H, s=0.3) + 1
EPS, OEPS = 1e-5, 1e-5
bad = {"row": 0, "prefix": 0, "blocks": 0, "codes": 0, "scales": 0}
n_case = 0
for nb in range(0, 9):
    for T in (1, 5, 8, 20):
        for R in (T, 15, 16) if T == 5 else (31, 32) if T == 20 else (T,):
            for delta in (True, False) if nb in (0, 3) else (True,):
                for write in (-1, nb) if nb < 8 else (-1,):
                    pre, dl, bl = rnd(T, H, s=2.0), rnd(T, H), rnd(T, 8, H, s=2.0)
                    if T == 5:                           # columns over many orders of magnitude, a group of zeros
                        dl = dl * torch.exp2(torch.randint(-30, 8, (T, H), device=dev, generator=g).float()).to(dl.dtype)
                    pa, pb, ba, bb = pre.clone(), pre.clone(), bl.clone(), bl.clone()
                    if T == 5:
                        for t in (pa, pb):
                            t[1] = t[1] * torch.exp2(torch.randint(-30, 8, (H,), device=dev, generator=g).float()).to(t.dtype)
                        pb.copy_(pa)
                        pa[2, 64:128] = pb[2, 64:128] = 0
                        dl[2, 64:128] = 0
                        ba[2, :, 64:128] = bb[2, :, 64:128] = 0
                    d = dl if delta else None
                    xa = attnres7.run(pa, d, ba, nw, qw, ow, nb, write, EPS, OEPS)
                    qa, sa = mxfp4dg.quant(xa, R)
                    qa, sa = qa[:T].view(torch.uint8).clone(), sa[:T].clone()
                    xb = armx8.run(pb, d, bb, nw, qw, ow, nb, write, EPS, OEPS, R)
                    qb, sb = mxfp4dg.quant(xb, R)
                    assert mxfp4dg._READY[0] is None
                    n_case += 1
                    for k, (u, v) in {"row": (xa, xb), "prefix": (pa, pb), "blocks": (ba, bb),
                                      "codes": (qa, qb[:T].view(torch.uint8)), "scales": (sa, sb[:T])}.items():
                        if not torch.equal(u, v):
                            bad[k] += 1
                            if bad[k] <= 2:
                                w = (u != v).nonzero()
                                print(f"    {k} differ at nb {nb} T {T} R {R} delta {delta} write {write}: {len(w)} of "
                                      f"{u.numel()}, first {w[0].tolist()}: {u[tuple(w[0])].item()} {v[tuple(w[0])].item()}",
                                      flush=True)
for k, v in bad.items():
    check(f"{k}: bit for bit in {n_case} cases", v == 0, f"({v} differ)" if v else "")
y = armx8.run(rnd(5, H), rnd(5, H), rnd(5, 8, H), nw, qw, ow, 5, -1, EPS, OEPS, 5)
q0, s0 = mxfp4dg._READY[0][2:]
q1, _ = mxfp4dg.quant(y, 15)                    # (another padding: quantized again)
check("another padding does not take the codes", q1 is not q0)
y = armx8.run(rnd(5, H), rnd(5, H), rnd(5, 8, H), nw, qw, ow, 5, -1, EPS, OEPS, 5)
q0 = mxfp4dg._READY[0][2]
q1, _ = mxfp4dg.quant(rnd(5, H), 5)
check("another x does not take the codes", q1 is not q0 and mxfp4dg._READY[0] is None)
print(f"GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

# a layer's chain, four layers' weights in turn
from k31_engine import i8rows, w8i  # noqa: E402

IN = 49408
lays = []
for _ in range(4):
    q4, sf4 = mxfp4dg.prepare((torch.randn(49376, H, device=dev, generator=g) * 0.02).to(torch.bfloat16))
    o = w8i.I8W((torch.randn(H, 12288, device=dev, generator=g) * 0.02).to(torch.bfloat16))
    lays.append((q4, sf4, i8rows.Wide(o.q, o.s, H, 12288)))
    torch.cuda.empty_cache()
XO = rnd(24, 12288, s=0.02)
PRE, BL = rnd(24, H, s=2.0), rnd(24, 8, H, s=2.0)
YS = [torch.empty(24, H, dtype=torch.bfloat16, device=dev) for _ in lays]


def chain(kind, heads, T):
    xo, pre, bl = XO[:T], PRE[:T], BL[:T]
    for c in range(24):
        q4, sf4, o = lays[c % 4]
        y = YS[c % 4][:T]
        o(xo, y)
        R = T if heads is None else mxfp4dg.heads_rows(T, heads)
        if kind == "one":
            x = armx8.run(pre, y, bl, nw, qw, ow, 5, -1, EPS, OEPS, R)
        elif kind == "two":
            x = attnres7.run(pre, y, bl, nw, qw, ow, 5, -1, EPS, OEPS)
        else:
            from vllm import _custom_ops as ops
            x = ops.kimi_k3_attn_res(pre, y, bl, nw, qw, ow, 5, -1, EPS, OEPS)
        mxfp4dg.linear(x, q4, sf4, IN, heads=heads)


def timeit(body, calls=24, reps=40):
    body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        graph.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / calls)
    return statistics.median(ts), graph


for T, heads in ((5, None), (5, 0), (10, 0), (20, 0)) if mxfp4dg.HEADS else ((5, None),):
    for kind in ("stock", "two", "one"):
        t, gr = timeit(lambda: chain(kind, heads, T))
        print(f"ARMX8 {T} rows, chain o_proj -> AttnRes ({'stock, then _mx8' if kind == 'stock' else 'seven blocks, then _mx8' if kind == 'two' else 'with the codes'})"
              f" -> in_proj{'' if heads is None else ' by heads'}: {t:.2f} us", flush=True)
print("ARMX8: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
