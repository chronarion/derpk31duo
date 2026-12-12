"""K31_ATTNRES7's kernel (the image's seven-block cluster AttnRes) on one GB300 against vLLM's kimi_k3_attn_res: outputs,
updated prefixes and saved blocks over every number of saved blocks, 1-8 rows, with and without a delta and a block
write (BF16 steps apart), its repeatability, and the time behind an int8 GEMV as in a layer (o_proj's shape, whose
epilogue lets the next kernel launch): the pair's time over graphs of 20, each kernel alone taken the same way.
   python3 -I tests/bench_attnres7.py [T]         (mounts: /engine)      ("ATTNRES7: ALL PASS")"""
import os
import statistics
import sys

sys.path.insert(0, "/engine")
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
os.environ["K31_I8_PDL"] = "1"
import torch  # noqa: E402

from k31_engine import attnres7, w8i  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
H = 7168
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(5)
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def rnd(*shape, s=1.0):
    return (torch.randn(shape, device=dev, generator=g) * s).to(torch.bfloat16)


nw, qw, ow = rnd(H, s=0.3) + 1, rnd(H, s=0.02), rnd(H, s=0.3) + 1
EPS, OEPS = 1e-5, 1e-5


def steps(a, b):
    d = (a.view(torch.int16).int() - b.view(torch.int16).int()).abs()
    return int(d.max()), float((d > 0).float().mean())


worst, share, exact, rel = 0, 0.0, True, 0.0
for nb in range(0, 9):
    for n in (1, 5, 8):
        for delta in (True, False):
            for write in (-1, nb) if nb < 8 else (-1,):
                pre, dl, bl = rnd(n, H, s=2.0), rnd(n, H), rnd(n, 8, H, s=2.0)
                pa, pb, ba, bb = pre.clone(), pre.clone(), bl.clone(), bl.clone()
                d = dl if delta else None
                a = ops.kimi_k3_attn_res(pa, d, ba, nw, qw, ow, nb, write, EPS, OEPS)
                b = attnres7.run(pb, d, bb, nw, qw, ow, nb, write, EPS, OEPS)
                m, f = steps(a, b)
                worst, share = max(worst, m), max(share, f)
                rel = max(rel, float((a.float() - b.float()).norm() / a.float().norm()))
                exact &= torch.equal(pa, pb) and torch.equal(ba, bb)
print(f"      outputs: at most {worst} BF16 steps apart (a value near zero), {100 * share:.2f}% of values at most differ, "
      f"relative norm of the difference {rel:.1e}", flush=True)
check("updated prefixes and saved blocks equal bit for bit", exact)
check("outputs the same but for roundings (under 1% of values, relative norm under 1e-3)", share < 0.01 and rel < 1e-3)
pre, dl, bl = rnd(T, H, s=2.0), rnd(T, H), rnd(T, 8, H, s=2.0)
y0 = attnres7.run(pre.clone(), dl, bl, nw, qw, ow, 5, -1, EPS, OEPS)
check("100 runs: the same bits", all(torch.equal(y0, attnres7.run(pre.clone(), dl, bl, nw, qw, ow, 5, -1, EPS, OEPS))
                                      for _ in range(100)))


def timeit(body, calls=20, reps=30):
    body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            body()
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
    return statistics.median(ts)


iw = w8i.I8W((torch.randn(H, 12288, device=dev, generator=g) * 0.01).to(torch.bfloat16))
x = rnd(T, 12288)
o = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
zero = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)


def gemv():
    iw(x, o)


def stock(d):
    return lambda: ops.kimi_k3_attn_res(pre, d, bl, nw, qw, ow, 5, -1, EPS, OEPS)


def seven(d):
    return lambda: attnres7.run(pre, d, bl, nw, qw, ow, 5, -1, EPS, OEPS)


tg = timeit(gemv)
for name, f in (("kimi_k3_attn_res", stock), ("seven blocks", seven)):
    print(f"ATTNRES7 {name}: alone {timeit(f(zero)):.2f} us; behind the o_proj GEMV (alone {tg:.2f}) "
          f"{timeit(lambda: (gemv(), f(o)())):.2f}", flush=True)
print("ATTNRES7: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
