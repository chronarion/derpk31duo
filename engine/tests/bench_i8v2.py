"""The int8 half's kernel (duo/shi8.cu k_sh: x in shared memory, 8 or 16 warps per block, clusters over K) as a plain
int8 GEMV on the engine's other int8 shapes, against the kernel that serves them (k31i8's dense_i8_cl), one GB300
otherwise idle, T rows: per call over graphs of 20 calls in a row, and the largest difference of the outputs in BF16
steps.
   python3 -I tests/bench_i8v2.py [T]          (mounts: /engine, /duo)"""
import os
import statistics
import sys

sys.path.insert(0, "/engine")
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
os.environ.setdefault("K31_I8_PDL", "1")
import torch  # noqa: E402

from k31_engine import shhalf, w8i  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
dev = torch.device("cuda")
gen = torch.Generator(device=dev).manual_seed(7)
L = shhalf._lib()
SHAPES = [("o_proj", 7168, 12288), ("latent down", 3584, 7168), ("DSA q/kv a", 2112, 7168), ("DSA q b", 18432, 1536),
          ("drafter qkv", 8192, 7168), ("drafter o", 7168, 6144), ("drafter gate/up", 28672, 7168),
          ("drafter down", 7168, 14336), ("drafter fc", 7168, 35840)]
CFG = [(16, 1), (16, 2), (16, 3), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 6), (8, 7), (8, 8), (4, 2), (4, 4),
       (4, 5), (4, 6), (4, 7), (4, 8)]


def timed(body, calls=20, reps=30):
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


print(f"I8V2 T {T}: us per call, graphs of 20 calls in a row", flush=True)
for name, N, K in SHAPES:
    w = w8i.I8W((torch.randn((N, K), generator=gen, device=dev) * K ** -0.5).to(torch.bfloat16))
    x = torch.randn((T, K), generator=gen, device=dev).to(torch.bfloat16)
    y0 = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
    y1 = torch.empty_like(y0)
    w(x, y0)
    t0 = timed(lambda: w(x, y0))
    row, best, worst = [], None, 0
    for nw, cs in CFG:
        def go(nw=nw, cs=cs):
            return L.shi8_dn(torch.cuda.current_stream().cuda_stream, w.q.data_ptr(), w.s.data_ptr(), K // 32,
                             x.data_ptr(), y1.data_ptr(), T, N, K, nw, cs, 0)
        if go() != 0:
            continue
        torch.cuda.synchronize()
        worst = max(worst, int((y0.view(torch.int16).int() - y1.view(torch.int16).int()).abs().max()))
        t = timed(go)
        row.append(f"{nw}x{N // 64 * cs} {t:.1f}")
        best = t if best is None else min(best, t)
    mb = N * K / 1e6
    print(f"I8V2 {name} {N} x {K} ({mb:.0f} MB): served {t0:.1f} ({mb / max(t0, 0.1):.1f} TB/s); best {best:.1f} "
          f"({mb / max(best, 0.1):.1f} TB/s); " + ", ".join(row) + f"; outputs within {worst} BF16 steps", flush=True)
    del w
