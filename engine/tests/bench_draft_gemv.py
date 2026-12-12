"""The drafter's int8 GEMVs on the kernels at hand, one GB300 otherwise idle, T rows, five weights of a shape in turn (as a
step runs them: none of them is in the L2): the served one (k31i8's dense_i8), duo/shi8.cu's (K31_I8_V2) in its
configurations, csrc/draftlin.cu's.
  python3 tests/bench_draft_gemv.py [T]          (mounts: /engine, /duo; two minutes)"""
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import draftlin, shhalf, w8i  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 4
dev = torch.device("cuda:0")
gen = torch.Generator(device=dev).manual_seed(7)
L = shhalf._lib()
SHAPES = [("qkv", 8192, 7168, 5), ("o", 7168, 6144, 5), ("gate, up", 28672, 7168, 5), ("down", 7168, 14336, 5),
          ("fc", 7168, 35840, 2), ("half a vocabulary head", 81920, 7168, 2)]
CFG = [(16, 1), (16, 2), (16, 3), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (4, 4), (4, 6)]


def timed(body, n):
    body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(4):
            body()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(15):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        graph.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / (4 * n))
    return statistics.median(ts)


print(f"DRAFT GEMV T {T}: us per call, {SHAPES[0][3]} weights in turn", flush=True)
for name, N, K, n in SHAPES:
    ws = [w8i.I8W((torch.randn((N, K), generator=gen, device=dev) * K ** -0.5).to(torch.bfloat16)) for _ in range(n)]
    x = torch.randn((T, K), generator=gen, device=dev).to(torch.bfloat16)
    y = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
    row = [f"served {timed(lambda: [w(x, y) for w in ws], n):.1f}"]
    if draftlin.lib().draftlin_blocks(N, K):
        ls = [draftlin.Lin(w) for w in ws]
        row.append(f"draftlin ({ls[0].blocks} blocks) {timed(lambda: [z(x, y) for z in ls], n):.1f}")
    for nw, cs in CFG:
        def go(nw=nw, cs=cs):
            st = torch.cuda.current_stream().cuda_stream
            return [L.shi8_dn(st, w.q.data_ptr(), w.s.data_ptr(), K // 32, x.data_ptr(), y.data_ptr(), T, N, K, nw, cs, 0)
                    for w in ws]
        if N // 64 * cs <= 1500 and not any(go()):
            row.append(f"{nw}x{N // 64 * cs} {timed(go, n):.1f}")
    print(f"{name} {N} x {K} ({N * K / 1e6:.0f} MB): " + ", ".join(row), flush=True)
    del ws
