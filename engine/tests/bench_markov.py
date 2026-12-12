"""K31_MARKOV_FUSE (round 7, item 3) on the GPU at the served shapes: one DSpark draft step's Markov bias and add,
vLLM's form (embedding gather, F.linear over markov_w2 [163840, 256] BF16 -- cuBLAS --, the BF16 add) against
markovfuse.fused_logits, at 1, 2 and 4 rows on a strided base view: the share of logits that differ and the worst
difference against the allowance (one unit of the bias, one of the result), then each form's time per step (CUDA-graph
replays of 20 steps back to back, us per step).
   python3 -I tests/bench_markov.py      (in the image, a GB300)"""
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from k31_engine import markovfuse  # noqa: E402

dev = torch.device("cuda")
V, RANK, NS = 163840, 256, 4
g = torch.Generator(device=dev).manual_seed(11)
w1 = (torch.randn(V, RANK, device=dev, generator=g) * 0.05).to(torch.bfloat16)
w2 = (torch.randn(V, RANK, device=dev, generator=g) * 0.05).to(torch.bfloat16)
fails = []


def ulp(x):
    return torch.exp2(torch.floor(torch.log2(x.float().abs().clamp_min(2.0 ** -126))) - 7)


def timeit(fn, calls=20, reps=30):
    fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(calls):
            fn()
    gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        gr.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / calls)
    return statistics.median(ts)


for R in (1, 2, 4):
    prev = torch.randint(0, V, (R,), device=dev, generator=g)
    full = (torch.randn(R, NS, V, device=dev, generator=g) * 4).to(torch.bfloat16)
    base = full[:, 1]
    bias = F.linear(w1[prev], w2)
    ref = base + bias
    y = markovfuse.fused_logits(prev, w1, w2, base)
    torch.cuda.synchronize()
    d = ref.view(torch.int16) != y.view(torch.int16)
    allow = ulp(bias) + ulp(torch.maximum(ref.float().abs(), y.float().abs()))
    worst = float(((ref.float() - y.float()).abs() / allow)[d].max()) if bool(d.any()) else 0.0
    ok = int(d.sum()) <= d.numel() * 1e-3 and worst <= 1.0
    if not ok:
        fails.append(R)
    t_v = timeit(lambda: base + F.linear(w1[prev], w2))
    t_f = timeit(lambda: markovfuse.fused_logits(prev, w1, w2, base))
    print(f"MARKOV R={R}: {int(d.sum())} of {d.numel()} logits differ (worst {worst:.2f} of the allowance) "
          f"{'ok' if ok else 'TOO MANY'}; vLLM's step {t_v:.2f} us, fused {t_f:.2f} us per step", flush=True)
print(f"MARKOV FUSE GPU: {'PASS' if not fails else 'FAIL at R ' + str(fails)}")
sys.exit(1 if fails else 0)
