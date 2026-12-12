"""Round 7, item 4 (router + top-k + plan as one launch), the unit measurement before any build: after the router GEMV
the served chain launches vLLM's fused grouped top-k and then unitk's plan (E1's e0 trace: top-k 4.4 us, unitk 5.0, 0.4
and 0.9 us between them); noprep's plan kernel (csrc/noprep_plan.cu) does the top-k, the plan and MegaMoE's index half
in one CTA. At T = 1 / 5 / 8 / 10 rows: both give the same weights, ids, rows and stage list, bit for bit (ties in the
selection included), and their times in us per call from CUDA-graph replays of 20 back-to-back calls with the engine's
PDL launches (K31_PDL=1); top-k and unitk alone too. A layer as served: ~100 resident experts, ~600 with a bank
record, strong 3, the residency's accepted-row inputs (K31_ACCEPTED: pending rows), K31_STAGE_ALL.
   python3 tests/bench_plan4.py      (in the image, a GB300)"""
import os
import sys

os.environ["K31_PDL"] = "1"
os.environ["K31_STAGE_ALL"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import noprep, unitk  # noqa: E402
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import fused_grouped_topk  # noqa: E402

dev = torch.device("cuda")
E, K, H = 896, 16, 7168
g = torch.Generator(device="cpu").manual_seed(7)
perm = torch.randperm(E, generator=g)
row_map = torch.full((E,), -1, dtype=torch.int32)
row_map[perm[:100]] = torch.arange(100, dtype=torch.int32)
bank_map = torch.full((E,), -1, dtype=torch.int32)
bank_map[perm[100:700]] = torch.arange(600, dtype=torch.int32)
row_map, bank_map = row_map.to(dev), bank_map.to(dev)
bias = (torch.randn(E, generator=g) * 0.1).to(dev)
STRONG, S, RESMAX, SCALE, LAM = 3, 9600, 16, 2.5, 0.97
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def inputs():
    return (torch.zeros(E, dtype=torch.float32, device=dev), torch.zeros(6, dtype=torch.int32, device=dev),
            (torch.full((16, K), -1, dtype=torch.int32, device=dev), torch.zeros(16, K, dtype=torch.float32, device=dev),
             torch.zeros(1, dtype=torch.int32, device=dev)))


def chain(h, logits, res, rows_out=None):
    w, ids = fused_grouped_topk(h, logits, K, True, bias, 1, 1, "sigmoid", SCALE)
    score, stats, pend = res
    rows, stage = unitk.plan(ids, w, row_map, bank_map, STRONG, S, score=score, lam=LAM, stats=stats, pend=pend,
                             resmax=RESMAX)
    return w, ids, rows, stage


def fused(h, logits, res, mm):
    score, stats, pend = res
    return noprep.plan_kernel(h.shape[0], row_map, bank_map, STRONG, S, RESMAX, mm[0], mm[1], logits=logits, bias=bias,
                              renorm=True, scale=SCALE, score=score, lam=LAM, stats=stats, pend=pend)


def timeit(fn, calls=20, reps=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(calls):
            fn()
    for _ in range(3):
        gr.replay()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) * 1000 / calls)
    out.sort()
    return out[0], out[len(out) // 2]


for T in (1, 5, 8, 10):
    h = torch.randn(T, H, device=dev).to(torch.bfloat16)
    logits = (torch.randn(T, E, generator=g) * 3.0).to(dev)
    if T > 1:
        logits[1, 100:300] = logits[1, 100]               # ties in the selection
    ra, rb = inputs(), inputs()
    mm = (torch.zeros(16, K, dtype=torch.int64, device=dev), torch.zeros(16, K, dtype=torch.float32, device=dev))
    wa, ia, rwa, sa = chain(h, logits, ra)
    wb, ib, rwb, sb = fused(h, logits, rb, mm)
    torch.cuda.synchronize()
    same = torch.equal(wa, wb) and torch.equal(ia.int(), ib) and torch.equal(rwa, rwb) and torch.equal(sa, sb)
    same_res = torch.equal(ra[0], rb[0]) and torch.equal(ra[1][:4], rb[1][:4]) and \
        all(torch.equal(x, y) for x, y in zip(ra[2], rb[2]))
    same_mm = torch.equal(mm[0][:T], rwa.long()) and torch.equal(mm[1][:T], wa)
    check(f"T={T}: plan kernel = top-k + unitk (weights, ids, rows, stage; residency inputs; MegaMoE's index half)",
          same and same_res and same_mm, f"(outputs {same}, residency {same_res}, index half {same_mm})")
    res = inputs()
    t_chain = timeit(lambda: chain(h, logits, res))
    t_topk = timeit(lambda: fused_grouped_topk(h, logits, K, True, bias, 1, 1, "sigmoid", SCALE))
    w0, i0, _, _ = chain(h, logits, inputs())
    t_unitk = timeit(lambda: unitk.plan(i0, w0, row_map, bank_map, STRONG, S, score=res[0], lam=LAM, stats=res[1],
                                        pend=res[2], resmax=RESMAX))
    t_fused = timeit(lambda: fused(h, logits, res, mm))
    print(f"PLAN4 T={T}: top-k + unitk {t_chain[0]:.2f}/{t_chain[1]:.2f} us (top-k {t_topk[1]:.2f}, unitk "
          f"{t_unitk[1]:.2f}); plan kernel with the top-k {t_fused[0]:.2f}/{t_fused[1]:.2f} us (min/median per call)",
          flush=True)
print(f"PLAN4: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
