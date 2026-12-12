"""K31_ROUTER_V2's kernel (csrc/k31rt.cu) on one GB300 at T rows: its logits against float32 arithmetic and GateLinear's
ll_bf16 (the same picks), its repeatability, and its time against ll_bf16 at (6, 4) (served) and (2, 6), alone and with
the latent down's GEMV (dense_i8_cl as served, and duo/shi8.cu's kernel) beside it; per call over graphs of 20 calls.
   python3 -I tests/bench_rt.py [T]          (mounts: /engine, /duo)     ("RT: ALL PASS")"""
import os
import statistics
import sys

sys.path.insert(0, "/engine")
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
import torch  # noqa: E402

from k31_engine import routerv2, shhalf, w8i  # noqa: E402
from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16 as llm  # noqa: E402
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import fused_grouped_topk  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
E, H, LAT = 896, 7168, 3584
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(5)
h = (torch.randn(8, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
wr = (torch.randn(E, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
pk = routerv2.pack(wr)
iw = w8i.I8W((torch.randn(LAT, H, device=dev, generator=g) * 0.02).to(torch.bfloat16))
lat_out = torch.empty(T, LAT, dtype=torch.bfloat16, device=dev)
aux = torch.cuda.Stream(device=dev)
tuned = llm._arch_tuned_configs()[1]
bias = torch.zeros(E, dtype=torch.float32, device=dev)
x = h[:T].contiguous()
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def picks(lg, hh):
    return fused_grouped_topk(hh, lg, 16, True, bias, 1, 1, "sigmoid", 1.0)[1].sort(dim=1).values


CFG = [(16, 8), (16, 4), (16, 2), (8, 8), (8, 4), (8, 2)]
worst, same_picks = 0.0, True
for n in (1, 2, 5, 6, 8):
    hh = h[:n].contiguous()
    ref = hh.float() @ wr.float().t()
    for c in CFG:
        y = routerv2.gemv(hh, pk, E, c, pdl=False)
        worst = max(worst, ((y - ref).norm(dim=1) / ref.norm(dim=1)).max().item())
        same_picks &= torch.equal(picks(y, hh), picks(ref, hh))
check(f"logits against float32, T 1 / 2 / 5 / 6 / 8, every shape: max rel. {worst:.1e}; the same 16 picks {same_picks}",
      worst < 1e-5 and same_picks)
y0 = routerv2.gemv(x, pk, E, pdl=False)
check("100 runs: the same bits", all(torch.equal(y0, routerv2.gemv(x, pk, E, pdl=False)) for _ in range(100)))


def ll(cfg):
    tuned[(H, E)] = {T: cfg}
    return lambda: llm.ll_bf16_gemm(x, wr, torch.float32)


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


def latent():
    iw(x, lat_out)


def latent2(nw, cs):
    def go():
        rc = shhalf._lib().shi8_dn(torch.cuda.current_stream().cuda_stream, iw.q.data_ptr(), iw.s.data_ptr(), H // 32,
                                   x.data_ptr(), lat_out.data_ptr(), T, LAT, H, nw, cs, 0)
        assert rc == 0, rc
    return go


def both(router, lat):
    def body():
        main = torch.cuda.current_stream()
        ev0 = torch.cuda.Event()
        ev0.record(main)
        router()
        with torch.cuda.stream(aux):
            aux.wait_event(ev0)
            lat()
            ev1 = torch.cuda.Event()
            ev1.record(aux)
        main.wait_event(ev1)
    return body


LATS = [("dense_i8", latent)] + [(f"k_sh {nw}x{56 * cs}", latent2(nw, cs)) for nw, cs in ((16, 1), (16, 2), (8, 2), (8, 4), (8, 5))]
print("RT latent down alone, us: " + ", ".join(f"{n} {timeit(f):.2f}" for n, f in LATS), flush=True)
for name, r in [("ll_bf16 (6, 4)", ll((6, 4))), ("ll_bf16 (2, 6)", ll((2, 6)))] + \
        [(f"k_rt {nw}x{14 * cs}", lambda c=(nw, cs): routerv2.gemv(x, pk, E, c, pdl=False)) for nw, cs in CFG]:
    if name.startswith("ll"):
        tuned[(H, E)] = {T: (6, 4) if "6, 4" in name else (2, 6)}
    a = timeit(r)
    bs = [f"{n} {timeit(both(r, f)):.2f}" for n, f in LATS]
    print(f"RT {name}: alone {a:.2f} us; with the latent down beside it: " + ", ".join(bs), flush=True)
print("RT: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
