"""Round 7, item 4 (design data before a build): the MoE front's two parallel branches as served at 5 rows: the router
GEMV (GateLinear's cuteDSL ll_bf16, [5, 7168] x [896, 7168] -> float32, split-K (6, 4) by default) on the main stream,
captured first, and the latent down (k31i8's int8 GEMV, 3584 x 7168) on the aux stream; each alone and both together
(fork, both, join), as CUDA-graph replays of 20 back-to-back calls, us per call. In E1's e0 chain the latent down took
17.0 us beside the router (9.3 us) against ~9 us alone in a quiet bench: how much of that is the router's company,
and which router form leaves the latent down most of the GPU: ll_bf16 at other split-K configs (split_k x stages, with
their logits against the default bit for bit and their top-16 picks), K31_ROUTER_GEMV's w8a16.linear16; and the
router + noprep's plan kernel (top-k, unitk, MegaMoE's index half) beside the latent down.
   python3 -I tests/bench_chain4.py      (in the image, a GB300; K31_I8_LIB for k31i8.so if not /engine/band)"""
import os
import statistics
import sys

os.environ.setdefault("K31_PDL", "1")
os.environ.setdefault("K31_I8_PDL", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import w8i  # noqa: E402
from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16 as llm  # noqa: E402

dev = torch.device("cuda")
T, H, E, LAT = 5, 7168, 896, 3584
g = torch.Generator(device=dev).manual_seed(4)
h = (torch.randn(T, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
wr = (torch.randn(E, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
iw = w8i.I8W((torch.randn(LAT, H, device=dev, generator=g) * 0.02).to(torch.bfloat16))
lat_out = torch.empty(T, LAT, dtype=torch.bfloat16, device=dev)
aux = torch.cuda.Stream(device=dev)
tuned = llm._arch_tuned_configs()[1]
DEFAULT = tuned.get((H, E), {}).get(T, llm._DEFAULT_SPLITK_CONFIG)


def router_ll(cfg):
    tuned[(H, E)] = {T: cfg}
    return lambda: llm.ll_bf16_gemm(h, wr, torch.float32)


def latent():
    iw(h, lat_out)


def timeit(body, calls=20, reps=30):
    body()                                            # compiles / warms outside the capture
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


def both(router):
    def body():
        main = torch.cuda.current_stream()
        ev0 = torch.cuda.Event()
        ev0.record(main)
        router()                                      # captured first, as _router_down_nojoin orders them
        with torch.cuda.stream(aux):
            aux.wait_event(ev0)
            latent()
            ev1 = torch.cuda.Event()
            ev1.record(aux)
        main.wait_event(ev1)
    return body


lat_alone = timeit(latent)
print(f"CHAIN4: latent down alone (int8 3584 x 7168, {T} rows): {lat_alone:.2f} us per call", flush=True)
ref = router_ll(DEFAULT)()
torch.cuda.synchronize()
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import fused_grouped_topk  # noqa: E402
bias = torch.zeros(E, dtype=torch.float32, device=dev)


def picks(logits):
    return fused_grouped_topk(h, logits, 16, True, bias, 1, 1, "sigmoid", 2.5)[1].sort(dim=1).values


ref_ids = picks(ref)
rows = []
for cfg in [DEFAULT] + [(s, n) for s in (1, 2, 3, 4, 6, 7, 8) for n in (2, 3, 4, 6) if (s, n) != tuple(DEFAULT)]:
    try:
        r = router_ll(cfg)
        out = r()
        torch.cuda.synchronize()
        same = torch.equal(out.view(torch.int32), ref.view(torch.int32))
        dp = int((picks(out) != ref_ids).any(dim=1).sum())
        ta = timeit(r)
        tb = timeit(both(r))
        rows.append((tb, cfg, ta, same, dp))
        print(f"CHAIN4: ll_bf16 split-K {cfg}: router alone {ta:.2f} us, router + latent down {tb:.2f} us; logits "
              f"{'= default bit for bit' if same else 'differ from the default'}, rows with other picks {dp} of {T}",
              flush=True)
    except Exception as e:                            # noqa: BLE001 (a config the kernel refuses)
        print(f"CHAIN4: ll_bf16 split-K {cfg}: {type(e).__name__}: {str(e)[:120]}", flush=True)
tuned[(H, E)] = {T: DEFAULT}
try:                                                  # K31_ROUTER_LEAN: router16, ll_bf16's arithmetic in 56 CTAs
    from k31_engine import router16
    for red in (0, 1):
        same_all, worst = True, 0.0
        for tt in (5, 8, 16):
            xx = (torch.randn(tt, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
            tuned[(H, E)] = {tt: DEFAULT}
            a = llm.ll_bf16_gemm(xx, wr, torch.float32)
            b = router16.gemv(xx, wr, red=red)
            torch.cuda.synchronize()
            if not torch.equal(a.view(torch.int32), b.view(torch.int32)):
                same_all = False
                worst = max(worst, float((a - b).abs().max()))
        print(f"CHAIN4: router16 red {red}: logits {'= ll_bf16 bit for bit' if same_all else 'DIFFER from ll_bf16'} at "
              f"T 5 / 8 / 16 (max |diff| {worst:.3e})", flush=True)
    tuned[(H, E)] = {T: DEFAULT}
    rl = lambda: router16.gemv(h, wr)                 # noqa: E731
    out = rl()
    torch.cuda.synchronize()
    dp = int((picks(out) != ref_ids).any(dim=1).sum())
    print(f"CHAIN4: router16: router alone {timeit(rl):.2f} us, router + latent down {timeit(both(rl)):.2f} us; "
          f"rows with other picks {dp} of {T}", flush=True)
except Exception as e:                                # noqa: BLE001
    print(f"CHAIN4: router16: {type(e).__name__}: {str(e)[:300]}", flush=True)
try:
    from k31_engine import w8a16
    r16 = lambda: w8a16.linear16(h, wr)               # noqa: E731
    out = r16()
    torch.cuda.synchronize()
    dp = int((picks(out) != ref_ids).any(dim=1).sum())
    print(f"CHAIN4: K31_ROUTER_GEMV linear16: router alone {timeit(r16):.2f} us, router + latent down "
          f"{timeit(both(r16)):.2f} us; max |logit diff| {float((out - ref).abs().max()):.2e}, rows with other picks "
          f"{dp} of {T}", flush=True)
except Exception as e:                                # noqa: BLE001
    print(f"CHAIN4: linear16: {type(e).__name__}: {str(e)[:120]}", flush=True)
try:
    from k31_engine import noprep
    row_map = torch.full((E,), -1, dtype=torch.int32, device=dev)
    row_map[:100] = torch.arange(100, dtype=torch.int32, device=dev)
    bank_map = torch.full((E,), -1, dtype=torch.int32, device=dev)
    bank_map[100:700] = torch.arange(600, dtype=torch.int32, device=dev)
    mm_idx = torch.zeros(16, 16, dtype=torch.int64, device=dev)
    mm_w = torch.zeros(16, 16, dtype=torch.float32, device=dev)
    score = torch.zeros(E, dtype=torch.float32, device=dev)
    stats = torch.zeros(6, dtype=torch.int32, device=dev)
    pend = (torch.full((16, 16), -1, dtype=torch.int32, device=dev), torch.zeros(16, 16, dtype=torch.float32,
            device=dev), torch.zeros(1, dtype=torch.int32, device=dev))
    rd = router_ll(DEFAULT)

    def rplan():
        logits = rd()
        noprep.plan_kernel(T, row_map, bank_map, 3, 9600, 16, mm_idx, mm_w, logits=logits, bias=bias, renorm=True,
                           scale=2.5, score=score, lam=0.97, stats=stats, pend=pend)
    print(f"CHAIN4: router + plan kernel alone {timeit(rplan):.2f} us, beside the latent down "
          f"{timeit(both(rplan)):.2f} us (latent alone {lat_alone:.2f})", flush=True)
except Exception as e:                                # noqa: BLE001
    print(f"CHAIN4: router + plan: {type(e).__name__}: {str(e)[:160]}", flush=True)
rows.sort()
print("CHAIN4: best router + latent down: " + ", ".join(f"{c} {tb:.2f} us (alone {ta:.2f}{', = default' if s else ''})"
                                                      for tb, c, ta, s, _ in rows[:5]))
print("CHAIN4: DONE")
