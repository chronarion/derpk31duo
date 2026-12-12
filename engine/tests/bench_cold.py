"""The MoE front's GEMVs on weights that are not in the GPU's L2 (one copy per layer of 20, replayed in turn), as the
engine runs them: the router (ll_bf16 at (6, 4) and (2, 6), k31rt.cu's shapes) with the latent down (dense_i8, duo/shi8.cu's
shapes) beside it, and the int8 shared half's chain forked at h, after the router, or where the top-k ends. bench_rt.py and
bench_i8v2.py read the same weights at every call (38 MB: they stay in the L2), so their times are lower than the
engine's. From a Kineto trace of graph replays: each kernel's start and end after h's kernel, medians over the layers.
   python3 -I tests/bench_cold.py [T]          (mounts: /engine, /duo)     ("COLD: done")"""
import os
import statistics
import sys
import types

sys.path.insert(0, "/engine")
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
os.environ["K31_SHARED_I8"] = "1"
import torch  # noqa: E402

from k31_engine import routerv2, shhalf, w8i  # noqa: E402
from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16 as llm  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
NL = int(os.environ.get("NL", "20"))
E, H, LAT, I = 896, 7168, 3584, 6144
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(5)
rnd = lambda n, k: (torch.randn(n, k, device=dev, generator=g) * k ** -0.5).to(torch.bfloat16)  # noqa: E731
src = (torch.randn(T, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
WR = [rnd(E, H) for _ in range(NL)]
PK = [routerv2.pack(w) for w in WR]
LD = [w8i.I8W(rnd(LAT, H)) for _ in range(NL)]
OUT = [torch.empty(T, LAT, dtype=torch.bfloat16, device=dev) for _ in range(NL)]
HF = []
for _ in range(NL):
    m = types.SimpleNamespace(gate_up_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(rnd(2 * I, H)),)),
                              down_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(rnd(H, I)),)),
                              act_fn=types.SimpleNamespace(beta=4.0, linear_beta=25.0))
    HF.append(shhalf.HalfI8(m, 0))
aux, side = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
tuned = llm._arch_tuned_configs()[1]
KEEP = []


def ll(cfg):
    def go(l, h):
        tuned[(H, E)] = {T: cfg}
        return llm.ll_bf16_gemm(h, WR[l], torch.float32)
    return go


def rt(cfg):
    return lambda l, h: routerv2.gemv(h, PK[l], E, cfg, pdl=False)


def dense(l, h):
    LD[l](h, OUT[l])


def sh(nw, cs):
    def go(l, h):
        iw = LD[l]
        rc = shhalf._lib().shi8_dn(torch.cuda.current_stream().cuda_stream, iw.q.data_ptr(), iw.s.data_ptr(), H // 32,
                                   h.data_ptr(), OUT[l].data_ptr(), T, LAT, H, nw, cs, 0)
        assert rc == 0, rc
    return go


def layer(l, router, lat, shared, HS):
    """one layer's front: h, router on this stream, the latent down on aux from h's event, the shared half on side from
    `shared` ("h", "router", "topk", None); everything joined at the end"""
    main = torch.cuda.current_stream()
    h = HS[l]
    torch.mul(src, 1.0, out=h)
    ev0 = torch.cuda.Event()
    ev0.record(main)
    evs = [torch.cuda.Event()]

    def fork():
        side.wait_stream(main)
        with torch.cuda.stream(side):
            KEEP.append(HF[l](h))
            e = torch.cuda.Event()
            e.record(side)
            evs.append(e)
    if shared == "h":
        fork()
    if router is not None:
        lg = router(l, h)
        KEEP.append(lg)
    if shared == "router":
        fork()
    if lat is not None:
        with torch.cuda.stream(aux):
            aux.wait_event(ev0)
            lat(l, h)
            evs[0].record(aux)
    if router is not None:
        KEEP.append(torch.topk(lg, 16, dim=1))               # (a stand-in for the routing kernels)
    if shared == "topk":
        fork()
    for e in evs[(0 if lat is not None else 1):]:
        main.wait_event(e)


def run(name, router, lat, shared=None):
    HS = [torch.empty(T, H, dtype=torch.bfloat16, device=dev) for _ in range(NL)]
    for l in range(2):
        layer(l, router, lat, shared, HS)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for l in range(NL):
            layer(l, router, lat, shared, HS)
        torch.mul(src, 1.0, out=HS[0])
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            graph.replay()
            torch.cuda.synchronize()
    ev = []
    for e in prof.profiler.kineto_results.events():
        if e.duration_ns() > 0 and "emcpy" not in e.name() and "emset" not in e.name():
            ev.append((e.start_ns(), e.start_ns() + e.duration_ns(), e.name()))
    ev.sort()
    mark = [i for i, e in enumerate(ev) if "MulFunctor" in e[2] or "BinaryFunctor" in e[2] or "binary" in e[2].lower()]
    has_dense = any("dense_i8" in e[2] for e in ev)
    acc, cyc = {}, []
    for a, b in zip(mark[:-1], mark[1:]):
        t0, n = ev[a][1], {}
        if b - a < 2 or ev[b][0] - ev[a][0] > 400_000:
            continue
        cyc.append((ev[b][0] - ev[a][0]) / 1e3)
        for s, t, nm in ev[a + 1:b]:
            k = ("router" if "ll_bf16" in nm or "k_rt" in nm else "latent" if "dense_i8" in nm or
                 ("k_sh" in nm and "false" in nm and not n.get("latent") and not has_dense and lat is not None) else
                 "gate/up half" if "k_sh" in nm and "true" in nm else "down half" if "k_sh" in nm else nm[:24])
            n[k] = 1
            acc.setdefault(k, []).append(((s - t0) / 1e3, (t - t0) / 1e3))
    q = lambda v: statistics.median(v)  # noqa: E731
    parts = [f"{k} {q([x[0] for x in v]):.1f} -> {q([x[1] for x in v]):.1f}" for k, v in
             sorted(acc.items(), key=lambda kv: q([x[0] for x in kv[1]])) if len(v) > len(cyc) // 2]
    print(f"COLD {name}: {q(cyc):.1f} us a layer; " + "; ".join(parts), flush=True)
    KEEP.clear()


LATS = [("dense_i8", dense)] + [(f"k_sh {nw}x{56 * cs}", sh(nw, cs)) for nw, cs in ((16, 2), (8, 4), (8, 5))]
RTS = [("ll (6, 4)", ll((6, 4))), ("ll (2, 6)", ll((2, 6)))] + \
      [(f"k_rt {nw}x{14 * cs}", rt((nw, cs))) for nw, cs in ((16, 8), (8, 8))]
R26 = RTS[1][1]
if os.environ.get("SET", "all") == "half":                   # the routers and latent downs beside the half forked at h
    for gu in ((8, 3), (16, 2), (8, 4), (16, 1)):
        for rn, r in RTS + [("k_rt 16x56", rt((16, 4)))]:
            for ln, f in LATS[:2] + LATS[3:]:
                shhalf.GU_CFG, shhalf.DN_CFG = gu, (16, 1)
                run(f"the half {gu} from h, router {rn}, latent down {ln}", r, f, "h")
    print("COLD: done", flush=True)
    sys.exit(0)
for gu in ((16, 2), (8, 2), (8, 3), (8, 4), (4, 4), (4, 6)):
    for dn in ((16, 1), (8, 2)):
        shhalf.GU_CFG, shhalf.DN_CFG = gu, dn
        for where in ("h", "router"):
            run(f"router ll (2, 6) + latent down dense_i8 + the shared half {gu} {dn} from {where}", R26, dense, where)
shhalf.GU_CFG, shhalf.DN_CFG = (16, 2), (16, 1)
run("router ll (2, 6) + latent down dense_i8 + the shared half from topk", R26, dense, "topk")
for n, r in RTS:
    run(f"router {n} alone", r, None)
for n, f in LATS:
    run(f"latent down {n} alone", None, f)
for rn, r in RTS:
    for ln, f in LATS:
        run(f"router {rn} + latent down {ln}", r, f)
print("COLD: done", flush=True)
