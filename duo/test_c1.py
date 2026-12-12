"""C1 (round 6, stage 0b): the ops a sharded lockstep runs on both stations, as a file of output bits to compare across
the stations (X0). Each op runs on inputs made on the CPU from fixed seeds (the same bits on any host): once for the
reference, then 50 times quiet, 50 times with a large GEMM on another stream, and 50 times from a CUDA graph; every run
must give the reference's bits (within the station), and the file gets the SHA-256 of those bits (across stations).
  add+norm   vLLM's fused_add_rms_norm (the residual add and RMSNorm in one kernel) and rms_norm on the sum
  router     GateLinear's cuteDSL ll_bf16_gemm (BF16 [896, 7168], float32 logits)
  topk       vLLM's fused_grouped_topk as K3.1 calls it (sigmoid, one group, 16 picks, renormalized, the bias)
  route      the engine's one-launch routers on the same logits' inputs: route.py (Triton) and route_cuda
             (libk31route.so)
  attnres    vLLM's kimi_k3_attn_res: 0, 1, 4 and 8 saved block states, with and without a delta, with a block write
  up+add     the int8 up-projection [7168 x 3584] adding the shared output in its epilogue (w8i.I8W.addto)
  plan       unitk.plan with the residency's score update (rows, stage list, the score bits and the counters)
at T = 5 rows (a verify block of one conversation); the norm, router and top-k also at 1 and 10.
Round 7 (the C1 ops, C1_FC=1, each skipped with a line when its build is missing):
  router16   K31_ROUTER_LEAN's csrc/router16.cu (T 5 and 10)
  plan+mm    unitk.plan writing MegaMoE's index half too (K31_NOPREP_UNITK)
  lat MX     k31i8's dense_i8_rows_mx: the int8 latent down [3584 x 7168] with MXFP8 codes and scale words in its
             epilogue (K31_MEGAMOE_NOPREP's x half; needs a k31i8.so with the entry point in /engine/band)
  commit F32 the image's CuTe KdaCommitF32 (K31_COMMIT_F32) folding records into FP32 [96, 128, 128] states
   python3 -I test_c1.py OUT.json              (/engine on sys.path)                    ("C1: ALL REPEAT")
   python3 -I test_c1.py --cmp A.json B.json   (X0: the two stations' files op by op)    ("X0: ALL EQUAL")"""
import hashlib
import json
import socket
import sys

if sys.argv[1:2] == ["--cmp"]:
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    same = diff = 0
    for k in sorted(set(a["ops"]) | set(b["ops"])):
        x, y = a["ops"].get(k, {}).get("sha"), b["ops"].get(k, {}).get("sha")
        eq = x is not None and x == y
        same += eq
        diff += not eq
        print(f"{'equal    ' if eq else 'DIFFERENT'}  {k:40s} {a['host']}: {x}  {b['host']}: {y}")
    print(f"X0: {same} of {same + diff} ops equal ({a['host']} {a['gpu']} / {b['host']} {b['gpu']})")
    print("X0: " + ("ALL EQUAL" if diff == 0 else "DIFFERENCES"))
    sys.exit(0 if diff == 0 else 1)

sys.path.insert(0, "/engine")
import torch  # noqa: E402

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm  # noqa: E402
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import fused_grouped_topk  # noqa: E402

from k31_engine import route as k31route, unitk, w8i  # noqa: E402

dev = torch.device("cuda")
H, E, L = 7168, 896, 3584
REPS = 50
out = {"host": __import__("os").environ.get("C1_HOST") or socket.gethostname(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "ops": {}}
ok = True


def cpu(shape, seed, scale=1.0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * scale).to(dtype).to(dev)


def digest(ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:32]


s2 = torch.cuda.Stream()
A = cpu((8192, 8192), 99)


def run(name, fn, graph=True):
    """fn() -> tuple of tensors; quiet, loaded and graph runs against the first run's bits"""
    global ok
    ref = digest(fn())
    nq = sum(digest(fn()) != ref for _ in range(REPS))
    nl = 0
    for _ in range(REPS):
        with torch.cuda.stream(s2):
            A @ A
        nl += digest(fn()) != ref
    torch.cuda.synchronize()
    ng = -1
    if graph:
        st = torch.cuda.Stream()
        with torch.cuda.stream(st):
            fn()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=st):
            gout = fn()
        ng = 0
        for _ in range(REPS):
            gr.replay()
            torch.cuda.synchronize()
            ng += digest(gout) != ref
    rep = nq == 0 and nl == 0 and ng <= 0
    ok &= rep
    out["ops"][name] = {"sha": ref, "differing": {"quiet": nq, "loaded": nl, "graph": ng}}
    print(f"{'repeats ' if rep else 'VARIES  '} {name:40s} differing runs: quiet {nq}, loaded {nl}, graph "
          f"{ng if ng >= 0 else '-'} of {REPS}   {ref}", flush=True)


nw = (1 + 0.1 * cpu((H,), 1, dtype=torch.float32)).to(torch.bfloat16)
rw = cpu((E, H), 2, scale=H ** -0.5)
bias = cpu((E,), 3, scale=0.01, dtype=torch.float32)
for T in (1, 5, 10):
    X, R = cpu((T, H), 10 + T), cpu((T, H), 20 + T)

    def add_norm(X=X, R=R):
        x, r = X.clone(), R.clone()
        ops.fused_add_rms_norm(x, r, nw, 1e-5)
        y = torch.empty_like(x)
        ops.rms_norm(y, r, nw, 1e-5)
        return x, r, y
    run(f"add+norm T{T}", add_norm)
    run(f"router T{T}", lambda X=X: (ll_bf16_gemm(X, rw, torch.float32),))
    LG = ll_bf16_gemm(X, rw, torch.float32).clone()
    run(f"topk T{T}", lambda X=X, LG=LG: fused_grouped_topk(
        hidden_states=X, gating_output=LG, topk=16, renormalize=True, e_score_correction_bias=bias,
        num_expert_group=1, topk_group=1, scoring_func="sigmoid", routed_scaling_factor=1.0))
    run(f"route (Triton) T{T}", lambda X=X: k31route.route(X, rw, bias, topk=16, scale=1.0, renormalize=True))
    if T <= 8:
        try:
            run(f"route (CUDA) T{T}", lambda X=X: k31route.route_cuda(X, rw, bias, topk=16, scale=1.0,
                                                                       renormalize=True))
        except (OSError, RuntimeError) as e:
            print(f"skipped  route (CUDA) T{T}: {e}", flush=True)

T = 5
prefix, delta = cpu((T, H), 30), cpu((T, H), 31)
blocks0 = cpu((T, 9, H), 32)
anw, aqk, aon = (1 + 0.1 * cpu((H,), 33, dtype=torch.float32)).to(torch.bfloat16), cpu((H,), 34, scale=H ** -0.5), \
    (1 + 0.1 * cpu((H,), 35, dtype=torch.float32)).to(torch.bfloat16)
for nb in (0, 1, 4, 8):
    for dl in (False, True):
        for wr in ((-1, nb) if nb < 9 else (-1,)):
            def attnres(nb=nb, dl=dl, wr=wr):
                # (the op may update its inputs in place: the prefix sum takes the delta, a block write lands in b)
                p, d, b = prefix.clone(), delta.clone(), blocks0.clone()
                y = ops.kimi_k3_attn_res(p, d if dl else None, b, anw, aqk, aon, nb, wr, 1e-5, 1e-5)
                return y, p, b
            run(f"attnres blocks {nb} delta {int(dl)} write {wr}", attnres)

Wup = w8i.I8W(cpu((H, L), 40, scale=L ** -0.5))
xu, yu = cpu((T, L), 41), cpu((T, H), 42)


def up_add():
    y = yu.clone()
    assert Wup.addto(xu, y)
    return (y,)


run("up+add T5", up_add)

g = torch.Generator().manual_seed(50)
ids0 = torch.randint(0, E, (T, 16), generator=g, dtype=torch.int32)
ids0[:, 8:] = ids0[:, :8].flip(0)                          # experts picked by several rows (the score's atomics)
w0 = torch.rand((T, 16), generator=g)
row_map = torch.full((E,), -1, dtype=torch.int32)
row_map[torch.randperm(E, generator=g)[:120]] = torch.arange(120, dtype=torch.int32)
bank_map = torch.full((E,), -1, dtype=torch.int32)
bank_map[torch.randperm(E, generator=g)[:500]] = torch.arange(500, dtype=torch.int32)
score0 = torch.rand((E,), generator=g)
ids0, w0, row_map, bank_map, score0 = (t.to(dev) for t in (ids0, w0, row_map, bank_map, score0))


def plan():
    sc, stt = score0.clone(), torch.zeros(6, dtype=torch.int32, device=dev)
    rows, stage = unitk.plan(ids0, w0, row_map, bank_map, 4, 120, score=sc, lam=0.98, stats=stt)
    return rows, stage, sc, stt


run("plan T5 (rows, stage, score, counters)", plan)

if __import__("os").environ.get("C1_FC", "0") == "1":      # round 7's ops
    for T2 in (5, 10):
        X2 = cpu((T2, H), 60 + T2)
        try:
            from k31_engine import router16
            run(f"router16 T{T2}", lambda X2=X2: (router16.gemv(X2, rw),))
        except Exception as e:                            # noqa: BLE001
            print(f"skipped  router16 T{T2}: {type(e).__name__}: {str(e)[:120]}", flush=True)

    def plan_mm():
        sc, stt = score0.clone(), torch.zeros(6, dtype=torch.int32, device=dev)
        ti = torch.zeros(16, 16, dtype=torch.int64, device=dev)
        tw = torch.zeros(16, 16, dtype=torch.float32, device=dev)
        rows, stage = unitk.plan(ids0, w0, row_map, bank_map, 4, 120, score=sc, lam=0.98, stats=stt,
                                 mm=(ti, tw, None))
        return rows, stage, sc, stt, ti, tw
    try:
        run("plan+mm T5 (rows, stage, score, counters, index half)", plan_mm)
    except Exception as e:                                 # noqa: BLE001
        print(f"skipped  plan+mm: {type(e).__name__}: {str(e)[:160]}", flush=True)
    lib = w8i._lib()
    if hasattr(lib, "dense_i8_rows_mx"):
        Wlat = w8i.I8W(cpu((L, H), 70, scale=H ** -0.5))
        xl = cpu((T, H), 71)

        def lat_mx():
            y = torch.empty(T, L, dtype=torch.bfloat16, device=dev)
            xq = torch.zeros(16, L, dtype=torch.float8_e4m3fn, device=dev)
            xsf = torch.zeros(16, L // 128, dtype=torch.int32, device=dev)
            lib.dense_i8_rows_mx(xl, Wlat.q, Wlat.s, y, xq, xsf, Wlat.spw)
            return y, xq, xsf
        try:
            run("lat MX T5 (y, codes, scale words)", lat_mx)
        except Exception as e:                             # noqa: BLE001
            print(f"skipped  lat MX: {type(e).__name__}: {str(e)[:160]}", flush=True)
    else:
        print("skipped  lat MX: this k31i8.so has no dense_i8_rows_mx", flush=True)
    try:
        import types
        from vllm.models.kimi_k3.nvidia.ops import recoverssm as rops
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda import commit as sdec
        NL, NH, Q, NB = 2, 96, 5, 4
        lays = []
        for li in range(NL):
            lays.append(types.SimpleNamespace(
                kv_cache=(cpu((NB, 3 * NH * 128, Q + 2), 80 + li), (0.05 * cpu((NB, NH, 128, 128), 90 + li,
                                                                               dtype=torch.float32))),
                recoverssm_records=types.SimpleNamespace(
                    correction=0.1 * cpu((2, NH, Q, 128), 100 + li, dtype=torch.float32),
                    key_gate=cpu((2, NH, Q, 256), 110 + li)),
                local_num_heads=NH, head_dim=128, gate_lower_bound=-5.0,
                A_log=0.5 * cpu((NH,), 120 + li, dtype=torch.float32),
                dt_bias=0.5 * cpu((NH * 128,), 130 + li, dtype=torch.float32)))
        if not rops.is_conv_state_dim_first():
            for lay in lays:
                lay.kv_cache = (lay.kv_cache[0].transpose(-1, -2).contiguous(), lay.kv_cache[1])
        cctx = rops.KDARecoverSSMCommitContext.create(lays, spec_query_len=Q, max_num_reqs=2, backend="triton")
        st0 = [lay.kv_cache[1].clone() for lay in lays]
        cv0 = [lay.kv_cache[0].clone() for lay in lays]
        sdec.compile_commit_f32(cctx.checkpoints[0], Q, cctx.A_log.dtype, False)
        cctx.backend = "cute"                              # commit(): vLLM's plan + compaction, then (below) F32
        rops.cute_recoverssm_commit = lambda c, si, b, align: sdec.commit_f32(c, si, b, align=align)

        def commit_f32():
            for lay, s0_, c0_ in zip(lays, st0, cv0):
                lay.kv_cache[1].copy_(s0_)
                lay.kv_cache[0].copy_(c0_)
            cctx.commit(torch.tensor([3, 5], dtype=torch.int32, device=dev),
                        torch.tensor([1, 2], dtype=torch.int32, device=dev),
                        torch.tensor([0, Q, 2 * Q], dtype=torch.int32, device=dev))
            return tuple(lay.kv_cache[1] for lay in lays)
        run("commit F32 (2 layers x 96 heads, 2 requests)", commit_f32, graph=False)
    except Exception as e:                                 # noqa: BLE001
        print(f"skipped  commit F32: {type(e).__name__}: {str(e)[:160]}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(f"wrote {sys.argv[1]}: {len(out['ops'])} ops on {out['host']} ({out['gpu']})")
print("C1: " + ("ALL REPEAT" if ok else "SOME VARY"), flush=True)
sys.exit(0 if ok else 1)
