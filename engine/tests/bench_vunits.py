"""Unit kernels of a decode step on a quiet GB300, at the engine's shapes and in the engine's kernels, 5 rows (one
request's verify block); each case a CUDA graph of R back-to-back calls over enough weight copies to defeat L2
(bench_dense_dg.py's method), time per call = replay time / R (graph node gaps included, as in the engine):
  U5  the shared experts' chain: gate_up 12288 x 7168 on CUTLASS FP8 (fp8c: the FP8 activation quant + the GEMM),
      SiTU-and-mul, down 7168 x 6144 on the W8A16 split-K / Marlin path (the profile's tables): each alone and the
      three in a row
  U6  the KDA in_proj (MXFP4 through DeepGEMM, with its MXFP8 activation quant) on 386 / 251 / 135 N tiles of 128
      (100% / 65% / 35% of the padded 49,408 rows), each from its own weight of that height; and the timing switch's
      form (K31_V_ATTN65: the 251 tiles over the full weight, then the other columns zeroed)
  U7  o_proj (int8 GEMV, 7168 outputs) on 12,288 / 8,000 / 4,288 input columns (100% / 65% / 35%), each its own
      weight; and the switch's form (the first 7168 x 8000 codes of the full weight)
env: ONLY (U5,U6,U7), ROWS (5), REPS (30); the profile's knobs (K31_W8A16_CFG, K31_MARLIN_TABLE, K31_W8_MARLIN,
K31_W8A16_OVERRIDE, K31_MXFP4_PAD, K31_I8_PDL / K31_PDL) as fast.env sets them (run_vunits.sh passes them).
Prints one line per case: "Ux name: min / median us per call"."""
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages/vllm/third_party")
dev = torch.device("cuda")
ROWS = int(os.environ.get("ROWS", "5"))
REPS = int(os.environ.get("REPS", "30"))
ONLY = set(os.environ.get("ONLY", "U5,U6,U7").split(","))
L2_BYTES = 256 << 20                     # copies until each case's weights exceed this (the GB300's L2 is smaller)
g = torch.Generator(device=dev).manual_seed(3)


def copies(nbytes):
    return max(2, -(-L2_BYTES // max(1, nbytes)))


def timeit(calls):
    """calls: list of zero-arg functions (one per weight copy), run in turn R times in one graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in calls * 2:
            f()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    R = max(len(calls), 12)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for i in range(R):
            calls[i % len(calls)]()
    for _ in range(3):
        gr.replay()
    torch.cuda.synchronize()
    t = []
    for _ in range(REPS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        b.synchronize()
        t.append(1e3 * a.elapsed_time(b) / R)
    return min(t), statistics.median(t)


def line(name, r):
    print(f"{name}: {r[0]:.1f} / {r[1]:.1f} us per call (min / median)", flush=True)


x7 = torch.randn((ROWS, 7168), dtype=torch.bfloat16, device=dev, generator=g)
# vLLM's custom ops (SituAndMul) are built under a current config: the served engine's (compilation mode NONE, every
# custom op on, as W1's server log prints it)
from vllm.config import CompilationConfig, CompilationMode, VllmConfig, set_current_vllm_config  # noqa: E402

_ctx = set_current_vllm_config(VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE,
                                                                               custom_ops=["all"])))
_ctx.__enter__()
# ---------------------------------------------------------------------------------------------------------- U5
if "U5" in ONLY:
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
    from vllm.model_executor.layers.activation import SituAndMul
    from k31_engine import w8a16
    N1, K1, N2, K2 = 12288, 7168, 7168, 6144

    def fp8c(w):                        # fp6.py's fp8c conversion: 128 x 128 blocks, E4M3, float32 block scales
        wb = w.float().view(N1 // 128, 128, K1 // 128, 128)
        sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
        wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(N1, K1).contiguous()
        return wq, sw.contiguous()
    gus = [fp8c(torch.randn((N1, K1), device=dev, generator=g, dtype=torch.bfloat16) * 0.02) for _ in range(copies(N1 * K1))]
    downs = []
    for _ in range(copies(N2 * K2)):
        q, sc = w8a16.quantize(torch.randn((N2, K2), device=dev, generator=g, dtype=torch.bfloat16) * 0.02)
        downs.append(w8a16.maybe_marlin(q, sc))
    act = SituAndMul(beta=1.0, linear_beta=25.0)
    h = torch.randn((ROWS, N1), dtype=torch.bfloat16, device=dev, generator=g)
    a6 = torch.randn((ROWS, K2), dtype=torch.bfloat16, device=dev, generator=g)

    def gate_up(i):
        wq, sw = gus[i % len(gus)]
        xq, sx = per_token_group_quant_fp8(x7, 128, column_major_scales=True, use_ue8m0=False)
        return ops.cutlass_scaled_mm(xq, wq.t(), sx, sw.t(), torch.bfloat16)

    def down(i, a):
        q, sc = downs[i % len(downs)]
        return w8a16.linear(a, q, sc)
    line("U5 gate_up 12288x7168 (fp8c: quant + GEMM)", timeit([lambda i=i: gate_up(i) for i in range(len(gus))]))
    line("U5 SiTU-and-mul [5, 12288] -> [5, 6144]", timeit([lambda: act(h)]))
    pref = w8a16.preferred(N2, K2)          # False: fp6.py leaves this shape to vLLM's FP8 path in the engine
    line("U5 down 7168x6144 (W8A16" + (", Marlin" if downs[0][1] is None else "") +
         ("" if pref else "; NOTE: the engine keeps this shape on vLLM's FP8 path, the table measured it faster") + ")",
         timeit([lambda i=i: down(i, a6) for i in range(len(downs))]))
    n = max(len(gus), len(downs))
    line("U5 the chain (gate_up -> SiTU -> down)", timeit([lambda i=i: down(i, act(gate_up(i))) for i in range(n)]))
# ---------------------------------------------------------------------------------------------------------- U6
if "U6" in ONLY:
    from k31_engine import mxfp4dg, vstub
    N, K = 49376, 7168
    for tiles, what in ((386, "100%"), (251, "65%"), (135, "35%")):
        rows = min(N, tiles * 128)
        ws = []
        for _ in range(copies(rows * K // 2)):
            q, sft = mxfp4dg.prepare(torch.randn((rows, K), device=dev, generator=g, dtype=torch.bfloat16) * 0.02)
            ws.append((q, sft))
        line(f"U6 in_proj {tiles} N tiles ({what}, {rows} x {K}, MXFP4 + its quant)",
             timeit([lambda w=w: mxfp4dg.linear(x7, w[0], w[1], rows) for w in ws]))
        del ws
        torch.cuda.empty_cache()

    class Lin:
        pass
    lins = []
    for _ in range(copies(N * K // 2)):
        L = Lin()
        q, sft = mxfp4dg.prepare(torch.randn((N, K), device=dev, generator=g, dtype=torch.bfloat16) * 0.02)
        L._k31_dg4 = (q, sft, N)
        L._k31_v65 = "in"
        lins.append(L)
    vstub._probe(lins[0], x7)
    line(f"U6 in_proj the switch's form (251 tiles of the full weight, {vstub._IN['variant']}, then the rest zeroed)",
         timeit([lambda L=L: vstub.in_apply(L, x7) for L in lins]))
    del lins
    torch.cuda.empty_cache()
# ---------------------------------------------------------------------------------------------------------- U7
if "U7" in ONLY:
    from k31_engine import w8i, vstub
    N = 7168
    for K, what in ((12288, "100%"), (8000, "65%"), (4288, "35%")):
        ws = [w8i.I8W(torch.randn((N, K), device=dev, generator=g, dtype=torch.bfloat16) * 0.02) for _ in range(copies(N * K))]
        xk = torch.randn((ROWS, K), dtype=torch.bfloat16, device=dev, generator=g)
        line(f"U7 o_proj {N} x {K} ({what}, int8 GEMV)", timeit([lambda w=w: w(xk) for w in ws]))
        del ws
    full = [w8i.I8W(torch.randn((N, 12288), device=dev, generator=g, dtype=torch.bfloat16) * 0.02) for _ in range(copies(N * 12288))]

    class Lyr:
        pass
    os.environ["K31_V_ATTN65"] = "1"
    import importlib
    vstub = importlib.reload(vstub)
    views = []
    for w in full:
        ly = Lyr()
        vstub.tag_o(ly, "model.layers.5.self_attn.o_proj", w)
        views.append(ly._k31_v65[1])
    x12 = torch.randn((ROWS, 12288), dtype=torch.bfloat16, device=dev, generator=g)
    line("U7 o_proj the switch's form (the first 7168 x 8000 codes of the full weight)",
         timeit([lambda v=v: vstub.o_apply(v, x12) for v in views]))
print("VUNITS: DONE", flush=True)
