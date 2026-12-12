"""Round 7, item 1 (design data): can the shared experts' gate/up finish before MegaMoE starts? The MoE front at 5 rows
as three branches from the block's input h: the routing chain (the router GEMV, vLLM's grouped top-k, unitk) on
main, the int8 latent down on the aux stream, and the shared path (vLLM's per-token FP8 quantization + the CUTLASS FP8
blockwise gate/up [12288 x 7168]: both shared experts' gate and up, 2 x 2 x 3,072 rows, fast's fp8c) on a third stream, forked at different points; CUDA-graph replays with a
%globaltimer stamp at the start and at each branch's end: each branch's end in us after h (median of 30 replays).
FC1B (12-10): in the served chain the gate/up runs 22 us and ends ~11-13 us after MegaMoE starts; the routing chain
reaches MegaMoE ~27 us after h. Variants:
  served     shared forked after top-k (e0)          early   after the router GEMV (K31_SHARED_EARLY)
  first      shared forked at h, captured first      second  shared forked at h, captured after the router launch
  i8         'second' with the gate/up on the int8 GEMV (bf16 input: no quantization kernel; another arithmetic)
  i8cat      one int8 GEMV for [latent down | gate/up] (N 3584 + 12288) on the aux stream
   python3 -I tests/bench_shared4.py      (in the image, a GB300; K31_I8_LIB for k31i8.so if not /engine/band)"""
import os
import statistics
import sys

os.environ.setdefault("K31_PDL", "1")
os.environ.setdefault("K31_I8_PDL", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from k31_engine import unitk, w8i  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm  # noqa: E402
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import fused_grouped_topk  # noqa: E402
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8  # noqa: E402


@triton.jit
def _stamp(buf_ptr, i):
    o = tl.arange(0, 1)
    z = tl.zeros([1], dtype=tl.int64)
    t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l", [z], dtype=tl.int64, is_pure=False, pack=1)
    tl.store(buf_ptr + i + o, t)


dev = torch.device("cuda")
# SH: the served gate/up's rows (gate and up of 2 shared experts of 3,072; FC2's run of 12-10 had 6,144, half of it, so
# its gate/up times were a half-size GEMM's)
T, H, E, LAT, SH = 5, 7168, 896, 3584, 12288
g = torch.Generator(device=dev).manual_seed(41)
h = (torch.randn(T, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
wr = (torch.randn(E, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
wl = (torch.randn(LAT, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
ws = (torch.randn(SH, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
iw_lat = w8i.I8W(wl)
iw_sh = w8i.I8W(ws)
iw_cat = w8i.I8W(torch.cat([wl, ws], dim=0))
wb = ws.float().view(SH // 128, 128, H // 128, 128)
sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(SH, H).contiguous()
sw = sw.contiguous()
del wb
bias = torch.zeros(E, dtype=torch.float32, device=dev)
row_map = torch.full((E,), -1, dtype=torch.int32, device=dev)
row_map[:100] = torch.arange(100, dtype=torch.int32, device=dev)
bank_map = torch.full((E,), -1, dtype=torch.int32, device=dev)
bank_map[100:700] = torch.arange(600, dtype=torch.int32, device=dev)
s_aux, s_sh = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
buf = torch.zeros(64, dtype=torch.int64, device=dev)


def routing():
    logits = ll_bf16_gemm(h, wr, torch.float32)
    w, ids = fused_grouped_topk(h, logits, 16, True, bias, 1, 1, "sigmoid", 2.5)
    return w, ids


def plan(w, ids):
    unitk.plan(ids, w, row_map, bank_map, 3, 9600)


def shared_fp8():
    xq, sx = per_token_group_quant_fp8(h, 128, column_major_scales=True, use_ue8m0=False)
    return ops.cutlass_scaled_mm(xq, wq.t(), sx, sw.t(), torch.bfloat16)


def shared_i8():
    return iw_sh(h)


def fork(stream, fn, slot, after=None):
    """fn on `stream` after the current stream's work so far; a stamp in `slot` at its end; the join event"""
    main = torch.cuda.current_stream()
    ev0 = torch.cuda.Event()
    ev0.record(main if after is None else after)
    with torch.cuda.stream(stream):
        stream.wait_event(ev0)
        fn()
        _stamp[(1,)](buf, slot)
        ev1 = torch.cuda.Event()
        ev1.record(stream)
    return ev1


def step(variant):
    main = torch.cuda.current_stream()
    _stamp[(1,)](buf, 0)                                   # h ready
    joins = []
    sh_fn = shared_i8 if variant == "i8" else shared_fp8
    if variant == "first":
        joins.append(fork(s_sh, sh_fn, 3))
    logits = ll_bf16_gemm(h, wr, torch.float32)
    if variant in ("second", "i8"):
        joins.append(fork(s_sh, sh_fn, 3))
    if variant == "i8cat":
        joins.append(fork(s_aux, lambda: iw_cat(h), 2))
    else:
        joins.append(fork(s_aux, lambda: iw_lat(h), 2))
    if variant == "early":
        joins.append(fork(s_sh, sh_fn, 3))
    w, ids = fused_grouped_topk(h, logits, 16, True, bias, 1, 1, "sigmoid", 2.5)
    if variant == "served":
        joins.append(fork(s_sh, sh_fn, 3))
    plan(w, ids)
    _stamp[(1,)](buf, 1)                                   # the routing chain's end (unitk)
    for ev in joins:
        main.wait_event(ev)
    _stamp[(1,)](buf, 4)                                   # everything joined


def measure(variant, reps=30):
    step(variant)                                          # warm (compiles) outside the capture
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        step(variant)
    out = {k: [] for k in ("chain", "latent", "shared", "all")}
    for _ in range(reps):
        buf.zero_()
        gr.replay()
        torch.cuda.synchronize()
        b = buf.cpu().tolist()
        out["chain"].append((b[1] - b[0]) / 1e3)
        out["latent"].append((b[2] - b[0]) / 1e3)
        out["shared"].append((b[3] - b[0]) / 1e3 if b[3] else (b[2] - b[0]) / 1e3)   # (i8cat: with the latent)
        out["all"].append((b[4] - b[0]) / 1e3)
    return {k: statistics.median(v) for k, v in out.items()}


for variant in ("served", "early", "second", "first", "i8", "i8cat"):
    try:
        r = measure(variant)
        print(f"SHARED4 {variant:6s}: routing chain (router, top-k, unitk) ends {r['chain']:.1f} us after h; latent "
              f"down {r['latent']:.1f}; shared gate/up {r['shared']:.1f}; all joined {r['all']:.1f}", flush=True)
    except Exception as e:                                 # noqa: BLE001
        print(f"SHARED4 {variant}: {type(e).__name__}: {str(e)[:200]}", flush=True)
y8 = shared_fp8()
yi = shared_i8()
torch.cuda.synchronize()
ref = (h.float() @ ws.float().t())
rel8 = float((y8.float() - ref).norm() / ref.norm())
reli = float((yi.float() - ref).norm() / ref.norm())
print(f"SHARED4: gate/up error against BF16 weights x BF16 rows (relative norm): FP8 blockwise W8A8 {rel8:.2e}, int8 "
      f"per-row GEMV {reli:.2e} (random weights; the served check is rot32's KLD)")
print("SHARED4: DONE")
