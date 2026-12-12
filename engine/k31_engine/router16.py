"""K31_ROUTER_LEAN=1 (round 7, item 4): the MoE router GEMV of decode-size calls (5 <= T <= 16 rows) by
csrc/router16.cu, ll_bf16's split-K arithmetic (split 6, 4 MMA warps, k-phase interleave, partials summed in order) in
56 CTAs without clusters, in place of GateLinear's cuteDSL ll_bf16 kernel (336 CTAs in clusters of 6; 9.3 us p50 in
E1's e0 chain, beside the int8 latent down that took 17.0 us there against ~9 alone). Calls of 1-4 rows stay vLLM's:
ll_bf16 runs its dot-product kernel there, another arithmetic.

The logits should be ll_bf16's bit for bit. bind() (the runner's load_model) checks that on the model's first router
weight before serving: random rows at T = 5, 8, 16 through GateLinear's own forward and through router16; any
difference keeps the path off for the process (and says so). K31_ROUTER_LEAN_RED=1 sums the partials pairwise
instead of in order, should the GPU check find that is what the DSL's reduce emits. tests/bench_chain4.py times it
alone and beside the latent down."""
import os
import sys

import torch

ON = os.environ.get("K31_ROUTER_LEAN", "0") == "1"
# K31_SHARED_QF=1 (route A, round 7 item 1): router16 also writes h's per-token 128-group FP8 copy, as vLLM's
# per_token_group_fp8_quant writes it for the shared experts' gate/up (fp8c), which then skips its own quantization
# kernel (4.8-5.5 us at the head of the shared path in FC1B); the shared experts can start right after the router
QF_ON = ON and os.environ.get("K31_SHARED_QF", "0") == "1"
_QF: dict = {"mode": 0, "xq": None, "xs": None, "src": None, "T": 0, "n": 0}
RED = int(os.environ.get("K31_ROUTER_LEAN_RED", "0") or 0)
PDL = os.environ.get("K31_PDL", "1") == "1"
_MOD: list = []
_S: dict = {"ok": False, "n": 0}
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


def module():
    if not _MOD:
        from torch.utils.cpp_extension import load
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.3a")
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "router16.cu")
        # no fast math: the MMAs and the in-order FP32 sums are the arithmetic
        _MOD.append(load(name="k31_router16", sources=[src], verbose=False,
                         extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_103a,code=sm_103a"]))
    return _MOD[0]


def eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    return x.dim() == 2 and 5 <= x.shape[0] <= 16 and x.shape[1] == 7168 and x.dtype == torch.bfloat16 and \
        w.dtype == torch.bfloat16 and tuple(w.shape) == (896, 7168) and w.is_contiguous()


_EMPTY: dict = {}


def gemv(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor = None, red: int = None, pdl: bool = None,
         xq: torch.Tensor = None, xs: torch.Tensor = None, qmode: int = 0) -> torch.Tensor:
    """float32 [T, 896] = x [T, 7168] bf16 @ w [896, 7168]^T bf16; with qmode 1-3 also x's FP8 group copy into xq
    (float8_e4m3fn [>= T, 7168]) and xs (float32 [>= 56 T], vLLM's column-major scales)."""
    if not x.is_contiguous():
        x = x.contiguous()
    if out is None:
        out = torch.empty((x.shape[0], 896), dtype=torch.float32, device=x.device)
    if not qmode:
        e = _EMPTY.get(x.device)
        if e is None:
            e = _EMPTY[x.device] = torch.empty(0, dtype=torch.float32, device=x.device)
        xq = xs = e
    module().gemv(x, w, out, RED if red is None else red, int(PDL if pdl is None else pdl), xq, xs, int(qmode), 1e-10)
    return out


def quant_ref(x: torch.Tensor):
    """vLLM's quantization of the shared gate/up's input (fp6.py's fp8c apply)."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
    return per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)


def check_quant(w, rows=(5, 8, 16), seed: int = 23) -> int:
    """The first form (1 IEEE divisions, 2 IEEE scale x reciprocal, 3 fast-math) whose codes and scales are vLLM's
    bit for bit on random rows with the scale's edges (a zero row: eps; tiny; large; a 448 x 2^k maximum), or 0."""
    g = torch.Generator(device=w.device).manual_seed(seed)
    cases = []
    for T in rows:
        x = (torch.randn((T, 7168), device=w.device, generator=g) * 0.5)
        x[0] = 0.0
        if T > 2:
            x[1] *= 1e-30
            x[2] *= 3e4
        if T > 3:
            x[3, ::128] = 448.0 * 2.0 ** torch.randint(-8, 4, (56,), device=w.device, generator=g).float()
        cases.append(x.to(torch.bfloat16))
    for mode in (1, 2, 3):
        ok = True
        for x in cases:
            T = x.shape[0]
            xq = torch.empty((T, 7168), dtype=torch.float8_e4m3fn, device=x.device)
            xs = torch.empty(56 * T, dtype=torch.float32, device=x.device)
            gemv(x, w, xq=xq, xs=xs, qmode=mode)
            rq, rs = quant_ref(x)
            torch.cuda.synchronize()
            ok &= torch.equal(xq.view(torch.uint8), rq.view(torch.uint8)) and \
                torch.equal(xs.view(56, T).t().view(torch.int32), rs.contiguous().view(torch.int32))
        if ok:
            return mode
    return 0


def take_quant(x: torch.Tensor):
    """K31_SHARED_QF: (xq, xs) router16 wrote for these rows (the same tensor), else None; once per call."""
    q = _QF
    if q["src"] is None or x.data_ptr() != q["src"] or x.shape[0] != q["T"] or x.dtype != torch.bfloat16:
        return None
    T = q["T"]
    q["src"] = None
    q["n"] += 1
    return q["xq"][:T], q["xs"][:56 * T].view(56, T).permute(1, 0)


def check(gate, orig_forward, rows=(5, 8, 16), seed: int = 16) -> tuple:
    """router16 against GateLinear's own forward on random rows: (all equal, detail)."""
    w = gate.weight
    g = torch.Generator(device=w.device).manual_seed(seed)
    worst = 0.0
    for T in rows:
        x = (torch.randn((T, 7168), device=w.device, generator=g) * 0.5).to(torch.bfloat16)
        ref = orig_forward(gate, x)
        ref = ref[0] if isinstance(ref, tuple) else ref
        y = gemv(x, w)
        torch.cuda.synchronize()
        if ref.dtype != torch.float32 or ref.shape != y.shape:
            return False, f"vLLM's logits are {ref.dtype} {tuple(ref.shape)}"
        if not torch.equal(ref.view(torch.int32), y.view(torch.int32)):
            worst = max(worst, (ref - y).abs().max().item())
            return False, f"T = {T}: max |diff| {worst:.3e} (red {RED})"
    return True, f"T = {', '.join(map(str, rows))}"


def bind(model, orig_forward, log=_LOG) -> bool:
    """At load_model: the first [896, 7168] BF16 router weight checked; the path serves only if it matches."""
    if not ON:
        return False
    gate = None
    for m in model.modules():
        if type(m).__name__ == "GateLinear" and getattr(m, "weight", None) is not None and \
                m.weight.dtype == torch.bfloat16 and tuple(m.weight.shape) == (896, 7168) and \
                getattr(m, "out_dtype", None) == torch.float32:
            gate = m
            break
    if gate is None:
        log("K31_ROUTER_LEAN: no [896, 7168] BF16 router with float32 logits: off")
        return False
    try:
        ok, why = check(gate, orig_forward)
    except Exception as e:                       # noqa: BLE001 (a build or launch failure: vLLM's GEMM serves)
        ok, why = False, f"{type(e).__name__}: {str(e)[:200]}"
    _S["ok"] = ok
    log(f"K31_ROUTER_LEAN: router16 {'= vLLM router GEMM bit for bit' if ok else 'differs / failed'} ({why}): "
        f"{'on for 5-16 rows' if ok else 'off'}")
    if ok and QF_ON:                             # route A: the shared gate/up's FP8 input from router16
        try:
            mode = check_quant(gate.weight)
        except Exception as e:                   # noqa: BLE001
            mode = 0
            log(f"K31_SHARED_QF: the check failed ({type(e).__name__}: {str(e)[:160]})")
        _QF["mode"] = mode
        if mode:
            dev = gate.weight.device
            _QF["xq"] = torch.empty((16, 7168), dtype=torch.float8_e4m3fn, device=dev)
            _QF["xs"] = torch.empty(56 * 16, dtype=torch.float32, device=dev)
        log(f"K31_SHARED_QF: router16's FP8 group copy of h " + (f"= vLLM's per_token_group_fp8_quant bit for bit "
            f"(form {mode}): the shared gate/up skips its quantization" if mode else "differs in every form: off"))
    return ok


def route(x: torch.Tensor, w: torch.Tensor):
    """The logits of a decode-size call by router16 when bind() found it exact, else None (vLLM's GEMM)."""
    if not (_S["ok"] and eligible(x, w)):
        return None
    _S["n"] += 1
    if _QF["mode"]:
        if not x.is_contiguous():
            x = x.contiguous()
        y = gemv(x, w, xq=_QF["xq"], xs=_QF["xs"], qmode=_QF["mode"])
        _QF.update(src=x.data_ptr(), T=x.shape[0])
        return y
    return gemv(x, w)
