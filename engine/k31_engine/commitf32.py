"""K31_COMMIT_F32=1 (round 7, item 3: between forwards): RecoverSSM's KDA state commit for FP32 states through the
image's CuTe commit (vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/kda/commit.py, KdaCommitF32) instead of the
Triton _commit_kda_state_kernel.

Our KDA layers keep their recurrent state in FP32, so vLLM's KDA layer picks the Triton verify and commit ("the CuTe
kernels cannot run: it needs bfloat16 activations, conv state and SSM state"); the CuTe commit for FP32 pages ships
with the latency_specialized decode backend, which this engine does not run. In E1's e0 trace the Triton commit is one
launch of 4 x 6,624 programs, 279 us per step: it splits each (layer, head) over four programs that each rebuild the
key operands. KdaCommitF32 runs one CTA per (head, request, layer) that rebuilds them once and reads and writes each
byte of the state once; its header measures it at 3.34 against 4.99 us per layer (TP1, one request, 69 layers).

It computes the stock commit's arithmetic in the stock association (S_n = S_0 * D_n + sum_t (u_t * kn_t) * P_t, with
Triton's exp and sigmoid), from the same records (the verify's FP32 corrections and the activation-dtype key / raw gate
of request b at row b), on the same plan (the context's commit lengths, final and boundary slots), so the folded states
should be the stock ones bit for bit: tests/test_commit_f32_gpu.py checks that against the Triton kernel on the served
shapes, and a window's x part against P1's recorded exact KL.

How: KDARecoverSSMCommitContext.create marks a context whose checkpoints KdaCommitF32 supports (FP32 [slot, H, 128,
128] pages contiguous per slot, a bounded gate, SM10x) and compiles the kernel for both commit modes (plain and prefix
caching's align) before serving; the context's backend becomes "cute", so its commit() runs vLLM's plan and conv
compaction kernels as before and then calls the module's cute_recoverssm_commit, which this patch routes to commit_f32
for marked contexts (bf16 contexts keep vLLM's CuTe commit). The verify stays the layer's (Triton)."""
import os
import sys

ON = os.environ.get("K31_COMMIT_F32", "0") == "1"
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"n": 0}


def _capturing() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:                                 # noqa: BLE001 (no device: not capturing)
        return False


def _sdec():
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda import commit as sdec
    return sdec


def patch(module) -> None:
    """module: vllm.models.kimi_k3.nvidia.ops.recoverssm."""
    ctx_cls = getattr(module, "KDARecoverSSMCommitContext", None)
    if not ON or ctx_cls is None or getattr(ctx_cls, "_k31_f32_patched", False):
        return
    orig_create = ctx_cls.create.__func__
    orig_cute = module.cute_recoverssm_commit

    def create(cls, layers, *, spec_query_len, max_num_reqs, backend="triton", _orig=orig_create):
        ctx = _orig(cls, layers, spec_query_len=spec_query_len, max_num_reqs=max_num_reqs, backend=backend)
        if backend != "triton":
            return ctx
        if _capturing():                         # (a CuTe compile would load a module inside the capture)
            _LOG("K31_COMMIT_F32: the commit context was created inside a CUDA graph capture: Triton commit")
            return ctx
        try:
            sdec = _sdec()
            state = ctx.checkpoints[0]
            ok = sdec.supported(state, ctx.lower_bound)
        except Exception as e:                       # noqa: BLE001 (an image without the module: stock commit)
            _LOG(f"K31_COMMIT_F32: the CuTe FP32 commit is not available ({type(e).__name__}: {e}): Triton commit")
            return ctx
        if not ok:
            _LOG(f"K31_COMMIT_F32: checkpoints {tuple(state.shape)} {state.dtype} strides {state.stride()} "
                 f"(lower bound {ctx.lower_bound}) are not KdaCommitF32's FP32 pages: Triton commit")
            return ctx
        for align in (False, True):                  # compiled before serving (the commit runs eagerly)
            sdec.compile_commit_f32(state, spec_query_len, ctx.A_log.dtype, align)
        ctx.backend = "cute"
        ctx._k31_f32 = True
        _LOG(f"K31_COMMIT_F32: the KDA state commit of {len(ctx.checkpoints)} layers x {state.shape[1]} heads "
             f"through KdaCommitF32 (window {spec_query_len})")
        return ctx

    def cute_recoverssm_commit(context, state_indices, batch, align, _orig=orig_cute):
        if not getattr(context, "_k31_f32", False):
            return _orig(context, state_indices, batch, align=align)
        _S["n"] += 1
        if _S["n"] in (1, 1000):
            _LOG(f"K31_COMMIT_F32: commit {_S['n']} through KdaCommitF32 (batch {batch}, align {align})")
        return _sdec().commit_f32(context, state_indices, batch, align=align)

    ctx_cls.create = classmethod(create)
    ctx_cls._k31_f32_patched = True
    module.cute_recoverssm_commit = cute_recoverssm_commit
    _LOG("K31_COMMIT_F32: FP32 KDA commits through the CuTe KdaCommitF32")
