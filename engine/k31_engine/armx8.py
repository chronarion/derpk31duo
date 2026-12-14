"""K31_AR_MX8=1 (needs K31_ATTNRES7=1 and the KDA in_proj on mxfp4dg): the AttnRes before a KDA layer's attention
also writes its row as DeepGEMM's FP8 x FP4 GEMM takes it (armx8_kernel.py), so the input projection follows it with no
quantizing kernel (mxfp4dg._mx8) in between. The codes wait in mxfp4dg's one-entry hand-over for the in_proj call of
the same x; a call with another padding or another x quantizes as before."""
import os
import sys

import torch

from . import mxfp4dg

ON = os.environ.get("K31_AR_MX8", "0") == "1"
_KDA: set = set()                # the KDA layers' AttnRes norms (weight addresses)
_P: dict = {}
_S = {"n": 0}
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


def add(norm_weight) -> None:
    _KDA.add(norm_weight.data_ptr())


def takes(norm_weight) -> bool:
    return ON and norm_weight.data_ptr() in _KDA


def prepared(norm_w, qk_w, out_w, nb: int, delta: bool, write: int, eps: float, out_eps: float):
    """(compiled kernel, the three weights' views, the two eps) of one AttnRes."""
    key = (norm_w.data_ptr(), nb, delta, write)
    p = _P.get(key)
    if p is None:
        import cutlass
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import architecture, to_cute
        from .armx8_kernel import compile_consumer
        code = compile_consumer(nb, delta, write, architecture(norm_w.device))
        p = _P[key] = (code, tuple(to_cute(w.reshape(-1)) for w in (norm_w, qk_w, out_w)),
                       (cutlass.Float32(eps), cutlass.Float32(out_eps)))
    return p


def run(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx, eps,
        output_norm_eps, rows: int = None):
    """vLLM's attn_res; also leaves the codes of its result, for a call of `rows` rows (default: as many), to the next
    mxfp4dg.quant of it."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_view, stream
    code, weights, ep = prepared(norm_weight, qk_weight, output_norm_weight, num_blocks, delta is not None,
                                 block_write_idx, eps, output_norm_eps)
    T, K = prefix.shape
    R = T if rows is None else rows
    out = torch.empty_like(prefix)
    q, s = mxfp4dg.buffers(R, K, prefix.device)
    vo, vq = dynamic_view(out), dynamic_view(q.view(torch.bfloat16))
    vs = dynamic_view(s.view(torch.bfloat16).view(K // 128, -1))
    code(dynamic_view(delta if delta is not None else prefix), dynamic_view(prefix), dynamic_view(blocks), *weights, vo,
         *ep, vq, vs, stream(prefix.device))
    mxfp4dg.hand_over(out, R, q, s)
    _S["n"] += 1
    if _S["n"] in (1, 1000):
        _LOG(f"K31_AR_MX8: {_S['n']} AttnRes calls that also wrote in_proj's MXFP8 input")
    return out


def decode_rows(T: int) -> int:
    """The row count of the in_proj call that a decode call of T rows will make (kdaheads.send)."""
    from . import kdaheads, mxproj
    ls = kdaheads.lockstep_live() if kdaheads.ON else None
    if ls is None or ls.n_ranks > 2 or mxproj.ON:
        return T
    return mxfp4dg.heads_rows(T, ls.me) or T


def warm(model) -> None:
    """The KDA layers' kernels compiled (the runner's load_model), before any graph is captured."""
    n = 0
    for m in model.modules():
        if not (getattr(m, "use_attn_res", False) and hasattr(m, "self_attention_res_norm")):
            continue
        ip = getattr(getattr(m, "self_attn", None), "in_proj_qkvgfab", None)
        if ip is None or getattr(ip, "_k31_dg4", None) is None:
            continue
        add(m.self_attention_res_norm.weight)
        prepared(m.self_attention_res_norm.weight, m.self_attention_res_proj.weight.squeeze(0), m.input_layernorm.weight,
                 m.prev_valid_blocks, True, m.block_write_idx if m.is_block_write_layer else -1,
                 m.self_attention_res_norm.variance_epsilon, m.input_layernorm.variance_epsilon)
        n += 1
    _LOG(f"K31_AR_MX8: the AttnRes of {n} KDA layers also writes in_proj's MXFP8 input")
