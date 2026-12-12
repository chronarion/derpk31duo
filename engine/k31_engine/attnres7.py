"""K31_ATTNRES7=1: the AttnRes of calls of 1-24 rows (two per layer: before the attention and before the MoE) on the
image's seven-block cluster kernel (vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/attn_res/kernel.py, written for
vLLM's multi-GPU decode) instead of its 152-block kimi_k3_attn_res. One cluster of seven 128-thread blocks per row: 35
small blocks for a verify step, which fit beside the kernel before them, and the saved blocks' statistics are done
before griddepcontrol.wait, so only the new row's part follows the predecessor. The same formulas summed in another
order (other bits in the last place; deterministic). Needs, as that kernel says, the prefix and the saved blocks
complete at launch: they are written by earlier AttnRes calls only, never by the kernel right before one."""
import os
import sys

import torch

from . import armx8

ON = os.environ.get("K31_ATTNRES7", "0") == "1"
H = 7168
MAXR = int(os.environ.get("K31_ATTNRES7_ROWS", "24") or 24)         # rows of a call
_P: dict = {}
_S = {"n": 0}
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


def prepared(norm_w, qk_w, out_w, nb: int, delta: bool, write: int, eps: float, out_eps: float):
    key = (norm_w.data_ptr(), nb, delta, write)
    p = _P.get(key)
    if p is None:
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.prepared import PreparedAttnRes
        p = _P[key] = PreparedAttnRes((norm_w, qk_w, out_w), (nb, delta, write, False), (eps, out_eps))
    return p


def run(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx, eps,
        output_norm_eps):
    p = prepared(norm_weight, qk_weight, output_norm_weight, num_blocks, delta is not None, block_write_idx, eps,
                 output_norm_eps)
    out = torch.empty_like(prefix)
    p.run(delta if delta is not None else prefix, prefix, blocks, out)
    return out


def eligible(prefix, delta, blocks, output_norm_weight, num_blocks) -> bool:
    return prefix.dim() == 2 and 1 <= prefix.shape[0] <= MAXR and prefix.shape[1] == H and prefix.is_contiguous() and \
        prefix.dtype == torch.bfloat16 and output_norm_weight is not None and 0 <= num_blocks <= 8 and \
        (delta is None or (delta.is_contiguous() and delta.dtype == torch.bfloat16)) and blocks.stride(-1) == 1 and \
        all(t.data_ptr() % 16 == 0 for t in (prefix, blocks) + ((delta,) if delta is not None else ()))


def patch(module) -> None:
    """module: vllm.models.kimi_k3.nvidia.model (its imported attn_res)."""
    if getattr(module, "_k31_ar7", False):
        return
    orig = module.attn_res

    def attn_res(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx, eps,
                 output_norm_eps):
        if not eligible(prefix, delta, blocks, output_norm_weight, num_blocks):
            return orig(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks,
                        block_write_idx, eps, output_norm_eps)
        _S["n"] += 1
        if _S["n"] in (1, 1000):
            _LOG(f"K31_ATTNRES7: {_S['n']} AttnRes calls on the seven-block cluster kernel ({len(_P)} prepared)")
        if armx8.takes(norm_weight):                     # K31_AR_MX8: before a KDA layer's attention
            return armx8.run(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks,
                             block_write_idx, eps, output_norm_eps, armx8.decode_rows(prefix.shape[0]))
        return run(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx,
                   eps, output_norm_eps)
    module.attn_res = attn_res
    module._k31_ar7 = True
    _LOG(f"K31_ATTNRES7: the AttnRes of 1-{MAXR} rows on the seven-block cluster kernel")


def warm(model) -> None:
    """Compile every variant at load (the runner's load_model), before any graph is captured."""
    n = 0
    for m in model.modules():
        if getattr(m, "use_attn_res", False) and hasattr(m, "self_attention_res_norm") and \
                hasattr(m, "prev_valid_blocks"):
            wr = m.block_write_idx if m.is_block_write_layer else -1
            prepared(m.self_attention_res_norm.weight, m.self_attention_res_proj.weight.squeeze(0),
                     m.input_layernorm.weight, m.prev_valid_blocks, True, wr,
                     m.self_attention_res_norm.variance_epsilon, m.input_layernorm.variance_epsilon)
            prepared(m.mlp_res_norm.weight, m.mlp_res_proj.weight.squeeze(0), m.post_attention_layernorm.weight,
                     m.prev_valid_blocks + int(m.is_block_write_layer), not m.is_block_write_layer, -1,
                     m.mlp_res_norm.variance_epsilon, m.post_attention_layernorm.variance_epsilon)
            n += 1
    _LOG(f"K31_ATTNRES7: {len(_P)} AttnRes kernels prepared for {n} layers")
    if armx8.ON:
        armx8.warm(model)
