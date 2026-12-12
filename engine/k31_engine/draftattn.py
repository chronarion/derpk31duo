"""K31_DRAFT_QKFUSE=1, K31_DRAFT_ACT=1, K31_SITU_WIDE=1 (docs/draft-attention.md): small kernels of the drafter's layers, and
one of the target's, fused or wider.

QKFUSE: a layer's q norm, k norm, rotation and cache write (four launches of one row or head a block) through vLLM's
fused_qknorm_rope_cache, which does the four in one; its attention then finds k and v in the cache.
ACT: the MLP's gated activation in 16 blocks a row instead of one (csrc/draftcand.cu's k_act, the same arithmetic).
SITU_WIDE: the same for the target's only dense layer, its first (k_situ).

Both on the drafter's instances only, for calls of up to 32 rows; others, and layers of another kind, keep vLLM's path."""
import ctypes
import os
import sys
import types

import torch

QKFUSE = os.environ.get("K31_DRAFT_QKFUSE", "0") == "1"
ACT = os.environ.get("K31_DRAFT_ACT", "0") == "1"
SITU = os.environ.get("K31_SITU_WIDE", "0") == "1"
MAXT = 32
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


def split_cache(kv_cache, head_dim: int):
    """vLLM's flash attention cache as its k and v (FlashAttentionImpl.do_kv_cache_update)."""
    return kv_cache.transpose(1, 2).split(head_dim, dim=-1)


def qk(attn, qkv, positions, kv_cache, slots, dtype="auto", k_scale=None, v_scale=None):
    """(q, k, v) normed and rotated, k and v in the cache; `attn`: a DFlashQwen3Attention."""
    from vllm import _custom_ops as ops
    k_cache, v_cache = split_cache(kv_cache, attn.head_dim)
    return ops.fused_qknorm_rope_cache(qkv, attn.q_norm.weight, attn.k_norm.weight, attn.rotary_emb.cos_sin_cache,
                                       positions, slots, k_cache, v_cache, attn.num_heads, attn.num_kv_heads,
                                       attn.head_dim, attn.head_dim, attn.q_norm.variance_epsilon, 0.0, dtype, k_scale,
                                       v_scale)


def _forward(self, positions, hidden_states):
    """DFlashQwen3Attention.forward with the q / k path in one kernel."""
    from vllm.model_executor.layers.attention.attention import get_attention_context
    _, layer, kv_cache, slots = get_attention_context(self.attn.layer_name)
    if slots is None or kv_cache.numel() == 0 or kv_cache.dim() != 4 or not 1 <= hidden_states.shape[0] <= MAXT:
        return type(self).forward(self, positions, hidden_states)
    qkv, _ = self.qkv_proj(hidden_states)
    q, _, _ = qk(self, qkv, positions, kv_cache, slots, layer.kv_cache_dtype, layer._k_scale, layer._v_scale)
    out, _ = self.o_proj(self.attn(q, None, None))                   # (no k, v: they are in the cache)
    return out


def why_not(a) -> str:
    """'' when attention module `a` is the kind the fused kernel serves, else the reason."""
    if type(a).__name__ != "DFlashQwen3Attention":
        return f"a {type(a).__name__}"
    if a.v_scale is not None or not a.rotary_emb.is_neox_style or a.head_dim % 8 or \
            a.q_norm.variance_epsilon != a.k_norm.variance_epsilon or \
            getattr(a.rotary_emb, "cos_sin_cache", None) is None or a.rotary_emb.cos_sin_cache.dim() != 2:
        return "another rotation, norm or scale"
    t = a.attn
    if t.kv_cache_dtype != "auto" or t.attn_backend.get_name() != "FLASH_ATTN" or \
            not t.attn_backend.supports_kv_cache_update_bypass or t.kv_sharing_target_layer_name is not None:
        return f"cache {t.kv_cache_dtype}, backend {t.attn_backend.get_name()}"
    return ""


class Act(torch.nn.Module):
    """silu(x[:, :d]) * x[:, d:] (vLLM's SiluAndMul) by k_act for short calls."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        if x.dim() != 2 or x.dtype != torch.bfloat16 or not 1 <= x.shape[0] <= MAXT or x.shape[1] % 16 or \
                not x.is_contiguous():
            return self.inner(x)
        out = torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype, device=x.device)
        act(x, out)
        return out


def act(x, out) -> None:
    from . import draftcand
    so = draftcand.lib()
    so.draftcand_act.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    rc = so.draftcand_act(torch.cuda.current_stream().cuda_stream, x.data_ptr(), out.data_ptr(), x.shape[0], out.shape[1])
    if rc:
        raise RuntimeError(f"K31_DRAFT_ACT: the kernel failed to launch ({rc})")


class Situ(Act):
    """vLLM's SituAndMul by k_situ for short calls."""

    def forward(self, x):
        if x.dim() != 2 or x.dtype != torch.bfloat16 or not 1 <= x.shape[0] <= MAXT or x.shape[1] % 16 or \
                not x.is_contiguous():
            return self.inner(x)
        out = torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype, device=x.device)
        situ(x, out, self.inner.beta, self.inner.linear_beta)
        return out


def situ(x, out, beta: float, linear_beta) -> None:
    from . import draftcand
    so = draftcand.lib()
    so.draftcand_situ.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_float, ctypes.c_float]
    rc = so.draftcand_situ(torch.cuda.current_stream().cuda_stream, x.data_ptr(), out.data_ptr(), x.shape[0],
                           out.shape[1], beta, -1.0 if linear_beta is None else linear_beta)
    if rc:
        raise RuntimeError(f"K31_SITU_WIDE: the kernel failed to launch ({rc})")


def bind_target(model) -> None:
    """K31_SITU_WIDE: the target's dense layer (the decoder layers whose mlp is not a mixture)."""
    layers = getattr(getattr(getattr(model, "language_model", model), "model", None), "layers", None) or ()
    n = 0
    for x in layers:
        mlp = getattr(x, "mlp", None)
        if type(getattr(mlp, "act_fn", None)).__name__ == "SituAndMul":
            mlp.act_fn = Situ(mlp.act_fn)
            n += 1
    _LOG(f"K31_SITU_WIDE: the gated activation of {n} dense layer(s) in many blocks a row")


def bind(runner) -> None:
    """runner.load_model, before any graph capture."""
    spec = getattr(runner, "speculator", None)
    layers = getattr(getattr(getattr(spec, "model", None), "model", None), "layers", None)
    if SITU:
        bind_target(runner.model)
    if not (QKFUSE or ACT) or layers is None:
        return
    if QKFUSE:
        why = next((w for w in (why_not(x.self_attn) for x in layers) if w), "")
        if why:
            _LOG(f"K31_DRAFT_QKFUSE: off ({why})")
        else:
            for x in layers:
                x.self_attn.forward = types.MethodType(_forward, x.self_attn)
            _LOG(f"K31_DRAFT_QKFUSE: the drafter's q / k norms, rotation and cache write in one kernel ({len(layers)} "
                 f"layers)")
    if ACT:
        n = 0
        for x in layers:
            if type(getattr(x.mlp, "act_fn", None)).__name__ == "SiluAndMul":
                x.mlp.act_fn = Act(x.mlp.act_fn)
                n += 1
        _LOG(f"K31_DRAFT_ACT: the drafter's gated activation in 16 blocks a row ({n} of {len(layers)} layers)")
