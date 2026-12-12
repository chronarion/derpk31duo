"""K31_DRAFT_ATTN=1 (docs/draft-lin.md, "The attention"): the drafter's attention in decode calls, one kernel of ours
(csrc/draftatt.cu) instead of vLLM's general one and its two helpers: up to 4 queries a request, up to two requests, over
the drafter's window of the paged cache. vLLM's attention for any other call and drafter."""
import ctypes
import os
import sys

import torch

ON = os.environ.get("K31_DRAFT_ATTN", "0") == "1"
LIB = os.environ.get("K31_DRAFT_ATTN_LIB", "/engine/band/libdraftatt.so")
HQ, HK, HD = 96, 16, 64                          # query heads, key heads, their width
MAXR = 2                                         # requests
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"lib": None}


class _Args(ctypes.Structure):
    """csrc/draftatt.cu Args."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("q", "kv", "out", "qsl", "len", "table")] + \
               [("tstride", ctypes.c_longlong), ("scale", ctypes.c_float)] + \
               [(n, ctypes.c_int) for n in ("bs", "window", "R", "n")]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        if so.draftatt_sizes(0) != ctypes.sizeof(_Args):
            raise RuntimeError(f"{LIB}: its arguments differ from this module's: rebuild it (build.sh)")
        so.draftatt_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        _S["lib"] = so
    return _S["lib"]


def attention(q, kv, out, qsl, lens, table, window: int, n: int, scale: float) -> None:
    """out [R n, HQ HD] BF16: q [R n, HQ, HD]'s attention over the cache kv [pages, HK, tokens, 2 HD]; request r's queries are
    rows qsl[r] .. qsl[r] + n - 1, the last n of its lens[r] tokens; table [R, ..]: its pages."""
    a = _Args(q=q.data_ptr(), kv=kv.data_ptr(), out=out.data_ptr(), qsl=qsl.data_ptr(), len=lens.data_ptr(),
              table=table.data_ptr(), tstride=table.stride(0), scale=scale, bs=kv.shape[2], window=window,
              R=q.shape[0] // n, n=n)
    rc = lib().draftatt_launch(torch.cuda.current_stream().cuda_stream, ctypes.byref(a))
    if rc:
        raise RuntimeError(f"K31_DRAFT_ATTN: the kernel failed to launch ({rc})")


def refused(impl) -> str:
    """'' when this attention implementation is the kind the kernel serves, else the reason."""
    if type(impl).__name__ != "FlashAttentionImpl":
        return f"a {type(impl).__name__}"
    if (impl.num_heads, impl.num_kv_heads, impl.head_size) != (HQ, HK, HD):
        return f"{impl.num_heads} x {impl.num_kv_heads} heads of {impl.head_size}"
    w = impl.sliding_window
    if w[1] != 0 or not 0 <= w[0] <= lib().draftatt_sizes(3) - lib().draftatt_sizes(2):
        return f"a window of {w}"
    if impl.sinks is not None or impl.alibi_slopes is not None or impl.logits_soft_cap or impl.kv_cache_dtype != "auto" or \
            getattr(impl, "dcp_world_size", 1) > 1:
        return "sinks, slopes, a cap, a quantized cache or several ranks"
    return ""


def takes(q, kv, md, out) -> bool:
    """Whether the kernel serves this call (FlashAttentionImpl.forward's query, cache, metadata, output)."""
    if md is None or md.causal is not True or md.mm_prefix_query_range_tensor is not None or \
            md.rswa_prefix_lens is not None or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        return False
    R, n, T = md.query_start_loc.shape[0] - 1, int(md.max_query_len), q.shape[0]
    return 1 <= R <= MAXR and 1 <= n <= lib().draftatt_sizes(2) and T == R * n == int(md.num_actual_tokens) and \
        kv.dim() == 4 and tuple(kv.shape[1::2]) == (HK, 2 * HD) and kv.is_contiguous() and \
        q.is_contiguous() and out.is_contiguous() and q.numel() == T * HQ * HD == out.numel() and \
        md.block_table.dtype == torch.int32 and md.seq_lens.dtype == torch.int32 and \
        md.query_start_loc.dtype == torch.int32 and md.block_table.dim() == 2


def bind(runner) -> None:
    """runner.load_model, before any graph capture."""
    if not ON:
        return
    m = getattr(getattr(getattr(runner, "speculator", None), "model", None), "model", None)
    layers = getattr(m, "layers", None)
    if layers is None or not os.path.exists(LIB):
        _LOG(f"K31_DRAFT_ATTN: off ({'no drafter' if layers is None else LIB + ' is missing (build.sh)'})")
        return
    impls = [x.self_attn.attn.impl for x in layers]
    why = next((w for w in (refused(i) for i in impls) if w), "")
    if why:
        _LOG(f"K31_DRAFT_ATTN: off ({why}): vLLM's attention")
        return
    said = [False]
    for impl in impls:
        orig = impl.forward

        def forward(layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None,
                    _orig=orig, _impl=impl):
            if output_scale is None and output_block_scale is None and takes(query, kv_cache, attn_metadata, output):
                md = attn_metadata
                attention(query, kv_cache, output, md.query_start_loc, md.seq_lens, md.block_table, _impl.sliding_window[0],
                          int(md.max_query_len), _impl.scale)
                if not said[0]:
                    said[0] = True
                    _LOG(f"K31_DRAFT_ATTN: {query.shape[0]} queries, pages of {kv_cache.shape[2]} tokens, a window of "
                         f"{_impl.sliding_window[0] + 1}")
                return output
            return _orig(layer, query, key, value, kv_cache, attn_metadata, output=output, output_scale=output_scale,
                         output_block_scale=output_block_scale)
        impl.forward = forward
    _LOG(f"K31_DRAFT_ATTN: the drafter's attention of decode calls in one kernel ({len(impls)} layers)")
