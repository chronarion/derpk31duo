"""Weights that few or none read while the engine serves, out of the GPU's memory (docs/between-many.md, "Memory"):

  K31_DRAFT_W8_ONLY=1   the DSpark drafter's BF16 linears (4.6 GB): with K31_W8I_DRAFT=1 and K31_DRAFT_W8=1 every call of up to 16 rows
                        runs on their int8 copies already; here the longer ones do too (prompts: the context's projection;
                        five or more conversations), and the BF16 weights go
  K31_EMBED_HOST=1      the embedding table (2.35 GB), the target's and the drafter's: to pinned host memory, where the GPU's
                        lookups read it in place over C2C (a step reads 5 - 40 rows of 14 KB)
  K31_HEAD_W8_ONLY=1    the BF16 vocabulary head (2.35 GB), with K31_HEAD_W8=1: calls of any number of rows take the int8 copy.
                        Not with the KLD harness, whose references need the BF16 one (they refuse)

bind() runs last in load_model, after every module that copies these weights or takes its half of them. A dropped weight
leaves a tensor of its shape and type that holds one number; whatever else would read it fails or gives nonsense, so the
two linear layers' apply (hook.py) and the head's halves (vsplit.py) look at `_k31_w8_only` / Wh first."""
import mmap
import os
import sys

import torch

DRAFT, EMBED, HEAD = (os.environ.get(k, "0") == "1" for k in ("K31_DRAFT_W8_ONLY", "K31_EMBED_HOST", "K31_HEAD_W8_ONLY"))
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


def drop(layer) -> int:
    """The layer's weight gives its memory back. -> its bytes"""
    w = layer.weight
    n = w.numel() * w.element_size()
    w.data = torch.zeros((1,) * w.dim(), dtype=w.dtype, device=w.device).expand(w.shape)
    layer._k31_w8_only = True
    return n


def drop_draft(model) -> tuple:
    """The drafter's linears that have an int8 copy (hook._draft_w8). -> (how many, bytes)"""
    from . import w8i
    k = n = 0
    for sub in model.modules():
        w8 = getattr(sub, "_k31_w8d", None)
        if w8 is not None and isinstance(w8[0], w8i.I8W) and not getattr(sub, "_k31_w8_only", False):
            n += drop(sub)
            k += 1
    return k, n


def to_host(emb) -> int:
    """The embedding's table in pinned host memory, seen as a device tensor. -> its bytes"""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    w = emb.weight
    n = w.numel() * w.element_size()
    buf = mmap.mmap(-1, n)
    t = torch.frombuffer(buf, dtype=torch.uint8)
    if w.is_cuda and int(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), n, 0x3)) != 0:    # (first: a copy into pages that
        raise RuntimeError(f"K31_EMBED_HOST: could not pin {n / 1e9:.2f} GB")                 # are not pinned yet crawls)
    t.view(w.dtype).view(w.shape).copy_(w.data)
    if w.is_cuda:
        w.data = get_accelerator_view_from_cpu_tensor(t).view(w.dtype).view(w.shape)
    emb._k31_host = (buf, t)                                           # (both stay)
    return n


def _embedding(runner):
    m = runner.model
    lm = getattr(m, "language_model", m)
    return getattr(getattr(lm, "model", lm), "embed_tokens", None)


def drop_head(runner) -> tuple:
    """(bytes, "") or (0, the reason the BF16 head stays)."""
    from . import hook, w8i
    m = runner.model
    head = getattr(getattr(m, "language_model", m), "lm_head", None)
    w8 = getattr(head, "_k31_w8h", None)
    if head is None or head.weight is not hook.LM_HEAD[0]:
        return 0, "no head of the target's own"
    if not hook.HEAD_W8 or w8 is None or not isinstance(w8[0], w8i.I8W):
        return 0, "it needs K31_HEAD_W8=1, K31_DRAFT_W8_HEAD=1 and K31_W8I_DRAFT=1"
    vs = hook._VSPL[0]
    if vs is not None and vs.i8 is None:
        return 0, "the head's halves read it"
    hook.LM_HEAD[0] = None
    if vs is not None:
        vs.Wh = None
    return drop(head), ""


def bind(runner) -> None:
    def free():
        torch.cuda.empty_cache()
        return torch.cuda.mem_get_info()[0]

    f0 = f = free()
    what = []

    def note(name, text):
        nonlocal f
        g = free()
        what.append(f"{name}: {text}; {(g - f) / 2**30:.2f} GiB back")
        f = g

    spec = getattr(runner, "speculator", None)
    if DRAFT:
        model = getattr(spec, "model", None)
        k, n = drop_draft(model) if isinstance(model, torch.nn.Module) else (0, 0)
        note("K31_DRAFT_W8_ONLY", f"{k} BF16 linears of the drafter dropped ({n / 1e9:.2f} GB)" if k else
             "off (no int8 copies: it needs K31_DRAFT_W8=1, K31_DRAFT_W8_LAYERS=* and K31_W8I_DRAFT=1)")
    if EMBED:
        emb = _embedding(runner)
        own = getattr(getattr(getattr(spec, "model", None), "model", None), "embed_tokens", emb)
        if emb is None or emb.weight.dim() != 2:
            note("K31_EMBED_HOST", "off (no embedding table)")
        else:
            note("K31_EMBED_HOST", f"the embedding table {tuple(emb.weight.shape)} in host memory ({to_host(emb) / 1e9:.2f} GB"
                                   f"{', the drafter reads it there too' if own is emb else ''})")
    if HEAD:
        n, why = drop_head(runner)
        note("K31_HEAD_W8_ONLY", f"the BF16 head dropped ({n / 1e9:.2f} GB)" if n else f"off ({why})")
    for w in what:
        _LOG(w)
    _LOG(f"GPU memory free: {f0 / 2**30:.2f} -> {f / 2**30:.2f} GiB")
