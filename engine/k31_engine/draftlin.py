"""K31_DRAFT_LIN=1 (docs/draft-lin.md): the drafter's layers with its four int8 GEMVs on csrc/draftlin.cu: wide kernels
(one block per SM, the weights by tensor copies) that norm or gate their own input and add their output to the residual
stream, so a layer's two add-and-norms and its activation are no kernels of their own any more. The same packed int8
weights (w8i.I8W) as before; the q / k norms, the rotation, the cache write and the attention stay vLLM's.

Calls of up to 8 rows on the drafter it was written for (Qwen3 DFlash / DSpark layers with int8 linears); anything else runs
the model's own forward. The results differ from it in their last bits (they decide only what is proposed) and are the same
on both stations of the lockstep."""
import ctypes
import os
import sys
import types

import torch

ON = os.environ.get("K31_DRAFT_LIN", "0") == "1"
LIB = os.environ.get("K31_DRAFT_LIN_LIB", "/engine/band/libdraftlin.so")
PDL = os.environ.get("K31_DRAFT_LIN_PDL", "1") == "1"
MAXT = 8                                         # rows
PLAIN, NORM, GLU = 0, 1, 2                       # what a GEMV's x is made of
PUT, ADD = 0, 1                                  # where its y goes
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"lib": None}


class _Args(ctypes.Structure):
    """csrc/draftlin.cu Args."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("scale", "x", "xw", "ssq", "y", "ssq_out")] + \
               [("ldx", ctypes.c_longlong), ("ldy", ctypes.c_longlong), ("eps", ctypes.c_float)] + \
               [(n, ctypes.c_int) for n in ("T", "N", "K", "nssq")]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        if so.draftlin_sizes(0) != ctypes.sizeof(_Args) or so.draftlin_sizes(1) != MAXT:
            raise RuntimeError(f"{LIB}: its arguments differ from this module's: rebuild it (build.sh)")
        so.draftlin_map.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        so.draftlin_launch.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
        _S["lib"] = so
    return _S["lib"]


class Lin:
    """One int8 weight (w8i.I8W, SPW 4) on the wide kernels."""

    def __init__(self, iw):
        self.iw, (self.N, self.K) = iw, iw.shape
        so = lib()
        self.blocks = so.draftlin_blocks(self.N, self.K)
        if iw.spw != 4 or not self.blocks:
            raise ValueError(f"K31_DRAFT_LIN: no kernel for {self.N} x {self.K}, strips {iw.spw}")
        self._raw = (ctypes.c_char * 192)()
        base = ctypes.addressof(self._raw)
        self._map = base + (-base % 64)
        rc = so.draftlin_map(self._map, iw.q.data_ptr(), self.N, self.K)
        if rc:
            raise RuntimeError(f"K31_DRAFT_LIN: the weight's tensor map failed ({rc})")

    def __call__(self, x, y, norm=None, glu=False, add=None, pdl=None) -> None:
        """y [T, N] BF16 = x [T, K] BF16 @ W^T. norm = (weight [K] BF16, eps, sums of squares [parts, 8]): x is h w / rms(h);
        glu: x is silu(g) u, its rows [g | u] of 2 K. add: y += it, y's sums of squares into `add` [blocks, 8]."""
        a = _Args(scale=self.iw.s.data_ptr(), x=x.data_ptr(), y=y.data_ptr(), ldx=x.stride(0) if x.shape[0] > 1 else 0,
                  ldy=y.stride(0) if y.shape[0] > 1 else 0, T=x.shape[0], N=self.N, K=self.K)
        if norm is not None:
            w, a.eps, ssq = norm
            a.xw, a.ssq, a.nssq = w.data_ptr(), ssq.data_ptr(), ssq.shape[0]
        if add is not None:
            a.ssq_out = add.data_ptr()
        rc = lib().draftlin_launch(torch.cuda.current_stream().cuda_stream, ctypes.byref(a), self._map,
                                   GLU if glu else NORM if norm is not None else PLAIN, PUT if add is None else ADD,
                                   int(PDL if pdl is None else pdl))
        if rc:
            raise RuntimeError(f"K31_DRAFT_LIN: {self.N} x {self.K}, {x.shape[0]} rows: launch failed ({rc})")

    def sums(self, dev):
        """The sums of squares one launch leaves with `add`."""
        return torch.empty((self.blocks, MAXT), dtype=torch.float32, device=dev)


class Layer:
    """A decoder layer's four linears and norm weights."""

    def __init__(self, qkv, o, gu, dn, in_norm, post_norm, eps: float):
        self.qkv, self.o, self.gu, self.dn = (Lin(w) for w in (qkv, o, gu, dn))
        self.in_norm, self.post_norm, self.eps = in_norm, post_norm, eps


def run(layers, h, first_norm, attend):
    """The layers over h [T, d] BF16 (overwritten): (the last layer's MLP output, h up to it). first_norm(h): the first
    layer's normed input; attend(i, qkv): layer i's attention output [T, q size] from its q, k, v."""
    T, dev, ssq = h.shape[0], h.device, None
    new = lambda n: torch.empty((T, n), dtype=torch.bfloat16, device=dev)      # noqa: E731
    for i, x in enumerate(layers):
        qkv = new(x.qkv.N)
        if i == 0:
            x.qkv(first_norm(h), qkv)
        else:
            x.qkv(h, qkv, norm=(x.in_norm, x.eps, ssq))
        a, s = attend(i, qkv), x.o.sums(dev)
        x.o(a, h, add=s)
        gu = new(x.gu.N)
        x.gu(h, gu, norm=(x.post_norm, x.eps, s))
        if i == len(layers) - 1:
            y = new(x.dn.N)
            x.dn(gu, y, glu=True)
            return y, h
        ssq = x.dn.sums(dev)
        x.dn(gu, h, glu=True, add=ssq)


def _int8(sub):
    w = getattr(sub, "_k31_w8d", None)
    return None if w is None or type(w[0]).__name__ != "I8W" or getattr(sub, "bias", None) is not None else w[0]


def why_not(m) -> str:
    """'' when the drafter's model m is the kind these kernels serve, else the reason."""
    if not os.path.exists(LIB):
        return f"{LIB} is missing (build.sh)"
    for x in m.layers:
        if type(x).__name__ != "DFlashQwen3DecoderLayer" or type(x.self_attn).__name__ != "DFlashQwen3Attention":
            return f"layers of {type(x).__name__}"
        if getattr(x.self_attn, "v_scale", None) is not None:
            return "scaled values"
        subs = {"qkv": x.self_attn.qkv_proj, "o": x.self_attn.o_proj, "gate_up": x.mlp.gate_up_proj,
                "down": x.mlp.down_proj}
        for name, s in subs.items():
            iw = _int8(s)
            if iw is None:
                return f"{name} is not an int8 weight without a bias"
            if iw.spw != 4 or not lib().draftlin_blocks(*iw.shape):
                return f"{name} of shape {iw.shape}"
        if type(x.mlp.act_fn).__name__ not in ("SiluAndMul", "Act"):
            return f"the activation {type(x.mlp.act_fn).__name__}"
        for n in (x.input_layernorm, x.post_attention_layernorm):
            if type(n).__name__ != "RMSNorm" or n.weight.dtype != torch.bfloat16:
                return "another norm"
    return ""


def bind(runner) -> None:
    """runner.load_model, after the drafter's int8 copies and K31_DRAFT_QKFUSE, before any graph capture."""
    if not ON:
        return
    m = getattr(getattr(getattr(runner, "speculator", None), "model", None), "model", None)
    if m is None or not hasattr(m, "layers"):
        _LOG("K31_DRAFT_LIN: off (no drafter with layers)")
        return
    why = why_not(m)
    if why:
        _LOG(f"K31_DRAFT_LIN: off ({why}): vLLM's layers")
        return
    from . import draftattn
    layers = [Layer(*(_int8(s) for s in (x.self_attn.qkv_proj, x.self_attn.o_proj, x.mlp.gate_up_proj, x.mlp.down_proj)),
                    x.input_layernorm.weight, x.post_attention_layernorm.weight, x.input_layernorm.variance_epsilon)
              for x in m.layers]
    fused = draftattn.QKFUSE and not any(draftattn.why_not(x.self_attn) for x in m.layers)
    orig = m.forward

    def attend(i, qkv, positions):
        at = m.layers[i].self_attn
        if fused:
            from vllm.model_executor.layers.attention.attention import get_attention_context
            _, al, kv_cache, slots = get_attention_context(at.attn.layer_name)
            if slots is not None and kv_cache.numel() and kv_cache.dim() == 4:
                q, _, _ = draftattn.qk(at, qkv, positions, kv_cache, slots, al.kv_cache_dtype, al._k_scale, al._v_scale)
                return at.attn(q, None, None)
        q, k, v = qkv.split([at.q_size, at.kv_size, at.kv_size], dim=-1)
        hd = at.head_dim
        qs, ks = q.shape, k.shape
        q = at.q_norm(q.view(*qs[:-1], qs[-1] // hd, hd)).view(qs)
        k = at.k_norm(k.view(*ks[:-1], ks[-1] // hd, hd)).view(ks)
        q, k = at.rotary_emb(positions, q, k)
        return at.attn(q, k, v)

    def forward(self, input_ids, positions, input_embeds=None):
        e = input_embeds if input_embeds is not None else self.embed_input_ids(input_ids)
        if e.dim() != 2 or not 1 <= e.shape[0] <= MAXT or e.dtype != torch.bfloat16:
            return orig(input_ids, positions, e)
        h = e.clone() if input_embeds is not None or not e.is_contiguous() else e
        y, h = run(layers, h, self.layers[0].input_layernorm, lambda i, qkv: attend(i, qkv, positions))
        out, _ = self.norm(y, h)
        return out
    m.forward = types.MethodType(forward, m)
    _LOG(f"K31_DRAFT_LIN: the drafter's {len(layers)} layers on wide int8 GEMVs with their norms, activation and adds inside "
         f"({', '.join(f'{x.N} x {x.K}: {x.blocks} blocks' for x in (layers[0].qkv, layers[0].o, layers[0].gu, layers[0].dn))}; "
         f"{'the fused' if fused else 'vLLM'} q / k path)")
