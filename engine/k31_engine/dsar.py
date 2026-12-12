"""K31_DSA_CHAIN part R (docs/dsa-chain.md): the end of a DSA layer's decode attention in one kernel (csrc/dsar.cu,
built into engine/band/libdsar.so). FlashInfer's call launches its sparse attention, whose blocks each take a split of a
token's keys, and then a kernel that adds the splits up. Here its attention kernel runs alone (its launch is read back from
a captured graph of the call), and one kernel adds the splits, multiplies by W_UV and applies the gate."""
import ctypes
import os

import torch

LIB = os.environ.get("K31_DSAR_LIB", "/engine/band/libdsar.so")
PDL = os.environ.get("K31_PDL", "1") == "1"
# K31_DSA_VALUE_FORM=1: the value kernel in one block per head instead of four (by heads 48 of them), so that o_proj's
# blocks find most processors free. K31_DSA_VALUE_TRIG=1: o_proj may launch when the value kernel's blocks start
FORM = int(os.environ.get("K31_DSA_VALUE_FORM", "0"))
TRIG = int(os.environ.get("K31_DSA_VALUE_TRIG", "0"))
LOG2E = 1.4426950408889634
_S: dict = {"lib": None, "graphs": [], "pool": None}


class _Val(ctypes.Structure):
    """csrc/dsar.cu ValArgs, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("po", "ps", "valid", "uv", "g", "out", "bell", "ringst", "plan", "seq_ctr",
                                               "cnt", "status", "rstamp")] + \
               [(n, ctypes.c_ulonglong) for n in ("dst_base", "timeout_ns")] + \
               [(n, ctypes.c_longlong) for n in ("uv_head", "uv_v")] + \
               [(n, ctypes.c_uint) for n in ("src_off", "ring_k", "tag", "payload", "stamp_mask", "bell_stride")] + \
               [(n, ctypes.c_int) for n in ("out_g", "f16", "T", "splits", "h0", "nh", "tiles")] + [("scale", ctypes.c_float)] + \
               [(n, ctypes.c_int) for n in ("form", "trig")]


class Node:
    """The launch of FlashInfer's attention kernel for T tokens at fixed addresses."""

    def __init__(self, call, T: int, stream, scale: float, heads: int = 128):
        """call(): FlashInfer's attention of `heads` heads, on the current stream. scale: the softmax's (q . k x scale)."""
        if _S["pool"] is None:
            _S["pool"] = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.stream(stream):
            g.capture_begin(pool=_S["pool"], capture_error_mode="thread_local")
            try:
                call()
            finally:
                g.capture_end()
        _S["graphs"].append(g)                             # (the launch uses the graph's copy of the parameters)
        info = (ctypes.c_longlong * 16)()
        self.node = lib().dsar_node(ctypes.c_void_p(g.raw_cuda_graph()), info)
        v = list(info)
        if not self.node:
            raise RuntimeError(f"part R: FlashInfer's launch not found in its graph: {v}")
        self.po, self.ps, self.valid, scale_at, batch, self.splits, nq = v[1:8]
        self.grid, self.T, self.tiles = tuple(v[8:11]), T, heads // 64
        if batch != T or nq != heads or not 1 <= self.splits <= 8 or self.grid != (self.splits, self.tiles, T):
            raise RuntimeError(f"part R: not the launch expected: {v}")
        if scale_at:
            raise RuntimeError("part R: FlashInfer's softmax scale is on the GPU")
        self.scale = scale * LOG2E

    def __str__(self):
        return f"{self.grid} blocks, {self.splits} splits"

    def attention(self) -> None:
        rc = lib().dsar_attention(torch.cuda.current_stream().cuda_stream, self.node)
        if rc:
            raise RuntimeError(f"K31_DSA_CHAIN: FlashInfer's attention kernel did not launch ({rc})")

    def value(self, w_uv, g, h0: int = 0, nh: int = 96, out: int = 0, message: dict = None):
        """The gated values of the heads h0 .. h0 + nh - 1, BF16 [T, nh * 128]: the splits' sum x W_UV x sigmoid(g), g
        [T, nh * 128]. out: an address to write them at, and message: the fields of kdacore.cu's arguments that make the
        kernel lay them out and send them as the KDA layers' rows (lockstep.kda_send); else a new tensor."""
        T, y = self.T, None
        assert g.dtype == torch.bfloat16 and tuple(g.shape) == (T, nh * 128) and g.is_contiguous()
        if not out:
            y = torch.empty((T, nh * 128), dtype=torch.bfloat16, device=g.device)
            out = y.data_ptr()
        a = _Val(po=self.po, ps=self.ps, valid=self.valid, uv=w_uv.data_ptr(), g=g.data_ptr(), out=out,
                 uv_head=w_uv.stride(0), uv_v=w_uv.stride(2), T=T, splits=self.splits, h0=h0, nh=nh, tiles=self.tiles,
                 scale=self.scale, form=FORM, trig=TRIG, **(message or {}))
        rc = lib().dsar_value(torch.cuda.current_stream().cuda_stream, ctypes.byref(a), int(PDL))
        if rc:
            raise RuntimeError(f"K31_DSA_CHAIN: k_dsa_value failed ({rc})")
        return y


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        so.dsar_val_size.restype = ctypes.c_int
        if so.dsar_val_size() != ctypes.sizeof(_Val):
            raise RuntimeError(f"{LIB}: ValArgs takes {so.dsar_val_size()} bytes there, {ctypes.sizeof(_Val)} here: rebuild "
                               f"it (build.sh)")
        so.dsar_node.restype, so.dsar_node.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]
        so.dsar_attention.restype, so.dsar_attention.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]
        so.dsar_value.restype, so.dsar_value.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        if os.environ.get("K31_CARVEOUT", "0") == "1" and so.dsar_carveout(100):     # (band.py)
            raise RuntimeError(f"K31_CARVEOUT: {LIB} refused it")
        _S["lib"] = so
    return _S["lib"]
