"""K31_DSA_CHAIN part S (docs/dsa-chain.md 11): the DSA indexer's top-k in one kernel of fewer steps (csrc/dsas.cu, built
into engine/band/libdsas.so) behind vLLM's scorer: vLLM's rows of the MLA cache, value for value."""
import ctypes
import os

import torch

LIB = os.environ.get("K31_DSAS_LIB", "/engine/band/libdsas.so")
PDL = os.environ.get("K31_PDL", "1") == "1"
WARPS = int(os.environ.get("K31_DSA_SELECT_WARPS", "32"))              # 32, or 16: a block's warps
PRIO = int(os.environ.get("K31_DSA_SELECT_PRIO", "0"))                 # -1: its blocks before other kernels'
_S: dict = {"lib": None}


class _Sel(ctypes.Structure):
    """csrc/dsas.cu SelArgs, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("logits", "tops", "ends", "table", "out", "valid")] + \
               [(n, ctypes.c_int) for n in ("pitch", "block_rows", "rows", "q", "topk", "shift")]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        so.dsas_sel_size.restype = ctypes.c_int
        if so.dsas_sel_size() != ctypes.sizeof(_Sel):
            raise RuntimeError(f"{LIB}: SelArgs takes {so.dsas_sel_size()} bytes there, {ctypes.sizeof(_Sel)} here: rebuild "
                               f"it (build.sh)")
        so.dsas_select.restype = ctypes.c_int
        so.dsas_select.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 3
        if os.environ.get("K31_CARVEOUT", "0") == "1" and so.dsas_carveout(100):
            raise RuntimeError(f"K31_CARVEOUT: {LIB} refused it")
        _S["lib"] = so
    return _S["lib"]


def select(logits, tops, ends, table, block_rows: int, page: int, q: int, out, valid) -> None:
    """The topk = out.shape[1] largest of each row's logits. logits, tops: the scorer's; ends: int32 [rows], the rows' keys;
    table: int32 [requests, pages], the MLA cache's block ids (pages of `page` tokens, `block_rows` cache rows apart); out:
    int32 [rows, topk]; valid: int32 [rows]."""
    rows, topk = out.shape
    assert all(t.dtype == torch.int32 for t in (ends, table, out, valid)) and page & (page - 1) == 0
    assert out.stride(0) == topk and ends.numel() == rows and table.shape[0] * q == rows and table.stride(1) == 1
    a = _Sel(logits.data_ptr(), tops.data_ptr(), ends.data_ptr(), table.data_ptr(), out.data_ptr(), valid.data_ptr(),
             table.stride(0), block_rows, rows, q, topk, page.bit_length() - 1)
    rc = lib().dsas_select(torch.cuda.current_stream().cuda_stream, ctypes.byref(a), WARPS, int(PDL), PRIO)
    if rc:
        raise RuntimeError(f"K31_DSA_CHAIN: the top-k's launch failed ({rc})")
