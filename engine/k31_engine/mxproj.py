"""K31_MXPROJ=1 (docs/in-proj.md; with K31_LS_KDA_HEADS): the KDA input projection of a decode call for one station's
heads in a kernel of our own (csrc/mxproj.cu, built into engine/band/libmxproj.so) instead of the overlay of DeepGEMM's
FP8 x FP4 GEMM: the same weights (mxfp4dg.prepare's, padded to 49,408 rows), the same MXFP8 input (armx8.py's codes, or
mxfp4dg's quantizing kernel), the same columns of the output."""
import ctypes
import os
import sys

import torch

from . import mxfp4dg

ON = os.environ.get("K31_MXPROJ", "0") == "1"
PDL = os.environ.get("K31_PDL", "0") == "1"
LIB = os.environ.get("K31_MXPROJ_LIB", "/engine/band/libmxproj.so")
# K31_MXPROJ_LIGHT: the blocks of 128 columns the first 28 pairs of SMs have less than the others (up to 12): the KDA
# core's blocks are placed on those SMs, and load the states, while the others finish
LIGHT = int(os.environ.get("K31_MXPROJ_LIGHT", "0"))
NP, K = 49408, 7168
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"lib": None, "maps": {}, "scratch": {}, "n": 0}


class _Args(ctypes.Structure):
    """csrc/mxproj.cu Args, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "xs", "out", "part", "cnt", "stamps")] + \
               [(n, ctypes.c_longlong) for n in ("ldx", "xs_row", "ld")] + \
               [(n, ctypes.c_int) for n in ("T", "station", "light", "trig")]


class _HeadsArgs(ctypes.Structure):
    """csrc/mxproj.cu HeadsArgs (72 bytes): arbitrary (h0, nh) with 2 * nh + 1 <= NP."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "xs", "out", "stamps")] + \
               [(n, ctypes.c_longlong) for n in ("ldx", "xs_row", "ld")] + \
               [(n, ctypes.c_int) for n in ("T", "h0", "nh", "trig")]


assert ctypes.sizeof(_HeadsArgs) == 72, "mxproj.cu HeadsArgs is 72 bytes"


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        if so.mxproj_args_size() != ctypes.sizeof(_Args):
            raise RuntimeError(f"{LIB}: its arguments take {so.mxproj_args_size()} bytes, this module's "
                               f"{ctypes.sizeof(_Args)}: rebuild it (build.sh)")
        V, I = ctypes.c_void_p, ctypes.c_int
        so.mxproj_scratch.restype = ctypes.c_longlong
        so.mxproj_maps.argtypes = [V, V, V]
        so.mxproj_launch.argtypes = [V, V, V, I]
        if hasattr(so, "mxproj_launch_heads"):
            so.mxproj_heads_args_size.restype = I
            if so.mxproj_heads_args_size() != ctypes.sizeof(_HeadsArgs):
                raise RuntimeError(f"{LIB}: HeadsArgs takes {so.mxproj_heads_args_size()} bytes, this module's "
                                   f"{ctypes.sizeof(_HeadsArgs)}: rebuild it (build.sh)")
            so.mxproj_launch_heads.restype = I
            so.mxproj_launch_heads.argtypes = [V, V, V, I]
        if os.environ.get("K31_CARVEOUT", "0") == "1" and so.mxproj_carveout(100):
            raise RuntimeError(f"K31_CARVEOUT: {LIB} refused it")
        _S["lib"] = so
    return _S["lib"]


def scratch(dev):
    s = _S["scratch"].get(str(dev))
    if s is None:
        so = lib()
        s = _S["scratch"][str(dev)] = (torch.empty(so.mxproj_scratch(0) // 4, dtype=torch.float32, device=dev),
                                       torch.zeros(so.mxproj_scratch(1) // 4, dtype=torch.int32, device=dev))
    return s


def maps(q: torch.Tensor, sft: torch.Tensor) -> bytes:
    key = (q.data_ptr(), sft.data_ptr())
    m = _S["maps"].get(key)
    if m is None:
        if tuple(q.shape) != (NP, K // 2) or not q.is_contiguous() or tuple(sft.shape) != (NP, K // 128) or \
                sft.stride(0) != 1 or sft.stride(1) != NP or mxfp4dg.BLK:
            raise RuntimeError(f"K31_MXPROJ: weights {tuple(q.shape)}, scales {tuple(sft.shape)} of strides "
                               f"{tuple(sft.stride())}")
        b = ctypes.create_string_buffer(2 * 128)
        rc = lib().mxproj_maps(b, *key)
        if rc:
            raise RuntimeError(f"K31_MXPROJ: the tensor maps: error {rc}")
        m = _S["maps"][key] = b.raw
    return m


def linear(x: torch.Tensor, q: torch.Tensor, sft: torch.Tensor, N: int, heads, stamps=None, light=None) -> torch.Tensor:
    """KDA in_proj for up to 24 rows of x. heads: station int (0 or 1 for N = 2) or (h0, nh) tuple for any N = 2..8."""
    T = x.shape[0]
    if isinstance(heads, (tuple, list)):
        h0, nh = int(heads[0]), int(heads[1])
        use_legacy = nh == 48 and h0 in (0, 48)
        station = h0 // 48 if use_legacy else -1
    else:
        station = int(heads)
        if station not in (0, 1):
            raise ValueError(f"K31_MXPROJ: scalar station={station} is only valid for N=2; pass (h0, nh) for N>2")
        h0, nh = station * 48, 48
        use_legacy = True
    # the legacy station kernel's input as 1.7 quantized it (heads_rows: the by-heads row count, which armx8's early
    # quantization also uses); the N-way heads kernel's for T rows
    c, s = mxfp4dg.quant(x.contiguous(), mxfp4dg.heads_rows(T, station) if use_legacy else T)
    out = torch.empty((T, NP), dtype=torch.bfloat16, device=x.device)
    m = ctypes.create_string_buffer(maps(q, sft), 2 * 128)
    so = lib()
    st = torch.cuda.current_stream().cuda_stream
    if use_legacy:
        part, cnt = scratch(x.device)
        a = _Args(c.data_ptr(), s.data_ptr(), out.data_ptr(), part.data_ptr(), cnt.data_ptr(), stamps, c.stride(0),
                  s.stride(1), NP, T, station, LIGHT if light is None else light, 1)
        rc = so.mxproj_launch(st, ctypes.addressof(a), m, int(PDL))
    else:
        if not hasattr(so, "mxproj_launch_heads"):
            raise RuntimeError(f"{LIB} lacks mxproj_launch_heads for heads=({h0}, {nh}): rebuild it (build.sh)")
        a = _HeadsArgs(c.data_ptr(), s.data_ptr(), out.data_ptr(), stamps, c.stride(0), s.stride(1), NP, T, h0, nh, 1)
        rc = so.mxproj_launch_heads(st, ctypes.addressof(a), m, int(PDL))
    if rc:
        raise RuntimeError(f"K31_MXPROJ: launch failed ({rc}; heads=({h0}, {nh}))")
    _S["n"] += 1
    return out[:, :N]
