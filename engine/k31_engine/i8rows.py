"""K31_I8_WIDE: the int8 decode GEMV with long rows on one block per SM (csrc/i8rows.cu, built into
engine/band/libi8rows.so): o_proj's 7,168 x 12,288 weight streamed through shared memory, 192 KB of it before the
input rows exist (programmatic dependent launch). With K31_KDA_CORE=1: the KDA layers' o_proj behind the core.

  K31_I8_WIDE=7168x12288[,NxK]   the weight shapes that take it (calls of 1-24 rows); unset: none, w8i's GEMV as before

The same codes and scales as w8i.I8W's (nothing is repacked); a row's sum runs in another, fixed order than dense_i8's,
so a few outputs differ from it in their last BF16 step."""
import ctypes
import os

import torch

SHAPES = {s.strip() for s in os.environ.get("K31_I8_WIDE", "").split(",") if s.strip()}
LIB = os.environ.get("K31_I8_WIDE_LIB", "/engine/band/libi8rows.so")
PDL = os.environ.get("K31_I8_PDL", "0") == "1"
MAXT = 24
LAG = int(os.environ.get("K31_I8_LAG", "1"))       # i8rows.cu Args.lag
_S: dict = {"lib": None}


class _Args(ctypes.Structure):
    """csrc/i8rows.cu Args, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("scale", "x0", "x1", "y", "trailer", "seq_ctr", "plan")] + \
               [("tag", ctypes.c_ulonglong), ("timeout_ns", ctypes.c_longlong), ("status", ctypes.c_void_p),
                ("stamps", ctypes.c_void_p)] + \
               [("rstamp", ctypes.c_void_p)] + [(n, ctypes.c_int) for n in ("ldx0", "ldx1", "xg", "T", "N", "K", "first",
                                           "f16", "tg")] + \
               [("stamp_mask", ctypes.c_uint), ("lag", ctypes.c_int)]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        so.i8rows_args_size.restype = ctypes.c_int
        if so.i8rows_args_size() != ctypes.sizeof(_Args):
            raise RuntimeError(f"{LIB}: its arguments take {so.i8rows_args_size()} bytes, this module's "
                               f"{ctypes.sizeof(_Args)}: rebuild it (build.sh)")
        so.i8rows_fits.restype = ctypes.c_bool
        so.i8rows_fits.argtypes = [ctypes.c_int] * 3
        so.i8rows_map.restype = ctypes.c_int
        so.i8rows_map.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        so.i8rows_launch.restype = ctypes.c_int
        so.i8rows_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        if os.environ.get("K31_CARVEOUT", "0") == "1" and so.i8rows_carveout(100):
            raise RuntimeError(f"K31_CARVEOUT: {LIB} refused it")
        _S["lib"] = so
    return _S["lib"]


class Wide:
    """One int8 weight: w8i.quantize's packed codes q (spw 4) and row scales s."""

    def __init__(self, q: torch.Tensor, s: torch.Tensor, N: int, K: int):
        self.q, self.s, self.N, self.K = q, s, N, K
        raw = (ctypes.c_char * 192)()
        base = ctypes.addressof(raw)
        self._raw, self._tm = raw, base + (-base % 64)
        rc = lib().i8rows_map(self._tm, q.data_ptr(), N, K)
        if rc:
            raise RuntimeError(f"K31_I8_WIDE: the weight's tensor map failed ({rc})")
        self.fits = {T: bool(lib().i8rows_fits(T, N, K)) for T in range(1, MAXT + 1)}

    def raw(self, x0, x1, y, first=0, stream=None, pdl=None, peer=None) -> int:
        """y [T, N] BF16 from the rows' halves x0, x1 ([T, K / 2] BF16 each, rows any distance apart); half `first` is
        used first. peer: the other half comes from the other station (a dict of Args' trailer fields, and of "xg" and
        "f16" where both halves' rows lie by 1,024 columns and are F16)."""
        T = x0.shape[0]
        ld = [x.stride(0) if T > 1 else x.shape[1] for x in (x0, x1)]
        return self.raw_at(x0.data_ptr(), x1.data_ptr(), ld, T, y.data_ptr(), first, stream, pdl, peer)

    def raw_at(self, x0: int, x1: int, ld, T: int, y: int, first=0, stream=None, pdl=None, peer=None) -> int:
        """raw() on addresses (ld: elements between rows, one number or (x0's, x1's))."""
        a = _Args()
        a.scale, a.x0, a.x1, a.y = self.s.data_ptr(), x0, x1, y
        a.ldx0, a.ldx1 = ld if isinstance(ld, (list, tuple)) else (ld, ld)
        a.T, a.N, a.K, a.first, a.lag, a.xg = T, self.N, self.K, first, LAG, 1024
        for k, v in (peer or {}).items():
            setattr(a, k, v)
        return lib().i8rows_launch(stream, ctypes.byref(a), self._tm, int(PDL if pdl is None else pdl))

    def __call__(self, x: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
        """y [T, N] BF16 = x [T, K] BF16 @ W^T."""
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        if out is None:
            out = torch.empty((x.shape[0], self.N), dtype=torch.bfloat16, device=x.device)
        h = self.K // 2
        rc = self.raw(x[:, :h], x[:, h:], out, stream=torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"K31_I8_WIDE: launch failed ({rc})")
        return out

    def takes(self, x: torch.Tensor) -> bool:
        return x.dim() == 2 and x.shape[1] == self.K and self.fits.get(x.shape[0], False) and x.stride(1) == 1


def wanted(N: int, K: int) -> bool:
    return f"{N}x{K}" in SHAPES


def of(linear) -> Wide:
    """The int8 linear `linear` (hook format w8i) as a Wide, made at its first use."""
    w = getattr(linear, "_k31_wide", None)
    if w is None:
        iw, n = linear._k31_i8
        w = linear._k31_wide = Wide(iw.q, iw.s, n, iw.K)
    return w
