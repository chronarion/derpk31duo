"""K31_DSA_CHAIN part W (docs/dsa-chain.md 10): the int8 GEMV at the start of a DSA layer (csrc/i8one.cu, built into
engine/band/libi8one.so), for qkv_a's rows (with the index keys') and a station's half of g_proj's. The same codes and
scales as w8i.I8W's (nothing is repacked); a row's sum runs in another, fixed order than dense_i8's, so a few outputs
differ from it in their last BF16 step. Up to 8 rows a launch; more rows take a launch for every 8."""
import ctypes
import os

import torch

LIB = os.environ.get("K31_I8_ONE_LIB", "/engine/band/libi8one.so")
PDL = os.environ.get("K31_PDL", "1") == "1"
ROWS_FIRST, HALF_GATE, HALF_GATE_3, ROWS_SMALL = 0, 1, 2, 3            # i8one.cu's forms
STEP = 8
_S: dict = {"lib": None}


class _Args(ctypes.Structure):
    """csrc/i8one.cu Args, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("scale", "x", "y")] + \
               [(n, ctypes.c_int) for n in ("ldx", "ldy", "T", "N", "K", "trig")]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        so.i8one_args_size.restype = ctypes.c_int
        if so.i8one_args_size() != ctypes.sizeof(_Args):
            raise RuntimeError(f"{LIB}: its arguments take {so.i8one_args_size()} bytes, this module's "
                               f"{ctypes.sizeof(_Args)}: rebuild it (build.sh)")
        so.i8one_map.restype, so.i8one_map.argtypes = ctypes.c_int, [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3
        so.i8one_launch.restype = ctypes.c_int
        so.i8one_launch.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
        if os.environ.get("K31_CARVEOUT", "0") == "1" and so.i8one_carveout(100):
            raise RuntimeError(f"K31_CARVEOUT: {LIB} refused it")
        _S["lib"] = so
    return _S["lib"]


class One:
    """One int8 weight (w8i.I8W with spw 4) in one of the kernel's forms."""

    def __init__(self, w, form: int):
        if w.spw != 4 or w.N % 64 or w.q.data_ptr() % 16:
            raise RuntimeError(f"i8one: a weight of {w.N} x {w.K}, spw {w.spw}")
        self.w, self.form, self.N, self.K = w, form, w.N, w.K
        raw = (ctypes.c_char * 192)()
        base = ctypes.addressof(raw)
        self._raw, self._tm = raw, base + (-base % 64)
        rc = lib().i8one_map(self._tm, w.q.data_ptr(), self.N, self.K, lib().i8one_bk(form))
        if rc:
            raise RuntimeError(f"i8one: the weight's tensor map failed ({rc})")

    def __call__(self, x: torch.Tensor, out: torch.Tensor = None, trig: int = 0) -> torch.Tensor:
        """y [T, N] BF16 = x [T, K] BF16 @ W^T; trig: i8one.cu Args.trig."""
        T = x.shape[0]
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == self.K and x.stride(1) == 1
        if out is None:
            out = torch.empty((T, self.N), dtype=torch.bfloat16, device=x.device)
        ldx, ldy = (x.stride(0), out.stride(0)) if T > 1 else (self.K, self.N)
        s = torch.cuda.current_stream().cuda_stream
        for r in range(0, T, STEP):
            a = _Args(self.w.s.data_ptr(), x.data_ptr() + 2 * r * ldx, out.data_ptr() + 2 * r * ldy, ldx, ldy,
                      min(STEP, T - r), self.N, self.K, trig)
            rc = lib().i8one_launch(s, ctypes.byref(a), self._tm, self.form, int(PDL))
            if rc:
                raise RuntimeError(f"i8one: launch failed ({rc})")
        return out
