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
MAX_RANKS = 8
LAG = int(os.environ.get("K31_I8_LAG", "1"))       # i8rows.cu Args.lag
NOFENCE = 1 if os.environ.get("K31_LS_RECV_NOFENCE", "0") == "1" else 0   # Args.nofence (round 12; off)
_S: dict = {"lib": None, "part": {}}


class _Args(ctypes.Structure):
    """csrc/i8rows.cu Args, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("scale", "x0", "x1", "y", "trailer", "seq_ctr", "plan")] + \
               [("tag", ctypes.c_ulonglong), ("timeout_ns", ctypes.c_longlong), ("status", ctypes.c_void_p),
                ("stamps", ctypes.c_void_p)] + \
               [("rstamp", ctypes.c_void_p)] + [(n, ctypes.c_int) for n in ("ldx0", "ldx1", "xg", "T", "N", "K", "first",
                                           "f16", "tg")] + \
               [("stamp_mask", ctypes.c_uint), ("lag", ctypes.c_int), ("nofence", ctypes.c_int)]


class _ArgsN(ctypes.Structure):
    """csrc/i8rows.cu ArgsN (344 bytes): multi-peer N = 2..8 KDA/DSA o_proj GEMV."""
    _fields_ = [("scale", ctypes.c_void_p), ("xs", ctypes.c_void_p * MAX_RANKS),
                ("trailers", ctypes.c_void_p * MAX_RANKS), ("y", ctypes.c_void_p), ("part", ctypes.c_void_p),
                ("seq_ctr", ctypes.c_void_p), ("plan", ctypes.c_void_p), ("status", ctypes.c_void_p),
                ("stamps", ctypes.c_void_p), ("rstamp", ctypes.c_void_p), ("tag", ctypes.c_ulonglong),
                ("timeout_ns", ctypes.c_longlong), ("rb0", ctypes.c_int * MAX_RANKS),
                ("nrb", ctypes.c_int * MAX_RANKS), ("ldx", ctypes.c_int * MAX_RANKS),
                ("xg", ctypes.c_int), ("tg", ctypes.c_int), ("T", ctypes.c_int), ("N", ctypes.c_int),
                ("K", ctypes.c_int), ("n_ranks", ctypes.c_int), ("me", ctypes.c_int), ("f16", ctypes.c_int),
                ("stamp_mask", ctypes.c_uint), ("lag", ctypes.c_int)]


assert ctypes.sizeof(_ArgsN) == 344, "i8rows.cu ArgsN is 344 bytes"


def args_n_size() -> int:
    return ctypes.sizeof(_ArgsN)


def _part_scratch(dev, N: int, n_ranks: int) -> torch.Tensor:
    """Per-device cached float32 partial-sum scratch [blocks, n_ranks, MAXG=3, NS=3, FR=128] for k_i8_rows_n."""
    key = (str(dev), int(N), int(n_ranks))
    buf = _S["part"].get(key)
    if buf is None:
        blocks = (int(N) // 16 + 2) // 3
        buf = _S["part"][key] = torch.empty((blocks, int(n_ranks), 3, 3, 128), dtype=torch.float32, device=dev)
    return buf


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
        if hasattr(so, "i8rows_launch_n"):
            so.i8rows_args_n_size.restype = ctypes.c_int
            if so.i8rows_args_n_size() != ctypes.sizeof(_ArgsN):
                raise RuntimeError(f"{LIB}: ArgsN takes {so.i8rows_args_n_size()} bytes there, "
                                   f"{ctypes.sizeof(_ArgsN)} here: rebuild it (build.sh)")
            so.i8rows_fits_n.restype = ctypes.c_bool
            so.i8rows_fits_n.argtypes = [ctypes.c_int] * 4
            so.i8rows_launch_n.restype = ctypes.c_int
            so.i8rows_launch_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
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
        a.T, a.N, a.K, a.first, a.lag, a.xg, a.nofence = T, self.N, self.K, first, LAG, 1024, NOFENCE
        for k, v in (peer or {}).items():
            setattr(a, k, v)
        return lib().i8rows_launch(stream, ctypes.byref(a), self._tm, int(PDL if pdl is None else pdl))

    def linear_n(self, xs: list, trailers: list, rb0: list, nrb: list, ldx: list, T: int, y: int, n_ranks: int,
                 me: int, stream=None, pdl=None, meta=None) -> int:
        """Multi-peer N-way o_proj (N = 2..8): xs, trailers, rb0, nrb, ldx are global-rank-ordered lists of length n_ranks."""
        so = lib()
        if not hasattr(so, "i8rows_launch_n"):
            raise RuntimeError(f"{LIB} lacks i8rows_launch_n: rebuild it (build.sh)")
        nr, me = int(n_ranks), int(me)
        if not 2 <= nr <= MAX_RANKS or not 0 <= me < nr:
            raise ValueError(f"i8rows.linear_n: invalid n_ranks={nr}, me={me}")
        if not (len(xs) == len(trailers) == len(rb0) == len(nrb) == len(ldx) == nr):
            raise ValueError(f"i8rows.linear_n: expected length-{nr} lists")
        part = _part_scratch(self.q.device, self.N, nr)
        a = _ArgsN()
        a.scale = self.s.data_ptr()
        a.xs = (ctypes.c_void_p * MAX_RANKS)(*[int(x) for x in xs])
        a.trailers = (ctypes.c_void_p * MAX_RANKS)(*[int(t) if t else 0 for t in trailers])
        a.y = int(y)
        a.part = part.data_ptr()
        a.rb0 = (ctypes.c_int * MAX_RANKS)(*[int(v) for v in rb0])
        a.nrb = (ctypes.c_int * MAX_RANKS)(*[int(v) for v in nrb])
        a.ldx = (ctypes.c_int * MAX_RANKS)(*[int(v) for v in ldx])
        a.xg, a.tg, a.T, a.N, a.K, a.n_ranks, a.me, a.lag = 1024, 0, int(T), self.N, self.K, nr, me, LAG
        for k, v in (meta or {}).items():
            setattr(a, k, v)
        return so.i8rows_launch_n(stream, ctypes.byref(a), self._tm, int(PDL if pdl is None else pdl))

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


def linear_n(w: Wide, xs: list, trailers: list, rb0: list, nrb: list, ldx: list, T: int, y: int, n_ranks: int,
             me: int, stream=None, pdl=None, meta=None) -> int:
    """Module-level wrapper for Wide.linear_n."""
    return w.linear_n(xs, trailers, rb0, nrb, ldx, T, y, n_ranks, me, stream, pdl, meta)


def of(linear) -> Wide:
    """The int8 linear `linear` (hook format w8i) as a Wide, made at its first use."""
    w = getattr(linear, "_k31_wide", None)
    if w is None:
        iw, n = linear._k31_i8
        w = linear._k31_wide = Wide(iw.q, iw.s, n, iw.K)
    return w
