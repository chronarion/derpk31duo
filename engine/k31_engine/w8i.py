"""Decode-size dense GEMMs on Hecate's int8 GEMV (engine/csrc/k31i8: dense_i8.cu, BF16 x converted to f16 pairs on
load, BF16 / float32 y): K31_DENSE_FMT ...:w8i.

Weights: int8 codes (code - 128) with one float32 scale per output row, from the BF16 checkpoint weight, the clip per
row chosen from {1.0, 0.95, 0.9, 0.85, 0.8} x the row's absmax by squared error (light-tailed rows keep absmax,
heavy-tailed ones trade their outliers for finer steps), packed in the kernel's mma fragment order (Hecate's
to_i8_copy). The kernel takes 1-8 rows; since 1.4 a launch takes up to K31_I8_ROWS (default 32) rows as tiles of 8
(dense_i8_rows), so a decode step with several requests in flight reads each weight once instead of once per 8 rows,
and every row's result is bit for bit what the 8-row launches gave (the same K slices, cluster size and sums; tested
in tests/test_i8_rows.py). K31_I8_ROWS=8: one launch per 8 rows, as in 1.0-1.3. Longer eager calls (prompt chunks)
take one GEMM (K31_I8_BIG_M, below).
Quiet-GPU timing (tests/bench_i8.py, 4 rows, fp16 build): 12288 x 7168 18.7 us, 7168 x 12288 19.7, 7168 x 3584 9.2,
3584 x 7168 9.3, 2112 x 7168 7.4, the 163840 x 7168 head 199 us (5.9 TB/s).
"""
import ctypes
import importlib.util
import os

import torch

from . import flags, i8tc, pgraphs

_LIB: dict = {}
CLIPS = (1.0, 0.95, 0.9, 0.85, 0.8)
# K31_I8_ROWS: the most rows one GEMV launch takes (8 .. 32; 8 = 1.0-1.3's one launch per 8 rows); K31_I8_PDX=2: every
# call on the multi-row kernel with a weight ring twice as deep (more bytes in flight per warp; a timing knob, the same
# bits)
ROWS = max(8, min(32, int(os.environ.get("K31_I8_ROWS", "32") or 32)))
# K31_I8_ROWS_SKIP=NxK,...: weight shapes that keep one launch per 8 rows (where the multi-row launch measured slower)
ROWS_SKIP = {s.strip() for s in os.environ.get("K31_I8_ROWS_SKIP", "").split(",") if s.strip()}
PDX = 2 if os.environ.get("K31_I8_PDX", "1") == "2" else 1
# K31_I8_V2="NxK=W,C/...": the calls of 1-8 rows of these shapes on duo/shi8.cu's kernel instead of dense_i8_cl: x in
# shared memory, W warps per block (8 or 16), C blocks per 64-row group, the same deterministic cluster sums over another
# split of K (so other bits in the last place). Lockstep windows only as built (/duo/libshi8.so); bench_i8v2.py's shapes
V2: dict = {}
for _item in [v for v in os.environ.get("K31_I8_V2", "").split("/") if v]:
    _shape, _, _cfg = _item.partition("=")
    V2[tuple(int(v) for v in _shape.strip().split("x"))] = tuple(int(v) for v in _cfg.split(","))


# K31_I8_MANY=1 (docs/between-many.md, "Many rows"): decode calls of 9 - 40 rows through csrc/i8many.cu: dense_i8_rows' kernel on a
# grid that is on the GPU in one wave, launches of up to 24 rows. Another split of K for some shapes, so other bits in the last place
MANY = os.environ.get("K31_I8_MANY", "0") == "1"
# K31_I8_T=1 (the same doc): calls of 1 - 24 rows of the shapes form T has a grid for (N a multiple of 256, a block an SM for at least half
# the SMs) through it: weights and x by tensor copies into a ring in shared memory; other bits in the last place
T_ON = os.environ.get("K31_I8_T", "0") == "1"


def many_lib():
    if "many" not in _LIB:
        so = ctypes.CDLL(os.environ.get("K31_I8_MANY_LIB", "/engine/band/libi8many.so"))
        so.i8many_launch.restype, so.i8many_launch.argtypes = ctypes.c_int, [ctypes.c_void_p] * 5 + [ctypes.c_int] * 9
        so.i8many_launch_t.restype, so.i8many_launch_t.argtypes = ctypes.c_int, [ctypes.c_void_p] * 5 + [ctypes.c_int] * 8
        so.i8many_wmap.restype, so.i8many_wmap.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        so.i8many_grid_t.restype, so.i8many_grid_t.argtypes = ctypes.c_int, [ctypes.c_int] * 3
        _LIB["many"] = so
    return _LIB["many"]


def many(x: torch.Tensor, w: "I8W", y: torch.Tensor, acc: int = 0, wave: int = 1) -> None:
    """y [M, N] bf16 = (acc: +=) x [M, K] bf16 @ W^T (rows any distance apart, their elements adjacent) by i8many.cu: as many launches
    as M takes 24 rows, of whole tiles of 8, as even as they come."""
    so = many_lib()
    M, K, N = x.shape[0], w.K, w.N
    ldx, ldy = (x.stride(0) if M > 1 else K), (y.stride(0) if M > 1 else N)
    st, pdl = torch.cuda.current_stream().cuda_stream, int(os.environ.get("K31_I8_PDL", "0") == "1")
    if wave == 3:                                        # (form T: weights and x by tensor copies; its map made once a weight)
        if getattr(w, "_many_tm", None) is None:
            raw = (ctypes.c_char * 192)()
            base = ctypes.addressof(raw)
            tm = base + (-base % 64)
            if so.i8many_wmap(tm, w.q.data_ptr(), N, K // 32):
                raise RuntimeError(f"K31_I8_MANY: {N} x {K}: no tensor map")
            w._many_tm = (raw, tm)
        tm = w._many_tm[1]
    tiles, r = (M + 7) // 8, 0
    n = (tiles + 2) // 3
    for i in range(n):
        r1 = min(M, (i + 1) * tiles // n * 8)
        rc = 1
        if wave == 3:                                    # (1: no grid of its own for this shape: one wave as below)
            rc = so.i8many_launch_t(st, tm, w.s.data_ptr(), x.data_ptr() + 2 * r * ldx, y.data_ptr() + 2 * r * ldy, r1 - r, N, K, acc,
                                    pdl, ldx, ldy, 0)
        if rc == 1:
            rc = so.i8many_launch(st, w.q.data_ptr(), w.s.data_ptr(), x.data_ptr() + 2 * r * ldx, y.data_ptr() + 2 * r * ldy, r1 - r,
                                  N, K, acc, pdl, min(wave, 2), ldx, ldy, 0)
        if rc:
            raise RuntimeError(f"K31_I8_MANY: {N} x {K}, {r1 - r} rows: launch failed ({rc})")
        r = r1


def _lib():
    if "m" not in _LIB:
        # K31_I8_PDL=1: the kernel's programmatic dependent launch (dense_i8.cu reads EXL3_I8_PDL at its first launch;
        # k31.sh forwards only K31_* variables into the container)
        os.environ.setdefault("EXL3_I8_PDL", os.environ.get("K31_I8_PDL", "0"))
        p = os.environ.get("K31_I8_LIB", "/engine/band/k31i8.so")
        spec = importlib.util.spec_from_file_location("k31i8", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _LIB["m"] = m
    return _LIB["m"]


def supported(N: int, K: int) -> bool:
    return N % 16 == 0 and K % 32 == 0


# K31_W8I_E2M3="pat,pat" (a test of closeness only: the bytes stay 8-bit): the layers whose prefix holds one of these take
# 6-bit E2M3 values: codes 0-15, 16-30 by 2 and 32-60 by 4 (the E2M3 grid times 8) with the row's scale
E2M3 = tuple(p for p in os.environ.get("K31_W8I_E2M3", "").split(",") if p)


def e2m3(prefix: str) -> bool:
    return any(p in prefix for p in E2M3)


def _grid6(v: torch.Tensor) -> torch.Tensor:
    """The nearest values of the E2M3 grid times 8."""
    a = v.abs().clamp(max=60.0)
    step = torch.where(a < 16.0, 1.0, torch.where(a < 32.0, 2.0, 4.0))
    return (torch.round(a / step) * step).clamp(max=60.0) * v.sign()


def quantize(w: torch.Tensor, spw: int = None, six: bool = False):
    """BF16 / float [N, K] -> (packed uint8 codes [N K], float32 scales [N], spw). spw: 16-row strips per warp (a
    block's rows / 16): 4 where N allows it, unless given."""
    N, K = w.shape
    assert supported(N, K), f"w8i: {N} x {K} not a multiple of 16 x 32"
    if spw is None:
        spw = 4 if (N // 16) % 4 == 0 else 2 if (N // 16) % 2 == 0 else 1
    assert spw in (1, 2, 4) and (N // 16) % spw == 0
    q = torch.empty(N, K, dtype=torch.uint8, device=w.device)
    s = torch.empty(N, dtype=torch.float32, device=w.device)
    for i in range(0, N, 4096):                               # rows in chunks: float32 temporaries stay small
        W = w[i:i + 4096].float()
        amax = W.abs().amax(1).clamp_min(1e-12)
        best_err = best_s = None
        rnd = _grid6 if six else lambda v: torch.round(v).clamp_(-128, 127)
        for c in CLIPS + (0.7, 0.6, 0.5) if six else CLIPS:
            sc = amax * (c / (60.0 if six else 127.0))
            qq = rnd(W / sc[:, None])
            err = (qq * sc[:, None] - W).pow(2).sum(1)
            if best_err is None:
                best_err, best_s = err, sc
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_s = torch.where(better, sc, best_s)
        q[i:i + 4096] = (rnd(W / best_s[:, None]) + 128).to(torch.uint8)
        s[i:i + 4096] = best_s
        del W
    q = q.view(N // (16 * spw), spw, 2, 8, K // 32, 2, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 8, 2).contiguous().view(-1)
    return q, s.contiguous(), spw


def dequant_ref(w: torch.Tensor) -> torch.Tensor:
    """The float32 weights quantize() represents (same clip choice), for tests."""
    W = w.float()
    amax = W.abs().amax(1).clamp_min(1e-12)
    best_err = best_s = None
    for c in CLIPS:
        sc = amax * (c / 127.0)
        err = (torch.round(W / sc[:, None]).clamp_(-128, 127) * sc[:, None] - W).pow(2).sum(1)
        if best_err is None:
            best_err, best_s = err, sc
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, sc, best_s)
    return torch.round(W / best_s[:, None]).clamp_(-128, 127) * best_s[:, None]


# K31_I8_BIG_M: calls with more rows than this (prompt chunks) run as one BF16 GEMM on the int8 codes instead of
# GEMV launches of 8 rows (each of which re-reads the whole weight): the codes are unpacked from the kernel's fragment
# order to row-major BF16 integers (exact: -128..127), multiplied with x in float32 accumulation, and each output
# column is scaled by its row scale in float32. Same arithmetic as the GEMV up to the summation order (the GEMV
# rounds x to float16 first). 0 = always the GEMV.
BIG_M = int(os.environ.get("K31_I8_BIG_M", "16")) or 1 << 30


def unpack(q: torch.Tensor, N: int, K: int, spw: int) -> torch.Tensor:
    """quantize()'s packed codes -> row-major uint8 codes [N, K] (the inverse of its fragment-order permutation)."""
    v = q.view(N // (16 * spw), K // 32, spw, 8, 4, 2, 2, 2, 2)
    return v.permute(0, 2, 8, 3, 1, 5, 6, 4, 7).reshape(N, K)


def big_m(x: torch.Tensor, w: "I8W") -> torch.Tensor:
    """y [M, N] float32 = x [M, K] bf16 @ (codes - 128)^T * s, for eager calls of M > BIG_M (one GEMM, no 8-row
    launches). The BF16 codes are a temporary (N x K x 2 bytes, freed on return)."""
    codes = unpack(w.q, w.N, w.K, w.spw).to(torch.bfloat16).sub_(128.0)   # integers: exact in bfloat16
    if _MM32[0] is not False:
        try:
            y = torch.mm(x, codes.t(), out_dtype=torch.float32)            # float32 output, scaled before rounding
            _MM32[0] = True
            return y.mul_(w.s)
        except (TypeError, RuntimeError):
            _MM32[0] = False
    return torch.mm(x, codes.t()).float().mul_(w.s)


_MM32 = [None]                       # torch.mm(..., out_dtype=float32) for bf16 inputs works here (probed at first use)


class I8W:
    """An int8 weight for the k31i8 GEMV: codes, per-row scales, and its reduction scratch (one per linear: each runs
    on one stream at a time)."""

    def __init__(self, w: torch.Tensor, spw: int = None, six: bool = False):
        self.N, self.K = w.shape
        self.q, self.s, self.spw = quantize(w, spw, six)
        self.y32 = torch.zeros(8 * self.N, dtype=torch.float32, device=w.device)
        self.ctr = torch.zeros(max(1, self.N // 16), dtype=torch.int32, device=w.device)
        self.shape = (self.N, self.K)
        self.nbytes = self.q.numel() + 4 * self.s.numel()
        self.rows = 8 if f"{self.N}x{self.K}" in ROWS_SKIP else ROWS      # rows per launch for this weight

    def part(self, lo: int, hi: int) -> "I8W":
        """Rows [lo, hi) as a weight of their own: views of this one's codes and scales (the packed codes hold groups of
        16 spw rows one after another), with their own reduction scratch. The GEMV's arithmetic is per row group, so a
        part's outputs are the whole's at those rows, bit for bit."""
        g = 16 * self.spw
        if lo % g or hi % g or not 0 <= lo < hi <= self.N:
            raise ValueError(f"w8i: rows [{lo}, {hi}) of {self.N} do not fall on groups of {g}")
        p = object.__new__(I8W)
        p.N, p.K, p.spw, p.rows, p.nbytes = hi - lo, self.K, self.spw, self.rows, 0
        p.q, p.s = self.q.view(-1)[lo * self.K:hi * self.K], self.s[lo:hi]
        p.y32 = torch.zeros(8 * p.N, dtype=torch.float32, device=self.q.device)
        p.ctr = torch.zeros(max(1, p.N // 16), dtype=torch.int32, device=self.q.device)
        p.shape = (p.N, p.K)
        return p

    def gemv_ok(self, M: int) -> bool:
        """__call__ takes the GEMV launches (not the one-GEMM path of long eager calls) for a call of M rows."""
        big = flags.num("K31_I8_BIG_M", 16) or 1 << 30
        return M <= big or M < pgraphs.LONG and torch.cuda.is_current_stream_capturing()

    def addto(self, x: torch.Tensor, y: torch.Tensor) -> bool:
        """y [M, N] bf16 += x [M, K] bf16 @ W^T in the GEMV's epilogue (dense_i8_rows, acc): each element becomes
        bf16(y + bf16(x @ W^T)), what y.add_(self(x)) computes, without the add's kernel. Only where __call__ would run
        the GEMV (gemv_ok); returns False (nothing done) when the kernel or the operands do not allow it."""
        rows = getattr(_lib(), "dense_i8_rows", None)
        M = x.shape[0] if x.dim() == 2 else -1
        if rows is None or M < 1 or x.shape[1] != self.K or y.dtype != torch.bfloat16 or not y.is_contiguous() or \
                tuple(y.shape) != (M, self.N) or not self.gemv_ok(M):
            return False
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        if not x.is_contiguous():
            x = x.contiguous()
        if self.takes_t(M):
            many(x, self, y, 1, 3)
            return True
        if self.takes_many(M):
            many(x, self, y, 1)
            return True
        for r in range(0, M, self.rows):
            r1 = min(M, r + self.rows)
            rows(x[r:r1], self.q, self.s, y[r:r1], self.spw, 1, PDX)
        return True

    def takes_many(self, M: int) -> bool:
        return MANY and 8 < M <= 40 and self.rows > 8 and self.spw == 4

    def takes_t(self, M: int) -> bool:
        """K31_I8_T: form T takes a call of M rows of this weight."""
        if not T_ON or not 1 <= M <= 24 or self.spw != 4:
            return False
        ok = getattr(self, "_t_ok", None)
        if ok is None:
            many_lib()
            sms = torch.cuda.get_device_properties(self.q.device).multi_processor_count
            ok = self._t_ok = self.N % 256 == 0 and self.K % 64 == 0 and _LIB["many"].i8many_grid_t(self.N, self.K, sms) != 0
        return ok

    def __call__(self, x: torch.Tensor, out: torch.Tensor = None, gemv: bool = False) -> torch.Tensor:
        """y [M, N] bf16 (or out's dtype: bf16 / float32) = x [M, K] bf16 @ W^T. gemv: a decode call, always by the GEMV
        launches, also eager ones of more than K31_I8_BIG_M rows."""
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        if not x.is_contiguous():
            x = x.contiguous()
        M = x.shape[0]
        big = flags.num("K31_I8_BIG_M", 16) or 1 << 30         # runtime flag; prompt chunks: one GEMM (big_m)
        if M > big and not gemv and (M >= pgraphs.LONG or not torch.cuda.is_current_stream_capturing()):
            # K31_I8_BIG_M_KERNEL (runtime flag, default 0 = big_m below): "1" / "triton" = one Triton GEMM on the
            # packed codes, "unpack" = a Triton unpack + cuBLAS (bigm.py)
            impl = flags.get("K31_I8_BIG_M_KERNEL", "0")
            if impl not in ("", "0", "off"):
                from . import bigm
                return bigm.i8_linear(x, self, out, impl=impl)
            y = big_m(x, self)
            if out is None:
                return y.to(torch.bfloat16)
            out.copy_(y)
            return out
        if out is None:
            out = torch.empty((M, self.N), dtype=torch.bfloat16, device=x.device)
        v2 = V2.get((self.N, self.K)) if M <= 8 and self.spw == 4 else None
        if v2 is not None and out.dtype == torch.bfloat16 and out.is_contiguous():
            from . import shhalf
            rc = shhalf._lib().shi8_dn(torch.cuda.current_stream().cuda_stream, self.q.data_ptr(), self.s.data_ptr(),
                                       self.K // 32, x.data_ptr(), out.data_ptr(), M, self.N, self.K, v2[0], v2[1],
                                       1 if os.environ.get("K31_I8_PDL", "0") == "1" else 0)
            if rc:
                raise RuntimeError(f"K31_I8_V2: {self.N} x {self.K} at {v2}, {M} rows: launch failed ({rc})")
            return out
        if (self.takes_t(M) or self.takes_many(M)) and out.dtype == torch.bfloat16 and out.stride(-1) == 1:
            many(x, self, out, 0, 3 if self.takes_t(M) else 1)
            return out
        m = _lib()
        rows = getattr(m, "dense_i8_rows", None)
        if rows is not None and ((self.rows > 8 and M > 8) or PDX == 2) and out.dtype == torch.bfloat16 and \
                out.is_contiguous():
            for r in range(0, M, self.rows):                  # up to K31_I8_ROWS rows per launch, as tiles of 8
                r1 = min(M, r + self.rows)
                rows(x[r:r1], self.q, self.s, out[r:r1], self.spw, 0, PDX)
            return out
        for r in range(0, M, 8):                              # 1-8 rows per launch
            r1 = min(M, r + 8)
            y = out[r:r1] if r1 - r == M else out[r:r1]
            m.dense_i8(x[r:r1], self.q, self.s, y, self.y32, self.ctr, self.spw)
        return out


def linear(x: torch.Tensor, w: I8W, out: torch.Tensor = None) -> torch.Tensor:
    return w(x, out)
