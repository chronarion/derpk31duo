"""K31_MERGE_CPU=1 (docs/merge-cpu.md): a promoted expert's row put together by the reader thread on a Grace core
(csrc/cpumerge.cc) and copied straight into the row in HBM: no merge kernel, no HBM buffers. residency.py's jobs call
this; the bytes are stager2.py's merge_kernel's."""
import ctypes
import os

import torch

LIB = os.environ.get("K31_MERGE_CPU_LIB", "/engine/band/libcpumerge.so")
_L: dict = {}


def lib():
    if "l" not in _L:
        so = ctypes.CDLL(LIB)                                  # (a CDLL call leaves the interpreter lock to other threads)
        V, Z, I = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        so.cpumerge.argtypes = [V] * 6 + [Z, Z] + [I] * 6
        _L["l"] = so
    return _L["l"]


class Shape:
    """A row's four arrays (w13's and w2's codes, their scales) for records of `layout`, 6-bit scale rows or not."""

    def __init__(self, layout: dict, six: bool):
        from . import recfmt, sf6
        g = recfmt.geom(layout)
        self.g, self.six, self.e0 = g, bool(six), int(sf6.E0)
        if six and sf6.LAYOUT != 2:
            raise RuntimeError("K31_MERGE_CPU: 6-bit rows of another layout than 2")
        f = (lambda n: n * 3 // 4) if six else (lambda n: n)
        self.sizes = (2 * g["c13"], 2 * g["c2"], f(g["s13"]), f(g["s2"]))
        self.bytes = sum(self.sizes)

    def merge(self, hi: int, lo: int, out: int) -> None:
        """The row of the records at addresses hi and lo, its four arrays one behind the other at `out`."""
        a = [out]
        for n in self.sizes[:3]:
            a.append(a[-1] + n)
        g = self.g
        rc = lib().cpumerge(hi, lo, *a, g["c13"], g["c2"], g["n13"], g["n2"], g["kq13"], g["kq2"], int(self.six), self.e0)
        if rc:
            raise RuntimeError(f"K31_MERGE_CPU: the merge refused its sizes ({g})")


def shape(layout: dict, mod) -> Shape:
    from .stager2 import coded
    key = (id(layout), coded(mod) is not None)
    if key not in _L:
        _L[key] = Shape(layout, key[1])
    return _L[key]


def arrays(mod, row: int, sh: Shape) -> list:
    """Row `row` of the module's four tensors as bytes, in Shape.merge's order."""
    from .stager import _row_bytes
    from .stager2 import coded
    c = coded(mod)
    out = [_row_bytes(mod.w13_weight, row), _row_bytes(mod.w2_weight, row)]
    out += [_row_bytes(mod.w13_weight_scale, row), _row_bytes(mod.w2_weight_scale, row)] if c is None else \
        [c[0][row], c[1][row]]
    if tuple(t.numel() for t in out) != sh.sizes:
        raise RuntimeError(f"K31_MERGE_CPU: rows of {[t.numel() for t in out]} bytes, records of {list(sh.sizes)}")
    return out


def put(arrs: list, host: torch.Tensor) -> None:
    """The row in pinned memory (Shape.merge's out) into its arrays, on the current stream."""
    at = 0
    for t in arrs:
        n = t.numel()
        t.copy_(host[at:at + n], non_blocking=True)
        at += n
