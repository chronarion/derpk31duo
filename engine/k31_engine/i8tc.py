"""K31_I8_TC=1 (docs/many-rows.md): the int8 layers' decode calls of more than 8 rows on the tensor cores (csrc/i8tc.cu, built
into engine/band/libi8tc.so) instead of dense_i8_rows: the same codes, scales and arithmetic, the sums in another order.
Up to 8 rows (one conversation) stay on the GEMV."""
import ctypes
import os
import sys

import torch

ON = os.environ.get("K31_I8_TC", "0") == "1"
LIB = os.environ.get("K31_I8_TC_LIB", "/engine/band/libi8tc.so")
LO = int(os.environ.get("K31_I8_TC_MIN", "9") or 9)          # calls of this many rows or more
HI = 32
RING = int(os.environ.get("K31_I8_TC_RING", "8") or 8)       # stages of codes on their way per SM (8 KB each)
TRIG = os.environ.get("K31_I8_TC_TRIG", "1") == "1"          # the next kernel may be launched as one of these starts
PDL = os.environ.get("K31_I8_PDL", "0") == "1"
# K31_LS_MANY_UP=1 (with K31_LS_JOINT_LEAN=1): the lockstep's receive of a decode batch of 9-32 rows ends in the routed
# output's transform (the kernel's second form): the peer's partial added to this station's, the latent norm, the
# up-projection and the add onto the shared experts' output in one launch
UP = os.environ.get("K31_LS_MANY_UP", "0") == "1"
# K31_LS_MANY_HALF=1 (with K31_LS_MANY_UP=1 and K31_LS_SHARED_HALF=1): in such a batch each station computes one of the two
# shared experts, as one conversation's calls do, and sends its rows; the receive adds the two halves
HALF = os.environ.get("K31_LS_MANY_HALF", "0") == "1"
# K31_I8_TC_SKIP=NxK,...: shapes that stay on the GEMV
SKIP = {s.strip() for s in os.environ.get("K31_I8_TC_SKIP", "").split(",") if s.strip()}
PLAIN, RECV, GU, LATENT = 0, 1, 2, 3                         # csrc/i8tc.cu's forms
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"lib": None, "scratch": {}, "maps": {}, "seen": set(), "n": 0}


class _Args(ctypes.Structure):
    """csrc/i8tc.cu Args, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "s", "y", "part", "calls", "stamps", "xq", "xsf")] + \
               [(n, ctypes.c_longlong) for n in ("ldx", "ldy", "xq_sm", "xsf_sm")] + \
               [(n, ctypes.c_int) for n in ("T", "N", "K", "acc", "rr", "ra", "cells", "trig", "g0", "g1", "gt", "kb0", "kbs")] + \
               [(n, ctypes.c_float) for n in ("beta", "lbeta")]


class _Up(ctypes.Structure):
    """csrc/i8tc.cu Up, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("peer", "g", "stat", "cks", "plan", "seq_ctr", "status", "half")] + \
               [("timeout_ns", ctypes.c_ulonglong), ("tag", ctypes.c_ulonglong), ("eps", ctypes.c_float), ("pad", ctypes.c_int)]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        for nm, have, want in (("arguments", so.i8tc_args_size(), ctypes.sizeof(_Args)),
                               ("receive's arguments", so.i8tc_up_size(), ctypes.sizeof(_Up))):
            if have != want:
                raise RuntimeError(f"{LIB}: its {nm} take {have} bytes, this module's {want}: rebuild it (build.sh)")
        V, N = ctypes.c_void_p, ctypes.c_int
        so.i8tc_scratch.restype = so.i8tc_scratch_up.restype = ctypes.c_longlong
        so.i8tc_map.argtypes = [V, V, N, N]
        so.i8tc_launch.argtypes = [V, V, V, V, N, N]
        _S["lib"] = so
    return _S["lib"]


def ring(N: int, K: int, M: int, want: int = 16, recv: bool = False) -> int:
    """The stages of codes a call of M rows on an N x K weight can have on their way (0: it cannot run here)."""
    return lib().i8tc_ring(N, K, M, want, int(recv))


def takes(w, M: int) -> bool:
    """Whether a call of M rows on the weight w (w8i.I8W) runs here."""
    return ON and LO <= M <= HI and w.spw == 4 and f"{w.N}x{w.K}" not in SKIP and ring(w.N, w.K, M) > 0


def takes_up(w, M: int) -> bool:
    """Whether a decode batch of M rows ends in the one-kernel receive (K31_LS_MANY_UP)."""
    return UP and 8 < M <= HI and w.spw == 4 and ring(w.N, w.K, M, recv=True) > 0


def scratch(w, N: int = 0, K: int = 0):
    """(parts, calls, the receive's sums of squares) for this shape on the current stream (calls of one stream run one after
    another)."""
    N, K = N or w.N, K or w.K
    key = (N, K, torch.cuda.current_stream().cuda_stream)
    s = _S["scratch"].get(key)
    if s is None:
        z = lambda n: torch.zeros(n // 4, dtype=torch.int32, device=w.q.device)      # noqa: E731
        s = _S["scratch"][key] = (z(lib().i8tc_scratch(N)), torch.zeros(1, dtype=torch.int64, device=w.q.device),
                                  z(lib().i8tc_scratch_up(N)) if UP else None)
    return s


def _map(w):
    key = (w.q.data_ptr(), w.N, w.K)
    m = _S["maps"].get(key)
    if m is None:
        m = ctypes.create_string_buffer(128)
        rc = lib().i8tc_map(m, w.q.data_ptr(), w.N, w.K)
        if rc:
            raise RuntimeError(f"K31_I8_TC: the weight's tensor map: error {rc}")
        _S["maps"][key] = m
    return m


def _launch(form: int, x: torch.Tensor, w, out: torch.Tensor, N: int, K: int, where=(0, 1, 2, 0), acc: int = 0, beta=0.0,
            lbeta=0.0, mx=(None, None, 0, 0), up=None, stamps=None) -> None:
    """One launch on the current stream. N, K: the product's rows and inputs; where: Args' g0, g1, gt, kb0."""
    M = x.shape[0]
    part, calls, _ = scratch(w, N, K)
    a = _Args(x.data_ptr(), w.s.data_ptr(), out.data_ptr(), part.data_ptr(), calls.data_ptr(), stamps, mx[0], mx[1],
              x.stride(0) if M > 1 else x.shape[1], out.stride(0) if M > 1 else out.shape[1], mx[2], mx[3], M, N, K, int(acc),
              RING, 0, 0, int(TRIG), *where, w.K // 32, beta, lbeta)
    rc = lib().i8tc_launch(torch.cuda.current_stream().cuda_stream, ctypes.addressof(a), _map(w),
                           None if up is None else ctypes.addressof(up), form, int(PDL))
    if rc:
        raise RuntimeError(f"K31_I8_TC: form {form}, {N} x {K}, {M} rows: launch failed ({rc})")
    _S["n"] += 1
    if (form, N, K, M) not in _S["seen"]:
        _S["seen"].add((form, N, K, M))
        _LOG(f"K31_I8_TC: {M} rows through {N} x {K} on the tensor cores (form {form})")


def run(x: torch.Tensor, w, out: torch.Tensor, acc: int = 0, stamps=None) -> None:
    """out [M, N] bf16 = x [M, K] bf16 @ W^T (acc: out = bf16(out + bf16(x @ W^T)))."""
    _launch(PLAIN, x, w, out, w.N, w.K, acc=acc, stamps=stamps)


def gate_up(x: torch.Tensor, w, out: torch.Tensor, gate: int, up: int, units: int, beta: float, lbeta: float, stamps=None) -> None:
    """out [M, units] bf16 = SiTU(gate, up) of the gate rows gate .. and the up rows up .. of the weight w (both multiples of
    64, units of 128) on x [M, K] bf16."""
    _launch(GU, x, w, out, 2 * units, w.K, (gate // 64, up // 64, 1, 0), beta=beta, lbeta=lbeta, stamps=stamps)


def inputs(x: torch.Tensor, w, out: torch.Tensor, k0: int, stamps=None) -> None:
    """out [M, N] bf16 = x [M, K'] bf16 @ W[:, k0 : k0 + K']^T (k0 a multiple of 32, K' of 64)."""
    _launch(PLAIN, x, w, out, w.N, x.shape[1], (0, 1, 2, k0 // 32), stamps=stamps)


def latent(x: torch.Tensor, w, out: torch.Tensor, xq: torch.Tensor, xsf: torch.Tensor, stamps=None) -> None:
    """out [M, N] bf16 = x @ W^T, and MegaMoE's MXFP8 rows of it as vLLM's prep kernel writes them: xq [>= M, N] e4m3 codes,
    xsf [>= M, N / 128] int32, four scale bytes a word."""
    _launch(LATENT, x, w, out, w.N, w.K, stamps=stamps,
            mx=(xq.data_ptr(), xsf.data_ptr(), xq.stride(0) * xq.element_size(), xsf.stride(0) * 4))


def run_up(own: torch.Tensor, peer: int, norm_w: torch.Tensor, y: torch.Tensor, w, eps: float, cks, plan, seq_ctr,
           tag: int, status: int, timeout_ns: int, stamps=None, half=None) -> None:
    """y [M, N] bf16 += up(rms_norm(bf16(own + peer))) on the current stream: own [M, K] bf16, peer the address of the
    landing slot (the rows, then the trailer whose sequence is tag + 256 x *seq_ctr); cks, plan, seq_ctr: the lockstep's
    tensors, status the address of its status words. half: the address of the landing slot of the peer's half of the shared
    experts' rows (y holds this station's), or None."""
    u = _Up(peer, norm_w.data_ptr(), scratch(w)[2].data_ptr(), cks.data_ptr(), plan.data_ptr(), seq_ctr.data_ptr(), status,
            half, int(timeout_ns), int(tag), float(eps), 0)
    _launch(RECV, own, w, y, w.N, w.K, acc=1, up=u, stamps=stamps)
