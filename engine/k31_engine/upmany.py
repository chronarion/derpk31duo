"""K31_LS_MANY_UP=1 (docs/many-rows.md): the end of a decode batch's MoE layer, 9 - 24 rows, in one kernel (duo/upmany.cu,
built into libupmany.so: K31_UPMANY_LIB): the peer's routed partial received straight from its landing slot, added to
this station's, the latent norm, the up-projection in int8 and the shared experts' output added, with the weights
copied into the SMs before the message lands. Both stations compute the same bits (not those of the receive, vLLM's
norm and the GEMV in three kernels: other sums' order)."""
import ctypes
import os

import torch

ON = os.environ.get("K31_LS_MANY_UP", "0") == "1"
LIB = os.environ.get("K31_UPMANY_LIB", "/duo/libupmany.so")
PDL = os.environ.get("K31_PDL", "1") == "1"
LO, HI = 9, 24
MAX_PEERS = 7
_S: dict = {"lib": None, "maps": {}}


class _Args(ctypes.Structure):
    """duo/upmany.cu Args, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("peer", "own", "g", "scale", "y", "s_peer", "cks", "plan", "seq_ctr",
                                               "status", "stamps")] + \
               [(n, ctypes.c_ulonglong) for n in ("tag", "timeout_ns")] + [("eps", ctypes.c_float)] + \
               [(n, ctypes.c_int) for n in ("T", "N", "R")]


class _ArgsN(ctypes.Structure):
    """duo/upmany.cu ArgsN, field by field (N = 2 .. 8)."""
    _fields_ = [("peers", ctypes.c_void_p * MAX_PEERS)] + \
               [(n, ctypes.c_void_p) for n in ("own", "g", "scale", "y")] + \
               [("s_peers", ctypes.c_void_p * MAX_PEERS)] + \
               [(n, ctypes.c_void_p) for n in ("cks", "plan", "seq_ctr", "status", "stamps")] + \
               [(n, ctypes.c_ulonglong) for n in ("tag", "timeout_ns")] + [("eps", ctypes.c_float)] + \
               [(n, ctypes.c_int) for n in ("T", "N", "R", "n_ranks", "me")]


assert ctypes.sizeof(_ArgsN) == 224, "upmany.cu ArgsN is 224 bytes"


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        so.upmany_args_size.restype = ctypes.c_int
        if so.upmany_args_size() != ctypes.sizeof(_Args):
            raise RuntimeError(f"{LIB}: Args takes {so.upmany_args_size()} bytes there, {ctypes.sizeof(_Args)} here: rebuild it")
        so.upmany_map.restype = ctypes.c_int
        so.upmany_map.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        so.upmany_launch.restype = ctypes.c_int
        so.upmany_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        if hasattr(so, "upmany_launch_n"):
            so.upmany_args_n_size.restype = ctypes.c_int
            if so.upmany_args_n_size() != ctypes.sizeof(_ArgsN):
                raise RuntimeError(f"{LIB}: ArgsN takes {so.upmany_args_n_size()} bytes there, "
                                   f"{ctypes.sizeof(_ArgsN)} here: rebuild it")
            so.upmany_launch_n.restype = ctypes.c_int
            so.upmany_launch_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        _S["lib"] = so
    return _S["lib"]


def takes(iw, T: int) -> bool:
    """Whether a batch of T rows with this up-projection (w8i.I8W) takes the kernel."""
    return ON and LO <= T <= HI and (iw.N, iw.K, iw.spw) == (7168, 3584, 4)


def _map(iw):
    key = iw.q.data_ptr()
    m = _S["maps"].get(key)
    if m is None:
        m = (ctypes.c_uint8 * 192)()
        at = (ctypes.addressof(m) + 63) // 64 * 64                    # (a tensor map is 64-byte aligned)
        rc = lib().upmany_map(at, iw.q.data_ptr(), iw.N, iw.K)
        if rc:
            raise RuntimeError(f"K31_LS_MANY_UP: the weights' tensor map failed ({rc})")
        m = _S["maps"][key] = (m, at, iw)                             # (the weight kept alive with its map)
    return m[1]


def run(own: torch.Tensor, peer_slot: int, norm_w: torch.Tensor, sh: torch.Tensor, iw, eps: float, cks, plan, seq_ctr,
        tag: int, status: int, timeout_ns: int, stamps=None, pdl: bool = None, s_peer: int = None) -> torch.Tensor:
    """sh [T, 7168] BF16 += up(rms_norm(bf16(own + peer))), in place; own [T, 3584] BF16; peer_slot: the landing slot's
    address; cks / plan / seq_ctr: tensors (cks may be None); status: the lockstep's status words' address. s_peer: the
    peer's shared half's landing slot (K31_LS_MANY_HALF): sh becomes bf16(sh + its rows) first."""
    T = own.shape[0]
    assert own.is_contiguous() and own.dtype == torch.bfloat16 and tuple(own.shape) == (T, 3584)
    assert sh.is_contiguous() and sh.dtype == torch.bfloat16 and tuple(sh.shape) == (T, 7168)
    g = norm_w if norm_w.dtype == torch.bfloat16 and norm_w.is_contiguous() else norm_w.to(torch.bfloat16).contiguous()
    a = _Args(peer=peer_slot, own=own.data_ptr(), g=g.data_ptr(), scale=iw.s.data_ptr(), y=sh.data_ptr(), s_peer=s_peer,
              cks=cks.data_ptr() if cks is not None else None, plan=plan.data_ptr(), seq_ctr=seq_ctr.data_ptr(),
              status=status, stamps=stamps.data_ptr() if stamps is not None else None, tag=tag, timeout_ns=timeout_ns,
              eps=float(eps), T=T, N=7168, R=0)
    rc = lib().upmany_launch(torch.cuda.current_stream().cuda_stream, ctypes.byref(a), _map(iw),
                             int(PDL if pdl is None else pdl))
    if rc:
        raise RuntimeError(f"K31_LS_MANY_UP: launch failed ({rc}; {T} rows)")
    return sh


def run_n(own: torch.Tensor, peer_slots: list, norm_w: torch.Tensor, sh: torch.Tensor, iw, eps: float, cks, plan,
          seq_ctr, tag: int, status: int, timeout_ns: int, n_ranks: int, me: int, stamps=None, pdl: bool = None,
          s_peers: list = None) -> torch.Tensor:
    """Multi-peer upmany (N = 2 .. 8): canonical 0 .. N - 1 FP32 __fadd_rn reduction of routed and shared partials."""
    n_ranks, me = int(n_ranks), int(me)
    if not 2 <= n_ranks <= MAX_PEERS + 1 or not 0 <= me < n_ranks:
        raise ValueError(f"K31_LS_MANY_UP: invalid n_ranks={n_ranks}, me={me}")
    if len(peer_slots) != n_ranks - 1:
        raise ValueError(f"K31_LS_MANY_UP: expected {n_ranks - 1} peer slots, got {len(peer_slots)}")
    if s_peers is not None and len(s_peers) != n_ranks - 1:
        raise ValueError(f"K31_LS_MANY_UP: expected {n_ranks - 1} shared peer slots, got {len(s_peers)}")
    so = lib()
    if not hasattr(so, "upmany_launch_n"):
        raise RuntimeError(f"{LIB} lacks upmany_launch_n: rebuild duo/build.sh")
    T = own.shape[0]
    assert own.is_contiguous() and own.dtype == torch.bfloat16 and tuple(own.shape) == (T, 3584)
    assert sh.is_contiguous() and sh.dtype == torch.bfloat16 and tuple(sh.shape) == (T, 7168)
    g = norm_w if norm_w.dtype == torch.bfloat16 and norm_w.is_contiguous() else norm_w.to(torch.bfloat16).contiguous()
    ps = (ctypes.c_void_p * MAX_PEERS)(*[int(p) for p in peer_slots])
    sps = (ctypes.c_void_p * MAX_PEERS)(*[int(p) for p in s_peers]) if s_peers is not None else (
        ctypes.c_void_p * MAX_PEERS)()
    a = _ArgsN(peers=ps, own=own.data_ptr(), g=g.data_ptr(), scale=iw.s.data_ptr(), y=sh.data_ptr(), s_peers=sps,
               cks=cks.data_ptr() if cks is not None else None, plan=plan.data_ptr(), seq_ctr=seq_ctr.data_ptr(),
               status=status, stamps=stamps.data_ptr() if stamps is not None else None, tag=tag, timeout_ns=timeout_ns,
               eps=float(eps), T=T, N=7168, R=0, n_ranks=n_ranks, me=me)
    rc = so.upmany_launch_n(torch.cuda.current_stream().cuda_stream, ctypes.byref(a), _map(iw),
                            int(PDL if pdl is None else pdl))
    if rc:
        raise RuntimeError(f"K31_LS_MANY_UP: launch_n failed ({rc}; {T} rows, n_ranks={n_ranks})")
    return sh
