"""K31_HQ=1 (docs/hq.md; needs K31_NOPREP_FRONT, K31_SHARED_I8, K31_LS_SHARED_HALF): everything that reads h in a lean
decode call's MoE layer in one kernel (duo/hq.cu): the router's logits (as sums the routing front polls), the latent down
(with MegaMoE's MXFP8 rows), the station's shared half up to its act, h's checksum."""
import ctypes
import os
import sys

import torch

ON = os.environ.get("K31_HQ", "0") == "1"
PDL = os.environ.get("K31_PDL", "0") == "1"
FORM = int(os.environ.get("K31_HQ_FORM", "2"))       # 2: k_hq; 3: k_hq3 (the latent rows first; docs/hq.md)
RING = int(os.environ.get("K31_HQ_RING", "5" if FORM == 3 else "3"))   # rounds in flight per block (of 16 KB; 32 KB)
# K31_HQ_RING8=2 (docs/hq-rows.md; 0, the default: off): calls of 8 rows with that many rounds in flight a block. With 3, a
# block of form 2 takes 213 KB of shared memory at 8 rows and the routing front's block (28 KB, launched first) no longer
# fits beside it on one SM: one block of the 152 waits for an SM, and the kernel runs in two waves. The same bits
RING8 = int(os.environ.get("K31_HQ_RING8", "0"))
# K31_CARVEOUT=1: our kernels ask for all of an SM's memory as shared memory. The driver picks the split between shared
# memory and L1 per kernel, and a block only joins an SM whose split suits it: without this the routing front's block waits
# 15 us for one of the merged kernel's SMs (tests/test_hq_gpu.py)
CARVEOUT = os.environ.get("K31_CARVEOUT", "0") == "1"
EARLY = ON and os.environ.get("K31_HQ_EARLY", "0") == "1"
# K31_HQ_EARLY_DSA=1 (2.0, off until measured; with K31_HQ_EARLY): the DSA chain's layers (dsachain.run, K31_DSA_CHAIN) mark
# their routing front too, after the value kernel's launch and before o_proj's, as kdaheads.forward and dsa_fused do, so
# the front of the 24 full-attention layers starts beside o_proj instead of with the layer's h (its dry pass then runs
# beside o_proj, not beside the merged kernel). The same picks and bits; only the front's start moves. 0: as 1.9.1.
EARLY_DSA_ENV = os.environ.get("K31_HQ_EARLY_DSA", "0")              # (0 by default until measured; duo.env sets it)
if EARLY_DSA_ENV not in ("0", "1"):
    raise RuntimeError(f"K31_HQ_EARLY_DSA={EARLY_DSA_ENV}: 0 (as 1.9.1) or 1")
EARLY_DSA = EARLY and EARLY_DSA_ENV == "1"
# K31_HQ_PIECES=1 (docs/hq.md, "h in pieces"; 0, the default: as 1.9): the merged kernel takes h in two copies, first the
# words its blocks' first rounds read, and makes h's f16 pairs as each lane reads them instead of in a pass over h before
# its first round. The same bits (unit HQSTEP's variant 2 and tests/test_hq_pieces.py); form 2 only
PIECES_ENV = os.environ.get("K31_HQ_PIECES", "0")
if PIECES_ENV not in ("0", "1"):
    raise RuntimeError(f"K31_HQ_PIECES={PIECES_ENV}: 0 or 1")
PIECES = PIECES_ENV == "1"
if PIECES and FORM == 3:
    raise RuntimeError("K31_HQ_PIECES=1 is for the merged kernel's form 2 (K31_HQ_FORM=2), not 3")
_MARK: dict = {"ev": None, "idx": -1}
NR, NL, NU, H = 896, 3584, 3072, 7168
SUPPORTED_NU = (3072, 2048)
_LIB: dict = {}
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


class HqArgs(ctypes.Structure):
    """duo/hq.cu's HqArgs."""
    _fields_ = [(n, ctypes.c_void_p) for n in
                ("x", "wr", "wl", "wg", "wu", "sl", "sg", "su", "acc", "y", "xq", "xsf", "act", "cnt", "cks", "nrows",
                 "word_l", "seq_ctr", "stamps", "times")] + \
        [(n, ctypes.c_longlong) for n in ("row0", "xq_sm", "xsf_sm")] + [("tag", ctypes.c_ulonglong)] + \
        [("beta", ctypes.c_float), ("lbeta", ctypes.c_float), ("T", ctypes.c_int), ("R", ctypes.c_int),
         ("stamp_mask", ctypes.c_uint32), ("early", ctypes.c_int)]


def lib():
    if "l" not in _LIB:
        l = ctypes.CDLL(os.environ.get("K31_HQ_LIB", "/duo/libhq.so"))
        V, I = ctypes.c_void_p, ctypes.c_int
        l.hq_launch.argtypes = [V, V, I]
        l.hq_down.argtypes = [V, V, V, I, I, V, V, I, I, V, V, I, I]
        if hasattr(l, "hq_supports_nu"):
            l.hq_supports_nu.argtypes = [I]
            l.hq_supports_nu.restype = I
        if hasattr(l, "hq_launch_n"):
            l.hq_launch_n.argtypes = [V, V, I, I]
            l.hq_launch_n.restype = I
        if hasattr(l, "hq_down_n"):
            l.hq_down_n.argtypes = [V, V, V, I, I, I, V, V, I, I, V, V, I, I]
            l.hq_down_n.restype = I
        if l.hq_args_bytes() != ctypes.sizeof(HqArgs):
            raise RuntimeError(f"K31_HQ: libhq.so's arguments are {l.hq_args_bytes()} B, this module's "
                               f"{ctypes.sizeof(HqArgs)} B (rebuild it: duo/build.sh)")
        if l.hq_form(FORM):
            raise RuntimeError(f"K31_HQ_FORM={FORM}: 2 or 3")
        if hasattr(l, "hq_pieces"):
            l.hq_pieces.argtypes = [I]
            l.hq_pieces.restype = I
            if l.hq_pieces(int(PIECES)):
                raise RuntimeError(f"K31_HQ_PIECES={int(PIECES)}: libhq.so refused it")
        elif PIECES:
            raise RuntimeError("K31_HQ_PIECES=1: libhq.so has no h in pieces (rebuild it: duo/build.sh)")
        if CARVEOUT and l.hq_carveout(100):
            raise RuntimeError("K31_CARVEOUT: libhq.so's kernels did not take it")
        out = (ctypes.c_int * 4)()
        l.hq_layout(out)
        _LIB["l"], _LIB["layout"] = l, tuple(out)
    return _LIB["l"]


def set_pieces(on: bool) -> None:
    """K31_HQ_PIECES at run time, for the launches from now on (tests/test_hq_pieces.py: off and on in one process)."""
    l = lib()
    if not hasattr(l, "hq_pieces") or l.hq_pieces(int(bool(on))):
        raise RuntimeError(f"K31_HQ_PIECES={int(bool(on))}: libhq.so refused it (form 3, or built without it)")


def scratch(dev):
    """The router's sums (int64, 0 between calls: the routing front clears what it read) and the kernel's counter: one
    of each, as a forward's calls run one after another."""
    if "s" not in _LIB:
        lib()
        n = _LIB["layout"][0]
        _LIB["s"] = (torch.zeros((n // NR, NR), dtype=torch.int64, device=dev),
                     torch.zeros(1, dtype=torch.int32, device=dev))
    return _LIB["s"]


def pack_router(w: torch.Tensor) -> torch.Tensor:
    """The router's bf16 weight [896, 7168] as f16 in the kernel's order (routerv2.pack's)."""
    from . import routerv2
    q = routerv2.pack(w)
    return q.float().to(torch.float16)


def bind(model, log=_LOG) -> None:
    """Pack every MoE router's weight (the runner's load_model)."""
    if PIECES:
        log("K31_HQ_PIECES: h in pieces (the merged kernel copies h in two parts and makes its f16 pairs in the rounds; "
            "the same bits)")
    n = nb = 0
    for m in model.modules():
        if hasattr(m, "gate") and hasattr(m, "experts") and getattr(m, "use_mega_moe", False):
            w = getattr(m.gate, "weight", None)
            if w is not None and w.dtype == torch.bfloat16 and tuple(w.shape) == (NR, H) and \
                    getattr(m.gate, "out_dtype", torch.float32) == torch.float32 and getattr(m.gate, "bias", None) is None:
                m.gate._k31_hq = pack_router(w.data).clone()
                n += 1
                nb += m.gate._k31_hq.numel() * 2
    lib()
    log(f"K31_HQ: {n} router weights packed ({nb / 1e9:.2f} GB more); lean decode calls of 1-8 rows on duo/hq.cu "
        f"(ring {RING}{f', {RING8} at 8 rows (K31_HQ_RING8)' if RING8 else ''})")


def layout() -> tuple:
    """The router's sums: (fixed-point shift, count bits, the count when complete), for the routing front."""
    lib()
    return _LIB["layout"][1:]


def launch(x, wr, latent, half, xq, xsf, *, cks=None, nrows=None, row0=0, words=None, stamps=None, stamp_mask=0,
           times=None, pdl=None, ring=None, early=False):
    """One launch on the current stream. x: h [T, 7168] bf16; wr: pack_router's; latent: the latent down's w8i.I8W;
    half: a shhalf.HalfI8; xq, xsf: MegaMoE's input views of the call. words: (word_l, seq_ctr) addresses and the tag.
    early: its programmatic dependents (MegaMoE) may be placed while it works.
    Returns (the router's sums, y, act); whoever reads the sums clears them."""
    dev, T = x.device, x.shape[0]
    nu = int(getattr(half, "U", NU))
    acc, cnt = scratch(dev)
    y = torch.empty((T, NL), dtype=torch.bfloat16, device=dev)
    act = torch.empty((T, nu), dtype=torch.bfloat16, device=dev)
    ptr = lambda t: t.data_ptr() if t is not None else None   # noqa: E731
    wl_, ctr, tag = words if words is not None else (None, None, 0)
    r = (RING if ring is None else ring) if FORM == 3 else min(RING if ring is None else ring, 3 if T > 6 else 4)
    if RING8 and ring is None and FORM != 3 and T >= 8:
        r = RING8
    a = HqArgs(x.data_ptr(), wr.data_ptr(), latent.q.data_ptr(), half.wg, half.wu, latent.s.data_ptr(), half.sg, half.su,
               acc.data_ptr(), y.data_ptr(), xq.data_ptr(), xsf.data_ptr(), act.data_ptr(), cnt.data_ptr(), ptr(cks),
               ptr(nrows), wl_, ctr, stamps, times, int(row0), xq.stride(0), xsf.stride(0) * 4, int(tag), half.beta,
               half.lbeta, T, r, int(stamp_mask), int(early))
    l = lib()
    st = torch.cuda.current_stream().cuda_stream
    pdl_i = int(PDL if pdl is None else pdl)
    if nu == NU:
        rc = l.hq_launch(st, ctypes.addressof(a), pdl_i)
    else:
        if not hasattr(l, "hq_launch_n"):
            raise RuntimeError(f"K31_HQ: libhq.so lacks hq_launch_n for NU={nu} (rebuild duo/build.sh)")
        rc = l.hq_launch_n(st, ctypes.addressof(a), nu, pdl_i)
    if rc:
        raise RuntimeError(f"K31_HQ: launch failed ({rc}; NU={nu})")
    return acc, y, act


def mark(idx: int) -> None:
    """K31_HQ_EARLY, in layer idx's attention (before its output projection's launch, on the forward's stream): the layer's
    routing front may start here. It reads nothing but the sums it polls and runs its code once before they come."""
    if EARLY:
        _MARK["ev"], _MARK["idx"] = torch.cuda.Event(), idx
        _MARK["ev"].record(torch.cuda.current_stream())


def marked(idx: int):
    """The mark of layer idx (an event), once; None if its attention made none."""
    ev, _MARK["ev"] = _MARK["ev"], None
    return ev if _MARK["idx"] == idx else None


def down(half, act, send=None, done=None, pdl=None, ring=None, early=False):
    """The down of a shhalf.HalfI8 (its __call__'s second launch) on the current stream: S_e [T, 7168] bf16 for its act
    [T, 3072]. send: a shhalf.ShSend (the last block sends the rows); done (with send): the address of a word that gets the
    message's sequence once the rows are there. early: its programmatic dependents launch once all its blocks run."""
    dev, T = act.device, act.shape[0]
    nu = int(getattr(half, "U", NU))
    u0 = int(getattr(half, "u0", half.e * NU)) // 32
    y = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    d = half.w[1]
    l = lib()
    st = torch.cuda.current_stream().cuda_stream
    ring_i = 3 if ring is None else ring
    send_p = ctypes.addressof(send) if send is not None else None
    pdl_i = int(PDL if pdl is None else pdl)
    if nu == NU:
        rc = l.hq_down(st, d.q.data_ptr(), half.sd, half.kd, u0, act.data_ptr(), y.data_ptr(), T, ring_i, send_p, done,
                       int(early), pdl_i)
    else:
        if not hasattr(l, "hq_down_n"):
            raise RuntimeError(f"K31_HQ: libhq.so lacks hq_down_n for NU={nu} (rebuild duo/build.sh)")
        rc = l.hq_down_n(st, d.q.data_ptr(), half.sd, half.kd, u0, nu, act.data_ptr(), y.data_ptr(), T, ring_i, send_p,
                         done, int(early), pdl_i)
    if rc:
        raise RuntimeError(f"K31_HQ: the down's launch failed ({rc}; NU={nu})")
    return y
