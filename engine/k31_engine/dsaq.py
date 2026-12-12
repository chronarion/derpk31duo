"""K31_DSA_CHAIN parts Q and X (docs/dsa-chain.md): a DSA layer's decode query as two kernels (csrc/dsaq.cu, built into
engine/band/libdsaq.so), both straight from qkv_a's rows: the attention's query with the MLA cache's new rows (the q_a
norm, q_b in int8, W_UK, E4M3), and the indexer's query with the index keys' insert (the q_a norm, wq in int8, E4M3).
A launch takes up to 8 rows; a call of more is a launch for every 8."""
import ctypes
import os

import torch

PDL = os.environ.get("K31_PDL", "1") == "1"
LIB = os.environ.get("K31_DSAQ_LIB", "/engine/band/libdsaq.so")
MAXT, STEP = 24, 8                                         # most rows of a call, and of a launch
# K31_DSA_FORK=1: a call of more than 8 rows runs its launches side by side (the second and third on streams of their own,
# joined at once): they read the same weights about together, so the L2 serves most of it once, and three launches take
# about the time of one wave of them instead of three one after another
FORK = os.environ.get("K31_DSA_FORK", "0") == "1"
_S: dict = {"lib": None, "side": {}}


class _Qry(ctypes.Structure):
    """csrc/dsaq.cu QryArgs, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("w", "scale", "p", "gq", "gkv", "uk", "query", "kv", "slots")] + \
               [(n, ctypes.c_longlong) for n in ("uk_head", "kv_block")] + \
               [(n, ctypes.c_int) for n in ("T", "ld", "q_heads", "page", "h0", "nh")] + \
               [("eps", ctypes.c_float)]


class _Idx(ctypes.Structure):
    """csrc/dsaq.cu IdxArgs, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("w", "scale", "p", "gq", "wkv", "nw", "nb", "cache", "slots", "q_out",
                                               "w_out")] + [("cache_page", ctypes.c_longlong)] + \
               [(n, ctypes.c_int) for n in ("T", "ld", "kld")] + [(n, ctypes.c_float) for n in ("eps", "eps_k")]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        for name, st in (("dsaq_qry_size", _Qry), ("dsaq_idx_size", _Idx)):
            f = getattr(so, name)
            f.restype = ctypes.c_int
            if f() != ctypes.sizeof(st):
                raise RuntimeError(f"{LIB}: {st.__name__} takes {f()} bytes there, {ctypes.sizeof(st)} here: rebuild it "
                                   f"(build.sh)")
        for name in ("dsaq_query", "dsaq_index"):
            f = getattr(so, name)
            f.restype, f.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        if os.environ.get("K31_CARVEOUT", "0") == "1" and so.dsaq_carveout(100):     # (band.py)
            raise RuntimeError(f"K31_CARVEOUT: {LIB} refused it")
        _S["lib"] = so
    return _S["lib"]


def _launch(name: str, a) -> None:
    rc = getattr(lib(), name)(torch.cuda.current_stream().cuda_stream, ctypes.byref(a), int(PDL))
    if rc:
        raise RuntimeError(f"K31_DSA_CHAIN: {name} failed ({rc})")


def _launches(name: str, args, T: int, dev, keep=()) -> None:
    """args(r): the launch of rows r .. r + 7; all of them in order, or (FORK) side by side."""
    rs = list(range(0, T, STEP))
    if not FORK or len(rs) == 1:
        for r in rs:
            _launch(name, args(r))
        return
    cur = torch.cuda.current_stream()
    side = _S["side"].get((name, dev.index))
    if side is None:
        side = _S["side"][(name, dev.index)] = [torch.cuda.Stream(device=dev) for _ in range(MAXT // STEP - 1)]
    evs = []
    for k, r in enumerate(rs[1:]):
        st = side[k]
        st.wait_stream(cur)
        with torch.cuda.stream(st):
            _launch(name, args(r))
            e = torch.cuda.Event()
            e.record(st)
        for t in keep:                                     # (the allocator: these are used on that stream too)
            t.record_stream(st)
        evs.append(e)
    _launch(name, args(rs[0]))
    for e in evs:                                          # (a graph's side streams end joined)
        cur.wait_event(e)


def _ld(t: torch.Tensor) -> int:
    return t.stride(0) if t.shape[0] > 1 else t.shape[1]


def query(qb, p, q_norm, kv_norm, w_uk, out, kv, slots, eps: float, h0: int = 0, nh: int = 96) -> None:
    """qb: q_b's w8i.I8W (spw 4); p: qkv_a's rows, BF16 [T, >= 2112]; out: the E4M3 query buffer, uint8 [>= T, heads,
    576] (its first nh heads written: the layer's h0 .. h0 + nh - 1); kv: the MLA cache, uint8 [blocks, tokens, 576];
    slots: int64 [T]."""
    T, ld = p.shape[0], _ld(p)
    assert qb.spw == 4 and (qb.N, qb.K) == (18432, 1536) and T <= MAXT
    _launches("dsaq_query", lambda r: _Qry(
        qb.q.data_ptr(), qb.s.data_ptr(), p.data_ptr() + 2 * r * ld, q_norm.data_ptr(), kv_norm.data_ptr(), w_uk.data_ptr(),
        out.data_ptr() + r * out.stride(0), kv.data_ptr(), slots.data_ptr() + 8 * r, w_uk.stride(0), kv.stride(0),
        min(STEP, T - r), ld, out.shape[1], kv.shape[1], h0, nh, eps), T, p.device)


def index(wq, p, wkv, q_norm, k_weight, k_bias, cache, slots, eps: float, eps_k: float):
    """wq: the indexer's query projection as w8i.I8W (spw 4); wkv: BF16 [T, >= 160] (index key 128 | head weights 32);
    cache: the index cache, uint8 [pages, 64, 132]. Returns (the E4M3 index query [T, 32, 128], the head weights
    [T, 32] BF16)."""
    T, ld, kld = p.shape[0], _ld(p), _ld(wkv)
    assert wq.spw == 4 and (wq.N, wq.K) == (4096, 1536) and T <= MAXT and cache.shape[1:] == (64, 132)
    q8 = torch.empty((T, 32, 128), dtype=torch.float8_e4m3fn, device=p.device)
    hw = torch.empty((T, 32), dtype=torch.bfloat16, device=p.device)
    _launches("dsaq_index", lambda r: _Idx(
        wq.q.data_ptr(), wq.s.data_ptr(), p.data_ptr() + 2 * r * ld, q_norm.data_ptr(), wkv.data_ptr() + 2 * r * kld,
        k_weight.data_ptr(), k_bias.data_ptr(), cache.data_ptr(), slots.data_ptr() + 8 * r, q8.data_ptr() + 4096 * r,
        hw.data_ptr() + 64 * r, cache.stride(0), min(STEP, T - r), ld, kld, eps, eps_k), T, p.device, keep=(q8, hw))
    return q8, hw
