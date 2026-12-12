"""K31_DECMOE=1 (docs/decode-moe.md): the routed experts of a decode call (1-24 rows) in a kernel of our own
(csrc/decmoe.cu, built into engine/band/libdecmoe.so), in MegaMoE's place: the same inputs (MegaMoE's symmetric buffer:
the rows' E4M3 codes and scales, the picks' rows and weights), the same weights (MXFP4 with 6-bit scale codes,
K31_SF6), the same BF16 output. Everything else (prompts, calls it cannot take) stays on MegaMoE."""
import ctypes
import os
import sys

import torch

from . import sf6

ON = os.environ.get("K31_DECMOE", "0") == "1"
PDL = os.environ.get("K31_PDL", "0") == "1"
LIB = os.environ.get("K31_DECMOE_LIB", "/engine/band/libdecmoe.so")
# K31_DECMOE_TRIG=1: the next kernel of the stream (a programmatic dependent) may be launched once this one's first GEMMs
# are done, about a quarter of the call before its end (0: at its end, as behind MegaMoE)
TRIG = os.environ.get("K31_DECMOE_TRIG", "0") == "1"
H, I, K = 3584, 3072, 16
MAXT = 24
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"lib": None, "n": 0, "said": set(), "scratch": {}}


class _Args(ctypes.Structure):
    """csrc/decmoe.cu Args, field by field."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "xsf", "idx", "w", "y", "h", "part", "done", "calls", "front", "latent",
                                               "stage", "ctr")] + \
               [(n, ctypes.c_ulonglong) for n in ("tag_f", "tag_l", "tag_s")] + \
               [("stamps", ctypes.c_void_p)] + \
               [(n, ctypes.c_longlong) for n in ("ldx", "ldsf", "ldi", "ldw", "ldy")] + \
               [(n, ctypes.c_int) for n in ("T", "shared", "trig")]


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        if so.decmoe_args_size() != ctypes.sizeof(_Args):
            raise RuntimeError(f"{LIB}: its arguments take {so.decmoe_args_size()} bytes, this module's "
                               f"{ctypes.sizeof(_Args)}: rebuild it (build.sh)")
        V, N = ctypes.c_void_p, ctypes.c_int
        so.decmoe_scratch.restype = ctypes.c_longlong
        so.decmoe_scratch.argtypes = [N, N]
        so.decmoe_maps.argtypes = [V, V, V, V, V, N]
        so.decmoe_map_h.argtypes = [V, V, N]
        so.decmoe_launch.argtypes = [V, V, V, N]
        if os.environ.get("K31_CARVEOUT", "0") == "1" and so.decmoe_carveout(100):
            raise RuntimeError(f"K31_CARVEOUT: {LIB} refused it")
        _S["lib"] = so
    return _S["lib"]


def scratch(dev, T: int):
    """The kernel's scratch for calls of up to 8 or 24 rows (one of each: a forward's calls run one after another), and
    the tensor map of its first buffer."""
    tt = 8 if T <= 8 else 24
    key = (str(dev), tt)
    s = _S["scratch"].get(key)
    if s is None:
        so = lib()
        n = [so.decmoe_scratch(i, tt) for i in range(4)]
        h = torch.empty(n[0], dtype=torch.uint8, device=dev)
        part, done, calls = (torch.zeros(v // 4, dtype=torch.int32, device=dev) for v in n[1:])
        m = ctypes.create_string_buffer(128)
        rc = so.decmoe_map_h(m, h.data_ptr(), tt)
        if rc:
            raise RuntimeError(f"K31_DECMOE: the scratch's tensor map: error {rc}")
        s = _S["scratch"][key] = (h, part, done, calls, m.raw)
    return s


def why_not(mod) -> str:
    """Why a layer's experts (a DeepGemmMegaMoEExperts) are not the kernel's, or ''."""
    six = getattr(mod, "_k31_sf6", None)
    if six is None:
        return "its scales are not 6-bit codes (K31_SF6)"
    w13, w2, c13, c2 = mod.w13_weight, mod.w2_weight, *six
    rows = w13.shape[0]
    if sf6.E0 != 96 or sf6.LAYOUT != 2:
        return f"6-bit codes of another form (E0 {sf6.E0}, layout {sf6.LAYOUT})"
    if tuple(w13.shape[1:]) != (2 * I, H // 2) or tuple(w2.shape[1:]) != (H, I // 2) or w13.element_size() != 1 or \
            w13.stride(0) != w13[0].numel() or w2.stride(0) != w2[0].numel():
        return f"weights of shape {tuple(w13.shape)}, {tuple(w2.shape)}"
    if tuple(c13.shape) != (rows, 48 * 28 * 384) or tuple(c2.shape) != (rows, 28 * 24 * 384) or \
            not c13.is_contiguous() or not c2.is_contiguous():
        return f"scale codes of shape {tuple(c13.shape)}, {tuple(c2.shape)}"
    if rows > 1024:
        return f"{rows} rows"
    return ""


def takes(mod) -> bool:
    """Whether the kernel computes this layer's experts (looked at once)."""
    ok = getattr(mod, "_k31_decmoe_ok", None)
    if ok is None:
        why = why_not(mod)
        ok = not why
        object.__setattr__(mod, "_k31_decmoe_ok", ok)
        if why and why not in _S["said"]:
            _S["said"].add(why)
            _LOG(f"K31_DECMOE: a layer's experts stay on MegaMoE: {why}")
    return ok


@torch.no_grad()
def distance(mod, forward, rows, dev, T: int = 5) -> float:
    """MegaMoE (forward: vLLM's DeepGemmMegaMoEExperts.forward) against this kernel on the same random rows of the
    latent, 16 picks each of the resident experts' rows `rows` (a range): the norm of the difference over the norm."""
    g = torch.Generator(device="cpu").manual_seed(T)
    x = (torch.randn(T, H, generator=g) * 0.5).to(dev, torch.bfloat16)
    ids = torch.stack([torch.randperm(len(rows), generator=g)[:K] + rows.start for _ in range(T)]).to(dev, torch.int32)
    w = torch.softmax(torch.randn(T, K, generator=g), -1).float().to(dev)
    a = forward(mod, x, w, ids, None).float()
    sb = mod.get_symm_buffer()                           # (its inputs, as that call's prep kernel wrote them)
    y = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    run(mod, T, (sb.x, sb.x_sf, sb.topk_idx, sb.topk_weights), y, shared=rows.start)
    return float((a - y.float()).norm() / a.norm())


def bind(mods, dev, forward=None, rows=None) -> None:
    """Before any graph is captured: the kernels' library, their scratch and the layers' tensor maps. forward, rows: the first layer's output is compared with MegaMoE's (distance)."""
    n, first = 0, None
    for mod in mods:
        if takes(mod):
            maps(mod)
            n += 1
            first = mod if first is None else first
    for T in (8, MAXT):
        scratch(dev, T)
    if first is not None and forward is not None and len(rows) >= K:
        rel = distance(first, forward, rows, dev)
        if not rel < 1e-2:                               # (about 3e-3: the two round in other places)
            raise RuntimeError(f"K31_DECMOE: five rows through a layer's experts: {rel:.2e} from MegaMoE's output")
        _LOG(f"K31_DECMOE: a layer's output for five rows is {rel:.1e} from MegaMoE's (relative L2 distance)")
    _LOG(f"K31_DECMOE: decode calls of 1-{MAXT} rows of {n} of {len(mods)} MoE layers on csrc/decmoe.cu "
         f"({lib().decmoe_smem(8) >> 10} KB of shared memory up to 8 rows, {lib().decmoe_smem(24) >> 10} KB above)")


def maps(mod) -> bytes:
    """The layer's four tensor maps, made once (and again if its tensors move)."""
    c13, c2 = mod._k31_sf6
    ptr = (mod.w13_weight.data_ptr(), c13.data_ptr(), mod.w2_weight.data_ptr(), c2.data_ptr(), mod.w13_weight.shape[0])
    hit = getattr(mod, "_k31_decmoe", None)
    if hit is None or hit[0] != ptr:
        m = ctypes.create_string_buffer(4 * 128)
        rc = lib().decmoe_maps(m, *ptr)
        if rc:
            raise RuntimeError(f"K31_DECMOE: a layer's tensor maps: error {rc}")
        hit = (ptr, m.raw)
        object.__setattr__(mod, "_k31_decmoe", hit)
    return hit[1]


def run(mod, T: int, views, y: torch.Tensor, shared: int = 0, words=None, stamps=None, trig=None, pdl=None) -> None:
    """One launch on the current stream: y [T, 3584] bf16 from MegaMoE's input views (the rows' codes, scales, the picks'
    rows and weights). shared: how many of a bank's first rows are staging rows (experts there come last). words:
    ((front, tag), (latent, tag), (stage, tag), counter) addresses, or None: the stream's order says that all is there."""
    x, xsf, ti, tw = views
    h, part, done, calls, mh = scratch(y.device, T)
    f, l, s, ctr = words if words is not None else ((None, 0), (None, 0), (None, 0), None)
    four = maps(mod)
    a = _Args(x.data_ptr(), xsf.data_ptr(), ti.data_ptr(), tw.data_ptr(), y.data_ptr(), h.data_ptr(), part.data_ptr(),
              done.data_ptr(), calls.data_ptr(), f[0], l[0], s[0], ctr, f[1], l[1], s[1], stamps, x.stride(0), xsf.stride(0),
              ti.stride(0), tw.stride(0), y.stride(0), T, shared, int(TRIG if trig is None else trig))
    m = ctypes.create_string_buffer(four + mh, 5 * 128)
    rc = lib().decmoe_launch(torch.cuda.current_stream().cuda_stream, ctypes.addressof(a), m, int(PDL if pdl is None else pdl))
    if rc:
        raise RuntimeError(f"K31_DECMOE: launch failed ({rc})")
    _S["n"] += 1
