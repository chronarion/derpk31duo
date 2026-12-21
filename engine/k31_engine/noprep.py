"""K31_MEGAMOE_NOPREP=1: MegaMoE's inputs without vLLM's prep kernel, for decode-size calls.

vLLM's DeepGemmMegaMoEExperts.forward launches `_prepare_megamoe_inputs_kernel` right before every MegaMoE call (the
last thing before MegaMoE in every layer window: 6.0 us after the latent down in windows that stage nothing, 3.0 after a
stage, R3 trace). It quantizes the latent rows to MXFP8 (E4M3 codes, one power-of-two scale byte per 32 values) into the
symmetric buffer's x / x_sf, and copies the call's row ids (int64) and routing weights (float32) into its topk_idx /
topk_weights (padding rows unrouted). Both halves move into kernels that run anyway:
  x half      the latent down-projection, w8a16's split-K W8A16 GEMM (BN 32 = one scale group per program): the program
              that writes a tile's bf16 output also writes the tile's FP8 codes and scale bytes, computed from those
              bf16 values by vLLM's own Triton function (_quantize_fp8_groups, the prep kernel's): prep's bytes.
              With the latent down on the int8 GEMV (fast's routed_expert_down_proj:w8i; derpk31duo, round 7): k31i8's
              dense_i8_rows_mx, dense_i8's bits with the same quantization in its leader's epilogue (1..8 rows).
  index half  the plan kernel (csrc/noprep_plan.cu, one CTA): vLLM's sigmoid grouped top-k for one group with its
              arithmetic (K31_NOPREP_TOPK=1, the default: it replaces vLLM's top-k launch after the router GEMV; 0 keeps
              vLLM's top-k kernel), unitk's plan (row ids, stage list, residency inputs) and the routing inputs in
              MegaMoE's layout.
              K31_NOPREP_UNITK=1 (round 7, FC1's PLAN4: the one-CTA plan kernel with the top-k took 9.6 us at 5 rows
              against 7.2 for vLLM's top-k + unitk): vLLM's top-k, then the hook's own unitk launch (every served
              option, the served plan) also writes the index half (unitk.plan's mm); the plan kernel does not run.
              K31_NOPREP_FRONT=1 (docs/front.md): the whole routing chain in one CTA (csrc/k31front.cu): the top-k, the
              lockstep's owner mask, unitk's plan (with the options the lockstep serves: a staging cap, the pending
              rows with integer weights and the ids before the mask) and the index half. The hook then launches
              neither vLLM's top-k, nor the mask, nor unitk for the call.
MegaMoE is then launched directly (the arguments of vLLM's forward without the prep step). MegaMoE gets the same bytes
(tests/test_noprep.py on the GPU; at bind the first eligible MoE layer is checked against vLLM's kernels on random rows,
K31_NOPREP_CHECK=1, and any difference turns the path off, or only the top-k part, with one log line).
The plan kernel follows K31_STAGE_ALL=1 (unitk's ALLROWS rule): every non-resident pick of an expert that
holds a slot uses the slot. The flag is read at start-up: decode calls are captured in CUDA graphs.

Scope: the one-round decode path (T <= 16) with K31_SHARED_SIDE=3 (the hook's deferred latent-down join, where this
module computes the latent down), mode staged, no deferral, MegaMoE MXFP4 (MXFP8 dispatch) without a fused shared
expert, EPLB or a capture hook, the latent down on the split-K W8A16 kernel (not Marlin, K31_W8_A8=0) or the int8 GEMV
(1..8 rows), calls not split by K31_DECODE_SPLIT nor joint (the hook does not begin those). Every other call
keeps vLLM's prep (which rewrites all four inputs), so mixing paths within a step is safe.
"""
import ctypes
import os
import sys

import torch
import triton
import triton.language as tl

from . import w8a16

try:                                    # the prep kernel's quantization, a Triton function (a stand-in without a GPU)
    from vllm.model_executor.layers.fused_moe.prepare_megamoe import _quantize_fp8_groups
except Exception:                       # noqa: BLE001
    _quantize_fp8_groups = None

MODE = os.environ.get("K31_MEGAMOE_NOPREP", "0") == "1"
UNITK = os.environ.get("K31_NOPREP_UNITK", "0") == "1"
TOPK = os.environ.get("K31_NOPREP_TOPK", "1") == "1" and not UNITK
FRONT = os.environ.get("K31_NOPREP_FRONT", "0") == "1" and not UNITK
CHECK = os.environ.get("K31_NOPREP_CHECK", "1") == "1"
PDL = os.environ.get("K31_PDL", "0") == "1"
STAGE_ALL = os.environ.get("K31_STAGE_ALL", "0") == "1"     # unitk.plan's ALLROWS default
E, K, LATENT, HIDDEN, GROUP = 896, 16, 3584, 7168, 32
ACTIVE = [MODE]                 # cleared at bind if the check finds a difference
TOPK_ON = [TOPK]
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_CALL: dict = {"idx": -1}       # the decode call in flight: set at its router, taken by the experts' forward
_STATIC: dict = {}              # layer idx -> reason it is not eligible ("" = eligible), static checks
_VIEWS: dict = {}               # layer idx -> MegaMoE's input views (x, x_sf, topk_idx, topk_weights) or None
_SEEN = {"calls": 0, "direct": 0}


# ------------------------------------------------------------------------------ x half: the latent down's epilogue
@triton.jit
def _mx_store(out, rm, rn, pn, M, N, xq_ptr, xq_sm, xs_ptr, xs_sm, xs_sk, BM: tl.constexpr, BN: tl.constexpr):
    """MXFP8 of a finished [BM, BN] bf16 tile (BN / 32 scale groups of each row) into MegaMoE's x / x_sf, by vLLM's
    _quantize_fp8_groups (UE8M0, group 32) as the prep kernel calls it: codes at x[row, col], the scale byte of group
    g at byte g % 4 of x_sf's int32 word (row, g // 4) (little-endian packing, four groups per word)."""
    fp8, _qs, exp = _quantize_fp8_groups(out.to(tl.float32), BM, BN, 32, True)
    tl.store(xq_ptr + rm[:, None] * xq_sm + rn[None, :], fp8, mask=(rm[:, None] < M) & (rn[None, :] < N))
    G: tl.constexpr = BN // 32
    gi = pn * G + tl.arange(0, G)
    xs8 = xs_ptr.to(tl.pointer_type(tl.uint8))
    off = (rm[:, None] * xs_sm + (gi[None, :] // 4) * xs_sk) * 4 + gi[None, :] % 4
    tl.store(xs8 + off, exp.to(tl.uint8), mask=(rm[:, None] < M) & (gi[None, :] * 32 < N))


@triton.jit
def _w8a16_mx(x_ptr, q_ptr, s_ptr, ws_ptr, cnt_ptr, y_ptr, M, N, K, NG, sxm, xq_ptr, xq_sm, xs_ptr, xs_sm, xs_sk,
              BM: tl.constexpr, BN: tl.constexpr, KCH: tl.constexpr, SPLIT: tl.constexpr):
    """w8a16._w8a16 with W16 = NORM = RES = A8 = 0, statement for statement (the bf16 output is the same), plus the
    MXFP8 epilogue in the program that writes each output tile."""
    tl.extra.cuda.gdc_wait()                     # the previous kernel's writes (x, a reused workspace) are visible
    tl.extra.cuda.gdc_launch_dependents()        # the next kernel may launch and run up to its own wait
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    rn = pn * BN + tl.arange(0, BN)
    rm = tl.program_id(2) * BM + tl.arange(0, BM)
    rg = tl.arange(0, 128)
    nm = rn < N
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for g in tl.range(0, KCH // 128):
        k0 = pk * KCH + g * 128
        km = (k0 + rg) < K
        x = tl.load(x_ptr + rm[:, None] * sxm + k0 + rg[None, :], mask=(rm[:, None] < M) & km[None, :], other=0.0)
        w = tl.load(q_ptr + rn[:, None] * K + k0 + rg[None, :], mask=nm[:, None] & km[None, :], other=0.0)
        part = tl.dot(x, tl.trans(w.to(tl.bfloat16)))                 # [BM, BN] float32
        sc = tl.load(s_ptr + rn * NG + (k0 // 128), mask=nm & ((k0 // 128) < NG), other=0.0).to(tl.float32)
        acc += part * sc[None, :]
    if SPLIT == 1:
        out = acc.to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + rm[:, None] * N + rn[None, :], out, mask=(rm[:, None] < M) & nm[None, :])
        _mx_store(out, rm, rn, pn, M, N, xq_ptr, xq_sm, xs_ptr, xs_sm, xs_sk, BM, BN)
    else:
        tl.store(ws_ptr + (pk * BM + rm[:, None]) * N + rn[None, :], acc, mask=(rm[:, None] < M) & nm[None, :])
        tl.debug_barrier()
        old = tl.atomic_add(cnt_ptr + pn, 1, sem="acq_rel", scope="gpu")
        if old == SPLIT - 1:                                              # the last slice of this N tile: sum in order
            tot = tl.zeros([BM, BN], dtype=tl.float32)
            for j in tl.range(0, SPLIT):
                tot += tl.load(ws_ptr + (j * BM + rm[:, None]) * N + rn[None, :],
                               mask=(rm[:, None] < M) & nm[None, :], other=0.0, cache_modifier=".cg")
            out = tot.to(y_ptr.dtype.element_ty)
            tl.store(y_ptr + rm[:, None] * N + rn[None, :], out, mask=(rm[:, None] < M) & nm[None, :])
            _mx_store(out, rm, rn, pn, M, N, xq_ptr, xq_sm, xs_ptr, xs_sm, xs_sk, BM, BN)
            tl.atomic_xchg(cnt_ptr + pn, 0, sem="relaxed", scope="gpu")


def linear_mx(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, xq: torch.Tensor, xsf: torch.Tensor) -> torch.Tensor:
    """w8a16.linear(x, q, s) for M <= 16 rows (same config, grid, workspace and bf16 output), and the output's MXFP8
    into xq (float8_e4m3fn [>= M, N], unit column stride) and xsf (int32 [>= M, N / 128], four scale bytes per word)."""
    M, Kd = x.shape
    N = q.shape[0]
    assert M <= 16 and q.shape[1] == Kd and s.shape == (N, Kd // w8a16.GK) and x.stride(1) == 1 and \
        (M == 1 or x.stride(0) >= Kd)
    assert xq.dtype == torch.float8_e4m3fn and xq.stride(1) == 1 and xsf.dtype == torch.int32 and \
        xq.shape[0] >= M and xsf.shape[0] >= M and xq.shape[1] == N and xsf.shape[1] * 128 == N
    cfg = w8a16.config(M, N, Kd)
    BN, KCH, SPLIT = cfg[:3]
    nw, ns = (cfg[3], cfg[4]) if len(cfg) > 3 else (4, 3)
    assert BN % GROUP == 0 and N % BN == 0, f"w8a16 config {cfg}: BN must be whole scale groups"
    sxm = x.stride(0) if M > 1 else Kd
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    nt = triton.cdiv(N, BN)
    ws, cnt = w8a16._workspace(x.device, torch.cuda.current_stream().cuda_stream, SPLIT, 16, N, nt)
    _w8a16_mx[(nt, SPLIT)](x, q, s, ws, cnt, out, M, N, Kd, Kd // w8a16.GK, sxm, xq, xq.stride(0), xsf, xsf.stride(0),
                           xsf.stride(1), BM=16, BN=BN, KCH=KCH, SPLIT=SPLIT, num_warps=nw, num_stages=ns,
                           launch_pdl=w8a16.PDL)
    return out


# ------------------------------------------------------------------------------ index half: the plan kernel
_MOD: list = []


def _module():
    if not _MOD:
        from torch.utils.cpp_extension import load
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.3a")
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "noprep_plan.cu")
        # no fast math: vLLM's top-k (_moe_C) divides and adds with IEEE rounding and keeps denormals
        _MOD.append(load(name="k31_noprep_plan", sources=[src], verbose=False,
                         extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_103a,code=sm_103a"]))
    return _MOD[0]


def _ptr(t) -> int:
    return 0 if t is None else t.data_ptr()


def plan_kernel(T: int, row_map, bank_map, strong: int, S: int, resmax: int, mm_idx, mm_w, *, logits=None, bias=None,
                renorm: bool = True, scale: float = 1.0, ids=None, w=None, score=None, lam: float = 1.0, stats=None,
                pend=None, pad=None, allrows: bool = None):
    """One launch. With logits (float32 [T, 896] contiguous) and bias: vLLM's top-k in the kernel; else ids (int32
    [T, 16]) and w (float32 [T, 16]) from vLLM's top-k. Writes MegaMoE's mm_idx (int64 [>= T, 16]) / mm_w (float32
    [>= T, 16]) rows 0..T-1 (pad: bool [T] or None, vLLM's is_padding) and the residency inputs when score is given
    (unitk.plan's score / lam / stats / pend). allrows (default K31_STAGE_ALL): unitk's ALLROWS rule. Returns
    (weights, expert ids, row ids, stage list); the first two are the inputs when the top-k is not in the kernel."""
    allrows = STAGE_ALL if allrows is None else bool(allrows)
    use_topk = logits is not None
    dev = row_map.device
    rows = torch.empty((T, K), dtype=torch.int32, device=dev)
    stage = torch.empty(16, dtype=torch.int32, device=dev)
    if use_topk:
        assert logits.dtype == torch.float32 and logits.is_contiguous() and tuple(logits.shape) == (T, E)
        assert bias.dtype == torch.float32 and bias.numel() == E and bias.is_contiguous()
        out_w = torch.empty((T, K), dtype=torch.float32, device=dev)
        out_ids = torch.empty((T, K), dtype=torch.int32, device=dev)
    else:
        out_ids = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.int().contiguous()
        out_w = w if w.dtype == torch.float32 and w.is_contiguous() else w.float().contiguous()
    assert mm_idx.dtype == torch.int64 and mm_w.dtype == torch.float32 and mm_idx.stride(1) == 1 and mm_w.stride(1) == 1
    assert pad is None or (pad.dtype == torch.bool and pad.dim() == 1)
    acc = score is not None and pend is not None
    pid, pw, pt = pend if acc else (None, None, None)
    ptrs = [_ptr(logits), _ptr(bias), 0 if use_topk else _ptr(out_ids), 0 if use_topk else _ptr(out_w), _ptr(row_map),
            _ptr(bank_map), _ptr(score), _ptr(stats if score is not None else None), _ptr(pid), _ptr(pw), _ptr(pt),
            _ptr(pad), _ptr(out_w) if use_topk else 0, _ptr(out_ids) if use_topk else 0, _ptr(rows), _ptr(stage),
            _ptr(mm_idx), _ptr(mm_w)]
    ints = [T, int(strong), int(S), int(resmax), int(bool(renorm)), K, mm_idx.stride(0), mm_w.stride(0),
            pad.stride(0) if pad is not None else 0, int(use_topk), int(PDL), int(allrows)]
    _module().plan(ptrs, ints, float(scale), float(lam ** T))      # unitk: decay = float(lam ** T) as a float32
    return out_w, out_ids, rows, stage


# ------------------------------------------------------------------------------ K31_NOPREP_FRONT: one kernel
class _Front(ctypes.Structure):
    """csrc/k31front.cu's FrontArgs."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("logits", "bias", "mine", "row_map", "bank_map", "stats", "pid", "pw",
                                               "pt", "pad", "out_w", "out_ids", "rows", "stage", "mm_idx", "mm_w")] + \
        [(n, ctypes.c_longlong) for n in ("mm_idx_sm", "mm_w_sm", "pad_sm")] + \
        [(n, ctypes.c_int) for n in ("T", "strong", "S", "resmax", "renorm", "cap", "allrows", "pw_int", "psrc")] + \
        [("scale", ctypes.c_float)] + [(n, ctypes.c_void_p) for n in ("seg", "gst", "band_map", "served", "bstats")] + \
        [("prior", ctypes.c_float * 8), ("prior_on", ctypes.c_int), ("ne", ctypes.c_int)] + \
        [("done", ctypes.c_void_p), ("seq_ctr", ctypes.c_void_p), ("done_tag", ctypes.c_ulonglong),
         ("acc", ctypes.c_void_p), ("acc_fx", ctypes.c_int), ("acc_bits", ctypes.c_int), ("acc_n", ctypes.c_int),
         ("hint2", ctypes.c_int), ("stamps", ctypes.c_void_p), ("stamp_mask", ctypes.c_uint32), ("pad2", ctypes.c_uint32),
         ("early", ctypes.c_void_p)]


_FLIB: dict = {}


def _flib():
    if "l" not in _FLIB:
        l = ctypes.CDLL(os.environ.get("K31_FRONT_LIB", "/engine/band/libk31front.so"))
        l.k31_front.argtypes = [ctypes.POINTER(_Front), ctypes.c_int, ctypes.c_void_p]
        if hasattr(l, "k31_front_joint"):
            l.k31_front_joint.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        if l.k31_front_args_bytes() != ctypes.sizeof(_Front):
            raise RuntimeError(f"noprep: libk31front.so's arguments are {l.k31_front_args_bytes()} B, this module's "
                               f"{ctypes.sizeof(_Front)} B (rebuild it: ./build.sh)")
        if os.environ.get("K31_CARVEOUT", "0") == "1" and l.k31_front_carveout(100):   # (hq.py)
            raise RuntimeError("K31_CARVEOUT: libk31front.so's kernels did not take it")
        _FLIB["l"] = l
    return _FLIB["l"]


def front_ok(T: int, logits, bias, strong: int) -> bool:
    """The front kernel takes these router outputs (else vLLM's top-k and the rest run as before)."""
    return 1 <= T <= 8 and strong <= 4 and logits.dtype == torch.float32 and logits.is_contiguous() and \
        tuple(logits.shape) == (T, E) and bias.dtype == torch.float32 and bias.is_contiguous() and \
        bias.numel() == E and logits.data_ptr() % 16 == 0 and bias.data_ptr() % 16 == 0


def acc_ok(T: int, bias, strong: int) -> bool:
    """... with the router's sums of K31_HQ in place of its logits."""
    return 1 <= T <= 8 and strong <= 4 and bias.dtype == torch.float32 and bias.is_contiguous() and bias.numel() == E \
        and bias.data_ptr() % 16 == 0


def front_kernel(T: int, row_map, bank_map, strong: int, S: int, resmax: int, mm_idx, mm_w, logits, bias,
                 renorm: bool, scale: float, mine=None, stats=None, pend=None, psrc: bool = False, pad=None,
                 cap: int = None, allrows: bool = None, band: dict = None, done: tuple = None, acc: tuple = None,
                 stamps: tuple = None, early: int = None):
    """One launch: vLLM's top-k on logits (float32 [T, 896]) and bias, the owner mask (mine: int8 [896] or None),
    unitk's plan and MegaMoE's mm_idx / mm_w rows 0 .. T - 1 (pad: bool [T] or None); with stats (int32 [4]) and pend
    (ids int32 [16, 16], weights float32 or int64 [16, 16], rows int32 [1]) the residency's pending rows (psrc: the
    ids before the mask). band (K31_FRONT_HINT): the RTX band's plan and hint too: seg and gst (addresses), band_map,
    served, stats (tensors or None), prior (8 c_floats) or None, ne. done (K31_BAND_SEND_AUX): (the word's address, the
    forward counter's, the tag): the word gets the call's sequence once the picks are out. acc (K31_HQ, logits None):
    the router's sums (int64 [8, 896]) and their layout (hq.py), which the kernel polls until they are complete. stamps
    (with acc and done): the address of the call's row of the lockstep's phase stamps, its mask. early (K31_FRONT_EARLY,
    with done): the address of a word of its own that gets done's sequence as soon as the ids and weights are
    out, before the rows and MegaMoE's index half (front_early). Returns (weights, ids after the mask, row ids, stage
    list)."""
    dev = row_map.device
    allrows = STAGE_ALL if allrows is None else bool(allrows)
    rows = torch.empty((T, K), dtype=torch.int32, device=dev)
    stage = torch.empty(16, dtype=torch.int32, device=dev)
    out_w = torch.empty((T, K), dtype=torch.float32, device=dev)
    out_ids = torch.empty((T, K), dtype=torch.int32, device=dev)
    assert mm_idx.dtype == torch.int64 and mm_w.dtype == torch.float32 and mm_idx.stride(1) == 1 and mm_w.stride(1) == 1
    assert pad is None or (pad.dtype == torch.bool and pad.dim() == 1)
    assert mine is None or (mine.dtype == torch.int8 and mine.is_contiguous() and mine.numel() == E)
    pid, pw, pt = pend if stats is not None else (None, None, None)
    a = _Front(_ptr(logits) or None, _ptr(bias), _ptr(mine) or None, _ptr(row_map), _ptr(bank_map), _ptr(stats) or None,
               _ptr(pid) or None, _ptr(pw) or None, _ptr(pt) or None, _ptr(pad) or None, _ptr(out_w), _ptr(out_ids),
               _ptr(rows), _ptr(stage), _ptr(mm_idx), _ptr(mm_w), mm_idx.stride(0), mm_w.stride(0),
               pad.stride(0) if pad is not None else 0, T, int(strong), int(S), int(resmax), int(bool(renorm)),
               16 if cap is None else int(cap), int(allrows),
               int(pw is not None and pw.dtype == torch.int64), int(bool(psrc)), float(scale))
    if band is not None:
        a.seg, a.gst, a.band_map = band["seg"], band["gst"], _ptr(band["band_map"])
        a.served, a.bstats, a.ne = _ptr(band["served"]) or None, _ptr(band["stats"]) or None, int(band["ne"])
        a.hint2 = int(band.get("door", False))           # K31_BAND_HINT_DOOR
        if band["prior"] is not None:
            a.prior, a.prior_on = band["prior"], 1
    if done is not None:
        a.done, a.seq_ctr, a.done_tag = done
        if early is not None:
            if int(early) == int(done[0]):
                raise ValueError("noprep: the early word (K31_FRONT_EARLY) needs a word of its own, not done's")
            a.early = int(early)
    if acc is not None:
        a.acc, (a.acc_fx, a.acc_bits, a.acc_n) = acc[0].data_ptr(), acc[1]
        if stamps is not None and done is not None:
            a.stamps, a.stamp_mask = stamps
    rc = _flib().k31_front(ctypes.byref(a), int(PDL), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"noprep: the front kernel's launch failed ({rc})")
    return out_w, out_ids, rows, stage


def joint_ok(moe, T: int) -> bool:
    """K31_JOINT_FRONT: the front kernel can take a decode batch of this layer (the router's outputs apart: front_ok)."""
    st = getattr(getattr(moe, "experts", None), "_k31", None)
    return FRONT and st is not None and st.row_map is not None and hasattr(_flib(), "k31_front_joint") and T <= 32 and \
        moe.num_expert_group == 1 and moe.topk_group == 1 and moe.moe_router_activation_func == "sigmoid" and \
        not (st.score is not None and getattr(st, "pend", None) is None) and st.strong <= 4 and _padding(T) is not False


# K31_MANY_NOPREP=1 (docs/many-rows.md): a decode batch of 9-24 rows without vLLM's prep kernel: its latent down-projection
# (k31i8's dense_i8_rows_mx, tiles of 8 rows) writes MegaMoE's x half in its epilogue, the joint front the index half
MANY = os.environ.get("K31_MANY_NOPREP", "0") == "1"
MANY_MAX = 24


def many_views(moe, T: int):
    """K31_MANY_NOPREP: MegaMoE's input views for a decode batch of T rows of this layer, or None: it keeps prep."""
    from . import w8i
    mod = getattr(moe, "experts", None)
    st = getattr(mod, "_k31", None)
    i8 = getattr(getattr(moe, "routed_expert_down_proj", None), "_k31_i8", None)
    if not MANY or not MODE or st is None or i8 is None or not 8 < T <= MANY_MAX or i8[1] != LATENT or \
            i8[0].K != HIDDEN or i8[0].spw != 4 or not hasattr(w8i._lib(), "dense_i8_rows_mx"):
        return None
    if st.idx not in _STATIC:
        _STATIC[st.idx] = _static(moe, st)
    if _STATIC[st.idx] or mod.capture_fn is not None or mod.eplb_state.logical_to_physical_map is not None:
        return None
    v = _views(mod, st.idx)
    return v if v is not None and min(t.shape[0] for t in v) >= T else None


def latent_many(moe, h, views):
    """K31_MANY_NOPREP: the latent down-projection of a decode batch with MegaMoE's x half."""
    from . import w8i
    x = h.reshape(-1, HIDDEN).to(torch.bfloat16).contiguous()
    iw = moe.routed_expert_down_proj._k31_i8[0]
    y = torch.empty((x.shape[0], LATENT), dtype=torch.bfloat16, device=x.device)
    w8i._lib().dense_i8_rows_mx(x, iw.q, iw.s, y, views[0], views[1], iw.spw)
    return y


def megamoe_many(mod, x: torch.Tensor):
    """K31_MANY_NOPREP: MegaMoE on inputs that latent_many and the joint front have written."""
    return megamoe(mod, {"x": True, "index": True, "T": x.shape[0]}, x)


def front_joint(moe, blocks: list, logits: list, slots: list, T: int, mine=None, psrc: bool = False, views=None):
    """K31_JOINT_FRONT: front_kernel for a decode batch of several requests in one launch, one block per verify block:
    blocks[j] = (its rows' range in the batch), logits[j] = its rows' router logits [b - a, 896], slots[j] = its first
    staging row; mine / psrc as front_kernel's. views: MegaMoE's input views, whose routing half the kernel then writes (else
    vLLM's prep kernel does). Returns
    (weights [T, 16], ids after the mask [T, 16], row ids [T, 16], stage lists [blocks, 16]) for the batch."""
    st = moe.experts._k31
    bias, dev, nb = moe.gate.e_score_correction_bias.data, st.row_map.device, len(blocks)
    rows = torch.empty((T, K), dtype=torch.int32, device=dev)
    stage = torch.empty((nb, 16), dtype=torch.int32, device=dev)
    out_w = torch.empty((T, K), dtype=torch.float32, device=dev)
    out_ids = torch.empty((T, K), dtype=torch.int32, device=dev)
    pad = _padding(T)
    stats = st.stats if st.score is not None else None
    pid, pw, pt = st.pend if stats is not None else (None, None, None)
    assert mine is None or (mine.dtype == torch.int8 and mine.is_contiguous() and mine.numel() == E)
    assert pid is None or (pid.shape[0] >= T and pid.is_contiguous() and pw.is_contiguous())
    arr = (_Front * nb)()
    for j, ((a, b), lg, s0) in enumerate(zip(blocks, logits, slots)):
        if not front_ok(b - a, lg, bias, st.strong):
            raise RuntimeError(f"noprep: the joint front cannot take router logits {tuple(lg.shape)} {lg.dtype}")
        off = a * K
        arr[j] = _Front(_ptr(lg), _ptr(bias), _ptr(mine) or None, _ptr(st.row_map), _ptr(st.bank_map), _ptr(stats) or None,
                        _ptr(pid) + 4 * off if pid is not None else None,
                        _ptr(pw) + pw.element_size() * off if pw is not None else None,
                        _ptr(pt) if pt is not None and j == nb - 1 else None,
                        _ptr(pad) + a * pad.stride(0) if pad is not None else None, _ptr(out_w) + 4 * off,
                        _ptr(out_ids) + 4 * off, _ptr(rows) + 4 * off, _ptr(stage) + 64 * j,
                        *((None, None, 0, 0) if views is None else
                          (_ptr(views[2]) + 8 * a * views[2].stride(0), _ptr(views[3]) + 4 * a * views[3].stride(0),
                           views[2].stride(0), views[3].stride(0))),
                        pad.stride(0) if pad is not None else 0, b - a, int(st.strong), int(s0), int(st.resmax),
                        int(bool(moe.moe_renormalize)), 16 if st.stage_cap is None else int(st.stage_cap),
                        int(STAGE_ALL), int(pw is not None and pw.dtype == torch.int64), int(bool(psrc)),
                        float(moe.routed_scaling_factor))
    rc = _flib().k31_front_joint(ctypes.byref(arr), nb, T, int(PDL), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"noprep: the joint front kernel's launch failed ({rc})")
    return out_w, out_ids, rows, stage


# ------------------------------------------------------------------------------ eligibility, the call protocol
def _static(moe, st) -> str:
    """Why this layer cannot take the path ("" = it can); checks that do not touch MegaMoE's symmetric buffer."""
    mod = moe.experts
    fmt = getattr(mod, "weight_format", None)
    if fmt is None or fmt.kernel != "fp8_fp4_mega_moe" or fmt.name != "mxfp4":
        return f"MegaMoE format {getattr(fmt, 'name', None)}"
    hq = fmt.hidden_quant
    if hq is None or hq.dtype != torch.float8_e4m3fn or hq.scale.group_shape.col != GROUP or \
            hq.scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        return f"dispatch quantization {hq}"
    if mod.has_fused_shared_experts or mod.shared_spec is not None:
        return "fused shared expert"
    if int(mod.hidden_size) != LATENT or int(mod.top_k) != K:
        return "shape"
    down = getattr(moe, "routed_expert_down_proj", None)
    if down is None or getattr(down, "bias", None) is not None:
        return "no latent down-projection (or a biased one)"
    i8 = getattr(down, "_k31_i8", None)
    if i8 is not None:                           # the int8 GEMV (fast): its twin with the MXFP8 epilogue writes x
        return "" if _i8_mx_ok(i8) else ("latent down on the int8 GEMV, but k31i8.so has no dense_i8_rows_mx (rebuild "
                                         "it) or the weight is not 3584 x 7168 at SPW 2 / 4")
    if any(getattr(down, a, None) is not None for a in ("_k31_c8", "_k31_m4", "_k31_dg4")):
        return "latent down not on W8A16 or the int8 GEMV"
    w8 = getattr(down, "_k31_w8", None)
    if w8 is None or not isinstance(w8[0], torch.Tensor) or w8[1] is None or w8a16.A8 != 0:
        return "latent down not on the split-K W8A16 kernel (Marlin, other format or K31_W8_A8)"
    q = w8[0]
    if tuple(q.shape) != (LATENT, HIDDEN):
        return f"latent down shape {tuple(q.shape)}"
    BN = w8a16.config(16, LATENT, HIDDEN)[0]
    if BN % GROUP or LATENT % BN:
        return f"latent down config BN {BN}"
    return ""


def _i8_mx_ok(i8) -> bool:
    """The int8 latent down (w8i.I8W, N) can take dense_i8_rows_mx: the shape and the library entry point."""
    try:
        from . import w8i
        iw, N = i8
        return N == LATENT and iw.K == HIDDEN and iw.spw in (2, 4) and hasattr(w8i._lib(), "dense_i8_rows_mx")
    except Exception:                            # noqa: BLE001
        return False


def _views(mod, idx: int):
    """MegaMoE's four routing inputs of the layer's symmetric buffer (the hook's shared buffer view), checked once."""
    if idx not in _VIEWS:
        v = None
        try:
            sb = mod.get_symm_buffer()
            x, xsf, ti, tw = sb.x, sb.x_sf, sb.topk_idx, sb.topk_weights
            if x.dtype == torch.float8_e4m3fn and x.dim() == 2 and x.shape[1] == LATENT and x.stride(1) == 1 and \
                    xsf.dtype == torch.int32 and xsf.dim() == 2 and xsf.shape[1] * 128 == LATENT and \
                    ti.dtype == torch.int64 and ti.dim() == 2 and ti.shape[1] == K and ti.stride(1) == 1 and \
                    tw.dtype == torch.float32 and tw.dim() == 2 and tw.shape[1] == K and tw.stride(1) == 1 and \
                    min(x.shape[0], xsf.shape[0], ti.shape[0], tw.shape[0]) >= 16:
                v = (x, xsf, ti, tw)
            else:
                _LOG(f"noprep: layer {idx}: MegaMoE's input views are not the expected layout "
                     f"(x {x.dtype} {tuple(x.shape)}, x_sf {xsf.dtype} {tuple(xsf.shape)}, topk_idx {ti.dtype}, "
                     f"topk_weights {tw.dtype}): prep stays")
        except Exception as ex:                  # noqa: BLE001
            _LOG(f"noprep: layer {idx}: no MegaMoE input views ({ex}): prep stays")
        _VIEWS[idx] = v
    return _VIEWS[idx]


def _padding(T: int):
    """vLLM's forward: the forward context's is_padding[:T] when VLLM_MOE_SKIP_PADDING, else None; False = a mask this
    module does not read (not bool)."""
    from vllm import envs
    if not envs.VLLM_MOE_SKIP_PADDING:
        return None
    from vllm.forward_context import get_forward_context, is_forward_context_available
    if not is_forward_context_available():
        return None
    p = get_forward_context().is_padding
    if p is None:
        return None
    p = p[:T]
    return p if p.dtype == torch.bool and p.dim() == 1 else False


def begin(moe, h, allowed: bool, slots: int) -> bool:
    """At the router of a decode-size call (hook._router_down_nojoin): whether it takes the path. The predicate is the
    hook's one-round branch, so the experts' forward of this call always takes that branch."""
    _CALL["idx"] = -1
    if not (ACTIVE[0] and allowed) or h.dim() != 2:
        return False
    mod = getattr(moe, "experts", None)
    st = getattr(mod, "_k31", None)
    if st is None or st.row_map is None:
        return False
    T = h.shape[0]
    if not (1 <= T <= 16 and (torch.cuda.is_current_stream_capturing() or T * st.strong <= slots)):
        return False
    if T > 8 and getattr(getattr(moe, "routed_expert_down_proj", None), "_k31_i8", None) is not None:
        return False                             # dense_i8_rows_mx takes 1..8 rows
    if st.idx not in _STATIC:
        _STATIC[st.idx] = _static(moe, st)
    if _STATIC[st.idx] or mod.capture_fn is not None or mod.eplb_state.logical_to_physical_map is not None:
        return False
    views = _views(mod, st.idx)
    pad = _padding(T)
    if views is None or pad is False or h.dtype != torch.bfloat16:
        return False
    _CALL.update(idx=st.idx, T=T, x=False, index=False, plan=None, pad=pad, views=views, front=False, hinted=False, done=None)
    _SEEN["calls"] += 1
    return True


def route(moe, h, logits, lam: float):
    """K31_NOPREP_TOPK: in place of vLLM's grouped top-k after the router GEMV: the plan kernel (top-k + unitk + the
    index half). Returns the router's (weights, ids) as vLLM's top-k would, or None (vLLM's top-k runs)."""
    c = _CALL
    if c["idx"] < 0 or not TOPK_ON[0] or logits.dtype != torch.float32 or not logits.is_contiguous() or \
            tuple(logits.shape) != (c["T"], E):
        return None
    if not (moe.num_expert_group == 1 and moe.topk_group == 1 and moe.moe_router_activation_func == "sigmoid"):
        return None
    bias = moe.gate.e_score_correction_bias.data
    if bias.dtype != torch.float32 or not bias.is_contiguous():
        return None
    st = moe.experts._k31
    _, _, ti, tw = c["views"]
    w, ids, rows, stage = plan_kernel(c["T"], st.row_map, st.bank_map, st.strong, st.slot_base, st.resmax, ti, tw,
                                      logits=logits, bias=bias, renorm=moe.moe_renormalize,
                                      scale=moe.routed_scaling_factor, score=st.score, lam=lam, stats=st.stats,
                                      pend=getattr(st, "pend", None), pad=c["pad"])
    c["plan"] = (rows, stage)
    c["index"] = True
    return w, ids


def front(moe, logits, mine=None, psrc: bool = False, band: dict = None, done: tuple = None, acc: tuple = None,
          stamps: tuple = None, early: int = None):
    """K31_NOPREP_FRONT: route(), with the lockstep's owner mask (mine: this station's int8 [896] row of it, or None)
    and, for the replicated residency plan, the pending ids before it (psrc); band (K31_FRONT_HINT: front_kernel's):
    the band's plan and hint (hinted() is then true for the call); done (K31_BAND_SEND_AUX: front_kernel's): the word the
    band's send waits for (said() returns it). Returns the router's (weights, ids after the mask), or None: nothing
    launched, vLLM's top-k and the rest run as before."""
    c = _CALL
    if c["idx"] < 0:
        return None
    st = moe.experts._k31
    bias = moe.gate.e_score_correction_bias.data
    pend = getattr(st, "pend", None)
    if not (moe.num_expert_group == 1 and moe.topk_group == 1 and moe.moe_router_activation_func == "sigmoid") or \
            not (front_ok(c["T"], logits, bias, st.strong) if acc is None else acc_ok(c["T"], bias, st.strong)) or \
            (st.score is not None and pend is None):
        return None
    _, _, ti, tw = c["views"]
    w, ids, rows, stage = front_kernel(c["T"], st.row_map, st.bank_map, st.strong, st.slot_base, st.resmax, ti, tw,
                                       logits, bias, moe.moe_renormalize, moe.routed_scaling_factor, mine=mine,
                                       stats=st.stats if st.score is not None else None, pend=pend, psrc=psrc,
                                       pad=c["pad"], cap=st.stage_cap, band=band, done=done, acc=acc, stamps=stamps,
                                       early=early)
    c.update(plan=(rows, stage), index=True, front=True, hinted=band is not None, done=done, early=early)
    return w, ids


def front_ready(moe) -> bool:
    """K31_HQ, behind begin(): front() will take this call with the router's sums (its checks, before the kernel that
    makes the sums is launched)."""
    c = _CALL
    if c["idx"] < 0:
        return False
    st = moe.experts._k31
    return moe.num_expert_group == 1 and moe.topk_group == 1 and moe.moe_router_activation_func == "sigmoid" and \
        acc_ok(c["T"], moe.gate.e_score_correction_bias.data, st.strong) and \
        (st.score is None or getattr(st, "pend", None) is not None)


def drop() -> None:
    """The call begun at its router does not take the path after all."""
    _CALL["idx"] = -1


def x_done() -> None:
    """K31_HQ: the kernel beside the front writes the call's latent rows and MegaMoE's x half (latent_down's part)."""
    _CALL["x"] = True


def front_call(idx: int, T: int) -> bool:
    """The experts' forward of a call whose front kernel ran (its ids are masked already)."""
    return _CALL["idx"] == idx and _CALL["T"] == T and bool(_CALL.get("front"))


def hinted(idx: int, T: int) -> bool:
    """... and that kernel made the band's plan and sent its hint (K31_FRONT_HINT)."""
    return front_call(idx, T) and bool(_CALL.get("hinted"))


def said(idx: int, T: int):
    """... and its done word (K31_BAND_SEND_AUX: front()'s done), or None."""
    return _CALL.get("done") if front_call(idx, T) else None


def said_early(idx: int, T: int):
    """... and the address of its early word (K31_FRONT_EARLY: front()'s early, with done's tag), or None."""
    return _CALL.get("early") if front_call(idx, T) and _CALL.get("done") is not None else None


def latent_down(moe, h):
    """On the latent down's stream, in place of routed_expert_down_proj(h): the same bf16 output (fp6.apply's W8A16
    branch) plus MegaMoE's x / x_sf. None = not this call (the caller runs the layer as before)."""
    c = _CALL
    if c["idx"] < 0:
        return None
    down = moe.routed_expert_down_proj
    x2 = h.reshape(-1, h.shape[-1])
    if x2.stride(-1) != 1 or (x2.shape[0] > 1 and x2.stride(0) < x2.shape[1]):
        x2 = x2.contiguous()
    xq, xsf, _, _ = c["views"]
    i8 = getattr(down, "_k31_i8", None)
    if i8 is not None:                           # the int8 GEMV (dense_i8's bits) with prep's x half in its epilogue
        from . import w8i
        iw, N = i8
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        y = torch.empty((x2.shape[0], N), dtype=torch.bfloat16, device=x2.device)
        w8i._lib().dense_i8_rows_mx(x2, iw.q, iw.s, y, xq, xsf, iw.spw)
    else:
        q, sc, N = down._k31_w8
        y = linear_mx(x2, q, sc, xq, xsf)
    c["x"] = True
    return y.reshape(*h.shape[:-1], N)


def take(st, T: int):
    """The experts' forward of the call begun at its router (None if this call did not begin)."""
    c = _CALL
    if c["idx"] != st.idx or c["T"] != T:
        return None
    c["idx"] = -1
    return dict(c)


def plan(st, nop: dict, topk_ids, topk_weights, lam: float):
    """unitk.plan's (row ids, stage list) for a begun call: the plan kernel's (top-k in the kernel), or the plan kernel
    now on vLLM's top-k outputs, which also writes the index half."""
    if nop["plan"] is not None:
        return nop["plan"]
    _, _, ti, tw = nop["views"]
    _, _, rows, stage = plan_kernel(nop["T"], st.row_map, st.bank_map, st.strong, st.slot_base, st.resmax, ti, tw,
                                    ids=topk_ids, w=topk_weights, score=st.score, lam=lam, stats=st.stats,
                                    pend=getattr(st, "pend", None), pad=nop["pad"])
    nop["index"] = True
    return rows, stage


def mm(nop: dict):
    """K31_NOPREP_UNITK: (mm_idx, mm_w, pad) for unitk.plan's mm, the call's index half views."""
    _, _, ti, tw = nop["views"]
    return ti, tw, nop["pad"]


def index_done(nop: dict) -> None:
    """unitk.plan wrote the call's index half (K31_NOPREP_UNITK)."""
    nop["index"] = True


def megamoe(mod, nop: dict, hidden_states, shared_experts=None, ctl=None):
    """DeepGemmMegaMoEExperts.forward without the prep step: the launch with the same arguments (MXFP4 weights,
    no fused shared expert, the layer's symmetric buffer). ctl: another control block than the layer's (K31_MM_GO). None =
    run vLLM's forward."""
    if not (nop["x"] and nop["index"]) or shared_experts is not None or hidden_states.shape[0] != nop["T"]:
        return None
    from vllm.utils.deep_gemm import _import_deep_gemm
    dg = _import_deep_gemm()
    mod._synchronize_first_launch()
    y = torch.empty_like(hidden_states, dtype=torch.bfloat16)
    getattr(dg, mod.weight_format.kernel)(y, mod.l1_weights, mod.l2_weights, mod.get_symm_buffer(),
                                          fast_math=mod.fast_math, **dict(
                                              mod._kernel_kwargs, **({} if ctl is None else
                                                                     {"cumulative_local_expert_recv_stats": ctl})))
    _SEEN["direct"] += 1
    if _SEEN["direct"] in (1, 92, 10000):
        _LOG(f"noprep: MegaMoE without the prep kernel, {_SEEN['direct']} calls (begun {_SEEN['calls']}), capturing "
             f"{torch.cuda.is_current_stream_capturing()}")
    return y


def decmoe(mod, nop: dict, hidden_states, shared: int, shared_experts=None, go=None):
    """K31_DECMOE (decmoe.py): megamoe()'s work for a begun call in our own kernel, or None (the call is not its). shared:
    the first rows of a bank that are staging rows. go: K31_MM_GO's words, as launch arguments (hook._bind_go: the
    addresses of the front's word, the merged kernel's, the stager's and the forward counter, then the words' tags), which
    the kernel polls instead of waiting for the stream's end."""
    from . import decmoe as dm
    if not dm.ON or not (nop["x"] and nop["index"]) or shared_experts is not None or \
            tuple(hidden_states.shape) != (nop["T"], LATENT) or not dm.takes(mod):
        return None
    y = torch.empty((nop["T"], LATENT), dtype=torch.bfloat16, device=hidden_states.device)
    words = None if go is None else ((go[0], go[4]), (go[1], go[5]), (go[2], go[6]), go[3])
    dm.run(mod, nop["T"], nop["views"], y, shared=shared, words=words)
    return y


def decmoe_rows(mod, x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor, shared: int):
    """K31_DECMOE for a decode batch of several requests (K31_DECODE_JOINT=2): DeepGemmMegaMoEExperts.forward(x, w, ids)
    with vLLM's prep kernel and then our own kernel, or None (vLLM's forward)."""
    from . import decmoe as dm
    T = x.shape[0]
    if not dm.ON or not 1 <= T <= dm.MAXT or x.dim() != 2 or x.shape[1] != LATENT or x.dtype != torch.bfloat16 or \
            mod.capture_fn is not None or mod.eplb_state.logical_to_physical_map is not None or \
            mod.has_fused_shared_experts or not dm.takes(mod):
        return None
    sb, pad = mod.get_symm_buffer(), _padding(T)
    if pad is False:
        return None
    from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs
    views = (sb.x, sb.x_sf, sb.topk_idx, sb.topk_weights)
    prepare_megamoe_inputs(x, w, ids, *(v[:T] for v in views), is_padding=pad, hidden_quant=mod.weight_format.hidden_quant)
    y = torch.empty((T, LATENT), dtype=torch.bfloat16, device=x.device)
    dm.run(mod, T, views, y, shared=shared)
    return y


# ------------------------------------------------------------------------------ bind: the check against vLLM
def _cmp(a: torch.Tensor, b: torch.Tensor) -> int:
    """Number of differing bytes."""
    return int((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum())


def unitk_has_allrows() -> bool:
    """This tree's unitk.plan takes `allrows` (K31_STAGE_ALL)."""
    import inspect
    from . import unitk
    return "allrows" in inspect.signature(unitk.plan).parameters


def _unitk_plan(*args, allrows: bool, **kw):
    """unitk.plan with the given ALLROWS mode (a tree without the mode has only allrows = False)."""
    from . import unitk
    if unitk_has_allrows():
        return unitk.plan(*args, allrows=allrows, **kw)
    assert not allrows, "this tree's unitk has no ALLROWS mode"
    return unitk.plan(*args, **kw)


def _fp8_zeros(rows: int, dev):
    return torch.zeros(rows, LATENT, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)


@torch.no_grad()
def check_layer(moe, st, dev, trials=(1, 2, 3, 5, 8, 13, 16), seed: int = 0) -> dict:
    """One MoE layer on random rows, against vLLM's kernels: the latent down + prep's x half, and (vLLM's top-k ->
    unitk -> prep's index half, with a padding mask) against the plan kernel with and without the top-k. Returns the
    differing byte counts per part ({"x": n, "topk": n, "plan": n})."""
    from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import fused_grouped_topk
    g = torch.Generator(device="cpu").manual_seed(seed)
    down = moe.routed_expert_down_proj
    i8 = getattr(down, "_k31_i8", None)
    q, sc, _ = down._k31_w8 if i8 is None else (None, None, None)
    bias = moe.gate.e_score_correction_bias.data
    bad = {"x": 0, "topk": 0, "plan": 0}
    for T in trials:
        h = (torch.randn(T, HIDDEN, generator=g) * 2.0).to(dev, torch.bfloat16)
        if T > 2:
            h[1] *= 0                                   # an all-zero row: amax below 1e-4 in every group
            h[2] *= 1e-6
        xq = _fp8_zeros(16, dev)
        xsf = torch.zeros(16, LATENT // 128, dtype=torch.int32, device=dev)
        if i8 is not None and T > 8:
            continue                             # (the int8 path takes calls of 1..8 rows)
        if i8 is not None:
            from . import w8i
            y = torch.empty((T, LATENT), dtype=torch.bfloat16, device=dev)
            w8i._lib().dense_i8_rows_mx(h, i8[0].q, i8[0].s, y, xq, xsf, i8[0].spw)
            y_ref = i8[0](h)
        else:
            y = linear_mx(h, q, sc, xq, xsf)
            y_ref = w8a16.linear(h, q, sc)
        logits = (torch.randn(T, E, generator=g) * 3.0).to(dev)
        if T > 1:
            logits[1, 100:300] = logits[1, 100]          # ties in the selection (broken by the lower id)
        w_ref, ids_ref = fused_grouped_topk(h, logits, K, moe.moe_renormalize, bias, 1, 1, "sigmoid",
                                            moe.routed_scaling_factor)
        rows_ref, stage_ref = _unitk_plan(ids_ref, w_ref, st.row_map, st.bank_map, st.strong, st.slot_base,
                                          resmax=st.resmax, allrows=STAGE_ALL)
        pad = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 3:
            pad[-1] = True
        xr = _fp8_zeros(16, dev)
        xsr = torch.zeros(16, LATENT // 128, dtype=torch.int32, device=dev)
        ir = torch.zeros(16, K, dtype=torch.int64, device=dev)
        wr = torch.zeros(16, K, dtype=torch.float32, device=dev)
        prepare_megamoe_inputs(y_ref, w_ref, rows_ref.to(ids_ref.dtype), xr[:T], xsr[:T], ir[:T], wr[:T],
                               is_padding=pad)
        bad["x"] += _cmp(y, y_ref) + _cmp(xq[:T], xr[:T]) + _cmp(xsf[:T], xsr[:T])
        if FRONT:                                # K31_NOPREP_FRONT: top-k, owner mask, unitk, index half in one kernel
            from . import unitk
            own = (torch.rand(E, generator=g) < 0.5).to(torch.int8).to(dev)
            for mine in (None, own):
                im = ids_ref.int().contiguous()
                im = im if mine is None else unitk.mask_out(im, mine)
                refs, outs = [], []
                for fk in (False, True):
                    pend = (torch.zeros(16, K, dtype=torch.int32, device=dev),
                            torch.zeros(16, K, dtype=torch.int64, device=dev),
                            torch.zeros(1, dtype=torch.int32, device=dev))
                    stats = torch.zeros(4, dtype=torch.int32, device=dev)
                    ti = torch.zeros(16, K, dtype=torch.int64, device=dev)
                    tw = torch.zeros(16, K, dtype=torch.float32, device=dev)
                    if fk:
                        w, ids, rows, stage = front_kernel(T, st.row_map, st.bank_map, st.strong, st.slot_base,
                                                           st.resmax, ti, tw, logits, bias, moe.moe_renormalize,
                                                           moe.routed_scaling_factor, mine=mine, stats=stats, pend=pend,
                                                           psrc=mine is not None, pad=pad, cap=st.stage_cap)
                    else:
                        w, ids = w_ref, im
                        rows, stage = unitk.plan(im, w_ref, st.row_map, st.bank_map, st.strong, st.slot_base,
                                                 score=torch.zeros(E, dtype=torch.int64, device=dev), stats=stats,
                                                 pend=pend, resmax=st.resmax, cap=st.stage_cap, allrows=STAGE_ALL,
                                                 psrc=ids_ref.int().contiguous() if mine is not None else None,
                                                 mm=(ti, tw, pad))
                    (outs if fk else refs).extend([w, ids.int(), rows, stage, ti, tw, *pend, stats])
                for a_, b_ in zip(refs, outs):
                    bad["plan"] += _cmp(a_, b_)
            continue
        if UNITK:                                # K31_NOPREP_UNITK: unitk's own launch writes the index half
            from . import unitk
            ti = torch.zeros(16, K, dtype=torch.int64, device=dev)
            tw = torch.zeros(16, K, dtype=torch.float32, device=dev)
            rows, stage = unitk.plan(ids_ref, w_ref, st.row_map, st.bank_map, st.strong, st.slot_base,
                                     resmax=st.resmax, allrows=STAGE_ALL, mm=(ti, tw, pad))
            bad["plan"] += _cmp(rows, rows_ref) + _cmp(stage, stage_ref) + _cmp(ti[:T], ir[:T]) + \
                _cmp(tw[:T], wr[:T])
            continue
        for use_topk in (True, False):
            ti = torch.zeros(16, K, dtype=torch.int64, device=dev)
            tw = torch.zeros(16, K, dtype=torch.float32, device=dev)
            if use_topk:
                w, ids, rows, stage = plan_kernel(T, st.row_map, st.bank_map, st.strong, st.slot_base, st.resmax, ti,
                                                  tw, logits=logits, bias=bias, renorm=moe.moe_renormalize,
                                                  scale=moe.routed_scaling_factor, pad=pad, allrows=STAGE_ALL)
                bad["topk"] += _cmp(w, w_ref) + _cmp(ids, ids_ref) + _cmp(rows, rows_ref) + _cmp(stage, stage_ref) + \
                    _cmp(ti[:T], ir[:T]) + _cmp(tw[:T], wr[:T])
            else:
                _, _, rows, stage = plan_kernel(T, st.row_map, st.bank_map, st.strong, st.slot_base, st.resmax, ti,
                                                tw, ids=ids_ref, w=w_ref, pad=pad, allrows=STAGE_ALL)
                bad["plan"] += _cmp(rows, rows_ref) + _cmp(stage, stage_ref) + _cmp(ti[:T], ir[:T]) + \
                    _cmp(tw[:T], wr[:T])
    torch.cuda.synchronize(dev)
    return bad


def bind(model, dev, log=_LOG) -> None:
    """After the hook's bind: which MoE layers can take the path, and (K31_NOPREP_CHECK) the first of them checked
    against vLLM's kernels; a difference in the x half or the plan turns the path off, one in the top-k only the
    top-k part."""
    if not ACTIVE[0]:
        return
    if STAGE_ALL and not unitk_has_allrows() and not UNITK:
        ACTIVE[0] = False
        log("noprep: K31_STAGE_ALL=1 but this tree's unitk has no ALLROWS mode to check the plan kernel against: "
            "the prep kernel stays")
        return
    # K31_LATE_NOPREP=1 (F1; off by default): the anytime late tier (K31_LATE_ANY=1) reads only a call's picks, weights
    # and row ids (and the latent rows), which the front's plan gives bit-equal to unitk's (check_layer), so it keeps
    # this path: its post waits for the front's event when the front runs beside the merged kernel (hook._forward). The
    # classic late job and K31_CPU_STAGE still clash.
    any_late = os.environ.get("K31_LATE_ANY", "0") == "1" and os.environ.get("K31_LATE_NOPREP", "0") == "1"
    clash = [f for f in ("K31_LATE", "K31_CPU_STAGE") if os.environ.get(f, "0") == "1" and not UNITK
             and not (f == "K31_LATE" and any_late)]
    if any_late and os.environ.get("K31_LATE", "0") == "1" and not clash:
        log("noprep: K31_LATE_NOPREP=1: the anytime late tier keeps the path (its post reads picks, weights and row ids, "
            "which the plan kernel gives bit-equal to unitk's)")
    if clash:                                    # the Grace pool tiers extend unitk's plan of these calls (cpu_n, ...)
        ACTIVE[0] = False
        log(f"noprep: {', '.join(clash)}=1 extends unitk's plan of decode calls, which the plan kernel does not do: "
            f"the prep kernel stays")
        return
    moes = {}
    for _, m in model.named_modules():
        st = getattr(getattr(m, "experts", None), "_k31", None)
        if st is not None and hasattr(m, "routed_expert_down_proj") and hasattr(m, "gate"):
            moes[st.idx] = m
    for idx, m in moes.items():
        _STATIC[idx] = _static(m, m.experts._k31)
    ok = [i for i in sorted(moes) if not _STATIC[i]]
    reasons = sorted({r for r in _STATIC.values() if r})
    if not ok:
        ACTIVE[0] = False
        log(f"noprep: no MoE layer can take the path ({'; '.join(reasons) or 'no MoE layer found'}): prep stays")
        return
    if _quantize_fp8_groups is None:
        ACTIVE[0] = False
        log("noprep: vLLM's _quantize_fp8_groups is not importable: prep stays")
        return
    note = ""
    if CHECK:
        moe = moes[ok[0]]
        bad = check_layer(moe, moe.experts._k31, dev)
        if bad["x"] or bad["plan"]:
            ACTIVE[0] = False
            log(f"noprep: CHECK FAILED on layer {ok[0]} against vLLM's latent down + prep / top-k + unitk + prep "
                f"(differing bytes {bad}): the prep kernel stays")
            return
        if bad["topk"] and TOPK_ON[0]:
            TOPK_ON[0] = False
            note = f"; the plan kernel's top-k differed from vLLM's ({bad['topk']} bytes): vLLM's top-k kernel stays"
        else:
            note = f"; layer {ok[0]} checked bit-equal to vLLM's latent down + prep and (top-k ->) unitk + prep" + \
                ("" if not bad["topk"] else " (the in-kernel top-k, unused here, differed)")
    where = "the top-k, the owner mask and unitk's plan in one kernel (K31_NOPREP_FRONT)" if FRONT else \
        "vLLM's top-k, then unitk (which writes the index half: K31_NOPREP_UNITK)" if UNITK else \
        ("the top-k in the plan kernel" if TOPK_ON[0] else "vLLM's top-k kernel before the plan kernel")
    log(f"noprep: MegaMoE's inputs without the prep kernel (K31_MEGAMOE_NOPREP) on {len(ok)} of {len(moes)} MoE layers"
        f" (decode-size calls of the one-round path): x half in the latent down's epilogue, index half: {where}" + (f"; not eligible: {'; '.join(reasons)}" if reasons else "") + note)
