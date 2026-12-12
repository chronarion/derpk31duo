"""Timing-only switches for test servers (the DerpK31Duo block V arms): each one removes or shrinks one piece of a
decode step, so a trace of one conversation shows what the piece costs on the chain. The outputs are wrong with
any of them on (only times count). All are off by default and read at start-up; k31.sh and `guard` refuse them on
port 8113 or on a host other than 127.0.0.1.

  K31_V_SHARED_OFF=1  (a1) the shared experts do not run: no gate projection, no SiTU, no down projection, no side
                      stream branch or event. The routed up-projection runs its GEMV without the shared output to add
                      (vLLM's routed output transform with no residual: the same GEMV kernel, without the epilogue's
                      read of the residual).
  K31_V_ROUTE_REC=1   (not an arm: the picks a4 replays) every decode-size MoE call also copies its picks into a
                      buffer per layer (two small copies per layer: a server of its own, not one that is measured),
                      and for calls of up to 8 rows h, MegaMoE's input rows and the shared experts' output too (the
                      duo's window G2 replays them against B's service);
                      the runtime flag K31_V_ROUTE_DUMP=PATH (flags file) writes the last step's picks to PATH once
                      per new PATH (the rows of one request's verify block); K31_V_ROUTE_DUMP_DIR=DIR (a new DIR)
                      writes each of the next K31_V_ROUTE_DUMP_N (30) decode steps to DIR/step-NNN.pt (the
                      determinism probe: the same request's steps from two runs, compared layer by layer)
  K31_V_ROUTE=FILE    (a4) decode-size MoE calls take their picks (ids, weights) from FILE (a K31_V_ROUTE_REC dump:
                      one decode step of one request, 5 rows per MoE layer), the same every step: the router
                      GEMV and the grouped top-k are not launched. unitk still plans from the picks, so staging, the
                      band and the resident set behave as for any other picks. vLLM's prep kernel stays (the path
                      without it, K31_MEGAMOE_NOPREP, does not run beside K31_DECODE_SPLIT).
  K31_V_ATTN65=1      (a5) decode-size calls of the attention's two large projections on 65%: the KDA layers' fused
                      in_proj (MXFP4 GEMM) on its first 32,128 output rows (251 of its 386 N tiles; the other columns
                      of its output are zeros), and every attention layer's o_proj (int8 GEMV) on 8,000 of its 12,288
                      input columns (a [N, 8000] GEMV over the first bytes of the weight and the input: the shape's
                      time, not its values).
  K31_V_DRAFTS=1      (a6) the proposer is wrapped: while the runtime flag K31_V_DRAFT_CACHE=1 is set (flags file),
                      it returns a copy of the drafts of its last real call for the same number of requests (only drafts
                      that are all real token ids), and the drafter's forward and sampling passes are not launched (its
                      draft probabilities stay as they were, so rejection sampling runs on them).
  K31_V_HEAD_HALF=1   (a7) the target's LM head on the first half of the vocabulary for decode-size calls (the other
                      half's logits a constant -1e4); the drafter's own head calls are not touched.
  K31_V_FP8_EXCH=attn,moe,lat   (not timing: a numerics stand-in for the duo's 8-bit wire) the attention's output
                      projection (X1's partial), the MoE block's output, and / or the routed latent sum before the
                      routed output transform (X2's partial: [T, 3,584], after the band finish), rounded through the
                      wire format and back: on one station, what exchanging the partials of those sums in 8 bits costs
                      in KLD (the whole sum is rounded here; the sharded lockstep rounds each station's half, both
                      halves on both stations). K31_V_EXCH_FMT: e4m3 (default: one scale per row and 128 columns,
                      amax / 448, duok.cu's wire format) or i8 (int8, one scale per row and K31_V_EXCH_GROUP columns,
                      default 32, amax / 127, round to nearest); K31_V_EXCH_DECODE=1: decode-size calls only (the
                      lockstep's prompts run on one station)
  E1, the sharded lockstep's emulation on one station (round 6, stage 0a; all timing only):
  K31_V_ATTN_FRAC=F   the a5 switch at fraction F (0.5: 193 of 386 in_proj tiles, 6,144 o_proj columns); K31_V_ATTN65=1
                      is F = 0.65
  K31_V_OWNER_KEEP=K  decode-size MoE calls keep only the picks of experts a fixed hash of (layer, expert) gives this
                      station (a share K of the experts): the others are dropped before the plan (the peer's; their
                      ids -1, their weights kept, so ranks stay global)
  K31_V_SHARED_HALF=1 the shared experts as one of the two (3,072 of 6,144 units), on the served formats at half
                      size: the gate / up projection is the layer's own CUTLASS FP8 GEMM on its first 6,144 rows (a
                      view: the same activation quantization, GEMM and SiTU kernels as the whole chain), the down
                      projection a W8A16 [7,168 x 3,072] on Marlin as the whole one is (four sets in turn, random
                      values, so that the L2 cache does not keep them)
  K31_V_XWAIT=A,B     a kernel spinning A ns on the main stream after the attention of every KDA layer (before AttnRes
                      #2: the attention partial's exchange) and B ns after the band finish, before the latent norm (the
                      routed partial's exchange); one warp reading the global timer, so the wait is A ns at any clock
  (K31_V_OWNER_KEEP's drop is one kernel on the main stream, in place on the picks: ~2 us per MoE layer that a planner
  with the mask built in would not spend)
a2 and a3 are settings that exist: K31_POLICY=/engine/profiles/vtest/policy-joint15-a2.json (no staging, band cap
4) with K31_BAND_MAXE=4; K31_MM_ALLT=1 K31_MM_FEW_COMBINE=1 (the K build of MegaMoE).
"""
import copy
import os
import re
import sys

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import globaltimer

SHARED_OFF = os.environ.get("K31_V_SHARED_OFF", "0") == "1"
ROUTE = os.environ.get("K31_V_ROUTE", "")
ATTN_FRAC = float(os.environ.get("K31_V_ATTN_FRAC", "") or (0.65 if os.environ.get("K31_V_ATTN65", "0") == "1" else 0))
ATTN65 = ATTN_FRAC > 0
DRAFTS = os.environ.get("K31_V_DRAFTS", "0") == "1"
HEAD_HALF = os.environ.get("K31_V_HEAD_HALF", "0") == "1"
ROUTE_REC = os.environ.get("K31_V_ROUTE_REC", "0") == "1"
FP8_EXCH = {v for v in os.environ.get("K31_V_FP8_EXCH", "").split(",") if v}
EXCH_FMT = os.environ.get("K31_V_EXCH_FMT", "e4m3") or "e4m3"
EXCH_GROUP = int(os.environ.get("K31_V_EXCH_GROUP", "") or (32 if EXCH_FMT == "i8" else 128))
EXCH_DECODE = os.environ.get("K31_V_EXCH_DECODE", "0") == "1"
OWNER_KEEP = float(os.environ.get("K31_V_OWNER_KEEP", "") or 0)
SHARED_HALF = os.environ.get("K31_V_SHARED_HALF", "0") == "1"
XWAIT = [int(v) for v in os.environ.get("K31_V_XWAIT", "").split(",") if v] or []
E1 = bool(OWNER_KEEP) or SHARED_HALF or any(XWAIT)
ANY = SHARED_OFF or bool(ROUTE) or ATTN65 or DRAFTS or HEAD_HALF or ROUTE_REC or bool(FP8_EXCH) or E1
WRONG = SHARED_OFF or bool(ROUTE) or ATTN65 or DRAFTS or HEAD_HALF or E1     # switches whose outputs are wrong
MAXROWS = 32                    # decode-size calls (graphs of up to 4 requests x 5 rows, and eager calls of that size)
# a5: the KDA in_proj's first N tiles of 128 (251 of 386 at 65%) and o_proj's first input columns (8,000 of 12,288 at
# 65%; the GEMV takes multiples of 32)
IN_ROWS = int(round(386 * (ATTN_FRAC or 0.65))) * 128
O_COLS = int(round(12288 * (ATTN_FRAC or 0.65) / 32)) * 32
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_ROUTE: dict = {}               # layer -> (weights float32 [MAXROWS, 16], ids int32 [MAXROWS, 16]) on the GPU
_IN: dict = {"variant": None, "n": 0, "o": 0}
_CNT: dict = {"route": 0, "in": 0, "o": 0, "head": 0, "drafts_cached": 0, "drafts_real": 0}


def names() -> list:
    return [n for n, v in (("K31_V_SHARED_OFF", SHARED_OFF), ("K31_V_ROUTE", ROUTE), ("K31_V_ATTN65", ATTN65),
                           ("K31_V_DRAFTS", DRAFTS), ("K31_V_HEAD_HALF", HEAD_HALF), ("K31_V_ROUTE_REC", ROUTE_REC),
                           ("K31_V_FP8_EXCH", bool(FP8_EXCH)), ("K31_V_OWNER_KEEP", bool(OWNER_KEEP)),
                           ("K31_V_SHARED_HALF", SHARED_HALF), ("K31_V_XWAIT", any(XWAIT))) if v]


def guard_duo(argv=None) -> None:
    """K31_DUO_SHARED (duo.py) is test-only as well: refused on port 8113 (raises)."""
    argv = sys.argv if argv is None else argv
    for i, a in enumerate(argv):
        if (a == "--port" and i + 1 < len(argv) and argv[i + 1] == "8113") or a == "--port=8113":
            raise RuntimeError("K31: K31_DUO_SHARED (the duo's test switch) refused on port 8113")


def guard(argv=None) -> None:
    """Refuse the switches in a server on port 8113 or on a host other than 127.0.0.1 (raises)."""
    if not ANY:
        return
    argv = sys.argv if argv is None else argv
    port = host = None
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv):
            port = argv[i + 1]
        elif a.startswith("--port="):
            port = a.split("=", 1)[1]
        elif a == "--host" and i + 1 < len(argv):
            host = argv[i + 1]
        elif a.startswith("--host="):
            host = a.split("=", 1)[1]
    if port == "8113" or host not in (None, "127.0.0.1", "localhost"):
        raise RuntimeError(f"K31: test-only switches ({', '.join(names())}; outputs wrong with all but "
                           f"K31_V_ROUTE_REC) refused on port {port} / host {host} (test servers on 127.0.0.1, not "
                           f"port 8113)")


# ------------------------------------------------------------------------------------------------------------- a4
def load_route(path: str, layers, dev) -> None:
    """FILE: {"ids": int [L, R, 16], "w": float [L, R, 16], "layers": [model layer numbers]} (mk_route_replay.py).
    Each MoE layer gets MAXROWS rows: the file's R rows repeated."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    ids, w, lay = d["ids"], d["w"], [int(x) for x in d["layers"]]
    R = ids.shape[1]
    rep = torch.arange(MAXROWS) % R
    for j, L in enumerate(lay):
        if L in layers:
            _ROUTE[L] = (w[j][rep].to(torch.float32).contiguous().to(dev), ids[j][rep].to(torch.int32).contiguous().to(dev))
    missing = [L for L in layers if L not in _ROUTE]
    if missing:
        raise RuntimeError(f"K31_V_ROUTE {path}: no picks for MoE layers {missing[:8]}")
    _LOG(f"K31_V_ROUTE (timing only): decode-size MoE calls replay {R} rows of picks per layer from {path} "
         f"({d.get('note', '')}); no router GEMV, no grouped top-k")


_REC: dict = {}                 # K31_V_ROUTE_REC: layer -> (weights float32 [MAXROWS, 16], ids int32 [MAXROWS, 16])
_RECX: dict = {}                # and layer -> (h, MegaMoE's input rows, the shared experts' output), bf16 [RECROWS, ..]
_RECD: dict = {"last": "", "P": 0, "n": 0, "dir": "", "left": 0, "k": 0, "prev": 0}
RECROWS = 8                     # one request's verify block (5 rows) fits; larger calls record their picks only


def rec_bind(layers, dev, rows_per_request: int) -> None:
    for L in layers:
        _REC[L] = (torch.zeros((MAXROWS, 16), dtype=torch.float32, device=dev),
                   torch.full((MAXROWS, 16), -1, dtype=torch.int32, device=dev))
        _RECX[L] = (torch.zeros((RECROWS, 7168), dtype=torch.bfloat16, device=dev),
                    torch.zeros((RECROWS, 3584), dtype=torch.bfloat16, device=dev),
                    torch.zeros((RECROWS, 7168), dtype=torch.bfloat16, device=dev))
    _RECD["P"] = rows_per_request
    _LOG(f"K31_V_ROUTE_REC (test only): decode-size MoE calls copy their picks per layer (and, for calls of up to "
         f"{RECROWS} rows, h, MegaMoE's input rows and the shared experts' output); the runtime flag "
         f"K31_V_ROUTE_DUMP=PATH writes one step's {rows_per_request} rows per layer")


def record(moe, w: torch.Tensor, ids: torch.Tensor) -> None:
    b = _REC.get(moe.experts._k31.idx)
    T = w.shape[0]
    if b is not None and T <= MAXROWS:
        b[0][:T].copy_(w)
        b[1][:T].copy_(ids)


def record_x(moe, x: torch.Tensor) -> None:
    """MegaMoE's input rows (the latent down-projection's output), on the stream that made them."""
    b = _RECX.get(moe.experts._k31.idx)
    if b is not None and x.shape[0] <= RECROWS:
        b[1][:x.shape[0]].copy_(x)


def record_shared(moe, h: torch.Tensor, out: torch.Tensor) -> None:
    """The shared experts' input and output rows, on the side stream that ran them."""
    b = _RECX.get(moe.experts._k31.idx)
    if b is not None and h.shape[0] <= RECROWS and out is not None:
        b[0][:h.shape[0]].copy_(h)
        b[2][:out.shape[0]].copy_(out)


def maybe_dump(ntok: int = 0) -> None:
    """Between steps (execute_model, before this step's forward; ntok: this step's rows): a new K31_V_ROUTE_DUMP path
    writes the last step's picks there; a new K31_V_ROUTE_DUMP_DIR writes the next decode steps one file each."""
    if not ROUTE_REC:
        return
    from . import flags
    prev, _RECD["prev"] = _RECD["prev"], ntok
    d_ = flags.get("K31_V_ROUTE_DUMP_DIR", "")
    if d_ and d_ != _RECD["dir"]:                     # a new directory: count from the next decode step on
        _RECD["dir"], _RECD["k"] = d_, 0
        _RECD["left"] = int(flags.get("K31_V_ROUTE_DUMP_N", "30") or 30)
        os.makedirs(d_, exist_ok=True)
        return
    if _RECD["left"] > 0 and 0 < prev <= RECROWS:      # the step that just ran was a decode step: its records
        _RECD["left"] -= 1
        _RECD["k"] += 1
        _dump(os.path.join(_RECD["dir"], f"step-{_RECD['k']:03d}.pt"), quiet=_RECD["left"] > 0)
        return
    p = flags.get("K31_V_ROUTE_DUMP", "")
    if not p or p == _RECD["last"]:
        return
    _RECD["last"] = p
    _dump(p)


def _dump(p: str, quiet: bool = False) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lay = sorted(_REC)
    P = _RECD["P"]
    ids = torch.stack([_REC[L][1][:P].cpu() for L in lay])
    w = torch.stack([_REC[L][0][:P].cpu() for L in lay])
    d = {"ids": ids, "w": w, "layers": lay}
    if P <= RECROWS and _RECX:
        for j, k in enumerate(("h", "x", "shared")):
            d[k] = torch.stack([_RECX[L][j][:P].cpu() for L in lay])
    import time
    d["note"] = (f"engine picks of one decode step ({P} rows of one request)" +
                 (", with h, MegaMoE's input rows and the shared experts' output" if "h" in d else "") +
                 f", {time.strftime('%F %T')}")
    torch.save(d, p)
    _RECD["n"] += 1
    if not quiet:
        _LOG(f"K31_V_ROUTE_REC: one step's picks written to {p} ({P} rows x {len(lay)} layers; "
             f"{int((ids < 0).sum())} unset)")


def fp8_round(y: torch.Tensor) -> torch.Tensor:
    """y [T, H] (H a multiple of the group) through the wire format and back (K31_V_EXCH_FMT): e4m3 with scale =
    amax / 448 per row and group, or int8 with scale = amax / 127 (round to nearest). K31_V_EXCH_DECODE=1 leaves calls
    of more than MAXROWS rows as they are."""
    if EXCH_DECODE and y.shape[0] > MAXROWS:
        return y
    x = y.float().view(y.shape[0], -1, EXCH_GROUP)
    if EXCH_FMT == "i8":
        sc = x.abs().amax(-1, keepdim=True) / 127.0
        sc = torch.where(sc > 0, sc, torch.ones_like(sc))
        return (torch.round(x / sc).clamp_(-127, 127) * sc).view(y.shape).to(y.dtype)
    sc = x.abs().amax(-1, keepdim=True) / 448.0
    sc = torch.where(sc > 0, sc, torch.ones_like(sc))
    return ((x / sc).to(torch.float8_e4m3fn).float() * sc).view(y.shape).to(y.dtype)


def wrap_fp8_exch(model) -> dict:
    """K31_V_FP8_EXCH: wrap the target's attention output projections ('attn') and MoE blocks ('moe'); 'lat' acts in
    hook.py's moe_shared_side (the routed latent sum)."""
    if EXCH_FMT not in ("e4m3", "i8"):
        raise RuntimeError(f"K31_V_EXCH_FMT={EXCH_FMT}: e4m3 or i8")
    n = {"attn": 0, "moe": 0}

    def wrap(m, kind):
        orig = m.forward

        def fwd(*a, **k):
            out = orig(*a, **k)
            if isinstance(out, tuple):
                return (fp8_round(out[0]),) + tuple(out[1:]) if out[0] is not None and out[0].dim() == 2 else out
            return fp8_round(out) if out is not None and out.dim() == 2 else out
        m.forward = fwd
        n[kind] += 1
    for name, m in model.named_modules():
        if any(w in name for w in ("draft", "mtp", "spec")):
            continue
        if "attn" in FP8_EXCH and _ATTN.search(name) and name.endswith("o_proj"):
            wrap(m, "attn")
        elif "moe" in FP8_EXCH and name.endswith("block_sparse_moe") and re.search(r"model\.layers\.\d+\.", name):
            wrap(m, "moe")
    return n


# ---------------------------------------------------------------------------------------------------- E1 (round 6)
_OWN: dict = {}                 # layer -> bool [896] on the GPU: the experts this station owns
_SH: dict = {"sets": None, "n": 0}


def owner_bind(layers, dev) -> int:
    """K31_V_OWNER_KEEP: per layer, the experts whose hash of (layer, expert) falls under the share (int8 [896])."""
    n = 0
    for L in layers:
        e = torch.arange(896, dtype=torch.int64)
        h = ((L * 2654435761) ^ (e * 40503 + 0x9E3779B9)) & 0xFFFFFFFF
        h = (h * 2246822519) & 0xFFFFFFFF                     # mix once more (a multiplicative hash, fixed)
        own = (h.double() / 2.0 ** 32) < OWNER_KEEP
        _OWN[L] = own.to(torch.int8).to(dev)
        n += int(own.sum())
    return n


@triton.jit
def _own_mask_k(ids_ptr, own_ptr, n, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    m = off < n
    e = tl.load(ids_ptr + off, mask=m, other=-1)
    ok = m & (e >= 0)
    keep = ok & (tl.load(own_ptr + tl.where(ok, e, 0), mask=ok, other=0) != 0)
    tl.store(ids_ptr + off, tl.where(keep, e, -1), mask=m)


def owner_mask(idx: int, w: torch.Tensor, ids: torch.Tensor):
    """(weights, ids) with the picks of experts this station does not own dropped (id -1): one kernel, in place on the
    ids (the router's fresh outputs; nothing reads them before the plan). The weights stay, so the planner ranks a
    token's picks among all 16 (the lockstep's global ranks: its strong-rank staging and resident-rank cut); every
    reader skips an id of -1 (MegaMoE's rows, the band's plan, the mean substitute, the scores)."""
    own = _OWN.get(idx)
    if own is None or ids.shape[0] > MAXROWS:
        return w, ids
    if not ids.is_contiguous():
        keep = (own[ids.clamp_min(0).long()] != 0) & (ids >= 0)
        return w, torch.where(keep, ids, torch.full_like(ids, -1))
    n = ids.numel()
    _own_mask_k[(1,)](ids, own, n, BLOCK=max(16, triton.next_power_of_2(n)), num_warps=4)
    return w, ids


def shared_half_bind(dev) -> None:
    """K31_V_SHARED_HALF: four sets of the half-size down projection (W8A16 [7,168 x 3,072], FP8 codes and group-128
    scales as w8a16.quantize makes them; on Marlin, as the whole chain's [7,168 x 6,144] is; random values: timing
    only). The gate / up half reads the layer's own CUTLASS FP8 weight."""
    from . import w8a16
    g = torch.Generator(device=dev).manual_seed(5)
    sets = []
    for _ in range(4):
        q, s = w8a16.quantize((torch.randn((7168, 3072), generator=g, device=dev) * 0.02).to(torch.bfloat16))
        sets.append((w8a16.MarlinW(q, s), None) if w8a16.MARLIN else (q, s))
    _SH["sets"] = sets


def shared_half(mlp, h: torch.Tensor, idx: int) -> torch.Tensor:
    """One shared expert of two on the served kernels: the layer's CUTLASS FP8 gate / up on its first half of rows
    (the SiTU pairs column j with j + 3,072 of that half: wrong values, the shape's time), SiTU, the half down."""
    from . import w8a16
    gu = mlp.gate_up_proj
    c8 = getattr(gu, "_k31_c8", None)
    x2 = h.reshape(-1, h.shape[-1]).to(torch.bfloat16).contiguous()
    if c8 is not None:
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
        wq, sw, N = c8
        xq, sx = per_token_group_quant_fp8(x2, 128, column_major_scales=True, use_ue8m0=False)
        y = ops.cutlass_scaled_mm(xq, wq[:N // 2].t(), sx, sw[:N // 256].t(), torch.bfloat16)
    else:
        raise RuntimeError("K31_V_SHARED_HALF needs the gate / up on CUTLASS FP8 (K31_DENSE_FMT "
                           "shared_experts.gate_up_proj:fp8c, as the fast profile has it)")
    z = mlp.act_fn(y)
    q, s = _SH["sets"][idx % 4]
    _SH["n"] += 1
    return w8a16.linear(z, q, s)


@triton.jit
def _spin_k(out_ptr, ns):
    t0 = globaltimer()
    t = t0
    while t - t0 < ns:
        t = globaltimer()
    tl.store(out_ptr, t - t0)


_SPIN: dict = {}


def xwait(k: int) -> None:
    """K31_V_XWAIT: spin XWAIT[k] ns on the current stream (one warp on the global timer)."""
    if len(XWAIT) > k and XWAIT[k] > 0:
        dev = torch.cuda.current_device()
        buf = _SPIN.get(dev)
        if buf is None:
            buf = _SPIN[dev] = torch.zeros(4, dtype=torch.int64, device=f"cuda:{dev}")
        _spin_k[(1,)](buf[k:k + 1], int(XWAIT[k]), num_warps=1)


def wrap_xwait_attn(model) -> int:
    """XWAIT[0] after every KDA layer's attention, before its AttnRes #2 (the decoder layer's _run_self_attn)."""
    n = 0
    for name, m in model.named_modules():
        if type(m).__name__ != "KimiDecoderLayer" or any(w in name for w in ("draft", "mtp", "spec")):
            continue
        if "Delta" not in type(getattr(m, "self_attn", None)).__name__:
            continue
        orig = m._run_self_attn

        def run(positions, hidden_states, _orig=orig):
            out = _orig(positions, hidden_states)
            xwait(0)
            return out
        m._run_self_attn = run
        n += 1
    return n


def route(moe, T: int):
    """(weights, ids) [T, 16] for a decode-size call of MoE module `moe` (views of the replay buffers)."""
    st = moe.experts._k31
    w, ids = _ROUTE[st.idx]
    _CNT["route"] += 1
    return w[:T], ids[:T]


# ------------------------------------------------------------------------------------------------------------- a5
# the target's attention projections by name: "<...>model.layers.<n>.self_attn.<name>" (the served model's prefixes
# start with "language_model."), never the drafter's
_ATTN = re.compile(r"(^|\.)model\.layers\.\d+\.self_attn\.(in_proj_qkvgfab|o_proj)$")


def _target(prefix: str, name: str) -> bool:
    m = _ATTN.search(prefix)
    return m is not None and m.group(2) == name and not any(w in prefix for w in ("draft", "mtp", "spec"))


def tag_in(layer, prefix: str) -> None:
    if ATTN65 and _target(prefix, "in_proj_qkvgfab"):
        layer._k31_v65 = "in"
        _IN["n"] += 1


def tag_o(layer, prefix: str, iw) -> None:
    """o_proj: an int8 weight object over the first N x O_COLS bytes of its codes (same row scales)."""
    if not (ATTN65 and _target(prefix, "o_proj")):
        return
    if iw.K <= O_COLS:
        return
    w65 = copy.copy(iw)
    w65.K = O_COLS
    w65.shape = (iw.N, O_COLS)
    w65.q = iw.q.view(-1)[:iw.N * O_COLS]
    w65.y32 = torch.zeros_like(iw.y32)
    w65.ctr = torch.zeros_like(iw.ctr)
    layer._k31_v65 = ("o", w65)
    _IN["o"] += 1


def o_apply(w65, x2: torch.Tensor) -> torch.Tensor:
    """y [M, N] from the first M x O_COLS values of x2 (contiguous) and the first N x O_COLS codes."""
    M = x2.shape[0]
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    xs = x2.view(-1)[:M * O_COLS].view(M, O_COLS)
    _CNT["o"] += 1
    return w65(xs)


def _sf_slice(sft: torch.Tensor, rows: int, variant: str) -> torch.Tensor:
    """The packed scale tensor for the first `rows` weight rows: the same storage seen with `rows` rows ("slice": the
    real scales of those rows, MN stride unchanged; "fresh": a layout with MN stride `rows`, values not theirs)."""
    k = sft.shape[1]
    if variant.startswith("slice") or sft.stride(0) != 1:      # (a K-major layout: the first rows are a prefix)
        return torch.as_strided(sft, (rows, k), (sft.stride(0), sft.stride(1)), sft.storage_offset())
    return torch.as_strided(sft, (rows, k), (1, (rows + 3) // 4 * 4), sft.storage_offset())


def _gemm(x: torch.Tensor, q, sft, out: torch.Tensor, variant: str) -> None:
    from . import mxfp4dg
    xa = mxfp4dg.quant(x.contiguous())
    dg = mxfp4dg._dg()
    sf = _sf_slice(sft, IN_ROWS, variant)
    if variant.endswith("strided"):
        dg.fp8_fp4_gemm_nt(xa, (q[:IN_ROWS], sf), out[:, :IN_ROWS], recipe_a=(1, 32), recipe_b=(1, 32),
                           disable_ue8m0_cast=True)
    else:
        tmp = torch.empty((x.shape[0], IN_ROWS), dtype=torch.bfloat16, device=x.device)
        dg.fp8_fp4_gemm_nt(xa, (q[:IN_ROWS], sf), tmp, recipe_a=(1, 32), recipe_b=(1, 32), disable_ue8m0_cast=True)
        out[:, :IN_ROWS].copy_(tmp)


def in_apply(layer, x2: torch.Tensor) -> torch.Tensor:
    """The KDA in_proj's output [M, N] with its first IN_ROWS columns computed, the rest zeros (a fresh tensor every
    call: the conv update writes its output into the projection in place, so nothing may be kept between steps)."""
    q, sft, N = layer._k31_dg4
    M = x2.shape[0]
    if _IN["variant"] is None:
        _probe(layer, x2)
    out = torch.empty((M, q.shape[0]), dtype=torch.bfloat16, device=x2.device)
    _gemm(x2, q, sft, out, _IN["variant"])
    out[:, IN_ROWS:].zero_()
    _CNT["in"] += 1
    return out[:, :N]


def _probe(layer, x2: torch.Tensor) -> None:
    """Which way DeepGEMM takes the 65% GEMM (called once, eagerly, on the first in_proj call): the scales as a slice
    of the full tensor or a fresh layout; the output written in place (strided) or through a temporary. The slice
    variants must give the full GEMM's first IN_ROWS columns bit for bit."""
    from . import mxfp4dg
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("K31_V_ATTN65: the first in_proj call is inside a graph capture (no eager call to probe)")
    q, sft, N = layer._k31_dg4
    x = torch.randn((min(5, x2.shape[0]) or 1, x2.shape[1]), dtype=torch.bfloat16, device=x2.device)
    ref = mxfp4dg.linear(x, q, sft, q.shape[0])[:, :IN_ROWS].clone()
    tried = []
    for v in ("slice-strided", "slice-temp", "fresh-strided", "fresh-temp"):
        out = torch.zeros((x.shape[0], q.shape[0]), dtype=torch.bfloat16, device=x.device)
        try:
            _gemm(x, q, sft, out, v)
            torch.cuda.synchronize()
        except Exception as e:                       # noqa: BLE001
            tried.append(f"{v}: {type(e).__name__}: {str(e)[:120]}")
            continue
        if v.startswith("slice") and not torch.equal(out[:, :IN_ROWS], ref):
            tried.append(f"{v}: ran, but not the full GEMM's columns")
            continue
        _IN["variant"] = v
        break
    if _IN["variant"] is None:
        raise RuntimeError("K31_V_ATTN65: DeepGEMM took none of the 65% variants: " + "; ".join(tried))
    _LOG(f"K31_V_ATTN65 (timing only): KDA in_proj on {IN_ROWS} of {N} output rows ({_IN['variant']}"
         + (f"; refused before it: {'; '.join(tried)}" if tried else "") + f"), {_IN['n']} layers; o_proj on "
         f"{O_COLS} of its input columns, {_IN['o']} layers")


# ------------------------------------------------------------------------------------------------------- a6, a7
def wrap_proposer(spec) -> None:
    """The runner writes -1 into the tensor propose returns, in place, for the draft positions past a request's
    remaining budget (model_runner: draft_tokens[:, num_spec_tokens:] = -1), and a real call near a request's end can
    return -1 drafts too; a -1 draft reaches the target's embedding as a token id (a device-side assert in index_select).
    So the cache holds its own copy, every cached return is a fresh copy of it, and only drafts that are all real token
    ids (>= 0, checked once per cached copy) are ever replayed; until there is one, the real proposer runs."""
    from . import flags
    orig = spec.propose
    cache: dict = {}
    valid: dict = {}

    def propose(input_batch, *a, **kw):
        if kw.get("dummy_run") or kw.get("is_profile"):
            return orig(input_batch, *a, **kw)
        n = int(getattr(input_batch, "num_reqs", -1))
        if flags.on("K31_V_DRAFT_CACHE") and n in cache:
            if n not in valid:
                valid[n] = bool((cache[n] >= 0).all())      # one sync per cached copy
            if valid[n]:
                _CNT["drafts_cached"] += 1
                if _CNT["drafts_cached"] in (1, 1000, 100000):
                    _LOG(f"K31_V_DRAFTS (timing only): the proposer returned its cached drafts {_CNT['drafts_cached']} "
                         f"times ({_CNT['drafts_real']} real calls before)")
                return cache[n].clone()
        out = orig(input_batch, *a, **kw)
        _CNT["drafts_real"] += 1
        if isinstance(out, torch.Tensor):
            cache[n] = out.clone()
            valid.pop(n, None)
        return out
    spec.propose = propose
    _LOG("K31_V_DRAFTS (timing only): the proposer returns its last real drafts while K31_V_DRAFT_CACHE=1 (runtime "
         "flag); the drafter's forward and sampling passes are then not launched")


def wrap_head(head, draft_head_flag) -> None:
    """a7 on the target's LM head module (the class's apply wrapped once; only this instance is affected)."""
    V = head.weight.shape[0]
    V2 = V // 2
    buf = torch.full((MAXROWS, V), -1e4, dtype=head.weight.dtype, device=head.weight.device)
    head._k31_vhalf = (V2, buf)
    hcls = type(head.quant_method)
    if not getattr(hcls, "_k31_vhalf", False):
        orig = hcls.apply

        def apply(self, layer, x, bias=None, _orig=orig):
            vh = getattr(layer, "_k31_vhalf", None)
            if vh is not None and not draft_head_flag[0] and x.dim() == 2 and 0 < x.shape[0] <= MAXROWS \
                    and bias is None:
                n2, b = vh
                M = x.shape[0]
                torch.mm(x, layer.weight[:n2].t(), out=b[:M, :n2])
                _CNT["head"] += 1
                return b[:M]
            return _orig(self, layer, x, bias)
        hcls.apply = apply
        hcls._k31_vhalf = True
    _LOG(f"K31_V_HEAD_HALF (timing only): the target's LM head on {V2} of {V} vocabulary rows for calls of up to "
         f"{MAXROWS} rows (the rest -1e4)")
