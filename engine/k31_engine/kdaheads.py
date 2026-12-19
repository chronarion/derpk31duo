"""K31_LS_KDA_HEADS=1 (docs/kda-heads.md; needs K31_KDA_CORE=1, K31_LS and K31_MXFP4_PAD=1): the KDA layers' decode
by heads in the sharded lockstep. Station e computes heads 48e .. 48e + 47 of every KDA layer's decode rows: the input
projection's rows for those heads (mxfp4dg.linear heads=), and the core (kdacore.cu), which leaves the rows o_proj takes
[T, 6,144] in a lockstep send slot and sends them to the peer, 8 heads a message as they get done.
o_proj (i8rows.cu, its whole weight) sums the station's own half and then the peer's, from its landing slot: the two
halves' sums are added once, so both stations hold the same bits.

  a decode forward (every row a verify row), up to K31_LS_KDA_ROWS (24) rows: the path above, also from CUDA graphs
  a decode forward of more rows: the whole input projection, the core on the station's heads, the rows exchanged
    (LockStep.kda_exchange), o_proj as usual
  a step that mixes decode rows with prompt rows: vLLM's kernels on every head, then the decode rows' other half
    replaced by the peer's
  prompts, and start-up's eager steps (no exchange yet): every head on both stations, as without the switch

What decode leaves behind: a station advances only its own heads' states (vLLM's commit runs on every head; the other
heads' entries are stale and never read: every decode row's other half comes from the peer, and a prompt step starts
from a state that prompt steps wrote). The one reader of a state that decode wrote would be a later request resuming
from a block saved while decode crossed a block boundary, so such blocks are not registered in the prefix cache
(patch_manager): the next turn resumes from the last block its prompts filled."""
import os
import re
import sys

import torch

from . import hq, i8rows, kdacore, kdarows, lockstep, mxfp4dg, mxproj

ON = lockstep.KDA_HEADS
TOTAL_HEADS = 96
NH = lockstep.KH // kdacore.K              # a station's heads (N = 2 default)
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"ls": None, "said": False}


def head_range(rank: int, n_ranks: int = 2) -> tuple[int, int]:
    """Partition TOTAL_HEADS = 96 (12 groups of 8 heads) across N = 2..8 ranks: returns (h0, nh) for `rank`.
    g_r = 12 // N + (1 if r < 12 % N else 0), nh = 8 * g_r, h0 = 8 * sum_{i<r} g_i.
    Every rank gets a multiple of 8 and at least 8 heads."""
    nr, r = int(n_ranks), int(rank)
    if not 2 <= nr <= 8:
        raise ValueError(f"kdaheads.head_range: n_ranks={nr} out of range 2..8")
    if not 0 <= r < nr:
        raise ValueError(f"kdaheads.head_range: rank={r} out of range 0..{nr - 1}")
    groups = TOTAL_HEADS // 8
    q, rem = divmod(groups, nr)
    g_r = q + (1 if r < rem else 0)
    g0 = r * q + min(r, rem)
    return 8 * g0, 8 * g_r


def config_guard() -> None:
    """The refusals the settings alone decide (bind's first step; k31_engine/startguard.py runs it without a GPU)."""
    if not kdacore.ON:
        raise RuntimeError("K31_LS_KDA_HEADS=1 needs K31_KDA_CORE=1")
    if not mxfp4dg.PAD:
        raise RuntimeError("K31_LS_KDA_HEADS=1 needs K31_MXFP4_PAD=1")
    if lockstep.KDA_ROWS > i8rows.MAXT:
        raise RuntimeError(f"K31_LS_KDA_ROWS={lockstep.KDA_ROWS}: at most {i8rows.MAXT}")


def bind(ls) -> None:
    """The engine's LockStep (hook.py, when it connects)."""
    config_guard()
    if mxproj.ON:                                      # (its scratch, before any graph is captured)
        mxproj.scratch(torch.device("cuda", torch.cuda.current_device()))
    _S["ls"] = ls


def lockstep_live():
    """The LockStep if a forward launched now exchanges by heads, else None (also in HOME: K31_DUO_MODES, duomode.py)."""
    from . import duomode
    ls = _S["ls"]
    return ls if ls is not None and ls.live() and duomode.lock_now() else None


def commit_range(heads: int):
    """(h0, nh): the heads whose states a decode step's commit needs to update here: this station's while it serves by
    heads (the others' are stale and never read), else all `heads`."""
    ls = _S["ls"]
    return head_range(ls.me, ls.n_ranks) if ls is not None and ls.serving else (0, heads)


def index(layer) -> int:
    i = getattr(layer, "_k31_idx", None)
    if i is None:
        m = re.search(r"layers\.(\d+)\.", layer.prefix)
        if m is None or int(m.group(1)) >= 127:              # (the messages' tags are one byte: index + 1, + 128)
            raise RuntimeError(f"K31_LS_KDA_HEADS: no layer index in {layer.prefix}")
        i = layer._k31_idx = int(m.group(1))
    return i


LATE_HOOK = [None]      # latetier.LsTier.attn_hook when K31_LATE_LAND=attn (set at the late tier's bind)


def send(ls, layer, x: torch.Tensor, m, core) -> None:
    """The station's heads of a decode call of up to KDA_ROWS rows: the input projection's rows, then the core, which
    leaves o_proj's rows in the layer's send slot and sends them.
    (The core may launch while the projection still runs: it waits for its end before it reads the rows.)"""
    e, T, n = ls.me, x.shape[0], m.num_spec_decodes
    h0, nh = head_range(e, ls.n_ranks)
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    q, sft, N = layer.in_proj_qkvgfab._k31_dg4
    if mxproj.ON:
        p = mxproj.linear(x, q, sft, N, e if ls.n_ranks == 2 else (h0, nh))
    elif ls.n_ranks == 2:
        p = mxfp4dg.linear(x, q, sft, N, heads=e)
    else:
        p = mxfp4dg.linear(x, q, sft, N)
    core.a.trig = 2                                          # (o_proj's blocks take the SMs in_proj leaves, at once)
    idx = index(layer)
    if LATE_HOOK[0] is not None:                             # K31_LATE_LAND=attn: job idx - 2's landing behind in_proj
        LATE_HOOK[0](idx, torch.cuda.current_stream())
    core.launch(p, m.spec_query_start_loc[: n + 1], m.spec_state_indices_tensor[:n, 0], ls.kda_rows(idx), h0, nh,
                message=ls.kda_send(idx, T), rows=kdarows.rows_of(m))


def message(ls, idx: int, T: int) -> dict:
    """For a kernel that leaves the layer's rows BF16 and end to end in their slot (the DSA chain's value kernel): the fields
    of its arguments that make its last block to finish send them, as one message; receive(whole=True) takes the peer's."""
    return ls.kda_send(idx, T, whole=True)


def receive(ls, layer, T: int, device, whole: bool = False) -> torch.Tensor:
    """o_proj of the rows that send() made and the peer(s)': [T, 7168] BF16. whole: of a kernel's that took message()."""
    e, idx = ls.me, index(layer)
    h0, nh = head_range(e, ls.n_ranks)
    w = i8rows.of(layer.o_proj)
    if not _S["said"]:
        _S["said"] = True
        _LOG(f"K31_LS_KDA_HEADS: KDA decode by heads ({h0}-{h0 + nh - 1} here), the rows of o_proj's inputs "
             f"crossing in {nh // 8} messages per layer")
    y = torch.empty((T, w.N), dtype=torch.bfloat16, device=device)
    st = torch.cuda.current_stream().cuda_stream
    if ls.n_ranks == 2:
        own, (land, peer) = ls.kda_rows(idx), ls.kda_recv(idx, T, whole=True) if whole else ls.kda_recv(idx, T)
        half = (own, land) if e == 0 else (land, own)
        rc = w.raw_at(*half, lockstep.KH if whole else lockstep.KDA_COLS, T, y.data_ptr(), e, st, None, peer)
    else:
        xs, trailers, rb0, nrb, ldx, meta = ls.kda_recv_n(idx, T, whole=whole)
        rc = w.linear_n(xs, trailers, rb0, nrb, ldx, T, y.data_ptr(), ls.n_ranks, e, st, None, meta)
    if rc:
        raise RuntimeError(f"K31_LS_KDA_HEADS: o_proj's launch failed ({rc})")
    return y


def forward(ls, layer, x: torch.Tensor, m, core) -> torch.Tensor:
    """A decode forward of the layer (every row of x a verify row, metadata m)."""
    T = x.shape[0]
    if T <= lockstep.KDA_ROWS:
        send(ls, layer, x, m, core)
        hq.mark(index(layer))                                # (K31_HQ_EARLY: the layer's routing front may start)
        return receive(ls, layer, T, x.device)
    e, n = ls.me, m.num_spec_decodes
    h0, nh = head_range(e, ls.n_ranks)
    own = torch.empty((T, nh * kdacore.K), dtype=torch.bfloat16, device=x.device)
    p = layer.in_proj_qkvgfab(x)[0]
    core.launch(p, m.spec_query_start_loc[: n + 1], m.spec_state_indices_tensor[:n, 0], own, h0, nh,
                rows=kdarows.rows_of(m))
    if ls.n_ranks == 2:
        peer = ls.kda_exchange(index(layer), own)
        return layer.o_proj(torch.cat((own, peer) if e == 0 else (peer, own), dim=1))[0]
    full = ls.kda_exchange(index(layer), own)
    return layer.o_proj(full)[0]


def patch(module) -> None:
    """vllm.models.kimi_k3.nvidia.kda: the verify rows of a forward the core does not take (steps that mix in prompt
    rows): vLLM's kernels compute every head, and the rows' other heads (from stale states here) come from the peers."""
    cls = module.KimiK3DeltaAttention
    orig = cls._recoverssm_verify
    if getattr(orig, "_k31_heads", False):
        return

    def _recoverssm_verify(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)                                 # [1, rows, heads, 128]
        ls = lockstep_live()
        if ls is not None:
            o, e = out[0], ls.me
            R = o.shape[0]
            h0, nh = head_range(e, ls.n_ranks)
            own = o[:, h0:h0 + nh].reshape(R, nh * kdacore.K)
            if ls.n_ranks == 2:
                peer = ls.kda_exchange(index(self), own)
                o[:, (1 - e) * NH:(2 - e) * NH].copy_(peer.view(R, NH, kdacore.K))
            else:
                full = ls.kda_exchange(index(self), own)
                o.copy_(full.view(R, TOTAL_HEADS, kdacore.K))
        return out

    _recoverssm_verify._k31_heads = True
    cls._recoverssm_verify = _recoverssm_verify


# K31_KDA_TAIL_ONCE=1 (patch_manager): the state at a prompt's last 64-token boundary is registered in the prefix cache
# from the step that ends there and from no later one. 0: as up to 1.7.
TAIL_ONCE = os.environ.get("K31_KDA_TAIL_ONCE", "1") == "1"


def patch_manager(module) -> None:
    """vllm.v1.core.single_type_kv_cache_manager: the KDA state blocks that fill during decode stay out of the prefix
    cache (each station holds only its own heads' states of them). So does a block that ends with the prompt: the
    prompt's last tokens may run as a verify row (vLLM's prefill_runs_as_decode), by heads.

    That cap (what is cached stops at the prompt's last token but one) keeps every later step of the request at the
    prompt's length less one, and vLLM registers the running state block at the prompt's last 64-token boundary p in
    any step whose count equals p (its partial tail, meant for the step that ends there). When the prompt ends one token
    after p (a length of 64k + 1), every step from the rest's on registered the running block at p again, and the next
    step copied it to a block of its own (the copy-on-write of a partial hit): two copies of a KDA state block (one per
    cache group) and two new cached blocks a step for the whole answer, each holding a later state than p's under p's
    key, behind the right one; they push every other prefix out of the cache within tens of steps, then the right one
    (tests/test_tail_once_cpu.py, on vLLM's own manager). With K31_KDA_TAIL_ONCE=1 a step that reaches the prompt's end
    (its count cut by the cap) registers no partial tail."""
    cls = module.MambaManager
    orig = cls.cache_blocks
    if getattr(orig, "_k31_heads", False):
        return

    def cache_blocks(self, request, num_tokens, *args, **kwargs):
        cap = max(0, request.num_prompt_tokens - 1)
        if TAIL_ONCE and num_tokens > cap:
            self.__dict__["_k31_no_tail"] = True             # (this step reaches the prompt's end: past p)
            try:
                return orig(self, request, cap, *args, **kwargs)
            finally:
                self.__dict__["_k31_no_tail"] = False
        return orig(self, request, min(num_tokens, cap), *args, **kwargs)

    cache_blocks._k31_heads = True
    cls.cache_blocks = cache_blocks
    orig_tail = cls._cache_partial_tail_block

    def _cache_partial_tail_block(self, request, num_tokens, *args, **kwargs):
        if self.__dict__.get("_k31_no_tail") and request.request_id not in getattr(self, "_checkpoints", {}):
            return None
        return orig_tail(self, request, num_tokens, *args, **kwargs)

    _cache_partial_tail_block._k31_heads = True
    cls._cache_partial_tail_block = _cache_partial_tail_block
    _LOG("K31_LS_KDA_HEADS: KDA state blocks filled during decode are not registered in the prefix cache"
         + ("; a prompt's last 64-token boundary only from the step that ends there (K31_KDA_TAIL_ONCE)"
            if TAIL_ONCE else ""))
