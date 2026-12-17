"""K31_COPY=1 (docs/copy-drafts.md): copy drafts. Agent answers repeat text that is already in the conversation (a path, the
lines around an edit, a file the model wrote). After the drafter has drafted the next step, this module looks for the
longest earlier occurrence of the request's last tokens in its own verified tokens (vLLM V2's per-request token table,
all_token_ids, as its ngram_gpu speculator reads it). When that match, counted inside the answer only, reaches K31_COPY_M
tokens (8), the step's drafts become the occurrence's continuation, and their rows in the drafter's logits cache become
point masses (-inf everywhere but the copied token).

Exactness: a draft with all its probability on one token is kept with the target's own probability of it, and a rejection
samples the target with that token removed, so the served distribution is the target's at any temperature (the verifier,
vLLM's or K31_VERIFY1's, reads the cached rows as it reads DSpark's, which are -inf outside the candidates already).
Both stations of the lockstep run the same kernels on the same tokens: they copy alike, with no message.

K31_COPY_TOOL=1 (the default): only requests whose prompt holds a tool result copy (window copy-entry rule, 12-15: it
keeps the agent sessions' gain and makes no copy step on chat). The marker is K3.1's `<|open|>message role="tool"`.
K31_COPY_MAXM (64): the longest match looked for. With K31_COPY unset nothing here is installed: the engine is today's,
bit for bit. The runtime flag K31_COPY=0 (flags.py) turns the proposals off in an engine started with them.

K31_COPY_MANY=1 (opt-in since 1.8): copies also in steps of two or more requests, at the drafts table's counts there
(K31_DRAFTS_BY: 3 or 4 drafts). Not measured (1.8's A/B ran one conversation); without it a step of more than one request
launches nothing and keeps the drafter's drafts.

The kernels: _copy_scan, per request and block of BLOCK positions p of its tokens, the backward match of the occurrence that
ends at p against the tokens' end (consecutive equal tokens, up to MAXM), packed with p so that one max finds the longest
and, among equals, the most recent; _copy_finalize, per request, the block maxima's max, the match confirmed inside the
answer (at most the tokens since the prompt's end) and the continuation p + 1 .. p + D; _copy_rows, the point masses."""
import os
import sys

import numpy as np
import torch

from vllm.triton_utils import tl, triton

from . import flags
from .toolmark import MARK, has_tool_result  # noqa: F401  (the entry rule's marker)

MODE = int(os.environ.get("K31_COPY", "0") or 0)
ON = MODE > 0
M = int(os.environ.get("K31_COPY_M", "8") or 8)
MAXM = int(os.environ.get("K31_COPY_MAXM", "64") or 64)
TOOL = os.environ.get("K31_COPY_TOOL", "1") != "0"
MANY = os.environ.get("K31_COPY_MANY", "0") not in ("", "0")     # (copies with two or more requests: opt-in)
# K31_COPY_GRAPH=1: the proposal inside the drafter's own step (its _generate_draft, which vLLM captures in the drafter's
# FULL CUDA graphs), on persistent buffers: three kernels replayed with the graph, no host launch, no allocation, no
# sync; the runtime flag K31_COPY=0 through a device flag. Without it (the default, window AB2's form) the proposal runs
# eagerly after the drafter, twelve launches a step (window AB2's unit: ~190 us of the host's time a step, hidden while
# the host runs a step ahead; ~25-40 us of GPU time [est]), and none in a step where no request's prompt holds a tool
# result (the entry rule decided on the host: chat steps launch nothing, A').
GRAPH = os.environ.get("K31_COPY_GRAPH", "0") not in ("", "0")
VSPLIT = 16                                          # (the rows kernel: each row's vocabulary in this many programs)
BLOCK = 256
NEG = float("-inf")
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"spec": None, "rs": None, "ok_np": None, "ok": None, "scratch": None, "n": 0, "copied": None, "why": "",
            "skip": 0, "many": 0}


@triton.jit
def _copy_scan(tok_ptr, tok_stride, idx_ptr, total_ptr, ok_ptr, nsamp_ptr, scratch_ptr, scratch_stride, L, D,
               MAXM: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    soff = b * scratch_stride + blk
    req = tl.load(idx_ptr + b).to(tl.int64)
    n = tl.load(total_ptr + tl.maximum(req, 0), mask=req >= 0, other=0).to(tl.int64)
    okr = tl.load(ok_ptr + tl.maximum(req, 0), mask=req >= 0, other=0)
    ns = tl.load(nsamp_ptr + b)
    hi = n - 1 - D                                       # the last p whose continuation p + 1 .. p + D is there
    if (req < 0) | (okr == 0) | (ns <= 0) | (blk * BLOCK > hi):
        tl.store(scratch_ptr + soff, tl.zeros((), tl.int64))
        return
    row = req * tok_stride
    p = blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    act = (p >= 0) & (p <= hi)
    k = tl.zeros([BLOCK], dtype=tl.int64)
    for i in tl.static_range(0, MAXM):
        e = n - 1 - i                                    # the i-th token from the end
        y = tl.load(tok_ptr + row + tl.maximum(e, 0), mask=e >= 0, other=-2)
        q = p - i
        a = act & (q >= 0)
        x = tl.load(tok_ptr + row + tl.maximum(q, 0), mask=a, other=-1)
        act = a & (x == y)
        k = k + act.to(tl.int64)
    score = tl.where(k > 0, k * (L + 1) + p + 1, 0)
    tl.store(scratch_ptr + soff, tl.max(score, axis=0))


@triton.jit
def _copy_finalize(tok_ptr, tok_stride, idx_ptr, total_ptr, plen_ptr, scratch_ptr, scratch_stride, nblocks, flag_ptr,
                   drafts_ptr, kout_ptr, L, M, D: tl.constexpr, D_PO2: tl.constexpr, NB_PO2: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_ptr + b).to(tl.int64)
    j = tl.arange(0, NB_PO2)
    s = tl.max(tl.load(scratch_ptr + b * scratch_stride + j, mask=j < nblocks, other=0), axis=0)
    n = tl.load(total_ptr + tl.maximum(req, 0), mask=req >= 0, other=0).to(tl.int64)
    plen = tl.load(plen_ptr + tl.maximum(req, 0), mask=req >= 0, other=0).to(tl.int64)
    has = s > 0
    s1 = tl.maximum(s - 1, 0)
    k = s1 // (L + 1)
    p = s1 - k * (L + 1)
    conf = tl.minimum(k, n - plen)
    go = has & (conf >= M) & (req >= 0)
    d = tl.arange(0, D_PO2)
    dm = d < D
    t = tl.load(tok_ptr + tl.maximum(req, 0) * tok_stride + p + 1 + d, mask=dm & go, other=-1)
    tl.store(drafts_ptr + b * D + d, t.to(tl.int64), mask=dm)
    tl.store(flag_ptr + b, go.to(tl.int32))
    tl.store(kout_ptr + b, tl.where(has, k, 0))


@triton.jit
def _copy_rows(values_ptr, vs0, vs1, idx_ptr, flag_ptr, drafts_ptr, V, D: tl.constexpr, BLOCK_V: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1).to(tl.int64)
    f = tl.load(flag_ptr + b)
    req = tl.load(idx_ptr + b).to(tl.int64)
    if (f == 0) | (req < 0):
        return
    x = tl.load(drafts_ptr + b * D + d)
    base = values_ptr + req * vs0 + d * vs1
    for c0 in range(0, V, BLOCK_V):
        c = c0 + tl.arange(0, BLOCK_V)
        v = tl.where(c == x, 0.0, float("-inf"))
        tl.store(base + c, v.to(values_ptr.dtype.element_ty), mask=c < V)


class Proposal:
    """One call's result on the GPU: flag [B] int32 (a copy), drafts [B, D] int64 (the continuation), k [B] (the longest
    backward match found, before the answer's bound)."""

    def __init__(self, flag, drafts, k):
        self.flag, self.drafts, self.k = flag, drafts, k


def propose(tokens, idx_mapping, total_len, prompt_len, ok, num_sampled, D: int, m: int = M, maxm: int = MAXM,
            scratch=None) -> Proposal:
    """The copy proposal for a batch: tokens [R, L] int32 (the requests' verified tokens, total_len of them each),
    idx_mapping [B] (batch row -> request row; < 0 skips), prompt_len [R], ok [R] (the entry rule), num_sampled [B] (a row
    with none sampled is a prompt still being read: no copy)."""
    B = int(idx_mapping.shape[0])
    L = int(tokens.shape[1])
    nb = triton.cdiv(L, BLOCK)
    dev = tokens.device
    if scratch is None or scratch.shape[0] < B or scratch.shape[1] < nb:
        scratch = torch.zeros((max(B, 1), nb), dtype=torch.int64, device=dev)
    flag = torch.zeros(B, dtype=torch.int32, device=dev)
    drafts = torch.full((B, D), -1, dtype=torch.int64, device=dev)
    k = torch.zeros(B, dtype=torch.int64, device=dev)
    if B == 0:
        return Proposal(flag, drafts, k)
    _copy_scan[(B, nb)](tokens, tokens.stride(0), idx_mapping, total_len, ok, num_sampled, scratch, scratch.stride(0), L, D,
                        MAXM=maxm, BLOCK=BLOCK)
    _copy_finalize[(B,)](tokens, tokens.stride(0), idx_mapping, total_len, prompt_len, scratch, scratch.stride(0), nb, flag,
                         drafts, k, L, m, D=D, D_PO2=triton.next_power_of_2(D), NB_PO2=triton.next_power_of_2(nb))
    return Proposal(flag, drafts, k)


def apply(prop: Proposal, draft_tokens, values, idx_mapping) -> None:
    """The proposal into the step's drafts (batch order, their first D columns where a copy was found) and the drafter's
    logits cache (values [R, positions, V], row = request row): point masses at the copied tokens."""
    B, D = prop.drafts.shape
    if B == 0:
        return
    f = prop.flag[:, None].bool()
    draft_tokens[:B, :D] = torch.where(f, prop.drafts.to(draft_tokens.dtype), draft_tokens[:B, :D])
    if values is not None:
        _copy_rows[(B, D)](values, values.stride(0), values.stride(1), idx_mapping, prop.flag, prop.drafts,
                           values.shape[2], D=D, BLOCK_V=1024)


@triton.jit
def _gscan(tok_ptr, tok_stride, idx_ptr, idx_stride, total_ptr, ok_ptr, on_ptr, scratch_ptr, scratch_stride, L, D,
           MAXM: tl.constexpr, BLOCK: tl.constexpr):
    """_copy_scan for the graph form: a batch row's request from idx_ptr[b * idx_stride] (the drafter's sample rows,
    -1 for a padded row), no sampled count (a prompt still being read has no answer tokens: its match confirms 0), and the
    device flag on_ptr (0: no copy)."""
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    soff = b * scratch_stride + blk
    req = tl.load(idx_ptr + b * idx_stride).to(tl.int64)
    on = tl.load(on_ptr)
    n = tl.load(total_ptr + tl.maximum(req, 0), mask=req >= 0, other=0).to(tl.int64)
    okr = tl.load(ok_ptr + tl.maximum(req, 0), mask=req >= 0, other=0)
    hi = n - 1 - D
    if (req < 0) | (okr == 0) | (on == 0) | (blk * BLOCK > hi):
        tl.store(scratch_ptr + soff, tl.zeros((), tl.int64))
        return
    row = req * tok_stride
    p = blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    act = (p >= 0) & (p <= hi)
    k = tl.zeros([BLOCK], dtype=tl.int64)
    for i in tl.static_range(0, MAXM):
        e = n - 1 - i
        y = tl.load(tok_ptr + row + tl.maximum(e, 0), mask=e >= 0, other=-2)
        q = p - i
        a = act & (q >= 0)
        x = tl.load(tok_ptr + row + tl.maximum(q, 0), mask=a, other=-1)
        act = a & (x == y)
        k = k + act.to(tl.int64)
    score = tl.where(k > 0, k * (L + 1) + p + 1, 0)
    tl.store(scratch_ptr + soff, tl.max(score, axis=0))


@triton.jit
def _gfinal(tok_ptr, tok_stride, idx_ptr, idx_stride, total_ptr, plen_ptr, scratch_ptr, scratch_stride, nblocks, flag_ptr,
            drafts_ptr, drafts_stride, out_ptr, out_stride, cnt_ptr, L, M, D: tl.constexpr, D_PO2: tl.constexpr,
            NB_PO2: tl.constexpr):
    """_copy_finalize for the graph form: the continuation also written over the step's drafts (out, in place, only
    where a copy was found), and the counters (copies, rows with a request) by atomics: no torch operation follows."""
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_ptr + b * idx_stride).to(tl.int64)
    j = tl.arange(0, NB_PO2)
    s = tl.max(tl.load(scratch_ptr + b * scratch_stride + j, mask=j < nblocks, other=0), axis=0)
    n = tl.load(total_ptr + tl.maximum(req, 0), mask=req >= 0, other=0).to(tl.int64)
    plen = tl.load(plen_ptr + tl.maximum(req, 0), mask=req >= 0, other=0).to(tl.int64)
    has = s > 0
    s1 = tl.maximum(s - 1, 0)
    k = s1 // (L + 1)
    p = s1 - k * (L + 1)
    conf = tl.minimum(k, n - plen)
    go = has & (conf >= M) & (req >= 0)
    d = tl.arange(0, D_PO2)
    dm = d < D
    t = tl.load(tok_ptr + tl.maximum(req, 0) * tok_stride + p + 1 + d, mask=dm & go, other=-1).to(tl.int64)
    tl.store(drafts_ptr + b * drafts_stride + d, t, mask=dm)
    tl.store(out_ptr + b * out_stride + d, t, mask=dm & go)
    tl.store(flag_ptr + b, go.to(tl.int32))
    tl.atomic_add(cnt_ptr, go.to(tl.int64))
    tl.atomic_add(cnt_ptr + 1, (req >= 0).to(tl.int64))


@triton.jit
def _grows(values_ptr, vs0, vs1, idx_ptr, idx_stride, flag_ptr, drafts_ptr, drafts_stride, V, CHUNK,
           BLOCK_V: tl.constexpr):
    """_copy_rows for the graph form: program (b, d, c) writes columns c * CHUNK .. of row d of the request's rows."""
    b = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1).to(tl.int64)
    c = tl.program_id(2).to(tl.int64)
    f = tl.load(flag_ptr + b)
    req = tl.load(idx_ptr + b * idx_stride).to(tl.int64)
    if (f == 0) | (req < 0):
        return
    x = tl.load(drafts_ptr + b * drafts_stride + d)
    base = values_ptr + req * vs0 + d * vs1
    lo = c * CHUNK
    hi = tl.minimum(lo + CHUNK, V)
    for c0 in range(lo, hi, BLOCK_V):
        cc = c0 + tl.arange(0, BLOCK_V)
        v = tl.where(cc == x, 0.0, float("-inf"))
        tl.store(base + cc, v.to(values_ptr.dtype.element_ty), mask=cc < hi)


def gstep(rows: int, idx, idx_stride: int, D: int, out, values, st: dict) -> None:
    """The graph form's proposal for `rows` batch rows: requests at idx[b * idx_stride] (-1: none), D drafts written over
    out[b, :D] where a copy is found, their rows of `values` (the drafter's logits cache, row = request row) point masses.
    st: the persistent buffers (tok, total, plen, ok, on, scratch, flag, drafts, cnt). Launches three kernels and nothing
    else, so that a CUDA graph can hold it."""
    if rows < 1 or D < 1:
        return
    tok, sc, dr = st["tok"], st["scratch"], st["drafts"]
    L, nb = int(tok.shape[1]), int(sc.shape[1])
    _gscan[(rows, nb)](tok, tok.stride(0), idx, idx_stride, st["total"], st["ok"], st["on"], sc, sc.stride(0), L, D,
                       MAXM=st.get("maxm", MAXM), BLOCK=BLOCK)
    _gfinal[(rows,)](tok, tok.stride(0), idx, idx_stride, st["total"], st["plen"], sc, sc.stride(0), nb, st["flag"], dr,
                     dr.stride(0), out, out.stride(0), st["cnt"], L, st.get("m", M), D=D, D_PO2=triton.next_power_of_2(D),
                     NB_PO2=triton.next_power_of_2(nb))
    if values is not None:
        V = int(values.shape[2])
        chunk = triton.cdiv(triton.cdiv(V, VSPLIT), 1024) * 1024
        _grows[(rows, D, triton.cdiv(V, chunk))](values, values.stride(0), values.stride(1), idx, idx_stride, st["flag"],
                                                  dr, dr.stride(0), V, chunk, BLOCK_V=1024)


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _bind_graph(spec, rs, dev, vals) -> bool:
    """K31_COPY_GRAPH: the proposal inside spec._generate_draft (captured with the drafter's graphs). False: not possible
    with this drafter (the eager form serves)."""
    for a in ("_generate_draft", "sample_idx_mapping", "draft_tokens", "num_speculative_steps"):
        if not hasattr(spec, a):
            _LOG(f"K31_COPY_GRAPH: off (the drafter has no {a}): the eager form")
            return False
    if spec.sample_idx_mapping.dtype != torch.int64 or spec.draft_tokens.dtype != torch.int64:
        _LOG("K31_COPY_GRAPH: off (other types of the drafter's buffers): the eager form")
        return False
    R = int(rs.max_num_reqs)
    st = {"tok": rs.all_token_ids.gpu, "total": rs.total_len.gpu, "plen": rs.prompt_len.gpu, "ok": _S["ok"],
          "on": torch.ones(1, dtype=torch.int32, device=dev), "scratch": _S["scratch"],
          "flag": torch.zeros(R, dtype=torch.int32, device=dev), "drafts": torch.zeros((R, 16), dtype=torch.int64, device=dev),
          "cnt": torch.zeros(2, dtype=torch.int64, device=dev)}
    _S.update(g=st, on_v=1, dummy=False, pin=torch.zeros(2, dtype=torch.int64, pin_memory=dev.type == "cuda"))
    orig_gen = spec._generate_draft

    def _generate_draft(num_reqs, *a, **kw):
        out = orig_gen(num_reqs, *a, **kw)
        if (not _S["dummy"] or _capturing()) and (MANY or int(num_reqs) <= 1):   # (captured always, in one request's
            # graphs unless K31_COPY_MANY; a dummy run's eager step not)
            n = int(spec.num_speculative_steps)                            # (K31_DRAFT_FEW: this step's count)
            gstep(int(num_reqs), spec.sample_idx_mapping, n, min(n, 16), spec.draft_tokens, vals, st)
        return out
    spec._generate_draft = _generate_draft
    orig_propose = spec.propose

    def propose_g(*a, **kw):
        _S["dummy"] = bool(kw.get("dummy_run"))
        v = 0 if flags.get("K31_COPY", "1") in ("", "0") else 1            # (the runtime flag, as a device flag the
        if v != _S["on_v"]:                                                #  graphs read: set before the drafter's step)
            st["on"].fill_(v)
            _S["on_v"] = v
        out = orig_propose(*a, **kw)
        if not _S["dummy"]:
            _S["n"] += 1
            if _S["n"] in (100, 1000) or _S["n"] % 20000 == 0:
                c = _S["pin"].tolist()                                     # (copied at the last such step: no sync)
                _S["pin"].copy_(st["cnt"], non_blocking=True)
                _LOG(f"K31_COPY: {c[0]} copy proposals in {c[1]} drafted rows (by the last count; {_S['n']} steps)")
        return out
    spec.propose = propose_g
    return True


def bind(runner) -> None:
    """runner.load_model, after every other module that wraps the drafter (its propose is wrapped last)."""
    if not ON or _S["spec"] is not None:
        return
    spec = getattr(runner, "speculator", None)
    rs = getattr(runner, "req_states", None)
    if spec is None or rs is None or not hasattr(rs, "all_token_ids") or not hasattr(rs, "total_len"):
        _LOG("K31_COPY: off (no drafter or no request states)")
        return
    dl = getattr(spec, "draft_logits", None)
    if dl is None or getattr(dl, "row_mapping", None) is not None:
        _LOG("K31_COPY: off (the drafter's logits cache is missing or sharded: a copy's point-mass rows could not be "
             "written, and the verifier would read another proposal)")
        return
    dev = rs.total_len.gpu.device
    R = int(rs.max_num_reqs)
    L = int(rs.all_token_ids.gpu.shape[1])
    _S.update(spec=spec, rs=rs, ok_np=np.zeros(R, dtype=np.int32), ok=torch.zeros(R, dtype=torch.int32, device=dev),
              copied=torch.zeros(2, dtype=torch.int64, device=dev),
              scratch=torch.zeros((R, triton.cdiv(L, BLOCK)), dtype=torch.int64, device=dev))
    orig_add = rs.add_request

    def add_request(req_id, prompt_len, all_token_ids, *a, **kw):
        out = orig_add(req_id, prompt_len, all_token_ids, *a, **kw)
        i = rs.req_id_to_index.get(req_id)
        if i is not None:
            _S["ok_np"][i] = 1 if (not TOOL or has_tool_result(all_token_ids[:prompt_len])) else 0
            _S["ok"][i] = int(_S["ok_np"][i])
        return out
    rs.add_request = add_request
    if GRAPH and _bind_graph(spec, rs, dev, dl.values):
        _warm_graph(spec, rs, dev)
        _LOG(f"K31_COPY={MODE} K31_COPY_GRAPH=1: copy drafts inside the drafter's step (its CUDA graphs) where the answer's "
             f"last {M}+ tokens match earlier ones (up to {MAXM}), "
             f"{'requests whose prompt holds a tool result' if TOOL else 'every request'}, "
             f"{'with any number of conversations (K31_COPY_MANY=1)' if MANY else 'with one conversation'}")
        return
    orig_propose = spec.propose

    def propose_(*a, **kw):
        out = orig_propose(*a, **kw)
        if kw.get("dummy_run") or out is None or out.dim() != 2 or out.shape[1] < 1:
            return out
        if flags.get("K31_COPY", "1") in ("", "0"):      # (the runtime flag: copies off in a started engine, for an A/B;
            return out                                   #  both stations switch between the same steps, lc-a.sh's flags)
        batch = a[0] if a else kw.get("input_batch")
        nsamp = a[5] if len(a) > 5 else kw.get("num_sampled")
        n_spec = int(kw.get("num_speculative_tokens") or out.shape[1])
        if batch is None or nsamp is None or n_spec < 1:
            return out
        if not MANY and batch.num_reqs > 1:              # (copies with one conversation only, unless K31_COPY_MANY)
            _S["many"] += 1
            return out
        rows_np = getattr(batch, "idx_mapping_np", None)
        if TOOL and rows_np is not None:                 # (the entry rule on the host: a step none of whose requests
            r = rows_np[:batch.num_reqs]                 #  holds a tool result can copy nothing, so it launches nothing;
            if not _S["ok_np"][r[r >= 0]].any():         #  the kernels would write nothing there)
                _S["skip"] += 1
                return out
        idx = batch.idx_mapping[:batch.num_reqs]
        prop = propose(rs.all_token_ids.gpu, idx, rs.total_len.gpu, rs.prompt_len.gpu, _S["ok"], nsamp[:batch.num_reqs],
                       min(n_spec, out.shape[1]), scratch=_S["scratch"])
        dl = getattr(spec, "draft_logits", None)
        apply(prop, out, dl.values if dl is not None and getattr(dl, "row_mapping", None) is None else None, idx)
        _S["copied"][0] += prop.flag.sum()
        _S["copied"][1] += prop.flag.numel()
        _S["n"] += 1
        if (_S["n"] in (100, 1000) or _S["n"] % 20000 == 0) and not torch.cuda.is_current_stream_capturing():
            c = _S["copied"].tolist()
            _LOG(f"K31_COPY: {c[0]} copy proposals in {c[1]} drafted rows ({_S['n']} steps; {_S['skip']} more with no "
                 f"tool result and {_S['many']} of several conversations launched nothing)")
        return out
    spec.propose = propose_
    _warm(spec, rs, dev)
    _LOG(f"K31_COPY={MODE}: copy drafts where the answer's last {M}+ tokens match earlier ones (up to {MAXM}), "
         f"{'requests whose prompt holds a tool result' if TOOL else 'every request'}, "
         f"{'with any number of conversations (K31_COPY_MANY=1)' if MANY else 'with one conversation'}")


def _warm_graph(spec, rs, dev) -> None:
    """The graph form's kernels compiled at load (before any capture) for every count a step may draft: one row whose
    request is -1 (its index read at stride D, as the drafter's sample rows), which writes nothing."""
    table = getattr(getattr(spec, "speculative_config", None), "num_speculative_tokens_per_batch_size", None) or []
    ds = sorted(({int(getattr(spec, "num_speculative_steps", 0) or 0)} | {int(e[2]) for e in table}) - {0})
    st = _S["g"]
    try:
        for d in ds:                                     # (the served buffers and strides, so that the same Triton
            neg = torch.full((max(d, 1),), -1, dtype=torch.int64, device=dev)   # specializations serve the captures)
            gstep(1, neg, d, min(d, 16), spec.draft_tokens, spec.draft_logits.values, st)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        st["cnt"].zero_()
        _LOG(f"K31_COPY_GRAPH: the kernels compiled for {ds} drafts")
    except Exception as ex:  # noqa: BLE001
        _LOG(f"K31_COPY_GRAPH: the kernels' warm-up failed ({type(ex).__name__}: {ex})")


def _warm(spec, rs, dev) -> None:
    """The kernels compiled at load for every count a step may draft (the drafter's own and the drafts table's), so that no
    Triton compile falls inside a served step: one batch row whose request is -1, which writes nothing."""
    table = getattr(getattr(spec, "speculative_config", None), "num_speculative_tokens_per_batch_size", None) or []
    ds = sorted(({int(getattr(spec, "num_speculative_steps", 0) or 0)} | {int(e[2]) for e in table}) - {0})
    if not ds:
        return
    try:
        dl = getattr(spec, "draft_logits", None)
        vals = dl.values if dl is not None and getattr(dl, "row_mapping", None) is None else None
        neg = torch.full((1,), -1, dtype=torch.int64, device=dev)
        none = torch.zeros(1, dtype=torch.int32, device=dev)
        for d in ds:
            prop = propose(rs.all_token_ids.gpu, neg, rs.total_len.gpu, rs.prompt_len.gpu, _S["ok"], none, d,
                           scratch=_S["scratch"])
            apply(prop, torch.zeros((1, d), dtype=torch.int64, device=dev), vals, neg)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        _LOG(f"K31_COPY: the kernels compiled for {ds} drafts")
    except Exception as ex:  # noqa: BLE001
        _LOG(f"K31_COPY: the kernels' warm-up failed ({type(ex).__name__}: {ex}); they compile at their first step")
