"""K31_DRAFT_CAND=1 (docs/draft-candidates.md): the DSpark drafter's last stage on candidates.

Per drafted token vLLM's loop adds the Markov head's bias over the whole vocabulary to the position's logits (a 30 us
multiplication), masks and samples (nine small kernels). Here csrc/draftcand.cu first keeps, in every slice of 512 tokens,
the 16 with the largest logit at each position (5,120 of 163,840), then computes each position's bias, top-k / top-p
(K31_DRAFT_TOPP's, over the candidates) and draw for those alone: all four positions in one kernel for one conversation, one
kernel a position for several. The verifier's copy of a row is -inf outside the candidates kept, so speculative sampling stays exact: only which tokens are proposed can change.

K31_DRAFT_CAND=2 (a diagnostic): vLLM's loop drafts as before; the candidates are found too, and the log says how many of
the drafted tokens are among them. It costs a second pass of the drafter's head.

With the drafter's head by halves (K31_LS_VSPLIT_DRAFT=1) each station finds the candidates of its half of the vocabulary and
the candidates alone cross (10 KB a row instead of 160).

It serves graphs of up to 8 conversations on the served drafter (markovfuse.why_not's list of reasons, and bind()'s);
anything else keeps vLLM's loop."""
import ctypes
import os
import sys
import types

import torch

MODE = int(os.environ.get("K31_DRAFT_CAND", "0") or 0)
ON = MODE > 0
LIB = os.environ.get("K31_DRAFT_CAND_LIB", "/engine/band/libdraftcand.so")
SL, KC = 512, 16                     # tokens per slice, candidates kept in it
MAXR = 8                             # conversations
MAX_RANKS, MAX_PEERS = 8, 7
SPLIT = os.environ.get("K31_DRAFT_CAND_SPLIT", "1") == "1"   # with K31_LS_VSPLIT_DRAFT: the candidates cross, not the rows
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"lib": None, "st": None}


class _Sel(ctypes.Structure):
    """csrc/draftcand.cu Sel."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("base", "ci0", "ci1", "cv0", "cv1", "idx", "cache")] + \
               [(n, ctypes.c_longlong) for n in ("base_stride", "cs0", "cs1")] + \
               [(n, ctypes.c_int) for n in ("R", "s0", "ns", "n")]


class _Step(ctypes.Structure):
    """csrc/draftcand.cu Step."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("w1", "w2", "ci0", "ci1", "cv0", "cv1", "ids", "anchor", "tok", "idx",
                                               "pos", "temp", "seeds", "topp", "topk", "cache", "x", "g", "bg", "bt",
                                               "done", "turn", "err")] + \
               [(n, ctypes.c_longlong) for n in ("tok_stride", "cs0", "cs1")] + \
               [(n, ctypes.c_int) for n in ("i", "R", "n")]


class _ArgsN(ctypes.Structure):
    """csrc/draftcand.cu ArgsN (448 bytes): N-way select, step, and draft arguments."""
    _fields_ = [("base", ctypes.c_void_p), ("w1", ctypes.c_void_p), ("w2", ctypes.c_void_p),
                ("ci", ctypes.c_void_p * MAX_RANKS), ("cv", ctypes.c_void_p * MAX_RANKS)] + \
               [(n, ctypes.c_void_p) for n in ("ids", "anchor", "tok", "idx", "pos", "temp", "seeds", "topp", "topk",
                                               "cache", "x", "g", "bg", "bt", "done", "turn", "err",
                                               "seq_ctr", "status")] + \
               [(n, ctypes.c_longlong) for n in ("base_stride", "tok_stride", "cs0", "cs1", "timeout_ns")] + \
               [("s_off", ctypes.c_int * (MAX_RANKS + 1)), ("peer_bytes", ctypes.c_uint32 * MAX_PEERS)] + \
               [(n, ctypes.c_int) for n in ("op", "i", "R", "n", "s0", "ns", "n_ranks", "me")] + \
               [("tag", ctypes.c_uint32), ("pad", ctypes.c_uint32)]


assert ctypes.sizeof(_ArgsN) == 448, f"draftcand.cu ArgsN is 448 bytes, got {ctypes.sizeof(_ArgsN)}"


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        if (so.draftcand_sizes(0), so.draftcand_sizes(1)) != (ctypes.sizeof(_Sel), ctypes.sizeof(_Step)):
            raise RuntimeError(f"{LIB}: its arguments differ from this module's: rebuild it (build.sh)")
        for f in (so.draftcand_select, so.draftcand_step, so.draftcand_draft):
            f.restype, f.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]
        if hasattr(so, "draftcand_args_n_size"):
            so.draftcand_args_n_size.restype, so.draftcand_args_n_size.argtypes = ctypes.c_int, []
            if so.draftcand_args_n_size() != ctypes.sizeof(_ArgsN):
                raise RuntimeError(f"{LIB}: ArgsN takes {so.draftcand_args_n_size()} bytes there, "
                                   f"{ctypes.sizeof(_ArgsN)} here: rebuild it (build.sh)")
            so.draftcand_launch_n.restype, so.draftcand_launch_n.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]
        _S["lib"] = so
    return _S["lib"]


class State:
    """One speculator's candidates and scratch."""

    def __init__(self, dev):
        so = lib()
        self.V, self.N, self.n = (so.draftcand_sizes(k) for k in (2, 3, 4))
        self.S, rows = self.V // SL, MAXR * self.n
        # per half of the vocabulary: each row's candidates, their places in their slices (0 .. 511) and logits
        self.ci = torch.zeros((2, rows, self.S // 2, KC), dtype=torch.int16, device=dev)
        self.cv = torch.zeros((2, rows, self.S // 2, KC), dtype=torch.bfloat16, device=dev)
        self.x = torch.zeros((MAXR, self.N), dtype=torch.float32, device=dev)
        self.g = torch.zeros((MAXR, self.N), dtype=torch.float32, device=dev)
        self.bg = torch.zeros(1024, dtype=torch.float32, device=dev)
        self.bt = torch.zeros(1024, dtype=torch.int32, device=dev)
        self.done = torch.zeros(MAXR, dtype=torch.int32, device=dev)
        self.turn = torch.zeros(1, dtype=torch.int64, device=dev)
        self.err = torch.zeros(1, dtype=torch.int32, device=dev)
        self.none = torch.full((rows,), -1, dtype=torch.int64, device=dev)


def _launch(f, args) -> None:
    rc = f(torch.cuda.current_stream().cuda_stream, ctypes.byref(args))
    if rc:
        raise RuntimeError(f"K31_DRAFT_CAND: a kernel failed to launch ({rc})")


def select(st: State, base, idx, values, n: int = 0) -> None:
    """The candidates of each row of `base` [requests x positions, V] BF16; `values` (the verifier's rows) filled with
    -inf for the rows whose request idx[row] >= 0. n: the positions, at most the kernels' four (0: those)."""
    n = n or st.n
    a = _Sel(base=base.data_ptr(), ci0=st.ci[0].data_ptr(), ci1=st.ci[1].data_ptr(), cv0=st.cv[0].data_ptr(),
             cv1=st.cv[1].data_ptr(), idx=idx.data_ptr(), cache=values.data_ptr(), base_stride=base.stride(0),
             cs0=values.stride(0), cs1=values.stride(1), R=base.shape[0] // n, s0=0, ns=st.S, n=n)
    _launch(lib().draftcand_select, a)


def half_bytes(st: State, rows: int) -> int:
    """One station's message (N = 2): `rows` rows' candidates of its half, the places then the logits."""
    return rows * (st.S // 2) * KC * 4


def shard_bytes(rows: int, ns: int) -> int:
    """One station's message (N-way): `rows` rows' candidates of its `ns` slices, the places then the logits."""
    return int(rows) * int(ns) * KC * 4


def select_half(st: State, half, lo: int, idx, values, out: int, n: int = 0) -> None:
    """select() on one half [rows, V / 2] of the base logits, tokens lo .. lo + V / 2: the half's candidates at address
    `out` (half_bytes)."""
    h, rows, n = lo // (st.V // 2), half.shape[0], n or st.n
    a = _Sel(base=half.data_ptr(), ci0=st.ci[0].data_ptr(), ci1=st.ci[1].data_ptr(), cv0=st.cv[0].data_ptr(),
             cv1=st.cv[1].data_ptr(), idx=idx.data_ptr(), cache=values.data_ptr(), base_stride=half.stride(0),
             cs0=values.stride(0), cs1=values.stride(1), R=rows // n, s0=h * (st.S // 2), ns=st.S // 2, n=n)
    setattr(a, f"ci{h}", out)
    setattr(a, f"cv{h}", out + half_bytes(st, rows) // 2)
    _launch(lib().draftcand_select, a)


def select_shard_n(st: State, shard, ranges: list, me: int, idx, values, out: int, n: int = 0) -> None:
    """N-way select on rank `me`'s vocab shard [rows, w_me]: writes ci/cv at `out` and fills all S slices of cache."""
    so = lib()
    if not hasattr(so, "draftcand_launch_n"):
        raise RuntimeError(f"{LIB}: lacks draftcand_launch_n: rebuild it (build.sh)")
    nr, rows, n = len(ranges), shard.shape[0], n or st.n
    s_off = [lo // SL for lo, _ in ranges] + [st.S]
    s0, ns = s_off[me], s_off[me + 1] - s_off[me]
    sb = shard_bytes(rows, ns)
    a = _ArgsN(base=shard.data_ptr(), idx=idx.data_ptr(), cache=values.data_ptr(), base_stride=shard.stride(0),
               cs0=values.stride(0), cs1=values.stride(1), op=0, R=rows // n, n=n, s0=s0, ns=ns, n_ranks=nr, me=me)
    a.ci[me] = int(out)
    a.cv[me] = int(out) + sb // 2
    for r, v in enumerate(s_off):
        a.s_off[r] = int(v)
    _launch(so.draftcand_launch_n, a)


def draft(st: State, R: int, w1, w2, ids, anchor, tok, idx, pos, temp, seeds, topp, topk, values, at=None, n: int = 0) -> None:
    """R requests' drafts tok[:R] from the selected candidates, and their rows for the verifier. `at`: the addresses of the
    two halves' candidates (select_half's form) instead of the state's own; n: the positions (0: four)."""
    n = n or st.n
    a = _Step(w1=w1.data_ptr(), w2=w2.data_ptr(), ci0=st.ci[0].data_ptr(), ci1=st.ci[1].data_ptr(),
              cv0=st.cv[0].data_ptr(), cv1=st.cv[1].data_ptr(), ids=ids.data_ptr(), anchor=anchor.data_ptr(),
              tok=tok.data_ptr(), idx=idx.data_ptr(), pos=pos.data_ptr(), temp=temp.data_ptr(), seeds=seeds.data_ptr(),
              topp=None if topp is None else topp.data_ptr(), topk=None if topk is None else topk.data_ptr(),
              cache=values.data_ptr(), x=st.x.data_ptr(), g=st.g.data_ptr(), bg=st.bg.data_ptr(), bt=st.bt.data_ptr(),
              done=st.done.data_ptr(), turn=st.turn.data_ptr(), err=st.err.data_ptr(), tok_stride=tok.stride(0),
              cs0=values.stride(0), cs1=values.stride(1), i=0, R=R, n=n)
    for h in range(2 if at is not None else 0):
        setattr(a, f"ci{h}", at[h])
        setattr(a, f"cv{h}", at[h] + half_bytes(st, R * n) // 2)
    if R == 1 and n == st.n:
        _launch(lib().draftcand_draft, a)
        return
    for i in range(n):
        a.i = i
        _launch(lib().draftcand_step, a)


def draft_n(st: State, R: int, w1, w2, ids, anchor, tok, idx, pos, temp, seeds, topp, topk, values, at_by_rank: list,
            ranges: list, me: int, n: int = 0, wait_meta: dict = None) -> None:
    """N-way draft from `at_by_rank[0..n_ranks-1]` candidate buffers with canonical lowest-global-rank tie-breaking."""
    so = lib()
    if not hasattr(so, "draftcand_launch_n"):
        raise RuntimeError(f"{LIB}: lacks draftcand_launch_n: rebuild it (build.sh)")
    nr, n = len(ranges), n or st.n
    rows = R * n
    s_off = [lo // SL for lo, _ in ranges] + [st.S]
    a = _ArgsN(w1=w1.data_ptr(), w2=w2.data_ptr(), ids=ids.data_ptr(), anchor=anchor.data_ptr(), tok=tok.data_ptr(),
               idx=idx.data_ptr(), pos=pos.data_ptr(), temp=temp.data_ptr(), seeds=seeds.data_ptr(),
               topp=None if topp is None else topp.data_ptr(), topk=None if topk is None else topk.data_ptr(),
               cache=values.data_ptr(), x=st.x.data_ptr(), g=st.g.data_ptr(), bg=st.bg.data_ptr(), bt=st.bt.data_ptr(),
               done=st.done.data_ptr(), turn=st.turn.data_ptr(), err=st.err.data_ptr(), tok_stride=tok.stride(0),
               cs0=values.stride(0), cs1=values.stride(1), op=2 if (R == 1 and n == st.n) else 1, i=0, R=R, n=n,
               n_ranks=nr, me=me)
    for r, v in enumerate(s_off):
        a.s_off[r] = int(v)
    for r in range(nr):
        ns_r = s_off[r + 1] - s_off[r]
        sb_r = shard_bytes(rows, ns_r)
        a.ci[r] = int(at_by_rank[r])
        a.cv[r] = int(at_by_rank[r]) + sb_r // 2
    if wait_meta is not None:
        a.seq_ctr = wait_meta["seq_ptr"]
        a.status = wait_meta["status"]
        a.timeout_ns = int(wait_meta["timeout_ns"])
        a.tag = int(wait_meta["tag"])
        for p, pb in enumerate(wait_meta.get("peer_bytes", ())):
            a.peer_bytes[p] = int(pb)
    if R == 1 and n == st.n:
        _launch(so.draftcand_launch_n, a)
        return
    for i in range(n):
        a.i = i
        if i > 0:
            a.seq_ctr = None
        _launch(so.draftcand_launch_n, a)


def more_ok(spec, n: int) -> bool:
    """A drafter of more positions than the kernels' n (the copy build's DRAFTS=7): served when K31_DRAFT_FEW drafts n at
    times (its smaller counts, the drafts table's); such steps take the candidates, steps of more positions vLLM's loop
    (_sample_sequential). Today's drafter has the kernels' count and never comes here."""
    from . import draftfew
    return spec.num_speculative_steps > n and draftfew.ON and n in draftfew.counts(spec)


def why_not(spec) -> str:
    """'' when the candidates serve this speculator, else the reason."""
    from . import drafttopp, markovfuse
    why = markovfuse.why_not(spec)
    if why:
        return why
    if not os.path.exists(LIB):
        return f"no {LIB}: run build.sh"
    so = lib()
    V = so.draftcand_sizes(2)
    if spec.num_speculative_steps != so.draftcand_sizes(4) and not more_ok(spec, so.draftcand_sizes(4)):
        return f"{spec.num_speculative_steps} drafted tokens (the kernels': {so.draftcand_sizes(4)})"
    head = spec.model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.shape[1] != 512 or w2.shape[0] < V or w1.shape[0] < V or spec.model.logits_processor.org_vocab_size != V:
        return f"Markov weights {tuple(w1.shape)}, {tuple(w2.shape)}, " \
               f"vocabulary {spec.model.logits_processor.org_vocab_size} (the kernels': {V} x 512)"
    dl = spec.draft_logits
    if dl is None or dl.row_mapping is not None:
        return "no draft logits for the verifier, or a sharded copy of them"
    v = dl.values
    if v.dtype != torch.bfloat16 or v.dim() != 3 or v.shape[1] < spec.num_speculative_steps or v.shape[2] < V or \
            v.stride(2) != 1:
        return f"the verifier's draft logits {tuple(v.shape)} {v.dtype}"
    if getattr(spec, "draft_watermarker", None) is not None or getattr(spec, "use_fp64_gumbel", False) or \
            getattr(spec, "acceptance_estimator", None) is not None:
        return "a draft watermark, FP64 noise or an acceptance estimator"
    tp = spec.__dict__.get("_k31_dtopp_state")
    if (tp is not None and tp.argmax) or drafttopp.DRAFT_TEMP != 1.0:
        return "K31_DRAFT_ARGMAX or K31_DRAFT_TEMP"
    if spec.draft_tokens.dtype != torch.int64 or spec.input_buffers.input_ids.dtype != torch.int32 or \
            spec.sample_idx_mapping.dtype != torch.int64 or spec.sample_pos.dtype != torch.int64:
        return "other types of the speculator's buffers"
    return ""


def _sample_sequential(spec, num_reqs: int, head_hidden) -> None:
    """DSparkSpeculator._sample_sequential on candidates."""
    st = _S["st"]
    if num_reqs > MAXR or spec.num_speculative_steps > st.n:      # (more positions than the kernels': more_ok)
        return type(spec)._sample_sequential(spec, num_reqs, head_hidden)
    n = spec.num_speculative_steps
    T = num_reqs * n
    if MODE == 2:
        type(spec)._sample_sequential(spec, num_reqs, head_hidden)
    hidden, values, at = head_hidden[spec.sample_indices[:T]], spec.draft_logits.values, None
    vs = getattr(spec.model, "_k31_vsplit", None)                # (K31_LS_VSPLIT_DRAFT)
    half = vs.draft_half(hidden) if vs is not None and MODE == 1 and SPLIT else None
    n_way = half is not None and getattr(vs, "n_ranks", 2) > 2
    if n_way:
        nr, me, ranges = vs.n_ranks, vs.me, vs.ranges
        bytes_all = [shard_bytes(T, (hi - lo) // SL) for lo, hi in ranges]
        send, lands = vs.wire.c_slots_n(max(bytes_all))
        select_shard_n(st, half, ranges, me, spec.sample_idx_mapping, values, send, n)
        peer_bytes = [bytes_all[r] for r in range(nr) if r != me]
        vs.wire.c_exchange_n(bytes_all[me], peer_bytes)
        at = [send if r == me else lands[r if r < me else r - 1] for r in range(nr)]
    elif half is not None:
        size = half_bytes(st, T)
        send, land = vs.wire.c_slots(size)
        select_half(st, half, vs.lo, spec.sample_idx_mapping, values, send, n)
        vs.wire.c_exchange(size)
        at = (send, land) if vs.lo == 0 else (land, send)
    else:
        base = spec.model.compute_draft_logits(hidden)
        _check(st, base, T)
        if MODE == 2:
            _count(spec, st, num_reqs, base, values)
            return
        select(st, base, spec.sample_idx_mapping, values, n)
    head = spec.model.model.markov_head
    tp = spec.__dict__.get("_k31_dtopp_state")
    if n_way:
        draft_n(st, num_reqs, head.markov_w1.weight, head.markov_w2.weight, spec.input_buffers.input_ids,
                spec._anchor_idx, spec.draft_tokens, spec.sample_idx_mapping, spec.sample_pos, spec.temperature,
                spec.seeds, None if tp is None else tp.topp, None if tp is None else tp.topk, values, at, vs.ranges,
                vs.me, n)
    else:
        draft(st, num_reqs, head.markov_w1.weight, head.markov_w2.weight, spec.input_buffers.input_ids,
              spec._anchor_idx, spec.draft_tokens, spec.sample_idx_mapping, spec.sample_pos, spec.temperature,
              spec.seeds, None if tp is None else tp.topp, None if tp is None else tp.topk, values, at, n)


def _check(st: State, base, T: int) -> None:
    if base.dtype != torch.bfloat16 or tuple(base.shape) != (T, st.V) or base.stride(1) != 1:
        raise RuntimeError(f"K31_DRAFT_CAND: the drafter's logits are {tuple(base.shape)} {base.dtype}")


def _count(spec, st: State, num_reqs: int, base, values) -> None:
    """K31_DRAFT_CAND=2: how many of the drafted tokens are candidates ([drafted, among them] per position)."""
    n = st.n
    T = num_reqs * n
    select(st, base, st.none, values)                            # (no request: the verifier's rows stay)
    tok = spec.draft_tokens[:num_reqs].reshape(-1)
    live = spec.sample_idx_mapping[:T] >= 0
    rows = torch.arange(T, device=tok.device)
    half = st.S // 2
    hit = (st.ci[tok // SL // half, rows, tok // SL % half].to(torch.int64) == (tok % SL)[:, None]).any(1) & live
    st.seen[0] += live.view(num_reqs, n).sum(0)
    st.seen[1] += hit.view(num_reqs, n).sum(0)


def bind(runner) -> None:
    """runner.load_model, after the draft top-p's bind and before any graph capture."""
    if not ON:
        return
    spec = getattr(runner, "speculator", None)
    why = "no drafter" if spec is None or getattr(spec, "model", None) is None else why_not(spec)
    if why:
        _LOG(f"K31_DRAFT_CAND: off ({why}): vLLM's loop drafts")
        return
    st = _S["st"] = State(spec.device)
    spec._sample_sequential = types.MethodType(_sample_sequential, spec)
    st.seen = torch.zeros((2, st.n), dtype=torch.int64, device=spec.device)
    orig_propose, pin, box = spec.propose, torch.zeros(1, dtype=torch.int32, pin_memory=True), [0]

    def propose(*a, _orig=orig_propose, **kw):
        out = _orig(*a, **kw)
        box[0] += 1
        if box[0] % 1000 == 0:
            if int(pin[0]):                                      # (copied 1,000 steps ago)
                _LOG(f"WARNING K31_DRAFT_CAND: {int(pin[0])} draft steps gave up waiting for their candidates")
            pin.copy_(st.err, non_blocking=True)
            if MODE == 2:
                d, h = st.seen.tolist()
                _LOG(f"K31_DRAFT_CAND=2: of {sum(d)} drafted tokens {sum(h)} ({100 * sum(h) / max(sum(d), 1):.3f}%) are "
                     f"candidates; by position {', '.join(f'{100 * y / max(x, 1):.3f}%' for x, y in zip(d, h))}")
        return out
    spec.propose = propose
    _LOG(f"K31_DRAFT_CAND={MODE}: the drafter's last stage " +
         ("as vLLM's, counting the drafted tokens that are candidates" if MODE == 2 else
          f"on {st.N} of {st.V} tokens, {st.n} positions, up to {MAXR} conversations a graph" +
          (f"; steps of {spec.num_speculative_steps} drafts take vLLM's loop" if spec.num_speculative_steps > st.n else "")))
