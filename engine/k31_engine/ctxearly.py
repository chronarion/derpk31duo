"""K31_DRAFT_CTX_EARLY=1 / 2 (docs/between-streams.md, item 3): the drafter's context part beside the sampler.

The DSpark drafter starts every step by taking in the target's verified rows: the five target states concatenated,
projected to one (fc, 257 MB int8), normed, projected to the five layers' K and V (147 MB BF16), K normed, rotated,
both written to the KV cache. About 126 us at the start of its captured graph (L13a's trace), after the sampler, whose
eleven small kernels leave the memory idle for as long. All but the rotation and the writes need only the target
forward's output, and compute the same values whatever the sampler decides (a rejected row's slot is the pad slot: its
K and V are written nowhere). So here that part is taken out of the drafter's graph:

  project (eager): the concatenation, fc, the norms and the K/V projection, into staging tensors, on the side stream
      (prepside.side_stream), forked once the verify head is launched (the rejection sampler's call);
  the graph keeps vLLM's own rotation and cache writes, reading the staging tensors, behind the projection's event.

With the verify head by halves (K31_LS_VSPLIT) it forks earlier, once the half head is launched: the halves' exchange
(~40 us) overlaps it too.

Where a step does not fork it (prompts, a batch size whose graph has not been seen yet), propose projects on the main
stream before the replay, as before. The same kernels on the same rows: the same bits.

K31_DRAFT_KV8=1: the five layers' K/V projection from an int8 copy (73 MB; w8i.py, as the drafter's other weights) instead
of the BF16 one (147 MB).

K31_DRAFT_CTX_EARLY=2: also, inside the graph, the rotation and the five layers' writes (~16 us) on a branch of their
own beside the query's first norm and projection, joined before the first attention.

K31_DRAFT_CTX_EARLY=3: as 2, and the graph's replay does not wait for the projection: only that branch does, by a small kernel
in the graph that spins on a flag the projection's end sets (csrc/ctxwait.cu). The query's path up to the first attention
runs beside the projection's last third.

K31_DRAFT_CTX_FORK=end (1.6, round 19 item 7, the deep dive's DD #3a; off: "head", as above): the projection forks at the
target forward's end, when the step's sampling starts (sample_tokens), before the verify head is launched, instead of once
the (half) head is launched. Its kernels then start beside the head's from the first, not behind them: at one conversation
the drafter waited ~120 us after the sampler for the projection (the head 122 us and the sampler 40 on main; the projection
79 + 32 us on the side stream, measured in LC3c). The same kernels on the same rows: the same bits. A runtime flag too
(the flags' file: one engine measures both)."""
import ctypes
import os
import sys

import torch
import torch.nn.functional as F

MODE = int(os.environ.get("K31_DRAFT_CTX_EARLY", "0") or 0)
ON = MODE > 0
FORK = os.environ.get("K31_DRAFT_CTX_FORK", "head") or "head"      # "head" (as before) or "end" (at sample_tokens' start)
KV8 = ON and os.environ.get("K31_DRAFT_KV8", "0") == "1"
LIB = os.environ.get("K31_CTXWAIT_LIB", "/engine/band/libctxwait.so")
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
# stage: rows -> the staging tensors; graph_reqs: (requests, drafts each) -> the drafter graph's requests (learned from
# replays);
# cur: the step being sampled (its batch, aux states); ev / rows: the projection forked for this step
_S: dict = {"spec": None, "stage": {}, "graph_reqs": {}, "cur": None, "ev": None, "rows": 0, "n": 0, "inline": 0,
            "from_stage": False, "branch": None, "branch_ev": None, "kv8": None, "flag": None, "so": None}


def refused(spec) -> str:
    """'' when this drafter's context part is the one read for this module, else the reason it stays in the graph."""
    m = getattr(getattr(spec, "model", None), "model", None)
    for name in ("_prepare_graph_forward", "_prepare_graph_replay", "_store_hidden_states", "_precompute_context_kv",
                 "_num_graph_context_tokens", "hidden_states"):
        if not hasattr(spec, name):
            return f"the speculator has no {name}"
    if getattr(spec, "_aux_staging", None) is None:
        return "no staged aux hidden states"
    for name in ("_project_context_kv", "_normalize_context_k", "_normalize_context_states", "_fused_kv_weight",
                 "_k_norm_weights", "_num_attn_layers", "_num_kv_heads", "_head_dim", "_rms_norm_eps", "layers"):
        if not hasattr(m, name):
            return f"the drafter has no {name}"
    if m._fused_kv_weight is None:
        return "quantized K/V projections"
    if not getattr(m, "use_aux_hidden_state", False):
        return "no aux hidden states"
    if getattr(m.layers[0].self_attn, "v_scale", None) is not None:
        return "scaled values"
    return ""


def _staging(spec, rows: int) -> dict:
    st = _S["stage"].get(rows)
    if st is None:
        m = spec.model.model
        w = m._fused_kv_weight
        shape = (m._num_attn_layers, rows, m._num_kv_heads, m._head_dim)
        st = _S["stage"][rows] = {"kv": torch.zeros((2, *shape), dtype=w.dtype, device=w.device),
                                  "k": torch.zeros(shape, dtype=w.dtype, device=w.device)}
    return st


def _rms_norm(out, x, weight, eps) -> None:
    from vllm import _custom_ops as ops
    ops.rms_norm(out, x, weight, eps)


def project(spec, rows: int) -> None:
    """The context part up to the normed K and the V of `rows` rows of the staged aux states, on the current stream:
    vLLM's kernels in vLLM's order (DFlashSpeculator._prepare_graph_forward, DFlashQwen3Model._project_context_kv)."""
    m = spec.model.model
    st = _staging(spec, rows)
    hs = spec.hidden_states[:rows]
    hs.copy_(spec.model.combine_hidden_states(spec._aux_staging[:rows]))
    x = m._normalize_context_states(hs)
    flat = F.linear(x, m._fused_kv_weight, m._fused_kv_bias) if _S["kv8"] is None else _S["kv8"](x, gemv=rows <= 64)
    kv = flat.view(rows, m._num_attn_layers, 2, m._num_kv_heads, m._head_dim).permute(2, 1, 0, 3, 4)
    st["kv"].copy_(kv)
    _rms_norm(st["k"], st["kv"][0], m._k_norm_weights, m._rms_norm_eps)


def _flag(what: str) -> None:
    """MODE 3: "set" the flag of the projection's end, or "take" it (wait for it and clear it), on the current stream."""
    so, f = _S["so"], _S["flag"]
    st = torch.cuda.current_stream().cuda_stream
    rc = so.ctxwait_set(st, f.data_ptr()) if what == "set" else so.ctxwait_take(st, f.data_ptr(), f.data_ptr() + 4)
    if rc:
        raise RuntimeError(f"K31_DRAFT_CTX_EARLY=3: the flag's kernel failed to launch ({rc})")


def _drop() -> None:
    """The fork not taken yet, if any, comes to nothing: the current stream waits for it, its flag is cleared."""
    ev, _S["ev"] = _S["ev"], None
    if ev is not None:
        torch.cuda.current_stream().wait_event(ev)
        if _S["flag"] is not None:
            _flag("take")


def concat(spec, aux, rows: int) -> None:
    torch.cat([h[:rows] for h in aux], dim=-1, out=spec._aux_staging[:rows])


def fork(batch, aux) -> bool:
    """With the verify head launched: the projection on the side stream, if this step's drafter will replay a graph whose
    rows are known."""
    spec = _S["spec"]
    if spec is None or aux is None or batch is None or torch.cuda.is_current_stream_capturing():
        return False
    from . import flags
    if flags.get("K31_DRAFT_CTX_EARLY", "1") in ("", "0"):    # (the runtime flags' file: one engine measures both)
        return False
    reqs = _S["graph_reqs"].get((int(batch.num_reqs), spec.num_speculative_steps))      # (K31_DRAFT_FEW: graphs by drafts)
    if reqs is None:
        return False
    rows = spec._num_graph_context_tokens(reqs)
    n = int(batch.num_tokens)
    if n > rows or len(aux) * aux[0].shape[-1] != spec._aux_staging.shape[-1]:
        return False
    from .prepside import side_stream
    main = torch.cuda.current_stream()
    side = side_stream(main)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        concat(spec, aux, n)
        project(spec, rows)
        if _S["flag"] is not None:
            _flag("set")
        ev = torch.cuda.Event()
        ev.record(side)
    _S["ev"], _S["rows"] = ev, rows
    _S["n"] += 1
    if _S["n"] in (1, 1000) or _S["n"] % 20000 == 0:
        _LOG(f"K31_DRAFT_CTX_EARLY: the drafter's context projection beside the "
             f"{'head (K31_DRAFT_CTX_FORK=end)' if fork_at_end() else 'sampler'} ({_S['n']} steps, {rows} rows; "
             f"{_S['inline']} before the drafter's graph instead)")
    return True


def fork_at_end() -> bool:
    """K31_DRAFT_CTX_FORK: "end" forks the projection when the step's sampling starts, before the verify head (the runtime
    flags' file may switch it in a running engine)."""
    from . import flags
    return flags.get("K31_DRAFT_CTX_FORK", FORK) == "end"


def at_head() -> None:
    """K31_LS_VSPLIT: the half head of the step being sampled is launched, its exchange not yet."""
    cur, _S["cur"] = _S["cur"], None
    if cur is not None:
        fork(*cur)


def _install_spec(spec) -> None:
    """The speculator's graph without the projection, its replay behind it."""
    orig_replay, orig_store = spec._prepare_graph_replay, spec._store_hidden_states

    def _prepare_graph_forward(num_reqs, attn_metadata):
        rows = spec._num_graph_context_tokens(num_reqs)
        _staging(spec, rows)
        spec.prepare_context_anchor(num_reqs, spec.target_input_buffers.query_start_loc, spec._num_rejected)
        main = torch.cuda.current_stream()
        branch = None
        if MODE >= 2:
            if _S["branch"] is None:
                _S["branch"] = torch.cuda.Stream(device=main.device)
            branch = _S["branch"]
            branch.wait_stream(main)
        _S["from_stage"] = True
        try:
            with torch.cuda.stream(branch if branch is not None else main):
                if _S["flag"] is not None:
                    _flag("take")
                spec._precompute_context_kv(0, rows)
                if branch is not None:
                    ev = torch.cuda.Event()
                    ev.record(branch)
                    _S["branch_ev"] = ev
        finally:
            _S["from_stage"] = False
        if attn_metadata is not None and spec.supports_decode_metadata_update:
            spec._update_draft_decode_metadata(attn_metadata, num_reqs)

    def _store_hidden_states(num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens=0):
        ev = _S["ev"]
        if ev is not None and num_graph_tokens == _S["rows"] and num_tokens <= num_graph_tokens:
            return                                  # (the fork concatenated the rows)
        if ev is not None:                          # (a drafter step without a graph: the fork's buffers are its own)
            _drop()
        return orig_store(num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens)

    def _prepare_graph_replay(input_batch, num_graph_reqs, last_hidden_states, aux_hidden_states, num_rejected,
                              dummy_run):
        rows = spec._num_graph_context_tokens(num_graph_reqs)
        if not dummy_run:
            _S["graph_reqs"][int(input_batch.num_reqs), spec.num_speculative_steps] = int(num_graph_reqs)
        ev = _S["ev"]
        done = ev is not None and rows == _S["rows"] and int(input_batch.num_tokens) <= rows
        if ev is not None and not (done and _S["flag"] is not None):     # (before anything here writes what the fork
            torch.cuda.current_stream().wait_event(ev)                   # writes or reads; MODE 3: the graph's branch waits)
        if not done:
            _S["ev"] = None
        orig_replay(input_batch, num_graph_reqs, last_hidden_states, aux_hidden_states, num_rejected, dummy_run)
        _S["ev"] = None
        if not done:
            _S["inline"] += 1
            if _S["flag"] is not None and ev is not None:    # (the fork's own flag is up: the projection here is the one)
                _flag("take")
            project(spec, rows)
            if _S["flag"] is not None:
                _flag("set")

    spec._prepare_graph_forward = _prepare_graph_forward
    spec._store_hidden_states = _store_hidden_states
    spec._prepare_graph_replay = _prepare_graph_replay
    m = spec.model.model
    orig_kv, orig_k = m._project_context_kv, m._normalize_context_k

    def _project_context_kv(context_states, num_ctx, *a):
        if _S["from_stage"]:
            st = _staging(spec, num_ctx)
            return st["kv"][0], st["kv"][1]
        return orig_kv(context_states, num_ctx, *a)

    def _normalize_context_k(all_k):
        if _S["from_stage"]:
            return _staging(spec, all_k.shape[1])["k"]
        return orig_k(all_k)
    m._project_context_kv = _project_context_kv
    m._normalize_context_k = _normalize_context_k
    if MODE >= 2:
        attn = m.layers[0].self_attn.attn
        orig_attn = attn.forward

        def forward(*a, **kw):
            ev, _S["branch_ev"] = _S["branch_ev"], None
            if ev is not None:                      # (the context rows' K and V are in the cache)
                torch.cuda.current_stream().wait_event(ev)
            return orig_attn(*a, **kw)
        attn.forward = forward


def _install_runner(runner) -> None:
    cls = type(runner)
    if getattr(cls, "_k31_ctx", False):
        return
    orig_tokens = cls.sample_tokens

    def sample_tokens(self, *a, **kw):
        st = getattr(self, "execute_model_state", None)
        _S["cur"] = None if st is None or not st.num_spec_tokens_to_schedule else \
            (st.input_batch, st.aux_hidden_states)
        _drop()                                     # (a step that drafted nothing left its fork)
        if _S["cur"] is not None and fork_at_end():   # K31_DRAFT_CTX_FORK=end: before the verify head is launched
            cur, _S["cur"] = _S["cur"], None
            fork(*cur)
        try:
            return orig_tokens(self, *a, **kw)
        finally:
            _S["cur"] = None
    cls.sample_tokens = sample_tokens
    cls._k31_ctx = True
    rs = runner.rejection_sampler
    rcls = type(rs)
    if not getattr(rcls, "_k31_ctx", False):
        orig_call = rcls.__call__

        def __call__(self, *a, **kw):
            cur = _S["cur"]
            if cur is not None:
                _S["cur"] = None
                fork(*cur)
            return orig_call(self, *a, **kw)
        rcls.__call__ = __call__
        rcls._k31_ctx = True


def bind(runner) -> None:
    """runner.load_model: after the drafter's weights have their served forms."""
    if not ON or _S["spec"] is not None:
        return
    spec = getattr(runner, "speculator", None)
    why = "no drafter" if spec is None or getattr(spec, "model", None) is None else refused(spec)
    if not why and getattr(runner, "rejection_sampler", None) is None:
        why = "no rejection sampler"
    if why:
        _LOG(f"K31_DRAFT_CTX_EARLY: off ({why}): the context part stays in the drafter's graph")
        return
    _S["spec"] = spec
    m = spec.model.model
    if MODE >= 3:
        _S["so"] = so = ctypes.CDLL(LIB)
        so.ctxwait_set.argtypes = [ctypes.c_void_p] * 2
        so.ctxwait_take.argtypes = [ctypes.c_void_p] * 3
        _S["flag"] = torch.zeros(2, dtype=torch.int32, device=m._fused_kv_weight.device)     # the flag; waits given up
    if KV8 and m._fused_kv_bias is None:
        from . import w8i
        _S["kv8"] = w8i.I8W(m._fused_kv_weight.data)
        _LOG(f"K31_DRAFT_KV8: the context rows' K/V projection from an int8 copy {_S['kv8'].shape} "
             f"({_S['kv8'].nbytes / 1e6:.0f} MB)")
    _install_spec(spec)
    _install_runner(runner)
    from . import vsplit
    if vsplit.ON:
        vsplit.AFTER_HEAD.append(at_head)
    _LOG(f"K31_DRAFT_CTX_EARLY={MODE}: the drafter's context projection out of its graph, beside the sampler in decode "
         f"steps" + ("; its cache writes on a branch beside the first projection" if MODE >= 2 else ""))
