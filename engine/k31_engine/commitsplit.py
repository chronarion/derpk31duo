"""K31_COMMIT_SPLIT=k (docs/between-many.md, "The KDA commit beside the forward"; with K31_COMMIT_SIDE=1, K31_COMMIT_CUDA=1 and
K31_KDA_CORE=1): a decode step's KDA state commit folds the KDA layers 0 .. k-1 on the commit's side stream as before (commitside.py:
the next step starts behind it), and layers k .. on a stream of its own, beside the next forward. That forward waits for it right
before layer k's KDA core (kdacore.BEFORE_LAUNCH): under graph capture an event-wait node (cudaEventWaitExternal, csrc/xwait.cu), so
every replay waits for the event's latest record. What else reads or rewrites those states waits for it on the host's side: the next
commit, a new request's state (add_request), and any forward that is not a decode step's full graph (prepare_attn), whose KDA layers
may not run through the core.

vLLM's align mode copies a request's states when its tokens cross one of its blocks: a step where some request is within two steps' tokens
of a boundary commits whole, before the forward, as without the split. Both stations of the lockstep decide the same way (from the
scheduler's lengths). The same kernel folds the same layers: the same bits.

vLLM groups the KDA layers (layers[i::n]) and each group commits by itself: with K31_DRAFT_KV_HOST (CONTEXT=1M, the duo's profiles) two
commits a step, of the forward's KDA layers 0, 2, 4, .. and 1, 3, 5, ... So a commit's layers are placed in the forward by their states'
addresses (split_at, once per commit context), each commit splits where its layers reach the forward's KDA layer k, every commit of an
armed step splits (until commitside's done()), and the event's last record stays behind every second part of the step (whole()). (Before
12-17 the check took the commit's layer k for the model's, which only one group of all 69 layers satisfies: in DU19 it turned the split
off at the first commit, "the commit's layer 4 is not the model's KDA layer 4".)"""
import ctypes
import os
import sys

import torch

K = int(os.environ.get("K31_COMMIT_SPLIT", "0") or 0)
ON = K > 0
LIB = os.environ.get("K31_XWAIT_LIB", "/engine/band/libxwait.so")
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
# s2/e2: the second part's stream and event; armed: this step's commits split; state_k: layer k's state address; n: commits split,
# steps whole near a block boundary; at: per commit context (id: (context, the index its second part starts at, or None))
_S: dict = {"so": None, "runner": None, "s2": None, "e2": None, "armed": False, "state_k": None, "n": [0, 0], "why": None,
            "seen": False, "ib": None, "said": set(), "at": {}}


def _once(why: str) -> None:
    """A reason a commit stays whole, logged the first time."""
    if why not in _S["said"]:
        _S["said"].add(why)
        _LOG(f"K31_COMMIT_SPLIT: a commit stays whole: {why} (said once)")


def _lib():
    if _S["so"] is None:
        so = ctypes.CDLL(LIB)
        so.xw_wait.restype, so.xw_wait.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        _S["so"] = so
    return _S["so"]


def _wait2() -> None:
    """The current stream waits for the second part's latest record (captured: an event-wait node)."""
    ext = int(torch.cuda.is_current_stream_capturing())    # (the external flag only under capture: eager calls get 401)
    rc = _lib().xw_wait(torch.cuda.current_stream().cuda_stream, ctypes.c_void_p(_S["e2"].cuda_event), ext)
    if rc:
        raise RuntimeError(f"K31_COMMIT_SPLIT: the wait failed ({rc})")


def _kda_layers():
    m = _S["runner"].model
    return [x for x in m.modules() if type(x).__name__ == "KimiK3DeltaAttention"]


def _before_core(core) -> None:
    """kdacore.BEFORE_LAUNCH: layer k's core waits for the commit's second part."""
    if _S["state_k"] is None:
        layers = _kda_layers()
        kv = getattr(layers[K], "kv_cache", None) if K < len(layers) else None
        if not isinstance(kv, (list, tuple)) or len(kv) < 2:
            return
        _S["state_k"] = kv[1].data_ptr()
    if core.a.state == _S["state_k"]:
        _wait2()
        _S["seen"] = True                                 # (the forwards' graphs and eager calls have the wait: splits allowed)


def join2() -> None:
    """The current stream waits for the second part (host-side readers; nothing when none is pending)."""
    if _S["e2"] is not None and not torch.cuda.is_current_stream_capturing():
        torch.cuda.current_stream().wait_event(_S["e2"])


def decide(state) -> None:
    """commitside's postprocess_state, before the commit: whether this step's commits split (armed, until done()); the side
    stream (current) waits for the last second part first."""
    _S["armed"] = False
    if not ON or _S["e2"] is None or _S["why"]:
        return
    if not _S["seen"]:
        return _once("KDA layer k's core has not been seen with its wait yet")
    torch.cuda.current_stream().wait_event(_S["e2"])
    from . import flags, lockstep
    if not lockstep.on() and flags.get("K31_COMMIT_SPLIT", str(K)) in ("", "0"):   # (the runtime flags' file: one engine
        return                                                                   # measures both; graphs keep their wait)
    ib = _S["ib"]                                       # (sample_tokens takes execute_model_state before this runs)
    if ib is None or not ib.num_reqs:
        return _once("no batch of the step being sampled")
    if getattr(state, "_align_mode", False):          # (no request near one of its blocks' boundaries, this step or the next)
        B = getattr(getattr(state, "_mamba_ctx", None), "block_size", 0) or 0
        if B <= 0:
            return _once("the align mode's block size is unknown")
        ub = ib.seq_lens_cpu_upper_bound[:ib.num_reqs]
        q = int(ib.num_scheduled_tokens.max()) if len(ib.num_scheduled_tokens) else 1
        if bool(((ub - q - 1).clamp_min(0) // B != (ub + q) // B).any()):
            _S["n"][1] += 1
            return
    _S["armed"] = True


def split_at(ctx):
    """kdacommit, for a commit that take() lets split: the index of the commit's layers from which on they are all the forward's
    KDA layer K or later (so the wait before layer K's core covers them): those fold beside the next forward, the ones before
    it as before. None: the commit stays whole (said once). The layers are placed by their states' addresses among the model's
    KDA layers (forward order), once per commit context."""
    if _S["why"]:
        return None
    key = id(ctx)
    had = _S["at"].get(key)
    if had is not None and had[0] is ctx:
        return had[1]
    n, at, why, place, where = len(ctx.checkpoints), None, "", {}, []
    try:
        for i, m in enumerate(_kda_layers()):
            kv = getattr(m, "kv_cache", None)
            if isinstance(kv, (list, tuple)) and len(kv) >= 2:
                place[kv[1].data_ptr()] = i
        where = [place.get(t.data_ptr()) for t in ctx.checkpoints]
    except Exception as e:                                # noqa: BLE001
        why = f"the model's KDA layers: {type(e).__name__}"
    if not why and K >= len(place):
        why = f"the model has {len(place)} KDA layers with states"
    elif not why and None in where:
        why = f"its layer {where.index(None)} is none of the model's KDA layers"
    if not why:
        at = max((i + 1 for i, p in enumerate(where) if p < K), default=0)
        if at >= n:
            at, why = None, f"all its layers are before KDA layer {K}"
    _S["at"][key] = (ctx, at)
    if why:
        _LOG(f"K31_COMMIT_SPLIT: a commit of {n} KDA layers stays whole: {why}")
    else:
        _LOG(f"K31_COMMIT_SPLIT: a commit of {n} KDA layers (the forward's {', '.join(map(str, where[:4]))}, ..) folds its "
             f"layers {at} .. (the forward's KDA layers {where[at]} ..) beside the next forward")
    return at


def take() -> bool:
    """kdacommit: whether the commit now launched splits: every commit of a step decide() armed (vLLM's groups of KDA layers
    commit one after another), until done(); never under capture."""
    return _S["armed"] and not torch.cuda.is_current_stream_capturing()


def done() -> None:
    """commitside, after a decode step's postprocess_state: no later commit splits (a prompt's, a capture's) until decide()."""
    _S["armed"] = False


def second(fn) -> None:
    """The commit's second part, fn(), on its own stream behind everything the current (side) stream was given; its event."""
    side = torch.cuda.current_stream()
    if _S["s2"] is None:
        _S["s2"] = torch.cuda.Stream(device=side.device)
    s2 = _S["s2"]
    s2.wait_stream(side)
    with torch.cuda.stream(s2):
        fn()
        _S["e2"].record(s2)
    _S["n"][0] += 1
    n = _S["n"][0]
    if n in (1, 1000) or n % 50000 == 0:
        _LOG(f"K31_COMMIT_SPLIT: {n} commits split at KDA layer {K} ({_S['n'][1]} whole near a block boundary)")


def whole() -> None:
    """A commit that did not split: the event is recorded behind it. Once a second part has run, on the second part's stream
    behind the current one: its last record stays behind every second part (recorded on the side stream after a split of the
    same step, it would let the forward and the next commit pass that split's second part)."""
    if _S["e2"] is None or torch.cuda.is_current_stream_capturing():     # (a captured record would leave the event a captured one)
        return
    cur, s2 = torch.cuda.current_stream(), _S["s2"]
    if s2 is None:
        _S["e2"].record(cur)
        return
    s2.wait_stream(cur)
    _S["e2"].record(s2)


def bind(runner) -> None:
    """runner.load_model, after kdacore's and commitside's patches."""
    if not ON or _S["runner"] is not None:
        return
    from . import commitside, kdacommit, kdacore
    why = ("needs K31_COMMIT_SIDE=1" if not commitside.ON else "needs K31_COMMIT_CUDA=1" if not kdacommit.ON else
           "needs K31_KDA_CORE=1 (the forward waits in its Core.launch)" if not kdacore.ON else
           "this kdacore.py has no BEFORE_LAUNCH" if not hasattr(kdacore, "BEFORE_LAUNCH") else
           f"{LIB} is missing (build.sh)" if not os.path.exists(LIB) else "")
    if why:
        _LOG(f"K31_COMMIT_SPLIT: off ({why})")
        _S["why"] = why
        return
    _lib()
    _S["runner"] = runner
    cls = type(runner)                                    # the step's batch, read before the runner's sample_tokens takes it
    if not getattr(cls, "_k31_split", False):
        orig = cls.sample_tokens

        def sample_tokens(self, *a, _orig=orig, **kw):
            st = getattr(self, "execute_model_state", None)
            _S["ib"] = getattr(st, "input_batch", None)
            try:
                return _orig(self, *a, **kw)
            finally:
                _S["ib"] = None
        cls.sample_tokens = sample_tokens
        cls._k31_split = True
    _S["e2"] = torch.cuda.Event()
    _S["e2"].record()                                     # (a wait on it holds nothing until the first split)
    kdacore.BEFORE_LAUNCH.append(_before_core)
    _LOG(f"K31_COMMIT_SPLIT={K}: a decode step's KDA commit folds layers {K} .. beside the next forward, which waits for them "
         f"before KDA layer {K}'s core")
