"""K31_COMMIT_SIDE=1 (round 7, item 3: between forwards): the KDA state commit and the mamba postprocess of a decode
step on a stream of their own, beside the drafter, joined before anything reads or rewrites what they write.

After rejection sampling, the runner's postprocess_sampled calls MambaHybridModelState.postprocess_state: the accepted
counts scattered into num_accepted_tokens_gpu, RecoverSSMState.commit_step (the plan, the convolution compaction and
_commit_kda_state_kernel, which folds the accepted tokens into every KDA layer's state: 0.28-0.35 ms per step in E1's
e0 trace) and, with mamba_cache_mode "align" (served: prefix caching), _postprocess_recoverssm_align_kernel and the
fused align postprocess (the running state saved to its block-aligned slot), all on the main stream between the sampler
and the drafter. The drafter (DSpark) reads none of the target's KDA or convolution states nor those buffers, and the
next readers are the next step's request updates (add_request), input preparation (preprocess_state, prepare_attn) and
forward. So a decode step's postprocess_state runs on a side stream that first waits for everything the main stream
has queued (the sampler's counts, post_update's num_computed_tokens), its event is recorded, and main waits for it
first thing in the next execute_model (hook._patch_runner) and in every MambaHybridModelState method that reads or
writes those buffers (add_request, preprocess_state, prepare_attn), whichever comes first. The drafter's ~1 ms of
mostly latency-bound kernels runs beside the commit instead of after it; the same kernels on the same inputs write the
same states. Prompt steps (an int num_sampled) and calls under CUDA graph capture stay inline. The call's tensors are
kept referenced until the join (their memory is the main stream's).
(The first form, 13416ba, moved RecoverSSMState.commit_step alone and kept align-mode calls inline: with the served
align mode it moved nothing.)"""
import os
import sys

import torch

ON = os.environ.get("K31_COMMIT_SIDE", "0") == "1"
# K31_SCORE_SIDE=1 (docs/verifier.md): the routing scores' commit (unitk.commit, 5 us between the sampler and post-update) on
# the same stream, ahead of the KDA commit: nothing before the next forward reads what it writes
SCORE = ON and os.environ.get("K31_SCORE_SIDE", "0") == "1"
_S: dict = {"stream": None, "ev": None, "keep": None, "n": 0, "pre": None}
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
JOINERS = ("add_request", "preprocess_state", "prepare_attn")


def join() -> None:
    """The current stream waits for the last side postprocess (before anything reads what it wrote)."""
    ev = _S["ev"] if _S["ev"] is not None else _S["pre"] and _S["pre"][0]
    if ev is None or torch.cuda.is_current_stream_capturing():
        return
    torch.cuda.current_stream().wait_event(ev)
    _S["ev"] = None
    _S["keep"] = None
    _S["pre"] = None


def score(fn, *keep) -> None:
    """K31_SCORE_SIDE: fn() (the scores' commit) on the side stream, behind what the current stream was given; joined with
    the KDA commit that follows it there, or, where none does, by itself at the next joiner. keep: its tensors."""
    main = torch.cuda.current_stream()
    if _S["pre"] is not None or torch.cuda.is_current_stream_capturing():
        return fn()
    if _S["stream"] is None:
        _S["stream"] = torch.cuda.Stream(device=main.device)
    side = _S["stream"]
    side.wait_stream(main)
    with torch.cuda.stream(side):
        fn()
        ev = torch.cuda.Event()
        ev.record(side)
    _S["pre"] = (ev, keep)


def _decode_graph(input_batch=None, cudagraph_mode=None, *a, **k) -> bool:
    """prepare_attn's arguments: a decode step (every request at most the verify's rows) replayed from a full graph."""
    mode = k.get("cudagraph_mode", cudagraph_mode)
    ib = k.get("input_batch", input_batch)
    if mode is None or ib is None or str(mode).rsplit(".", 1)[-1] != "FULL":
        return False
    q = getattr(ib, "max_query_len", None)
    if q is None:
        n = getattr(ib, "num_scheduled_tokens", None)
        q = int(n.max()) if n is not None and len(n) else None
    return q is not None and 0 < int(q) <= 8


def patch(module) -> None:
    """module: vllm.v1.worker.gpu.model_states.mamba_hybrid."""
    cls = getattr(module, "MambaHybridModelState", None)
    if not ON or cls is None or getattr(cls, "_k31_cs", False):
        return
    orig = cls.postprocess_state

    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None, _orig=orig):
        if _S["ev"] is not None:
            join()                                # (a postprocess not joined yet: in order)
        if isinstance(num_sampled, int) or getattr(self, "recoverssm", None) is None \
                or torch.cuda.is_current_stream_capturing():
            join()
            from . import commitsplit                    # (K31_COMMIT_SPLIT: and behind the last second part)
            commitsplit.join2()
            return _orig(self, idx_mapping, num_sampled, num_computed_tokens)
        main = torch.cuda.current_stream()
        if _S["stream"] is None:
            _S["stream"] = torch.cuda.Stream(device=main.device)
        side = _S["stream"]
        side.wait_stream(main)
        with torch.cuda.stream(side):
            from . import commitsplit                    # (K31_COMMIT_SPLIT: behind the last second part; split or not)
            commitsplit.decide(self)
            try:
                out = _orig(self, idx_mapping, num_sampled, num_computed_tokens)
            finally:
                commitsplit.done()                       # (the step's commits, every KDA group's, are done)
            ev = torch.cuda.Event()
            ev.record(side)
        _S["ev"] = ev
        _S["keep"] = (idx_mapping, num_sampled, num_computed_tokens, _S["pre"])
        _S["pre"] = None                          # (on the same stream, before it)
        _S["n"] += 1
        if _S["n"] in (1, 1000):
            _LOG(f"K31_COMMIT_SIDE: the step's KDA commit and mamba postprocess beside the drafter ({_S['n']} steps)")
        return out

    for name in JOINERS:
        f = getattr(cls, name, None)
        if f is None:
            continue

        def joined(self, *a, _f=f, _n=name, **k):
            join()
            from . import commitsplit                    # K31_COMMIT_SPLIT: a new request's state, a forward that is not a
            if commitsplit.ON and (_n == "add_request" or (_n == "prepare_attn" and not _decode_graph(*a, **k))):
                commitsplit.join2()                      # decode step's full graph: behind the second part too
            return _f(self, *a, **k)
        joined.__name__ = name
        setattr(cls, name, joined)
    cls.postprocess_state = postprocess_state
    cls._k31_cs = True
    _LOG("K31_COMMIT_SIDE: decode steps' postprocess_state (KDA commit, align postprocess) on its own stream, joined "
         "at the next step's start or the first reader")
