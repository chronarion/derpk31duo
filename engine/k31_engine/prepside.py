"""K31_PREP_SIDE=1 (docs/between-streams.md, item 2): a decode step's input preparation beside the drafter.

After the drafter's graph, vLLM's runner prepares the next forward on the main stream: about 25 small kernels and
copies in a row (the batch's indices, positions and lengths, the gathered block tables, the mamba align
bookkeeping, the attention metadata of every layer kind), 86 us of latency between the drafter's end and the next graph
(L13a's trace). All of it but two kernels depends only on the step's accepted counts, known before the drafter starts.
With vLLM's asynchronous scheduling the host launches it long before the GPU gets there, so here it goes to a side
stream (the KDA commit's, commitside.py, if that is on: the commit must be done first anyway), behind an event the
main stream records right after the drafter's own input preparation (the last reader of the target's input buffers).
Back on the main stream, after the drafter: `combine_sampled_and_draft_tokens` (it writes the drafts into the input
ids) and `compute_slot_mappings` (its buffer also holds the drafter's query slots), then the forward's graph. The main
stream waits for the side stream before each of them, so the same kernels read and write the same bytes in an order
their data allows: the results are the ones of the serial order, bit for bit.

The slots are computed twice: the attention metadata's builders, on the side stream, read them too (the DSA index stores no
key for a token whose slot is the pad slot), so the side stream computes a copy of its own for them. (The first form, up to
5d5d5ae, did not: the builders read the drafter's query slots, the step's fifth row looked like padding and its index key
was never stored; past 2,048 tokens the DSA layers selected without it, and the two stations not always alike.)

Only a step that repeats the one before it: the same requests in the same order with as many tokens and drafts, the
same captured graph, no request added or finished, no cache block appended, zeroed or copied. Then re-gathering the block
tables beside the drafter, which reads them too, rewrites the bytes that are there. Every other step runs as before.

The side stream's tensors (the batch's, the attention metadata's) are read on the main stream, up to the step's last
kernels after its drafter; they are kept referenced for two more such steps, so that their memory is not handed to a
later preparation first."""
import importlib
import os
import sys
from collections import Counter, deque

import torch

ON = os.environ.get("K31_PREP_SIDE", "0") == "1"
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
DFLASH = "vllm.v1.worker.gpu.spec_decode.dflash.speculator"
BLOCK_TABLE = "vllm.v1.worker.gpu.block_table"
HYBRID = "vllm.v1.worker.gpu.model_states.mamba_hybrid"
# stream: ours if the commit has none; on: launches go to the side stream now; main: the stream to come back to;
# e1: recorded after the drafter's input preparation; prev: the last step's shape; dirty: cache blocks appended
# slots: the side stream's own copy of the slot mappings
_S: dict = {"stream": None, "on": False, "used": False, "main": None, "side": None, "e1": None, "prev": None,
            "dirty": False, "bound": None, "keep": deque(maxlen=3), "n": 0, "why": Counter(), "slots": None}


def side_stream(main):
    """The commit's side stream (K31_COMMIT_SIDE), else one of our own."""
    from . import commitside
    if commitside.ON:
        if commitside._S["stream"] is None:
            commitside._S["stream"] = torch.cuda.Stream(device=main.device)
        return commitside._S["stream"]
    if _S["stream"] is None:
        _S["stream"] = torch.cuda.Stream(device=main.device)
    return _S["stream"]


def _meet() -> None:
    """The main stream waits for what the side stream was given so far."""
    ev = torch.cuda.Event()
    ev.record(_S["side"])
    _S["main"].wait_event(ev)


def back() -> None:
    """Launches go to the main stream again, behind everything the side stream was given."""
    if not _S["on"]:
        return
    _S["on"] = False
    torch.cuda.set_stream(_S["main"])
    _meet()


def note_drafter() -> None:
    """Right after the drafter's input preparation was launched (the current stream is the main one)."""
    if torch.cuda.is_current_stream_capturing():
        return
    ev = torch.cuda.Event()
    ev.record()
    _S["e1"] = ev


def _shape(so, st, desc) -> tuple:
    """What a step's preparation depends on besides the device state, as host values."""
    return (tuple(st.req_ids), st.idx_mapping_np.tobytes(), st.num_scheduled_tokens.tobytes(),
            None if st.num_draft_tokens_np is None else st.num_draft_tokens_np.tobytes(), st.num_tokens, desc)


def why_not(so, st, desc, e1) -> str:
    """'' when this step's preparation may run beside the drafter, else the reason. Uses and renews the last step's
    shape; `st` is the runner's BatchReqState, `desc` the dispatched graph, `e1` the drafter's event."""
    shape = None if st is None or st.has_prefill or st.num_draft_tokens_np is None or \
        not (st.num_draft_tokens_np > 0).all() else _shape(so, st, desc)
    prev, _S["prev"] = _S["prev"], shape
    dirty, _S["dirty"] = _S["dirty"], False
    if shape is None:
        return "not a verify step of every request"
    if shape != prev:
        return "another batch than the last step's"
    if so.scheduled_new_reqs or so.finished_req_ids or getattr(so, "preempted_req_ids", None) or \
            so.scheduled_cached_reqs.resumed_req_ids:
        return "requests came or went"
    if dirty or so.new_block_ids_to_zero or so.kv_cache_block_copies:
        return "cache blocks changed"
    if getattr(so, "has_structured_output_requests", False):
        return "structured output"
    if getattr(so, "skip_drafts", False):
        return "a step without drafts"
    if str(desc.cg_mode).rsplit(".", 1)[-1] != "FULL" or getattr(desc, "num_ubatches", 1) != 1:
        return "no full graph"
    if e1 is None:
        return "the drafter did not run before it"
    from . import flags
    if flags.get("K31_PREP_SIDE", "1") != "1":           # (the runtime flags' file: one engine measures both)
        return "switched off while serving"
    return ""


def refused(runner) -> str:
    """'' when this runner's preparation is the one read for this module, else the reason it stays serial."""
    if getattr(runner, "speculator", None) is None:
        return "no drafter"
    for name in ("pcp_manager", "pp_handler", "lora_config", "adaptive_verification", "fast_prefill", "ubatch_runner",
                 "aux_output_connector"):
        if getattr(runner, name, None) is not None:
            return name
    if getattr(runner, "uses_inputs_embeds", False):
        return "the embeddings are computed before the graph"
    if getattr(runner, "dcp_size", 1) > 1 or getattr(runner, "dp_size", 1) > 1:
        return "several ranks"
    if getattr(getattr(runner, "model_config", None), "rswa_window", None) is not None:
        return "R-SWA"
    ms = getattr(runner, "model_state", None)
    if ms is not None and getattr(ms, "rope_state", None) is not None:
        return "multi-dimensional positions"
    return ""


def _wrap_combine(module) -> None:
    """The runner module's combine_sampled_and_draft_tokens: on the main stream, behind the side stream's positions."""
    orig = module.combine_sampled_and_draft_tokens
    if getattr(orig, "_k31_prep", False):
        return

    def combine(*a, _orig=orig, **kw):
        if not _S["on"]:
            return _orig(*a, **kw)
        _meet()
        with torch.cuda.stream(_S["main"]):
            return _orig(*a, **kw)
    combine._k31_prep = True
    combine._k31 = getattr(orig, "_k31", False)
    module.combine_sampled_and_draft_tokens = combine


def _wrap_block_tables(module) -> None:
    cls = module.BlockTables
    if getattr(cls, "_k31_prep", False):
        return
    orig_slots, orig_append = cls.compute_slot_mappings, cls.append_block_ids

    def compute_slot_mappings(self, *a, _orig=orig_slots, **kw):
        if not _S["on"]:
            return _orig(self, *a, **kw)
        with torch.cuda.stream(_S["main"]):            # (combine's wait, earlier in the step, covers the positions)
            shared = _orig(self, *a, **kw)             # for the forward's graph
        if len(a) > 4 or kw.get("out") is not None:    # (the caller's own buffer, not the drafter's)
            return shared
        own = _S["slots"]
        if own is None or own.shape != self.slot_mappings.shape:
            own = _S["slots"] = torch.zeros_like(self.slot_mappings)
        return _orig(self, *a, **kw, out=own)          # for the metadata's builders, beside the drafter

    def append_block_ids(self, req_index, new_block_ids, overwrite, _orig=orig_append):
        if overwrite or any(len(b) for b in new_block_ids):
            _S["dirty"] = True
        return _orig(self, req_index, new_block_ids, overwrite)
    cls.compute_slot_mappings = compute_slot_mappings
    cls.append_block_ids = append_block_ids
    cls._k31_prep = True


def _wrap_dflash(module) -> None:
    orig = module.prepare_dflash_inputs
    if getattr(orig, "_k31_prep", False):
        return

    def prepare_dflash_inputs(*a, _orig=orig, **kw):
        out = _orig(*a, **kw)
        note_drafter()
        return out
    prepare_dflash_inputs._k31_prep = True
    module.prepare_dflash_inputs = prepare_dflash_inputs


def _wrap_model_state(cls) -> None:
    """The model state's prepare_attn is the preparation's last piece: back to the main stream after it."""
    if getattr(cls, "_k31_prep", False):
        return
    orig = cls.prepare_attn

    def prepare_attn(self, *a, _orig=orig, **kw):
        out = _orig(self, *a, **kw)
        back()
        return out
    cls.prepare_attn = prepare_attn
    cls._k31_prep = True


def _wrap_runner(cls) -> None:
    if getattr(cls, "_k31_prep", False):
        return
    orig_inputs, orig_exec = cls.prepare_inputs, cls.execute_model

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, *a, _orig=orig_inputs, **kw):
        e1, _S["e1"] = _S["e1"], None
        why = why_not(scheduler_output, batch_req_state, batch_desc, e1)
        if why:
            _S["why"][why] += 1
            return _orig(self, scheduler_output, batch_req_state, batch_desc, *a, **kw)
        main = torch.cuda.current_stream()
        side = side_stream(main)
        side.wait_event(e1)
        from . import commitside
        if commitside._S["ev"] is not None:             # (a commit not joined yet: the side stream joins it)
            side.wait_event(commitside._S["ev"])
        _S["main"], _S["side"], _S["on"], _S["used"] = main, side, True, True
        _S["n"] += 1
        if _S["n"] in (1, 1000) or _S["n"] % 20000 == 0:
            _LOG(f"K31_PREP_SIDE: the step's input preparation beside the drafter ({_S['n']} steps; serial: "
                 f"{', '.join(f'{v} {k}' for k, v in _S['why'].most_common(6)) or 'none'})")
        torch.cuda.set_stream(side)
        return _orig(self, scheduler_output, batch_req_state, batch_desc, *a, **kw)

    def execute_model(self, *a, _orig=orig_exec, **kw):
        _S["used"] = False
        try:
            out = _orig(self, *a, **kw)
        finally:
            back()                                      # (an exception, or a path without prepare_attn)
        st = getattr(self, "execute_model_state", None)
        if _S["used"] and st is not None:               # (not the state itself: a prompt step's holds its hidden rows)
            _S["keep"].append((st.input_batch, st.attn_metadata))
            from . import crumbs
            if crumbs.ON:                               # (a diagnostic)
                try:
                    crumbs.guard(_S["keep"], _S["side"])
                except Exception as e:                  # noqa: BLE001
                    crumbs.ON = False
                    _LOG(f"K31_CRUMBS: the kept batches go unwatched ({type(e).__name__}: {e})")
        return out
    cls.prepare_inputs, cls.execute_model = prepare_inputs, execute_model
    cls._k31_prep = True


def bind(runner) -> None:
    """runner.load_model, after the other patches of the same functions."""
    if not ON or _S["bound"] is not None:
        return
    why = refused(runner)
    _S["bound"] = not why
    if why:
        _LOG(f"K31_PREP_SIDE: off ({why}): the serial preparation")
        return
    _wrap_combine(importlib.import_module(type(runner).__module__))
    _wrap_block_tables(importlib.import_module(BLOCK_TABLE))
    _wrap_dflash(importlib.import_module(DFLASH))
    _wrap_model_state(importlib.import_module(HYBRID).MambaHybridModelState)
    _wrap_runner(type(runner))
    _LOG("K31_PREP_SIDE: plain decode steps' input preparation on the side stream, beside the drafter")
