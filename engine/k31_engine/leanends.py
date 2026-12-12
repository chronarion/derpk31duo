"""K31_LEAN_ENDS=1 (docs/lean-ends.md): the copies at the end of a decode forward's graph, and the rows' gather after it.

  - The drafter reads five hidden states of the target (after layers 76, 80, .. 92). vLLM keeps them until the graph's end and
    copies them there into its output buffers, one after the other, with the head waiting behind (10 us). Here each is
    computed straight into its buffer, where it is tapped; the copies at the end then find source and destination the
    same, and torch launches none.
  - The sampler's rows are gathered out of the graph's output by index even when they are all of it, in order (a decode
    step); there the gather is left out."""
import os
import sys

import numpy as np
import torch

ON = os.environ.get("K31_LEAN_ENDS", "0") == "1"
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"bound": False, "taps": 0, "whole": 0}


class _Whole:
    """Stands in for the hidden states in runner.sample's one use of them, hidden_states[logits_indices]."""

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, _indices):
        return self.rows


def whole(input_batch) -> bool:
    """Whether the step's logits rows are its tokens, all of them in order (host values only)."""
    cu, qsl, n = input_batch.cu_num_logits_np, input_batch.query_start_loc_np, input_batch.num_reqs
    return len(cu) == n + 1 and len(qsl) >= n + 1 and np.array_equal(cu, qsl[:n + 1]) and \
        int(cu[-1]) == int(input_batch.logits_indices.shape[0])


def buffer(mgr, layers, layer_idx: int, like):
    """The output buffer's rows for the state tapped after `layer_idx`, or None (not a capture, no buffers yet, another
    shape)."""
    if mgr is None or not torch.cuda.is_current_stream_capturing():
        return None
    bufs = getattr(mgr, "aux_hidden_states", None)
    if not bufs or len(bufs) != len(layers) or (layer_idx + 1) not in layers:
        return None
    b = bufs[layers.index(layer_idx + 1)]
    if b.dim() != 2 or like.dim() != 2 or b.shape[1] != like.shape[1] or b.dtype != like.dtype or \
            like.shape[0] > b.shape[0] or not b.is_contiguous():
        return None
    return b[:like.shape[0]]


def bind(runner) -> None:
    """runner.load_model, after the other wrappers of runner.sample (vsplit.py's)."""
    if not ON or _S["bound"]:
        return
    _S["bound"] = True
    m = next((x for x in runner.model.modules() if hasattr(x, "_capture_aux_hidden_stream")), None)
    if m is None or getattr(m, "_aux_attn_res_stream", True):
        _LOG("K31_LEAN_ENDS: the drafter's hidden states as before (the model taps them in another form)")
    else:
        orig = m._capture_aux_hidden_stream

        def _capture_aux_hidden_stream(layer_idx, prefix_sum, pending_mlp_out, block_residual):
            b = None if pending_mlp_out is None else \
                buffer(getattr(runner, "cudagraph_manager", None), list(m.aux_hidden_state_layers), layer_idx, prefix_sum)
            if b is None:
                return orig(layer_idx, prefix_sum, pending_mlp_out, block_residual)
            torch.add(prefix_sum, pending_mlp_out, out=b)
            _S["taps"] += 1
            if _S["taps"] == 1:
                _LOG(f"K31_LEAN_ENDS: the drafter's hidden states computed into the graphs' output buffers (first: "
                     f"{b.shape[0]} rows after layer {layer_idx})")
            return b
        m._capture_aux_hidden_stream = _capture_aux_hidden_stream
    if getattr(runner, "batch_sharder", None) is not None:
        return
    orig_sample = runner.sample

    def sample(hidden_states, input_batch, grammar_output):
        if torch.is_tensor(hidden_states) and hidden_states.dim() == 2 and whole(input_batch):
            _S["whole"] += 1
            if _S["whole"] == 1:
                _LOG("K31_LEAN_ENDS: a step whose rows are all sampled takes them without a gather")
            hidden_states = _Whole(hidden_states[:input_batch.logits_indices.shape[0]])
        return orig_sample(hidden_states, input_batch, grammar_output)
    runner.sample = sample
