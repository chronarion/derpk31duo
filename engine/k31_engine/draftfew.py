"""K31_DRAFT_FEW=1 (docs/between-many.md A): the DSpark drafter drafts as many tokens as the next step will verify.

With several conversations the scheduler verifies fewer drafts of each (vLLM's num_speculative_tokens_per_batch_size;
K31_DRAFTS_BY), but the drafter still runs all its positions, four query rows a conversation, and the last ones' tokens are
thrown away: 32 rows through its five layers and its vocabulary head at eight conversations where 8 or 16 are of use. Here
the drafter has graphs of its own for each smaller count in that table, and a step that asks for fewer drafts takes them.

The same drafts: the drafter's attention is causal, so a position's hidden state does not see the later query rows (the
module stays off otherwise). Fewer rows may run through other kernels, or the same ones in other pieces, so a draft can
differ in its last bits; both stations of the lockstep do the same.

How: the speculator's two counts (the drafted positions and the query rows of a conversation, the same number), and what
is laid out by them, are exchanged for the length of the runner's sample_tokens, in which the drafter's context rows are
projected (ctxearly.py) and the drafts made. vLLM's own code then prepares inputs, picks graphs and samples for that
count. K31_DRAFT_FEW=2 (a diagnostic, one station): each such step also drafts all the positions, whose drafts are
served, and the log says how many of the fewer ones differ. The runtime flag of the same name: 0 all the drafts, 1 few."""
import contextlib
import os
import sys
from collections import Counter

import torch

from . import flags, lockstep

MODE = int(os.environ.get("K31_DRAFT_FEW", "0") or 0)
ON = MODE > 0
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
# few: drafts -> that count's Few; n: steps by count; same: [drafts compared, unequal] (MODE 2)
_S: dict = {"spec": None, "few": {}, "n": Counter(), "same": None, "now": None}


class Few:
    """The speculator's attributes at `count` drafts a conversation."""

    def __init__(self, spec, count: int):
        dev = spec.draft_tokens.device
        self.spec, self.count = spec, count
        self.attrs = {
            "num_speculative_steps": count, "num_query_per_req": count,
            "_anchor_idx": torch.arange(spec.max_num_reqs, dtype=torch.int64, device=dev) * count,
            "sample_col": torch.arange(count, dtype=torch.int32, device=dev).repeat(spec.max_num_reqs),
            "query_cudagraph_manager": None}
        self.mgrs = {}                         # graph set (K31_DUO_MODES: HOME / LOCK; else None) -> its graph manager

    @contextlib.contextmanager
    def use(self):
        """Inside, the speculator drafts this many."""
        d, kept = self.spec.__dict__, {}
        for k, v in self.attrs.items():
            kept[k] = d[k]
            d[k] = v
        _S["now"] = self
        try:
            yield
        finally:
            d.update(kept)
            _S["now"] = None

    def graph_for(self, reqs: int) -> bool:
        """Whether a captured graph takes `reqs` conversations."""
        m = self.attrs["query_cudagraph_manager"]
        if m is None:
            return False
        return str(m.dispatch(reqs, reqs * self.count, self.count, 0).cg_mode).rsplit(".", 1)[-1] == "FULL"


def counts(spec) -> list:
    """The smaller draft counts that the scheduler may ask for."""
    table = getattr(spec.speculative_config, "num_speculative_tokens_per_batch_size", None) or []
    return sorted({int(e[2]) for e in table} - {0} - set(range(spec.num_speculative_steps, 64)))


def why_not(spec) -> str:
    """'' when this speculator may draft fewer, else the reason."""
    if type(spec).__name__ != "DSparkSpeculator":
        return f"{type(spec).__name__}"
    if not spec.sample_from_anchor or spec.num_query_per_req != spec.num_speculative_steps:
        return "a drafter whose first query row drafts nothing"
    if spec.requires_non_causal:
        return "a drafter whose rows see later ones"
    if spec.enable_adaptive_verification or spec.draft_watermarker is not None or \
            getattr(spec, "pcp_manager", None) is not None or spec.dp_size > 1:
        return "adaptive verification, a watermark or several ranks"
    if getattr(spec.model, "sample_sequential", None) is not None or spec._draft_topk is not None:
        return "the drafter's own sampling kernels"
    for k in ("_anchor_idx", "sample_col", "query_cudagraph_manager", "num_query_per_req", "num_speculative_steps"):
        if k not in spec.__dict__:
            return f"no {k}"
    if not counts(spec):
        return "the scheduler always asks for all its drafts"
    return ""


def _graph_set():
    """The graph set being captured, or else the one running: K31_DUO_MODES captures one per mode (duomode.py), whose
    drafter graphs differ (K31_LS_VSPLIT_DRAFT: half of the head and an exchange in LOCK's only); else None."""
    from . import duomode
    return (duomode.DUO.force or duomode.DUO.cur) if duomode.ON else None


def set_mode(mode) -> None:
    """duomode.py, when the mode changes: each smaller count takes its graphs of that set. (Without it, the last capture's
    set, LOCK's, ran in HOME too: window LC3b's HOME drafter steps exchanged with a peer not in step.) duomode calls it
    only with K31_LS_VSPLIT_DRAFT=1, the one case whose drafter graphs differ by mode; otherwise the drafter's graphs are
    captured once, with no message to the other station in them."""
    for few in _S["few"].values():
        m = few.mgrs.get(mode)
        if m is not None:
            few.attrs["query_cudagraph_manager"] = m


def _capture(spec, orig) -> None:
    """The speculator's graphs, then each smaller count's (a manager per count and graph set)."""
    orig()
    base = spec.query_cudagraph_manager
    if base is None or not base.graphs:
        _LOG("K31_DRAFT_FEW: off (the drafter has no graphs)")
        return
    gset = _graph_set()
    for count, few in _S["few"].items():
        m = type(base)(spec.vllm_config, spec.device, base.cudagraph_mode, decode_query_len=count)
        # (one conversation always asks for all the drafts, but for a step or two after another has ended; with
        #  K31_DRAFTS_PLAIN, one conversation without a tool result asks for that many: its graphs are kept)
        from . import drafts as _drafts
        one = bool(_drafts.PLAIN) and count == _drafts.PLAIN
        for mode, descs in m._capture_descs.items():
            m._capture_descs[mode] = [d for d in descs if d.num_reqs is None or d.num_reqs > 1 or one]
        ok = {d for descs in m._capture_descs.values() for d in descs}
        for key, descs in m._candidates.items():
            m._candidates[key] = [d for d in descs if d in ok]
        few.attrs["query_cudagraph_manager"] = few.mgrs[gset] = m
        with few.use():
            orig()
        _LOG(f"K31_DRAFT_FEW: the drafter's graphs for {count} draft{'s' if count > 1 else ''} a conversation, "
             f"{sorted(d.num_reqs for d in m.graphs)} conversations" + (f" ({gset})" if gset else ""))


def _pick(runner):
    """The Few of the step being sampled, or None: all the drafts."""
    st = getattr(runner, "execute_model_state", None)
    if st is None or st.input_batch is None:
        return None
    few = _S["few"].get(int(st.num_spec_tokens_to_schedule))
    if few is None or (not lockstep.on() and flags.get("K31_DRAFT_FEW", "1") in ("", "0")):   # (the runtime flags' file: one
        return None                                            # engine measures both; two stations switch at different steps)
    if not few.graph_for(int(st.input_batch.num_reqs)):
        _S["n"]["no graph"] += 1
        return None
    return few


def _install_runner(cls) -> None:
    if getattr(cls, "_k31_few", False):
        return
    orig = cls.sample_tokens

    def sample_tokens(self, *a, _orig=orig, **kw):
        few = _pick(self) if _S["spec"] is getattr(self, "speculator", None) else None
        if few is None:
            return _orig(self, *a, **kw)
        n = _S["n"]
        n[few.count] += 1
        k = sum(v for c, v in n.items() if c != "no graph")
        if k in (1, 1000) or k % 20000 == 0:
            _LOG("K31_DRAFT_FEW: steps by drafts a conversation: " + ", ".join(f"{c}: {v}" for c, v in n.items()))
        with few.use():
            return _orig(self, *a, **kw)
    cls.sample_tokens = sample_tokens
    cls._k31_few = True


def _compare(spec) -> None:
    """MODE 2: propose drafts few, then all; all are served."""
    orig = spec.propose
    _S["same"] = same = torch.zeros(2, dtype=torch.int64, device=spec.draft_tokens.device)
    box = [0]

    def propose(*a, **kw):
        few = _S["now"]
        out = orig(*a, **kw)
        if few is None or kw.get("dummy_run") or flags.get("K31_DRAFT_FEW", "2") != "2":
            return out
        got = out[:, :few.count].clone()
        for k, v in few.full.items():                    # (the attributes of all the drafts, inside use())
            spec.__dict__[k] = v
        try:
            out = orig(*a, **kw)
        finally:
            spec.__dict__.update(few.attrs)
        same[0] += got.numel()
        same[1] += (got != out[:, :few.count]).sum()
        box[0] += 1
        if box[0] in (20, 100, 1000) or box[0] % 5000 == 0:
            t, bad = same.tolist()
            _LOG(f"K31_DRAFT_FEW=2: of {t} drafts {bad} differ from those of all the positions")
        return out
    spec.propose = propose


def bind(runner) -> None:
    """runner.load_model, after every other module that wraps the speculator's or the runner's functions."""
    if not ON or _S["spec"] is not None:
        return
    spec = getattr(runner, "speculator", None)
    why = "no drafter" if spec is None or getattr(spec, "model", None) is None else why_not(spec)
    if why:
        _LOG(f"K31_DRAFT_FEW: off ({why})")
        return
    _S["spec"] = spec
    _S["few"] = {c: Few(spec, c) for c in counts(spec)}
    orig_capture = spec.capture
    spec.capture = lambda: _capture(spec, orig_capture)
    if MODE == 2:
        for few in _S["few"].values():
            few.full = {k: spec.__dict__[k] for k in few.attrs if k != "query_cudagraph_manager"}

        def full_managers(orig=spec.capture):
            orig()
            for few in _S["few"].values():
                few.full["query_cudagraph_manager"] = spec.query_cudagraph_manager
        spec.capture = full_managers
        _compare(spec)
    _install_runner(type(runner))
    _LOG(f"K31_DRAFT_FEW={MODE}: the drafter drafts {sorted(_S['few'])} tokens a conversation where the next step verifies no "
         f"more")
