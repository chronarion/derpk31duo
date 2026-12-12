"""K31_PROMPT_GRAPHS=8192,4096 (off by default; docs/prompt-graphs.md): prompt chunks of exactly these many rows run from
CUDA graphs, but for attention and the routed experts.

A prompt chunk runs eagerly: the host launches each of a layer's 40-60 dense kernels by itself (norms, projections, gates,
router, shared experts), which takes it about 6 ms a layer; the GPU needs about 3. vLLM's breakable graphs (piecewise CUDA
graphs) keep everything between two attention calls in one graph, which the host launches at once; attention, which reads
each batch's own metadata, stays eager between them. This file makes the routed experts such an eager section too: the
rounds of staged records, the RTX's picks, the lockstep's exchange. vLLM then captures the chunk sizes named here next to
its small ones.

- A break (moe_break): router, latent down-projection and shared experts are captured before it, the norm, up-projection
  and add after it. While vLLM captures, the eager part does nothing: only its output's address counts.
- Only chunks of exactly a captured size use these graphs: vLLM would pad any shorter one up to the next size
  (patch_manager). K31_PROMPT_GRAPHS_ON=0 (runtime flag) turns them off.
- One set serves both modes of K31_DUO_MODES (key): what depends on the mode is all in the eager part.

K31_PIECEWISE=0 (start-up, and a runtime flag where it is set at start-up): vLLM's own piecewise graphs, which prompt steps
of up to 40 rows run from, are not captured, or not used. In them an MoE call has the 16 staged records of a decode call,
no RTX, and the mean for every other pick (hook._forward, "a graph-sized call"); an eager prompt step stages every record
it picks. They also take about 4 s each at start-up, in both modes of K31_DUO_MODES.

K31_DRAFTS_BY (without K31_DRAFTS_FREE=1): the decode graphs are those of the steps its table makes (drafts.steps), one
each, in place of vLLM's: it rounds every size of --cudagraph-capture-sizes up to a multiple of every step length, which
leaves gaps (a step in a gap is padded into a piecewise graph: 7 conversations of 2 rows, LC2V) and makes graphs that no
step uses. The sizes given then are the drafter's, and those of the piecewise graphs.
"""
import os
import sys
from dataclasses import replace

from . import drafts, flags

SIZES = tuple(sorted({int(x) for x in os.environ.get("K31_PROMPT_GRAPHS", "").split(",") if x.strip()}))
SMALL = os.environ.get("K31_PIECEWISE", "")          # "" (vLLM's), "1" (the runtime flag decides), "0" (none captured)
LONG = 1024              # calls of at least this many rows are a prompt's, also under capture (w8i.py, w8a16.py)
_BY = os.environ.get("K31_DRAFTS_BY", "").strip()
TABLE = drafts.table(_BY) if _BY and os.environ.get("K31_DRAFTS_FREE", "0") != "1" else None
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


def check() -> None:
    if any(s < LONG for s in SIZES):
        raise ValueError(f"K31_PROMPT_GRAPHS={','.join(map(str, SIZES))}: sizes of at least {LONG} rows")


def exact(candidates: dict, sizes=SIZES) -> dict:
    """vLLM's {(rows, loras): graph descriptors that may serve them}: a size of ours serves that many rows only."""
    out = {}
    for (n, lo), descs in candidates.items():
        keep = [d for d in descs if d.num_tokens not in sizes or d.num_tokens == n]
        if keep:
            out[(n, lo)] = keep
    return out


def decode_graphs(m, full, shapes) -> None:
    """The manager's decode graphs (mode `full`): one for each (conversations, rows of each) of `shapes`, for exactly it."""
    old = m._capture_descs.get(full)
    if not old or any(d.uniform_token_count is None for d in old):
        return
    protos = list({(d.num_active_loras, d.num_ubatches): d for d in old}.values())
    descs = [replace(p, num_tokens=n * q, num_reqs=n, uniform_token_count=q) for p in protos for n, q in shapes]
    m._capture_descs[full] = sorted(descs, key=lambda d: d.num_tokens, reverse=True)
    rest = {k: [d for d in v if d.cg_mode != full] for k, v in m._candidates.items()}
    for d in descs:
        k = (d.num_tokens, d.num_active_loras)
        rest[k] = [d] + rest.get(k, [])
    m._candidates = {k: v for k, v in rest.items() if v}


def patch_manager(module) -> None:
    """vllm.v1.worker.gpu.cudagraph_utils."""
    cls = getattr(module, "CudaGraphManager", None)
    if cls is None or getattr(cls, "_k31_pgraphs", False) or not (SIZES or SMALL or TABLE):
        return
    check()
    orig_init, orig_dispatch = cls._init_candidates, cls.dispatch

    def _init_candidates(self):
        orig_init(self)
        if TABLE and type(self).__name__ in ("ModelCudaGraphManager", "CudaGraphManager"):      # (not the drafter's)
            decode_graphs(self, module.CUDAGraphMode.FULL,
                          drafts.steps(TABLE, self.max_num_reqs, self.vllm_config.num_speculative_tokens))
        self._candidates = exact(self._candidates)
        if SMALL == "0":
            pw = module.CUDAGraphMode.PIECEWISE
            self._candidates = {k: keep for k, v in self._candidates.items()
                                if (keep := [d for d in v if d.cg_mode != pw or d.num_tokens in SIZES])}
            left = [d for d in self._capture_descs.pop(pw, []) if d.num_tokens in SIZES]
            if left:
                self._capture_descs[pw] = left

    def dispatch(self, num_reqs, num_tokens, *a, **kw):
        d = orig_dispatch(self, num_reqs, num_tokens, *a, **kw)
        if d.cg_mode == module.CUDAGraphMode.PIECEWISE and not flags.on(
                "K31_PROMPT_GRAPHS_ON" if num_tokens in SIZES else "K31_PIECEWISE", "1"):
            return module.BatchExecutionDescriptor(cg_mode=module.CUDAGraphMode.NONE, num_tokens=num_tokens,
                                                   num_reqs=num_reqs)
        return d
    cls._init_candidates, cls.dispatch = _init_candidates, dispatch
    cls._k31_pgraphs = True
    if SIZES:
        _LOG(f"K31_PROMPT_GRAPHS: prompt chunks of {' and '.join(map(str, SIZES))} rows run from graphs")
    if SMALL == "0":
        _LOG("K31_PIECEWISE=0: prompt steps of up to 40 rows run as longer ones do, without vLLM's piecewise graphs")
    if TABLE:
        _LOG(f"K31_DRAFTS_BY={','.join(map(str, TABLE))}: decode graphs for the steps it makes")


def key(kw: dict, mode):
    """The breakable graphs' extra key (K31_DUO_MODES): the mode, but one set for a prompt size. With images on
    (VISION=1) vLLM passes every step's embeddings instead of its token ids: their rows count the same."""
    ids = kw.get("input_ids")
    if ids is None:
        ids = kw.get("inputs_embeds")
    return "prompt" if ids is not None and ids.shape[0] in SIZES else mode


def capturing(T: int) -> bool:
    """A prompt-size graph is being captured (in a segment of it)."""
    if T not in SIZES:
        return False
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    cap = BreakableCUDAGraphCapture.current()
    return cap is not None and cap._capturing


def eager(fn, *tensors) -> None:
    """End the segment being captured, with fn(*tensors) as the eager part after it. fn runs at every replay, not now.
    The graph owns the tensors' memory: they are held by weak references."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.utils.torch_utils import weak_ref_tensor
    refs = tuple(weak_ref_tensor(t) for t in tensors)

    def run():
        if not BreakableCUDAGraphCapture.is_active():
            fn(*refs)
    BreakableCUDAGraphCapture.current().add_eager(run)
