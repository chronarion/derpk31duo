"""K31_MARKOV_FUSE=1 (round 7, item 3: between forwards): each DSpark draft step's Markov bias and its add to the base
logits as one Triton launch, in the generic speculator's sequential loop (DSparkSpeculator._sample_sequential).

The served loop (vLLM, generic DSpark model: our drafter is not the latency_specialized one, whose FusedMarkov the
draft top-p refuses) runs per draft step markov_embed (an embedding gather of the previous token, [R, 256]),
markov_bias (the LogitsProcessor over markov_w2 [163840, 256] BF16: a cuBLAS GEMV, 30 us in E1's e0 trace at 2.8 TB/s)
and the add to the step's base logits (a BF16 tensor add), then _sample_logits. Here one kernel gathers the rows'
embeddings, streams markov_w2 once in [64, 256] tiles through tl.dot (FP32 accumulation), rounds the bias to the logits
dtype as the GEMV output is, adds it to the base logits in FP32 and rounds once (the tensor add's rounding), and writes
the step's logits; _sample_logits (the draft top-p mask, the Gumbel draw, the logits cache) is unchanged. The only
arithmetic difference is the order of the 256-term dot product (cuBLAS's against tl.dot's), so a bias can differ in
its last bit where the two FP32 sums round differently: the proposal q is still the cached row the draft was drawn
from (speculative sampling stays exact); bind() measures how often logits differ on random tokens and refuses the path
past a 1e-3 share or a difference above one unit of the last place.

Refused (vLLM's loop serves): draft top-k candidates, a confidence head, a reduced draft vocabulary, an output logit
transform, a scaled or soft-capped logits processor, a non-BF16 or quantized Markov head, a model with its own
sample_sequential."""
import os
import sys

import torch
import triton
import triton.language as tl

ON = os.environ.get("K31_MARKOV_FUSE", "0") == "1"
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"ok": None, "why": "", "n": 0}
VB = 256          # vocabulary entries a program owns
VT = 64           # tile rows of markov_w2 per dot
RB = 16           # request rows a program holds (tensor-core M; padded)


@triton.jit
def _markov_logits_kernel(prev_ptr, w1_ptr, w2_ptr, base_ptr, base_stride, out_ptr, out_stride, R, V,
                          RANK: tl.constexpr, VB_: tl.constexpr, VT_: tl.constexpr, RB_: tl.constexpr,
                          F32DOT: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.program_id(1) * RB_ + tl.arange(0, RB_)
    rmask = rows < R
    prev = tl.load(prev_ptr + rows, mask=rmask, other=0).to(tl.int64)
    k = tl.arange(0, RANK)
    emb = tl.load(w1_ptr + prev[:, None] * RANK + k[None, :], mask=rmask[:, None], other=0.0)     # [RB, RANK]
    r64 = rows.to(tl.int64)
    for t in range(0, VB_, VT_):
        v = pid * VB_ + t + tl.arange(0, VT_)
        vmask = v < V
        w = tl.load(w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :], mask=vmask[:, None], other=0.0,
                    eviction_policy="evict_first")
        if F32DOT:                           # Triton's CPU interpreter multiplies BF16 dot operands' raw bits
            acc = tl.dot(emb.to(tl.float32), tl.trans(w.to(tl.float32)), input_precision="ieee")
        else:
            acc = tl.dot(emb, tl.trans(w))                                   # [RB, VT] FP32
        m2 = rmask[:, None] & vmask[None, :]
        base = tl.load(base_ptr + r64[:, None] * base_stride + v[None, :], mask=m2, other=0.0)
        dt = base.dtype
        logits = (base.to(tl.float32) + acc.to(dt).to(tl.float32)).to(dt)   # the bias as the GEMV rounds it, one add
        tl.store(out_ptr + r64[:, None] * out_stride + v[None, :], logits, mask=m2)


def fused_logits(prev: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, base: torch.Tensor,
                 out: torch.Tensor = None) -> torch.Tensor:
    """base [R, V] (row stride free, unit column stride) + bias(prev) -> [R, V] in base's dtype."""
    R, V = base.shape
    if out is None:
        out = torch.empty((R, V), dtype=base.dtype, device=base.device)
    grid = (triton.cdiv(V, VB), triton.cdiv(R, RB))
    _markov_logits_kernel[grid](prev, w1, w2, base, base.stride(0), out, out.stride(0), R, V, RANK=w1.shape[1],
                                VB_=VB, VT_=VT, RB_=RB, F32DOT=os.environ.get("TRITON_INTERPRET", "0") == "1",
                                num_warps=4)
    return out


def why_not(spec) -> str:
    """'' when the fused step serves this speculator's loop, else the reason."""
    model = getattr(spec, "model", None)
    if model is None or not hasattr(model, "markov_embed") or not hasattr(model, "markov_bias"):
        return "no Markov head"
    if hasattr(model, "sample_sequential"):
        return "the drafter samples in its own kernels"
    if getattr(spec, "_draft_topk", None) is not None:
        return "draft top-k candidates"
    if getattr(spec, "use_confidence_head", False):
        return "a confidence head"
    if getattr(spec, "_d2t_scatter_index", None) is not None:
        return "a reduced draft vocabulary"
    if hasattr(model, "apply_output_logit_transform"):
        return "an output logit transform"
    lp = getattr(model, "logits_processor", None)
    if lp is None or lp.scale != 1.0 or lp.soft_cap is not None or getattr(lp, "logits_as_input", False):
        return "a scaled, soft-capped or missing logits processor"
    head = getattr(getattr(model, "model", None), "markov_head", None)
    if head is None:
        return "no markov_head module"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16 or not (w1.is_contiguous() and w2.is_contiguous()):
        return "Markov weights not contiguous BF16"
    rank = w1.shape[1]
    if w2.shape[1] != rank or rank % 16 or rank & (rank - 1) or rank > 512:
        return f"Markov rank {rank}"
    if type(head.markov_w2.quant_method).__name__ != "UnquantizedEmbeddingMethod":
        return "a quantized Markov head"
    hd = getattr(lp, "head_dtype", None)
    if hd is not None and hd != torch.bfloat16:
        return f"head dtype {hd}"
    return ""


def bind(spec, log=_LOG) -> bool:
    """First use: refusals, then the fused bias against vLLM's markov_bias + add on random tokens and base logits."""
    why = why_not(spec)
    if why:
        _S.update(ok=False, why=why)
        log(f"K31_MARKOV_FUSE: off ({why})")
        return False
    model = spec.model
    head = model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    dev = w2.device
    g = torch.Generator(device=dev).manual_seed(17)
    V = model.logits_processor.org_vocab_size
    nd = nt = 0
    worst = 0.0
    for R in (1, 3, 8):
        prev = torch.randint(0, w1.shape[0], (R,), device=dev, generator=g)
        base = (torch.randn((R, V), device=dev, generator=g) * 4).to(torch.bfloat16)
        bias = model.markov_bias(model.markov_embed(prev))
        ref = base + bias
        if ref.shape != base.shape or ref.dtype != base.dtype:
            _S.update(ok=False, why=f"vLLM's step gives {tuple(ref.shape)} {ref.dtype}")
            log(f"K31_MARKOV_FUSE: off ({_S['why']})")
            return False
        y = fused_logits(prev, w1, w2, base)
        torch.cuda.synchronize(dev)
        d = ref.view(torch.int16) != y.view(torch.int16)
        nd += int(d.sum())
        nt += d.numel()
        if bool(d.any()):                        # allowance: one unit of the bias (its sum's order) + one of the add
            def _ulp(x):
                return torch.exp2(torch.floor(torch.log2(x.float().abs().clamp_min(2.0 ** -126))) - 7)
            allow = _ulp(bias) + _ulp(torch.maximum(ref.float().abs(), y.float().abs()))
            worst = max(worst, float(((ref.float() - y.float()).abs() / allow)[d].max()))
    share = nd / max(1, nt)
    ok = share <= 1e-3 and worst <= 1.0             # differences only where the bias's last bit differs
    _S.update(ok=ok, why="" if ok else f"{nd} of {nt} logits differ (worst {worst:.2f} of the allowance)")
    log(f"K31_MARKOV_FUSE: {'on' if ok else 'off'}: the fused step against vLLM's markov_bias + add on random tokens: "
        f"{nd} of {nt} logits differ (share {share:.1e}; worst {worst:.2f} of one bias unit + one result unit)")
    return ok


def patch(module) -> None:
    """module: vllm.v1.worker.gpu.spec_decode.dspark.speculator."""
    cls = getattr(module, "DSparkSpeculator", None)
    if not ON or cls is None or getattr(cls, "_k31_markov", False):
        return
    orig = cls._sample_sequential

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor, _orig=orig) -> None:
        if _S["ok"] is None:
            if torch.cuda.is_current_stream_capturing():
                return _orig(self, num_reqs, head_hidden)      # (bind syncs: the first eager step binds)
            bind(self)
        if not _S["ok"]:
            return _orig(self, num_reqs, head_hidden)
        # vLLM's generic loop with the bias and the add fused (the rest verbatim)
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        head = self.model.model.markov_head
        w1, w2 = head.markov_w1.weight, head.markov_w2.weight
        for i in range(n_spec):
            logits_i = fused_logits(prev, w1, w2, base_logits[:, i])
            draft_sampled_i = self._sample_logits(logits_i, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i
        _S["n"] += 1
        if _S["n"] in (1, 1000):
            _LOG(f"K31_MARKOV_FUSE: {_S['n']} proposals with the fused Markov step")
    cls._sample_sequential = _sample_sequential
    cls._k31_markov = True
    _LOG("K31_MARKOV_FUSE: the DSpark Markov bias + add as one launch per draft step (checked at first use)")
