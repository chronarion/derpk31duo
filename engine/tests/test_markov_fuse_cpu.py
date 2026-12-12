"""CPU check of K31_MARKOV_FUSE (markovfuse.py; round 7, item 3), no GPU: (1) the fused kernel in Triton's CPU
interpreter against torch (embedding gather, the bias rounded to BF16 as a GEMV output, one BF16 add) on a small
vocabulary with 1-8 rows and a strided base view: every logit within one BF16 unit of the last place (the
interpreter's float32 -> bf16 conversion truncates where the GPU rounds to nearest, so about half differ by one unit
here; bit-equality is the GPU's check: markovfuse.bind at load and tests/bench_chain4.py);
(2) the patched DSparkSpeculator._sample_sequential with stand-ins (the model's draft head and Markov head, the
speculator's buffers, _sample_logits recording what it gets) runs vLLM's loop with the fused step: the same
_sample_logits calls in order (steps, index and position columns), the draft tokens written, each step's previous
token the last step's draft; (3) why_not refuses a confidence head, draft top-k, a reduced vocabulary, a scaled
logits processor and a model with its own sample_sequential.
  python3 tests/test_markov_fuse_cpu.py      (in the image: torch on CPU, TRITON_INTERPRET=1)"""
import os
import sys
import types

os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ["K31_MARKOV_FUSE"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import markovfuse  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


V, RANK, NSPEC = 1000, 64, 4
g = torch.Generator().manual_seed(3)
w1 = (torch.randn(V, RANK, generator=g) * 0.3).to(torch.bfloat16)
w2 = (torch.randn(V, RANK, generator=g) * 0.3).to(torch.bfloat16)


def ulp(x):
    a = x.float().abs().clamp_min(2.0 ** -126)
    return torch.exp2(torch.floor(torch.log2(a)) - 7)


def ref(prev, base, with_bias=False):
    bias = (w1[prev].float() @ w2.float().t()).to(torch.bfloat16)        # the GEMV's output rounding
    out = (base.float() + bias.float()).to(torch.bfloat16)
    return (out, bias) if with_bias else out


def tol(y, r, bias):
    """one unit of the bias (its rounding) plus one of the result's (the add's rounding)"""
    return ulp(bias) + ulp(torch.maximum(y.float().abs(), r.float().abs()))


nd = nt = 0
worst = 0.0
for R in (1, 3, 8):
    prev = torch.randint(0, V, (R,), generator=g)
    full = (torch.randn(R, NSPEC, V, generator=g) * 4).to(torch.bfloat16)
    for i in range(NSPEC):
        base = full[:, i]                                                 # a strided view, as the loop passes it
        y = markovfuse.fused_logits(prev, w1, w2, base)
        r, bias = ref(prev, base, True)
        d = y.view(torch.int16) != r.view(torch.int16)
        nd += int(d.sum())
        nt += d.numel()
        if bool(d.any()):
            worst = max(worst, float(((y.float() - r.float()).abs() / tol(y, r, bias))[d].max()))
check("fused step = embedding + BF16 bias + BF16 add within a unit of the bias and of the result (interpreter)",
      worst <= 1.0, f"({nd} of {nt} differ; worst {worst:.2f} of the allowance)")

# (2) the patched loop with stand-ins
CALLS = []


class LP:
    scale, soft_cap, logits_as_input, head_dtype, org_vocab_size = 1.0, None, False, None, V


class Head:
    def __init__(self):
        self.markov_w1 = types.SimpleNamespace(weight=w1)
        self.markov_w2 = types.SimpleNamespace(weight=w2, quant_method=type("UnquantizedEmbeddingMethod", (), {})())


class Model:
    def __init__(self):
        self.logits_processor = LP()
        self.model = types.SimpleNamespace(markov_head=Head())

    def compute_draft_logits(self, hidden):
        return (hidden[:, :1].float() * torch.linspace(-2, 2, V)[None, :]).to(torch.bfloat16)

    def markov_embed(self, ids):
        return w1[ids]

    def markov_bias(self, e):
        return (e.float() @ w2.float().t()).to(torch.bfloat16)


class DSparkSpeculator:
    def _sample_sequential(self, num_reqs, head_hidden):
        CALLS.append(("vllm loop", num_reqs))

    def _sample_logits(self, logits, idx_map, sample_pos, step):
        CALLS.append(("sample", step, logits.clone(), idx_map.clone(), sample_pos.clone()))
        return logits.float().argmax(dim=-1)


mod = types.SimpleNamespace(DSparkSpeculator=DSparkSpeculator)
markovfuse.patch(mod)
R = 2
sp = DSparkSpeculator()
sp.model = Model()
sp.num_speculative_steps = NSPEC
sp._draft_topk = None
sp.use_confidence_head = False
sp._d2t_scatter_index = None
sp.sample_indices = torch.arange(R * NSPEC)
sp.sample_idx_mapping = torch.arange(R * NSPEC, dtype=torch.int32) % R
sp.sample_pos = torch.arange(R * NSPEC) + 50
sp.input_buffers = types.SimpleNamespace(input_ids=torch.tensor([7, 11, 13, 17]))
sp._anchor_idx = torch.tensor([1, 3])
sp.draft_tokens = torch.full((4, NSPEC), -1, dtype=torch.int64)
torch.cuda.is_current_stream_capturing = lambda: False
torch.cuda.synchronize = lambda *a, **k: None
markovfuse._S["ok"] = True                                 # (bind's own check needs the GPU's generator: skipped)
hh = torch.randn(R * NSPEC, 8, generator=g)
CALLS.clear()
sp._sample_sequential(R, hh)
samples = [c for c in CALLS if c[0] == "sample"]
ok = len(samples) == NSPEC and not any(c[0] == "vllm loop" for c in CALLS)
base = sp.model.compute_draft_logits(hh).view(R, NSPEC, V)
prev = sp.input_buffers.input_ids[sp._anchor_idx]
for i, c in enumerate(samples):
    want, wb = ref(prev, base[:, i], True)
    ok &= c[1] == i and bool(((c[2].float() - want.float()).abs() <= tol(c[2], want, wb)).all())
    ok &= torch.equal(c[3], sp.sample_idx_mapping.view(R, NSPEC)[:, i]) and \
        torch.equal(c[4], sp.sample_pos.view(R, NSPEC)[:, i])
    draft = c[2].float().argmax(dim=-1)
    ok &= torch.equal(sp.draft_tokens[:R, i], draft)
    prev = draft
check("patched loop: one fused step per draft position, _sample_logits on its logits with the step's index and position "
      "columns, drafts written, the previous token chained", ok)
# (3) refusals
cases = {"a confidence head": ("use_confidence_head", True), "draft top-k candidates": ("_draft_topk", 8),
         "a reduced draft vocabulary": ("_d2t_scatter_index", torch.arange(3))}
for why, (attr, val) in cases.items():
    old = getattr(sp, attr)
    setattr(sp, attr, val)
    check(f"why_not: {why}", markovfuse.why_not(sp) == why, repr(markovfuse.why_not(sp)))
    setattr(sp, attr, old)
sp.model.logits_processor.scale = 2.0
check("why_not: a scaled logits processor", "scaled" in markovfuse.why_not(sp))
sp.model.logits_processor.scale = 1.0
sp.model.sample_sequential = lambda *a: True
check("why_not: a drafter with its own sample_sequential", "own kernels" in markovfuse.why_not(sp))
del sp.model.sample_sequential
check("why_not: the stand-in served", markovfuse.why_not(sp) == "", repr(markovfuse.why_not(sp)))
print(f"MARKOV FUSE CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
