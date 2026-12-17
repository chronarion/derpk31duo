"""CPU check of the copy build's drafter side (docs/copy-drafts.md, segment rows), no GPU: with DRAFTS=7 and
K31_DRAFTS_PLAIN=4 one conversation switches between 4 drafts (5-row steps) and 7 (8-row steps).
  1. K31_DRAFT_FEW keeps the one-conversation graphs of the PLAIN count (4) and of no other smaller count; a step that asks for
     4 drafts of one conversation runs the drafter at 4 positions, a step that asks for 7 at all of them.
  2. K31_DRAFT_CAND serves a 7-position drafter whose smaller counts include its kernels' 4 (more_ok): the 4-draft steps take
     the candidates, the 7-draft steps vLLM's loop; a drafter of the kernels' own count (today's) is served as before.
  python3 tests/test_copy_rows_cpu.py      (in the image, no GPU; "COPY ROWS CPU: ALL PASS")"""
import os
import sys
import types

os.environ["K31_DRAFT_FEW"] = "1"
os.environ["K31_DRAFT_CAND"] = "1"
os.environ["K31_DRAFTS_PLAIN"] = "4"
os.environ["K31_FLAGS_FILE"] = "/nonexistent"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
import vllm._custom_ops  # noqa: E402,F401
from vllm.config.compilation import CUDAGraphMode  # noqa: E402
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager  # noqa: E402

from k31_engine import draftcand as C  # noqa: E402
from k31_engine import draftfew as F  # noqa: E402
from k31_engine import drafts as D  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


TABLE = [(1, 1, 7), (2, 2, 3), (3, 3, 4), (4, 4, 3), (5, 8, 2)]          # K31_DRAFTS_BY=7,3,4,3,2,2,2,2
MAXR, NP = 8, 7
spec_config = types.SimpleNamespace(num_speculative_tokens_per_batch_size=TABLE, num_speculative_tokens=NP,
                                    uses_dynamic_speculative_decoding=lambda: True)
config = types.SimpleNamespace(
    scheduler_config=types.SimpleNamespace(max_num_seqs=MAXR),
    compilation_config=types.SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4, 5, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32],
                                             max_cudagraph_capture_size=32),
    speculative_config=spec_config, num_speculative_tokens=NP)


class Manager(CudaGraphManager):
    def __init__(self, vllm_config, device, cudagraph_mode, decode_query_len):       # (as test_draft_few_cpu.py's)
        self.vllm_config, self.device = vllm_config, device
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.compilation_config = vllm_config.compilation_config
        self.cudagraph_mode, self.decode_query_len = cudagraph_mode, decode_query_len
        self.varlen_decode, self.ubatch_runner, self.lora_capture_cases = False, None, [0]
        self._lora_dispatch_map, self._max_lora_case = {}, 0
        self.graphs, self._graphs_captured = {}, False
        self._candidates, self._capture_descs = {}, {}
        self._init_candidates()

    def capture(self, note):
        for descs in self._capture_descs.values():
            for d in descs:
                self.graphs[d] = note(d)
        self._graphs_captured = True


LOOP = []


class DSparkSpeculator:
    def __init__(self):
        self.vllm_config, self.device, self.speculative_config = config, "cpu", spec_config
        self.max_num_reqs, self.num_speculative_steps, self.num_query_per_req = MAXR, NP, NP
        self.draft_tokens = torch.zeros((MAXR, NP), dtype=torch.int64)
        self._anchor_idx = torch.arange(MAXR) * NP
        self.sample_col = torch.arange(NP).repeat(MAXR)
        self.sample_from_anchor, self.requires_non_causal, self.enable_adaptive_verification = True, False, False
        self.draft_watermarker = self.pcp_manager = self._draft_topk = None
        self.dp_size, self.model = 1, types.SimpleNamespace()
        self.query_cudagraph_manager = None

    def capture(self):
        self.query_cudagraph_manager.capture(lambda d: (d.num_reqs, self.num_speculative_steps))

    def _sample_sequential(self, num_reqs, head_hidden):           # (vLLM's loop, as markovfuse patches the class)
        LOOP.append((num_reqs, self.num_speculative_steps))


class Runner:
    def __init__(self):
        self.speculator = DSparkSpeculator()
        self.seen = None

    def sample_tokens(self, grammar):
        self.execute_model_state = None
        self.seen = self.speculator.num_speculative_steps
        return grammar


# 1. draftfew: the one-conversation graphs of PLAIN's count
r = Runner()
spec = r.speculator
check("drafts.PLAIN from the start-up's environment", D.PLAIN == 4)
F.bind(r)
check("draftfew bound for the table's smaller counts", sorted(F._S["few"]) == [2, 3, 4], str(sorted(F._S["few"])))
spec.query_cudagraph_manager = Manager(config, "cpu", CUDAGraphMode.FULL_DECODE_ONLY, NP)
spec.capture()
got = {c: sorted(d.num_reqs for d in f.attrs["query_cudagraph_manager"].graphs) for c, f in F._S["few"].items()}
check("count 4 keeps its graph for one conversation; 2 and 3 have none", 1 in got[4] and 1 not in got[3] and
      1 not in got[2], str(got))
seen = {}
for d in (4, 7):
    r.execute_model_state = types.SimpleNamespace(num_spec_tokens_to_schedule=d, input_batch=types.SimpleNamespace(num_reqs=1))
    r.sample_tokens("g")
    seen[d] = r.seen
check("one conversation: a 4-draft step drafts 4 positions, a 7-draft step all 7", seen == {4: 4, 7: 7}, str(seen))

# 2. draftcand: 4-draft steps on the candidates, 7-draft steps in vLLM's loop
check("more_ok: a 7-position drafter whose smaller counts include 4", C.more_ok(spec, 4))
spec4 = types.SimpleNamespace(num_speculative_steps=4, speculative_config=spec_config)
check("more_ok: never for a drafter of the kernels' own count (today's: the old path)", not C.more_ok(spec4, 4))
spec_no4 = types.SimpleNamespace(num_speculative_steps=7, speculative_config=types.SimpleNamespace(
    num_speculative_tokens_per_batch_size=[(1, 1, 7), (2, 8, 3)]))
check("more_ok: not when no step drafts 4", not C.more_ok(spec_no4, 4))
calls = []
C._S["st"] = types.SimpleNamespace(n=4, V=16, S=2)
C.select = lambda st, base, idx, values, n=0: calls.append(("select", base.shape[0], n))
C.draft = lambda st, R, *a, **kw: calls.append(("draft", R, a[-1] if len(a) > 11 else kw.get("n")))
C._check = lambda st, base, T: None
spec.sample_indices = torch.arange(MAXR * NP)
spec.sample_idx_mapping = torch.zeros(MAXR * NP, dtype=torch.int64)
spec.sample_pos = torch.zeros(MAXR * NP, dtype=torch.int64)
spec.temperature = spec.seeds = torch.zeros(MAXR)
spec.input_buffers = types.SimpleNamespace(input_ids=torch.zeros(MAXR * NP, dtype=torch.int32))
spec.draft_logits = types.SimpleNamespace(values=torch.zeros((MAXR, NP, 16)))
head = types.SimpleNamespace(markov_w1=types.SimpleNamespace(weight=None), markov_w2=types.SimpleNamespace(weight=None))
spec.model = types.SimpleNamespace(compute_draft_logits=lambda h: torch.zeros((h.shape[0], 16)),
                                   model=types.SimpleNamespace(markov_head=head))
hidden = torch.zeros((MAXR * NP, 8))
LOOP.clear()
C._sample_sequential(spec, 1, hidden)                                  # (all 7 positions)
check("a 7-draft step: vLLM's loop, no candidates", LOOP == [(1, 7)] and not calls, f"{LOOP} {calls}")
LOOP.clear()
with F._S["few"][4].use():
    C._sample_sequential(spec, 1, hidden)
check("a 4-draft step (draftfew's count 4): the candidates at 4 positions", not LOOP and
      [c[0] for c in calls] == ["select", "draft"] and calls[0][1:] == (4, 4) and calls[1][1] == 1, f"{LOOP} {calls}")
calls.clear()
with F._S["few"][3].use():
    C._sample_sequential(spec, 2, hidden)
check("a 3-draft step of two conversations: the candidates at 3 positions", not LOOP and calls[0][1:] == (6, 3), str(calls))
calls.clear()
C._sample_sequential(spec, 9, hidden)
check("more conversations than the kernels take: the loop", LOOP == [(9, 7)] and not calls, f"{LOOP} {calls}")

print("COPY ROWS CPU: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {', '.join(fails)}"))
sys.exit(0 if not fails else 1)
