"""CPU check of K31_DRAFT_FEW (draftfew.py; docs/between-many.md A), no GPU: vLLM's own CudaGraphManager picks the graphs (its
candidates and dispatch), a stand-in speculator and runner note what they see.
  1. The graphs: for each smaller count of the scheduler's table, batches of 2 - 8 conversations at that many query rows each; the
     four-position graphs stay.
  2. A step that asks for d drafts of R conversations runs with the speculator's counts at d, its graphs, anchors and columns, from the
     sampler on; every other step (four drafts, none, one conversation) as before; all of it is put back, after an error too.
  python3 tests/test_draft_few_cpu.py      (in the image, no GPU)"""
import os
import sys
import types

os.environ["K31_DRAFT_FEW"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
import vllm._custom_ops  # noqa: E402,F401
from vllm.config.compilation import CUDAGraphMode  # noqa: E402
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager  # noqa: E402

from k31_engine import draftfew as F  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


TABLE = [(1, 1, 4), (2, 2, 3), (3, 3, 2), (4, 8, 1)]
MAXR, NP = 8, 4
spec_config = types.SimpleNamespace(num_speculative_tokens_per_batch_size=TABLE, num_speculative_tokens=NP,
                                    uses_dynamic_speculative_decoding=lambda: True)
config = types.SimpleNamespace(
    scheduler_config=types.SimpleNamespace(max_num_seqs=MAXR),
    compilation_config=types.SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4, 5, 8, 10, 12, 15, 16, 20, 24],
                                             max_cudagraph_capture_size=24),
    speculative_config=spec_config, num_speculative_tokens=NP)


class Manager(CudaGraphManager):
    def __init__(self, vllm_config, device, cudagraph_mode, decode_query_len):       # (what _init_candidates and dispatch read)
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

    def state(self):
        return (self.num_speculative_steps, self.num_query_per_req, self._anchor_idx.tolist(), len(self.sample_col),
                self.query_cudagraph_manager.decode_query_len)

    def capture(self):
        self.query_cudagraph_manager.capture(lambda d: (d.num_reqs, self.num_speculative_steps, self.num_query_per_req))


class Runner:
    def __init__(self):
        self.speculator = DSparkSpeculator()
        self.seen, self.fail = None, False

    def sample_tokens(self, grammar):
        st, self.execute_model_state = self.execute_model_state, None
        self.seen = self.speculator.state()
        if self.fail:
            raise ValueError("no")
        return grammar


r = Runner()
spec = r.speculator
F.bind(r)
check("bound, for the table's smaller counts", sorted(F._S["few"]) == [1, 2, 3], str(sorted(F._S["few"])))
spec.query_cudagraph_manager = Manager(config, "cpu", CUDAGraphMode.FULL_DECODE_ONLY, NP)
base = spec.query_cudagraph_manager
spec.capture()
check("the four-position graphs are there", sorted(d.num_reqs for d in base.graphs) == [1, 2, 3, 4, 5, 6] and
      all(v == (d.num_reqs, 4, 4) for d, v in base.graphs.items()), str(sorted(d.num_tokens for d in base.graphs)))
got = {c: sorted(d.num_reqs for d in f.attrs["query_cudagraph_manager"].graphs) for c, f in F._S["few"].items()}
check("the smaller counts' graphs, captured at their counts", got == {1: [2, 4, 5, 8], 2: [2, 3, 4, 5, 6, 8], 3: [2, 3, 4, 5, 6, 7, 8]}
      and all(v == (d.num_reqs, c, c) for c, f in F._S["few"].items() for d, v in f.attrs["query_cudagraph_manager"].graphs.items()),
      str(got))
check("put back after the capture", spec.state() == (4, 4, [4 * i for i in range(8)], 32, 4))
full = spec.state()
bad = []
for d in range(0, 5):
    for n in range(1, 9):
        r.execute_model_state = types.SimpleNamespace(num_spec_tokens_to_schedule=d, input_batch=types.SimpleNamespace(num_reqs=n))
        out = r.sample_tokens("g")
        few = d in (1, 2, 3) and n > 1
        want = (d, d, [d * i for i in range(8)], 8 * d, d) if few else full
        if r.seen != want or out != "g" or spec.state() != full:
            bad.append((d, n, r.seen))
check("every step at its own count", not bad, str(bad[:3]))
r.fail = True
r.execute_model_state = types.SimpleNamespace(num_spec_tokens_to_schedule=1, input_batch=types.SimpleNamespace(num_reqs=8))
try:
    r.sample_tokens("g")
    ok = False
except ValueError:
    ok = r.seen[0] == 1 and spec.state() == full and F._S["now"] is None
check("put back after an error", ok)
r.fail, r.execute_model_state = False, None


def none(self, g):
    return "none"


check("a step without a state", F._pick(r) is None)
few8 = F._S["few"][1]
check("more conversations than any graph takes: all the drafts", not few8.graph_for(9))
os.environ["K31_DRAFT_FEW"] = "0"                                  # (as the runtime flags' file would)
r.execute_model_state = types.SimpleNamespace(num_spec_tokens_to_schedule=1, input_batch=types.SimpleNamespace(num_reqs=8))
check("switched off while serving", F._pick(r) is None)
for what, attr, val in (("a drafter whose rows see later ones", "requires_non_causal", True),
                        ("another anchor", "sample_from_anchor", False)):
    s = DSparkSpeculator()
    setattr(s, attr, val)
    check(f"refused: {what}", F.why_not(s) != "", F.why_not(s))
s = DSparkSpeculator()
s.speculative_config = types.SimpleNamespace(num_speculative_tokens_per_batch_size=None)
check("refused: the scheduler always asks for four", F.why_not(s) != "", F.why_not(s))
print("DRAFT FEW CPU TEST: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
