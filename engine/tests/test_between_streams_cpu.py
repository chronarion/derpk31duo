"""CPU check of K31_PREP_SIDE and K31_DRAFT_CTX_EARLY (prepside.py, ctxearly.py; docs/between-streams.md), no GPU.

A stand-in runner goes through vLLM's V2 runner's steps (sample_tokens: head, sampler, post-update, the commit on its side
stream, the drafter; execute_model: the input preparation, the forward), each launch noted with the stream it goes to
and the buffers it reads and writes, streams and events as vector clocks. The patches are the real ones, on stand-in
classes with vLLM's names; the drafter's context part is the image's own code (DFlashSpeculator, DFlashQwen3Model) on
small CPU tensors.
  1. Order: any two launches that touch one buffer, one of them writing, are ordered on the streams as the host launched
     them (so the results are the serial order's), over plain decode steps, a step that appends a cache block, a batch
     change, a prompt, two requests; the gathered block tables, rewritten beside the drafter that reads them, only in
     steps that gather the bytes that are there.
  2. What moved: in plain steps the preparation is on the side stream, what needs the drafts is not, and the main stream
     launches nothing else between the drafter and the forward; other steps are all on the main stream.
  3. The context part: K and V written to the drafter's cache equal the unpatched drafter's, bit for bit, whether the
     projection was forked or ran before the graph; no projection in the captured graph.
  4. Memory: the batch's side-stream tensors outlive the next two preparations.
  python3 tests/test_between_streams_cpu.py      (in the image, no GPU)"""
import contextlib
import itertools
import os
import sys
import types

os.environ.update(K31_PREP_SIDE="1", K31_COMMIT_SIDE="1", K31_DRAFT_CTX_EARLY=os.environ.get("MODE", "2"),
                  K31_LS_VSPLIT=os.environ.get("HALVES", "0"),        # (HALVES=1: the verify head by halves)
                  K31_DRAFT_CTX_FORK=os.environ.get("FORK", "head"))  # (FORK=end: the projection before the head)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import vllm._custom_ops as vops  # noqa: E402  (vLLM first: it reads torch.cuda's classes at import)
from vllm.model_executor.models import qwen3_dflash as QF  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as DF  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ------------------------------------------------------------------------------ streams and events, as vector clocks
_ids = itertools.count(1)
OPS = []                        # (index in its stream, stream, name, reads, writes, clock)


class FakeStream:
    device = torch.device("cpu")

    def __init__(self, name=None):
        self.name = name or f"s{next(_ids)}"
        self.clock = {}

    def _merge(self, c):
        for k, v in c.items():
            self.clock[k] = max(self.clock.get(k, 0), v)

    def wait_event(self, ev):
        self._merge(ev.clock)

    def wait_stream(self, other):
        self._merge(other.clock)


class FakeEvent:
    def __init__(self, *a, **k):
        self.clock = {}

    def record(self, stream=None):
        self.clock = dict((stream or CUR[-1]).clock)

    def wait(self, stream=None):
        (stream or CUR[-1])._merge(self.clock)


MAIN = FakeStream("main")
CUR = [MAIN]
CAPTURING = [False]
CAPTURED = []


STEP = [0]                      # the batch's own tensors are new every step (their memory: check 4)


def launch(name, reads=(), writes=()):
    s = CUR[-1]
    reads, writes = ([f"{b} of step {STEP[0]}" if b in ("idx", "expanded", "acc tmp", "logits_idx", "num_sampled", "sampled")
                      else b for b in bs] for bs in (reads, writes))
    if CAPTURING[0]:
        CAPTURED.append(name)
        return
    i = s.clock.get(s.name, 0) + 1
    s.clock[s.name] = i
    OPS.append((i, s.name, name, set(reads), set(writes), dict(s.clock)))


def before(a, b) -> bool:
    """launch a is done before launch b starts."""
    return b[5].get(a[1], 0) >= a[0]


@contextlib.contextmanager
def fake_stream_ctx(s):
    CUR.append(s)
    try:
        yield
    finally:
        CUR.pop()


def set_stream(s):
    CUR[-1] = s


torch.cuda.current_stream = lambda *a, **k: CUR[-1]
torch.cuda.Stream = lambda *a, **k: FakeStream()
torch.cuda.Event = FakeEvent
torch.cuda.stream = fake_stream_ctx
torch.cuda.set_stream = set_stream
torch.cuda.is_current_stream_capturing = lambda: CAPTURING[0]

# ---------------------------------------------------------------------------------------- the image's drafter code
def rms_norm(out, x, w, eps):
    launch("rms_norm", ["ctx_kv"], ["ctx_k"])
    f = x.float()
    r = torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
    wf = w.float()
    if wf.dim() == 2:                                       # one weight per layer (the outermost index)
        wf = wf.view(w.shape[0], *([1] * (x.dim() - 2)), w.shape[1])
    out.copy_((f * r * wf).to(x.dtype))


def rotary_embedding(pos, q, k, head, cache, neox):
    launch("rotary", ["ctx_pos", "ctx_k"], ["ctx_k"])
    q.mul_(1.0 + 0.001 * pos.view(-1, 1).to(q.dtype))      # (in place, by position: stands in for the rotation)


vops.rms_norm = rms_norm
vops.rotary_embedding = rotary_embedding
L, NKV, HD, HID, AUX, SPEC = 3, 2, 8, 32, 5, 4
g = torch.Generator().manual_seed(5)
bf = lambda *s: (torch.randn(*s, generator=g)).to(torch.bfloat16)                          # noqa: E731
FC, KV = bf(HID, AUX * HID), bf(L * 2 * NKV * HD, HID)
HN, KN = bf(HID).abs(), bf(L, HD).abs()


class Attn(torch.nn.Module):
    """The inner Attention layer: the context rows land in `cache` by slot (a dict of slot -> K, V)."""

    def __init__(self, i):
        super().__init__()
        self.i, self.cache = i, {}
        self.kv_cache = None
        self.impl = types.SimpleNamespace(do_kv_cache_update=self._update)

    def _update(self, attn, k, v, kv_cache, slots):
        launch(f"ctx store {self.i}", ["ctx_k", "ctx_kv", "ctx_slots"], [f"draft cache ctx {self.i}"])
        if CAPTURING[0]:
            return
        for r, s in enumerate(slots.tolist()):
            if s >= 0:
                self.cache[s] = (k[r].clone(), v[r].clone())

    def forward(self, *a):
        launch(f"attention {self.i}", [f"draft cache ctx {self.i}", f"draft cache query {self.i}", "block tables"],
               ["draft hidden"])
        return None


def drafter_model():
    m = types.SimpleNamespace()
    m.layers = [types.SimpleNamespace(self_attn=types.SimpleNamespace(attn=Attn(i))) for i in range(L)]
    m._attn_layers = [l_.self_attn.attn for l_ in m.layers]
    m._fused_kv_weight, m._fused_kv_bias, m._context_kv_proj = KV, None, None
    m._hidden_norm_weight, m._k_norm_weights, m._rms_norm_eps = HN, KN, 1e-5
    m._num_attn_layers, m._kv_size, m._head_dim, m._num_kv_heads = L, NKV * HD, HD, NKV
    m._rope_cos_sin_cache, m._rope_head_size, m._rope_is_neox = torch.zeros(1, dtype=torch.bfloat16), HD, True
    m.use_aux_hidden_state = True
    for name in ("_normalize_context_states", "_project_context_kv_token_major", "_project_context_kv",
                 "_normalize_context_k", "precompute_and_store_context_kv"):
        setattr(m, name, types.MethodType(getattr(QF.DFlashQwen3Model, name), m))
    return m


class Speculator:
    """DFlashSpeculator's own methods on small tensors; propose as vLLM's, with noted launches."""
    num_speculative_steps = SPEC
    max_num_tokens = 64
    supports_decode_metadata_update = True
    _num_rejected = None
    _layer_group_idx = None
    _num_graph_context_tokens = DF.DFlashSpeculator._num_graph_context_tokens
    _prepare_graph_forward = DF.DFlashSpeculator._prepare_graph_forward
    _prepare_graph_replay = DF.DFlashSpeculator._prepare_graph_replay
    _store_hidden_states = DF.DFlashSpeculator._store_hidden_states
    _precompute_context_kv = DF.DFlashSpeculator._precompute_context_kv

    def __init__(self):
        m = drafter_model()

        def combine(x):
            launch("fc", ["aux staging"], ["ctx hidden"])
            return (x.float() @ FC.float().t()).to(torch.bfloat16)
        self.model = types.SimpleNamespace(
            model=m, combine_hidden_states=combine,
            precompute_and_store_context_kv=lambda *a: m.precompute_and_store_context_kv(*a))
        self.hidden_states = torch.zeros(64, HID, dtype=torch.bfloat16)
        self._aux_staging = torch.zeros(self._num_graph_context_tokens(8), AUX * HID, dtype=torch.bfloat16)
        self.context_positions = torch.zeros(64, dtype=torch.int64)
        self._context_slot_mappings = torch.full((1, 64), -1, dtype=torch.int64)
        self.target_input_buffers = types.SimpleNamespace(query_start_loc=None)
        self.graphs = set()

    def _kernel_context_slots(self, i, start, end):
        return self._context_slot_mappings[i][start:end]

    def prepare_context_anchor(self, *a):
        pass

    def _update_draft_decode_metadata(self, *a):
        launch("draft metadata", ["draft inputs", "block tables"], ["draft meta"])

    def query(self, reqs):
        for i, l_ in enumerate(self.model.model.layers):
            launch(f"qkv {i}", ["draft inputs", "draft hidden"], ["draft hidden"])
            launch(f"query store {i}", ["slots"], [f"draft cache query {i}"])
            l_.self_attn.attn()
        launch("draft head", ["draft hidden"], ["draft tokens buf"])

    def graph(self, reqs):
        self._prepare_graph_forward(reqs, {})
        self.query(reqs)

    def propose(self, batch, aux, dummy_run=False, graph_reqs=None):
        launch("h2d sampling params", [], ["draft params"])
        DF.prepare_dflash_inputs(self, batch)
        reqs = graph_reqs or batch.num_reqs
        self._prepare_graph_replay(batch, reqs, None, aux, None, dummy_run)
        self.graph(reqs)                                     # (a replay: the same launches as the capture's)


def prepare_dflash_inputs(spec, batch):
    launch("prepare_dflash", ["positions", "query_start", "block tables", "num_sampled", "last sampled"],
           ["draft inputs", "slots", "ctx_pos", "ctx_slots"])
    n = batch.num_tokens
    spec.context_positions[:n] = torch.arange(n) + batch.pos0
    acc = [s if s is not None else -1 for s in batch.slots]
    spec._context_slot_mappings[0, :n] = torch.tensor(acc, dtype=torch.int64)


DF.prepare_dflash_inputs = prepare_dflash_inputs
orig_cat = torch.cat


def cat(ts, dim=0, out=None):
    if out is not None and dim == -1:
        launch("cat aux", ["aux"], ["aux staging"])
    return orig_cat(ts, dim=dim) if out is None else orig_cat(ts, dim=dim, out=out)


torch.cat = cat

# -------------------------------------------------------------------------------------------- the stand-in runner
block_table = types.ModuleType("vllm.v1.worker.gpu.block_table")


class BlockTables:
    def __init__(self):
        self.staged = False
        self.slot_mappings = torch.zeros(2, 64, dtype=torch.int64)

    def append_block_ids(self, req_index, new_block_ids, overwrite):
        self.staged |= any(len(b) for b in new_block_ids)

    def apply_staged_writes(self):
        if self.staged:
            launch("staged writes", [], ["req block tables"])
        self.staged = False

    def gather_block_tables(self):
        launch("gather_block_tables", ["idx", "req block tables"], ["block tables"])

    def compute_slot_mappings(self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=None):
        m = self.slot_mappings if out is None else out
        launch("compute_slot_mappings" if m is self.slot_mappings else "own slot mappings",
               ["idx", "query_start", "positions", "req block tables"], [self.name(m)])
        return m[:, :num_tokens_padded]

    def name(self, m):
        """The buffer `m` is (a view of): the shared one, which the drafter's query slots go to as well, or another."""
        return "slots" if m.untyped_storage().data_ptr() == self.slot_mappings.untyped_storage().data_ptr() else "own slots"


block_table.BlockTables = BlockTables
hybrid = types.ModuleType("vllm.v1.worker.gpu.model_states.mamba_hybrid")


class MambaHybridModelState:
    recoverssm = object()
    rope_state = None

    def add_request(self, req_index, data):
        launch("fill accepted", [], ["accepted"])

    def preprocess_state(self, *a):
        launch("preprocess_align", ["idx", "num_computed", "query_start", "accepted"], ["state idx", "accepted"])
        launch("precopy_align", ["state idx", "req block tables", "kda states"], ["kda states"])

    def prepare_attn(self, slots):
        launch("accepted gather", ["accepted", "idx"], ["acc tmp"])
        launch("aligned state indices", ["block tables", "seq_lens"], ["aligned idx"])
        launch("stage metadata", ["aligned idx", "query_start", "acc tmp"], ["kda meta"])
        # (the DSA index: no key is stored for a token whose slot is the pad slot)
        launch("index slots", ["block tables", "seq_lens", "query_start", slots], ["index slots"])
        launch("indexer metadata", ["block tables", "seq_lens", "query_start"], ["dsa meta"])
        return {"meta": torch.zeros(1)}

    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        launch("scatter accepted", ["idx", "num_sampled"], ["accepted"])
        launch("commit plan", ["kda meta", "accepted", "block tables", "query_start"], ["plan"])
        launch("compact conv", ["plan", "kda meta", "kda states"], ["kda states"])
        launch("commit kda", ["plan", "kda meta", "kda states"], ["kda states"])
        launch("postprocess align", ["kda meta", "num_sampled"], ["state idx", "accepted"])


hybrid.MambaHybridModelState = MambaHybridModelState
runner_mod = types.ModuleType("fake_model_runner")


def combine_sampled_and_draft_tokens(*a):
    launch("combine", ["idx", "query_start", "seq_lens", "last sampled", "req drafts"], ["input_ids", "logits_idx"])


runner_mod.combine_sampled_and_draft_tokens = combine_sampled_and_draft_tokens
for m in (block_table, hybrid, runner_mod):
    sys.modules[m.__name__] = m


class RejectionSampler:
    def __call__(self, batch):
        for n, r, w in (("gather drafts", ["input_ids", "positions", "logits_idx"], ["smp"]),
                        ("stats", ["logits", "draft logits", "smp"], ["smp"]), ("reject", ["smp"], ["smp"]),
                        ("resample", ["logits", "smp"], ["num_sampled", "sampled"])):
            launch(n, r, w)


class State(types.SimpleNamespace):
    pass


class Desc(tuple):
    cg_mode = "CUDAGraphMode.FULL"
    num_ubatches = 1


class GPUModelRunner:
    __module__ = "fake_model_runner"
    pcp_manager = pp_handler = lora_config = adaptive_verification = fast_prefill = ubatch_runner = None
    aux_output_connector = None
    uses_inputs_embeds = False
    dcp_size = dp_size = 1
    model_config = types.SimpleNamespace(rswa_window=None)

    def __init__(self):
        self.model_state = MambaHybridModelState()
        self.block_tables = BlockTables()
        self.speculator = Speculator()
        self.rejection_sampler = RejectionSampler()
        self.execute_model_state = None

    def prepare_inputs(self, so, st, desc, loras):
        launch("fill is_padding", [], ["is_padding"])
        launch("h2d idx", [], ["idx"])
        launch("h2d query_start", [], ["query_start"])
        launch("expand idx", ["idx"], ["expanded"])
        launch("pos_seq_lens", ["idx", "query_start", "num_computed"], ["positions", "seq_lens"])
        runner_mod.combine_sampled_and_draft_tokens()
        return so.batch

    def prepare_attn(self, batch):
        self.block_tables.gather_block_tables()
        return self.block_tables.compute_slot_mappings(None, None, None, batch.num_tokens)

    def execute_model(self, so):
        if so.scheduled_new_reqs:
            self.model_state.add_request(0, None)
        for b in so.new_blocks:
            self.block_tables.append_block_ids(0, b, overwrite=False)
        self.block_tables.apply_staged_writes()
        st = so.state
        batch = self.prepare_inputs(so, st, so.desc, 0)
        slots = self.block_tables.name(self.prepare_attn(batch))
        self.model_state.preprocess_state()
        meta = self.model_state.prepare_attn(slots)
        launch("forward", ["input_ids", "positions", "seq_lens", "query_start", "is_padding", "slots", "block tables",
                           "kda meta", "dsa meta", "index slots", "kda states"],
               ["hidden", "aux", "kda states", "kda records"])
        self.execute_model_state = State(input_batch=batch, attn_metadata=meta, aux_hidden_states=so.aux,
                                         num_spec_tokens_to_schedule=SPEC)

    def sample_tokens(self, graph_reqs=None):
        s = self.execute_model_state
        self.execute_model_state = None
        batch = s.input_batch
        launch("lm head", ["hidden", "logits_idx"], ["logits"])
        for f in vsplit.AFTER_HEAD:
            f()
        if vsplit.ON:
            launch("exchange", ["logits"], ["logits"])
        if batch.drafts:
            self.rejection_sampler(batch)
        else:
            launch("sampler", ["logits"], ["num_sampled", "sampled"])
        launch("score commit", ["query_start", "num_sampled"], ["scores"])
        launch("post_update", ["idx", "query_start", "num_sampled", "sampled"], ["num_computed", "last sampled"])
        self.model_state.postprocess_state(batch, torch.ones(1) if batch.drafts else 1)
        self.speculator.propose(batch, s.aux_hidden_states, graph_reqs=graph_reqs)
        launch("put drafts", ["idx", "draft tokens buf"], ["req drafts"])


from k31_engine import commitside, ctxearly, prepside, vsplit  # noqa: E402

commitside.patch(hybrid)
ctxearly._rms_norm = rms_norm
FLAG = {"up": 0, "clock": {}, "bad": [], "sets": 0}
if ctxearly.MODE >= 3:                                   # (the flag's two kernels: a wait between two streams)
    import ctypes
    ctypes.CDLL = lambda path: types.SimpleNamespace(ctxwait_set=types.SimpleNamespace(),
                                                     ctxwait_take=types.SimpleNamespace())

    def flag(what):
        if CAPTURING[0]:
            return
        if FLAG["up"] != (0 if what == "set" else 1):
            FLAG["bad"].append((STEP[0], what, FLAG["up"]))
        if what == "set":
            FLAG["clock"], FLAG["up"] = dict(CUR[-1].clock), 1
            FLAG["sets"] += 1
        else:
            CUR[-1]._merge(FLAG["clock"])
            FLAG["up"] = 0
    ctxearly._flag = flag
ref_spec = Speculator()                                 # (before the patches: the unpatched drafter)
run = GPUModelRunner()
prepside.bind(run)
ctxearly.bind(run)
check("both bound", prepside._S["bound"] is True and ctxearly._S["spec"] is run.speculator)

# ------------------------------------------------------------------------------------------------- the captured graph
CAPTURING[0] = True
run.speculator.graph(1)
check("the drafter's captured graph holds no projection (fc, cat), but the rotation and the layers' stores",
      "fc" not in CAPTURED and "cat aux" not in CAPTURED and CAPTURED.count("rotary") == 1 and
      sum(c.startswith("ctx store") for c in CAPTURED) == L, str(CAPTURED))
CAPTURING[0] = False
OPS.clear()

# --------------------------------------------------------------------------------------------------------- the steps
gen = torch.Generator().manual_seed(9)


def step(reqs, toks, drafts, prefill=False, new=False, finished=False, blocks=(), grammar=False):
    n = reqs * toks
    aux = [torch.randn(max(n, 5 * reqs), HID, generator=gen).to(torch.bfloat16) for _ in range(AUX)]
    slots = [(1000 + int(v)) if int(v) % 5 else None for v in torch.randint(0, 500, (n,), generator=gen)]
    batch = types.SimpleNamespace(num_reqs=reqs, num_tokens=n, drafts=drafts, slots=slots,
                                  pos0=int(torch.randint(0, 100, (1,), generator=gen)))
    st = types.SimpleNamespace(req_ids=[f"r{i}" for i in range(reqs)], idx_mapping_np=np.arange(reqs),
                               num_scheduled_tokens=np.full(reqs, toks), has_prefill=prefill, num_tokens=n,
                               num_draft_tokens_np=np.full(reqs, toks - 1) if drafts else None)
    so = types.SimpleNamespace(scheduled_new_reqs=[1] if new else [], finished_req_ids={"x"} if finished else set(),
                               preempted_req_ids=None, scheduled_cached_reqs=types.SimpleNamespace(resumed_req_ids=set()),
                               new_block_ids_to_zero=None, kv_cache_block_copies=None,
                               has_structured_output_requests=grammar, skip_drafts=False, batch=batch, state=st,
                               desc=Desc((reqs, toks)), aux=aux, new_blocks=blocks)
    return so


SEQ = [("prompt", step(1, 7, False, prefill=True, new=True)), ("verify", step(1, 5, True)), ("plain", step(1, 5, True)),
       ("plain", step(1, 5, True)), ("block", step(1, 5, True, blocks=[([3], [])])), ("plain", step(1, 5, True)),
       ("plain", step(1, 5, True, blocks=[([], [])])), ("finished", step(1, 5, True, finished=True)),
       ("two", step(2, 5, True)), ("plain", step(2, 5, True)), ("new", step(2, 5, True, new=True)),
       ("plain", step(2, 5, True)), ("grammar", step(2, 5, True, grammar=True)), ("plain", step(2, 5, True)),
       ("one", step(1, 5, True)), ("plain", step(1, 5, True))]
spans = []
refs, alive = [], []
import weakref  # noqa: E402
for kind, so in SEQ:
    a = len(OPS)
    STEP[0] += 1
    run.execute_model(so)
    b = len(OPS)
    if kind == "plain":
        st = run.execute_model_state
        refs.append(weakref.ref(st.attn_metadata["meta"]))
        del st
    commitside.join()                                    # (hook.execute_model's, at the next step's start on main)
    run.sample_tokens()
    spans.append((kind, a, b, len(OPS)))
    alive.append([r() is not None for r in refs])
    commitside.join()

# 1. order
bad = []
same_bytes = {("gather_block_tables", r) for r in ("attention 0", "attention 1", "attention 2", "draft metadata",
                                                   "prepare_dflash", "commit plan")}
n_pairs = 0
gathers = {i for kind, a, b, c in spans for i in range(a, b) if OPS[i][2] == "gather_block_tables"}
plain_gathers = {i for kind, a, b, c in spans if kind == "plain" for i in range(a, b) if OPS[i][2] == "gather_block_tables"}
for j, b in enumerate(OPS):
    for i in range(j):
        a = OPS[i]
        if not (a[4] & (b[3] | b[4]) or a[3] & b[4]):
            continue
        n_pairs += 1
        if before(a, b):
            continue
        if b[2] == "gather_block_tables" and j in plain_gathers and (b[2], a[2]) in same_bytes and \
                a[4].isdisjoint(b[3]):
            continue                                     # (the same bytes rewritten beside their readers)
        bad.append((a[1:3], b[1:3], sorted(a[4] & (b[3] | b[4]) | a[3] & b[4])))
check(f"every two launches that touch one buffer are ordered as launched ({n_pairs} pairs, {len(OPS)} launches, "
      f"{len(SEQ)} steps)", not bad, str(bad[:6]))

# 2. what moved
side = commitside._S["stream"].name
ok, why = True, ""
PREP = {"fill is_padding", "h2d idx", "h2d query_start", "expand idx", "pos_seq_lens", "gather_block_tables",
        "preprocess_align", "precopy_align", "accepted gather", "aligned state indices", "stage metadata",
        "index slots", "indexer metadata"}
for kind, a, b, c in spans:
    on = {OPS[i][2]: OPS[i][1] for i in range(a, b)}
    want = side if kind == "plain" else "main"
    if any(on[n] != want for n in PREP) or any(on[n] != "main" for n in ("combine", "compute_slot_mappings", "forward")) \
            or on.get("own slot mappings") != (side if kind == "plain" else None):
        ok, why = False, f"{kind}: {on}"
check("plain steps prepare on the side stream (the drafts' kernels and the forward on main); every other step on main",
      ok and sum(k == "plain" for k, *_ in spans) == 8, why)
mains = [[OPS[i][2] for i in range(a, b) if OPS[i][1] == "main"] for kind, a, b, c in spans if kind == "plain"]
check("between the drafter and a plain step's forward, main launches only the two", all(
    m == ["combine", "compute_slot_mappings", "forward"] for m in mains), str(mains[:1]))
check("forked beside the sampler in every verify step whose graph's size has been seen (all but the first of each "
      "batch size)", ctxearly._S["n"] == sum(k != "prompt" for k, *_ in spans) - 1 and ctxearly._S["inline"] == 2,
      f"({ctxearly._S['n']} forked, {ctxearly._S['inline']} inline)")

# 2b. where the projection forks: before the step's verify head (K31_DRAFT_CTX_FORK=end), or after it
heads = [i for i, op in enumerate(OPS) if op[2] == "lm head"]
early = late = 0
for h in heads:
    f = max([i for i in range(h) if OPS[i][2] == "forward"], default=-1)          # this step's forward
    nxt = min([i for i in range(h + 1, len(OPS)) if OPS[i][2] == "forward"], default=len(OPS))
    early += any(OPS[i][2] == "cat aux" and OPS[i][1] != "main" for i in range(f + 1, h))
    late += any(OPS[i][2] == "cat aux" and OPS[i][1] != "main" for i in range(h + 1, nxt))
if ctxearly.FORK == "end":
    check(f"K31_DRAFT_CTX_FORK=end: every fork before its step's verify head ({early} of {ctxearly._S['n']})",
          early == ctxearly._S["n"] and late == 0, f"{late} after")
else:
    check(f"K31_DRAFT_CTX_FORK=head: every fork after its step's verify head ({late} of {ctxearly._S['n']})",
          late == ctxearly._S["n"] and early == 0, f"{early} before")

# 3. the context part's results: the unpatched drafter on the same steps
for kind, so in SEQ:
    prepare_dflash_inputs(ref_spec, so.batch)
    ref_spec._prepare_graph_replay(so.batch, so.batch.num_reqs, None, so.aux, None, False)
    ref_spec.graph(so.batch.num_reqs)
same = True
n = 0
for x, y in zip(run.speculator.model.model._attn_layers, ref_spec.model.model._attn_layers):
    same &= x.cache.keys() == y.cache.keys()
    for s in y.cache:
        n += 1
        same &= s in x.cache and all(torch.equal(p.view(torch.int16), q.view(torch.int16))
                                     for p, q in zip(x.cache[s], y.cache[s]))
check(f"the context rows' K and V in the drafter's cache: the unpatched drafter's, bit for bit ({n} rows)", same and n > 50)

# 4. memory: a plain step's metadata is alive for two more plain steps
ok = True
plain_at = [i for i, (k, *_) in enumerate(spans) if k == "plain"]
for r, i in enumerate(plain_at):
    for later in range(i, plain_at[min(r + 2, len(plain_at) - 1)] + 1):
        ok &= alive[later][r]
check("a plain step's side-stream tensors are referenced through the next two", ok, str(alive[-1]))
if ctxearly.MODE >= 3:
    check("MODE 3: the projection's flag goes up and down in turn, one for each graph", not FLAG["bad"] and FLAG["up"] == 0
          and FLAG["sets"] >= ctxearly._S["n"], f"{FLAG['sets']} times, {FLAG['bad'][:3]}")
print(f"BETWEEN STREAMS CPU TEST: {'ALL PASS' if not fails else 'FAIL ' + str(fails)}", flush=True)
sys.exit(1 if fails else 0)
