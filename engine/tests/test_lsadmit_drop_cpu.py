"""lsadmit (K31_LS_ADMIT): a prompt step that finds no room must not lose what vLLM's scheduler put into that step's
output for the model runner (docs/release-architecture.md section 14, "A prompt step that runs no rows").

lsadmit.schedule runs vLLM's schedule once with only the prompt rows; when that schedules nothing (no room in the KV
cache) it runs it again with the decode rows. vLLM's schedule hands what it has gathered to the output it returns and
then starts afresh (scheduler.py: finished_req_ids, preempted_req_ids, the encoder entries it evicted, the blocks to
zero, the copy-on-write copies, a KV connector's orders), so whatever the first output held must reach the worker too.

The rig, CPU only, in the vLLM image: two stations in one process, each with the image's own AsyncScheduler (Kimi K3.1's
cache groups at 16,384 tokens a block, as engine/tests/kvtier_sim.py builds them; no KV connector, as in the duo) behind
lsadmit.schedule with the duo's settings (16 decode steps between prompt steps, prompt pieces of 4,096 rows beside
decodes), and a worker that keeps request slots and encoder entries as vLLM's V2 model runner does
(vllm/v1/worker/gpu/states.py: max_num_seqs slots, assert "No free indices"; model_runner.py: finish_requests frees
sorted(finished | preempted), free_states drops the freed encoder entries, add_requests frees a same-id slot first).
The engine core's batch queue as the image runs it (two steps in flight; an empty step returns early while the scheduler
has requests). A forward completes once both stations launched it; its control byte goes to the other station.

Cases (each forced the way the duo meets it under several long conversations):
  finish    a long conversation decodes, five short ones end while a 250K prompt waits for room: their finishes come
            out of vLLM in prompt steps that run nothing.
  preempt   a running prompt's next piece starts a new block and finds the cache full (free blocks taken just before,
            as other conversations' growth would): vLLM preempts it inside the prompt step, which then runs nothing.
  images    an image request waits for room; vLLM's encoder cache (room for one image here) evicts the last image for it
            in the prompt step that runs nothing (the duo serves images by default).
  crash     finish, then eight new conversations at once: what the lost slots do to them.
  returning seven conversations decode while a returning one waits for room (timing: its prefix is looked up again in
            every step's prompt call).
  roomy     finish with room for everything: the path is never hit.
Each case runs three ways: fixed (lsadmit as it is: nothing may be lost), 1.5 (the first output dropped, as 1.0-1.5
did: the rig must show the loss, and the fixed run must make the same batches) and alone (every such prompt step goes
out as an empty step of its own, the fallback for outputs that cannot be merged: nothing may be lost).
Checked after every step: the worker's slots are exactly the scheduler's running requests; its encoder entries are ones
the scheduler still has; both stations alike (batches, outputs, slots; a crash at the same forward); every output the
same with and without the fix where the path is not hit (roomy). Also: CARRY names every field of the image's
SchedulerOutput; carry and mergeable on made-up outputs; vLLM's schedule calls timed (microseconds, this rig).
   python3 -I test_lsadmit_drop_cpu.py [--case NAME,..] [--mode fixed,1.5,alone]      ("LSADMIT DROP: ALL PASS")"""
import argparse
import collections
import hashlib
import os
import sys
import time

os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig  # noqa: E402
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager  # noqa: E402
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash  # noqa: E402
from vllm.v1.core.sched.async_scheduler import AsyncScheduler  # noqa: E402
from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor,  # noqa: E402
                                        MambaSpec)
from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
from vllm.v1.request import Request  # noqa: E402
from vllm.v1.structured_output import StructuredOutputManager  # noqa: E402

from k31_engine import lsadmit  # noqa: E402

BS = 16384                 # tokens per block, both groups (the duo's KV blocks)
HASH = 64                  # --prefix-match-unit 64
BPB = 278_581_248          # bytes per block (the duo's; only the configuration's arithmetic uses it)
EOS = 50256
TOKEN = 1000
TINY = os.path.join(os.environ.get("TMPDIR", "/tmp"), "lsadmit-drop-model")
os.makedirs(TINY, exist_ok=True)
with open(os.path.join(TINY, "config.json"), "w") as _f:
    _f.write('{"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2", "n_ctx": 262144, "n_positions": 262144, '
             '"n_embd": 64, "n_head": 2, "n_layer": 2, "vocab_size": 50257, "bos_token_id": 50256, '
             '"eos_token_id": 50256}')
init_none_hash(lambda o: hashlib.sha256(repr(o).encode()).digest())
HASHER = get_request_block_hasher(HASH, lambda o: hashlib.sha256(repr(o).encode()).digest())
lsadmit.BETWEEN = 16
lsadmit.PROMPT_ROWS = 4096
ORIG = AsyncScheduler.schedule


def log(*a):
    print(*a, flush=True)


def toks(seed, n):
    h, out = seed * 7919 + 1, []
    for _ in range(n):
        h = (h * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        out.append(1 + (h >> 33) % 50000)
    return out


def scheduler(blocks: int, max_seqs: int, chunk: int, enc: int):
    mc = ModelConfig(model=TINY, trust_remote_code=False, dtype="float16", seed=0, skip_tokenizer_init=True,
                     max_model_len=262144)
    sc = SchedulerConfig(max_num_seqs=max_seqs, max_num_batched_tokens=chunk, max_model_len=262144,
                         enable_chunked_prefill=True, async_scheduling=True, is_encoder_decoder=False)
    cc = CacheConfig(block_size=BS, gpu_memory_utilization=0.9, cache_dtype="auto", enable_prefix_caching=True,
                     prefix_match_unit=HASH)
    vc = VllmConfig(model_config=mc, scheduler_config=sc, cache_config=cc, device_config=DeviceConfig(device="cpu"))
    vc.cache_config.mamba_cache_mode = "align"
    fa = FullAttentionSpec(block_size=BS, num_kv_heads=1, head_size=1, dtype=torch.float16)
    mb = MambaSpec(block_size=BS, shapes=((1,), (1,)), dtypes=(torch.float32, torch.float32), mamba_cache_mode="align",
                   num_speculative_blocks=0, num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=16)
    size = BPB * blocks
    kcfg = KVCacheConfig(num_blocks=blocks,
                         kv_cache_tensors=[KVCacheTensor(size=size, layers=[x], layer_stride=BPB, block_stride=BPB)
                                           for x in ("attn", "kda")],
                         kv_cache_groups=[KVCacheGroupSpec(["attn"], fa), KVCacheGroupSpec(["kda"], mb)])
    vc.cache_config.num_gpu_blocks = blocks
    s = AsyncScheduler(vllm_config=vc, kv_cache_config=kcfg, structured_output_manager=StructuredOutputManager(vc),
                       block_size=BS, hash_block_size=HASH, log_stats=False)
    if enc:                    # an encoder cache of `enc` embeddings (the image has none for a text model)
        s.encoder_cache_manager = EncoderCacheManager(cache_size=enc)
        s.max_num_encoder_input_tokens = enc
    return s


class Worker:
    """vLLM's V2 model runner as far as request slots and encoder entries go."""

    def __init__(self, max_reqs: int):
        self.free = list(range(max_reqs))       # states.py free_indices
        self.slot = {}                          # request id -> slot
        self.mm = {}                            # request id -> its images' identifiers
        self.enc = {}                           # the encoder cache: identifier -> embeddings
        self.prefill = {}                       # request id -> prefill_len
        self.comp = {}                          # request id -> computed tokens when the step was made
        self.eos_at = {}                        # request id -> sampled tokens after which it samples EOS
        self.start = {}                         # request id -> computed tokens when it was first added (its hit)
        self.out = collections.Counter()
        self.zeroed = self.copied = 0

    def _remove(self, rid):
        i = self.slot.pop(rid, None)
        if i is not None:
            self.free.append(i)

    def execute(self, so):
        """execute_model's state updates (model_runner.py: finish_requests, free_states, add_requests,
        update_requests; the encoder runs inside the forward)."""
        gone = set(so.finished_req_ids)
        if so.preempted_req_ids:
            gone |= set(so.preempted_req_ids)
        for rid in sorted(gone):
            self._remove(rid)
        for h in so.free_encoder_mm_hashes:
            self.enc.pop(h, None)
        for d in so.scheduled_new_reqs:
            self._remove(d.req_id)
            assert len(self.free) > 0, "No free indices"
            self.slot[d.req_id] = self.free.pop()
            self.prefill[d.req_id] = len(d.prefill_token_ids)
            self.comp[d.req_id] = d.num_computed_tokens
            self.start.setdefault(d.req_id, d.num_computed_tokens)
            self.mm[d.req_id] = [(f.identifier, f.mm_position.get_num_embeds()) for f in d.mm_features or ()]
        cr = so.scheduled_cached_reqs
        for rid, n in zip(cr.req_ids, cr.num_computed_tokens):
            self.comp[rid] = n
        self.zeroed += len(so.new_block_ids_to_zero or ())
        self.copied += len(so.kv_cache_block_copies or ())
        for rid, ids in so.scheduled_encoder_inputs.items():
            for i in ids:
                h, n = self.mm[rid][i]
                self.enc[h] = n

    def output(self, so):
        req_ids = list(so.num_scheduled_tokens)
        sampled = []
        for rid in req_ids:
            n = so.num_scheduled_tokens[rid]
            if self.comp[rid] + n >= self.prefill[rid]:
                self.out[rid] += 1
                sampled.append([EOS if self.out[rid] == self.eos_at.get(rid) else TOKEN])
            else:
                sampled.append([])
        return ModelRunnerOutput(req_ids=req_ids, req_id_to_index={r: i for i, r in enumerate(req_ids)},
                                 sampled_token_ids=sampled)


class Rec:
    __slots__ = ("so", "f")

    def __init__(self, so, f):
        self.so, self.f = so, f


class Station:
    def __init__(self, name, a):
        self.name = name
        self.s = scheduler(a.blocks, a.max_seqs, a.chunk, a.enc)
        self.w = Worker(a.max_seqs)
        self.st = lsadmit.State(self.source)
        self.f = 0                              # forwards launched
        self.ctl = {}                           # forward -> this station's control byte in it
        self.q = collections.deque()            # the batch queue: newest left
        self.popping = False                    # inside the queue's blocking pop
        self.peer = None
        self.batches = []                       # per forward: what it ran
        self.held = collections.Counter()       # request -> steps its slot was held after vLLM let it go
        self.enc_lost = {}                      # identifier -> embeddings the worker keeps that vLLM evicted
        self.calls = collections.Counter()
        self.dropped = collections.Counter()    # what the outputs lsadmit did not return held, by kind
        self.us = collections.defaultdict(list)  # vLLM's schedule calls, microseconds, by kind
        self.dead = None                        # (forward, why) once the worker stopped
        self.stream = []                        # every output lsadmit returned: content()
        self.made = collections.Counter()       # what vLLM's outputs held for the worker, by kind (events)
        self.got = collections.Counter()        # what reached the worker
        self.hog = []

    def source(self):
        f = self.f + 1
        return f, self.peer.ctl.get(f - 2)

    def ready(self) -> bool:
        """Whether this station's next schedule may run: vLLM's batch for forward f is made once forward f - 2 has
        finished (lsadmit.engine_source waits for its end event), which needs the other station's part of it."""
        return self.peer.f >= self.f + 1 - 2

    def add(self, n, prompt, max_tokens, eos_at=None, images=()):
        rid = f"chatcmpl-k31c{n}-x-{n:08x}"
        mm = [MultiModalFeatureSpec(data=None, modality="image", identifier=h,
                                    mm_position=PlaceholderRange(offset=o, length=ln)) for h, o, ln in images]
        r = Request(request_id=rid, prompt_token_ids=list(prompt), pooling_params=None, mm_features=mm or None,
                    sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=eos_at is None, temperature=0.0),
                    arrival_time=0.0, block_hasher=HASHER)
        self.s.add_request(r)
        if eos_at is not None:
            self.w.eos_at[rid] = eos_at
        return rid

    def schedule(self):
        outs, ns = [], []

        def orig(sched, *a, **kw):                      # vLLM's schedule, each output and its time kept
            t = time.perf_counter_ns()
            outs.append(ORIG(sched, *a, **kw))
            ns.append(time.perf_counter_ns() - t)
            for k, v in content(outs[-1]).items():      # (as vLLM made it, before lsadmit adds to it)
                self.made[k] += v
            return outs[-1]
        so = lsadmit.schedule(self.s, self.st, orig, (), {})
        self.calls["schedule"] += 1
        self.calls["vllm"] += len(outs)
        if len(outs) > 1:                               # a prompt step that ran no rows, then the decodes
            self.us["prompt call, no rows"].append(ns[0] / 1e3)
            self.us["decode call after it"].append(ns[-1] / 1e3)
        elif outs:
            self.us["one call"].append(ns[0] / 1e3)
        for x in outs[:-1]:                             # outputs vLLM made that lsadmit did not return itself
            self.calls["second calls"] += 1
            what = content(x)
            for k, v in what.items():
                self.dropped[k] += v
            if what:
                self.calls["first outputs with content"] += 1
        self.stream.append(content(so))
        return so

    def launch(self, so) -> Rec:
        for k, v in content(so).items():
            self.got[k] += v
        self.w.execute(so)
        f = None
        if so.total_num_scheduled_tokens > 0:
            self.f += 1
            f = self.f
            self.ctl[f] = self.st.adm.report(f)
            self.batches.append(sig(self.s, so))
        self.check()
        return Rec(so, f)

    def check(self):
        run = {r.request_id for r in self.s.running}
        for rid in set(self.w.slot) - run:
            self.held[rid] += 1
        missing = run - set(self.w.slot)
        assert not missing, f"{self.name}: running requests without a slot: {sorted(missing)}"
        cached = self.s.encoder_cache_manager.cached
        for h, n in self.w.enc.items():
            if h not in cached:
                self.enc_lost[h] = n

    def tick(self) -> bool:
        """One pass of the engine core's loop (core.py step_with_batch_queue); False when it could not move."""
        if not self.popping:
            if self.s.has_requests():
                if not self.ready():
                    return False
                so = self.schedule()
                rec = self.launch(so)
                self.q.appendleft(rec)
                if len(self.q) < 2 and (rec.f is not None or self.s.has_requests()):
                    return True
            elif not self.q:
                return False
            self.popping = True
        rec = self.q[-1]
        if rec.f is not None and rec.f > self.peer.f:        # (its forward needs the other station's part)
            return False
        self.q.pop()
        self.popping = False
        self.s.update_from_output(rec.so, self.w.output(rec.so))
        return True


def content(so) -> dict:
    """What an output hands the worker beyond its batch: {kind: count} for the non-empty kinds."""
    out = {"finished": len(so.finished_req_ids), "preempted": len(so.preempted_req_ids or ()),
           "encoder entries freed": len(so.free_encoder_mm_hashes),
           "blocks to zero": len(so.new_block_ids_to_zero or ()),
           "copies": len(so.kv_cache_block_copies or ()), "rows": so.total_num_scheduled_tokens,
           "connector": int(so.kv_connector_metadata is not None)}
    return {k: v for k, v in out.items() if v}


def sig(s, so) -> tuple:
    """A forward's batch: requests, rows, block ids (what makes its bits)."""
    new = tuple((d.req_id, d.num_computed_tokens, tuple(tuple(x) for x in d.block_ids)) for d in so.scheduled_new_reqs)
    cr = so.scheduled_cached_reqs
    cached = tuple((rid, n, None if b is None else tuple(tuple(x) for x in b))
                   for rid, n, b in zip(cr.req_ids, cr.num_computed_tokens, cr.new_block_ids))
    return tuple(sorted(so.num_scheduled_tokens.items())), new, cached


class Front:
    """Numbered commands, given to both stations at the same pass (lsadmit applies them at the same forward)."""

    def __init__(self, A, B):
        self.A, self.B, self.n = A, B, 0
        self.rid = {}

    def add(self, key, prompt, max_tokens, eos_at=None, images=()):
        self.n += 1
        for st in (self.A, self.B):
            rid = st.add(self.n, prompt, max_tokens, eos_at, images)
        self.rid[key] = rid
        return rid

    def abort(self, key):
        self.n += 1
        rid = self.rid[key].split("-x-")[0].replace("chatcmpl-", "") + "-x"
        for st in (self.A, self.B):
            st.st.adm.receive(self.n, "abort", rid)


def run(A, B, until, most=200000, each=None):
    """Both stations' loops in turns until `until()` holds; `each(step)` before every pass. A station whose worker
    stops (the model runner's assert) stops there; once both have, this raises with where each stopped."""
    n = 0
    while not until():
        if each is not None:
            each(n)
        moved = False
        for st in (A, B):
            if st.dead is None:
                try:
                    moved |= st.tick()
                except AssertionError as ex:
                    st.dead = (st.f + 1, str(ex))
        if A.dead and B.dead:
            raise AssertionError(f"{A.dead[1]} (A before forward {A.dead[0]}, B before forward {B.dead[0]})")
        n += 1
        if not moved and not (A.s.has_requests() or B.s.has_requests() or A.q or B.q):
            break
        if n > most:
            raise AssertionError(f"no end after {most} passes")
    return n


def running(st, key_rid):
    return any(r.request_id == key_rid for r in st.s.running)


def decoding(st, rid):
    r = st.s.requests.get(rid)
    return r is not None and r.num_output_tokens > 0


# ------------------------------------------------------------------------------------------------------------ cases
def case_finish(A, B, fr, a, crash=False):
    """Five short conversations end while a long prompt waits for room beside a long one that decodes."""
    L = fr.add("L", toks(1, 70000), 10 ** 6)
    run(A, B, lambda: decoding(A, L))
    shorts = [fr.add(f"S{i}", toks(10 + i, 3000), 400 + 300 * i) for i in range(5)]
    run(A, B, lambda: all(decoding(A, r) for r in shorts))
    big = fr.add("BIG", toks(2, 250000), 50)          # (needs 18 of the 23 blocks: room only once L is gone)
    run(A, B, lambda: not any(r in A.s.requests for r in shorts))
    pool = A.s.kv_cache_manager.block_pool.get_num_free_blocks()
    waits = not running(A, big) and big in A.s.requests
    log(f"  the five short ones have ended; BIG {'still waits' if waits else 'runs'}; free blocks {pool}")
    fr.abort("L")
    run(A, B, lambda: big not in A.s.requests)
    if crash:                                          # eight new conversations at once (2 blocks each: room for all)
        more = [fr.add(f"Q{i}", toks(30 + i, 2000), 300) for i in range(8)]
        run(A, B, lambda: not any(r in A.s.requests for r in more))
    run(A, B, lambda: not A.s.has_requests() and not B.s.has_requests())


def case_preempt(A, B, fr, a):
    """A running prompt's next piece needs a new block (vLLM ends pieces at block boundaries) and finds the cache full:
    vLLM preempts it inside the prompt step. Twice."""
    L = fr.add("L", toks(1, 40000), 10 ** 6)
    run(A, B, lambda: decoding(A, L))
    P = fr.add("P", toks(3, 120000), 20)
    run(A, B, lambda: A.s.requests[P].num_computed_tokens >= BS)
    state = {"left": 2, "seen": set()}

    def each(_n):
        """Before a prompt step whose piece starts a new block, every free block is taken (by other conversations'
        growth, in the duo) on both stations alike; given back once P has been preempted."""
        for st in (A, B):
            r = st.s.requests.get(P)
            if r is None:
                continue
            c = r.num_computed_tokens
            if st.hog and r not in st.s.running:                 # preempted: the room comes back
                st.s.kv_cache_manager.block_pool.free_blocks(st.hog)
                st.hog = []
                st.calls["hog released"] += 1
            elif not st.hog and state["left"] > 0 and r in st.s.running and 0 < c < len(r.prompt_token_ids) and \
                    c % BS == 0 and st.st.between >= lsadmit.BETWEEN and (st.name, c) not in state["seen"]:
                pool = st.s.kv_cache_manager.block_pool
                st.hog = pool.get_new_blocks(pool.get_num_free_blocks())
                state["seen"].add((st.name, c))
                st.calls["hogs"] += 1
        if A.calls["hog released"] == B.calls["hog released"] == 3 - state["left"]:
            state["left"] -= 1
    run(A, B, lambda: state["left"] <= 0 or P not in A.s.requests, each=each)
    log(f"  P preempted inside a prompt step {A.calls['hog released']} times")
    fr.abort("L")
    run(A, B, lambda: not A.s.has_requests() and not B.s.has_requests())


def case_images(A, B, fr, a):
    """An image request waits for room; vLLM's encoder cache (room for one image here) evicts the last image for it in
    the prompt step that runs nothing. Five rounds."""
    L = fr.add("L", toks(1, 70000), 10 ** 6)
    run(A, B, lambda: decoding(A, L))
    for i in range(5):
        img = fr.add(f"I{i}", toks(40 + i, 3000), 30, images=[(f"img-a{i}", 200, 1024)])
        run(A, B, lambda: img not in A.s.requests and img not in B.s.requests)
        big = fr.add(f"BIG{i}", toks(50 + i, 250000), 10, images=[(f"img-b{i}", 200, 1024)])
        run(A, B, lambda: all(f"img-a{i}" not in st.s.encoder_cache_manager.cached for st in (A, B)), most=4000)
        n0 = A.f
        run(A, B, lambda: A.f >= n0 + 20 and B.f >= n0 + 20)
        fr.abort(f"BIG{i}")
        run(A, B, lambda: big not in A.s.requests and big not in B.s.requests)
    fr.abort("L")
    run(A, B, lambda: not A.s.has_requests() and not B.s.has_requests())


def case_returning(A, B, fr, a):
    """Timing: seven conversations decode while a returning one (120,000 tokens of it cached) waits for room to read
    130,000 more: every step's prompt call looks its prefix up again."""
    first = toks(2, 120000)
    R0 = fr.add("R0", first, 5)
    run(A, B, lambda: R0 not in A.s.requests and R0 not in B.s.requests)
    L = fr.add("L", toks(1, 40000), 2000)
    run(A, B, lambda: decoding(A, L))
    shorts = [fr.add(f"S{i}", toks(10 + i, 3000), 1500) for i in range(6)]
    run(A, B, lambda: all(decoding(A, r) for r in shorts))
    R1 = fr.add("R1", first + [7] + toks(3, 130000), 5)
    run(A, B, lambda: R1 not in A.s.requests and R1 not in B.s.requests)
    log(f"  the returning conversation started from {A.w.start.get(R1)} cached tokens")
    run(A, B, lambda: not A.s.has_requests() and not B.s.has_requests())


CASES = {"finish": case_finish, "preempt": case_preempt, "images": case_images,
         "crash": lambda A, B, fr, a: case_finish(A, B, fr, a, crash=True), "returning": case_returning}
# MODES: fixed (lsadmit as it is); 1.5 (the first output dropped, as 1.0-1.5 did: carry does nothing); alone (every
# prompt step that runs no rows goes out as an empty step of its own, the fallback for what cannot be merged)
MODES = {"fixed": {}, "1.5": {"carry": lambda first, out: False, "mergeable": lambda out: True},
         "alone": {"mergeable": lambda out: False}}


def one(name, mode, a):
    saved = {k: getattr(lsadmit, k) for k in MODES[mode]}
    for k, v in MODES[mode].items():
        setattr(lsadmit, k, v)
    A, B = Station("A", a), Station("B", a)
    A.peer, B.peer = B, A
    fr = Front(A, B)
    t0 = time.time()
    err = None
    try:
        CASES[name](A, B, fr, a)
    except AssertionError as ex:
        err = str(ex)
    finally:
        for k, v in saved.items():
            setattr(lsadmit, k, v)
    lost = {k: A.made[k] - A.got[k] for k in ("finished", "preempted", "encoder entries freed")}
    leaked = len([r for r in A.w.slot if r not in A.s.requests])
    held = max(A.held.values()) if A.held else 0
    enc = sum(A.enc_lost.values())
    same = A.batches == B.batches and A.stream == B.stream and \
        (A.w.slot == B.w.slot if A.dead is None else A.dead == B.dead)
    log(f"{name} [{mode}]: {A.f} forwards, {A.calls['schedule']} schedule calls ({A.calls['second calls']} with a "
        f"prompt call that ran no rows), {time.time() - t0:.1f} s{'; STOPPED: ' + err if err else ''}")
    log(f"  vLLM let go of / the worker heard of: finished {A.made['finished']} / {A.got['finished']}, preempted "
        f"{A.made['preempted']} / {A.got['preempted']}, encoder entries {A.made['encoder entries freed']} / "
        f"{A.got['encoder entries freed']}; slots held at the end by requests vLLM no longer has: {leaked} of "
        f"{a.max_seqs} (one held up to {held} steps); encoder entries kept after their eviction: {len(A.enc_lost)} "
        f"({enc} embeddings); stations alike: {same}; lsadmit: "
        f"{ {k: v for k, v in A.st.n.items() if k in ('no_room', 'carried', 'alone') and v} }")
    return {"err": err, "lost": lost, "leaked": leaked, "enc": len(A.enc_lost), "same": same, "batches": A.batches,
            "stream": A.stream, "us": A.us, "no_room": A.calls["second calls"], "alone": A.st.n["alone"]}


def units(fails):
    """CARRY names every field of the image's SchedulerOutput; carry and mergeable on made-up outputs."""
    import dataclasses
    from vllm.v1.core.sched.output import SchedulerOutput
    names = {f.name for f in dataclasses.fields(SchedulerOutput)}
    if names != set(lsadmit.CARRY):
        fails.append(f"CARRY and the image's SchedulerOutput differ: not named {sorted(names - set(lsadmit.CARRY))}, "
                     f"not in the image {sorted(set(lsadmit.CARRY) - names)}")
    a, b = SchedulerOutput.make_empty(), SchedulerOutput.make_empty()
    if not lsadmit.mergeable(a) or lsadmit.carry(a, b):
        fails.append("an empty output: not mergeable, or carried something")
    a.finished_req_ids, a.preempted_req_ids = {"x", "y"}, {"p"}
    a.free_encoder_mm_hashes, a.new_block_ids_to_zero = ["h1"], [5, 6]
    b.finished_req_ids, b.preempted_req_ids = {"z"}, None
    b.free_encoder_mm_hashes, b.new_block_ids_to_zero = ["h2"], None
    b.num_scheduled_tokens, b.total_num_scheduled_tokens, b.skip_drafts = {"d": 2}, 2, True
    if not lsadmit.mergeable(a) or not lsadmit.carry(a, b):
        fails.append("carry: a mergeable output's content not carried")
    want = ({"x", "y", "z"}, {"p"}, ["h1", "h2"], [5, 6], {"d": 2}, 2, True)
    got = (b.finished_req_ids, b.preempted_req_ids, b.free_encoder_mm_hashes, b.new_block_ids_to_zero,
           b.num_scheduled_tokens, b.total_num_scheduled_tokens, b.skip_drafts)
    if got != want:
        fails.append(f"carry: {got} instead of {want}")
    for field, value in (("kv_cache_block_copies", ["copy"]), ("kv_connector_metadata", object()),
                         ("ec_manager_metadata", object()), ("num_scheduled_tokens", {"r": 1}),
                         ("aux_output_connector_metadata", object())):
        c = SchedulerOutput.make_empty()
        setattr(c, field, value)
        if lsadmit.mergeable(c):
            fails.append(f"mergeable: an output holding {field} would be merged")
    c = SchedulerOutput.make_empty()
    c.k31_new_field = ["something"]                    # (a field a later image might add: never merged)
    if lsadmit.mergeable(c) is not False and "k31_new_field" in lsadmit._fields(c):
        fails.append("mergeable: an unnamed field would be merged")


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all")
    ap.add_argument("--mode", default="all", help="fixed, 1.5, alone or all")
    ap.add_argument("--blocks", type=int, default=24)
    ap.add_argument("--max-seqs", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--enc", type=int, default=1024)
    a = ap.parse_args()
    names = list(CASES) + ["roomy"] if a.case == "all" else a.case.split(",")
    modes = list(MODES) if a.mode == "all" else a.mode.split(",")
    fails = []
    units(fails)
    res = {}
    for n in names:
        if n == "roomy":                                  # the finish case with room for everything: the path never hit
            b = argparse.Namespace(**{**vars(a), "blocks": 64})
            res[n] = {m: one("finish", m, b) for m in modes}
        elif n == "returning":                            # (room for the first turn's blocks to stay cached)
            b = argparse.Namespace(**{**vars(a), "blocks": 34})
            res[n] = {m: one(n, m, b) for m in modes}
        else:
            res[n] = {m: one(n, m, a) for m in modes}
    for n, r in res.items():
        for m, x in r.items():
            if not x["same"]:
                fails.append(f"{n} [{m}]: the stations differ")
            if m in ("fixed", "alone") and (x["err"] or any(x["lost"].values()) or x["leaked"] or x["enc"]):
                fails.append(f"{n} [{m}]: {x['err'] or ''} lost {x['lost']}, slots held {x['leaked']}, encoder entries "
                             f"kept {x['enc']}")
            if m == "alone" and n not in ("roomy",) and not x["alone"]:
                fails.append(f"{n} [alone]: the fallback never ran")
        if "fixed" in r and "1.5" in r:
            f15, fx = r["1.5"], r["fixed"]
            k = len(f15["batches"])
            if fx["batches"][:k] != f15["batches"] or (not f15["err"] and len(fx["batches"]) != k):
                fails.append(f"{n}: the batches differ from 1.5's")
            if n == "roomy" and (fx["stream"] != f15["stream"] or fx["no_room"]):
                fails.append(f"roomy: the path was hit ({fx['no_room']}) or an output differs from 1.5's")
            want = {"finish": "finished", "crash": "finished", "preempt": "preempted",
                    "images": "encoder entries freed"}.get(n)
            if want and not f15["lost"][want]:            # (the rig must still show 1.5's loss)
                fails.append(f"{n} [1.5]: the loss did not show ({want})")
            if n == "crash" and not f15["err"]:
                fails.append("crash [1.5]: no stop")
            lo, lx = f15["lost"], fx["lost"]
            log(f"{n}: 1.5 / fixed: finishes lost {lo['finished']} / {lx['finished']}, preemptions lost "
                f"{lo['preempted']} / {lx['preempted']}, encoder entries lost {lo['encoder entries freed']} / "
                f"{lx['encoder entries freed']} ({f15['enc']} / {fx['enc']} kept in GPU memory), slots held at the end "
                f"{f15['leaked']} / {fx['leaked']}, {f15['err'] or 'no stop'} / {fx['err'] or 'no stop'}; batches "
                f"{'the same' if fx['batches'][:k] == f15['batches'] else 'DIFFERENT'} ({k} forwards"
                f"{', up to the stop' if f15['err'] else ''})"
                f"{'; every output the same' if fx['stream'] == f15['stream'] else ''}")
    us = collections.defaultdict(list)
    for r in res.values():
        for x in r.values():
            for k, v in x["us"].items():
                us[k] += v
    log("vLLM's schedule, microseconds a call (this rig: 2-6 conversations, nice 19): " + "; ".join(
        f"{k}: median {pct(v, 0.5):.0f}, p90 {pct(v, 0.9):.0f}, max {max(v):.0f} ({len(v)} calls)"
        for k, v in sorted(us.items()) if v))
    for f in fails:
        log(f"FAIL  {f}")
    log("LSADMIT DROP: ALL PASS" if not fails else f"LSADMIT DROP: {len(fails)} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
