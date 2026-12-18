"""K31_PROMPT_FOLD=1 (k31_engine/fold.py: a prompt's last 1-64 tokens read with its last piece, the KDA state at its last
64-token boundary saved from inside it), no GPU. Runs in the vLLM image, as tests/test_sched_shape_cpu.py does, on vLLM's
own code: the real Scheduler._mamba_block_aligned_split (a stand-in scheduler with the fields it reads), the real
BlockPool and MambaManager (two KDA cache groups, 16,384-token blocks, the 64-token prefix unit), real Requests with
vLLM's block hashes, and vLLM's MambaPrefillCheckpointBuilder. Checked:
  1. the rule: each condition, at its edges;
  2. pieces: random prompts and hits, budgets 8,192 / 12,288 (with K31_PROMPT_JOIN's wrapper over the fold) / 4,096 (a
     piece others wait for): against an independent model, the last piece reads to the prompt's end exactly when the
     rule holds and the budget reaches it, every other piece as without the fold; one forward fewer each such prompt;
  3. the cache: a fresh prompt's last piece takes one more block per KDA group, outside the request's block table,
     registered at p in the prefix cache and released at the step's end (ref 0, cached); the request's running block
     is never registered at p (also not in its answer's steps when its rest was one token, with K31_KDA_TAIL_ONCE as
     without it); the next turn's lookup finds that block at p and copies it (a partial hit), as it finds and copies today's;
     without the fold, today's path (the piece to p, the running block at p, copied at the next step);
  4. safety: a fold the model runner did not take is out of the prefix cache at the scheduler's next step; one whose
     request the step reads otherwise at once;
  5. the model runner: `place` writes each group's block one column after the request's last one, the patched
     checkpoint builder points the step's metadata there (offset p - start), vLLM's own metadata unchanged otherwise;
  6. the hook installs the five patches only with the setting.
The scheduler runs as the engines run it: with vLLM's async scheduling (this vLLM's default with the uniproc executor and
the V2 model runner; window FU3's F arm, 12-16, found the fold switched off by a guard against it: 0 prompt ends folded),
and the model runner in its process (fold.patch_runner marks it). Checked in 2: the fold reads the same pieces with
async scheduling as without; off, with one line, when no model runner was patched in the scheduler's process; in 4: in
the async engine loop's order (vLLM's EngineCore.step_with_batch_queue: schedule N, the model runner's preparation of N
inside execute_model, schedule N + 1) a fold the runner took stays cached through the next schedule. The managers run
as 1.7.1 serves them (K31_LS_KDA_HEADS' cap, K31_KDA_TAIL_ONCE=1; its own test: tests/test_tail_once_cpu.py).
  python3 tests/test_fold_cpu.py
"""
import os
import random
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for _k in ("K31_PROMPT_TAIL", "K31_PROMPT_JOIN", "K31_PROMPT_FIRST_CHUNK", "K31_PROMPT_FOLD"):
    os.environ.pop(_k, None)
try:
    import torch  # noqa: E402
    from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
    from vllm.v1.core.block_pool import BlockPool  # noqa: E402
    from vllm.v1.kv_cache_interface import MambaSpec, get_mamba_prefill_checkpoint_position  # noqa: E402
    from vllm.v1.core import single_type_kv_cache_manager as stm  # noqa: E402
    from vllm.v1.request import Request  # noqa: E402
    from vllm.sampling_params import SamplingParams  # noqa: E402
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash  # noqa: E402
    from vllm.utils.hashing import sha256  # noqa: E402
    from vllm.model_executor.layers.mamba import checkpoint as ckmod  # noqa: E402
except Exception as ex:                                  # noqa: BLE001
    print(f"SKIP test_fold_cpu: vLLM cannot be imported here ({type(ex).__name__}: {ex})")
    sys.exit(0)
from k31_engine import fold, sched  # noqa: E402

ORIG_SPLIT = Scheduler._mamba_block_aligned_split
ORIG_MGR = {k: getattr(stm.MambaManager, k) for k in ("get_num_blocks_to_allocate", "allocate_new_blocks",
                                                      "_cache_partial_tail_block", "pop_blocks_for_free", "cache_blocks")}
from k31_engine import kdaheads  # noqa: E402
BLOCK, UNIT, BASE, JOIN, MAXLEN = 16384, 64, 8192, 4096, 262144
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ------------------------------------------------------------------------------------------------- 1. the rule
R = lambda s, n, p=None: fold.rule(s, n, (n - 1) // UNIT * UNIT if p is None else p, BLOCK, UNIT, 16, MAXLEN)  # noqa
check("1. a follow-up inside a block", R(12928, 13119) is None)
check("1. a prompt's last piece after a full one", R(16384, 22216) is None and R(8192, 12959) is None)
check("1. nothing to fold (p at or before start, or p at the end)",
      R(12928, 12960) is not None and R(12928, 12929) is not None and R(0, 64) is not None, R(0, 64))
check("1. a rest of one token, and of 64", R(12928, 13057) is None and R(12928, 13120) is None)
check("1. across a block boundary: not folded (the block's own stop first)", R(12928, 16500) is not None
      and R(16384, 16500) is None)
check("1. not on the unit / not on 16", R(12900, 13119) is not None and R(12928, 13119, p=12936) is not None)
check("1. no free column after the last block (n within the last block of the context)",
      R(MAXLEN - BLOCK + 64, MAXLEN - BLOCK + 300) is not None and R(MAXLEN - 2 * BLOCK + 64, MAXLEN - BLOCK) is None)
check("1. no checkpoint export in the backend", fold.rule(12928, 13119, 13056, BLOCK, UNIT, None, MAXLEN) is not None)


# -------------------------------------------------------------------------------------------------- 2. pieces
def scheduler(biggest, async_=True):
    """The fields vLLM's split rule reads; async_: the engines' async scheduling (vLLM's default here)."""
    return types.SimpleNamespace(
        cache_config=types.SimpleNamespace(block_size=BLOCK), hash_block_size=UNIT, block_size=BLOCK,
        mamba_partial_cache_hit=True, use_eagle_block_drop=False, num_hash_lookahead_tokens=0,
        mamba_has_prefill_checkpoint_blocks=True, mamba_prefill_checkpoint_alignment=16, max_model_len=MAXLEN,
        max_num_scheduled_tokens=biggest, mamba_shared_prefix_checkpoint=False,
        scheduler_config=types.SimpleNamespace(long_prefill_token_threshold=0, async_scheduling=async_))


def read(split, n, hit=0, biggest=BASE, rows=None, async_=True):
    s = scheduler(biggest, async_)
    req = types.SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=n, num_tokens=n, shared_prefix_boundary=0,
                                request_id="r", has_encoder_inputs=False)
    out, start, k = [], hit, 0
    while start < n:
        lim = rows[k % len(rows)] if rows else biggest
        s.max_num_scheduled_tokens = lim
        offer = min(n - start, lim)
        got = split(s, req, offer, hit, 0) if req.num_computed_tokens == 0 else split(s, req, offer)
        if not 0 < got <= offer:
            raise AssertionError(f"n {n} hit {hit}: a piece of {got} rows offered {offer} at {start}")
        out.append(got)
        start += got
        req.num_computed_tokens = start
        k += 1
    return out


def model(n, hit, folded, join=0, biggest=BASE, rows=None):
    """Independent: a piece ends at the earliest of its budget, the next block boundary, the prompt's last 64-token
    boundary p and the prompt's end; with the join a piece longer than BASE is kept only if it ends at such a stop and
    is at most BASE + JOIN; with the fold the stop at p is skipped when the piece would otherwise reach the end, stays
    in one block and has a free column after its block."""
    p = (n - 1) // UNIT * UNIT
    lc = (n - 1) // BLOCK * BLOCK
    out, s, k = [], hit, 0
    while s < n:
        lim = rows[k % len(rows)] if rows else biggest
        k += 1

        def piece(budget):
            e = min(n, s + budget)
            stops = [x for x in ((s // BLOCK + 1) * BLOCK if s % BLOCK else 0, lc, p) if s < x < e]
            if folded and stops and min(stops) == p and s + budget >= n and fold.cdiv(n, BLOCK) < fold.cdiv(MAXLEN, BLOCK) \
                    and s // BLOCK == (n - 1) // BLOCK and (p - s) % 16 == 0 and s % UNIT == 0:
                return n - s
            return min(stops) - s if stops else e - s
        if join and lim > BASE:
            whole = piece(lim)
            if whole <= BASE or (whole <= BASE + join and (whole < min(n - s, lim) or (folded and s + whole >= n))):
                g = whole
            else:
                g = piece(BASE)
        else:
            g = piece(lim)
        out.append(g)
        s += g
    return out


fold._S["runner"] = True                                 # (the model runner in this process: fold.patch_runner marks it)
FSPLIT = fold.split_wrap(ORIG_SPLIT)
JSPLIT_F = sched.shape_wrap(FSPLIT, False, JOIN, BASE, fold=True)
JSPLIT_0 = sched.shape_wrap(ORIG_SPLIT, False, JOIN, BASE, fold=False)
for name, n, hit, want_f, want_0 in (("2. a 128-token follow-up on a 13K turn", 13119, 12928, [191], [128, 63]),
                                     ("2. a 2,048-token follow-up", 14732, 12928, [1804], [1792, 12]),
                                     ("2. a fresh 20K prompt", 20000, 0, [8192, 8192, 3616], [8192, 8192, 3584, 32])):
    got_f, got_0 = read(FSPLIT, n, hit), read(ORIG_SPLIT, n, hit)
    check(name, got_f == want_f and got_0 == want_0, f"fold {got_f} vLLM {got_0}")
got_f, got_0 = read(JSPLIT_F, 25588, 0, BASE + JOIN), read(JSPLIT_0, 25588, 0, BASE + JOIN)
check("2. the join with the fold: the joined last piece reads to the end", got_f == [8192, 8192, 9204]
      and got_0 == [8192, 8192, 9152, 52], f"{got_f} / {got_0}")
cases = [(13119, 12928), (14732, 12928), (20000, 0), (17665, 0)]
on = [read(FSPLIT, n, hit, async_=True) for n, hit in cases]
off = [read(FSPLIT, n, hit, async_=False) for n, hit in cases]
check("2. async scheduling (the engines', vLLM's default here): the same folded pieces as without it", on == off
      and on == [[191], [1804], [8192, 8192, 3616], [8192, 8192, 1281]], f"async {on} / sync {off}")
fold._S["runner"] = False                                # (no model runner patched in this process)
said = set(fold._S["said"])
alone = [read(FSPLIT, n, hit) for n, hit in cases]
fold._S["runner"] = True
check("2. the model runner in another process: off (vLLM's pieces), with one line", alone == [read(ORIG_SPLIT, n, hit)
      for n, hit in cases] and set(fold._S["said"]) - said == {"runner"}, f"{alone}")
rng = random.Random(7)
bad = []
nf = n0 = 0
for t in range(3000):
    n = rng.choice([rng.randint(65, 40000), rng.randint(16000, 17000), rng.randint(MAXLEN - 20000, MAXLEN)])
    hit = rng.randint(0, n - 1) // UNIT * UNIT if rng.random() < 0.6 else 0
    join = JOIN if rng.random() < 0.5 else 0
    rows = [4096, 4096, BASE + JOIN] if rng.random() < 0.2 else None
    big = BASE + join if join else BASE
    fs = sched.shape_wrap(FSPLIT, False, join, BASE, fold=True) if join else FSPLIT
    os_ = sched.shape_wrap(ORIG_SPLIT, False, join, BASE, fold=False) if join else ORIG_SPLIT
    a, b = read(fs, n, hit, big, rows), model(n, hit, True, join, big, rows)
    a0, b0 = read(os_, n, hit, big, rows), model(n, hit, False, join, big, rows)
    if a != b or a0 != b0 or sum(a) != n - hit or not (len(a) == len(a0) or len(a) == len(a0) - 1):
        bad.append((n, hit, join, rows, a, b, a0, b0))
    nf += len(a) < len(a0)
    n0 += 1
check("2. random prompts and hits against the model (fold on and off; one forward fewer or the same)", not bad,
      f"{n0} prompts, {nf} read in one forward fewer; first bad: {bad[:1]}")


# ------------------------------------------------------------------------------- 3. the cache, on vLLM's managers
def setup(on=True, nblocks=48, once=True):
    """vLLM's BlockPool and two KDA groups' MambaManagers as the duo patches them: K31_LS_KDA_HEADS's cap on what is
    cached (kdaheads.patch_manager, K31_KDA_TAIL_ONCE=once), then the fold's (on)."""
    for k, v in ORIG_MGR.items():
        setattr(stm.MambaManager, k, v)
    stm.MambaManager.__dict__.get("_k31_fold_mgr") and delattr(stm.MambaManager, "_k31_fold_mgr")
    kdaheads.TAIL_ONCE = once
    kdaheads.patch_manager(stm)
    if on:
        fold.patch_manager(stm)
    pool = BlockPool(num_gpu_blocks=nblocks, enable_caching=True, hash_block_size=UNIT)
    spec = MambaSpec(block_size=BLOCK, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="align",
                     num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=16)
    mgrs = []
    for g in (1, 2):                                     # (two KDA groups, as the duo's)
        m = stm.MambaManager(spec, pool, enable_caching=True, kv_cache_group_id=g, scheduler_block_size=BLOCK)
        m.cache_hit_alignment_tokens = UNIT              # (the coordinator's fine-grained hybrid lookup)
        mgrs.append(m)
    pend = {}
    for m in mgrs:
        fold._mstate(m)["pend"] = pend
    sch = types.SimpleNamespace(kv_cache_manager=types.SimpleNamespace(
        block_pool=pool, coordinator=types.SimpleNamespace(single_type_managers=tuple(mgrs))), defer_block_free=False,
        _k31_fold_pend=pend)
    fold._S["open"] = {}
    return pool, spec, mgrs, sch


init_none_hash(sha256)
HASHER = get_request_block_hasher(UNIT, sha256)


def request(rid, toks):
    return Request(rid, list(toks), SamplingParams(max_tokens=64), None, block_hasher=HASHER)


def lookup(mgr, req):
    """vLLM's lookup of the longest hit for the request (the KDA group's side)."""
    blocks, hit = type(mgr).find_longest_cache_hit(req.block_hashes, req.num_tokens - 1, [mgr.kv_cache_group_id],
                                                   mgr.block_pool, mgr.kv_cache_spec, False, UNIT)
    return blocks[0], hit


def one_step(sch, mgrs, req, start, piece, hit_blocks=None, so_rows=None):
    """One scheduler step of one request, through the fold's schedule wrapper: piece() is the split rule's call, made
    inside the step as the scheduler makes it; then vLLM's allocate_slots order for the KDA groups (count, the hit's
    blocks, new blocks, cache: what allocate_slots hands cache_blocks; kdaheads' wrapper cuts it). Returns (output,
    end)."""
    rid = req.request_id
    box = {}

    def orig_schedule(self):
        end = box["end"] = start + piece()
        for m in mgrs:
            m.new_step_starts()
            m.remove_skipped_blocks(rid, start, num_prompt_tokens=req.num_prompt_tokens)
        counts = [m.get_num_blocks_to_allocate(rid, end, hit_blocks[i] if hit_blocks else [], start, start, end,
                                               prefill_end=req.num_prompt_tokens) for i, m in enumerate(mgrs)]
        if hit_blocks:
            for i, m in enumerate(mgrs):
                m.add_local_computed_blocks(rid, hit_blocks[i], start, 0)
        for m in mgrs:
            m.allocate_new_blocks(rid, end, end)
        for m in mgrs:
            m.cache_blocks(req, min(end, req.num_tokens), replay_boundaries=())
        req.num_computed_tokens = end
        self._counts = counts
        return types.SimpleNamespace(num_scheduled_tokens={rid: so_rows if so_rows is not None else end - start})
    so = fold.schedule_wrap(orig_schedule)(sch)
    return so, box["end"]


def run_prompt(sch, mgrs, req, split, hit_blocks=None, hit=0, runner=True):
    """A prompt through the split rule (one call a piece, as the scheduler makes it) and one step a piece; with the fold
    the split rule leaves its pending entry for the managers; runner: the model runner takes each step's folds (as its
    prepare_attn does). Returns [(start, end, output)]."""
    s = scheduler(BASE)
    s.__dict__["_k31_fold_pend"] = sch._k31_fold_pend
    out, start, first = [], hit, True
    req.num_computed_tokens = 0
    while start < req.num_prompt_tokens:
        offer = min(req.num_prompt_tokens - start, BASE)
        call = (lambda o=offer: split(s, req, o, hit, 0)) if first else (lambda o=offer: split(s, req, o))
        so, end = one_step(sch, mgrs, req, start, call, hit_blocks if first else None)
        if runner:
            for rid in getattr(so, "k31_fold", None) or {}:
                fold._S["open"].pop(rid, None)
        out.append((start, end, so))
        start, first = end, False
    return out


rng = random.Random(11)
base_toks = [rng.randint(10, 150000) for _ in range(20000)]
n1 = 20000
p1 = (n1 - 1) // UNIT * UNIT                              # 19968
# --- with the fold
pool, spec, mgrs, sch = setup(True)
r1 = request("r1", base_toks)
steps = run_prompt(sch, mgrs, r1, FSPLIT)
last = steps[-1][2]
fo = getattr(last, "k31_fold", None) or {}
ent = fo.get("r1")
ok = ent is not None and ent[:3] == (16384, p1, n1) and sorted(ent[3]) == [1, 2] and len(steps) == 3
blks = [pool.blocks[b] for b in (ent[3].values() if ent else ())]
ok = ok and all(b.ref_cnt == 0 and b.block_hash_num_tokens == p1 for b in blks)
ok = ok and all(all(b not in m.req_to_blocks["r1"] for b in blks) for m in mgrs)
ok = ok and sch._counts == [2, 2]                         # (its running block's own one and the fold's)
check("3. the fold step: one more block per KDA group, outside the request's table, at p, released", ok,
      f"steps {[(a, b) for a, b, _ in steps]} fold {ent} counts {getattr(sch, '_counts', None)} "
      f"refs {[b.ref_cnt for b in blks]} hashed at {[b.block_hash_num_tokens for b in blks]}")
run_blocks = [m.req_to_blocks["r1"][-1] for m in mgrs]
check("3. the running blocks are not registered at p", all(b.block_hash_num_tokens != p1 for b in run_blocks),
      f"{[b.block_hash_num_tokens for b in run_blocks]}")
# the next turn: the same 20,000 tokens and 300 more
r2 = request("r2", base_toks + [rng.randint(10, 150000) for _ in range(300)])
hits = [lookup(m, r2) for m in mgrs]
ok = all(h == p1 and bl[-1] is blk for (bl, h), blk in zip(hits, blks))
check("3. the next turn finds the fold's blocks at p", ok, f"hits {[h for _, h in hits]}")
pend_cow = []
steps2 = run_prompt(sch, mgrs, r2, FSPLIT, hit_blocks=[bl for bl, _ in hits], hit=p1)
for m in mgrs:
    pend_cow += m.take_pending_cow_copies()
ok = len(steps2) == 1 and steps2[0][:2] == (p1, 20300) and any(src is blks[0] for src, _ in pend_cow) \
    and any(src is blks[1] for src, _ in pend_cow)
check("3. ... and copies them (a partial hit), its own turn read in one forward", ok,
      f"steps {[(a, b) for a, b, _ in steps2]} copies from {[(s.block_id, d.block_id) for s, d in pend_cow]} "
      f"(fold blocks {[b.block_id for b in blks]})")
# a rest of one token, answer steps after it (up to 1.7 each of them registered the running block at p: 1.7.1's
# K31_KDA_TAIL_ONCE; the fold leaves no rest step and keeps its request's later steps out, with the setting or without)
for once in (True, False):
    pool, spec, mgrs, sch = setup(True, once=once)
    r3 = request("r3", base_toks[:16384 + 64 * 20 + 1])  # n = 17665: (n - 1) % 64 == 0, a rest of one token
    n3 = r3.num_prompt_tokens
    p3 = (n3 - 1) // UNIT * UNIT
    steps3 = run_prompt(sch, mgrs, r3, FSPLIT)
    ok = steps3[-1][1] == n3 and steps3[-1][0] == 16384 and "r3" in (getattr(steps3[-1][2], "k31_fold", None) or {})
    for k in range(3):                                   # three answer steps (one token each)
        r3.append_output_token_ids(1000 + k)
        one_step(sch, mgrs, r3, n3 + k, lambda: 1)
    run_blocks = [m.req_to_blocks["r3"][-1] for m in mgrs]
    ok = ok and all(b.block_hash_num_tokens != p3 for b in run_blocks)
    ok = ok and all(lookup(m, request("q", base_toks[:n3] + [5, 6, 7]))[1] == p3 for m in mgrs)
    check(f"3. a one-token rest (K31_KDA_TAIL_ONCE={int(once)}): the running block never registered at p in the "
          "answer's steps; p still found", ok,
          f"steps {[(a, b) for a, b, _ in steps3]}, running blocks hashed at "
          f"{[b.block_hash_num_tokens for b in run_blocks]}")
# --- without the fold: today's path, for reference
pool, spec, mgrs, sch = setup(False)
r1 = request("r1", base_toks)
steps = run_prompt(sch, mgrs, r1, ORIG_SPLIT)
ok = [(a, b) for a, b, _ in steps] == [(0, 8192), (8192, 16384), (16384, p1), (p1, n1)] \
    and all(getattr(x[2], "k31_fold", None) is None for x in steps)
hits = [lookup(m, request("r2", base_toks + [7] * 300)) for m in mgrs]
check("3. without the fold: the piece to p, the rest alone, the next turn's hit at p as with it", ok
      and all(h == p1 for _, h in hits), f"{[(a, b) for a, b, _ in steps]} hits {[h for _, h in hits]}")

# -------------------------------------------------------------------------------------------------- 4. safety
pool, spec, mgrs, sch = setup(True)                       # (the async engine loop: schedule N, its preparation, N + 1)
r1 = request("r1", base_toks)
steps = run_prompt(sch, mgrs, r1, FSPLIT, runner=True)    # (each step's folds taken before the next schedule)
blks = [pool.blocks[b] for b in ((getattr(steps[-1][2], "k31_fold", None) or {}).get("r1") or (0, 0, 0, {}))[3].values()]
said = set(fold._S["said"])
fold.schedule_wrap(lambda self: types.SimpleNamespace(num_scheduled_tokens={}))(sch)     # (schedule N + 1)
import inspect  # noqa: E402
from vllm.v1.executor import uniproc_executor as _ue  # noqa: E402
from vllm.v1.engine import core as _core  # noqa: E402
_rpc = inspect.getsource(_ue.UniProcExecutor.collective_rpc)
_loop = inspect.getsource(_core.EngineCore.step_with_batch_queue)
_i, _j = _loop.find("self.scheduler.schedule("), _loop.find("self.model_executor.execute_model(")
check("4. vLLM's order under async scheduling: the uniproc executor runs a step's execute_model in the caller's thread "
      "(non_block too), and the batch queue executes each schedule before the next",
      _rpc.count("run_method(self.driver_worker") >= 2 and "submit(" not in _rpc and "Thread" not in _rpc
      and 0 <= _i < _j and _loop.count("self.scheduler.schedule(") == 1, f"schedule at {_i}, execute_model at {_j}")
check("4. in the async engine loop's order, a fold the model runner took stays cached through the next schedule",
      len(blks) == 2 and all(b.block_hash_num_tokens == p1 for b in blks) and not fold._S["open"]
      and set(fold._S["said"]) == said
      and all(lookup(m, request("q", base_toks + [3] * 9))[1] == p1 for m in mgrs),
      f"hashed at {[b.block_hash_num_tokens for b in blks]}")
pool, spec, mgrs, sch = setup(True)
r1 = request("r1", base_toks)
steps = run_prompt(sch, mgrs, r1, FSPLIT, runner=False)
blks = [pool.blocks[b] for b in steps[-1][2].k31_fold["r1"][3].values()]
was = all(b.block_hash_num_tokens == p1 for b in blks) and set(fold._S["open"]) == {"r1"}
fold.schedule_wrap(lambda self: types.SimpleNamespace(num_scheduled_tokens={}))(sch)     # (the runner took nothing)
check("4. a fold the model runner did not take: out of the prefix cache at the next step", was and
      all(b.block_hash is None for b in blks) and all(lookup(m, request("q", base_toks + [3] * 9))[1] < p1 for m in mgrs),
      f"hashed at {[b.block_hash_num_tokens for b in blks]}")
pool, spec, mgrs, sch = setup(True)
r1 = request("r1", base_toks)
s = scheduler(BASE)
s.__dict__["_k31_fold_pend"] = sch._k31_fold_pend
for a, b in ((0, 8192), (8192, 16384)):
    one_step(sch, mgrs, r1, a, lambda a=a, b=b: b - a)
so, end = one_step(sch, mgrs, r1, 16384, lambda: FSPLIT(s, r1, n1 - 16384), so_rows=1000)   # (read otherwise)
got = end - 16384
blks = [b for b in pool.blocks if b.block_hash_num_tokens == p1]
check("4. a fold whose request the step reads otherwise: never handed out", got == n1 - 16384
      and getattr(so, "k31_fold", None) is None and not blks and not fold._S["open"], f"{getattr(so, 'k31_fold', None)}")
fold._S["open"] = {}

# --------------------------------------------------------------------------------------------- 5. the model runner
fo = {"a": (12928, 13056, 13119, {1: 33, 2: 34}), "b": (16384, 22208, 22216, {1: 40, 2: 41})}
bts = [torch.zeros((4, 16), dtype=torch.int32) for _ in range(3)]
nb = [[0] * 8, [5, 1, 9, 2, 0, 0, 0, 0], [5, 1, 9, 2, 0, 0, 0, 0]]          # [group][request row]
rows = fold.place(fo, ["x", "a", "b"], [0, 1, 3], nb, bts, [100, 12928, 16384], [4, 191, 5832])
ok = rows == {1: (128, 1), 2: (5824, 2)} and int(bts[1][1, 1]) == 33 and int(bts[2][1, 1]) == 34 \
    and int(bts[1][2, 2]) == 40 and int(bts[2][2, 2]) == 41 and int(bts[0].sum()) == 0 and int(bts[1][0].sum()) == 0
check("5. place: each group's block one column after the request's last", ok, f"{rows}")
rows2 = fold.place(fo, ["a"], [1], nb, bts, [12928], [190])
check("5. place: a step that reads the request otherwise is left out", rows2 == {})
fold.patch_checkpoint(ckmod)
ckmod.async_tensor_h2d = lambda data, device=None, dtype=None, out=None: torch.tensor(list(data), dtype=dtype)  # (no GPU)
b = object.__new__(ckmod.MambaPrefillCheckpointBuilder)
b.vllm_config = types.SimpleNamespace(cache_config=types.SimpleNamespace(mamba_cache_mode="align", hash_block_size=UNIT,
                                                                         cache_hit_alignment_tokens=UNIT),
                                      num_hash_lookahead_tokens=0)
b.kv_cache_spec = types.SimpleNamespace(num_prefill_checkpoint_blocks=1, block_size=BLOCK, prefill_checkpoint_alignment=16)
b.drop_eagle_block = False
bt = torch.arange(3 * 16, dtype=torch.int32).reshape(3, 16)
bt[1, 1] = 777
m = types.SimpleNamespace(seq_lens_cpu_upper_bound=torch.tensor([4000, 13119, 50]), query_start_loc=torch.tensor([0, 1, 192, 196]),
                          query_start_loc_cpu=torch.tensor([0, 1, 192, 196]), block_table_tensor=bt)
fold._S["rows"] = {}
base = ckmod.MambaPrefillCheckpointBuilder.build(b, m, [0, 1, 2])
fold._S["rows"] = {1: (128, 1)}
md = ckmod.MambaPrefillCheckpointBuilder.build(b, m, [0, 1, 2])
fold._S["rows"] = {}
ok = base is None and md is not None and md.offsets == [0, 128, 0] and md.state_indices.tolist()[1] == 777 \
    and md.block_cols.tolist() == [-1, 1, -1] and md.query_lens == [1, 191, 4] \
    and md.checkpoint_offsets.tolist() == [0, 128, 0]
check("5. the checkpoint metadata: vLLM's none without a fold; with one, the row's offset and its block", ok,
      f"{None if md is None else (md.offsets, md.state_indices.tolist(), md.block_cols.tolist())}")


# ------------------------------------------------------------------------------------------------- 6. the hook
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "k31_engine", "hook.py")).read()
blk = src[src.index("if os.environ.get(\"K31_PROMPT_FOLD\", \"0\") == \"1\":"):]
blk = blk[:blk.index("# K31_COMMIT_SIDE")]
ok = all(x in blk for x in ("_fold.patch_split(m)", "_fold.patch_schedule(m)", "_fold.patch_manager",
                            "_fold.patch_checkpoint", "_fold.patch_runner", "vllm.v1.worker.gpu.model_runner",
                            "vllm.model_executor.layers.mamba.checkpoint", "vllm.v1.core.single_type_kv_cache_manager"))
ok = ok and blk.index("_fold.patch_split(m)") < blk.index("_a(m)") < blk.index("_fold.patch_schedule(m)")
check("6. the hook: the five patches with the setting, the split rule innermost and schedule outermost", ok)

print(f"FOLD CPU: {'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
