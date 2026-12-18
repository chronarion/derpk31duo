"""K31_PROMPT_FOLD=1 (start-up; duo.env's default since 1.9, window FU4; off with CONTEXT=1M, 16,384-row pieces and more
than two stations): a prompt's last 1 to 64 tokens are read with the prompt's last piece, and the KDA state at the
prompt's last 64-token boundary is saved from inside that piece (docs/prefill.md, "The end of a prompt").

Why. vLLM ends a prompt's last piece at its last 64-token boundary p = (n - 1) // 64 * 64 only to save the KDA state
there for the next turn of the conversation (a prefix-cache hit at p), and reads the rest, ((n - 1) mod 64) + 1 tokens,
in a forward of its own. Up to 32 tokens that forward replays a decode graph, whose expert calls serve most picks by
their mean; from 33 to 64 tokens it takes the eager prompt path and costs about as much as a short piece (0.6-1.1 s in
windows PFT and U17). An agent's next turn is mostly such a short piece and its rest.

How. vLLM has the mechanism (an "internal checkpoint": FlashKDA writes the state at an offset inside a call, and an
exporter copies it into a cache block), but it keeps that state in a column of the request's block table behind the
running one, which exists only when the piece spans more than one 16,384-token block: never with 8,192- or 12,288-row
pieces. Here the state goes into a block of its own, outside the request's block table:
  - scheduler (Scheduler._mamba_block_aligned_split): a piece that vLLM stops at p is read on to n when `rule` holds;
  - each KDA cache group's manager (MambaManager): one more block in that step, registered in the prefix cache at p
    (where today's rest step registers the running block, then copies it); the scheduler releases it at the end of
    its step (it stays cached, the last to be evicted); the running block is never registered at p for that request;
  - the scheduler's output carries {request: (start, p, n, {group: block})} (`k31_fold`); the model runner writes each
    group's block into the step's block table one column after the request's last one (a column it does not use; the
    gather of later steps never copies it out) and vLLM's checkpoint metadata points there
    (MambaPrefillCheckpointBuilder.build), so vLLM's own FlashKDA export writes the state and the convolution window
    at p into that block.
The next request that hits p copies that block as it copies today's (a partial hit). A fold the model runner did not
take in its step (it logs why) is taken out of the prefix cache at the scheduler's next step, before any request can
hit it.

Async scheduling. The engines run vLLM's async scheduling (this vLLM's default with the uniproc executor and the V2
model runner). The fold needs only that a step's model-runner preparation (prepare_attn, where its blocks go into the
block tables) runs before the scheduler makes the next step, and vLLM's uniproc executor gives that: its execute_model
(non_block=True too) runs the model runner's execute_model in the engine core's thread, preparing and launching the
step, and leaves only the wait for its output to the batch queue (EngineCore.step_with_batch_queue: schedule N,
execute N, then schedule N + 1). So the check at the next step sees only the folds the runner left out. The blocks are
released at the end of their step's schedule, as vLLM releases its own without a KV connector: a later step's work runs
after this one's on the GPU. The scheduler folds only when this process's model runner is patched (patch_runner marks
it); with a model runner in another process it logs one line and reads as vLLM does. (Before window FU3's finding on
12-16, a guard switched the fold off under async scheduling: 0 prompt ends folded in its F arm.)

Both stations decide alike: every decision is a function of the request's tokens, the scheduler's state and the
settings, which the stations compare at start. The bits change: the rest's rows are read on the prompt path inside the
last piece (today: a forward of their own), and that piece's KDA layers are not split by rows (prows.py reads no piece
with a checkpoint inside, nor one that is not a whole number of 64 rows).

The rule (`rule`): a fresh prompt (no output tokens yet, no images) whose last piece [start, n) reaches the prompt's
end within one hybrid block, start and p on the 64-token unit, p - start a multiple of FlashKDA's 16, and a free column
after the request's last block (n at most max_model_len less one block).
"""
import os
import sys

ON = os.environ.get("K31_PROMPT_FOLD", "0") == "1"
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
# what the scheduler's side and the model runner's side share (one engine process: vLLM's uniproc executor):
#   cur   the step's folds as the model runner got them; rows: {batch row: (offset, column)} for the metadata
#   open  the scheduler's last step's folds the model runner has not taken yet: {request: [(block, p)]}
#   runner  this process's model runner is patched (patch_runner): the scheduler folds only then
_S = {"cur": None, "rows": {}, "open": {}, "n": 0, "skipped": 0, "said": set(), "runner": False}


def say_once(key: str, msg: str) -> None:
    if key not in _S["said"]:
        _S["said"].add(key)
        _LOG(msg)


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def rule(start: int, n: int, p: int, block: int, unit: int, align, max_len: int):
    """None if a prompt's last piece [start, n) may save the KDA state at p (its last 64-token boundary) from inside
    itself, else the reason it may not (a short phrase)."""
    if not align:
        return "the KDA prefill saves no state inside a call"
    if not 0 <= start < p < n:
        return "no boundary inside the piece"
    if start % unit or p % unit:
        return "not on the prefix unit"
    if (p - start) % int(align):
        return "not on FlashKDA's alignment"
    if start // block != (n - 1) // block:
        return "the piece crosses a hybrid block"
    if n > max_len or cdiv(n, block) >= cdiv(max_len, block):
        return "no free block-table column after the request's last block"
    return None


# ------------------------------------------------------------------------------------------------ the scheduler
def _managers(sched) -> list:
    co = getattr(getattr(sched, "kv_cache_manager", None), "coordinator", None)
    return [m for m in (getattr(co, "single_type_managers", None) or ()) if getattr(type(m), "_k31_fold_mgr", False)]


def _pend(sched) -> dict:
    """{request: (start, p, n)}: the pieces the split rule read on to the prompt's end in the step being scheduled
    (shared with the KDA groups' managers)."""
    d = sched.__dict__.get("_k31_fold_pend")
    if d is None:
        d = sched.__dict__["_k31_fold_pend"] = {}
        for m in _managers(sched):
            _mstate(m)["pend"] = d
    return d


def split_wrap(orig):
    """Scheduler._mamba_block_aligned_split with the fold: a piece that vLLM stops at the prompt's last 64-token
    boundary is read on to the prompt's end when `rule` holds and the step's budget reaches it."""
    from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position

    def split(self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0):
        got = orig(self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
        pend = _pend(self)
        pend.pop(request.request_id, None)
        start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        n = request.num_prompt_tokens
        if got <= 0 or start + got >= n or start + num_new_tokens < n or request.num_tokens != n \
                or getattr(request, "has_encoder_inputs", False) or not getattr(self, "mamba_partial_cache_hit", False) \
                or not getattr(self, "mamba_has_prefill_checkpoint_blocks", False):
            return got
        if not _S["runner"]:                                 # (async scheduling is fine: the module's docstring)
            say_once("runner", "K31_PROMPT_FOLD: off: no model runner in the scheduler's process (the fold needs "
                               "vLLM's uniproc executor, which prepares a step before the next one is scheduled)")
            return got
        p = get_mamba_prefill_checkpoint_position(n, self.hash_block_size, self.use_eagle_block_drop,
                                                  num_hash_lookahead_tokens=self.num_hash_lookahead_tokens)
        if start + got != p:                                 # (stopped elsewhere: a block boundary, a junction)
            return got
        if rule(start, n, p, self.cache_config.block_size, self.hash_block_size,
                self.mamba_prefill_checkpoint_alignment, self.max_model_len) is not None:
            return got
        pend[request.request_id] = (start, p, n)
        return n - start
    split._k31_fold = True
    return split


def schedule_wrap(orig):
    """Scheduler.schedule (outermost): the step's folds into its output (`k31_fold`), their blocks released; first,
    the last step's folds that the model runner did not take out of the prefix cache."""
    def schedule(self, *a, **kw):
        pool = self.kv_cache_manager.block_pool
        left = _S["open"]
        if left:                                             # (no allocation since: the blocks are still ours)
            for blk, p in (x for v in left.values() for x in v):
                if blk.ref_cnt == 0 and blk.block_hash_num_tokens == p:
                    pool._maybe_evict_cached_block(blk)
            _LOG(f"K31_PROMPT_FOLD: the model runner did not save {len(left)} prompt end(s) "
                 f"({', '.join(sorted(left)[:3])}): out of the prefix cache")
            left.clear()
        mgrs = _managers(self)
        _pend(self).clear()
        for m in mgrs:
            _mstate(m)["want"].clear()
        so = orig(self, *a, **kw)
        fold, blocks = {}, {}
        for m in mgrs:
            st = _mstate(m)
            for rid, (start, p, n, blk) in st["now"].items():
                fold.setdefault(rid, (start, p, n, {}))[3][m.kv_cache_group_id] = blk.block_id
                blocks.setdefault(rid, []).append((m, blk, p))
            st["now"].clear()
        nst = getattr(so, "num_scheduled_tokens", None) or {}
        for rid in list(fold):
            start, p, n, _ = fold[rid]
            if nst.get(rid) != n - start:                    # (not in the step as folded: never hand out its state)
                for m, blk, _p in blocks[rid]:
                    pool._maybe_evict_cached_block(blk)
                say_once("lost", f"K31_PROMPT_FOLD: request {rid} folded {start}-{n} but the step reads "
                                 f"{nst.get(rid)} of its rows: its state at {p} is out of the prefix cache")
                del fold[rid]
            else:
                for m, blk, _p in blocks[rid]:
                    _mstate(m)["done"].add(rid)
        if fold:
            so.k31_fold = fold
            _S["open"] = {rid: [(blk, p) for _m, blk, p in blocks[rid]] for rid in fold}
            _S["n"] += len(fold)
            if _S["n"] <= 3 or _S["n"] % 10 == 0:
                rid, (start, p, n, g) = next(iter(fold.items()))
                _LOG(f"K31_PROMPT_FOLD: {_S['n']} prompt ends read with their last piece (this one rows {start}-{n}, "
                     f"the state at {p} into block(s) {sorted(g.values())})")
        out = [blk for v in blocks.values() for _m, blk, _p in v]
        if out:                                              # (cached, the last to go: a later step's work runs after
            if getattr(self, "defer_block_free", False):     # this step's on the GPU)
                self.deferred_frees.append((self.sched_step_seq, out))
            else:
                pool.free_blocks(out)
        return so
    schedule._k31_fold = True
    return schedule


def patch_split(module) -> None:
    """vllm.v1.core.sched.scheduler, before any other wrapper of the split rule (innermost)."""
    cls = getattr(module, "Scheduler", None)
    if cls is None or getattr(cls._mamba_block_aligned_split, "_k31_fold", False):
        return
    cls._mamba_block_aligned_split = split_wrap(cls._mamba_block_aligned_split)
    _LOG("K31_PROMPT_FOLD: a prompt's last 1-64 tokens are read with its last piece; the KDA state at its last "
         "64-token boundary is saved from inside that piece")


def patch_schedule(module) -> None:
    """vllm.v1.core.sched.scheduler, after every other wrapper of schedule (outermost)."""
    cls = getattr(module, "Scheduler", None)
    if cls is None or getattr(cls.schedule, "_k31_fold", False):
        return
    cls.schedule = schedule_wrap(cls.schedule)


# ------------------------------------------------------------------------------------- the KDA groups' managers
def _mstate(m) -> dict:
    """A manager's folds: want (counted for this step), now (allocated in this step: start, p, n, block), done (the
    requests whose running block must never be registered at p), pend (the scheduler's)."""
    d = m.__dict__.get("_k31_fold")
    if d is None:
        d = m.__dict__["_k31_fold"] = {"want": {}, "now": {}, "done": set(), "pend": None}
    return d


def patch_manager(module) -> None:
    """vllm.v1.core.single_type_kv_cache_manager: MambaManager (see the module's text)."""
    cls = getattr(module, "MambaManager", None)
    if cls is None or cls.__dict__.get("_k31_fold_mgr", False):
        return
    orig_n, orig_alloc = cls.get_num_blocks_to_allocate, cls.allocate_new_blocks
    orig_tail, orig_pop = cls._cache_partial_tail_block, cls.pop_blocks_for_free

    def get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks, total_computed_tokens,
                                   num_local_computed_tokens, num_tokens_main_model, apply_admission_cap=False,
                                   prefill_end=0):
        k = orig_n(self, request_id, num_tokens, new_computed_blocks, total_computed_tokens, num_local_computed_tokens,
                   num_tokens_main_model, apply_admission_cap=apply_admission_cap, prefill_end=prefill_end)
        if apply_admission_cap or getattr(self, "mamba_cache_mode", "") != "align":
            return k
        st = _mstate(self)
        e = (st["pend"] or {}).get(request_id)
        if e is not None and e[0] == total_computed_tokens and e[2] == num_tokens_main_model == prefill_end \
                and request_id not in getattr(self, "_checkpoints", {}):
            st["want"][request_id] = e
            return k + 1
        st["want"].pop(request_id, None)
        return k

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model, *a, **kw):
        out = orig_alloc(self, request_id, num_tokens, num_tokens_main_model, *a, **kw)
        st = _mstate(self)
        e = st["want"].pop(request_id, None)
        if e is not None and e[2] == num_tokens_main_model and request_id not in st["now"]:
            st["now"][request_id] = (e[0], e[1], e[2], self.block_pool.get_new_blocks(1)[0])
        return out

    def _cache_partial_tail_block(self, request, num_tokens, *a, **kw):
        st = _mstate(self)
        rid = request.request_id
        now = st["now"].get(rid)
        if now is not None:                                  # this step's fold: its own block at p
            _start, p, _n, blk = now
            if blk.block_hash_num_tokens == p:
                return None
            return self.block_pool.cache_partial_block(request=request, block=blk, num_tokens=p,
                                                       kv_cache_group_id=self.kv_cache_group_id,
                                                       block_size=self.block_size)
        if rid in st["done"]:                                # (its running block never holds the state at p)
            return None
        return orig_tail(self, request, num_tokens, *a, **kw)

    def pop_blocks_for_free(self, request_id):
        st = _mstate(self)
        st["done"].discard(request_id)
        st["want"].pop(request_id, None)                     # (a fold allocated in this step stays in "now": the
        return orig_pop(self, request_id)                    # scheduler releases its block with the others)

    cls.get_num_blocks_to_allocate = get_num_blocks_to_allocate
    cls.allocate_new_blocks = allocate_new_blocks
    cls._cache_partial_tail_block = _cache_partial_tail_block
    cls.pop_blocks_for_free = pop_blocks_for_free
    cls._k31_fold_mgr = True


# --------------------------------------------------------------------------------------------- the model runner
def place(fold: dict, req_ids, idx_mapping, num_blocks, block_tables, computed, scheduled) -> dict:
    """The step's folds into its block tables (the model runner's, after the gather): each group's block one column
    after the request's last one. fold: {request: (start, p, n, {group: block id})}; idx_mapping: batch row -> the
    request's row of the runner's tables; num_blocks: [groups][requests] the blocks of each row; computed / scheduled:
    per batch row. Returns {batch row: (p - start, column)}. A fold that does not fit the step is left out with a line
    (the scheduler then takes its block out of the prefix cache)."""
    rows = {}
    for i, rid in enumerate(req_ids):
        f = fold.get(rid)
        if f is None:
            continue
        start, p, n, groups = f
        if int(computed[i]) != start or int(scheduled[i]) != n - start:
            say_once("rows", f"K31_PROMPT_FOLD: request {rid} folds rows {start}-{n} but the step reads "
                             f"{int(computed[i])} + {int(scheduled[i])}: not saved (logged once)")
            continue
        r = int(idx_mapping[i])
        col = max(int(num_blocks[g][r]) for g in groups)
        if any(col >= block_tables[g].shape[1] for g in groups):
            say_once("col", f"K31_PROMPT_FOLD: request {rid}: no free column {col} in its block table: not saved "
                            f"(logged once)")
            continue
        for g, b in groups.items():
            block_tables[g][i, col] = int(b)
        rows[i] = (p - start, col)
    return rows


def patch_runner(module) -> None:
    """vllm.v1.worker.gpu.model_runner: GPUModelRunner.execute_model (the step's folds) and prepare_attn (their blocks
    into the block tables)."""
    cls = getattr(module, "GPUModelRunner", None)
    if cls is None or not hasattr(cls, "prepare_attn"):
        return
    if cls.__dict__.get("_k31_fold", False):
        _S["runner"] = True
        return
    orig_exec, orig_prep = cls.execute_model, cls.prepare_attn

    def execute_model(self, scheduler_output, *a, **kw):
        _S["cur"] = getattr(scheduler_output, "k31_fold", None) or None
        _S["rows"] = {}
        try:
            return orig_exec(self, scheduler_output, *a, **kw)
        finally:
            _S["cur"] = None
            _S["rows"] = {}

    def prepare_attn(self, input_batch):
        bts, sm = orig_prep(self, input_batch)
        fold = _S["cur"]
        if fold:
            _S["rows"] = place(fold, input_batch.req_ids, input_batch.idx_mapping_np, self.block_tables.num_blocks.np,
                               bts, input_batch.num_computed_tokens_np, input_batch.num_scheduled_tokens)
            for i in _S["rows"]:
                _S["open"].pop(input_batch.req_ids[i], None)
        return bts, sm

    cls.execute_model, cls.prepare_attn = execute_model, prepare_attn
    cls._k31_fold = True
    _S["runner"] = True
    _LOG("K31_PROMPT_FOLD: the model runner places each step's folds (this process: the scheduler here folds)")


def patch_checkpoint(module) -> None:
    """vllm.model_executor.layers.mamba.checkpoint: MambaPrefillCheckpointBuilder.build also for the step's folds
    (vLLM's own construction, the offsets and columns from `place`)."""
    cls = getattr(module, "MambaPrefillCheckpointBuilder", None)
    if cls is None or getattr(cls.build, "_k31_fold", False):
        return
    orig = cls.build
    torch = module.torch

    def build(self, m, request_rows):
        base = orig(self, m, request_rows)
        rows = _S["rows"]
        if not rows or not any(r in rows for r in request_rows):
            return base
        offsets = [rows[r][0] if r in rows else 0 for r in request_rows]
        cols = [rows[r][1] if r in rows else -1 for r in request_rows]
        if base is not None:                                 # (vLLM's own: a piece over two blocks; none in the duo)
            for k, (o, c) in enumerate(zip(base.offsets or [], base.block_cols.tolist())):
                if o and not offsets[k]:
                    offsets[k], cols[k] = int(o), int(c)
        dev = m.query_start_loc.device
        all_q = m.query_start_loc_cpu.diff().tolist()
        rows_t = module.async_tensor_h2d(list(request_rows), dtype=torch.int64, device=dev)
        cols_t = module.async_tensor_h2d(cols, dtype=torch.int64, device=dev)
        return module.MambaPrefillCheckpointMetadata(
            module.async_tensor_h2d(offsets, dtype=torch.int32, device=dev),
            module._gather_checkpoint_state_indices(m.block_table_tensor, rows_t, cols_t),
            offsets=offsets, query_lens=[all_q[r] for r in request_rows], request_rows=rows_t, block_cols=cols_t)
    build._k31_fold = True
    cls.build = build
