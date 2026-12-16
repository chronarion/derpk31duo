"""K31_KDA_TAIL_ONCE (k31_engine/kdaheads.py, patch_manager; since 1.7.1), no GPU. Runs in the vLLM image, as
tests/test_sched_shape_cpu.py does, on vLLM's own code: the real BlockPool and MambaManager (two KDA cache groups, as
the duo's, 16,384-token blocks, the 64-token prefix unit, "align" mode), real Requests with vLLM's block hashes, the
real Scheduler._mamba_block_aligned_split for a prompt's pieces, the KDA groups' side of vLLM's allocate_slots with its
copy-on-write bookkeeping (the copies a step queues, their blocks released once the step is done, as vLLM's scheduler
releases them), and K31_LS_KDA_HEADS's cap on what a request caches (its prompt's last token but one). Checked:
  1. up to 1.7 (K31_KDA_TAIL_ONCE=0), a prompt of 64k + 1 tokens: every answer step registers the running KDA blocks at
     the prompt's last 64-token boundary p and the next step copies them (two copies a step, one per group); blocks
     keyed at p pile up behind the state the prompt saved there;
  2. K31_KDA_TAIL_ONCE=1: no copies after the prompt, only the two saved states keyed at p, found first by a lookup at
     p; the same prompt sent again (its hit at p, its one token read alone): the same;
  3. under cache pressure (a pool of 58 blocks, other conversations' prompts cached and idle): up to 1.7 the copies push
     those prompts out of the cache within tens of answer steps, then the saved states at p, after which a lookup at p
     finds a state from the answer; with the setting every one of them stays and the lookup finds the saved state;
  4. other prompt lengths (a rest of 2, 17, 33 or 64 tokens after the last boundary): the pieces, the copies, the blocks
     keyed at p and what a lookup finds the same with the setting as without;
  5. vLLM's own manager, without the cap: no copies after the prompt either (the cap kept the later steps' count at p);
  6. the setting as the engine reads it: unset or 1 on, 0 off.
  python3 tests/test_tail_once_cpu.py
"""
import importlib
import os
import random
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.pop("K31_KDA_TAIL_ONCE", None)
try:
    import torch  # noqa: E402
    from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
    from vllm.v1.core.block_pool import BlockPool  # noqa: E402
    from vllm.v1.kv_cache_interface import MambaSpec  # noqa: E402
    from vllm.v1.core import single_type_kv_cache_manager as stm  # noqa: E402
    from vllm.v1.request import Request  # noqa: E402
    from vllm.sampling_params import SamplingParams  # noqa: E402
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash  # noqa: E402
    from vllm.utils.hashing import sha256  # noqa: E402
except Exception as ex:                                  # noqa: BLE001
    print(f"SKIP test_tail_once_cpu: vLLM cannot be imported here ({type(ex).__name__}: {ex})")
    sys.exit(0)
from k31_engine import kdaheads  # noqa: E402

ORIG_SPLIT = Scheduler._mamba_block_aligned_split
ORIG_MGR = {k: getattr(stm.MambaManager, k) for k in ("cache_blocks", "_cache_partial_tail_block")}
BLOCK, UNIT, BASE, MAXLEN = 16384, 64, 8192, 262144
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def scheduler():
    """The fields vLLM's split rule reads (the duo's: hybrid blocks of 16,384 tokens, the 64-token prefix unit)."""
    return types.SimpleNamespace(
        cache_config=types.SimpleNamespace(block_size=BLOCK), hash_block_size=UNIT, block_size=BLOCK,
        mamba_partial_cache_hit=True, use_eagle_block_drop=False, num_hash_lookahead_tokens=0,
        mamba_has_prefill_checkpoint_blocks=True, mamba_prefill_checkpoint_alignment=16, max_model_len=MAXLEN,
        max_num_scheduled_tokens=BASE, mamba_shared_prefix_checkpoint=False,
        scheduler_config=types.SimpleNamespace(long_prefill_token_threshold=0, async_scheduling=False))


def setup(nblocks=64, once=True, cap=True):
    """vLLM's BlockPool and two KDA groups' MambaManagers; cap: as the duo patches them (K31_LS_KDA_HEADS's cap,
    kdaheads.patch_manager, with K31_KDA_TAIL_ONCE=once), else vLLM's own."""
    for k, v in ORIG_MGR.items():
        setattr(stm.MambaManager, k, v)
    kdaheads.TAIL_ONCE = once
    if cap:
        kdaheads.patch_manager(stm)
    pool = BlockPool(num_gpu_blocks=nblocks, enable_caching=True, hash_block_size=UNIT)
    spec = MambaSpec(block_size=BLOCK, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="align",
                     num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=16)
    mgrs = []
    for g in (1, 2):                                     # (two KDA groups, as the duo's)
        m = stm.MambaManager(spec, pool, enable_caching=True, kv_cache_group_id=g, scheduler_block_size=BLOCK)
        m.cache_hit_alignment_tokens = UNIT              # (the coordinator's fine-grained hybrid lookup)
        mgrs.append(m)
    return pool, mgrs


init_none_hash(sha256)
HASHER = get_request_block_hasher(UNIT, sha256)


def request(rid, toks):
    return Request(rid, list(toks), SamplingParams(max_tokens=64), None, block_hasher=HASHER)


def lookup(mgr, toks):
    """vLLM's lookup of the longest hit for a prompt of these tokens (the KDA group's side): (its blocks, its hit in
    tokens)."""
    req = request("q", toks)
    blocks, hit = type(mgr).find_longest_cache_hit(req.block_hashes, req.num_tokens - 1, [mgr.kv_cache_group_id],
                                                   mgr.block_pool, mgr.kv_cache_spec, False, UNIT)
    return blocks[0], hit


def one_step(pool, mgrs, req, start, end, hit_blocks=None):
    """One scheduler step of one request: the KDA groups' side of vLLM's allocate_slots (count, the hit's blocks, new
    blocks, cache: what allocate_slots hands cache_blocks, which the cap cuts), then the copies the step queued, run and
    their blocks released. Returns the number of copies."""
    rid = req.request_id
    for m in mgrs:
        m.new_step_starts()
        m.remove_skipped_blocks(rid, start, num_prompt_tokens=req.num_prompt_tokens)
    for i, m in enumerate(mgrs):
        m.get_num_blocks_to_allocate(rid, end, hit_blocks[i] if hit_blocks else [], start, start, end,
                                     prefill_end=req.num_prompt_tokens)
    if hit_blocks:
        for i, m in enumerate(mgrs):
            m.add_local_computed_blocks(rid, hit_blocks[i], start, 0)
    for m in mgrs:
        m.allocate_new_blocks(rid, end, end)
    for m in mgrs:
        m.cache_blocks(req, min(end, req.num_tokens), replay_boundaries=())
    req.num_computed_tokens = end
    pairs = [pr for m in mgrs for pr in m.take_pending_cow_copies()]
    pool.free_blocks([b for pr in pairs for b in pr])
    return len(pairs)


def run_prompt(pool, mgrs, req, hit_blocks=None, hit=0):
    """A prompt through vLLM's split rule (one call a piece, as the scheduler makes it), one step a piece. Returns
    [(start, end, copies)]."""
    s = scheduler()
    out, start, first = [], hit, True
    req.num_computed_tokens = 0
    while start < req.num_prompt_tokens:
        offer = min(req.num_prompt_tokens - start, BASE)
        got = ORIG_SPLIT(s, req, offer, hit, 0) if first else ORIG_SPLIT(s, req, offer)
        out.append((start, start + got, one_step(pool, mgrs, req, start, start + got, hit_blocks if first else None)))
        start, first = start + got, False
    return out


def answer(pool, mgrs, req, steps, tok0=2000):
    """Answer steps of one token each (the token the last step sampled, read). Returns the copies of each."""
    out = []
    for k in range(steps):
        n0 = req.num_tokens
        req.append_output_token_ids(tok0 + k)
        out.append(one_step(pool, mgrs, req, n0, n0 + 1))
    return out


def keyed(pool, p):
    return sum(1 for b in pool.blocks if b.block_hash_num_tokens == p)


rng = random.Random(11)
base_toks = [rng.randint(10, 150000) for _ in range(20000)]
TAIL = base_toks[:16384 + 64 * 20 + 1]                   # n = 17,665: (n - 1) % 64 == 0, a rest of one token
N_T = len(TAIL)
P_T = (N_T - 1) // UNIT * UNIT                           # 17,664


def tail_run(once, again=False, steps=4, cap=True):
    """A prompt of 64k + 1 tokens, then answer steps; again: the same prompt a second time (its hit at p, the one token
    read alone), then its answer steps. Returns (the pieces, copies a step after the prompt, blocks keyed at p, the
    running blocks keyed at p, a lookup at p finds the states the prompt saved)."""
    pool, mgrs = setup(nblocks=64, once=once, cap=cap)
    r = request("t1", TAIL)
    pieces = [(a, b) for a, b, _ in run_prompt(pool, mgrs, r)]
    saved = [lookup(m, TAIL + [9]) for m in mgrs]
    saved = [bl[-1] for bl, h in saved if h == P_T]
    if again:
        r = request("t2", TAIL)
        hits = [lookup(m, TAIL) for m in mgrs]
        run_prompt(pool, mgrs, r, hit_blocks=[bl for bl, _ in hits], hit=P_T)
    copies = answer(pool, mgrs, r, steps)
    run = [m.req_to_blocks[r.request_id][-1].block_hash_num_tokens == P_T for m in mgrs]
    first = [lookup(m, TAIL + [8]) for m in mgrs]
    found = len(saved) == 2 and all(h == P_T and bl[-1] is s for (bl, h), s in zip(first, saved))
    return pieces, copies, keyed(pool, P_T), run, found


# ------------------------------------------------------------------------------- 1, 2. a prompt of 64k + 1 tokens
pc0, c0, k0, run0, f0 = tail_run(False)
pc1, c1, k1, run1, f1 = tail_run(True)
want = [(0, 8192), (8192, 16384), (16384, P_T), (P_T, N_T)]
check("1. up to 1.7 (K31_KDA_TAIL_ONCE=0), a rest of one token: every answer step registers the running blocks at p "
      "and copies them (two KDA groups); later states pile up under p behind the saved one",
      pc0 == want and c0 == [2, 2, 2, 2] and all(run0) and k0 >= 10 and f0,
      f"pieces {pc0}, copies a step {c0}, blocks keyed at p {k0}, running keyed at p {run0}, saved found first {f0}")
check("2. K31_KDA_TAIL_ONCE=1: the same pieces, no copies after the prompt, only the saved states keyed at p, found "
      "first", pc1 == want and c1 == [0, 0, 0, 0] and not any(run1) and k1 == 2 and f1,
      f"copies {c1}, keyed {k1}, running {run1}, saved found first {f1}")
_, c0, k0, run0, f0 = tail_run(False, again=True)
_, c1, k1, run1, f1 = tail_run(True, again=True)
check("2. the same prompt again (its hit at p, its one token read alone): copies a step without the setting, none with "
      "it, the saved states found first", c0 == [2, 2, 2, 2] and c1 == [0, 0, 0, 0] and not any(run1) and f1,
      f"copies {c0} / {c1}, keyed {k0} / {k1}, saved found first {f0} / {f1}")


# ------------------------------------------------------------------------------------- 3. under cache pressure
def pressure(once, nblocks=58, idle=4, steps=60):
    """A pool of nblocks (the duo's engines have 58); `idle` other conversations' prompts read and ended (cached, held
    by nothing), then a prompt of 64k + 1 tokens and `steps` answer steps. Returns per step (copies, idle prompts still
    found at their own last boundary in both groups, a lookup at p finds the states the prompt saved)."""
    pool, mgrs = setup(nblocks=nblocks, once=once)
    rr = random.Random(5)
    others = []
    for j in range(idle):                                # (rests of 17 tokens: what each caches is as without the bug)
        toks = [rr.randint(10, 150000) for _ in range(16384 + 64 * (3 + j) + 17)]
        r = request(f"o{j}", toks)
        run_prompt(pool, mgrs, r)
        for m in mgrs:
            m.free(r.request_id)
        others.append((toks, (len(toks) - 1) // UNIT * UNIT))
    x = request("x", TAIL)
    run_prompt(pool, mgrs, x)
    saved = [lookup(m, TAIL + [9])[0][-1] for m in mgrs]
    rows = []
    for k in range(steps):
        c = answer(pool, mgrs, x, 1, tok0=3000 + k)[0]
        kept = sum(1 for t, q in others if all(lookup(m, t + [5])[1] >= q for m in mgrs))
        first = [lookup(m, TAIL + [9]) for m in mgrs]
        same = all(h == P_T and bl[-1] is s for (bl, h), s in zip(first, saved))
        rows.append((c, kept, same))
    return rows


def first_step(rows, test):
    return next((k + 1 for k, r in enumerate(rows) if test(r)), None)


p0, p1 = pressure(False), pressure(True)
lost0, gone0 = first_step(p0, lambda r: r[1] < 4), first_step(p0, lambda r: not r[2])
check("3. up to 1.7, 58 blocks: the copies push the 4 idle prompts out of the cache, then the saved states at p (a "
      "lookup at p then finds a state from the answer)",
      lost0 is not None and gone0 is not None and lost0 < gone0 <= 60 and p0[-1][1] == 0 and not p0[-1][2]
      and all(r[0] == 2 for r in p0),
      f"the first idle prompt lost at answer step {lost0}, the last at {first_step(p0, lambda r: r[1] == 0)}, the "
      f"saved states at {gone0}")
check("3. K31_KDA_TAIL_ONCE=1, 58 blocks: no copies; the 4 idle prompts and the saved states stay through 60 answer "
      "steps", all(r == (0, 4, True) for r in p1), f"last step {p1[-1]}")

# ------------------------------------------------------------------------------------- 4. other prompt lengths


def other_run(once, n, steps=4):
    pool, mgrs = setup(nblocks=64, once=once)
    toks = base_toks[:n]
    p = (n - 1) // UNIT * UNIT
    r = request("u", toks)
    pieces = [(a, b, c) for a, b, c in run_prompt(pool, mgrs, r)]
    copies = answer(pool, mgrs, r, steps)
    hits = [lookup(m, toks + [4])[1] for m in mgrs]
    return pieces, copies, keyed(pool, p), hits


for rest in (2, 17, 33, 64):
    n = 16384 + 64 * 20 + rest
    a, b = other_run(False, n), other_run(True, n)
    p = (n - 1) // UNIT * UNIT
    check(f"4. a rest of {rest} tokens: the same pieces, copies, blocks keyed at p and hits with the setting as "
          "without",
          a == b and b[1] == [0] * 4 and b[2] == 2 and b[3] == [p, p], f"without {a[1:]}, with {b[1:]}")

# ------------------------------------------------------------------------------------- 5. vLLM's own manager
pc, c, k, run, f = tail_run(None, cap=False)
check("5. vLLM's own manager (no cap): the same pieces, no copies after a prompt of 64k + 1 tokens, the saved states "
      "found first", pc == want and c == [0, 0, 0, 0] and not any(run) and k == 2 and f,
      f"copies {c}, keyed {k}, saved found first {f}")
for kk, v in ORIG_MGR.items():
    setattr(stm.MambaManager, kk, v)

# ------------------------------------------------------------------------------------- 6. the setting
seen = {}
for val in (None, "1", "0"):
    if val is None:
        os.environ.pop("K31_KDA_TAIL_ONCE", None)
    else:
        os.environ["K31_KDA_TAIL_ONCE"] = val
    seen[val] = importlib.reload(kdaheads).TAIL_ONCE
os.environ.pop("K31_KDA_TAIL_ONCE", None)
check("6. K31_KDA_TAIL_ONCE as the engine reads it: unset on, 1 on, 0 off", seen == {None: True, "1": True, "0": False},
      f"{seen}")

print(f"TAIL ONCE CPU: {'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
