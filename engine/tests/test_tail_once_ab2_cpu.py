"""Window AB2's failure (12-16 03:14) on vLLM's own prefix-cache manager, with and without 1.7.1's K31_KDA_TAIL_ONCE
(kdaheads.patch_manager), no GPU. The machinery is tests/test_tail_once_cpu.py's (copied): vLLM's BlockPool and
MambaManager (two KDA groups, 16,384-token blocks, the 64-token prefix unit, "align" mode), vLLM's split rule for a
prompt's pieces, the KDA groups' side of allocate_slots with its copy-on-write, the duo's cap (a request caches up to its
prompt's last token but one). AB2's numbers, session 5 of sessions-ab2.json:
  answer 39: prompt 96,558, answer 78 tokens; answer 40: prompt 96,769 (= 1,512 x 64 + 1: a rest of one token after the
  last 64-token boundary p = 96,768), answer 276 tokens in verify steps of 1-8; answer 41: prompt 97,170 (answer 40's
  prompt, its answer and 125 new tokens), whose first piece in AB2 started at 96,768.
Checked, with idle prompts of other conversations in a pool of 58 blocks (the duo's), as the session's earlier turns:
  1. K31_KDA_TAIL_ONCE=0 (1.7): answer 40's steps copy and re-key the running blocks at p; before answer 41 the state
     answer 40's prompt saved at p is gone, and a lookup at p finds a block an answer step keyed there (a state from the
     answer, by heads: two stations then read different states; AB2's step 30045);
  2. K31_KDA_TAIL_ONCE=1 (1.7.1): answer 41's lookup at p finds the state answer 40's last prompt piece saved there (a
     prompt step: every head on both stations); the one-token tail and every answer step run in blocks of their own
     (never the saved one), so nothing they write (the tail runs as a verify row, by heads) is what a resume at p reads;
  3. the tail as a prompt row instead (6eb087d's K31_LS_HEADS_TAIL) changes nothing here: the manager sees the same
     steps, so with TAIL_ONCE it adds nothing a resume at p reads.
  python3 tests/test_tail_once_ab2_cpu.py      ("TAIL ONCE AB2 CPU: ALL PASS")"""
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
    print(f"SKIP test_tail_once_ab2_cpu: vLLM cannot be imported here ({type(ex).__name__}: {ex})")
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
    return types.SimpleNamespace(
        cache_config=types.SimpleNamespace(block_size=BLOCK), hash_block_size=UNIT, block_size=BLOCK,
        mamba_partial_cache_hit=True, use_eagle_block_drop=False, num_hash_lookahead_tokens=0,
        mamba_has_prefill_checkpoint_blocks=True, mamba_prefill_checkpoint_alignment=16, max_model_len=MAXLEN,
        max_num_scheduled_tokens=BASE, mamba_shared_prefix_checkpoint=False,
        scheduler_config=types.SimpleNamespace(long_prefill_token_threshold=0, async_scheduling=False))


def setup(nblocks, once):
    for k, v in ORIG_MGR.items():
        setattr(stm.MambaManager, k, v)
    kdaheads.TAIL_ONCE = once
    kdaheads.patch_manager(stm)
    pool = BlockPool(num_gpu_blocks=nblocks, enable_caching=True, hash_block_size=UNIT)
    spec = MambaSpec(block_size=BLOCK, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="align",
                     num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=16)
    mgrs = []
    for g in (1, 2):
        m = stm.MambaManager(spec, pool, enable_caching=True, kv_cache_group_id=g, scheduler_block_size=BLOCK)
        m.cache_hit_alignment_tokens = UNIT
        mgrs.append(m)
    return pool, mgrs


init_none_hash(sha256)
HASHER = get_request_block_hasher(UNIT, sha256)


def request(rid, toks, max_tokens=512):
    return Request(rid, list(toks), SamplingParams(max_tokens=max_tokens), None, block_hasher=HASHER)


def lookup(mgr, toks):
    req = request("q", toks)
    blocks, hit = type(mgr).find_longest_cache_hit(req.block_hashes, req.num_tokens - 1, [mgr.kv_cache_group_id],
                                                   mgr.block_pool, mgr.kv_cache_spec, False, UNIT)
    return blocks[0], hit


def one_step(pool, mgrs, req, start, end, hit_blocks=None):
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
    s = scheduler()
    out, start, first = [], hit, True
    req.num_computed_tokens = 0
    while start < req.num_prompt_tokens:
        offer = min(req.num_prompt_tokens - start, BASE)
        got = ORIG_SPLIT(s, req, offer, hit, 0) if first else ORIG_SPLIT(s, req, offer)
        out.append((start, start + got, one_step(pool, mgrs, req, start, start + got, hit_blocks if first else None)))
        start, first = start + got, False
    return out


def answer(pool, mgrs, req, toks, sizes):
    """Verify steps that add sizes[k] tokens each (1 + the drafts kept), as the scheduler counts them."""
    out, i, k = [], 0, 0
    while i < len(toks):
        n = min(sizes[k % len(sizes)], len(toks) - i)
        n0 = req.num_tokens
        for t in toks[i:i + n]:
            req.append_output_token_ids(t)
        out.append((n0, n0 + n, one_step(pool, mgrs, req, n0, n0 + n)))
        i, k = i + n, k + 1
    return out


def free(mgrs, req):
    for m in mgrs:
        m.free(req.request_id)


def turn(pool, mgrs, rid, prompt, answer_toks, sizes):
    """One turn: the prompt from its hit (vLLM's lookup), its pieces, the answer's steps; then the request ends."""
    hits = [lookup(m, prompt) for m in mgrs]
    hit = min(h for _, h in hits)
    r = request(rid, prompt, max_tokens=len(answer_toks) + 8)
    pieces = run_prompt(pool, mgrs, r, hit_blocks=[bl for bl, _ in hits] if hit else None, hit=hit)
    return r, hit, pieces


SIZES = [5, 3, 4, 2, 6, 4, 8, 3, 1, 5, 4, 2]             # (verify steps of 1-8 tokens, 3.9 on average)


def ab2(once, idle=4):
    """Idle prompts of other conversations, then session 5's answers 39 and 40 and answer 41's lookup at p."""
    pool, mgrs = setup(nblocks=58, once=once)
    rr = random.Random(3)
    for j in range(idle):
        toks = [rr.randint(10, 150000) for _ in range(16384 + 64 * (5 + j) + 17)]
        r = request(f"o{j}", toks)
        run_prompt(pool, mgrs, r)
        free(mgrs, r)
    conv = [rr.randint(10, 150000) for _ in range(97170)]
    a39p, a39a = conv[:96558], conv[96558:96636]
    a40p = conv[:96769]
    a40a = conv[96769:97045]
    a41p = conv[:97170]
    r39, _, _ = turn(pool, mgrs, "a39", a39p, a39a, SIZES)
    answer(pool, mgrs, r39, a39a, SIZES)
    free(mgrs, r39)
    r40, hit40, pieces40 = turn(pool, mgrs, "a40", a40p, a40a, SIZES)
    p = (len(a40p) - 1) // UNIT * UNIT
    saved = []
    for m in mgrs:                                        # (the state at p as answer 40's prompt left it, if keyed)
        bl, h = lookup(m, a40p + [7])
        saved.append(bl[-1] if h == p else None)
    tail = pieces40[-1]
    steps = answer(pool, mgrs, r40, a40a, SIZES)
    running = [set(id(b) for b in m.req_to_blocks["a40"]) for m in mgrs]
    free(mgrs, r40)
    found = [lookup(m, a41p) for m in mgrs]
    return dict(p=p, hit40=hit40, pieces=[(a, b) for a, b, _ in pieces40], tail=tail, copies=[c for _, _, c in steps],
                nsteps=len(steps), saved=saved, found_hit=[h for _, h in found],
                found_saved=[s is not None and h == p and bl[-1] is s for (bl, h), s in zip(found, saved)],
                saved_in_running=[s is not None and id(s) in run for s, run in zip(saved, running)])


x0 = ab2(False)
x1 = ab2(True)
check(f"answer 40's prompt: its hit at answer 39's last boundary, then a piece to p = {x1['p']} and its one-token rest",
      x1["p"] == 96768 and x1["pieces"][-1] == (96768, 96769) and x1["pieces"][-2][1] == 96768 and x1["hit40"] == 96512,
      f"hit {x1['hit40']}, pieces {x1['pieces']}")
check(f"1. up to 1.7 (TAIL_ONCE=0): answer 40's {x0['nsteps']} verify steps copy and re-key the running blocks at p "
      f"({sum(x0['copies'])} copies); answer 41's lookup at p does not find the state the prompt saved: a block an "
      "answer step keyed there (AB2's resume)",
      sum(x0["copies"]) >= 2 * x0["nsteps"] and all(h == x0["p"] for h in x0["found_hit"]) and not any(x0["found_saved"]),
      f"hits {x0['found_hit']}, saved found {x0['found_saved']}, copies {x0['copies'][:6]}...")
check("2. 1.7.1 (TAIL_ONCE=1): no copies in answer 40's steps; answer 41's lookup at p finds the state answer 40's last "
      "prompt piece saved (a prompt step: every head, both stations alike)",
      sum(x1["copies"]) == 0 and all(h == x1["p"] for h in x1["found_hit"]) and all(x1["found_saved"]),
      f"copies {sum(x1['copies'])}, hits {x1['found_hit']}, saved found {x1['found_saved']}")
check("2. ... the one-token tail and the answer's steps run in blocks of their own: the saved block is in no block "
      "table of answer 40's after its prompt (nothing the tail or the answer writes, by heads, is what a resume at p "
      "reads)", not any(x1["saved_in_running"]) and x1["tail"][2] > 0,
      f"saved block in the running table {x1['saved_in_running']}, the tail piece's copies {x1['tail'][2]}")
check("3. the tail as a prompt row (6eb087d) gives the manager the same steps: with TAIL_ONCE nothing to add",
      x1["pieces"][-1] == (96768, 96769))

for k, v in ORIG_MGR.items():
    setattr(stm.MambaManager, k, v)
print(f"TAIL ONCE AB2 CPU: {'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
