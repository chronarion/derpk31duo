"""K31_PROMPT_TAIL=split and K31_PROMPT_JOIN=N (k31_engine/sched.py: the end of a prompt) against vLLM's own split rule,
no GPU. Runs in the vLLM image, as tests/test_sched_cap.py does: the wrapper around the real
Scheduler._mamba_block_aligned_split, called with a stand-in scheduler that holds only the fields the rule reads
(16,384-token hybrid blocks, 64-token prefix unit). Checked:
  1. the tail: a prompt whose last forward would have 33-64 rows reads them as two steps of ceil(r / 2) and floor(r / 2)
     rows after its last 64-token boundary; 32 rows or fewer as before; the switch off, one step;
  2. the join (base 8,192, join 4,096, so a budget of 12,288): the rest of a block after an 8,192-row piece read with it
     when it is 4,096 rows or fewer (window H2 / Q2 / J2's prompts), never across a block boundary, never past the
     prompt's last 64-token boundary; every other piece keeps 8,192 rows; after a prefix hit as well;
  3. beside answers (the admission lowers the step's limit to 4,096 rows): no piece over 4,096, nothing joined;
  4. random prompts and hits against an independent model of the rule with both switches;
  5. the settings and the patch (with the first-chunk cap on top).
  python3 tests/test_sched_shape_cpu.py
"""
import os
import random
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for _k in ("K31_PROMPT_TAIL", "K31_PROMPT_JOIN", "K31_PROMPT_FIRST_CHUNK"):
    os.environ.pop(_k, None)
try:
    from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
except Exception as ex:                                  # noqa: BLE001
    print(f"SKIP test_sched_shape_cpu: vLLM's scheduler cannot be imported here ({type(ex).__name__}: {ex})")
    sys.exit(0)
from k31_engine import sched  # noqa: E402

ORIG = Scheduler._mamba_block_aligned_split
BLOCK, UNIT, BASE, JOIN = 16384, 64, 8192, 4096
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def scheduler(biggest, unit=UNIT, block=BLOCK):
    return types.SimpleNamespace(
        cache_config=types.SimpleNamespace(block_size=block), hash_block_size=unit, block_size=block,
        mamba_partial_cache_hit=True, use_eagle_block_drop=False, num_hash_lookahead_tokens=0,
        mamba_has_prefill_checkpoint_blocks=True, mamba_prefill_checkpoint_alignment=16,
        max_num_scheduled_tokens=biggest, mamba_shared_prefix_checkpoint=False,
        scheduler_config=types.SimpleNamespace(long_prefill_token_threshold=0))


def read(split, n, hit=0, biggest=BASE + JOIN, rows=None, unit=UNIT):
    """The pieces of a prompt of n tokens after a prefix hit, as the scheduler offers them: each step the rest of the
    prompt up to the step's limit (rows: a limit per step, cycled, as the admission sets it; else `biggest`)."""
    s = scheduler(biggest, unit)
    req = types.SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=n, num_tokens=n, shared_prefix_boundary=0,
                                request_id="r")
    out, start, k = [], hit, 0
    while start < n:
        s.max_num_scheduled_tokens = rows[k % len(rows)] if rows else biggest
        offer = min(n - start, s.max_num_scheduled_tokens)
        got = split(s, req, offer, hit, 0) if req.num_computed_tokens == 0 else split(s, req, offer)
        if not 0 < got <= offer:
            raise AssertionError(f"n {n} hit {hit}: a piece of {got} rows offered {offer} at {start}")
        out.append(got)
        start += got
        req.num_computed_tokens = start
        k += 1
        if k > 10000:
            raise AssertionError("no end")
    return out


def model(n, hit, tail, join, base=BASE, unit=UNIT, block=BLOCK):
    """An independent model: a piece ends at the earliest of its budget, the next block boundary, the prompt's last
    64-token boundary and the prompt's end; with the join the budget is base + join and a piece longer than base is
    kept only when it ends at one of those stops before the budget and is at most base + join rows (else base rows);
    with the tail a last 33-64 rows go as ceil(r / 2) first."""
    p = (n - 1) // unit * unit
    lc = (n - 1) // block * block                         # (vLLM's last block-aligned checkpoint position)
    budget = base + join if join else base
    out, s = [], hit
    while s < n:
        left = n - s
        if tail and 33 <= left <= 64:
            out.append((left + 1) // 2)
            s += out[-1]
            continue

        def piece(b):
            end = min(s + b, n)
            stops = [x for x in ((s // block + 1) * block, p, lc) if s < x < end]
            return min(stops + [end]) - s
        w = piece(min(budget, left))
        if join and w > base and not (w < min(budget, left) and w <= base + join):
            w = piece(min(base, left))
        out.append(w)
        s += w
    return out


wrap_tj = sched.shape_wrap(ORIG, True, JOIN, BASE)
wrap_t = sched.shape_wrap(ORIG, True, 0, BASE)
wrap_j = sched.shape_wrap(ORIG, False, JOIN, BASE)

# 1. the tail
a = read(wrap_t, 27365, biggest=BASE)
b = read(ORIG, 27365, biggest=BASE)
c = read(wrap_t, 34932, biggest=BASE)
d = read(wrap_t, 23518, biggest=BASE)
e = read(wrap_t, 32768, biggest=BASE)
check("1. a 37-row last forward as 19 + 18 rows (27,365 tokens); the switch off, one of 37",
      a == [8192, 8192, 8192, 2752, 19, 18] and b == [8192, 8192, 8192, 2752, 37], f"({a} / {b})")
check("1. 52 rows as 26 + 26 (34,932 tokens); 30 rows as before (23,518); 64 rows as 32 + 32 (32,768)",
      c[-2:] == [26, 26] and d[-1] == 30 and e[-2:] == [32, 32] and sum(c) == 34932 and sum(e) == 32768,
      f"({c} / {d} / {e})")

# 2. the join
cases = {27365: [8192, 8192, 10944, 37], 34932: [8192, 8192, 8192, 8192, 2112, 52], 25588: [8192, 8192, 9152, 52],
         42846: [8192] * 4 + [10048, 30], 107655: [8192] * 12 + [9344, 7], 23518: [8192, 8192, 7104, 30]}
got = {n: read(wrap_j, n) for n in cases}
check("2. the rest of a block of 4,096 rows or fewer joined to its 8,192-row piece (H2 / Q2 / J2's prompts); not "
      "across a block boundary (34,932); a short block alone (23,518)", got == cases,
      f"({ {n: g for n, g in got.items() if g != cases[n]} })")
both = read(wrap_tj, 27365)
check("2. with the tail as well: 8,192, 8,192, 10,944, 19, 18", both == [8192, 8192, 10944, 19, 18], f"({both})")
h = read(wrap_j, 27365, hit=5056)
check("2. after a prefix hit of 5,056 tokens: 11,328 rows to the block boundary in one piece, then 10,944 joined",
      h == [11328, 10944, 37], f"({h})")

# 3. beside answers
w4 = read(wrap_tj, 107655, rows=[4096])
w5 = read(wrap_tj, 27365, rows=[BASE + JOIN, 4096])
check("3. pieces that others wait for (4,096-row steps): none over 4,096", max(w4) <= 4096 and sum(w4) == 107655,
      f"({w4[:6]}...)")
check("3. alternating steps: a joined piece only in a step with the whole budget", max(w5) <= BASE + JOIN and
      all(x <= 4096 for i, x in enumerate(w5) if i % 2 == 1), f"({w5})")

# 4. random prompts and hits against the model
rng = random.Random(64)
bad, n_cases = [], 0
for tail, join in ((True, JOIN), (False, JOIN), (True, 0), (True, 2048)):
    split = sched.shape_wrap(ORIG, tail, join, BASE)
    for _ in range(400):
        n = rng.choice([rng.randint(1, 900), rng.randint(900, 40000), rng.randint(40000, 260000)])
        hit = rng.choice([0, 0, rng.randrange(0, n, UNIT) if n > UNIT else 0])
        hit = min(hit, (n - 1) // UNIT * UNIT)
        g, m = read(split, n, hit, biggest=BASE + join if join else BASE), model(n, hit, tail, join)
        n_cases += 1
        if g != m:
            bad.append(f"n {n} hit {hit} tail {tail} join {join}: {g[-5:]} want {m[-5:]}")
check(f"4. pieces equal an independent model of the rule with the switches ({n_cases} prompts)", not bad,
      f"({len(bad)} differ: {'; '.join(bad[:3])})" if bad else "")

# 5. the settings and the patch (both stations read the same environment: K31_* settings are compared at start)
ok_set = (sched.shape_settings({}) == (False, 0, BASE)
          and sched.shape_settings({"K31_PROMPT_TAIL": "split", "K31_PROMPT_JOIN": "4096"}) == (True, JOIN, BASE)
          and sched.shape_settings({"K31_PROMPT_TAIL": "1"}) == (False, 0, BASE))
logged = []
sched._LOG = lambda m: logged.append(m)
mod = types.SimpleNamespace(Scheduler=type("Scheduler", (), {"_mamba_block_aligned_split": ORIG}))
sched.patch(mod)
untouched = mod.Scheduler._mamba_block_aligned_split is ORIG
os.environ.update({"K31_PROMPT_TAIL": "split", "K31_PROMPT_JOIN": "4096"})
sched.patch(mod)
once = mod.Scheduler._mamba_block_aligned_split
sched.patch(mod)
same = mod.Scheduler._mamba_block_aligned_split is once
os.environ["K31_PROMPT_FIRST_CHUNK"] = "4096"                 # the first-chunk cap goes on top of the shape
mod2 = types.SimpleNamespace(Scheduler=type("Scheduler", (), {"_mamba_block_aligned_split": ORIG}))
sched.patch(mod2)
stacked = read(lambda s, *a: mod2.Scheduler._mamba_block_aligned_split(s, *a), 27365)
for _k in ("K31_PROMPT_TAIL", "K31_PROMPT_JOIN", "K31_PROMPT_FIRST_CHUNK"):
    os.environ.pop(_k, None)
check("5. settings: off unless K31_PROMPT_TAIL=split / K31_PROMPT_JOIN > 0; patch: nothing without them, one wrapper "
      "with them (said once); with K31_PROMPT_FIRST_CHUNK=4096 as well, the first piece capped and the rest shaped",
      ok_set and untouched and once is not ORIG and same and len([m for m in logged if "end of a prompt" in m]) == 2
      and stacked == [4096, 8192, 4096, 10944, 19, 18],
      f"({ok_set} {untouched} {same} {len(logged)} lines; {stacked})")

print("SCHED SHAPE: ALL PASS" if not fails else f"SCHED SHAPE: {len(fails)} FAILED")
sys.exit(1 if fails else 0)
