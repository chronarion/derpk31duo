"""K31_PROMPT_PIECE=16384 (engine/profiles/duo.env): vLLM's own chunk rule with prompt pieces of one hybrid block, no GPU.

Runs in the vLLM image, as tests/test_sched_cap.py does: the real Scheduler._mamba_block_aligned_split, called with a
stand-in scheduler that holds only the fields the rule reads (16,384-token hybrid blocks, 64-token prefix unit). With
--max-num-batched-tokens 16384 the largest piece is a whole block, so the rule cuts every piece but a prompt's last at a
block boundary; the duo's admission (k31_engine/lsadmit.py) lowers max_num_scheduled_tokens to K31_LS_PROMPT_ROWS (4,096)
for a piece that other conversations wait for, and the rule then lets that piece end inside a block. Checked:
  1. prompts from row 0 and after a prefix hit: whole blocks, the first piece up to the next boundary, the last at the
     prompt's last 64-token boundary (and the 1.4 setting, 8,192, as before);
  2. pieces that conversations wait for (4,096 rows) between whole-block ones: never a piece of no rows, every whole
     piece back on a block boundary;
  3. a step that also holds decode rows (16,384 less them for the prompt): no rows for a prompt that starts on a block
     boundary (the release's admission never mixes them: a prompt step holds prompt rows only);
  4. random prompts and hits against an independent model of the rule.
  python3 tests/test_piece16k_cpu.py
"""
import os
import random
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

try:
    from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
except Exception as ex:                                  # noqa: BLE001
    print(f"SKIP test_piece16k_cpu: vLLM's scheduler cannot be imported here ({type(ex).__name__}: {ex})")
    sys.exit(0)

SPLIT = Scheduler._mamba_block_aligned_split
BLOCK, UNIT = 16384, 64
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def scheduler(biggest=16384, unit=UNIT, block=BLOCK):
    return types.SimpleNamespace(
        cache_config=types.SimpleNamespace(block_size=block), hash_block_size=unit, block_size=block,
        mamba_partial_cache_hit=True, use_eagle_block_drop=False, num_hash_lookahead_tokens=0,
        mamba_has_prefill_checkpoint_blocks=True, mamba_prefill_checkpoint_alignment=16,
        max_num_scheduled_tokens=biggest, mamba_shared_prefix_checkpoint=False,
        scheduler_config=types.SimpleNamespace(long_prefill_token_threshold=0))


def request(n, rid="r"):
    return types.SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=n, num_tokens=n, shared_prefix_boundary=0,
                                 request_id=rid)


def read(n, hit=0, rows=None, biggest=16384, unit=UNIT):
    """The pieces [(start, rows)] of a prompt of n tokens after a prefix hit of `hit` tokens. rows: a list of
    max_num_scheduled_tokens per step, cycled (what lsadmit sets: 4,096 for a piece that others wait for), else
    `biggest` every step. The first call is the waiting request's (it carries the hit)."""
    s = scheduler(biggest, unit)
    req = request(n)
    out, start, k = [], hit, 0
    while start < n:
        s.max_num_scheduled_tokens = rows[k % len(rows)] if rows else biggest
        offer = min(n - start, s.max_num_scheduled_tokens)
        got = SPLIT(s, req, offer, hit, 0) if req.num_computed_tokens == 0 else SPLIT(s, req, offer)
        if not 0 < got <= offer:
            raise AssertionError(f"n {n} hit {hit}: a piece of {got} rows offered {offer} at {start}")
        out.append((start, got))
        start += got
        req.num_computed_tokens = start
        k += 1
        if k > 10000:
            raise AssertionError("no end")
    return out


def sizes(pieces):
    return [p[1] for p in pieces]


def model(n, hit, biggest=16384, unit=UNIT, block=BLOCK):
    """An independent model: a piece ends at the earliest of the largest piece, the next block boundary and the
    prompt's last hash boundary."""
    tail = (n - 1) // unit * unit
    out, start = [], hit
    while start < n:
        end = min(start + biggest, n)
        for stop in ((start // block + 1) * block, tail):
            if start < stop < end:
                end = stop
        out.append(end - start)
        start = end
    return out


# 1. whole blocks
a = sizes(read(100000))
b = sizes(read(100000, hit=5056))
c = sizes(read(40000, biggest=8192))
d = sizes(read(40000))
check("a 100,000-token prompt in pieces of one block: 6 x 16,384, then 1,664 to the last 64-token boundary and 32",
      a == [16384] * 6 + [1664, 32], f"({a})")
check("after a 5,056-token prefix hit: 11,328 rows to the block boundary, then whole blocks",
      b == [11328] + [16384] * 5 + [1664, 32], f"({b})")
check("a 40,000-token prompt: 1.4's 8,192-row pieces as before; 16,384-row pieces take 3 forwards and the tail, not 5",
      c == [8192] * 4 + [7168, 64] and d == [16384, 16384, 7168, 64], f"({c} / {d})")
ends = [p[0] + p[1] for p in read(100000, hit=5056)][:-2]
check("every piece but the last two ends on a block boundary", all(e % BLOCK == 0 for e in ends), f"({ends})")

# 2. pieces that other conversations wait for (lsadmit: max_num_scheduled_tokens 4,096 for that step)
w1 = read(100000, rows=[16384, 4096, 4096, 16384])
w2 = read(100000, hit=5056, rows=[4096, 16384])
ok1 = all(r == 4096 or (s + r) % BLOCK == 0 or s + r >= 100000 - 64 for s, r in w1)
check("4,096-row pieces beside answers end inside a block; the whole pieces between them still end on boundaries",
      ok1 and sizes(w1)[:6] == [16384, 4096, 4096, 8192, 16384, 4096], f"({sizes(w1)[:8]})")
check("the same after a prefix hit, starting with a waited-for piece", sizes(w2)[:4] == [4096, 7232, 4096, 12288],
      f"({sizes(w2)[:6]})")

# 3. a step that also holds decode rows: the prompt on a block boundary gets nothing (its piece cannot reach the next)
s = scheduler()
req = request(100000)
req.num_computed_tokens = 16384
mixed = SPLIT(s, req, 16384 - 40)
whole = SPLIT(s, req, 16384)
s8 = scheduler(8192)
mixed8 = SPLIT(s8, req, 8192 - 40)
check("a step of 40 decode rows and a prompt on a block boundary: no prompt rows at 16,384 (8,152 at 8,192, as 1.4)",
      mixed == 0 and whole == 16384 and mixed8 == 8152, f"({mixed} / {whole} / {mixed8})")

# 4. random prompts and hits against the model
rng = random.Random(16384)
bad, n_cases = [], 0
for unit in (64, 16):
    for _ in range(600):
        n = rng.choice([rng.randint(1, 600), rng.randint(600, 20000), rng.randint(20000, 300000)])
        hit = rng.choice([0, 0, rng.randrange(0, n, unit) if n > unit else 0])
        hit = min(hit, (n - 1) // unit * unit)
        got, want = sizes(read(n, hit, unit=unit)), model(n, hit, unit=unit)
        n_cases += 1
        if got != want:
            bad.append(f"n {n} hit {hit} unit {unit}: {got[:6]} want {want[:6]}")
check(f"piece sizes equal an independent model of the rule ({n_cases} prompts)", not bad,
      f"({len(bad)} differ: {'; '.join(bad[:3])})" if bad else "")

print("PIECE16K: ALL PASS" if not fails else f"PIECE16K: {len(fails)} FAILED")
sys.exit(1 if fails else 0)
