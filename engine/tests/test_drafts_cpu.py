"""K31_DRAFTS_BY (k31_engine/drafts.py) without vLLM: the table, one count of drafts for all conversations of a step, and
what the wrapped scheduler sees.   python3 engine/tests/test_drafts_cpu.py     ("DRAFTS: ALL PASS")"""
import os
import sys
import types

os.environ["K31_DRAFTS_BY"] = "4,3,1"
os.environ["K31_FLAGS_FILE"] = "/nonexistent"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import drafts, flags  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def req(drafts_, prefill=False):
    return types.SimpleNamespace(spec_token_ids=[-1] * drafts_, is_prefill_chunk=prefill)


def counts(rs):
    return [len(r.spec_token_ids) for r in rs]


t = drafts.table("4,3,1")
check("the table: 1, 2, 3 conversations, and the last count for more", [drafts.count(t, n) for n in (0, 1, 2, 3, 4, 9)] ==
      [4, 4, 3, 1, 1, 1])
for bad in ("", "0", "3,x", "2,-1"):
    try:
        drafts.table(bad)
        check(f"'{bad}' refused", False)
    except ValueError:
        check(f"'{bad}' refused", True)
rs = [req(4), req(4)]
check("two conversations: three drafts each", drafts.trim(rs, t) == 3 and counts(rs) == [3, 3])
rs = [req(4), req(2), req(4)]
check("three: one each, whatever they had", drafts.trim(rs, t) == 1 and counts(rs) == [1, 1, 1])
rs = [req(3), req(1)]
check("the least any of them has", drafts.trim(rs, t) == 1 and counts(rs) == [1, 1])
rs = [req(4), req(0), req(4)]
check("one without drafts stays so; the others as three conversations", drafts.trim(rs, t) == 1 and counts(rs) == [1, 0, 1])
rs = [req(4), req(0, prefill=True), req(0, prefill=True)]
check("prompts being read do not count", drafts.trim(rs, t) == 4 and counts(rs) == [4, 0, 0])
check("no conversation has drafts", drafts.trim([req(0), req(0)], t) is None)
t8 = drafts.table("4,3,4,3,2,2,2,2")
rs = [req(4), req(4), req(4)]
rs[2].num_output_placeholders, rs[2].num_computed_tokens, rs[2].num_prompt_tokens, rs[2].max_tokens = 5, 1153, 1000, 150
check("a request whose step in flight reaches max_tokens (vLLM leaves it out) does not count: two conversations, "
      "three drafts", drafts.skipped(rs[2]) and drafts.trim(rs, t8) == 3 and counts(rs)[:2] == [3, 3])
rs[2].max_tokens = 400
check("... one that does not reach it yet counts: three conversations, four drafts",
      not drafts.skipped(rs[2]) and drafts.trim([req(4), req(4), rs[2]], t8) == 4)


class Scheduler:
    def __init__(self):
        self.dynamic_sd_lookup = [0, 4, 4, 4, 4]
        self.num_spec_tokens = 4
        self.running = [req(4), req(4), req(4)]

    def schedule(self):
        return counts(self.running), list(self.dynamic_sd_lookup)


m = types.SimpleNamespace(Scheduler=Scheduler)
drafts.patch(m)
drafts.patch(m)                                                                          # (twice: once)
s = m.Scheduler()
check("the scheduler: trimmed first, and vLLM's own lookup by the table", s.schedule() == ([1, 1, 1], [0, 4, 3, 1, 1]))
flags._over["K31_DRAFTS_BY"] = "4"                                                       # (the runtime flag)
s = m.Scheduler()
check("the runtime flag", s.schedule() == ([4, 4, 4], [0, 4, 4, 4, 4]))
flags._over["K31_DRAFTS_BY"] = "nonsense"
s = m.Scheduler()
check("a wrong flag keeps the last table", s.schedule() == ([4, 4, 4], [0, 4, 4, 4, 4]))
# the attention's repeating top-k is compiled for the shapes the table can make (dsa_fused.up_shapes)
from k31_engine import dsa_fused  # noqa: E402
os.environ["K31_DRAFTS_BY"] = "4,3,2,1,1,1,1,1"
sh = set(dsa_fused.up_shapes(8, 4))
check(f"top-k shapes of a table: {sorted(sh)}", sh == {(5, 5), (4, 4), (3, 3), (2, 2), (8, 4), (6, 3), (4, 2), (9, 3), (6, 2), (8, 2),
                                                      (10, 2), (12, 2), (14, 2), (16, 2)})
os.environ["K31_DRAFTS_FREE"] = "1"
check("every count with any number of conversations", {(n * q, q) for n in range(1, 9) for q in range(1, 6)} ==
      set(dsa_fused.up_shapes(8, 4)))
del os.environ["K31_DRAFTS_BY"], os.environ["K31_DRAFTS_FREE"]
check("without a table", set(dsa_fused.up_shapes(4, 4)) == {(n * q, q) for n in range(1, 5) for q in (1, 5)})

# the decode steps of a table, and vLLM's decode graphs made from them (pgraphs.decode_graphs)
t = drafts.table("4,3,4,3,1,1,1,1")
st = drafts.steps(t, 8, 4)
check(f"the steps of 4,3,4,3,1,1,1,1: {st}", st == [(1, 2), (1, 3), (1, 4), (1, 5), (2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4),
                                                   (3, 5), (4, 2), (4, 3), (4, 4), (5, 2), (6, 2), (7, 2), (8, 2)])
from dataclasses import dataclass  # noqa: E402

from k31_engine import pgraphs  # noqa: E402


@dataclass(frozen=True)
class Desc:
    cg_mode: str
    num_tokens: int
    num_reqs: int = None
    uniform_token_count: int = None
    max_query_len: int = None
    num_active_loras: int = 0
    num_ubatches: int = 1


man = types.SimpleNamespace()
man._capture_descs = {"full": [Desc("full", 40, 8, 5), Desc("full", 15, 5, 3)], "pw": [Desc("pw", 15)]}
man._candidates = {(i, 0): [Desc("full", 15, 5, 3), Desc("pw", 15)] for i in range(11, 16)}
pgraphs.decode_graphs(man, "full", st)
full = man._capture_descs["full"]
check("one graph for every step, the longest first", sorted((d.num_reqs, d.uniform_token_count) for d in full) == st and
      [d.num_tokens for d in full] == sorted((n * q for n, q in st), reverse=True) and len(man._capture_descs["pw"]) == 1)
by = lambda n: [(d.cg_mode, d.num_tokens, d.uniform_token_count) for d in man._candidates.get((n, 0), [])]      # noqa: E731
check("a step takes the graph of its own rows", by(14) == [("full", 14, 2), ("pw", 15, None)] and by(13) == [("pw", 15, None)] and
      sorted(x[2] for x in by(8)) == [2, 4] and by(40) == [])

# a decode-only step in the lockstep never takes vLLM's top-k (dsa_fused._any_call)
import torch  # noqa: E402
runs = []


class Fused:
    page = 64

    def run(self, q, w, dm, table, page, rows, per):
        runs.append((tuple(q.shape), tuple(w.shape), dm.seq_lens.tolist(), table.tolist(), rows, per, q.dtype == dsa_fused._FP8_DTYPE))


w = types.SimpleNamespace(_k31_up=Fused())
dsa_fused._UP["any"] = (8, 40)
dsa_fused._in_capture = lambda: False
q15 = torch.zeros((15, 32, 128), dtype=torch.uint8).view(dsa_fused._FP8_DTYPE)
w15 = torch.zeros((15, 32), dtype=torch.bfloat16)


def step(T, R, n, table, uniform=True, prefills=0):
    meta = types.SimpleNamespace(num_decode_tokens=R, num_decodes=n, num_prefills=prefills, decode=types.SimpleNamespace(
        seq_lens=torch.arange(100, 100 + R, dtype=torch.int32), block_table=table, decode_is_uniform=uniform))
    runs.clear()
    return dsa_fused._any_call(w, meta, T, q15[:T], w15[:T]), list(runs)


per_row = torch.arange(14 * 3, dtype=torch.int32).view(14, 3)
took, r = step(15, 14, 7, per_row)
check("a padded step (14 rows in a graph of 15): its rows one by one, in the kernel of 40", took and len(r) == 1 and
      r[0][0] == (40, 32, 128) and r[0][1] == (40, 32) and r[0][2] == list(range(100, 114)) and r[0][3] == per_row.tolist() and
      r[0][4:] == (40, 1, True))
per_req = torch.arange(7 * 3, dtype=torch.int32).view(7, 3)
took, r = step(15, 14, 7, per_req)
check("a block table with a row per request", took and r[0][3] == per_req.repeat_interleave(2, 0).tolist())
took, r = step(5, 5, 2, per_row[:5], uniform=False)
check("requests of different lengths", took and r[0][4:6] == (8, 1) and r[0][0] == (8, 32, 128))
check("a table that fits neither, or prompt rows: not taken", not step(5, 5, 2, per_req[:2], uniform=False)[0] and
      not step(5, 5, 1, per_row[:5], prefills=1)[0])
print("DRAFTS: " + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
