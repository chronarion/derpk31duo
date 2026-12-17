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
# K31_DRAFTS_PLAIN (the copy build's plan B): one conversation without a tool result drafts at most PLAIN
from k31_engine import toolmark  # noqa: E402
drafts.PLAIN = 4
t7 = drafts.table("7,3,4,3,2,2,2,2")
ag, ch = req(7), req(7)
ag.request_id, ag.prompt_token_ids = "a", [1, 2] + list(toolmark.MARK) + [5]
ch.request_id, ch.prompt_token_ids = "c", [1, 2, 3]
check("K31_DRAFTS_PLAIN: one agent conversation keeps the table's 7", drafts.trim([ag], t7) == 7 and counts([ag]) == [7])
check("K31_DRAFTS_PLAIN: one chat conversation drafts 4", drafts.trim([ch], t7) == 4 and counts([ch]) == [4])
two = [req(7), req(7)]
for r_, i in zip(two, "xy"):
    r_.request_id, r_.prompt_token_ids = i, [1]
check("K31_DRAFTS_PLAIN: two conversations take the table's count for two", drafts.trim(two, t7) == 3)
flags._over["K31_DRAFTS_BY"] = "7,3,4,3,2,2,2,2"
s = m.Scheduler()
ch2 = req(7)
ch2.request_id, ch2.prompt_token_ids = "c2", [9, 9, 9]
s.running, s.dynamic_sd_lookup, s.num_spec_tokens = [ch2], [0, 7, 7, 7], 7
got = s.schedule()
check(f"K31_DRAFTS_PLAIN: the scheduler's lookup for one chat conversation is 4, the table's for more ({got})",
      got == ([4], [0, 4, 3, 4]))
ag2 = req(7)
ag2.request_id, ag2.prompt_token_ids = "a2", list(toolmark.MARK)
s = m.Scheduler()
s.running, s.dynamic_sd_lookup, s.num_spec_tokens = [ag2], [0, 7, 7, 7], 7
check("K31_DRAFTS_PLAIN: ... and 7 for one agent conversation", s.schedule() == ([7], [0, 7, 3, 4]))
# K31_DRAFTS_SEG (the copy build's segment rows): one agent conversation drafts PLAIN while it reasons (K3.1's think block
# opened by the generation prompt, not yet closed in its answer), the table's count after it
drafts.SEG = True
OPEN, CLOSE = list(drafts.THINK_OPEN), list(drafts.THINK_CLOSE)


def agent_req(rid, out, think=True, d=7):
    r_ = req(d)
    r_.request_id = rid
    r_.prompt_token_ids = [1, 2] + list(toolmark.MARK) + [5, 163587, 2778] + (OPEN if think else [9])
    r_.output_token_ids = list(out)
    return r_


r1 = agent_req("s1", [11, 12, 13])
check("K31_DRAFTS_SEG: an agent answer still reasoning drafts 4", drafts.reasoning(r1) and drafts.trim([r1], t7) == 4)
r2 = agent_req("s2", [11, 12] + CLOSE + [163587, 12092, 163589, 40])
check("... once its think block closed, the table's 7", not drafts.reasoning(r2) and drafts.trim([r2], t7) == 7)
r3 = agent_req("s3", [11, 12, 13], think=False)
check("... an answer whose prompt opened no think block (thinking off) is not reasoning: 7",
      not drafts.reasoning(r3) and drafts.trim([r3], t7) == 7)
r4 = agent_req("s4", [11, 12])
seen = [drafts.reasoning(r4)]
r4.output_token_ids += [13, CLOSE[0]]                     # (the closing marker split between two of the scheduler's steps)
seen.append(drafts.reasoning(r4))
r4.output_token_ids += CLOSE[1:] + [14]
seen.append(drafts.reasoning(r4))
r4.output_token_ids += [15, 16]
seen.append(drafts.reasoning(r4))
check(f"... a closing marker split between steps is found once whole, and the state kept after it ({seen})",
      seen == [True, True, False, False] and r4._k31_reason[0] == len(r4.output_token_ids))
r5 = agent_req("s5", [11] + CLOSE + [12] + OPEN + [13])
check("... the last marker decides (a block opened again: reasoning)", drafts.reasoning(r5))
c5 = req(7)
c5.request_id, c5.prompt_token_ids, c5.output_token_ids = "c5", [1, 2] + OPEN, [11] + CLOSE
check("... a chat request drafts 4 in any segment", drafts.trim([c5], t7) == 4)
two = [agent_req("s6", [11]), agent_req("s7", [11])]
check("... two conversations take the table's count for two", drafts.trim(two, t7) == 3)
flags._over["K31_DRAFTS_SEG"] = "0"
r8 = agent_req("s8", [11, 12])
check("... the runtime flag K31_DRAFTS_SEG=0: plan B's rule (an agent request keeps 7 while reasoning)",
      drafts.trim([r8], t7) == 7)
flags._over.clear()
flags._over["K31_DRAFTS_PLAIN"] = "0"
c9 = req(7)
c9.request_id, c9.prompt_token_ids = "c9", [3, 3]
r9 = agent_req("s9", [11, 12])
check("... the runtime flag K31_DRAFTS_PLAIN=0 lifts the cap (the 8-row closeness check): chat and reasoning at 7",
      drafts.trim([c9], t7) == 7 and drafts.trim([r9], t7) == 7)
flags._over.clear()
flags._over["K31_DRAFTS_BY"] = "7,3,4,3,2,2,2,2"
s = m.Scheduler()
r10 = agent_req("s10", [11, 12])
s.running, s.dynamic_sd_lookup, s.num_spec_tokens = [r10], [0, 7, 7, 7], 7
got1 = s.schedule()
r10.output_token_ids += CLOSE + [20]
s.running = [r10]
got2 = s.schedule()
check(f"... the scheduler: 4 while reasoning, 7 once the block closed ({got1}, {got2})",
      got1 == ([4], [0, 4, 3, 4]) and got2[1] == [0, 7, 3, 4])
pre = req(0, prefill=True)
pre.request_id, pre.prompt_token_ids = "p1", [1, 2] + OPEN
s = m.Scheduler()
s.running, s.dynamic_sd_lookup, s.num_spec_tokens = [pre], [0, 7, 7, 7], 7
got = s.schedule()
check(f"... a step of a prompt alone: its answer's first drafts are PLAIN's, not the table's 7 ({got})",
      got == ([0], [0, 4, 3, 4]))
s = m.Scheduler()
s.running, s.dynamic_sd_lookup, s.num_spec_tokens = [], [0, 7, 7, 7], 7
check("... and with nothing running", s.schedule() == ([], [0, 4, 3, 4]))
flags._over["K31_DRAFTS_BY"] = "4,3,4,3,2,2,2,2"
s = m.Scheduler()
r11 = agent_req("s11", [11] + CLOSE + [12])
s.running, s.dynamic_sd_lookup, s.num_spec_tokens = [r11], [0, 7, 7, 7], 7
check("... the off arm's table (4 at one conversation): 4 for an agent request outside reasoning too",
      s.schedule() == ([4], [0, 4, 3, 4]))
flags._over.clear()
drafts.PLAIN = 0
drafts.SEG = False
check("PLAIN and SEG unset (today): the table alone", drafts.trim([agent_req("s12", [11])], t7) == 7 and
      drafts.trim([req(7)], t7) == 7)

print("DRAFTS: " + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
