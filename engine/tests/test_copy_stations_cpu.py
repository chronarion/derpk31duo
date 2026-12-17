"""The copy build's decisions on two stations of the lockstep (window AB2's question, 12-16), no GPU: two schedulers with
drafts.py's patch and two token tables fed the same tokens at the same steps (an agent answer through K3.1's think block,
a chat answer, each answer's first step) take the same rows (4 or 7 drafts: K31_DRAFTS_PLAIN / K31_DRAFTS_SEG) and the same
copy drafts (copydraft.py's kernels, in Triton's interpreter) at every step; fed one step apart (as if one station read
its outputs a step later) they part at the think block's end, so the lockstep's checks would catch such a parting at that
decode step. (Window AB2's parting was not this: the prefix cache's state at a prompt's last 64-token boundary, fixed by
1.7.1's K31_KDA_TAIL_ONCE; tests/test_tail_once_ab2_cpu.py.)
  python3 tests/test_copy_stations_cpu.py      ("COPY STATIONS CPU: ALL PASS")"""
import os
import sys
import types

os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["K31_FLAGS_FILE"] = "/nonexistent"
os.environ["K31_DRAFTS_BY"] = "7,3,4,3,2,2,2,2"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from k31_engine import copydraft as CD  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


from k31_engine import drafts, flags, toolmark  # noqa: E402

drafts.PLAIN, drafts.SEG = 4, True
OPEN, CLOSE = list(drafts.THINK_OPEN), list(drafts.THINK_CLOSE)
rng = np.random.default_rng(5)
seg = [int(x) for x in rng.integers(1000, 9000, 40)]
prompt_agent = [3, 4] + list(toolmark.MARK) + seg + [7, 7] + OPEN
answer_agent = [int(x) for x in rng.integers(1000, 9000, 30)] + CLOSE + seg[:30] + [int(x) for x in rng.integers(1000, 9000, 20)]
prompt_chat = [3, 5, 9] + OPEN
answer_chat = [int(x) for x in rng.integers(1000, 9000, 25)] + CLOSE + [int(x) for x in rng.integers(1000, 9000, 25)]


class Req:
    def __init__(self, rid, prompt):
        self.request_id, self.prompt_token_ids, self.output_token_ids = rid, list(prompt), []
        self.spec_token_ids, self.is_prefill_chunk = [], False


class Sched:
    def __init__(self):
        self.dynamic_sd_lookup, self.num_spec_tokens, self.running = [0, 7, 7, 7], 7, []

    def schedule(self):
        return list(self.dynamic_sd_lookup)


smod = types.SimpleNamespace(Scheduler=Sched)
drafts.patch(smod)


class Station:
    """One station: its scheduler, its request objects and its token table (vLLM V2's all_token_ids)."""

    def __init__(self):
        self.sched = Sched()
        self.tok = torch.zeros((2, 512), dtype=torch.int32)
        self.total = torch.zeros(2, dtype=torch.int32)
        self.plen = torch.zeros(2, dtype=torch.int32)
        self.ok = torch.zeros(2, dtype=torch.int32)

    def admit(self, row, rid, prompt):
        r = Req(rid, prompt)
        self.tok[row].zero_()
        self.tok[row, :len(prompt)] = torch.tensor(prompt, dtype=torch.int32)
        self.total[row], self.plen[row] = len(prompt), len(prompt)
        self.ok[row] = int(toolmark.has_tool_result(prompt))
        self.sched.running = [r]
        return r

    def step(self, row, r, known, verified, prefill=False):
        """One engine step: the scheduler with `known` output tokens (what update_from_output has given it), the GPU's
        table with `verified` of them; -> (the step's count, the copy proposal's drafts)."""
        r.output_token_ids = list(known)
        r.is_prefill_chunk = prefill
        look = self.sched.schedule()
        D = look[1]
        n = int(self.plen[row]) + len(verified)
        self.tok[row, int(self.plen[row]):n] = torch.tensor(verified, dtype=torch.int32) if verified else 0
        self.total[row] = n
        prop = CD.propose(self.tok, torch.tensor([row]), self.total, self.plen, self.ok, torch.ones(1, dtype=torch.int32),
                          D, m=8, maxm=64)
        return D, int(prop.flag[0]), prop.drafts[0].tolist()


def run(lag_b: int):
    """Both stations through an agent answer and a chat answer, 3 tokens a step; the scheduler sees the outputs two
    steps late (async scheduling); station B one step later still when lag_b. -> [(A's, B's) per step]."""
    A, B = Station(), Station()
    seq = []
    for row, (prompt, answer) in enumerate(((prompt_agent, answer_agent), (prompt_chat, answer_chat))):
        ra, rb = A.admit(row, f"x{row}", prompt), B.admit(row, f"x{row}", prompt)
        ra.is_prefill_chunk = rb.is_prefill_chunk = True
        seq.append((A.step(row, ra, [], [], prefill=True), B.step(row, rb, [], [], prefill=True)))
        for k in range(0, len(answer), 3):
            ver = answer[:k + 1]
            seq.append((A.step(row, ra, answer[:max(0, k - 6)], ver),
                        B.step(row, rb, answer[:max(0, k - 6 - 3 * lag_b)], ver)))
    return seq


same = run(0)
diff = [i for i, (a, b) in enumerate(same) if a != b]
counts = sorted({a[0] for a, _ in same})
copies = sum(a[1] for a, _ in same)
check(f"two stations, the same outputs at the same steps: the same rows and copy drafts at every one of {len(same)} "
      f"steps (counts {counts}, {copies} copy steps)", not diff and counts == [4, 7] and copies > 0, str(diff[:3]))
apart = run(1)
diff = [i for i, (a, b) in enumerate(apart) if a != b]
check(f"... one station reading its outputs a step later parts them at the think block's end (steps {diff[:3]}): the "
      f"decisions depend only on what both read", len(diff) > 0)
flags._over.clear()

print("COPY STATIONS CPU: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {', '.join(fails)}"))
sys.exit(0 if not fails else 1)
