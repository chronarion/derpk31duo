"""K31_COPY (k31_engine/copydraft.py; docs/copy-drafts.md) without a GPU: (1) the entry rule's marker (K3.1's tool message)
in prompts; (2) the copy proposal's kernels in Triton's CPU interpreter against a NumPy reference (the longest backward
match of the tokens' end, the most recent among equals, the match bounded by the answer, the continuation), on random and
planted token tables, several requests in a permuted batch, skipped rows, prompts still being read, requests the entry rule
leaves out, 7 and 15 drafts; (3) apply: the drafts replaced only where a copy was found, the cache rows of those drafts
point masses (softmax one-hot at the copied token) and every other row as it was; (4) bind on stand-ins: with the switch
off nothing is wrapped (the engine is today's), with it on a request whose prompt holds a tool result gets the copies and
one without does not; the runtime flag K31_COPY=0 turns them off; K31_COPY_MANY unset (1.8's default): a step of two or
more requests copies nothing, in both forms.
   python3 tests/test_copydraft_cpu.py      (in the image: torch on CPU, TRITON_INTERPRET=1; "COPY DRAFT CPU: ALL PASS")"""
import os
import sys
import types

os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["K31_COPY"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from k31_engine import copydraft as CD  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def reference(T, n, plen, ok, ns, D, m, maxm):
    """(flag, drafts, k) for one request row, as copydraft's kernels mean them."""
    if not ok or ns <= 0:
        return 0, [-1] * D, 0
    best = (0, -1)
    for p in range(0, n - D):                          # p <= n - 1 - D
        k = 0
        while k < maxm and p - k >= 0 and n - 1 - k >= 0 and T[p - k] == T[n - 1 - k]:
            k += 1
        if k > 0 and (k, p) > best:
            best = (k, p)
    k, p = best
    if k == 0:
        return 0, [-1] * D, 0
    conf = min(k, n - plen)
    if conf < m:
        return 0, [-1] * D, k
    return 1, [int(T[p + 1 + d]) for d in range(D)], k


# (1) the marker
mk = list(CD.MARK)
check("the marker found in a prompt", CD.has_tool_result([5, 6] + mk + [7, 8]))
check("the marker at the prompt's very end", CD.has_tool_result([5] * 10 + mk))
check("a user message's open tag is not it", not CD.has_tool_result([163587, 2778, 6244, 878, 2482, 1, 9]))
check("a cut marker is not it", not CD.has_tool_result([1, 2] + mk[:-1]))
check("an empty or short prompt", not CD.has_tool_result([]) and not CD.has_tool_result(mk[:3]))
check("two markers, the second whole", CD.has_tool_result(mk[:4] + [0] + mk))

# (2) the proposal
rng = np.random.default_rng(7)
for D, maxm in ((7, 64), (15, 64), (7, 12)):
    R, L = 6, 700
    T = np.zeros((R, L), dtype=np.int32)
    n = np.zeros(R, dtype=np.int32)
    plen = np.zeros(R, dtype=np.int32)
    ok = np.ones(R, dtype=np.int32)
    for r in range(R):
        nn = int(rng.integers(200, L))
        t = rng.integers(0, 50 if r % 2 else 400, nn)              # (small vocabularies make short chance matches)
        if r in (0, 3):                                            # a planted copy: the end repeats an earlier stretch
            a = int(rng.integers(10, nn // 3))
            ln = int(rng.integers(20, 90))
            t[nn - ln:] = t[a:a + ln]
        if r == 4:                                                 # periodic text: overlapping occurrences
            t[nn // 2:] = np.tile(t[nn // 2 - 13:nn // 2], 200)[:nn - nn // 2]
        T[r, :nn] = t
        n[r] = nn
        plen[r] = int(rng.integers(0, nn - 5))
    plen[3] = n[3] - 5                                             # an answer of 5 tokens: never confirmed to 8
    ok[5] = 0                                                      # the entry rule leaves this one out
    idx = np.array([4, 2, -1, 0, 5, 3, 1], dtype=np.int64)         # (a permuted batch, one skipped row)
    ns = np.array([1, 2, 1, 3, 1, 1, 0], dtype=np.int32)           # (the last row: a prompt still being read)
    prop = CD.propose(torch.from_numpy(T), torch.from_numpy(idx), torch.from_numpy(n), torch.from_numpy(plen),
                      torch.from_numpy(ok), torch.from_numpy(ns), D, m=8, maxm=maxm)
    good = True
    seen_copy = 0
    for b, r in enumerate(idx):
        if r < 0:
            want = (0, [-1] * D, 0)
        else:
            want = reference(T[r], int(n[r]), int(plen[r]), int(ok[r]), int(ns[b]), D, 8, maxm)
        got_f = int(prop.flag[b])
        got_d = prop.drafts[b].tolist()
        got_k = int(prop.k[b])
        w_f, w_d, w_k = want
        same = got_f == w_f and (got_d == w_d if w_f else True) and (got_k == w_k or (w_f == 0 and (r < 0 or not ok[r] or ns[b] <= 0)))
        if not same:
            print(f"    D {D} maxm {maxm} row {b} (request {r}): got flag {got_f} k {got_k} drafts {got_d[:4]}, want {w_f} {w_k} {w_d[:4]}")
        good &= same
        seen_copy += got_f
    check(f"the proposal against NumPy, {D} drafts, matches up to {maxm}: every row (copies in {seen_copy} of {len(idx)})",
          good and seen_copy >= 2)

# a known case by hand: the end "a b c d e f g h" occurred before, followed by "X1 .. X7"
base = [100 + i for i in range(30)]
seg = [7, 8, 9, 10, 11, 12, 13, 14]
cont = [201, 202, 203, 204, 205, 206, 207, 208]
toks = base + seg + cont + [50, 51, 52] + seg
T1 = torch.tensor([toks + [0] * 10], dtype=torch.int32)
p1 = CD.propose(T1, torch.tensor([0]), torch.tensor([len(toks)], dtype=torch.int32), torch.tensor([30], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32), torch.tensor([1], dtype=torch.int32), 7, m=8)
check("a planted copy by hand: the continuation proposed", int(p1.flag[0]) == 1 and p1.drafts[0].tolist() == cont[:7]
      and int(p1.k[0]) == 8, f"flag {int(p1.flag[0])} k {int(p1.k[0])} drafts {p1.drafts[0].tolist()}")
p2 = CD.propose(T1, torch.tensor([0]), torch.tensor([len(toks)], dtype=torch.int32),
                torch.tensor([len(toks) - 6], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32), 7, m=8)
check("... but an answer of 6 tokens confirms only 6: no copy", int(p2.flag[0]) == 0 and int(p2.k[0]) == 8)
toks3 = base + seg + cont + [50] + seg + [99] + seg       # the most recent of two equal matches: its continuation is [99, ...]
T3 = torch.tensor([toks3 + [0] * 10], dtype=torch.int32)
p3 = CD.propose(T3, torch.tensor([0]), torch.tensor([len(toks3)], dtype=torch.int32), torch.tensor([0], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32), torch.tensor([1], dtype=torch.int32), 7, m=8)
check("two occurrences of the same length: the most recent one's continuation",
      int(p3.flag[0]) == 1 and p3.drafts[0].tolist()[:2] == [99, 7], f"drafts {p3.drafts[0].tolist()}")

# (3) apply
B, D, V, Rn = 3, 7, 3000, 4
draft_tokens = torch.arange(B * 8, dtype=torch.int64).view(B, 8).clone()
values = torch.randn(Rn, 8, V).to(torch.bfloat16)
before = values.clone()
prop = CD.Proposal(torch.tensor([1, 0, 1], dtype=torch.int32), torch.tensor([[11 + d for d in range(D)], [0] * D,
                                                                                 [2990 + d for d in range(D)]]),
                   torch.zeros(3, dtype=torch.int64))
idx = torch.tensor([2, 0, 3])
dt0 = draft_tokens.clone()
CD.apply(prop, draft_tokens, values, idx)
check("apply: the copied rows' first D drafts replaced, the eighth kept, the other row untouched",
      draft_tokens[0, :D].tolist() == [11 + d for d in range(D)] and draft_tokens[0, 7] == dt0[0, 7]
      and torch.equal(draft_tokens[1], dt0[1]) and draft_tokens[2, :D].tolist() == [2990 + d for d in range(D)])
ok_rows = True
for b, r in ((0, 2), (2, 3)):
    for d in range(D):
        q = torch.softmax(values[r, d].float(), dim=0)
        x = int(prop.drafts[b, d])
        ok_rows &= float(q[x]) == 1.0 and float(q.sum()) == 1.0
    ok_rows &= torch.equal(values[r, D:], before[r, D:])
check("apply: the copied drafts' cache rows are point masses (softmax 1.0 at the copied token), the 8th row kept", ok_rows)
check("apply: the rows of requests without a copy, and of no request in the batch, untouched",
      torch.equal(values[0], before[0]) and torch.equal(values[1], before[1]))

# (4) bind on stand-ins (with K31_COPY_MANY=1: copies in steps of several requests too; its default, one conversation
# only, is checked after the skip below)
CD._S.update(spec=None)
CD.MANY = True


class RS:
    def __init__(self, R, L):
        self.max_num_reqs = R
        self.req_id_to_index = {}
        self.all_token_ids = types.SimpleNamespace(gpu=torch.zeros((R, L), dtype=torch.int32))
        self.total_len = types.SimpleNamespace(gpu=torch.zeros(R, dtype=torch.int32))
        self.prompt_len = types.SimpleNamespace(gpu=torch.zeros(R, dtype=torch.int32))
        self.added = []

    def add_request(self, req_id, prompt_len, all_token_ids, num_computed_tokens, max_tokens):
        i = len(self.req_id_to_index)
        self.req_id_to_index[req_id] = i
        self.all_token_ids.gpu[i, :len(all_token_ids)] = torch.tensor(all_token_ids, dtype=torch.int32)
        self.total_len.gpu[i] = len(all_token_ids)
        self.prompt_len.gpu[i] = prompt_len
        self.added.append(req_id)


class Spec:
    def __init__(self, R, N, V):
        self.draft_logits = types.SimpleNamespace(values=torch.zeros((R, N, V), dtype=torch.bfloat16), row_mapping=None)
        self.calls = 0
        self.num_speculative_steps = N
        self.speculative_config = types.SimpleNamespace(num_speculative_tokens_per_batch_size=[(1, 1, 7), (2, 4, 4)])

    def propose(self, input_batch, *a, **kw):
        self.calls += 1
        return torch.full((input_batch.num_reqs, 7), 5, dtype=torch.int64)


def runner():
    r = types.SimpleNamespace(speculator=Spec(4, 7, 300), req_states=RS(4, 200))
    return r


r_off = runner()
p0, a0 = r_off.speculator.propose, r_off.req_states.add_request
CD.ON = False
CD.bind(r_off)
check("the switch off: nothing wrapped (the engine as today)", r_off.speculator.propose == p0 and
      r_off.req_states.add_request == a0 and CD._S["spec"] is None)
CD.ON = True
r_on = runner()
logged = []
_log0, CD._LOG = CD._LOG, logged.append
CD.bind(r_on)
CD._LOG = _log0
check("bind: the kernels compiled at load for the drafter's count and the table's, writing nothing",
      any("compiled for [4, 7] drafts" in m for m in logged) and float(r_on.speculator.draft_logits.values.float().abs().sum()) == 0.0
      and r_on.speculator.calls == 0, str(logged))
rs = r_on.req_states
seg = [30 + i for i in range(12)]
agent = [1, 2] + list(CD.MARK) + [3] + seg + [40, 41, 42, 43, 44, 45, 46, 47] + [9]
chat = [1, 2, 3, 4] + seg + [40, 41, 42, 43, 44, 45, 46, 47] + [9]
rs.add_request("agent", len(agent), agent, 0, 100)
rs.add_request("chat", len(chat), chat, 0, 100)
for rid, base_ in (("agent", agent), ("chat", chat)):       # the answers so far: the segment again
    i = rs.req_id_to_index[rid]
    ans = [9] + seg
    rs.all_token_ids.gpu[i, len(base_):len(base_) + len(ans)] = torch.tensor(ans, dtype=torch.int32)
    rs.total_len.gpu[i] = len(base_) + len(ans)
batch = types.SimpleNamespace(idx_mapping=torch.tensor([0, 1]), num_reqs=2)
out = r_on.speculator.propose(batch, None, None, None, None, torch.tensor([1, 1], dtype=torch.int32), None, None, None,
                              None, None, num_speculative_tokens=7)
check("bind: the request whose prompt holds a tool result gets the copy, the chat one keeps the drafter's drafts",
      out[0].tolist() == [40, 41, 42, 43, 44, 45, 46] and out[1].tolist() == [5] * 7 and CD._S["ok_np"][:2].tolist() == [1, 0],
      f"{out.tolist()}")
v = r_on.speculator.draft_logits.values
check("bind: the agent request's cache rows point masses, the chat request's untouched",
      float(torch.softmax(v[0, 0].float(), 0)[40]) == 1.0 and float(v[1].float().abs().sum()) == 0.0)
out2 = r_on.speculator.propose(batch, None, None, None, None, torch.tensor([1, 1], dtype=torch.int32), None, None, None,
                               None, None, num_speculative_tokens=7, dummy_run=True)
check("bind: a dummy run (capture, warm-up) is left alone", out2[0].tolist() == [5] * 7)

from k31_engine import flags  # noqa: E402
flags._over["K31_COPY"] = "0"
out3 = r_on.speculator.propose(batch, None, None, None, None, torch.tensor([1, 1], dtype=torch.int32), None, None, None,
                               None, None, num_speculative_tokens=7)
flags._over.clear()
check("bind: the runtime flag K31_COPY=0 turns the proposals off in a started engine", out3[0].tolist() == [5] * 7)
# A' (12-16): a step none of whose requests holds a tool result launches nothing (the entry rule on the host)
launches, _propose0 = [], CD.propose
CD.propose = lambda *a_, **k_: (launches.append(1), _propose0(*a_, **k_))[1]
n0, s0 = CD._S["n"], CD._S["skip"]
outs = {}
for nm, rows_ in (("chat", [1]), ("chat, a padded row", [1, -1]), ("agent and chat", [0, 1]), ("no host rows", None)):
    b_ = types.SimpleNamespace(idx_mapping=torch.tensor([r_ if r_ >= 0 else 0 for r_ in (rows_ or [0, 1])]),
                               num_reqs=len(rows_ or [0, 1]))
    if rows_ is not None:
        b_.idx_mapping_np = np.array(rows_, dtype=np.intp)
    k0 = len(launches)
    o_ = r_on.speculator.propose(b_, None, None, None, None, torch.ones(b_.num_reqs, dtype=torch.int32), None, None,
                                 None, None, None, num_speculative_tokens=7)
    outs[nm] = (len(launches) - k0, o_[0].tolist())
CD.propose = _propose0
check("bind: chat steps (no tool result in any request) launch no copy kernels and keep the drafter's drafts; a step "
      "with an agent request launches them",
      outs["chat"] == (0, [5] * 7) and outs["chat, a padded row"] == (0, [5] * 7)
      and outs["agent and chat"] == (1, [40, 41, 42, 43, 44, 45, 46]) and outs["no host rows"][0] == 1
      and CD._S["skip"] - s0 == 2 and CD._S["n"] - n0 == 2, f"{outs} skipped {CD._S['skip'] - s0}, steps {CD._S['n'] - n0}")
# 1.8: K31_COPY_MANY unset (the default): copies only in a step of one request; a step of several launches nothing
CD.MANY = False
launches, m0 = [], CD._S["many"]
CD.propose = lambda *a_, **k_: (launches.append(1), _propose0(*a_, **k_))[1]
outs = {}
for nm, rows_ in (("agent and chat", [0, 1]), ("the agent alone", [0]), ("the chat alone", [1])):
    b_ = types.SimpleNamespace(idx_mapping=torch.tensor(rows_), idx_mapping_np=np.array(rows_, dtype=np.intp),
                               num_reqs=len(rows_))
    k0 = len(launches)
    o_ = r_on.speculator.propose(b_, None, None, None, None, torch.ones(b_.num_reqs, dtype=torch.int32), None, None,
                                 None, None, None, num_speculative_tokens=7)
    outs[nm] = (len(launches) - k0, o_[0].tolist())
CD.propose = _propose0
check("K31_COPY_MANY unset (1.8's default): a step of two conversations launches nothing and keeps the drafter's drafts; "
      "one conversation copies as before",
      outs["agent and chat"] == (0, [5] * 7) and outs["the agent alone"] == (1, [40, 41, 42, 43, 44, 45, 46])
      and outs["the chat alone"] == (0, [5] * 7) and CD._S["many"] - m0 == 1, f"{outs}, many {CD._S['many'] - m0}")
CD.MANY = True

# (5) the graph form's kernels (K31_COPY_GRAPH): requests read at the drafter's sample-row stride, the step's drafts
# overwritten in place where a copy is found, the rows by vocabulary chunks, the counters, the device flag
rng = np.random.default_rng(23)
for D in (4, 7):
    R, L, V = 6, 700, 3000
    T = np.zeros((R, L), dtype=np.int32)
    n = np.zeros(R, dtype=np.int32)
    plen = np.zeros(R, dtype=np.int32)
    ok = np.ones(R, dtype=np.int32)
    for r in range(R):
        nn = int(rng.integers(200, L))
        t = rng.integers(0, 50 if r % 2 else 400, nn)
        if r in (0, 3, 5):
            a = int(rng.integers(10, nn // 3))
            ln = int(rng.integers(20, 90))
            t[nn - ln:] = t[a:a + ln]
        T[r, :nn] = t
        n[r] = nn
        plen[r] = int(rng.integers(0, nn - 20))
    ok[5] = 0
    reqs = [3, 1, -1, 0, 5]                                        # (batch rows: request rows; -1 a padded row)
    sidx = torch.full((len(reqs) * D,), 7, dtype=torch.int64)     # (the drafter's sample rows: row b's at b * D)
    for b, r in enumerate(reqs):
        sidx[b * D:(b + 1) * D] = r
    st = {"tok": torch.from_numpy(T), "total": torch.from_numpy(n), "plen": torch.from_numpy(plen),
          "ok": torch.from_numpy(ok), "on": torch.ones(1, dtype=torch.int32),
          "scratch": torch.zeros((R, -(-L // CD.BLOCK)), dtype=torch.int64),
          "flag": torch.zeros(R, dtype=torch.int32), "drafts": torch.zeros((R, 16), dtype=torch.int64),
          "cnt": torch.zeros(2, dtype=torch.int64)}
    out = torch.full((R, 7), 5, dtype=torch.int64)
    values = torch.randn(R, 7, V).to(torch.bfloat16)
    before_v, before_o = values.clone(), out.clone()
    CD.gstep(len(reqs), sidx, D, D, out, values, st)
    want = [reference(T[r], int(n[r]), int(plen[r]), int(ok[r]), 1, D, 8, 64) if r >= 0 else (0, [-1] * D, 0) for r in reqs]
    good = all(int(st["flag"][b]) == w[0] for b, w in enumerate(want))
    for b, (r, w) in enumerate(zip(reqs, want)):
        if w[0]:
            good &= out[b, :D].tolist() == w[1] and out[b, D:].tolist() == before_o[b, D:].tolist()
            for d in range(D):
                good &= float(torch.softmax(values[r, d].float(), 0)[w[1][d]]) == 1.0
            good &= torch.equal(values[r, D:], before_v[r, D:])
        else:
            good &= out[b].tolist() == before_o[b].tolist()
            if r >= 0:
                good &= torch.equal(values[r], before_v[r])
    copies = sum(w[0] for w in want)
    check(f"the graph form, {D} drafts: copies at stride-{D} sample rows ({copies} of {len(reqs)}), the step's drafts "
          f"replaced in place, point-mass rows in {CD.VSPLIT} vocabulary chunks, every other row untouched", good and copies >= 2)
    check(f"the graph form, {D} drafts: the counters by atomics (copies, rows with a request)",
          st["cnt"].tolist() == [copies, sum(r >= 0 for r in reqs)], str(st["cnt"].tolist()))
    st["on"].fill_(0)
    st["cnt"].zero_()
    out2, values2 = before_o.clone(), before_v.clone()
    CD.gstep(len(reqs), sidx, D, D, out2, values2, st)
    check(f"the graph form, {D} drafts: the device flag at 0 (the runtime K31_COPY=0) copies nothing",
          torch.equal(out2, before_o) and torch.equal(values2, before_v) and int(st["flag"].sum()) == 0)

# (6) the graph form bound to a stand-in drafter: the proposal runs inside its _generate_draft (where vLLM captures the
# drafter's graphs), not after its propose; a dummy run's eager step is left alone; the runtime flag reaches the device flag
CD._S.update(spec=None)


class GSpec(Spec):
    def __init__(self, R, N, V):
        super().__init__(R, N, V)
        self.sample_idx_mapping = torch.full((R * N,), -1, dtype=torch.int64)
        self.draft_tokens = torch.zeros((R, N), dtype=torch.int64)
        self.steps = []

    def _generate_draft(self, num_reqs, *a, **kw):                  # (DSpark's: the drafts of the step)
        self.steps.append(num_reqs)
        self.draft_tokens[:num_reqs] = 5

    def propose(self, input_batch, *a, **kw):                       # (DFlash's: the sample rows, then the step)
        n = self.num_speculative_steps
        self.sample_idx_mapping.fill_(-1)
        for b, r in enumerate(input_batch.idx_mapping.tolist()):
            self.sample_idx_mapping[b * n:(b + 1) * n] = r
        self._generate_draft(input_batch.num_reqs, None, None, None, None)
        return self.draft_tokens[:input_batch.num_reqs]


CD.GRAPH = True
rg = types.SimpleNamespace(speculator=GSpec(4, 7, 300), req_states=RS(4, 200))
logged = []
_log0, CD._LOG = CD._LOG, logged.append
CD.bind(rg)
CD._LOG = _log0
check("the graph form bound: the drafter's step wrapped, its kernels compiled at load",
      any("K31_COPY_GRAPH=1" in m_ for m_ in logged) and any("compiled for [4, 7]" in m_ for m_ in logged), str(logged))
rs = rg.req_states
rs.add_request("agent", len(agent), agent, 0, 100)
rs.add_request("chat", len(chat), chat, 0, 100)
for rid, base_ in (("agent", agent), ("chat", chat)):
    i = rs.req_id_to_index[rid]
    ans = [9] + seg
    rs.all_token_ids.gpu[i, len(base_):len(base_) + len(ans)] = torch.tensor(ans, dtype=torch.int32)
    rs.total_len.gpu[i] = len(base_) + len(ans)
gb = types.SimpleNamespace(idx_mapping=torch.tensor([0, 1]), num_reqs=2)
o = rg.speculator.propose(gb, None, None, None, None, torch.tensor([1, 1], dtype=torch.int32), None, None, None, None, None,
                          num_speculative_tokens=7)
v = rg.speculator.draft_logits.values
check("the graph form: the agent request's drafts copied inside the drafter's step, the chat request's kept; its rows "
      "point masses", o[0].tolist() == [40, 41, 42, 43, 44, 45, 46] and o[1].tolist() == [5] * 7 and
      float(torch.softmax(v[0, 0].float(), 0)[40]) == 1.0 and float(v[1].float().abs().sum()) == 0.0, str(o.tolist()))
o2 = rg.speculator.propose(gb, None, None, None, None, torch.tensor([1, 1], dtype=torch.int32), None, None, None, None, None,
                           num_speculative_tokens=7, dummy_run=True)
check("the graph form: a dummy run's eager step is left alone", o2[0].tolist() == [5] * 7)
flags._over["K31_COPY"] = "0"
o3 = rg.speculator.propose(gb, None, None, None, None, torch.tensor([1, 1], dtype=torch.int32), None, None, None, None, None,
                           num_speculative_tokens=7).clone()            # (a view of the drafter's buffer: kept apart)
flags._over.clear()
o4 = rg.speculator.propose(gb, None, None, None, None, torch.tensor([1, 1], dtype=torch.int32), None, None, None, None, None,
                           num_speculative_tokens=7)
check("the graph form: the runtime flag K31_COPY=0 reaches the device flag (no copy), and back on",
      o3[0].tolist() == [5] * 7 and o4[0].tolist() == [40, 41, 42, 43, 44, 45, 46] and CD._S["on_v"] == 1)
CD.MANY = False                                                     # (1.8's default: one request's graphs only)
o5 = rg.speculator.propose(gb, None, None, None, None, torch.tensor([1, 1], dtype=torch.int32), None, None, None, None, None,
                           num_speculative_tokens=7).clone()
g1 = types.SimpleNamespace(idx_mapping=torch.tensor([0]), num_reqs=1)
rg.speculator.draft_logits.values.zero_()
o6 = rg.speculator.propose(g1, None, None, None, None, torch.tensor([1], dtype=torch.int32), None, None, None, None, None,
                           num_speculative_tokens=7)
check("the graph form, K31_COPY_MANY unset: no copy in a step of two requests (no kernel in its graphs), the copy in a step "
      "of one", o5[0].tolist() == [5] * 7 and o6[0].tolist() == [40, 41, 42, 43, 44, 45, 46], f"{o5.tolist()} {o6.tolist()}")
CD.MANY = True
CD.GRAPH = False

print(f"COPY DRAFT CPU: {'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}", flush=True)
sys.exit(1 if fails else 0)
