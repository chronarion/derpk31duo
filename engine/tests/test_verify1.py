"""K31_VERIFY1 on one GPU (docs/verifier.md): csrc/verify1.cu against vLLM's own kernels on random verify steps: 1 - 8 requests,
0 - 4 drafts each, temperature 1 and 0, placeholders, requests still in their prompt, the drafter's rows whole or -inf
outside a set of candidates. The counts and the sampled tokens; the same bits on a repeat; the time. K31_VERIFY1=3: the two
stations' kernels, one's send slot the other's landing slot.
  python3 tests/test_verify1.py [steps]               ("VERIFY1: ALL PASS"; under 2 min)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample  # noqa: E402

from k31_engine import verify1 as X  # noqa: E402

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
dev = torch.device("cuda:0")
rng = np.random.default_rng(7)
g = torch.Generator(device=dev).manual_seed(11)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


st = X.State(dev)
V, K, SLOTS = st.V, 4, 8
cache = DraftLogitsCache(SLOTS, K, V, dtype=torch.bfloat16, fill=float("-inf"), device=dev)
pool_t = (torch.randn((24, V), device=dev, generator=g) * 3.0)      # rows of target logits; a step's are picks of them
pool_t[torch.arange(24, device=dev)[:, None], torch.randint(0, V, (24, 12), device=dev, generator=g)] += 12.0
pool_t = pool_t.to(torch.bfloat16)
pool_d = (pool_t.float() + torch.randn((24, V), device=dev, generator=g) * 1.2).to(torch.bfloat16)
cand = torch.full_like(pool_d, float("-inf"))                       # the same, -inf but for 16 of every 512
top = pool_d.view(24, V // 512, 512).topk(16, dim=-1)
cand.view(24, V // 512, 512).scatter_(2, top.indices, top.values)


def step(R, greedy, kind, rows=0):
    """One random verify step's inputs (rows: of every request; 0: 1 - 5 at random)."""
    n = np.full(R, rows) if rows else rng.integers(1, K + 2, R)
    starts = np.concatenate([[0], np.cumsum(n)]).astype(np.int32)
    N = int(starts[-1])
    slots = rng.permutation(SLOTS)[:R].astype(np.int32)
    pick = rng.integers(0, 24, N)
    skip = rng.integers(0, 9, R)                                  # (a prompt chunk's other tokens, before its one row)
    firsts = starts[:-1] + np.cumsum(skip)
    at = np.concatenate([firsts[r] + np.arange(n[r]) for r in range(R)])
    rows = torch.from_numpy(at.astype(np.int64)).to(dev)          # where each row's token is
    ids = torch.from_numpy(rng.integers(0, V, 128).astype(np.int32)).to(dev)
    pos = torch.zeros(128, dtype=torch.int64, device=dev)
    prefill = np.zeros(SLOTS, dtype=np.int32)
    seq = np.zeros(R, dtype=np.int32)
    logits = pool_t[torch.from_numpy(pick).to(dev)].clone()
    xidx, xpos, p0 = np.zeros(N, np.int32), np.zeros(N, np.int32), np.zeros(N, np.int64)
    src = cand if kind == "candidates" else pool_d
    for r in range(R):
        start = int(rng.integers(10, 5000))
        prefill[slots[r]] = start - 5
        mode = rng.random()
        if mode < 0.05:
            prefill[slots[r]] = start + int(rng.integers(1, 4))    # placeholders among the drafts
        seq[r] = start + n[r]
        if mode > 0.97:
            prefill[slots[r]] = seq[r] + 100                       # still in the prompt
        for i in range(n[r]):
            t = starts[r] + i
            xidx[t], xpos[t], p0[t] = slots[r], i, start + i
            if i < n[r] - 1:
                # at times the drafter's row is near the target's, at times another row altogether
                q = pick[t] if rng.random() < 0.85 else rng.integers(0, 24)
                cache.values[int(slots[r]), i] = src[int(q)]
    pos[rows] = torch.from_numpy(p0).to(dev)
    temps = np.where(greedy, 0.0, 1.0).astype(np.float32)
    seeds = rng.integers(-(1 << 62), 1 << 62, R)
    # the drafts: draws from the drafter's rows (greedy: its largest), some of them the target's largest
    for r in range(R):
        for i in range(n[r] - 1):
            t = starts[r] + i
            z = cache.values[int(slots[r]), i].float()
            if rng.random() < 0.3:
                z = logits[t].float()
            if greedy[r]:
                d = z.argmax()
            else:
                d = (z - torch.log(-torch.log(torch.rand(V, device=dev, generator=g).clamp_(1e-9, 1 - 1e-7)))).argmax()
            ids[rows[t + 1]] = d.int()
    T = torch.zeros(SLOTS, dtype=torch.float32, device=dev)
    S = torch.zeros(SLOTS, dtype=torch.int64, device=dev)
    T[torch.from_numpy(slots).long().to(dev)] = torch.from_numpy(temps).to(dev)
    S[torch.from_numpy(slots).long().to(dev)] = torch.from_numpy(seeds).to(dev)
    D = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)     # noqa: E731
    return dict(R=R, n=n, starts=starts, firsts=firsts, slots=slots, rows=rows, ids=ids, pos=pos, logits=logits, seeds=seeds, temps=temps,
                prefill=prefill, seq=D(seq), xidx=D(xidx), xpos=D(xpos), cu=D(starts), idx=D(slots.astype(np.int32)),
                T=T, S=S, pre=D(prefill))


def vllm(s):
    drafts, pos = gather_draft_sampled(s["ids"], s["pos"], s["rows"], s["xidx"], s["xpos"], s["pre"])
    out, num = rejection_sample(s["logits"], cache, drafts, s["cu"], pos, s["idx"], s["xidx"], s["xpos"], s["T"], s["S"], K,
                                use_block_verification=True)
    num, rej = get_num_sampled_and_rejected(num, s["seq"], s["cu"], s["idx"], s["pre"])
    return out, num, rej


def ours(s):
    return X.in_pieces(st, s["logits"], cache.values, s["ids"], s["pos"], s["seq"], s["starts"], s["firsts"], s["slots"],
                       s["seeds"], s["temps"], s["prefill"][s["slots"]], K + 1)


bad = {"greedy": 0, "sampled": 0}
seen = {"greedy": 0, "sampled": 0}
hist = np.zeros(K + 2, dtype=np.int64)
shown = 0
for i in range(STEPS):
    R = int(rng.integers(1, 9 if i % 4 == 3 else 5))
    greedy = rng.random(R) < 0.3
    s = step(R, greedy, "candidates" if i % 2 else "whole")
    (o1, n1, r1), (o2, n2, r2) = vllm(s), ours(s)
    o1, n1, r1, o2, n2, r2 = (t.cpu().numpy() for t in (o1, n1, r1, o2, n2, r2))
    for r in range(R):
        k = "greedy" if greedy[r] else "sampled"
        seen[k] += 1
        hist[n1[r]] += 1
        same = n1[r] == n2[r] and r1[r] == r2[r] and (o1[r, :n1[r]] == o2[r, :n1[r]]).all()
        if not same:
            bad[k] += 1
            if shown < 8:
                shown += 1
                print(f"  step {i} request {r} of {R} ({k}, {s['n'][r]} rows): vLLM {o1[r, :max(n1[r], 0)].tolist()} "
                      f"({n1[r]}, {r1[r]}), ours {o2[r].tolist()} ({n2[r]}, {r2[r]})", flush=True)
check("greedy requests", bad["greedy"] == 0, f"{seen['greedy']} requests, {bad['greedy']} differ")
check("sampled requests", bad["sampled"] <= 3, f"{seen['sampled']} requests, {bad['sampled']} differ; tokens a step "
      f"(0 - {K + 1}): {hist.tolist()}")
s = step(4, np.array([False, True, False, False]), "candidates")
one = ours(s)
check("the same bits on a repeat", all(all(torch.equal(p, q) for p, q in zip(one, ours(s))) for _ in range(50)))
check("waits given up", int(st.err) == 0 and st.ctr.tolist() == [0, 0, 0], f"{int(st.err)}, counters {st.ctr.tolist()}")

# ---- K31_VERIFY1=2: the same steps from the two halves, in buffers of their own, the message awaited
H2 = V // 2
ctr, trail = torch.zeros(1, dtype=torch.int64, device=dev), torch.zeros(2, dtype=torch.int64, device=dev)
status, n_bad = torch.zeros(8, dtype=torch.int32, device=dev), 0
for i in range(300):
    R = int(rng.integers(1, 5))
    s = step(R, rng.random(R) < 0.3, "candidates" if i % 2 else "whole")
    one = ours(s)
    h0, h1 = s["logits"][:, :H2].contiguous(), s["logits"][:, H2:].contiguous()
    ctr.fill_(i + 5)
    trail.fill_((i + 5) * 256 + 240)
    two = X.sample(st, s["logits"], cache.values, s["ids"], s["pos"], s["seq"], s["starts"], s["firsts"], s["slots"],
                   s["seeds"], s["temps"], s["prefill"][s["slots"]], K + 1,
                   dict(half=(h0.data_ptr(), h1.data_ptr()), trailer=trail.data_ptr(), seq_ptr=ctr.data_ptr(),
                        status=status.data_ptr(), timeout_ns=20_000_000, tag=240))
    n_bad += not all(torch.equal(p, q) for p, q in zip(one, two))
check("from the halves in place: the same", n_bad == 0 and status.tolist()[0] == 0 and status.tolist()[4] == 300,
      f"{n_bad} of 300 differ, status {status.tolist()}")
trail.fill_(1)                                                     # (a message that never comes: the wait ends)
X.sample(st, s["logits"], cache.values, s["ids"], s["pos"], s["seq"], s["starts"], s["firsts"], s["slots"], s["seeds"],
         s["temps"], s["prefill"][s["slots"]], K + 1,
         dict(half=(h0.data_ptr(), h1.data_ptr()), trailer=trail.data_ptr(), seq_ptr=ctr.data_ptr(),
              status=status.data_ptr(), timeout_ns=20_000_000, tag=240))
check("a message that never comes ends the wait, counted once", status.tolist()[0] == 1 and int(st.err) == 0,
      f"status {status.tolist()}, {int(st.err)}")
check("and the next step is as it should be", all(torch.equal(p, q) for p, q in zip(ours(s), ours(s))))

# ---- K31_VERIFY1=3: a station's kernel on its half each. One after the other, three times over: a station's first message needs its
# own half alone and its second the other's first, so on the third pass both find both messages there (the waits before that time out)
RK = 8192                                                          # descriptors a channel: more than the messages here (no proxy)
BELL = 64 + 16 * RK + 64
mbuf = torch.zeros((2, 2, 4096), dtype=torch.uint8, device=dev)      # [station][message]: its send slot, the other's landing slot
bells = torch.zeros((2, 2, BELL), dtype=torch.uint8, device=dev)
rings = torch.zeros((2, 2, 2), dtype=torch.int64, device=dev)
stat3 = torch.zeros((2, 16), dtype=torch.int32, device=dev)   # (1.9.1: the wire's 16 status words, verify1.cu WS_*)
EXTRA = [{}, {}]                                                     # (1.9.1, H6: a station's cks, ls_status, fault)


def half_args(s, me, h, seq, timeout_ns, wide=True):
    msg = [dict(slot=mbuf[me, i].data_ptr(), land=mbuf[1 - me, i].data_ptr(), bell=bells[me, i].data_ptr(),
                ringst=rings[me, i].data_ptr(), dst=0, src=0, tag=251 + i) for i in range(2)]
    return dict(half=(h[me].data_ptr(),) * 2, me=me, msg=msg, ring_k=RK, seq_ptr=seq.data_ptr(), status=stat3[me].data_ptr(),
                timeout_ns=timeout_ns, wide=wide, **EXTRA[me])


def station(state, s, me, h, seq, timeout_ns, wide=True):
    return X.sample(state, s["logits"], cache.values, s["ids"], s["pos"], s["seq"], s["starts"], s["firsts"], s["slots"], s["seeds"],
                    s["temps"], s["prefill"][s["slots"]], K + 1, half_args(s, me, h, seq, timeout_ns, wide))


def by_halves(s, n, wide=True):
    h = [s["logits"][:, :H2].contiguous(), s["logits"][:, H2:].contiguous()]
    ctr.fill_(n)
    for p in range(3):
        t0 = stat3[:, 0].tolist()
        out = [station(st, s, me, h, ctr, 1_500_000 if p < 2 else 20_000_000, wide) for me in (0, 1)]
    return out, stat3[:, 0].tolist() == t0                            # (no wait timed out on the last pass)


n_bad = n_other = n_late = n_all = 0
for i in range(300):
    R = int(rng.integers(1, 9 if i % 2 else 5))
    s = step(R, rng.random(R) < 0.3, "candidates" if i % 4 < 2 else "whole")
    (a0, a1), ok = by_halves(s, 1000 + i, i % 3 > 0)
    n_late += not ok
    n_other += not all(torch.equal(p, q) for p, q in zip(a0, a1))
    (o1, n1, r1), (o2, n2, r2) = (tuple(t.cpu().numpy() for t in q) for q in (vllm(s), a0))
    for r in range(R):
        n_all += 1
        n_bad += not (n1[r] == n2[r] and r1[r] == r2[r] and (o1[r, :n1[r]] == o2[r, :n1[r]]).all())
check("by halves: both stations the same outputs", n_other == 0 and n_late == 0, f"{n_other} of 300 steps differ, {n_late} late")
check("by halves: vLLM's outputs", n_bad <= 1, f"{n_all} requests, {n_bad} differ")
check("by halves: no block's wait given up, the counters back", int(st.err) == 0 and st.ctr.tolist() == [0, 0, 0],
      f"{int(st.err)}, {st.ctr.tolist()}")

# ---- 1.9.1 (H6), the forced faults: the two stations' kernels with the tail's checks (verify1.cu tail_post / tail_check), a
# fault made on one station, read from the last of the three passes (the first two time out by design): who counts what
WS_HEAD, WS_PAYLOAD, WS_PEER = 7, 8, 9
cks = [torch.tensor([0x1234, 0x5678], dtype=torch.int64, device=dev) for _ in range(2)]
lss = [torch.zeros(16, dtype=torch.int32, device=dev) for _ in range(2)]


def faulted(case, who, n):
    """one step by halves with `case` on station `who`: the last pass's counts [station][7, 8, 9] and both outputs."""
    for me in (0, 1):
        cks[me].copy_(torch.tensor([0x1234, 0x5678], dtype=torch.int64))
        lss[me].zero_()
        EXTRA[me] = dict(cks=cks[me].data_ptr(), ls_status=lss[me].data_ptr(), fault=(0, -1))
    if case == "head":                                               # the stations' head inputs differ
        cks[who][0] += 1
    elif case == "giveup":                                           # its lockstep gave up a receive in this forward
        lss[who][9] = n & 0x7fffffff
    elif case in ("flip0", "flip1"):
        EXTRA[who]["fault"] = (1 if case == "flip0" else 2, -1)
    s = step(3, np.array([False, True, False]), "whole")
    h = [s["logits"][:, :H2].contiguous(), s["logits"][:, H2:].contiguous()]
    ctr.fill_(n)
    for p in range(3):
        if p == 2:
            torch.cuda.synchronize()
            before = stat3.clone()
        out = [station(st, s, me, h, ctr, 1_500_000 if p < 2 else 20_000_000) for me in (0, 1)]
    torch.cuda.synchronize()
    d = (stat3 - before)[:, [WS_HEAD, WS_PAYLOAD, WS_PEER]].tolist()
    for me in (0, 1):
        EXTRA[me] = {}
    return d, out


d, out = faulted("none", 0, 5000)
check("tail checks, no fault: nothing counted, both stations the same outputs", d == [[0, 0, 0], [0, 0, 0]]
      and all(torch.equal(p, q) for p, q in zip(*out)), d)
for who in (0, 1):
    o = 1 - who
    d, _ = faulted("flip0", who, 5100 + who)
    check(f"message 0's payload changed after its digest on station {who}: the other counts it, and station {who} learns of "
          f"it from message 1's invalid flag", d[o][1] >= 1 and d[who][2] >= 1, d)
    d, _ = faulted("flip1", who, 5200 + who)
    check(f"message 1's payload changed on station {who}: the other counts it (no message after it: station {who} "
          f"cannot know without a verdict)", d[o][1] >= 1 and d[who] == [0, 0, 0], d)
    d, _ = faulted("head", who, 5300 + who)
    check(f"the head inputs differ (station {who}'s): both stations count it", d[0][0] >= 1 and d[1][0] >= 1, d)
    d, _ = faulted("giveup", who, 5400 + who)
    check(f"station {who}'s lockstep gave up a receive in this forward: the other counts its invalid flag, and station {who} "
          f"the other's message 1 marked in turn", d[o][2] >= 1 and d[who][2] >= 1, d)

# ---- the time: one request, five rows
while True:
    s = step(1, np.array([False]), "candidates")
    if s["n"][0] == K + 1 and int(s["prefill"].max()) <= int(s["pos"].max()) - K:
        break


def span(f, n=200):
    """us per call of f, launched back to back on the GPU."""
    for _ in range(20):
        f(s)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    big = torch.zeros(1 << 28, device=dev)
    for _ in range(80):                                              # (25 ms or so: the host gets ahead)
        big.add_(1)
    e0.record()
    for _ in range(n):
        f(s)
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / n


a, b = span(vllm, 60), span(ours, 60)
c, d = span(vllm, 60), span(ours, 60)
print(f"one request, five rows: vLLM's kernels {a:.1f} / {c:.1f} us, ours {b:.1f} / {d:.1f}", flush=True)
check("gate: under 20 us", min(b, d) < 20.0)
# ---- by halves, the two stations at once on streams of their own: the same outputs as one after the other, the time
states = (X.State(dev), X.State(dev))
streams = [torch.cuda.Stream(), torch.cuda.Stream()]
seqs = [torch.zeros(1, dtype=torch.int64, device=dev) for _ in range(2)]


def pair(s, n, go):
    h = [s["logits"][:, :H2].contiguous(), s["logits"][:, H2:].contiguous()]
    for q in seqs:
        q.copy_(go)
    torch.cuda.synchronize()
    big = torch.zeros(1 << 28, device=dev)
    ev, spans, outs = torch.cuda.Event(), [], [None, None]
    for _ in range(40):
        big.add_(1)
    ev.record()
    for me in (0, 1):
        with torch.cuda.stream(streams[me]):
            streams[me].wait_event(ev)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            spans.append((e0, e1))
    for _ in range(n):
        for me in (0, 1):
            with torch.cuda.stream(streams[me]):
                seqs[me].add_(1)
                outs[me] = X.sample(states[me], s["logits"], cache.values, s["ids"], s["pos"], s["seq"], s["starts"], s["firsts"],
                                    s["slots"], s["seeds"], s["temps"], s["prefill"][s["slots"]], K + 1,
                                    half_args(s, me, h, seqs[me], 50_000_000, False))
    for me in (0, 1):
        with torch.cuda.stream(streams[me]):
            spans[me][1].record()
    torch.cuda.synchronize()
    return outs, max(a_.elapsed_time(b_) for a_, b_ in spans) * 1e3 / n


base = 50_000
for R, what in ((1, "one request, five rows"), (4, "four requests"), (8, "eight requests")):
    while True:
        s = step(R, np.array([False] * R), "candidates")
        N = int(s["starts"][-1])
        if N <= 20 and (R > 1 or N == 5):
            break
    stat3.zero_()
    outs, us = pair(s, 60, base)
    base += 100
    want, _ok = by_halves(s, base, False)
    base += 100
    check(f"by halves, both at once ({what}, {N} rows): as one after the other",
          all(torch.equal(p, q) for o in outs for p, q in zip(o, want[0])), f"status {stat3.tolist()}")
    print(f"{what}, {N} rows: ours over the whole vocabulary {span(ours, 60):.1f} us; by halves, both stations on this GPU (a counter's "
          f"kernel among it) {us:.1f}", flush=True)
    # (a station alone, the other's messages there already: its own work, nothing of the wire)
    h = [s["logits"][:, :H2].contiguous(), s["logits"][:, H2:].contiguous()]
    t = {w: min(span(lambda q, w=w: station(st, q, 0, h, ctr, 20_000_000, w), 60) for _ in range(2)) for w in (True, False)}
    print(f"{what}, {N} rows: one station's half alone, 128 blocks {t[True]:.1f} us, 64 blocks {t[False]:.1f}", flush=True)
print("VERIFY1: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
