"""K31_COPY's kernels (k31_engine/copydraft.py; docs/copy-drafts.md) on the GB300: (1) the proposal against the NumPy
reference of test_copydraft_cpu.py on random and planted token tables (a permuted batch, skipped rows, the entry rule,
prompts still being read), the token table in GPU memory and in host memory read over C2C (vLLM V2 keeps all_token_ids
in host memory, UVA, unless a speculator asks for it dense); (2) the cache rows: point masses where a copy was found, every
other row as it was; (3) us per step (CUDA events, median of 50) for one conversation of 8K, 64K and 250K tokens, dense
and in host memory, D 7 and 15. No model.
   engine/tests/run_unit.sh copydraft test_copydraft_gpu.py      (about a minute; under 1 GB)
Prediction (registered with the code, 12-15): every proposal as the reference; the step's three kernels under 40 us at 250K
tokens in host memory (a scan of 1 MB over C2C plus launches), under 20 us dense. (Window AB2's unit, 12-16: 183-221 us, flat
from 8K to 250K tokens: the events had timed the host's twelve launches. Its times now apart: see "# times" below.)
Output: PASS / FAIL lines, COPYDRAFT lines, "COPY DRAFT GPU: ALL PASS" or "FAILED"."""
import os
import statistics
import sys

os.environ["K31_COPY"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from k31_engine import copydraft as CD  # noqa: E402

dev = torch.device("cuda")
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def reference(T, n, plen, ok, ns, D, m, maxm):
    if not ok or ns <= 0:
        return 0, [-1] * D
    best = (0, -1)
    last = T[n - 1]
    cand = np.nonzero(T[:max(n - D, 0)] == last)[0]
    for p in cand.tolist():
        k = 0
        while k < maxm and p - k >= 0 and T[p - k] == T[n - 1 - k]:
            k += 1
        if (k, p) > best:
            best = (k, p)
    k, p = best
    if k == 0 or min(k, n - plen) < m:
        return 0, [-1] * D
    return 1, [int(T[p + 1 + d]) for d in range(D)]


def host_table(a: np.ndarray) -> torch.Tensor:
    """A token table in pinned host memory, read by the GPU in place (as vLLM's UVA buffers)."""
    try:
        from vllm.v1.worker.gpu.buffer_utils import UvaBuffer
        buf = UvaBuffer(a.shape, torch.int32)
        buf.np[...] = a
        return buf.uva()
    except Exception as ex:  # noqa: BLE001
        print(f"    (vLLM's UvaBuffer not usable here: {type(ex).__name__}: {ex}; the dense table only)")
        return None


rng = np.random.default_rng(11)
for D in (7, 15):
    R, L = 8, 4096
    T = np.zeros((R, L), dtype=np.int32)
    n = np.zeros(R, dtype=np.int32)
    plen = np.zeros(R, dtype=np.int32)
    ok = np.ones(R, dtype=np.int32)
    for r in range(R):
        nn = int(rng.integers(1000, L))
        t = rng.integers(0, 60 if r % 2 else 5000, nn)
        if r % 3 == 0:
            a = int(rng.integers(10, nn // 3))
            ln = int(rng.integers(20, 120))
            t[nn - ln:] = t[a:a + ln]
        T[r, :nn] = t
        n[r] = nn
        plen[r] = int(rng.integers(0, nn - 20))
    ok[5] = 0
    idx = np.array([6, 3, -1, 0, 5, 1, 7, 2, 4], dtype=np.int64)
    ns = np.array([1, 2, 1, 1, 1, 1, 0, 1, 1], dtype=np.int32)
    want = [reference(T[r], int(n[r]), int(plen[r]), int(ok[r]), int(ns[b]), D, 8, 64) if r >= 0 else (0, [-1] * D)
            for b, r in enumerate(idx)]
    tabs = [("in GPU memory", torch.from_numpy(T).to(dev))]
    h = host_table(T)
    if h is not None:
        tabs.append(("in host memory (UVA)", h))
    for where, tab in tabs:
        prop = CD.propose(tab, torch.from_numpy(idx).to(dev), torch.from_numpy(n).to(dev), torch.from_numpy(plen).to(dev),
                          torch.from_numpy(ok).to(dev), torch.from_numpy(ns).to(dev), D)
        torch.cuda.synchronize()
        got = [(int(prop.flag[b]), prop.drafts[b].tolist()) for b in range(len(idx))]
        same = all(g[0] == w[0] and (g[1] == w[1] if w[0] else True) for g, w in zip(got, want))
        check(f"the proposal, {D} drafts, the table {where}: every row as the reference (copies in "
              f"{sum(w[0] for w in want)} of {len(idx)})", same)
    # the cache rows
    V = 163840
    values = torch.randn(R, D + 1, V, device=dev).to(torch.bfloat16)
    before = values.clone()
    drafts = torch.full((len(idx), D + 1), 5, dtype=torch.int64, device=dev)
    CD.apply(prop, drafts, values, torch.from_numpy(idx).to(dev))
    torch.cuda.synchronize()
    good = True
    for b, r in enumerate(idx.tolist()):
        if r < 0:
            continue
        if want[b][0]:
            for d in range(D):
                q = torch.softmax(values[r, d].float(), 0)
                good &= float(q[want[b][1][d]]) == 1.0
            good &= torch.equal(values[r, D], before[r, D]) and drafts[b, :D].tolist() == want[b][1]
        else:
            good &= torch.equal(values[r], before[r]) and drafts[b].tolist() == [5] * (D + 1)
    check(f"the cache rows and the drafts, {D} drafts: point masses where a copy was found, the rest as it was", good)

# times. Window AB2's unit (12-16) timed the eager form with CUDA events around its Python launches on an idle GPU: that is
# the host's launch time (12 launches, ~190 us, flat in the context's length), not the GPU's. Now apart:
#   host   the eager form's launches, wall time per step (the GPU idle between steps: as the unit read it)
#   eager  the eager form's GPU time: one step captured in a CUDA graph, replays timed (what a served step's GPU pays
#          while the host runs ahead)
#   graph  the graph form (K31_COPY_GRAPH, gstep: three kernels on persistent buffers, as inside the drafter's graph):
#          captured, replays timed, and its result checked against the reference
# Prediction (registered with the graph form, 12-16): eager 15-40 us a step; graph under 15 us at 250K tokens (dense and in
# host memory), the copy as the reference; host read only.
import time  # noqa: E402


def replay_us(fn, reps=50):
    """fn captured in a CUDA graph (after two eager warm-ups); the median replay time over `reps`, in us."""
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    return statistics.median(ts), g


for N in (8192, 65536, 250000):
    L = 262144
    t = rng.integers(0, 160000, N).astype(np.int32)
    t[N - 50:] = t[N // 2:N // 2 + 50]                          # (a copy at the end: the full path)
    T1 = np.zeros((1, L), dtype=np.int32)
    T1[0, :N] = t
    args = dict(idx_mapping=torch.tensor([0], device=dev), total_len=torch.tensor([N], dtype=torch.int32, device=dev),
                prompt_len=torch.tensor([N - 1000], dtype=torch.int32, device=dev),
                ok=torch.ones(1, dtype=torch.int32, device=dev), num_sampled=torch.ones(1, dtype=torch.int32, device=dev))
    values = torch.zeros((1, 16, 163840), dtype=torch.bfloat16, device=dev)
    for where, tab in (("dense", torch.from_numpy(T1).to(dev)), ("host", host_table(T1))):
        if tab is None:
            continue
        for D in (7, 15):
            want = reference(T1[0], N, N - 1000, 1, 1, D, 8, 64)
            scratch = torch.zeros((1, L // CD.BLOCK), dtype=torch.int64, device=dev)
            drafts = torch.zeros((1, 16), dtype=torch.int64, device=dev)

            def eager():
                prop = CD.propose(tab, scratch=scratch, D=D, **args)
                CD.apply(prop, drafts, values, args["idx_mapping"])
            eager()
            torch.cuda.synchronize()
            hs = []
            for i in range(30):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                eager()
                hs.append((time.perf_counter() - t0) * 1e6)
            torch.cuda.synchronize()
            ge, _ = replay_us(eager)
            st = {"tok": tab, "total": args["total_len"], "plen": args["prompt_len"], "ok": args["ok"],
                  "on": torch.ones(1, dtype=torch.int32, device=dev), "scratch": torch.zeros_like(scratch),
                  "flag": torch.zeros(1, dtype=torch.int32, device=dev),
                  "drafts": torch.zeros((1, 16), dtype=torch.int64, device=dev), "cnt": torch.zeros(2, dtype=torch.int64, device=dev)}
            sidx = torch.zeros(D, dtype=torch.int64, device=dev)          # (one batch row, request 0, at stride D)
            out = torch.full((1, 16), 5, dtype=torch.int64, device=dev)
            gg, _ = replay_us(lambda: CD.gstep(1, sidx, D, D, out, values, st))
            got = (int(st["flag"][0]), out[0, :D].tolist())
            okg = got[0] == want[0] and (got[1] == want[1] if want[0] else True)
            print(f"COPYDRAFT {N} tokens, {where}, D {D}: host {statistics.median(hs):.1f} us a step (the eager form's "
                  f"launches); GPU: eager {ge:.1f} us, graph {gg:.1f} us; copy found {got[0]}", flush=True)
            check(f"{N} tokens {where}, D {D}: the graph form's copy as the reference", okg, f"{got[0]} {got[1][:4]}")
            if N == 250000:
                check(f"{N} tokens {where}, D {D}: the graph form under 15 us a step", gg < 15.0, f"{gg:.1f} us")

print(f"COPY DRAFT GPU: {'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}", flush=True)
sys.exit(1 if fails else 0)
