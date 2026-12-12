"""The pieces of the stretch between two forwards, each on the stream it has in the engine, with torch's profiler started and
stopped over them again and again: does anything fault (L15c's station A did, 0.4 s into a trace)? No model; random weights.
  main    the verify head's half (int8 GEMV, 5 rows), ten small kernels, the drafter stand-in from a CUDA graph (20 GEMVs,
          a branch of five small kernels beside the first, the drafter head's half, four Markov GEMVs)
  side    forked after the half head: the context projection (257 MB int8, 147 MB BF16); then the KDA commit (vLLM's plan,
          csrc/kdacommit.cu on 48 heads of 69 layers, the accepted count another one each step) and ten small kernels
  side 2  a tick's 15 merges, side 3 its uploads (pinned memory -> HBM)
REPS times: PLAIN steps, then STEPS steps with the profiler on (its first step right behind start()). Every GEMV's output
must be the first step's, bit for bit.
  engine/tests/run_unit.sh betweenprof test_between_prof.py [REPS=4 PLAIN=40 STEPS=120 ONLY=commit,project,drafter,merge PROF=1]
Output: BETWEEN lines, "BETWEEN PROF: ALL PASS" or "FAILED"."""
import os
import sys
import time
import types
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["K31_COMMIT_CUDA"] = "1"
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops import recoverssm as R  # noqa: E402

from k31_engine import commitcap, kdacommit, w8i  # noqa: E402

ENV = lambda n, d: int(os.environ.get(n, str(d)))                                         # noqa: E731
REPS, PLAIN, STEPS, SCALE = ENV("REPS", 4), ENV("PLAIN", 40), ENV("STEPS", 120), ENV("SCALE", 1)
ONLY = os.environ.get("ONLY", "commit,project,drafter,merge").split(",")
PROF = ENV("PROF", 1)                                                    # 0: no profiler (under compute-sanitizer)
dev = torch.device("cuda")
L, H, K, Q, SLOTS = ENV("LAYERS", 69), 96, 128, 5, 3
DIM, T = H * K, 5
gen = torch.Generator(device=dev).manual_seed(5)
fails = []


def randn(*s):
    return torch.randn(*s, device=dev, generator=gen)


def i8(n, k):
    return w8i.I8W(randn(n // SCALE // 64 * 64, k).mul_(0.02).to(torch.bfloat16))


class Layer:
    gate_lower_bound, local_num_heads, head_dim = -5.0, H, K

    def __init__(self):
        self.kv_cache = [randn(SLOTS, 3 + Q - 1, 3 * DIM).to(torch.bfloat16), 0.1 * randn(SLOTS, H, K, K)]
        self.recoverssm_records = types.SimpleNamespace(correction=0.001 * randn(1, H, Q, K),
                                                        key_gate=randn(1, H, Q, 2 * K).to(torch.bfloat16))
        self.A_log, self.dt_bias = torch.rand(H, device=dev, generator=gen) * 2 - 1, randn(DIM)


main = torch.cuda.current_stream()
side, up, cp, br = (torch.cuda.Stream() for _ in range(4))
if "commit" in ONLY:
    ctx = R.KDARecoverSSMCommitContext.create([Layer() for _ in range(L)], spec_query_len=Q, max_num_reqs=4)
    kdacommit.patch(R)
    commitcap.own_heads = lambda h: (0, 48)
    slots, qsl = torch.tensor([1], dtype=torch.int32, device=dev), torch.tensor([0, Q], dtype=torch.int32, device=dev)
small = torch.zeros(4096, dtype=torch.int32, device=dev)
small2 = torch.zeros(4096, dtype=torch.int32, device=dev)
head = i8(81920, 7168)
x5 = randn(T, 7168).to(torch.bfloat16)
out = {"head": torch.empty(T, head.N, dtype=torch.bfloat16, device=dev)}
if "project" in ONLY:
    fc, kvw = i8(7168, 35840), randn(10240, 7168).mul_(0.02).to(torch.bfloat16)
    aux, out["kv"] = [randn(T, 7168).to(torch.bfloat16) for _ in range(5)], torch.empty(T, 10240, dtype=torch.bfloat16, device=dev)
    stage = torch.empty(T, 35840, dtype=torch.bfloat16, device=dev)
if "drafter" in ONLY:
    shapes = [(8192, 7168), (7168, 6144), (28672, 7168), (7168, 14336)]
    ws = {s: i8(*s) for s in shapes}
    xs = {k: randn(4, k).to(torch.bfloat16) for k in {s[1] for s in shapes}}
    for s in shapes:
        out[f"draft {s}"] = torch.empty(4, ws[s].N, dtype=torch.bfloat16, device=dev)
    out["draft head"] = torch.empty(4, head.N, dtype=torch.bfloat16, device=dev)
    mk = i8(163840, 512)
    xm, out["markov"] = randn(1, 512).to(torch.bfloat16), torch.empty(1, mk.N, dtype=torch.bfloat16, device=dev)

    def drafter():
        br.wait_stream(main)
        with torch.cuda.stream(br):
            for _ in range(5):
                small2.add_(1)
            ev = torch.cuda.Event()
            ev.record(br)
        for i in range(5):
            for s in shapes:
                ws[s](xs[s[1]], out=out[f"draft {s}"])
                if i == 0 and s == shapes[0]:
                    main.wait_event(ev)
        head(xs[7168], out=out["draft head"])
        for _ in range(4):
            mk(xm, out=out["markov"])
    drafter()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        drafter()
if "merge" in ONLY:
    from k31_engine import stager2 as S
    N13, N2, KQ13, KQ2 = 6144, 3584, 28, 24
    C13, C2, S13, S2 = N13 * KQ13 * 32, N2 * KQ2 * 32, N13 * KQ13 * 4, N2 * KQ2 * 4
    geo = [0, 1, N13, N2, KQ13, KQ2, C13 // S.CHUNK, C2 // S.CHUNK, S13 // S.CHUNK, S2 // S.CHUNK, S.CHUNK, S.CHUNK]
    sm = S._module()
    recs = [torch.randint(0, 256, (C13 + C2 + S13 + S2,), dtype=torch.uint8, device=dev, generator=gen) for _ in range(6)]
    host = [r.cpu().pin_memory() for r in recs[:3]]
    rows = [[torch.empty(n, dtype=torch.uint8, device=dev) for n in (2 * C13, 2 * C2, S13, S2)] for _ in range(4)]
flight = deque()


def step(i):
    if len(flight) >= 2:                                               # (two steps in flight, as the engine's)
        flight.popleft().synchronize()
    main.wait_stream(side)
    head(x5, out=out["head"])
    if "project" in ONLY:
        side.wait_stream(main)
        with torch.cuda.stream(side):
            torch.cat(aux, dim=-1, out=stage)
            h = fc(stage)
            out["kv"].copy_(F.linear(h[:, :7168] if SCALE == 1 else x5, kvw))
    if "merge" in ONLY:
        up.wait_stream(main)
        with torch.cuda.stream(up):
            for k in range(15):
                sm.merge(recs[k % 3].data_ptr(), recs[3 + k % 3].data_ptr(), [t.data_ptr() for t in rows[k % 4]], geo, 152)
        with torch.cuda.stream(cp):
            for k in range(8):
                recs[k % 3].copy_(host[k % 3], non_blocking=True)
    for _ in range(10):
        small.add_(1)
    ev = torch.cuda.Event()
    ev.record(main)
    flight.append(ev)                                                  # (the sampled tokens are known here)
    if "commit" in ONLY:
        acc = torch.full((1,), 1 + i % 5, dtype=torch.int32, device=dev)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            ctx.commit(acc, slots, qsl)
            for _ in range(10):
                small2.add_(1)
        acc.record_stream(side)
    if "drafter" in ONLY:
        graph.replay()


t0 = time.time()
step(0)
torch.cuda.synchronize()
ref = {k: v.clone() for k, v in out.items()}
n = 0
for rep in range(REPS):
    for i in range(PLAIN):
        step(n)
        n += 1
    p = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=False)
    if PROF:
        p.start()
    t1 = time.time()
    for i in range(STEPS):
        step(n)
        n += 1
    torch.cuda.synchronize()
    t2 = time.time()
    ks = []
    if PROF:
        p.stop()
        ks = [e.name() for e in p.profiler.kineto_results.events() if str(e.device_type()).endswith("CUDA")]
    same = [k for k in out if not torch.equal(out[k].view(torch.int16), ref[k].view(torch.int16))]
    if same:
        fails.append(f"rep {rep}: {same} differ")
    print(f"BETWEEN rep {rep}: {STEPS} steps traced in {1e3 * (t2 - t1) / STEPS:.2f} ms each, {len(ks)} GPU events, "
          f"{sum('kdacommit' in k for k in ks)} commits, {sum('merge' in k for k in ks)} merges; outputs "
          f"{'as the first step' if not same else 'DIFFER: ' + str(same)}", flush=True)
    del p
print(f"BETWEEN {n} steps in {time.time() - t0:.0f} s")
print("BETWEEN PROF: " + ("ALL PASS" if not fails else f"FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
