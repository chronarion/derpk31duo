"""K31_COMMIT_CAP's unit (docs/between-forwards.md item 1) on the GB300: RecoverSSM's Triton KDA commit at the served
shape (69 layers x 96 heads, FP32 128 x 128 pages, one request committing 3 tokens, the align mode's boundary write)
beside a stand-in for the DSpark drafter (one CUDA graph of int8 GEMVs, k31i8 through w8i.I8W, at T rows: five layers
of four GEMVs, then a 163,840-row GEMV, ~1 ms like the served drafter's 22 GEMVs and its vocabulary projection).
  alone    the drafter stand-in; the stock commit; the capped commit at P = CAPS programs per value block
  serial   the drafter then the stock commit on one stream (what FC3's k2 trace shows)
  overlap  the commit on a second stream enqueued first, the drafter on the first (COMMIT_SIDE's order), joined: the
           stock commit (it fills every SM) and each cap
  bits     the capped commit's states (final and boundary slots, every layer) against the stock commit's, bit for bit
Times are CUDA-graph replays (one graph per form, the fork and join inside it), median of REPS, us.
env: CAPS (8,16,32,64), T (5), REPS (100), K31_I8_LIB (/engine/band/k31i8.so)
   python3 tests/bench_commit_overlap.py      (in the image, a GB300)"""
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
from k31_engine import commitcap, w8i  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops import recoverssm as R  # noqa: E402

CAPS = [int(v) for v in os.environ.get("CAPS", "8,16,32,64").split(",")]
T = int(os.environ.get("T", "5"))
REPS = int(os.environ.get("REPS", "100"))
L, H, V, K, Q, SLOTS = 69, 96, 128, 128, 5, 4
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(11)
fails = []

# the commit's inputs (one request: source slot 1, final 2, boundary 3, 3 tokens committed, 2 before the boundary)
states = [torch.randn(SLOTS, H, V, K, device=dev, generator=g) for _ in range(L)]
cors = [torch.randn(1, H, Q, V, device=dev, generator=g) for _ in range(L)]
kgs = [torch.randn(1, H, Q, 2 * K, device=dev, generator=g).to(torch.bfloat16) for _ in range(L)]
A_log = torch.randn(L, H, device=dev, generator=g) * 0.3
dt = torch.randn(L, H, K, device=dev, generator=g) * 0.1


def addrs(ts):
    return torch.tensor([t.data_ptr() for t in ts], dtype=torch.int64, device=dev)


def bstrides(ts):
    return torch.tensor([t.stride(0) for t in ts], dtype=torch.int64, device=dev)


s_addr, s_str = addrs(states), bstrides(states)
c_addr, c_str, k_addr, k_str = addrs(cors), bstrides(cors), addrs(kgs), bstrides(kgs)
idx = {n: torch.tensor([v], dtype=torch.int32, device=dev) for n, v in
       (("state", 1), ("lens", 3), ("final", 2), ("boundary", 3), ("brl", 2))}
capped = commitcap.build(R)


def commit(cap=None):
    grid = (V // 32, 1, L * H)
    args = (states[0], s_addr, s_str, cors[0], c_addr, c_str, kgs[0], k_addr, k_str, A_log, dt, idx["state"],
            idx["lens"], idx["final"], idx["boundary"], idx["brl"], 0.0, 0, states[0].stride(1), states[0].stride(2),
            states[0].stride(3), cors[0].stride(1), cors[0].stride(2), cors[0].stride(3), kgs[0].stride(1),
            kgs[0].stride(2), kgs[0].stride(3), A_log.stride(0), A_log.stride(1), dt.stride(0), dt.stride(1),
            dt.stride(2), idx["state"].stride(0))
    kw = dict(K=K, V=V, BK=K, BV=32, NUM_HEADS=H, USE_LOWER_BOUND=False, ALIGN_MODE=True, num_warps=4, num_stages=2)
    if cap is None:
        R._commit_kda_state_kernel[grid](*args, **kw)
    else:
        capped[(grid[0], grid[1], min(grid[2], cap))](*args, NUM_LH=grid[2], H0=0, NH=H, **kw)


# the drafter stand-in: five layers of four int8 GEMVs, then the vocabulary-sized one
shapes = [(9216, 7168), (28672, 7168), (7168, 14336), (12288, 7168)] * 5 + [(163840, 7168)]
gemvs = [w8i.I8W((torch.randn(n, kk, device=dev, generator=g) * 0.02).to(torch.bfloat16)) for n, kk in shapes]
xs = {kk: torch.randn(T, kk, device=dev, generator=g).to(torch.bfloat16) for kk in (7168, 14336)}
ys = [torch.empty(T, n, dtype=torch.bfloat16, device=dev) for n, kk in shapes]


def drafter():
    for gm, (n, kk), y in zip(gemvs, shapes, ys):
        gm(xs[kk], y)


side = torch.cuda.Stream()


def graph(fn):
    s0 = torch.cuda.Stream()
    s0.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s0):
        for _ in range(3):
            fn()                                          # JIT, workspaces
    torch.cuda.current_stream().wait_stream(s0)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fn()
    return gr


def timed(gr):
    for _ in range(10):
        gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts)


def overlap(cap):
    def fn():
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            commit(cap)                                   # enqueued first, as COMMIT_SIDE's side stream is
        drafter()
        main.wait_stream(side)
    return fn


res = {}
res["drafter"] = timed(graph(drafter))
res["commit stock"] = timed(graph(lambda: commit(None)))
for c in CAPS:
    res[f"commit cap {c}"] = timed(graph(lambda c=c: commit(c)))
res["serial"] = timed(graph(lambda: (drafter(), commit(None))))
res["overlap stock"] = timed(graph(overlap(None)))
for c in CAPS:
    res[f"overlap cap {c}"] = timed(graph(overlap(c)))
print(f"CCO alone: drafter stand-in {res['drafter']:.1f} us (T {T}, {len(shapes)} GEMVs); commit stock "
      f"{res['commit stock']:.1f}; " + ", ".join(f"cap {c} {res[f'commit cap {c}']:.1f}" for c in CAPS), flush=True)
print(f"CCO serial (drafter, then the stock commit): {res['serial']:.1f} us", flush=True)
best = min(CAPS, key=lambda c: res[f"overlap cap {c}"])
print(f"CCO overlap: stock {res['overlap stock']:.1f} us ({res['overlap stock'] - res['serial']:+.1f} against serial); "
      + ", ".join(f"cap {c} {res[f'overlap cap {c}']:.1f}" for c in CAPS)
      + f"; best cap {best}: {res[f'overlap cap {best}'] - res['serial']:+.1f} us against serial, "
      f"{res[f'overlap cap {best}'] - res['drafter']:+.1f} over the drafter alone", flush=True)

# bits: the capped commit's states against the stock commit's (fresh inputs each)
base = [s.clone() for s in states]
outs = {}
for cap in [None] + CAPS:
    for s, b in zip(states, base):
        s.copy_(b)
    commit(cap)
    torch.cuda.synchronize()
    outs[cap] = [s[2:4].clone() for s in states]          # the final and boundary slots
same = {c: all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(outs[None], outs[c])) for c in CAPS}
changed = sum(int((o != b[2:4]).sum()) for o, b in zip(outs[None], base))
print(f"CCO bits: capped = stock, bit for bit: " + ", ".join(f"cap {c} {'yes' if v else 'NO'}" for c, v in same.items())
      + f" (the commit wrote {changed} values)", flush=True)
if not all(same.values()) or changed == 0:
    fails.append("bits")
print(f"CCO TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}", flush=True)
sys.exit(1 if fails else 0)
