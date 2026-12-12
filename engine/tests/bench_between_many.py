"""What the stretch between forwards costs with several conversations (docs/between-many.md), piece by piece, one GB300 otherwise
idle, no model: random weights and states of the served shapes.
  1. the drafter's five layers' int8 linears (20 GEMVs, none of them in the L2), and the heads' halves, at 4 - 40 rows;
  2. the KDA commit (csrc/kdacommit.cu, a station's 48 heads) for 1 - 8 conversations keeping two tokens each;
  3. the linears with the commit beside them on a side stream, as the engine runs them, at the rows of 1, 2, 4 and 8 conversations with
     four drafted positions each and with fewer (K31_DRAFT_FEW).
   engine/tests/run_unit.sh between-many bench_between_many.py          (about 2 minutes; ~16 GB of HBM)"""
import os
import statistics
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["K31_COMMIT_CUDA"] = "1"
import torch  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops import recoverssm as R  # noqa: E402

from k31_engine import kdacommit, w8i  # noqa: E402

dev = torch.device("cuda")
gen = torch.Generator(device=dev).manual_seed(5)
randn = lambda *s: torch.randn(*s, device=dev, generator=gen)                              # noqa: E731


def us(fn, reps=25):
    ts = []
    fn()
    torch.cuda.synchronize()
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(2_000_000)                         # (~1 ms: the launches queue up behind it)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts[3:])


def graph(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


# ---- 1. the linears
SHAPES = [(8192, 7168), (7168, 6144), (28672, 7168), (7168, 14336)]
ROWS = (4, 6, 8, 16, 24, 32, 40)
ws = [(s, w8i.I8W(randn(*s).mul_(0.02).to(torch.bfloat16))) for _ in range(5) for s in SHAPES]
xs = {k: randn(max(ROWS), k).to(torch.bfloat16) for k in {s[1] for s in SHAPES}}
ys = {s: torch.empty(max(ROWS), s[0], dtype=torch.bfloat16, device=dev) for s in SHAPES}


def layers5(T):
    for s, w in ws:
        w(xs[s[1]][:T], out=ys[s][:T])


graphs = {T: graph(lambda T=T: layers5(T)) for T in ROWS}
print("BETWEEN MANY five layers' linears, us: " + ", ".join(f"{T} rows {us(graphs[T].replay):.0f}" for T in ROWS), flush=True)
half = [w8i.I8W(randn(81920, 7168).mul_(0.02).to(torch.bfloat16)) for _ in range(2)]
bf = randn(81920, 7168).mul_(0.02).to(torch.bfloat16)
yh = torch.empty(max(ROWS), 81920, dtype=torch.bfloat16, device=dev)


def head(T):
    for w in half:
        w(xs[7168][:T], out=yh[:T])


gh = {T: graph(lambda T=T: head(T)) for T in ROWS}
print("BETWEEN MANY a head's half, int8, us: " + ", ".join(f"{T} rows {us(gh[T].replay) / 2:.0f}" for T in ROWS), flush=True)
print("BETWEEN MANY a head's half, BF16, us: " + ", ".join(
    f"{T} rows {us(lambda T=T: torch.mm(xs[7168][:T], bf.t(), out=yh[:T])):.0f}" for T in (8, 16, 24, 40)), flush=True)
fc = [w8i.I8W(randn(7168, 35840).mul_(0.02).to(torch.bfloat16)) for _ in range(2)]
xf, yf = randn(40, 35840).to(torch.bfloat16), torch.empty(40, 7168, dtype=torch.bfloat16, device=dev)
gf = {T: graph(lambda T=T: [w(xf[:T], out=yf[:T]) for w in fc]) for T in ROWS}
print("BETWEEN MANY the context projection, us: " + ", ".join(f"{T} rows {us(gf[T].replay) / 2:.0f}" for T in ROWS), flush=True)
del half, bf, fc, gh, gf

# ---- 2. the commit
L, H, K, Q, SLOTS, REQS = 69, 96, 128, 5, 9, 8
DIM = H * K


class Layer:
    gate_lower_bound, local_num_heads, head_dim = -5.0, H, K

    def __init__(self):
        n = 3 + Q - 1
        self.kv_cache = [randn(SLOTS, n, 3 * DIM).to(torch.bfloat16), 0.1 * randn(SLOTS, H, K, K)]
        self.recoverssm_records = types.SimpleNamespace(correction=0.1 * randn(REQS, H, Q, K),
                                                        key_gate=randn(REQS, H, Q, 2 * K).to(torch.bfloat16))
        self.A_log, self.dt_bias = torch.rand(H, device=dev, generator=gen) * 2 - 1, randn(DIM)


layers = [Layer() for _ in range(L)]
ctx = R.KDARecoverSSMCommitContext.create(layers, spec_query_len=Q, max_num_reqs=REQS)
kdacommit.patch(R)
why = kdacommit.check(ctx)
print(f"BETWEEN MANY the commit's layout: {'the served one' if why is None else why}", flush=True)
st = kdacommit._static(ctx)
slots = torch.arange(1, REQS + 1, dtype=torch.int32, device=dev)
ctx.commit_lens[:REQS], ctx.final_state_indices[:REQS] = 2, slots
ctx.boundary_state_indices[:REQS], ctx.boundary_recovery_lens[:REQS] = 0, 0


def commit(reqs, blocks):
    st.blocks = blocks
    kdacommit.launch(st, slots, reqs, 0, 48)


for blocks in (152, 76):
    print(f"BETWEEN MANY the commit, 48 heads, {blocks} blocks, us: " + ", ".join(
        f"{r} conversations {us(lambda r=r: commit(r, blocks)):.0f}" for r in (1, 2, 4, 8)), flush=True)

# ---- 3. the linears with the commit beside them
side = torch.cuda.Stream()


def beside(g, reqs, blocks):
    def run():
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            commit(reqs, blocks)
        g.replay()
        main.wait_stream(side)
    return run


for reqs, rows in ((1, (4,)), (2, (8, 6)), (4, (16, 8, 4)), (8, (32, 16, 8))):
    for T in rows:
        print(f"BETWEEN MANY {reqs} conversations, {T} drafter rows, us: the linears alone {us(graphs[T].replay):.0f}; with the "
              f"commit on 152 blocks {us(beside(graphs[T], reqs, 152)):.0f}, on 76 {us(beside(graphs[T], reqs, 76)):.0f}", flush=True)
print("BETWEEN MANY: DONE", flush=True)
