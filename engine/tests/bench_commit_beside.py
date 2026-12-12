"""K31_COMMIT_CUDA_BLOCKS: how wide the KDA commit's kernel should be where it runs beside the drafter (docs/kda-commit.md). One
block takes 217 KB of an SM's shared memory, so while it runs no GEMV block fits beside it: on all 152 SMs it holds the
drafter's first GEMV back. The commit of 48 heads x 69 layers on 152 .. 16 blocks, on a side stream, beside a stand-in for the
drafter's graph (five layers of four int8 GEMVs with small kernels between them, the head's half): the graph's time, the
commit's own time, with 15 promotion merges' worth of copies on a third stream and without.
  engine/tests/run_unit.sh commitbeside bench_commit_beside.py      (~1.5 minutes; ~6 GB)"""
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
L, H, K, Q, SLOTS = 69, 96, 128, 5, 2
DIM = H * K
gen = torch.Generator(device=dev).manual_seed(7)


def randn(*s):
    return torch.randn(*s, device=dev, generator=gen)


class Layer:
    gate_lower_bound, local_num_heads, head_dim = -5.0, H, K

    def __init__(self):
        self.kv_cache = [randn(SLOTS, 3 + Q - 1, 3 * DIM).to(torch.bfloat16), 0.1 * randn(SLOTS, H, K, K)]
        self.recoverssm_records = types.SimpleNamespace(correction=0.001 * randn(1, H, Q, K),
                                                        key_gate=randn(1, H, Q, 2 * K).to(torch.bfloat16))
        self.A_log, self.dt_bias = torch.rand(H, device=dev, generator=gen) * 2 - 1, randn(DIM)


ctx = R.KDARecoverSSMCommitContext.create([Layer() for _ in range(L)], spec_query_len=Q, max_num_reqs=4)
st = kdacommit._static(ctx)
slots = torch.tensor([1], dtype=torch.int32, device=dev)
ctx.commit_lens[0], ctx.final_state_indices[0] = 3, 1
ctx.boundary_state_indices[0], ctx.boundary_recovery_lens[0] = 0, 0
shapes = [(8192, 7168), (7168, 6144), (28672, 7168), (7168, 14336)]
ws = {s: w8i.I8W(randn(*s).mul_(0.02).to(torch.bfloat16)) for s in shapes}
head = w8i.I8W(randn(81920, 7168).mul_(0.02).to(torch.bfloat16))
xs = {k: randn(4, k).to(torch.bfloat16) for k in {s[1] for s in shapes}}
ys = {s: torch.empty(4, s[0], dtype=torch.bfloat16, device=dev) for s in shapes}
yh = torch.empty(4, head.N, dtype=torch.bfloat16, device=dev)
small = torch.zeros(4, 7168, dtype=torch.bfloat16, device=dev)
src, dst = (torch.empty(17_500_000, dtype=torch.uint8, device=dev) for _ in range(2))


def drafter():
    for _ in range(5):
        for s in shapes:
            ws[s](xs[s[1]], out=ys[s])
            small.add_(0.0)
            small.mul_(1.0)
    head(xs[7168], out=yh)


drafter()
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    drafter()
side, side2 = torch.cuda.Stream(), torch.cuda.Stream()


def run(blocks, merges, reps=40):
    """(the graph's us, the commit's us): medians, both behind one sleep kernel, the commit launched first."""
    tg, tc = [], []
    for _ in range(reps):
        e = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        torch.cuda._sleep(2_000_000)
        main = torch.cuda.current_stream()
        e[0].record()
        if merges:
            side2.wait_stream(main)
            with torch.cuda.stream(side2):
                for _ in range(15):
                    dst.add_(src)                             # (17.5 MB read twice over, written once: a merge's traffic)
        if blocks:
            side.wait_stream(main)
            with torch.cuda.stream(side):
                e[2].record()
                st.blocks = blocks
                kdacommit.launch(st, slots, 1, 0, 48)
                e[3].record()
        g.replay()
        e[1].record()
        torch.cuda.synchronize()
        tg.append(e[0].elapsed_time(e[1]) * 1e3)
        tc.append(e[2].elapsed_time(e[3]) * 1e3 if blocks else 0.0)
    return statistics.median(tg[4:]), statistics.median(tc[4:])


for merges in (0, 1):
    base = run(0, merges)[0]
    print(f"COMMIT BESIDE{', merges too' if merges else ''}: the graph alone {base:.0f} us; with the commit on N blocks: " +
          ", ".join(f"{b}: +{t[0] - base:.0f} (commit {t[1]:.0f})" for b in (152, 114, 76, 50, 38, 24, 16)
                    for t in (run(b, merges),)), flush=True)
