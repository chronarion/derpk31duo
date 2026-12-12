"""MegaMoE at decode size against its number of distinct experts, with and without the K build's blocks (C1 all-token
head, C3 few-CTA combine), on a quiet GB300: the K build of the fork's headers in the engine's form (as k_test.py:
one bank through vLLM's DeepGemmMegaMoEExperts, its 6-bit coded twin attached with the K31X block). One call of T
rows (default 5: one request's verify block) over nd distinct experts, min(5, nd) picks per row cycling over them
(the other picks cut, as the plan leaves a row's non-resident and capped picks), vLLM's prep before every call; times
from CUDA-graph replays of back-to-back calls (k31_fork_common.timeit: min / median of 40 replays).
env: E (128), T (5), NDS (4,10,13,20), TMAX (64). Run by tests/fork/run_k.sh with SCRIPT=u4_mm.py.
Prints one line per nd: base (block off) and C1+C3 (and each alone), us per call."""
import os
import sys

os.environ["K31_MM_ALLT"] = "1"            # sf6rows.attach makes room for the K31X block and writes it
os.environ.setdefault("EXL3_I8_PDL", "1")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_fork_common as c  # noqa: E402

ENGINE = os.environ.get("ENGINE", "/engine")
sys.path.insert(0, ENGINE)
from k31_engine import k31x, sf6, sf6rows  # noqa: E402

E = int(os.environ.get("E", "128"))
T = int(os.environ.get("T", "5"))
TMAX = int(os.environ.get("TMAX", "64"))
NDS = [int(x) for x in os.environ.get("NDS", "4,10,13,20").split(",") if x]
dev = c.dev
g = torch.Generator(device=dev).manual_seed(41)
dg, desc = c.import_dg()
print(f"device {torch.cuda.get_device_name(0)}; headers: {desc}; nvidia-smi before: {c.smi()}", flush=True)
k31x.header_check("/tmp/k31-fork-root/include/deep_gemm")
group = c.init_group(29614)
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

exp = c.make_experts(E, g, TMAX, "u4.experts", scale_lo=120, scale_hi=123)
b4 = c.bank(exp)
symm = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")


class Rows:
    pass


tw = Rows()
tw.w13_weight, tw.w13_weight_scale, tw.w2_weight, tw.w2_weight_scale = b4
tw._kernel_kwargs = dict(exp._kernel_kwargs)
sf6rows.attach(tw, sf6.encode(b4[1]), sf6.encode(b4[3]))
buf, tbl = tw._k31_sf6_ctl


def call(x, ids, w, y):
    prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])
    dg.fp8_fp4_mega_moe(y, (tw.w13_weight, tw.w13_weight_scale), (tw.w2_weight, tw.w2_weight_scale), symm,
                        fast_math=True, **tw._kernel_kwargs)


for nd in NDS:
    ids = c.make_ids(T, E, nd, min(5, nd), g, "cyc")
    x = torch.randn(T, c.H, dtype=torch.bfloat16, device=dev, generator=g)
    w = torch.where(ids >= 0, torch.softmax(torch.randn(T, c.K, device=dev, generator=g), -1).float(), torch.zeros(T, c.K, device=dev))
    y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
    res = []
    for flags, name in ((None, "base"), (k31x.ALLT, "C1"), (k31x.FEW_COMBINE, "C3"), (k31x.ALLT | k31x.FEW_COMBINE, "C1+C3")):
        if flags is None:
            buf[11] &= ~k31x.CTL_BIT
        else:
            buf[11] |= k31x.CTL_BIT
            k31x.write(tbl, flags)
        mn, md = c.timeit(lambda: call(x, ids, w, y))
        res.append((name, mn, md))
    buf[11] |= k31x.CTL_BIT
    k31x.write(tbl, 0)
    n_d = int(torch.unique(ids[ids >= 0]).numel())
    print(f"U4 T={T} nd={nd} ({n_d} distinct, {int((ids >= 0).sum())} picks): " +
          ", ".join(f"{n} {mn:.1f}/{md:.1f}" for n, mn, md in res) +
          f" us (min/median per call, prep included); K (C1+C3) - base {res[3][1] - res[0][1]:+.1f} us", flush=True)
print(f"nvidia-smi after: {c.smi()}", flush=True)
print("U4: DONE", flush=True)
