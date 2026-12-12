"""U4C (round 7, item 1): MegaMoE at decode size against its number of distinct experts with the served headers
(overlay/megamoe_k31: run_k.sh OVERLAY=..., no K build) and 6-bit scale codes as served (sf6rows.attach, no K31X
block), each call reading experts the previous call did not (COLD, the served case: 92 layers of different experts lie
between two calls of a layer) and, for contrast, every call the same experts (WARM, as U4 timed it: up to ~7 experts'
weights, 17 MB each, can stay in the GB300's L2 between back-to-back calls).
One call: T rows (default 5), PICKS picks per row (default 8) cycling over the call's nd distinct experts, the rest
cut; vLLM's prep before every call; times from CUDA-graph replays of back-to-back calls (k31_fork_common.timeit: min
/ median of 40 replays), each replay a fixed sequence of GRAPH_CALLS calls over disjoint expert sets (COLD) or one set.
env: E (experts in the bank, default 512: 8.7 GB), T, PICKS, NDS (10,13,16,20,24). Run by tests/fork/run_k.sh with
SCRIPT=u4c_mm.py OVERLAY=<engine>/overlay/megamoe_k31. Prints per nd: cold and warm us per call, then the least-squares
line of each (us = a + b nd) over NDS.
MMD=1 (OVERLAY=<engine>/overlay/megamoe_k31_mmd, docs/mmd-design.md): two arms in one run, K2's code (the K31X block's
control bit off) and MM-D (on), every call after a copy of its task table (k31_engine/mmdtab.build) into the layer's
K31X block, in both arms, so the copy costs both the same."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_fork_common as c  # noqa: E402

ENGINE = os.environ.get("ENGINE", "/engine")
sys.path.insert(0, ENGINE)
MMD = os.environ.get("MMD", "0") == "1"
if MMD:
    os.environ["K31_MM_D"] = "1"            # sf6rows.attach: the K31X block with MM-D's part, the MMD flag
from k31_engine import k31x, mmdtab, sf6, sf6rows  # noqa: E402,F401

E = int(os.environ.get("E", "512"))
T = int(os.environ.get("T", "5"))
PICKS = int(os.environ.get("PICKS", "8"))
TMAX = int(os.environ.get("TMAX", "64"))
NDS = [int(x) for x in os.environ.get("NDS", "10,13,16,20,24").split(",") if x]
dev = c.dev
g = torch.Generator(device=dev).manual_seed(43)
dg, desc = c.import_dg()
print(f"device {torch.cuda.get_device_name(0)}; headers: {desc}; E {E}, T {T}, {PICKS} picks per row; "
      f"nvidia-smi before: {c.smi()}", flush=True)
group = c.init_group(29615)
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

exp = c.make_experts(E, g, TMAX, "u4c.experts", scale_lo=120, scale_hi=123)
b4 = c.bank(exp)
symm = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")


class Rows:
    pass


tw = Rows()
tw.w13_weight, tw.w13_weight_scale, tw.w2_weight, tw.w2_weight_scale = b4
tw._kernel_kwargs = dict(exp._kernel_kwargs)
sf6rows.attach(tw, sf6.encode(b4[1]), sf6.encode(b4[3]))
if MMD:
    _buf, _tbl = tw._k31_sf6_ctl
    TABLE = k31x.table(_tbl)
ARMS = ("k2", "mmd") if MMD else ("",)


def call(x, ids, w, y):
    prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])
    dg.fp8_fp4_mega_moe(y, (tw.w13_weight, tw.w13_weight_scale), (tw.w2_weight, tw.w2_weight_scale), symm,
                        fast_math=True, **tw._kernel_kwargs)


def fit(pts):
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx > 0 else 0.0
    return my - b * mx, b


res = {(kind, arm): [] for kind in ("cold", "warm") for arm in ARMS}
for nd in NDS:
    calls = c.GRAPH_CALLS
    sets = max(1, min(calls, E // nd))                  # disjoint expert sets for the cold sequence
    perm = torch.randperm(E, device=dev, generator=g)
    xs, ws, idss = [], [], []
    for j in range(sets):
        ids = c.make_ids(T, nd, nd, min(PICKS, nd), g, "cyc")      # rows 0..nd-1, then shifted onto set j
        ids = torch.where(ids >= 0, perm[(ids.clamp_min(0) + j * nd) % E], ids)
        x = torch.randn(T, c.H, dtype=torch.bfloat16, device=dev, generator=g)
        w = torch.where(ids >= 0, torch.softmax(torch.randn(T, c.K, device=dev, generator=g), -1).float(),
                        torch.zeros(T, c.K, device=dev))
        xs.append(x); ws.append(w); idss.append(ids)
    tabs = [mmdtab.build(i_, w_, 0).to(dev) for i_, w_ in zip(idss, ws)] if MMD else None
    y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
    k = [0]

    def cold():
        j = k[0] % sets
        k[0] += 1
        if MMD:
            TABLE.copy_(tabs[j])
        call(xs[j], idss[j], ws[j], y)

    def warm():
        if MMD:
            TABLE.copy_(tabs[0])
        call(xs[0], idss[0], ws[0], y)

    n_d = int(torch.unique(idss[0][idss[0] >= 0]).numel())
    for arm in ARMS:
        if MMD:                                # K2's code: the control bit off; MM-D: on (the table read)
            if arm == "mmd":
                _buf[11] |= k31x.CTL_BIT
            else:
                _buf[11] &= ~k31x.CTL_BIT
        mc, dc = c.timeit(cold)
        mw, dw = c.timeit(warm)
        res[("cold", arm)].append((nd, dc)); res[("warm", arm)].append((nd, dw))
        print(f"U4C{' ' + arm if arm else ''} T={T} nd={nd} ({n_d} distinct, {int((idss[0] >= 0).sum())} picks; {sets} "
              f"disjoint sets): cold {mc:.1f}/{dc:.1f}, warm {mw:.1f}/{dw:.1f} us (min/median per call, prep included)",
              flush=True)
for (kind, arm), pts in res.items():
    if len(pts) >= 2:
        a, b = fit(pts)
        print(f"U4C fit {kind}{' ' + arm if arm else ''}: {a:.1f} + {b:.2f} n us per call (prep included; medians "
              f"over NDS {NDS})", flush=True)
print(f"nvidia-smi after: {c.smi()}", flush=True)
print("U4C: DONE", flush=True)
