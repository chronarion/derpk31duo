"""K31_JOINT_FRONT (csrc/k31front.cu front_kernel_joint, noprep.front_joint) on one GB300, bit for bit against what a
decode batch of several requests runs without it: vLLM's grouped top-k and the owner mask over the batch, unitk's plan
per verify block:
  bits    2, 3 and 4 blocks of 5 rows (and uneven ones), 60 random batches each, as test_front_gpu.py makes them
  graphs  captured and replayed on new logits: equal
  spans   CUDA-graph replays, medians: both ways
   python3 -I tests/test_front_joint_gpu.py        (mounts: /engine; K31_FRONT_LIB)   ("FRONT JOINT: ALL PASS")"""
import os
import statistics
import sys
import time
import types

os.environ.setdefault("K31_PDL", "1")
os.environ["K31_MEGAMOE_NOPREP"], os.environ["K31_NOPREP_FRONT"] = "1", "1"
os.environ["K31_STAGE_ALL"] = "1"
sys.path.insert(0, "/engine")
import torch  # noqa: E402

from k31_engine import noprep, unitk  # noqa: E402
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import fused_grouped_topk  # noqa: E402

dev = torch.device("cuda")
E, K, R = 896, 16, 64                                        # R: rows of the pending buffers (hook.PEND_ROWS)
g = torch.Generator(device="cpu").manual_seed(5)
ok = True
noprep._padding = lambda T: PAD[0][:T] if PAD[0] is not None else None
PAD = [None]


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def maps():
    perm = torch.randperm(E, generator=g)
    row = torch.full((E,), -1, dtype=torch.int32)
    row[perm[:300]] = torch.randperm(428, generator=g)[:300].int()
    bank = torch.full((E,), -1, dtype=torch.int32)
    rest = perm[300:800]
    bank[rest] = torch.arange(len(rest)).int()
    return row.to(dev), bank.to(dev), (torch.rand(E, generator=g) < 0.5).to(torch.int8).to(dev)


def logits_of(T, kind):
    x = torch.randn(T, E, generator=g) * (0.3, 1.0, 3.0, 8.0)[kind % 4]
    if kind % 5 == 1:
        x = torch.round(x * 4) / 4
    if kind % 5 == 2:
        x[0, 100:400] = 50.0
    return x.to(dev)


def pend():
    return (torch.zeros(R, K, dtype=torch.int32, device=dev), torch.zeros(R, K, dtype=torch.int64, device=dev),
            torch.zeros(1, dtype=torch.int32, device=dev))


def moe_of(row, bank, bias, o):
    st = types.SimpleNamespace(row_map=row, bank_map=bank, strong=3, resmax=o["resmax"], stage_cap=o["cap"],
                               score=torch.zeros(E, device=dev), stats=torch.zeros(4, dtype=torch.int32, device=dev),
                               pend=pend())
    return types.SimpleNamespace(experts=types.SimpleNamespace(_k31=st), num_expert_group=1, topk_group=1,
                                 moe_router_activation_func="sigmoid", moe_renormalize=True, routed_scaling_factor=2.5,
                                 gate=types.SimpleNamespace(e_score_correction_bias=types.SimpleNamespace(data=bias)))


def today(moe, lg, blocks, slots, own, o):
    st = moe.experts._k31
    w, ids = fused_grouped_topk(hidden_states=lg[:, :8], gating_output=lg, topk=K, renormalize=True,
                                e_score_correction_bias=moe.gate.e_score_correction_bias.data, num_expert_group=1,
                                topk_group=1, scoring_func="sigmoid", routed_scaling_factor=2.5)
    src = ids.int().contiguous()
    im = unitk.mask_out(src, own) if own is not None else src
    rows, stage = [], []
    for (a, b), s0 in zip(blocks, slots):
        r, s = unitk.plan(im[a:b], w[a:b], st.row_map, st.bank_map, st.strong, s0, score=st.score, stats=st.stats,
                          pend=st.pend, resmax=st.resmax, cap=st.stage_cap, row0=a,
                          psrc=src[a:b] if o["psrc"] and own is not None else None)
        rows.append(r)
        stage.append(s)
    return w, im, torch.cat(rows), torch.stack([s[:16] for s in stage])


def joint(moe, lg, blocks, slots, own, o):
    return noprep.front_joint(moe, blocks, [lg[a:b] for a, b in blocks], slots, lg.shape[0], mine=own,
                              psrc=o["psrc"] and own is not None)


def same(x, y):
    return torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


NAMES = ("weights", "ids", "rows", "stage", "pending ids", "pending weights", "pending rows", "counts")
CUTS = {2: [(0, 5), (5, 10)], 3: [(0, 5), (5, 10), (10, 15)], 4: [(0, 5), (5, 10), (10, 15), (15, 20)],
        5: [(0, 5), (5, 8)], 6: [(0, 1), (1, 6), (6, 14)]}
for key, blocks in CUTS.items():
    bad, staged, routed = {}, 0, 0
    T = blocks[-1][1]
    for c in range(60):
        row, bank, own = maps()
        bias = ((torch.randn(E, generator=g) * 0.05) if c % 2 else torch.zeros(E)).to(dev)
        o = {"psrc": c % 3 != 0, "cap": (None, 16, 2, 4)[c % 4], "resmax": (16, 12, 6)[c % 3]}
        lg, m = logits_of(T, c), own if c % 6 != 5 else None
        slots = [16 * ((c + j) % 8) for j in range(len(blocks))]
        ma, mb = moe_of(row, bank, bias, o), moe_of(row, bank, bias, o)
        ra, rb = today(ma, lg, blocks, slots, m, o), joint(mb, lg, blocks, slots, m, o)
        torch.cuda.synchronize()
        A = list(ra) + [*ma.experts._k31.pend, ma.experts._k31.stats]
        B = list(rb) + [*mb.experts._k31.pend, mb.experts._k31.stats]
        staged += int((ra[3] >= 0).sum())
        routed += int((ra[2] >= 0).sum())
        for nm, x, y in zip(NAMES, A, B):
            if not same(x, y):
                bad.setdefault(nm, []).append(c)
    check(f"blocks {[b - a for a, b in blocks]}: 60 batches ({routed} routed picks, {staged} staged records): differing "
          f"{ {k: (len(v), v[:3]) for k, v in bad.items()} or 'nothing'}", not bad and staged > 100)

spans = {}
for nb in (2, 3, 4):
    blocks = CUTS[nb]
    T = blocks[-1][1]
    row, bank, own = maps()
    o = {"psrc": True, "cap": 4, "resmax": 16}
    lg = logits_of(T, 1)
    res = {}
    for way, fn in (("today", today), ("joint", joint)):
        moe = moe_of(row, bank, torch.zeros(E, device=dev), o)
        slots = [16 * j for j in range(nb)]
        fn(moe, lg, blocks, slots, own, o)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(20):
                out = fn(moe, lg, blocks, slots, own, o)
        ts = []
        for k in range(60):
            lg.copy_(logits_of(T, k))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gr.replay()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e6 / 20)
        res[way] = (out, statistics.median(ts), lg.clone())
        spans[(nb, way)] = statistics.median(ts)
    lg.copy_(logits_of(T, 7))
    want = today(moe_of(row, bank, torch.zeros(E, device=dev), o), lg, blocks, [16 * j for j in range(nb)], own, o)
    gr.replay()
    torch.cuda.synchronize()
    check(f"{nb} blocks from a graph == eager today's", all(same(x, y) for x, y in zip(want, res["joint"][0])))
    print(f"      {nb} blocks: top-k + mask + {nb} plans {spans[(nb, 'today')]:.1f} us, the joint front "
          f"{spans[(nb, 'joint')]:.1f} us", flush=True)
print("FRONT JOINT: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
