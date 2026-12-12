"""K31_JOINT_FRONT followed by K31_STAGE_MANY as a decode batch's layer runs them, inside one CUDA graph with
programmatic launches: the stager's lists come from the front's kernel. Layers one after another, replayed on new logits;
the staged rows must hold the records the lists name. Any GPU with TMA copies (K31_CUDA_ARCH=120a for an RTX PRO 6000).
   python3 engine/tests/test_front_stage_gpu.py"""
import os
import sys
import types

os.environ.setdefault("K31_PDL", "1")
os.environ["K31_MEGAMOE_NOPREP"], os.environ["K31_NOPREP_FRONT"], os.environ["K31_STAGE_ALL"] = "1", "1", "1"
os.environ.setdefault("K31_STAGER_SWAR", "1")
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
sys.path.insert(0, here)
import torch  # noqa: E402
import k2_testlib as tl  # noqa: E402
from k2_testlib import LAYOUT_K2, recfmt  # noqa: E402
from k31_engine import noprep, stager2, sf6, stager  # noqa: E402

dev = torch.device("cuda")
E, K, SLOTS = 896, 16, 16
NL = int(os.environ.get("LAYERS", "6"))
g = torch.Generator().manual_seed(7)
noprep._padding = lambda T: None
if os.environ.get("FRONT_PDL") is not None:
    noprep.PDL = os.environ["FRONT_PDL"] == "1"
bad = []


def check(ok, text):
    print(("PASS  " if ok else "FAIL  ") + text, flush=True)
    if not ok:
        bad.append(text)


class Mod:
    def __init__(self, rows):
        self.w13_weight = torch.zeros((rows, 6144, 1792), dtype=torch.int8, device=dev)
        self.w2_weight = torch.zeros((rows, 3584, 1536), dtype=torch.int8, device=dev)
        self.w13_weight_scale = torch.zeros((rows, 28, 1), dtype=torch.int32, device=dev)
        self.w2_weight_scale = torch.zeros((rows, 24, 1), dtype=torch.int32, device=dev)
        self._k31_sf6 = (torch.zeros((rows, sf6.row_bytes(6144, 28)), dtype=torch.uint8, device=dev),
                         torch.zeros((rows, sf6.row_bytes(3584, 24)), dtype=torch.uint8, device=dev))


# a bank of 64 records in pinned host memory: the same synthetic record, each with its number in its first code bytes
R = LAYOUT_K2["record_bytes"]
NB = 64
rec = recfmt.k1_to_k2(tl.synth_records(1, seed=11, wide_rows=4).to(dev), LAYOUT_K2)[0][0].cpu()
bank = torch.empty((NB, R), dtype=torch.uint8).pin_memory()
for i in range(NB):
    bank[i].copy_(rec)
    bank[i, :16] = i
mod = Mod(8 * SLOTS)
many = stager2.StagerMany(mod, LAYOUT_K2, sms=24)
single = [stager2.Stager2(mod, SLOTS * q, LAYOUT_K2, sms=24) for q in range(8)]
mark = torch.empty((NB, 4), dtype=torch.int8, device=dev)             # what a row that holds record i starts with
one = stager2.StagerMany(Mod(SLOTS), LAYOUT_K2, sms=24)
probe = Mod(SLOTS)
p_many = stager2.StagerMany(probe, LAYOUT_K2, sms=24)
for a in range(0, NB, SLOTS):
    p_many(bank.data_ptr(), torch.arange(a, a + SLOTS, dtype=torch.int32, device=dev)[None], [0])
    torch.cuda.synchronize()
    mark[a:a + SLOTS] = probe.w13_weight.view(SLOTS, -1)[:, :4]
check(len({tuple(x) for x in mark.tolist()}) == NB, "every record leaves its own mark in a row")
del probe, p_many, one


def layer():
    perm = torch.randperm(E, generator=g)
    row = torch.full((E,), -1, dtype=torch.int32)
    row[perm[:500]] = 128 + torch.arange(500).int()
    bk = torch.full((E,), -1, dtype=torch.int32)
    rest = perm[500:]
    bk[rest] = (torch.arange(len(rest)) % NB).int()
    own = (torch.rand(E, generator=g) < 0.5).to(torch.int8)
    st = types.SimpleNamespace(row_map=row.to(dev), bank_map=bk.to(dev), strong=3, resmax=16, stage_cap=None,
                               score=torch.zeros(E, device=dev), stats=torch.zeros(4, dtype=torch.int32, device=dev),
                               pend=(torch.zeros(64, K, dtype=torch.int32, device=dev), torch.zeros(64, K, dtype=torch.int64, device=dev),
                                     torch.zeros(1, dtype=torch.int32, device=dev)))
    moe = types.SimpleNamespace(experts=types.SimpleNamespace(_k31=st), num_expert_group=1, topk_group=1,
                                moe_router_activation_func="sigmoid", moe_renormalize=True, routed_scaling_factor=2.5,
                                gate=types.SimpleNamespace(e_score_correction_bias=types.SimpleNamespace(
                                    data=torch.zeros(E, device=dev))))
    return moe, st, own.to(dev)


layers = [layer() for _ in range(NL)]
W = [torch.randn(E, 64, generator=g).to(dev) for _ in range(NL)]
side = torch.cuda.Stream()
for blocks in ([(0, 5), (5, 10)], [(0, 5), (5, 10), (10, 15)], [(0, 5), (5, 10), (10, 15), (15, 20)]):
    T, nb = blocks[-1][1], len(blocks)
    h = torch.randn(T, 64, generator=g).to(dev)
    seen = torch.empty((NL, nb, SLOTS), dtype=torch.int32, device=dev)
    got = torch.empty((NL, 8 * SLOTS, 4), dtype=torch.int8, device=dev)

    def forward(x):
        main = torch.cuda.current_stream()
        for j, (moe, st, own) in enumerate(layers):
            lg = (x @ W[j].t()).contiguous()
            slots = [SLOTS * ((j + b) % 8) for b in range(nb)]
            w, ids, rows, stage = noprep.front_joint(moe, blocks, [lg[a:b] for a, b in blocks], slots, T, mine=own, psrc=False)
            side.wait_stream(main)
            with torch.cuda.stream(side):                # (a reader on another stream, as the band's send)
                z = w.sum() + ids.sum()
                ev = torch.cuda.Event()
                ev.record(side)
            if os.environ.get("ONE") == "1":             # (a launch for each list, as without K31_STAGE_MANY)
                for b in range(nb):
                    single[(j + b) % 8](bank.data_ptr(), stage[b])
            else:
                many(bank.data_ptr(), stage, [(j + b) % 8 for b in range(nb)])
            main.wait_event(ev)
            y = mod.w13_weight.view(8 * SLOTS, -1)[:, :4] + 0      # (MegaMoE reads the rows)
            got[j].copy_(y)
            seen[j].copy_(stage)
            x = (x + w.mean() * 0.01 + z * 0).contiguous()
        return x
    forward(h)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        out = forward(h)
    wrong = staged = 0
    for it in range(int(os.environ.get("REPLAYS", "300"))):
        h.copy_(torch.randn(T, 64, generator=g) * (0.3, 1.0, 3.0)[it % 3])
        gr.replay()
        torch.cuda.synchronize()
        s, m = seen.cpu(), got.cpu()
        mk = mark.cpu()
        for j in range(NL):
            for b in range(nb):
                for k in range(SLOTS):
                    r = int(s[j, b, k])
                    if not -1 <= r < NB:
                        wrong += 1
                    elif r >= 0:
                        staged += 1
                        wrong += not torch.equal(m[j, SLOTS * ((j + b) % 8) + k], mk[r])
    check(wrong == 0 and staged > 100, f"{nb} conversations, {NL} layers in a graph: {staged} staged records, {wrong} wrong")
print("FRONT STAGE: " + ("ALL PASS" if not bad else f"{len(bad)} FAILED"), flush=True)
sys.exit(1 if bad else 0)
