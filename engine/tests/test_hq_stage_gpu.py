"""K31_HQ_CHAIN's stager behind the routing front's word, as a layer runs them inside one CUDA graph: the front on a stream of its own,
the stager on the forward's, launched before the front has written its list (programmatic, behind another kernel), both ordered
by the word alone. Replayed on new logits: the staged rows must hold the records the lists name. Any GPU with TMA copies.
   python3 -I engine/tests/test_hq_stage_gpu.py"""
import os
import sys

os.environ.setdefault("K31_PDL", "1")
os.environ["K31_MEGAMOE_NOPREP"], os.environ["K31_NOPREP_FRONT"], os.environ["K31_STAGE_ALL"] = "1", "1", "1"
os.environ.setdefault("K31_STAGER_SWAR", "1")
os.environ.setdefault("K31_STAGER_STAGES", "3")
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
sys.path.insert(0, here)
import torch  # noqa: E402
import k2_testlib as tl  # noqa: E402
from k2_testlib import LAYOUT_K2, recfmt  # noqa: E402
from k31_engine import noprep, stager2, sf6  # noqa: E402

dev = torch.device("cuda")
E, K, SLOTS, T = 896, 16, 16, 5
NL = int(os.environ.get("LAYERS", "6"))
g = torch.Generator().manual_seed(7)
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


R = LAYOUT_K2["record_bytes"]                          # 64 records in pinned host memory, each with its number in its first bytes
NB = 64
rec = recfmt.k1_to_k2(tl.synth_records(1, seed=11, wide_rows=4).to(dev), LAYOUT_K2)[0][0].cpu()
bank = torch.empty((NB, R), dtype=torch.uint8).pin_memory()
for i in range(NB):
    bank[i].copy_(rec)
    bank[i, :16] = i
mod = Mod(8 * SLOTS)
st = [stager2.Stager2(mod, SLOTS * q, LAYOUT_K2, sms=48) for q in range(8)]
mark = torch.empty((NB, 4), dtype=torch.int8, device=dev)
probe = Mod(SLOTS)
ps = stager2.Stager2(probe, 0, LAYOUT_K2, sms=48)
for a in range(0, NB, SLOTS):
    ps(bank.data_ptr(), torch.arange(a, a + SLOTS, dtype=torch.int32, device=dev))
    torch.cuda.synchronize()
    mark[a:a + SLOTS] = probe.w13_weight.view(SLOTS, -1)[:, :4]
check(len({tuple(x) for x in mark.tolist()}) == NB, "every record leaves its own mark in a row")

ctr = torch.zeros(1, dtype=torch.int64, device=dev)
fw = torch.zeros(64, dtype=torch.int64, device=dev)
pend = (torch.zeros(64, K, dtype=torch.int32, device=dev), torch.zeros(64, K, dtype=torch.int64, device=dev),
        torch.zeros(1, dtype=torch.int32, device=dev))
stats = torch.zeros(4, dtype=torch.int32, device=dev)
ti, tw = torch.zeros(16, 16, dtype=torch.int64, device=dev), torch.zeros(16, 16, device=dev)
bias = torch.zeros(E, device=dev)


def layer():
    perm = torch.randperm(E, generator=g)
    row = torch.full((E,), -1, dtype=torch.int32)
    row[perm[:700]] = 128 + torch.arange(700).int()
    bk = torch.full((E,), -1, dtype=torch.int32)
    rest = perm[700:]
    bk[rest] = (torch.arange(len(rest)) % NB).int()
    return row.to(dev), bk.to(dev)


layers = [layer() for _ in range(NL)]
W = [torch.randn(E, 64, generator=g).to(dev) for _ in range(NL)]
aux = torch.cuda.Stream(priority=-1)
h = torch.randn(T, 64, generator=g).to(dev)
seen = torch.empty((NL, SLOTS), dtype=torch.int32, device=dev)
got = torch.empty((NL, SLOTS, 4), dtype=torch.int8, device=dev)
big = torch.randn(2048, 2048, device=dev)


def forward(x):
    main = torch.cuda.current_stream()
    ctr.add_(1)
    for j, (row, bk) in enumerate(layers):
        lg = (x @ W[j].t()).contiguous()
        fill = lg * 2.0
        aux.wait_stream(main)
        with torch.cuda.stream(aux):
            if j % 2:                                     # (a late front: the stager is there first)
                z = big @ big
                fill2 = z.sum() * 0 + lg
            else:
                fill2 = lg
            r = noprep.front_kernel(T, row, bk, 3, 428, 16, ti, tw, (fill2 + 0).contiguous(), bias, True, 1.0, stats=stats,
                                    pend=pend, psrc=False, done=(fw.data_ptr() + 8 * j, ctr.data_ptr(), j + 1))
        z2 = fill + 1.0                                   # (the merged kernel's stand-in: the stager's predecessor)
        st[j % 8](bank.data_ptr(), r[3], wait=(fw.data_ptr() + 8 * j, ctr.data_ptr(), j + 1))
        y = mod.w13_weight.view(8 * SLOTS, -1)[SLOTS * (j % 8):SLOTS * (j % 8 + 1), :4] + 0      # (MegaMoE reads the rows)
        main.wait_stream(aux)
        got[j].copy_(y)
        seen[j].copy_(r[3])
        x = (x + r[0].mean() * 0.01 + z2.mean() * 0).contiguous()
    return x


forward(h)
torch.cuda.synchronize()
gr = torch.cuda.CUDAGraph()
with torch.cuda.graph(gr):
    out = forward(h)
wrong = staged = 0
for it in range(int(os.environ.get("REPLAYS", "400"))):
    h.copy_(torch.randn(T, 64, generator=g) * (0.3, 1.0, 3.0)[it % 3])
    gr.replay()
    torch.cuda.synchronize()
    s, m, mk = seen.cpu(), got.cpu(), mark.cpu()
    for j in range(NL):
        for k in range(SLOTS):
            r = int(s[j, k])
            if not -1 <= r < NB:
                wrong += 1
            elif r >= 0:
                staged += 1
                wrong += not torch.equal(m[j, k], mk[r])
check(wrong == 0 and staged > 100, f"{NL} layers in a graph: {staged} staged records, {wrong} wrong")
print("HQ STAGE: " + ("ALL PASS" if not bad else f"{len(bad)} FAILED"), flush=True)
sys.exit(1 if bad else 0)
