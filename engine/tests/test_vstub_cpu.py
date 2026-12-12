"""k31_engine/vstub.py (the timing-only switches K31_V_*) on CPU, with stand-ins: the port / host refusal, the
replayed picks (load, per-layer views, rows repeated), the recorder and its dump (a dump replays as it was recorded),
the o_proj view (the first N x 8000 codes and M x 8000 inputs), which layers the 65% switch tags, the proposer's cache
(real calls until the runtime flag, then the last real drafts for the same request count, real again for another),
the half head (the first half's logits as the full head's, the rest -1e4; the drafter's calls and longer calls
untouched). The GPU parts (the in_proj probe, the int8 GEMV on the view, the hook's joins) run in the GPU windows.
   python3 -I test_vstub_cpu.py      ("VSTUB CPU: ALL PASS")"""
import importlib
import json
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
W = tempfile.mkdtemp()
os.environ["K31_FLAGS_FILE"] = os.path.join(W, "flags.json")
from k31_engine import flags  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def load(**env):
    for k in [k for k in os.environ if k.startswith("K31_V_")]:
        del os.environ[k]
    os.environ.update(env)
    from k31_engine import vstub
    return importlib.reload(vstub)


def refused(vs, argv):
    try:
        vs.guard(argv)
        return False
    except RuntimeError:
        return True


# ---- the refusal
vs = load()
check("no switch: any port and host", not refused(vs, ["x", "--port", "8113", "--host", "0.0.0.0"]))
vs = load(K31_V_SHARED_OFF="1")
check("a switch on port 8113: refused", refused(vs, ["x", "--host", "127.0.0.1", "--port", "8113"]))
check("a switch on host 0.0.0.0: refused", refused(vs, ["x", "--host", "0.0.0.0", "--port", "8114"]))
check("a switch on 127.0.0.1:8114 (and --port=8114 form): allowed",
      not refused(vs, ["x", "--host", "127.0.0.1", "--port", "8114"]) and not refused(vs, ["x", "--port=8114"]))
vs = load(K31_V_ROUTE_REC="1")
check("the recorder alone is test-only too (refused on 8113) but not a wrong-output switch",
      refused(vs, ["x", "--port", "8113"]) and vs.ANY and not vs.WRONG)

# ---- the recorder, its dump, and the replay of that dump
vs = load(K31_V_ROUTE_REC="1")


class St:
    def __init__(self, idx):
        self.idx = idx


class Moe:
    def __init__(self, idx):
        self.experts = type("E", (), {})()
        self.experts._k31 = St(idx)


layers = [1, 2, 92]
vs.rec_bind(layers, torch.device("cpu"), 5)
g = torch.Generator().manual_seed(1)
picks, acts = {}, {}
for L in layers:
    w = torch.rand((5, 16), generator=g)
    ids = torch.randint(0, 896, (5, 16), generator=g, dtype=torch.int32)
    picks[L] = (w, ids)
    vs.record(Moe(L), w, ids)
    h, x, o = (torch.randn((5, n), generator=g).to(torch.bfloat16) for n in (7168, 3584, 7168))
    acts[L] = (h, x, o)
    vs.record_x(Moe(L), x)
    vs.record_shared(Moe(L), h, o)
    vs.record_x(Moe(L), torch.zeros((20, 3584), dtype=torch.bfloat16))           # a larger call: picks only
dump = os.path.join(W, "dump1.pt")
json.dump({"K31_V_ROUTE_DUMP": dump}, open(flags.PATH, "w"))
flags.refresh()
vs.maybe_dump()
vs.maybe_dump()                                         # the same path: no second dump
d = torch.load(dump, weights_only=False)
check("dump: one file, [layers, 5, 16] ids and weights as recorded", vs._RECD["n"] == 1 and d["layers"] == layers
      and all(torch.equal(d["ids"][j], picks[L][1]) and torch.equal(d["w"][j], picks[L][0]) for j, L in enumerate(layers)))
check("dump: h, MegaMoE's input rows and the shared output [layers, 5, ..] as recorded (a 20-row call leaves them)",
      all(torch.equal(d[k][j], acts[L][i]) for j, L in enumerate(layers) for i, k in enumerate(("h", "x", "shared")))
      and tuple(d["h"].shape) == (3, 5, 7168) and tuple(d["x"].shape) == (3, 5, 3584))
os.remove(flags.PATH)
flags.refresh()
vs = load(K31_V_ROUTE=dump)
vs.load_route(dump, set(layers), torch.device("cpu"))
w5, i5 = vs.route(Moe(2), 5)
w10, i10 = vs.route(Moe(2), 10)
check("replay: a 5-row call gets the recorded rows; 10 rows repeat them",
      torch.equal(w5, picks[2][0]) and torch.equal(i5, picks[2][1]) and torch.equal(i10[5:], picks[2][1])
      and w5.dtype == torch.float32 and i5.dtype == torch.int32 and w10.is_contiguous())
try:
    vs.load_route(dump, {1, 2, 3}, torch.device("cpu"))
    check("replay: a layer without picks is refused", False)
except RuntimeError:
    check("replay: a layer without picks is refused", True)

# ---- a5: which layers are tagged, and the o_proj view
vs = load(K31_V_ATTN65="1")


class IW:                                               # the fields of w8i.I8W that vstub touches
    def __init__(self, N, K):
        self.N, self.K, self.shape = N, K, (N, K)
        self.q = torch.arange(N * K, dtype=torch.int64).to(torch.uint8)
        self.s = torch.ones(N)
        self.spw = 4
        self.y32 = torch.zeros(8 * N)
        self.ctr = torch.zeros(N // 16, dtype=torch.int32)

    def __call__(self, x):
        return (self.N, self.K, x.shape, self.q.numel(), self.q.data_ptr())


class Lyr:
    pass


tags = {}
for pre in ("model.layers.3.self_attn.o_proj", "language_model.model.layers.5.self_attn.o_proj",
            "model.layers.3.mlp.down_proj", "drafter.layers.0.self_attn.o_proj", "draft_model.model.layers.0.self_attn.o_proj",
            "language_model.model.layers.3.self_attn.in_proj_qkvgfab", "model.layers.3.self_attn.o_proj_extra"):
    lyr = Lyr()
    iw = IW(7168, 12288)
    vs.tag_o(lyr, pre, iw)
    vs.tag_in(lyr, pre)
    tags[pre] = (getattr(lyr, "_k31_v65", None), iw)
o = tags["model.layers.3.self_attn.o_proj"]
check("tags: o_proj of the target's attention layers, in_proj of KDA layers (also under language_model., the served "
      "model's prefix); not the MLP, not the drafter, not a longer name",
      isinstance(o[0], tuple) and o[0][0] == "o" and tags["language_model.model.layers.3.self_attn.in_proj_qkvgfab"][0] == "in"
      and isinstance(tags["language_model.model.layers.5.self_attn.o_proj"][0], tuple)
      and tags["model.layers.3.mlp.down_proj"][0] is None and tags["drafter.layers.0.self_attn.o_proj"][0] is None
      and tags["draft_model.model.layers.0.self_attn.o_proj"][0] is None
      and tags["model.layers.3.self_attn.o_proj_extra"][0] is None and vs._IN["n"] == 1 and vs._IN["o"] == 2)
w65 = o[0][1]
x = torch.randn(5, 12288)
r = vs.o_apply(w65, x)
check("o_proj view: [7168, 8000] over the first 7168 x 8000 codes (same storage), input [5, 8000] (first values)",
      r[0] == 7168 and r[1] == 8000 and tuple(r[2]) == (5, 8000) and r[3] == 7168 * 8000 and r[4] == o[1].q.data_ptr()
      and w65.s is o[1].s and o[1].K == 12288)

# ---- a6: the proposer's cache
vs = load(K31_V_DRAFTS="1")


class Spec:
    def __init__(self):
        self.calls = 0

    def propose(self, input_batch, *a, **kw):
        self.calls += 1
        return torch.full((input_batch.num_reqs, 4), self.calls)


class IB:
    def __init__(self, n):
        self.num_reqs = n


sp = Spec()
vs.wrap_proposer(sp)
a1 = sp.propose(IB(1))
a2 = sp.propose(IB(1))
json.dump({"K31_V_DRAFT_CACHE": "1"}, open(flags.PATH, "w"))
flags.refresh()
c1 = sp.propose(IB(1))
c2 = sp.propose(IB(1))
b2 = sp.propose(IB(2))                                  # no cached drafts for 2 requests: a real call
d1 = sp.propose(IB(1), dummy_run=True)                  # dummy runs always real
check("proposer: real until the flag, then the last real drafts for the same request count; others real",
      int(a2[0, 0]) == 2 and int(c1[0, 0]) == 2 and int(c2[0, 0]) == 2 and int(b2[0, 0]) == 3 and int(d1[0, 0]) == 4
      and sp.calls == 4 and vs._CNT["drafts_cached"] == 2)
os.remove(flags.PATH)
flags.refresh()
check("proposer: flag removed, real calls again", int(sp.propose(IB(1))[0, 0]) == 5)
# the runner writes -1 into what propose returns (draft positions past a request's budget): the cache must not see it;
# and a real call that returns -1 drafts (a request's last steps) is never replayed
vs = load(K31_V_DRAFTS="1")


class Spec2:
    def __init__(self):
        self.calls = 0
        self.bad = False

    def propose(self, input_batch, *a, **kw):
        self.calls += 1
        t = torch.full((input_batch.num_reqs, 4), 100 + self.calls)
        if self.bad:
            t[:, 2:] = -1
        return t


sp2 = Spec2()
vs.wrap_proposer(sp2)
r1 = sp2.propose(IB(1))                                 # real: 101
json.dump({"K31_V_DRAFT_CACHE": "1"}, open(flags.PATH, "w"))
flags.refresh()
c1 = sp2.propose(IB(1))
c1[:, 2:] = -1                                          # the runner's in-place write
c2 = sp2.propose(IB(1))
check("proposer: an in-place -1 write into a returned copy does not reach the cache",
      bool((c2 >= 0).all()) and int(c2[0, 0]) == 101 and c1.data_ptr() != c2.data_ptr() and sp2.calls == 1)
os.remove(flags.PATH)
flags.refresh()
sp2.bad = True
b = sp2.propose(IB(1))                                  # real call with -1 drafts (102): cached, never replayed
json.dump({"K31_V_DRAFT_CACHE": "1"}, open(flags.PATH, "w"))
flags.refresh()
x = sp2.propose(IB(1))                                  # the cache holds -1: a real call (103, still bad)
sp2.bad = False
y = sp2.propose(IB(1))                                  # cache still bad: real call (104, good) -> cached
z = sp2.propose(IB(1))                                  # replay of 104
check("proposer: drafts with -1 are never replayed; the next all-valid real drafts are",
      int(x[0, 0]) == 103 and int(y[0, 0]) == 104 and int(z[0, 0]) == 104 and bool((z >= 0).all()) and sp2.calls == 4)
os.remove(flags.PATH)
flags.refresh()

# ---- a7: the half head
vs = load(K31_V_HEAD_HALF="1")


class QM:
    def apply(self, layer, x, bias=None):
        return x @ layer.weight.t()


class Head:
    def __init__(self, V, H):
        self.weight = torch.randn(V, H)
        self.quant_method = QM()


hd = Head(64, 8)
other = Head(64, 8)                                     # e.g. the drafter's own head: same class, not wrapped
flag = [False]
vs.wrap_head(hd, flag)
x = torch.randn(3, 8)
y = hd.quant_method.apply(hd, x)
full = x @ hd.weight.t()
check("head: first half as the full head, the rest -1e4", torch.allclose(y[:, :32], full[:, :32])
      and bool((y[:, 32:] == -1e4).all()) and y.shape == (3, 64))
flag[0] = True
check("head: the drafter's calls (flag set) and other heads untouched",
      torch.allclose(hd.quant_method.apply(hd, x), full) and torch.allclose(other.quant_method.apply(other, x),
                                                                              x @ other.weight.t()))
flag[0] = False
xl = torch.randn(40, 8)
check("head: calls of more than 32 rows untouched", torch.allclose(hd.quant_method.apply(hd, xl), xl @ hd.weight.t()))
print("VSTUB CPU: ALL PASS" if ok else "VSTUB CPU: FAILED")
sys.exit(0 if ok else 1)
