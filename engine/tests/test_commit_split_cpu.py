"""commitsplit.py's decisions and its order of events on the CPU (no GPU: torch.cuda's streams and events are stand-ins that log what
is queued): which commits split, what each stream waits for, where the wait goes; and commitside's prepare_attn rule. Section 7 runs
kdacommit's fold (its launches stand-ins too) over vLLM's groups of KDA layers: K31_DRAFT_KV_HOST's two, layers[0::2] and [1::2],
each its own commit (12-17: before the fix, the first commit's check turned the split off, as in DU19, and a commit that stayed whole
after a split recorded the event on the side stream, ahead of the second part).
  python3 tests/test_commit_split_cpu.py          ("COMMIT SPLIT CPU: ALL PASS")"""
import os
import sys
import types

os.environ.update(K31_COMMIT_SPLIT="4", K31_COMMIT_SIDE="1", K31_COMMIT_CUDA="1", K31_KDA_CORE="1",
                  K31_FLAGS_FILE="/tmp/k31-flags-none.json")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

LOG = []


class Ev:
    n = 0

    def __init__(self, *a, **k):
        Ev.n += 1
        self.id, self.cuda_event = Ev.n, 1000 + Ev.n

    def record(self, stream=None):
        LOG.append(("record", self.id, (stream or CUR[0]).name))


class St:
    def __init__(self, name="k31-s2", device=None):
        self.name, self.cuda_stream, self.device = name, hash(name) & 0xffff, device

    def wait_event(self, ev):
        LOG.append(("wait", self.name, ev.id))

    def wait_stream(self, s):
        LOG.append(("wait_stream", self.name, s.name))


CUR, CAP = [St("main")], [False]


class _Ctx:
    def __init__(self, s):
        self.s = s

    def __enter__(self):
        self.old = CUR[0]
        CUR[0] = self.s

    def __exit__(self, *a):
        CUR[0] = self.old


torch.cuda.Event, torch.cuda.Stream = Ev, St
torch.cuda.current_stream = lambda *a: CUR[0]
torch.cuda.stream = lambda s: _Ctx(s)
torch.cuda.is_current_stream_capturing = lambda: CAP[0]
from k31_engine import commitside, commitsplit as cs  # noqa: E402

fails = []


def check(name, ok, why=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {why}" if why else ""), flush=True)
    if not ok:
        fails.append(name)


class FakeLib:
    def xw_wait(self, stream, event, ext):
        LOG.append(("xwait", CUR[0].name, event.value - 1000, ext))
        return 0


cs._S["so"] = FakeLib()
done = getattr(cs, "done", lambda: None)              # (commitside's call after a step's commits; the code before 12-17 had none)
state_k = 4242
layers = [types.SimpleNamespace(kv_cache=[None, types.SimpleNamespace(data_ptr=lambda i=i: 4200 + i if i != 4 else state_k)])
          for i in range(8)]
KDA = type("KimiK3DeltaAttention", (), {})
model = types.SimpleNamespace(modules=lambda: [types.SimpleNamespace(**{"__class__": KDA}) for _ in range(0)])


class Model:
    def modules(self):
        out = []
        for l in layers:
            o = KDA()
            o.kv_cache = l.kv_cache
            out.append(o)
        return out


ib = types.SimpleNamespace(num_reqs=2, seq_lens_cpu_upper_bound=torch.tensor([100, 205]), num_scheduled_tokens=np.array([5, 5]))
runner = types.SimpleNamespace(model=Model(), execute_model_state=types.SimpleNamespace(input_batch=ib))
cs._S.update(runner=runner, e2=Ev(), why="", ib=ib)
E2 = cs._S["e2"].id
state = types.SimpleNamespace(_align_mode=True, _mamba_ctx=types.SimpleNamespace(block_size=16384))

# 1. no split before layer k's core has been seen with its wait
LOG.clear()
cs.decide(state)
check("no split before the wait has been seen", not cs.take())
# 2. the core of layer k waits (eager: flag 0; captured: 1); other layers do not
core = lambda ptr: types.SimpleNamespace(a=types.SimpleNamespace(state=ptr))       # noqa: E731
LOG.clear()
cs._before_core(core(4201))
cs._before_core(core(state_k))
CAP[0] = True
cs._before_core(core(state_k))
CAP[0] = False
check("layer k's core waits, eager without and captured with the external flag",
      LOG == [("xwait", "main", E2, 0), ("xwait", "main", E2, 1)], str(LOG))
# 3. a decode step far from the boundaries splits; its side stream waits for the last second part first
LOG.clear()
CUR[0] = St("side")
cs.decide(state)
check("far from a block boundary: splits", cs.take() and ("wait", "side", E2) in LOG, str(LOG))
t2 = cs.take()
done()
check("every commit of the step splits (vLLM's groups commit one after another), until done()", t2 and not cs.take())
cs.decide(state)
CAP[0] = True
check("... never under capture", not cs.take())
CAP[0] = False
done()
# 4. near a boundary (this step or the next): whole
for ub in ([16380, 205], [16388, 205], [100, 32766]):
    ib.seq_lens_cpu_upper_bound = torch.tensor(ub)
    cs.decide(state)
    check(f"lengths {ub}: whole", not cs.take())
ib.seq_lens_cpu_upper_bound = torch.tensor([16400, 205])
cs.decide(state)
check("past it by more than a step: splits", cs.take())
state._align_mode = False
ib.seq_lens_cpu_upper_bound = torch.tensor([16384, 205])
cs.decide(state)
check("no align mode: splits anywhere", cs.take())
# 5. the second part: its own stream behind the side one, the event recorded there; whole: recorded on the side stream before any
#    second part, on the second part's stream (behind the side's work) after one
LOG.clear()
cs.whole()
check("a whole commit before any split records the event on the side stream", LOG == [("record", E2, "side")], str(LOG))
LOG.clear()
ran = []
cs.second(lambda: ran.append(CUR[0].name))
check("the second part on its own stream, behind the side's work, the event behind it",
      ran == ["k31-s2"] and LOG == [("wait_stream", "k31-s2", "side"), ("record", E2, "k31-s2")], f"{ran} {LOG}")
LOG.clear()
cs.whole()
check("a whole commit after a split: the event on the second part's stream, behind the side's work (its last record stays "
      "behind the second part)", LOG == [("wait_stream", "k31-s2", "side"), ("record", E2, "k31-s2")], str(LOG))
CAP[0] = True
LOG.clear()
cs.whole()
CAP[0] = False
check("... but not under capture", LOG == [], str(LOG))
# 6. host-side joins
LOG.clear()
CUR[0] = St("main")
cs.join2()
check("join2: the current stream waits for the event", LOG == [("wait", "main", E2)], str(LOG))
FULL = types.SimpleNamespace(__str__=lambda self: "CUDAGraphMode.FULL")
mode = type("M", (), {"__str__": lambda self: "CUDAGraphMode.FULL"})()
piece = type("M", (), {"__str__": lambda self: "CUDAGraphMode.PIECEWISE"})()
dec = types.SimpleNamespace(max_query_len=5)
pro = types.SimpleNamespace(max_query_len=4096)
check("prepare_attn: a decode step's full graph does not join the second part", commitside._decode_graph(dec, mode))
check("... a prompt does", not commitside._decode_graph(pro, mode))
check("... a decode step without a full graph does", not commitside._decode_graph(dec, piece))
nq = types.SimpleNamespace(max_query_len=None, num_scheduled_tokens=np.array([5, 4]))
check("... max_query_len unset: from the scheduled rows", commitside._decode_graph(nq, mode))
# 7. kdacommit's fold, a step at a time, over vLLM's groups of KDA layers (69 in a model with other modules between them; a group's
#    commit context lists its layers' states, layers[i::n]): each commit splits where its layers reach the forward's KDA layer k,
#    every commit of the step splits, no layer before k is in a second part, each layer folds once a step, and the event's last
#    record is behind every launch of the step (the forward waits for it before layer k's core, the next commit before its own)
from k31_engine import kdacommit as kc  # noqa: E402

N, BASE = 69, 9000
kda = []
for p in range(N):
    o = KDA()
    o.kv_cache = [None, types.SimpleNamespace(data_ptr=lambda p=p: BASE + p)]
    kda.append(o)
runner.model = types.SimpleNamespace(modules=lambda: [object()] + kda[:30] + [object()] + kda[30:])
cs._S.update(state_k=None, seen=False)
LOG.clear()
CUR[0] = St("main")
for p in range(N):
    cs._before_core(core(BASE + p))
check("69 KDA layers: the forward waits once, before KDA layer k's core", LOG == [("xwait", "main", E2, 0)], str(LOG))


class Ck:
    def __init__(self, p):
        self.p = p

    def data_ptr(self):
        return BASE + self.p


def group(places, name):
    return types.SimpleNamespace(checkpoints=[Ck(p) for p in places], name=name)


FOLDED = []


def fake_launch(a, slots, reqs, h0, nh, rows=None, l0=0, l1=None):
    l1 = a.layers if l1 is None else l1
    LOG.append(("launch", CUR[0].name, a.name, l0, l1))
    FOLDED.extend((CUR[0].name, a.ctx.checkpoints[i].p) for i in range(l0, l1))


kc.launch = fake_launch
kc._static = lambda ctx: types.SimpleNamespace(heads=96, layers=len(ctx.checkpoints), q=8, name=ctx.name, ctx=ctx)


def step(ctxs):
    """One decode step's postprocess_state on the side stream: decide, each group's commit (kdacommit's fold), done."""
    LOG.clear()
    FOLDED.clear()
    CUR[0] = St("side")
    cs.decide(state)
    for c in ctxs:
        kc._S["ctx"], kc._S["held"] = c, True
        kc._Fold(None)[(1, 2)](*([0] * 11 + ["slots"]))
        kc._S["ctx"] = None
    done()
    CUR[0] = St("main")
    return [e[1:] for e in LOG if e[0] == "launch"]


def behind_last_record():
    """The step's launches that the event's last record is behind (streams in order; wait_stream: all the other was given)."""
    front, rec = {}, None
    for i, e in enumerate(LOG):
        if e[0] == "launch":
            front.setdefault(e[1], set()).add(i)
        elif e[0] == "wait_stream":
            front.setdefault(e[1], set()).update(front.get(e[2], set()))
        elif e[0] == "record" and e[1] == E2:
            rec = set(front.get(e[2], set()))
    return rec or set()


def held(tag, launches, want):
    on2 = sorted(p for s, p in FOLDED if s == "k31-s2")
    every = {i for i, e in enumerate(LOG) if e[0] == "launch"}
    check(f"{tag}: the commits' launches", launches == want, str(launches))
    check(f"{tag}: each KDA layer folds once", sorted(p for _, p in FOLDED) == list(range(N)), str(sorted(FOLDED))[:200])
    check(f"{tag}: no layer before k in a second part", all(p >= cs.K for p in on2), str(on2[:8]))
    check(f"{tag}: the event's last record is behind every launch of the step", every <= behind_last_record(),
          f"behind {sorted(behind_last_record())} of {sorted(every)}; {LOG}")


ib.seq_lens_cpu_upper_bound = torch.tensor([100, 205])
cs._S["why"] = None                                   # (as bind leaves it: nothing checked yet)
g0, g1 = group(range(0, N, 2), "g0"), group(range(1, N, 2), "g1")
TWO = [("side", "g0", 0, 2), ("k31-s2", "g0", 2, 35), ("side", "g1", 0, 2), ("k31-s2", "g1", 2, 34)]
held("two groups, layers[0::2] and [1::2] (K31_DRAFT_KV_HOST, DU19)", step([g0, g1]), TWO)
held("... the next step the same", step([g0, g1]), TWO)
cs._S["why"] = None
one = group(range(N), "all")
held("one group of the 69 in order (one station without K31_DRAFT_KV_HOST)", step([one]),
     [("side", "all", 0, 4), ("k31-s2", "all", 4, 69)])
odd = group([0, 1, 2, 3, 500], "odd")                  # (a layer the model does not have: its commit stays whole)
launches = step([g0, odd])
check("a commit that stays whole after one that split: launches",
      launches == [("side", "g0", 0, 2), ("k31-s2", "g0", 2, 35), ("side", "odd", 0, 5)], str(launches))
every = {i for i, e in enumerate(LOG) if e[0] == "launch"}
check("... the event's last record is behind every launch of the step (the second part's among them)",
      every <= behind_last_record(), f"behind {sorted(behind_last_record())} of {sorted(every)}; {LOG}")
print("COMMIT SPLIT CPU: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
sys.exit(1 if fails else 0)
