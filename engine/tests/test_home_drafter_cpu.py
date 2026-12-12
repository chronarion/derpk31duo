"""K31_DUO_MODES HOME and the drafter, on the CPU with stand-ins: nothing that exchanges with the other station runs or is
captured while this station runs alone (window LC3b 12-11: after the stations parted, A's HOME drafter steps exchanged
the drafter's candidates with B, each waiting out its bound and reading a stale slot, and A died in a graph's launch).
  1. vsplit.VSplit.draft_half: None in HOME (and in the HOME graphs' capture), this station's half in LOCK; so
     draftcand takes the whole head alone.
  2. draftfew: each smaller draft count keeps a graph manager per graph set (the HOME capture's, then LOCK's); the
     mode's switch (duomode.Duo._set) takes that set's managers, so HOME no longer replays LOCK's drafter graphs.
  3. mlp0's halves (K31_LS_MLP0, K31_LS_DRAFT_MLP): the whole MLP in HOME.
  4. vsplit's wire: a message launched in HOME is counted and said once (the guard); none counted in LOCK.
   python3 -I test_home_drafter_cpu.py      (in the image, torch on CPU; "HOME DRAFTER: ALL PASS")"""
import os
import sys
import types

os.environ["K31_DUO_MODES"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import draftfew, duomode, mlp0, vsplit  # noqa: E402

fails = []
HOME, LOCK = duomode.HOME, duomode.LOCK
torch.cuda.is_current_stream_capturing = lambda: False         # (no GPU here: nothing is ever being captured)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def mode(m):
    duomode.DUO.force, duomode.DUO.cur = None, m


# 1. the drafter's half head
vs = object.__new__(vsplit.VSplit)
calls = []
vs.i8d = lambda h, gemv=True: calls.append(h.shape[0]) or torch.ones(h.shape[0], 4)
vs.wire = types.SimpleNamespace(c_slots=lambda n: (0, 0))
vs.ls = types.SimpleNamespace(serving=True)
h = torch.zeros(6, 8)
mode(HOME)
check("draft_half in HOME: None (the whole head alone)", vsplit.VSplit.draft_half(vs, h) is None and not calls)
duomode.DUO.force = HOME                                       # (the HOME graphs' capture)
check("draft_half while the HOME graphs are captured: None", vsplit.VSplit.draft_half(vs, h) is None and not calls)
duomode.DUO.force = LOCK
check("draft_half while the LOCK graphs are captured: the half", vsplit.VSplit.draft_half(vs, h) is not None and calls == [6])
mode(LOCK)
check("draft_half in LOCK: the half", vsplit.VSplit.draft_half(vs, h) is not None and calls == [6, 6])


# 2. draftfew's managers per graph set
class Desc:
    def __init__(self, n):
        self.num_reqs = n


class Mgr:
    made = []

    def __init__(self, cfg=None, dev=None, cg=None, decode_query_len=None):
        self.cudagraph_mode, self.q = cg, decode_query_len
        self._capture_descs = {"FULL": [Desc(1), Desc(2), Desc(4)]}
        self._candidates = {"k": list(self._capture_descs["FULL"])}
        self.graphs = {}
        Mgr.made.append(self)


spec = types.SimpleNamespace(draft_tokens=torch.zeros(8, 4, dtype=torch.int64), max_num_reqs=8, vllm_config=None,
                             device="cpu", num_speculative_steps=4, num_query_per_req=4,
                             _anchor_idx=torch.arange(8) * 4, sample_col=torch.arange(4).repeat(8))
spec.query_cudagraph_manager = Mgr(cg="FULL")
captured = []


def orig():                                                    # the speculator's capture: the manager it finds now
    m = spec.__dict__["query_cudagraph_manager"]
    m.graphs = {d: f"{duomode.DUO.force}-graph" for d in m._capture_descs["FULL"]}
    captured.append((duomode.DUO.force, m))


draftfew._S["few"] = {2: draftfew.Few(spec, 2), 3: draftfew.Few(spec, 3)}
duomode.DUO.force = HOME
draftfew._capture(spec, orig)
home_m = {c: f.attrs["query_cudagraph_manager"] for c, f in draftfew._S["few"].items()}
duomode.DUO.force = LOCK
draftfew._capture(spec, orig)
lock_m = {c: f.attrs["query_cudagraph_manager"] for c, f in draftfew._S["few"].items()}
duomode.DUO.force = None
check("each count captured once per set, each into its own manager",
      all(home_m[c] is not lock_m[c] for c in home_m) and
      [f for f, m in captured if m in home_m.values()] == [HOME, HOME] and
      [f for f, m in captured if m in lock_m.values()] == [LOCK, LOCK])
check("the HOME capture's managers kept (not dropped by LOCK's)",
      all(draftfew._S["few"][c].mgrs[HOME] is home_m[c] and draftfew._S["few"][c].mgrs[LOCK] is lock_m[c] for c in home_m))
check("the HOME managers hold HOME graphs", all(set(home_m[c].graphs.values()) == {"HOME-graph"} for c in home_m))

d = duomode.Duo()
d.runner = types.SimpleNamespace(cudagraph_manager=types.SimpleNamespace(graphs=None))
d.sets = {HOME: "home set", LOCK: "lock set"}
dm = types.SimpleNamespace(graphs=None)
d.draft = (dm, {HOME: "draft home", LOCK: "draft lock"})
d._set(HOME)
check("Duo._set(HOME): the drafter's base graphs and each count's manager of HOME",
      dm.graphs == "draft home" and all(draftfew._S["few"][c].attrs["query_cudagraph_manager"] is home_m[c] for c in home_m))
d._set(LOCK)
check("Duo._set(LOCK): those of LOCK",
      dm.graphs == "draft lock" and all(draftfew._S["few"][c].attrs["query_cudagraph_manager"] is lock_m[c] for c in lock_m))
d._set(HOME)
with draftfew._S["few"][2].use():
    check("a HOME step drafting 2 a conversation finds HOME's manager in the speculator",
          spec.__dict__["query_cudagraph_manager"] is home_m[2])
check("... and the base manager back after it", spec.__dict__["query_cudagraph_manager"] is not home_m[2])

# 3. mlp0's halves
sent = []
wire = types.SimpleNamespace(m_slot=lambda T, H, dev, tag: torch.zeros(T, H, dtype=torch.bfloat16),
                             m_exchange=lambda T, mine, out, tag: sent.append(T))
vsm = types.SimpleNamespace(wire=wire, ls=types.SimpleNamespace(serving=True))
half = types.SimpleNamespace(H=8)
half_calls = []
half_fn = lambda x, mine: half_calls.append(x.shape[0])     # noqa: E731
mlp = types.SimpleNamespace()
wholes = []
mlp0._halved(mlp, type("H", (), {"__call__": lambda self, x, mine: half_fn(x, mine), "H": 8})(), vsm, 245,
             lambda x: wholes.append(x.shape[0]) or x)
x = torch.zeros(4, 8, dtype=torch.bfloat16)
mode(HOME)
mlp.forward(x)
check("mlp0 by halves in HOME: the whole MLP, no exchange", wholes == [4] and not sent)
mode(LOCK)
mlp.forward(x)
check("mlp0 by halves in LOCK: the halves and the exchange", wholes == [4] and sent == [4])

# 4. the wire's guard
said = []
vsplit._LOG = said.append
vsplit.OUTSIDE.clear()
mode(LOCK)
vsplit._outside(vsplit.TAG_D)
check("a message in LOCK: not counted", not vsplit.OUTSIDE and not said)
mode(HOME)
vsplit._outside(vsplit.TAG_D)
vsplit._outside(vsplit.TAG_D)
check("messages in HOME: counted, said once", vsplit.OUTSIDE == {vsplit.TAG_D: 2} and len(said) == 1, said[:1])

print("HOME DRAFTER: " + ("ALL PASS" if not fails else f"FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
