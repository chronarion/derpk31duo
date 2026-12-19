"""duomode.Duo.capture (K31_DUO_MODES): HOME's graphs then LOCK's, on the CPU with a stand-in graph manager and vLLM's
own descriptors (run it in the image, no GPU): HOME captures every descriptor with the lockstep off, then vLLM's
capture_model every one with it on (and the drafter once); each forward gets its mode's graphs.
   docker run --rm --network none -v <repo>:/r:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 \\
     -I /r/engine/tests/test_graphsets_cpu.py      ("GRAPHSETS: ALL PASS")"""
import os
import sys

os.environ["K31_DUO_MODES"] = "1"
sys.path.insert(0, "/r/engine")
import torch  # noqa: E402

torch.cuda.mem_get_info = lambda *a: (100 << 30, 250 << 30)
torch.accelerator.empty_cache = lambda: None
from k31_engine import duomode, vsplit  # noqa: E402
from vllm.config.compilation import CUDAGraphMode  # noqa: E402
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor  # noqa: E402

fails = 0


class Sched0:
    """vLLM's scheduler as the watch needs it, nothing running: since 1.9.1 (H7) every failover resets the prefix cache
    (idle or not, and a reset that fails stops the engine); nothing is in flight (drop_inflight reads `requests`)."""
    running: list = []
    requests: dict = {}

    def reset_prefix_cache(self, reset_running_requests=False):
        return True


def check(name, cond, info=""):
    global fails
    fails += not cond
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}", flush=True)


FULL, PW = CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE
D = BatchExecutionDescriptor


class Mgr:
    use_breakable_cg = True
    cudagraph_mode = type("M", (), {"has_piecewise_cudagraphs": staticmethod(lambda: True)})()

    def __init__(self):
        self.graphs, self._graphs_captured = {}, False
        self._capture_descs = {PW: [D(PW, n, None) for n in (40, 32, 24, 16, 10, 8, 5, 4, 2, 1)],
                               FULL: [D(FULL, 20, 4, 5), D(FULL, 10, 2, 5), D(FULL, 5, 1, 5)]}
        self.breakable = None
        self.log = []

    def needs_capture(self):
        return len(self._capture_descs) > 0

    def init_breakable_cg_runner(self, model, key_fn=None):
        if self.breakable is None:
            self.breakable = key_fn

    def capture(self, *a, **kw):
        assert not self._graphs_captured
        for m, ds in self._capture_descs.items():
            for d in ds:
                self.log.append((duomode.DUO.lock_now(), self.breakable() if m == PW and self.breakable else None, d))
                if m == FULL:
                    assert d not in self.graphs
                    self.graphs[d] = duomode.LOCK if duomode.DUO.lock_now() else duomode.HOME
        self._graphs_captured = True


class Runner:
    def __init__(self):
        self.cudagraph_manager = Mgr()
        self.model = object()
        for k in ("model_state", "input_buffers", "intermediate_tensors", "block_tables", "attn_groups", "kv_cache_config",
                  "pcp_manager", "lora_config"):
            setattr(self, k, None)
        self.use_aux_hidden_state_outputs = True
        self.drafter = 0


def vllm_capture_model(self):                                  # what vLLM's capture_model does
    self.cudagraph_manager.capture()
    self.drafter += 1
    return 7


r = Runner()
vsplit.ON = vsplit.DRAFT = False
out = duomode.DUO.capture(r, vllm_capture_model, (), {})
mgr = r.cudagraph_manager
for mode, lock in ((duomode.HOME, False), (duomode.LOCK, True)):
    got = [x for x in mgr.log if x[0] == lock]
    check(f"{mode} captured all 13 descriptors", len(got) == 13, len(got))
    check(f"{mode}'s breakable graphs keyed {mode}", all(x[1] == mode for x in got if x[2].cg_mode == PW))
check("capture_model's result is returned; the drafter's graphs captured once", out == 7 and r.drafter == 1)
check("the manager serves HOME's FULL graphs", set(mgr.graphs.values()) == {duomode.HOME} and len(mgr.graphs) == 3)
check("capture over: no forced mode", duomode.DUO.force is None and not duomode.DUO.lock_now())
ls = type("Ls", (), {"serving": True, "status": torch.zeros(16, dtype=torch.int32), "role": "A", "seq": torch.zeros(1),
                     "set_ctl": lambda s, b, m=0xFF: None, "peer_byte": lambda s, f: None})()
duomode.DUO.start(r, ls)
check("serving starts in HOME", duomode.DUO.key() == duomode.HOME and set(mgr.graphs.values()) == {duomode.HOME})
duomode.DUO.epoch(1, 10)
duomode.DUO.before_forward(None)
check("after an epoch: LOCK's graphs", duomode.DUO.key() == duomode.LOCK and set(mgr.graphs.values()) == {duomode.LOCK}
      and duomode.DUO.m.seq == 11)
ls.status[0] += 1
duomode.DUO.watch(Sched0())
check("the lockstep broken: HOME's graphs", duomode.DUO.key() == duomode.HOME and set(mgr.graphs.values()) ==
      {duomode.HOME})


# K31_LS_VSPLIT_DRAFT: the drafter's graphs, a set per mode too
class Spec:
    def __init__(self):
        self.query_cudagraph_manager = Mgr()

    def capture(self):
        self.query_cudagraph_manager.capture()


vsplit.ON = vsplit.DRAFT = True
duomode.DUO.__init__()
r = Runner()
r.speculator, r._draft_workspace_lane = Spec(), 0
dm = r.speculator.query_cudagraph_manager


def vllm_capture_model2(self):
    self.cudagraph_manager.capture()
    self.speculator.capture()
    return 7


duomode.DUO.capture(r, vllm_capture_model2, (), {})
one = lambda: (set(r.cudagraph_manager.graphs.values()), set(dm.graphs.values()))  # noqa: E731
check("the drafter's head by halves: both modes' graphs of both", [x[0] for x in dm.log].count(True) == 13 and
      [x[0] for x in dm.log].count(False) == 13 and one() == ({duomode.HOME}, {duomode.HOME}))
duomode.DUO.start(r, ls)
duomode.DUO.epoch(2, 10)
duomode.DUO.before_forward(None)
check("in the lockstep its graphs are the lockstep's", one() == ({duomode.LOCK}, {duomode.LOCK}) and len(dm.graphs) == 3)
ls.status[0] += 1
duomode.DUO.watch(Sched0())
check("alone they are HOME's", one() == ({duomode.HOME}, {duomode.HOME}))
print("GRAPHSETS: ALL PASS" if not fails else f"GRAPHSETS: {fails} FAILED")
sys.exit(1 if fails else 0)
