"""K31_PROMPT_GRAPHS (pgraphs.py) without a GPU: which batches a prompt-size graph serves, the mode-free key, the eager
part that runs at replays only. python3 engine/tests/test_pgraphs_cpu.py"""
import os
import sys
import types

os.environ["K31_PROMPT_GRAPHS"] = "8192,4096"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from k31_engine import pgraphs as P  # noqa: E402

BAD = []


def check(ok, text):
    print(("PASS  " if ok else "FAIL  ") + text)
    if not ok:
        BAD.append(text)


class Desc:
    def __init__(self, cg_mode, num_tokens, num_reqs=None):
        self.cg_mode, self.num_tokens, self.num_reqs = cg_mode, num_tokens, num_reqs


class Mode:
    NONE, PIECEWISE = "none", "piecewise"


class Manager:                                   # vLLM's rule: the smallest captured size that holds the batch
    def __init__(self, sizes):
        self.sizes = sorted(sizes)
        self._init_candidates()

    def _init_candidates(self):
        self._candidates, start = {}, 0
        for s in self.sizes:
            for i in range(start, s + 1):
                self._candidates[(i, 0)] = [Desc(Mode.PIECEWISE, s)]
            start = s + 1

    def dispatch(self, num_reqs, num_tokens, *a, **kw):
        for d in self._candidates.get((num_tokens, 0), []):
            return d
        return Desc(Mode.NONE, num_tokens, num_reqs)


mod = types.SimpleNamespace(CudaGraphManager=Manager, BatchExecutionDescriptor=lambda **k: Desc(**k), CUDAGraphMode=Mode)
P.patch_manager(mod)
m = Manager([1, 2, 4, 8, 16, 40, 4096, 8192])
want = {1: 1, 5: 8, 33: 40, 40: 40, 41: None, 100: None, 4095: None, 4096: 4096, 4097: None, 8191: None, 8192: 8192, 8193: None}
got = {n: (lambda d: d.num_tokens if d.cg_mode == Mode.PIECEWISE else None)(m.dispatch(1, n)) for n in want}
check(got == want, f"a batch takes the graph of its exact size: {got}")
os.environ["K31_PROMPT_GRAPHS_ON"] = "0"
P.flags.refresh() if hasattr(P.flags, "refresh") else None
check(m.dispatch(1, 8192).cg_mode == Mode.NONE and m.dispatch(1, 5).num_tokens == 8, "K31_PROMPT_GRAPHS_ON=0: eager")
os.environ.pop("K31_PROMPT_GRAPHS_ON")

ids = lambda n: {"input_ids": torch.zeros(n)}    # noqa: E731
check(P.key(ids(8192), "lock") == P.key(ids(8192), "home") and P.key(ids(5), "lock") == "lock" and P.key({}, "home") == "home",
      "one set of graphs for a prompt size, one per mode for the others")


class Capture:                                   # vLLM's, as far as the break uses it
    active = None

    def __init__(self):
        self.segments, self._capturing = [], True

    @classmethod
    def current(cls):
        return cls.active

    @classmethod
    def is_active(cls):
        return cls.active is not None

    def add_eager(self, fn):
        self._capturing = False
        fn()
        self.segments.append(fn)
        self._capturing = True


for name in ("vllm", "vllm.compilation", "vllm.utils"):
    sys.modules.setdefault(name, types.ModuleType(name))
b = types.ModuleType("vllm.compilation.breakable_cudagraph")
b.BreakableCUDAGraphCapture = Capture
sys.modules["vllm.compilation.breakable_cudagraph"] = b
u = types.ModuleType("vllm.utils.torch_utils")
u.weak_ref_tensor = lambda t: t
sys.modules["vllm.utils.torch_utils"] = u
check(not P.capturing(8192), "no capture: the layer runs as ever")
Capture.active = cap = Capture()
check(P.capturing(8192) and P.capturing(4096) and not P.capturing(40), "under capture: the prompt sizes only")
x, out, n = torch.ones(4), torch.zeros(4), []


def fn(a, o):
    n.append(1)
    o.copy_(a * 2)


P.eager(fn, x, out)
check(not n and float(out.sum()) == 0, "captured: the eager part does not run")
Capture.active = None
cap.segments[0]()
x.fill_(3)
cap.segments[0]()
check(len(n) == 2 and out.tolist() == [6.0] * 4, "each replay runs it on the same tensors")
print("PGRAPHS CPU: " + ("ALL PASS" if not BAD else f"{len(BAD)} FAILED"))
sys.exit(1 if BAD else 0)
