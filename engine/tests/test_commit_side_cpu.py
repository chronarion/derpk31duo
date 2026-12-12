"""CPU check of K31_COMMIT_SIDE (commitside.py; round 7, item 3), no GPU: a stand-in MambaHybridModelState whose
postprocess_state "launches" the scatter, the commit and the align postprocess on the current stream; with the patch,
(1) a decode step's postprocess_state (tensor num_sampled) runs all of them on a side stream after a wait for the main
stream, and records an event there; (2) the next join() (the next execute_model) makes main wait for that event once;
(3) add_request / preprocess_state / prepare_attn join first when an event is pending, and do nothing extra when none
is; (4) a prompt step (int num_sampled), a model state without RecoverSSM and a call under capture run inline on main
(after joining an earlier side postprocess); (5) the outputs and arguments are the stand-in's.
  python3 tests/test_commit_side_cpu.py      (in the image: torch on CPU)"""
import contextlib
import itertools
import os
import sys
import types

os.environ["K31_COMMIT_SIDE"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

LOG = []
_ids = itertools.count(1)


class FakeStream:
    device = torch.device("cpu")

    def __init__(self, name=None):
        self.name = name or f"s{next(_ids)}"

    def wait_event(self, ev):
        LOG.append(("wait_event", self.name, ev.name))

    def wait_stream(self, other):
        LOG.append(("wait_stream", self.name, other.name))


class FakeEvent:
    def __init__(self, *a, **k):
        self.name = f"e{next(_ids)}"

    def record(self, stream=None):
        LOG.append(("record", (stream or CUR[-1]).name, self.name))


MAIN = FakeStream("main")
CUR = [MAIN]
CAPTURING = [False]


@contextlib.contextmanager
def fake_stream_ctx(s):
    CUR.append(s)
    try:
        yield
    finally:
        CUR.pop()


torch.cuda.current_stream = lambda *a, **k: CUR[-1]
torch.cuda.Stream = lambda *a, **k: FakeStream("side")
torch.cuda.Event = FakeEvent
torch.cuda.stream = fake_stream_ctx
torch.cuda.is_current_stream_capturing = lambda: CAPTURING[0]

from k31_engine import commitside  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class MambaHybridModelState:
    def __init__(self, recoverssm=True):
        self.recoverssm = object() if recoverssm else None

    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        LOG.append(("launch", CUR[-1].name, "scatter"))
        LOG.append(("launch", CUR[-1].name, "commit"))
        LOG.append(("launch", CUR[-1].name, "align"))
        return ("post", isinstance(num_sampled, int), num_computed_tokens is not None)

    def add_request(self, req_index, data):
        LOG.append(("launch", CUR[-1].name, f"add {req_index}"))
        return "added"

    def preprocess_state(self, *a, **k):
        LOG.append(("launch", CUR[-1].name, "pre"))
        return "pre"

    def prepare_attn(self, *a, **k):
        LOG.append(("launch", CUR[-1].name, "attn"))
        return "attn"


mod = types.SimpleNamespace(MambaHybridModelState=MambaHybridModelState)
commitside.patch(mod)
ms = MambaHybridModelState()
im, ns, nc = torch.zeros(2, dtype=torch.int32), torch.ones(2, dtype=torch.int32), torch.zeros(4, dtype=torch.int32)
LOG.clear()
out = ms.postprocess_state(im, ns, nc)
ev = [e for e in LOG if e[0] == "record"]
check("decode step: side stream after a wait for main, all three launches there, the event recorded there, "
      "the stand-in's output",
      LOG == [("wait_stream", "side", "main"), ("launch", "side", "scatter"), ("launch", "side", "commit"),
              ("launch", "side", "align"), ("record", "side", ev[0][2] if ev else None)]
      and out == ("post", False, True), str(LOG))
LOG.clear()
r = ms.add_request(3, None)
check("add_request with a pending event: main waits for it first, then the stand-in on main",
      LOG == [("wait_event", "main", ev[0][2]), ("launch", "main", "add 3")] and r == "added", str(LOG))
LOG.clear()
commitside.join()
ms.prepare_attn()
ms.preprocess_state()
check("join() and readers with nothing pending: no waits", LOG == [("launch", "main", "attn"), ("launch", "main", "pre")],
      str(LOG))
LOG.clear()
ms.postprocess_state(im, ns, nc)
ev2 = [e for e in LOG if e[0] == "record"][0][2]
LOG.clear()
commitside.join()
check("join() (the next execute_model): main waits once", LOG == [("wait_event", "main", ev2)], str(LOG))
LOG.clear()
commitside.join()
check("a second join(): nothing", LOG == [], str(LOG))
LOG.clear()
ms.postprocess_state(im, ns, nc)
ev3 = [e for e in LOG if e[0] == "record"][0][2]
LOG.clear()
out = ms.postprocess_state(im, 0, nc)
check("prompt step (int num_sampled): joins the earlier side postprocess, then inline on main",
      LOG == [("wait_event", "main", ev3), ("launch", "main", "scatter"), ("launch", "main", "commit"),
              ("launch", "main", "align")] and out == ("post", True, True), str(LOG))
LOG.clear()
ms2 = MambaHybridModelState(recoverssm=False)
ms2.postprocess_state(im, ns, nc)
check("a model state without RecoverSSM: inline on main", LOG == [("launch", "main", "scatter"),
      ("launch", "main", "commit"), ("launch", "main", "align")], str(LOG))
LOG.clear()
ms.postprocess_state(im, ns, nc)
ev4 = [e for e in LOG if e[0] == "record"][0][2]
LOG.clear()
CAPTURING[0] = True
ms.prepare_attn()
ms.postprocess_state(im, ns, nc)
CAPTURING[0] = False
check("under capture: no wait on the outside event, inline on main",
      LOG == [("launch", "main", "attn"), ("launch", "main", "scatter"), ("launch", "main", "commit"),
              ("launch", "main", "align")], str(LOG))
LOG.clear()
commitside.join()
check("after capture: the pending event is still joined once", LOG == [("wait_event", "main", ev4)], str(LOG))
check("patched once: a second patch() changes nothing",
      (commitside.patch(mod), MambaHybridModelState.postprocess_state.__name__)[1] == "postprocess_state")
# ---- K31_SCORE_SIDE: the scores' commit on the same stream
score = lambda: LOG.append(("launch", CUR[-1].name, "score"))      # noqa: E731
S = ("launch", "side", "score")
LOG.clear()
commitside.score(score, ns)
e5 = LOG[-1][2]
check("the scores' commit: the side stream after a wait for main", LOG == [("wait_stream", "side", "main"), S,
      ("record", "side", e5)], str(LOG))
LOG.clear()
ms.postprocess_state(im, ns, nc)
e6 = LOG[-1][2]
check("then the KDA commit: behind it on the side stream, main does not wait", LOG[0] == ("wait_stream", "side", "main") and
      not any(e[0] == "wait_event" for e in LOG), str(LOG))
LOG.clear()
commitside.join()
commitside.join()
check("joined once, by the later event", LOG == [("wait_event", "main", e6)], str(LOG))
commitside.score(score, ns)
e7 = LOG[-1][2]
LOG.clear()
commitside.join()
check("the scores' commit alone is joined too", LOG == [("wait_event", "main", e7)], str(LOG))
commitside.score(score, ns)
e8 = LOG[-1][2]
LOG.clear()
ms.postprocess_state(im, 0, nc)
check("an inline postprocess joins it first", LOG[0] == ("wait_event", "main", e8) and LOG[1][1] == "main", str(LOG))
commitside.score(score, ns)
LOG.clear()
commitside.score(score, ns)
check("a second one before any joiner runs on main", LOG == [("launch", "main", "score")], str(LOG))
commitside.join()
print(f"COMMIT SIDE CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
