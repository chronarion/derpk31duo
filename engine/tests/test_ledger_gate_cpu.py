"""CPU check of the acceptance ledger's flusher gate (ledger.py; FC2's npc died of a flush inside the start-up's CUDA-graph
capture, 12-10): with a stub flush that records each call and a stand-in CUDAGraph,
  1. before ledger.serving() the flusher makes no call (the start-up: warm-up, graph capture);
  2. after it, flushes happen every period;
  3. while a capture is open (capture_begin ... capture_end through ledger's wrapper) no flush starts, and the skipped
     periods are counted; flushes resume after capture_end;
  4. a capture_begin issued during a flush waits for that flush to end (the flush and the capture never overlap);
  5. a capture_begin that raises leaves no capture counted open.
  python3 tests/test_ledger_gate_cpu.py      (in the image, no GPU)"""
import os
import sys
import tempfile
import threading
import time

D = tempfile.mkdtemp()
os.environ["K31_ACC_LEDGER"] = os.path.join(D, "ledger.f32")
os.environ["K31_ACC_LEDGER_S"] = "0.01"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class FakeGraph:                               # stands in for torch.cuda.CUDAGraph (no GPU here)
    fail_next = False

    def capture_begin(self, *a, **kw):
        if FakeGraph.fail_next:
            FakeGraph.fail_next = False
            raise RuntimeError("capture refused")
        EV.append(("begin", time.monotonic()))

    def capture_end(self, *a, **kw):
        EV.append(("end", time.monotonic()))


torch.cuda.CUDAGraph = FakeGraph
from k31_engine import ledger  # noqa: E402

EV = []                                        # ("flush0" / "flush1" / "begin" / "end", time)


def stub_flush(st):
    EV.append(("flush0", time.monotonic()))
    time.sleep(0.03)                           # a flush that takes a while (a capture may ask to begin meanwhile)
    EV.append(("flush1", time.monotonic()))


ledger._FLUSH[0] = stub_flush
ledger._wrap_capture()
t = threading.Thread(target=ledger._flusher, daemon=True)
t.start()
time.sleep(0.15)
check("before serving(): no flush (the start-up makes the CUDA calls alone)", not EV and ledger._G["flushes"] == 0,
      f"({len(EV)} events)")
ledger.serving()
time.sleep(0.2)
n1 = ledger._G["flushes"]
check("after serving(): flushes every period", n1 >= 3, f"({n1} flushes in 0.2 s)")

# a capture held open for 0.3 s: no flush starts inside it
g = torch.cuda.CUDAGraph()
g.capture_begin()
t_open = time.monotonic()
sk0 = ledger._G["skipped"]
time.sleep(0.3)
g.capture_end()
t_close = time.monotonic()
time.sleep(0.15)
inside = [e for e in EV if e[0] == "flush0" and t_open < e[1] < t_close]
check("while a capture is open no flush starts; the periods are skipped; flushes resume after capture_end",
      not inside and ledger._G["skipped"] > sk0 and any(e[0] == "flush0" and e[1] > t_close for e in EV),
      f"({len(inside)} flush starts inside, {ledger._G['skipped'] - sk0} periods skipped)")

# flushes and captures never overlap: many short captures while the 30 ms flushes run
for _ in range(40):
    g = torch.cuda.CUDAGraph()
    g.capture_begin()
    time.sleep(0.004)
    g.capture_end()
    time.sleep(0.006)
time.sleep(0.1)
state, bad = {"flush": False, "cap": False}, 0
for kind, _ts in sorted(EV, key=lambda e: e[1]):
    if kind == "flush0":
        bad += state["cap"]
        state["flush"] = True
    elif kind == "flush1":
        state["flush"] = False
    elif kind == "begin":
        bad += state["flush"]
        state["cap"] = True
    elif kind == "end":
        state["cap"] = False
nb = sum(1 for e in EV if e[0] == "begin")
check("a capture never begins inside a flush and a flush never starts inside a capture", bad == 0,
      f"({bad} overlaps; {nb} captures, {sum(1 for e in EV if e[0] == 'flush0')} flushes)")

FakeGraph.fail_next = True
try:
    torch.cuda.CUDAGraph().capture_begin()
except RuntimeError:
    pass
check("a capture_begin that raises leaves no capture counted open", ledger._G["open"] == 0, f"(open {ledger._G['open']})")
print(f"LEDGER GATE CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
