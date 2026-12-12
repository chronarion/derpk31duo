"""CPU check of K31_WB_LATE (docs/between-lockstep.md 8): when a tick's write-backs start their copies into the bank,
with stand-ins for CUDA streams, events and tensors that log every call with its stream:
  1. off: the copies are issued at the tick, on the write-back stream, after the event that follows the slots' unmaps;
  2. on: the tick issues nothing; commit() (after the step's sampling) records an event on the forwards' stream after
     its own kernel, and the write-back stream waits for it and for the unmaps' event before the copies;
  3. on, a step that samples nothing: the next tick starts the held copies before it does anything else, each once;
  4. either way every copy goes from its staging buffer to its slot, and lands in wb_flight with its own event.
  python3 tests/test_wb_late_cpu.py      (in the image: torch on CPU; "WB LATE: ALL PASS")"""
import contextlib
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import residency as R  # noqa: E402

fails, LOG, CUR = [], [], ["main"]


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class Stream:
    def __init__(self, name):
        self.name = name

    def wait_event(self, ev):
        LOG.append(("wait_event", self.name, ev.name))


class Event:
    n = 0

    def __init__(self):
        Event.n += 1
        self.name = f"ev{Event.n}"

    def record(self, stream=None):
        LOG.append(("record", stream.name if stream is not None else CUR[0], self.name))


class Buf:
    def __init__(self, name):
        self.name = name

    def copy_(self, src, non_blocking=False):
        LOG.append(("copy", CUR[0], self.name, src.name))
        return self


@contextlib.contextmanager
def on(stream):
    prev, CUR[0] = CUR[0], stream.name
    try:
        yield
    finally:
        CUR[0] = prev


main = Stream("main")
R.torch.cuda.stream = on
R.torch.cuda.Event = Event
R.torch.cuda.current_stream = lambda dev=None: main


def station():
    ns = types.SimpleNamespace()
    ns.dev, ns.accepted, ns.hold = None, False, False
    ns.wb_stream = Stream("wb")
    ns.wb_bufs = [Buf(f"staging{i}") for i in range(4)]
    ns.wb_flight, ns.wb_held = [], []
    for name in ("_wb_start", "_wb_copy", "wb_release", "commit", "tick"):
        setattr(ns, name, types.MethodType(getattr(R.Residency, name), ns))
    ns.tick_s = ns.n_tick = 0
    ns.ticks = []
    ns._tick = lambda: (LOG.append(("tick",)), ns.ticks.append(1))
    return ns


def items(*wbs):
    st = types.SimpleNamespace(bank_cpu={10 + w: Buf(f"slot{10 + w}") for w in wbs})
    return [(w, 100 + w, 10 + w, w, st) for w in wbs]           # (layer, evicted expert, slot, staging buffer, layer state)


def copies():
    return [e for e in LOG if e[0] == "copy"]


want = lambda wbs: [("copy", "wb", f"slot{10 + w}", f"staging{w}") for w in wbs]  # noqa: E731

# 1. off: at the tick
R.WB_LATE = False
ns = station()
u = Event()
LOG.clear()
ns._wb_start(u, items(0, 1))
check("off: the copies start at the tick, on the write-back stream, after the unmaps' event",
      copies() == want([0, 1]) and LOG[0] == ("wait_event", "wb", u.name) and not ns.wb_held, str(LOG))
check("off: each in wb_flight with its own event", [(f[0], f[1], f[2], f[4]) for f in ns.wb_flight] ==
      [(0, 100, 10, 0), (1, 101, 11, 1)] and ns.wb_flight[0][3] is not ns.wb_flight[1][3])
LOG.clear()
ns.commit(None, None, 0)
check("off: commit() starts nothing", not LOG, str(LOG))

# 2. on: after the sampling
R.WB_LATE = True
ns = station()
u = Event()
LOG.clear()
ns._wb_start(u, items(0, 1, 2))
check("on: the tick starts no copy", not LOG and len(ns.wb_held) == 1 and not ns.wb_flight, str(LOG))
ns.commit(None, None, 1)
rec = [e for e in LOG if e[0] == "record" and e[1] == "main"]
i_first = next(i for i, e in enumerate(LOG) if e[0] == "copy")
waits = {e[2] for e in LOG[:i_first] if e[0] == "wait_event" and e[1] == "wb"}
check("on: commit() records the forwards' stream's work so far, and the write-back stream waits for it and for the unmaps "
      "before the copies", len(rec) == 1 and waits == {rec[0][2], u.name} and LOG.index(rec[0]) < i_first, str(LOG))
check("on: the same copies, all in wb_flight", copies() == want([0, 1, 2]) and len(ns.wb_flight) == 3 and not ns.wb_held)
LOG.clear()
ns.commit(None, None, 1)
check("on: nothing held, nothing started", not LOG, str(LOG))

# 3. on: a step that samples nothing
ns = station()
ns._wb_start(Event(), items(0))
LOG.clear()
ns.tick(5)
check("on: the next tick starts the held copies first, once", copies() == want([0]) and
      LOG.index(("tick",)) > max(i for i, e in enumerate(LOG) if e[0] == "copy") and not ns.wb_held, str(LOG))
ns._wb_start(Event(), items(1))
ns._wb_start(Event(), items(2))
LOG.clear()
ns.wb_release()
check("on: two ticks' write-backs released together keep their order", copies() == want([1, 2]), str(LOG))
ns.hold = True
ns._wb_start(Event(), items(3))
LOG.clear()
ns.tick(5)
check("on, the ticks held (start-up): nothing happens", not LOG and len(ns.wb_held) == 1, str(LOG))

print("WB LATE: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
