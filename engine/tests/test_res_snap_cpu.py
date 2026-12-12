"""CPU check of K31_RES_DET's score snapshot (L9d's plan split): Residency._score_copy run with stand-ins for CUDA streams,
events and tensors that log every copy with the stream it is issued on. The plan decides from these copies, so they
must hold the state at the tick, in stream order with the forwards' commits:
  1. the scores, stats and credit counter are read only on the forwards' stream (`main`), into the slot's snapshot;
  2. the side stream waits for main after those reads and before its D2H copies, which read the snapshot, never the live
     tensors (L9d's build read them on the side stream: a copy delayed behind write-backs could read the next step's
     commit or a prompt's scores, and the two stations planned from different states);
  3. a slot's earlier D2H copy is waited for (its event) before the slot's snapshot is rewritten.
The race itself needs a GPU (tests/test_res_snap_gpu.py).
  python3 tests/test_res_snap_cpu.py      (in the image: torch on CPU; "RES SNAP: ALL PASS")"""
import contextlib
import os
import sys
import types

os.environ.setdefault("K31_RES_DET", "3,3")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import residency as R  # noqa: E402

fails = []
LOG = []
CUR = ["default"]


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class Stream:
    def __init__(self, name):
        self.name = name

    def wait_stream(self, other):
        LOG.append(("wait", self.name, other.name))

    def wait_event(self, ev):
        LOG.append(("wait_event", self.name, ev.name))


class Event:
    n = 0

    def __init__(self):
        Event.n += 1
        self.name = f"ev{Event.n}"

    def record(self, stream=None):
        LOG.append(("record", stream.name if stream is not None else CUR[0], self.name))

    def synchronize(self):
        LOG.append(("sync", "host", self.name))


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


R.torch.cuda.stream = on
R.torch.cuda.Event = Event
ns = types.SimpleNamespace()
ns.score, ns.stats, ns.acc = Buf("score"), Buf("stats"), Buf("acc")
ns.snap = [(Buf(f"snap{k}.score"), Buf(f"snap{k}.stats"), Buf(f"snap{k}.acc")) for k in range(R.RING)]
ns.ring = [(Buf(f"ring{k}.score"), Buf(f"ring{k}.stats"), Buf(f"ring{k}.acc")) for k in range(R.RING)]
ns.ring_ev = [None] * R.RING
ns.side = Stream("side")
main = Stream("main")
ns._score_copy = types.MethodType(R.Residency._score_copy, ns)
for S in range(2 * R.RING + 1):
    LOG.clear()
    slot = S % R.RING
    before = ns.ring_ev[slot]
    ns._score_copy(main, slot)
    live = [e for e in LOG if e[0] == "copy" and e[3] in ("score", "stats", "acc")]
    d2h = [e for e in LOG if e[0] == "copy" and e[2].startswith("ring")]
    i_wait = next((i for i, e in enumerate(LOG) if e == ("wait", "side", "main")), None)
    i_live = [i for i, e in enumerate(LOG) if e in live]
    i_d2h = [i for i, e in enumerate(LOG) if e in d2h]
    if S == 0:
        check("1. the live scores, stats and credit counter are read on main only, into the slot's snapshot",
              len(live) == 3 and all(e[1] == "main" and e[2].startswith(f"snap{slot}") for e in live), str(live))
        check("2. the side stream waits for main after the snapshot and before its D2H copies, which read the snapshot",
              i_wait is not None and max(i_live) < i_wait < min(i_d2h) and len(d2h) == 3 and
              all(e[1] == "side" and e[3].startswith(f"snap{slot}") for e in d2h), str(LOG))
    if before is not None and S == R.RING:
        i_sync = next((i for i, e in enumerate(LOG) if e == ("sync", "host", before.name)), None)
        check("3. a slot's earlier D2H copy is waited for before its snapshot is rewritten",
              i_sync is not None and i_sync < min(i_live), str(LOG[:3]))


import numpy as np  # noqa: E402

a = np.random.default_rng(1).integers(0, 1 << 40, size=(92, 896), dtype=np.int64)
f0, f1 = R._fingerprint(a), R._fingerprint(a.copy())
b = a.copy()
b[50, 300] += 1
check("K31_RES_PLAN_TRACE's fingerprint: the same scores give the same 32 bits, one word changed gives others",
      f0 == f1 and R._fingerprint(b) != f0 and 0 <= f0 < 1 << 32, f"{f0:08x} {R._fingerprint(b):08x}")
print("RES SNAP: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
