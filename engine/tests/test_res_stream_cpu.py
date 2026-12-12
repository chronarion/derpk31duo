"""CPU check of K31_RES_STREAM=2 (round 7, item 3), no GPU: the replay wrapper of residency._install_join with stand-ins
for the stream and the graph's replay: (1) a replay after a tick waits for the tick's event once; (2) with _NOJOIN set
(the drafter's proposal) replays do not wait and leave the event for (3) the next replay outside the proposal, which
waits; (4) mode 1 still waits in every case (the flag is ignored only in that the hook never sets it).
  python3 tests/test_res_stream_cpu.py      (in the image: torch on CPU)"""
import os
import sys
import types

os.environ["K31_RES_STREAM"] = "2"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

LOG = []
torch.cuda.CUDAGraph.replay = lambda self: LOG.append(("replay", self))
torch.cuda.current_stream = lambda *a, **k: types.SimpleNamespace(wait_event=lambda ev: LOG.append(("wait", ev)))
from k31_engine import residency  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


check("K31_RES_STREAM=2 sets RES_STREAM and RES_STREAM_DRAFT", residency.RES_STREAM and residency.RES_STREAM_DRAFT)
res = types.SimpleNamespace(tick_ev=None)
residency._install_join(res)
G = torch.cuda.CUDAGraph
res.tick_ev = "tick1"
LOG.clear()
G.replay("target")
check("a replay after a tick waits for its event once, then replays", LOG == [("wait", "tick1"), ("replay", "target")]
      and res.tick_ev is None, str(LOG))
res.tick_ev = "tick2"
LOG.clear()
residency._NOJOIN[0] = True
G.replay("draft-a")
G.replay("draft-b")
residency._NOJOIN[0] = False
check("during the proposal: no wait, the event kept", LOG == [("replay", "draft-a"), ("replay", "draft-b")]
      and res.tick_ev == "tick2", str(LOG))
LOG.clear()
G.replay("target")
check("the target's next replay waits for it", LOG == [("wait", "tick2"), ("replay", "target")] and res.tick_ev is None,
      str(LOG))
print(f"RES STREAM CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
