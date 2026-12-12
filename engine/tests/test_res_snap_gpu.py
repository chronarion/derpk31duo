"""GPU check of L9d's plan split (K31_RES_DET's score copy, residency.Residency._score_copy): does a D2H copy of the
live scores on the side stream read a later state when the copy engines are busy, and does the snapshot order never?
Per trial, as one tick does it: D2H write-backs of WB MB on their own stream (the tick's landings), then the score copy
for the plan, then on the forwards' stream a forward of F ms (a GPU sleep) and the next step's commit (scores + 1).
  old:  the side stream waits for main and copies the live scores (L9d's build)
  snap: main copies the scores into a device snapshot first; the side stream copies the snapshot (the fix)
A trial is "late" when the plan's copy holds the commit's +1. The fix must show 0 late trials everywhere; the old order
is late wherever the queue in front of its copy outlasts the forward (which says how L9d's stations could split).
  python3 tests/test_res_snap_gpu.py        (one GPU, ~1 min; "RES SNAP GPU: PASS")"""
import sys

import torch

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
n = 92
score = torch.zeros((n, 896), dtype=torch.int64, device=dev)
snap = torch.empty_like(score)
ring = torch.empty((n, 896), dtype=torch.int64, pin_memory=True)
main = torch.cuda.current_stream()
side, wb = torch.cuda.Stream(), torch.cuda.Stream()
WB_MAX = 2048
src = torch.empty(WB_MAX << 20, dtype=torch.uint8, device=dev)
dst = torch.empty(WB_MAX << 20, dtype=torch.uint8, pin_memory=True)


def calib():
    """GPU sleep cycles per ms, measured."""
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    torch.cuda._sleep(20_000_000)
    b.record()
    b.synchronize()
    return 20_000_000 / a.elapsed_time(b)


cyc_ms = calib()


def trial(order, wb_mb, fwd_ms):
    score.fill_(7)
    torch.cuda.synchronize()
    ev_u = torch.cuda.Event()
    ev_u.record(main)
    if wb_mb:                                       # the tick's write-backs, 9 MB pieces, issued before the copy
        wb.wait_event(ev_u)
        with torch.cuda.stream(wb):
            for k in range(0, wb_mb, 9):
                m = min(9, wb_mb - k) << 20
                dst[k << 20:(k << 20) + m].copy_(src[k << 20:(k << 20) + m], non_blocking=True)
    if order == "snap":
        snap.copy_(score)                           # on main, in stream order
        side.wait_stream(main)
        with torch.cuda.stream(side):
            ring.copy_(snap, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(side)
    else:
        side.wait_stream(main)
        with torch.cuda.stream(side):
            ring.copy_(score, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(side)
    if fwd_ms > 0:                                  # the next forward on main, then its commit
        torch.cuda._sleep(int(fwd_ms * cyc_ms))
    score.add_(1)
    ev.synchronize()
    torch.cuda.synchronize()
    v = int(ring[0, 0])
    assert v in (7, 8), v
    return v == 8


print(f"device {torch.cuda.get_device_name(dev)}; {cyc_ms:.3g} cycles per ms", flush=True)
for _ in range(3):
    trial("old", 64, 1)
    trial("snap", 64, 1)
late = {"old": 0, "snap": 0}
tot = {"old": 0, "snap": 0}
for wb_mb in (0, 128, 512, 1024, 2048):
    row = []
    for fwd in (0.5, 2, 5, 10, 25):
        for order in ("old", "snap"):
            k = sum(trial(order, wb_mb, fwd) for _ in range(8))
            late[order] += k
            tot[order] += 8
            row.append(f"{order} {k}/8")
    print(f"write-backs {wb_mb:5d} MB, forward 0.5/2/5/10/25 ms: " + ", ".join(row), flush=True)
torch.cuda.synchronize()
print(f"late trials: old {late['old']} of {tot['old']}, snapshot {late['snap']} of {tot['snap']}", flush=True)
ok = late["snap"] == 0
print(f"RES SNAP GPU: {'PASS' if ok else 'FAIL'} (the snapshot order read the tick's state in every trial"
      f"{'' if ok else ': it did not'}; the old order was late in {late['old']} of {tot['old']})", flush=True)
sys.exit(0 if ok else 1)
