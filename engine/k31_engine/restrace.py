"""K31_RES_TRACE=1 (1.10, plan-1.10-pool.md section 2; the residency trace window RESTR1, ported onto 1.9.1's tree with
the tick item's stamps): the residency tick's critical path, one row per plan tick (K31_RES_DET's tick S) in two rings
of RING rows (row S % RING), off by default.

  host    CLOCK_REALTIME ns of the tick's entry and of each section's end (residency._lap: now, land, scores, plan,
          swaps, writes, submit, d2h), the thread's CPU time at entry and at exit, the time the next replay joined the
          tick's GPU work (residency._install_join), the exit, and counts (a decision tick, promotions landed, swaps
          decided, landings put off); then (1.10's tick item) the wait for the scores a decision reads: its start and
          end (w0, w1: around the event's synchronize, wherever K31_RES_SCORE_WAIT puts it), the landing loop's start
          (l0; its end is the land section's), the plan hash's start and end (hash0, hash1: owner.Plan.step's own
          stamps) and the band feed's end (feed)
  device  the GPU's %globaltimer where the residency stream's work for the tick begins (r0) and ends (r1), and on the
          forward's stream just before the next replay's wait for it (a: main's arrival) and just after (c: main's
          continuation); a one-program Triton kernel each, launched outside any graph

The exposed wait is max(0, r1 - a). r0 is also where the GPU finished the step's work submitted before the tick (the
stream waits for it), so a - r0 bounds from below how long main sat idle before the next replay: the host's lateness on
the GPU's clock. A daemon thread appends both rings to DUMP_DIR/res-trace-ROLE.bin every K31_RES_TRACE_DUMP_S seconds
(20): a header <dqqq (the host's time, RING, host columns, device columns), then int64 [RING, len(H_COLS)] and
[RING, len(D_COLS)]. Every row carries its tick in column 0; a row rewritten while it was copied shows another tick
there (the reader keeps rows whose ticks agree). -1: not stamped."""
import os
import struct
import sys
import threading
import time

import numpy as np
import torch

ON = os.environ.get("K31_RES_TRACE", "0") == "1"
RING = 8192
DUMP_S = float(os.environ.get("K31_RES_TRACE_DUMP_S", "20") or 20)
H_COLS = ("tick", "dec", "landed", "decided", "deferred", "t_entry", "cpu_entry", "now", "land", "scores", "plan",
          "swaps", "writes", "submit", "d2h", "cpu_exit", "t_join", "t_exit", "w0", "w1", "l0", "hash0", "hash1", "feed")
D_COLS = ("tick", "r0", "r1", "a", "c")
HI = {k: i for i, k in enumerate(H_COLS)}
DI = {k: i for i, k in enumerate(D_COLS)}
_S = {"host": None, "dev": None, "pin": None, "row": -1, "tick": -1, "role": "B", "dir": "/kl", "said": False}
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")                  # noqa: E731
_K = [None]


def _kernel():
    """The stamp kernel (compiled at the first call): row[col] = %globaltimer, row[0] = tick."""
    if _K[0] is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _k_stamp(row, tick, COL: tl.constexpr):
            x = tl.load(row + COL)
            t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l", [x], dtype=tl.int64, is_pure=False,
                                          pack=1)
            tl.store(row + COL, t)
            tl.store(row, tick)
        _K[0] = _k_stamp
    return _K[0]


def init(dev, role: str, dump_dir: str) -> None:
    """At the residency's start of serving: the rings, the kernel compiled once on the current stream, the dump
    thread."""
    if not ON or _S["host"] is not None:
        return
    _S["host"] = np.full((RING, len(H_COLS)), -1, dtype=np.int64)
    _S["dev"] = torch.full((RING, len(D_COLS)), -1, dtype=torch.int64, device=dev)
    _S["pin"] = torch.empty((RING, len(D_COLS)), dtype=torch.int64).pin_memory()
    _S["role"], _S["dir"], _S["devn"] = role, dump_dir, dev
    _kernel()[(1,)](_S["dev"][RING - 1], -1, COL=1)              # (compiled here, not in a tick)
    torch.cuda.current_stream(dev).synchronize()
    threading.Thread(target=_dump_loop, name="k31-res-trace", daemon=True).start()
    _LOG(f"K31_RES_TRACE: the residency tick's critical path, a ring of {RING} ticks to "
         f"{os.path.join(dump_dir, f'res-trace-{role}.bin')} every {DUMP_S:g} s")


def begin(S: int) -> None:
    if _S["host"] is None:
        return
    r = S % RING
    row = _S["host"][r]
    row[:] = -1
    row[HI["tick"]] = S
    row[HI["t_entry"]] = time.time_ns()
    row[HI["cpu_entry"]] = time.thread_time_ns()
    _S["row"], _S["tick"] = r, S


def lap(name: str) -> None:
    """residency._lap: the end of section `name` (a host column of that name)"""
    i = HI.get(name)
    if i is not None and _S["row"] >= 0:
        _S["host"][_S["row"], i] = time.time_ns()


def put(name: str, ns: int) -> None:
    """A CLOCK_REALTIME time taken elsewhere (owner.Plan.step's hash stamps) into host column `name` of the tick's row"""
    i = HI.get(name)
    if i is not None and _S["row"] >= 0 and ns is not None and ns > 0:
        _S["host"][_S["row"], i] = int(ns)


def end(S: int, dec: bool, landed: int, decided: int, deferred: int) -> None:
    if _S["host"] is None or _S["tick"] != S:
        return
    row = _S["host"][_S["row"]]
    row[HI["cpu_exit"]] = time.thread_time_ns()
    row[HI["t_exit"]] = time.time_ns()
    row[HI["dec"]] = int(bool(dec))
    row[HI["landed"]] = int(landed)
    row[HI["decided"]] = int(decided)
    row[HI["deferred"]] = int(deferred)
    _S["row"] = -1


def join_host(S: int) -> None:
    """residency._install_join's replay: the host's time at the join of tick S's GPU work"""
    if _S["host"] is not None and S >= 0:
        row = _S["host"][S % RING]
        if row[HI["tick"]] == S:
            row[HI["t_join"]] = time.time_ns()


def stamp(stream, S: int, col: str) -> None:
    """%globaltimer into device column `col` of tick S's row, on `stream` (outside any graph)."""
    if _S["dev"] is None or S < 0:
        return
    try:
        with torch.cuda.stream(stream):
            _kernel()[(1,)](_S["dev"][S % RING], S, COL=DI[col])
    except Exception as ex:                                      # noqa: BLE001  (a diagnostic: never the tick's failure)
        if not _S["said"]:
            _S["said"] = True
            _LOG(f"K31_RES_TRACE: a stamp failed ({type(ex).__name__}: {ex}); the device ring stays partial")


def _dump_loop() -> None:
    path = os.path.join(_S["dir"] if os.path.isdir(_S["dir"]) else "/tmp", f"res-trace-{_S['role']}.bin")
    side = torch.cuda.Stream(_S["devn"])
    while True:
        time.sleep(DUMP_S)
        try:
            with torch.cuda.stream(side):
                _S["pin"].copy_(_S["dev"], non_blocking=True)
            side.synchronize()
            h = _S["host"].copy()
            d = _S["pin"].numpy().copy()
            with open(path, "ab") as f:
                f.write(struct.pack("<dqqq", time.time(), RING, h.shape[1], d.shape[1]))
                f.write(h.tobytes())
                f.write(d.tobytes())
        except Exception as ex:                                  # noqa: BLE001
            _LOG(f"K31_RES_TRACE: the dump to {path} failed ({type(ex).__name__}: {ex}); the trace stops")
            return
