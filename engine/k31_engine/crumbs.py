"""K31_CRUMBS=1 (a diagnostic, off by default): which kernel the GPU was at when it failed.

Behind every Triton kernel, every replay of a CUDA graph and a few of this engine's launches, their stream writes a running number to
pinned host memory (cuStreamWriteValue64: the GPU's front end writes it, no kernel does). When a step fails, vLLM dumps its inputs;
this module's lines come first: for every stream, the last number that arrived and what was launched behind it. The kernel that failed
is the first of those on one of the streams, or a kernel without a number (torch's own) just ahead of it. The runtime flags' file may
turn the marks off and on again (K31_CRUMBS).

With it, the small tensors a moved preparation (K31_PREP_SIDE) made are noted too, and looked at again two steps later: what no longer
holds what it held is counted, and logged with what is there now.

K31_JITTER=P,MS (a runtime flag): with probability P a mark is followed by a pause of the host's of MS milliseconds. Streams that wait
for each other properly give the same tokens whatever the host's timing; a missing wait shows."""
import ctypes
import importlib
import os
import random
import sys
import threading
import time

import torch

from . import flags

ON = os.environ.get("K31_CRUMBS", "0") == "1"
LOG, STREAMS = 8192, 64                                # launches remembered, streams
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")        # noqa: E731
_S: dict = {"pin": None, "cu": None, "n": 0, "slot": {}, "graphs": {}, "bad": 0, "jitter": ("", 0.0, 0.0), "pauses": 0}
_RNG = random.Random(1)
GW, GN = 64, 8                                         # values noted per step, steps
_G: dict = {"ring": None, "n": 0, "total": None, "seen": None, "pin": None, "ev": None, "told": 0}
_LAST: list = [None] * LOG
_MU = threading.Lock()


def mark(name: str) -> None:
    """The current stream notes that what it was given so far is done."""
    if _S["cu"] is None or flags.get("K31_CRUMBS", "1") != "1" or torch.cuda.is_current_stream_capturing():
        return
    st = torch.cuda.current_stream().cuda_stream
    with _MU:
        i = _S["slot"].setdefault(st, len(_S["slot"]))
        _S["n"] = n = _S["n"] + 1
        _LAST[n % LOG] = (n, i, name)
    rc = 1 if i >= STREAMS else _S["cu"](st, _S["base"] + 64 * i, n, 0)
    if rc:
        _S["bad"] += 1
        if n == 1:
            _S["cu"] = None
            _LOG(f"WARNING K31_CRUMBS: off (cuStreamWriteValue64 gives {rc})")
            return
    j = flags.get("K31_JITTER", "")
    if j:
        if j != _S["jitter"][0]:
            p, ms = j.split(",")
            _S["jitter"] = (j, float(p), float(ms) / 1e3)
        if _RNG.random() < _S["jitter"][1]:
            _S["pauses"] += 1
            if _S["pauses"] in (1, 100) or _S["pauses"] % 1000 == 0:
                _LOG(f"K31_JITTER={j}: {_S['pauses']} pauses of the host")
            time.sleep(_S["jitter"][2])


def report() -> list:
    """The streams' states, one line each."""
    done = _S["pin"].view(torch.int64)[::8].tolist()
    es = sorted(e for e in _LAST if e is not None)
    out = [f"K31_CRUMBS: {_S['n']} launches noted" + (f", {_S['bad']} could not be" if _S["bad"] else "") +
           (f"; {_S['pauses']} pauses of K31_JITTER" if _S["pauses"] else "")]
    for st, i in sorted(_S["slot"].items(), key=lambda kv: kv[1]):
        mine = [e for e in es if e[1] == i]
        late = [e for e in mine if e[0] > done[i]]
        ok = [e for e in mine if e[0] <= done[i]]
        if not mine:
            continue
        out.append(f"K31_CRUMBS stream {i}{' (default)' if st == 0 else ''}: done to #{done[i]} "
                   f"({', '.join(e[2] for e in ok[-3:])}); " + (f"{len(late)} behind it: " + ", ".join(
                       f"#{e[0]} {e[2]}" for e in late[:8]) if late else "nothing behind it"))
    return out


def _small(batch) -> list:
    return [t.view(-1)[:24] for t in (batch.idx_mapping, batch.cu_num_logits, batch.expanded_idx_mapping, batch.expanded_local_pos)]


def guard(kept, side) -> None:
    """prepside.py, after a step whose input preparation ran on the stream `side`: its batch is kept[-1][0]. Notes the batch's
    small tensors, and compares the oldest kept one's with what was noted of them."""
    if _S["cu"] is None or flags.get("K31_CRUMBS", "1") != "1":
        return
    n, _G["n"] = _G["n"], _G["n"] + 1
    if _G["ring"] is None:
        dev = kept[-1][0].idx_mapping.device
        with torch.cuda.stream(side):                    # (zeroed there: their first readers)
            _G["ring"] = torch.zeros((GN, GW), dtype=torch.int64, device=dev)
            _G["total"], _G["seen"] = (torch.zeros(k, dtype=torch.int64, device=dev) for k in (1, GW))
        _G["pin"] = torch.zeros(1 + GW, dtype=torch.int64, pin_memory=True)
        _G["who"] = [0] * GN
    with torch.cuda.stream(side):
        v = torch.cat([t.to(torch.int64) for t in _small(kept[-1][0])])[:GW]
        _G["ring"][n % GN, :v.numel()] = v
        _G["who"][n % GN] = id(kept[-1][0])
        if len(kept) >= 3 and _G["who"][(n - 2) % GN] == id(kept[0][0]):
            w = torch.cat([t.to(torch.int64) for t in _small(kept[0][0])])[:GW]
            ne = (w != _G["ring"][(n - 2) % GN, :w.numel()]).sum()
            _G["seen"][:w.numel()] = torch.where(ne > 0, w, _G["seen"][:w.numel()])
            _G["total"] += ne
        if n % 100 == 0:
            if _G["ev"] is not None and _G["ev"].query():
                bad = int(_G["pin"][0])
                if bad != _G["told"]:
                    _G["told"] = bad
                    _LOG(f"WARNING K31_CRUMBS: {bad} values of a kept batch changed under it; the last one's now: "
                         + " ".join(f"{x & (1 << 64) - 1:x}" for x in _G["pin"][1:33].tolist()))
                elif n in (200, 2000):
                    _LOG(f"K31_CRUMBS: the kept batches' tensors are what they were ({n} steps)")
            if _G["ev"] is None or _G["ev"].query():
                _G["pin"][:1].copy_(_G["total"], non_blocking=True)
                _G["pin"][1:].copy_(_G["seen"], non_blocking=True)
                _G["ev"] = torch.cuda.Event()
                _G["ev"].record()


def _wrap(obj, name: str, label) -> None:
    """obj.name, followed by a mark; label: its text, or a function of the call's arguments."""
    orig = getattr(obj, name, None)
    if orig is None or getattr(orig, "_k31_crumb", False):
        return

    def run(*a, **kw):
        out = orig(*a, **kw)
        mark(label(*a, **kw) if callable(label) else label)
        return out
    run._k31_crumb = True
    setattr(obj, name, run)


def install() -> None:
    """The marks (no engine needed: the unit test's part)."""
    if _S["cu"] is not None:
        return
    fn = ctypes.CDLL("libcuda.so.1").cuStreamWriteValue64_v2
    fn.restype, fn.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint]
    _S["pin"] = pin = torch.zeros(64 * STREAMS, dtype=torch.uint8, pin_memory=True)
    _S["base"], _S["cu"] = pin.data_ptr(), fn
    from triton.runtime.jit import JITFunction
    orig = JITFunction.run

    def run(self, *a, grid, warmup, **kw):
        out = orig(self, *a, grid=grid, warmup=warmup, **kw)
        if not warmup:
            mark(getattr(self, "_fn_name", "") or self.__name__)
        return out
    JITFunction.run = run
    G = torch.cuda.graphs.CUDAGraph
    replay0 = G.replay

    def replay(self):
        k = _S["graphs"].setdefault(id(self), len(_S["graphs"]))
        mark(f"(before graph {k})")
        out = replay0(self)
        mark(f"graph {k}")
        return out
    G.replay = replay


def bind(runner) -> None:
    """runner.load_model, after the other modules' binds."""
    if not ON or _S["cu"] is not None:
        return
    install()
    from . import ctxearly, kdacommit, prepside, vsplit
    _wrap(kdacommit, "launch", "kdacommit")
    _wrap(ctxearly, "project", "the context projection")
    _wrap(prepside, "_meet", "(main waits for the side stream)")
    _wrap(importlib.import_module(type(runner).__module__), "async_tensor_h2d", "upload")
    W = getattr(vsplit, "CudaWire", None)
    if W is not None:
        _wrap(W, "_ring", lambda self, tag, *a, **kw: f"ring {tag}")
        _wrap(W, "_gather", lambda self, tag, *a, **kw: f"gather {tag}")
    from vllm.v1.engine import core
    orig = core.dump_engine_exception

    def dump_engine_exception(*a, **kw):
        try:
            for line in report():
                _LOG(line)
        except Exception as e:                          # noqa: BLE001 (vLLM's dump still follows)
            _LOG(f"K31_CRUMBS: no report ({type(e).__name__}: {e})")
        return orig(*a, **kw)
    core.dump_engine_exception = dump_engine_exception
    _LOG("K31_CRUMBS: every launch leaves a number in host memory (a diagnostic)")
