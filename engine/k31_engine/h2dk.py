"""K31_H2D_KERNEL=1 (docs/small-copies.md): a step's small uploads by kernels that read pinned host memory in place.

The GPU's host-to-device copies run one after another, so a small one (a step's request index, its offsets, the
residency's map updates) waits for the promotions' 9 MB records queued ahead of it, sometimes for a millisecond, between
two forwards where everything waits for it. A kernel reading pinned memory over C2C queues behind nothing."""
import importlib
import os
import sys

import numpy as np
import torch

ON = os.environ.get("K31_H2D_KERNEL", "0") == "1"
SLOT_BYTES, SLOTS = 16384, 128
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_DT = {torch.int32: np.int32, torch.int64: np.int64, torch.float32: np.float32}
_S: dict = {"ring": None, "n": 0}


def view(pinned: torch.Tensor) -> torch.Tensor:
    """A device tensor over pinned host memory (nothing is copied; the caller keeps `pinned` alive)."""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    return get_accelerator_view_from_cpu_tensor(pinned)


class Ring:
    """Pinned slots the GPU reads in place; a slot is written again only once the GPU has passed its last reader."""

    def __init__(self):
        self.pin = torch.zeros(SLOTS * SLOT_BYTES, dtype=torch.uint8, pin_memory=True)
        self.np = self.pin.numpy()
        self.dev = view(self.pin)
        self.ev = [None] * SLOTS
        self.k = -1

    def put(self, a: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        """Array `a` (contiguous, at most SLOT_BYTES) in the next slot: its device view. The caller launches its reader
        on the current stream, then calls done()."""
        self.k = k = (self.k + 1) % SLOTS
        ev = self.ev[k]
        if ev is not None and not ev.query():
            ev.synchronize()
        off = k * SLOT_BYTES
        self.np[off:off + a.nbytes] = a.reshape(-1).view(np.uint8)
        return self.dev[off:off + a.nbytes].view(dtype).view(a.shape)

    def done(self) -> None:
        if self.ev[self.k] is None:
            self.ev[self.k] = torch.cuda.Event()
        self.ev[self.k].record()


def upload(orig, data, device=None, dtype=None, out=None):
    """vLLM's async_tensor_h2d by a kernel where it can be (a small numpy array of a plain type, not under graph
    capture), else `orig`."""
    want = dtype if dtype is not None else out.dtype if out is not None else \
        torch.from_numpy(data).dtype if isinstance(data, np.ndarray) else None
    if not isinstance(data, np.ndarray) or want not in _DT or not 0 < data.size * 8 <= SLOT_BYTES or \
            (out is not None and (out.dtype != want or tuple(out.shape) != data.shape)) or \
            torch.cuda.is_current_stream_capturing():
        return orig(data, device=device, dtype=dtype, out=out)
    if _S["ring"] is None:
        _S["ring"] = Ring()
    ring = _S["ring"]
    src = ring.put(np.ascontiguousarray(data, dtype=_DT[want]), want)
    got = torch.add(src, 0, out=out) if out is not None else torch.add(src, 0)
    ring.done()
    _S["n"] += 1
    return got


def bind(runner) -> None:
    """runner.load_model: the runner module's uploads by kernels."""
    if not ON:
        return
    for name in (type(runner).__module__, "vllm.models.kimi_k3.nvidia.kda_metadata"):
        module = importlib.import_module(name)
        orig = getattr(module, "async_tensor_h2d", None)
        if orig is None or getattr(orig, "_k31_h2dk", False):
            continue

        def async_tensor_h2d(data, device=None, dtype=None, out=None, _orig=orig):
            return upload(_orig, data, device, dtype, out)
        async_tensor_h2d._k31_h2dk = True
        module.async_tensor_h2d = async_tensor_h2d
    _LOG("K31_H2D_KERNEL: a step's small uploads by kernels reading pinned host memory, not by the copy engine")
