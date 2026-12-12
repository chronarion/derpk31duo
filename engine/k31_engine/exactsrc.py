"""K31_EXACT_SRC=store: the resident experts' exact rows rebuilt from the record store instead of read from the
official checkpoint, so a station needs only the store (hi2 + lo2 records, ~1.37 TB) and not the checkpoint as well.

Each expert's MXFP4 codes are split in the store: the top two bits of every 4-bit code in its hi2 record (the 2-bit
record the stager and the RTX band use) and the bottom two in its lo2 record, which also holds the exact scale bytes
(store/build_store.py). The promotion merge (stager.merge) puts them back together into a kernel-layout row; it is what
promotions already use, and the merged rows equal what vLLM's loader writes from the checkpoint, bit for bit
(tests/check_exact_src_cpu.py: 976 experts over 7 layers, resident and staged ones). `StoreRows.write_rows` does the
same for the rows bound at start-up: the records of a batch of experts are read into registered host memory (the merge
reads them there) and merged into their rows on the current stream. `check_rows` compares bound rows with their
records again (code bytes, and the scale bytes whatever the rows' scale format), for the start-up self-check.
"""
import mmap
import os
from concurrent.futures import ThreadPoolExecutor

import torch

from . import recfmt


def _pread_all(fd: int, view: memoryview, pos: int, what: str) -> None:
    while view:
        n = os.preadv(fd, [view], pos)
        if n <= 0:
            raise IOError(f"short read in {what} at {pos}")
        view, pos = view[n:], pos + n


class StoreRows:
    """Rows from hi2 + lo2 records, `batch` experts at a time through one registered staging buffer."""

    def __init__(self, store: str, layout: dict, batch: int = 16, workers: int = 8, blocks: int = 152):
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        self.store, self.layout, self.batch, self.blocks = store, layout, batch, blocks
        self.R, self.RL = layout["record_bytes"], recfmt.lo2_bytes(layout)
        self.mm = mmap.mmap(-1, batch * (self.R + self.RL))
        self.t = torch.frombuffer(self.mm, dtype=torch.uint8)
        if int(torch.cuda.cudart().cudaHostRegister(self.t.data_ptr(), self.t.numel(), 0x3)) != 0:
            raise RuntimeError(f"K31_EXACT_SRC=store: could not pin {self.t.numel() >> 20} MiB of staging")
        self.dv = get_accelerator_view_from_cpu_tensor(self.t)
        self.hi = self.t[:batch * self.R].view(batch, self.R)
        self.lo = self.t[batch * self.R:].view(batch, self.RL)
        self.pool = ThreadPoolExecutor(workers)
        self.last_bytes = 0

    def _read(self, layer: int, experts) -> None:
        fds = {ext: os.open(os.path.join(self.store, f"L{layer:02d}.{ext}"), os.O_RDONLY) for ext in ("hi2", "lo2")}
        try:
            jobs = []
            for k, e in enumerate(experts):
                jobs.append(self.pool.submit(_pread_all, fds["hi2"], memoryview(self.hi[k].numpy()), e * self.R,
                                             f"L{layer:02d}.hi2"))
                jobs.append(self.pool.submit(_pread_all, fds["lo2"], memoryview(self.lo[k].numpy()), e * self.RL,
                                             f"L{layer:02d}.lo2"))
            for j in jobs:
                j.result()
        finally:
            for fd in fds.values():
                os.close(fd)

    def write_rows(self, layer: int, experts, mod, row0: int, dev) -> int:
        """experts[i] -> row row0 + i of the module's four kernel tensors. Returns the bytes read."""
        from .stager import merge
        base = self.dv.data_ptr()
        lo0 = base + self.batch * self.R
        n = 0
        stream = torch.cuda.current_stream(dev)
        for i in range(0, len(experts), self.batch):
            chunk = experts[i:i + self.batch]
            stream.synchronize()                          # the previous chunk's merges read the staging buffer
            self._read(layer, chunk)
            for k in range(len(chunk)):
                merge(base + k * self.R, lo0 + k * self.RL, mod, row0 + i + k, self.layout, blocks=self.blocks)
            n += len(chunk) * (self.R + self.RL)
        stream.synchronize()
        self.last_bytes = n
        return n

    def close(self) -> None:
        self.pool.shutdown()
        torch.cuda.cudart().cudaHostUnregister(self.t.data_ptr())
        del self.dv, self.hi, self.lo, self.t
        self.mm.close()


def merged_codes(hi: torch.Tensor, lo: torch.Tensor, layout: dict) -> torch.Tensor:
    """The code bytes (w13 then w2, memory order) of an expert's row from its hi2 and lo2 records (either hi2 format:
    the code bytes come first in both). Record byte j holds four 2-bit pairs, lo(2j) | hi(2j) << 2 | lo(2j+1) << 4 |
    hi(2j+1) << 6 (the low / high nibble of native byte 2j or 2j + 1): hi2 has each nibble's top two bits, lo2 the bottom
    two; nibble = (top << 2) | bottom."""
    c = layout["codes_bytes"]
    h, l_ = hi[:c].to(torch.int32), lo[:c].to(torch.int32)
    nib = [(((h >> (2 * k)) & 3) << 2) | ((l_ >> (2 * k)) & 3) for k in range(4)]
    return torch.stack((nib[0] | (nib[1] << 4), nib[2] | (nib[3] << 4)), dim=-1).reshape(-1).to(torch.uint8)


def check_rows(mod, rows_experts, layer: int, store: str, layout: dict) -> list:
    """Rows against their records: [(row, expert, what differs)] for the rows that differ (code bytes of w13 / w2, the
    scale bytes as the row stores them, decoded to UE8M0 when the rows hold 6-bit codes)."""
    from .stager import _row_bytes
    from . import stager2
    R, RL = layout["record_bytes"], recfmt.lo2_bytes(layout)
    nb = layout["native_bytes"]
    c, sf = layout["codes_bytes"], nb["w13s"] + nb["w2s"]
    bad = []
    for row, e in rows_experts:
        rec = {}
        for ext, size in (("hi2", R), ("lo2", RL)):
            buf = bytearray(size)
            fd = os.open(os.path.join(store, f"L{layer:02d}.{ext}"), os.O_RDONLY)
            try:
                _pread_all(fd, memoryview(buf), e * size, f"L{layer:02d}.{ext}")
            finally:
                os.close(fd)
            rec[ext] = torch.frombuffer(buf, dtype=torch.uint8)
        dev = mod.w13_weight.device
        codes = merged_codes(rec["hi2"].to(dev), rec["lo2"].to(dev), layout)
        got = torch.cat((_row_bytes(mod.w13_weight, row), _row_bytes(mod.w2_weight, row)))
        what = []
        if not torch.equal(got, codes):
            what.append("codes")
        if not torch.equal(stager2.row_scales(mod, row).to(dev), rec["lo2"][c:c + sf].to(dev)):
            what.append("scales")
        if what:
            bad.append((row, e, what))
    return bad
