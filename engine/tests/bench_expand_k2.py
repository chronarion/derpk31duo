"""The prompt path's expand (stager2.expand: hi2-k2 records in HBM -> 128 native rows with 6-bit scale rows, K31_STAGER_SWAR as
fast.env sets it) alone on the GB300, against what HBM gives the same traffic: in LC2X's trace a round's expand took
0.87 ms for 128 records (read 1.09 GB, write 2.2 GB: ~3.8 TB/s). Grids of 608 (the default) to 4,864 blocks; then
references: torch's copy of the records (read = write) and a read-once write-twice cat; and the expand of 128 records in
two halves at once on two streams. Prints ms and TB/s, medians of REPS (10). GB300 alone, ~1 min.
   python3 bench_expand_k2.py        (from engine/tests; K31_ENGINE_DIR=/engine)"""
import os
import statistics
import sys

os.environ.setdefault("K31_STAGER_SWAR", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import k2_testlib as tl  # noqa: E402
from k2_testlib import LAYOUT_K2, recfmt  # noqa: E402
from k31_engine import sf6, stager2  # noqa: E402

dev = torch.device("cuda")
REPS = int(os.environ.get("REPS", "10"))
N = 128


class Mod:
    """The four kernel tensors of `rows` experts as vLLM registers them, with 6-bit scale banks (test_celane_pool_k2.py's)."""
    def __init__(self, rows):
        self.w13_weight = torch.zeros((rows, 6144, 1792), dtype=torch.int8, device=dev)
        self.w2_weight = torch.zeros((rows, 3584, 1536), dtype=torch.int8, device=dev)
        self.w13_weight_scale = torch.zeros((rows, 28, 6144), dtype=torch.int32, device=dev).transpose(1, 2)
        self.w2_weight_scale = torch.zeros((rows, 24, 3584), dtype=torch.int32, device=dev).transpose(1, 2)
        self._k31_sf6 = (torch.zeros((rows, sf6.row_bytes(6144, 28)), dtype=torch.uint8, device=dev),
                         torch.zeros((rows, sf6.row_bytes(3584, 24)), dtype=torch.uint8, device=dev))


def timed(fn, reps=REPS):
    ts = []
    for _ in range(reps + 2):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts[2:])


mod = Mod(N)
R = LAYOUT_K2["record_bytes"]
k1 = tl.synth_records(8, seed=11)
k2 = recfmt.k1_to_k2(k1, LAYOUT_K2)[0].to(dev)
src = torch.empty((N, R), dtype=torch.uint8, device=dev)
for i in range(N):
    src[i, :k2.shape[1]] = k2[i % k2.shape[0]]
row_bytes = sum(t[0].numel() * t.element_size() for t in (mod.w13_weight, mod.w2_weight)) + \
    sum(t[0].numel() for t in mod._k31_sf6)
traffic = N * (R + row_bytes)
print(f"{N} records of {R} B -> rows of {row_bytes} B: {traffic / 1e9:.2f} GB of HBM traffic a round", flush=True)
stager2.expand(src.data_ptr(), R, N, mod, 0, LAYOUT_K2, 608)          # (compile)
torch.cuda.synchronize()
ref = [mod.w13_weight.clone(), mod.w2_weight.clone(), mod._k31_sf6[0].clone(), mod._k31_sf6[1].clone()]
for blocks in (608, 1216, 2432, 4864):
    ms = timed(lambda: stager2.expand(src.data_ptr(), R, N, mod, 0, LAYOUT_K2, blocks))
    same = all(torch.equal(a, b) for a, b in zip(ref, [mod.w13_weight, mod.w2_weight, *mod._k31_sf6]))
    print(f"expand, {blocks} blocks: {ms:.3f} ms = {traffic / ms / 1e9:.2f} TB/s{'' if same else '  (ROWS DIFFER)'}", flush=True)
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()


def halves():
    cur = torch.cuda.current_stream()
    s1.wait_stream(cur)
    s2.wait_stream(cur)
    with torch.cuda.stream(s1):
        stager2.expand(src.data_ptr(), R, N // 2, mod, 0, LAYOUT_K2, 608)
    with torch.cuda.stream(s2):
        stager2.expand(src[N // 2].data_ptr(), R, N // 2, mod, N // 2, LAYOUT_K2, 608)
    cur.wait_stream(s1)
    cur.wait_stream(s2)


ms = timed(halves)
print(f"expand as two halves on two streams: {ms:.3f} ms = {traffic / ms / 1e9:.2f} TB/s", flush=True)
dst = torch.empty_like(src)
ms = timed(lambda: dst.copy_(src))
print(f"reference: copy of the records (read {src.numel() / 1e9:.2f} GB, write as much): {ms:.3f} ms = "
      f"{2 * src.numel() / ms / 1e9:.2f} TB/s", flush=True)
del dst
two = torch.empty((N, 2 * R), dtype=torch.uint8, device=dev)
ms = timed(lambda: torch.cat((src, src), dim=1, out=two))
print(f"reference: read once, write twice (cat): {ms:.3f} ms = {3 * src.numel() / ms / 1e9:.2f} TB/s", flush=True)
print("EXPAND BENCH: DONE")
