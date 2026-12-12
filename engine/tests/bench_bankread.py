"""The bank fill's reads on this host, CPU only: one layer's hi2 records, picked in runs of consecutive ids as a layer's
bank is (about half the layer's experts), read four ways into fresh anonymous memory as the engine's start-up does:
  A  buffered, one thread, one read per run: the bank fill as it was (hook._load_bank's loop before storeio.read_records)
  B  storeio.read_records with one reader: O_DIRECT, runs cut into pieces of PIECE records
  C  storeio.read_records with READERS readers: the bank fill now
  D  buffered, READERS threads, the same pieces
The file's cached pages are dropped (POSIX_FADV_DONTNEED) before each buffered way, so every read comes from the drive.
All four must give the same bytes.
   python3 -I bench_bankread.py STORE LAYER GB [READERS] [PIECE]      (e.g. /hi2 50 4 12 4)"""
import json
import mmap
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import storeio  # noqa: E402

store, layer, gb = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
readers = int(sys.argv[4]) if len(sys.argv) > 4 else 12
piece = int(sys.argv[5]) if len(sys.argv) > 5 else 4
path = os.path.join(store, f"L{layer:02d}.hi2")
R = json.load(open(os.path.join(store, "layout.json")))["record_bytes"]
n_rec = os.path.getsize(path) // R
rng = random.Random(1234)
ids, e = [], rng.randrange(0, 16)
while e < n_rec and len(ids) * R < gb * 1e9:                 # runs of 1-16 ids, gaps of 1-16: about half the layer
    run = rng.randint(1, 16)
    ids.extend(range(e, min(e + run, n_rec)))
    e += run + rng.randint(1, 16)
G = len(ids)
runs, j = [], 0
while j < G:
    k = j
    while k + 1 < G and ids[k + 1] == ids[k] + 1:
        k += 1
    runs.append((j, k + 1))
    j = k + 1
pieces = [(a, min(a + piece, b)) for a, b in runs for a in range(a, b, piece)]
print(f"layer {layer}: {G} of {n_rec} records ({G * R / 1e9:.2f} GB) in {len(runs)} runs, {len(pieces)} pieces of up to "
      f"{piece}; {readers} readers; {storeio.describe(storeio.drive_info(path))}", flush=True)


def drop() -> None:
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def fresh():
    buf = mmap.mmap(-1, G * R)
    return buf, np.frombuffer(buf, dtype=np.uint8).reshape(G, R)


def plain(fd: int, a, pos: int) -> None:
    view = memoryview(a).cast("B")
    while view:
        n = os.preadv(fd, [view], pos)
        if n <= 0:
            raise IOError(f"short read in {path} at {pos}")
        view, pos = view[n:], pos + n


def way_a(a) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        for p0, p1 in runs:
            plain(fd, a[p0:p1], ids[p0] * R)
    finally:
        os.close(fd)


def buffered_piece(a, p) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        plain(fd, a[p[0]:p[1]], ids[p[0]] * R)
    finally:
        os.close(fd)


def parallel(fn):
    def go(a) -> None:
        with ThreadPoolExecutor(readers) as pool:
            for f in [pool.submit(fn, a, p) for p in pieces]:
                f.result()
    return go


ref = None
ok = True
for tag, what, fn, cold in (("C", f"read_records, {readers} readers (the bank fill now)",
                             lambda a: storeio.read_records(path, a, ids, R, readers, piece), False),
                            ("B", "read_records, 1 reader", lambda a: storeio.read_records(path, a, ids, R, 1, piece), False),
                            ("A", "buffered, 1 thread, a read per run (the fill so far)", way_a, True),
                            ("D", f"buffered, {readers} threads", parallel(buffered_piece), True)):
    if cold:
        drop()
    buf, a = fresh()
    t0 = time.perf_counter()
    fn(a)
    dt = time.perf_counter() - t0
    same = ""
    if ref is None:
        ref = a
        keep = buf
    else:
        eq = bool(np.array_equal(a, ref))
        ok &= eq
        same = "  bytes equal to C" if eq else "  BYTES DIFFER FROM C"
    print(f"{tag}  {what:52s} {dt:7.2f} s  {G * R / dt / 1e9:6.2f} GB/s{same}", flush=True)
    if a is not ref:
        del a
        buf.close()
drop()
print("PASS: the four ways read the same bytes" if ok else "FAILED: the ways differ", flush=True)
