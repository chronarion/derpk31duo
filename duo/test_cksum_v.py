"""k_cksum_v (duok.cu, K31_LS_CKSUM_V): the lockstep's two 64-bit checksums of h bit for bit as k_cksum and k_cksum1 give
them, at decode sizes (1-9 rows: k_cksum1, unchanged), at the sizes the new kernel takes (10-40 decode rows, prompt chunks of
128-8,192 rows), with fewer real rows than the buffer (nrows), a first row past 0 (row0), a word count that is not a multiple
of 8, an h that is not 16-byte aligned (the old kernel then), extreme words, and the stamped variant (rows2); then the time
of one 8,192-row chunk's checksum with each kernel. One GB300, ~1 min.
   python3 -I test_cksum_v.py /path/to/libduok.so"""
import ctypes
import statistics
import sys

import numpy as np
import torch

H = 7168
dk = ctypes.CDLL(sys.argv[1])
V, I32, U32, U64, LL = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_ulonglong, ctypes.c_longlong
dk.duok_cksum.argtypes = [V, V, I32, V]
dk.duok_cksum_rows.argtypes = [V, V, I32, V, V, I32, LL]
dk.duok_cksum_rows2.argtypes = [V, V, I32, V, V, I32, LL, V, V, U64, U32]
dk.duok_cksum_mode.argtypes = [I32]
dk.duok_cksum_mode.restype = I32
for f in (dk.duok_cksum, dk.duok_cksum_rows, dk.duok_cksum_rows2):
    f.restype = I32
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
st = lambda: torch.cuda.current_stream().cuda_stream      # noqa: E731
fails = []


def ref(words: np.ndarray) -> tuple:
    """The two sums mod 2^64 on the CPU: sum of the words, sum of (i + 1) x word."""
    w = words.astype(np.uint64)
    i = np.arange(1, w.size + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        return int(w.sum(dtype=np.uint64)), int((i * w).sum(dtype=np.uint64))


def run(x: torch.Tensor, n: int, mode: int, nrows=None, row0: int = 0, rows2: bool = False) -> tuple:
    out = torch.full((2,), 0x5A5A5A5A, dtype=torch.int64, device=dev)       # (the launcher zeroes it, or k_cksum1 sets it)
    nr = None if nrows is None else torch.tensor([nrows], dtype=torch.int64, device=dev)
    dk.duok_cksum_mode(mode)
    if rows2:
        stamps = torch.zeros(8, dtype=torch.int64, device=dev)
        rc = dk.duok_cksum_rows2(st(), x.data_ptr(), n, out.data_ptr(), nr.data_ptr() if nr is not None else None, H, row0,
                                 stamps.data_ptr(), None, 7, 0)
    else:
        rc = dk.duok_cksum_rows(st(), x.data_ptr(), n, out.data_ptr(), nr.data_ptr() if nr is not None else None, H, row0)
    assert rc == 0, f"launch failed ({rc})"
    torch.cuda.synchronize()
    v = out.cpu().numpy().view(np.uint64)
    if rows2:
        assert int(stamps[0]) != 0, "rows2: the h-ready stamp was not written"
    return int(v[0]), int(v[1])


def case(name: str, words: torch.Tensor, n: int, nrows=None, row0: int = 0, rows2: bool = False, ptr_off: int = 0) -> None:
    """words: a 1-D uint16 device buffer; the call reads n words from words[ptr_off:] (nrows / row0 as the engine passes
    them). Reference: the CPU's sums over the words the call should count."""
    x = words[ptr_off:]
    real = n
    if nrows is not None:
        real = max(0, min(n, (nrows - row0) * H))
    want = ref(x[:real].cpu().numpy().view(np.uint16))
    old = run(x, n, 0, nrows, row0, rows2)
    new = run(x, n, 1, nrows, row0, rows2)
    ok = old == want and new == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {n} words ({real} counted), old {old == want}, new {new == want}", flush=True)
    if not ok:
        fails.append(name)


g = torch.Generator(device="cpu").manual_seed(1211)
rnd = lambda k: torch.randint(-32768, 32768, (k,), dtype=torch.int16, generator=g).to(dev)   # noqa: E731  (raw words)
# decode calls (k_cksum1 for up to 9 rows), the calls of 10-40 rows of several conversations, prompt chunks
for rows in (1, 5, 8, 9, 10, 16, 24, 40, 128, 2048, 8192):
    buf = rnd(rows * H)
    case(f"{rows} rows", buf, rows * H)
    if rows >= 10:
        case(f"{rows} rows, stamped (rows2)", buf, rows * H, rows2=True)
# fewer real rows than the buffer (a graph's padding rows) and a batch's later call (row0)
buf = rnd(40 * H)
case("40-row buffer, 37 real", buf, 40 * H, nrows=37)
case("40-row buffer, 0 real", buf, 40 * H, nrows=0)
big = rnd(8192 * H)
case("8,192-row buffer, 8,000 real", big, 8192 * H, nrows=8000)
case("rows 4,096.. of 8,192 (row0), 6,000 real", big[4096 * H:], 4096 * H, nrows=6000, row0=4096)
case("rows 2.. of 40 (row0), 29 real", buf[2 * H:], 38 * H, nrows=29, row0=2)
# word counts that are not a multiple of 8 (the tail), an h one word off 16-byte alignment (falls back to k_cksum)
case("8,192 rows less 3 words", big, 8192 * H - 3)
case("12 rows and 5 words", buf, 12 * H + 5)
case("unaligned h (1 word in), 8,191 rows", big, 8191 * H, ptr_off=1)
# extreme words: every word 0xFFFF (the sums wrap mod 2^64), every word 0, NaN / Inf patterns of BF16
case("all 0xFFFF, 8,192 rows", torch.full((8192 * H,), -1, dtype=torch.int16, device=dev), 8192 * H)
case("all 0, 8,192 rows", torch.zeros(8192 * H, dtype=torch.int16, device=dev), 8192 * H)
pat = torch.from_numpy(np.array([0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x8000], dtype=np.uint16).view(np.int16)).repeat(4 * H).to(dev)
case("BF16 inf / nan / denormal / -0 words, 20 rows", pat, 20 * H)


def timed(x: torch.Tensor, n: int, mode: int, reps: int = 30) -> float:
    out = torch.zeros(2, dtype=torch.int64, device=dev)
    dk.duok_cksum_mode(mode)
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        dk.duok_cksum_rows(st(), x.data_ptr(), n, out.data_ptr(), None, H, 0)
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts[3:])


for rows in (16, 40, 2048, 8192):
    t0, t1 = timed(big, rows * H, 0), timed(big, rows * H, 1)
    print(f"time {rows} rows: k_cksum (64 blocks) {t0:.1f} us, k_cksum_v {t1:.1f} us", flush=True)
print("CKSUM_V: ALL PASS" if not fails else f"CKSUM_V: FAILED ({', '.join(fails)})")
sys.exit(1 if fails else 0)
