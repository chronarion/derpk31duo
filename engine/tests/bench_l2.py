"""How large the GPU's L2 is, and what a prefetch into it is worth to a GEMV (a bench; mounts: /engine, /duo).
  size     a range of S MB read, then read again (duo/pf.cu k_rd, 152 x 4 blocks): the second read's time against the first's
  prefetch the shared half's down and the latent down on cold weights, alone, and 30 us after a prefetch of their weights
           (mode 0 prefetch.global.L2, mode 1 plain loads; 16 / 56 / 152 blocks), with the prefetch kernel's own time"""
import ctypes
import os
import statistics
import sys

sys.path.insert(0, "/engine")
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
os.environ["K31_SHARED_I8"] = "1"
import torch  # noqa: E402

from k31_engine import shhalf, w8i  # noqa: E402

dev = torch.device("cuda")
L = ctypes.CDLL("/duo/libpf.so")
V, I, LL = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
L.pf_l2.argtypes, L.pf_read.argtypes = [V, V, LL, I, I], [V, V, LL, I, V]
big = torch.zeros(1 << 30, dtype=torch.uint8, device=dev)
cell = torch.zeros(1, dtype=torch.int32, device=dev)
st = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731


def flush():
    L.pf_read(st(), big.data_ptr() + (700 << 20), 300 << 20, 608, cell.data_ptr())


def span(*fns):
    """us of each function's launches, in one go behind a flush"""
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(len(fns) + 1)]
    ev[0].record()
    for f, e in zip(fns, ev[1:]):
        f()
        e.record()
    torch.cuda.synchronize()
    return [a.elapsed_time(b) * 1e3 for a, b in zip(ev, ev[1:])]


def med(fn, n=15):
    r = [fn() for _ in range(n)]
    return [statistics.median(x) for x in zip(*r)]


for mb in (4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256):
    rd = lambda: L.pf_read(st(), big.data_ptr(), mb << 20, 608, cell.data_ptr())  # noqa: E731

    def once():
        flush()
        return span(rd, rd, rd)
    a = med(once)
    print(f"L2 size {mb:4d} MB: first read {a[0]:7.1f} us ({mb * 1.048576 / a[0]:5.2f} TB/s), again {a[1]:7.1f} "
          f"({mb * 1.048576 / a[1]:5.2f} TB/s), again {a[2]:7.1f}", flush=True)
T = 5
g = torch.Generator(device=dev).manual_seed(5)
rnd = lambda n, k: (torch.randn(n, k, device=dev, generator=g) * k ** -0.5).to(torch.bfloat16)  # noqa: E731
ld, dn = w8i.I8W(rnd(3584, 7168)), w8i.I8W(rnd(7168, 6144))
x = rnd(T, 7168)
a3 = rnd(T, 3072)
y7, y3 = torch.empty(T, 7168, dtype=torch.bfloat16, device=dev), torch.empty(T, 3584, dtype=torch.bfloat16, device=dev)
half = lambda: shhalf._lib().shi8_dn(st(), dn.q.data_ptr(), dn.s.data_ptr(), 192, a3.data_ptr(), y7.data_ptr(), T, 7168, 3072, 16, 1, 0)  # noqa: E731
lat = lambda: ld(x, y3)  # noqa: E731
wait = lambda: torch.cuda._sleep(45000)  # noqa: E731   (30 us)
for nm, fn, t, by in (("the shared down's half (its whole weight 44 MB prefetched)", half, dn.q, 7168 * 6144),
                      ("the latent down (26 MB)", lat, ld.q, 3584 * 7168)):
    c = med(lambda: (flush(), span(wait, fn))[1])
    w = med(lambda: (flush(), span(fn, fn))[1])
    print(f"L2 {nm}: cold {c[1]:.1f} us, again at once {w[1]:.1f}", flush=True)
    for mode in (0, 1):
        for nb in (16, 56, 152):
            pf = lambda: L.pf_l2(st(), t.data_ptr(), by, nb, mode)  # noqa: E731
            r = med(lambda: (flush(), span(pf, wait, fn))[1])
            print(f"   behind a prefetch, mode {mode}, {nb} blocks ({r[0]:.1f} us): {r[2]:.1f}", flush=True)
print("L2: done", flush=True)
