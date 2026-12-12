"""K31_CARVEOUT for kernels that cannot be told one by one. Per mode, in a process of its own:
  none     nothing set
  each     100% on both kernels of ours (known to work)
  context  cuCtxSetCacheConfig(PREFER_SHARED) right after the context exists, before any module is loaded
  device   the runtime's cudaDeviceSetCacheConfig(PreferShared), as early
and a Triton kernel beside ours, with and without cuFuncSetAttribute(its function, carveout, 100).
One line a case: the small kernel's first start after the large one's (us): ~1 = beside it, ~60 = behind it. The large one:
152 blocks x 256 threads, 168 KB, 60 us. Small: 35 blocks, 40 KB (A), 35 blocks, 1 KB (B), a Triton kernel of 35 programs (T)."""
import ctypes
import os
import subprocess
import sys

MODES = ("none", "each", "context", "device")
if len(sys.argv) < 2:
    for m in MODES:
        r = subprocess.run([sys.executable, "-I", sys.argv[0], m], capture_output=True, text=True)
        print(r.stdout, end="")
        if r.returncode:
            print(f"CARVE {m}: rc {r.returncode}: {r.stderr[-600:]}")
    sys.exit(0)
mode = sys.argv[1]
import torch  # noqa: E402

dev = torch.device("cuda")
cu = ctypes.CDLL("libcuda.so.1")
t = torch.zeros((2, 3), dtype=torch.int64, device=dev)          # (the context exists)
if mode == "context":
    rc = cu.cuCtxSetCacheConfig(2)
    got = ctypes.c_int(-1)
    cu.cuCtxGetCacheConfig(ctypes.byref(got))
    print(f"CARVE context: cuCtxSetCacheConfig rc {rc}, reads back {got.value}")
if mode == "device":
    rt = None
    for n in ("libcudart.so.13", "libcudart.so"):
        try:
            rt = ctypes.CDLL(n)
            break
        except OSError:
            pass
    print(f"CARVE device: cudaDeviceSetCacheConfig rc {rt.cudaDeviceSetCacheConfig(1) if rt else 'no libcudart'}")
l = ctypes.CDLL("/ev/libcarve.so")
V, U, I = ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_int
for f in (l.spin_big, l.spin_small, l.spin_third):
    f.argtypes = [V, V, U, I, I, I, I]
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
c = 100 if mode == "each" else -1


def clear():
    t[:, 0] = 1 << 62
    t[:, 1:] = 0
    torch.cuda.synchronize()


def case(name, small):
    v = []
    for r in range(12):
        clear()
        assert l.spin_big(s1.cuda_stream, t[0].data_ptr(), 60000, 152, 256, 168 * 1024, c) == 0
        small()
        torch.cuda.synchronize()
        x = t.tolist()
        v.append(((x[1][0] - x[0][0]) / 1e3, (x[1][1] - x[0][0]) / 1e3))
    v = sorted(v)[len(v) // 2]
    print(f"CARVE {mode}: {name}: its first block {v[0]:.1f}, its last {v[1]:.1f} us after the large kernel's start", flush=True)


def a():
    assert l.spin_small(s2.cuda_stream, t[1].data_ptr(), 2000, 35, 128, 40 * 1024, c) == 0


def b():
    assert l.spin_third(s2.cuda_stream, t[1].data_ptr(), 2000, 35, 128, 1024, c) == 0


a(); b()
assert l.spin_big(s1.cuda_stream, t[0].data_ptr(), 1000, 152, 256, 168 * 1024, c) == 0
torch.cuda.synchronize()
case("A (35 blocks, 40 KB)", a)
case("B (35 blocks, 1 KB)", b)
if mode in ("none", "each"):
    import triton
    import triton.language as tl

    @triton.jit
    def tk(x, y, n: tl.constexpr):
        i = tl.program_id(0)
        o = tl.arange(0, 1024)
        v = tl.load(x + i * 1024 + o)
        v = tl.sum(tl.reshape(v, [32, 32]), axis=1)[:, None] + tl.reshape(v, [32, 32])
        tl.store(y + i * 1024 + o, tl.reshape(v, [1024]))

    x = torch.ones(35 * 1024, device=dev)
    y = torch.zeros_like(x)
    tk[(35,)](x, y, n=1)
    torch.cuda.synchronize()
    k = tk[(35,)](x, y, n=1)                                   # (the compiled kernel)
    fn = getattr(k, "function", None)
    print(f"CARVE {mode}: Triton: {type(k).__name__}, function {fn is not None}")
    if mode == "each" and fn is not None:
        print("CARVE each: cuFuncSetAttribute rc", cu.cuFuncSetAttribute(ctypes.c_void_p(int(fn)), 9, 100))
    from torch.profiler import ProfilerActivity, profile

    def tri():
        with torch.cuda.stream(s2):
            tk[(35,)](x, y, n=1)
    d = []
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for r in range(12):
            assert l.spin_big(s1.cuda_stream, t[0].data_ptr(), 60000, 152, 256, 168 * 1024, c) == 0
            tri()
            torch.cuda.synchronize()
    ev = sorted((e.start_ns(), e.name()) for e in prof.profiler.kineto_results.events() if e.duration_ns() > 0)
    bg = [e[0] for e in ev if "k_spin" in e[1]]
    sm = [e[0] for e in ev if "tk" == e[1] or e[1].startswith("tk")]
    d = sorted((b_ - a_) / 1e3 for a_, b_ in zip(bg, sm))
    print(f"CARVE {mode}: T (Triton, 35 programs): {d[len(d) // 2]:.1f} us after the large kernel's start", flush=True)
