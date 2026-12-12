"""hbmfree.py on one GB300 (or, without a GPU, its bookkeeping alone): what a dropped weight leaves, the int8 copies'
calls of any number of rows, the embedding table in host memory: the same rows, what a lookup costs.
  engine/tests/run_unit.sh hbmfree test_hbmfree.py          ("HBMFREE: ALL PASS"; under 1 minute, ~8 GB of HBM)"""
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

GPU = torch.cuda.is_available()
dev = torch.device("cuda" if GPU else "cpu")
fails = []


def check(name, ok, why=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {why}" if why else ""), flush=True)
    if not ok:
        fails.append(name)


from k31_engine import hbmfree, w8i  # noqa: E402


class Layer(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)


def w8(w):
    i = object.__new__(w8i.I8W)
    i.N, i.K = w.shape
    return i


# ---- a drafter of three linears, two with int8 copies
m = torch.nn.Module()
m.a, m.b, m.c = (Layer(torch.ones(64, 96, dtype=torch.bfloat16, device=dev)) for _ in range(3))
m.a._k31_w8d = (w8(m.a.weight), None, 64)
m.b._k31_w8d = (w8(m.b.weight), None, 64)
m.c._k31_w8d = (torch.zeros(1), None, 64)                          # (another kernel's copy)
k, n = hbmfree.drop_draft(m)
check("the linears with int8 copies dropped, once", (k, n) == (2, 2 * 64 * 96 * 2) and hbmfree.drop_draft(m) == (0, 0), f"{k}, {n}")
check("shape and type stay, the memory goes", tuple(m.a.weight.shape) == (64, 96) and m.a.weight.dtype == torch.bfloat16 and
      m.a.weight.untyped_storage().nbytes() == 2 and m.a._k31_w8_only and not hasattr(m.c, "_k31_w8_only") and
      m.c.weight.untyped_storage().nbytes() == 64 * 96 * 2)

# ---- the embedding table
V, H = (163840, 7168) if GPU else (512, 64)
gen = torch.Generator(device=dev).manual_seed(3)
emb = Layer(torch.randn(V, H, device=dev, generator=gen, dtype=torch.bfloat16))
orig = emb.weight.data.clone()
if GPU:
    import vllm._C_stable_libtorch  # noqa: F401       (registers get_cuda_view_from_cpu_tensor)
    torch.cuda.empty_cache()
    f0 = torch.cuda.mem_get_info()[0]
nb = hbmfree.to_host(emb)
if GPU:
    torch.cuda.empty_cache()
    back = torch.cuda.mem_get_info()[0] - f0
    check("the table's memory came back", abs(back - nb) < 64 << 20, f"{back / 1e9:.2f} of {nb / 1e9:.2f} GB")
check("the table is the same", nb == V * H * 2 and tuple(emb.weight.shape) == (V, H) and emb.weight.dtype == torch.bfloat16 and
      (not GPU or (emb.weight.is_cuda and torch.equal(F.embedding(torch.arange(0, V, 97, device=dev), emb.weight),
                                                      orig[::97]))))
if GPU:
    def us(w, T, reps=60):
        ts = []
        for r in range(reps):
            ids = torch.randint(0, V, (T,), device=dev, generator=gen)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda._sleep(200_000)
            e0.record()
            y = F.embedding(ids, w)
            e1.record()
            torch.cuda.synchronize()
            if r == 0 and not torch.equal(y, orig[ids]):
                fails.append(f"{T} rows")
            ts.append(e0.elapsed_time(e1) * 1e3)
        return statistics.median(ts[10:])

    for T in (5, 16, 40, 8192):
        print(f"HBMFREE a lookup of {T} rows, us: from the GPU's memory {us(orig, T):.1f}, from the host's {us(emb.weight, T):.1f}", flush=True)
    # from a graph, the ids changing under it
    ids = torch.zeros(40, dtype=torch.int64, device=dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = F.embedding(ids, emb.weight)
    bad = 0
    for _ in range(50):
        ids.copy_(torch.randint(0, V, (40,), device=dev, generator=gen))
        g.replay()
        bad += int(not torch.equal(y, orig[ids]))
    check("from a graph", bad == 0, f"{bad} of 50 differ")
    del g, y

    # ---- int8 calls of any number of rows, eager: the GEMV's whatever K31_I8_BIG_M says
    W = torch.randn(1024, 7168, device=dev, generator=gen).mul_(0.02).to(torch.bfloat16)
    i8 = w8i.I8W(W)
    ref = w8i.dequant_ref(W)
    for T in (5, 16, 17, 40, 64, 300):
        x = torch.randn(T, 7168, device=dev, generator=gen, dtype=torch.bfloat16)
        want = (x.float() @ ref.t())
        for gemv in (True, False):
            y = i8(x, gemv=gemv).float()
            e = float((y - want).norm() / want.norm())
            check(f"{T} rows{', the GEMV' if gemv else ''}", tuple(y.shape) == (T, 1024) and e < 4e-3, f"{e:.1e}")
        one = torch.cat([i8(x[r:r + 8], gemv=True) for r in range(0, T, 8)])
        check(f"{T} rows as calls of 8: the same bits", torch.equal(one, i8(x, gemv=True)))
print("HBMFREE: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
