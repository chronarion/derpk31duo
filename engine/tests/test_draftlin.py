"""K31_DRAFT_LIN on one GPU (docs/draft-lin.md): csrc/draftlin.cu's kernels against the served GEMVs (w8i.I8W), each kind of
input and output; five layers of the drafter's shapes with random weights (the attention replaced by its own q) against
the served chain of kernels; the same bits on repeats and from CUDA graphs; the times.
  python3 tests/test_draftlin.py               ("DRAFT LIN: ALL PASS"; under 2 min)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402

from k31_engine import draftlin as D  # noqa: E402
from k31_engine import w8i  # noqa: E402

dev = torch.device("cuda:0")
g = torch.Generator(device=dev).manual_seed(5)
fails = []
d, QKV, Q, GU, NL, EPS = 7168, 8192, 6144, 28672, 5, 1e-5


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


bf = lambda *s, k=1.0: (torch.randn(*s, device=dev, generator=g) * k).to(torch.bfloat16)   # noqa: E731
rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())                 # noqa: E731
norm_w = lambda: (1 + 0.3 * bf(d)).to(torch.bfloat16)                                         # noqa: E731


class Served:
    """A layer's weights and the kernels that serve them today."""

    def __init__(self):
        self.qkv, self.o, self.gu, self.dn = (w8i.I8W(bf(n, k, k=s)) for n, k, s in
                                              ((QKV, d, 0.012), (d, Q, 0.010), (GU, d, 0.012), (d, GU // 2, 0.010)))
        self.in_norm, self.post_norm = norm_w(), norm_w()
        self.wide = D.Layer(self.qkv, self.o, self.gu, self.dn, self.in_norm, self.post_norm, EPS)


def rms(x, w):
    out = torch.empty_like(x)
    ops.rms_norm(out, x, w, EPS)
    return out


def act(x):
    out = torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype, device=dev)
    torch.ops._C.silu_and_mul(out, x)
    return out


layers = [Served() for _ in range(NL)]


def served(h):
    """The chain as served (vLLM's kernels and the int8 GEMVs): the last MLP's output, the residual stream."""
    x, r = None, h
    for i, L in enumerate(layers):
        if i == 0:
            x = rms(r, L.in_norm)
        else:
            ops.fused_add_rms_norm(x, r, L.in_norm, EPS)
        x = L.o(L.qkv(x)[:, :Q].contiguous())
        ops.fused_add_rms_norm(x, r, L.post_norm, EPS)
        x = L.dn(act(L.gu(x)))
    return x, r


def wide(h):
    return D.run([L.wide for L in layers], h, lambda t: rms(t, layers[0].in_norm), lambda i, qkv: qkv[:, :Q])


# ---- each kernel against the served GEMV on the same x
L = layers[0]
for T in (1, 4, 5, 8):
    worst = 0.0
    for lin, w, k in ((L.wide.qkv, L.qkv, d), (L.wide.o, L.o, Q), (L.wide.gu, L.gu, d), (L.wide.dn, L.dn, GU // 2)):
        x = bf(T, k)
        y = torch.full((T, lin.N), 7.0, dtype=torch.bfloat16, device=dev)
        lin(x, y)
        worst = max(worst, rel(y, w(x)))
    check(f"plain rows, T {T}", worst < 2e-3, f"relative difference {worst:.2e}")
    h = bf(T, d, k=20.0)
    a = bf(T, Q)
    h1, s = h.clone(), L.wide.o.sums(dev)
    s.fill_(float("nan"))
    L.wide.o(a, h1, add=s)
    want = (h.float() + L.o(a).float()).to(torch.bfloat16)
    e1 = rel(h1, want)
    sq = h1.float().pow(2).sum(1)
    e2 = float(((s.sum(0)[:T] - sq) / sq).abs().max())
    check(f"added rows and their sums of squares, T {T}", e1 < 1e-3 and e2 < 1e-5, f"{e1:.2e}, {e2:.2e}")
    for lin, w, weight in ((L.wide.qkv, L.qkv, L.in_norm), (L.wide.gu, L.gu, L.post_norm)):
        y = torch.empty((T, lin.N), dtype=torch.bfloat16, device=dev)
        lin(h1, y, norm=(weight, EPS, s))
        e = rel(y, w(rms(h1, weight)))
        check(f"normed rows, {lin.N} x {lin.K}, T {T}", e < 4e-3, f"{e:.2e}")
    u = bf(T, GU, k=2.0)
    y, h2 = torch.empty((T, d), dtype=torch.bfloat16, device=dev), h.clone()
    L.wide.dn(u, y, glu=True)
    e1 = rel(y, L.dn(act(u)))
    L.wide.dn(u, h2, glu=True, add=s)
    e2 = rel(h2, (h.float() + y.float()).to(torch.bfloat16))
    check(f"gated rows, T {T}", e1 < 4e-3 and e2 < 1e-6, f"{e1:.2e}, added {e2:.2e}")

# ---- five layers
probe = bf(4000, d)
diff, hit, n = 0.0, 0, 0
for T in (4, 8, 1):
    for _ in range(6):
        h = bf(T, d, k=3.0)
        y0, r0 = served(h.clone())
        y1, r1 = wide(h.clone())
        z0, z1 = (r0.float() + y0.float()), (r1.float() + y1.float())
        diff = max(diff, rel(z1, z0))
        hit += int(((z0 @ probe.float().t()).argmax(1) == (z1 @ probe.float().t()).argmax(1)).sum())
        n += T
check("five layers against the served chain", diff < 0.01 and hit >= 0.97 * n, f"relative difference {diff:.2e}, the same "
      f"largest of 4,000 in {hit} of {n} rows")
h = bf(4, d, k=3.0)
a = wide(h.clone())
check("the same bits on a repeat", all(torch.equal(p, q) for _ in range(20) for p, q in zip(a, wide(h.clone()))))

# ---- graphs: the same bits, the times
src, keep = bf(4, d, k=3.0), []


def graph(f):
    """A CUDA graph of f on src: (graph, its outputs)."""
    f(src.clone())
    G = torch.cuda.CUDAGraph()
    with torch.cuda.graph(G):
        out = f(src.clone())
    keep.append(out)
    return G, out


def us(G, n=200):
    """us per replay, launched back to back."""
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(20):
        G.replay()
    torch.cuda.synchronize()
    e0.record()
    for _ in range(n):
        G.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / n


Gw, ow = graph(wide)
ok = True
for k in range(6):
    src.copy_(bf(4, d, k=3.0))
    Gw.replay()
    torch.cuda.synchronize()
    got = [t.clone() for t in ow]
    ok &= all(torch.equal(p, q) for p, q in zip(got, wide(src.clone())))
check("from a graph: the eager launches' bits", ok)
Gs, _ = graph(served)
t0, t1 = us(Gs), us(Gw)
t0, t1 = min(t0, us(Gs)), min(t1, us(Gw))
D.PDL = False
Gn, _ = graph(wide)
t2 = us(Gn)
D.PDL = True
print(f"five layers without the attention, 4 rows, in a graph: served {t0:.1f} us, wide {t1:.1f} (without early launches "
      f"{t2:.1f})", flush=True)
one = []
for name, lin, w, k in (("qkv", L.wide.qkv, L.qkv, d), ("o", L.wide.o, L.o, Q), ("gate, up", L.wide.gu, L.gu, d),
                        ("down", L.wide.dn, L.dn, GU // 2)):
    x, y = bf(4, k), torch.empty((4, lin.N), dtype=torch.bfloat16, device=dev)
    ys = [layers[i].wide for i in range(NL)]
    pick = {"qkv": "qkv", "o": "o", "gate, up": "gu", "down": "dn"}[name]

    def fw(_):
        for z in layers:                                             # (five weights in turn: none of them in the L2)
            getattr(z.wide, pick)(x, y)
        return (y,)

    def fs(_):
        for z in layers:
            getattr(z, pick)(x, y)
        return (y,)
    tw, ts = us(graph(fw)[0]) / NL, us(graph(fs)[0]) / NL
    one.append((name, ts, tw))
print("each GEMV, 4 rows (served / wide): " + ", ".join(f"{n} {a:.1f} / {b:.1f}" for n, a, b in one) +
      f"; the four {sum(x[1] for x in one):.1f} / {sum(x[2] for x in one):.1f} us", flush=True)
check("gate: five layers under 500 us", t1 < 500.0)
print("DRAFT LIN: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
