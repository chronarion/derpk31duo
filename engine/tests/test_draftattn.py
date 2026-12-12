"""K31_DRAFT_QKFUSE, K31_DRAFT_ACT and K31_SITU_WIDE on one GPU (docs/draft-attention.md): the drafter's q / k norms, rotation
and cache write in vLLM's one kernel against its four, and the two gated activations' wide kernels against vLLM's: the
same bits, and their times in CUDA graphs.
  python3 tests/test_draftattn.py            (seconds; "DRAFT ATTN: ALL PASS")"""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.model_executor.layers.rotary_embedding import get_rope  # noqa: E402

from k31_engine import draftattn as D  # noqa: E402

dev = torch.device("cuda:0")
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


bits = lambda t: t.contiguous().view(torch.int16)                  # noqa: E731
ONE = torch.ones(1, dtype=torch.float32, device=dev)               # (the attention layer's k and v scales)
HQ, HK, HD = 96, 16, 64
cfg = set_current_vllm_config(VllmConfig())                        # (vLLM's modules read it when they are made)
cfg.__enter__()
torch.set_default_dtype(torch.bfloat16)
with torch.device(dev):
    rope = get_rope(HD, max_position=8192, is_neox_style=True, rope_parameters={"rope_type": "default", "rope_theta": 1e6})
rope = rope.to(dev)
torch.set_default_dtype(torch.float32)
g = torch.Generator(device=dev).manual_seed(1)
bf = lambda *s, k=1.0: (torch.randn(*s, device=dev, generator=g) * k).to(torch.bfloat16)   # noqa: E731
norm = lambda: types.SimpleNamespace(weight=(1 + 0.3 * bf(HD)).to(torch.bfloat16), variance_epsilon=1e-6)  # noqa: E731
a = types.SimpleNamespace(head_dim=HD, num_heads=HQ, num_kv_heads=HK, q_norm=norm(), k_norm=norm(), rotary_emb=rope)
print(f"  the rotation's table: {tuple(rope.cos_sin_cache.shape)} {rope.cos_sin_cache.dtype}", flush=True)


def stock(qkv, pos, cache, slots):
    T = qkv.shape[0]
    q, k, v = qkv.split([HQ * HD, HK * HD, HK * HD], dim=-1)
    qo, ko = torch.empty((T * HQ, HD), dtype=q.dtype, device=dev), torch.empty((T * HK, HD), dtype=q.dtype, device=dev)
    ops.rms_norm(qo, q.contiguous().view(-1, HD), a.q_norm.weight, 1e-6)
    ops.rms_norm(ko, k.contiguous().view(-1, HD), a.k_norm.weight, 1e-6)
    q, k = rope(pos, qo.view(T, -1), ko.view(T, -1))
    kc, vc = D.split_cache(cache, HD)
    ops.reshape_and_cache_flash(k.view(T, HK, HD), v.contiguous().view(T, HK, HD), kc, vc, slots, "auto", ONE, ONE)
    return q


ok, msgs = True, []
for T in (1, 4, 8, 32):
    for rnd in range(6):
        qkv = bf(T, (HQ + 2 * HK) * HD, k=(0.2, 3.0)[rnd % 2])
        pos = torch.randint(0, 8000, (T,), device=dev, generator=g)
        slots = torch.randperm(12 * 16, device=dev, generator=g)[:T]
        if rnd == 5 and T > 1:
            slots[-1] = -1                                             # (a padded row)
        c0 = torch.full((12, HK, 16, 2 * HD), 7.0, dtype=torch.bfloat16, device=dev)
        c1 = c0.clone()
        q0 = stock(qkv, pos, c0, slots)
        q1, _, _ = D.qk(a, qkv, pos, c1, slots, "auto", ONE, ONE)
        torch.cuda.synchronize()
        nq = int((bits(q0.reshape(T, -1)) != bits(q1)).sum())
        nc = int((bits(c0) != bits(c1)).sum())
        e = [float((x.float() - y.float()).norm() / x.float().norm()) for x, y in ((q0.reshape(T, -1), q1), (c0, c1))]
        if max(e) > 5e-3 or bool((bits(c0)[c0 == 7.0] != bits(c1)[c0 == 7.0]).any()):
            ok = False
        msgs.append((max(e), nq / q1.numel(), nc))
# (12-11 05:22: a quarter of the values one BF16 unit apart: vLLM's one kernel rounds differently. The drafter's input
# only, the same on both stations)
check("q and the cache: one kernel against the four, within 0.5% rms", ok,
      f"at most {max(m[0] for m in msgs):.2e}; {max(m[1] for m in msgs):.0%} of q's values other bits")

ok, msgs = True, []
for T in (1, 4, 7, 32):
    x = bf(T, 2 * 14336, k=2.0)
    y0 = torch.empty((T, 14336), dtype=torch.bfloat16, device=dev)
    torch.ops._C.silu_and_mul(y0, x)
    y1 = torch.empty_like(y0)
    D.act(x, y1)
    torch.cuda.synchronize()
    if not torch.equal(bits(y0), bits(y1)):
        ok = False
        msgs.append(f"T {T}: {int((bits(y0) != bits(y1)).sum())} of {y0.numel()}")
check("the gated activation: vLLM's bits", ok, "; ".join(msgs))
from vllm.model_executor.layers.activation import SituAndMul  # noqa: E402

st = SituAndMul(beta=4.0, linear_beta=25.0)
ok, msgs = True, []
for T in (1, 5, 7, 32):
    for k in (0.5, 4.0, 30.0):
        x = bf(T, 2 * 33792, k=k)
        y0 = st(x)
        y1 = torch.empty_like(y0)
        D.situ(x, y1, 4.0, 25.0)
        torch.cuda.synchronize()
        n = int((bits(y0) != bits(y1)).sum())
        if n:
            ok = False
            msgs.append(f"T {T} scale {k}: {n} of {y0.numel()}, at most "
                        f"{int((bits(y0).int() - bits(y1).int()).abs().max())} units apart")
print(f"  the target's SiTU: {'' if ok else 'not '}vLLM's bits {'; '.join(msgs[:3])}", flush=True)   # (K31_SITU_WIDE is out: 12-11 05:22)


def timed(fn, calls=20, k=40):
    fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(calls):
            fn()
    ts = []
    for _ in range(k):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        gr.replay()
        e1.record()
        e1.synchronize()
        ts.append(1e3 * e0.elapsed_time(e1) / calls)
    return sorted(ts)[k // 2]


qkv, pos = bf(4, (HQ + 2 * HK) * HD), torch.arange(4, device=dev) + 100
slots, cache = torch.arange(4, device=dev) + 3, torch.zeros((12, HK, 16, 2 * HD), dtype=torch.bfloat16, device=dev)
x, y = bf(4, 2 * 14336), torch.empty((4, 14336), dtype=torch.bfloat16, device=dev)
print(f"  4 rows, us in a graph: the four kernels {timed(lambda: stock(qkv, pos, cache, slots)):.2f}, the one "
      f"{timed(lambda: D.qk(a, qkv, pos, cache, slots, "auto", ONE, ONE)):.2f}; the activation {timed(lambda: torch.ops._C.silu_and_mul(y, x)):.2f}, "
      f"wide {timed(lambda: D.act(x, y)):.2f}", flush=True)
xs, ys = bf(5, 2 * 33792), torch.empty((5, 33792), dtype=torch.bfloat16, device=dev)
print(f"  5 rows, us in a graph: the target's SiTU {timed(lambda: st(xs)):.2f}, wide {timed(lambda: D.situ(xs, ys, 4.0, 25.0)):.2f}",
      flush=True)
print("DRAFT ATTN: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
