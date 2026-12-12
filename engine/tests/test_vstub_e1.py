"""E1's emulation kernels (vstub.py: K31_V_OWNER_KEEP, K31_V_SHARED_HALF, K31_V_XWAIT) on their own, one GPU:
  owner mask    the in-place kernel against torch (ids and weights equal at 1-32 rows), and its time per call
  spin          the global-timer spin for 2.8, 7.5 and 9.0 us: the time it adds per launch in a CUDA graph
  shared chain  us per chain, alone, at 1, 5 and 10 rows, each chain over four weight sets in turn (no L2 reuse):
                  whole   the served chain: CUTLASS FP8 gate / up [12288 x 7168], SiTU, W8A16 down [7168 x 6144] on
                          Marlin (K31_W8_MARLIN's choice for that shape)
                  half    vstub.shared_half: the first 6,144 rows of the same gate / up, SiTU, down [7168 x 3072] on
                          Marlin
                  half-sk the same with the down on the split-K W8A16 kernel (its default config for the shape)
                  old     the first E1 smoke's half: W8A16 split-K for both projections, torch's SiLU and product
                then each piece alone at 5 rows (times include the launch gap in a graph, ~0.8 us)
   python3 -I test_vstub_e1.py        (/engine on sys.path; "E1 KERNELS: ALL PASS")"""
import os
import sys

os.environ["K31_W8_MARLIN"] = os.environ.get("K31_W8_MARLIN", "1") or "1"
os.environ.setdefault("K31_V_OWNER_KEEP", "0.7")
os.environ.setdefault("K31_V_SHARED_HALF", "1")
os.environ.setdefault("K31_V_XWAIT", "9000,7500")
sys.path.insert(0, "/engine")
import torch  # noqa: E402

from k31_engine import vstub, w8a16  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8  # noqa: E402

dev = torch.device("cuda")
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def graph_us(fn, reps=50, calls=4):
    """us per call of fn(i) (i = 0..calls-1 in turn), from a CUDA graph of `calls` calls replayed `reps` times"""
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for i in range(calls):
            fn(i)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for i in range(calls):
            fn(i)
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    t = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        t.append(a.elapsed_time(b) * 1000 / (reps * calls))
    return sorted(t)[len(t) // 2]


# ------------------------------------------------------------------------------------------------- owner mask
L = 7
n_own = vstub.owner_bind([L], dev)
own = vstub._OWN[L]
check(f"owner_bind: {n_own} of 896 experts kept at K {vstub.OWNER_KEEP} (int8 mask)",
      own.dtype == torch.int8 and abs(n_own / 896 - vstub.OWNER_KEEP) < 0.06)
g = torch.Generator(device=dev).manual_seed(3)
for T in (1, 5, 10, 20, 32):
    ids = torch.randint(0, 896, (T, 16), generator=g, device=dev, dtype=torch.int32)
    ids[torch.rand((T, 16), generator=g, device=dev) < 0.05] = -1
    w = torch.rand((T, 16), generator=g, device=dev)
    keep = (own[ids.clamp_min(0).long()] != 0) & (ids >= 0)
    ri = torch.where(keep, ids, torch.full_like(ids, -1))
    w2, i2 = w.clone(), ids.clone()
    ow, oi = vstub.owner_mask(L, w2, i2)
    check(f"owner mask, {T} rows: in place ({oi.data_ptr() == i2.data_ptr()}), ids equal to torch's, weights kept",
          oi.data_ptr() == i2.data_ptr() and torch.equal(oi, ri) and torch.equal(ow, w))
ids = torch.randint(0, 896, (5, 16), generator=g, device=dev, dtype=torch.int32)
w = torch.rand((5, 16), generator=g, device=dev)
print(f"      owner mask kernel, 5 rows: {graph_us(lambda i: vstub.owner_mask(L, w, ids), reps=200):.2f} us per call "
      f"(in a graph)", flush=True)

# ------------------------------------------------------------------------------------------------------ spin
base = graph_us(lambda i: vstub._spin_k[(1,)](vstub._SPIN.setdefault(0, torch.zeros(4, dtype=torch.int64,
                                                                                      device=dev))[0:1], 0,
                                               num_warps=1), reps=100, calls=10)
print(f"      spin of 0 ns: {base:.2f} us per launch", flush=True)
for ns in (2800, 7500, 9000):
    vstub.XWAIT[:] = [ns, ns]
    t = graph_us(lambda i: vstub.xwait(0), reps=100, calls=10)
    check(f"spin {ns / 1000:.1f} us: {t:.2f} us per launch, {t - base:.2f} over the empty launch", abs(t - ns / 1000) < 1.0)

# --------------------------------------------------------------------------------------------- shared chains


def act(x):
    """SituAndMul's CUDA op as the served layer calls it (beta 4, linear beta 25: the checkpoint's settings)"""
    out = torch.empty(x.shape[:-1] + (x.shape[-1] // 2,), dtype=x.dtype, device=x.device)
    torch.ops._C.situ_and_mul(out, x, 4.0, 25.0)
    return out


SETS = 4
c8, mw_full, old = [], [], []
for k in range(SETS):
    wgu = (torch.randn((12288, 7168), generator=g, device=dev) * 0.02).to(torch.bfloat16)
    wb = wgu.float().view(96, 128, 56, 128)
    sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(12288, 7168).contiguous()
    del wb
    c8.append((wq, sw.contiguous(), 12288))
    q, s = w8a16.quantize((torch.randn((7168, 6144), generator=g, device=dev) * 0.02).to(torch.bfloat16))
    mw_full.append(w8a16.MarlinW(q, s))
    q1, s1 = w8a16.quantize(wgu[:6144])
    q2, s2 = w8a16.quantize((torch.randn((7168, 3072), generator=g, device=dev) * 0.02).to(torch.bfloat16))
    old.append(((q1, s1), (q2, s2)))
    del wgu
torch.cuda.empty_cache()
vstub.shared_half_bind(dev)
check(f"shared_half_bind: the half down on Marlin ({type(vstub._SH['sets'][0][0]).__name__})",
      isinstance(vstub._SH["sets"][0][0], w8a16.MarlinW))
sk = []
for k in range(SETS):
    q2, s2 = w8a16.quantize((torch.randn((7168, 3072), generator=g, device=dev) * 0.02).to(torch.bfloat16))
    sk.append((q2, s2))


class _GU:
    def __init__(self, k):
        self._k31_c8 = c8[k]
        self.output_size_per_partition = 12288


class _MLP:
    def __init__(self, k):
        self.gate_up_proj = _GU(k)
        self.act_fn = act


mlps = [_MLP(k) for k in range(SETS)]


def whole(x, k):
    wq, sw, N = c8[k]
    xq, sx = per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)
    y = ops.cutlass_scaled_mm(xq, wq.t(), sx, sw.t(), torch.bfloat16)
    return w8a16.linear(act(y), mw_full[k], None)


def half_sk(x, k):
    wq, sw, N = c8[k]
    xq, sx = per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)
    y = ops.cutlass_scaled_mm(xq, wq[:N // 2].t(), sx, sw[:N // 256].t(), torch.bfloat16)
    return w8a16.linear(act(y), *sk[k])


def old_half(x, k):
    (q1, s1), (q2, s2) = old[k]
    y = w8a16.linear(x, q1, s1)
    g_, u = y.chunk(2, dim=-1)
    z = (torch.nn.functional.silu(g_.float()) * u.float()).to(torch.bfloat16).contiguous()
    return w8a16.linear(z, q2, s2)


# the half's numbers: gate / up rows 0-6143 of set 1 in float (dequantized), SiTU, then the half's own down
x = (torch.randn((5, 7168), generator=g, device=dev)).to(torch.bfloat16)
y = vstub.shared_half(mlps[1], x, 1)
wq, sw, _ = c8[1]
wdq = (wq[:6144].float().view(48, 128, 56, 128) * sw[:48, None, :, None]).view(6144, 7168)
xq, sx = per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)
xd = (xq.float().view(5, 56, 128) * sx.float()[:, :, None]).view(5, 7168)   # the activation as the GEMM reads it
gu = (xd @ wdq.t()).to(torch.bfloat16).float()
gate, up = gu[:, :3072], gu[:, 3072:]
z = (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * (25.0 * torch.tanh(up / 25.0))).to(torch.bfloat16)
ref_y = w8a16.linear(z, vstub._SH["sets"][1][0], None)
rel = ((y.float() - ref_y.float()).norm() / ref_y.float().norm()).item()
check(f"shared_half's values = SiTU of the half gate / up (float reference), through its down: shape "
      f"{tuple(y.shape)}, rel. {rel:.1e}", tuple(y.shape) == (5, 7168) and rel < 1e-2)
print("      us per chain, alone (four weight sets in turn): rows: whole / half / half-sk / old", flush=True)
for T in (1, 5, 10):
    x = (torch.randn((T, 7168), generator=g, device=dev)).to(torch.bfloat16)
    t_w = graph_us(lambda i: whole(x, i))
    t_h = graph_us(lambda i: vstub.shared_half(mlps[i], x, i))
    t_s = graph_us(lambda i: half_sk(x, i))
    t_o = graph_us(lambda i: old_half(x, i))
    print(f"      {T:2d}: {t_w:6.1f} / {t_h:6.1f} / {t_s:6.1f} / {t_o:6.1f}   (half / whole {t_h / t_w:.2f})", flush=True)
# the pieces at 5 rows (each alone in its graph, four sets in turn): where the half's time goes
x = (torch.randn((5, 7168), generator=g, device=dev)).to(torch.bfloat16)
xq, sx = per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)
y12 = torch.randn((5, 12288), generator=g, device=dev).to(torch.bfloat16)
y6 = y12[:, :6144].contiguous()
z6 = act(y12)
z3 = act(y6)
pieces = [
    ("activation quantization (both)", lambda i: per_token_group_quant_fp8(x, 128, column_major_scales=True,
                                                                         use_ue8m0=False), None),
    ("gate / up CUTLASS FP8", lambda i: ops.cutlass_scaled_mm(xq, c8[i][0].t(), sx, c8[i][1].t(), torch.bfloat16),
     lambda i: ops.cutlass_scaled_mm(xq, c8[i][0][:6144].t(), sx, c8[i][1][:48].t(), torch.bfloat16)),
    ("SiTU", lambda i: act(y12), lambda i: act(y6)),
    ("down W8A16 on Marlin", lambda i: w8a16.linear(z6, mw_full[i], None),
     lambda i: w8a16.linear(z3, vstub._SH["sets"][i][0], None)),
    ("down W8A16 split-K (half: default config)", None, lambda i: w8a16.linear(z3, *sk[i])),
]
print("      the pieces at 5 rows, us per launch (whole / half):", flush=True)
for name, fw, fh in pieces:
    tw = graph_us(fw) if fw is not None else float("nan")
    th = graph_us(fh) if fh is not None else float("nan")
    print(f"        {name:42s} {tw:6.1f} / {th:6.1f}", flush=True)
print("E1 KERNELS: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
