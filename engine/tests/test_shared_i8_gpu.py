"""K31_SHARED_I8's int8 shared half on one GB300 (docs/shared-i8.md predictions 1 and 2): a MoE layer's real shared
experts (MODEL_LAYER, a stripped checkpoint's layer file; random weights without it) as w8i int8 rows, and
shhalf.HalfI8 for both stations:
  ref      S_e against float32 arithmetic on the same int8 weights, T = 1 / 5 / 6 / 8 rows, every kernel shape
  repeat   100 runs of each station's half: the same bits
  sum      bf16(S_0 + S_1) against the BF16 weights in float32, beside the same error of the form served today (FP8
           CUTLASS gate/up with FP8 activations, FP8 Marlin down)
  spans    CUDA-graph replays, medians of 200: the gate/up and the down by kernel shape, the chain with and without
           the programmatic launch, today's whole chain and FP8 half; the chain beside the latent down's GEMV
   python3 -I tests/test_shared_i8_gpu.py [T]     (mounts: /engine, /duo = build/duo, optionally /layer.safetensors)
   ("SHI8: ALL PASS")"""
import os
import statistics
import sys
import types

sys.path.insert(0, "/engine")
os.environ["K31_SHARED_I8"] = "1"
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
import torch  # noqa: E402

from k31_engine import shhalf, w8a16, w8i  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
LAYER = os.environ.get("MODEL_LAYER", "/layer.safetensors")
dev = torch.device("cuda")
gen = torch.Generator(device=dev).manual_seed(7)
U, I, H = shhalf.U, shhalf.I_UNITS, 7168
BETA, LBETA = 4.0, 25.0
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def randw(n, k):
    return (torch.randn((n, k), generator=gen, device=dev) * k ** -0.5).to(torch.bfloat16)


if os.path.exists(LAYER):
    from safetensors import safe_open
    with safe_open(LAYER, framework="pt", device="cpu") as f:
        def t(name):
            k = next(k for k in f.keys() if k.endswith(name))
            return f.get_tensor(k).to(dev, torch.bfloat16)
        wgu = torch.cat([t("shared_experts.gate_proj.weight"), t("shared_experts.up_proj.weight")])
        wd = t("shared_experts.down_proj.weight")
        wld = t("routed_expert_down_proj.weight")
        gw = t("post_attention_layernorm.weight")
    src = LAYER
else:
    wgu, wd, wld, gw = randw(2 * I, H), randw(H, I), randw(3584, H), torch.ones(H, device=dev, dtype=torch.bfloat16)
    src = "random weights"
print(f"weights: {src}; gate/up {tuple(wgu.shape)}, down {tuple(wd.shape)}, latent down {tuple(wld.shape)}", flush=True)

gu_i8, d_i8, ld_i8 = w8i.I8W(wgu), w8i.I8W(wd), w8i.I8W(wld)
mlp = types.SimpleNamespace(gate_up_proj=types.SimpleNamespace(_k31_i8=(gu_i8, 2 * I)),
                            down_proj=types.SimpleNamespace(_k31_i8=(d_i8, H)),
                            act_fn=types.SimpleNamespace(beta=BETA, linear_beta=LBETA))
halves = [shhalf.HalfI8(mlp, 0), shhalf.HalfI8(mlp, 1)]
h = (torch.randn((8, H), generator=gen, device=dev) * gw.float()).to(torch.bfloat16)     # normed rows


def situ32(g, u):
    return BETA * torch.tanh(g / BETA) * torch.sigmoid(g) * LBETA * torch.tanh(u / LBETA)


def half32(gu, d, x, e):
    """Station e's half in float32 from float32 weights gu [2 I, H], d [H, I]."""
    s = slice(e * U, (e + 1) * U)
    xf = x.float()
    return situ32(xf @ gu[:I][s].t(), xf @ gu[I:][s].t()) @ d[:, s].t()


def rel(a, b):
    """max over rows of |a - b| / |b| (norms)"""
    return ((a.float() - b).norm(dim=1) / b.norm(dim=1)).max().item()


gu32, d32 = w8i.dequant_ref(wgu), w8i.dequant_ref(wd)
refs = [half32(gu32, d32, h, e) for e in (0, 1)]
GU = [(16, 1), (16, 2), (16, 3), (8, 2), (8, 3), (8, 4), (8, 6)]
DN = [(16, 1), (16, 2), (16, 3), (8, 1), (8, 2), (8, 3), (8, 4)]
DEF = (shhalf.GU_CFG, shhalf.DN_CFG)

# ref: every T at the served shapes, then every kernel shape at T
worst = 0.0
for n in (1, 5, 6, 8):
    for e in (0, 1):
        worst = max(worst, rel(halves[e](h[:n]), refs[e][:n]))
check(f"ref: S_e against float32 on the same int8 weights, T 1 / 5 / 6 / 8, shapes {DEF}: max rel. {worst:.2e}",
      worst < 5e-3)
worst, bad = 0.0, []
for gc in GU:
    for dc in DN:
        shhalf.GU_CFG, shhalf.DN_CFG = gc, dc
        r = max(rel(halves[e](h[:T]), refs[e][:T]) for e in (0, 1))
        worst = max(worst, r)
        if not r < 5e-3:
            bad.append((gc, dc, r))
shhalf.GU_CFG, shhalf.DN_CFG = DEF
check(f"ref: every kernel shape ({len(GU)} x {len(DN)}), T {T}: max rel. {worst:.2e}{f', bad {bad[:3]}' if bad else ''}",
      not bad)
same = []
for e in (0, 1):
    y0 = halves[e](h[:T])
    same.append(all(torch.equal(y0, halves[e](h[:T])) for _ in range(100)))
check(f"repeat: 100 runs, both stations' halves the same bits: {same}", all(same))

# sum: against the BF16 weights, beside today's form
gub, db = wgu.float(), wd.float()
full = half32(gub, db, h, 0) + half32(gub, db, h, 1)
s_i8 = (halves[0](h).float() + halves[1](h).float()).to(torch.bfloat16)
wb = gub.view(2 * I // 128, 128, H // 128, 128)
sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(2 * I, H).contiguous()
sw = sw.contiguous()
q8, s8 = w8a16.quantize(wd)
mw = w8a16.MarlinW(q8, s8)


def act_served(x):
    out = torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype, device=x.device)
    torch.ops._C.situ_and_mul(out, x, BETA, LBETA)
    return out


def served(x):
    xq, sx = per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)
    return mw(act_served(ops.cutlass_scaled_mm(xq, wq.t(), sx, sw.t(), torch.bfloat16)))


e8, e9 = rel(s_i8, full), rel(served(h), full)
check(f"sum: bf16(S_0 + S_1) against the BF16 weights: rel. {e8:.2e} (today's FP8 form: {e9:.2e})", e8 < 2e-2)

fp = types.SimpleNamespace(gate_up_proj=types.SimpleNamespace(_k31_c8=(wq, sw, 2 * I)),
                           down_proj=types.SimpleNamespace(_k31_w8=(mw, None, H)), act_fn=act_served)
fp8half = shhalf.Half(fp, 0)

# spans
REPS = 200
side = torch.cuda.Stream()


def graph(fn):
    s0 = torch.cuda.Stream()
    s0.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s0):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s0)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fn()
    return gr


def timed(fn):
    gr = graph(fn)
    for _ in range(20):
        gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts)


x = h[:T].contiguous()
act = torch.empty((T, U), dtype=torch.bfloat16, device=dev)
y = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
ld = torch.empty((T, 3584), dtype=torch.bfloat16, device=dev)
L = shhalf._lib()
hf = halves[0]


def gu(c, pdl=0):
    rc = L.shi8_gu(torch.cuda.current_stream().cuda_stream, hf.wg, hf.sg, hf.wu, hf.su, hf.kg, x.data_ptr(),
                   act.data_ptr(), T, U, H, BETA, LBETA, c[0], c[1], pdl)
    assert rc == 0, rc


def dn(c, pdl):
    rc = L.shi8_dn(torch.cuda.current_stream().cuda_stream, hf.wd, hf.sd, hf.kd, act.data_ptr(), y.data_ptr(), T, H, U,
                   c[0], c[1], pdl)
    assert rc == 0, rc


def chain(gc, dc, pdl=1):
    gu(gc)
    dn(dc, pdl)


empty = timed(lambda: act[:1, :1].zero_())
print(f"SHI8 spans at T {T}, us (a one-value fill alone: {empty:.1f}):", flush=True)
tg = {c: timed(lambda c=c: gu(c)) for c in GU}
td = {c: timed(lambda c=c: dn(c, 0)) for c in DN}
print("SHI8 gate/up half (44 MB): " + ", ".join(f"{c[0]}x{48 * c[1]} {v:.1f}" for c, v in tg.items()), flush=True)
print("SHI8 down half (22 MB): " + ", ".join(f"{c[0]}x{112 * c[1]} {v:.1f}" for c, v in td.items()), flush=True)
bg, bd = sorted(tg, key=tg.get)[:3], sorted(td, key=td.get)[:2]
for gc in dict.fromkeys([DEF[0]] + bg):
    for dc in dict.fromkeys([DEF[1]] + bd):
        print(f"SHI8 chain {gc[0]}x{48 * gc[1]} + {dc[0]}x{112 * dc[1]}: {timed(lambda: chain(gc, dc)):.1f} "
              f"(without the programmatic launch {timed(lambda: chain(gc, dc, 0)):.1f})", flush=True)
print(f"SHI8 today's whole chain (FP8): {timed(lambda: served(x)):.1f}; today's FP8 half: "
      f"{timed(lambda: fp8half(x)):.1f}", flush=True)


def latent():
    ld_i8(x, ld)


def beside():
    m = torch.cuda.current_stream()
    side.wait_stream(m)
    with torch.cuda.stream(side):
        chain(*DEF)
    latent()
    m.wait_stream(side)


print(f"SHI8 the latent down's GEMV alone {timed(latent):.1f}; the chain {timed(lambda: chain(*DEF)):.1f}; both at "
      f"once {timed(beside):.1f}", flush=True)
print("SHI8: " + ("ALL PASS" if ok else "FAIL"), flush=True)
sys.exit(0 if ok else 1)
