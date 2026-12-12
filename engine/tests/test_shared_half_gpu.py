"""K31_LS_SHARED_HALF's views on one GB300 (docs/shared-halves.md predictions 1, 2 and 4): a shared MLP of Kimi K3.1's
shape with random weights quantized as the engine does (gate/up: fp6.py's CUTLASS FP8 blocks; down: w8a16.quantize,
then Marlin), and shhalf.Half for both stations:
  gateup   the half's two CUTLASS launches against the matching columns of the whole gate/up GEMM: bit-equal
  down     Marlin on the K slice of the packed down against a fresh MarlinW of the same codes and scales: bit-equal
  sum      bf16(S_0 + S_1) against the whole shared MLP: the relative difference (two BF16 roundings of the halves)
  spans    the whole chain and one half on the GPU (CUDA events, 200 runs each, T rows), and the half's pieces
   python3 -I test_shared_half_gpu.py [T]                        (mount the engine at /engine)  ("SHHALF: ALL PASS")"""
import sys

sys.path.insert(0, "/engine")
import torch  # noqa: E402

from k31_engine import shhalf, w8a16  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(7)
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


H, I2 = 7168, 2 * shhalf.I_UNITS
w = (torch.randn((I2, H), generator=g, device=dev) * H ** -0.5).to(torch.bfloat16)     # gate/up [12,288 x 7,168]
wb = w.float().view(I2 // 128, 128, H // 128, 128)                                       # fp6.py's fp8c blocks
sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(I2, H).contiguous()
sw = sw.contiguous()
wd = (torch.randn((H, shhalf.I_UNITS), generator=g, device=dev) * shhalf.I_UNITS ** -0.5).to(torch.bfloat16)
q, sc = w8a16.quantize(wd)
# MarlinW takes its q and sc over (vLLM's repack writes into their storage): UT11 and UT12 built the "fresh" slices
# and the fp32 references from codes and scales mw had already overwritten, so they never matched
mw = w8a16.MarlinW(q.clone(), sc.clone())


def situ(x):
    """the shared MLP's activation as the engine runs it: vLLM's fused SiTU-and-mul on [gate | up] (beta 1, no linear
    beta: the test's weights are random; the views' results do not depend on the activation's constants)"""
    out = torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype, device=x.device)
    torch.ops._C.situ_and_mul(out, x, 1.0, -1.0)
    return out


mlp = torch.nn.Module()
mlp.gate_up_proj = torch.nn.Module()
mlp.gate_up_proj._k31_c8 = (wq, sw, I2)
mlp.down_proj = torch.nn.Module()
mlp.down_proj._k31_w8 = (mw, None, H)
mlp.act_fn = situ
halves = [shhalf.Half(mlp, 0), shhalf.Half(mlp, 1)]
h = torch.randn((T, H), generator=g, device=dev).to(torch.bfloat16)
xq, sx = per_token_group_quant_fp8(h, 128, column_major_scales=True, use_ue8m0=False)
full_gu = ops.cutlass_scaled_mm(xq, wq.t(), sx, sw.t(), torch.bfloat16)                  # [T, 12,288]
U, I = shhalf.U, shhalf.I_UNITS
eqg = []
for e, hf in enumerate(halves):
    gg = ops.cutlass_scaled_mm(xq, hf.wg.t(), sx, hf.sg.t(), torch.bfloat16)
    uu = ops.cutlass_scaled_mm(xq, hf.wu.t(), sx, hf.su.t(), torch.bfloat16)
    eqg.append(torch.equal(gg, full_gu[:, e * U:(e + 1) * U]) and torch.equal(uu, full_gu[:, I + e * U:I + (e + 1) * U]))
check(f"gateup: the halves' gate and up columns == the whole GEMM's: {eqg} (T {T})", all(eqg))
z = torch.randn((T, U), generator=g, device=dev).to(torch.bfloat16)


def ref_down(qq, ss, x, marlin_like):
    """x [T, K] @ the dequantized weight (codes qq [N, K] x group-128 scales ss [N, K / 128]).T in fp32; marlin_like:
    each dequantized weight rounded to BF16 first (Marlin's FP8 path multiplies code and group scale in BF16 before
    its MMA), so a right layout matches it up to the accumulation order and the output's rounding"""
    wf = qq.float() * ss.float().repeat_interleave(128, dim=1)
    if marlin_like:
        wf = wf.to(torch.bfloat16).float()
    return x.float() @ wf.t()


def err(out, ref):
    """max |out - ref| / max |ref|, and the share of out's values equal to bf16(ref)"""
    o = out.float()
    return ((o - ref).abs().max() / ref.abs().max()).item(), (out == ref.to(torch.bfloat16)).float().mean().item()


def fe(x):
    return f"{x[0]:.2e} rel, {100 * x[1]:.1f}% = bf16(ref)"


# down: the K slice's packed rows against a fresh repack (the layout), its outputs against the fresh MarlinW's (bits),
# each repeated (Marlin's own repeatability) and against two fp32 references (a wrong layout reads O(1), a right one
# the marlin-like reference's rounding); the views copied to contiguous storage of their own (pointer effects)
eqd = []
for e, hf in enumerate(halves):
    qs = q[:, e * U:(e + 1) * U].contiguous()
    ss = sc[:, e * U // 128:(e + 1) * U // 128].contiguous()
    fresh = w8a16.MarlinW(qs.clone(), ss.clone())
    wd = (hf.down.w != fresh.w).reshape(hf.down.w.shape[0], -1).any(1).nonzero().flatten().tolist()
    sd = (hf.down.s != fresh.s).reshape(hf.down.s.shape[0], -1).any(1).nonzero().flatten().tolist()
    a = [hf.down(z) for _ in range(5)]
    f = [fresh(z) for _ in range(5)]
    cp = shhalf.MarlinSlice(w8a16.MarlinW(q.clone(), sc.clone()), e * U, (e + 1) * U)   # another repack's views
    cp.w, cp.s = cp.w.clone(), cp.s.clone()                                # ... in storage of their own
    c = cp(z)
    eq = torch.equal(a[0], f[0])
    nd = (a[0] != f[0]).float().mean().item()
    md = ((a[0].float() - f[0].float()).abs().max() / f[0].float().abs().max()).item()
    r32, rbf = ref_down(qs, ss, z, False), ref_down(qs, ss, z, True)
    print(f"      down e={e}: packed rows unlike a fresh repack: weight {len(wd)} of {hf.down.w.shape[0]} "
          f"(first {wd[:4]}), scales {len(sd)} of {hf.down.s.shape[0]} (first {sd[:4]}); 5 repeats equal: slice "
          f"{all(torch.equal(a[0], x) for x in a[1:])}, fresh {all(torch.equal(f[0], x) for x in f[1:])}; "
          f"slice == fresh {eq} ({100 * nd:.1f}% of values differ, max rel. {md:.2e}); copied views == slice "
          f"{torch.equal(c, a[0])}, == fresh {torch.equal(c, f[0])}", flush=True)
    print(f"      down e={e} against fp32: slice {fe(err(a[0], r32))} / marlin-like {fe(err(a[0], rbf))}; fresh "
          f"{fe(err(f[0], r32))} / marlin-like {fe(err(f[0], rbf))}", flush=True)
    eqd.append(eq)
zf = torch.randn((T, shhalf.I_UNITS), generator=g, device=dev).to(torch.bfloat16)
wf_ = mw(zf)
print(f"      down, the whole K (6,144) for scale: 5 repeats equal {all(torch.equal(wf_, mw(zf)) for _ in range(4))}; "
      f"against fp32 {fe(err(wf_, ref_down(q, sc, zf, False)))} / marlin-like {fe(err(wf_, ref_down(q, sc, zf, True)))}",
      flush=True)
check(f"down: Marlin on the packed K slice == a fresh MarlinW of the slice's codes and scales: {eqd}", all(eqd))
s0, s1 = halves[0](h), halves[1](h)
whole = mw(situ(full_gu))
both = (s0.float() + s1.float()).to(torch.bfloat16)
rel = ((both.float() - whole.float()).abs().max() / whole.float().abs().max()).item()
neq = (both != whole).float().mean().item()
rw = ref_down(q, sc, situ(full_gu), True)                    # the whole down's marlin-like fp32 reference
print(f"      sum against the whole down's marlin-like fp32 reference: the whole {fe(err(whole, rw))}; the halves' sum "
      f"{fe(err(both, rw))}", flush=True)
check(f"sum: bf16(S_0 + S_1) against the whole shared MLP: max rel. diff {rel:.2e}, {100 * neq:.1f}% of values differ "
      f"(two BF16 roundings of the halves; limit 1e-2)", rel < 1e-2)


def span(fn, n=200):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(n):
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def whole_chain():
    xq_, sx_ = per_token_group_quant_fp8(h, 128, column_major_scales=True, use_ue8m0=False)
    return mw(situ(ops.cutlass_scaled_mm(xq_, wq.t(), sx_, sw.t(), torch.bfloat16)))


hf = halves[0]
t_whole = span(whole_chain)
t_half = span(lambda: hf(h))
t_gu = span(lambda: ops.cutlass_scaled_mm(xq, wq.t(), sx, sw.t(), torch.bfloat16))
t_gu2 = span(lambda: (ops.cutlass_scaled_mm(xq, hf.wg.t(), sx, hf.sg.t(), torch.bfloat16),
                      ops.cutlass_scaled_mm(xq, hf.wu.t(), sx, hf.su.t(), torch.bfloat16)))
zz = torch.randn((T, I), generator=g, device=dev).to(torch.bfloat16)
t_dn = span(lambda: mw(zz))
t_dn2 = span(lambda: hf.down(z))
print(f"      spans (T {T}, p50 of 200, us): the whole chain {t_whole:.1f}, one half {t_half:.1f}; gate/up whole "
      f"{t_gu:.1f} / the half's two launches {t_gu2:.1f} (E1: 20.6 -> 16.5); down whole {t_dn:.1f} / half {t_dn2:.1f} "
      f"(E1: 16.6 -> 12.0)", flush=True)
print("SHHALF: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
