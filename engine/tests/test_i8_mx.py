"""GPU check of k31i8's dense_i8_rows_mx (round 7, items 2 + 4: MegaMoE's x half from the int8 latent down's epilogue,
so vLLM's prep kernel can leave the decode chain): for the latent down's shape (3584 x 7168, SPW 4) and 1..8 rows,
  (1) y bit-equal to the served GEMV (I8W.__call__: dense_i8 at <= 8 rows, dense_i8_cl_kernel);
  (2) the MXFP8 codes and the UE8M0 exponent words bit-equal to vLLM's prepare_megamoe_inputs on that y (prep's x
      half), on random rows and on rows that test the scale rule: all zero (amax floor 1e-4), tiny, huge (saturation),
      and mixed magnitudes;
  (3) times (us per call, CUDA-graph replays of 20 calls): dense_i8 alone, dense_i8_rows_mx, and dense_i8 + prep.
   python3 tests/test_i8_mx.py      (in the image, a GB300; K31_I8_LIB = the k31i8.so to test)"""
import os
import sys

os.environ.setdefault("EXL3_I8_PDL", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import w8i  # noqa: E402
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

dev = torch.device("cuda")
N, K = 3584, 7168
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


lib = w8i._lib()
if not hasattr(lib, "dense_i8_rows_mx"):
    print(f"FAIL {w8i.os.environ.get('K31_I8_LIB', '/engine/band/k31i8.so')} has no dense_i8_rows_mx")
    sys.exit(1)
g = torch.Generator(device="cpu").manual_seed(3)
W = (torch.randn(N, K, generator=g) * 0.02).to(dev, torch.bfloat16)
iw = w8i.I8W(W)
check("SPW 4 for the latent down's shape", iw.spw == 4, f"(spw {iw.spw})")


def prep_x(y, M):
    xq = torch.zeros(32, N, dtype=torch.float8_e4m3fn, device=dev)
    xsf = torch.zeros(32, N // 128, dtype=torch.int32, device=dev)
    ids = torch.full((M, 16), -1, dtype=torch.int64, device=dev)
    tw = torch.zeros(M, 16, dtype=torch.float32, device=dev)
    ti = torch.zeros(32, 16, dtype=torch.int64, device=dev)
    twr = torch.zeros(32, 16, dtype=torch.float32, device=dev)
    prepare_megamoe_inputs(y, tw, ids, xq[:M], xsf[:M], ti[:M], twr[:M])
    return xq, xsf


def mx(x, M, wt=None):
    wt = iw if wt is None else wt
    y = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
    xq = torch.zeros(32, N, dtype=torch.float8_e4m3fn, device=dev)
    xsf = torch.zeros(32, N // 128, dtype=torch.int32, device=dev)
    lib.dense_i8_rows_mx(x, wt.q, wt.s, y, xq, xsf, wt.spw)
    return y, xq, xsf


bad = 0
for M in range(1, 9):
    for trial in range(4):
        x = (torch.randn(M, K, generator=g) * (2.0 if trial % 2 else 0.5)).to(dev, torch.bfloat16)
        if trial == 2 and M > 2:
            x[1] = 0                                  # y row all zero: amax floor
            x[2] *= 1e-6                              # tiny
        y_ref = iw(x)
        y, xq, xsf = mx(x, M)
        rq, rsf = prep_x(y_ref, M)
        ok = torch.equal(y.view(torch.int16), y_ref.view(torch.int16)) and \
            torch.equal(xq[:M].view(torch.uint8), rq[:M].view(torch.uint8)) and torch.equal(xsf[:M], rsf[:M])
        if not ok:
            bad += 1
            dq = int((xq[:M].view(torch.uint8) != rq[:M].view(torch.uint8)).sum())
            ds = int((xsf[:M] != rsf[:M]).sum())
            dy = int((y.view(torch.int16) != y_ref.view(torch.int16)).sum())
            print(f"    M {M} trial {trial}: y differs in {dy}, codes in {dq}, exponent words in {ds}", flush=True)
check("random rows: y, codes and exponents bit-equal to the GEMV + vLLM's prep (32 calls, M 1..8)", bad == 0)
# a decode batch of 9 - 24 rows (K31_MANY_NOPREP: tiles of 8 rows, a cluster size of one wave): y within the GEMV's
# rounding of the served GEMV's (other sums' order), the codes and exponents prep's of the kernel's own y, bit for bit
bad, worst = 0, 0.0
for M in (9, 12, 16, 17, 20, 24):
    for trial in range(2):
        x = (torch.randn(M, K, generator=g) * (2.0 if trial else 0.5)).to(dev, torch.bfloat16)
        if trial and M > 10:
            x[9] = 0
            x[10] *= 1e-6
        y_ref = iw(x)
        y, xq, xsf = mx(x, M)
        rq, rsf = prep_x(y, M)
        r = float((y.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-30))
        worst = max(worst, r)
        ok = r < 1e-2 and torch.equal(xq[:M].view(torch.uint8), rq[:M].view(torch.uint8)) and torch.equal(xsf[:M], rsf[:M])
        y2, _, _ = mx(x, M)
        ok &= torch.equal(y.view(torch.int16), y2.view(torch.int16))
        if not ok:
            bad += 1
            print(f"    M {M} trial {trial}: y rel. {r:.2e}, codes differ "
                  f"{int((xq[:M].view(torch.uint8) != rq[:M].view(torch.uint8)).sum())}, exponents {int((xsf[:M] != rsf[:M]).sum())}",
                  flush=True)
check(f"9 - 24 rows: y within {worst:.1e} of the served GEMV's, codes and exponents prep's of y bit for bit, repeats equal",
      bad == 0)
# the scale rule's edges on prep's own input: y given directly (an identity-like weight is not needed: prep reads y,
# and the epilogue's quantization is a function of y only) -> through the MX kernel with x chosen so that y has the
# pattern is hard; instead compare the epilogue's rule on crafted y through a one-row GEMV whose weight is a scaled
# identity block: y = x[:, :N] * 2^-k exactly (int8 code 64 x a power-of-two scale)
Wid = torch.zeros(N, K, dtype=torch.bfloat16, device=dev)
Wid[torch.arange(N), torch.arange(N)] = 1.0
iwd = w8i.I8W(Wid)
bad = 0
for case in ("pow2", "huge", "mixed"):
    M = 8
    if case == "pow2":                               # amax = 448 x 2^k exactly in every group
        base = torch.full((M, N), 0.5, dtype=torch.float32)
        base[:, ::32] = 448.0 * (2.0 ** torch.randint(-10, 3, (M, N // 32), generator=g)).float()
    elif case == "huge":
        base = torch.randn(M, N, generator=g) * 3e4
    else:
        base = torch.randn(M, N, generator=g) * (10.0 ** torch.randint(-6, 4, (M, 1), generator=g)).float()
    x = torch.zeros(M, K, dtype=torch.bfloat16, device=dev)
    x[:, :N] = base.to(torch.bfloat16).to(dev)
    y_ref = iwd(x)
    y, xq, xsf = mx(x, M, iwd)                       # (12-10 FC1: this used the random weight's codes, not iwd's)
    rq, rsf = prep_x(y_ref, M)
    dy = int((y.view(torch.int16) != y_ref.view(torch.int16)).sum())
    dq = int((xq[:M].view(torch.uint8) != rq[:M].view(torch.uint8)).sum())
    ds = int((xsf[:M] != rsf[:M]).sum())
    ok = dy == 0 and dq == 0 and ds == 0
    bad += not ok
    print(f"    {case}: {'equal' if ok else 'DIFFERS'} (y differs in {dy}, codes in {dq}, exponent words in {ds}; "
          f"y range {float(y_ref.float().abs().max()):.3g})", flush=True)
check("scale-rule edges (amax = 448 x 2^k, huge values, mixed magnitudes): bit-equal to prep", bad == 0)


# every finite bf16 magnitude as a group's maximum (the other 31 values below it, both signs): the epilogue's
# quantization alone (dense_i8_mx_quant, the same device function) against vLLM's prep, byte for byte
mags = torch.arange(1, 0x7F80, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()    # 1 .. max finite
mags = torch.cat([mags, -mags])
G = mags.numel()
NG = N // 32
rows = (G + NG - 1) // NG
grp = torch.rand(rows * NG, 32, generator=g) * 2 - 1
grp[:, 0] = 1.0
grp[:G] *= mags[:, None]
grp[G:] = 0.25
yq = grp.view(rows, N).to(torch.bfloat16)
yq = yq.to(dev)
q1 = torch.zeros(rows, N, dtype=torch.float8_e4m3fn, device=dev)
s1 = torch.zeros(rows, N // 128, dtype=torch.int32, device=dev)
lib.dense_i8_mx_quant(yq, q1, s1)
q2 = torch.zeros(rows, N, dtype=torch.float8_e4m3fn, device=dev)
s2 = torch.zeros(rows, N // 128, dtype=torch.int32, device=dev)
prepare_megamoe_inputs(yq, torch.zeros(rows, 16, device=dev), torch.full((rows, 16), -1, dtype=torch.int64, device=dev),
                       q2, s2, torch.zeros(rows, 16, dtype=torch.int64, device=dev),
                       torch.zeros(rows, 16, dtype=torch.float32, device=dev))
dq = int((q1.view(torch.uint8) != q2.view(torch.uint8)).sum())
ds = int((s1 != s2).sum())
check(f"every finite bf16 magnitude as a group maximum ({G} groups): codes and exponents byte-equal to prep",
      dq == 0 and ds == 0, f"(codes differ {dq}, exponent words differ {ds})")


def timeit(fn, calls=20, reps=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(calls):
            fn()
    gr.replay()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) * 1000 / calls)
    out.sort()
    return out[len(out) // 2]


M = 5
x = torch.randn(M, K, generator=g).to(dev, torch.bfloat16)
yb = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
xq = torch.zeros(16, N, dtype=torch.float8_e4m3fn, device=dev)
xsf = torch.zeros(16, N // 128, dtype=torch.int32, device=dev)
ids = torch.full((M, 16), -1, dtype=torch.int64, device=dev)
tw = torch.zeros(M, 16, dtype=torch.float32, device=dev)
ti = torch.zeros(16, 16, dtype=torch.int64, device=dev)
twr = torch.zeros(16, 16, dtype=torch.float32, device=dev)
t_gemv = timeit(lambda: iw(x, yb))
t_mx = timeit(lambda: lib.dense_i8_rows_mx(x, iw.q, iw.s, yb, xq, xsf, iw.spw))
t_prep = timeit(lambda: (iw(x, yb), prepare_megamoe_inputs(yb, tw, ids, xq[:M], xsf[:M], ti[:M], twr[:M])))
print(f"I8MX M=5 3584x7168: GEMV {t_gemv:.2f} us, GEMV + MX epilogue {t_mx:.2f} us, GEMV + vLLM prep {t_prep:.2f} us "
      f"(medians per call, back to back in a graph)", flush=True)
for M in (16, 24):
    x = torch.randn(M, K, generator=g).to(dev, torch.bfloat16)
    yb = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
    xq = torch.zeros(32, N, dtype=torch.float8_e4m3fn, device=dev)
    xsf = torch.zeros(32, N // 128, dtype=torch.int32, device=dev)
    ids = torch.full((M, 16), -1, dtype=torch.int64, device=dev)
    tw = torch.zeros(M, 16, dtype=torch.float32, device=dev)
    ti = torch.zeros(32, 16, dtype=torch.int64, device=dev)
    twr = torch.zeros(32, 16, dtype=torch.float32, device=dev)
    t_gemv = timeit(lambda: iw(x, yb))
    t_mx = timeit(lambda: lib.dense_i8_rows_mx(x, iw.q, iw.s, yb, xq, xsf, iw.spw))
    t_prep = timeit(lambda: (iw(x, yb), prepare_megamoe_inputs(yb, tw, ids, xq[:M], xsf[:M], ti[:M], twr[:M])))
    print(f"I8MX M={M} 3584x7168: GEMV {t_gemv:.2f} us, GEMV + MX epilogue {t_mx:.2f} us, GEMV + vLLM prep {t_prep:.2f} us",
          flush=True)
print(f"I8MX TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
