"""o_proj by heads (csrc/i8rows.cu) for 9 - 24 rows of F16 x as the by-heads path lays them out (both halves here, six
groups of 1,024 columns each): k_i8_rows (8 warps) or, with K31_I8_ROWS_XA=1, k_i8_rows_xa (16 warps, x by asynchronous
copies); the rows against float64, the same bits in repeats and with either half first, the time of a call over six
weights (none of them in the L2).
   engine/tests/run_unit.sh i8xa test_i8rows_xa.py [K31_I8_ROWS_XA=1] [K31_I8_WIDE_LIB=...]     ("I8XA: ALL PASS")"""
import os
import sys

sys.path.insert(0, "/engine")
import torch  # noqa: E402

from k31_engine import i8rows, w8i  # noqa: E402

dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(11)
N, K, GRP = 7168, 12288, 1024
XA = os.environ.get("K31_I8_ROWS_XA", "0") == "1"
bad = 0


def check(name, ok, more=""):
    global bad
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {more}", flush=True)


def layer():
    w = (torch.randn((N, K), device=dev, generator=g) * K ** -0.5).to(torch.bfloat16)
    q, s, spw = w8i.quantize(w)
    ref = w8i.dequant_ref(w)
    return i8rows.Wide(q, s, N, K), ref


def halves(T):
    """Both halves' rows as the by-heads path lays them: [6 groups][T rows][1,024] F16 each, and x [T, K] float64."""
    x = (torch.randn((T, K), device=dev, generator=g) * 0.5).to(torch.float16)
    hs = [x[:, h * K // 2:(h + 1) * K // 2].reshape(T, 6, GRP).transpose(0, 1).contiguous() for h in (0, 1)]
    return hs, x.double()


def run(wd, hs, y, T, first=0):
    rc = wd.raw_at(hs[0].data_ptr(), hs[1].data_ptr(), GRP, T, y.data_ptr(), first,
                   torch.cuda.current_stream().cuda_stream, None, {"xg": T * GRP, "f16": 1})
    assert rc == 0, rc


def timed(fn, reps=24, replays=10):
    fn(0)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for i in range(reps):
            fn(i)
    gr.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(replays):
        gr.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / (replays * reps)


lays = [layer() for _ in range(6)]
wd, ref = lays[0]
print(f"I8XA kernel: {'k_i8_rows_xa (K31_I8_ROWS_XA=1)' if XA else 'k_i8_rows'}; lib {i8rows.LIB}", flush=True)
times = []
for T in (9, 12, 16, 17, 20, 24, 5):
    hs, xd = halves(T)
    want = (xd @ ref.double().T)
    y = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
    run(wd, hs, y, T)
    torch.cuda.synchronize()
    e = float((y.double() - want).norm() / want.norm())
    same = True
    for k in range(10):
        z = torch.empty_like(y)
        run(wd, hs, z, T, first=k % 2)
        same &= bool(torch.equal(y.view(torch.int16), z.view(torch.int16)))
    check(f"{T} rows", e < 3e-3 and same, f"from float64 {e:.1e}; repeats (either half first) equal {same}")
    ys = [torch.empty((T, N), dtype=torch.bfloat16, device=dev) for _ in range(6)]
    t = timed(lambda i: run(lays[i % 6][0], hs, ys[i % 6], T))
    times.append(f"{T} rows {t:.1f}")
print(f"I8XA us a call, back to back over six weights: {', '.join(times)}", flush=True)
# BF16 rows end to end (the DSA chain's whole message): [T, 6144] each half
times = []
for T in (16, 24):
    x = (torch.randn((T, K), device=dev, generator=g) * 0.5).to(torch.bfloat16)
    want = x.double() @ ref.double().T
    x0, x1 = x[:, :K // 2].contiguous(), x[:, K // 2:].contiguous()
    y = torch.empty((T, N), dtype=torch.bfloat16, device=dev)

    def runb(wd_, yy, first=0):
        rc = wd_.raw(x0, x1, yy, first=first, stream=torch.cuda.current_stream().cuda_stream)
        assert rc == 0, rc
    runb(wd, y)
    torch.cuda.synchronize()
    e = float((y.double() - want).norm() / want.norm())
    z = torch.empty_like(y)
    runb(wd, z, 1)
    torch.cuda.synchronize()
    check(f"{T} rows of BF16 x", e < 3e-3 and torch.equal(y.view(torch.int16), z.view(torch.int16)), f"from float64 {e:.1e}")
    ys = [torch.empty((T, N), dtype=torch.bfloat16, device=dev) for _ in range(6)]
    times.append(f"{T} rows {timed(lambda i: runb(lays[i % 6][0], ys[i % 6])):.1f}")
print(f"I8XA BF16 rows, us a call: {', '.join(times)}", flush=True)
print("I8XA: " + ("ALL PASS" if bad == 0 else f"{bad} FAILED"), flush=True)
sys.exit(1 if bad else 0)
