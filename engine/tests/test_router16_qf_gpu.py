"""Route A for the shared experts' gate/up (K31_SHARED_QF, round 7 item 1) on the GPU: router16's FP8 group copy of h
(written by the router kernel's CTAs from the tiles they hold) against vLLM's per_token_group_fp8_quant as fp6.py's
fp8c apply calls it for the shared gate/up (group 128, column-major float32 scales, eps 1e-10, E4M3 +-448), in each of
the three forms of the divisions (1 IEEE, 2 IEEE scale x reciprocal, 3 fast-math): codes and scale words differing on
random rows with the scale's edges (a zero row, tiny, large, 448 x 2^k maxima), at T 5 / 8 / 16; the form check_quant
picks; the logits unchanged by the epilogue; then times (CUDA-graph replays, us per call): router16 alone, router16 with
the copy, vLLM's quantization kernel alone, GateLinear's ll_bf16 router alone.
   python3 -I tests/test_router16_qf_gpu.py      (in the image, a GB300)"""
import os
import statistics
import sys

os.environ.setdefault("K31_PDL", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import router16  # noqa: E402
from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm  # noqa: E402

dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(5)
w = (torch.randn(896, 7168, device=dev, generator=g) * 0.02).to(torch.bfloat16)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def rows(T):
    x = torch.randn((T, 7168), device=dev, generator=g) * 0.5
    x[0] = 0.0
    if T > 2:
        x[1] *= 1e-30
        x[2] *= 3e4
    if T > 3:
        x[3, ::128] = 448.0 * 2.0 ** torch.randint(-8, 4, (56,), device=dev, generator=g).float()
    return x.to(torch.bfloat16)


cases = [rows(T) for T in (5, 8, 16)]
for mode in (1, 2, 3):
    dq = ds = dl = 0
    for x in cases:
        T = x.shape[0]
        xq = torch.empty((T, 7168), dtype=torch.float8_e4m3fn, device=dev)
        xs = torch.empty(56 * T, dtype=torch.float32, device=dev)
        y = router16.gemv(x, w, xq=xq, xs=xs, qmode=mode)
        y0 = router16.gemv(x, w)
        rq, rs = router16.quant_ref(x)
        torch.cuda.synchronize()
        dq += int((xq.view(torch.uint8) != rq.view(torch.uint8)).sum())
        ds += int((xs.view(56, T).t().contiguous().view(torch.int32) != rs.contiguous().view(torch.int32)).sum())
        dl += int((y.view(torch.int32) != y0.view(torch.int32)).sum())
    print(f"SHAREDQF form {mode}: codes differing {dq}, scale words differing {ds}; logits changed by the epilogue {dl}",
          flush=True)
mode = router16.check_quant(w)
check("a division form gives vLLM's per_token_group_fp8_quant bit for bit", mode > 0, f"(check_quant: form {mode})")


def timeit(fn, calls=20, reps=30):
    fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(calls):
            fn()
    gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        gr.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / calls)
    return statistics.median(ts)


x5 = cases[0]
xq5 = torch.empty((5, 7168), dtype=torch.float8_e4m3fn, device=dev)
xs5 = torch.empty(56 * 5, dtype=torch.float32, device=dev)
t_r = timeit(lambda: router16.gemv(x5, w))
t_rq = timeit(lambda: router16.gemv(x5, w, xq=xq5, xs=xs5, qmode=max(mode, 1)))
t_q = timeit(lambda: router16.quant_ref(x5))
t_ll = timeit(lambda: ll_bf16_gemm(x5, w, torch.float32))
print(f"SHAREDQF T=5: router16 {t_r:.2f} us, router16 + FP8 copy {t_rq:.2f} us, vLLM's quantization {t_q:.2f} us, "
      f"ll_bf16 {t_ll:.2f} us per call", flush=True)
print(f"SHARED QF GPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
