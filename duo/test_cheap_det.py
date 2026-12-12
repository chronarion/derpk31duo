"""Are the cheap ops a lockstep would replicate deterministic? vLLM's kernels as the served chain calls them, on
fixed inputs: fused_add_rms_norm (the residual add and the RMSNorm in one kernel), rms_norm, the router GEMV
(GateLinear's cuteDSL ll_bf16_gemm, bf16 in, fp32 logits) and the grouped top-k (sigmoid scoring, Kimi K3.1's
settings: 896 experts, 16 picks, one group, renormalized, bias). Each op's output bits under:
  quiet     200 runs in a row on one stream
  loaded    200 runs while another stream keeps a large GEMM running (the SMs the op gets change from run to run)
  graph     the op captured in a CUDA graph and replayed 200 times
  rows      the same rows inside calls of 1, 5, 10 and 20 rows (row-count invariance: a lockstep runs equal batches
            on both stations, so this matters only for comparisons with differently batched runs)
   python3 -I test_cheap_det.py                                        ("CHEAP OPS: ALL DETERMINISTIC")"""
import sys

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm

dev = torch.device("cuda")
H, E, K = 7168, 896, 16
EPS = 1e-5
g = torch.Generator(device=dev).manual_seed(7)
nw = (1 + 0.1 * torch.randn(H, generator=g, device=dev)).to(torch.bfloat16)
rw = (torch.randn((E, H), generator=g, device=dev) / H ** 0.5).to(torch.bfloat16)
bias = (0.01 * torch.randn(E, generator=g, device=dev)).float()
X20 = torch.randn((20, H), generator=g, device=dev).to(torch.bfloat16)
R20 = torch.randn((20, H), generator=g, device=dev).to(torch.bfloat16)


def ops_on(x0, r0):
    """the chain: residual add + RMSNorm (fused), the router GEMV on the normed rows, the grouped top-k"""
    x, r = x0.clone(), r0.clone()
    ops.fused_add_rms_norm(x, r, nw, EPS)                 # x <- norm(x + r), r <- x + r
    y = torch.empty_like(x)
    ops.rms_norm(y, r, nw, EPS)                           # (the unfused norm on the sum, for the record)
    logits = ll_bf16_gemm(x, rw, torch.float32)
    w, ids = ops.grouped_topk(logits, 1, 1, K, True, 1.0, bias, 1)
    return {"add": r, "fused_norm": x, "rms_norm": y, "router": logits, "topk_w": w, "topk_ids": ids}


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


bad = {}
ok = True
for T in (5, 10):
    x0, r0 = X20[:T].contiguous(), R20[:T].contiguous()
    ref = ops_on(x0, r0)
    torch.cuda.synchronize()
    n_q = sum(not same(ops_on(x0, r0), ref) for _ in range(200))
    # loaded: a large GEMM on another stream, launched in a loop around the op's runs
    s2 = torch.cuda.Stream()
    A = torch.randn((8192, 8192), device=dev, dtype=torch.bfloat16)
    n_l = 0
    for i in range(200):
        with torch.cuda.stream(s2):
            for _ in range(2):
                A2 = A @ A
        out = ops_on(x0, r0)
        n_l += not same(out, ref)
    torch.cuda.synchronize()
    del A2
    # graph
    xs, rs = x0.clone(), r0.clone()
    st = torch.cuda.Stream()
    with torch.cuda.stream(st):
        ops_on(xs, rs)                                    # warm-up on the capture stream
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, stream=st):
        gout = ops_on(xs, rs)
    n_g = 0
    for _ in range(200):
        gr.replay()
        torch.cuda.synchronize()
        n_g += not same(gout, ref)
    print(f"T {T:2d}: differing runs: quiet {n_q} of 200, loaded {n_l} of 200, graph {n_g} of 200", flush=True)
    if n_q or n_l or n_g:
        ok = False
        for k in ref:
            d = ops_on(x0, r0)[k]
            if not torch.equal(d, ref[k]):
                bad.setdefault(T, []).append(k)
# rows: rows 0-4 inside calls of 5, 10, 20 rows (and row 0 alone)
outs = {T: ops_on(X20[:T].contiguous(), R20[:T].contiguous()) for T in (1, 5, 10, 20)}
torch.cuda.synchronize()
inv = {}
for k in outs[5]:
    a = outs[5][k][:1]
    inv[k] = all(torch.equal(outs[T][k][:1], a) for T in (1, 10, 20)) and \
        all(torch.equal(outs[T][k][:5], outs[5][k]) for T in (10, 20))
print("row-count invariance (the same rows in calls of 1, 5, 10, 20 rows): " +
      ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in inv.items()), flush=True)
if bad:
    print(f"ops that differed: {bad}")
print("CHEAP OPS: " + ("ALL DETERMINISTIC" if ok else "NOT DETERMINISTIC"), flush=True)
sys.exit(0 if ok else 1)
