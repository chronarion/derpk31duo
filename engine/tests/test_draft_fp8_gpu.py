"""KV_DRAFT=fp8 on one GB300, no model: the DSpark drafter's attention (96 query heads, 16 KV heads of 64, paged keys and
values in 16,384-token pages as the engine's KV manager gives them to the drafter, causal, a 2,048-token window) through
vLLM's FlashAttention 4 (vllm_flash_attn, fa_version 4), with BF16 keys and values and then FP8 ones. The FP8 cache is
written by vLLM's reshape_and_cache_flash with scale 1 and the query cast to FP8 with scale 1, as vLLM's attention layer
does for FlashAttention 4 on this GPU (an FP8 cache there needs an FP8 query):
  1. the FP8 cache bytes equal the BF16 values cast to E4M3;
  2. the FP8 output against the BF16 output: relative error (Frobenius) under 0.08, for decode rows (5 a conversation,
     4 conversations, 1,500-20,000 tokens of context) and for a 512-row prompt piece;
  3. two FP8 runs give the same bits (both stations of the lockstep run the drafter);
  4. the time of one call with each (printed, not checked).
  docker run --rm --device nvidia.com/gpu=<GB300> --network none -v REPO:/w -e PYTHONPATH=/w/engine -w /w \\
      --entrypoint python3 vllm/vllm-openai:kimi-k31 engine/tests/test_draft_fp8_gpu.py      ("DRAFT FP8 GPU: ALL PASS")"""
import sys

import torch

if not torch.cuda.is_available():
    print("DRAFT FP8 GPU: SKIPPED (no GPU)")
    sys.exit(0)

from vllm import _custom_ops as ops  # noqa: E402
from vllm.vllm_flash_attn import flash_attn_varlen_func  # noqa: E402

FAIL = []
dev = torch.device("cuda")
torch.manual_seed(3)
FP8 = torch.float8_e4m3fn
HQ, HK, D, PAGE, WINDOW = 96, 16, 64, 16384, 2048


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAIL.append(what)


def caches(lens, dtype):
    """[pages, heads, page, 2 D] as the engine's views hold them (heads-major, K then V), the K and V views
    [pages, page, heads, D], the block table [R, pages a request] and every token's slot (page 0 stays empty)."""
    per = [(n + PAGE - 1) // PAGE for n in lens]
    kvc = torch.zeros((sum(per) + 1, HK, PAGE, 2 * D), dtype=dtype, device=dev)
    k_cache, v_cache = kvc.transpose(1, 2).split(D, dim=-1)
    table = torch.zeros((len(lens), max(per)), dtype=torch.int32, device=dev)
    slots, p0 = [], 1
    for r, (n, m) in enumerate(zip(lens, per)):
        pages = torch.arange(p0, p0 + m, dtype=torch.int64, device=dev)
        table[r, :m] = pages.int()
        pos = torch.arange(n, dtype=torch.int64, device=dev)
        slots.append(pages[pos // PAGE] * PAGE + pos % PAGE)
        p0 += m
    return kvc, k_cache, v_cache, table, torch.cat(slots)


def run(q, k_cache, v_cache, table, lens, rows, fp8, out=None):
    R = len(lens)
    cu = torch.arange(0, (R + 1) * rows, rows, dtype=torch.int32, device=dev)
    seq = torch.tensor(lens, dtype=torch.int32, device=dev)
    kw = {}
    if fp8:
        ones = torch.ones((R, HK), dtype=torch.float32, device=dev)
        kw = dict(q_descale=ones, k_descale=ones, v_descale=ones)
    return flash_attn_varlen_func(q, k_cache, v_cache, max_seqlen_q=rows, cu_seqlens_q=cu, max_seqlen_k=max(lens),
                                  seqused_k=seq, softmax_scale=D ** -0.5, causal=True, window_size=[WINDOW - 1, 0],
                                  block_table=table, fa_version=4, out=out, **kw)


for name, lens, rows in (("decode rows (5 a conversation, 4 conversations)", [1500, 2148, 9000, 20000], 5),
                         ("a 512-row prompt piece", [30000], 512)):
    T = rows * len(lens)
    kv_all = torch.randn((sum(lens), 2, HK, D), device=dev).to(torch.bfloat16)
    k, v = kv_all[:, 0].contiguous(), kv_all[:, 1].contiguous()
    q = (torch.randn((T, HQ, D), device=dev) * 1.0).to(torch.bfloat16)
    kvb, kb, vb, table, slots = caches(lens, torch.bfloat16)
    kvf, kf, vf, _, _ = caches(lens, torch.uint8)
    one = torch.ones((), dtype=torch.float32, device=dev)
    ops.reshape_and_cache_flash(k, v, kb, vb, slots, "auto", one, one)
    ops.reshape_and_cache_flash(k, v, kf, vf, slots, "fp8", one, one)
    torch.cuda.synchronize()
    want = torch.stack([k, v], 1).float().clamp(-448, 448).to(FP8).view(torch.uint8)
    p, o = slots // PAGE, slots % PAGE
    got = torch.stack([kf[p, o], vf[p, o]], 1)
    check(torch.equal(got, want), f"{name}: the FP8 cache bytes = the BF16 values cast to E4M3 (scale 1)")
    ref = run(q, kb, vb, table, lens, rows, False)
    qf = q.float().clamp(-448, 448).to(FP8)
    a = run(qf, kf.view(FP8), vf.view(FP8), table, lens, rows, True)
    b = run(qf, kf.view(FP8), vf.view(FP8), table, lens, rows, True)
    torch.cuda.synchronize()
    rel = float((a.float() - ref.float()).norm() / ref.float().norm())
    check(rel < 0.08, f"{name}: FP8 against BF16, relative error {rel:.4f} (< 0.08)")
    check(torch.equal(a, b), f"{name}: two FP8 runs, the same bits")
    ts = []
    for fp8 in (False, True):
        args = (qf, kf.view(FP8), vf.view(FP8)) if fp8 else (q, kb, vb)
        for _ in range(3):
            run(*args, table, lens, rows, fp8)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(50):
            run(*args, table, lens, rows, fp8)
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / 50 * 1000)
    print(f"  {name}: one call {ts[0]:.1f} us with BF16 keys and values, {ts[1]:.1f} us with FP8 (one layer; the drafter "
          f"has 5)", flush=True)
print(f"DRAFT FP8 GPU: {'ALL PASS' if not FAIL else str(len(FAIL)) + ' FAILED'}")
sys.exit(1 if FAIL else 0)
