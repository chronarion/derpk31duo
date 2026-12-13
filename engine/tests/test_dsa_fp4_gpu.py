"""KV_FORMAT=fp8i4 (MXFP4 index keys): k31_engine/dsa_fused's MXFP4 prologue (_prologue_fp4, the same code in both
engines) on an MXFP4 indexer cache against vLLM's own MXFP4 writers (ops/dsa_indexer_mxfp4.py), on one GB300, no model:
  1. the key's cache bytes (E2M1 and UE8M0, at their slots of 64-token pages, rows with slot -1 untouched) equal
     mxfp4_k_norm_quant_insert's, with and without the query;
  2. with the query (the fused decode indexer's form): the query, read where that indexer reads it (cutedsl/dsa/index.py
     fp4_query_views), equals mxfp4_q_quant's packed values and scales; the head weights equal its weights in BF16;
     without it: no query (vLLM's score() makes it with mxfp4_q_quant);
  3. the top-k rows [:T] are -1 and the MLA cache entries are the FP8 path's (prologue on an FP8 indexer cache);
  4. prologue() on an MXFP4 cache takes this path (this engine's form: with the query where the fused indexer reads it,
     without it where vLLM's score() runs).
The fused indexer's selection on an MXFP4 cache is checked in the engine (K31_DSA_FUSED_CHECK=N: vLLM's own MXFP4 path,
then the fused one, on the same inputs: the same top-k rows and cache bytes) and by the lockstep's checks in a window.
  docker run --rm --device nvidia.com/gpu=<GB300> --network none -v REPO:/w -e PYTHONPATH=/w/engine -w /w \\
      --entrypoint python3 vllm/vllm-openai:kimi-k31 engine/tests/test_dsa_fp4_gpu.py        ("DSA FP4 GPU: ALL PASS")"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

if not torch.cuda.is_available():
    print("DSA FP4 GPU: SKIPPED (no GPU)")
    sys.exit(0)

from vllm.models.kimi_k3.nvidia.ops.dsa_indexer_mxfp4 import mxfp4_k_norm_quant_insert, mxfp4_q_quant  # noqa: E402

from k31_engine import dsa_fused  # noqa: E402

FAIL = []
dev = torch.device("cuda")
torch.manual_seed(1)


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAIL.append(what)


T, H, D, PAGE, BLOCKS, TOPK = 24, 32, 128, 64, 8, 2048
index_k = (torch.randn(T, D, device=dev) * 3).to(torch.bfloat16)
kn_w = (1 + 0.1 * torch.randn(D, device=dev)).float()
kn_b = (0.05 * torch.randn(D, device=dev)).float()
index_q = (torch.randn(T, H, D, device=dev) * 2).to(torch.bfloat16)
index_w = torch.randn(T, H, device=dev).to(torch.bfloat16)
wscale = D ** -0.5 * H ** -0.5
slots = torch.randperm(BLOCKS * PAGE, device=dev)[:T].to(torch.int64)
slots[3] = -1                                              # (a row without a slot)
kv_c = torch.randn(T, 512, device=dev).to(torch.bfloat16)
k_pe = torch.randn(T, 64, device=dev).to(torch.bfloat16)
mslot = torch.randperm(BLOCKS * PAGE, device=dev)[:T].to(torch.int64)

# 1-3
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.index import fp4_query_views  # noqa: E402
cache_b = torch.full((BLOCKS, PAGE, 68), 0x5A, dtype=torch.uint8, device=dev)
topk_b = torch.zeros((T + 4, TOPK), dtype=torch.int32, device=dev)
mxfp4_k_norm_quant_insert(index_k, kn_w, kn_b, 1e-6, slots, cache_b, topk_b, T)
qp, qs, wv = mxfp4_q_quant(index_q, index_w, wscale, H)
icache8 = torch.zeros((BLOCKS, PAGE, D + 4), dtype=torch.uint8, device=dev)
mla_ref = torch.zeros((BLOCKS, PAGE, 576), dtype=torch.uint8, device=dev)
dsa_fused.prologue(index_k, kn_w, kn_b, 1e-6, slots, icache8, torch.zeros_like(topk_b), index_q, index_w, wscale, H,
                   True, kv_c, k_pe, mslot, mla_ref)
for query in (True, False):
    cache_a = torch.full((BLOCKS, PAGE, 68), 0x5A, dtype=torch.uint8, device=dev)
    topk_a = torch.zeros((T + 4, TOPK), dtype=torch.int32, device=dev)
    mla_a = torch.zeros((BLOCKS, PAGE, 576), dtype=torch.uint8, device=dev)
    q8, hw = dsa_fused._prologue_fp4(index_k, kn_w, kn_b, 1e-6, slots, cache_a, topk_a, index_q, index_w, wscale, H,
                                     kv_c, k_pe, mslot, mla_a, query=query)
    torch.cuda.synchronize()
    tag = "with the query" if query else "without the query"
    check(torch.equal(cache_a, cache_b), f"{tag}: the MXFP4 key bytes equal vLLM's mxfp4_k_norm_quant_insert's (both "
          "leave the slotless row's place as it was)")
    if query:
        packed, scales = fp4_query_views(q8.view(torch.uint8), T)
        check(torch.equal(packed, qp) and torch.equal(scales, qs),
              f"{tag}: the MXFP4 query in the fused indexer's place equals vLLM's mxfp4_q_quant (values, UE8M0 scales)")
        check(torch.equal(hw, wv.to(torch.bfloat16)), f"{tag}: the head weights: vLLM's (w x the weight scale) in BF16")
    else:
        check(q8 is None and hw is None, f"{tag}: no query (vLLM's score() makes it)")
    check(bool((topk_a[:T] == -1).all()) and bool((topk_a[T:] == 0).all()), f"{tag}: the top-k rows [:T] -1, no more")
    check(torch.equal(mla_a, mla_ref), f"{tag}: the MLA cache entries equal the FP8 path's")
# 4. the dispatch
cache_d = torch.full((BLOCKS, PAGE, 68), 0x5A, dtype=torch.uint8, device=dev)
out = dsa_fused.prologue(index_k, kn_w, kn_b, 1e-6, slots, cache_d, torch.zeros_like(topk_b), index_q, index_w, wscale,
                         H, True, kv_c, k_pe, mslot, torch.zeros_like(mla_ref))
torch.cuda.synchronize()
check(torch.equal(cache_d, cache_b),
      f"prologue() on an MXFP4 cache takes the MXFP4 path ({'with' if out[0] is not None else 'without'} the query here)")
print(f"DSA FP4 GPU: {'ALL PASS' if not FAIL else str(len(FAIL)) + ' FAILED'}")
sys.exit(1 if FAIL else 0)
