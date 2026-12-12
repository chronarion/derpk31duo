"""dsa_fused.decode_topk (K31_DSA_DECODE_TOPK) on CPU, no GPU: every DSA layer's indexer gets the decode top-k backend
that vLLM's indexer passes to its op on every call, and nothing else changes.
  1. Two stand-in KimiK3DSAAttention layers (their indexers on "auto") and another module with a dsa_indexer: the two
     indexers on deep_select, the other module's untouched; K31_DSA_DECODE_TOPK=auto leaves them all as they were.
  2. vLLM's KimiK3DSAIndexer.score hands self.topk_backend to the op (read from the image's source), and the op's
     decode branch keeps BF16 logits for deep_select (no FP32 upcast) and takes DeepSelect: what the GPU test
     (tests/test_dsa_mixed_tail.py) runs.
    docker run --rm --network none --user $(id -u):$(id -g) -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= \\
      -v <repo>/engine:/engine:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 -I /engine/tests/test_dsa_decode_topk_cpu.py"""
import inspect
import os
import sys
import types

sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import torch  # noqa: E402

from k31_engine import dsa_fused  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class KimiK3DSAAttention(torch.nn.Module):                 # (matched by its class name, as in dsa_fused.bind)
    def __init__(self):
        super().__init__()
        self.dsa_indexer = types.SimpleNamespace(topk_backend="auto")


class Other(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dsa_indexer = types.SimpleNamespace(topk_backend="auto")


def model():
    m = torch.nn.Module()
    m.a, m.b, m.c = KimiK3DSAAttention(), Other(), KimiK3DSAAttention()
    return m


said = []
dsa_fused.DECODE_TOPK = "deep_select"
m = model()
n = dsa_fused.decode_topk(m, said.append)
check("two DSA layers' indexers on deep_select", n == 2 and m.a.dsa_indexer.topk_backend == "deep_select"
      and m.c.dsa_indexer.topk_backend == "deep_select", f"({n}; {said[-1:]})")
check("another module's dsa_indexer untouched", m.b.dsa_indexer.topk_backend == "auto")
dsa_fused.DECODE_TOPK = "auto"
m = model()
check("K31_DSA_DECODE_TOPK=auto: nothing set", dsa_fused.decode_topk(m, said.append) == 0
      and m.a.dsa_indexer.topk_backend == "auto")

from vllm.model_executor.layers import sparse_attn_indexer as sai  # noqa: E402
from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAIndexer  # noqa: E402
src = inspect.getsource(KimiK3DSAIndexer.score)
check("vLLM's indexer passes self.topk_backend to its op", "topk_backend=self.topk_backend" in src)
op = inspect.getsource(sai.sparse_attn_indexer)
check("the op keeps BF16 decode logits for deep_select", 'fp32_decode_logits = topk_backend != "deep_select"' in op)
check("the op's decode branch takes get_indexer_topk(topk_backend)", "get_indexer_topk(topk_backend)(" in op)
from vllm.model_executor.layers import indexer_topk as T  # noqa: E402
fw = inspect.getsource(T.SparseIndexerTopk.forward)
check("the deep_select backend runs deep_select_topk", 'backend == "deep_select"' in fw and "deep_select_topk(" in fw)

print("DSA DECODE TOPK CPU: " + ("ALL PASS" if not fails else f"FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
