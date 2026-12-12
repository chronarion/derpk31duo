"""GPU check of K31_COMMIT_F32 (commitf32.py; round 7, item 3): on the served shapes (69 KDA layers x 96 heads, FP32
[128, 128] state pages, window 5, a bounded gate), vLLM's KDARecoverSSMCommitContext.commit with the Triton
_commit_kda_state_kernel and with the image's CuTe KdaCommitF32 (through the patch) fold the same records into the
same states: every checkpoint page bit for bit, in the plain mode and in prefix caching's align mode (boundary states
included), over several draws of accepted counts; then each path's time per commit (CUDA events, the commit's plan and
convolution compaction included, as served).
  python3 -I tests/test_commit_f32_gpu.py      (in the image, one GPU; ~9 GB)"""
import os
import statistics
import sys
import types

os.environ["K31_COMMIT_F32"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


from vllm.models.kimi_k3.nvidia.ops import recoverssm as ops  # noqa: E402
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402

from k31_engine import commitf32  # noqa: E402

commitf32.patch(ops)
dev = torch.device("cuda")
L, H, K, Q, R, W, MBS = 69, 96, 128, 5, 4, 4, 16
CONV_DIM, CONV_LEN = 3 * H * K, 3 + Q - 1
BLOCKS = 1 + R * (1 + W)
LB = -5.0
g = torch.Generator(device=dev).manual_seed(1210)
dim_first = ops.is_conv_state_dim_first()
layers = []
for li in range(L):
    conv = torch.randn((BLOCKS, CONV_DIM, CONV_LEN) if dim_first else (BLOCKS, CONV_LEN, CONV_DIM), device=dev,
                       generator=g).to(torch.bfloat16)
    state = (0.05 * torch.randn((BLOCKS, H, K, K), device=dev, generator=g)).float()
    rec = types.SimpleNamespace(
        correction=(0.1 * torch.randn((R, H, Q, K), device=dev, generator=g)).float(),
        key_gate=torch.cat([torch.randn((R, H, Q, K), device=dev, generator=g),
                            2.0 * torch.randn((R, H, Q, K), device=dev, generator=g)], dim=-1).to(torch.bfloat16))
    layers.append(types.SimpleNamespace(
        kv_cache=(conv, state), recoverssm_records=rec, local_num_heads=H, head_dim=K, gate_lower_bound=LB,
        A_log=(0.5 * torch.randn(H, device=dev, generator=g)).float(),
        dt_bias=(0.5 * torch.randn(H * K, device=dev, generator=g)).float()))
ctx = ops.KDARecoverSSMCommitContext.create(layers, spec_query_len=Q, max_num_reqs=R, backend="triton")
check("the patched create marks the FP32 context (backend cute, compiled for both modes)",
      getattr(ctx, "_k31_f32", False) and ctx.backend == "cute", f"backend {ctx.backend}")
states0 = [lay.kv_cache[1].clone() for lay in layers]
convs0 = [lay.kv_cache[0].clone() for lay in layers]


def restore():
    for lay, s0, c0 in zip(layers, states0, convs0):
        lay.kv_cache[1].copy_(s0)
        lay.kv_cache[0].copy_(c0)


def run(backend, acc, align):
    ctx.backend = backend
    si = torch.tensor([1 + r * (1 + W) for r in range(R)], dtype=torch.int32, device=dev)
    qsl = torch.arange(0, (R + 1) * Q, Q, dtype=torch.int32, device=dev)
    kw = {}
    if align:
        bt = torch.tensor([[2 + r * (1 + W) + j for j in range(W)] for r in range(R)], dtype=torch.int32, device=dev)
        nc = torch.tensor([MBS - 2, MBS + 3, 2 * MBS - 1, 5], dtype=torch.int32, device=dev)   # some cross a boundary
        kw = dict(block_table=bt, num_computed_tokens=nc, mamba_block_size=MBS)
    ctx.commit(torch.tensor(acc, dtype=torch.int32, device=dev), si, qsl, **kw)
    torch.cuda.synchronize()


draws = [[5, 3, 1, 4], [1, 1, 1, 1], [5, 5, 5, 5], [2, 0, 5, 3]]
for align in (False, True):
    for acc in draws:
        restore()
        run("triton", acc, align)
        a = [lay.kv_cache[1].clone() for lay in layers]
        ca = [lay.kv_cache[0].clone() for lay in layers]
        restore()
        run("cute", acc, align)
        nd = sum(int((x.view(torch.int32) != lay.kv_cache[1].view(torch.int32)).sum()) for x, lay in zip(a, layers))
        nchg = sum(int((x.view(torch.int32) != s0.view(torch.int32)).sum()) for x, s0 in zip(a, states0))
        cd = sum(int((x.view(torch.int16) != lay.kv_cache[0].view(torch.int16)).sum()) for x, lay in zip(ca, layers))
        mx = max(float((x - lay.kv_cache[1]).abs().max()) for x, lay in zip(a, layers))
        check(f"{'align' if align else 'plain'} mode, accepted {acc}: KdaCommitF32 = Triton commit bit for bit",
              nd == 0 and cd == 0 and nchg > 0,
              f"(state words differing {nd}, max |diff| {mx:.3e}; words the commit changed {nchg}; conv differing {cd})")
times = {}
for backend in ("triton", "cute"):
    restore()
    ts = []
    for i in range(25):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ctx.backend = backend
        si = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=dev)          # one request, as at c=1
        qsl = torch.tensor([0, Q, Q, Q, Q], dtype=torch.int32, device=dev)
        e0.record()
        ctx.commit(torch.tensor([3, 0, 0, 0], dtype=torch.int32, device=dev), si[:1], qsl[:2])
        e1.record()
        torch.cuda.synchronize()
        if i >= 5:
            ts.append(e0.elapsed_time(e1) * 1000.0)
    times[backend] = statistics.median(ts)
print(f"COMMITF32: one request, 69 layers x 96 heads, commit() median us: Triton {times['triton']:.1f}, "
      f"KdaCommitF32 {times['cute']:.1f}")
print(f"COMMIT F32 GPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
