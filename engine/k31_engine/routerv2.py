"""K31_ROUTER_V2=1: the MoE router GEMV of calls of 1-8 rows on csrc/k31rt.cu (docs/front.md) instead of GateLinear's
cuteDSL ll_bf16 kernel: the same products summed in another split of K, so other bits in the last place of the float32
logits (deterministic: the same on both lockstep stations). bind() packs each MoE layer's router weight once at load
(12.8 MB more per layer); other calls keep GateLinear's own path. K31_ROUTER_V2_CFG="W,C" (default 16,8): warps per block,
blocks per 64-row group."""
import ctypes
import os
import sys

import torch

ON = os.environ.get("K31_ROUTER_V2", "0") == "1"
CFG = tuple(int(v) for v in os.environ.get("K31_ROUTER_V2_CFG", "16,8").split(","))
PDL = os.environ.get("K31_PDL", "0") == "1"
_LIB: dict = {}
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


def _lib():
    if "l" not in _LIB:
        l = ctypes.CDLL(os.environ.get("K31_RT_LIB", "/engine/band/libk31rt.so"))
        V, I = ctypes.c_void_p, ctypes.c_int
        l.k31_rt.argtypes = [V, V, V, V, I, I, I, I, I, I]
        _LIB["l"] = l
    return _LIB["l"]


def pack(w: torch.Tensor) -> torch.Tensor:
    """[N, K] bf16 (N % 64 = 0, K % 16 = 0) in k31rt.cu's order: per group of 64 rows and unit of 16 inputs, four 16-row
    strips of 32 lanes x 16 bytes, an mma.sync m16n8k16 A fragment each (rows r, r + 8 and columns 2c .. 2c + 1, + 8)."""
    N, K = w.shape
    assert w.dtype == torch.bfloat16 and N % 64 == 0 and K % 16 == 0
    return w.view(N // 64, 4, 2, 8, K // 16, 2, 4, 2).permute(0, 4, 1, 3, 6, 5, 2, 7).contiguous().view(-1)


def gemv(x: torch.Tensor, packed: torch.Tensor, N: int, cfg=None, pdl: bool = None) -> torch.Tensor:
    """float32 [T, N] = x [T, K] bf16 @ W^T."""
    T, K = x.shape
    out = torch.empty((T, N), dtype=torch.float32, device=x.device)
    nw, cs = cfg or CFG
    rc = _lib().k31_rt(torch.cuda.current_stream().cuda_stream, packed.data_ptr(), x.data_ptr(), out.data_ptr(), T, N,
                       K, nw, cs, int(PDL if pdl is None else pdl))
    if rc:
        raise RuntimeError(f"K31_ROUTER_V2: launch failed ({rc})")
    return out


def bind(model, log=_LOG) -> None:
    """Pack every MoE router's weight (the runner's load_model)."""
    n = nb = 0
    for m in model.modules():
        if hasattr(m, "gate") and hasattr(m, "experts") and getattr(m, "use_mega_moe", False):
            w = getattr(m.gate, "weight", None)
            if w is not None and w.dtype == torch.bfloat16 and tuple(w.shape) == (896, 7168):
                m.gate._k31_rt = pack(w.data)
                n += 1
                nb += m.gate._k31_rt.numel() * 2
    log(f"K31_ROUTER_V2: {n} router weights packed ({nb / 1e9:.2f} GB more); calls of 1-8 rows on k31rt.cu at {CFG}")


def route(gate, x: torch.Tensor):
    """The call's logits, or None: GateLinear's own path."""
    p = getattr(gate, "_k31_rt", None)
    if p is None or x.dim() != 2 or not 1 <= x.shape[0] <= 8 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return None
    return gemv(x, p, 896)
