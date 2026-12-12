"""unitk beside the shared expert's side chain, on one GB300: the slow unitk calls of KDA layers (traces of L7-L11a,
tools/duo/unitk_slow.py: 6.5 or ~19 us in the engine, slow when the shared chain's gate/up starts within ~3 us of
unitk; standalone 5.8 us, UCOLD). A graph of N calls; each, on the main stream after a 40 us spacer: the owner mask
(vstub._own_mask_k) -> unitk's plan (the lockstep's served flags and stage 0's counts, K31_PDL) -> the stager's
stand-in (48 blocks of 98,432 bytes of shared memory, its programmatic dependent); on a side stream from the mask's
start: the shared expert's quantization and its gate/up (12,288 x 7,168 on vLLM's CUTLASS FP8 blockwise GEMM, 96
blocks of 224 KB of shared memory). The torch profiler's kernel records (as the windows' traces) of N x REPS calls per
variant: unitk's duration (mean, p50, share of calls >= 13 us), the gate/up's start after unitk's, and the MoE
front's critical part (the mask's end -> the stager's end). Variants:
  absent    no side chain
  at_once   the side chain from the mask's start (as the engine forks it after top-k)
  delay5    the side chain 5 us later
  after     the side chain after unitk (its event)
  smem16    at_once with unitk launched with 16 KB of shared memory (no 224 KB gate/up block fits on its SM)
  nopdl     at_once with unitk launched without PDL
  busy      at_once and a busy one-block kernel (512 threads, 4,740 bytes: the band send's shape) from the mask's start
  load      at_once with an int8 GEMV (7,168 x 3,584, the latent down's size) on a third stream ending near unitk's start
  branches  at_once and two busy one-block kernels on streams of their own (more branches of the graph)
  tlb       absent, one byte of each 2 MiB page of TLB_GB (180) GiB read before each call (TLB pressure)
  tlb_side  tlb + at_once
Compiles its stand-ins (unitk_side.cu) with the image's nvcc. env: N (6), REPS (60), T (5), VARIANTS.
   python3 -I test_unitk_side_gpu.py      (the engine at /engine; "UNITKSIDE: DONE")"""
import ctypes
import json
import os
import statistics as S
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/engine")
os.environ.setdefault("K31_PDL", "1")
import torch  # noqa: E402

from k31_engine import unitk, vstub, w8i  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8  # noqa: E402

N = int(os.environ.get("N", "6"))
REPS = int(os.environ.get("REPS", "60"))
T = int(os.environ.get("T", "5"))
VARIANTS = os.environ.get("VARIANTS", "absent,at_once,tlb,tlb_side,branches,load,absent").split(",")
dev = torch.device("cuda")
tmp = tempfile.mkdtemp()
lib = os.path.join(tmp, "unitk_side.so")
r = subprocess.run(["nvcc", "-O3", "-std=c++17", "-gencode", "arch=compute_103a,code=sm_103a", "-shared",
                    "-Xcompiler", "-fPIC", "-o", lib, os.path.join(HERE, "unitk_side.cu")], capture_output=True,
                   text=True)
if r.returncode:
    print(r.stderr[-2000:])
    sys.exit("UNITKSIDE: FAILED (nvcc)")
us = ctypes.CDLL(lib)
for f, a in (("us_stager", [ctypes.c_void_p] * 3), ("us_busy", [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p]),
             ("us_delay", [ctypes.c_void_p, ctypes.c_longlong]),
             ("us_touch", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong,
                           ctypes.c_void_p])):
    getattr(us, f).argtypes = a
    getattr(us, f).restype = ctypes.c_int

# unitk's inputs, as bench_unitk_cold.py (the lockstep's flags + stage 0's counts)
g = torch.Generator(device=dev).manual_seed(7)
E = 896
p = torch.randperm(E, device=dev, generator=g)
rm = torch.full((E,), -1, dtype=torch.int32, device=dev)
rm[p[:253]] = torch.arange(128, 128 + 253, dtype=torch.int32, device=dev)
bm = torch.full((E,), -1, dtype=torch.int32, device=dev)
bm[p[253:753]] = torch.arange(500, dtype=torch.int32, device=dev)
own = (torch.rand(E, device=dev, generator=g) < 0.5).to(torch.int32)
ids0 = torch.stack([torch.randperm(E, device=dev, generator=g)[:16] for _ in range(T)]).int()
w = torch.softmax(torch.randn(T, 16, device=dev, generator=g), -1).float()
out = torch.empty(T, 16, dtype=torch.int32, device=dev)
stage = torch.empty(16, dtype=torch.int32, device=dev)
kw = dict(out=out, stage=stage, score=torch.rand(E, device=dev, generator=g), lam=0.98,
          stats=torch.zeros(6, dtype=torch.int32, device=dev),
          pend=(torch.full((16, 16), -1, dtype=torch.int32, device=dev), torch.zeros(16, 16, device=dev),
                torch.zeros(1, dtype=torch.int32, device=dev)), allrows=True,
          cnt=(torch.zeros(8, dtype=torch.int64, device=dev), torch.ones(1, dtype=torch.int64, device=dev), 127, 1, 1,   # (counter 1: no counts, as 127 of 128 forwards)
               torch.zeros(1, dtype=torch.int64, device=dev)))
ids = ids0.clone()
sink = torch.zeros(4, dtype=torch.int32, device=dev)

# TLB pressure: TLB_GB of HBM in 2 GiB buffers, one byte per 2 MiB page read before each call (variants tlb*)
TLB_GB = int(os.environ.get("TLB_GB", "180"))
_bufs = []
if any(v.startswith("tlb") for v in VARIANTS):
    _bufs = [torch.empty(2 << 30, dtype=torch.uint8, device=dev) for _ in range(TLB_GB // 2)]
bptr = torch.tensor([b.data_ptr() for b in _bufs] or [0], dtype=torch.int64, device=dev)

# the side chain: the shared gate/up as the engine runs it (fp8c)
H, I2 = 7168, 12288
wf = (torch.randn((I2, H), generator=g, device=dev) * H ** -0.5).to(torch.bfloat16)
wb = wf.float().view(I2 // 128, 128, H // 128, 128)
sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(I2, H).contiguous()
sw = sw.contiguous()
del wf, wb
hs = torch.randn((T, H), generator=g, device=dev).to(torch.bfloat16)
# the load: an int8 GEMV (the latent down's size)
Wl = w8i.I8W((torch.randn((3584, H), generator=g, device=dev) * H ** -0.5).to(torch.bfloat16))
xl = torch.randn((T, H), generator=g, device=dev).to(torch.bfloat16)


def own_mask():
    vstub._own_mask_k[(1,)](ids, own, ids.numel(), BLOCK=max(16, 1 << (ids.numel() - 1).bit_length()), num_warps=4)


def plan():
    unitk.plan(ids, w, rm, bm, 3, 0, **kw)


def gateup():
    xq, sx = per_token_group_quant_fp8(hs, 128, column_major_scales=True, use_ue8m0=False)
    return ops.cutlass_scaled_mm(xq, wq.t(), sx, sw.t(), torch.bfloat16)


plan()
torch.cuda.synchronize()


def unitk_kernels():
    """the compiled _unitk kernels in Triton's caches"""
    ks = []
    caches = getattr(unitk._unitk, "device_caches", None) or {}
    for dc in caches.values():
        kc = dc[0] if isinstance(dc, tuple) else dc
        ks += list(kc.values())
    return ks


def set_smem(nbytes):
    """Every compiled _unitk launched with at least nbytes of shared memory from here on (Triton passes the
    kernel's `shared` at each launch; the kernel uses the bytes it was compiled for)."""
    seen = []
    for k in unitk_kernels():
        md = k.metadata
        old = md.shared
        if not hasattr(k, "_us_old"):
            k._us_old = (k.metadata, getattr(k, "packed_metadata", None))
        if nbytes is None:
            k.metadata, k.packed_metadata = k._us_old
            continue
        k.metadata = md._replace(shared=max(old, nbytes)) if hasattr(md, "_replace") else md
        pm = getattr(k, "packed_metadata", None)
        if isinstance(pm, tuple) and old in pm:
            k.packed_metadata = tuple(k.metadata.shared if v == old else v for v in pm)
        seen.append((old, k.metadata.shared, getattr(k, "packed_metadata", None)))
    return seen


def build(variant):
    unitk.PDL = variant != "nopdl"
    info = set_smem(16384 if variant == "smem16" else None)
    main, side, third, fourth = (torch.cuda.Stream() for _ in range(4))
    gr = torch.cuda.CUDAGraph()
    keep = []
    with torch.cuda.graph(gr, stream=main):
        for _ in range(N):
            if variant.startswith("tlb"):
                us.us_touch(main.cuda_stream, bptr.data_ptr(), len(_bufs), 2 << 30, 2 << 20, sink.data_ptr())
            us.us_delay(main.cuda_stream, 40000)
            ids.copy_(ids0)
            if variant == "load":
                third.wait_stream(main)
                with torch.cuda.stream(third):
                    us.us_delay(third.cuda_stream, 100)
                    keep.append(Wl(xl))
            fork = torch.cuda.Event()
            fork.record(main)
            if variant == "busy":
                third.wait_event(fork)
                with torch.cuda.stream(third):
                    us.us_busy(third.cuda_stream, 20000, sink.data_ptr())
            own_mask()
            plan()
            done = torch.cuda.Event()
            done.record(main)
            us.us_stager(main.cuda_stream, stage.data_ptr(), sink.data_ptr())
            if variant in ("branches", "tlb_branches"):      # more branches: the checksum's shape (64 blocks) and a
                for st_, ns in ((third, 4000), (fourth, 6000)):   # one-block busy kernel, each on its own stream
                    st_.wait_event(fork)
                    with torch.cuda.stream(st_):
                        us.us_busy(st_.cuda_stream, ns, sink.data_ptr())
            if variant not in ("absent", "tlb"):
                with torch.cuda.stream(side):
                    side.wait_event(done if variant == "after" else fork)
                    if variant == "delay5":
                        us.us_delay(side.cuda_stream, 5000)
                    keep.append(gateup())
        if variant not in ("absent", "tlb"):        # (only streams this capture used: a join with an uncaptured one
            main.wait_stream(side)                  # invalidates the capture)
        if variant in ("load", "busy", "branches", "tlb_branches"):
            main.wait_stream(third)
        if variant in ("branches", "tlb_branches"):
            main.wait_stream(fourth)
    return gr, keep, info


def run(variant):
    gr, keep, info = build(variant)
    for _ in range(5):
        gr.replay()
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(REPS):
            gr.replay()
        torch.cuda.synchronize()
    path = os.path.join(tmp, f"{variant}.json")
    prof.export_chrome_trace(path)
    ev = [e for e in json.load(open(path))["traceEvents"] if e.get("cat") == "kernel"]
    ev.sort(key=lambda e: e["ts"])
    by = {"unitk": [], "mask": [], "stager": [], "gateup": []}
    for e in ev:
        n = e["name"]
        key = ("unitk" if n.startswith("_unitk") else "mask" if n.startswith("_own_mask_k") else
               "stager" if n.startswith("stager_k") else "gateup" if "cutlass_3x_gemm_fp8_blockwise" in n else None)
        if key:
            by[key].append((e["ts"], e["dur"]))
    du = [d for _, d in by["unitk"]]
    front = [s + d - (m + md) for (s, d), (m, md) in zip(by["stager"], by["mask"])] if \
        len(by["stager"]) == len(by["mask"]) == len(by["unitk"]) else []
    off = [gs - us_ for (gs, _), (us_, _) in zip(by["gateup"], by["unitk"])] if \
        len(by["gateup"]) == len(by["unitk"]) else []
    q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))] if v else float("nan")  # noqa: E731
    print(f"UNITKSIDE {variant}: {len(du)} calls; unitk mean {S.mean(du):.2f} p50 {q(du, .5):.2f} p90 {q(du, .9):.2f} "
          f"us, slow (>= 13 us) {100 * sum(d >= 13 for d in du) / len(du):.0f}%; mask's end -> stager's end p50 "
          f"{q(front, .5):.2f} us; gate/up start - unitk start p50 {q(off, .5):+.2f} us"
          + (f"; unitk shared memory {info[:1]}" if info else ""), flush=True)


for v in VARIANTS:
    try:
        run(v)
    except Exception as ex:                                                 # noqa: BLE001
        print(f"UNITKSIDE {v}: FAILED {type(ex).__name__}: {ex}", flush=True)
set_smem(None)
print("UNITKSIDE: DONE", flush=True)
