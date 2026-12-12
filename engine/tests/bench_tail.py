"""U-T (DerpK31Duo round 8, section 6): the MoE layer's tail after MegaMoE, three ways, with the engine's kernels at
K3.1's sizes (T rows, default 5), CUDA-graph replays on the GB300. A MegaMoE stand-in (one block of 224 KB of shared
memory on every SM, spinning MM us: nothing else runs until it leaves) on the main stream; then
  served  side: the shared SiTU (vLLM's situ_and_mul, 12,288 -> 6,144) -> the shared down-projection (FP8 W8A16 7,168 x
          6,144 on Marlin, as K31_W8_MARLIN serves it); main: a band-finish stand-in (one block, FIN us) -> the join ->
          RMSNorm (vLLM's rms_norm, 3,584) -> the routed up-projection (int8 GEMV 7,168 x 3,584, w8i.I8W) adding the
          shared output in its epilogue (K31_I8_ACC's addto)
  late    K31_SHARED_LATE: main: finish -> RMSNorm -> up-projection without the residual -> the join -> the add
  late-w  late with the shared down on the split-K W8A16 kernel (K31_W8_NOMARLIN; fast.env's 7168x6144 config)
Per form: the time from the stand-in's end (its last block's stamp) to the tail's end (a stamp after the last kernel
on main), median and p10 / p90 over REPS replays. Round 8 predicts served ~30 us, late ~27.6, late-w 19-25 (step 5 of
section 4.3 pays only under 24). Also: served and late give the same bits (the late join's claim); late-w differs from
late by the down-projection's sums only (relative L2 printed; at or above 1e-2, or not finite, fails).
env: T (5), MM (20 us), FIN (10 us), REPS (200), K31_I8_LIB (/engine/band/k31i8.so)
  python3 tests/bench_tail.py      (in the image, the GB300)"""
import os
import statistics
import sys

os.environ.setdefault("K31_W8A16_OVERRIDE", "3584x7168=32,1792,4,4,3;7168x6144=32,3072,2,4,4;12288x7168=64,2432,3,4,3")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

import vllm._custom_ops  # noqa: E402,F401  (torch.ops._C)
from k31_engine import w8a16, w8i  # noqa: E402

T = int(os.environ.get("T", "5"))
MM = float(os.environ.get("MM", "20"))
FIN = float(os.environ.get("FIN", "10"))
REPS = int(os.environ.get("REPS", "200"))
H, LAT, SI = 7168, 3584, 6144                     # hidden, routed latent, shared intermediate (2 experts x 3,072)
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(41)
nsm = torch.cuda.get_device_properties(0).multi_processor_count
from torch.utils.cpp_extension import load_inline  # noqa: E402

SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
__device__ __forceinline__ unsigned long long gt() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// (the kernel writes its first shared byte: every launch must give it some dynamic shared memory; K2U's first run gave
// the finish stand-in none and the write faulted, surfacing at the next launch's check)
__global__ void __launch_bounds__(256, 1) spin_k(unsigned long long* ended, unsigned long long dur_ns) {
    extern __shared__ unsigned char smem[];
    const unsigned long long t0 = gt();
    if (threadIdx.x == 0)
        reinterpret_cast<volatile unsigned char*>(smem)[0] = 1;
    while (gt() - t0 < dur_ns) { }
    __syncthreads();
    if (threadIdx.x == 0)
        atomicMax(ended, gt());
}
__global__ void stamp_k(unsigned long long* stamp) {
    if (threadIdx.x == 0)
        *stamp = gt();
}
void spin(torch::Tensor ended, int64_t dur_ns, int64_t blocks, int64_t smem) {
    static bool init = false;            // the attribute is a maximum: set once, never lowered (graph nodes keep theirs)
    if (not init) {
        cudaFuncSetAttribute(spin_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 224 * 1024);
        init = true;
    }
    spin_k<<<blocks, 256, smem, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<unsigned long long*>(ended.data_ptr()), static_cast<unsigned long long>(dur_ns));
}
void stamp(torch::Tensor s) {
    stamp_k<<<1, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<unsigned long long*>(s.data_ptr()));
}
"""
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.3a")
ext = load_inline(name="k31_tail_spin", cpp_sources="void spin(torch::Tensor ended, int64_t dur_ns, int64_t blocks, "
                  "int64_t smem);\nvoid stamp(torch::Tensor s);\n", cuda_sources=SRC, functions=["spin", "stamp"],
                  extra_cuda_cflags=["-O2", "-gencode=arch=compute_103a,code=sm_103a"], verbose=False)

# weights and inputs
wd = (torch.randn(H, SI, device=dev, generator=g) * 0.02).to(torch.bfloat16)        # the shared down [7168, 6144]
q, sc = w8a16.quantize(wd)
marlin = w8a16.MarlinW(q.clone(), sc.clone())     # copies: vLLM's replace_parameter repacks into its inputs' own
                                                   # storage (Marlin's codes into q, the permuted 2^120-biased scales
                                                   # into sc); late-w reads q, sc as quantize made them
wu = (torch.randn(H, LAT, device=dev, generator=g) * 0.02).to(torch.bfloat16)       # the routed up-projection
iw = w8i.I8W(wu)
assert iw.gemv_ok(T), "the int8 GEMV does not take this row count"
gamma = (1.0 + 0.1 * torch.randn(LAT, device=dev, generator=g)).to(torch.bfloat16)
gate_up = (torch.randn(T, 2 * SI, device=dev, generator=g) * 2.0).to(torch.bfloat16)   # the shared gate/up's output
lat = (torch.randn(T, LAT, device=dev, generator=g)).to(torch.bfloat16)                # MegaMoE's routed output
act = torch.empty(T, SI, dtype=torch.bfloat16, device=dev)
normed = torch.empty(T, LAT, dtype=torch.bfloat16, device=dev)
shared = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
up = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
st = torch.zeros(3, dtype=torch.int64, device=dev)      # stand-in end, tail end, finish end
side = torch.cuda.Stream()
BETA, EPS = 25.0, 1e-6


def form(kind):
    def run():
        st.zero_()
        ext.spin(st[0:1], int(MM * 1000), nsm, 224 * 1024)                 # MegaMoE: every SM
        ev = torch.cuda.Event()
        ev.record()
        side.wait_event(ev)
        with torch.cuda.stream(side):
            torch.ops._C.situ_and_mul(act, gate_up, BETA, -1.0)
            if kind == "late-w":
                w8a16.linear(act, q, sc, out=shared)
            else:
                shared.copy_(marlin(act))
            ev_sh = torch.cuda.Event()
            ev_sh.record(side)
        ext.spin(st[2:3], int(FIN * 1000), 1, 1024)                        # the band finish (one block, 1 KB)
        if kind == "served":
            torch.cuda.current_stream().wait_event(ev_sh)
            torch.ops._C.rms_norm(normed, lat, gamma, EPS)
            ok = iw.addto(normed, shared)                                  # shared += up(normed), in the epilogue
            assert ok
            out = shared
        else:
            torch.ops._C.rms_norm(normed, lat, gamma, EPS)
            iw(normed, up)
            torch.cuda.current_stream().wait_event(ev_sh)
            out = shared.add_(up)
        ext.stamp(st[1:2])
        return out
    return run


res, outs = {}, {}
for kind in ("served", "late", "late-w"):
    fn = form(kind)
    s0 = torch.cuda.Stream()
    s0.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s0):
        for _ in range(3):
            fn()                                                           # extension, Marlin and Triton JIT first
    torch.cuda.current_stream().wait_stream(s0)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        out = fn()
    ts = []
    for r in range(REPS + 5):
        gr.replay()
        torch.cuda.synchronize()
        if r >= 5:
            v = st.cpu()
            ts.append((int(v[1]) - int(v[0])) / 1000.0)
    outs[kind] = out.clone()
    ts.sort()
    res[kind] = ts[len(ts) // 2]
    print(f"UT {kind:7s}: tail {ts[len(ts) // 2]:.1f} us after the MegaMoE stand-in (p10 {ts[len(ts) // 10]:.1f}, p90 "
          f"{ts[9 * len(ts) // 10]:.1f}; T {T}, finish stand-in {FIN} us, {nsm} SMs)", flush=True)
    del gr
same = torch.equal(outs["served"].view(torch.int16), outs["late"].view(torch.int16))
d = (outs["late-w"].float() - outs["late"].float())
rel = float(d.pow(2).sum().sqrt() / outs["late"].float().pow(2).sum().sqrt())
print(f"UT bits: served = late {'bit for bit' if same else 'DIFFER'}; late-w against late: {int((d != 0).sum())} of "
      f"{d.numel()} values differ, relative L2 {rel:.2e} (the down-projection's sums)", flush=True)
print(f"UT: served {res['served']:.1f}, late {res['late']:.1f} ({res['late'] - res['served']:+.1f}), late-w "
      f"{res['late-w']:.1f} ({res['late-w'] - res['served']:+.1f}) us; round 8: ~30 / 27.6 / 19-25", flush=True)
ok_w = rel < 1e-2                     # summation order only (NaN / inf fail): FC3's units printed inf, MarlinW had
why = [] if same else ["the late join changed bits"]               # repacked into late-w's q and scales
if not ok_w:
    why.append(f"late-w's down-projection is wrong (relative L2 {rel:.2e} against late)")
print(f"UT TEST: {'PASS' if not why else 'FAIL (' + '; '.join(why) + ')'}")
sys.exit(0 if not why else 1)
