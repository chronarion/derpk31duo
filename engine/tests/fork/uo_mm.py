"""U-O (DerpK31Duo round 8, section 6): what MegaMoE loses while the shared experts' gate/up still holds SMs, on a
stand-in. Served, the gate/up (96 blocks, each a whole SM) runs on past MegaMoE's start in 80% of calls: 28 of
MegaMoE's 76 clusters start, the other 48 when the gate/up leaves. Here a stand-in kernel of 96 blocks (224 KB of
shared memory each, so no MegaMoE CTA fits beside one; a spin on %globaltimer, no memory traffic) holds 96 SMs for D us
from its start. One call: [main] vLLM's prep -> fork -> [side] the stand-in; [main] a one-warp kernel that waits until
the stand-in has started and stamps the time (t0) -> MegaMoE -> a stamp (t1); join. G = the stand-in's end - t0 (its
overlap past MegaMoE's launch, the launch included); the call = t1 - t0. Calls of T rows, 16 picks over nd distinct
experts of E rows, cold (each call reads experts the previous did not: disjoint sets in turn), PDL off.
Per (nd, D): medians over REPS replays of a graph of one call per disjoint set; the loss = the call less the same call
with no stand-in (D = 0), and loss / (G - 3). Round 8 predicts 0 / 2.5 / 7.6 / 12.8 us at G = 0 / 6 / 12 / 18 for the
image's fair first wave (0.85 (G - 3)), 0 / 2.3 / 5.7 / 9.0 with the fair wave fixed (K2 bit 1).
STAMPS=1: the kernel with k31_fork_common's stamps (VARIANT=stamps, never deployed) and, instead of the sweep, one call
per graph replay at nd 16 and D 0 / 14 / 20: per call, the leader CTAs that entered while the stand-in held SMs (early)
and those that entered after it left (late); medians, from the first CTA's entry, of the early CTAs' first and second
MMA task and of the late CTAs' first. Round 8: with the fair first wave the early CTAs' second task starts no earlier
than the late CTAs' first; without it (K2 bit 1) right after their first.
env: E (232), T (5), NDS (12,16,24), DS (0,8,14,20,26: the stand-in's spin from its start, us; 0 = no stand-in), REPS
(20), STAMPS (0); k31_fork_common's MODE, FORK, FORK_VIA, DEFINES, VARIANT. Run by fc-k2u.sh."""
import os
import statistics
import sys

os.environ.setdefault("PDL", "0")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_fork_common as c  # noqa: E402

E = int(os.environ.get("E", "232"))
T = int(os.environ.get("T", "5"))
TMAX = int(os.environ.get("TMAX", "64"))
NDS = [int(x) for x in os.environ.get("NDS", "12,16,24").split(",") if x]
DS = [float(x) for x in os.environ.get("DS", "0,8,14,20,26").split(",") if x]
REPS = int(os.environ.get("REPS", "20"))
BLOCKS, SMEM = 96, 224 * 1024
STAMPS_ON = os.environ.get("STAMPS", "0") == "1"
dev = c.dev
g = torch.Generator(device=dev).manual_seed(29)
NS = 2 * c.STAMP_SLOTS
STAMPS = torch.zeros(160 * NS, dtype=torch.int64, device=dev)
if STAMPS_ON:                                  # as mm_stamps.py: the variant writes %globaltimer at fixed points
    os.environ["DEFINES"] = ",".join(d for d in (os.environ.get("DEFINES", ""),
                                                 f"K31_STAMP_PTR={hex(STAMPS.data_ptr())}ULL") if d)
    os.environ["VARIANT"] = "stamps"
    os.environ["FORK_VIA"] = "copy"
dg, desc = c.import_dg()
print(f"device {torch.cuda.get_device_name(0)}; headers: {desc}; E {E}, T {T}, NDS {NDS}, DS {DS}; stand-in {BLOCKS} "
      f"blocks x {SMEM // 1024} KB; nvidia-smi before: {c.smi()}", flush=True)
group = c.init_group(29631)
from torch.utils.cpp_extension import load_inline  # noqa: E402
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
__device__ __forceinline__ unsigned long long gt() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// the stand-in: one block per SM (its shared memory), a spin for dur_ns from the block's own start; block 0 says when
// it started, every block's end goes into `ended` (max)
__global__ void __launch_bounds__(384, 1) standin_k(unsigned long long* started, unsigned long long* ended,
                                                   unsigned long long dur_ns) {
    extern __shared__ unsigned char smem[];
    const unsigned long long t0 = gt();
    if (threadIdx.x == 0) {
        reinterpret_cast<volatile unsigned char*>(smem)[0] = 1;
        if (blockIdx.x == 0) {
            *reinterpret_cast<volatile unsigned long long*>(started) = t0;
            __threadfence();
        }
    }
    while (gt() - t0 < dur_ns) { }
    __syncthreads();
    if (threadIdx.x == 0)
        atomicMax(ended, gt());
}
__global__ void wait_k(const unsigned long long* started, unsigned long long* stamp) {
    if (threadIdx.x == 0) {
        const unsigned long long t0 = gt();
        while (*reinterpret_cast<volatile const unsigned long long*>(started) == 0ull and gt() - t0 < 100000000ull) { }
        *stamp = gt();
    }
}
__global__ void stamp_k(unsigned long long* stamp) {
    if (threadIdx.x == 0)
        *stamp = gt();
}
void standin(torch::Tensor started, torch::Tensor ended, int64_t dur_ns, int64_t blocks, int64_t smem) {
    static bool init = false;
    if (not init) {
        cudaFuncSetAttribute(standin_k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        init = true;
    }
    standin_k<<<blocks, 384, smem, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<unsigned long long*>(started.data_ptr()), reinterpret_cast<unsigned long long*>(ended.data_ptr()),
        static_cast<unsigned long long>(dur_ns));
}
void wait_started(torch::Tensor started, torch::Tensor stamp) {
    wait_k<<<1, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const unsigned long long*>(started.data_ptr()), reinterpret_cast<unsigned long long*>(stamp.data_ptr()));
}
void stamp(torch::Tensor s) {
    stamp_k<<<1, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<unsigned long long*>(s.data_ptr()));
}
"""
CPP = ("void standin(torch::Tensor started, torch::Tensor ended, int64_t dur_ns, int64_t blocks, int64_t smem);\n"
       "void wait_started(torch::Tensor started, torch::Tensor stamp);\nvoid stamp(torch::Tensor s);\n")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.3a")
mod = load_inline(name="k31_uo_standin", cpp_sources=CPP, cuda_sources=SRC, functions=["standin", "wait_started", "stamp"],
                  extra_cuda_cflags=["-O2", "-gencode=arch=compute_103a,code=sm_103a"], verbose=False)

exp = c.make_experts(E, g, TMAX, "uo.experts", scale_lo=120, scale_hi=123)
l1, l2 = exp.l1_weights, exp.l2_weights
kw = dict(exp._kernel_kwargs)
symm = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")
side = torch.cuda.Stream()
results = {}


def stamps_phase():
    """STAMPS=1: one call per replay; early (entered during the stand-in) and late leader CTAs' MMA task starts."""
    nd = 16
    perm = torch.randperm(E, device=dev, generator=g)
    sets = max(1, E // nd)
    calls = []
    for j in range(sets):
        ids = c.make_ids(T, nd, nd, min(16, nd), g, "cyc")
        ids = torch.where(ids >= 0, perm[(ids.clamp_min(0) + j * nd) % E], ids)
        x, w = c.make_inputs(T, ids, g)
        calls.append((x, ids, w))
    y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
    st = torch.zeros(4, dtype=torch.int64, device=dev)
    one = torch.ones(1, dtype=torch.int64, device=dev)
    nsm = 152
    for D in (0.0, 14.0, 20.0):
        def body(x, ids, w):
            st.zero_()
            prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])
            if D > 0:
                ev = torch.cuda.Event()
                ev.record()
                side.wait_event(ev)
                with torch.cuda.stream(side):
                    mod.standin(st[0:1], st[1:2], int(D * 1000), BLOCKS, SMEM)
                mod.wait_started(st[0:1], st[2:3])
            else:
                mod.wait_started(one, st[2:3])
            dg.fp8_fp4_mega_moe(y, l1, l2, symm, fast_math=True, **kw)
            mod.stamp(st[3:4])
            if D > 0:
                ev2 = torch.cuda.Event()
                ev2.record(side)
                torch.cuda.current_stream().wait_event(ev2)
        graphs = []
        for (x, ids, w) in calls:
            s0 = torch.cuda.Stream()
            s0.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s0):
                body(x, ids, w)
            torch.cuda.current_stream().wait_stream(s0)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                body(x, ids, w)
            graphs.append(gr)
        ef, es, lf, n_e, n_l, gs = [], [], [], [], [], []
        for r in range(REPS + 2):
            gr = graphs[r % len(graphs)]
            STAMPS.zero_()
            torch.cuda.synchronize()
            gr.replay()
            torch.cuda.synchronize()
            if r < 2:
                continue
            v = STAMPS.view(160, NS)[:nsm].cpu()
            sv = st.cpu()
            entry = v[:, 0]
            t0 = int(entry[entry > 0].min())
            end = int(sv[1]) if D > 0 else 0
            lead = [i for i in range(0, nsm, 2) if int(v[i, 8]) > 0]
            early = [i for i in lead if D > 0 and int(v[i, 0]) < end - 1000]
            late = [i for i in lead if D > 0 and int(v[i, 0]) > end]
            if D == 0:
                early = lead
            ef += [(int(v[i, 8]) - t0) / 1e3 for i in early]
            es += [(int(v[i, 26]) - t0) / 1e3 for i in early if int(v[i, 26]) > 0]
            lf += [(int(v[i, 8]) - t0) / 1e3 for i in late]
            n_e.append(len(early)); n_l.append(len(late))
            if D > 0:
                gs.append((end - t0) / 1e3)
        med = lambda a: statistics.median(a) if a else float("nan")   # noqa: E731
        print(f"UOS nd={nd} D={D:4.1f}: stand-in ends {med(gs):5.1f} us after MegaMoE's first entry; early leader CTAs "
              f"{med(n_e):.0f} (first MMA task at {med(ef):5.1f} us, second at {med(es):5.1f}), late {med(n_l):.0f} "
              f"(first at {med(lf):5.1f}); second - late first {med(es) - med(lf):+.1f} us ({REPS} calls)", flush=True)
        del graphs


if STAMPS_ON:
    stamps_phase()
    print(f"nvidia-smi after: {c.smi()}", flush=True)
    print("UO: DONE", flush=True)
    sys.exit(0)
for nd in NDS:
    sets = max(1, E // nd)
    perm = torch.randperm(E, device=dev, generator=g)
    calls = []
    for j in range(sets):
        ids = c.make_ids(T, nd, nd, min(16, nd), g, "cyc")
        ids = torch.where(ids >= 0, perm[(ids.clamp_min(0) + j * nd) % E], ids)
        x, w = c.make_inputs(T, ids, g)
        calls.append((x, ids, w))
    y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
    for D in DS:
        n = len(calls)
        st = torch.zeros(n, 4, dtype=torch.int64, device=dev)      # started, ended, t0, t1 per call
        one = torch.ones(1, dtype=torch.int64, device=dev)

        def body(j, x, ids, w):
            prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])
            if D > 0:
                ev = torch.cuda.Event()
                ev.record()
                side.wait_event(ev)
                with torch.cuda.stream(side):
                    mod.standin(st[j, 0:1], st[j, 1:2], int(D * 1000), BLOCKS, SMEM)
                mod.wait_started(st[j, 0:1], st[j, 2:3])
            else:
                mod.wait_started(one, st[j, 2:3])
            dg.fp8_fp4_mega_moe(y, l1, l2, symm, fast_math=True, **kw)
            mod.stamp(st[j, 3:4])
            if D > 0:
                ev2 = torch.cuda.Event()
                ev2.record(side)
                torch.cuda.current_stream().wait_event(ev2)

        def seq():
            st.zero_()
            for j, (x, ids, w) in enumerate(calls):
                body(j, x, ids, w)

        s0 = torch.cuda.Stream()
        s0.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s0):
            seq()                                    # JIT, extension and allocations before the capture
        torch.cuda.current_stream().wait_stream(s0)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            seq()
        call_us, g_us = [], []
        for r in range(REPS + 2):
            gr.replay()
            torch.cuda.synchronize()
            if r < 2:
                continue
            v = st.cpu()
            call_us += [(int(v[j, 3]) - int(v[j, 2])) / 1000.0 for j in range(n)]
            if D > 0:
                g_us += [(int(v[j, 1]) - int(v[j, 2])) / 1000.0 for j in range(n)]
        med = statistics.median(call_us)
        gm = statistics.median(g_us) if g_us else 0.0
        results[(nd, D)] = (med, gm)
        base = results.get((nd, DS[0]), (med, 0.0))[0] if DS[0] == 0 else None
        loss = f"; loss {med - base:+.1f} us" + (f", {(med - base) / (gm - 3.0):.2f} per us of (G - 3)" if gm > 4.0 else "") \
            if base is not None and D > 0 else ""
        print(f"UO nd={nd:2d} D={D:4.1f}: call {med:.1f} us (p10 {sorted(call_us)[len(call_us) // 10]:.1f}, p90 "
              f"{sorted(call_us)[9 * len(call_us) // 10]:.1f}), G {gm:.1f} us{loss} ({len(call_us)} calls, {n} sets)",
              flush=True)
        del gr
for nd in NDS:
    if (nd, 0.0) in results:
        pts = [(results[(nd, D)][1], results[(nd, D)][0] - results[(nd, 0.0)][0]) for D in DS if D > 0]
        pts = [(gg, ll) for gg, ll in pts if gg > 4.0]
        if len(pts) >= 2:
            mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            sxx = sum((p[0] - mx) ** 2 for p in pts)
            b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx else 0.0
            print(f"UO fit nd={nd}: loss = {b:.2f} (G - {mx - my / b if b else 0.0:.1f}) us over G "
                  f"{', '.join(f'{p[0]:.1f}' for p in pts)}", flush=True)
print(f"nvidia-smi after: {c.smi()}", flush=True)
print("UO: DONE", flush=True)
