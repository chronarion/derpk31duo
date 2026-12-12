"""MM-D staged-last (docs/mmd-design.md 9, MMDU2) on the GB300, in mmd_test.py's form: one bank through vLLM's
DeepGemmMegaMoEExperts, its coded twin attached with sf6rows (K31_MM_D=1, K31_MM_D_LATE=1: the K31X block's MMD and
MMD_LATE flags), DeepGEMM launching with PDL as vLLM serves. Rows 0..NS-1 of the bank play the staging rows. A stand-in
for the late stager (its own kernel, compiled here) runs as MegaMoE's PDL primary: after its dependency wait it writes
the table's call counter into `go`, lets MegaMoE launch, copies the call's staging rows from pinned host memory into the
bank (the real stager's link traffic: a staging row's bytes cross C2C and land in HBM), and once every CTA is done
writes the counter into `ready`.
  1. Bits: before each staged-last call the call's staging rows are zeroed in the bank, so a task that read them before
     `ready` would compute with zeros. T 1, 2, 5, 8, 16; 1-3 staging rows picked; the stand-in restoring the rows at once
     and after a 30 us delay; against the same call by K2's code with the rows intact, bit for bit. Then a staged-last
     call with no stand-in (no fresh go: the bounded wait falls back to the grid, counted), bit for bit.
  2. Times (CUDA graphs of whole calls, every call bumping the table's counter and marking it fresh as unitk does):
     alone (MM-D, no staging), serial (the stand-in, then MegaMoE after its grid: today's order), late (MegaMoE beside
     the stand-in), at T 5, 1 and 2 staging rows, the stand-in on 8, 16 and 24 SMs. It starts right before MegaMoE
     (served, the stager starts about 13 us ahead of it), so the late arm here is the harder case.
Gates (docs/mmd-design.md 9.3, registered before any code): bits equal everywhere; 1 staging row: late within 5 us of
alone; 2: within 10. Kill: late more than 8 us over alone per staging call.
env: E (232), NS (16), TIMING (1); k31_fork_common's MODE (fork), FORK (/overlay = the MM-D build), FORK_VIA (copy).
Run by fc-mmdu.sh's "late" run. Exit 0 and "MMD LATE TEST: PASS"."""
import os
import sys

os.environ["K31_MM_D"] = "1"
os.environ["K31_MM_D_LATE"] = "1"          # sf6rows.attach: the K31X block with MM-D's part and both flags
os.environ.setdefault("EXL3_I8_PDL", "1")
os.environ.setdefault("PDL", "1")          # DeepGEMM with PDL, as vLLM serves (k31_fork_common.import_dg)
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_fork_common as c  # noqa: E402

ENGINE = os.environ.get("ENGINE", "/engine")
sys.path.insert(0, ENGINE)
from k31_engine import k31x, mmdtab, sf6, sf6rows  # noqa: E402

E = int(os.environ.get("E", "232"))
NS = int(os.environ.get("NS", "16"))
TIMING = os.environ.get("TIMING", "1") == "1"
dev = c.dev
g = torch.Generator(device=dev).manual_seed(29)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
struct Seg { unsigned long long dst, src, bytes; };
__global__ void __launch_bounds__(512) late_stand_in(const Seg* __restrict__ segs, int nseg, unsigned int* tbl,
                                                    unsigned int* counter, long long spin_ns) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const unsigned int seq = *reinterpret_cast<volatile unsigned int*>(tbl + 3);
  if (blockIdx.x == 0 && threadIdx.x == 0)
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(tbl + 14), "r"(seq) : "memory");   // go
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (spin_ns > 0 && threadIdx.x == 0) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while ((long long)(t - t0) < spin_ns);
  }
  __syncthreads();
  for (int s = 0; s < nseg; ++s) {
    const uint4* src = reinterpret_cast<const uint4*>(segs[s].src);
    uint4* dst = reinterpret_cast<uint4*>(segs[s].dst);
    const unsigned long long n = segs[s].bytes / 16;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x)
      dst[i] = src[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned int old = atomicAdd(counter, 1u);
    if (old == gridDim.x - 1) {                  // the last CTA: every row is in place
      *counter = 0u;
      __threadfence();
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(tbl + 15), "r"(seq) : "memory");   // ready
    }
  }
}
void stand_in(torch::Tensor segs, int64_t nseg, torch::Tensor tbl32, torch::Tensor counter, int64_t ctas,
              int64_t spin_ns) {
  auto s = c10::cuda::getCurrentCUDAStream();
  late_stand_in<<<(unsigned)ctas, 512, 0, s>>>(reinterpret_cast<const Seg*>(segs.data_ptr()), (int)nseg,
      reinterpret_cast<unsigned int*>(tbl32.data_ptr()), reinterpret_cast<unsigned int*>(counter.data_ptr()), spin_ns);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def _ext():
    from torch.utils.cpp_extension import load_inline
    arch = os.environ.get("K31_CUDA_ARCH", "103a")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{arch[:-2]}.{arch[-2:]}")
    return load_inline(f"mmd_late_stand_in_{arch}", cpp_sources="void stand_in(torch::Tensor segs, int64_t nseg, "
                       "torch::Tensor tbl32, torch::Tensor counter, int64_t ctas, int64_t spin_ns);",
                       cuda_sources=_SRC, functions=["stand_in"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)


dg, desc = c.import_dg()
print(f"device {torch.cuda.get_device_name(0)}; headers: {desc}; nvidia-smi before: {c.smi()}", flush=True)
try:
    hdr = k31x.header_check("/tmp/k31-fork-root/include/deep_gemm", mark=k31x.MMD_MARK)
    check("the JIT compiles the MM-D build of the fork's headers", True, f"({hdr})")
except RuntimeError as e:
    check("the JIT compiles the MM-D build of the fork's headers", False, str(e))
    print("MMD LATE TEST: FAIL ['headers']", flush=True)
    sys.exit(1)
ext = _ext()
group = c.init_group(29637)
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

TMAX = 16
exp = c.make_experts(E, g, TMAX, "mmdlate.experts", scale_lo=120, scale_hi=123)
b4 = c.bank(exp)
symm = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")


class Rows:
    pass


tw = Rows()
tw.w13_weight, tw.w13_weight_scale, tw.w2_weight, tw.w2_weight_scale = b4
tw._kernel_kwargs = dict(exp._kernel_kwargs)
c13, c2 = sf6.encode(b4[1]), sf6.encode(b4[3])
sf6rows.attach(tw, c13, c2)
buf, tbl = tw._k31_sf6_ctl
assert int(buf[11].item()) & k31x.CTL_BIT, "sf6rows.attach did not announce the K31X block"
table = k31x.table(tbl)
t32 = table.view(torch.int32)
static = tbl[k31x.OFFSET + mmdtab.PART_OFFSET:k31x.OFFSET + mmdtab.PART_OFFSET + 128]
s32 = static.view(torch.int32)
counter = torch.zeros(1, dtype=torch.int32, device=dev)
# the staging rows' bytes, kept in pinned host memory (the stand-in's source), and their places in the bank
banks = (tw.w13_weight, c13, tw.w2_weight, c2)
host = [t[:NS].contiguous().cpu().pin_memory() for t in banks]
assert all(t[0].numel() * t.element_size() % 16 == 0 for t in banks)


def segs_for(rows):
    """The stand-in's copy list for these staging rows: 4 segments per row (codes and coded scales of both GEMMs)."""
    out = []
    for r in rows:
        for t, h in zip(banks, host):
            nb = t[0].numel() * t.element_size()
            out.append((t[r].data_ptr(), h[r].data_ptr(), nb))
    return torch.tensor(out, dtype=torch.int64, device=dev).view(torch.uint8), len(out)


def zero_rows(rows):
    for r in rows:
        for t in banks:
            t[r].zero_()


def put_table(ids, w, late):
    """The call's table as unitk writes it, the counter one past the table's current one."""
    seq = int(t32[3].item()) + 1
    table.copy_(mmdtab.build(ids, w.float(), 0, seq=seq, late_ns=NS if late else 0).to(dev))
    return seq


def flags(late):
    k31x.write(tbl, k31x.MMD | (k31x.MMD_LATE if late else 0))
    s32[mmdtab.STAGER_SMS_OFF // 4] = STAGER_SMS[0]


STAGER_SMS = [16]


def call(x, ids, w, T, y=None, stand=None, spin_ns=0):
    prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])
    if stand is not None:                       # the late stager: MegaMoE's PDL primary
        ext.stand_in(stand[0], stand[1], t32, counter, STAGER_SMS[0], spin_ns)
    if y is None:
        y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
    dg.fp8_fp4_mega_moe(y, (tw.w13_weight, tw.w13_weight_scale), (tw.w2_weight, tw.w2_weight_scale), symm,
                        fast_math=True, **tw._kernel_kwargs)
    return y


def ids_with(T, k_stage, gen):
    """[T, 16] picks over the bank: exactly k_stage distinct staging rows (< NS), the rest over rows NS..E-1."""
    ids = c.make_ids(T, E - NS, min(E - NS, 12 * T), 16, gen, "rnd", lo=NS)
    st = torch.randperm(NS, device=dev, generator=gen)[:k_stage]
    for i in range(k_stage):                    # one pick of each staging row, in different tokens where possible
        ids[i % T, (3 * i) % 16] = st[i]
    return ids, sorted(set(int(v) for v in st.tolist()))


def inputs(T, ids):
    w_raw = torch.softmax(torch.randn(T, c.K, device=dev, generator=g), -1).float()
    x = torch.randn(T, c.H, dtype=torch.bfloat16, device=dev, generator=g)
    return x, torch.where(ids >= 0, w_raw, torch.zeros_like(w_raw))


# ------------------------------------------------------------------------------------------------ 1. bits
def t_bits():
    bad = {}
    n = 0
    for T in (1, 2, 5, 8, 16):
        for k_stage in (1, 2, 3):
            if k_stage > T * 16:
                continue
            ids, rows = ids_with(T, k_stage, g)
            x, w = inputs(T, ids)
            flags(False)
            buf[11] &= ~k31x.CTL_BIT                       # K2's code, rows intact
            y0 = call(x, ids, w, T)
            buf[11] |= k31x.CTL_BIT
            for spin in (0, 30000):
                flags(True)
                zero_rows(rows)                            # a task that read them before `ready` computes with zeros
                seq = put_table(ids, w, True)
                y = call(x, ids, w, T, stand=segs_for(rows), spin_ns=spin)
                torch.cuda.synchronize()
                n += 1
                if not c.same(y, y0):
                    bad.setdefault("late", []).append((T, k_stage, spin, int((y != y0).sum())))
                if int(t32[15].item()) != seq or int(s32[mmdtab.CONSUMED_OFF // 4].item()) != seq:
                    bad.setdefault("words", []).append((T, k_stage, spin, int(t32[15].item()),
                                                        int(s32[mmdtab.CONSUMED_OFF // 4].item()), seq))
            fb0 = int(s32[mmdtab.FALLBACK_OFF // 4].item())               # MegaMoE's fallback count
            put_table(ids, w, True)                        # no stand-in: no fresh go; the rows are intact
            y = call(x, ids, w, T)
            torch.cuda.synchronize()
            if not c.same(y, y0) or int(s32[mmdtab.FALLBACK_OFF // 4].item()) != fb0 + 1:
                bad.setdefault("fallback", []).append((T, k_stage, int((y != y0).sum())))
    flags(False)
    for name in ("late", "words", "fallback"):
        check(f"{name}: staged-last calls == K2's code with the rows intact, bit for bit ({n} calls; the call's staging "
              f"rows zeroed before each, restored by the stand-in at once or after 30 us)" if name == "late" else
              f"{name}: " + ("the stand-in's ready and MegaMoE's consumed word hold the call's counter" if name == "words"
                             else "a staged-last call without a stand-in falls back to the grid (counted) and is exact"),
              name not in bad, f"differ: {bad.get(name, [])[:4]}")


# ------------------------------------------------------------------------------------------------ 2. times
def t_time():
    T = 5
    y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
    for k_stage in (1, 2):
        ids, rows = ids_with(T, k_stage, g)
        x, w = inputs(T, ids)
        stand = segs_for(rows)
        res = []
        for sms in (8, 16, 24):
            STAGER_SMS[0] = sms
            row = []
            for arm in ("alone", "serial", "late"):
                flags(arm == "late")
                table.copy_(mmdtab.build(ids, w.float(), 0, seq=int(t32[3].item()), late_ns=NS if arm == "late" else 0)
                            .to(dev))

                def fn():
                    t32[3:4].add_(1)                     # unitk's counter and fresh word, every call
                    t32[12:13].fill_(1)
                    return call(x, ids, w, T, y, stand=None if arm == "alone" else stand)
                mn, md = c.timeit(fn)
                row.append((arm, mn, md))
            a = row[0][1]
            res.append(f"{sms} SMs: " + ", ".join(f"{arm} {mn:.1f}/{md:.1f}" for arm, mn, md in row)
                       + f" (serial - alone {row[1][1] - a:+.1f}, late - alone {row[2][1] - a:+.1f})")
            if sms == 16:
                gate = 5.0 if k_stage == 1 else 10.0
                check(f"time: {k_stage} staging row(s), 16 SMs: late within {gate:.0f} us of alone (min per call)",
                      row[2][1] - a <= gate, f"(late - alone {row[2][1] - a:+.1f} us; serial - alone "
                      f"{row[1][1] - a:+.1f})")
        print(f"MMD LATE time T={T}, {k_stage} staging row(s) (us, min/median per call): " + "; ".join(res),
              flush=True)
    flags(False)


t_bits()
if TIMING:
    t_time()
print(f"nvidia-smi after: {c.smi()}", flush=True)
print(f"MMD LATE TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}", flush=True)
sys.exit(1 if fails else 0)
