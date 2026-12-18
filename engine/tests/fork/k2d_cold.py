"""Item 6's unit, MegaMoE's decode code cold (DerpK31Duo 1.6, design review 19 item 6; docs/mm-decode-trim.md): one
MegaMoE build per process (FORK = the arm's overlay with FORK_VIA=copy; ARM names it; DEFINES may set DRP_K2D), in the
served form: vLLM's DeepGemmMegaMoEExperts bank of E random experts, 6-bit scale codes through sf6rows.attach, PDL on.
One call, captured in a CUDA graph and replayed:
  cold   a 256 MB fill (the L2 flushed), vLLM's prep, tests/wash.cu's four kernels of 64 KB of straight code on every SM
         (what a layer's other kernels do to the SMs' instruction caches between two calls of a layer), a one-program
         kernel that stamps %globaltimer, MegaMoE, a second stamp
  warm   the fill, then the same build on other experts (prep + MegaMoE: its code is in the caches, the timed call's
         weights are not), the prep, the stamp, MegaMoE, the stamp
The call's time is stamp to stamp (MegaMoE's launch behind PDL included). T rows (TS), nd distinct experts (NDS), each
row's 16 picks cycling over the call's experts; R routings over disjoint expert sets, REPS replays each; per (T, nd) the
median. Prints 'K2DCOLD <arm> E=.. T=.. nd=..: cold .. us, warm .. us' per cell and 'K2DCOLD fit <arm> E=.. T=..: cold
a + b per expert; warm a + b' per T (least squares over NDS). The run script (q/held/9c3-MMTU.sh's mmtu.sh) alternates
the arms' processes (ABBA) and compares.
env: ARM, E (230), TS (5,16,24), NDS (4,8,12,16,20,24), R (8), REPS (5), TMAX (64), WASH_LIB (/wash/libwash.so; without
it the cold form has no wash and says so), SEED (0)"""
import ctypes
import os
import statistics
import sys

os.environ.setdefault("MODE", "fork")
os.environ.setdefault("FORK_VIA", "copy")
os.environ.setdefault("PDL", "1")
os.environ.setdefault("K31_PDL", "1")
os.environ["K31_SF6"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import torch  # noqa: E402

import k31_fork_common as c  # noqa: E402
from k31_engine import sf6, sf6rows  # noqa: E402

ARM = os.environ.get("ARM", "arm")
E = int(os.environ.get("E", "230"))
TS = [int(v) for v in os.environ.get("TS", "5,16,24").split(",") if v]
NDS = [int(v) for v in os.environ.get("NDS", "4,8,12,16,20,24").split(",") if v]
R = int(os.environ.get("R", "8"))
REPS = int(os.environ.get("REPS", "5"))
TMAX = int(os.environ.get("TMAX", "64"))
WASH_LIB = os.environ.get("WASH_LIB", "/wash/libwash.so")
dev = c.dev
g = torch.Generator(device=dev).manual_seed(int(os.environ.get("SEED", "0")))
dg, desc = c.import_dg()
group = c.init_group(29631)
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

print(f"K2DCOLD {ARM}: {torch.cuda.get_device_name(0)}; MegaMoE: {desc}; E {E}, TS {TS}, NDS {NDS}, R {R}, REPS {REPS}",
      flush=True)
exp = c.make_experts(E, g, TMAX, "k2dc.experts")


class _Rows:
    pass


tw = _Rows()
tw.w13_weight, tw.w13_weight_scale, tw.w2_weight, tw.w2_weight_scale = c.bank(exp)
tw._kernel_kwargs = dict(exp._kernel_kwargs)
sf6rows.attach(tw, sf6.encode(tw.w13_weight_scale), sf6.encode(tw.w2_weight_scale))
W4 = ((tw.w13_weight, tw.w13_weight_scale), (tw.w2_weight, tw.w2_weight_scale))
symm = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")
Y = torch.empty(TMAX, c.H, dtype=torch.bfloat16, device=dev)
FL = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
P = torch.zeros(8, dtype=torch.int64, device=dev)

wash, scr = None, torch.ones(8, device=dev)
if os.path.exists(WASH_LIB):
    lw = ctypes.CDLL(WASH_LIB)
    lw.wash.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    wash = lambda: lw.wash(torch.cuda.current_stream().cuda_stream, scr.data_ptr())     # noqa: E731
print(f"K2DCOLD {ARM}: code wash {'from ' + WASH_LIB if wash else 'MISSING (cold = the L2 fill only)'}", flush=True)

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def _stamp(p):
    x = tl.load(p + 1)
    t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l", [x], dtype=tl.int64, is_pure=False, pack=1)
    tl.store(p, t)


def prep(x, ids, w):
    T = x.shape[0]
    prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])


def mega(T):
    dg.fp8_fp4_mega_moe(Y[:T], W4[0], W4[1], symm, fast_math=True, **tw._kernel_kwargs)


def routing(T, pool):
    nd = pool.numel()
    valid = min(c.K, nd)
    ids = torch.full((T, c.K), -1, dtype=torch.int64, device=dev)
    ids[:, :valid] = pool[(torch.arange(T, device=dev)[:, None] * valid + torch.arange(valid, device=dev)[None, :]) % nd]
    x, w = c.make_inputs(T, ids, g)
    return x, ids, w


fits = {}
for T in TS:
    for nd in NDS:
        perm = torch.randperm(E, device=dev, generator=g)
        sets = [perm[(r * nd) % (E - nd + 1):(r * nd) % (E - nd + 1) + nd] for r in range(R)]
        rows = {"cold": [], "warm": []}
        for r in range(R):
            cur = routing(T, sets[r])
            oth = routing(T, sets[(r + 1) % R])
            for form in rows:
                def call():
                    FL.fill_(1)
                    if form == "warm":
                        prep(*oth)
                        mega(T)
                    prep(*cur)
                    if form == "cold" and wash is not None:
                        wash()
                    _stamp[(1,)](P)
                    mega(T)
                    _stamp[(1,)](P[2:])
                call()                                     # the JIT (first use) and allocations before the capture
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    call()
                gr.replay()
                torch.cuda.synchronize()
                t = []
                for _ in range(REPS):
                    gr.replay()
                    torch.cuda.synchronize()
                    t.append((int(P[2]) - int(P[0])) / 1e3)
                rows[form].append(statistics.median(t))
                del gr
        m = {k: statistics.median(v) for k, v in rows.items()}
        fits.setdefault(T, []).append((nd, m["cold"], m["warm"]))
        print(f"K2DCOLD {ARM} E={E} T={T} nd={nd}: cold {m['cold']:.2f} us (min {min(rows['cold']):.2f}), warm "
              f"{m['warm']:.2f} us (min {min(rows['warm']):.2f})", flush=True)
for T, v in fits.items():
    n = len(v)
    out = []
    for j, name in ((1, "cold"), (2, "warm")):
        mx, my = sum(p[0] for p in v) / n, sum(p[j] for p in v) / n
        sxx = sum((p[0] - mx) ** 2 for p in v)
        b = sum((p[0] - mx) * (p[j] - my) for p in v) / sxx if sxx else 0.0
        out.append(f"{name} {my - b * mx:.2f} + {b:.3f} per expert")
    print(f"K2DCOLD fit {ARM} E={E} T={T}: {'; '.join(out)}", flush=True)
print(f"K2DCOLD done {ARM}", flush=True)
