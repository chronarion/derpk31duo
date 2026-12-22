"""The unit of the late gate and the lean start (K31_MM_GATE_LATE, K31_MM_LEAN; docs/mm-decode-trim.md): how far MegaMoE's end
follows an SM that another stream's kernel still holds when MegaMoE starts, with the gate as served and with others, and
what a start without its unneeded round trips saves.

In a small call (under 5 tasks a pair of SMs: up to 9 experts at 5 rows) MegaMoE's scheduler lets no pair of SMs take its
second task before every pair has its first (fair_gate). In an answer step the kernel that sends the RTX's request holds one
SM until some time after MegaMoE could start, so the last pair enters late and every other one waits for its first claim.

One process is one build of MegaMoE (ARM; FORK_VIA=copy, DEFINES), in the served form: vLLM's DeepGemmMegaMoEExperts bank of E
random experts, 6-bit scale codes through sf6rows.attach, PDL on. Every call is a CUDA graph, replayed:
  the L2 fill (256 MB) -> vLLM's prep -> the code wash (tests/wash.cu: four kernels of 64 KB of code on every SM) -> a clock
  kernel that sets the launch time t1 (LEAD us later) -> the predecessors, which hold SMs until t1 -> MegaMoE behind them as a
  programmatic dependent -> an end stamp; beside the predecessors, on a stream of its own, a one-block kernel that holds
  one SM until t1 + D us (the RTX's request)
  form full    one predecessor of 152 blocks, every one until t1: all of MegaMoE enters at t1 (but for the held SM)
  form engine  as the engine's layer: 112 blocks (the shared experts' down) until t1 - 1 us, then 24 (the stager) until t1,
               MegaMoE behind the stager: a few pairs are there early, most enter 1 us before t1
COLD=0 leaves out the fill and the wash (the code warm: another call of the same build on other experts comes first).
Cells: form x T rows x nd distinct experts x D; R routings (the experts drawn anew; each expert in 1 or 2 of the rows, the other
picks cut, as a station's exact picks are), REPS replays each. A cell's value: the median over the routings of the median over
the replays of (MegaMoE's end - t1), us.
  VARIANT=stamps   the build with timestamps inside (k31_fork_common): the end is the combine's own, and the split of each
                   cell is printed (below); without it the end is a one-block kernel's stamp behind MegaMoE (about 2 us later)
Lines ("MMGATE" first):
  MMGATE <arm> <cold|warm> <served|stamps> <form> T nd: D0 .. | D5 .. | ...    the cells
  MMGATE BITS <arm> T nd r <sha256, 16 digits>    the outputs' bytes; one line a routing when every form, D and replay gave the
                   same bytes, else "MMGATE BITS <arm> T nd r DIFFER"
  MMGATE SPLIT <arm> <form> T nd D: entry a / b (the clusters' first CTA, median / last) | set-up | first claim | second task
                   (min / median) | first up -> first down | tail | combine | end     (stamps only; after t1 but for the lengths:
                   set-up = entry -> the dependency wait done, first claim = that -> the pair's first task, tail = the last
                   epilogue task's start -> the grid sync done, combine = that -> its end)
env: ARM, FORM ("full engine"), E (230), TS (5,8), NDS (4,8,12,16), DS (0,5,10,15,20), R (6), REPS (4), TMAX (9600), LEAD (45), COLD (1),
SEED (0), GATELIB (/lib/libmmgate.so: mm_gate.cu and wash.cu), NSMS (the grid's SMs, k31_fork_common)."""
import ctypes
import hashlib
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

ARM = os.environ.get("ARM", "arm")
FORMS = os.environ.get("FORM", "full engine").split()
E = int(os.environ.get("E", "230"))
TS = [int(v) for v in os.environ.get("TS", "5,8").split(",") if v]
NDS = [int(v) for v in os.environ.get("NDS", "4,8,12,16").split(",") if v]
DS = [int(v) for v in os.environ.get("DS", "0,5,10,15,20").split(",") if v]
R = int(os.environ.get("R", "6"))
REPS = int(os.environ.get("REPS", "4"))
TMAX = int(os.environ.get("TMAX", "9600"))
LEAD = int(float(os.environ.get("LEAD", "45")) * 1000)
COLD = os.environ.get("COLD", "1") == "1"
STAMPED = os.environ.get("VARIANT", "") == "stamps"
assert all(f in ("full", "engine") for f in FORMS), FORMS
dev = c.dev
NS = 2 * c.STAMP_SLOTS
STAMPS = torch.zeros(160 * NS, dtype=torch.int64, device=dev)
if STAMPED:
    os.environ["DEFINES"] = ",".join(d for d in (os.environ.get("DEFINES", ""), f"K31_STAMP_PTR={hex(STAMPS.data_ptr())}ULL") if d)
g = torch.Generator(device=dev).manual_seed(int(os.environ.get("SEED", "0")))
dg, desc = c.import_dg()
group = c.init_group(29643)
from k31_engine import sf6, sf6rows  # noqa: E402
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

KIND = f"{'cold' if COLD else 'warm'} {'stamps' if STAMPED else 'served'}"
print(f"MMGATE {ARM}: {torch.cuda.get_device_name(0)}; MegaMoE: {desc}; E {E}, TS {TS}, NDS {NDS}, DS {DS}, R {R}, REPS {REPS}, "
      f"{KIND}, forms {FORMS}", flush=True)
lib = ctypes.CDLL(os.environ.get("GATELIB", "/lib/libmmgate.so"))
lib.mmgate_clock.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong]
lib.mmgate_stamp.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.mmgate_hold.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_int, ctypes.c_void_p,
                            ctypes.c_longlong, ctypes.c_void_p, ctypes.c_int]
lib.wash.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
NSM = torch.cuda.get_device_properties(0).multi_processor_count
assert NSM == 152, f"{NSM} SMs: the stand-ins' blocks are written for 152"


def ok(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what}: CUDA error {rc}")


exp = c.make_experts(E, g, TMAX, "mmgate.experts")


class _Rows:
    pass


tw = _Rows()
tw.w13_weight, tw.w13_weight_scale, tw.w2_weight, tw.w2_weight_scale = c.bank(exp)
tw._kernel_kwargs = dict(exp._kernel_kwargs)
sf6rows.attach(tw, sf6.encode(tw.w13_weight_scale), sf6.encode(tw.w2_weight_scale))
W4 = ((tw.w13_weight, tw.w13_weight_scale), (tw.w2_weight, tw.w2_weight_scale))
symm = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")
Y = torch.zeros(64, c.H, dtype=torch.bfloat16, device=dev)
FL = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
TM = torch.zeros(8, dtype=torch.int64, device=dev)              # [0] the clock, [1] t1, [2] the end stamp
SW = torch.zeros(12, dtype=torch.int64, device=dev)             # 4 words a stand-in: the predecessor, the stager, the held SM
SW0 = torch.tensor([1 << 62, 0, 0, 0] * 3, dtype=torch.int64, device=dev)
SCR = torch.ones(8, device=dev)
side = torch.cuda.Stream()
DOWN_SMEM, STAGE_SMEM, SEND_SMEM = 160 << 10, 96 << 10, 40 << 10


def stream():
    return torch.cuda.current_stream().cuda_stream


def prep(x, ids, w):
    T = x.shape[0]
    prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])


def mega(T):
    dg.fp8_fp4_mega_moe(Y[:T], W4[0], W4[1], symm, fast_math=True, **tw._kernel_kwargs)


def routing(T, nd):
    """x, ids [T, 16], w: nd distinct experts, expert i in row i mod T and (4 of 5) in one more row; the other picks cut."""
    pool = torch.randperm(E, device="cpu", generator=GC)[:nd].tolist()
    rows = [[] for _ in range(T)]
    for i, e in enumerate(pool):
        rows[i % T].append(e)
        if T > 1 and i % 5 != 4:
            o = (i + 1 + i // T) % T
            rows[o if o != i % T else (o + 1) % T].append(e)
    ids = torch.full((T, c.K), -1, dtype=torch.int64)
    for t, es in enumerate(rows):
        slot = torch.randperm(c.K, generator=GC)[:len(es)].tolist()
        for s, e in zip(slot, es):
            ids[t, s] = e
    ids = ids.to(dev)
    x, w = c.make_inputs(T, ids, g)
    return x, ids, w


GC = torch.Generator(device="cpu").manual_seed(int(os.environ.get("SEED", "0")) + 1)
RT = {(T, nd): [routing(T, nd) for _ in range(R)] for T in TS for nd in NDS}      # the same in every arm


def call(form, D, cur, other):
    """one call as the engine launches it (into the graph being captured)"""
    T = cur[0].shape[0]
    main = torch.cuda.current_stream()
    if COLD:
        FL.fill_(1)
    else:
        prep(*other)
        mega(T)
    prep(*cur)
    if COLD:
        ok(lib.wash(stream(), SCR.data_ptr()), "wash")
    ok(lib.mmgate_clock(stream(), TM.data_ptr(), LEAD), "clock")
    side.wait_stream(main)
    with torch.cuda.stream(side):                                # the RTX's request: one SM until t1 + D
        ok(lib.mmgate_hold(stream(), 1, 512, SEND_SMEM, 0, TM.data_ptr(), D * 1000, SW.data_ptr() + 64, 0), "the held SM")
    if form == "full":
        ok(lib.mmgate_hold(stream(), 152, 512, DOWN_SMEM, 0, TM.data_ptr(), 0, SW.data_ptr(), 1), "the predecessor")
    else:
        ok(lib.mmgate_hold(stream(), 112, 512, DOWN_SMEM, 0, TM.data_ptr(), -1000, SW.data_ptr(), 1), "the predecessor")
        ok(lib.mmgate_hold(stream(), 24, 256, STAGE_SMEM, 1, TM.data_ptr(), 0, SW.data_ptr() + 32, 1), "the stager")
    mega(T)
    ok(lib.mmgate_stamp(stream(), TM.data_ptr() + 16), "the end stamp")
    main.wait_stream(side)


def med(v):
    return statistics.median(v) if v else float("nan")


def split():
    """the stamped build's points of the last replay, us after t1"""
    s = STAMPS.view(160, NS)[:NSM].cpu()
    t1 = int(TM[1])
    at = {k: [(int(t) - t1) / 1e3 if t > 0 else None for t in s[:, k]] for k in c.STAMP_NAMES}
    v = {k: [x for x in xs if x is not None] for k, xs in at.items()}
    both = lambda a, b: [y - x for x, y in zip(at[a], at[b]) if x is not None and y is not None]   # noqa: E731
    return {"entry": med(v[0]), "last entry": max(v[0]), "set-up": med(both(0, 1)), "first claim": med(both(1, 4)),
            "second min": min(v[26]) if v[26] else float("nan"), "second": med(v[26]), "up-down": med(v[20]) - med(v[8]),
            "tail": max(v[13]) - max(v[11]), "combine": max(v[14]) - max(v[13]), "end": max(v[14])}


bits, late = {}, 0
for form in FORMS:
    for T in TS:
        for nd in NDS:
            cells, splits = {}, {}
            for D in DS:
                per, sp = [], []
                for r in range(R):
                    cur, oth = RT[(T, nd)][r], RT[(T, nd)][(r + 1) % R]
                    call(form, D, cur, oth)                      # the JIT (first use) and allocations before the capture
                    torch.cuda.synchronize()
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        call(form, D, cur, oth)
                    one = []
                    for i in range(REPS + 1):
                        SW.copy_(SW0)
                        Y.zero_()
                        if STAMPED:
                            STAMPS.zero_()
                        torch.cuda.synchronize()
                        gr.replay()
                        torch.cuda.synchronize()
                        if i == 0:
                            continue                             # (the first replay places the graph)
                        t = TM.tolist()
                        sw = SW.tolist()
                        # the stand-ins were in place well before t1, and ended when they should have
                        if (max(sw[1], sw[9]) > t[1] - 5000 or max(sw[2], sw[6]) - t[1] > 1500
                                or abs(sw[10] - t[1] - D * 1000) > 1500):
                            late += 1
                            continue
                        if STAMPED:
                            q = split()
                            sp.append(q)
                            one.append(q["end"])
                        else:
                            one.append((t[2] - t[1]) / 1e3)
                        bits.setdefault((T, nd, r), set()).add(
                            hashlib.sha256(Y[:T].view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16])
                    if one:
                        per.append(med(one))
                    del gr
                cells[D] = med(per)
                if sp:
                    splits[D] = {k: med([q[k] for q in sp]) for k in sp[0]}
            print(f"MMGATE {ARM} {KIND} {form} T={T} nd={nd}: " + " | ".join(f"D{D} {cells[D]:.2f}" for D in DS), flush=True)
            for D, q in splits.items():
                print(f"MMGATE SPLIT {ARM} {form} T={T} nd={nd} D={D}: entry {q['entry']:.2f} / {q['last entry']:.2f} | set-up "
                      f"{q['set-up']:.2f} | first claim {q['first claim']:.2f} | second task {q['second min']:.2f} / {q['second']:.2f}"
                      f" | first up -> first down {q['up-down']:.2f} | tail {q['tail']:.2f} | combine {q['combine']:.2f} | end "
                      f"{q['end']:.2f}", flush=True)
for (T, nd, r), v in sorted(bits.items()):
    print(f"MMGATE BITS {ARM} T={T} nd={nd} r={r} {next(iter(v)) if len(v) == 1 else 'DIFFER ' + ' '.join(sorted(v))}", flush=True)
total = len(FORMS) * len(TS) * len(NDS) * len(DS) * R * REPS
print(f"MMGATE done {ARM} {KIND}: {total - late} of {total} replays read ({late} left out: a stand-in was late)", flush=True)
