"""MM-D (docs/mmd-design.md: MegaMoE's decode build, overlay/megamoe_k31_mmd) on the GB300, in k_test.py's form: one
bank through vLLM's DeepGemmMegaMoEExperts, its coded twin attached with k31_engine/sf6rows.attach (the control block,
the layer's clone table and the K31X block with MM-D's part; K31_MM_D=1).
  0. The JIT compiles the MM-D build (k31x.header_check with the MM-D marker on the include tree it was pointed at).
  1. The call with the MM-D flag and its task table (k31_engine/mmdtab.build from the call's ids and weights, as
     unitk writes it) against the call without the block (K2's code in the same build), bit for bit: T = 1, 2, 5, 8,
     16 (MM-D's range) and 17, 64 (past it: the table is not read); routing over few and many rows, cut picks, a token
     with every pick cut, no pick at all; coded scales (the bank is coded). Then the call without the flag again (the
     block present, MM-D off) and a call whose table is all zeros past its rows (stale entries are never read). Each MM-D
     call runs twice: with the prebuilt maps' key cleared (per-CTA clones; CTA 0 builds the maps and the key), then
     with the key the first call wrote (the prebuilt maps), both bit for bit; the first must leave the table spent
     (fresh 0: MM-D ran), and a call with a spent table runs K2's code.
  2. Times (CUDA-graph replays, k31_fork_common.timeit): the call at T = 1, 5, 8, 16 without the block and with MM-D,
     each call after the table's fresh word is set (both arms), as unitk's write sets it.
No host rows here (num_host_rows 0): the host lane's pool blocks are checked on the CPU (tests/test_mm_d_cpu.py) and in
a served run.
env: E (128), TMAX (64), TIMING (1); k31_fork_common's MODE (fork), FORK (/overlay = the MM-D build), FORK_VIA (copy).
Run by tests/fork/run_k.sh with OVERLAY=overlay/megamoe_k31_mmd SCRIPT=mmd_test.py. Exit 0 and "MMD TEST: PASS".
With DEFINES=DRP_MMD_CHECK=1 (run_k.sh's ENVS) SM 0 also checks every call's table against its index half in the
kernel and traps on a difference (TIMING=0 for that run: the check costs time).
"""
import os
import sys

os.environ["K31_MM_D"] = "1"               # sf6rows.attach makes room for the K31X block with MM-D's part and sets MMD
os.environ.setdefault("EXL3_I8_PDL", "1")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_fork_common as c  # noqa: E402

ENGINE = os.environ.get("ENGINE", "/engine")
sys.path.insert(0, ENGINE)
from k31_engine import k31x, mmdtab, sf6, sf6rows  # noqa: E402

E = int(os.environ.get("E", "128"))
TMAX = int(os.environ.get("TMAX", "64"))
TIMING = os.environ.get("TIMING", "1") == "1"
dev = c.dev
g = torch.Generator(device=dev).manual_seed(17)
assert os.environ.get("MODE", "fork") == "fork" and os.environ.get("FORK_VIA", "copy") == "copy", \
    "the MM-D build is laid over a copy of the include tree (MODE=fork FORK_VIA=copy)"
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


dg, desc = c.import_dg()
print(f"device {torch.cuda.get_device_name(0)}; headers: {desc}; nvidia-smi before: {c.smi()}", flush=True)
try:
    hdr = k31x.header_check("/tmp/k31-fork-root/include/deep_gemm", mark=k31x.MMD_MARK)
    check("the JIT compiles the MM-D build of the fork's headers", True, f"({hdr})")
except RuntimeError as e:
    check("the JIT compiles the MM-D build of the fork's headers", False, str(e))
    print("MMD TEST: FAIL ['headers']", flush=True)
    sys.exit(1)
group = c.init_group(29617)
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

exp = c.make_experts(E, g, TMAX, "mmd.experts", scale_lo=120, scale_hi=123)
b4 = c.bank(exp)
symm = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")


class Rows:
    pass


tw = Rows()
tw.w13_weight, tw.w13_weight_scale, tw.w2_weight, tw.w2_weight_scale = b4
tw._kernel_kwargs = dict(exp._kernel_kwargs)
sf6rows.attach(tw, sf6.encode(b4[1]), sf6.encode(b4[3]))
buf, tbl = tw._k31_sf6_ctl
assert int(buf[11].item()) & k31x.CTL_BIT, "sf6rows.attach did not announce the K31X block"
assert int(buf[1].item()) == 0, "this harness has no host rows"
table = k31x.table(tbl)
key = tbl[k31x.OFFSET + mmdtab.PART_OFFSET:k31x.OFFSET + mmdtab.PART_OFFSET + 48]   # P3: the prebuilt maps' key
seq = [0]


def put_table(ids, w):
    """The call's task table, as unitk writes it (the same rows and weights as the index half)."""
    T = ids.shape[0]
    seq[0] += 1
    if T <= mmdtab.MAX_TOKENS:
        table.copy_(mmdtab.build(ids, w.float(), 0, seq=seq[0]).to(dev))


def fresh(v=1):
    table[mmdtab.FRESH_OFF:mmdtab.FRESH_OFF + 4].view(torch.int32).fill_(v)


def consumed():
    return int(table[mmdtab.FRESH_OFF:mmdtab.FRESH_OFF + 4].view(torch.int32).item()) == 0


def call(x, ids, w, T, y=None):
    prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])
    if y is None:
        y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
    dg.fp8_fp4_mega_moe(y, (tw.w13_weight, tw.w13_weight_scale), (tw.w2_weight, tw.w2_weight_scale), symm,
                        fast_math=True, **tw._kernel_kwargs)
    return y


def inputs(T, ids):
    w_raw = torch.softmax(torch.randn(T, c.K, device=dev, generator=g), -1).float()
    x = torch.randn(T, c.H, dtype=torch.bfloat16, device=dev, generator=g)
    return x, torch.where(ids >= 0, w_raw, torch.zeros_like(w_raw))


# ------------------------------------------------------------------------------------------------ 1. bits
def t_bits():
    cases = []
    for T in (1, 2, 5, 8, 16, 17, 64):
        cases.append((T, c.make_ids(T, E, min(E, max(16, 8 * T)), 16, g, "cyc"), "16 picks over few rows"))
        cases.append((T, c.make_ids(T, E, min(E, 16 * T), 11, g, "rnd"), "random, 5 picks cut"))
        if T >= 4:
            cases.append((T, c.make_ids(T, E, min(E, 8 * T), 16, g, "cutrow"), "a token with every pick cut"))
    cases.append((5, c.make_ids(5, E, 0, 0, g), "no pick at all"))
    bad = {}
    for T, ids, what in cases:
        x, w = inputs(T, ids)
        buf[11] &= ~k31x.CTL_BIT
        y0 = call(x, ids, w, T)
        buf[11] |= k31x.CTL_BIT
        k31x.write(tbl, k31x.MMD)
        put_table(ids, w)
        key.zero_()                                   # P3: per-CTA clones this call, CTA 0 builds the prebuilt maps
        y = call(x, ids, w, T)
        torch.cuda.synchronize()
        if not c.same(y, y0):
            bad.setdefault("MM-D", []).append((T, what, int((y != y0).sum())))
        if T <= mmdtab.MAX_TOKENS and not consumed():   # MM-D ran: its SM 0 marked the table spent
            bad.setdefault("MM-D ran", []).append((T, what))
        fresh()
        built = T > mmdtab.MAX_TOKENS or int(key.view(torch.int64)[5].item()) in (1, 2)
        y3 = call(x, ids, w, T)                       # the prebuilt maps (the key is this call's now)
        torch.cuda.synchronize()
        if not c.same(y3, y0) or not built:
            bad.setdefault("MM-D prebuilt maps", []).append((T, what, int((y3 != y0).sum()), built))
        if T <= mmdtab.MAX_TOKENS:                    # stale entries past n: the kernel reads entries < n only
            n = int(table[0:4].view(torch.int32).item())
            table[mmdtab.RM_OFF + 4 * n:mmdtab.SLOTS_OFF].fill_(0xA5)
            table[mmdtab.SLOTS_OFF + 8 * n:mmdtab.W_OFF].fill_(0xA5)
            table[mmdtab.W_OFF + 64 * n:].fill_(0xA5)
            fresh()
            y2 = call(x, ids, w, T)
            torch.cuda.synchronize()
            if not c.same(y2, y0):
                bad.setdefault("stale entries", []).append((T, what, int((y2 != y0).sum())))
        fresh(0)                                      # a spent table: K2's code, though the flag is set
        y4 = call(x, ids, w, T)
        torch.cuda.synchronize()
        if not c.same(y4, y0):
            bad.setdefault("spent table", []).append((T, what, int((y4 != y0).sum())))
        k31x.write(tbl, 0)
        y1 = call(x, ids, w, T)                       # the block with no flag: K2's code
        torch.cuda.synchronize()
        if not c.same(y1, y0):
            bad.setdefault("no flag", []).append((T, what, int((y1 != y0).sum())))
    for name in ("MM-D", "MM-D ran", "MM-D prebuilt maps", "stale entries", "spent table", "no flag"):
        check(f"{name}: the call == the call without the block (K2's code), bit for bit ({len(cases)} calls)",
              name not in bad, f"differ: {bad.get(name, [])[:4]}")


# ------------------------------------------------------------------------------------------------ 2. times
def t_time():
    for T, nd, valid in ((5, 5, 2), (5, 10, 3), (5, 16, 4), (1, 12, 12), (5, 60, 16), (16, 192, 16)):   # (a lockstep
        ids = c.make_ids(T, E, min(E, nd), valid, g, "rnd")    # station's decode call: 5 rows, about 10 distinct experts)
        x, w = inputs(T, ids)
        y = torch.empty(T, c.H, dtype=torch.bfloat16, device=dev)
        res = []
        for on, name in ((False, "K2"), (True, "MM-D")):
            if on:
                buf[11] |= k31x.CTL_BIT
                k31x.write(tbl, k31x.MMD)
                put_table(ids, w)
            else:
                buf[11] &= ~k31x.CTL_BIT
            # every call marks the table fresh first, as unitk's write does (MM-D's SM 0 spends it at the call's end:
            # without this only the first replayed call would run MM-D and the rest K2's code); K2's arm the same
            mn, md = c.timeit(lambda: (fresh(), call(x, ids, w, T, y)))
            res.append(f"{name} {mn:.1f}/{md:.1f}")
        n = len(set(ids[ids >= 0].tolist()))
        print(f"MMD time T={T}, {n} rows (us, min/median per call): " + ", ".join(res), flush=True)
    buf[11] |= k31x.CTL_BIT
    k31x.write(tbl, 0)


t_bits()
if TIMING:
    t_time()
print(f"nvidia-smi after: {c.smi()}", flush=True)
print(f"MMD TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}", flush=True)
sys.exit(1 if fails else 0)
