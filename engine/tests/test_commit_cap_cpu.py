"""CPU checks of K31_COMMIT_CAP (k31_engine/commitcap.py; docs/between-forwards.md item 1), no GPU:
  1. The rewrite: the capped kernel's source (commitcap.make_source of the image's _commit_kda_state_kernel) is the
     stock kernel's with the name, three parameters (NUM_LH, H0, NH) and the per-tile body inside the loop over pid_lh;
     the prologue and the body are the stock lines (the body re-indented by four spaces), nothing else changed.
  2. Triton's interpreter: the stock kernel on its full grid and the capped one on 1 / 5 / 12 programs per value block
     and request, on random states (3 layers, 4 heads, 128 x 128 FP32 pages, three requests: commit lengths 3, 0 and
     5, one with a null boundary), with and without the align mode and the lower bound: the states bit for bit. Then
     on half the heads (K31_COMMIT_HEADS): those heads' states are the stock kernel's, the others' are untouched.
  3. The same for the convolution states' compaction (K31_COMMIT_CONV_CAP), on every channel and on half the heads'.
  4. commitcap.patch on a stand-in module: the module's kernel names launch the capped kernels at the capped grids;
     K31_COMMIT_F32 leaves them alone.
  python3 tests/test_commit_cap_cpu.py      (in the image, no GPU)"""
import os
import re
import sys
import types

os.environ["TRITON_INTERPRET"] = "1"
os.environ["K31_COMMIT_CAP"] = "5"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import linecache  # noqa: E402

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from k31_engine import commitcap  # noqa: E402

SRC = "/usr/local/lib/python3.12/dist-packages/vllm/models/kimi_k3/nvidia/ops/recoverssm.py"
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


text = open(SRC).read()


def jit_source(name):
    i = text.index(f"@triton.jit\ndef {name}(")
    m = re.search(r"\n(?=@|def |class |[A-Za-z_])", text[i + 12:])   # the next top-level statement
    return text[i:i + 12 + m.start() + 1]


gate_src, stock_src = jit_source("_kda_gate"), jit_source(commitcap.STOCK_NAME)
capped_src = commitcap.make_source(stock_src)

# 1. the rewrite
p0, b0 = stock_src.split("    state_base_addr = tl.load(state_base_addrs_ptr + pid_l)\n")
p1, b1 = capped_src.split("    for pid_lh in range(tl.program_id(2), NUM_LH, tl.num_programs(2)):\n")
ids = ("    pid_lh = tl.program_id(2)\n    pid_l = pid_lh // NUM_HEADS\n    pid_h = pid_lh % NUM_HEADS\n")
ok = p1 == p0.replace(f"def {commitcap.STOCK_NAME}(", f"def {commitcap.CAPPED_NAME}(").replace(
    "    ALIGN_MODE: tl.constexpr,\n):\n",
    "    ALIGN_MODE: tl.constexpr,\n    NUM_LH,\n    H0: tl.constexpr,\n    NH: tl.constexpr,\n):\n").replace(ids, "")
body1 = b1.split("\n")
ok &= body1[0] == "        pid_l = pid_lh // NH" and body1[1] == "        pid_h = H0 + pid_lh % NH"
ok &= "\n".join(ln[4:] if ln else ln for ln in body1[2:]).rstrip("\n") == \
    ("    state_base_addr = tl.load(state_base_addrs_ptr + pid_l)\n" + b0).rstrip("\n")
check("the capped source = the stock kernel with the name, three parameters and the per-tile body in the loop", ok)


def load(name, src):
    fname = f"<test {name}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {"tl": tl, "triton": triton}
    exec(compile(gate_src, "<test gate>", "exec"), ns)          # noqa: S102
    linecache.cache["<test gate>"] = (len(gate_src), None, gate_src.splitlines(True), "<test gate>")
    exec(compile(src, fname, "exec"), ns)                         # noqa: S102
    return ns[name]


stock = load(commitcap.STOCK_NAME, stock_src)
capped = load(commitcap.CAPPED_NAME, capped_src)

# 2. the interpreter: the states bit for bit
g = torch.Generator().manual_seed(3)
L, H, V, K, Q, SLOTS = 3, 4, 128, 128, 5, 7
B = 3


def inputs():
    st = [torch.randn(SLOTS, H, V, K, generator=g) for _ in range(L)]
    cor = [torch.randn(B, H, Q, V, generator=g) for _ in range(L)]
    kg = [(torch.randn(B, H, Q, 2 * K, generator=g)).to(torch.bfloat16) for _ in range(L)]
    A_log = torch.randn(L, H, generator=g) * 0.3
    dt = torch.randn(L, H, K, generator=g) * 0.1
    return st, cor, kg, A_log, dt


def run(kern, grid, st, cor, kg, A_log, dt, align, lower, extra):
    st = [t.clone() for t in st]
    addr = lambda ts: torch.tensor([t.data_ptr() for t in ts], dtype=torch.int64)       # noqa: E731
    bstr = lambda ts: torch.tensor([t.stride(0) for t in ts], dtype=torch.int64)        # noqa: E731
    state_idx = torch.tensor([1, 3, 4], dtype=torch.int32)
    commit_lens = torch.tensor([3, 0, 5], dtype=torch.int32)
    final_idx = torch.tensor([2, 5, 6], dtype=torch.int32)
    boundary_idx = torch.tensor([3, 0, 0], dtype=torch.int32)      # request 2: the null boundary
    brl = torch.tensor([2, 0, 0], dtype=torch.int32)
    kern[grid](st[0], addr(st), bstr(st), cor[0], addr(cor), bstr(cor), kg[0], addr(kg), bstr(kg), A_log, dt,
               state_idx, commit_lens, final_idx, boundary_idx, brl, 0.7 if lower else 0.0, 0,
               st[0].stride(1), st[0].stride(2), st[0].stride(3), cor[0].stride(1), cor[0].stride(2), cor[0].stride(3),
               kg[0].stride(1), kg[0].stride(2), kg[0].stride(3), A_log.stride(0), A_log.stride(1), dt.stride(0),
               dt.stride(1), dt.stride(2), state_idx.stride(0), K=K, V=V, BK=K, BV=32, NUM_HEADS=H,
               USE_LOWER_BOUND=lower, ALIGN_MODE=align, **extra)
    return st


bad = []
cases = 0
for align in (False, True):
    for lower in (False, True):
        data = inputs()
        ref = run(stock, (V // 32, B, L * H), *data, align, lower, {})
        for P in (1, 5, 12):
            got = run(capped, (V // 32, B, P), *data, align, lower, {"NUM_LH": L * H, "H0": 0, "NH": H})
            cases += 1
            if not all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(ref, got)):
                bad.append((align, lower, P))
        changed = sum(int((a != b).sum()) for a, b in zip(ref, data[0]))
        for h0 in (0, 2):                               # half the heads: theirs as the stock's, the others' untouched
            got = run(capped, (V // 32, B, 5), *data, align, lower, {"NUM_LH": L * 2, "H0": h0, "NH": 2})
            own = [h for h in range(H) if h0 <= h < h0 + 2]
            oth = [h for h in range(H) if h not in own]
            cases += 1
            if not all(torch.equal(a[:, own].view(torch.int32), b[:, own].view(torch.int32)) and
                       torch.equal(b[:, oth].view(torch.int32), c[:, oth].view(torch.int32))
                       for a, b, c in zip(ref, got, data[0])):
                bad.append((align, lower, "heads", h0))
check(f"the capped kernel's states = the stock kernel's, bit for bit ({cases} runs: align on / off, lower bound on / "
      f"off, 1 / 5 / 12 programs; {L} layers x {H} heads, three requests)", not bad and changed > 0,
      f"({bad}; the commit changed {changed} values)")

# 3. the compaction
conv_src = jit_source(commitcap.CONV_STOCK)
conv_stock = load(commitcap.CONV_STOCK, conv_src)
conv_capped = load(commitcap.CONV_CAPPED, commitcap.make_conv_source(conv_src))
CH, HIST, TOK = 3 * 4 * 256, 3, 7                   # 4 heads of 256 channels here: one block of 256 per head


def run_conv(kern, grid, st, align, extra):
    st = [t.clone() for t in st]
    tens = lambda vs: torch.tensor(vs, dtype=torch.int64)                                # noqa: E731
    state_idx = torch.tensor([1, 3, 4], dtype=torch.int32)
    lens = torch.tensor([3, 0, 5], dtype=torch.int32)
    final = torch.tensor([1, 5, 6], dtype=torch.int32)              # request 0: in place
    boundary = torch.tensor([2, 0, 0], dtype=torch.int32)
    brl = torch.tensor([2, 0, 0], dtype=torch.int32)
    kern[grid](st[0], tens([t.data_ptr() for t in st]), tens([t.stride(0) for t in st]), tens([1] * L),
               tens([CH] * L), state_idx, lens, final, boundary, brl, 0, CH, HIST, 1, BLOCK_D=256, BLOCK_HISTORY=4,
               ALIGN_MODE=align, **extra)
    return st


bad, cases = [], 0
for align in (False, True):
    data = [torch.randn(SLOTS, TOK, CH, generator=g).to(torch.bfloat16) for _ in range(L)]
    ref = run_conv(conv_stock, (CH // 256, B, L), data, align, {})
    changed = sum(int((a != b).sum()) for a, b in zip(ref, data))
    if not changed:
        bad.append("nothing changed")
    for P in (1, 2):
        got = run_conv(conv_capped, (CH // 256, B, P), data, align, {"NUM_L": L, "OWN": 12, "SPAN": 12, "BASE": 0})
        cases += 1
        if not all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(ref, got)):
            bad.append((align, P))
    for h0 in (0, 2):                                   # heads h0, h0 + 1 of q's, k's and v's four
        got = run_conv(conv_capped, (6, B, 1), data, align, {"NUM_L": L, "OWN": 2, "SPAN": 4, "BASE": h0})
        own = [s_ * 1024 + h * 256 + c for s_ in range(3) for h in (h0, h0 + 1) for c in range(256)]
        oth = sorted(set(range(CH)) - set(own))
        cases += 1
        if not all(torch.equal(a[..., own].view(torch.int16), b[..., own].view(torch.int16)) and
                   torch.equal(b[..., oth].view(torch.int16), c[..., oth].view(torch.int16))
                   for a, b, c in zip(ref, got, data)):
            bad.append((align, "heads", h0))
check(f"the capped compaction's states = the stock one's, bit for bit ({cases} runs: align on / off, 1 / 2 programs per "
      f"channel block, half the heads)", not bad, str(bad))

# 4. the patch on a stand-in module
Ctx = type("KDARecoverSSMCommitContext", (), {"commit": lambda self, *a, **kw: None})
mod = types.SimpleNamespace(**{commitcap.STOCK_NAME: stock, commitcap.CONV_STOCK: conv_stock, "_kda_gate": None,
                               "tl": tl, "triton": triton, "KDARecoverSSMCommitContext": Ctx})
calls = []


class _Fake:
    def __init__(self, name):
        self.name = name

    def __getitem__(self, grid):
        return lambda *a, **kw: calls.append((self.name, grid, {k: kw[k] for k in
                                              ("NUM_LH", "H0", "NH", "NUM_L", "OWN", "SPAN", "BASE") if k in kw}))


commitcap._S["kernel"], commitcap._S["conv"] = _Fake("commit"), _Fake("conv")
commitcap.patch(mod)
getattr(mod, commitcap.STOCK_NAME)[(4, 1, 6624)](1, 2, K=128, NUM_HEADS=96)
getattr(mod, commitcap.CONV_STOCK)[(144, 1, 69)](1, 2, BLOCK_D=256)
ok = calls == [("commit", (4, 1, 5), {"NUM_LH": 6624, "H0": 0, "NH": 96}),
               ("conv", (144, 1, 1), {"NUM_L": 69, "OWN": 144, "SPAN": 144, "BASE": 0})] and getattr(mod, "_k31_cc", False)
check("patch: the module's kernels launch the capped ones on (4, 1, 5) and (144, 1, 1)", ok, f"({calls})")
calls.clear()
kh = types.ModuleType("k31_engine.kdaheads")             # K31_LS_KDA_HEADS=1 with a live lockstep, station 1
kh.NH, kh.lockstep_live = 48, lambda: types.SimpleNamespace(me=1)
sys.modules["k31_engine.kdaheads"] = kh
import k31_engine  # noqa: E402
k31_engine.kdaheads = kh
os.environ["K31_LS_KDA_HEADS"] = "1"
getattr(mod, commitcap.STOCK_NAME)[(4, 1, 6624)](1, 2, K=128, NUM_HEADS=96)
getattr(mod, commitcap.CONV_STOCK)[(144, 1, 69)](1, 2, BLOCK_D=256)
ok = calls == [("commit", (4, 1, 5), {"NUM_LH": 3312, "H0": 48, "NH": 48}),
               ("conv", (72, 1, 1), {"NUM_L": 69, "OWN": 24, "SPAN": 48, "BASE": 24})]
check("patch: by heads, station B's 48 heads: 3,312 tiles, 72 channel blocks", ok, f"({calls})")
del os.environ["K31_LS_KDA_HEADS"]
os.environ["K31_COMMIT_F32"] = "1"
mod2 = types.SimpleNamespace(**{commitcap.STOCK_NAME: stock})
commitcap.patch(mod2)
check("patch: with K31_COMMIT_F32 untouched", getattr(mod2, commitcap.STOCK_NAME) is stock)
print(f"COMMIT CAP CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
