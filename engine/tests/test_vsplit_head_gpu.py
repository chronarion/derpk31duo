"""K31_LS_VSPLIT's one condition (docs/between-lockstep.md 2.4), on one GB300: the verify head computed by vocabulary
halves gives every logit the bits the full head gives it. The served head is vLLM's UnquantizedEmbeddingMethod.apply,
i.e. F.linear(h, W) with W the BF16 [163840, 7168] LM head (cuBLAS; no low-latency table entry at TP1). Random weights
and rows of the real shape: cuBLAS picks its kernel by shape and type, not by values, and a different tiling or split
changes the low bits of nearly every one of the 7,168-term sums, so random values show any difference.
  full      F.linear(h, W) [T, 163840], twice (the reference must repeat bit for bit)
  half      F.linear(h, W[lo:hi]) for both halves (lo 0 and 81,920): each against the full logits' columns
  out       torch.mm(h, W[lo:hi].t(), out=...) into a contiguous [T, 81920] buffer (a send slot)
  strided   the same into the full-width buffer's columns (row stride 163,840)
  chunk     F.linear by column chunks of 40,960 and 20,480 (a pipelined send's form)
for T 1-40 (40: 8 requests x 5 rows). The kernels cuBLAS ran (torch's profiler) at T 1, 5, 8, 20 and 40, and the
times of full / half / chunk at T 5, 20 and 40 (CUDA events, median of 20).
  python3 -I tests/test_vsplit_head_gpu.py        ("VSPLIT HEAD: ALL PASS" / "VSPLIT HEAD: FAIL ...")"""
import statistics
import sys
import time

import torch
import torch.nn.functional as F

V, K, H2 = 163840, 7168, 81920
TS = list(range(1, 41))
dev = torch.device("cuda")
torch.manual_seed(31)
t0 = time.time()
W = (torch.randn(V, K, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
hs = {T: torch.randn(T, K, device=dev, dtype=torch.float32).to(torch.bfloat16) for T in TS}
fails = []


def bits(x):
    return x.contiguous().view(torch.int16)


def same(a, b):
    return bool(torch.equal(bits(a), bits(b)))


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


bad = {k: [] for k in ("repeat", "half", "out", "strided", "chunk40960", "chunk20480")}
slot = torch.empty(40 * H2, device=dev, dtype=torch.bfloat16)
wide = torch.empty(40, V, device=dev, dtype=torch.bfloat16)
for T in TS:
    h = hs[T]
    ref = F.linear(h, W)
    if not same(ref, F.linear(h, W)):
        bad["repeat"].append(T)
    for lo in (0, H2):
        hi = lo + H2
        if not same(F.linear(h, W[lo:hi]), ref[:, lo:hi]):
            bad["half"].append((T, lo))
        o = slot[:T * H2].view(T, H2)
        torch.mm(h, W[lo:hi].t(), out=o)
        if not same(o, ref[:, lo:hi]):
            bad["out"].append((T, lo))
        wide.zero_()
        torch.mm(h, W[lo:hi].t(), out=wide[:T, lo:hi])
        if not same(wide[:T, lo:hi], ref[:, lo:hi]):
            bad["strided"].append((T, lo))
    for cw in (40960, 20480):
        parts = [F.linear(h, W[c:c + cw]) for c in range(0, V, cw)]
        if not same(torch.cat(parts, dim=1), ref):
            bad[f"chunk{cw}"].append(T)
torch.cuda.synchronize()
print(f"(weights and {len(TS)} row counts in {time.time() - t0:.1f} s)", flush=True)
check("full: F.linear repeats bit for bit at every T", not bad["repeat"], f"failed T {bad['repeat']}")
check("half: F.linear(h, W[lo:hi]) = the full logits' columns, both halves, T 1-40", not bad["half"],
      f"failed (T, lo) {bad['half'][:12]}")
check("out: torch.mm into a contiguous [T, 81920] buffer = the full logits' columns", not bad["out"],
      f"failed (T, lo) {bad['out'][:12]}")
check("strided: torch.mm into the full-width buffer's columns = the full logits' columns", not bad["strided"],
      f"failed (T, lo) {bad['strided'][:12]}")
for cw in (40960, 20480):
    check(f"chunk {cw}: F.linear by column chunks = the full logits", not bad[f"chunk{cw}"],
          f"failed T {bad[f'chunk{cw}']}")

# the kernels cuBLAS ran per shape
try:
    from torch.profiler import ProfilerActivity, profile
    names = {}
    for T in (1, 5, 8, 20, 40):
        h = hs[T]
        for what, fn in (("full", lambda: F.linear(h, W)), ("half", lambda: F.linear(h, W[H2:])),
                         ("chunk40960", lambda: F.linear(h, W[:40960])),
                         ("chunk20480", lambda: F.linear(h, W[:20480]))):
            fn()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                fn()
                torch.cuda.synchronize()
            ks = sorted({e.name for e in prof.events() if e.device_type.name == "CUDA"} - {""})
            names[(T, what)] = ks
    for T in (1, 5, 8, 20, 40):
        for what in ("full", "half", "chunk40960", "chunk20480"):
            print(f"  kernels T {T:2d} {what:10s} {'; '.join(names[(T, what)])}", flush=True)
except Exception as ex:                                   # (diagnostics only)
    print(f"  (kernel names not available: {ex})", flush=True)

# times
for T in (5, 20, 40):
    h = hs[T]
    row = []
    for what, fn in (("full", lambda: F.linear(h, W)), ("half", lambda: F.linear(h, W[H2:])),
                     ("chunk40960 x2", lambda: (F.linear(h, W[H2:H2 + 40960]), F.linear(h, W[H2 + 40960:])))):
        for _ in range(3):
            fn()
        ts = []
        for _ in range(20):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        row.append(f"{what} {statistics.median(ts):.1f} us")
    print(f"  time T {T:2d}: " + ", ".join(row), flush=True)

print("VSPLIT HEAD: " + ("ALL PASS" if not fails else f"FAIL {fails}"), flush=True)
sys.exit(1 if fails else 0)
