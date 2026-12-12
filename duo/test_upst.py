"""The staged up-projection (upst.cu, k_up_staged) against the served chain, one GPU, the peer simulated by writes to
the landing slots:
  values   y = bf16(bf16(S_own + S_peer) + up(rms_norm(bf16(C_own + C_peer)))) as the served chain computes it (vLLM's
           rms_norm, then the int8 GEMV adding into the shared output in its epilogue: w8i.I8W.addto): equal up to the
           order of the sums (the kernel's k split differs)
  repeats  20 runs give the same bits (the lockstep runs it on both stations)
  pdl      (v3, v3i) a programmatic dependent behind k_up_rows (an int8 GEMV on y from a graph) sees y whole
  timing   (a) the markers already set: launch -> done; (b) the markers written 300 us after the launch (an 8-byte copy
           on another stream, as the NIC would land them): the weights staged by then, X2's marker seen -> the last
           block done (the exposed tail); against the served chain's rms_norm + GEMV with its add, from a CUDA graph
   python3 -I test_upst.py LIB [T] [v2|v3]  (/engine on sys.path for w8i)                 ("UPST: ALL PASS")"""
import ctypes
import statistics as S
import sys
import time

sys.path.insert(0, "/engine")
import os  # noqa: E402

os.environ.setdefault("EXL3_I8_PDL", "1")         # the engine's int8 GEMVs launch as programmatic dependents (K31_I8_PDL)
import torch  # noqa: E402

from k31_engine import w8i  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402

LIB = sys.argv[1]
T = int(sys.argv[2]) if len(sys.argv) > 2 else 5
N, K, EPS = 7168, 3584, 1e-5
dev = torch.device("cuda")
lib = ctypes.CDLL(LIB)
V, I32, U64, F32, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_float, ctypes.c_longlong
lib.duo_up_staged.restype = ctypes.c_int
lib.duo_up_staged.argtypes = [V, V, V, V, V, V, V, V, F32, I32, I32, I32, U64, V, V, V, V, I64, V, I32, V, V, V, U64]
lib.duo_up_smem.restype = ctypes.c_size_t
lib.duo_up_smem.argtypes = [I32, I32, I32]
SMS = torch.cuda.get_device_properties(0).multi_processor_count
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


g = torch.Generator(device=dev).manual_seed(21)
Wb = (torch.randn((N, K), generator=g, device=dev) * K ** -0.5).to(torch.bfloat16)
iw = w8i.I8W(Wb)
check(f"w8i packing: spw {iw.spw} (the kernel takes 4)", iw.spw == 4)
c_own = (torch.randn((T, K), generator=g, device=dev) * 0.7).to(torch.bfloat16)
c_pv = (torch.randn((T, K), generator=g, device=dev) * 0.7).to(torch.bfloat16)
s_own = (torch.randn((T, N), generator=g, device=dev) * 0.3).to(torch.bfloat16)
s_pv = (torch.randn((T, N), generator=g, device=dev) * 0.3).to(torch.bfloat16)
gw = (1 + 0.1 * torch.randn((K,), generator=g, device=dev)).to(torch.bfloat16)
# landing slots: payload, then a 16-byte marker {seq, chunk, magic}
slot_c = torch.zeros(T * K * 2 + 32, dtype=torch.uint8, device=dev)
slot_s = torch.zeros(T * N * 2 + 32, dtype=torch.uint8, device=dev)
slot_c[:T * K * 2].view(torch.bfloat16).view(T, K).copy_(c_pv)
slot_s[:T * N * 2].view(torch.bfloat16).view(T, N).copy_(s_pv)
V3 = len(sys.argv) > 3 and sys.argv[3] in ("v3", "v3i")    # v3i: the identity form (the norm's scale at the end)
MO = 24 if V3 else 0                                               # v3 reads duok's exchange trailer: seq at +24
mk_c = slot_c[T * K * 2 + MO:T * K * 2 + MO + 8].view(torch.int64)
mk_s = slot_s[T * N * 2 + MO:T * N * 2 + MO + 8].view(torch.int64)
groups = N // 64
part = torch.zeros(groups * 4 * 512, dtype=torch.float32, device=dev)
cnt = torch.zeros(groups, dtype=torch.int32, device=dev)
stamps = torch.zeros(8, dtype=torch.int64, device=dev)
bst = torch.zeros((160, 4), dtype=torch.int64, device=dev)          # v3: per block x / mma / Xs / end
status = torch.zeros(4, dtype=torch.int32, device=dev)
y = torch.empty((T, N), dtype=torch.bfloat16, device=dev)

# the served chain
s = (c_own.float() + c_pv.float()).to(torch.bfloat16)
x = torch.empty_like(s)
ops.rms_norm(x, s, gw, EPS)
y_ref = (s_own.float() + s_pv.float()).to(torch.bfloat16)
assert iw.addto(x, y_ref)

seq = [0]


NB = (-1 if sys.argv[3] == "v3i" else 0) if V3 else SMS          # 0: v3 (rows per block); -1: v3i; SMS: v2


def launch(st, seq_, timeout_ns=200_000_000):
    r = lib.duo_up_staged(st.cuda_stream, iw.q.data_ptr(), iw.s.data_ptr(), c_own.data_ptr(), slot_c.data_ptr(),
                          s_own.data_ptr(), slot_s.data_ptr(), gw.data_ptr(), EPS, T, N, K, seq_, y.data_ptr(),
                          part.data_ptr(), cnt.data_ptr(), stamps.data_ptr(), timeout_ns, status.data_ptr(), NB,
                          bst.data_ptr() if NB <= 0 else None, None, None, 0)
    assert r == 0, f"duo_up_staged: {r}"


print(f"T {T}, N {N}, K {K}: W {iw.q.numel() / 2**20:.1f} MiB int8; " + (f"v3{'i' if NB < 0 else ''}: "
      f"{(N // 16 + 2) // 3} blocks of 48 rows" if NB <= 0 else f"v2: {SMS} blocks, {lib.duo_up_smem(N, K, SMS) / 1024:.1f} KiB of shared memory each"),
      flush=True)
st = torch.cuda.current_stream()
seq[0] += 1
mk_c.fill_(seq[0])
mk_s.fill_(seq[0])
launch(st, seq[0])
torch.cuda.synchronize()
d = (y.float() - y_ref.float()).abs()
ulp = d / y_ref.float().abs().clamp_min(1e-3) * 128
rel = (d.norm() / y_ref.float().norm()).item()
same = (y == y_ref).float().mean().item()
check(f"values against the served chain: {100 * same:.1f}% bit-equal, max {ulp.max().item():.1f} BF16 steps, "
      f"rel. {rel:.1e}; no timeouts ({int(status[0])})", rel < 2e-3 and int(status[0]) == 0)
first = y.clone()
diff = 0
for _ in range(20):
    seq[0] += 1
    mk_c.fill_(seq[0])
    mk_s.fill_(seq[0])
    launch(st, seq[0])
    torch.cuda.synchronize()
    diff += not torch.equal(y, first)
check(f"20 more runs: {20 - diff} bit-identical to the first; counters back to 0 ({int(cnt.abs().sum())})",
      diff == 0 and int(cnt.abs().sum()) == 0)

# the trigger: k_up_rows launches its programmatic dependents after its mma loop (7fddc97), so a dependent launched
# with PDL that reads y must still see y whole (its griddepcontrol.wait). The engine's dependent is the next
# attention's AttnRes; here an int8 GEMV on y (EXL3_I8_PDL=1) in a graph right behind k_up_rows, replayed, against the
# same GEMV run after a synchronize
if V3:
    W2 = (torch.randn((N, N), generator=g, device=dev) * N ** -0.5).to(torch.bfloat16)
    iw2 = w8i.I8W(W2)
    z = torch.zeros((T, N), dtype=torch.bfloat16, device=dev)
    seq[0] += 1
    mk_c.fill_(seq[0])
    mk_s.fill_(seq[0])
    launch(st, seq[0])
    torch.cuda.synchronize()
    y_eager = y.clone()
    z_ref = torch.zeros_like(z)
    assert iw2.addto(y, z_ref)
    torch.cuda.synchronize()
    gpd = torch.cuda.CUDAGraph()
    gst = torch.cuda.Stream()
    sq = seq[0]
    with torch.cuda.stream(gst):
        z.zero_()
        launch(gst, sq)
        assert iw2.addto(y, z)
    torch.cuda.synchronize()
    with torch.cuda.graph(gpd, stream=gst):
        z.zero_()                                  # (before k_up_rows: k_up_rows -> GEMV stay adjacent for PDL)
        launch(gst, sq)
        iw2.addto(y, z)
    bad_y = bad_z = 0
    for _ in range(50):
        y.zero_()
        torch.cuda.synchronize()
        gpd.replay()
        torch.cuda.synchronize()
        bad_y += not torch.equal(y, y_eager)
        bad_z += not torch.equal(z, z_ref)
    check(f"a PDL dependent behind k_up_rows (int8 GEMV on y, EXL3_I8_PDL=1, from a graph, 50 replays): y as eager in "
          f"{50 - bad_y}, the GEMV's output as after a synchronize in {50 - bad_z}; no timeouts ({int(status[0])})",
          bad_y == 0 and bad_z == 0 and int(status[0]) == 0)

# timing (a): markers set before the launch
ta, stage_a, mma_a, xs_a = [], [], [], []
for _ in range(200):
    seq[0] += 1
    mk_c.fill_(seq[0])
    mk_s.fill_(seq[0])
    stamps.zero_()
    launch(st, seq[0])
    torch.cuda.synchronize()
    s_ = stamps.tolist()
    ta.append((s_[4] - s_[0]) / 1e3)
    stage_a.append((s_[1] - s_[0]) / 1e3)
    mma_a.append((s_[5] - s_[0]) / 1e3)
    xs_a.append((s_[6] - s_[0]) / 1e3)
# timing (b): markers land 300 us after the launch (8-byte copies on another stream, from pinned memory)
s2 = torch.cuda.Stream()
src = torch.zeros(1, dtype=torch.int64, pin_memory=True)
tail, staged_by, seen_after = [], [], []
ph_x, ph_m, ph_e, ph_last = [], [], [], []
for _ in range(200):
    seq[0] += 1
    stamps.zero_()
    torch.cuda.synchronize()
    launch(st, seq[0])
    time.sleep(0.0003)
    src[0] = seq[0]
    with torch.cuda.stream(s2):
        mk_s.copy_(src, non_blocking=True)
        mk_c.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    s_ = stamps.tolist()
    tail.append((s_[4] - s_[2]) / 1e3)
    staged_by.append((s_[1] - s_[0]) / 1e3)
    if NB <= 0:                                                    # per block, after X2's marker (block 0's view)
        b_ = bst[:(N // 16 + 2) // 3].tolist()
        ph_x.append(S.median((r[0] - s_[2]) / 1e3 for r in b_))
        ph_m.append(S.median((r[1] - r[0]) / 1e3 for r in b_))
        ph_e.append(S.median((r[3] - r[2]) / 1e3 for r in b_))
        ph_last.append(max((r[3] - s_[2]) / 1e3 for r in b_))
check(f"no timeouts in the timing runs ({int(status[0])})", int(status[0]) == 0)


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


print(f"      (a) markers set: launch -> done p50 {S.median(ta):.2f} / p90 {q(ta, .9):.2f} us "
      f"(weights staged and x written in all blocks by {S.median(stage_a):.2f}, mma loops done by "
      f"{S.median(mma_a):.2f}, Xs waited by {S.median(xs_a):.2f})", flush=True)
print(f"      (b) markers late: X2's marker seen -> done (the exposed tail) p50 {S.median(tail):.2f} / p90 "
      f"{q(tail, .9):.2f} us (weights staged {S.median(staged_by):.2f} us after the launch)", flush=True)
if ph_x:
    print(f"      v3 per block (medians): marker -> x ready {S.median(ph_x):.2f} us, mma {S.median(ph_m):.2f}, epilogue "
          f"{S.median(ph_e):.2f}; marker -> the last block's end {S.median(ph_last):.2f}", flush=True)
# the served chain from a graph: rms_norm + GEMV with its add
yb = y_ref.clone()
gs = torch.cuda.Stream()
with torch.cuda.stream(gs):
    ops.rms_norm(x, s, gw, EPS)
    iw.addto(x, yb)
torch.cuda.synchronize()
gr = torch.cuda.CUDAGraph()
with torch.cuda.graph(gr, stream=gs):
    for _ in range(10):
        ops.rms_norm(x, s, gw, EPS)
        iw.addto(x, yb)
for _ in range(3):
    gr.replay()
torch.cuda.synchronize()
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
e0.record()
for _ in range(20):
    gr.replay()
e1.record()
torch.cuda.synchronize()
print(f"      the served chain (rms_norm + int8 GEMV with its add), from a graph: "
      f"{e0.elapsed_time(e1) * 1000 / 200:.2f} us per layer", flush=True)
check(f"the exposed tail p50 {S.median(tail):.2f} us within 3.5 us", S.median(tail) <= 3.5)
print("UPST: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
