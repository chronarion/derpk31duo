"""K31_LS_MANY_HALF's kernels on one GB300 (docs/many-rows.md, "The shared experts by halves above 8 rows"): a station's
shared expert of a decode batch of 9 - 24 rows (shhalf.HalfMany: duo/shi8.cu's gate/up with SiTU and down, two or three
tiles of 8 rows), random weights quantized as the engine does:
  ref      S_e against float32 arithmetic on the same int8 weights, T = 9 / 16 / 17 / 24, every kernel shape
  tiles    rows 8 t .. 8 t + 7 of a call of T rows = a call of those 8 rows alone (HalfI8 at the same shapes), bit for bit
  repeat   50 runs of each station's half at T: the same bits
  time     CUDA-graph replays, medians: the half (gate/up + down) at 16 and 24 rows by kernel shape, against both shared
           experts on the int8 GEMV (dense_i8_rows: gate/up, SiTU, down) as served today
   python3 -I tests/test_shared_many_gpu.py      (mounts: /engine, /duo = build/duo)   ("SHMANY: ALL PASS")"""
import os
import statistics
import sys
import types

sys.path.insert(0, "/engine")
os.environ["K31_SHARED_I8"] = "1"
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
os.environ.setdefault("K31_DUO_SHI8", "/duo/libshi8.so")
import torch  # noqa: E402

from k31_engine import shhalf, w8i  # noqa: E402
import vllm._custom_ops  # noqa: E402,F401  (torch.ops._C)

dev = torch.device("cuda")
gen = torch.Generator(device=dev).manual_seed(7)
U, I, H = shhalf.U, shhalf.I_UNITS, 7168
BETA, LBETA = 4.0, 25.0
ROWS = [int(v) for v in os.environ.get("ROWS", "9,16,17,24").split(",")]
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def randw(n, k):
    return (torch.randn((n, k), generator=gen, device=dev) * k ** -0.5).to(torch.bfloat16)


wgu, wd = randw(2 * I, H), randw(H, I)
gu_i8, d_i8 = w8i.I8W(wgu), w8i.I8W(wd)
mlp = types.SimpleNamespace(gate_up_proj=types.SimpleNamespace(_k31_i8=(gu_i8, 2 * I)),
                            down_proj=types.SimpleNamespace(_k31_i8=(d_i8, H)),
                            act_fn=types.SimpleNamespace(beta=BETA, linear_beta=LBETA))
many = [shhalf.HalfMany(mlp, 0), shhalf.HalfMany(mlp, 1)]
eight = [shhalf.HalfI8(mlp, 0), shhalf.HalfI8(mlp, 1)]
h = (torch.randn((24, H), generator=gen, device=dev) * (1 + 0.3 * torch.randn((24, 1), generator=gen, device=dev))).to(torch.bfloat16)


def situ32(g, u):
    return BETA * torch.tanh(g / BETA) * torch.sigmoid(g) * LBETA * torch.tanh(u / LBETA)


def half32(gu, d, x, e):
    s = slice(e * U, (e + 1) * U)
    xf = x.float()
    return situ32(xf @ gu[:I][s].t(), xf @ gu[I:][s].t()) @ d[:, s].t()


def rel(a, b):
    return ((a.float() - b).norm(dim=1) / b.norm(dim=1)).max().item()


gu32, d32 = w8i.dequant_ref(wgu), w8i.dequant_ref(wd)
refs = [half32(gu32, d32, h, e) for e in (0, 1)]
GU = [(16, 1), (16, 2), (16, 3), (8, 2), (8, 3), (8, 4)]
DN = [(16, 1), (16, 2), (8, 1), (8, 2), (8, 3)]
DEF = (shhalf.HalfMany.gu_cfg, shhalf.HalfMany.dn_cfg)

def fits(e, T):
    """many[e] at T rows at the current shapes, or None where its slice of x does not fit an SM's shared memory (-5)."""
    try:
        return many[e](h[:T])
    except RuntimeError as ex:
        if "(-5;" in str(ex) or "(-2;" in str(ex):         # (x too large for an SM; a shape not built for many rows)
            return None
        raise


worst, bad, big = 0.0, [], []
for gc in GU:
    for dc in DN:
        shhalf.HalfMany.gu_cfg, shhalf.HalfMany.dn_cfg = gc, dc
        for T in ROWS:
            ys = [fits(e, T) for e in (0, 1)]
            if ys[0] is None:
                big.append((gc, dc, T))
                continue
            r = max(rel(ys[e], refs[e][:T]) for e in (0, 1))
            worst = max(worst, r)
            if not r < 5e-3:
                bad.append((gc, dc, T, round(r, 4)))
check(f"ref: S_e against float32 on the same int8 weights, T {ROWS}, {len(GU)} x {len(DN)} kernel shapes: max rel. {worst:.2e}"
      f"{f', bad {bad[:4]}' if bad else ''}; x too large for {len(big)} (shape, T)", not bad)

same = []
for gc, dc in ((DEF[0], DEF[1]), ((8, 3), (16, 1)), ((16, 3), (8, 2))):
    shhalf.HalfMany.gu_cfg, shhalf.HalfMany.dn_cfg = gc, dc
    shhalf.GU_CFG, shhalf.DN_CFG = gc, dc
    for T in ROWS:
        for e in (0, 1):
            y = many[e](h[:T])
            same.append(all(torch.equal(y[a:min(T, a + 8)], eight[e](h[a:min(T, a + 8)])) for a in range(0, T, 8)))
shhalf.HalfMany.gu_cfg, shhalf.HalfMany.dn_cfg = DEF
check(f"tiles: every 8 rows of a call = a call of those rows alone, bit for bit: {sum(same)} of {len(same)}", all(same))

rep = []
for T in (16, 24):
    for e in (0, 1):
        y0 = many[e](h[:T])
        rep.append(all(torch.equal(y0, many[e](h[:T])) for _ in range(50)))
check(f"repeat: 50 runs at 16 and 24 rows, both stations' halves the same bits: {rep}", all(rep))

# time
REPS = 200


def timed(fn):
    s0 = torch.cuda.Stream()
    s0.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s0):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s0)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(8):
            fn()
    for _ in range(10):
        gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS // 4):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0 / 8)
    return statistics.median(ts)


def served(x):
    gu = gu_i8(x)
    act = torch.empty((x.shape[0], I), dtype=torch.bfloat16, device=dev)
    torch.ops._C.situ_and_mul(act, gu, BETA, LBETA)
    return d_i8(act)


for T in (16, 24):
    x = h[:T].contiguous()
    out = [f"both experts on the GEMV {timed(lambda: served(x)):.1f}"]
    for gc, dc in ((16, 2), (16, 1)), ((16, 3), (16, 1)), ((8, 3), (16, 1)), ((8, 4), (16, 1)), ((16, 2), (8, 2)), ((16, 2), (16, 2)):
        shhalf.HalfMany.gu_cfg, shhalf.HalfMany.dn_cfg = gc, dc
        if fits(0, T) is not None:
            out.append(f"half {gc[0]}x{gc[1]} / {dc[0]}x{dc[1]} {timed(lambda: many[0](x)):.1f}")
    shhalf.HalfMany.gu_cfg, shhalf.HalfMany.dn_cfg = DEF
    print(f"SHMANY {T} rows, us a call: " + ", ".join(out), flush=True)
print("SHMANY: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
