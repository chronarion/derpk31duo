"""K31_MXPROJ's unit on the GB300 (docs/in-proj.md): mxproj.cu against the overlay of DeepGEMM's GEMM by heads (run_unit.sh's
HEADS=1): the output, its bits over repeats, the time on weights that are not in the L2 (six copies of a weight in turn).
env: ROWS (5,8,12,20), K31_MXPROJ_LIB."""
import os
import sys

for k in ("K31_PDL", "K31_MXFP4_PAD"):
    os.environ.setdefault(k, "1")
sys.path.insert(0, "/engine")
import torch  # noqa: E402

from k31_engine import mxfp4dg, mxproj  # noqa: E402

ROWS = [int(v) for v in os.environ.get("ROWS", "5,8,12,20").split(",")]
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(1)
q4, sf4 = mxfp4dg.prepare((0.02 * torch.randn(49376, 7168, device=dev, generator=g)).to(torch.bfloat16))
W = [(q4, sf4)] + [(q4.clone(), sf4.transpose(0, 1).contiguous().clone().transpose(0, 1)) for _ in range(5)]
so = mxproj.lib()
print(f"MXPROJ {torch.cuda.get_device_name(0)}; shared memory {[so.mxproj_smem(t) for t in (8, 16, 24)]}", flush=True)
bad = 0


def cols(e):
    return torch.cat([torch.arange(i * 12288 + e * 6144, i * 12288 + (e + 1) * 6144, device=dev) for i in range(4)] +
                     [torch.arange(49152, 49376, device=dev)])


def check(name, ok, more=""):
    global bad
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {more}", flush=True)


def ready(x, R):
    """x's codes and scales, as a kernel ahead leaves them (armx8.py)."""
    mxfp4dg._READY[0] = None
    c, s = mxfp4dg.quant(x, R)
    raw = torch.empty(s.stride(1) * 56, dtype=torch.int32, device=dev)
    raw.copy_(torch.as_strided(s, (raw.numel(),), (1,)))
    return c, raw


for T in ROWS:
    x = torch.randn(T, 7168, device=dev, generator=g).to(torch.bfloat16)
    for e in (0, 1):
        R = mxfp4dg.heads_rows(T, e)
        c, raw = ready(x, R)
        j = cols(e)
        ref = mxfp4dg.linear(x, q4, sf4, 49376, heads=e)[:, j].clone()
        for light in (0, 12):
            mxfp4dg._READY[0] = (x, R, c, raw)
            y = mxproj.linear(x, q4, sf4, 49376, e, light=light)[:, j].clone()
            same = True
            for _ in range(3):
                mxfp4dg._READY[0] = (x, R, c, raw)
                same &= bool(torch.equal(mxproj.linear(x, q4, sf4, 49376, e, light=light)[:, j], y))
            rel = float((y.float() - ref.float()).norm() / ref.float().norm())
            eq = float((y.view(torch.int16) == ref.view(torch.int16)).float().mean())
            check(f"T {T}, station {e}, light {light}", rel < 1e-3 and same and int(mxproj.scratch(x.device)[1].abs().sum()) == 0,
                  f"relative distance {rel:.1e}, {100 * eq:.2f}% bit-equal, repeats equal {same}")
    R = mxfp4dg.heads_rows(T, 0)
    c, raw = ready(x, R)
    ST = torch.zeros((152, 8), dtype=torch.int64, device=dev)
    for name, f in (("DeepGEMM", lambda w, st=None: mxfp4dg.linear(x, w[0], w[1], 49376, heads=0)),
                    ("mxproj", lambda w, st=None: mxproj.linear(x, w[0], w[1], 49376, 0, light=0, stamps=st)),
                    ("mxproj, 12 blocks less on 28 pairs", lambda w, st=None: mxproj.linear(x, w[0], w[1], 49376, 0, light=12))):
        out = []
        for ws in (W * 2, [W[0]] * 12):
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for w in ws:
                    mxfp4dg._READY[0] = (x, R, c, raw)
                    f(w)
            t = []
            for _ in range(15):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                gr.replay()
                b.record()
                b.synchronize()
                t.append(a.elapsed_time(b) * 1000 / len(ws))
            t.sort()
            out.append(t[len(t) // 2])
            del gr
        print(f"MXPROJ T {T}, {name}: {out[0]:.2f} us a call on six weights in turn, {out[1]:.2f} on one", flush=True)
    for w in W[1:3]:
        mxfp4dg._READY[0] = (x, R, c, raw)
        mxproj.linear(x, w[0], w[1], 49376, 0, light=0, stamps=ST.data_ptr())
        torch.cuda.synchronize()
    s = ST.cpu()
    t0 = int(s[:, 0].min())
    for i, nm in enumerate(("start", "the ring asked for", "x there", "last product asked", "left-over 1", "left-over 2", "own tile", "end")):
        v = sorted((int(u) - t0) / 1e3 for u in s[:, i] if int(u) > 0)
        if v:
            print(f"   {nm}: {v[0]:.2f} / {v[len(v) // 2]:.2f} / {v[-1]:.2f}", flush=True)
print(f"MXPROJ: {'ALL PASS' if not bad else f'{bad} FAILED'}", flush=True)
sys.exit(1 if bad else 0)
