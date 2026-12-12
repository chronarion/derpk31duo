"""K31_DECMOE's unit on the GB300 (docs/decode-moe.md): decmoe.cu against the served MegaMoE (the K2 overlay, 6-bit scale
codes) on the same random experts and rows: the output, its bits over repeats, staged experts, no expert at all; and the
time of one call behind a flushed L2, both kernels, by the number of distinct experts.
env: E (96 experts), SECTIONS (out, time: up to 8 rows; staged; many, timemany: 9-24 rows), R (8 routings a time), NDS (the
numbers of experts timed), K31_DECMOE_LIB."""
import ctypes
import os
import sys

os.environ.setdefault("MODE", "fork")
os.environ.setdefault("FORK_VIA", "copy")
os.environ.setdefault("FORK", "/engine/overlay/megamoe_k31_k2")
os.environ.setdefault("PDL", "1")
os.environ.setdefault("K31_PDL", "1")
os.environ["K31_SF6"] = "1"
sys.path.insert(0, "/engine/tests/fork")
sys.path.insert(0, "/engine")
import torch  # noqa: E402

import k31_fork_common as c  # noqa: E402
from k31_engine import decmoe, sf6, sf6rows  # noqa: E402

E = int(os.environ.get("E", "96"))
R = int(os.environ.get("R", "8"))
SECTIONS = os.environ.get("SECTIONS", "out,time,staged,many,timemany").split(",")
TMAX = 64
dev = c.dev
g = torch.Generator(device=dev).manual_seed(int(os.environ.get("SEED", "0")))
dg, desc = c.import_dg()
group = c.init_group(29597)
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs  # noqa: E402

print(f"DECMOE {torch.cuda.get_device_name(0)}; MegaMoE: {desc}; {decmoe.LIB}: {decmoe.lib().decmoe_smem(8)} and "
      f"{decmoe.lib().decmoe_smem(24)} bytes of shared memory", flush=True)
exp = c.make_experts(E, g, TMAX, "dm.experts")


class _Rows:
    pass


tw = _Rows()
tw.w13_weight, tw.w13_weight_scale, tw.w2_weight, tw.w2_weight_scale = c.bank(exp)
tw._kernel_kwargs = dict(exp._kernel_kwargs)
sf6rows.attach(tw, sf6.encode(tw.w13_weight_scale), sf6.encode(tw.w2_weight_scale))
why = decmoe.why_not(tw)
assert not why, why
W4 = ((tw.w13_weight, tw.w13_weight_scale), (tw.w2_weight, tw.w2_weight_scale))
symm = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")
VIEWS = (symm.x, symm.x_sf, symm.topk_idx, symm.topk_weights)
print("inputs: " + ", ".join(f"{tuple(v.shape)} {v.dtype} strides {tuple(v.stride())}" for v in VIEWS), flush=True)
bad = 0


def check(name, ok, more=""):
    global bad
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {more}", flush=True)


def prep(x, ids, w):
    T = x.shape[0]
    prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])


def k2(y):
    dg.fp8_fp4_mega_moe(y, W4[0], W4[1], symm, fast_math=True, **tw._kernel_kwargs)


def mine(y, **kw):
    decmoe.run(tw, y.shape[0], VIEWS, y, **kw)


def fresh(T):
    return torch.full((T, c.H), float("nan"), dtype=torch.bfloat16, device=dev)


def counters(T):
    """Whether the kernel's counters are as the next call needs them: 28 a call, and the next call's set of done tiles 0."""
    _, _, done, calls, _ = decmoe.scratch(dev, T)
    n = int(calls.view(torch.int64)[0])
    return n % 28 == 0 and int(done.view(2, -1)[(n // 28) & 1].abs().sum()) == 0


def compare(name, T, ids, reps=3, **kw):
    x, w = c.make_inputs(T, ids, g)
    prep(x, ids, w)
    a, b = fresh(T), fresh(T)
    mine(b, **kw)
    torch.cuda.synchronize()
    k2(a)
    torch.cuda.synchronize()
    fa, fb = a.float(), b.float()
    rel = float((fa - fb).norm() / fa.norm().clamp_min(1e-30))
    eq = float((a.view(torch.int16) == b.view(torch.int16)).float().mean())
    finite = bool(torch.isfinite(fb).all())
    stable = True
    for _ in range(reps):
        d = fresh(T)
        mine(d, **kw)
        stable &= bool(torch.equal(d.view(torch.int16), b.view(torch.int16)))
    torch.cuda.synchronize()
    clean = counters(T)
    ok = finite and stable and clean and (rel < 5e-3 or float(fa.norm()) == 0 and float(fb.norm()) == 0)
    check(name, ok, f"relative distance {rel:.2e}, {100 * eq:.1f}% of the bits' values equal, repeats equal {stable}, "
                    f"counters clean {clean}, finite {finite}")


def outputs(cases):
    for T, nd, valid, kind in cases:
        ids = c.make_ids(T, E, nd, valid, g, kind)
        n = int(torch.unique(ids[ids >= 0]).numel())
        compare(f"T {T}, {n} experts", T, ids, reps=10 if T == 5 and nd == 12 else 2)


def staged():
    # rows 0-31 count as staging rows (nothing to wait for: the stream's order)
    for T, res, st in ((5, 10, 1), (5, 0, 2), (8, 6, 3), (20, 30, 4), (5, 12, 0)):
        pool = torch.cat([torch.randperm(E - 32, device=dev, generator=g)[:res] + 32,
                          torch.randperm(32, device=dev, generator=g)[:st]])
        ids = torch.full((T, c.K), -1, dtype=torch.int64, device=dev)
        for t in range(T):
            p = pool[torch.randperm(res + st, device=dev, generator=g)[:min(c.K, res + st)]]
            ids[t, :p.numel()] = p
        compare(f"T {T}, {res} resident and {st} staged experts", T, ids, shared=32)
    # by the words: the routing's and the rows' are there, the stager's comes `late` us after a kernel of another stream began
    so = decmoe.lib()
    so.decmoe_word.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_ulonglong] * 2 + [ctypes.c_void_p]
    W = torch.zeros(8, dtype=torch.int64, device=dev)
    ST = torch.zeros((152, 16), dtype=torch.int64, device=dev)
    side = torch.cuda.Stream()
    at = lambda i: W.data_ptr() + 8 * i          # noqa: E731
    words = ((at(0), 3), (at(1), 3), (at(2), 3), at(3))
    for late in (150, 5):
        T, res = 5, 10
        ids = torch.full((T, c.K), -1, dtype=torch.int64, device=dev)
        pool = torch.cat([torch.randperm(E - 32, device=dev, generator=g)[:res] + 32, torch.tensor([9], device=dev)])
        for t in range(T):
            ids[t, :res + 1] = pool[torch.randperm(res + 1, device=dev, generator=g)]
        x, w = c.make_inputs(T, ids, g)
        prep(x, ids, w)
        a = fresh(T)
        k2(a)
        ends, ok = [], True
        for seq in range(7, 12):
            W[:5] = torch.tensor([3 + 256 * seq, 3 + 256 * seq, 0, seq, 0], device=dev)
            ST.zero_()
            b = fresh(T)
            torch.cuda.synchronize()
            so.decmoe_word(side.cuda_stream, at(2), 3 + 256 * seq, late * 1000, at(4))
            mine(b, shared=32, words=words, stamps=ST.data_ptr())
            torch.cuda.synchronize()
            s = ST.cpu()
            said, end = int(W[4]), int(s[:, 10].max())
            t0 = int(s[:, 0].min())
            seen = [int(v) for v in s[:, 11] if int(v)]
            ends.append(((said - t0) / 1e3, (end - t0) / 1e3, (min(seen) - said) / 1e3, (max(seen) - said) / 1e3))
            ok &= float((a.float() - b.float()).norm() / a.float().norm()) < 5e-3
        ends.sort(key=lambda e: e[1] - max(e[0], 0))
        v = ends[len(ends) // 2]
        check(f"T {T}, {res} resident experts and one staged by the stager's word", ok,
              f"DECMOE staged: us after the kernel's start: the word {v[0]:.1f}, the end {v[1]:.1f}; the pairs go on {v[2]:.1f} to "
              f"{v[3]:.1f} us after the word")


def times(cases):
    import triton
    import triton.language as tl

    @triton.jit
    def _stamp(p):
        x = tl.load(p + 1)
        t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l", [x], dtype=tl.int64, is_pure=False, pack=1)
        tl.store(p, t)
    P = torch.zeros(8, dtype=torch.int64, device=dev)
    FL = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    ST = torch.zeros((152, 16), dtype=torch.int64, device=dev)
    NAMES = ["entry", "go", "plan", "L1 copied", "all copied", "first stage", "last product asked", "L1 done (an SM)", "L2 summed", "tile out",
             "end"]
    wash, scr = None, torch.ones(8, device=dev)  # tests/wash.cu: what runs between two MoE layers, by its effect on the SMs'
    if os.path.exists("/out/mb/libwash.so"):     # instruction caches
        lw = ctypes.CDLL("/out/mb/libwash.so")
        lw.wash.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        wash = lambda: lw.wash(torch.cuda.current_stream().cuda_stream, scr.data_ptr())     # noqa: E731
    fits = {}
    for T, nds in cases:
        for nd in nds:
            rows = {"MegaMoE": [], "decmoe": []}
            if wash is not None:
                rows.update({"MegaMoE, code cold": [], "decmoe, code cold": []})
            stamps = []
            perm = torch.randperm(E, device=dev, generator=g)
            for r in range(R):
                pool = torch.arange(r * nd, r * nd + nd, device=dev) % E
                pool = perm[pool]
                valid = min(c.K, nd)
                ids = torch.full((T, c.K), -1, dtype=torch.int64, device=dev)
                ids[:, :valid] = pool[(torch.arange(T, device=dev)[:, None] * valid + torch.arange(valid, device=dev)[None, :]) % nd]
                x, w = c.make_inputs(T, ids, g)
                y = fresh(T)
                for name in rows:
                    ST.zero_()

                    def call():
                        FL.fill_(1)
                        prep(x, ids, w)
                        if "cold" in name:
                            wash()
                        _stamp[(1,)](P)
                        k2(y) if "MegaMoE" in name else mine(y, stamps=ST.data_ptr())
                        _stamp[(1,)](P[2:])
                    if r == 0:
                        call()
                        torch.cuda.synchronize()
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        call()
                    t = []
                    for _ in range(4):
                        gr.replay()
                        torch.cuda.synchronize()
                        t.append((int(P[2]) - int(P[0])) / 1e3)
                    rows[name].append(sorted(t)[1])
                    if name == ("decmoe, code cold" if wash is not None else "decmoe"):
                        s = ST.cpu()
                        t0 = int(s[:, 0].min())
                        stamps.append([[(int(v) - t0) / 1e3 for v in s[:, i] if int(v) > 0] for i in range(11)])
                    del gr
            m = {k: sorted(v)[len(v) // 2] for k, v in rows.items()}
            fits.setdefault(T, []).append((nd, *m.values()))
            print(f"DECMOE T {T}, {nd} experts, stamp to stamp: " + ", ".join(f"{k} {v:.1f}" for k, v in m.items()) + " us", flush=True)
            mid = sorted(range(R), key=lambda r: rows["decmoe, code cold" if wash is not None else "decmoe"][r])[R // 2]
            line = []
            for i, nm in enumerate(NAMES):
                v = sorted(stamps[mid][i])
                if v:
                    line.append(f"{nm} {v[0]:.1f}/{v[len(v) // 2]:.1f}/{v[-1]:.1f}")
            print("   us after the first block's start (min/median/max): " + "; ".join(line), flush=True)
    for T, v in fits.items():
        n = len(v)
        sx, sxx = sum(p[0] for p in v), sum(p[0] ** 2 for p in v)
        out = []
        for j, name in enumerate(m, 1):
            sy, sxy = sum(p[j] for p in v), sum(p[0] * p[j] for p in v)
            b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
            out.append(f"{name} {(sy - b * sx) / n:.1f} us + {b:.2f} per expert")
        print(f"DECMOE fit, T {T}: {'; '.join(out)}", flush=True)


def debug():
    """Where a wrong output comes from: the first GEMM's codes in the scratch, and the output, against float32."""
    T, ids = 5, c.make_ids(5, E, 2, 2, g, "cyc")
    x, w = c.make_inputs(T, ids, g)
    prep(x, ids, w)
    y = fresh(T)
    mine(y)
    torch.cuda.synchronize()
    fp4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=dev)
    fp4 = torch.cat([fp4, -fp4])

    def weight(codes, sc, n, k):                 # codes [n][k / 2], scales [n][k / 128] int32, rows of 128 permuted
        v = fp4[torch.stack((codes.to(torch.int64) & 15, (codes.to(torch.int64) >> 4) & 15), -1).reshape(n, k)]
        b = sc.contiguous().view(torch.uint8).view(n // 128, 32, 4, k // 32).transpose(1, 2).reshape(n, k // 32)
        return v * torch.exp2(b.float() - 127).repeat_interleave(32, 1)
    xs = torch.exp2(symm.x_sf[:T].contiguous().view(torch.uint8).view(T, c.H // 32).float() - 127).repeat_interleave(32, 1)
    xv = symm.x[:T].float() * xs
    rows = sorted(set(int(v) for v in ids.flatten() if v >= 0))
    hs = decmoe.scratch(dev, T)[0]
    want = torch.zeros(T, c.H, device=dev)
    for e, r in enumerate(rows):
        f = weight(tw.w13_weight[r].view(torch.uint8), exp.l1_weights[1].data[r], 2 * c.I, c.H)
        o = xv @ f.T                             # [T, 6144]: 8 gates, 8 ups, ..
        o = o.view(T, -1, 2, 8)
        gate, up = o[:, :, 0].reshape(T, -1), o[:, :, 1].reshape(T, -1)
        act = 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * 25 * torch.tanh(up / 25)
        wt = ((ids == r).float() * w).sum(1)
        act = act * wt[:, None]
        blk = hs[e * 24 * 8 * 128:(e + 1) * 24 * 8 * 128].view(24, 8, 8, 16)      # [block][row][chunk as stored][16]
        un = torch.stack([blk[:, t][:, torch.arange(8, device=dev) ^ t] for t in range(T)])   # [T][24][8][16]
        ex = torch.clamp((((100 * wt).view(torch.int32) + 0x1FFFFF) >> 23), min=113) - 8
        got = un.reshape(T, -1).contiguous().view(torch.float8_e4m3fn).float() * torch.exp2(ex.float() - 127)[:, None]
        d = (got - act).norm() / act.norm()
        print(f"DECMOE debug: expert {e} (row {r}), first GEMM against float32: {float(d):.2e}; per row "
              f"{[f'{float((got[t] - act[t]).norm() / act[t].norm().clamp_min(1e-9)):.1e}' for t in range(T)]}; by stretch of 16 columns, "
              f"row 0: {[f'{float((got[0, i:i + 16] - act[0, i:i + 16]).norm() / act[0, i:i + 16].norm()):.0e}' for i in range(0, 256, 16)]}", flush=True)
        want += act @ weight(tw.w2_weight[r].view(torch.uint8), exp.l2_weights[1].data[r], c.H, c.I).T
    d = (y.float() - want).norm() / want.norm()
    per = [(float((y[:, i:i + 128].float() - want[:, i:i + 128]).norm() / want[:, i:i + 128].norm())) for i in range(0, c.H, 128)]
    print(f"DECMOE debug: output against float32: {float(d):.2e}; by tile of 128 columns: {[f'{v:.0e}' for v in per]}", flush=True)


if "debug" in SECTIONS:
    debug()
if "out" in SECTIONS:
    outputs(((5, 12, 16, "rnd"), (1, 1, 1, "cyc"), (1, 16, 16, "rnd"), (5, 1, 1, "cyc"), (5, 2, 2, "cyc"), (5, 5, 5, "rnd"),
             (5, 8, 8, "cutrow"), (8, 20, 16, "rnd"), (8, 96, 12, "rnd"), (3, 7, 4, "rnd"), (5, 0, 0, "cyc")))
if "time" in SECTIONS:
    times(((5, tuple(int(v) for v in os.environ.get("NDS", "2,4,6,8,12,16").split(","))),))
if "staged" in SECTIONS:
    staged()
if "many" in SECTIONS:
    outputs(((10, 24, 16, "rnd"), (15, 40, 16, "rnd"), (20, 48, 16, "rnd"), (24, 90, 16, "rnd"), (9, 3, 3, "cyc")))
if "timemany" in SECTIONS:
    times(((10, (12, 24)), (15, (16, 32)), (20, (24, 48))))
print(f"DECMOE: {'ALL PASS' if not bad else f'{bad} FAILED'}", flush=True)
import torch.distributed as dist  # noqa: E402
dist.destroy_process_group()
sys.exit(1 if bad else 0)
