"""K31_NOPREP_FRONT's kernel (csrc/k31front.cu) on one GB300, bit for bit against the four kernels it replaces: vLLM's
grouped top-k, the lockstep's owner mask, unitk's plan (with MegaMoE's index half: K31_NOPREP_UNITK's, which FC2 checked
against vLLM's prep) on the same router logits:
  bits    T = 1 .. 8 rows, 60 random calls each: logits at several scales, ties, saturated scores, rows with NaN and inf;
          resident / bank maps at random; with and without the owner mask, the pending ids before it, integer weights,
          a staging cap, padding rows; ids, weights, rows, stage list, MegaMoE's ids and weights, pending rows, counts
  band    K31_FRONT_HINT: the kernel with the band's plan and hint: the same outputs, and band_plan_hint's
  sums    K31_HQ: the router's logits as the merged kernel's fixed-point sums, launched before they are there: the outputs of
          the same logits as floats, the sums cleared
  send    K31_BAND_SEND_AUX: the send launched before the front, by the front's word: variant 4's request
  graphs  both forms captured and replayed on new logits: equal
  spans   CUDA-graph replays at T 5, medians: the four kernels, the front kernel, and each followed by the stager's
          place (a 48-block kernel that waits for it: not here; see the window's trace)
   python3 -I tests/test_front_gpu.py                       (mounts: /engine)   ("FRONT: ALL PASS")"""
import os
import statistics
import sys

os.environ.setdefault("K31_PDL", "1")
os.environ["K31_MEGAMOE_NOPREP"], os.environ["K31_NOPREP_FRONT"] = "1", "1"
os.environ["K31_STAGE_ALL"] = "1"
sys.path.insert(0, "/engine")
import torch  # noqa: E402

from k31_engine import noprep, unitk  # noqa: E402
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import fused_grouped_topk  # noqa: E402

dev = torch.device("cuda")
E, K = 896, 16
g = torch.Generator(device="cpu").manual_seed(3)
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def maps():
    """a resident map (about 300 rows), a bank map of the others (most), the owner mask"""
    perm = torch.randperm(E, generator=g)
    row = torch.full((E,), -1, dtype=torch.int32)
    row[perm[:300]] = torch.randperm(428, generator=g)[:300].int()
    bank = torch.full((E,), -1, dtype=torch.int32)
    rest = perm[300:800]
    bank[rest] = torch.arange(len(rest)).int()
    own = (torch.rand(E, generator=g) < 0.5).to(torch.int8)
    return row.to(dev), bank.to(dev), own.to(dev)


def logits_of(T, kind):
    x = torch.randn(T, E, generator=g) * (0.3, 1.0, 3.0, 8.0)[kind % 4]
    if kind % 5 == 1:
        x = torch.round(x * 4) / 4                       # ties
    if kind % 5 == 2:
        x[0, 100:400] = 50.0                             # saturated scores
    if kind % 7 == 3:
        x[T // 2, 5] = float("nan")
        x[T // 2, 6] = float("inf")
        x[T // 2, 7] = float("-inf")
    return x.to(dev)


def bufs():
    return dict(pend=(torch.zeros(16, K, dtype=torch.int32, device=dev), torch.zeros(16, K, dtype=torch.int64, device=dev),
                      torch.zeros(1, dtype=torch.int32, device=dev)),
                pendf=(torch.zeros(16, K, dtype=torch.int32, device=dev), torch.zeros(16, K, device=dev),
                       torch.zeros(1, dtype=torch.int32, device=dev)),
                stats=torch.zeros(4, dtype=torch.int32, device=dev), ti=torch.zeros(16, K, dtype=torch.int64, device=dev),
                tw=torch.zeros(16, K, device=dev))


def four(T, lg, bias, row, bank, own, o, b, scale=1.0, renorm=True):
    """today's kernels -> (weights, masked ids, rows, stage, + the buffers)"""
    w, ids = fused_grouped_topk(hidden_states=lg[:, :8], gating_output=lg, topk=K, renormalize=renorm,
                                e_score_correction_bias=bias, num_expert_group=1, topk_group=1, scoring_func="sigmoid",
                                routed_scaling_factor=scale)
    src = ids.int().contiguous()
    im = unitk.mask_out(src, own) if own is not None else src
    pend = b["pend"] if o["int"] else b["pendf"]
    rows, stage = unitk.plan(im, w, row, bank, 3, 428, score=torch.zeros(E, device=dev), stats=b["stats"], pend=pend,
                             resmax=o["resmax"], cap=o["cap"], allrows=o["allrows"],
                             psrc=src if o["psrc"] and own is not None else None, mm=(b["ti"], b["tw"], o["pad"]))
    return w, im, rows, stage


def one(T, lg, bias, row, bank, own, o, b, scale=1.0, renorm=True, band=None):
    pend = b["pend"] if o["int"] else b["pendf"]
    return noprep.front_kernel(T, row, bank, 3, 428, o["resmax"], b["ti"], b["tw"], lg, bias, renorm, scale, mine=own,
                               stats=b["stats"], pend=pend, psrc=o["psrc"] and own is not None, pad=o["pad"],
                               cap=o["cap"], allrows=o["allrows"], band=band)


def same(x, y):
    return torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


NAMES = ("weights", "ids", "rows", "stage", "mm ids", "mm weights", "pending ids", "pending weights", "pending rows",
         "counts")
bad, calls, staged, residents = {}, 0, 0, 0
for T in range(1, 9):
    for c in range(60):
        row, bank, own = maps()
        bias = ((torch.randn(E, generator=g) * 0.05) if c % 2 else torch.zeros(E)).to(dev)
        o = {"int": c % 2 == 0, "psrc": c % 3 != 0, "cap": (None, 16, 2, 0)[c % 4], "resmax": (16, 12, 6)[c % 3],
             "allrows": c % 4 != 3, "pad": None}
        if c % 5 == 4:
            o["pad"] = torch.zeros(T, dtype=torch.bool, device=dev)
            o["pad"][-1] = True
        lg = logits_of(T, c)
        m = own if c % 6 != 5 else None
        sc, rn = (1.0, 2.5)[c % 2], c % 9 != 8
        ba, bb = bufs(), bufs()
        ra, rb = four(T, lg, bias, row, bank, m, o, ba, sc, rn), one(T, lg, bias, row, bank, m, o, bb, sc, rn)
        pk = "pend" if o["int"] else "pendf"
        A = list(ra) + [ba["ti"], ba["tw"], *ba[pk], ba["stats"]]
        B = list(rb) + [bb["ti"], bb["tw"], *bb[pk], bb["stats"]]
        calls += 1
        staged += int((ra[3] >= 0).sum())
        residents += int((ra[2] >= 0).sum())
        for nm, x, y in zip(NAMES, A, B):
            if not same(x, y):
                bad.setdefault(nm, []).append((T, c))
check(f"bits: {calls} calls of 1..8 rows ({residents} routed picks, {staged} staged records): differing "
      f"{ {k: (len(v), v[:3]) for k, v in bad.items()} or 'nothing'}", not bad and staged > 100)

# K31_HQ: the logits as duo/hq.cu's sums (2^-24 units << 7, + 112 contributions), the kernel launched before they are there
FX, BITS, PARTS = 24, 7, 112
s1 = torch.cuda.Stream()
gate = torch.ones(6000, 6000, device=dev)
gate @ gate                                                # (loaded before anything spins: a first load waits for all kernels)
acc = torch.zeros(8, E, dtype=torch.int64, device=dev)
acc.add_(torch.zeros_like(acc))
acc[:1] = (torch.zeros(1, E, dtype=torch.int64, device=dev) << BITS) + PARTS
abad, acalls, clear = [], 0, True
for T in range(1, 9):
    for c in range(12):
        row, bank, own = maps()
        bias = ((torch.randn(E, generator=g) * 0.05) if c % 2 else torch.zeros(E)).to(dev)
        o = {"int": True, "psrc": True, "cap": None, "resmax": 16, "allrows": True, "pad": None}
        q = torch.round(torch.nan_to_num(logits_of(T, c), 0.0, 0.0, 0.0).double() * 2.0 ** FX).long()
        lg = q.float() * 2.0 ** -FX
        ba, bb = bufs(), bufs()
        ra = one(T, lg, bias, row, bank, own, o, ba)
        acc = torch.zeros(8, E, dtype=torch.int64, device=dev)
        full = torch.zeros_like(acc)
        full[:T] = (q << BITS) + PARTS
        torch.cuda.synchronize()
        with torch.cuda.stream(s1):
            rb = noprep.front_kernel(T, row, bank, 3, 428, 16, bb["ti"], bb["tw"], None, bias, True, 1.0, mine=own,
                                     stats=bb["stats"], pend=bb["pend"], psrc=True, acc=(acc, (FX, BITS, PARTS)))
        if c % 2:
            gate @ gate                                    # (some us later)
        acc.add_(full)
        torch.cuda.synchronize()
        acalls += 1
        clear &= not bool(acc.any())
        A, B = list(ra) + [ba["ti"], ba["tw"], *ba["pend"], ba["stats"]], list(rb) + [bb["ti"], bb["tw"], *bb["pend"], bb["stats"]]
        if not all(same(x, y) for x, y in zip(A, B)):
            abad.append((T, c, [nm for nm, x, y in zip(NAMES, A, B) if not same(x, y)]))
check(f"sums: {acalls} calls, the kernel ahead of them: differing {abad[:3] or 'nothing'}; cleared {clear}", not abad and clear)

# K31_FRONT_HINT: the front kernel with the band's plan and hint: the front's outputs unchanged, and the served flags, the
# counts, the hint list and the hint's tag those of band_plan_hint (the kernel it replaces) on the front's masked ids
import ctypes  # noqa: E402
import types  # noqa: E402

from k31_engine import band  # noqa: E402

OFF_HINT, DOOR_HINT = 384, 128 + 48
segs = [torch.zeros(band.SEG_BYTES, dtype=torch.uint8).pin_memory() for _ in range(2)]
gbs = [types.SimpleNamespace(seg=ctypes.c_void_p(x.data_ptr()), st=torch.zeros(20, dtype=torch.int64, device=dev),
                             timeout_ns=50_000) for x in segs]
fzs = [band.Fused("/engine/band/librtxband_fused_j.so", x) for x in gbs]
fzs[0].qsend_v = 0                                        # (the reference: the first hint kernel)
bbad, bcalls, bserved, bcut, dbad = {}, 0, 0, 0, []
for T in range(1, 9):
    for c in range(48):
        row, bank, own = maps()
        sel = torch.randperm(E, generator=g)[:(60, 250, 700)[c % 3]]
        bm = torch.full((E,), -1, dtype=torch.int32)
        bm[sel] = torch.randperm(len(sel), generator=g).int()
        bm = bm.to(dev)
        cap = (None, 8, 3, 1)[c % 4]
        prior = None if c % 5 == 0 else [1.0, 0.69, 0.43, 0.24, 0.14]
        o = {"int": True, "psrc": True, "cap": None, "resmax": 16, "allrows": True, "pad": None}
        lg, m = logits_of(T, c), own if c % 6 != 5 else None
        bias = torch.zeros(E, device=dev)
        out = []
        for k in range(2):
            fzs[k].set_prior(prior, graphs_only=False)
            st_, sv = torch.zeros(3, dtype=torch.int32, device=dev), torch.full((T, K), 7, dtype=torch.int32, device=dev)
            bb = bufs()
            segs[k][:1024] = 0
            hs0 = int(gbs[k].st[3])
            r = one(T, lg, bias, row, bank, m, o, bb,
                    band=fzs[1].front_args(bm, st_, cap, sv) if k else None)
            if k == 0:
                fzs[0].hint(r[1], r[0], row, bm, st_, 3, cap=cap, served=sv)
            torch.cuda.synchronize()
            out.append([*r, bb["ti"], bb["tw"], *bb["pend"], bb["stats"], sv, st_, gbs[k].st[3:4] - hs0,
                        segs[k][OFF_HINT:OFF_HINT + 68].clone(),
                        # (the tag's number counted from this call: the doorbell-line run below sends hints of its own on segs[1])
                        segs[k][DOOR_HINT:DOOR_HINT + 8].clone().view(torch.int64) -
                        ((hs0 << 8) if int(gbs[k].st[3]) > hs0 else 0)])
        bcalls += 1
        bserved += int((out[0][10] == 1).sum())
        bcut += int(out[0][11][1])
        for nm, x, y in zip(NAMES + ("served", "band counts", "hints sent", "hint list", "hint tag"), *out):
            if not same(x, y):
                bbad.setdefault(nm, []).append((T, c))
        # K31_BAND_HINT_DOOR: the same list as six words in the doorbell's line
        st_, sv, bb = torch.zeros(3, dtype=torch.int32, device=dev), torch.full((T, K), 7, dtype=torch.int32, device=dev), bufs()
        segs[1][:1024] = 0
        hs0 = int(gbs[1].st[3])
        r = one(T, lg, bias, row, bank, m, o, bb, band=dict(fzs[1].front_args(bm, st_, cap, sv), door=True))
        torch.cuda.synchronize()
        lst = out[0][13].view(torch.int32).tolist()
        n = lst[0] if int(out[0][12]) else 0
        words = [sum(((lst[1 + i] + 1) & 0xFFFF) << (16 * (i - 3 * k)) for i in range(3 * k, min(3 * k + 3, n))) |
                 ((hs0 + 1) & 0xFFFF) << 48 for k in range(6)] if n else [0] * 6
        got = [v & (1 << 64) - 1 for v in segs[1][192:240].view(torch.int64).tolist()]
        if got != words or int(gbs[1].st[3]) != hs0 + (n > 0) or not all(same(x, y) for x, y in zip(
                out[1][:12], [*r, bb["ti"], bb["tw"], *bb["pend"], bb["stats"], sv, st_])):
            dbad.append((T, c, n))
check(f"the hint in the doorbell's line: differing {dbad[:4] or 'nothing'}", not dbad)
check(f"the band's plan and hint in the front: {bcalls} calls ({bserved} picks served, {bcut} past the cap): differing "
      f"{ {k: (len(v), v[:3]) for k, v in bbad.items()} or 'nothing'}", not bbad and bserved > 500 and bcut > 100)

# K31_BAND_SEND_AUX: the send launched on another stream, so it runs before the front (held back by a spin), and waits for
# the front's word: the request, its tag and the state those of the send behind the front (variant 4)
OFF_REQ, REQ_BYTES, REQ_ROWS, ROW_IN = 4096, 32768, 1024, 3584 + 112
word, ctr, s2 = torch.zeros(1, dtype=torch.int64, device=dev), torch.zeros(1, dtype=torch.int64, device=dev), torch.cuda.Stream()
torch.cuda._sleep(1)
sbad, scalls, sent = {}, 0, 0
for c in range(60):
    T = 1 + c % 6
    row, bank, own = maps()
    sel = torch.randperm(E, generator=g)[:(0, 60, 250)[c % 3]]
    bm = torch.full((E,), -1, dtype=torch.int32)
    bm[sel] = torch.randperm(len(sel), generator=g).int()
    bm = bm.to(dev)
    lg, bias = logits_of(T, c), torch.zeros(E, device=dev)
    x = (torch.randn(T, 3584, generator=g) * (0.01, 1.0, 50.0)[c % 3]).to(dev, torch.bfloat16)
    prior = None if c % 4 == 0 else [1.0, 0.69, 0.43, 0.24, 0.14]
    o = {"int": True, "psrc": True, "cap": None, "resmax": 16, "allrows": True, "pad": None}
    out = []
    for k in range(2):
        fzs[k].set_prior(prior, graphs_only=False)
        fzs[k].qsend_v = 4
        gbs[k].st.zero_()
        gbs[k].st[0] = 1000 + c
        segs[k][:OFF_REQ + 4 * REQ_BYTES] = 0
        ctr.add_(1)
        torch.cuda.synchronize()
        bb = bufs()
        if k:
            torch.cuda._sleep(400_000)                    # (the front comes ~250 us after the send's start)
        r = noprep.front_kernel(T, row, bank, 3, 428, 16, bb["ti"], bb["tw"], lg, bias, True, 1.0, mine=own,
                                stats=bb["stats"], pend=bb["pend"], allrows=True,
                                done=(word.data_ptr(), ctr.data_ptr(), 7) if k else None)
        if k:
            with torch.cuda.stream(s2):
                fzs[1].qsend(r[1], r[0], row, bm, x, None, 3, cap=8, served=None,
                             front=band._FrontWait(word.data_ptr(), ctr.data_ptr(), 7))
        else:
            fzs[0].qsend(r[1], r[0], row, bm, x, None, 3, cap=8, served=None)
        torch.cuda.synchronize()
        q = OFF_REQ + (int(gbs[k].st[0]) % band.NSLOT) * REQ_BYTES
        out.append([segs[k][q:q + REQ_ROWS + T * ROW_IN].clone(), segs[k][128:192].clone(), gbs[k].st[:15].cpu()])
    scalls += 1
    sent += int(out[0][2][1] != 0)
    for nm, a_, b_ in zip(("request", "door", "state"), *out):
        if not same(a_, b_):
            sbad.setdefault(nm, []).append((T, c))
check(f"the send ahead of the front, by its word: {scalls} calls ({sent} sent): differing "
      f"{ {k: (len(v), v[:3]) for k, v in sbad.items()} or 'nothing'}", not sbad and sent > 20)

# graphs
T = 5
row, bank, own = maps()
bias = (torch.randn(E, generator=g) * 0.05).to(dev)
o = {"int": True, "psrc": True, "cap": None, "resmax": 12, "allrows": True, "pad": None}
lg = logits_of(T, 2).contiguous()
ba, bb = bufs(), bufs()


def graph(fn):
    s0 = torch.cuda.Stream()
    s0.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s0):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s0)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        out = fn()
    return gr, out


ga, oa = graph(lambda: four(T, lg, bias, row, bank, own, o, ba))
gb, ob = graph(lambda: one(T, lg, bias, row, bank, own, o, bb))
good = 0
for c in range(40):
    lg.copy_(logits_of(T, c))
    ga.replay()
    gb.replay()
    torch.cuda.synchronize()
    A = list(oa) + [ba["ti"], ba["tw"], *ba["pend"]]
    B = list(ob) + [bb["ti"], bb["tw"], *bb["pend"]]
    good += all(same(x, y) for x, y in zip(A, B))
check(f"graphs: {good} of 40 replays equal", good == 40)


def timed(gr, n=300):
    for _ in range(20):
        gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts)


cell = torch.zeros(1, device=dev)
ge, _ = graph(lambda: cell.zero_())
fzs[1].set_prior([1.0, 0.69, 0.43, 0.24, 0.14], graphs_only=False)
svh, sth = torch.zeros((T, K), dtype=torch.int32, device=dev), torch.zeros(3, dtype=torch.int32, device=dev)
bm = torch.full((E,), -1, dtype=torch.int32)
bm[torch.randperm(E, generator=g)[:120]] = torch.arange(120).int()
bm = bm.to(dev)
gh, _ = graph(lambda: one(T, lg, bias, row, bank, own, o, bb, band=fzs[1].front_args(bm, sth, None, svh)))
te, ta, tb, th = timed(ge), timed(ga), timed(gb), timed(gh)
print(f"FRONT spans at T 5, us (a one-value fill alone {te:.1f}): the top-k, the mask, unitk with the index half "
      f"{ta:.1f}; the front kernel {tb:.1f} ({tb - ta:+.1f}); with the band's plan and hint {th:.1f} ({th - tb:+.1f})",
      flush=True)

at = (ctypes.c_int * 2)()
rc = noprep._flib().k31_front_attrs(at)
print(f"      front kernel: {at[0]} registers on 512 threads, {at[1]} B of static shared memory (rc {rc})", flush=True)
print("FRONT: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
