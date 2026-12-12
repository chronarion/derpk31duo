"""K31_LS_VSPLIT on one GB300 (k31_engine/vsplit.py; docs/between-lockstep.md section 2): two stations simulated in one
process, each in its own thread and CUDA stream, at the real head width (a random BF16 head of 163,840 x 7,168) with
vLLM's stock rejection sampler (the image's):
  determinism  each station's half head (torch.mm into a slot) repeats bit for bit at T 2-40; so does the full head
  S and G      per batch: the hidden rows -> each station's half (VSplit.logits_S / logits_G) -> the stock rejection
               sampler (path S with the hooked kernels' exchanges; path G on the assembled logits). Both stations'
               sampled tokens and counts must be equal; path G's assembled logits must be equal on both stations.
               Batches: 1, 3, 4 and 8 requests of up to 5 rows, greedy and temperature 1 rows, draft logits and
               one-hot drafts, block verification on (the served fast profile) and off. Every batch has T >= 2, where VS1 measured the
               half heads giving the full head's bits, so both stations must also equal one station's full head +
               sampler (a difference would be the protocol's).
               Two wires: TorchWire (queues and events) and CudaWire's loopback pair: duo/vsx.cu's kernels as served,
               through this station's NIC (loopback queue pairs, one proxy per simulated station on PROXY_CORES)
  i8           (docs/between-streams.md 4) the head's int8 copy by halves: w8i.I8W.part's rows against the whole copy's
               bit for bit, T 1-16; path G with them (K31_HEAD_W8): both stations' logits equal the whole int8 head's;
               the drafter's head (VSplit.draft_logits, K31_LS_VSPLIT_DRAFT=1) at T 4 / 8 / 16, eager and from CUDA
               graphs replayed 40 times: both stations equal each other and the whole int8 head; GEMV times at T 5
  times        CudaWire, station A's stream (CUDA events; both stations share this GPU, so the half heads run
               concurrently: GEMM spans are inflated, exchange spans are indicative): the exchange span of path G
               (after the half head to the assembled logits) at T 5 / 20 / 40, path S's sampler span against the
               stock sampler's
  python3 -I tests/test_vsplit_gpu.py     (mounts /engine, /duo-src, /duo; RDMA devices; host network)
                                                                                    ("VSPLIT GPU: ALL PASS")"""
import faulthandler
import os
import statistics
import sys
import threading
import time

_T0 = time.time()


def phase(name, budget_s):
    """A line per phase (flushed), and a deadline: past it every thread's stack is dumped and the test exits (VS2's
    first run hung silently for 600 s: CUDA_MODULE_LOADING=EAGER loads every kernel of the image's libraries at the
    first CUDA call, over 10 min)."""
    print(f"[{time.time() - _T0:6.1f} s] {name} (deadline {budget_s} s)", flush=True)
    faulthandler.cancel_dump_traceback_later()
    faulthandler.dump_traceback_later(budget_s, exit=True)


phase("imports: torch, vLLM's rejection sampler, vsplit", 300)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "/duo-src")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs_mod  # noqa: E402

from k31_engine import vsplit  # noqa: E402

print(f"  CUDA_MODULE_LOADING={os.environ.get('CUDA_MODULE_LOADING', '(default: lazy)')}", flush=True)

V, K, H2, S = 163840, 7168, 81920, 4
CORES = [int(c) for c in os.environ.get("PROXY_CORES", "10,11").split(",")]
# det: the half heads' determinism; torch / cuda: paths S and G over each wire; times: back-to-back steps over the CUDA
# wire; host: host enqueue time and kernel launches per station-step, one thread; timeout: a send that never comes must
# end the peer's wait at the timeout and be reported
PARTS = set(os.environ.get("PARTS", "det,torch,cuda,i8,times,host,timeout").split(","))
print(f"  parts: {sorted(PARTS)}", flush=True)
dev = torch.device("cuda")
torch.manual_seed(31)
fails, notes = [], []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def bits(x):
    return x.contiguous().view(torch.int16 if x.element_size() == 2 else torch.int32)


phase("the GPU and a random head of 163,840 x 7,168", 120)
t0 = time.time()
W = (torch.randn(V, K, device=dev) * 0.02).to(torch.bfloat16)
torch.cuda.synchronize()
phase("vsplit.install (the hooks on the image's kernels)", 60)
vsplit.install()
phase("determinism of the half heads, T 2-40", 120)

# determinism of the halves (and the full head)
bad = []
slot = torch.empty(40 * H2, device=dev, dtype=torch.bfloat16)
for T in (range(2, 41) if "det" in PARTS else ()):
    h = torch.randn(T, K, device=dev).to(torch.bfloat16)
    if not torch.equal(bits(F.linear(h, W)), bits(F.linear(h, W))):
        bad.append(("full", T))
    for lo in (0, H2):
        o = slot[:T * H2].view(T, H2)
        torch.mm(h, W[lo:lo + H2].t(), out=o)
        first = o.clone()
        torch.mm(h, W[lo:lo + H2].t(), out=o)
        if not torch.equal(bits(first), bits(o)):
            bad.append(("half", T, lo))
if "det" in PARTS:
    check("determinism: each half head (into a slot) and the full head repeat bit for bit, T 2-40", not bad,
          str(bad[:8]))


class _LS:
    def __init__(self, me, seq):
        self.me, self.serving, self.seq = me, True, seq


def batch(n_rows, temps, rng, h_full_logits):
    """Rows of R requests (n_rows each; the last row of a request is its bonus row); drafts mostly the target's argmax
    of the row before (acceptances), some random, a few -1 placeholders."""
    R = len(n_rows)
    N = sum(n_rows)
    max_reqs = R + 3
    cu = torch.tensor(np.concatenate([[0], np.cumsum(n_rows)]), dtype=torch.int32, device=dev)
    idx_mapping = torch.tensor(rng.permutation(max_reqs)[:R], dtype=torch.int32, device=dev)
    eim = torch.cat([torch.full((k,), int(idx_mapping[i]), dtype=torch.int32, device=dev) for i, k in enumerate(n_rows)])
    elp = torch.cat([torch.arange(k, dtype=torch.int32, device=dev) for k in n_rows])
    am = h_full_logits.float().argmax(1).cpu()
    draft = torch.tensor(rng.integers(0, V, size=N), dtype=torch.int32)
    elp_c = elp.cpu()
    for r in range(N - 1):
        if elp_c[r + 1] > 0:
            u = rng.random()
            draft[r + 1] = int(am[r]) if u < 0.6 else (-1 if u > 0.95 else draft[r + 1])
    temp = torch.ones(max_reqs, dtype=torch.float32)
    for i, t in enumerate(temps):
        temp[int(idx_mapping[i])] = t
    return dict(N=N, cu=cu, idx_mapping=idx_mapping, eim=eim, elp=elp, draft=draft.to(dev),
                pos=torch.tensor(rng.integers(100, 9000, size=N), dtype=torch.int64, device=dev),
                temp=temp.to(dev), seed=torch.tensor(rng.integers(-(1 << 62), 1 << 62, size=max_reqs),
                                                     dtype=torch.int64, device=dev), max_reqs=max_reqs)


def run_rs(b, logits, dl, block):
    return rs_mod.rejection_sample(logits, dl, b["draft"], b["cu"], b["pos"], b["idx_mapping"], b["eim"], b["elp"],
                                   b["temp"], b["seed"], S, None, use_fp64=False, use_block_verification=block)


def valid(sampled, num):
    num = num.cpu()
    s = sampled.cpu()
    return [s[i, :int(num[i])].tolist() for i in range(s.shape[0])]


PREROLL = 2_000_000          # GPU cycles (~1 ms) of torch.cuda._sleep before each timed step: the host enqueues the step
                             # meanwhile, so the GPU spans hold no host launch time


def station(vs, stream, seq, h, b, dl, block, mode, out, iters=1, timing=False, send=True):
    try:
        with torch.cuda.stream(stream):
            res, spans, host = None, [], []
            for _ in range(iters):
                if seq is not None:
                    seq.add_(1)
                if timing:
                    torch.cuda._sleep(PREROLL)
                e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                vsplit._TL.vs = vs
                vs.step, vs.s_calls = mode, 0
                t_h = time.perf_counter()
                e0.record()
                if send:
                    lg = vs.logits_S(h) if mode == "S" else vs.logits_G(h)
                    e1.record()
                    s_, n_ = run_rs(b, lg, dl, block)
                else:                                      # (the timeout check: this station never sends)
                    lg = s_ = n_ = None
                    e1.record()
                e2.record()
                host.append((time.perf_counter() - t_h) * 1e6)
                vs.step = None
                vsplit._TL.vs = None
                res = (lg, s_, n_)
                spans.append((e0, e1, e2))
                if timing:                                 # in step: each station waits for its step's GPU work
                    stream.synchronize()
                    bad = vs.wire.failure()
                    if bad is not None:
                        out["fail"] = bad
                        break
            stream.synchronize()
            out["res"] = res
            out["host"] = host
            if timing:
                out["spans"] = [(a.elapsed_time(m) * 1e3, m.elapsed_time(z) * 1e3) for a, m, z in spans]
    except Exception:
        import traceback
        out["err"] = traceback.format_exc()


def two(va, vb, seqs, h, b, dl, block, mode, iters=1, timing=False, b_sends=True):
    oa, ob = {}, {}
    sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()
    ta = threading.Thread(target=station, args=(va, sa, seqs[0], h, b, dl, block, mode, oa, iters, timing))
    tb = threading.Thread(target=station, args=(vb, sb, seqs[1], h, b, dl, block, mode, ob, iters, timing, b_sends))
    ta.start()
    tb.start()
    ta.join(150)
    tb.join(150)
    if ta.is_alive() or tb.is_alive():
        print(f"  a station thread is still running after 150 s (A {ta.is_alive()}, B {tb.is_alive()}): its stack",
              flush=True)
        faulthandler.dump_traceback(all_threads=True)
        os._exit(3)
    return oa, ob


rng = np.random.default_rng(12)
# (rows per request, temperatures, block verification, draft logits)
CASES = [([5], [1.0], True, True), ([5], [0.0], True, True), ([5, 3, 5], [1.0, 0.0, 1.0], True, True),
         ([5] * 4, [1.0] * 4, True, True), ([5] * 8, [1.0, 0.0] * 4, True, True), ([5, 2], [1.0, 1.0], False, True),
         ([5] * 4, [1.0, 0.0, 1.0, 1.0], False, True), ([5, 4], [1.0, 1.0], True, False), ([5], [1.0], False, False)]
seq_a = torch.zeros(1, dtype=torch.int64, device=dev)
seq_b = torch.zeros(1, dtype=torch.int64, device=dev)
t1 = time.time()
phase("vsx's build (load_inline, about 45 s the first time) and load", 300)
vsplit.vsx_module("/duo-src")
phase(f"the loopback pair (two loopback queue pairs, proxies on cores {CORES})", 60)
cw = vsplit.CudaWire.loopback_pair(64, H2, dev, seq_a.data_ptr(), seq_b.data_ptr(), cores=CORES)
print(f"(head and halves in {t1 - t0:.1f} s; vsx built and the loopback pair connected in {time.time() - t1:.1f} s)",
      flush=True)
wires = {"torch": (vsplit.TorchWire.pair(), (None, None)), "cuda": (cw, (seq_a, seq_b))}
for wname, ((wa, wb), seqs) in wires.items():
    if wname not in PARTS:
        continue
    phase(f"paths S and G over the {wname} wire, {len(CASES)} batches", 300)
    va = vsplit.VSplit(_LS(0, seqs[0]), weight=W, wire=wa, me=0)
    vb = vsplit.VSplit(_LS(1, seqs[1]), weight=W, wire=wb, me=1)
    agree, one, msgs = 0, 0, []
    n_runs = 0
    for ci, (n_rows, temps, block, has_dl) in enumerate(CASES):
        T = sum(n_rows)
        h = torch.randn(T, K, device=dev).to(torch.bfloat16)
        full = F.linear(h, W)
        b = batch(n_rows, temps, rng, full)
        dl = None
        if has_dl:
            dl = type("DL", (), {})()
            dl.values, dl.row_mapping = (torch.randn(b["max_reqs"], S, V, device=dev) * 2).to(torch.bfloat16), None
        ref = run_rs(b, full, dl, block)                    # one station (also the kernels' first compiles)
        torch.cuda.synchronize()
        print(f"  [{time.time() - _T0:6.1f} s] {wname} batch {ci}: rows {n_rows}, temperatures {temps}, block "
              f"verification {block}, draft logits {has_dl}", flush=True)
        for mode in ("S", "G"):
            n_runs += 1
            oa, ob = two(va, vb, seqs, h, b, dl, block, mode)
            if "res" not in oa or "res" not in ob:
                msgs.append(f"{mode} case {ci}: {oa.get('err', '')[-500:]} {ob.get('err', '')[-500:]}")
                continue
            la, sA, nA = oa["res"]
            lb, sB, nB = ob["res"]
            same = valid(sA, nA) == valid(sB, nB) and torch.equal(nA, nB)
            if mode == "G":
                same &= torch.equal(bits(la), bits(lb))
            agree += same
            if not same:
                msgs.append(f"{mode} case {ci} rows {n_rows}: A {valid(sA, nA)} B {valid(sB, nB)}")
            one += valid(sA, nA) == valid(*ref) and (mode == "S" or torch.equal(bits(la), bits(full)))
    check(f"{wname} wire: both stations' sampled tokens and counts equal (and path G's logits), {n_runs} runs",
          agree == n_runs, "; ".join(msgs[:3]))
    # every batch here has T >= 2, where VS1 measured the half heads giving the full head's bits: any difference from
    # one station's full head + sampler is the protocol's
    check(f"{wname} wire: both stations equal to one station's full head + sampler (T >= 2, as VS1), {n_runs} runs",
          one == n_runs, f"{one} of {n_runs}")
    if wname == "cuda":
        s = cw[0].status.tolist(), cw[1].status.tolist()
        ok = all(x[0] == 0 and x[2] == 0 and x[3] == x[4] for x in s) and s[0][3] == s[1][4]
        check("cuda wire: no timeouts, no lost rings, every message sent was received", ok,
              f"A {cw[0].line()}; B {cw[1].line()}")

if "i8" in PARTS:
    phase("the int8 copy of the head, by halves", 300)
    from k31_engine import w8i
    wi = w8i.I8W(W)
    pa, pb = wi.part(0, H2), wi.part(H2, V)
    bad = []
    for T in range(1, 17):
        h = torch.randn(T, K, device=dev).to(torch.bfloat16)
        full = wi(h)
        for p_, lo in ((pa, 0), (pb, H2)):
            o = slot[:T * H2].view(T, H2)
            p_(h, out=o)
            if not torch.equal(bits(o), bits(full[:, lo:lo + H2])):
                bad.append((T, lo))
    check("i8: a half of the int8 head = the whole int8 head's rows, bit for bit, T 1-16", not bad, str(bad[:6]))

    def gemv_us(fn, calls=10):
        fn()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(calls):
                fn()
        ts = []
        for _ in range(25):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            gr.replay()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3 / calls)
        return statistics.median(ts[5:])

    for T in (4, 5, 10, 16):
        h = torch.randn(T, K, device=dev).to(torch.bfloat16)
        o, of = slot[:T * H2].view(T, H2), torch.empty(T, V, dtype=torch.bfloat16, device=dev)
        print(f"  i8 times T {T:2d}, us: BF16 head {gemv_us(lambda: torch.mm(h, W.t(), out=of)):.1f}, BF16 half "
              f"{gemv_us(lambda: torch.mm(h, W[:H2].t(), out=o)):.1f}, int8 head {gemv_us(lambda: wi(h, out=of)):.1f}, "
              f"int8 half {gemv_us(lambda: pa(h, out=o)):.1f}", flush=True)
    va = vsplit.VSplit(_LS(0, seq_a), weight=W, wire=cw[0], me=0, i8=wi)
    vb = vsplit.VSplit(_LS(1, seq_b), weight=W, wire=cw[1], me=1, i8=wi)
    ok, msgs = True, []
    for n_rows in ([5], [5, 5, 5], [5] * 4):                 # (20 rows: eager, and still the GEMV's)
        h = torch.randn(sum(n_rows), K, device=dev).to(torch.bfloat16)
        full = wi(h, gemv=True) if sum(n_rows) <= vsplit.I8_ROWS else F.linear(h, W)
        b = batch(n_rows, [1.0] * len(n_rows), rng, full)
        dl = type("DL", (), {})()
        dl.values, dl.row_mapping = (torch.randn(b["max_reqs"], S, V, device=dev) * 2).to(torch.bfloat16), None
        ref = valid(*run_rs(b, full, dl, True))
        for mode in ("G", "S"):
            oa, ob = two(va, vb, (seq_a, seq_b), h, b, dl, True, mode)
            if "res" not in oa or "res" not in ob:
                ok = False
                msgs.append(f"{mode} {n_rows}: {oa.get('err', '')[-300:]} {ob.get('err', '')[-300:]}")
                continue
            (la, sA, nA), (lb, sB, nB) = oa["res"], ob["res"]
            good = valid(sA, nA) == valid(sB, nB) == ref and \
                (mode == "S" or (torch.equal(bits(la), bits(full)) and torch.equal(bits(lb), bits(full))))
            ok &= good
            if not good:
                msgs.append(f"{mode} {n_rows}")
    check("i8: paths G and S on int8 halves: both stations' logits and tokens = the whole int8 head's", ok, "; ".join(msgs))
    if vsplit.DRAFT:
        class _Drafter:
            logits_processor = type("LP", (), dict(scale=1.0, soft_cap=None, org_vocab_size=V))()

            def compute_draft_logits(self, h):
                raise RuntimeError("the whole head ran")
        ms = []
        for v_ in (va, vb):
            ms.append(_Drafter())
            v_.bind_draft(ms[-1], wi)
        sa, sb = torch.cuda.Stream(), torch.cuda.Stream()

        def both(fa, fb):
            """One draft step of both stations, A's work enqueued first (its wait spins until B's message comes)."""
            for seq_, st_, f_ in ((seq_a, sa, fa), (seq_b, sb, fb)):
                with torch.cuda.stream(st_):
                    seq_.add_(1)
                    f_()
            torch.cuda.synchronize()

        ok, msgs = True, []
        for T in (4, 8, 16):
            h = torch.randn(T, K, device=dev).to(torch.bfloat16)
            full = wi(h)
            res = [None, None]

            def run(i):
                res[i] = ms[i].compute_draft_logits(h)
            both(lambda: run(0), lambda: run(1))
            if not all(torch.equal(bits(r), bits(full)) for r in res):
                ok = False
                msgs.append(f"eager T {T}")
            grs, outs = [], []
            for i, st_ in enumerate((sa, sb)):
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=st_):
                    outs.append(ms[i].compute_draft_logits(h))
                grs.append(gr)
            same = True
            for k in range(40):
                h.copy_(torch.randn(T, K, device=dev).to(torch.bfloat16))
                torch.cuda.synchronize()
                both(grs[0].replay, grs[1].replay)
                same &= torch.equal(bits(outs[0]), bits(outs[1])) and torch.equal(bits(outs[0]), bits(wi(h)))
            if not same:
                ok = False
                msgs.append(f"graphs T {T}")
        bad = cw[0].failure() or cw[1].failure()
        check("i8: the drafter's head by halves, eager and 40 graph replays at T 4 / 8 / 16: both stations = the whole "
              "int8 head", ok and bad is None, f"{'; '.join(msgs)} {bad or ''}")
        del grs, outs
        # ---- the drafter's candidates (K31_DRAFT_CAND): each station finds its half's, the candidates cross, both draft
        if os.path.exists("/engine/band/libdraftcand.so"):
            from k31_engine import draftcand as C
            n, SLOTS = 4, 4
            sts = [C.State(dev) for _ in range(3)]               # A, B, one station with the whole head
            w1 = (torch.randn(V, 512, device=dev) * 0.15).to(torch.bfloat16)
            w2 = (torch.randn(V, 512, device=dev) * 0.15).to(torch.bfloat16)
            ids = torch.randint(0, V, (64,), device=dev).int()
            anchor = torch.arange(SLOTS, device=dev) * n
            temp, seeds = torch.ones(SLOTS, device=dev), torch.arange(SLOTS, device=dev) * 977 + 5
            topp, topk = torch.ones(SLOTS, device=dev), torch.full((SLOTS,), 1 << 30, dtype=torch.int32, device=dev)
            ok, msgs = True, []
            for k in range(24):
                R = (1, 2, 4)[k % 3]
                topp.fill_((1.0, 0.9)[k % 2])
                idx = torch.arange(R, device=dev).repeat_interleave(n)
                pos = torch.randint(100, 9000, (R * n,), device=dev)
                h = (torch.randn(R * n, K, device=dev) * 2).to(torch.bfloat16)
                got = []
                for i in (2, 0, 1):
                    got.append((torch.zeros((SLOTS, n), dtype=torch.int64, device=dev),
                                torch.full((SLOTS, n, V), 7.0, dtype=torch.bfloat16, device=dev)))
                C.select(sts[2], wi(h), idx, got[0][1])
                size = C.half_bytes(sts[2], R * n)
                slots = [w_.c_slots(size) for w_ in cw]

                def cross(i):
                    C.select_half(sts[i], (va, vb)[i].draft_half(h), (va, vb)[i].lo, idx, got[1 + i][1], slots[i][0])
                    cw[i].c_exchange(size)
                both(lambda: cross(0), lambda: cross(1))
                # (one after the other: one conversation's kernel wants the whole GPU to itself, and here it is shared)
                for i, at in ((2, None), (0, slots[0]), (1, slots[1][::-1])):
                    g_ = got[0] if i == 2 else got[1 + i]
                    C.draft(sts[i], R, w1, w2, ids, anchor, g_[0], idx, pos, temp, seeds, topp, topk, g_[1], at)
                    torch.cuda.synchronize()
                for i in (1, 2):
                    if not (torch.equal(got[i][0], got[0][0]) and torch.equal(bits(got[i][1]), bits(got[0][1]))):
                        ok = False
                        msgs.append(f"round {k} R {R} station {'AB'[i - 1]}")
            bad = cw[0].failure() or cw[1].failure()
            check("i8: the drafter's candidates by halves, 24 rounds of 1, 2 and 4 conversations: both stations' tokens and "
                  "rows = one station's", ok and bad is None and int(sts[0].err) + int(sts[1].err) == 0,
                  f"{'; '.join(msgs[:5])} {bad or ''}")
            del sts, w1, w2, got
    if vsplit.MLP0:
        # ---- the dense layer's MLP by halves (K31_LS_MLP0, docs/mlp0.md)
        from k31_engine import mlp0, shhalf
        units, beta, lbeta = 33792, 4.0, 25.0
        wg = w8i.I8W((torch.randn(2 * units, K, device=dev) * 0.012).to(torch.bfloat16))
        wd = w8i.I8W((torch.randn(K, units, device=dev) * 0.006).to(torch.bfloat16))
        hs = [mlp0.Half(wg, wd, beta, lbeta, e) for e in (0, 1)]

        def whole(x):
            gu = wg(x).float()
            g_, u_ = gu[:, :units], gu[:, units:]
            return wd((beta * torch.tanh(g_ / beta) * torch.sigmoid(g_) * lbeta * torch.tanh(u_ / lbeta)).to(torch.bfloat16))
        sa, sb = torch.cuda.Stream(), torch.cuda.Stream()

        def both0(fa, fb):
            for seq_, st_, f_ in ((seq_a, sa, fa), (seq_b, sb, fb)):
                with torch.cuda.stream(st_):
                    seq_.add_(1)
                    f_()
            torch.cuda.synchronize()

        def one(i, x, y):
            mine = cw[i].m_slot(x.shape[0], K, dev)
            hs[i](x, mine)
            cw[i].m_exchange(x.shape[0], mine, y)

        ok, worst, msgs = True, 0.0, []
        for T in (1, 5, 8):
            x = torch.randn(T, K, device=dev).to(torch.bfloat16)
            ys = [torch.zeros_like(x) for _ in range(2)]
            both0(lambda: one(0, x, ys[0]), lambda: one(1, x, ys[1]))
            ref = whole(x).float()
            same = torch.equal(bits(ys[0]), bits(ys[1]))
            worst = max(worst, float((ys[0].float() - ref).norm() / ref.norm()))
            grs = []
            for i, st_ in enumerate((sa, sb)):
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=st_):
                    one(i, x, ys[i])
                grs.append(gr)
            for k in range(30):
                x.copy_(torch.randn(T, K, device=dev).to(torch.bfloat16))
                torch.cuda.synchronize()
                both0(grs[0].replay, grs[1].replay)
                same &= torch.equal(bits(ys[0]), bits(ys[1]))
                ref = whole(x).float()
                worst = max(worst, float((ys[0].float() - ref).norm() / ref.norm()))
            if not same:
                ok = False
                msgs.append(f"T {T}")
        bad = cw[0].failure() or cw[1].failure()
        check("i8: the dense layer's MLP by halves, eager and 30 graph replays at T 1 / 5 / 8: both stations the same rows, "
              "within 0.5% of the whole int8 MLP", ok and bad is None and worst < 5e-3,
              f"{worst:.2e} {'; '.join(msgs)} {bad or ''}")
        x, y, act = (torch.randn(5, n, device=dev).to(torch.bfloat16) for n in (K, K, units // 2))
        L = shhalf._lib()
        row = []
        for nw, cs in ((8, 1), (8, 2), (16, 1), (16, 2)):
            f = lambda: L.shi8_gu(torch.cuda.current_stream().cuda_stream, hs[0].wg, hs[0].sg, hs[0].wu, hs[0].su,   # noqa: E731
                                  hs[0].kg, x.data_ptr(), act.data_ptr(), 5, units // 2, K, beta, lbeta, nw, cs, 0)
            if f() == 0:
                row.append(f"gate/up {nw},{cs} {gemv_us(f):.1f}")
        for nw, cs in ((8, 2), (8, 3), (8, 4), (16, 1), (16, 2), (16, 3)):
            f = lambda: L.shi8_dn(torch.cuda.current_stream().cuda_stream, hs[0].wd, hs[0].sd, hs[0].kd, act.data_ptr(),  # noqa: E731
                                  y.data_ptr(), 5, K, units // 2, nw, cs, 0)
            if f() == 0:
                row.append(f"down {nw},{cs} {gemv_us(f):.1f}")
        print("  i8: the dense layer's MLP, a station's half at T 5, us: " + ", ".join(row) +
              f"; the two as configured {gemv_us(lambda: hs[0](x, y)):.1f}", flush=True)
        del wg, wd, hs, grs
    if vsplit.DRAFT_MLP:
        # ---- the drafter's MLPs by halves (K31_LS_DRAFT_MLP): five layers, an exchange each, in one graph a station
        from k31_engine import mlp0
        units = 14336
        ws = [(w8i.I8W((torch.randn(2 * units, K, device=dev) * 0.012).to(torch.bfloat16)),
               w8i.I8W((torch.randn(K, units, device=dev) * 0.012).to(torch.bfloat16))) for _ in range(5)]
        hs = [[mlp0.Half(g_, d_, 1e6, None, e) for g_, d_ in ws] for e in (0, 1)]
        sa, sb = torch.cuda.Stream(), torch.cuda.Stream()

        def whole5(x):
            for g_, d_ in ws:
                gu = g_(x).float()
                h_ = (torch.nn.functional.silu(gu[:, :units]) * gu[:, units:]).to(torch.bfloat16)
                x = (x.float() + d_(h_).float()).to(torch.bfloat16)
            return x

        def halves5(i, x):
            for tag, h_ in zip(vsplit.TAG_L, hs[i]):
                y = torch.empty_like(x)
                h_.send(x, cw[i].l_send(x.shape[0], K, tag))
                cw[i].l_sum(x.shape[0], K, y, tag)
                x = x + y
            return x

        ok, worst, msgs = True, 0.0, []
        for T in (4, 8):
            x = torch.randn(T, K, device=dev).to(torch.bfloat16)
            grs, outs = [], []
            for i, st_ in enumerate((sa, sb)):
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=st_):
                    outs.append(halves5(i, x))
                grs.append(gr)
            same = True
            for k in range(20):
                x.copy_(torch.randn(T, K, device=dev).to(torch.bfloat16))
                torch.cuda.synchronize()
                for seq_, st_, gr in ((seq_a, sa, grs[0]), (seq_b, sb, grs[1])):
                    with torch.cuda.stream(st_):
                        seq_.add_(1)
                        gr.replay()
                torch.cuda.synchronize()
                ref = whole5(x).float()
                same &= torch.equal(bits(outs[0]), bits(outs[1]))
                worst = max(worst, float((outs[0].float() - ref).norm() / ref.norm()))
            if not same:
                ok = False
                msgs.append(f"T {T}")
        bad = cw[0].failure() or cw[1].failure()
        check("i8: the drafter's five MLPs by halves, 20 graph replays at T 4 / 8: both stations the same rows, within 0.3% of the "
              "whole ones", ok and bad is None and worst < 3e-3, f"{worst:.2e} {'; '.join(msgs)} {bad or ''}")
        x, y = torch.randn(4, K, device=dev).to(torch.bfloat16), torch.empty(4, K, dtype=torch.bfloat16, device=dev)
        act = torch.empty(4, units, dtype=torch.bfloat16, device=dev)
        gu = torch.empty(4, 2 * units, dtype=torch.bfloat16, device=dev)

        def served():
            for g_, d_ in ws:
                g_(x, out=gu)
                torch.ops._C.silu_and_mul(act, gu)
                d_(act, out=y)

        def halved():
            for h_ in hs[0]:
                h_(x, y)
        print(f"  i8: a drafter MLP at T 4, us: whole {gemv_us(served) / 5:.1f}, a station's half {gemv_us(halved) / 5:.1f} "
              f"(+ the exchange)", flush=True)
        del ws, hs, grs, outs
    del wi, pa, pb, va, vb

# times over the CUDA wire: back-to-back steps, each station in step with its own GPU work, failures checked per step
if "times" in PARTS:
    phase("times over the CUDA wire", 300)
    va = vsplit.VSplit(_LS(0, seq_a), weight=W, wire=cw[0], me=0)
    vb = vsplit.VSplit(_LS(1, seq_b), weight=W, wire=cw[1], me=1)
    for R in (1, 4, 8):
        n_rows = [5] * R
        T = 5 * R
        h = torch.randn(T, K, device=dev).to(torch.bfloat16)
        full = F.linear(h, W)
        b = batch(n_rows, [1.0] * R, rng, full)
        dl = type("DL", (), {})()
        dl.values, dl.row_mapping = (torch.randn(b["max_reqs"], S, V, device=dev) * 2).to(torch.bfloat16), None
        st = torch.cuda.Stream()
        ref_sp = []
        with torch.cuda.stream(st):
            for i in range(25):
                torch.cuda._sleep(PREROLL)
                e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                e0.record()
                lg = F.linear(h, W)
                e1.record()
                run_rs(b, lg, dl, True)
                e2.record()
                ref_sp.append((e0, e1, e2))
                st.synchronize()
        rh = statistics.median(a.elapsed_time(m) * 1e3 for a, m, _ in ref_sp[5:])
        rsm = statistics.median(m.elapsed_time(z) * 1e3 for _, m, z in ref_sp[5:])
        row = [f"one station: head {rh:.0f} us, sampler {rsm:.0f} us"]
        for mode in ("G", "S"):
            oa, ob = two(va, vb, (seq_a, seq_b), h, b, dl, True, mode, iters=25, timing=True)
            fail = oa.get("fail") or ob.get("fail") or oa.get("err") or ob.get("err")
            if fail or "spans" not in oa or len(oa["spans"]) < 25:
                check(f"times T {T} path {mode}: 25 back-to-back steps without a lost message", False, str(fail)[-400:])
                continue
            hs = statistics.median(x[0] for x in oa["spans"][5:])
            ss = statistics.median(x[1] for x in oa["spans"][5:])
            hh = statistics.median(oa["host"][5:])
            row.append(f"path {mode}: head{' + exchange' if mode == 'G' else ''} {hs:.0f} us, sampler"
                       f"{' + exchanges' if mode == 'S' else ''} {ss:.0f} us (host enqueue {hh:.0f} us)")
        print(f"  times T {T:2d} (block verification, draft logits, temperature 1; both stations share this GPU, so "
              f"their half heads overlap): " + "; ".join(row), flush=True)
    s_ = cw[0].status.tolist(), cw[1].status.tolist()
    check("times: no timeouts, no lost rings over all back-to-back steps", all(x[0] == 0 and x[2] == 0 for x in s_),
          f"A {cw[0].line()}; B {cw[1].line()}")

# host time and launches per station-step, one thread (no GIL contention between the simulated stations): station A's
# whole step is enqueued, then B's (every exchange kernel is asynchronous: A's waits spin on the GPU until B's sends
# run), against one station's full head + stock sampler; launches counted with torch's profiler
if "host" in PARTS:
    phase("host enqueue and launches per step, one thread", 300)
    from torch.profiler import ProfilerActivity, profile
    va = vsplit.VSplit(_LS(0, seq_a), weight=W, wire=cw[0], me=0)
    vb = vsplit.VSplit(_LS(1, seq_b), weight=W, wire=cw[1], me=1)

    streams = (torch.cuda.Stream(), torch.cuda.Stream())     # each station's own stream: on one stream A's wait
                                                             # would hold B's send behind it until the timeout (VS2d)

    def one_step(mode, h, b, dl):
        if mode == "one":
            t = time.perf_counter()
            lg = F.linear(h, W)
            run_rs(b, lg, dl, True)
            return [(time.perf_counter() - t) * 1e6]
        out = []
        torch.cuda.synchronize()
        for vs, seq, st_ in ((va, seq_a, streams[0]), (vb, seq_b, streams[1])):
            with torch.cuda.stream(st_):
                seq.add_(1)
                t = time.perf_counter()                      # (a host sync inside a station's step would stall
                vsplit._TL.vs = vs                           # here until its wait timed out: B is enqueued after A)
                vs.step, vs.s_calls = mode, 0
                lg = vs.logits_S(h) if mode == "S" else vs.logits_G(h)
                run_rs(b, lg, dl, True)
                vs.step = None
                vsplit._TL.vs = None
                out.append((time.perf_counter() - t) * 1e6)
        return out

    for R in (1, 4, 8):
        T = 5 * R
        h = torch.randn(T, K, device=dev).to(torch.bfloat16)
        b = batch([5] * R, [1.0] * R, rng, F.linear(h, W))
        dl = type("DL", (), {})()
        dl.values, dl.row_mapping = (torch.randn(b["max_reqs"], S, V, device=dev) * 2).to(torch.bfloat16), None
        row = []
        for mode in ("one", "G", "S"):
            hs = []
            for i in range(30):
                torch.cuda.synchronize()
                hs.append(one_step(mode, h, b, dl)[0])
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                one_step(mode, h, b, dl)
                torch.cuda.synchronize()
            nk = sum(1 for e in prof.events() if e.device_type.name == "CUDA")
            nk = nk if mode == "one" else nk // 2               # (both stations' steps were profiled)
            row.append(f"{mode} {statistics.median(hs[5:]):.0f} us host, {nk} kernels")
        print(f"  host T {T:2d}: " + "; ".join(row), flush=True)
    bad = cw[0].failure() or cw[1].failure()
    check("host: no lost message over the one-thread steps", bad is None, str(bad))

# a send that never comes: A's wait must end at the timeout (2 s here) and the wire must report it
if "timeout" in PARTS:
    phase("timeout check: B skips its send of one step", 60)
    vsplit.TIMEOUT_NS = 2_000_000_000
    va = vsplit.VSplit(_LS(0, seq_a), weight=W, wire=cw[0], me=0)
    vb = vsplit.VSplit(_LS(1, seq_b), weight=W, wire=cw[1], me=1)
    cw[0].failure()                                        # (the report starts from here)
    h = torch.randn(5, K, device=dev).to(torch.bfloat16)
    b = batch([5], [1.0], rng, F.linear(h, W))
    t_w = time.time()
    oa, ob = two(va, vb, (seq_a, seq_b), h, b, None, True, "G", b_sends=False)
    waited = time.time() - t_w
    bad = cw[0].failure()
    check("timeout: A's wait for a message B never sent ends at the timeout (2 s) and the wire reports it",
          "err" not in oa and 1.5 < waited < 10 and bad is not None and "1 timeouts" in bad,
          f"waited {waited:.1f} s; report: {bad}; {oa.get('err', '')[-300:]}")

faulthandler.cancel_dump_traceback_later()
for w in cw:
    w.lnk.lk.duo_proxy_stop(w.proxy)
print("VSPLIT GPU: " + ("ALL PASS" if not fails else f"FAIL {fails}"), flush=True)
sys.exit(1 if fails else 0)
