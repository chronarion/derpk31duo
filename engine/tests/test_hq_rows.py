"""Unit HQROWS (timing, and the bits of the ring choice; docs/hq-rows.md): how duo/hq.cu's merged kernel (k_hq: the router's
sums, the latent down, the shared half's gate/up) and the half's down (k_hqd) grow with a call's rows as 1.9 serves them
(K31_HQ: 1-8 rows; more rows take the kernels of before), on one GB300, on weights not in the L2 (LY layers in turn):
  bits    T = 1-8: ring 2 and ring 3 (the copies in flight a block) give the same bits: the router's sums, the latent rows,
          MegaMoE's MXFP8 rows, the act, the down
  alone   T = 1-8, ring 3 (served) and 2: k_hq's own clocks (us after h: router sums, latent rows, end) and its trace's
          duration; k_hqd's; and their byte floor (tests/hqfloor.cu: the same copies of the same weights, no math)
  beside  T = 5-8, ring 3 and 2: with the routing front's block launched first beside it on a side stream, as served
          (K31_HQ_EARLY, K31_CARVEOUT=1): k_hq's end and the front's, from k_hq's start
Its own readings and verdicts last ("HQROWS ..."): it runs in the image, nothing is computed on the host.
   python3 tests/test_hq_rows.py      (mounts: /engine, /duo; HQFLOOR_LIB: libhqfloor.so; SECTIONS)      ("HQROWS: ALL PASS")"""
import ctypes
import os
import statistics
import sys
import threading
import time
import types

sys.path.insert(0, "/engine")
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
os.environ["K31_SHARED_I8"] = "1"
os.environ.update(K31_STAGER_STAGES="3", K31_CARVEOUT="1")
os.environ.setdefault("K31_PDL", "1")
os.environ["K31_MEGAMOE_NOPREP"], os.environ["K31_NOPREP_FRONT"], os.environ["K31_STAGE_ALL"] = "1", "1", "1"
import torch  # noqa: E402

from k31_engine import hq, shhalf, w8i  # noqa: E402

SECTIONS = (os.environ.get("SECTIONS") or "bits alone beside").split()
LY = int(os.environ.get("NL", "20"))
FLOOR = os.environ.get("HQFLOOR_LIB", "/out/libhqfloor.so")
E, H, LAT, I = 896, 7168, 3584, 6144
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(5)
fails = []
R_ = {}                                                # readings for the verdicts: (section, T, ring, what) -> us
t00 = time.time()
WATCHDOG = float(os.environ.get("WATCHDOG", "240"))
_PROG = {"t": time.time(), "at": "start"}


def progress(at):
    _PROG["t"], _PROG["at"] = time.time(), at


def _watch():
    while True:
        time.sleep(5)
        if time.time() - _PROG["t"] > WATCHDOG:
            print(f"HQROWS WATCHDOG: no progress for {WATCHDOG:.0f} s after '{_PROG['at']}': the process ends", flush=True)
            print("HQROWS: FAILED: watchdog", flush=True)
            os._exit(3)


threading.Thread(target=_watch, daemon=True).start()


def check(name, ok, more=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + more if more else ''}", flush=True)
    if not ok:
        fails.append(name)


# the weights, as tests/test_hq_gpu.py makes them
rnd = lambda n, k: (torch.randn(n, k, device=dev, generator=g) * k ** -0.5).to(torch.bfloat16)  # noqa: E731
src = (torch.randn(8, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
WR = [rnd(E, H) for _ in range(2)]
PR = [hq.pack_router(WR[l % 2]).clone() for l in range(LY)]
LD = [w8i.I8W(rnd(LAT, H)) for _ in range(LY)]
HF = []
for l in range(LY):
    m = types.SimpleNamespace(gate_up_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(rnd(2 * I, H)),)),
                              down_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(rnd(H, I)),)),
                              act_fn=types.SimpleNamespace(beta=4.0, linear_beta=25.0))
    HF.append(shhalf.HalfI8(m, l % 2))
    progress("weights")
ctr = torch.zeros(1, dtype=torch.int64, device=dev)
word = torch.zeros(2, dtype=torch.int64, device=dev)
WORDS = (word.data_ptr() + 8, ctr.data_ptr(), 9)
hq.lib()
assert hq.lib().hq_carveout(100) == 0
_, FXS, CNTB, PARTS = hq._LIB["layout"]
tm = torch.zeros(4 * 4096, dtype=torch.int64, device=dev)
keep = []
q = statistics.median


def graph_times(body, reps=40):
    """(the graph's replays' us, the trace's kernels: [(start ns, end ns, name)]) of body() captured once"""
    body()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        body()
    for _ in range(3):
        gr.replay()
    torch.cuda.synchronize()
    tm.zero_()
    n0 = int(ctr[0])
    t = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        b.synchronize()
        t.append(a.elapsed_time(b) * 1000.0)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            gr.replay()
            torch.cuda.synchronize()
    ev = sorted((e.start_ns(), e.start_ns() + e.duration_ns(), e.name()) for e in prof.profiler.kineto_results.events()
                if e.duration_ns() > 0)
    del gr
    progress("a graph")
    return t, ev, n0


def clocks(n0, reps):
    """k_hq's own clocks of the replays: (router sums, latent rows, end) us after h, medians"""
    v = tm.view(-1, 4).cpu()
    rows = [v[k % 4096].tolist() for k in range(n0 + 1, n0 + 1 + reps)]
    d = [[(r[i] - r[0]) / 1e3 for i in (1, 2, 3)] for r in rows if min(r) > 0]
    return [q([r[i] for r in d]) if d else float("nan") for i in range(3)]


def dur(ev, name, not_name="\0"):
    v = [(e[1] - e[0]) / 1e3 for e in ev if name in e[2] and not_name not in e[2]]
    return q(v) if v else float("nan")


xq = torch.zeros(16, LAT, dtype=torch.uint8, device=dev)
xs = torch.zeros(16, LAT // 128, dtype=torch.int32, device=dev)
HS = {T: [torch.empty(T, H, dtype=torch.bfloat16, device=dev) for _ in range(LY)] for T in range(1, 9)}


def section_bits():
    """ring 2 against ring 3: every output bit for bit, T 1-8 (the ring changes when copies are asked, not what is added)"""
    bad = []
    for T in range(1, 9):
        x = src[:T].contiguous()
        out = {}
        for ring in (3, 2):
            o = []
            for l in range(3):
                xq_, xs_ = torch.zeros_like(xq), torch.zeros_like(xs)
                acc, y, act = hq.launch(x * (1.0 + l), PR[l], LD[l], HF[l], xq_, xs_, pdl=False, ring=ring)
                sums = acc[:T].clone()
                acc.zero_()
                dn = hq.down(HF[l], act, pdl=False, ring=ring)
                o += [sums, y.clone(), xq_[:T].clone(), xs_[:T].clone(), act.clone(), dn.clone()]
            out[ring] = o
        if not all(torch.equal(a, b) for a, b in zip(out[3], out[2])):
            bad.append(T)
        progress(f"bits T {T}")
    R_["bits"] = not bad
    check("ring 2 = ring 3 bit for bit (the router's sums, the latent rows, the MXFP8 rows, the act, the down), T 1-8",
          not bad, f"T {bad} differ" if bad else "")


def section_alone():
    fl = ctypes.CDLL(FLOOR) if os.path.exists(FLOOR) else None
    if fl is not None:
        fl.hqfloor_launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2
        fl.hqfloor_down.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 4
    else:
        print(f"HQROWS: no {FLOOR}: the byte floors are not read", flush=True)
    for T in range(1, 9):
        for ring in (3, 2):
            def fwd(T=T, ring=ring):
                for l in range(LY):
                    ctr.add_(1)
                    torch.mul(src[:T], 1.0, out=HS[T][l])
                    acc, y, act = hq.launch(HS[T][l], PR[l], LD[l], HF[l], xq, xs, words=WORDS, times=tm.data_ptr(), ring=ring)
                    keep.extend([y, act])
                    keep.append(hq.down(HF[l], act, pdl=True, ring=ring))
            t, ev, n0 = graph_times(fwd)
            c = clocks(n0, len(t) * LY)
            R_[("alone", T, ring, "end")] = c[2]
            R_[("alone", T, ring, "k_hq")] = dur(ev, "k_hq", "k_hqd")
            R_[("alone", T, ring, "k_hqd")] = dur(ev, "k_hqd")
            print(f"HQROWS alone T={T} ring {ring}: k_hq after h: router sums {c[0]:.2f}, latent rows {c[1]:.2f}, end {c[2]:.2f} us; "
                  f"trace: k_hq {R_[('alone', T, ring, 'k_hq')]:.2f}, k_hqd {R_[('alone', T, ring, 'k_hqd')]:.2f} us", flush=True)
        if fl is not None:
            def flo(T=T):
                st = torch.cuda.current_stream().cuda_stream
                for l in range(LY):
                    hf = HF[l]
                    assert fl.hqfloor_launch(st, PR[l].data_ptr(), LD[l].q.data_ptr(), hf.wg, hf.wu, T, 3) == 0
                    assert fl.hqfloor_down(st, hf.w[1].q.data_ptr(), hf.kd, int(getattr(hf, "u0", hf.e * hq.NU)) // 32, T, 3) == 0
            t, ev, _ = graph_times(flo)
            R_[("floor", T, 3, "k_hq")], R_[("floor", T, 3, "k_hqd")] = dur(ev, "k_hqfloor"), dur(ev, "k_hqdfloor")
            print(f"HQROWS floor T={T}: the same copies, no math: k_hq's {R_[('floor', T, 3, 'k_hq')]:.2f}, k_hqd's "
                  f"{R_[('floor', T, 3, 'k_hqd')]:.2f} us", flush=True)


def section_beside():
    """the routing front's block first, on a side stream, then h and the kernel (K31_HQ_EARLY), as test_hq_gpu.py's fwd2"""
    from k31_engine import noprep
    assert noprep._flib().k31_front_carveout(100) == 0
    row = torch.full((E,), -1, dtype=torch.int32, device=dev)
    row[:300] = torch.arange(300, dtype=torch.int32, device=dev)
    bank = torch.full((E,), -1, dtype=torch.int32, device=dev)
    bias = torch.zeros(E, device=dev)
    pend = (torch.zeros(16, 16, dtype=torch.int32, device=dev), torch.zeros(16, 16, dtype=torch.int64, device=dev),
            torch.zeros(1, dtype=torch.int32, device=dev))
    stats, ti, tw = (torch.zeros(4, dtype=torch.int32, device=dev), torch.zeros(16, 16, dtype=torch.int64, device=dev),
                     torch.zeros(16, 16, device=dev))
    aux = torch.cuda.Stream(priority=-1)
    hq.scratch(dev)[0].zero_()
    for T in (5, 6, 7, 8):
        for ring in (3, 2):
            def fwd(T=T, ring=ring):
                main = torch.cuda.current_stream()
                for l in range(LY):
                    ctr.add_(1)
                    aux.wait_stream(main)                   # the front first (it polls), then h and the kernel
                    torch.mul(src[:T], 1.0, out=HS[T][l])
                    acc, y, act = hq.launch(HS[T][l], PR[l], LD[l], HF[l], xq, xs, words=WORDS, times=tm.data_ptr(), ring=ring)
                    with torch.cuda.stream(aux):
                        r = noprep.front_kernel(T, row, bank, 3, 428, 16, ti, tw, None, bias, True, 1.0, stats=stats, pend=pend,
                                                psrc=False, acc=(acc, hq.layout()))
                    keep.extend([y, act, *r])
                    main.wait_stream(aux)
            t, ev, n0 = graph_times(fwd)
            c = clocks(n0, len(t) * LY)
            h_, f_ = [e for e in ev if "k_hq" in e[2] and "k_hqd" not in e[2]], [e for e in ev if "front_kernel" in e[2]]
            m_ = min(len(h_), len(f_))
            kend = q([(a[1] - a[0]) / 1e3 for a in h_]) if h_ else float("nan")
            fend = q([(b[1] - a[0]) / 1e3 for a, b in zip(h_[:m_], f_[:m_])]) if m_ else float("nan")
            R_[("beside", T, ring, "end")], R_[("beside", T, ring, "k_hq")], R_[("beside", T, ring, "front")] = c[2], kend, fend
            print(f"HQROWS beside T={T} ring {ring}: k_hq after h: end {c[2]:.2f} us (router sums {c[0]:.2f}); trace, from k_hq's "
                  f"start: its end {kend:.2f}, the front's end {fend:.2f}; sums left {int((hq.scratch(dev)[0] != 0).sum())}",
                  flush=True)


def verdicts():
    """the registered predictions (tests' docstring / docs/hq-rows.md), read"""
    g_ = lambda *k: R_.get(k, float("nan"))   # noqa: E731
    if ("alone", 8, 3, "end") in R_:
        ends = [g_("alone", T, 3, "end") for T in range(1, 9)]
        print(f"HQROWS READING alone, ring 3, k_hq's end after h at T 1-8: " + " / ".join(f"{v:.2f}" for v in ends)
              + f" us: spread {max(ends) - min(ends):.2f} (predicted <= 2), T 8 - T 5 {ends[7] - ends[4]:+.2f} (<= 1.5); k_hqd "
              + " / ".join(f"{g_('alone', T, 3, 'k_hqd'):.2f}" for T in range(1, 9)) + " (7-9, spread <= 1)", flush=True)
        if ("floor", 5, 3, "k_hq") in R_:
            print(f"HQROWS READING byte floor (the same copies, no math), T 5: k_hq {g_('floor', 5, 3, 'k_hq'):.2f} against "
                  f"{g_('alone', 5, 3, 'k_hq'):.2f} us (math, h and the rows' ends: {g_('alone', 5, 3, 'k_hq') - g_('floor', 5, 3, 'k_hq'):+.2f};"
                  f" predicted <= 3.5); k_hqd {g_('floor', 5, 3, 'k_hqd'):.2f} against {g_('alone', 5, 3, 'k_hqd'):.2f}", flush=True)
        print(f"HQROWS READING ring 2 alone at T 8: k_hq's end {g_('alone', 8, 2, 'end'):.2f} against ring 3's "
              f"{g_('alone', 8, 3, 'end'):.2f} us (predicted within +1.5)", flush=True)
    if ("beside", 8, 3, "end") in R_:
        cl = {T: g_("beside", T, 3, "k_hq") - g_("alone", T, 3, "k_hq") for T in (5, 6, 7, 8)}
        fx = g_("beside", 8, 2, "k_hq") - g_("alone", 8, 3, "k_hq")
        print("HQROWS READING beside the front, ring 3, k_hq's trace duration over alone: " + ", ".join(
            f"T {T} {v:+.2f}" for T, v in cl.items()) + f" us (predicted T 5-7 within 1.5, T 8 +12 to +20); ring 2 at T 8 "
              f"{fx:+.2f} over ring 3 alone (predicted within 2.5)", flush=True)
        cliff = cl[8] >= 8.0 and all(abs(cl[T]) <= 3.0 for T in (5, 6, 7))
        bits = R_.get("bits")
        print(f"HQROWS VERDICT cliff: {'CONFIRMED' if cliff else 'NOT CONFIRMED'} (at 8 rows the merged kernel and the routing "
              f"front's block do not fit one SM's shared memory: {cl[8]:+.2f} us)", flush=True)
        print(f"HQROWS VERDICT ring 2 at 8 rows: {'GO' if cliff and fx <= 3.0 and bits else 'NO'} (beside the front {fx:+.2f} us "
              f"over ring 3 alone; bits {'equal' if bits else 'not read' if bits is None else 'DIFFER'})", flush=True)
    if ("floor", 5, 3, "k_hq") in R_:
        gap = g_("alone", 5, 3, "k_hq") - g_("floor", 5, 3, "k_hq")
        slope = (g_("alone", 8, 3, "k_hq") - g_("alone", 1, 3, "k_hq")) / 7
        print(f"HQROWS VERDICT math: at 5 rows k_hq is {gap:+.2f} us above its byte floor and grows {slope:+.2f} us a row alone: "
              f"{'its arithmetic (mma.sync, 8 columns whatever the rows) is not what grows' if slope <= 0.5 else 'it grows with rows'}"
              f"{'; little left for another form at 5 rows' if gap <= 3.5 else ''}", flush=True)


if __name__ == "__main__":
    print(f"HQROWS {torch.cuda.get_device_name(0)}; {LY} layers' weights in turn; sections {SECTIONS}; floor {FLOOR}", flush=True)
    for sec in SECTIONS:
        progress(f"section {sec}")
        globals()[f"section_{sec}"]()
        print(f"-- {sec} done at {time.time() - t00:.0f} s", flush=True)
    verdicts()
    print("HQROWS: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    sys.exit(1 if fails else 0)
