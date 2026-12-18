"""Unit PCSU (bits and timing; docs/hq.md, "h in pieces"): K31_HQ_PIECES (duo/hq.cu's k_hq<NU, true>) against off, on one
GB300, on weights not in the L2 (LY layers in turn), with the lockstep's arguments as 1.9 passes them (h's checksum over
the step's real rows, the latent rows' word, the phase stamps):
  bits    T 1-8, NU 3072 (two stations) and 2048 (three): on against off on five inputs (h x 1, 2, 3; x 4096; x 1e6: values
          past f16's range) and real rows T and T - 1: every output bit for bit (the router's sums, the latent rows, the
          MXFP8 rows, the act, the down, h's checksum, the rows' word); the stamps written and in order in both
  alone   T 1-8, off and on (in turn): the kernel's clocks (router sums, latent rows, end after h) and trace
  beside  T 5-7, off and on: the routing front's block launched first beside it, as served (K31_HQ_EARLY, K31_CARVEOUT=1):
          k_hq's end, the front's end
Its own readings and verdicts last ("PCSU ..."): it runs in the image, nothing is computed on the host.
   python3 tests/test_hq_pieces.py      (mounts: /engine, /duo; SECTIONS)      ("PCSU: ALL PASS")"""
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
os.environ["K31_HQ_PIECES"] = "0"                      # (each part sets it: hq.set_pieces)
import torch  # noqa: E402

from k31_engine import hq, shhalf, w8i  # noqa: E402

SECTIONS = (os.environ.get("SECTIONS") or "bits alone beside").split()
LY = int(os.environ.get("NL", "20"))
E, H, LAT, I = 896, 7168, 3584, 6144
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(5)
fails = []
R_ = {}
t00 = time.time()
WATCHDOG = float(os.environ.get("WATCHDOG", "240"))
_PROG = {"t": time.time(), "at": "start"}


def progress(at):
    _PROG["t"], _PROG["at"] = time.time(), at


def _watch():
    while True:
        time.sleep(5)
        if time.time() - _PROG["t"] > WATCHDOG:
            print(f"PCSU WATCHDOG: no progress for {WATCHDOG:.0f} s after '{_PROG['at']}': the process ends", flush=True)
            print("PCSU: FAILED: watchdog", flush=True)
            os._exit(3)


threading.Thread(target=_watch, daemon=True).start()


def check(name, ok, more=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + more if more else ''}", flush=True)
    if not ok:
        fails.append(name)


# the weights, as tests/test_hq_gpu.py makes them; the shared half of two stations (NU 3072) and of three (NU 2048)
rnd = lambda n, k: (torch.randn(n, k, device=dev, generator=g) * k ** -0.5).to(torch.bfloat16)  # noqa: E731
src = (torch.randn(8, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
WR = [rnd(E, H) for _ in range(2)]
PR = [hq.pack_router(WR[l % 2]).clone() for l in range(LY)]
LD = [w8i.I8W(rnd(LAT, H)) for _ in range(LY)]
MLP, HF = [], []
for l in range(LY):
    m = types.SimpleNamespace(gate_up_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(rnd(2 * I, H)),)),
                              down_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(rnd(H, I)),)),
                              act_fn=types.SimpleNamespace(beta=4.0, linear_beta=25.0))
    MLP.append(m)
    HF.append(shhalf.HalfI8(m, l % 2))
    progress("weights")
HF3 = [shhalf.HalfI8(MLP[l], l % 3, n_ranks=3) for l in range(3)]          # (NU 2048: the three-station form)
ctr = torch.zeros(1, dtype=torch.int64, device=dev)
word = torch.zeros(2, dtype=torch.int64, device=dev)
WORDS = (word.data_ptr() + 8, ctr.data_ptr(), 9)
assert hq.lib().hq_carveout(100) == 0
tm = torch.zeros(4 * 4096, dtype=torch.int64, device=dev)
keep = []
q = statistics.median
nan = float("nan")


def graph_times(body, reps=40):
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
    return [q([r[i] for r in d]) if d else nan for i in range(3)]


def dur(ev, name, not_name="\0"):
    v = [(e[1] - e[0]) / 1e3 for e in ev if name in e[2] and not_name not in e[2]]
    return q(v) if v else nan


xq = torch.zeros(16, LAT, dtype=torch.uint8, device=dev)
xs = torch.zeros(16, LAT // 128, dtype=torch.int32, device=dev)
HS = {T: [torch.empty(T, H, dtype=torch.bfloat16, device=dev) for _ in range(LY)] for T in range(1, 9)}
b16 = lambda t: t.contiguous().view(torch.int16)       # noqa: E731


def one(T, sc, real, hf, l, on, seq):
    """a call with the lockstep's arguments, then the down: every output, the checksum, the word; the stamps' order"""
    hq.set_pieces(on)
    x = (src[:T].float() * sc).to(torch.bfloat16)
    xq_, xs_ = torch.zeros_like(xq), torch.zeros_like(xs)
    cks = torch.zeros(2, dtype=torch.int64, device=dev)
    nrows = torch.full((1,), real, dtype=torch.int64, device=dev)
    st = torch.zeros(24, dtype=torch.int64, device=dev)
    ctr.fill_(seq)                                       # (the word is tag + 256 x the sequence: the same in a pair)
    word.zero_()
    acc, y, act = hq.launch(x, PR[l], LD[l], hf, xq_, xs_, pdl=False, cks=cks, nrows=nrows, words=WORDS,
                            stamps=st.data_ptr(), stamp_mask=0)
    sums = acc[:T].clone()
    acc.zero_()
    dn = hq.down(hf, act, pdl=False)
    torch.cuda.synchronize()
    s = st.tolist()
    order = 0 < s[0] <= s[16] and 0 < s[0] <= s[17] <= s[18]
    return [sums, b16(y), xq_[:T].clone(), xs_[:T].clone(), b16(act), b16(dn), cks.clone(), word[1:].clone()], order


def section_bits():
    bad, order_bad, seq = [], [], 1000
    for T in range(1, 9):
        for nu, halves in ((3072, HF), (2048, HF3)):
            for j, sc in enumerate((1.0, 2.0, 3.0, 4096.0, 1.0e6)):
                for real in sorted({T, max(T - 1, 1)}):
                    l, seq = j % len(halves), seq + 1
                    a, oa = one(T, sc, real, halves[l], l, False, seq)
                    b, ob = one(T, sc, real, halves[l], l, True, seq)
                    if not all(torch.equal(u, v) for u, v in zip(a, b)):
                        bad.append(f"T {T} NU {nu} x{sc:g} real {real}")
                    if not (oa and ob):
                        order_bad.append(f"T {T} NU {nu}")
        progress(f"bits T {T}")
    hq.set_pieces(False)
    R_["bits"] = not bad
    check("K31_HQ_PIECES=1 = 0 bit for bit (the router's sums, the latent rows, the MXFP8 rows, the act, the down, h's "
          "checksum, the rows' word; T 1-8, NU 3072 and 2048, five inputs, real rows T and T - 1)", not bad,
          "; ".join(bad[:6]))
    check("the phase stamps written and in order with it off and on (h ready <= router share, latent rows <= end)",
          not order_bad, "; ".join(order_bad[:4]))


def section_alone():
    for T in range(1, 9):
        for on in (False, True):
            def fwd(T=T, on=on):
                for l in range(LY):
                    ctr.add_(1)
                    torch.mul(src[:T], 1.0, out=HS[T][l])
                    acc, y, act = hq.launch(HS[T][l], PR[l], LD[l], HF[l], xq, xs, words=WORDS, times=tm.data_ptr())
                    keep.extend([y, act])
                    keep.append(hq.down(HF[l], act, pdl=True))
            hq.set_pieces(on)
            t, ev, n0 = graph_times(fwd)
            c = clocks(n0, len(t) * LY)
            hq.scratch(dev)[0].zero_()
            keep.clear()
            for k, x in zip(("sums", "lat", "end"), c):
                R_[("alone", T, on, k)] = x
            R_[("alone", T, on, "k_hq")] = dur(ev, "k_hq", "k_hqd")
            print(f"PCSU alone T={T} pieces {int(on)}: k_hq after h: router sums {c[0]:.2f}, latent rows {c[1]:.2f}, end "
                  f"{c[2]:.2f} us; trace: k_hq {R_[('alone', T, on, 'k_hq')]:.2f}, k_hqd {dur(ev, 'k_hqd'):.2f} us", flush=True)
    hq.set_pieces(False)


def section_beside():
    """the routing front's block first, on a side stream, then h and the kernel (K31_HQ_EARLY), as test_hq_rows.py's"""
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
    for T in (5, 6, 7):
        for on in (False, True):
            def fwd(T=T, on=on):
                main = torch.cuda.current_stream()
                for l in range(LY):
                    ctr.add_(1)
                    aux.wait_stream(main)                   # the front first (it polls), then h and the kernel
                    torch.mul(src[:T], 1.0, out=HS[T][l])
                    acc, y, act = hq.launch(HS[T][l], PR[l], LD[l], HF[l], xq, xs, words=WORDS, times=tm.data_ptr())
                    with torch.cuda.stream(aux):
                        r = noprep.front_kernel(T, row, bank, 3, 428, 16, ti, tw, None, bias, True, 1.0, stats=stats, pend=pend,
                                                psrc=False, acc=(acc, hq.layout()))
                    keep.extend([y, act, *r])
                    main.wait_stream(aux)
            hq.set_pieces(on)
            t, ev, n0 = graph_times(fwd)
            c = clocks(n0, len(t) * LY)
            keep.clear()
            h_, f_ = [e for e in ev if "k_hq" in e[2] and "k_hqd" not in e[2]], [e for e in ev if "front_kernel" in e[2]]
            m_ = min(len(h_), len(f_))
            kend = q([(a[1] - a[0]) / 1e3 for a in h_]) if h_ else nan
            fend = q([(b[1] - a[0]) / 1e3 for a, b in zip(h_[:m_], f_[:m_])]) if m_ else nan
            R_[("beside", T, on, "end")], R_[("beside", T, on, "k_hq")], R_[("beside", T, on, "front")] = c[2], kend, fend
            R_[("beside", T, on, "sums")] = c[0]
            print(f"PCSU beside T={T} pieces {int(on)}: k_hq after h: end {c[2]:.2f} us (router sums {c[0]:.2f}); trace, from "
                  f"k_hq's start: its end {kend:.2f}, the front's end {fend:.2f}; sums left {int((hq.scratch(dev)[0] != 0).sum())}",
                  flush=True)
    hq.set_pieces(False)


def verdicts():
    """the registered predictions (pcsu.sh's header, docs/hq.md), read"""
    g_ = lambda *k: R_.get(k, nan)   # noqa: E731
    d = lambda sec, T, k: g_(sec, T, True, k) - g_(sec, T, False, k)   # noqa: E731
    if ("alone", 8, True, "end") in R_:
        print("PCSU READING alone, on - off, us after h: end " + ", ".join(f"T {T} {d('alone', T, 'end'):+.2f}" for T in range(1, 9))
              + "; router sums " + ", ".join(f"T {T} {d('alone', T, 'sums'):+.2f}" for T in range(1, 9))
              + " (predicted end T 4 -0.5 to -1.0, T 5 -0.6 to -1.2, T 8 -1.0 to -1.6; sums at T 5 -0.7 to -1.4)", flush=True)
    if ("beside", 7, True, "front") in R_:
        print("PCSU READING beside the front, on - off: the front's end from k_hq's start " +
              ", ".join(f"T {T} {d('beside', T, 'front'):+.2f}" for T in (5, 6, 7)) + " us; k_hq's end after h " +
              ", ".join(f"T {T} {d('beside', T, 'end'):+.2f}" for T in (5, 6, 7)) + "; its trace " +
              ", ".join(f"T {T} {d('beside', T, 'k_hq'):+.2f}" for T in (5, 6, 7)) +
              " (predicted at T 5: the front's end -0.5 to -1.5, k_hq's end -0.5 to -1.2)", flush=True)
        bits = R_.get("bits")
        ok = bool(bits) and d("beside", 5, "front") <= -0.3 and d("beside", 5, "end") <= -0.3
        print(f"PCSU VERDICT pieces beside the front: {'GO' if ok else 'NO'} (T 5: the front's end {d('beside', 5, 'front'):+.2f} "
              f"us, k_hq's end {d('beside', 5, 'end'):+.2f}; bits {'equal' if bits else 'not read' if bits is None else 'DIFFER'};"
              f" GO at -0.3 / -0.3 or better with the bits equal: then the served window 9fn-PCS19)", flush=True)


if __name__ == "__main__":
    print(f"PCSU {torch.cuda.get_device_name(0)}; {LY} layers' weights in turn; sections {SECTIONS}", flush=True)
    for sec in SECTIONS:
        progress(f"section {sec}")
        globals()[f"section_{sec}"]()
        print(f"-- {sec} done at {time.time() - t00:.0f} s", flush=True)
    verdicts()
    print("PCSU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    sys.exit(1 if fails else 0)
