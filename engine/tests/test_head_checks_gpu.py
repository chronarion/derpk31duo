"""2.0 (B, and G's card answer) on one GB300 and its NIC in loopback: the head's checked messages as served (duo/vsx.cu's
ring_chunks and gather_chunks for path G, ring_chk and verdict_check for the verdict word, through libduolink's
proxies), two stations simulated in one process (vsplit.CudaWire.loopback_pair: a thread and a CUDA stream each, a proxy
each), at the real head width (a random BF16 head of 163,840 x 7,168), and faults made on purpose:
  ref         path G's message as sent equals vsplit's reference forms: the payload's sums by chunk, the head input's
              by chunk (and this station's own copy), meta, mcheck, seq; T 1, 2, 5, 13, 64; both stations' logits alike
              and equal to the two halves' products
  torn half   station A's next path G message leaves without its first 64 bytes (duo_proxy_tear on A's proxy): B's landing
              keeps an earlier step's bytes there under a fresh trailer, a torn landing made by the NIC itself. B counts a
              payload mismatch (kind 8), A nothing; B's logits differ from A's only in those 32 values
  flipped     A's message changed after its digest (the kernel's fault, K31_VSX_FAULT's gflip): B counts kind 8
  invalid     A's invalid flag (ginvalid): B counts a message marked invalid (kind 9)
  head        the stations' head inputs differ by one bit: both count a head input mismatch (kind 7)
  last layer  a lockstep message torn the same way: one layer's partials exchanged by duok.cu's x_send / x_recv over
              two more loopback queue pairs (as duo/test_xchg.py), A's message to B without its first 64 bytes. The
              exchange's own checks see nothing (its trailers carry the inputs' checksums, alike); the two sums differ in
              32 values; each station's head reads its own sum: both count a head input mismatch in that step's head
  verdict     a one-row step: the verdict word posted, the full head, the word checked; quiet when alike, both count kind
              7 when the head's rows differ, B counts kind 8 when A's word is flipped; its trailer as the reference
  watch       after each faulty step's work (the moment vLLM takes a step's output), duomode's broken() on the station
              that counted: the head's exchange failed, so its watch goes HOME and drops the step before its tokens
  card        G: the card's own answer to the ordering question on the loopback queue pairs (information, printed)
  cost        where path G's time goes, T 5, per station: A's send and B's receive each alone on its stream (the GPU busy
              before it, the message landed for the receive), in 1.9.1's form, the single digest's (70af462) and by
              chunks; a step's increment = the peer's send + this station's receive over 1.9.1's, gated at 4 us for the
              chunks; B192U2's whole-exchange span (both stations' GEMMs on this GPU) and the verdict's post and check
              alone, as information. SLEEP_CYCLES (100,000) the busy time before each piece
   python3 -I tests/test_head_checks_gpu.py     (mounts /engine, /duo-src, /duo; RDMA devices; host network)
                                                                                      ("HEAD CHECKS GPU: ALL PASS")"""
import ctypes
import faulthandler
import os
import statistics
import sys
import threading
import time
import types

_T0 = time.time()


def phase(name, budget_s):
    print(f"[{time.time() - _T0:6.1f} s] {name} (deadline {budget_s} s)", flush=True)
    faulthandler.cancel_dump_traceback_later()
    faulthandler.dump_traceback_later(budget_s, exit=True)


phase("imports", 300)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "/duo-src")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import duolink  # noqa: E402
from k31_engine import duomode, vsplit  # noqa: E402
from k31_engine.lockstep import _card_order  # noqa: E402

V, K, H2 = 163840, 7168, 81920
CORES = [int(c) for c in os.environ.get("PROXY_CORES", "10,11,12,13").split(",")]
ITERS = int(os.environ.get("ITERS", "200"))
dev = torch.device("cuda")
torch.manual_seed(37)
fails = []
G, W8 = vsplit.TAG_G, vsplit.TAG_W
M64 = 2**64 - 1


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail if not ok or os.environ.get('VERBOSE') else ''}", flush=True)
    if not ok:
        fails.append(name)


class _LS:
    def __init__(self, me, seq):
        self.me, self.serving, self.seq = me, True, seq


phase("a random head of 163,840 x 7,168, vsx's build and the head's loopback pair", 420)
W = (torch.randn(V, K, device=dev) * 0.02).to(torch.bfloat16)
vsplit.install()
vsplit.vsx_module("/duo-src")
seq_a = torch.zeros(1, dtype=torch.int64, device=dev)
seq_b = torch.zeros(1, dtype=torch.int64, device=dev)
cw = vsplit.CudaWire.loopback_pair(64, H2, dev, seq_a.data_ptr(), seq_b.data_ptr(), cores=tuple(CORES[:2]))
va = vsplit.VSplit(_LS(0, seq_a), weight=W, wire=cw[0], me=0)
vb = vsplit.VSplit(_LS(1, seq_b), weight=W, wire=cw[1], me=1)
sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
STATIONS = ((va, sa, seq_a), (vb, sb, seq_b))


def both(fn):
    """fn(station index, VSplit, stream) on both stations at once, each in its thread and stream, after its forward
    counter advanced; returns their results (a station's exception re-raised)."""
    out, err = [None, None], [None, None]

    def run(i):
        vs, st, sq = STATIONS[i]
        try:
            with torch.cuda.stream(st):
                sq.add_(1)
                out[i] = fn(i, vs, st)
                st.synchronize()
        except Exception as ex:                            # noqa: BLE001
            import traceback
            err[i] = f"{type(ex).__name__}: {ex}\n{traceback.format_exc()[-1500:]}"
    ts = [threading.Thread(target=run, args=(i,)) for i in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(90)
    if any(t.is_alive() for t in ts):
        faulthandler.dump_traceback(all_threads=True)
        os._exit(3)
    if err[0] or err[1]:
        raise RuntimeError(f"a station failed: A {err[0]} B {err[1]}")
    return out


def g_step(hA, hB):
    return both(lambda i, vs, st: vs.logits_G(hA if i == 0 else hB))


def clear():
    for w in cw:
        w.status.zero_()
        w.seen = (0, 0, 0, 0, 0)
        w.fault = {}


def counts(w):
    s = w.status.tolist()
    return {k: s[k] for k in (vsplit.WS_TIMEOUT, vsplit.WS_HEAD, vsplit.WS_PAYLOAD, vsplit.WS_PEER) if s[k]}


def watch_reason(vs):
    """duomode's broken() as the watch reads it when vLLM takes a step's output: this station's lockstep words quiet,
    the head's wire as it counted."""
    d = duomode.Duo()
    d.ls = types.SimpleNamespace(status=[0] * 16)
    d.vs = vs
    d.base0 = d.counts()
    return d.broken()


def trailer(w, off, n):
    """The single digest's trailer as station w sent it (the verdict word's): [cks0, cks1, dig0, dig1, meta, seq]
    (unsigned)."""
    raw = w.send_t[off + n:off + n + 48].cpu().view(torch.int64).tolist()
    return [x & M64 for x in raw]


def trailer_chunks(w, off, n, hunits):
    """Path G's message by chunks as station w sent it: (the payload's sums by chunk [(d0, d1)], the head input's
    [(a, b)], the tail [meta, mcheck, 0, seq]), unsigned."""
    npc, nhc = vsplit.nch(n // 16), vsplit.nch(hunits)
    raw = [x & M64 for x in w.send_t[off + n:off + n + vsplit.trc_bytes(n, hunits)].cpu().view(torch.int64).tolist()]
    pairs = list(zip(raw[0:2 * (npc + nhc):2], raw[1:2 * (npc + nhc):2]))
    return pairs[:npc], pairs[npc:], raw[2 * (npc + nhc):]


def bits(x):
    return x.contiguous().view(torch.int16)


def ref_logits(h):
    return torch.cat([torch.mm(h, W[:H2].t()), torch.mm(h, W[H2:].t())], dim=1)


# ---- ref: the trailer as the reference forms, and the clean path
phase("ref: the kernels' trailer against the reference forms; the clean path", 300)
clear()
bad = []
for T in (1, 2, 5, 13, 64):
    h = (torch.randn(T, K, device=dev)).to(torch.bfloat16)
    off = cw[0].off[G][cw[0].n[G] & 1]
    la, lb = g_step(h, h)
    n = T * H2 * 2
    dg, hd, tl = trailer_chunks(cw[0], off, n, T * K // 8)
    words = vsplit.ref_words(cw[0].send_t[off:off + n])
    meta = vsplit.ref_meta(n, G, 0)
    seq = int(seq_a.item()) * 256 + G
    want_hd = vsplit.ref_chunk_cks(h)
    own = [x & M64 for x in cw[0].hcks_c[:2 * len(want_hd)].cpu().tolist()]
    if dg != vsplit.ref_chunk_digests(words) or hd != want_hd or tl != [meta, vsplit.ref_mcheck(meta, seq), 0, seq] \
            or own != [x for p in want_hd for x in p]:
        bad.append((T, "trailer", len(dg), dg[:2], hd[:2], want_hd[:2], tl, own[:4]))
    if not torch.equal(bits(la), bits(lb)) or (2 <= T <= 40 and not torch.equal(bits(la), bits(ref_logits(h)))):
        bad.append((T, "logits"))                          # (the halves repeat bit for bit at T 2-40: test_vsplit_gpu)
    if counts(cw[0]) or counts(cw[1]):
        bad.append((T, "counted", counts(cw[0]), counts(cw[1])))
check("ref: path G's message as sent = the reference sums by chunk (payload and head input), meta, mcheck and seq (and "
      "this station's own head sums); both stations' logits alike (and = the halves' products at T 2-40); nothing "
      "counted, T 1-64", not bad, bad[:2])
check("ref: failure() quiet on both, the watch's broken() None", cw[0].failure() is None and cw[1].failure() is None
      and watch_reason(va) is None and watch_reason(vb) is None)

T = 5
h1, h2, h3 = ((torch.randn(T, K, device=dev)).to(torch.bfloat16) for _ in range(3))

# ---- torn half: the NIC lands A's message without its first 64 bytes
phase("torn half: A's next path G message without its first 64 bytes (the proxy's tear)", 120)
clear()
g_step(h1, h1)
g_step(h2, h2)                                             # (both slots of B's landing hold earlier messages)
off = cw[0].off[G][cw[0].n[G] & 1]
tears0 = cw[0].lnk.lk.duo_proxy_tears(cw[0].proxy)
cw[0].lnk.lk.duo_proxy_tear(cw[0].proxy, off, 64, 1)
la, lb = g_step(h3, h3)
ca, cb = counts(cw[0]), counts(cw[1])
diff = (bits(la) != bits(lb)).nonzero().tolist()
why_b, why_a = watch_reason(vb), watch_reason(va)
check("torn half: the proxy tore that one message", cw[0].lnk.lk.duo_proxy_tears(cw[0].proxy) == tears0 + 1)
check("torn half: B counts a payload mismatch (kind 8), A nothing", cb == {vsplit.WS_PAYLOAD: 1} and ca == {},
      (ca, cb))
check("torn half: B's logits differ from A's only in the first 32 values of row 0 of A's half (the stale bytes)",
      len(diff) > 0 and all(r == 0 and c < 32 for r, c in diff), diff[:8])
check("torn half: B's watch takes it home before the step's tokens (the head's exchange failed: a payload); A's has "
      "nothing to read (its next receive waits for B)", why_b is not None and "payloads differed 1" in why_b
      and why_a is None, (why_a, why_b))

# ---- flipped, invalid, head inputs
for name, fault, hb, who, kind in (("flipped (gflip)", {G: (1, -1)}, h1, 1, vsplit.WS_PAYLOAD),
                                   ("invalid (ginvalid)", {G: (3, -1)}, h1, 1, vsplit.WS_PEER),
                                   ("head inputs differ", None, None, 2, vsplit.WS_HEAD)):
    phase(f"path G, {name}", 60)
    clear()
    hB = hb
    if hB is None:
        hB = h1.clone()
        bits(hB)[3, 100] ^= 1
    if fault:
        cw[0].fault = dict(fault)
    g_step(h1, hB)
    cw[0].fault = {}
    ca, cb = counts(cw[0]), counts(cw[1])
    if who == 1:
        ok = cb == {kind: 1} and ca == {}
        why = watch_reason(vb)
    else:
        ok = ca == {kind: 1} and cb == {kind: 1}
        why = watch_reason(va) if watch_reason(vb) is not None else None
    check(f"path G, {name}: {'B' if who == 1 else 'both'} count kind {kind}; the watch goes home",
          ok and why is not None and "the sampling head's exchange failed" in why, (ca, cb, why))

# ---- last layer: a lockstep message torn by the NIC, caught by the head's checks of the same step
phase("last layer: one layer's exchange (duok.cu) over two more loopback queue pairs, A's message torn", 120)
clear()
lnk2 = duolink.Link("/duo")
dk, lk = lnk2.dk, lnk2.lk
HL = 7168
SLOT = int(dk.duok_x_slot(T, HL, 1, 0))
ALIGN = 1 << 16                                           # a GPU registration's address and length: 64 KiB granules
REG = (SLOT + ALIGN - 1) // ALIGN * ALIGN
OFFS = {"A_send": 0, "A_land": REG, "B_send": 2 * REG, "B_land": 3 * REG}
# (duolink's device_alloc is cudaMalloc, which puts a block this small (512 KiB) on a 512-byte boundary only: B192U on
# 12-19 got 0x...60c00 and the registration refused it. The head's arena, from loopback_pair, is 83 MiB: cudaMalloc
# puts it on a 2 MiB boundary, as the engine's own regions. So: 64 KiB more, and the arena from the first boundary.)
arena = (lnk2.device_alloc(4 * REG + ALIGN) + ALIGN - 1) // ALIGN * ALIGN
bells_h, bells_d = lnk2.host_alloc(2 * duolink.BELL_BYTES)
d1 = lnk2.dev(os.environ.get("K31_DUO_DEV", ""), int(os.environ.get("K31_DUO_GID", "") or -1))
check("last layer: its arena and the head's on 64 KiB boundaries, their lengths whole granules",
      arena % ALIGN == 0 and (4 * REG) % ALIGN == 0 and cw[0].send_base % ALIGN == 0 and (4 * cw[0].region) % ALIGN == 0,
      (hex(arena), REG, hex(cw[0].send_base), cw[0].region))
mr = lnk2.reg_gpu(d1, arena, 4 * REG)
P_ = ctypes.pointer(mr)
qa, qb = lnk2.qp_loopback(d1), lnk2.qp_loopback(d1)
pxA = lnk2.proxy([duolink.Chan(qa, P_, arena + OFFS["B_land"], mr.rkey, bells_h)], CORES[2])
pxB = lnk2.proxy([duolink.Chan(qb, P_, arena + OFFS["A_land"], mr.rkey, bells_h + duolink.BELL_BYTES)], CORES[3])
hx = (torch.randn(T, HL, device=dev)).to(torch.bfloat16)  # the layer's replicated input (its checksum in the trailers)
cks = [torch.zeros(2, dtype=torch.int64, device=dev) for _ in range(2)]
lstat = torch.zeros((2, 8), dtype=torch.int32, device=dev)
cnt = torch.zeros((2, 1), dtype=torch.int32, device=dev)
outs = [torch.empty(T, HL, dtype=torch.bfloat16, device=dev) for _ in range(2)]
xs = [torch.cuda.Stream() for _ in range(4)]
OWNER = 0x5EEDD0E5C0FFEE11


def xchg(seq, PA, PB):
    for c in cks:
        c.zero_()
        assert dk.duok_cksum(torch.cuda.current_stream().cuda_stream, hx.data_ptr(), hx.numel(), c.data_ptr()) == 0
    torch.cuda.synchronize()
    for i, (src, name, bell) in enumerate(((PA, "A_send", bells_d), (PB, "B_send", bells_d + duolink.BELL_BYTES))):
        assert dk.duok_x_send(xs[i].cuda_stream, src.data_ptr(), T, HL, 1, 0, arena + OFFS[name], OFFS[name], bell, seq,
                              cks[i].data_ptr(), OWNER, None, None, 0, cnt[i].data_ptr(), 500_000_000,
                              lstat[i].data_ptr()) == 0
    for i, (own, name) in enumerate(((PA, "A_land"), (PB, "B_land"))):
        assert dk.duok_x_recv(xs[2 + i].cuda_stream, arena + OFFS[name], T, HL, 1, 0, own.data_ptr(), seq,
                              cks[i].data_ptr(), OWNER, outs[i].data_ptr(), None, 500_000_000, lstat[i].data_ptr(),
                              None) == 0
    torch.cuda.synchronize()


PA1, PB1, PA2, PB2 = ((torch.randn(T, HL, device=dev) * 0.5).to(torch.bfloat16) for _ in range(4))
xchg(1, PA1, PB1)
clean = torch.equal(bits(outs[0]), bits(outs[1]))
lk.duo_proxy_tear(pxA, 0, 64, 1)                           # (chunk 0's destination offset: dst_base 0)
xchg(2, PA2, PB2)
sumA, sumB = outs[0].clone(), outs[1].clone()
ldiff = (bits(sumA) != bits(sumB)).nonzero().tolist()
check("last layer: the clean exchange alike; then A's torn message: the exchange's own checks count nothing (inputs "
      "alike), the sums differ in row 0's first 32 values only",
      clean and int(lstat.sum()) == 0 and lk.duo_proxy_tears(pxA) == 1 and len(ldiff) > 0
      and all(r == 0 and c < 32 for r, c in ldiff), (clean, lstat.tolist(), ldiff[:6]))
la, lb = g_step(sumA, sumB)                                # (each station's head reads its own sum)
ca, cb = counts(cw[0]), counts(cw[1])
why_a, why_b = watch_reason(va), watch_reason(vb)
check("last layer: in that step's head both stations count a head input mismatch (kind 7) and both watches go home",
      ca == {vsplit.WS_HEAD: 1} and cb == {vsplit.WS_HEAD: 1} and why_a is not None and why_b is not None
      and "head inputs differed 1" in why_a and "head inputs differed 1" in why_b, (ca, cb, why_a, why_b))

# ---- the verdict word
phase("the verdict word of a one-row step", 120)


def v_step(hA, hB):
    def run(i, vs, st):
        head = vsplit._rows16(hA if i == 0 else hB)
        vs.wire.w_post(1, head)
        lg = torch.mm(head, W.t())                         # (the full head: the stock compute_logits' work)
        vs.wire.w_check(1, head)
        return lg
    return both(run)


clear()
r1 = (torch.randn(1, K, device=dev)).to(torch.bfloat16)
offw = cw[0].off[W8][cw[0].n[W8] & 1]
v_step(r1, r1)
trw = trailer(cw[0], offw, 16)
metaw = vsplit.ref_meta(16, W8, 0)
wantw = list(vsplit.ref_cks(r1)) + list(vsplit.ref_digest_words(np.array([1, 0, 0, 0], dtype=np.uint32), metaw)) + \
    [metaw, int(seq_a.item()) * 256 + W8]
check("verdict, alike: nothing counted; its trailer as the reference (payload {1, 0, 0, 0})",
      counts(cw[0]) == {} and counts(cw[1]) == {} and trw == wantw, (counts(cw[0]), counts(cw[1]), trw, wantw))
r2 = r1.clone()
bits(r2)[0, 5] ^= 1
v_step(r1, r2)
check("verdict, the head's rows differ: both count kind 7; both watches go home",
      counts(cw[0]) == {vsplit.WS_HEAD: 1} and counts(cw[1]) == {vsplit.WS_HEAD: 1}
      and watch_reason(va) is not None and watch_reason(vb) is not None, (counts(cw[0]), counts(cw[1])))
clear()
cw[0].fault = {W8: (1, -1)}
v_step(r1, r1)
cw[0].fault = {}
check("verdict, A's word flipped after its digest: B counts kind 8, A nothing",
      counts(cw[1]) == {vsplit.WS_PAYLOAD: 1} and counts(cw[0]) == {}, (counts(cw[0]), counts(cw[1])))

# ---- card: G, information only
phase("card: the card's own answer (DEVX) on the loopback queue pairs", 60)
for name, lnk_, q_ in (("the lockstep pair's", lnk2, qa), ("the head's", cw[0].lnk, cw[0].keep[2])):
    s = _card_order(lnk_, q_)
    print(f"  card, {name} queue pair: {s}", flush=True)
    check(f"card: {name} queue pair answered or said why not", isinstance(s, str) and len(s) > 10, s)


# ---- cost: where a checked path G message's time goes, per station
# (B192U2, 12-19 19:11: "+11.1 us a step" (+6.4 median) for the single digest, read as station A's span of the whole
# exchange with both stations' GEMMs, sends and receives on this one GPU: B's GEMM ending late made most of a ~200 us
# span. Here each piece runs alone on its station's stream with the GPU kept busy before it, so the span is the piece
# and not its launch or the other station. A step's critical path holds the peer's send and this station's receive:
# the gate is the sum of the two increments over 1.9.1's pieces.)
phase(f"cost: path G's send and receive alone in three forms, T {T}, {ITERS} each; the whole exchange; the verdict", 900)
clear()
n = T * H2 * 2
hc = vsplit._rows16((torch.randn(T, K, device=dev)).to(torch.bfloat16))
SLEEP = int(os.environ.get("SLEEP_CYCLES", "100000"))     # (~50 us of the GPU busy: the piece's launch queued behind it)
FORMS = ("1.9.1", "single", "chunks")                     # (1.9.1's ring + gather; 70af462's single digest; by chunks)
FIRST = (1 if va.lo < va.plo else 0, 1 if vb.lo < vb.plo else 0)


def send_k(i, form, off):
    w = cw[i]
    if form == "1.9.1":
        return w._ring(G, off, n)
    if form == "single":
        return w._ring_chk(G, off, n, hc)
    return w._ring_chunks(G, off, n, hc)


def recv_k(i, form, off, out):
    w = cw[i]
    if form == "1.9.1":
        return w._gather(G, off, out, T, H2 * 2, FIRST[i], w.ok)
    if form == "single":
        return w._gather_chk(G, off, out, T, H2 * 2, FIRST[i], hc)
    return w._gather_chunks(G, off, out, T, H2 * 2, FIRST[i], hc)


def land(form):
    """One message of the form each way, as served (the half head into the send slot, the send, the receive); the
    slot's offset (the same on both stations)."""
    offs = [None, None]

    def run(i, vs, st):
        w = vs.wire
        off = w.off[G][w.n[G] & 1]
        w.n[G] += 1
        torch.mm(hc, vs.Wh.t(), out=w.send_t[off:off + n].view(torch.bfloat16).view(T, H2))
        out = torch.empty(T, V, dtype=torch.bfloat16, device=dev)
        if send_k(i, form, off) or recv_k(i, form, off, out):
            raise RuntimeError(f"{form}: a launch failed")
        offs[i] = off
    both(run)
    return offs[0]


def alone(i, fn):
    """fn() alone on station i's stream, ITERS times: the median and mean span (us, CUDA events) and the median host
    time of its launches; the GPU busy before each (torch.cuda._sleep), so the span is the piece, not its launch."""
    st = STATIONS[i][1]
    spans, hosts = [], []
    with torch.cuda.stream(st):
        for it in range(ITERS + 10):
            torch.cuda._sleep(SLEEP)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            t0 = time.perf_counter()
            if fn():
                raise RuntimeError("a launch failed")
            host = (time.perf_counter() - t0) * 1e6
            e1.record()
            e1.synchronize()
            time.sleep(0.0003)                             # (the proxy has read the ring and posted it before the next)
            if it >= 10:
                spans.append(e0.elapsed_time(e1) * 1e3)
                hosts.append(host)
    return statistics.median(spans), statistics.mean(spans), statistics.median(hosts)


cost = {}
for form in FORMS + FORMS[::-1]:                          # (each form twice, in mirrored order)
    off = land(form)
    out = torch.empty(T, V, dtype=torch.bfloat16, device=dev)
    s = alone(0, lambda: send_k(0, form, off))             # A's send (B's landing takes the same message again)
    r = alone(1, lambda: recv_k(1, form, off, out))        # B's receive of the landed message (its seq: this step's)
    cost.setdefault(form, []).append((s, r))


def med(form, k, j):
    """The two runs' mean of form's piece k (0 send, 1 receive), value j (0 median span, 1 mean span, 2 host)."""
    return statistics.mean(x[k][j] for x in cost[form])


base_s, base_r = med("1.9.1", 0, 0), med("1.9.1", 1, 0)
for form in FORMS:
    s, r = med(form, 0, 0), med(form, 1, 0)
    print(f"  path G at T {T}, {form:6s}: send {s:6.1f} us (mean {med(form, 0, 1):.1f}, host {med(form, 0, 2):.1f}), "
          f"receive {r:6.1f} us (mean {med(form, 1, 1):.1f}, host {med(form, 1, 2):.1f}); over 1.9.1's: send "
          f"{s - base_s:+.1f}, receive {r - base_r:+.1f}, a step {s - base_s + r - base_r:+.1f} us", flush=True)
d_single = med("single", 0, 0) - base_s + med("single", 1, 0) - base_r
d_chunks = med("chunks", 0, 0) - base_s + med("chunks", 1, 0) - base_r


def whole(form):
    """B192U2's measure: station A's span of the whole exchange, both stations' GEMMs on this one GPU (indicative)."""
    def run(i, vs, st):
        w = vs.wire
        off = w.off[G][w.n[G] & 1]
        w.n[G] += 1
        torch.mm(hc, vs.Wh.t(), out=w.send_t[off:off + n].view(torch.bfloat16).view(T, H2))
        out = torch.empty(T, V, dtype=torch.bfloat16, device=dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        if send_k(i, form, off) or recv_k(i, form, off, out):
            raise RuntimeError(f"{form}: a launch failed")
        e1.record()
        return e0, e1
    spans = []
    for it in range(ITERS + 20):
        (a0, a1), _ = both(run)
        if it >= 20:
            spans.append(a0.elapsed_time(a1) * 1e3)
    return statistics.median(spans), statistics.mean(spans)


wh = {f: whole(f) for f in FORMS}
print(f"  the whole exchange, station A's span with both stations on this GPU (B192U2's measure, indicative): "
      + ", ".join(f"{f} {wh[f][0]:.1f} us median ({wh[f][1]:.1f} mean)" for f in FORMS), flush=True)
offw = cw[0].off[W8][cw[0].n[W8] & 1]
v_step(r1, r1)                                            # (one verdict word each way: A's landed at offw on B)
head1 = vsplit._rows16(r1)
vp = alone(0, lambda: cw[0]._ring_chk(W8, offw, vsplit.W_BYTES, head1, verdict=1))
vc = alone(1, lambda: cw[1].mod.verdict_check(cw[1].land_base + offw, 1, W8, cw[1].seq_ptr, vsplit.TIMEOUT_NS,
                                              cw[1].hcks.data_ptr(), cw[1].status_d))
print(f"  the verdict word alone: post {vp[0]:.1f} us, check {vc[0]:.1f} us (medians; served, the full head's GEMM "
      f"runs between them)", flush=True)
print(f"  a step's increment over 1.9.1's path G at T {T} (the peer's send + this station's receive): single digest "
      f"{d_single:+.1f} us, by chunks {d_chunks:+.1f} us", flush=True)
check("cost: nothing counted in the timing runs (three forms, the whole exchanges, the verdict)",
      counts(cw[0]) == {} and counts(cw[1]) == {}, (counts(cw[0]), counts(cw[1])))
check("cost, per station: path G by chunks adds at most 4 us to a step at T 5 (the peer's send and this station's "
      "receive over 1.9.1's, medians, each alone)", d_chunks <= 4.0,
      f"{d_chunks:+.1f} us (single digest {d_single:+.1f})")

lk.duo_proxy_stop(pxA)
lk.duo_proxy_stop(pxB)
faulthandler.cancel_dump_traceback_later()
print("HEAD CHECKS GPU: " + ("ALL PASS" if not fails else f"FAIL {fails}"), flush=True)
os._exit(1 if fails else 0)
