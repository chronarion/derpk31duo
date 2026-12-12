"""K31_BAND_FIN_ROWS (docs/rtx-answer.md 3) on one GB300 through the NIC, both stations in one process (as test_lean.py):
the finish with one CTA per row (band_finish_rows) against the one-CTA finishes (band_finish_ls, band_finish_bf16).
  bits      92 layers on both stations, every case: the RTX's rows there / an empty call / a call the service refused
            (error) / an answer that never comes (timeout), each with and without the cut-mean sum: the finished rows
            equal band_finish_ls's bit for bit, A == B after the receive, the state block's counters and the calls'
            end-of-call words as they should be (the ticket back at 0, pad[1] the last call's sequence)
  plain     without the lockstep's send: the rows and the RMS statistic equal band_finish_bf16's
  graphs    92 lean layers captured on each station, 5 replays: A == B == eager
  stamps    the result segment in pinned host memory, as served: the answer known -> the ring, both finishes
  mean      the finish that makes the cut picks' mean sum itself (K31_FIN_MEAN) against torch's, A == B, from graphs too,
            its start -> ring (ONLY=mean stops there)
  word      the finish that takes the send's completion by its word (K31_FIN_WORD): the send itself (band_qsend_s1f behind
            a stand-in for the front, its answers by a stand-in for the RTX) with the cut picks' mean sum, the finish without
            an edge on either: the rows against torch's, A == B, eager and from graphs, and what the edges cost (ONLY=word:
            that alone)
  timing    92 lean layers from graphs with a MegaMoE stand-in, both finishes, the segment in host memory
   python3 -I test_fin_rows.py [ADDR] [T]      (mounts as ut.sh's: /duo, /duo-src, /engine)    ("FIN ROWS: ALL PASS")"""
import os
import sys
import threading
import time
import types

os.environ["K31_LS_UPST"] = "1"
os.environ["K31_LS_LEAN"] = "1"
os.environ["K31_LS_STAMPS"] = "1"
os.environ["K31_LS_STAMP_MASK"] = "0"                              # every forward is stamped here
os.environ["K31_LS_STAMP_DUMP_S"] = "0"                            # (no snapshot files)
os.environ["K31_LS_DUMP_DIR"] = "/tmp/lsdump-fin"
os.environ["K31_BAND_FIN_ROWS"] = "0"                              # (switched per band.Fused below)
if os.environ.get("ONLY") == "word":
    os.environ["K31_PDL"] = "1"                                    # (as served: the launches' programmatic edges)
    os.environ["K31_FIN_PARTS"] = "1"                              # (the lean bell's part flags; switched per arm below)
os.makedirs("/tmp/lsdump-fin", exist_ok=True)
sys.path.insert(0, "/engine")
sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

from k31_engine import band, lockstep, w8i  # noqa: E402

ADDR = sys.argv[1] if len(sys.argv) > 1 else __import__("rdmaaddr").here_addr()   # (this station's cable address)
T = int(sys.argv[2]) if len(sys.argv) > 2 else 5
PORT = int(os.environ.get("PORT", "18893"))
LIB = os.environ.get("BAND_LIB", "/engine/band/librtxband_fused_j.so")
dev = torch.device("cuda")
layers = list(range(1, 93))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


box = {}


def make_b():
    try:
        box["B"] = lockstep.LockStep(layers, dev, role="B", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4, core=13)
    except Exception as ex:                                  # noqa: BLE001
        box["err"] = ex


th = threading.Thread(target=make_b)
th.start()
time.sleep(1.0)
bad = lambda X: int(X.status[:4].sum())  # noqa: E731
A = lockstep.LockStep(layers, dev, role="A", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4, core=12)
th.join()
if "err" in box:
    raise box["err"]
B = box["B"]
torch.cuda._sleep(1)                                         # (load the sleep kernel now: test_ls.py's note)
torch.cuda.synchronize()
A.start_serving()
B.start_serving()

# band_mailbox.h / band_gb300.cuh
SEG, OFF_STATE, RES_BYTES, RES_ROWS = band.SEG_BYTES, 256, 131072, 128     # band_mailbox.h
OFF_RES = SEG - band.NSLOT * RES_BYTES
W_TAG, W_IDX, W_STATUS, W_ADDED, W_TIMEOUT, W_ERROR, W_EMPTY, W_PAD0, W_PAD1 = 1, 2, 4, 8, 9, 10, 11, 17, 18


def fused(kind, seed=0, host=False):
    """band.Fused on a band state in device memory and a mailbox segment in device (or pinned host) memory, whose call
    (seq 1, T rows; kind empty: no call) is done with float32 rows / refused / never answered (the service up)."""
    seg = torch.zeros(SEG, dtype=torch.uint8, pin_memory=True) if host else torch.zeros(SEG, dtype=torch.uint8, device=dev)
    st = torch.zeros(24, dtype=torch.int64, device=dev)                # (the block, the send's word behind it)
    if kind == "send":                                                 # a served call's: the answers by answer_calls
        seg[OFF_STATE:OFF_STATE + 8].view(torch.int64)[0] = 1
        g_ = torch.Generator().manual_seed(100 + seed)
        rows = (torch.randn((T, 3584), generator=g_) * 0.2).reshape(-1)
        for sl in range(4):
            res = OFF_RES + sl * RES_BYTES
            seg[res + RES_ROWS:res + RES_ROWS + T * 3584 * 4].view(torch.float32).copy_(rows)
    elif kind != "empty":
        tag = (1 << 16) | T
        st[W_TAG] = tag
        seg[OFF_STATE:OFF_STATE + 8].view(torch.int64)[0] = 1          # the service runs
        res = OFF_RES + 1 * RES_BYTES
        g_ = torch.Generator().manual_seed(100 + seed)
        rows = torch.randn((T, 3584), generator=g_) * 0.2
        seg[res + RES_ROWS:res + RES_ROWS + T * 3584 * 4].view(torch.float32).copy_(rows.reshape(-1))
        if kind == "error":
            seg[res + 8:res + 16].view(torch.int64)[0] = 1
        if kind != "never":
            seg[res:res + 8].view(torch.int64)[0] = tag
    gb = types.SimpleNamespace(seg=seg.data_ptr(), st=st, timeout_ns=20_000 if kind == "never" else 1_000_000)
    fz = band.Fused(LIB, gb)
    fz._keep = (gb, seg)
    return fz


fA, fB = fused("empty"), fused("empty")
check(f"{LIB} has the finish by rows", fA.has_ls and fA.has_fin_rows)
at = (lockstep.ctypes.c_int * 3)()
rc = fA.lib.rtxband_fused_finish_rows_attrs(at)
print(f"      band_finish_rows: {at[0]} registers per thread, {at[1]} B of shared memory, {at[2]} CTAs per SM (rc {rc})",
      flush=True)
g = torch.Generator(device=dev).manual_seed(11)
sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
h = torch.randn((T, 7168), generator=g, device=dev).to(torch.bfloat16)
CA = [(torch.randn((T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
CB = [(torch.randn((T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
MA = [torch.randn((T, 3584), generator=g, device=dev) * 0.1 for _ in layers]       # the cut-mean sums (float32)
MB = [torch.randn((T, 3584), generator=g, device=dev) * 0.1 for _ in layers]
Wup = w8i.I8W((torch.randn((7168, 3584), generator=g, device=dev) * 3584 ** -0.5).to(torch.bfloat16))
gn = (1 + 0.1 * torch.randn((3584,), generator=g, device=dev)).to(torch.bfloat16)
shared = (torch.randn((T, 7168), generator=g, device=dev) * 0.3).to(torch.bfloat16)
EPS = 1e-5
ST = {"A": [A, sA, fA, CA, MA], "B": [B, sB, fB, CB, MB]}


def both(work):
    errs = []

    def run(who):
        try:
            work(who)
        except Exception as ex:  # noqa: BLE001
            errs.append(ex)
    ths = [threading.Thread(target=run, args=(w,)) for w in "AB"]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errs:
        raise errs[0]


MM_SPIN = int(os.environ.get("MM_SPIN", "100000"))         # GPU cycles: MegaMoE's place between the checksum and finish


def lean_layer(ls, fz, L, c, m, hh, fin=None, spin=0):
    ls.cksum_early(L, hh, row0=0, call=0)
    if spin:
        torch.cuda._sleep(spin)
    r = ls.lean_send(L, 0, 0, T)
    if r is None:
        raise RuntimeError(f"layer {L}: lean_send declined")
    torch.cuda.current_stream().wait_event(r[1])
    out = c.clone()
    fz.finish(out, msum=m, ls=r[0])
    if fin is not None:
        fin.append(out)
    return ls.exchange_lean(L, out, hh, shared, gn, Wup, EPS)


def forward(rows, ms=True):
    outs, fins = {"A": [], "B": []}, {"A": [], "B": []}

    def work(who):
        ls, st, fz, C, M = ST[who]
        fz.fin_rows = rows
        with torch.cuda.stream(st):
            ls.step(T)
            for L, c, m in zip(layers, C, M):
                outs[who].append(lean_layer(ls, fz, L, c, m if ms else None, h, fin=fins[who]))
    both(work)
    torch.cuda.synchronize()
    return outs, fins


def bind(fa, fb):
    ST["A"][2], ST["B"][2] = fa, fb


# bits: every case
for kind, word in (("added", W_ADDED), ("empty", W_EMPTY), ("error", W_ERROR), ("never", W_TIMEOUT)):
    for ms in (True, False) if os.environ.get("ONLY", "") == "" else ():
        bind(fused(kind, 1), fused(kind, 2))
        o1, f1 = forward(False, ms)
        st1 = [ST[w][2].gb.st.cpu() for w in "AB"]
        seqs1 = [int(ST[w][0].seq.item()) * 256 + 92 for w in "AB"]
        o2, f2 = forward(True, ms)
        st2 = [ST[w][2].gb.st.cpu() for w in "AB"]
        nf = sum(torch.equal(a, b) for w in "AB" for a, b in zip(f1[w], f2[w]))
        no = sum(torch.equal(a, b) for w in "AB" for a, b in zip(o1[w], o2[w]))
        eq = all(torch.equal(a, b) for a, b in zip(o2["A"], o2["B"]))
        cnt = all(int(s2[word] - s1[word]) == 92 and int(s2[W_IDX] - s1[W_IDX]) == 92 and int(s1[word]) == 92 and
                  int(s2[W_STATUS]) == int(s1[W_STATUS]) for s1, s2 in zip(st1, st2))
        other = all(int(s2[w_]) == 0 for s2 in st2 for w_ in (W_ADDED, W_TIMEOUT, W_ERROR, W_EMPTY) if w_ != word)
        seqs = [int(ST[w][0].seq.item()) * 256 + 92 for w in "AB"]
        words = all(int(s2[W_PAD0]) == 0 for s2 in st2) and [int(s2[W_PAD1]) for s2 in st2] == seqs and \
            [int(s1[W_PAD1]) for s1 in st1] == seqs1
        check(f"{kind}{' + the cut-mean sum' if ms else ''}: the finished rows == band_finish_ls's in {nf} of 184, the "
              f"receives' results in {no} of 184, A == B {eq}; counters {cnt and other}, the ticket and the sequence "
              f"word {words}; status A {A.status.tolist()} B {B.status.tolist()}",
              nf == 184 and no == 184 and eq and cnt and other and words and bad(A) == 0 and bad(B) == 0)

# the finish that makes the cut picks' mean sum itself (K31_FIN_MEAN, band_finish_mean): against the sum in torch, added
# with the same one rounding; the receives' results on both stations; picks as a served call's
E_ = 896
table = (torch.randn((E_, 3584), generator=g, device=dev) * 0.2).to(torch.bfloat16)


def picks(seed, cuts):
    """(rows, ids, weights, served flags) of a call: 16 distinct experts a row, some masked (-1: the peer's), `cuts` of
    the rest of each row without a resident row, half of those served by the band."""
    g_ = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E_, generator=g_)[:16] for _ in range(T)]).int()
    ids[torch.rand((T, 16), generator=g_) < 0.3] = -1
    rows = torch.randint(0, 200, (T, 16), generator=g_).int()
    served = torch.zeros((T, 16), dtype=torch.int32)
    for t in range(T):
        live = [k for k in range(16) if ids[t, k] >= 0]
        for n, k in enumerate(live[:cuts]):
            rows[t, k] = -1
            served[t, k] = n & 1
    w = torch.rand((T, 16), generator=g_) * 0.5
    return tuple(t.to(dev).contiguous() for t in (rows, ids, w.float(), served))


def mean_sum(rows, ids, w, served):
    cut = (ids >= 0) & (rows < 0) & (served == 0)
    return torch.einsum("tk,tkd->td", torch.where(cut, w, 0.0), table[ids.clamp_min(0).long()].float())


def layer_mean(ls, fz, L, c, pk, hh, fin=None, spin=0):
    ls.cksum_early(L, hh, row0=0, call=0)
    if spin:
        torch.cuda._sleep(spin)
    r = ls.lean_send(L, 0, 0, T)
    torch.cuda.current_stream().wait_event(r[1])
    out = c.clone()
    fz.finish(out, ls=r[0], mean=(pk[0], pk[1], pk[2], pk[3], None, table))
    if fin is not None:
        fin.append(out)
    return ls.exchange_lean(L, out, hh, shared, gn, Wup, EPS)


def ulps(a, b):
    """the distance of two bf16 tensors in steps of their last place"""
    ia, ib = (t.view(torch.int16).int() for t in (a, b))
    ia, ib = (torch.where(t < 0, -(t & 0x7FFF), t) for t in (ia, ib))
    return (ia - ib).abs()


# the send's word (K31_FIN_WORD)
def wcall(seed, nband, ncut):
    """A call's picks with the maps they come from: (ids [T, 16], weights, the picks' rows, row_map, band_map): 16 distinct
    experts a row, some masked (the peer's), most with a row here, nband experts in the band, the rest cut."""
    g_ = torch.Generator().manual_seed(seed)
    perm = torch.randperm(E_, generator=g_)
    row_map = torch.full((E_,), -1, dtype=torch.int32)
    band_map = torch.full((E_,), -1, dtype=torch.int32)
    ids = torch.stack([torch.randperm(E_, generator=g_)[:16] for _ in range(T)]).int()
    ids[torch.rand((T, 16), generator=g_) < 0.3] = -1
    out = torch.unique(ids[ids >= 0])
    out = out[torch.randperm(len(out), generator=g_)]
    band_, cut = out[:nband].long(), out[nband:nband + ncut].long()
    res = perm[~torch.isin(perm, torch.cat([band_, cut]))]
    row_map[res] = torch.arange(len(res), dtype=torch.int32)
    band_map[band_] = torch.arange(len(band_), dtype=torch.int32)
    rows = torch.where(ids >= 0, row_map[ids.clamp_min(0).long()], -1).int()
    w = torch.rand((T, 16), generator=g_).float() * 0.5
    return tuple(t.to(dev).contiguous() for t in (ids, w, rows, row_map, band_map))


class WS:
    """One station's fork: the stream of the front's and the send's stand-ins, the front's words, the mean sum."""

    def __init__(self, seed):
        self.aux = torch.cuda.Stream(priority=-1)
        self.word = torch.zeros(1024, dtype=torch.int64, device=dev)
        self.msum = torch.zeros((8, 3584), dtype=torch.float32, device=dev)
        self.x = (torch.randn((T, 3584), generator=g, device=dev) * 0.3).to(torch.bfloat16)
        self.calls = [wcall(seed + j, (0, 3, 8, 20)[j % 4], (2, 0, 5, 9)[(j // 4) % 4]) for j in range(len(layers))]
        self.served = [torch.zeros((T, 16), dtype=torch.int32, device=dev) for _ in layers]


ws = {w: WS(50_000 + 1000 * k) for k, w in enumerate("AB")}


def word_pair(j, form, answer=True, fins=None, spin=0):
    """Layer j on both stations, each with its send on a fork. form: "edges" (the finish's launch waits for the send and
    the checksums) or "word" (for the kernel before it alone). Neither station's up-projection starts before both sends
    have run: it takes every SM (one GPU here for both)."""
    L, evs, ys = layers[j], {}, {}
    for who in "AB":
        ls, st, fz, C, _ = ST[who]
        X = ws[who]
        ids, w, rows, row_map, band_map = X.calls[j]
        X.aux.wait_stream(st)
        with torch.cuda.stream(X.aux):
            X.word[16 * (j % 64):16 * (j % 64) + 1].copy_(ls.seq * 256 + j + 1)    # (the front's word)
            fw = band._FrontWait(X.word.data_ptr() + 8 * 16 * (j % 64), ls.seq.data_ptr(), j + 1, None)
            fz.qsend(ids, w, row_map, band_map, X.x, None, L, served=X.served[j], front=fw, mean=(rows, table, X.msum))
            evs[who] = torch.cuda.Event()
            evs[who].record(X.aux)
            if answer:                                                             # (the RTX: every slot's done tag)
                for t in fz._keep[2]:
                    t.copy_(fz.gb.st[W_TAG:W_TAG + 1], non_blocking=True)
    for who in "AB":
        ls, st, fz, C, _ = ST[who]
        with torch.cuda.stream(st):
            st.wait_event(evs["B" if who == "A" else "A"])
            ls.cksum_early(L, h, row0=0, call=0)
            r = ls.lean_send(L, 0, 0, T)
            st.wait_event(r[1])
            out = C[j].clone()
            if spin:
                torch.cuda._sleep(spin)                      # (MegaMoE's place)
            if form == "edges":
                st.wait_event(evs[who])
                st.wait_event(r[1])
            fz.finish(out, msum=ws[who].msum[:T], ls=r[0], ahead=True, send_word=form == "word")
            if fins is not None:
                fins[who].append(out)
            ys[who] = ls.exchange_lean(L, out, h, shared, gn, Wup, EPS, own_done=fz.gb.st.data_ptr() + 8 * 18)
    return ys


def set_warm(warm):
    """the receive's form (K31_LS_UP_WARM), and with 4 the layout of the messages"""
    A.up.duo_up_warm(warm)
    A.up_flow = B.up_flow = warm == 4
    for w in "AB":
        ST[w][2].flow = warm == 4


def word_begin():
    for who in "AB":                                         # (K31_LS_SHARED_HALF's begin(): the forward's counter moves
        ls, st = ST[who][:2]                                 # before its first send)
        with torch.cuda.stream(st):
            ls.seq.add_(1)
        ls.begun = True


def word_step():
    for who in "AB":
        with torch.cuda.stream(ST[who][1]):
            ST[who][0].step(T)


def word_forward(form, answer=True):
    outs, fins = {"A": [], "B": []}, {"A": [], "B": []}
    for who in "AB":
        ST[who][2].fin_rows = True
    word_step()
    word_begin()
    for j in range(len(layers)):
        ys = word_pair(j, form, answer, fins, spin=20000)
        for who in "AB":
            outs[who].append(ys[who])
    torch.cuda.synchronize()
    return outs, fins


def bind_word(host=False):
    bind(fused("send", 1, host), fused("send", 2, host))
    for w in "AB":
        fz = ST[w][2]
        fz._keep += ([fz._keep[1][OFF_RES + sl * RES_BYTES:][:8].view(torch.int64) for sl in range(band.NSLOT)],)


def word_tests():
    bind_word()
    check("the library has the send's word", ST["A"][2].has_send_word)
    sums = {}
    for form, answer, parts, warm in (("edges", True, 0, 0), ("word", True, 0, 0), ("word", False, 0, 0),
                                      ("edges", True, 1, 0), ("word", True, 1, 0), ("word", False, 1, 0),
                                      ("word", True, 1, 3), ("word", True, 1, 4)):
        bind_word()
        set_warm(warm)
        for w in "AB":
            ST[w][2].fin_parts = bool(parts)
            ST[w][2].gb.timeout_ns = 1_000_000 if answer else 60_000
        o, f = word_forward(form, answer)
        far = eqs = tot = 0
        nb = {w: 0 for w in "AB"}
        for w in "AB":
            fz, C = ST[w][2], ST[w][3]
            rtx = fz._keep[1][OFF_RES + RES_ROWS:][:T * 3584 * 4].view(torch.float32).view(T, 3584).to(dev)
            for j, (c, fi) in enumerate(zip(C, f[w])):
                ids, wt, rows, row_map, band_map = ws[w].calls[j]
                sv = ws[w].served[j]
                want = (ids >= 0) & (row_map[ids.clamp_min(0).long()] < 0) & (band_map[ids.clamp_min(0).long()] >= 0)
                if not torch.equal(sv != 0, want) and (j % 4) != 3:              # (20 band experts: past the call's 16)
                    check(f"{w}, layer {j}: the served flags", False)
                has = bool((sv != 0).any())
                nb[w] += has
                ref = (c.float() + (rtx if has and answer else 0.0) + mean_sum(rows, ids, wt, sv)).to(torch.bfloat16)
                d = ulps(fi, ref)
                far += int((d > 1).sum())
                eqs += int((d == 0).sum())
                tot += d.numel()
        eq = all(torch.equal(a_, b_) for a_, b_ in zip(o["A"], o["B"]))
        if warm >= 3:
            sums[warm] = o["A"]
        cnt = all(int(ST[w][2].gb.st[W_ADDED if answer else W_TIMEOUT]) == nb[w] and
                  int(ST[w][2].gb.st[W_EMPTY]) == 92 - nb[w] and int(ST[w][2].gb.st[W_PAD0]) == 0 for w in "AB")
        words = all(int(ST[w][2].gb.st[21]) == int(ST[w][0].seq.item()) * 256 + 92 for w in "AB")
        check(f"the send's word, {form}{'' if answer else ', no answer'}{', in parts' if parts else ''}, up_warm {warm}: of {tot} values {eqs} equal torch's, {far} over one "
              f"step away; A == B {eq}; calls with band experts {nb}, the counters {cnt}, the word {words}; status A "
              f"{A.status.tolist()} B {B.status.tolist()}",
              eqs > 0.995 * tot and far < 1e-4 * tot and eq and cnt and words and bad(A) == 0 and bad(B) == 0)
    d = torch.cat([ulps(a_, b_).flatten() for a_, b_ in zip(sums[3], sums[4])])
    check(f"k_up_flow's layer outputs against k_up_land's (other orders of the same sums): {float((d == 0).float().mean()):.4%} "
          f"equal, {int((d > 1).sum())} of {d.numel()} over one BF16 step apart", float((d == 0).float().mean()) > 0.97 and
          float((d > 1).float().mean()) < 1e-3)
    # from graphs, the segment in pinned host memory as served: the forms' times
    bind_word(host=True)
    for w in "AB":
        ST[w][2].fin_rows = True
    keep = {}
    forms = [("edges", 0, 1, 0), ("word", 0, 1, 0), ("edges", 0, 3, 0), ("word", 0, 3, 0), ("word", 2, 3, 0), ("word", 0, 3, 1),
             ("word", 1, 3, 1), ("word", 2, 3, 1), ("word", 0, 4, 1), ("word", 2, 4, 1)]
    for form, trig, warm, parts in forms:                    # (K31_FIN_TRIG; the receive: K31_LS_UP_WARM; K31_FIN_PARTS)
        set_warm(warm)
        for w in "AB":
            ST[w][2].fin_trig, ST[w][2].fin_parts = trig, bool(parts)
        bufs = {w: {j: torch.zeros_like(shared) for j in range(22, 92, 23)} for w in "AB"}
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=sA):                # (both stations in one graph: their sends wait for each other)
            sB.wait_stream(sA)
            word_begin()
            for j in range(len(layers)):
                ys = word_pair(j, form, spin=max(MM_SPIN, 200000))
                for w in "AB":
                    if j in bufs[w]:                         # (a copy would stand before every next layer)
                        with torch.cuda.stream(ST[w][1]):
                            bufs[w][j].copy_(ys[w])
            for s_ in (sB, ws["A"].aux, ws["B"].aux):
                sA.wait_stream(s_)
        keep[form, trig, warm, parts] = (gr, bufs)
    q_ = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]  # noqa: E731
    first = {}
    for rep in range(2):
        for form in forms:
            gr, bufs = keep[form]
            good, ts = 0, []
            posted = [X.lnk.lk.duo_proxy_parts(X.proxy) for X in (A, B)]
            t_ = {k_: [] for k_ in ("lead", "known", "ring", "weights", "end")}
            for it in range(20):
                word_step()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.cuda.stream(sA):
                    gr.replay()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e6 / 92)
                got = [t for w in "AB" for t in bufs[w].values()]
                ref = first.setdefault(form[2], [t.clone() for t in got])
                good += all(torch.equal(x_, y_) for x_, y_ in zip(got, ref)) and \
                    all(torch.equal(x_, y_) for x_, y_ in zip(bufs["A"].values(), bufs["B"].values()))
                for X in (A, B):
                    p = X.stamps_p.cpu()
                    X.stamps_p.zero_()
                    for j in range(1, len(layers)):
                        r_, r0_ = p[j * lockstep.CALLS], p[(j - 1) * lockstep.CALLS]
                        t_["lead"].append(float(r_[1] - r0_[8]) / 1e3)
                        t_["known"].append(float(r_[2] - r_[1]) / 1e3)
                        t_["ring"].append(float(r_[3] - r_[2]) / 1e3)
                        t_["weights"].append(float(r_[13] - r_[3]) / 1e3)
                        t_["end"].append(float(r_[8] - r_[3]) / 1e3)
            posted = [X.lnk.lk.duo_proxy_parts(X.proxy) - n_ for X, n_ in zip((A, B), posted)]
            check(f"from graphs, {form[0]}, trigger {form[1]}, up_warm {form[2]}, parts {form[3]} (posted by them {posted}): "
                  f"{good} of 20 alike, A == B; the finish starts "
                  f"{q_(t_['lead'], .5):.2f} us after the last layer's end, its answer is known {q_(t_['known'], .5):.2f} later, it "
                  f"rings {q_(t_['ring'], .5):.2f} (p90 {q_(t_['ring'], .9):.2f}) after that; the receive's weights are in "
                  f"{q_(t_['weights'], .5):.2f} after the ring, it ends {q_(t_['end'], .5):.2f} after it; {q_(ts, .5):.2f} us a "
                  f"layer; status A {A.status.tolist()} B {B.status.tolist()}", good == 20 and bad(A) == 0 and bad(B) == 0 and
                  all((n_ > 0.95 * 20 * 92) if form[3] else n_ == 0 for n_ in posted))      # (the bell may be seen first)
    set_warm(0)


if os.environ.get("ONLY", "") in ("", "word"):
    word_tests()
if os.environ.get("ONLY") == "word":
    print("FIN ROWS: " + ("ALL PASS" if ok else "FAILED"), flush=True)
    sys.stdout.flush()
    os._exit(0 if ok else 1)

PK = {w: [picks(1000 * (w == "B") + j, j % 10) for j in range(len(layers))] for w in "AB"}
for kind in ("added", "empty", "error", "never"):
    bind(fused(kind, 1), fused(kind, 2))
    outs, fins = {"A": [], "B": []}, {"A": [], "B": []}

    def work(who):
        ls, st, fz, C, M = ST[who]
        with torch.cuda.stream(st):
            ls.step(T)
            for j, (L, c) in enumerate(zip(layers, C)):
                outs[who].append(layer_mean(ls, fz, L, c, PK[who][j], h, fin=fins[who]))
    both(work)
    torch.cuda.synchronize()
    far = eqs = tot = 0
    worst = []
    for w in "AB":
        fz, C = ST[w][2], ST[w][3]
        rtx = 0.0
        if kind == "added":
            rtx = fz._keep[1][OFF_RES + RES_BYTES + RES_ROWS:][:T * 3584 * 4].view(torch.float32).view(T, 3584).to(dev)
        for j, (c, f) in enumerate(zip(C, fins[w])):
            ref = (c.float() + rtx + mean_sum(*PK[w][j])).to(torch.bfloat16)
            d = ulps(f, ref)
            far += int((d > 1).sum())
            eqs += int((d == 0).sum())
            tot += d.numel()
            worst.append(int(d.max()))
    eq = all(torch.equal(a, b) for a, b in zip(outs["A"], outs["B"]))
    n = [int(ST[w][2].gb.st[{"added": W_ADDED, "empty": W_EMPTY, "error": W_ERROR, "never": W_TIMEOUT}[kind]]) for w in "AB"]
    words = all(int(ST[w][2].gb.st[W_PAD0]) == 0 and int(ST[w][2].gb.st[W_PAD1]) == int(ST[w][0].seq.item()) * 256 + 92
                for w in "AB")
    check(f"the finish's own mean sum, {kind}: of {tot} values {eqs} equal torch's, {far} over one step away (worst "
          f"{max(worst)}); A == B {eq}; calls counted {n}, the ticket and the sequence word {words}; status A "
          f"{A.status.tolist()} B {B.status.tolist()}",
          eqs > 0.995 * tot and far < 1e-4 * tot and eq and n == [92, 92] and words and bad(A) == 0 and bad(B) == 0)
bind(fused("added", 1), fused("added", 2))
gA, gB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
bufA = [torch.zeros_like(shared) for _ in layers]
bufB = [torch.zeros_like(shared) for _ in layers]
for who, gr, buf in (("A", gA, bufA), ("B", gB, bufB)):
    ls, st, fz, C, M = ST[who]
    with torch.cuda.graph(gr, stream=st):
        for j, (L, c, o) in enumerate(zip(layers, C, buf)):
            o.copy_(layer_mean(ls, fz, L, c, PK[who][j], h, spin=MM_SPIN))
good, ref_ = 0, None
for _ in range(5):
    for s_, X, gr in ((sA, A, gA), (sB, B, gB)):
        with torch.cuda.stream(s_):
            X.step(T)
            gr.replay()
    torch.cuda.synchronize()
    ref_ = ref_ or [o.clone() for o in bufA]
    good += all(torch.equal(a, b) and torch.equal(a, r) for a, b, r in zip(bufA, bufB, ref_))
check(f"the finish's own mean sum from CUDA graphs: {good} of 5 with A == B == the first's; status A {A.status.tolist()} "
      f"B {B.status.tolist()}", good == 5 and bad(A) == 0 and bad(B) == 0)
# its times, the segment in pinned host memory as served, against the finish by rows with the sum already there
for mean in (False, True):
    bind(fused("added", 1, host=True), fused("added", 2, host=True))
    for w in "AB":
        ST[w][2].fin_rows = True
    ring, wait = [], []

    def work(who):
        ls, st, fz, C, M = ST[who]
        with torch.cuda.stream(st):
            ls.step(T)
            for j, (L, c, m) in enumerate(zip(layers, C, M)):
                if mean:
                    layer_mean(ls, fz, L, c, PK[who][j], h)
                else:
                    lean_layer(ls, fz, L, c, m, h)
    for rep in range(6):
        both(work)
        torch.cuda.synchronize()
        if rep:
            for X in (A, B):
                p = X.stamps_p.cpu()
                ks = [j * lockstep.CALLS for j in range(1, len(layers))]
                ring += [float(p[k, 3] - p[k, 1]) / 1e3 for k in ks]
                wait += [float(p[k, 2] - p[k, 1]) / 1e3 for k in ks]
    ring.sort()
    wait.sort()
    print(f"      {'its own mean sum' if mean else 'the sum given  '}: start -> the answer known p50 "
          f"{wait[len(wait) // 2]:.2f}, start -> ring p50 {ring[len(ring) // 2]:.2f} / p90 {ring[int(len(ring) * .9)]:.2f} us",
          flush=True)
if os.environ.get("ONLY") == "mean":
    print("FIN ROWS: " + ("ALL PASS" if ok else "FAILED"), flush=True)
    sys.stdout.flush()
    os._exit(0 if ok else 1)

# plain: without the send, with the RMS statistic
for kind in ("added", "empty"):
    for ms in (True, False):
        fz = fused(kind, 3)
        same = 0
        for c, m in zip(CA, MA):
            o1, o2 = c.clone(), c.clone()
            r1 = torch.zeros(8, dtype=torch.float32, device=dev)
            r2 = torch.zeros(8, dtype=torch.float32, device=dev)
            fz.fin_rows = False
            fz.finish(o1, msum=m if ms else None, rstd=r1, eps=EPS)
            fz.fin_rows = True
            fz.finish(o2, msum=m if ms else None, rstd=r2, eps=EPS)
            torch.cuda.synchronize()
            same += torch.equal(o1, o2) and torch.equal(r1, r2)
        check(f"plain, {kind}{' + the cut-mean sum' if ms else ''}: rows and statistic == band_finish_bf16's in {same} of 92",
              same == 92)

# graphs: 92 lean layers on each station, the finish by rows
bind(fused("added", 1), fused("added", 2))
outs, _ = forward(True)
gA, gB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
bufA = [torch.zeros_like(shared) for _ in layers]
bufB = [torch.zeros_like(shared) for _ in layers]
for who, gr, buf in (("A", gA, bufA), ("B", gB, bufB)):
    ls, st, fz, C, M = ST[who]
    with torch.cuda.graph(gr, stream=st):
        for L, c, m, o in zip(layers, C, M, buf):
            o.copy_(lean_layer(ls, fz, L, c, m, h, spin=MM_SPIN))
good = 0
for _ in range(5):
    with torch.cuda.stream(sA):
        A.step(T)
        gA.replay()
    with torch.cuda.stream(sB):
        B.step(T)
        gB.replay()
    torch.cuda.synchronize()
    good += all(torch.equal(a, b) for a, b in zip(bufA, bufB)) and all(torch.equal(a, b) for a, b in zip(bufA, outs["A"]))
check(f"5 forwards of 92 lean layers from CUDA graphs: {good} of 5 with A == B == eager; status A {A.status.tolist()} "
      f"B {B.status.tolist()}", good == 5 and bad(A) == 0 and bad(B) == 0)

# stamps and timing: the segment in pinned host memory, as served
q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")  # noqa: E731
rowsk = [j * lockstep.CALLS for j in range(1, len(layers))]
res, graphs = {}, {}
for rows in (False, True):
    bind(fused("added", 1, host=True), fused("added", 2, host=True))
    forward(rows)
    ring, wait = [], []
    for _ in range(5):
        forward(rows)
        for X in (A, B):
            p = X.stamps_p.cpu()
            ring += [float(p[k, 3] - p[k, 2]) / 1e3 for k in rowsk]
            wait += [float(p[k, 2] - p[k, 1]) / 1e3 for k in rowsk]
    ring.sort()
    wait.sort()
    res[rows] = ring
    print(f"      {'by rows' if rows else 'one CTA'}: start -> the answer known p50 {q(wait, .5):.2f} / p90 {q(wait, .9):.2f} us, "
          f"answer known -> ring p50 {q(ring, .5):.2f} / p90 {q(ring, .9):.2f} us", flush=True)
    grs = {}
    for who in "AB":
        ls, st, fz, C, M = ST[who]
        grs[who] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(grs[who], stream=st):
            for L, c, m in zip(layers, C, M):
                lean_layer(ls, fz, L, c, m, h, spin=MM_SPIN)
    graphs[rows] = (grs, ST["A"][2], ST["B"][2])


def timed(grs, n=50):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for X, s, w in ((A, sA, "A"), (B, sB, "B")):
            with torch.cuda.stream(s):
                X.step(T)
                grs[w].replay()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6 / 92)
    ts.sort()
    return ts[len(ts) // 2], ts[int(len(ts) * 0.9)]


t0, t1 = timed(graphs[False][0]), timed(graphs[True][0])
t0b, t1b = timed(graphs[False][0]), timed(graphs[True][0])
print(f"      92 layers from graphs, both ways, each with a {MM_SPIN}-cycle MegaMoE stand-in: one CTA {t0[0]:.2f} / {t0b[0]:.2f} "
      f"us per layer, by rows {t1[0]:.2f} / {t1b[0]:.2f}", flush=True)
check(f"the answer known -> the ring, by rows: p50 {q(res[True], .5):.2f} us (registered: 4.5 or less), one CTA "
      f"{q(res[False], .5):.2f}", q(res[True], .5) <= 4.5)
check(A.line() + " | " + B.line(), bad(A) == 0 and bad(B) == 0)
print("FIN ROWS: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
