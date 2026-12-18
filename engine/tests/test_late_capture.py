"""latetier.LsTier's late streams under CUDA graph capture on one GB300 (window LTG3c's a0, 12-17: "capturing stream has
unjoined work" at the first decode graph with late jobs, K31_LATE_STREAMS=2: the last job's send on the late stream was
never joined). One station: a stand-in lockstep whose late message is a copy on the stream it is given (the peer's
rows are the station's own) and whose lean landing is a fixed partial; a stand-in pool segment (pinned pages, no pool:
a take finds no record, the oracle its prefilled one); late.cu's kernels, the int8 GEMV and the tier's own code. The
engine's order of the tier's hooks over the 92 layers (hook.py): note_ops after _pre_attn_norm (K31_LATE_OPERAND),
attn_hook after a KDA layer's in_proj, join at _post_attn_norm, post after unitk, post_launch after MegaMoE's launch,
arm before the receiver, the receiver's y_r into the armed slot, after_receiver. For each switch set (the quality
mode's form; the oracle a0 / a0f / a0n; the fused send; normal priority; the landing at the receiver; one late
stream; the classic job) and each decode shape (a whole call of 1, 2, 4, 5 or 8 rows; split batches 8 + 4 and
8 + 8 + 8, which post no job): an eager forward (nothing left open at its end), a capture (it must end: every fork
joined), three replays bit-equal to the eager forward.
    python3 -I engine/tests/test_late_capture.py [ENGINE_DIR]   (the image, one GB300; build_late.sh first)
                                                                                     ("LATE CAPTURE: ALL PASS")"""
import os
import sys
import time
import types

os.environ.setdefault("K31_PDL", "1")                          # (the release's programmatic launches, as fast.env)
os.environ.setdefault("K31_I8_PDL", "1")
os.environ["K31_LATE"] = "1"
os.environ["K31_LATE_LAG"] = "2"
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "/engine")
import torch  # noqa: E402

from k31_engine import late, latetier, w8i  # noqa: E402

dev = torch.device("cuda")
H, N = late.H, 7168
LAST = 92
FULL0 = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92}
KDA = {L for L in range(LAST + 1) if L not in FULL0}
lib = latetier.Lib(os.environ.get("K31_LATE_LIB", os.path.join(sys.path[0], "band", "liblate.so")))
lo = lib.layout
g = torch.Generator(device=dev).manual_seed(41)
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def eqb(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


class FakeLs:
    """the lockstep's late pieces for one station: the late message a copy on the given stream (its peer's rows are
    this station's own), the lean landing a fixed partial in the plain layout, y_r's pointer recorded"""

    def __init__(self):
        self.me = 0
        self.up = types.SimpleNamespace(duo_up_set_yr=self._yr)
        self.yr_ptr = None
        self.peer = torch.zeros((LAST + 1, late.MAXT, H), dtype=torch.bfloat16, device=dev)
        self.slots = torch.zeros((LAST + 1, late.MAXT, H), dtype=torch.bfloat16, device=dev)
        self.lean = (torch.randn((late.MAXT, H), generator=g, device=dev) * 0.3).to(torch.bfloat16)
        self.seq = torch.zeros(1, dtype=torch.int64, device=dev)
        self.sent = 0

    def _yr(self, p):
        self.yr_ptr = p

    def live(self):
        return True

    def lean_landing(self, idx, call):
        return self.lean.data_ptr()

    def late_slot(self, idx, call):
        return self.slots[idx].data_ptr()

    def late_send(self, idx, call, v, stream, fused=False):
        with torch.cuda.stream(stream):
            T = v.shape[0]
            self.peer[idx][:T].copy_(self.slots[idx][:T] if fused else v)
        self.sent += 1

    def late_recv(self, idx, call, v_own, out, stream):
        with torch.cuda.stream(stream):
            T = v_own.shape[0]
            out.copy_((v_own.float() + self.peer[idx][:T].float()).to(torch.bfloat16))


seg = latetier.Segment(lib)
seg.set(lo["state"], 1)                                      # (the pool runs: a take that finds nothing is late)
for s in range(lo["nslot"]):                                 # (the oracle's record: small rows in PREFIX[s][0], distinct per slot:
    #                                                          a job landing another layer's rows shows)
    seg.prefix(s, 1, late.MAXT)[:] = (torch.randn((late.MAXT, H), generator=g, device=dev) * 0.05).to(
        torch.bfloat16).view(torch.int16).cpu().numpy()
row_map = torch.full((late.E,), -1, dtype=torch.int32, device=dev)
bank_map = torch.where(torch.arange(late.E, device=dev) < 64, torch.arange(late.E, device=dev),
                       torch.full((late.E,), -1, device=dev)).to(torch.int32)
STS = {L: types.SimpleNamespace(idx=L, row_map=row_map, bank_map=bank_map, band_map=None, cut_mean=None)
       for L in range(1, LAST + 1)}
gn = (1 + 0.1 * torch.randn((H,), generator=g, device=dev)).to(torch.bfloat16)
ROT = types.SimpleNamespace(norm=types.SimpleNamespace(weight=gn, variance_epsilon=1e-6))
WB = (torch.randn((N, H), generator=g, device=dev) * H ** -0.5).to(torch.bfloat16)
WUP = w8i.I8W(WB)                                            # (the late landing's GEMV, on S_land)
WMAIN = w8i.I8W(WB)                                          # (the receiver's, on main: its own scratch, as the streams overlap)
I8 = (WUP,)
WMIX = (torch.randn((N, H), generator=g, device=dev) * N ** -0.5).to(torch.bfloat16)   # (the latent rows from h)
H0 = (torch.randn((24, N), generator=g, device=dev) * 0.5).to(torch.bfloat16)


def route(rows, seed):
    gg = torch.Generator(device=dev).manual_seed(seed)
    ids = torch.randint(0, late.E, (rows, 16), generator=gg, device=dev, dtype=torch.int32)
    ids[:, 0] = torch.randint(0, 64, (rows,), generator=gg, device=dev, dtype=torch.int32)   # (a candidate a row)
    w = torch.rand((rows, 16), generator=gg, device=dev) * 0.3 + 0.01
    return ids, w, torch.full((rows, 16), -1, dtype=torch.int32, device=dev)


ROUTES = {r: route(r, 100 + r) for r in (1, 2, 4, 5, 8)}


def rms(x):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * gn


def forward(t, calls):
    """one decode forward of sum(calls) rows through the 92 layers, the tier's hooks where the engine calls them"""
    main = torch.cuda.current_stream()
    T = sum(calls)
    h = H0[:T].clone()
    res = torch.zeros((T, 10, N), dtype=torch.bfloat16, device=dev)         # (the AttnRes blocks: L // 12 + 1 <= 8)
    for L in range(1, LAST + 1):
        prefix = (h.float() * 0.9).to(torch.bfloat16)                       # _pre_attn_norm: the running sum
        if latetier.OPERAND != "0":
            t.note_ops(L, prefix, res, L % 12 == 0)
        a = (prefix.float() * 0.5).to(torch.bfloat16)                       # in_proj
        if L in t.kda_layers:
            t.attn_hook(L, main)
        attn = (a.float() + 0.01).to(torch.bfloat16)                        # the attention core
        if t.pend is not None or t.pend2 or t.posted or t.land_pend or t.used:   # _post_attn_norm
            attn = t.join(L, attn, res)
        lat = (attn @ WMIX).contiguous()                                    # the latent rows [T, 3584]
        outs, row0 = [], 0
        for c, rows in enumerate(calls):
            x = lat[row0:row0 + rows].contiguous()
            ids, w, urows = ROUTES[rows]
            t.post(STS[L], x, ids, w, urows, main, None, False, call=c, sub=len(calls) > 1)   # after unitk
            final = (x.float() * 1.1).to(torch.bfloat16)                    # MegaMoE: this station's partial
            if t.post_pend is not None:
                t.post_launch(main)
            armed = t.arm(L, rows)
            u = (final.float() + t.ls.lean[:rows].float()).to(torch.bfloat16)   # the receiver
            y = WMAIN(rms(u))
            if armed and t.ls.yr_ptr is not None:                           # (k_up_flow stores y_r at the armed slot)
                for sl in (0, 1):
                    if t.yr2[sl].data_ptr() == t.ls.yr_ptr:
                        t.yr2[sl][:rows].copy_(y)
                t.ls.yr_ptr = None
            if armed:
                t.after_receiver(L, final, ROT, I8, False, main)
            outs.append(y)
            row0 += rows
        h = (torch.cat(outs) if len(outs) > 1 else outs[0]) + attn
    return h


SETS = [   # name, STREAMS, PRIO, SENDFUSE, ORACLE, LAND, OPERAND, ANY
    ("quality (a4's form)", 2, -1, 0, 0, "attn", "block", 1),
    ("a0", 2, -1, 0, 1, "attn", "block", 1),
    ("a0f", 2, -1, 1, 1, "attn", "block", 1),
    ("a0n", 2, 0, 0, 1, "attn", "block", 1),
    ("a4 fused", 2, -1, 1, 0, "attn", "block", 1),
    ("a4 normal priority", 2, 0, 0, 0, "attn", "block", 1),
    ("the landing at the receiver", 2, -1, 0, 0, "recv", "0", 1),
    ("one late stream (LTG3b's)", 1, -1, 0, 1, "attn", "block", 1),
    ("one late stream at the receiver", 1, -1, 0, 0, "recv", "0", 1),
    ("the classic job", 2, -1, 0, 0, "attn", "block", 0),
]
SHAPES = [[1], [2], [4], [5], [8], [8, 4], [8, 8, 8]]
t0 = time.time()
for name, streams, prio, fuse, oracle, land, operand, any_ in SETS:
    latetier.LAG, latetier.STREAMS, latetier.PRIO, latetier.SENDFUSE = 2, streams, prio, fuse == 1
    latetier.ORACLE, latetier.LAND_AT, latetier.OPERAND, latetier.ANY = oracle == 1, land, operand, any_ == 1
    latetier.POST_AT, latetier.TAKE, latetier.CAP = "moe", "timed", 4
    t = latetier.LsTier(dev, lib, seg, None)
    t.cfg = {L: (4, 0, 16, 1e6) for L in range(1, LAST - 3)}   # (88 jobs a forward, 0 mod 4: each layer's job takes the
    #                                                               same slot every forward, so the oracle's rows (PREFIX[s][0], distinct per
    #                                                               slot) are the same in the eager forward and every replay)
    t.last_moe, t.kda_layers = LAST, KDA
    ls = FakeLs()
    t.attach(ls, lambda ls_=ls: ls_)
    good, notes = True, []
    for calls in SHAPES:
        shape = "+".join(str(c) for c in calls)
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                ref = forward(t, calls)
                torch.cuda.current_stream().synchronize()
            left = [k for k, v in (("posted", t.posted), ("pend2", t.pend2), ("land_pend", t.land_pend),
                                   ("used", t.used)) if v]
            if left:
                good = False
                notes.append(f"{shape}: the eager forward left {left} open")
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                out = forward(t, calls)
            same = True
            for _ in range(3):
                gr.replay()
                torch.cuda.synchronize()
                same &= eqb(out, ref)
            if not same:
                good = False
                notes.append(f"{shape}: the replays differ from the eager forward")
            del gr
        except Exception as ex:  # noqa: BLE001
            good = False
            notes.append(f"{shape}: {type(ex).__name__}: {str(ex)[:160]}")
            torch.cuda.synchronize()
    jobs = int(t.st[2])
    check(f"{name} (STREAMS {streams}, PRIO {prio}, SENDFUSE {fuse}, ORACLE {oracle}, LAND {land}, OPERAND {operand}, "
          f"ANY {any_}): {len(SHAPES)} decode shapes captured and replayed, {jobs} jobs posted, {ls.sent} messages"
          + (f" ({'; '.join(notes[:4])})" if notes else ""), good and jobs > 0)
    del t
    torch.cuda.empty_cache()
print(f"note  {time.time() - t0:.0f} s; K31_PDL={os.environ['K31_PDL']}", flush=True)
print("LATE CAPTURE: ALL PASS" if ok else "LATE CAPTURE: FAILED", flush=True)
sys.exit(0 if ok else 1)
