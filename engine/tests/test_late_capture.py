"""latetier.LsTier's late streams under CUDA graph capture on one GB300 (window LTG3c's a0, 12-17: "capturing stream has
unjoined work" at the first decode graph with late jobs, K31_LATE_STREAMS=2: the last job's send on the late stream was
never joined). One station: a stand-in lockstep whose late message is a copy on the stream it is given (the peer's
rows are the station's own) and whose lean landing is a fixed partial; a stand-in pool segment (pinned pages, no pool:
a take finds no record, the oracle its prefilled one); late.cu's kernels, the int8 GEMV and the tier's own code. The
engine's order of the tier's hooks over the 92 layers (hook.py): note_ops after _pre_attn_norm (K31_LATE_OPERAND),
attn_hook after a KDA layer's in_proj, join at _post_attn_norm, post after unitk, post_launch after MegaMoE's launch,
arm before the receiver, the receiver's y_r into the armed slot, after_receiver. For each switch set (the quality
mode's form; the oracle a0 / a0f / a0n; the fused send; normal priority; the landing at the receiver; one late
stream; the classic job; K31_LATE_STAGER's forms, with the full split (+c) and with the AttnRes cluster mix after the
join (+m)) and each decode shape (a whole call of 1, 2, 4, 5 or 8 rows; split batches 8 + 4 and 8 + 8 + 8, which post
no job): an eager forward (nothing left open at its end), a capture (it must end: every fork joined), three replays
bit-equal to the eager forward; a stager wait gives up after ~5 ms here. Then K31_LATE_STAGER's give-up in both grids:
a flag that never holds this forward's number, a bound of 80 polls (~20 us): dst stored unchanged, every program
counted, z, y and the coefficients never read (null pointers: a read would fault). Last, informational SWEEP lines:
how many spinning stager programs keep the landing's cluster GEMV from running (each form, 1-8 rows).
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
# The sets marked +m (12-18, a review late-11 section 4): the engine's AttnRes mix after the join, the image's cluster
# kernel (k31_engine.attnres7: seven 128-thread blocks a row, a programmatic launch that triggers its own dependents
# first), so the stager's dependent is the live graph's clustered one, not a plain torch kernel. Its own weights.
gm = torch.Generator(device=dev).manual_seed(77)
WN, WO = ((1 + 0.1 * torch.randn((N,), generator=gm, device=dev)).to(torch.bfloat16) for _ in range(2))
WQ = (torch.randn((N,), generator=gm, device=dev) * N ** -0.5).to(torch.bfloat16)
MIX = [False]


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
    if latetier.STAGER != "0":                     # (the lockstep's seq advances before a forward's first exchange: the
        t.ls.seq.add_(1)                           #  number S_land's releases carry and the stagers wait for)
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
        if MIX[0]:                                                          # the MoE's AttnRes mix (+m sets)
            from k31_engine import attnres7
            attn = attnres7.run(prefix, attn, res, WN, WQ, WO, 2, -1, 1e-6, 1e-6)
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


SETS = [   # name, STREAMS, PRIO, SENDFUSE, ORACLE, LAND, OPERAND, ANY, STAGER
    ("quality (a4's form)", 2, -1, 0, 0, "attn", "block", 1, "0"),
    ("a0", 2, -1, 0, 1, "attn", "block", 1, "0"),
    ("a0f", 2, -1, 1, 1, "attn", "block", 1, "0"),
    ("a0n", 2, 0, 0, 1, "attn", "block", 1, "0"),
    ("a4 fused", 2, -1, 1, 0, "attn", "block", 1, "0"),
    ("a4 normal priority", 2, 0, 0, 0, "attn", "block", 1, "0"),
    ("the landing at the receiver", 2, -1, 0, 0, "recv", "0", 1, "0"),
    ("one late stream (LTG3b's)", 1, -1, 0, 1, "attn", "block", 1, "0"),
    ("one late stream at the receiver", 1, -1, 0, 0, "recv", "0", 1, "0"),
    ("the classic job", 2, -1, 0, 0, "attn", "block", 0, "0"),
    # K31_LATE_STAGER (12-18, speed plan #1): the delta joins as stagers; each shape's eager forward also against the
    # same set's event form (STAGER 0), bit for bit (the oracle's rows land a share in every job)
    ("quality with the stager", 2, -1, 0, 0, "attn", "block", 1, "1"),
    ("a0 with the stager", 2, -1, 0, 1, "attn", "block", 1, "1"),
    ("a0 with the stager, a program a row", 2, -1, 0, 1, "attn", "block", 1, "row"),
    ("a0 with the stager, the landing at the receiver", 2, -1, 0, 1, "recv", "0", 1, "1"),
    # (12-18 13:xx, after window BUNIT: late.add's grid gave up whole joins at 28+ programs, the row grid never; the
    # stager now triggers its dependents only after its wait. +c: K31_LATE_STAGER_CARVE, the stager's kernel asking for
    # the full shared-memory split; +m: the AttnRes mix after the join, the live graph's clustered programmatic
    # dependent. LTG3s3 runs a stager form only if its quality, a0 and quality +m sets pass: ltg3.sh's plan check)
    ("quality (a4's form), the AttnRes mix after it", 2, -1, 0, 0, "attn", "block", 1, "0+m"),
    ("quality with the stager, a program a row", 2, -1, 0, 0, "attn", "block", 1, "row"),
    ("quality with the stager, a program a row, the AttnRes mix after it", 2, -1, 0, 0, "attn", "block", 1, "row+m"),
    ("quality with the stager, the full split", 2, -1, 0, 0, "attn", "block", 1, "1+c"),
    ("a0 with the stager, the full split", 2, -1, 0, 1, "attn", "block", 1, "1+c"),
    ("quality with the stager, the full split, the AttnRes mix after it", 2, -1, 0, 0, "attn", "block", 1, "1+c+m"),
]
SHAPES = [[1], [2], [4], [5], [8], [8, 4], [8, 8, 8]]
t0 = time.time()
latetier.STAGER_TMO_US = 5000      # (the sets: a stager wait gives up after ~5 ms, 100 times a landing here; serving: 100 ms)
for name, streams, prio, fuse, oracle, land, operand, any_, stager in SETS:
    stg, opts = stager.split("+")[0], stager.split("+")[1:]
    MIX[0], latetier.STAGER_CARVE = "m" in opts, "c" in opts
    latetier.LAG, latetier.STREAMS, latetier.PRIO, latetier.SENDFUSE = 2, streams, prio, fuse == 1
    latetier.ORACLE, latetier.LAND_AT, latetier.OPERAND, latetier.ANY = oracle == 1, land, operand, any_ == 1
    latetier.POST_AT, latetier.TAKE, latetier.CAP, latetier.STAGER = "moe", "timed", 4, stg
    t = latetier.LsTier(dev, lib, seg, None)
    t.cfg = {L: (4, 0, 16, 1e6) for L in range(1, LAST - 3)}   # (88 jobs a forward, 0 mod 4: each layer's job takes the
    #                                                               same slot every forward, so the oracle's rows (PREFIX[s][0], distinct per
    #                                                               slot) are the same in the eager forward and every replay)
    t.last_moe, t.kda_layers = LAST, KDA
    ls = FakeLs()
    t.attach(ls, lambda ls_=ls: ls_)
    good, notes, gave = True, [], []
    for calls in SHAPES:
        shape = "+".join(str(c) for c in calls)
        g0 = int(t.stg_err[0])
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                ref = forward(t, calls)
                torch.cuda.current_stream().synchronize()
            left = [k for k, v in (("posted", t.posted), ("pend2", t.pend2), ("land_pend", t.land_pend),
                                   ("used", t.used), ("kept", t.kept)) if v]
            if left:
                good = False
                notes.append(f"{shape}: the eager forward left {left} open")
            if stg != "0":                         # (the same set's event form, eager: the same bits)
                latetier.STAGER = "0"
                with torch.cuda.stream(torch.cuda.Stream()):
                    ref0 = forward(t, calls)
                    torch.cuda.current_stream().synchronize()
                latetier.STAGER = stg
                if not eqb(ref0, ref):
                    good = False
                    notes.append(f"{shape}: the stager's forward differs from the event form's")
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
        if int(t.stg_err[0]) > g0:
            gave.append(f"{shape}: {int(t.stg_err[0]) - g0}")
    jobs = int(t.st[2])
    gave_up = int(t.stg_err[0])
    if stg != "0" and (gave_up or t.n_stage == 0):
        good = False
        ps = t.stg_pst.tolist()
        notes.insert(0, f"the stager: {t.n_stage} delta joins built, {gave_up} waits gave up (by shape "
                        f"{', '.join(gave)}); program 0: {ps[2]} joins, the most polls {ps[0]}, {ps[1]} of at least "
                        f"{late.STAGE_LONG}")
    check(f"{name} (STREAMS {streams}, PRIO {prio}, SENDFUSE {fuse}, ORACLE {oracle}, LAND {land}, OPERAND {operand}, "
          f"ANY {any_}, STAGER {stager}): {len(SHAPES)} decode shapes captured and replayed, {jobs} jobs posted, "
          f"{ls.sent} messages" + (f", {t.n_stage} stager joins" if stg != "0" else "")
          + (f" ({'; '.join(notes[:4])})" if notes else ""), good and jobs > 0)
    del t
    torch.cuda.empty_cache()
MIX[0], latetier.STAGER_CARVE = False, False
# K31_LATE_STAGER's give-up (a review, late-7 section 1): a flag that never holds this forward's number and a bound of 80
# polls (~20 us; the bound counts polls, so all warps of a program give up together). Every program stores dst
# unchanged and counts itself, in both grids, and none reads z, y or the coefficients: they are null pointers here, so
# a read would fault the context (last in the unit for that reason, before the informational sweep).
import triton  # noqa: E402
Tg, Hg = 8, N
seq_g = torch.tensor([5], dtype=torch.int64, device=dev)
flag_g = torch.tensor([4], dtype=torch.int64, device=dev)            # (an older forward's number)
dst_g = torch.randn((Tg, Hg), generator=g, device=dev).to(torch.bfloat16)
nul32, nul16 = torch.empty(0, dtype=torch.float32, device=dev), torch.empty(0, dtype=torch.bfloat16, device=dev)
for rows_g in (False, True):
    BHg = triton.next_power_of_2(Hg) if rows_g else 1024
    progs = Tg * triton.cdiv(Hg, BHg)
    out_g = torch.zeros_like(dst_g)
    err_g = torch.zeros(1, dtype=torch.int32, device=dev)
    pst_g = torch.zeros(4, dtype=torch.int32, device=dev)
    try:
        late._lstage[(Tg, triton.cdiv(Hg, BHg))](dst_g, out_g, nul32, nul16, nul32, flag_g, seq_g, err_g, pst_g, Hg, Hg,
                                                Hg, 80, BH=BHg, SYNC=True, num_warps=8 if BHg > 1024 else 4)
        torch.cuda.synchronize()
        ps_g = pst_g.tolist()
        good_g = eqb(out_g, dst_g) and int(err_g[0]) == progs and ps_g[:3] == [80, 0, 1]
        note_g = f"{int(err_g[0])} of {progs} programs counted, program 0's statistics {ps_g[:3]} (80 polls, 1 join)"
    except Exception as ex:  # noqa: BLE001
        good_g, note_g = False, f"{type(ex).__name__}: {str(ex)[:160]}"
    check(f"the stager's give-up ({'a program a row' if rows_g else 'late.add grid'}): dst unchanged, {note_g}, "
          f"nothing else read", good_g)
# K31_LATE_STAGER's footprint (12-18, window BUNIT; informational: SWEEP lines, no check). n stager programs spin on main
# for a flag nobody has released yet; then, on a priority -1 stream, the landing's GEMV (WUP, clusters of 3) and the
# release. Whether the release reached them before the bound (20 ms), how long the stager took, program 0's polls.
# Every non-carve form first (K31_LATE_STAGER_CARVE's kernels are compiled apart, so their carveout reaches no other);
# then the GEMV launched before the spinners, the control.
try:
    side = torch.cuda.Stream(priority=-1)
    xs = (torch.randn((8, H), generator=gm, device=dev) * 0.5).to(torch.bfloat16)
    zs, ys = torch.zeros((8, N), dtype=torch.float32, device=dev), torch.zeros((8, N), dtype=torch.bfloat16, device=dev)
    ds, os_ = torch.zeros((8, N), dtype=torch.bfloat16, device=dev), torch.zeros((8, N), dtype=torch.bfloat16, device=dev)
    cs = torch.zeros((late.MAXT, 4), dtype=torch.float32, device=dev)
    fl, sq = torch.zeros(1, dtype=torch.int64, device=dev), torch.zeros(1, dtype=torch.int64, device=dev)
    er, ps_s = torch.zeros(1, dtype=torch.int32, device=dev), torch.zeros(4, dtype=torch.int32, device=dev)

    def sweep(T, rows, carve, first=False):
        sq.add_(1)
        er.zero_()
        ps_s.zero_()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        def landing():
            with torch.cuda.stream(side):
                WUP(xs[:T], zs[:T])
                late.release(fl, sq)
        e0.record()
        if first:
            landing()
        late.stage_add(ds[:T], zs[:T], ys[:T], cs, os_[:T], fl, sq, er, tmo_us=20_000, rows=rows, carve=carve,
                       pst=ps_s)
        e1.record()
        if not first:
            landing()
        torch.cuda.synchronize()
        n = T if rows else T * 7
        gv, ms, pl = int(er[0]), e0.elapsed_time(e1), int(ps_s[0])
        print(f"SWEEP {'a program a row' if rows else 'late.add grid'}{', the full split' if carve else ''}"
              f"{', the GEMV first' if first else ''}: {n} programs, {gv} gave up, the stager {ms:.3f} ms, program 0 "
              f"{pl} polls", flush=True)
        return n, gv
    first_fail = {}
    for rows, carve in ((False, False), (True, False), (False, True), (True, True)):
        for T in range(1, 9):
            n, gv = sweep(T, rows, carve)
            if gv and (rows, carve) not in first_fail:
                first_fail[(rows, carve)] = n
    sweep(8, False, False, first=True)
    print("SWEEP: the fewest spinning programs that gave up: " + "; ".join(
        f"{'a program a row' if r else 'late.add grid'}{', the full split' if c else ''} "
        f"{first_fail.get((r, c), 'none')}" for r, c in ((False, False), (True, False), (False, True), (True, True))),
        flush=True)
except Exception as ex:  # noqa: BLE001
    print(f"SWEEP: stopped by {type(ex).__name__}: {str(ex)[:200]}", flush=True)
print(f"note  {time.time() - t0:.0f} s; K31_PDL={os.environ['K31_PDL']}", flush=True)
print("LATE CAPTURE: ALL PASS" if ok else "LATE CAPTURE: FAILED", flush=True)
sys.exit(0 if ok else 1)
