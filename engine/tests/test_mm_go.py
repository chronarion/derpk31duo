"""K31_MM_GO (docs/hq.md, "MegaMoE by words") on one GB300: a decode call's MoE chain as the engine launches it, in CUDA graphs:
h -> the merged kernel (duo/hq.cu), the routing front on a stream of its own, the stager with real records, MegaMoE
(overlay/megamoe_k31_go, a bank of 128 staging rows and 104 others). Two ways:
  chain  K31_HQ_CHAIN as it is: MegaMoE behind the stager's end, K2's control block
  go     MegaMoE behind the words, the staged experts last; 8 - 24 stager blocks, in pairs or not
  bits   go's rows are chain's, bit for bit, in every replay. The staging rows are zeroed before each: a task that read one
         before the stager's word would compute with zeros. 5 rows from graphs; 1, 5 and 7 rows eagerly
  times  h -> MegaMoE's end of the same calls both ways, by the number of experts the call staged
   python3 -I /engine/tests/test_mm_go.py        (mounts: /engine, /duo)     ("MM GO: ALL PASS")
env: GO_NL (6) layers, GO_SRCS (60) inputs, GO_ARMS ("24p 24 16p 12p 8p": blocks, p = in pairs), GO_STAGE (24: experts with a record),
GO_DOWN (1: the shared half's down between the merged kernel and the stager, as K31_HQ_DOWN in L17)
GO_DOWNS (DerpK31Duo 1.6, round 19 item 3: where the shared half's down goes in the go arms; "" = GO_DOWN's place only):
  ahead  the merged kernel's programmatic dependent, before the stager and MegaMoE (K31_HQ_DOWN, 1.5's chain)
  none   no down (the bound: what MegaMoE gains when the down costs it nothing)
  side   on a stream of its own (priority -1) behind the merged kernel's end, beside the stager and MegaMoE's start
  late   behind MegaMoE on the forward's stream, its programmatic dependent (K31_HQ_LATE's place)
  For each: MegaMoE's rows and picks against the chain's (bits), the down's rows against the chain's down (bits), and the
  times from h to MegaMoE's end, to the down's end (a stamp on a stream of its own behind an event after the down), and
  to the later of the two ("MM GO END": the layer can go on only once both are there)"""
import os
import statistics
import sys
import types

os.environ.update(K31_SHARED_I8="1", K31_STAGER_STAGES="3", K31_STAGER_SWAR="1", K31_CARVEOUT="1", K31_PDL="1", K31_MEGAMOE_NOPREP="1",
                  K31_NOPREP_FRONT="1", K31_STAGE_ALL="1", PDL="1", MODE="fork", FORK_VIA="copy")
os.environ.setdefault("FORK", "/engine/overlay/megamoe_k31_go")
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
for _p in ("/engine", "/engine/tests", "/engine/tests/fork"):
    sys.path.insert(0, _p)
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

import k2_testlib as k2  # noqa: E402
import k31_fork_common as c  # noqa: E402
from k31_engine import hq, noprep, recfmt, sf6, sf6rows, shhalf, stager2, w8i  # noqa: E402

dev = torch.device("cuda")
LY, SRCS = int(os.environ.get("GO_NL", "6")), int(os.environ.get("GO_SRCS", "60"))
ARMS = [(int(a.rstrip("p")), int(a.endswith("p"))) for a in os.environ.get("GO_ARMS", "24p 24 16p 12p 8p").split()]
DOWN = os.environ.get("GO_DOWN", "1") == "1"
NSTAGE = int(os.environ.get("GO_STAGE", "24"))
E, H, LAT, I, SHARED, SLOTS, TAG = 896, 7168, 3584, 6144, 128, 16, 9
ROWS = SHARED + 104
g = torch.Generator(device=dev).manual_seed(5)
bad = []


def check(ok, text):
    print(("PASS  " if ok else "FAIL  ") + text, flush=True)
    if not ok:
        bad.append(text)


# ------------------------------------------------------------------------------------------------ MegaMoE and its bank
dg, desc = c.import_dg()
print(f"device {torch.cuda.get_device_name(0)}; headers: {desc}", flush=True)
sf6rows.check_go("/tmp/k31-fork-root")
group = c.init_group(29641)
exp = c.make_experts(ROWS, g, 16, "mmgo.experts", scale_lo=120, scale_hi=123)
symm = dg.get_symm_buffer_for_mega_moe(group, ROWS, 16, c.K, c.H, c.I, activation="situ", mma_type="fp8xfp4")


class Rows:
    pass


tw = Rows()
tw.w13_weight, tw.w13_weight_scale, tw.w2_weight, tw.w2_weight_scale = c.bank(exp)
tw._kernel_kwargs = dict(exp._kernel_kwargs)
sf6rows.attach(tw, sf6.encode(tw.w13_weight_scale), sf6.encode(tw.w2_weight_scale))
CTL = tw._k31_sf6_ctl[0]
BANK = (tw.w13_weight, tw.w2_weight, *tw._k31_sf6)

# ------------------------------------------------------------------------------------------------ the records
NB, R = 4, k2.LAYOUT_K2["record_bytes"]
rec = torch.empty((NB, R), dtype=torch.uint8).pin_memory()
for i in range(NB):
    rec[i].copy_(recfmt.k1_to_k2(k2.synth_records(1, seed=11 + i, wide_rows=4).to(dev), k2.LAYOUT_K2)[0][0].cpu())
STAGER = [stager2.Stager2(tw, SLOTS * q, k2.LAYOUT_K2, sms=int(os.environ.get("CHAIN_SMS", "48"))) for q in range(SHARED // SLOTS)]

# ------------------------------------------------------------------------------------------------ the merged kernel's weights
rnd = lambda n, k: (torch.randn(n, k, device=dev, generator=g) * k ** -0.5).to(torch.bfloat16)  # noqa: E731
WR = [rnd(E, H) for _ in range(2)]
PR = [hq.pack_router(WR[l % 2]).clone() for l in range(LY)]
LD = [w8i.I8W(rnd(LAT, H)) for _ in range(LY)]
HF = []
for l in range(LY):
    m = types.SimpleNamespace(gate_up_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(rnd(2 * I, H)),)),
                              down_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(rnd(H, I)),)),
                              act_fn=types.SimpleNamespace(beta=4.0, linear_beta=25.0))
    HF.append(shhalf.HalfI8(m, l % 2))
assert hq.lib().hq_carveout(100) == 0 and noprep._flib().k31_front_carveout(100) == 0


def layer_maps():
    """An expert's row (104 of them), its record (NSTAGE others); the rest is cut."""
    p = torch.randperm(E, device=dev, generator=g)
    row = torch.full((E,), -1, dtype=torch.int32, device=dev)
    row[p[:ROWS - SHARED]] = SHARED + torch.arange(ROWS - SHARED, dtype=torch.int32, device=dev)
    bank = torch.full((E,), -1, dtype=torch.int32, device=dev)
    bank[p[ROWS - SHARED:ROWS - SHARED + NSTAGE]] = torch.arange(NSTAGE, dtype=torch.int32, device=dev) % NB
    return row, bank


MAPS = [layer_maps() for _ in range(LY)]
bias = torch.zeros(E, device=dev)
pend = (torch.zeros(16, 16, dtype=torch.int32, device=dev), torch.zeros(16, 16, dtype=torch.int64, device=dev),
        torch.zeros(1, dtype=torch.int32, device=dev))
stats = torch.zeros(4, dtype=torch.int32, device=dev)
ctr = torch.zeros(1, dtype=torch.int64, device=dev)
words = torch.zeros(64, dtype=torch.int64, device=dev)         # [0] the front's, [16] the latent rows', [32] the stager's, [40] its count
w_front, w_rows, w_said, w_cnt = (words.data_ptr() + 8 * i for i in (0, 16, 32, 40))
tm = torch.zeros(4 * 4096, dtype=torch.int64, device=dev)      # hq's times: [call % 4096][h, router, latent rows, end]
te = torch.zeros(4096, dtype=torch.int64, device=dev)          # MegaMoE's end
td = torch.zeros(4096, dtype=torch.int64, device=dev)          # the down's end (GO_DOWNS)
DOWNS = [d for d in os.environ.get("GO_DOWNS", "").split() if d]
assert all(d in ("ahead", "none", "side", "late") for d in DOWNS), DOWNS
dside = torch.cuda.Stream(priority=-1)                         # (GO_DOWNS side: the down's own stream)
dstamp = torch.cuda.Stream()                                   # (the down's end stamp, behind an event)
src = torch.zeros(8, H, dtype=torch.bfloat16, device=dev)
HS = [torch.empty(8, H, dtype=torch.bfloat16, device=dev) for _ in range(LY)]
aux = torch.cuda.Stream(priority=-1)
GO = {}


def go_ctl(sms):
    if sms not in GO:
        GO[sms] = sf6rows.go_block(CTL, w_front, w_rows, w_said, ctr.data_ptr(), TAG, SHARED, sms)
    return GO[sms][:ROWS]


@triton.jit
def _stamp(p, count):
    s = tl.load(count)
    t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l", [s], dtype=tl.int64, is_pure=False, pack=1)
    tl.store(p + (s % 4096), t)


def down_end(after):
    """the down's end: a stamp on a stream of its own behind an event recorded after it (no kernel joins the chain)"""
    ev = torch.cuda.Event()
    ev.record(after)
    dstamp.wait_event(ev)
    with torch.cuda.stream(dstamp):
        _stamp[(1,)](td, ctr)
    return ev


def layer(l, T, arm, dpl=None):
    """One MoE call; arm None: the chain, or (stager blocks, in pairs); dpl (GO_DOWNS): the down's place, None as GO_DOWN.
    Returns MegaMoE's rows and the picks' rows."""
    main = torch.cuda.current_stream()
    stamped = False                                            # (down_end used: dstamp joined the capture)
    ctr.add_(1)
    aux.wait_stream(main)                                      # (the front first: K31_HQ_EARLY)
    h = HS[l][:T]
    torch.mul(src[:T], 1.0 + 0.1 * l, out=h)
    acc, yl, act = hq.launch(h, PR[l], LD[l], HF[l], symm.x, symm.x_sf, words=(w_rows, ctr.data_ptr(), TAG), times=tm.data_ptr(),
                             early=True)
    if dpl is None:
        dn = hq.down(HF[l], act, pdl=True, early=True) if DOWN else None   # (K31_HQ_DOWN: then the stager, then MegaMoE)
    elif dpl == "ahead":                                       # as K31_HQ_DOWN serves it (half_down's late=2: waits)
        dn = hq.down(HF[l], act, pdl=True, early=2)
        down_end(main)
        stamped = True
    elif dpl == "side":
        ev = torch.cuda.Event()
        ev.record(main)                                        # the merged kernel's end
        dside.wait_event(ev)
        with torch.cuda.stream(dside):
            dn = hq.down(HF[l], act, pdl=False, early=1)       # (its input is there: no wait in the kernel)
        down_end(dside)
        stamped = True
    else:
        dn = None                                              # (none; late: below, behind MegaMoE)
    q = l % len(STAGER)
    with torch.cuda.stream(aux):
        r = noprep.front_kernel(T, *MAPS[l], 3, SLOTS * q, 16, symm.topk_idx, symm.topk_weights, None, bias, True, 1.0, stats=stats,
                                pend=pend, psrc=False, acc=(acc, hq.layout()), done=(w_front, ctr.data_ptr(), TAG))
    wait = (w_front, ctr.data_ptr(), TAG)
    if arm is None:
        STAGER[q](rec.data_ptr(), r[3], wait=wait)
        ctl = CTL[:ROWS]
    else:
        STAGER[q](rec.data_ptr(), r[3], wait=(*wait, w_said, w_cnt, TAG, arm[1]), sms=arm[0])
        ctl = go_ctl(arm[0])
    y = torch.empty((T, c.H), dtype=torch.bfloat16, device=dev)
    dg.fp8_fp4_mega_moe(y, (tw.w13_weight, tw.w13_weight_scale), (tw.w2_weight, tw.w2_weight_scale), symm, fast_math=True,
                        **dict(tw._kernel_kwargs, cumulative_local_expert_recv_stats=ctl))
    _stamp[(1,)](te, ctr)
    if dpl == "late":                                          # behind MegaMoE (and its stamp), its dependent
        dn = hq.down(HF[l], act, pdl=True, early=2)
        down_end(main)
        stamped = True
    if dpl in ("side",):
        main.wait_stream(dside)
    if stamped:                                                # (only a stream in the capture may be waited
        main.wait_stream(dstamp)                               #  on: GOU19 12-17, cudaErrorStreamCaptureIsolation)
    main.wait_stream(aux)
    return y, r[2], (yl, act, dn, *r)


def count_anew():
    """The stager's blocks count themselves in modulo their number: an arm with another number starts from 0."""
    torch.cuda.synchronize()
    words[40] = 0


def zero_staging():
    for t in BANK:
        t[:SHARED].zero_()


def graph(T, arm, dpl=None):
    def fwd():
        out = [layer(l, T, arm, dpl) for l in range(LY)]
        return torch.stack([o[0] for o in out]), torch.stack([o[1] for o in out]), out
    count_anew()
    fwd()                                                      # (JIT, allocations)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        out = fwd()
    return gr, out


S0 = torch.randn(SRCS, 8, H, device=dev, generator=g).mul_(0.5).to(torch.bfloat16)


def run(gr, out, downs=False):
    """Every input through the graph: rows, picks, us from h to MegaMoE's end; downs: also the down's rows and the us from
    h to the down's end."""
    ys, picks, us, dns, dus = [], [], [], [], []
    for i in range(SRCS):
        src.copy_(S0[i])
        zero_staging()
        td.zero_()
        torch.cuda.synchronize()
        n0 = int(ctr)
        gr.replay()
        torch.cuda.synchronize()
        ys.append(out[0].clone())
        picks.append(out[1].cpu())
        at = [(n0 + 1 + l) % 4096 for l in range(LY)]
        t0, t1 = tm.view(-1, 4)[at, 0].cpu(), te[at].cpu()
        us.append([(int(b) - int(a)) / 1e3 for a, b in zip(t0, t1)])
        if downs:
            dns.append([None if o[2][2] is None else o[2][2].clone() for o in out[2]])
            t2 = td[at].cpu()
            dus.append([(int(b) - int(a)) / 1e3 if int(b) else None for a, b in zip(t0, t2)])
    return (ys, picks, us, dns, dus) if downs else (ys, picks, us)


# ------------------------------------------------------------------------------------------------ bits, eagerly
wrong = 0
for T in (1, 5, 7):
    src.copy_(S0[T])
    for arm in ARMS[:2]:
        for l in range(LY):
            zero_staging()
            a = layer(l, T, None)[0]
            torch.cuda.synchronize()
            zero_staging()
            count_anew()
            b = layer(l, T, arm)[0]
            torch.cuda.synchronize()
            wrong += not c.same(a, b)
check(wrong == 0, f"eager calls of 1, 5 and 7 rows: go's rows are chain's ({wrong} differ)")

# ------------------------------------------------------------------------------------------------ bits and times, from graphs
ref_y, ref_p, ref_us = run(*graph(5, None))
again_y, _, again_us = run(*graph(5, None))
check(all(c.same(a, b) for a, b in zip(ref_y, again_y)), "chain twice: the same rows")
nst = [[len({int(v) for v in p[l].flatten().tolist() if 0 <= v < SHARED}) for l in range(LY)] for p in ref_p]
nex = [[len({int(v) for v in p[l].flatten().tolist() if v >= SHARED}) for l in range(LY)] for p in ref_p]
flat = lambda v: [x for r in v for x in r]   # noqa: E731
print(f"calls: {SRCS * LY}; other experts a call {statistics.mean(flat(nex)):.1f}; calls by staged experts "
      f"{[flat(nst).count(i) for i in range(4)]}", flush=True)


def line(name, us, ref=None):
    s = []
    for k in (0, 1, 2):
        pick = [(u, v) for u, v, n in zip(flat(us), flat(ref_us if ref is None else ref), flat(nst)) if n == k]
        if len(pick) >= 8:
            s.append(f"{k} staged {statistics.median(u for u, _ in pick):6.1f} ({statistics.median(u - v for u, v in pick):+5.1f}, n {len(pick)})")
    print(f"MM GO {name:12s} us from h to MegaMoE's end, median (against chain, call by call): " + "; ".join(s), flush=True)


line("chain", ref_us)
line("chain again", again_us)
for arm in ARMS:
    ys, ps, us = run(*graph(5, arm))
    d = sum(not c.same(a, b) for a, b in zip(ref_y, ys))
    dp = sum(not torch.equal(a, b) for a, b in zip(ref_p, ps))
    name = f"go {arm[0]}{' pairs' if arm[1] else ''}"
    check(d == 0 and dp == 0, f"{name}: rows chain's in {SRCS - d} of {SRCS} replays (picks differ in {dp})")
    line(name, us)
# ------------------------------------------------------------------------------------------------ the down's place (GO_DOWNS)
if DOWNS:
    c_y, c_p, c_us, c_dn, c_dus = run(*graph(5, None, "ahead"), downs=True)       # the chain as served: the down ahead
    line("chain ahead", c_us, c_us)
    arm = ARMS[0]
    for dpl in DOWNS:
        ys, ps, us, dns, dus = run(*graph(5, arm, dpl), downs=True)
        d = sum(not c.same(a, b) for a, b in zip(c_y, ys))
        dp = sum(not torch.equal(a, b) for a, b in zip(c_p, ps))
        dd = 0 if dpl == "none" else sum(not c.same(a[l], b[l]) for a, b in zip(c_dn, dns) for l in range(LY))
        name = f"go {arm[0]}{'p' if arm[1] else ''} {dpl}"
        check(d == 0 and dp == 0 and dd == 0, f"{name}: rows chain's in {SRCS - d} of {SRCS} replays (picks differ in {dp}, "
                                              f"the down's rows in {dd} calls)")
        line(name, us, c_us)
        ends = [[max(u, v) if v is not None else u for u, v in zip(ur, vr)] for ur, vr in zip(us, dus)]
        c_ends = [[max(u, v) if v is not None else u for u, v in zip(ur, vr)] for ur, vr in zip(c_us, c_dus)]
        dn_med = statistics.median([v for vr in dus for v in vr if v is not None]) if dpl != "none" else float("nan")
        print(f"MM GO DOWN {name:16s} us from h: MegaMoE's end {statistics.median(flat(us)):6.1f} "
              f"(chain {statistics.median(flat(c_us)):6.1f}); the down's end {dn_med:6.1f} (chain "
              f"{statistics.median([v for vr in c_dus for v in vr if v is not None]):6.1f}); the later of the two "
              f"{statistics.median(flat(ends)):6.1f} ({statistics.median(u - v for u, v in zip(flat(ends), flat(c_ends))):+5.1f} "
              f"against the chain, call by call)", flush=True)
        line(name + " end", ends, c_ends)
print("MM GO: " + ("ALL PASS" if not bad else f"{len(bad)} FAILED"), flush=True)
sys.exit(1 if bad else 0)
