"""The late tier's lockstep form (docs/late-tier.md) on the CPU: late.cu's late_take and late_usum compiled for the host
(build/late/liblate_emu.so: csrc/build_late.sh emu), the pool a stand-in thread (late_fakepool.py). Checks, exit 0 =
PASS:

  L1 late_take after a job the pool served: vout == bf16(rows - mfix) bit for bit, the landing counters (added, rows with
     a share), the state's tag cleared
  L2 late_take with nothing to take: no job, another layer's job, the pool down, a job not done within the bound, a
     refused job: vout is all zeros (a station sends and lands zeros), each counted
  L3 late_usum: u == bf16(own + peer) bit for bit, with the peer's partial in the flow layout (the band finish's
     K31_FIN_PARTS transpose, built here from rtxband_fused.cu's rule) and as plain rows, T = 1..8
  L4 two stations in one process: each takes its own pool's rows; the sum the lockstep's receive forms (bf16 of the two
     sent rows) and the u each forms from its own partial and the peer's slot are the same on both, so both landings
     (late_land on the device rows) give the same xl and coefficients, bit for bit; one station's job late: both land
     the other's rows alone, still alike; and the result is the definition up(norm(u + v)) - up(norm(u))'s operands

    docker run --rm -v "$PWD":/w -w /w -e PYTHONPATH=/w/engine --entrypoint python3 vllm/vllm-openai:kimi-k31 \\
        engine/tests/test_late_ls_cpu.py                                                    ("LATE LS CPU: PASS")
"""
import contextlib
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from k31_engine import late, latetier  # noqa: E402

import late_fakepool as fp  # noqa: E402

EMU = os.environ.get("LATE_EMU_LIB", "build/late/liblate_emu.so")
if not os.path.exists(EMU):
    print(f"LATE LS CPU: SKIPPED ({EMU} is not built: engine/k31_engine/csrc/build_late.sh emu)")
    sys.exit(0)
torch.set_num_threads(1)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class _St:                                   # torch.cuda stand-ins: everything here runs in order on the CPU
    cuda_stream = 0

    def wait_stream(self, s):
        pass

    def wait_event(self, e):
        pass


torch.cuda.stream = lambda s: contextlib.nullcontext()
torch.cuda.current_stream = lambda *a, **k: _St()
NS = _St()
lib = latetier.Lib(EMU)
lo = lib.layout
H, MT, G8 = late.H, late.MAXT, late.H // 8
FKB = 16


def flow_pack(rows: torch.Tensor) -> np.ndarray:
    """A [T, 3584] bf16 partial in the lean slot's flow layout (rtxband_fused.cu band_finish_parts with flow): chunk c of
    16 k-blocks, then a 16-byte marker; k-block kb of row t at ((kb % 16) T + t) 64 bytes into its chunk; fragment q of
    those 64 bytes holds the pairs (8 k + 2 q, 8 k + 2 q + 1), k = 0..3, of the k-block's 32 values."""
    T = rows.shape[0]
    chunk = T * FKB * 64 + 16
    out = np.zeros(7 * chunk + 64, dtype=np.uint8)            # (the trailer behind the last chunk: not read here)
    w = rows.contiguous().view(torch.int32).numpy().reshape(T, H // 2)      # the value pairs as words
    for t in range(T):
        for kb in range(H // 32):
            base = (kb // FKB) * chunk + ((kb % FKB) * T + t) * 64
            for q in range(4):
                for k in range(4):
                    word = w[t, kb * 16 + 4 * k + q]          # values 32 kb + 8 k + 2 q, + 1
                    out[base + 16 * q + 4 * k:base + 16 * q + 4 * k + 4] = np.frombuffer(np.int32(word).tobytes(), np.uint8)
    return out


def bf16_sum(a, b):
    return (a.float() + b.float()).bfloat16()


g = torch.Generator().manual_seed(71)
REC = late.REC_BYTES


def synth_records(n, gen):
    r = torch.randint(0, 256, (n, REC), generator=gen, dtype=torch.uint8)
    o = late._C13 + late._C2
    r[:, o:] = torch.randint(117, 122, (n, REC - o), generator=gen, dtype=torch.uint8)
    return r


LAYER, T = 9, 5
lslot = torch.tensor([1, 3, 0, -1, -1, -1, -1, -1], dtype=torch.int32)
lw = torch.zeros(8, 8)
lw[0, 0], lw[0, 2], lw[1, 1], lw[1, 3], lw[2, 4] = 0.27, 0.11, 0.33, 0.08, 0.19


def station(seed):
    gen = torch.Generator().manual_seed(seed)
    seg = latetier.Segment(lib)
    st = torch.zeros(16, dtype=torch.int64)
    bank = synth_records(4, gen)
    pool = fp.FakePool(seg, {LAYER: bank})
    pool.start()
    return seg, st, pool


# ---------------------------------------------------------------------------------------------------------- L1
seg, st, pool = station(72)
x = (torch.randn(T, H, generator=g) * 0.5).bfloat16()
lib.send(seg.host, st, lslot, lw, x, T, LAYER, stream=NS)
ok1 = pool.wait_served(1)
tag = int(st[1])
slot = (tag >> 16) % 4
rows = torch.from_numpy(seg.rows(slot, T).copy())
mfix = torch.randn(T, H, generator=g) * 0.01
mfix[3] = rows[3]                                              # a row whose late share is exactly zero
vout = torch.full((MT, H), 7.0).bfloat16()
s0 = st.clone()
lib.take(seg.host, st, mfix, vout, T, LAYER, 30e6, stream=NS)
want = (rows - mfix).bfloat16()
ok1 &= torch.equal(vout[:T].view(torch.int16), want.view(torch.int16))
ok1 &= int(st[1]) == 0 and int(st[4]) - int(s0[4]) == 1 and int(st[12]) - int(s0[12]) == T - 1
vout2 = torch.zeros(MT, H).bfloat16()
lib.send(seg.host, st, lslot, lw, x, T, LAYER, stream=NS)     # without a mean table
ok1 &= pool.wait_served(2)
slot2 = (int(st[1]) >> 16) % 4
rows2 = torch.from_numpy(seg.rows(slot2, T).copy())
lib.take(seg.host, st, None, vout2, T, LAYER, 30e6, stream=NS)
ok1 &= torch.equal(vout2[:T].view(torch.int16), rows2.bfloat16().view(torch.int16))
check("L1 late_take after a served job: bf16(rows - mfix) bit for bit, counters, tag cleared", ok1)


# ---------------------------------------------------------------------------------------------------------- L2
def take_once(timeout_us, layer=LAYER, Tt=T):
    v = torch.full((MT, H), 3.0).bfloat16()
    t0 = time.time()
    lib.take(seg.host, st, None, v, Tt, layer, timeout_us, stream=NS)
    return bool((v[:Tt].float() == 0).all()), time.time() - t0


ok2 = True
s0 = st.clone()
z, _ = take_once(1e6)                                          # no send since the last take
ok2 &= z and int(st[7]) - int(s0[7]) == 1
lib.send(seg.host, st, lslot, lw, x, T, LAYER, stream=NS)
pool.wait_served(3)
z, _ = take_once(1e6, layer=LAYER + 1)                         # another layer's take: never its rows
ok2 &= z and int(st[7]) - int(s0[7]) == 2 and int(st[1]) == 0
pool.stop()
lib.send(seg.host, st, lslot, lw, x, T, LAYER, stream=NS)     # the pool stopped
z, dt_down = take_once(5e6)
ok2 &= z and int(st[8]) - int(s0[8]) == 1 and dt_down < 2.0
seg.set(lo["state"], 1)                                        # "running", nobody serves: the bound
lib.send(seg.host, st, lslot, lw, x, T, LAYER, stream=NS)
z, dt_to = take_once(20e3)
ok2 &= z and int(st[5]) - int(s0[5]) == 1 and dt_to >= 0.02
pool = fp.FakePool(seg, {LAYER: pool.banks[LAYER] if hasattr(pool, "banks") else synth_records(4, g)})
pool.start()
nseq = int(st[0]) + 1
pool.refuse.add(nseq)
lib.send(seg.host, st, lslot, lw, x, T, LAYER, stream=NS)
pool.wait_served(1)
z, _ = take_once(30e6)
ok2 &= z and int(st[6]) - int(s0[6]) == 1
pool.stop()
check("L2 late_take with nothing to take (no job, another layer's, pool down, bound passed, refused): zeros, counted",
      ok2, f"(down {1e3 * dt_down:.0f} ms, bound {1e3 * dt_to:.0f} ms for 20 ms)")

# ---------------------------------------------------------------------------------------------------------- L3
ok3 = True
for Tt in range(1, 9):
    own = (torch.randn(Tt, H, generator=g) * 0.6).bfloat16()
    peer = (torch.randn(Tt, H, generator=g) * 0.6).bfloat16()
    want = bf16_sum(own, peer)
    u = torch.full((MT, H), 5.0).bfloat16()
    fl = flow_pack(peer)
    lib.usum(own, fl.ctypes.data, u, Tt, True, stream=NS)
    ok3 &= torch.equal(u[:Tt].view(torch.int16), want.view(torch.int16))
    u2 = torch.zeros(MT, H).bfloat16()
    lib.usum(own, peer, u2, Tt, False, stream=NS)
    ok3 &= torch.equal(u2[:Tt].view(torch.int16), want.view(torch.int16))
    # the receiver's own sum is the same in either order (A's own + B's, B's own + A's)
    ub = torch.zeros(MT, H).bfloat16()
    fo = flow_pack(own)                                        # (held: the kernel reads it by address)
    lib.usum(peer, fo.ctypes.data, ub, Tt, True, stream=NS)
    ok3 &= torch.equal(ub[:Tt].view(torch.int16), want.view(torch.int16))
check("L3 late_usum: bf16(own + peer) bit for bit from the flow layout and from plain rows, in either order, T = 1..8",
      ok3)

# ---------------------------------------------------------------------------------------------------------- L4
segA, stA, poolA = station(81)
segB, stB, poolB = station(82)
xa = (torch.randn(T, H, generator=g) * 0.5).bfloat16()        # the call's latent rows (replicated: both have them)
lsA = torch.tensor([0, 2, -1, -1, -1, -1, -1, -1], dtype=torch.int32)
lsB = torch.tensor([3, 1, -1, -1, -1, -1, -1, -1], dtype=torch.int32)
lib.send(segA.host, stA, lsA, lw, xa, T, LAYER, stream=NS)
lib.send(segB.host, stB, lsB, lw, xa, T, LAYER, stream=NS)
ok4 = poolA.wait_served(1) and poolB.wait_served(1)
mA = torch.randn(T, H, generator=g) * 0.01
mB = torch.randn(T, H, generator=g) * 0.01
vA, vB = torch.zeros(MT, H).bfloat16(), torch.zeros(MT, H).bfloat16()
lib.take(segA.host, stA, mA, vA, T, LAYER, 30e6, stream=NS)
lib.take(segB.host, stB, mB, vB, T, LAYER, 30e6, stream=NS)
cA, cB = (torch.randn(T, H, generator=g) * 0.6).bfloat16(), (torch.randn(T, H, generator=g) * 0.6).bfloat16()
uA, uB = torch.zeros(MT, H).bfloat16(), torch.zeros(MT, H).bfloat16()
fB, fA = flow_pack(cB), flow_pack(cA)                              # the slots as they landed (held: read by address)
lib.usum(cA, fB.ctypes.data, uA, T, True, stream=NS)                # A: its partial + B's slot
lib.usum(cB, fA.ctypes.data, uB, T, True, stream=NS)                # B: its partial + A's slot
vsA, vsB = bf16_sum(vA[:T], vB[:T]), bf16_sum(vB[:T], vA[:T])       # each receive: own + peer
gwt = (torch.rand(H, generator=g) * 1.5 + 0.25).bfloat16()
EPS = 1e-6


def landing(u, v):
    xl, cf = torch.zeros(MT, H, dtype=torch.bfloat16), torch.zeros(MT, 4)
    lib.land(None, None, u[:T], v, None, gwt, xl, cf, T, EPS, LAYER, 0.0, stream=NS)
    return xl, cf


xlA, cfA = landing(uA, vsA)
xlB, cfB = landing(uB, vsB)
ok4 &= torch.equal(uA, uB) and torch.equal(vsA, vsB) and torch.equal(xlA, xlB) and torch.equal(cfA, cfB)
ok4 &= bool((cfA[:T, 0] == 1).all())
cr = late.coef_reference(uA[:T], vsA.float(), EPS)                 # the definition's coefficients
okdef = float(((cfA[:T, 1:4].double() - cr[:, 1:4]).abs() / cr[:, 2:3].abs()).max()) < 2e-6
# B's job late: B sends and lands zeros, A sends its rows; both land A's rows alone
lib.send(segA.host, stA, lsA, lw, xa, T, LAYER, stream=NS)
poolB.stop()
segB.set(lo["state"], 1)
lib.send(segB.host, stB, lsB, lw, xa, T, LAYER, stream=NS)
ok4 &= poolA.wait_served(2)
lib.take(segA.host, stA, mA, vA, T, LAYER, 30e6, stream=NS)
lib.take(segB.host, stB, mB, vB, T, LAYER, 20e3, stream=NS)         # not served within its bound: zeros
ok4 &= bool((vB[:T].float() == 0).all()) and bool((vA[:T].float() != 0).any())
vsA, vsB = bf16_sum(vA[:T], vB[:T]), bf16_sum(vB[:T], vA[:T])
xlA, cfA = landing(uA, vsA)
xlB, cfB = landing(uB, vsB)
ok4 &= torch.equal(vsA, vA[:T]) and torch.equal(xlA, xlB) and torch.equal(cfA, cfB)
poolA.stop()
check("L4 two stations: the same u, the same summed rows, the same landing bit for bit, also with one job late",
      ok4 and okdef)

# ---------------------------------------------------------------------------------------------------------- L5
# K31_LATE_ANY's post: the plan's candidate test per pick, the candidates in pick order, the rows and the header
NE = 64
g5 = torch.Generator().manual_seed(75)
ids5 = torch.stack([torch.randperm(NE, generator=g5)[:16] for _ in range(T)]).to(torch.int32)
w5 = torch.rand(T, 16, generator=g5)
w5[2, 3] = w5[2, 9]                                            # a tie in a row: the lower position ranks first
rows5 = torch.where(torch.rand(T, 16, generator=g5) < 0.3, torch.randint(0, 40, (T, 16), generator=g5),
                    torch.full((T, 16), -1)).to(torch.int32)
row_map = torch.where(torch.rand(NE, generator=g5) < 0.4, torch.arange(NE), torch.full((NE,), -1)).to(torch.int32)
bank_map = torch.where(torch.rand(NE, generator=g5) < 0.7, torch.randint(0, 4, (NE,), generator=g5),
                       torch.full((NE,), -1)).to(torch.int32)
band_map = torch.where(torch.rand(NE, generator=g5) < 0.15, torch.arange(NE), torch.full((NE,), -1)).to(torch.int32)
x5 = (torch.randn(T, H, generator=g5) * 0.5).bfloat16()


def cand_ref(lfrom, lto, band):
    """late.py plan's candidate test in Python, the candidates in pick order: [(row, expert, bank record, weight)]"""
    out = []
    for t in range(T):
        for k in range(16):
            e = int(ids5[t, k])
            wi = float(w5[t, k])
            rank = sum(1 for j in range(16) if float(w5[t, j]) > wi or (float(w5[t, j]) == wi and j < k))
            if 0 <= e < NE and row_map[e] < 0 and bank_map[e] >= 0 and rows5[t, k] < 0 and lfrom <= rank < lto and \
                    (band is None or band[e] < 0):
                out.append((t, e, int(bank_map[e]), wi))
    return out


def cand_read(sg, slot):
    co = sg.cand_off(slot)
    head = fp.CAND_HEAD.unpack_from(sg.buf, co)
    picks = [fp.CAND_PICK.unpack_from(sg.buf, co + 64 + 12 * i) for i in range(head[0])]
    return head, [(r, e, sl, w) for r, _p, e, sl, w in picks]


ok5 = True
seg5 = latetier.Segment(lib)
st5 = torch.zeros(16, dtype=torch.int64)
cnt5 = torch.zeros(1, dtype=torch.int64)
for case, (lf, lt, band, roww) in enumerate(((0, 16, band_map, None), (2, 9, None, torch.tensor([1, .8, .6, .5, .4, 0, 0, 0])))):
    s0, door0 = st5.clone(), seg5.get(lo["door"])
    lib.post(seg5.host, st5, ids5, w5, rows5, row_map, bank_map, band, roww, x5, T, LAYER + case, 3, lf, lt, stream=NS,
             cnt=cnt5, slot=case)
    want = cand_ref(lf, lt, band)
    tag = int(st5[1 + 12 * case]) if case == 1 else int(st5[1])   # (slot 1: the state's tag2, word 13)
    seq = int(st5[0])
    sl = seq % 4
    head, got = cand_read(seg5, sl)
    hdr = fp.HDR.unpack_from(seg5.buf, seg5.job_off(sl))
    xq, xe = lib.host_quant_rows(x5)
    xo = seg5.x_off(sl)
    ok5 &= len(want) > 0 and got == [(r, e, s, float(np.float32(w))) for r, e, s, w in want]
    ok5 &= head[0] == len(want) and head[1] == 3 and \
        list(head[2:10]) == ([1.0] * T + [0.0] * (8 - T) if roww is None else [float(np.float32(v)) for v in roww[:T]] + [0.0] * (8 - T))
    ok5 &= hdr[0] == tag and hdr[1] == 0 and hdr[2] == T and hdr[3] == LAYER + case and hdr[4] == (1 | fp.ANYTIME)
    ok5 &= seq == int(s0[0]) + 1 and (tag >> 16) == seq and ((tag >> 8) & 0xFF) == LAYER + case and (tag & 0xFF) == T
    ok5 &= seg5.get(lo["door"]) == tag and door0 != tag
    ok5 &= np.array_equal(seg5.u8[xo:xo + T * H], xq.reshape(-1)) and \
        np.array_equal(seg5.u8[xo + MT * H:xo + MT * H + T * (H // 32)], xe.reshape(-1))
    ok5 &= int(st5[2]) - int(s0[2]) == 1 and int(st5[3]) - int(s0[3]) == len(want)
n_before = int(cnt5[0])
rows_all = torch.zeros(T, 16, dtype=torch.int32)               # every pick staged on time: nothing late
s0 = st5.clone()
lib.post(seg5.host, st5, ids5, w5, rows_all, row_map, bank_map, band_map, None, x5, T, LAYER, 3, 0, 16, stream=NS,
         cnt=cnt5)
ok5 &= int(st5[1]) == 0 and int(st5[0]) == int(s0[0]) and int(cnt5[0]) == n_before
check("L5 late_post: the plan's candidate test per pick (resident, bank, staged, band, rank window, ties), the list in "
      "pick order, the header (anytime, n_pick 0), the rows as late_send's, the door; no candidate: no job", ok5)

# ---------------------------------------------------------------------------------------------------------- L6
# K31_LATE_ANY's take: the progress word read once, the prefix copied (or zeros), the taken word stops the pool
gen6 = torch.Generator().manual_seed(76)
bank6 = synth_records(4, gen6)
means6 = {LAYER: (torch.randn(NE, H, generator=gen6) * 0.01).bfloat16()}
seg6 = latetier.Segment(lib)
st6 = torch.zeros(16, dtype=torch.int64)
lh6 = torch.zeros((128, 8), dtype=torch.int64)
pool6 = fp.FakePool(seg6, {LAYER: bank6}, means=means6)
pool6.start()
rows_none = torch.full((T, 16), -1, dtype=torch.int32)
bank_all = torch.where(torch.arange(NE) % 3 == 0, torch.arange(NE) % 4, torch.full((NE,), -1)).to(torch.int32)
nores = torch.full((NE,), -1, dtype=torch.int32)


def post6(cap=3, layer=LAYER):
    lib.post(seg6.host, st6, ids5, w5, rows_none, nores, bank_all, None, None, x5, T, layer, cap, 0, 16, stream=NS)
    return int(st6[0])


def takep6(layer=LAYER, final_wait=False, timeout_us=0.0):
    v = torch.full((MT, H), 3.0).bfloat16()
    lib.takep(seg6.host, st6, v, T, layer, stream=NS, lhist=lh6, final_wait=final_wait, timeout_us=timeout_us)
    return v


ok6 = True
seq = post6()                                                  # all three records published, then taken
t0 = time.time()
while sum(1 for q, _k in pool6.published if q == seq) < 3 and time.time() - t0 < 120:
    time.sleep(0.01)
s0, sl = st6.clone(), seq % 4
v = takep6()
ok6 &= torch.equal(v[:T].view(torch.int16), torch.from_numpy(seg6.prefix(sl, 3, T).copy()))
ok6 &= seg6.get(seg6.taken_off(sl)) == (seq << 8) | 3 and int(st6[1]) == 0 and int(st6[4]) - int(s0[4]) == 1
ok6 &= lh6[LAYER].tolist()[:6] == [1, 0, 0, 0, 1, 0]
ok6 &= len(pool6.orders.get(seq, [])) == 3
# its prefixes against their definition: bf16(sum of the first k records' outputs - their mean share)
xd6 = fp.dequant_rows(*lib.host_quant_rows(x5))
S = torch.zeros(T, H)
M = torch.zeros(T, H)
for k, e in enumerate(pool6.orders[seq], 1):
    wrow = torch.tensor([float(w5[t][ids5[t] == e].sum()) if bool((ids5[t] == e).any()) else 0.0 for t in range(T)])
    y = late.pool_reference([late.decode_hi2(bank6[int(bank_all[e])])], xd6, wrow[None], 1, 4.0, 25.0)
    S = S + y.float()
    for t in range(T):
        if wrow[t] != 0:
            M[t] = M[t] + wrow[t] * means6[LAYER][e].float()
    ok6 &= torch.equal(torch.from_numpy(seg6.prefix(sl, k, T).copy()), (S - M).bfloat16().view(torch.int16))
pool6.rec_delay_s = 0.5                                        # taken before any record: zeros, and the pool stops
seq = post6()
time.sleep(0.05)
s0, sl = st6.clone(), seq % 4
v = takep6()
ok6 &= bool((v[:T].float() == 0).all()) and seg6.get(seg6.taken_off(sl)) == (seq << 8) and int(st6[5]) - int(s0[5]) == 1
time.sleep(1.2)
ok6 &= not any(q == seq for q, _k in pool6.published)
s0 = st6.clone()
seq = post6()                                                  # another layer's take: never its rows
v = takep6(layer=LAYER + 1)
ok6 &= bool((v[:T].float() == 0).all()) and int(st6[7]) - int(s0[7]) == 1 and int(st6[1]) == 0
pool6.rec_delay_s = 0.0
seq = post6(cap=2)                                             # K31_LATE_TAKE=full:2: the take waits for the final prefix
sl = seq % 4
v = takep6(final_wait=True, timeout_us=120e6)
ok6 &= torch.equal(v[:T].view(torch.int16), torch.from_numpy(seg6.prefix(sl, 2, T).copy())) and \
    seg6.get(seg6.taken_off(sl)) == (seq << 8) | 2
s0 = st6.clone()
seq = post6()                                                  # K31_LATE_MISS_RANK's take (layer -1): k = 0, no job
v = takep6(layer=-1)
ok6 &= bool((v[:T].float() == 0).all()) and seg6.get(seg6.taken_off(seq % 4)) == (seq << 8) and \
    int(st6[7]) - int(s0[7]) == 1
pool6.stop()
check("L6 late_takep: the prefix the progress word names, copied bit for bit (each prefix bf16(S_k - M_k) of the pool's "
      "order), the taken word; taken before a record: zeros and the pool stops; another layer's, the miss rank: no job; "
      "the final wait", ok6)

# ---------------------------------------------------------------------------------------------------------- L7
# K31_LATE_STAMPS: a latched forward's kernels and stamp kernels write their entries (start <= end, the step), others none
ok7 = lib.kst
if ok7:
    kst = torch.zeros((4, 128, 8, 4), dtype=torch.int64)
    ksteps = torch.full((4,), -1, dtype=torch.int64)
    step = torch.zeros(1, dtype=torch.int64)
    lib.set_stamps(kst, step, ksteps, 3, 4)                    # every 4th step, a ring of 4
    seg7 = latetier.Segment(lib)
    st7 = torch.zeros(16, dtype=torch.int64)
    step[0] = 8                                                # latched: slot (8 / 4) % 4 = 2
    lib.post(seg7.host, st7, ids5, w5, rows5, row_map, bank_map, band_map, None, x5, T, 21, 2, 0, 16, stream=NS)
    lib.kstamp(21, latetier.KS["gemv"], 0, NS)
    lib.kstamp(21, latetier.KS["gemv"], 1, NS)
    e = kst[2, 21]
    ok7 &= int(ksteps[2]) == 8 and int(e[0, 2]) == 8 and 0 < int(e[0, 0]) <= int(e[0, 1]) and \
        int(e[5, 2]) == 8 and 0 < int(e[5, 0]) <= int(e[5, 1])
    step[0] = 9                                                # not latched: nothing written
    before = kst.clone()
    lib.post(seg7.host, st7, ids5, w5, rows5, row_map, bank_map, band_map, None, x5, T, 22, 2, 0, 16, stream=NS)
    lib.kstamp(22, latetier.KS["recv"], 0, NS)
    ok7 &= torch.equal(kst, before)
    lib.set_stamps(None, None, None, 0, 0)                     # off again
    step[0] = 12
    lib.post(seg7.host, st7, ids5, w5, rows5, row_map, bank_map, band_map, None, x5, T, 23, 2, 0, 16, stream=NS)
    ok7 &= torch.equal(kst, before)
check("L7 K31_LATE_STAMPS: a latched forward's kernel and stamp kernels write (start <= end, its step, the slot's step); "
      "an unlatched forward and stamps off write nothing", bool(ok7))

print("LATE LS CPU: " + ("PASS" if not fails else f"FAIL ({len(fails)}: {fails})"), flush=True)
sys.exit(0 if not fails else 1)
