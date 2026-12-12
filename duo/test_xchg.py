"""The lockstep's exchange both ways at once (duok.cu: k_cksum, k_x_send, k_x_recv), two stations simulated on one GPU
through the NIC's loopback: station A's chunks land in B's landing region and B's in A's (a loopback queue pair and a
doorbell proxy per station), both sends launched together, then both receivers:
  equal     A's and B's sums are bit-equal (each sums Q(P_A) + Q(P_B)); wire 0 (BF16) equals torch's bf16(P_A + P_B);
            wire 1 (int8, one scale per row and 32 columns) is within the format's error of it
  desync    equal replicated inputs give no checksum mismatch; a changed word in one station's input is counted by the
            other's receiver (and an owner-table checksum that differs, too)
  timing    per (H, wire, chunks): from the first doorbell of either station to the later receiver's end, and from the
            later station's last doorbell to that end (the exposed tail), p50 / p90 over ITERS
  burst     BURST_LAYERS (92) layers' sends rung back to back on each station before any receive, as a station ahead of
            its peer rings them, both proxies sharing one core (BURST_CORE): every message must leave (a doorbell is rung
            again only after the proxy read the last ring) and every layer's sum is bit-equal on both stations; the
            count of sends that had to wait for the proxy shows the burst overran it (before the acknowledgment those
            rings were lost)
   python3 -I test_xchg.py [T]          (mounts as svc.sh's: /duo, /duo-src)                     ("XCHG: ALL PASS")"""
import ctypes
import os
import statistics as S
import sys
import time

sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

import duolink  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
ITERS = int(os.environ.get("ITERS", "200"))
dev = torch.device("cuda")
lnk = duolink.Link("/duo")
dk, lk = lnk.dk, lnk.lk
NCH_MAX, HMAX = 14, 7168
SLOT_MAX = max(dk.duok_x_slot(T, HMAX, n, w) for n in (1, 2, 4, 7, 14) for w in (0, 1))
REG = (NCH_MAX * SLOT_MAX + (1 << 16) - 1) >> 16 << 16          # (memory registration: 64 KiB granules)
OFF = {"A_send": 0, "A_land": REG, "B_send": 2 * REG, "B_land": 3 * REG}
arena = lnk.device_alloc(4 * REG)
bells_h, bells_d = lnk.host_alloc(2 * NCH_MAX * duolink.BELL_BYTES)
d1 = lnk.dev(os.environ.get("K31_DUO_DEV", ""), int(os.environ.get("K31_DUO_GID", "") or -1))   # (found: duolink.port_for)
mr = lnk.reg_gpu(d1, arena, 4 * REG)
P_ = ctypes.pointer(mr)
qa, qb = lnk.qp_loopback(d1), lnk.qp_loopback(d1)
chA = [duolink.Chan(qa, P_, arena + OFF["B_land"], mr.rkey, bells_h + c * duolink.BELL_BYTES) for c in range(NCH_MAX)]
chB = [duolink.Chan(qb, P_, arena + OFF["A_land"], mr.rkey, bells_h + (NCH_MAX + c) * duolink.BELL_BYTES)
       for c in range(NCH_MAX)]
pxA = lnk.proxy(chA, int(os.environ.get("CORE_A", "12")))
pxB = lnk.proxy(chB, int(os.environ.get("CORE_B", "13")))
bA, bB = bells_d, bells_d + NCH_MAX * duolink.BELL_BYTES
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


g = torch.Generator(device=dev).manual_seed(17)
h = (torch.randn((T, HMAX), generator=g, device=dev)).to(torch.bfloat16)          # the replicated input
PA = (torch.randn((T, HMAX), generator=g, device=dev) * 0.5).to(torch.bfloat16)
PB = (torch.randn((T, HMAX), generator=g, device=dev) * 0.5).to(torch.bfloat16)
outA = torch.empty((T, HMAX), dtype=torch.bfloat16, device=dev)
outB = torch.empty((T, HMAX), dtype=torch.bfloat16, device=dev)
cksA = torch.zeros(2, dtype=torch.int64, device=dev)
cksB = torch.zeros(2, dtype=torch.int64, device=dev)
stS = torch.zeros((2, NCH_MAX), dtype=torch.int64, device=dev)
stR = torch.zeros((2, NCH_MAX + 1), dtype=torch.int64, device=dev)
status = torch.zeros((2, 8), dtype=torch.int32, device=dev)          # (k_x_send counts [3] and [4] in the same rows)
cnt = torch.zeros((2, NCH_MAX), dtype=torch.int32, device=dev)        # the senders' chunk counters
sa, sb, ra, rb = (torch.cuda.Stream() for _ in range(4))
OWNER = 0x5EEDD0E5C0FFEE11
seq = [0]


def run(H, nch, wire, hA=h, hB=h, ownA=OWNER, ownB=OWNER):
    seq[0] += 1
    stS.zero_()
    stR.zero_()
    pa, pb = PA[:, :H].contiguous(), PB[:, :H].contiguous()
    assert dk.duok_cksum(torch.cuda.current_stream().cuda_stream, hA.data_ptr(), hA.numel(), cksA.data_ptr()) == 0
    assert dk.duok_cksum(torch.cuda.current_stream().cuda_stream, hB.data_ptr(), hB.numel(), cksB.data_ptr()) == 0
    torch.cuda.synchronize()
    for st_, src, off, bells, cks, own, stamps, cn, sts in ((sa, pa, "A_send", bA, cksA, ownA, stS[0], cnt[0], status[0]),
                                                           (sb, pb, "B_send", bB, cksB, ownB, stS[1], cnt[1], status[1])):
        r = dk.duok_x_send(st_.cuda_stream, src.data_ptr(), T, H, nch, wire, arena + OFF[off], OFF[off], bells,
                           seq[0], cks.data_ptr(), own, stamps.data_ptr(), None, 0, cn.data_ptr(), 500_000_000,
                           sts.data_ptr())
        assert r == 0, r
    for st_, land, own_p, cks, own, out, stamps, sts in ((ra, "A_land", pa, cksA, ownA, outA, stR[0], status[0]),
                                                         (rb, "B_land", pb, cksB, ownB, outB, stR[1], status[1])):
        r = dk.duok_x_recv(st_.cuda_stream, arena + OFF[land], T, H, nch, wire, own_p.data_ptr(), seq[0],
                           cks.data_ptr(), own, out.data_ptr(), stamps.data_ptr(), 500_000_000, sts.data_ptr(),
                           None)
        assert r == 0, r
    torch.cuda.synchronize()
    s_ = stS[:, :nch].tolist()
    r_ = stR[:, nch].tolist()
    first = min(min(s_[0]), min(s_[1]))
    last_bell = max(max(s_[0]), max(s_[1]))
    end = max(r_)
    return (end - first) / 1e3, (end - last_bell) / 1e3


for H in (3584, 7168):
    for wire in (0, 1):
        for nch in (1, 4, 14):
            if (H // nch) % (32 if wire else 8):
                continue
            status.zero_()
            run(H, nch, wire)
            oa, ob = outA.view(-1)[:T * H].view(T, H), outB.view(-1)[:T * H].view(T, H)
            eq = torch.equal(oa, ob)
            ref = (PA[:, :H].float() + PB[:, :H].float()).to(torch.bfloat16)
            err = ((oa.float() - ref.float()).norm() / ref.float().norm()).item()
            good = eq and int(status.sum()) == 0 and (torch.equal(oa, ref) if wire == 0 else err < 2e-2)
            check(f"H {H}, {'int8' if wire else 'BF16'} wire, {nch:2d} chunk(s): A == B {eq}, against bf16(P_A + P_B) "
                  f"{'bit-equal' if wire == 0 and torch.equal(oa, ref) else f'rel. {err:.1e}'}, "
                  f"status {status.tolist()}", good)
status.zero_()
h2 = h.clone()
h2[2, 100] = h2[2, 100] + 1.0
run(3584, 4, 0, hA=h, hB=h2)
check(f"desync: a changed word in B's input -> A's receiver counts {int(status[0, 1])} chunk(s), B's "
      f"{int(status[1, 1])} (of 4 each)", int(status[0, 1]) == 4 and int(status[1, 1]) == 4)
status.zero_()
run(3584, 4, 0, ownA=OWNER, ownB=OWNER ^ 1)
check(f"desync: different owner-table checksums -> counted {int(status[0, 2])} / {int(status[1, 2])}",
      int(status[0, 2]) == 4 and int(status[1, 2]) == 4)
status.zero_()
print("p50 / p90 us over %d runs: first doorbell of either station -> the later receiver's end; the later station's "
      "last doorbell -> that end (the exposed tail)" % ITERS, flush=True)
for H in (3584, 7168):
    for wire in (0, 1):
        for nch in (1, 2, 4, 7, 14):
            if (H // nch) % (32 if wire else 8) or H % nch:
                continue
            for _ in range(10):
                run(H, nch, wire)
            tot, tail = [], []
            for _ in range(ITERS):
                a_, b_ = run(H, nch, wire)
                tot.append(a_)
                tail.append(b_)
            q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))]      # noqa: E731
            print(f"  H {H} ({T * H * (1 if wire else 2) / 1024:.0f} KiB each way), {'int8' if wire else 'BF16'} wire, "
                  f"{nch:2d} chunk(s): total {S.median(tot):6.2f} / {q(tot, .9):6.2f}   tail {S.median(tail):6.2f} / "
                  f"{q(tail, .9):6.2f}", flush=True)
check(f"no timeouts or mismatches in the timing runs ({status.tolist()}); proxies failed "
      f"{lk.duo_proxy_failed(pxA)} / {lk.duo_proxy_failed(pxB)}",
      int(status.sum()) == 0 and lk.duo_proxy_failed(pxA) == 0 and lk.duo_proxy_failed(pxB) == 0)
lk.duo_proxy_stop(pxA)
lk.duo_proxy_stop(pxB)

# burst: L layers in their own slots (as the lockstep's per-layer slots), each station's sends back to back, then the
# receivers; the doorbells are shared by all layers (one per chunk), as in the lockstep
L, H, nch, wire = int(os.environ.get("BURST_LAYERS", "92")), 3584, 4, 0
per = nch * dk.duok_x_slot(T, H, nch, wire)
BREG = (L * per + (1 << 16) - 1) >> 16 << 16
barena = lnk.device_alloc(4 * BREG)                                   # [A send | A landing | B send | B landing]
bmr = lnk.reg_gpu(d1, barena, 4 * BREG)
BP = ctypes.pointer(bmr)
bbells_h, bbells_d = lnk.host_alloc(2 * nch * duolink.BELL_BYTES)
chA2 = [duolink.Chan(qa, BP, barena + 3 * BREG, bmr.rkey, bbells_h + c * duolink.BELL_BYTES) for c in range(nch)]
chB2 = [duolink.Chan(qb, BP, barena + 1 * BREG, bmr.rkey, bbells_h + (nch + c) * duolink.BELL_BYTES) for c in range(nch)]
# both proxies on one core (BURST_CORE, default CORE_A): each runs in turns of the scheduler's time slice, so rings pile
# up while the other runs: the overrun a preempted proxy meets in the engine
pxA2 = lnk.proxy(chA2, int(os.environ.get("BURST_CORE", os.environ.get("CORE_A", "12"))))
pxB2 = lnk.proxy(chB2, int(os.environ.get("BURST_CORE", os.environ.get("CORE_A", "12"))))
PAs = (torch.randn((L, T, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
PBs = (torch.randn((L, T, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
oA, oB = torch.empty_like(PAs), torch.empty_like(PBs)
ref = (PAs.float() + PBs.float()).to(torch.bfloat16)
bcnt = torch.zeros((2, nch), dtype=torch.int32, device=dev)
REPS = int(os.environ.get("BURST_REPS", "5"))
rnd = [0]


def burst(send_to, recv_to):
    """REPS rounds of L layers: both stations' sends back to back, then the receivers. send_to 0: a send overwrites its
    doorbell without waiting for the proxy to read the last ring (the protocol before the acknowledgment)."""
    bst = torch.zeros((2, 8), dtype=torch.int32, device=dev)
    for _ in range(REPS):
        rnd[0] += 1
        s0 = 10000 * rnd[0]
        oA.fill_(0)
        oB.fill_(0)
        torch.cuda.synchronize()
        for j in range(L):
            for st_, src, sreg, bells, cn, sts in ((sa, PAs[j], 0, bbells_d, bcnt[0], bst[0]),
                                                   (sb, PBs[j], 2, bbells_d + nch * duolink.BELL_BYTES, bcnt[1], bst[1])):
                r = dk.duok_x_send(st_.cuda_stream, src.data_ptr(), T, H, nch, wire, barena + sreg * BREG + j * per,
                                   sreg * BREG + j * per, bells, s0 + j, cksA.data_ptr(), OWNER, None, None, j * per,
                                   cn.data_ptr(), send_to, sts.data_ptr())
                assert r == 0, r
        for j in range(L):
            for st_, lreg, own_p, out, sts in ((ra, 1, PAs[j], oA[j], bst[0]), (rb, 3, PBs[j], oB[j], bst[1])):
                r = dk.duok_x_recv(st_.cuda_stream, barena + lreg * BREG + j * per, T, H, nch, wire, own_p.data_ptr(),
                                   s0 + j, cksA.data_ptr(), OWNER, out.data_ptr(), None, recv_to, sts.data_ptr(), None)
                assert r == 0, r
        torch.cuda.synchronize()
    bs = bst.tolist()
    return bs, torch.equal(oA, oB) and torch.equal(oA, ref)


# without the acknowledgment (a send never waits): the overrun proxy misses rings, their receivers time out
bs, good = burst(0, 300_000_000)
lost, tmo = bs[0][3] + bs[1][3], bs[0][0] + bs[1][0]
check(f"burst without the acknowledgment: {lost} ring(s) overwritten before the proxy read them, {tmo} receive "
      f"timeout(s), sums {'all bit-equal' if good else 'NOT all equal'} (the old protocol must lose messages here)",
      lost > 0 and (tmo > 0 or not good))
# with it: every message leaves, every layer's sum bit-equal on both stations
bs, good = burst(2_000_000_000, 2_000_000_000)
check(f"burst with the acknowledgment: {L} layers x {REPS} rounds: sums bit-equal on both stations and to "
      f"bf16(P_A + P_B) {good}; receive timeouts {bs[0][0]} / {bs[1][0]}, sends that waited for the proxy "
      f"{bs[0][4]} / {bs[1][4]} (gave up {bs[0][3]} / {bs[1][3]}); proxies failed {lk.duo_proxy_failed(pxA2)} / "
      f"{lk.duo_proxy_failed(pxB2)}",
      good and bs[0][0] + bs[1][0] + bs[0][3] + bs[1][3] == 0 and bs[0][4] + bs[1][4] > 0
      and lk.duo_proxy_failed(pxA2) == 0 and lk.duo_proxy_failed(pxB2) == 0)
# two calls of one layer (a decode split) sent before the peer reads, through one landing slot with one sequence number:
# the peer's receive for call 0 takes call 1's data (L4 / L5's hazard); through a slot per call it gets call 0's
P0 = (torch.randn((T, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
P1 = (torch.randn((T, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
zero = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)          # B's own partial: its sum is A's partial
outx = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
st2 = torch.zeros(8, dtype=torch.int32, device=dev)


def two_calls(slot_of_call, s0):
    for k, P in enumerate((P0, P1)):
        off = slot_of_call(k) * per
        r = dk.duok_x_send(sa.cuda_stream, P.data_ptr(), T, H, nch, wire, barena + off, off, bbells_d, s0,
                           cksA.data_ptr(), OWNER, None, None, off, bcnt[0].data_ptr(), 2_000_000_000, st2.data_ptr())
        assert r == 0, r
    torch.cuda.synchronize()
    time.sleep(0.05)                                                  # both calls have landed in B's region
    r = dk.duok_x_recv(rb.cuda_stream, barena + 3 * BREG + slot_of_call(0) * per, T, H, nch, wire, zero.data_ptr(), s0,
                       cksA.data_ptr(), OWNER, outx.data_ptr(), None, 200_000_000, st2.data_ptr(), None)
    assert r == 0, r
    torch.cuda.synchronize()
    return outx.clone()


got = two_calls(lambda k: 0, 900001)
check(f"two calls of a layer through one slot: the receive for call 0 got call {0 if torch.equal(got, P0) else 1 if torch.equal(got, P1) else '?'}'s data "
      f"(must be call 1's: the data of call 0 is lost)", torch.equal(got, P1))
got = two_calls(lambda k: k, 900002)
check(f"two calls of a layer through a slot each: the receive for call 0 got call {0 if torch.equal(got, P0) else 1 if torch.equal(got, P1) else '?'}'s data "
      f"(must be call 0's); status {st2.tolist()}", torch.equal(got, P0) and int(st2[0]) == 0)
lk.duo_proxy_stop(pxA2)
lk.duo_proxy_stop(pxB2)
print("XCHG: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
