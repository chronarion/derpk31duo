"""Unit U4 (docs/prompt-rows.md; design review 15 section 3.5): the prompt rows' crossing (duo/ycx.cu) between the two
stations. A station's rows of a layer's attention output land in place in the peer's Y buffer, block by block, a flag
behind each block; the reader waits for the flags only (no packing, no receive kernel). Both stations at once, as in a
layer of a piece split by rows.
   station B:  python3 -I test_ycx.py B 0 PORT         station A:  python3 -I test_ycx.py A B_ADDR PORT
Arms (ITERS each after 2 warm-ups; a TCP barrier before each; both stations run the same list):
  y        R rows a station (4,096 and 8,192: 58.7 and 117 MB each way), blocks 1 / 4 / 8 on one cable and 2 / 4 / 8 on
           two (DEV2), every block rung at once: from this station's first ring to the peer's last flag seen (CUDA
           events; and the GPU timer: own first ring -> the peer's last flag on this station's clock)
  spaced   4 blocks rung 150 us apart (o_proj's 4 blocks of 0.15 ms): the last flag after this station's last ring
  beside   y (8 blocks), while a prompt chunk's int8 MoE exchange (duok_x_send3 / recv3, 8,192 x 3,584, 4 pieces, the
           second half on the second cable as K31_LS_DEV2 sends them) runs on another stream: both times
  one-way  A rings one message, B (already waiting) answers with one flag, A waits: A's round trip less half a one-flag
           round trip; 58.7 MB and 117 MB of rows (1 and 2 cables: blocks alternate), M1 (one KDA state, 6,291,456 B), M1
           with a checkpoint (13,025,280 B), M2 (6,733,824 B), M0 (a convolution window of BF16 rows, 221,184 B), 64 B
Bits: before each arm's last iteration the peer's rows are overwritten with another pattern; after it every landed word
must be the sender's pattern (k_y_check), and every flag wait on time; "YCX: ALL PASS" on both stations.
Env: ITERS (15), CORE (12: the proxy's core), DEV2 (the second cable's RDMA device), K31_DUO_DEV / K31_DUO_GID,
K31_LS_DD (Data Direct, as the engines register GPU memory)."""
import ctypes
import os
import statistics as S
import struct
import sys
import time

sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

import duolink  # noqa: E402

ROLE, PEER, PORT = sys.argv[1], sys.argv[2], int(sys.argv[3])
ME = 0 if ROLE == "A" else 1
ITERS = int(os.environ.get("ITERS", "15"))
CORE = int(os.environ.get("CORE", "12"))
DEV2 = os.environ.get("DEV2", "")
HID, RMAX, RING_K = 7168, 8192, 64
ROWB = HID * 2
YB = 2 * RMAX * ROWB                                # a 16,384-row piece's Y: both stations' rows
FLAGS_OFF, FSRC_OFF = YB, YB + 4096                 # flag landing slots, flag sources: 64 B apart, 16 each
REG = (YB + 8192 + 65535) // 65536 * 65536
TMO = 2_000_000_000
dev = torch.device("cuda")
lnk = duolink.Link("/duo")
dk, lk = lnk.dk, lnk.lk
V, U32, U64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64
yc = ctypes.CDLL("/duo/libycx.so")


YMAX = yc.ycx_max_blocks()


class YRing(ctypes.Structure):
    """ycx.cu YRing (seq_ctr null: block b's flag key is key_base | b)."""
    _fields_ = [("bells", V), ("ringst", V), ("flag_src", V), ("stamps", V), ("status", V), ("seq_ctr", V),
                ("timeout_ns", U64), ("key_base", U64), ("bell_stride", U32), ("ring_k", U32), ("nchan", U32),
                ("b0", U32), ("b1", U32), ("tag", U32), ("len", U32 * YMAX), ("src_off", U32 * YMAX),
                ("dst_off", U64 * YMAX), ("flag_src_off", U32 * YMAX), ("flag_dst_off", U64 * YMAX)]


assert yc.ycx_ring_size() == ctypes.sizeof(YRing), (yc.ycx_ring_size(), ctypes.sizeof(YRing))
FSTRIDE = yc.ycx_flag_stride()
yc.ycx_ring.argtypes = [V, ctypes.POINTER(YRing)]
yc.ycx_wait.argtypes = [V, V, U32, U32, V, U32, ctypes.c_ulonglong, ctypes.c_ulonglong, V, V]
yc.ycx_spin.argtypes = [V, ctypes.c_ulonglong]
yc.ycx_fill.argtypes = [V, V, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_ulonglong]
yc.ycx_check.argtypes = [V, V, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_ulonglong, V]

# ------------------------------------------------------------------------------------------------ links and regions
region = lnk.device_alloc(REG)                      # [Y | flag slots | flag sources], one registration per cable
d1 = lnk.dev(os.environ.get("K31_DUO_DEV", ""), int(os.environ.get("K31_DUO_GID", "") or -1), "" if ROLE == "B" else PEER)
mr1 = lnk.reg_gpu(d1, region, REG)
if ROLE == "A":
    sock = lnk.check(lk.duo_tcp_connect(PEER.encode(), PORT, 180), f"connect to {PEER}")
else:
    sock = lnk.check(lk.duo_tcp_accept(None, PORT, 180), f"accept on {PORT}")
q1, rem1 = lnk.qp(d1, sock, mr1)
print(lnk.dd(d1), flush=True)
cables = [(q1, ctypes.pointer(mr1), rem1.addr, rem1.rkey)]
if DEV2:
    d2 = lnk.dev(DEV2)
    mr2 = lnk.reg_gpu(d2, region, REG)
    q2, rem2 = lnk.qp(d2, sock, mr2)
    cables.append((q2, ctypes.pointer(mr2), rem2.addr, rem2.rkey))
# the MoE exchange beside it (test_xbig.py's, on the same queue pairs): [send | landing]
H, NCH, TX = 3584, 4, 8192
REGA = (int(dk.duok_x_slot(TX, H, NCH, 1)) * NCH + (1 << 16) - 1) >> 16 << 16
arena = lnk.device_alloc(2 * REGA)
amr = [lnk.reg_gpu(d1, arena, 2 * REGA)] + ([lnk.reg_gpu(d2, arena, 2 * REGA)] if DEV2 else [])
theirs = [struct.unpack("<QI", lnk.swap(sock, struct.pack("<QI", arena, m.rkey))) for m in amr]
STRIDE = duolink.BELL_BYTES + duolink.DESC_BYTES * RING_K + duolink.FLAG_BYTES
NY = len(cables)
bells_h, bells_d = lnk.host_alloc((NY + NCH) * STRIDE)
chans = [duolink.Chan(q, p, addr, rkey, bells_h + c * STRIDE, RING_K) for c, (q, p, addr, rkey) in enumerate(cables)]
for c in range(NCH):                                # pieces 0, 1 on cable 1; 2, 3 on cable 2 (K31_LS_DEV2)
    k = 1 if DEV2 and c >= (NCH + 1) // 2 else 0
    chans.append(duolink.Chan(cables[k][0], ctypes.pointer(amr[k]), theirs[k][0] + REGA, theirs[k][1],
                              bells_h + (NY + c) * STRIDE, RING_K))
px = lnk.proxy(chans, CORE)
ringst_y = torch.zeros(2 * NY, dtype=torch.int64, device=dev)
ringst_x = torch.zeros(2 * NCH, dtype=torch.int64, device=dev)
cnt_x = torch.zeros(NCH, dtype=torch.int32, device=dev)
status = torch.zeros(16, dtype=torch.int32, device=dev)
xstatus = torch.zeros(16, dtype=torch.int32, device=dev)
stamps_r = torch.zeros(16, dtype=torch.int64, device=dev)
stamps_w = torch.zeros(16, dtype=torch.int64, device=dev)
bad = torch.zeros(1, dtype=torch.int64, device=dev)
plan = torch.full((1,), 0x5EEDD0E5C0FFEE, dtype=torch.int64, device=dev)
cks = torch.tensor([7, 9], dtype=torch.int64, device=dev)
g = torch.Generator(device=dev).manual_seed(5)
PX = [(torch.randn((TX, H), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in range(2)]
own_x = PX[ME]
out_x = torch.empty((TX, H), dtype=torch.bfloat16, device=dev)
s_main, s_side = torch.cuda.current_stream(), torch.cuda.Stream()
ok = True
it = [0]
xseq = [0]


def st(s=None):
    return (s or torch.cuda.current_stream()).cuda_stream


def barrier():
    lnk.swap(sock, b"go!!")


def event(s=None):
    e = torch.cuda.Event(enable_timing=True)
    e.record(s or torch.cuda.current_stream())
    return e


def key_next() -> int:
    it[0] += 1
    return (it[0] << 16) | (1 << 8)                 # prows.y_flag(it, tag 1, block 0)


def ring(key, blocks, nchan, b0=None, b1=None, stamps=True):
    """blocks: [(src_off, len, dst_off)] of this station's region: block b on cable b % nchan, its flag behind it."""
    a = YRing(bells=bells_d, ringst=ringst_y.data_ptr(), flag_src=region + FSRC_OFF,
              stamps=stamps_w.data_ptr() if stamps else None, status=status.data_ptr(), timeout_ns=TMO, key_base=key,
              bell_stride=STRIDE, ring_k=RING_K, nchan=nchan, b0=0 if b0 is None else b0,
              b1=len(blocks) if b1 is None else b1)
    for b, (so, n, do) in enumerate(blocks):
        a.len[b], a.src_off[b], a.dst_off[b] = n, so, do
        a.flag_src_off[b], a.flag_dst_off[b] = FSRC_OFF + b * FSTRIDE, FLAGS_OFF + b * FSTRIDE
    rc = yc.ycx_ring(st(), ctypes.byref(a))
    assert rc == 0, f"ycx_ring {rc}"


def wait(key, nblk, b0=0):
    rc = yc.ycx_wait(st(), region + FLAGS_OFF, b0, nblk, None, 0, key, TMO, status.data_ptr(),
                     stamps_r.data_ptr())
    assert rc == 0, f"ycx_wait {rc}"


def rows_blocks(r0, r1, n):
    """[(byte offset, length, byte offset)] of rows [r0, r1) in n balanced blocks (prows.y_blocks)."""
    rows = r1 - r0
    n = max(1, min(n, rows))
    base, extra = divmod(rows, n)
    out, r = [], r0
    for i in range(n):
        e = r + base + (1 if i < extra else 0)
        out.append((r * ROWB, (e - r) * ROWB, r * ROWB))
        r = e
    return out


def fill(r0, r1, seed):
    rc = yc.ycx_fill(st(), region + r0 * ROWB, (r1 - r0) * ROWB // 4, seed, r0 * ROWB // 4)
    assert rc == 0


def check_rows(r0, r1, seed) -> int:
    bad.zero_()
    rc = yc.ycx_check(st(), region + r0 * ROWB, (r1 - r0) * ROWB // 4, seed, r0 * ROWB // 4, bad.data_ptr())
    assert rc == 0
    torch.cuda.synchronize()
    return int(bad.item())


def moe_send_recv(s):
    """The int8 MoE exchange of an 8,192-row chunk on stream s (the engine's big slot, its pieces as K31_LS_DEV2)."""
    xseq[0] += 1
    r = dk.duok_x_send3(st(s), own_x.data_ptr(), TX, H, NCH, 1, arena, 0, bells_d + NY * STRIDE, STRIDE, RING_K,
                        ringst_x.data_ptr(), xseq[0], cks.data_ptr(), plan.data_ptr(), None, None, 0, cnt_x.data_ptr(),
                        TMO, xstatus.data_ptr(), 0, -1)
    assert r == 0, r
    r = dk.duok_x_recv3(st(s), arena + REGA, TX, H, NCH, 1, own_x.data_ptr(), xseq[0], cks.data_ptr(), plan.data_ptr(),
                        out_x.data_ptr(), None, TMO, xstatus.data_ptr(), None, None, 0, None, 0, None, 0, 0, -1)
    assert r == 0, r


def med(v):
    return S.median(v) if v else float("nan")


def p90(v):
    return sorted(v)[int(0.9 * (len(v) - 1))] if v else float("nan")


def arm_y(R, nblk, nchan, spaced_ns=0, beside=False):
    """Both stations exchange their rows of a 2R-row piece (A [0, R), B [R, 2R))."""
    global ok
    mine, theirs_ = ((0, R), (R, 2 * R)) if ME == 0 else ((R, 2 * R), (0, R))
    blocks = rows_blocks(*mine, nblk)
    fill(*mine, 11 + ME)
    tot, gpu, side = [], [], []
    dk.duok_x_blocks(152)
    for k in range(ITERS + 2):
        if k == ITERS + 1:
            fill(*theirs_, 2989)                         # the peer's rows overwritten before the last iteration
        key = key_next()
        torch.cuda.synchronize()
        barrier()
        e0 = event()
        if beside:
            s_side.wait_stream(s_main)
            with torch.cuda.stream(s_side):
                moe_send_recv(s_side)
                es = event(s_side)
        if spaced_ns:
            for b in range(len(blocks)):
                if b:
                    yc.ycx_spin(st(), spaced_ns)
                ring(key, blocks, nchan, b, b + 1)
        else:
            ring(key, blocks, nchan)
        wait(key, len(blocks))
        e1 = event()
        torch.cuda.synchronize()
        if k >= 2:
            tot.append(e0.elapsed_time(e1))
            sw, sr = stamps_w.tolist(), stamps_r.tolist()
            last_ring = max(sw[:len(blocks)])
            gpu.append(((max(sr[:len(blocks)]) - min(sw[:len(blocks)])) / 1e6,
                        (max(sr[:len(blocks)]) - last_ring) / 1e6))
            if beside:
                side.append(e0.elapsed_time(es))
    nb = check_rows(*theirs_, 11 + (1 - ME))
    nown = check_rows(*mine, 11 + ME)
    good = nb == 0 and nown == 0 and int(status[0]) == 0
    ok &= good
    st_ = status.tolist()
    lab = f"{R} rows ({R * ROWB / 1e6:.1f} MB) {nblk} blocks {nchan} cable{'s' if nchan > 1 else ''}" + \
        (f", rung {spaced_ns / 1e3:.0f} us apart" if spaced_ns else "") + (", beside the MoE exchange" if beside else "")
    print(f"YCX y {lab}: first ring -> the peer's last flag p50 {med(tot):.3f} ms (p90 {p90(tot):.3f}); GPU clock: own "
          f"first ring -> last flag {med([x for x, _ in gpu]):.3f}, own last ring -> last flag {med([y for _, y in gpu]):.3f}"
          + (f"; MoE exchange beside {med(side):.3f} ms" if beside else "")
          + ("" if good else f"  FAIL: {nb} wrong words of the peer's rows, {nown} of its own, status {st_[:5]}"),
          flush=True)
    if beside and int(xstatus[0]):
        print(f"FAIL the MoE exchange beside: status {xstatus.tolist()[:5]}", flush=True)
        ok = False
    status.zero_()
    return med(tot)


def one_way(nbytes, nblk, nchan):
    """A rings nbytes (from its region's start into B's, nblk blocks over nchan cables), B waits and answers with one
    64-byte block and its flag at slot 15; A's round trip (ms, p50)."""
    rtts = []
    blocks = []
    per = -(-nbytes // nblk)
    for b in range(nblk):
        n = min(per, nbytes - b * per)
        blocks.append((b * per, n, b * per))
    for k in range(ITERS + 2):
        key = key_next()
        torch.cuda.synchronize()
        if ME == 1:                                     # B: its wait and its answer queued before the barrier
            wait(key, len(blocks))
            a = YRing(bells=bells_d, ringst=ringst_y.data_ptr(), flag_src=region + FSRC_OFF, stamps=None,
                      status=status.data_ptr(), timeout_ns=TMO, key_base=key, bell_stride=STRIDE, ring_k=RING_K,
                      nchan=1, b0=15, b1=16)
            a.len[15], a.src_off[15], a.dst_off[15] = 64, 0, YB - 64
            a.flag_src_off[15], a.flag_dst_off[15] = FSRC_OFF + 15 * FSTRIDE, FLAGS_OFF + 15 * FSTRIDE
            assert yc.ycx_ring(st(), ctypes.byref(a)) == 0
            barrier()
            torch.cuda.synchronize()
        else:
            barrier()
            e0 = event()
            ring(key, blocks, nchan, stamps=False)
            wait(key, 16, 15)
            e1 = event()
            torch.cuda.synchronize()
            if k >= 2:
                rtts.append(e0.elapsed_time(e1))
    return med(rtts)


# --------------------------------------------------------------------------------------------------------- the arms
print(f"YCX station {ROLE}: {NY} cable(s) for the rows, proxy on core {CORE}, ring of {RING_K} descriptors, "
      f"{ITERS} iterations an arm", flush=True)
for R in (4096, 8192):
    for nchan in range(1, NY + 1):
        for nblk in ((1, 4, 8) if nchan == 1 else (2, 4, 8)):
            arm_y(R, nblk, nchan)
    arm_y(R, 4, NY, spaced_ns=150_000)
    arm_y(R, 8, NY, beside=True)
rt64 = one_way(64, 1, 1)
res = {"64 B": rt64}
for name, nbytes in (("M0 221,184 B", 221184), ("M1 6,291,456 B", 6291456), ("M1 + checkpoint 13,025,280 B", 13025280),
                     ("M2 6,733,824 B", 6733824), ("rows 58.7 MB", 4096 * ROWB), ("rows 117 MB", 8192 * ROWB)):
    for nchan in range(1, NY + 1):
        nblk = 1 if nchan == 1 else 2
        rtt = one_way(nbytes, nblk, nchan)
        if ME == 0:
            ow = rtt - rt64 / 2
            res[f"{name} {nchan} cable(s)"] = ow
            print(f"YCX one-way {name}, {nchan} cable(s): {ow:.3f} ms (round trip {rtt:.3f}, a 64-byte one {rt64:.3f})",
                  flush=True)
barrier()
if ME == 0:
    k = res.get("rows 58.7 MB 2 cable(s)", res.get("rows 58.7 MB 1 cable(s)"))
    print(f"KILL RULE (a design review 3.5, U4: 58.7 MB over 1.0 ms on two cables: the KDA layers by rows do not pay): "
          f"{k:.3f} ms on {NY} cable(s) -> {'PASS' if NY == 2 and k <= 1.0 else ('KILLED' if NY == 2 else 'n/a: one cable')}",
          flush=True)
print("YCX: ALL PASS" if ok and int(status[0]) == 0 else f"YCX: FAILED (status {status.tolist()[:5]})", flush=True)
lk.duo_proxy_stop(px)
os._exit(0 if ok else 1)
