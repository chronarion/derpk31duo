"""A prompt chunk's exchange between the two stations (duok_x_send3 / duok_x_recv3 at 8,192 and 4,096 rows), alone and
beside a full-speed copy from pinned memory: where its time goes. Nothing else on either GPU.
   station B:  python3 -I test_xbig.py B 0 PORT         station A:  python3 -I test_xbig.py A B_ADDR PORT
Arms: rows; the wire (BF16 or int8); the landing buffer (GPU memory, or pinned host memory, which the receive kernel then
reads); the kernels' blocks per chunk (duok_x_blocks: 8 = as before); with and without the copy.
Each arm: the whole exchange (from this station's send launch to its receive's end), the send kernel, the receive kernel
alone (launched again on the message that has already landed), and the rest (the wire, and what the kernels' parts overlap).
DEV2=DEVICE (the second cable's RDMA device): two of the four pieces cross it, in the place of the landing in host memory.
Both stations' sums must be the same bits, in every arm the same as in the first with that wire.       ("XBIG: ALL PASS")"""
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
ITERS = int(os.environ.get("ITERS", "15"))
BLOCKS = [int(x) for x in os.environ.get("BLOCKS", "8,64,152").split(",")]
CORE = int(os.environ.get("CORE", "12"))
H, NCH, RING_K, TMAX = 3584, 4, 16, 8192
dev = torch.device("cuda")
lnk = duolink.Link("/duo")
dk, lk = lnk.dk, lnk.lk
REG = (int(dk.duok_x_slot(TMAX, H, NCH, 0)) * NCH + (1 << 16) - 1) >> 16 << 16
arena = lnk.device_alloc(2 * REG)                            # [send | landing]
hland_h, hland_d = lnk.host_alloc(REG)                       # the landing buffer in host memory
STRIDE = duolink.BELL_BYTES + duolink.DESC_BYTES * RING_K + duolink.FLAG_BYTES
bells_h, bells_d = lnk.host_alloc(2 * NCH * STRIDE)
d1 = lnk.dev(os.environ.get("K31_DUO_DEV", ""), int(os.environ.get("K31_DUO_GID", "") or -1), "" if ROLE == "B" else PEER)
mr = lnk.reg_gpu(d1, arena, 2 * REG)
mrh = lnk.reg_host(d1, hland_h, REG)
if ROLE == "A":
    sock = lnk.check(lk.duo_tcp_connect(PEER.encode(), PORT, 180), f"connect to {PEER}")
else:
    sock = lnk.check(lk.duo_tcp_accept(None, PORT, 180), f"accept on {PORT}")
q, rem = lnk.qp(d1, sock, mr)
haddr, hkey = struct.unpack("<QI", lnk.swap(sock, struct.pack("<QI", hland_h, mrh.rkey)))
P = ctypes.pointer(mr)
print(lnk.dd(d1), flush=True)
DEV2 = os.environ.get("DEV2", "")                            # the second cable (in place of the landing in host memory)
if DEV2:
    d2 = lnk.dev(DEV2)
    mr2 = lnk.reg_gpu(d2, arena, 2 * REG)
    q2, rem2 = lnk.qp(d2, sock, mr2)
    P2 = ctypes.pointer(mr2)
    second = [duolink.Chan(*((q, P, rem.addr + REG, rem.rkey) if c < NCH // 2 else (q2, P2, rem2.addr + REG, rem2.rkey)),
                           bells_h + (NCH + c) * STRIDE, RING_K) for c in range(NCH)]
else:
    second = [duolink.Chan(q, P, haddr, hkey, bells_h + (NCH + c) * STRIDE, RING_K) for c in range(NCH)]
chans = [duolink.Chan(q, P, rem.addr + REG, rem.rkey, bells_h + c * STRIDE, RING_K) for c in range(NCH)] + second
px = lnk.proxy(chans, CORE)
ringst = [torch.zeros(2 * NCH, dtype=torch.int64, device=dev) for _ in range(2)]
cnt = [torch.zeros(NCH, dtype=torch.int32, device=dev) for _ in range(2)]
plan = torch.full((1,), 0x5EEDD0E5C0FFEE, dtype=torch.int64, device=dev)
cks = torch.tensor([7, 9], dtype=torch.int64, device=dev)
status = torch.zeros(16, dtype=torch.int32, device=dev)
g = torch.Generator(device=dev).manual_seed(5)
PA = (torch.randn((TMAX, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
PB = (torch.randn((TMAX, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
own = PA if ROLE == "A" else PB
out = torch.empty((TMAX, H), dtype=torch.bfloat16, device=dev)
NCOPY = 256 << 20
pin = torch.empty(NCOPY, dtype=torch.uint8, pin_memory=True)
pin.fill_(1)
dst = torch.empty(NCOPY, dtype=torch.uint8, device=dev)
s2 = torch.cuda.Stream()
ok = True
seq = [0]
TMO = 2_000_000_000


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record(torch.cuda.current_stream())
    return e


def barrier():
    lnk.swap(sock, b"go!!")


def send(T, wire, where):
    st = torch.cuda.current_stream().cuda_stream
    r = dk.duok_x_send3(st, own.data_ptr(), T, H, NCH, wire, arena, 0, bells_d + where * NCH * STRIDE, STRIDE, RING_K,
                        ringst[where].data_ptr(), seq[0], cks.data_ptr(), plan.data_ptr(), None, None, 0,
                        cnt[where].data_ptr(), TMO, status.data_ptr(), 0, -1)
    assert r == 0, r


def recv(T, wire, where):
    st = torch.cuda.current_stream().cuda_stream
    r = dk.duok_x_recv3(st, hland_d if where and not DEV2 else arena + REG, T, H, NCH, wire, own.data_ptr(), seq[0], cks.data_ptr(),
                        plan.data_ptr(), out.data_ptr(), None, TMO, status.data_ptr(), None, None, 0, None, 0, None, 0,
                        0, -1)
    assert r == 0, r


def once(T, wire, where, load):
    seq[0] += 1
    torch.cuda.synchronize()
    barrier()
    ce = None
    if load:
        with torch.cuda.stream(s2):
            c0 = event()
            for _ in range(load):
                dst.copy_(pin, non_blocking=True)
            ce = event()
        time.sleep(0.0005)                                   # (the copies run when the exchange starts)
    e0 = event()
    send(T, wire, where)
    e1 = event()
    recv(T, wire, where)
    e2 = event()
    torch.cuda.synchronize()
    tot, snd = e0.elapsed_time(e2), e0.elapsed_time(e1)
    gbs, past = 0.0, 0.0
    if load:
        gbs = load * NCOPY / 1e9 / (c0.elapsed_time(ce) / 1e3)
        past = e2.elapsed_time(ce)                           # (> 0: the copies outlived the exchange)
    e3 = event()
    recv(T, wire, where)                                     # the message is there: the receive kernel alone
    e4 = event()
    torch.cuda.synchronize()
    return tot, snd, e3.elapsed_time(e4), gbs, past


def digest(T):
    x = out.view(-1)[:T * H].view(torch.int16).to(torch.int64)
    i = torch.arange(1, x.numel() + 1, device=dev, dtype=torch.int64)
    return int(x.sum()), int((x * (i % 65521)).sum())


print("rows wire landing blocks copy |  exchange   send kernel  receive kernel  rest (ms, p50; p90 of the exchange) | copies GB/s",
      flush=True)
first = {}
for T in (8192, 4096):
    for wire in (0, 1):
        for where in (0, 1):
            for blocks in BLOCKS:
                dk.duok_x_blocks(blocks)
                for load in (0, 30):
                    res = []
                    for k in range(ITERS + 2):
                        x = once(T, wire, where, load)
                        if k >= 2:
                            res.append(x)
                    d = digest(T)
                    theirs = struct.unpack("<qq", lnk.swap(sock, struct.pack("<qq", *d)))
                    if wire == 0:
                        same = torch.equal(out.view(-1)[:T * H].view(T, H), (PA[:T].float() + PB[:T].float()).to(torch.bfloat16))
                    else:
                        same = first.setdefault((T, wire), d) == d
                    good = same and theirs == d
                    ok &= good
                    med = [S.median(r[i] for r in res) for i in range(4)]
                    p90 = sorted(r[0] for r in res)[int(0.9 * len(res))]
                    past = min(r[4] for r in res)
                    print(f"{T} {'int8' if wire else 'BF16'} {('2 cables' if DEV2 else 'host') if where else 'GPU '} {blocks:4d} {'copy' if load else '  - '} | "
                          f"{med[0]:7.3f}  {med[1]:7.3f}  {med[2]:7.3f}  {med[0] - med[1] - med[2]:7.3f}  ({p90:7.3f}) | "
                          f"{med[3]:5.0f}{'' if not load or past > 0 else ' (the copies ended first)'}"
                          f"{'' if good else '  FAIL: the sums differ'}", flush=True)
                    if any(status[i] for i in (0, 1, 2, 3)):
                        print(f"FAIL status {status.tolist()}", flush=True)
                        ok = False
                        status.zero_()
barrier()
print("XBIG: ALL PASS" if ok else "XBIG: FAILED", flush=True)
lk.duo_proxy_stop(px)
os._exit(0 if ok else 1)
