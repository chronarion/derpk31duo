"""The streamed exchange (duok.cu: k_stream_send, k_stream_gemv) through this station's NIC loopback, one GPU: a
block of partial rows P [T, H] crosses in nch chunks (one RDMA write each, posted by the proxy as its doorbell
rings), and the receiver runs the next projection in the RMSNorm-scale form chunk by chunk as the chunks land:
y = W (g * s) / rms(s), s = bf16(local + P). nch = 1 is the whole-message send (the same kernels).

Checks y against torch (fp32 sums over bf16 rows; FP8 wire: P quantized as the sender quantizes it), then times,
per (nch, wire, producer pace): from the sender's last doorbell to the receiver's last block (the exposed tail),
and from the sender's first doorbell to that end.
   python3 -I test_stream.py [N] [T]        (mounts as svc.sh's: /duo, /duo-src)       ("STREAM: ALL PASS")"""
import ctypes
import os
import statistics as S
import sys
import time

sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

import duolink  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 7168
T = int(sys.argv[2]) if len(sys.argv) > 2 else 5
H = 7168
ITERS = int(os.environ.get("ITERS", "200"))
dev = torch.device("cuda")
lnk = duolink.Link("/duo")
dk, lk = lnk.dk, lnk.lk
SEND_OFF, LAND_OFF, ARENA = 0, 2 << 20, 4 << 20
arena = lnk.device_alloc(ARENA)
bells_h, bells_d = lnk.host_alloc(64 * 64)
d1 = lnk.dev(os.environ.get("K31_DUO_DEV", ""), int(os.environ.get("K31_DUO_GID", "") or -1))   # (found: duolink.port_for)
mr = lnk.reg_gpu(d1, arena, ARENA)
q = lnk.qp_loopback(d1)
NCH_MAX = 14
P_ = ctypes.pointer(mr)
chans = [duolink.Chan(q, P_, arena + LAND_OFF, mr.rkey, bells_h + c * duolink.BELL_BYTES) for c in range(NCH_MAX)]
proxy = lnk.proxy(chans, int(os.environ.get("CORE", "12")))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


g = torch.Generator(device=dev).manual_seed(11)
local = (torch.randn((T, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
part = (torch.randn((T, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
W = (torch.randn((N, H), generator=g, device=dev) / H ** 0.5).to(torch.bfloat16)
gw = (1 + 0.1 * torch.randn((H,), generator=g, device=dev)).to(torch.bfloat16)
y = torch.zeros((T, N), dtype=torch.float32, device=dev)
st_s = torch.zeros(NCH_MAX, dtype=torch.int64, device=dev)
st_r = torch.zeros(NCH_MAX + 1, dtype=torch.int64, device=dev)
status = torch.zeros(4, dtype=torch.int32, device=dev)
EPS = 1e-6
ss, sr = torch.cuda.Stream(), torch.cuda.Stream()


def fp8_round(p):
    """P as the FP8 wire carries it: per row and 128 columns, scale = amax / 448, e4m3 values."""
    x = p.float().view(T, H // 128, 128)
    sc = x.abs().amax(-1, keepdim=True) / 448.0
    sc = torch.where(sc > 0, sc, torch.ones_like(sc))
    return ((x / sc).to(torch.float8_e4m3fn).float() * sc).view(T, H)


def reference(fp8):
    pv = fp8_round(part) if fp8 else part.float()
    s = (local.float() + pv).to(torch.bfloat16).float()
    r = torch.rsqrt((s * s).mean(-1, keepdim=True) + EPS)
    return ((s * gw.float()) @ W.float().T) * r


seq = [0]


def one(nch, fp8, gap_ns):
    seq[0] += 1
    st_r.zero_()
    torch.cuda.synchronize()
    r = dk.duok_stream_send(ss.cuda_stream, part.data_ptr(), T, H, nch, fp8, arena + SEND_OFF, SEND_OFF, bells_d,
                            seq[0], gap_ns, st_s.data_ptr())
    assert r == 0, r
    r = dk.duok_stream_gemv(sr.cuda_stream, arena + LAND_OFF, T, H, nch, fp8, local.data_ptr(), W.data_ptr(),
                            gw.data_ptr(), N, EPS, seq[0], y.data_ptr(), st_r.data_ptr(), 500_000_000,
                            status.data_ptr())
    assert r == 0, r
    torch.cuda.synchronize()
    s_ = st_s[:nch].tolist()
    r_ = st_r[:nch + 1].tolist()
    return (r_[nch] - s_[-1]) / 1e3, (r_[nch] - s_[0]) / 1e3


print(f"N {N}, T {T}, H {H}: W {N * H * 2 / 2**20:.0f} MiB; P {T * H * 2 / 1024:.0f} KiB (bf16) / "
      f"{(T * H + T * H // 128 * 4) / 1024:.0f} KiB (FP8 wire)", flush=True)
for fp8 in (0, 1):
    ref = reference(fp8)
    for nch in (1, 4, 14):
        one(nch, fp8, 0)
        err = (y - ref).abs().max().item() / ref.abs().max().item()
        check(f"{'FP8' if fp8 else 'bf16'} wire, {nch} chunk(s): y matches torch (max rel. error {err:.2e})", err < 2e-3)
check(f"no timeouts ({int(status[0])}), proxy failures {lk.duo_proxy_failed(proxy)}",
      int(status[0]) == 0 and lk.duo_proxy_failed(proxy) == 0)
print("p50 / p90 us over %d runs: after the last chunk's doorbell -> the projection done (exposed tail); "
      "after the first doorbell -> done" % ITERS, flush=True)
res = {}
for gap in (0, 2000):
    for fp8 in (0, 1):
        for nch in (1, 2, 4, 7, 14):
            for _ in range(10):
                one(nch, fp8, gap)
            tail, total = [], []
            for _ in range(ITERS):
                a, b = one(nch, fp8, gap)
                tail.append(a)
                total.append(b)
            tail.sort()
            total.sort()
            q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))]      # noqa: E731
            res[(gap, fp8, nch)] = (S.median(tail), q(tail, 0.9), S.median(total), q(total, 0.9))
            print(f"  producer gap {gap / 1000:.0f} us per chunk, {'FP8 ' if fp8 else 'bf16'} wire, {nch:2d} chunk(s): "
                  f"tail {S.median(tail):6.2f} / {q(tail, 0.9):6.2f}   total {S.median(total):6.2f} / "
                  f"{q(total, 0.9):6.2f}", flush=True)
check(f"no timeouts after the timing runs ({int(status[0])})", int(status[0]) == 0)
lk.duo_proxy_stop(proxy)
print("STREAM: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
