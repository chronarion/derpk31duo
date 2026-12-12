"""CPU check of the wide int8 GEMV (csrc/i8rows.cu) compiled for the host (-DKDACORE_EMU, kdacore_emu.h) against the
product it stands for: y = bf16(scale x sum (code - 128) x). Either half first, rows 1-24, a last block of fewer strips.
  nice -n 19 python3 -I tests/test_i8rows_cpu.py     (in the image; cores 60-63; about a minute)"""
import ctypes
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
sys.path[:0] = [HERE, ENGINE]
import torch  # noqa: E402

so = os.path.join(tempfile.mkdtemp(), "libi8rows_emu.so")
subprocess.run(["g++", "-O1", "-std=c++20", "-ffp-contract=off", "-fno-strict-aliasing", "-DKDACORE_EMU", "-w", "-shared",
                "-fPIC", "-x", "c++", "-I", "/usr/local/cuda/include",
                os.path.join(ENGINE, "k31_engine", "csrc", "i8rows.cu"), "-o", so], check=True)
os.environ["K31_I8_WIDE_LIB"] = so
from k31_engine import i8rows, w8i  # noqa: E402

torch.manual_seed(3)
torch.set_num_threads(2)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


N, K = 256, 12288
w = 0.02 * torch.randn(N, K)
q, s, spw = w8i.quantize(w.to(torch.bfloat16))
assert spw == 4
codes = w8i.unpack(q, N, K, spw).float() - 128.0
ref_w = codes
wide = i8rows.Wide(q, s, N, K)
status = (ctypes.c_int * 16)()
plan, ctr = ctypes.c_ulonglong(77), ctypes.c_ulonglong(3)
PEER = dict(seq_ctr=ctypes.addressof(ctr), plan=ctypes.addressof(plan), tag=9, timeout_ns=10 ** 9,
            status=ctypes.addressof(status))
one = (ctypes.c_ulonglong * 4)(0, 0, 77, 9 + 3 * 256)
WHOLE = dict(PEER, trailer=ctypes.addressof(one))
MC = 1024                                                          # a message's columns (by heads): 6 a half


def slot(x):
    """x [T, K / 2] as a lockstep slot holds it: six times [T, MC] and a trailer {0, 0, plan, seq} in 64 bytes"""
    T = x.shape[0]
    g = T * MC + 32
    s = torch.zeros(x.shape[1] // MC * g, dtype=torch.bfloat16)
    for i in range(x.shape[1] // MC):
        s[i * g: i * g + T * MC] = x[:, i * MC: (i + 1) * MC].reshape(-1)
        s[i * g + T * MC: (i + 1) * g].view(torch.int64)[:4] = torch.tensor([0, 0, 77, 9 + 3 * 256])
    return s, g


for T, first, peer in ((5, 0, None), (5, 1, None), (6, 0, None), (1, 1, None), (5, 0, PEER), (6, 1, PEER), (1, 0, PEER), (5, 1, WHOLE), (9, 0, None),
                       (10, 1, None), (15, 0, PEER), (16, 1, None), (17, 0, None), (20, 1, PEER), (24, 0, None)):
    x = torch.randn(T, K).to(torch.bfloat16)
    h0, h1 = (x[:, :K // 2].float() @ codes[:, :K // 2].t()), (x[:, K // 2:].float() @ codes[:, K // 2:].t())
    ref = ((h0 + h1) * s).to(torch.bfloat16)
    y = torch.full((T, N), 3.0, dtype=torch.bfloat16)
    if peer is None or "trailer" in peer:                          # (its trailer: one message for the whole half)
        rc = wide.raw(x[:, :K // 2], x[:, K // 2:], y, first=first, stream=None, pdl=False, peer=peer)
    else:                                                          # (the peer's messages have landed already)
        (s0, g), (s1, _) = slot(x[:, :K // 2]), slot(x[:, K // 2:])
        theirs = (s1, s0)[first]
        rc = wide.raw_at(s0.data_ptr(), s1.data_ptr(), MC, T, y.data_ptr(), first, None, False,
                         dict(peer, xg=g, tg=2 * g, f16=1, trailer=theirs.data_ptr() + T * MC * 2))
    d = (y.float() - ref.float()).abs().max() / ref.float().abs().max()
    eq = float((y.view(torch.int16) == ref.view(torch.int16)).float().mean())
    check(f"{T} rows, half {first} first{', the other from the peer' if peer else ''}",
          rc == 0 and float(d) < 5e-3 and not any(status),
          f"rc {rc}, {100 * eq:.2f}% bit-equal, max |diff| / max |y| {float(d):.1e}")
print("I8ROWS CPU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
