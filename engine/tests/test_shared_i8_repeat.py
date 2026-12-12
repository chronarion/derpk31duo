"""Does the whole shared expert in int8 (K31_SHARED_I8: gate/up 12,288 x 7,168 and down 7,168 x 6,144 as w8i rows, SiTU
between) repeat bit for bit on one GB300, at every size of call that runs it whole in the lockstep (prompt chunks and
calls over 6 rows)? Both lockstep stations run it on the same rows, so it must. T 1-8 take the cluster GEMV, 9-16 the
multi-row one, more (outside a graph capture) one GEMM (bigm.py), 32 in a captured graph the multi-row GEMV.
   python3 -I tests/test_shared_i8_repeat.py          (mounts: /engine)        ("SHI8 REPEAT: ALL PASS")"""
import os
import sys

os.environ.update(K31_I8_BIG_M_KERNEL="1", K31_BIGM_CFG="/engine/profiles/bigm-bench.json", K31_PDL="1", K31_I8_PDL="1")
os.environ.setdefault("K31_I8_LIB", "/engine/band/k31i8.so")
sys.path.insert(0, "/engine")
import torch  # noqa: E402

from k31_engine import w8i  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402,F401

dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(3)
gu = w8i.I8W((torch.randn((12288, 7168), generator=g, device=dev) * 7168 ** -0.5).to(torch.bfloat16))
dn = w8i.I8W((torch.randn((7168, 6144), generator=g, device=dev) * 6144 ** -0.5).to(torch.bfloat16))
ok = True


def whole(x):
    y = gu(x)
    a = torch.empty((x.shape[0], 6144), dtype=torch.bfloat16, device=dev)
    torch.ops._C.situ_and_mul(a, y, 4.0, 25.0)
    return dn(a)


for T in (1, 5, 7, 8, 12, 16, 17, 32, 64, 200, 512, 2048, 4096, 8192):
    x = torch.randn((T, 7168), generator=g, device=dev).to(torch.bfloat16)
    y0 = whole(x)
    same = sum(torch.equal(y0, whole(x)) for _ in range(10))
    note = ""
    if T in (5, 7, 8, 16, 32):                               # the captured form (decode graphs up to 40 rows)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            z = whole(x)
        gr.replay()
        torch.cuda.synchronize()
        z0 = z.clone()
        sg = 0
        for _ in range(10):
            gr.replay()
            torch.cuda.synchronize()
            sg += torch.equal(z0, z)
        note = f"; captured {sg} of 10"
        same = min(same, sg)
    good = same == 10
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  T {T}: {same} of 10 runs the same bits{note}", flush=True)
print("SHI8 REPEAT: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
