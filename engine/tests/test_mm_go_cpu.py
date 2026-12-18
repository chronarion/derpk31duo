"""CPU checks of K31_MM_GO's MegaMoE (overlay/megamoe_k31_go: docs/hq.md, "MegaMoE by words"), no GPU:
  0. Both headers without their GO blocks (the lines from "// GO>> K31_MM_GO" to "// <<GO") are overlay/megamoe_k31_k2's
     byte for byte; make_go.py writes the committed headers.
  1. With nvcc (the image's, the JIT's flags, the served instantiation): DRP_GO = 0 compiles to K2's code (the kernel's
     .text equal byte for byte); DRP_GO = 1 compiles; how much code it adds; its PTX's non-coherent loads (a load through
     ld.global.nc may come from before an in-kernel wait): only those of the control block, which nothing writes.
  python3 tests/test_mm_go_cpu.py      (in the image)"""
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..")
K2INC = os.path.join(ENGINE, "overlay", "megamoe_k31_k2", "include", "deep_gemm")
GOINC = os.path.join(ENGINE, "overlay", "megamoe_k31_go", "include", "deep_gemm")
IMPLS, SCHED = "impls/sm100_fp8_fp4_mega_moe_situ.cuh", "scheduler/mega_moe.cuh"
BEGIN, END = "// GO>> K31_MM_GO", "// <<GO"
DGI = "/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include"
NVCC = "/usr/local/cuda/bin/nvcc"
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def strip(text):
    out, n, inside = [], 0, False
    for ln in text.split("\n"):
        if ln == BEGIN:
            assert not inside, "nested block"
            inside, n = True, n + 1
        elif ln == END:
            assert inside, "a block's end without its start"
            inside = False
        elif not inside:
            out.append(ln)
    assert not inside, "unclosed block"
    return "\n".join(out), n


with tempfile.TemporaryDirectory() as d:
    subprocess.run([sys.executable, "-I", os.path.join(ENGINE, "overlay", "make_go.py"), K2INC, d], check=True, capture_output=True)
    for rel in (IMPLS, SCHED):
        go, k2 = open(os.path.join(GOINC, rel)).read(), open(os.path.join(K2INC, rel)).read()
        check(f"{rel}: make_go.py writes the committed header", open(os.path.join(d, rel)).read() == go)
        plain, n = strip(go)
        check(f"{rel}: without its GO blocks it is K2's byte for byte", plain == k2, f"({n} blocks)")


def text(path):
    """The cubin's .text sections."""
    d = open(path, "rb").read()
    shoff, = struct.unpack_from("<Q", d, 0x28)
    size, num, strndx = struct.unpack_from("<HHH", d, 0x3A)
    hd = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * size) for i in range(num)]
    stro = hd[strndx][4]
    out = {}
    for h in hd:
        name = d[stro + h[0]: d.index(b"\0", stro + h[0])].decode()
        if name.startswith(".text"):
            out[name] = d[h[4]: h[4] + h[5]]
    return out


KERNEL_CU = """
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_situ_impl<
        5760, 3584, 3072, 269, 0, 16, 16, 128, 128, 8, 8, 128, 128, 69120, 1105920, 11, 3584, 128, 128, 256, 152, 1,
        0x1p+2f, 0x1.9p+4f, true, cutlass::detail::float_e2m1_unpacksmem_t>);
};
"""
FLAGS = ["--gpu-architecture=sm_103f", "-O3", "--compiler-options=-O3",
         "--ptxas-options=--register-usage-level=10", "-std=c++20", "--compiler-options=-fPIC",
         "--compiler-options=-fconcepts", "--expt-relaxed-constexpr", "--expt-extended-lambda",
         "--diag-suppress=39,161,174,177,186,940", "--compiler-options=-Wno-deprecated-declarations,-Wno-abi"]

if os.path.exists(NVCC) and os.path.isdir(DGI):
    with tempfile.TemporaryDirectory() as d:
        jobs = {}
        for tag, inc, define, what in (("k2", K2INC, None, "--cubin"), ("go0", GOINC, "-DDRP_GO=0", "--cubin"),
                                       ("go1", GOINC, None, "--cubin"), ("ptx", GOINC, None, "--ptx"), ("ptx0", K2INC, None, "--ptx")):
            root = os.path.join(d, tag)
            shutil.copytree(DGI, os.path.join(root, "inc"))
            for rel in (IMPLS, SCHED):
                shutil.copyfile(os.path.join(inc, rel), os.path.join(root, "inc", "deep_gemm", rel))
            open(os.path.join(root, "kernel.cu"), "w").write(KERNEL_CU)
            jobs[tag] = subprocess.Popen([NVCC, what, *FLAGS, *([define] if define else []), "-I" + os.path.join(root, "inc"),
                                          os.path.join(root, "kernel.cu"), "-o", os.path.join(root, "out")],
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        logs = {t: p.communicate()[0] for t, p in jobs.items()}
        for t, p in jobs.items():
            if p.returncode:
                check(f"{t} compiles", False, logs[t][-3000:])
        if not fails:
            tx = {t: text(os.path.join(d, t, "out")) for t in ("k2", "go0", "go1")}
            check("DRP_GO 0 compiles to K2's code", tx["k2"] == tx["go0"])
            size = {t: sum(len(v) for v in x.values()) for t, x in tx.items()}
            check("DRP_GO 1 compiles", size["go1"] > 0, f"({size['k2']} -> {size['go1']} bytes of code)")
            nc = {t: re.findall(r"ld\.global\.nc\.\S+", open(os.path.join(d, t, "out")).read()) for t in ("ptx", "ptx0")}
            print(f"non-coherent loads in the PTX: {len(nc['ptx0'])} (K2), {len(nc['ptx'])} (GO): {sorted(set(nc['ptx']))}", flush=True)
else:
    print("SKIP nvcc checks (run in the kimi-k31 image)", flush=True)
print("MM GO CPU: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED"), flush=True)
sys.exit(1 if fails else 0)
