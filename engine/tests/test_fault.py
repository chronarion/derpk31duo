"""Does a GPU core dump (K31_COREDUMP's settings) name the kernel of a fault while torch's profiler is on, and does the
profiler still see the kernels? Each case in a process of its own (tests/fault/fault.cu's deliberate fault).
  nvcc -O3 -gencode arch=compute_103a,code=sm_103a -shared -Xcompiler -fPIC -o $OUT/libfault.so tests/fault/fault.cu
  python3 tests/test_fault.py            (~25 s; needs /out/libfault.so; the dumps land in /out/core)"""
import ctypes
import glob
import os
import subprocess
import sys
import time

FLAGS = "skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory,skip_abort"


def child(core, prof):
    if core:
        os.environ.update(CUDA_ENABLE_COREDUMP_ON_EXCEPTION="1", CUDA_COREDUMP_FILE=f"/out/core/fault-p{prof}",
                          CUDA_COREDUMP_GENERATION_FLAGS=FLAGS)
    import torch
    lib = ctypes.CDLL("/out/libfault.so")
    lib.fault_launch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    x = torch.zeros(1 << 20, dtype=torch.int32, device="cuda")

    def good():
        assert lib.fault_launch(torch.cuda.current_stream().cuda_stream, 0, x.data_ptr()) == 0
    good()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(50):
            good()
    if prof:
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        with profile(activities=acts) as p:
            for _ in range(4):
                g.replay()
                good()
            torch.cuda.synchronize()
        n = sum(1 for e in p.profiler.kineto_results.events() if "k_good" in e.name())
        print(f"  the profiler saw {n} of 204 kernels", flush=True)
        p = profile(activities=acts)
        p.start()
        g.replay()
    rc = lib.fault_launch(torch.cuda.current_stream().cuda_stream, 1, x.data_ptr())
    try:
        torch.cuda.synchronize()
        print(f"  launch {rc}: no error", flush=True)
    except Exception as ex:                                             # noqa: BLE001
        print(f"  launch {rc}: {type(ex).__name__}: {str(ex).splitlines()[0]}", flush=True)
    sys.stdout.flush()
    time.sleep(0.5)
    os._exit(0)


def run(core, prof):
    print(f"{time.strftime('%T')} a fault, core dump {'on' if core else 'off'}, profiler {'on' if prof else 'off'}", flush=True)
    try:
        r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), str(int(core)), str(int(prof))],
                           capture_output=True, text=True, timeout=60)
        out = [v for v in (r.stdout + r.stderr).splitlines() if v.strip() and "Warning" not in v]
        print("\n".join(v[:240] for v in out[-6:]) + f"\n  exit {r.returncode}", flush=True)
    except subprocess.TimeoutExpired:
        print("  still running after 60 s: killed", flush=True)


if len(sys.argv) > 1:
    child(sys.argv[1] == "1", int(sys.argv[2]))
os.makedirs("/out/core", exist_ok=True)
for f in glob.glob("/out/core/fault-*"):
    os.unlink(f)
for c, p in ((1, 0), (1, 1), (0, 1)):
    run(c, p)
print("core dumps:", [(os.path.basename(f), os.path.getsize(f)) for f in sorted(glob.glob("/out/core/fault-*"))], flush=True)
print("FAULT: done", flush=True)
