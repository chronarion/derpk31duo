"""Does a captured kernel keep the shared memory it was captured with when its function's limit (cudaFuncAttribute
MaxDynamicSharedMemorySize) is lowered later, as a kernel does whose launches set the limit from their row count
(k31rt.cu, shi8.cu, i8rows.cu)? And when a trace (torch.profiler) starts after that? L15c's A died of a shared-memory
access out of range 0.4 s after its trace began.
   python3 -I smem_attr.py LIB CASE     CASE: keep | lower | lower-trace | keep-trace | lower-upload (the limit lowered
                                        before the graph's first replay) | eager (a launch above the limit)"""
import ctypes
import sys

import torch

lib = ctypes.CDLL(sys.argv[1])
lib.smem_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
case = sys.argv[2]
out = torch.zeros(1, dtype=torch.int32, device="cuda")
BIG, SMALL = 43856, 36624                                    # k31rt.cu's at 5 rows and at 1


def launch(bytes_, limit):
    rc = lib.smem_launch(torch.cuda.current_stream().cuda_stream, out.data_ptr(), bytes_, limit, 152)
    if rc:
        print(f"   launch({bytes_}, limit {limit}): CUDA error {rc}", flush=True)
    return rc


def replay(g, n, what):
    try:
        vals = []
        for _ in range(n):
            out.zero_()
            g.replay()
            torch.cuda.synchronize()
            vals.append(int(out.item()))
        print(f"   {what}: {n} replays, value {vals[0]}, all equal {len(set(vals)) == 1}", flush=True)
        return True
    except Exception as ex:  # noqa: BLE001
        print(f"   {what}: {type(ex).__name__}: {str(ex).splitlines()[0]}", flush=True)
        return False


print(f"case {case}", flush=True)
if case == "eager":
    launch(0, SMALL)
    print("   rc", lib.smem_launch(torch.cuda.current_stream().cuda_stream, out.data_ptr(), BIG, SMALL, 152))
    torch.cuda.synchronize()
    sys.exit(0)
launch(BIG, BIG)
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    for _ in range(20):
        launch(BIG, BIG)
if case != "lower-upload":
    replay(g, 3, "as captured")
if case.startswith("lower"):
    for _ in range(3):
        launch(SMALL, SMALL)                                 # an eager call of fewer rows
    torch.cuda.synchronize()
ok = replay(g, 3, "after" + (" the limit was lowered" if case.startswith("lower") else ""))
if ok and case.endswith("trace"):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
        replay(g, 5, "traced")
    replay(g, 3, "after the trace")
