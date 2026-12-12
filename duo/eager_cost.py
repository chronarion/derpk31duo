"""What loading every kernel at start (CUDA_MODULE_LOADING=EAGER, k31.sh's default for K31_LS engines) costs the
serving image's libraries against loading each kernel at its first launch (LAZY, CUDA's default): run once per mode.
It imports torch, creates the context, imports vLLM's compiled libraries, FlashInfer and DeepGEMM, runs one cuBLAS matmul,
and prints the seconds to the context and to the end, and the GPU's memory in use (no other process on the GPU).
   CUDA_MODULE_LOADING=EAGER python3 -I eager_cost.py      (then LAZY)"""
import ctypes
import os
import time

t0 = time.time()
import torch  # noqa: E402

free0, total = torch.cuda.mem_get_info()                  # the context (EAGER: torch's kernels load here)
t1 = time.time()
notes = []
for name in ("vllm._C_stable_libtorch", "vllm._moe_C_stable_libtorch", "vllm._flashmla_C", "vllm._deepselect_C",
             "vllm._flashkda_C", "flashinfer", "deep_gemm"):           # (the image's compiled libraries)
    try:
        __import__(name)
    except Exception as ex:  # noqa: BLE001
        notes.append(f"{name}: {type(ex).__name__}")
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
float((a @ a).float().sum())                              # cuBLAS (EAGER: its kernels load with the library)
torch.cuda.synchronize()
free1, _ = torch.cuda.mem_get_info()
t2 = time.time()
m = ctypes.c_int(0)
rc = ctypes.CDLL("libcuda.so.1").cuModuleGetLoadingMode(ctypes.byref(m))
mode = {1: "EAGER", 2: "LAZY"}.get(m.value, "?") if rc == 0 else f"? ({rc})"
print(f"{os.environ.get('CUDA_MODULE_LOADING', '(unset)')} (CUDA reports {mode}): torch and the context "
      f"{t1 - t0:.1f} s, the libraries and a matmul {t2 - t1:.1f} s more; GPU memory in use "
      f"{(total - free0) / 2**30:.2f} GiB after the context, {(total - free1) / 2**30:.2f} GiB at the end"
      + (f" ({'; '.join(notes)})" if notes else ""), flush=True)
print(f"RESULT {mode} total_s={t2 - t0:.1f} mem_end_gib={(total - free1) / 2**30:.3f}", flush=True)
