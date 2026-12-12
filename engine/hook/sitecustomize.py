"""Loaded by every Python process of the vLLM container through PYTHONPATH (the image's own sitecustomize only
installs apport's exception hook, which this one keeps). K31_ENGINE=1 installs derpk31pro's MegaMoE hook."""
import os

try:
    import apport_python_hook
except ImportError:
    pass
else:
    apport_python_hook.install()

# K31_COREDUMP=1 (diagnostics): a GPU exception leaves a core dump without memory images (the kernel, its PCs) in /kl:
#   cuda-gdb -batch -ex "target cudacore FILE" -ex "info cuda kernels" -ex bt
if os.environ.get("K31_COREDUMP") == "1":
    os.environ.setdefault("CUDA_ENABLE_COREDUMP_ON_EXCEPTION", "1")
    os.environ.setdefault("CUDA_COREDUMP_FILE", "/kl/gpucore-%h-%p")
    os.environ.setdefault("CUDA_COREDUMP_GENERATION_FLAGS", "skip_nonrelocated_elf_images,skip_global_memory,"
                          "skip_shared_memory,skip_local_memory,skip_abort")

# K31_CUDA_QUEUES=n: the GPU's work queues of a process (CUDA_DEVICE_MAX_CONNECTIONS; CUDA's default 8 for launches, 4 + 4 for
# copies up and down). Streams that share a queue wait for each other's events (docs/residency-plan.md, "a burst of
# landings"). CUDA reads it when it starts
if os.environ.get("K31_CUDA_QUEUES"):
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", os.environ["K31_CUDA_QUEUES"])

if os.environ.get("K31_ENGINE") == "1":
    from k31_engine import hook as _k31_hook
    _k31_hook.install()
