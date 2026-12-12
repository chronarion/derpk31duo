"""The simulation's platform (duo/sim): vLLM's CUDA platform with a made-up GPU, so vLLM's configuration is what it is
on the real one. Nothing runs on it: the executor (simexec.py) stands in for the GPU."""
import os


def plugin():
    return "k31sim.plat.SimPlatform" if os.environ.get("K31_SIM") == "1" else None


if os.environ.get("K31_SIM") == "1":
    from vllm.platforms.cuda import NonNvmlCudaPlatform
    from vllm.platforms.interface import DeviceCapability

    class SimPlatform(NonNvmlCudaPlatform):
        @classmethod
        def get_device_capability(cls, device_id: int = 0):
            return DeviceCapability(major=10, minor=3)

        @classmethod
        def has_device_capability(cls, capability, device_id: int = 0) -> bool:
            cap = capability if isinstance(capability, tuple) else (capability // 10, capability % 10)
            return (10, 3) >= tuple(cap)

        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return "NVIDIA GB300 (simulated)"

        @classmethod
        def get_device_total_memory(cls, device_id: int = 0) -> int:
            return 252 << 30

        @classmethod
        def get_device_uuid(cls, device_id: int = 0) -> str:
            return "GPU-simulated"

        @classmethod
        def device_count(cls) -> int:
            return 1

        @classmethod
        def is_integrated_gpu(cls, device_id: int = 0) -> bool:
            return False

        @classmethod
        def is_pin_memory_available(cls) -> bool:
            return False

        @classmethod
        def is_arch_support_pdl(cls) -> bool:
            return True

        @classmethod
        def check_if_supports_dtype(cls, dtype):
            return None

        @classmethod
        def get_cuda_runtime_major(cls) -> int:
            return 13

        @classmethod
        def import_kernels(cls) -> None:
            return None
