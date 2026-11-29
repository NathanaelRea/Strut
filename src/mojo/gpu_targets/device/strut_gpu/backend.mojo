"""Build and runtime capability checks for the GPU factorization."""

from max.gpu.host import DeviceContext
from std.sys.info import has_accelerator


@always_inline
def gpu_build_enabled() -> Bool:
    return has_accelerator()


def require_gpu_backend() raises:
    comptime if gpu_build_enabled():
        if DeviceContext.number_of_devices() == 0:
            raise Error("No compatible GPU devices are visible to this Strut build.")
    else:
        raise Error(
            "This Strut executable was built for GPUs, but Mojo detected no GPU target."
            " Rebuild on a host with a supported GPU."
        )
