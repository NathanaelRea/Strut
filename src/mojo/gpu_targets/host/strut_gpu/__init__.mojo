"""Stand-in for Strut's GPU backend in CPU-only builds.

It has the same interface as `gpu_targets/device/strut_gpu` and never touches a
device, so CPU builds do not need the MAX GPU APIs.
"""

from solver.panel_update import PanelUpdate


@always_inline
def gpu_build_enabled() -> Bool:
    return False


def require_gpu_backend() raises:
    raise Error(
        "This Strut executable has no GPU target. Run uv sync --group gpu, then"
        " uv run python scripts/build_mojo_solver.py --gpu on a supported GPU host."
    )


struct GpuLdlt(Copyable, Movable):
    def __init__(
        out self,
        panels: List[Int],
        row_ptr: List[Int],
        rows: List[Int32],
        columns: List[Int],
        incoming_ptr: List[Int],
        incoming: List[PanelUpdate],
        input: List[UInt32],
        scatter: List[UInt32],
    ) raises:
        require_gpu_backend()

    def factorize(
        self, values: List[Float64], scale: List[Float64], mut result: List[Float64]
    ) raises -> Bool:
        require_gpu_backend()
        return False
