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


struct GpuStartup(Movable):
    @staticmethod
    def prepare(raw: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
        _ = raw
        _ = lane

    def __init__(out self):
        pass


struct GpuLdlt(Movable):
    var host: List[Float64]

    def __init__(
        out self,
        mut startup: GpuStartup,
        count: Int,
        value_count: Int,
        starts: List[Int],
        order: List[Int],
        scale_row: List[Int32],
        panels: List[Int],
        row_ptr: List[Int],
        rows: List[Int32],
        columns: List[Int],
        incoming_ptr: List[Int],
        incoming: List[PanelUpdate],
        input: List[UInt32],
        scatter: List[UInt32],
    ) raises:
        self.host = []
        require_gpu_backend()

    def begin(self, values: List[Float64], mut scale: List[Float64]) raises:
        require_gpu_backend()

    def finish(self) raises -> Bool:
        require_gpu_backend()
        return False
