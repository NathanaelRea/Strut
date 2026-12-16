"""CPU-only stand-in for the device steel sweep."""
from strut_gpu import require_gpu_backend


struct SteelDevice(Movable):
    var output: List[Float64]

    def __init__(
        out self,
        count: Int,
        stride: Int,
        groups: List[Int32],
        params: List[Float64],
        geometry: List[Float64],
    ) raises:
        self.output = []
        require_gpu_backend()

    def trial(self, deformations: List[Float64]) raises:
        require_gpu_backend()

    def finish(self) raises:
        require_gpu_backend()

    def commit(mut self) raises:
        require_gpu_backend()
