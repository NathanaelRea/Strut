"""Device-resident steel histories behind the same plugin as sparse LDLT."""
from gpu_plugin_api import STEEL, TRIAL, COLLECT, COMMIT, Sweep
from solver.parallel import unsafe_untrack
from strut_gpu import Session, Buffer, invoke


struct SteelDevice(Movable):
    var session: Session
    var output: Buffer

    def __init__(
        out self,
        count: Int,
        stride: Int,
        groups: List[Int32],
        params: List[Float64],
        geometry: List[Float64],
    ) raises:
        var args = Sweep(
            count,
            stride,
            unsafe_untrack(Pointer(to=groups)),
            unsafe_untrack(Pointer(to=params)),
            unsafe_untrack(Pointer(to=geometry)),
        )
        var session = Session()
        _ = invoke(STEEL, session.result, Pointer(to=args).unsafe_bitcast[UInt8]())
        self.output = Buffer(session.result.data)
        self.session = session^

    def trial(self, deformations: List[Float64]) raises:
        var values = unsafe_untrack(Pointer(to=deformations))
        _ = self.session.call(TRIAL, Pointer(to=values).unsafe_bitcast[UInt8]())

    def finish(self) raises:
        _ = self.session.call(COLLECT)

    def commit(mut self) raises:
        _ = self.session.call(COMMIT)
