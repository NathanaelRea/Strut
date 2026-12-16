"""Device-resident fiber histories behind the same plugin as sparse LDLT."""
from gpu_plugin_api import FIBERS, TRIAL, COLLECT, COMMIT, REVERT, Sweep
from solver.parallel import unsafe_untrack
from strut_gpu import Session, Buffer, invoke


struct FiberDevice(Movable):
    var session: Session
    var output: Buffer

    def __init__(
        out self,
        count: Int,
        stride: Int,
        groups: List[Int32],
        params: List[Float64],
        geometry: List[Float64],
        family: Int = 0,
    ) raises:
        var args = Sweep(
            count,
            stride,
            family,
            unsafe_untrack(Pointer(to=groups)),
            unsafe_untrack(Pointer(to=params)),
            unsafe_untrack(Pointer(to=geometry)),
        )
        var session = Session()
        _ = invoke(FIBERS, session.result, Pointer(to=args).unsafe_bitcast[UInt8]())
        self.output = Buffer(session.result.data)
        self.session = session^

    def trial(self, deformations: List[Float64]) raises:
        var values = unsafe_untrack(Pointer(to=deformations))
        _ = self.session.call(TRIAL, Pointer(to=values).unsafe_bitcast[UInt8]())

    def finish(self) raises:
        _ = self.session.call(COLLECT)

    def commit(mut self) raises:
        _ = self.session.call(COMMIT)

    def revert(mut self) raises:
        _ = self.session.call(REVERT)
