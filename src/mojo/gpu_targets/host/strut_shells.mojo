"""Device-resident layered shell histories behind the same plugin as sparse LDLT."""
from gpu_plugin_api import SHELLS, TRIAL, COLLECT, COMMIT, REVERT, ShellSweep
from solver.parallel import unsafe_untrack
from strut_gpu import Session, Buffer, invoke

# These match `gpu_targets/device/strut_shells.mojo`, which documents the layouts.
comptime SHELL_STRAINS = 6
comptime SHELL_TERMS = 33
comptime CONCRETE_INPUT_FIELDS = 13
comptime REBAR_INPUT_FIELDS = 14


struct ShellLayerDevice(Movable):
    var session: Session
    var output: Buffer

    def __init__(
        out self,
        count: Int,
        groups: List[Int32],
        layer_counts: List[Int32],
        concrete: List[Float64],
        rebar: List[Float64],
    ) raises:
        var args = ShellSweep(
            count,
            unsafe_untrack(Pointer(to=groups)),
            unsafe_untrack(Pointer(to=layer_counts)),
            unsafe_untrack(Pointer(to=concrete)),
            unsafe_untrack(Pointer(to=rebar)),
        )
        var session = Session()
        _ = invoke(SHELLS, session.result, Pointer(to=args).unsafe_bitcast[UInt8]())
        self.output = Buffer(session.result.data)
        self.session = session^

    def trial(self, inputs: List[Float64]) raises:
        """Queue a trial of six strains per point. `inputs` must outlive `finish`."""
        var values = unsafe_untrack(Pointer(to=inputs))
        _ = self.session.call(TRIAL, Pointer(to=values).unsafe_bitcast[UInt8]())

    def finish(self) raises:
        _ = self.session.call(COLLECT)

    def commit(mut self) raises:
        _ = self.session.call(COMMIT)

    def revert(mut self) raises:
        _ = self.session.call(REVERT)

    def time_phases(self, inputs: List[Float64]) raises -> Tuple[Int, Int, Int]:
        raise Error("Shell phase timings require a direct device build")
