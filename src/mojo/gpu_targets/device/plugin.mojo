"""Entry point compiled locally from the GPU sources in the Strut wheel."""
from std.memory.alloc import unsafe_alloc
from gpu_plugin_api import (
    CHECK,
    PREPARE,
    ANALYZE,
    BEGIN,
    FINISH,
    FIBERS,
    TRIAL,
    COLLECT,
    COMMIT,
    REVERT,
    SHELLS,
    CLOSE,
    Analysis,
    Sweep,
    ShellSweep,
    Factor,
    Result,
    Raw,
)
from strut_gpu import GpuStartup, GpuLdlt, require_gpu_backend
from strut_fibers import FiberDevice
from strut_shells import ShellLayerDevice


struct _State(Movable):
    var startup: GpuStartup
    var solver: Optional[GpuLdlt]
    var fibers: Optional[FiberDevice]
    var shells: Optional[ShellLayerDevice]

    def __init__(out self):
        self.startup = GpuStartup()
        self.solver = None
        self.fibers = None
        self.shells = None


def _dispatch(op: Int, mut result: Result, args: Raw) raises -> Int32:
    if op == CHECK:
        require_gpu_backend()
        return 1
    if not result.state:
        var allocated = unsafe_alloc[_State](1)
        allocated.unsafe_write(_State())
        result.state = allocated.unsafe_bitcast[UInt8]()
    var owner = result.state.value().unsafe_bitcast[_State]()
    if op == CLOSE:
        owner.unsafe_deinit_pointee()
        owner.unsafe_free()
        result.state = None
        return 1
    ref state = owner[]
    if op == PREPARE:
        GpuStartup.prepare(
            Pointer(to=state.startup)
            .unsafe_bitcast[UInt8]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            0,
        )
    elif op == ANALYZE:
        ref a = args.unsafe_bitcast[Analysis]()[]
        state.solver = GpuLdlt(
            state.startup,
            a.count,
            a.value_count,
            a.starts[],
            a.order[],
            a.scale_row[],
            a.panels[],
            a.row_ptr[],
            a.rows[],
            a.columns[],
            a.incoming_ptr[],
            a.incoming[],
            a.input[],
            a.scatter[],
        )
        result.data = (
            state.solver.value().host.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        )
    elif op == BEGIN:
        ref f = args.unsafe_bitcast[Factor]()[]
        state.solver.value().begin(f.values[], f.scale[])
    elif op == FINISH:
        return Int32(state.solver.value().finish())
    elif op == FIBERS:
        ref s = args.unsafe_bitcast[Sweep]()[]
        state.fibers = FiberDevice(
            s.count, s.stride, s.groups[], s.params[], s.geometry[], s.family
        )
        result.data = (
            state.fibers.value().output.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        )
    elif op == SHELLS:
        ref s = args.unsafe_bitcast[ShellSweep]()[]
        state.shells = ShellLayerDevice(
            s.count, s.groups[], s.layer_counts[], s.concrete[], s.rebar[]
        )
        result.data = (
            state.shells.value().output.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        )
    # A session owns either a fiber device or a shell device.
    elif op == TRIAL:
        ref values = args.unsafe_bitcast[Pointer[List[Float64], ImmUntrackedOrigin]]()[][]
        if state.shells:
            state.shells.value().trial(values)
        else:
            state.fibers.value().trial(values)
    elif op == COLLECT:
        if state.shells:
            state.shells.value().finish()
        else:
            state.fibers.value().finish()
    elif op == COMMIT:
        if state.shells:
            state.shells.value().commit()
        else:
            state.fibers.value().commit()
    elif op == REVERT:
        if state.shells:
            state.shells.value().revert()
        else:
            state.fibers.value().revert()
    else:
        raise Error("Unknown Strut GPU operation")
    return 1


@export
def strut_gpu_v3(op: Int, result: Pointer[Result, MutUntrackedOrigin], args: Raw) abi("C") -> Int32:
    try:
        return _dispatch(op, result[], args)
    except error:
        result[].error = String(error)
        return -1
