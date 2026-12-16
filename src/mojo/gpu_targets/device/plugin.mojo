"""Entry point compiled locally from the GPU sources in the Strut wheel."""
from std.memory.alloc import unsafe_alloc
from gpu_plugin_api import (
    CHECK,
    PREPARE,
    ANALYZE,
    BEGIN,
    FINISH,
    STEEL,
    TRIAL,
    COLLECT,
    COMMIT,
    CLOSE,
    Analysis,
    Sweep,
    Factor,
    Result,
    Raw,
)
from strut_gpu import GpuStartup, GpuLdlt, require_gpu_backend
from strut_steel import SteelDevice


struct _State(Movable):
    var startup: GpuStartup
    var solver: Optional[GpuLdlt]
    var steel: Optional[SteelDevice]

    def __init__(out self):
        self.startup = GpuStartup()
        self.solver = None
        self.steel = None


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
    elif op == STEEL:
        ref s = args.unsafe_bitcast[Sweep]()[]
        state.steel = SteelDevice(s.count, s.stride, s.groups[], s.params[], s.geometry[])
        result.data = (
            state.steel.value().output.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        )
    elif op == TRIAL:
        state.steel.value().trial(
            args.unsafe_bitcast[Pointer[List[Float64], ImmUntrackedOrigin]]()[][]
        )
    elif op == COLLECT:
        state.steel.value().finish()
    elif op == COMMIT:
        state.steel.value().commit()
    else:
        raise Error("Unknown Strut GPU operation")
    return 1


@export
def strut_gpu_v1(op: Int, result: Pointer[Result, MutUntrackedOrigin], args: Raw) abi("C") -> Int32:
    try:
        return _dispatch(op, result[], args)
    except error:
        result[].error = String(error)
        return -1
