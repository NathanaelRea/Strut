"""Lazy host bindings. Only release builds opt into the local GPU plugin."""
from std.ffi import OwnedDLHandle, RTLD, _Global
from std.os import abort, getenv
from std.sys.defines import get_defined_string
from gpu_plugin_api import (
    CHECK,
    PREPARE,
    ANALYZE,
    BEGIN,
    FINISH,
    CLOSE,
    Raw,
    Data,
    Result,
    Analysis,
    Factor,
)
from solver.panel_update import PanelUpdate
from solver.parallel import unsafe_untrack


@always_inline
def gpu_build_enabled() -> Bool:
    return get_defined_string["STRUT_GPU_PLUGIN", "0"]() == "1"


def _open() -> Optional[OwnedDLHandle]:
    var path = getenv("STRUT_GPU_LIBRARY")
    if path != "":
        try:
            return OwnedDLHandle(path, flags=RTLD.NOW | RTLD.LOCAL)
        except:
            pass
    return None


comptime _library = _Global[StorageType=Optional[OwnedDLHandle], name="StrutGpuV3", init_fn=_open]


def invoke(op: Int, mut result: Result) raises -> Bool:
    return invoke(op, result, Raw.unsafe_dangling())


def invoke[o: MutOrigin, //](op: Int, mut result: Result, args: Pointer[UInt8, o]) raises -> Bool:
    comptime if not gpu_build_enabled():
        raise Error(
            "This Strut executable has no GPU target. Run uv sync --group gpu, then"
            " uv run python scripts/build_mojo_solver.py --gpu on a supported GPU host."
        )
    else:
        ref lib = _library.get_or_create_ptr()[]
        if not lib:
            raise Error(
                "Cannot load the Strut GPU plugin. Install strut-fea[gpu] and use the strut"
                " launcher."
            )
        var status = lib.value().call["strut_gpu_v3", Int32](op, Pointer(to=result), args)
        if status < 0:
            raise Error(result.error)
        return status != 0


def require_gpu_backend() raises:
    var result = Result()
    _ = invoke(CHECK, result)


struct Session(Movable):
    var result: Result

    def __init__(out self):
        self.result = Result()

    def __deinit__(deinit self):
        if self.result.state:
            try:
                _ = invoke(CLOSE, self.result)
            except error:
                abort(String(error))

    def call(self, op: Int) raises -> Bool:
        return self.call(op, Raw.unsafe_dangling())

    def call[o: MutOrigin, //](self, op: Int, args: Pointer[UInt8, o]) raises -> Bool:
        var result = Result()
        result.state = self.result.state
        return invoke(op, result, args)


@fieldwise_init
struct Buffer(Movable):
    var data: Data

    def __getitem__(self, index: Int) -> Float64:
        return self.data[unsafe_offset=index]

    def unsafe_ptr(self) -> Data:
        return self.data


struct GpuStartup(Movable):
    var session: Optional[Session]
    var error: String

    def __init__(out self):
        self.session = None
        self.error = ""

    @staticmethod
    def prepare(raw: Raw, lane: Int):
        _ = lane
        ref startup = raw.unsafe_bitcast[GpuStartup]()[]
        startup.session = Session()
        try:
            _ = invoke(PREPARE, startup.session.value().result)
        except error:
            startup.error = String(error)


struct GpuLdlt(Movable):
    var session: Session
    var host: Buffer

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
        if startup.error != "":
            raise Error(startup.error)
        var session = startup.session.take() if startup.session else Session()
        var args = Analysis(
            count,
            value_count,
            unsafe_untrack(Pointer(to=starts)),
            unsafe_untrack(Pointer(to=order)),
            unsafe_untrack(Pointer(to=scale_row)),
            unsafe_untrack(Pointer(to=panels)),
            unsafe_untrack(Pointer(to=row_ptr)),
            unsafe_untrack(Pointer(to=rows)),
            unsafe_untrack(Pointer(to=columns)),
            unsafe_untrack(Pointer(to=incoming_ptr)),
            unsafe_untrack(Pointer(to=incoming)),
            unsafe_untrack(Pointer(to=input)),
            unsafe_untrack(Pointer(to=scatter)),
        )
        _ = invoke(ANALYZE, session.result, Pointer(to=args).unsafe_bitcast[UInt8]())
        self.host = Buffer(session.result.data)
        self.session = session^

    def begin(self, values: List[Float64], mut scale: List[Float64]) raises:
        var args = Factor(unsafe_untrack(Pointer(to=values)), unsafe_untrack(Pointer(to=scale)))
        _ = self.session.call(BEGIN, Pointer(to=args).unsafe_bitcast[UInt8]())

    def finish(self) raises -> Bool:
        return self.session.call(FINISH)
