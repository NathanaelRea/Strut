from std.ffi import _Global, c_int, c_ssize_t, external_call
from std.sys._libc import FILE_ptr, fclose
from ..args import CommandArgs


struct _DiagnosticStream(Movable):
    var file: FILE_ptr
    var echo: Bool

    def __init__(out self):
        self.file = FILE_ptr()
        self.echo = True


def _new_stream() -> _DiagnosticStream:
    return _DiagnosticStream()


comptime _stream = _Global[
    StorageType=_DiagnosticStream, name="StrutTclLogFile", init_fn=_new_stream
]


def write_diagnostic(message: String) raises:
    var log = _stream.get_or_create_ptr()
    var bytes = message.as_bytes()
    if log[].echo:
        _ = external_call["write", c_ssize_t](
            c_int(2), bytes.unsafe_ptr().unsafe_bitcast[UInt8](), len(bytes)
        )
    if log[].file:
        _ = external_call["fwrite", UInt](bytes.unsafe_ptr(), UInt(1), UInt(len(bytes)), log[].file)
        _ = external_call["fflush", Int32](log[].file)


def configure_log[A: CommandArgs](args: A) raises -> Bool:
    if args.count() < 2:
        write_diagnostic("WARNING logFile fileName? - no filename supplied\n")
        return False
    var log = _stream.get_or_create_ptr()
    if log[].file:
        _ = fclose(log[].file)
    var path = args.word(1)
    var append = False
    log[].echo = True
    for i in range(2, args.count()):
        var flag = args.word(i)
        if flag == "-noEcho":
            log[].echo = False
        elif flag == "-append":
            append = True
    var mode = "a" if append else "w"
    log[].file = external_call["fopen", FILE_ptr](path.as_c_string_span(), mode.as_c_string_span())
    # The release checks badbit after open, so a nonexistent parent returns success.
    return True


def reset_tcl_log() raises:
    var log = _stream.get_or_create_ptr()
    if log[].file:
        _ = fclose(log[].file)
    log[].file = FILE_ptr()
    log[].echo = True
