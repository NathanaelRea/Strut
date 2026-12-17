from frontends.opensees.args import CommandArgs
from frontends.opensees.commands.log_file import write_diagnostic
from std.ffi import external_call
from std.os.path import dirname, realpath
from std.pathlib import Path
from std.sys.defines import get_defined_string

comptime Raw = Pointer[UInt8, MutUntrackedOrigin]
comptime Words = Pointer[Raw, MutUntrackedOrigin]
comptime Command = def(Raw, Raw, Int32, Words) thin -> Int32


def tcl_string(value: Raw) -> String:
    return String(
        unsafe_from_utf8=Span(unsafe_ptr=value, length=external_call["strlen", Int](value))
    )


def word(words: Words, index: Int) -> String:
    return tcl_string(external_call["Tcl_GetString", Raw](words[unsafe_offset=index]))


def result_string(interp: Raw) -> String:
    var obj = external_call["Tcl_GetObjResult", Raw](interp)
    return tcl_string(external_call["Tcl_GetString", Raw](obj))


def result(interp: Raw, var value: String):
    var bytes = value.as_c_string_span()
    var obj = external_call["Tcl_NewStringObj", Raw](bytes.ptr(), value.byte_length())
    external_call["Tcl_SetObjResult", NoneType](interp, obj)


def eval(interp: Raw, var script: String) -> Int32:
    var bytes = script.as_c_string_span()
    return external_call["Tcl_EvalEx", Int32](
        interp, bytes.ptr(), Int32(script.byte_length()), Int32(0)
    )


def register(interp: Raw, var name: String, handler: Command, context: Raw):
    var bytes = name.as_c_string_span()
    _ = external_call["Tcl_CreateObjCommand", Raw](interp, bytes.ptr(), handler, context, Int(0))


def create_interpreter() raises -> Raw:
    var executable = String("strut")
    if Path("/proc/self/exe").exists():
        executable = String(realpath(Path("/proc/self/exe")))
    var name = String("TCL_LIBRARY")
    if not external_call["getenv", Optional[Raw]](name.as_c_string_span().ptr()):
        var library = String(get_defined_string["STRUT_TCL_LIBRARY", ""]())
        var directory = dirname(executable)
        var bundled = Path(directory) / "lib" / "tcl9.0"
        if directory.endswith("/v4") and not (bundled / "init.tcl").is_file():
            bundled = Path(dirname(directory)) / "lib" / "tcl9.0"
        if (bundled / "init.tcl").is_file():
            library = String(bundled)
        if library != "":
            _ = external_call["setenv", Int32](
                name.as_c_string_span().ptr(), library.as_c_string_span().ptr(), Int32(0)
            )
    external_call["Tcl_FindExecutable", NoneType](executable.as_c_string_span().ptr())
    var interp = external_call["Tcl_CreateInterp", Raw]()
    var code = external_call["Tcl_Init", Int32](interp)
    if code == 0:
        # Preserve Tcl's extension loader before the structural load command is installed.
        # The released headless Tcl video command parses option pairs without opening a window.
        code = eval(
            interp,
            """
            rename ::load ::import
            interp alias {} ::load {} ::import
            proc ::video {args} {
                set count [llength $args]
                if {$count < 4} {
                    puts stderr {WARNING want - video -window windowTitle? -file fileName?}
                    return -code error {}
                }
                for {set i 0} {$i + 1 < $count} {incr i 2} {
                    set option [lindex $args $i]
                    if {$option ni {-window -file -image -offset}} {
                        puts stderr "WARNING unknown $option want - video -window windowTitle? -file fileName?"
                        return -code error {}
                    }
                }
            }
            """,
        )
    if code != 0:
        var message = result_string(interp)
        external_call["Tcl_DeleteInterp", NoneType](interp)
        raise Error(message)
    return interp


def integer(interp: Raw, words: Words, i: Int) raises -> Int:
    var value: Int32 = 0
    if (
        external_call["Tcl_GetIntFromObj", Int32](interp, words[unsafe_offset=i], Pointer(to=value))
        != 0
    ):
        raise Error(result_string(interp))
    return Int(value)


def number(interp: Raw, words: Words, i: Int) raises -> Float64:
    var value: Float64 = 0
    if (
        external_call["Tcl_GetDoubleFromObj", Int32](
            interp, words[unsafe_offset=i], Pointer(to=value)
        )
        != 0
    ):
        raise Error(result_string(interp))
    return value


def list_items(interp: Raw, words: Words, index: Int) raises -> Tuple[Int, Words]:
    var count: Int = 0
    var items = words
    if (
        external_call["Tcl_ListObjGetElements", Int32](
            interp, words[unsafe_offset=index], Pointer(to=count), Pointer(to=items)
        )
        != 0
    ):
        raise Error(result_string(interp))
    return (count, items)


@fieldwise_init
struct TclArgs(CommandArgs, ImplicitlyCopyable):
    var interp: Raw
    var words: Words
    var size: Int

    def count(self) -> Int:
        return self.size

    def word(self, i: Int) -> String:
        return word(self.words, i)

    def token(self, i: Int) -> String:
        return self.word(i)

    def integer(self, i: Int) raises -> Int:
        return integer(self.interp, self.words, i)

    def number(self, i: Int) raises -> Float64:
        return number(self.interp, self.words, i)

    def list(self, i: Int) raises -> Self:
        var (count, items) = list_items(self.interp, self.words, i)
        return Self(self.interp, items, count)

    def integer_token(self, i: Int) raises -> Int:
        return Int(self.word(i))

    def number_token(self, i: Int) raises -> Float64:
        return Float64(self.word(i))


def request_tcl_exit(args: TclArgs) -> Int:
    var code = 0
    if args.count() > 1:
        try:
            code = args.integer(1)
        except:
            try:
                write_diagnostic("WARNING: OpenSeesExit - failed to read return code\n")
            except:
                pass
    # TCL_CANCEL_UNWIND cancels through catch, try/finally and nested source calls.
    _ = external_call["Tcl_CancelEval", Int32](args.interp, Int(0), Int(0), Int32(0x100000))
    return code
