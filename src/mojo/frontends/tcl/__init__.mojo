from std.ffi import external_call
from std.os import getenv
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
    var library = get_defined_string["STRUT_TCL_LIBRARY", ""]()
    if getenv("TCL_LIBRARY") == "" and library != "":
        var name = String("TCL_LIBRARY")
        var path = String(library)
        _ = external_call["setenv", Int32](
            name.as_c_string_span().ptr(), path.as_c_string_span().ptr(), Int32(0)
        )
    var executable = String("strut")
    external_call["Tcl_FindExecutable", NoneType](executable.as_c_string_span().ptr())
    var interp = external_call["Tcl_CreateInterp", Raw]()
    if external_call["Tcl_Init", Int32](interp) != 0:
        var message = result_string(interp)
        external_call["Tcl_DeleteInterp", NoneType](interp)
        raise Error(message)
    return interp


from std.os.path import realpath
from solver.run_case.input_types import CaseInput
from engine_api.case_builder import CaseBuilder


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


def require(supported: Bool) raises:
    if not supported:
        raise Error("unsupported arguments or command order")


def dispatch(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "puts":
        require(n == 2 or (n == 3 and (word(w, 1) == "stdout" or word(w, 1) == "stderr")))
    elif command == "wipe":
        require(n == 1 and s.dimension == 0)
    elif command == "model":
        require(n == 6 and s.dimension == 0)
        require(
            word(w, 1).lower() in ["basic", "basicbuilder"]
            and word(w, 2) == "-ndm"
            and word(w, 4) == "-ndf"
        )
        require(integer(interp, w, 3) == 2 and integer(interp, w, 5) == 2)
        s.dimension = 2
    elif command == "node":
        require(n == 4)
        s.add_node(integer(interp, w, 1), number(interp, w, 2), number(interp, w, 3))
    elif command == "fix":
        require(n == 4)
        s.fix_node(integer(interp, w, 1), integer(interp, w, 2), integer(interp, w, 3))
    elif command == "uniaxialMaterial":
        require(n >= 4)
        var kind = word(w, 1)
        var tag = integer(interp, w, 2)
        var modulus = number(interp, w, 3)
        if kind == "Elastic":
            require(n == 4)
            s.add_elastic_material(tag, modulus)
        else:
            require(kind == "ElasticPP" and 5 <= n <= 7)
            var positive = number(interp, w, 4)
            var negative = number(interp, w, 5) if n >= 6 else -positive
            var offset = number(interp, w, 6) if n == 7 else 0.0
            s.add_elastic_pp_material(tag, modulus, positive, negative, offset)
    elif command == "element":
        require(n == 7 and word(w, 1).lower() == "truss")
        s.add_truss(
            integer(interp, w, 2),
            integer(interp, w, 3),
            integer(interp, w, 4),
            number(interp, w, 5),
            integer(interp, w, 6),
        )
    elif command == "timeSeries":
        require(n == 3 and word(w, 1) == "Linear")
        s.add_linear_series(integer(interp, w, 2))
    elif command == "pattern":
        require(n == 4 and word(w, 1) == "Plain")
        var tag = integer(interp, w, 2)
        var series = tag
        if word(w, 3) == "Linear":
            s.add_linear_series(tag)
        else:
            series = integer(interp, w, 3)
        s.add_plain_pattern(tag, series)
        in_pattern = True
    elif command == "::strut_end_pattern":
        in_pattern = False
    elif command == "load":
        require(n == 4 and in_pattern)
        var tag = integer(interp, w, 1)
        for i in range(2):
            s.add_load(tag, i + 1, number(interp, w, 2 + i))
    elif command == "system":
        require(n == 2 and word(w, 1) in ["BandSPD", "ProfileSPD"] and s.steps == 0)
        s.system = word(w, 1)
    elif command == "numberer":
        require(n == 2 and word(w, 1) in ["RCM", "Plain"] and s.steps == 0)
        s.numberer = word(w, 1)
    elif command == "constraints":
        require(n == 2 and word(w, 1) == "Plain" and s.steps == 0)
    elif command == "algorithm":
        require(n == 2 and word(w, 1) in ["Linear", "Newton"] and s.steps == 0)
    elif command == "analysis":
        require(n == 2 and word(w, 1) == "Static" and s.steps == 0)
        s.static_analysis = True
    elif command == "test":
        require((n == 3 or n == 4) and word(w, 1) == "NormUnbalance" and s.steps == 0)
        s.tolerance = number(interp, w, 2)
        s.max_iterations = integer(interp, w, 3) if n == 4 else 25
        require(s.max_iterations > 0 and s.tolerance != 0.0)
    elif command == "integrator":
        require(n == 3 and word(w, 1) == "LoadControl" and s.steps == 0)
        s.step = number(interp, w, 2)
    elif command == "analyze":
        require(n == 2)
        s.analyze(integer(interp, w, 1))
        result(interp, "0")
    elif command == "nodeDisp":
        require(n == 2 and s.steps > 0)
        _ = integer(interp, w, 1)
        result(interp, "0.0 0.0")
    elif command == "recorder":
        recorder(s, interp, n, w)
    elif command == "print":
        # Batch conversion records print commands as metadata. The solver ignores it.
        pass
    else:
        raise Error("unsupported command")


struct TclState:
    var builder: CaseBuilder
    var reason: String
    var in_pattern: Bool
    var next_recorder_tag: Int

    def __init__(out self):
        self.builder = CaseBuilder()
        self.reason = ""
        self.in_pattern = False
        self.next_recorder_tag = 0


def callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var state = context.unsafe_bitcast[TclState]()
    var command = word(words, 0)
    if command == "::strut_begin_pattern":
        command = "pattern"
    if (command == "::unknown" or command == "unknown") and count > 1:
        command = word(words, 1)
    try:
        dispatch(state[].builder, state[].in_pattern, interp, command, Int(count), words)
        if command == "recorder":
            result(interp, String(state[].next_recorder_tag))
            state[].next_recorder_tag += 1
        return 0
    except error:
        var message = command + ": " + String(error)
        if state[].reason == "":
            state[].reason = message
        result(interp, message)
        return 1


def recorder(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    require(n >= 7 and s.steps == 0)
    var i = 2
    if word(w, i) == "-precision":
        _ = integer(interp, w, i + 1)
        i += 2
    require(i + 4 < n and word(w, i) == "-file")
    var path = word(w, i + 1)
    require(path.endswith(".out") and "/" not in path and "\\" not in path)
    var output = String(StringSlice(unsafe_from_utf8=path.as_bytes()[: path.byte_length() - 4]))
    i += 2
    if word(w, i) in ["-time", "-load"]:
        i += 1
    require(i + 2 < n)
    if word(w, 1) == "Node":
        require(word(w, i) in ["-node", "-nodes"] and word(w, n - 1) == "disp")
        i += 1
        var nodes = List[Int]()
        while i < n - 1 and word(w, i) != "-dof":
            nodes.append(integer(interp, w, i))
            i += 1
        require(len(nodes) > 0 and i + 1 < n - 1)
        var dofs = List[Int]()
        for j in range(i + 1, n - 1):
            dofs.append(integer(interp, w, j))
        s.add_node_recorder(output, nodes, dofs)
    else:
        require(word(w, 1) == "Element" and word(w, i) == "-ele")
        if word(w, n - 1) == "basicForces":
            # The Python batch converter omits this uncompared truss response.
            return
        require(word(w, n - 1) in ["forces", "force"])
        for j in range(i + 1, n - 1):
            s.add_element_force_recorder(output, integer(interp, w, j))


def load_tcl_case(input_path: String, compute_only: Bool) raises -> CaseInput:
    var path = realpath(input_path)
    var state = TclState()
    var interp = create_interpreter()
    var context = Raw(unsafe_from_address=Int(Pointer(to=state)))
    for name in [
        "model",
        "node",
        "fix",
        "uniaxialMaterial",
        "element",
        "timeSeries",
        "::strut_begin_pattern",
        "::strut_end_pattern",
        "load",
        "system",
        "numberer",
        "constraints",
        "algorithm",
        "analysis",
        "integrator",
        "test",
        "analyze",
        "recorder",
        "nodeDisp",
        "print",
        "wipe",
        "puts",
        "unknown",
        "exit",
        "open",
        "exec",
        "socket",
        "loadTk",
        "package",
        "interp",
    ]:
        register(interp, name, callback, context)
    var setup = """
        proc pattern {kind tag series body} {
            ::strut_begin_pattern $kind $tag $series
            try {
                uplevel 1 $body
            } finally {
                ::strut_end_pattern
            }
            return {}
        }
        rename source ::strut_source
        rename file ::strut_file
        proc file {subcommand args} {
            if {$subcommand ni {dirname tail join exists isfile isdirectory extension rootname normalize split pathtype readable}} {
                return [unknown "file $subcommand"]
            }
            tailcall ::strut_file $subcommand {*}$args
        }
        proc source {path} {
            set caller [info script]
            if {$caller ne ""} {
                set path [file join [file dirname $caller] $path]
            }
            tailcall ::strut_source $path
        }
    """
    var code = eval(interp, setup)
    if code == 0:
        var bytes = path.as_c_string_span()
        code = external_call["Tcl_EvalFile", Int32](interp, bytes.ptr())
    var message = result_string(interp)
    external_call["Tcl_DeleteInterp", NoneType](interp)
    if state.reason != "":
        raise Error(state.reason)
    if code != 0:
        raise Error(message)
    return state.builder.finish(compute_only)


def check_tcl() raises:
    external_call["Tcl_DeleteInterp", NoneType](create_interpreter())
