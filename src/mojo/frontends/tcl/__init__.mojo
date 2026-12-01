from frontends.opensees.dispatch import dispatch_builder
from frontends.opensees.state import CommandState
from .host import TclHost
from .fiber_body import handle_fiber_body_command
from .reply import render_reply
from .case_json_export import write_case_json
from .recorder_metadata import RecorderSource, write_recorder_metadata
from .files import FILE_ALIASES, FILE_COMMANDS, set_file_context
from engine_api.builder.recorders import register_recorder_group
from std.ffi import external_call
from std.os.path import realpath
from solver.run_case.input_types import CaseInput
from engine_api.case_builder import CaseBuilder
from engine_api.builder.analysis import finish_static_analysis
from engine_api.builder.modal import append_final_modal_stage
from engine_api.builder.model import finish
from .arguments import (
    Raw,
    Words,
    TclArgs,
    Command,
    word,
    result,
    result_string,
    eval,
    register,
    create_interpreter,
)


struct TclState:
    var builder: CaseBuilder
    var reason: String
    var commands: CommandState
    var next_recorder_tag: Int
    var recorder_sources: List[RecorderSource]
    var capture_recorders: Bool

    def __init__(out self, capture_recorders: Bool):
        self.builder = CaseBuilder()
        self.reason = ""
        self.commands = CommandState(scoped_patterns=True)
        self.next_recorder_tag = 0
        self.capture_recorders = capture_recorders
        self.recorder_sources = []


def callback[registered_as: String](context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var state = context.unsafe_bitcast[TclState]()
    var command = word(words, 0)
    if command == "::strut_begin_pattern" or command == "strut_begin_pattern":
        command = "pattern"
    elif command == "::strut_end_pattern" or command == "strut_end_pattern":
        command = "::strut_end_pattern"
    elif command.startswith("::"):
        var unqualified = String(command[byte=2:])
        command = unqualified^
    try:
        var end = Int(count)
        for i in range(1, end):
            if word(words, i).startswith("#"):
                end = i
                break
        if registered_as == "pattern" and command == "::strut_end_pattern":
            state[].commands.end_pattern(state[].builder)
            return 0
        var args = TclArgs(interp, words, end)
        if registered_as == "section" and command != "section":
            handle_fiber_body_command(args, command)
            return 0
        var reply = dispatch_builder(
            state[].builder, state[].commands, command, args, TclHost(args), registered_as
        )
        render_reply(
            interp,
            reply,
            "%g" if command == "nodeBounds" and len(state[].builder.nodes) == 0 else "",
        )
        if (
            command == "recorder"
            and end > 1
            and word(words, 1) not in ["display", "plot", "plotDifferent"]
        ):
            if state[].capture_recorders:
                var path = String()
                var include_time = False
                for i in range(2, end - 1):
                    var flag = word(words, i)
                    if flag in ["-file", "-xml"]:
                        path = word(words, i + 1)
                    elif flag in ["-time", "-load"]:
                        include_time = True
                state[].recorder_sources.append(RecorderSource(path^, include_time))
            register_recorder_group(state[].builder, state[].next_recorder_tag)
            result(interp, String(state[].next_recorder_tag))
            state[].next_recorder_tag += 1
        return 0
    except error:
        var label = "file" if command == "strut_unsupported_file" else command
        if command in ["strut_unsupported_io", "strut_unsupported_query"]:
            label = word(words, 1)
        var message = label + ": " + String(error)
        if String(error).startswith("unsupported ") and state[].reason == "":
            state[].reason = message
        result(interp, message)
        return 1


def register_family(interp: Raw, context: Raw, callback: Command, names: List[String]):
    for name in names:
        register(interp, name, callback, context)


def unsupported(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var state = context.unsafe_bitcast[TclState]()
    var command = word(words, 0)
    if command.startswith("::"):
        var unqualified = String(command[byte=2:])
        command = unqualified^
    var message = "unsupported command"
    if command == "strut_unsupported_io":
        message = "unsupported " + word(words, 2)
    elif command == "strut_unsupported_file":
        message = "unsupported subcommand " + word(words, 1)
    var label = "file" if command == "strut_unsupported_file" else command
    if command in ["strut_unsupported_io", "strut_unsupported_query"]:
        label = word(words, 1)
    message = label + ": " + message
    if state[].reason == "":
        state[].reason = message
    result(interp, message)
    return 1


def load_tcl_case(
    input_path: String, compute_only: Bool, recorder_path: String = "", case_json_path: String = ""
) raises -> CaseInput:
    var path = realpath(input_path)
    var state = TclState(recorder_path != "" or case_json_path != "")
    var interp = create_interpreter()
    var alias_code = eval(interp, FILE_ALIASES)
    if alias_code != 0:
        var message = result_string(interp)
        external_call["Tcl_DeleteInterp", NoneType](interp)
        raise Error(message)
    set_file_context(interp, path)
    var context = Raw(unsafe_from_address=Int(Pointer(to=state)))
    # Register placeholder commands before the native handlers override them.
    register_family(
        interp,
        context,
        unsupported,
        [
            "::strut_unsupported_file",
            "::strut_unsupported_io",
            "::strut_unsupported_query",
            "InitialStateAnalysis",
            "algorithm",
            "analysis",
            "analyze",
            "block2D",
            "block3D",
            "close",
            "constraints",
            "damageModel",
            "damping",
            "display",
            "eigen",
            "eleLoad",
            "element",
            "equalDOF",
            "exec",
            "exit",
            "fiber",
            "fill",
            "fix",
            "fixX",
            "fixY",
            "fixZ",
            "frictionModel",
            "geomTransf",
            "getNDM",
            "getNodeTags",
            "getTime",
            "groundMotion",
            "imposedMotion",
            "imposedSupportMotion",
            "initialize",
            "integrator",
            "interp",
            "layer",
            "load",
            "loadConst",
            "loadTk",
            "mass",
            "modalDamping",
            "model",
            "nDMaterial",
            "node",
            "nodeBounds",
            "nodeDisp",
            "nodeEigenvector",
            "nodeReaction",
            "numberer",
            "open",
            "package",
            "parameter",
            "patch",
            "pattern",
            "plane",
            "port",
            "print",
            "projection",
            "prp",
            "pset",
            "puts",
            "rayleigh",
            "reactions",
            "read",
            "record",
            "region",
            "remove",
            "rigidDiaphragm",
            "rigidLink",
            "section",
            "setParameter",
            "setTime",
            "socket",
            "sp",
            "system",
            "test",
            "timeSeries",
            "uniaxialMaterial",
            "updateMaterialStage",
            "updateParameter",
            "viewWindow",
            "vpn",
            "vrp",
            "vup",
            "wipe",
            "wipeAnalysis",
        ],
    )
    register_family(
        interp, context, callback["model"], ["model", "getNDM", "wipe", "puts", "print"]
    )
    register_family(interp, context, callback["mass"], ["mass"])
    register_family(interp, context, callback["node"], ["node"])
    register_family(interp, context, callback["geomTransf"], ["geomTransf"])
    register_family(
        interp,
        context,
        callback["fix"],
        ["fix", "fixX", "fixY", "fixZ", "equalDOF", "rigidDiaphragm", "rigidLink"],
    )
    register_family(interp, context, callback["uniaxialMaterial"], ["uniaxialMaterial"])
    register_family(interp, context, callback["nDMaterial"], ["nDMaterial"])
    register_family(interp, context, callback["section"], ["section", "patch", "layer", "fiber"])
    register_family(
        interp,
        context,
        callback["element"],
        ["element", "beamIntegration", "block2D", "block3D", "damageModel"],
    )
    register_family(interp, context, callback["frictionModel"], ["frictionModel"])
    register_family(
        interp,
        context,
        callback["pattern"],
        [
            "::strut_begin_pattern",
            "::strut_end_pattern",
            "timeSeries",
            "remove",
            "groundMotion",
            "imposedMotion",
            "imposedSupportMotion",
        ],
    )
    register_family(interp, context, callback["load"], ["load", "eleLoad", "sp"])
    register_family(
        interp,
        context,
        callback["system"],
        [
            "system",
            "numberer",
            "constraints",
            "algorithm",
            "analysis",
            "test",
            "integrator",
            "analyze",
            "wipeAnalysis",
            "setTime",
            "loadConst",
            "nodeDisp",
            "eigen",
            "modalDamping",
            "InitialStateAnalysis",
            "initialize",
        ],
    )
    register_family(
        interp,
        context,
        callback["updateMaterialStage"],
        ["updateMaterialStage", "parameter", "updateParameter", "setParameter"],
    )
    register_family(interp, context, callback["damping"], ["damping", "rayleigh", "region"])
    register_family(interp, context, callback["recorder"], ["recorder", "record"])
    register_family(
        interp,
        context,
        callback["getTime"],
        [
            "getTime",
            "getNodeTags",
            "nodeBounds",
            "exit",
            "display",
            "fill",
            "plane",
            "port",
            "projection",
            "prp",
            "viewWindow",
            "vpn",
            "vrp",
            "vup",
            "reactions",
            "nodeCoord",
            "getEleTags",
            "printModel",
            "logFile",
            "database",
        ],
    )
    register_family(interp, context, unsupported, ["eleForce", "nodeAccel", "nodeVel"])
    var setup = """
        proc unknown {name args} {
            if {$name in {eleResponse ::eleResponse}} {
                return [::strut_unsupported_query eleResponse]
            }
            return -code error [format {invalid command name "%s"} $name]
        }
        proc pattern {kind args} {
            if {$kind in {MultipleSupport MultiSupport}} {
                if {[llength $args] != 2} {
                    return -code error "pattern $kind expects tag body"
                }
                lassign $args tag body
                ::strut_begin_pattern $kind $tag
            } elseif {$kind eq "Plain"} {
                if {[llength $args] != 3} {
                    return [::strut_begin_pattern $kind {*}$args]
                }
                lassign $args tag series body
                ::strut_begin_pattern $kind $tag $series
            } else {
                return [::strut_begin_pattern $kind {*}$args]
            }
            try {
                uplevel 1 $body
            } finally {
                ::strut_end_pattern
            }
            return {}
        }
        proc pset {args} {
            tailcall set {*}$args
        }
        rename source ::strut_source
        rename file ::strut_file
        proc file {subcommand args} {
            if {$subcommand eq "mkdir"} {
                if {[llength $args] != 1} {
                    return -code error "file mkdir expects one path"
                }
                set base [::strut_file dirname [info script]]
                set target [::strut_file normalize [::strut_file join $base [lindex $args 0]]]
                set base [::strut_file normalize $base]
                set targetParts [::strut_file split $target]
                set baseParts [::strut_file split $base]
                if {[lrange $targetParts 0 [expr {[llength $baseParts] - 1}]] ne $baseParts} {
                    return [::strut_unsupported_file "mkdir outside the source directory"]
                }
                return [::strut_file mkdir $target]
            }
            if {$subcommand ni {dirname tail join exists isfile isdirectory extension rootname normalize split pathtype readable}} {
                return [::strut_unsupported_file $subcommand]
            }
            tailcall ::strut_file $subcommand {*}$args
        }
        proc source {path} {
            set caller [info script]
            if {$caller ne ""} {
                set path [file join [file dirname $caller] $path]
            }
            try {
                uplevel 1 [list ::strut_source -encoding utf-8 $path]
            } on error {message options} {
                if {[string match {*invalid or incomplete multibyte or wide character} $message]} {
                    return [uplevel 1 [list ::strut_source -encoding iso8859-1 $path]]
                }
                return -options $options $message
            }
        }
    """
    var code = eval(interp, setup + FILE_COMMANDS)
    if code == 0:
        var bytes = path.as_c_string_span()
        code = external_call["Tcl_EvalFile", Int32](interp, bytes.ptr())
    var message = result_string(interp)
    external_call["Tcl_DeleteInterp", NoneType](interp)
    if state.reason != "":
        raise Error("unsupported: " + state.reason)
    if code != 0:
        raise Error(message)
    if state.builder.dimension == 0:
        raise Error("model was never defined")
    append_final_modal_stage(state.builder)
    if len(state.builder.input.stages) == 0:
        raise Error("no analysis stages were produced")
    try:
        finish_static_analysis(state.builder)
        var input = finish(state.builder, compute_only)
        if recorder_path != "":
            write_recorder_metadata(
                recorder_path,
                input,
                state.recorder_sources,
                state.builder.analysis_state.recorder_tags,
            )
        if case_json_path != "":
            write_case_json(
                case_json_path,
                input,
                state.recorder_sources,
                state.builder.analysis_state.recorder_tags,
            )
        return input^
    except error:
        raise Error("finish: " + String(error))


def check_tcl() raises:
    external_call["Tcl_DeleteInterp", NoneType](create_interpreter())
