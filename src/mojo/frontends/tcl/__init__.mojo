from .case_json_export import write_case_json
from .recorder_metadata import RecorderSource, write_recorder_metadata
from .files import FILE_ALIASES, FILE_COMMANDS, set_file_context
from engine_api.builder.recorders import register_recorder_group
from frontends.opensees.commands.parameters import handle as parameters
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
    Command,
    word,
    result,
    result_string,
    eval,
    register,
    create_interpreter,
)
from frontends.opensees.commands.model import handle as model
from frontends.opensees.commands.mass import handle as mass
from frontends.opensees.commands.nodes import handle as nodes
from frontends.opensees.commands.transforms import handle as transforms
from frontends.opensees.commands.constraints import handle as constraints
from frontends.opensees.commands.materials import handle as materials
from frontends.opensees.commands.nd_materials import handle as nd_materials
from frontends.opensees.commands.sections import handle as sections
from frontends.opensees.commands.elements import handle as elements
from frontends.opensees.commands.friction import handle as friction
from frontends.opensees.commands.patterns import handle as patterns
from frontends.opensees.commands.loads import handle as loads
from frontends.opensees.commands.analysis import handle as analysis
from frontends.opensees.commands.damping import handle as damping
from frontends.opensees.commands.recorders import handle as recorders
from frontends.opensees.commands.environment import handle as environment


struct TclState:
    var builder: CaseBuilder
    var reason: String
    var in_pattern: Bool
    var next_recorder_tag: Int
    var recorder_sources: List[RecorderSource]
    var capture_recorders: Bool

    def __init__(out self, capture_recorders: Bool):
        self.builder = CaseBuilder()
        self.reason = ""
        self.in_pattern = False
        self.next_recorder_tag = 0
        self.capture_recorders = capture_recorders
        self.recorder_sources = []


comptime Handler = def(mut CaseBuilder, mut Bool, Raw, String, Int, Words) thin raises


def callback[handler: Handler](context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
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
        handler(state[].builder, state[].in_pattern, interp, command, end, words)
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


def unsupported(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "strut_unsupported_io":
        raise Error("unsupported " + word(w, 2))
    if command == "strut_unsupported_file":
        raise Error("unsupported subcommand " + word(w, 1))
    raise Error("unsupported command")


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
        callback[unsupported],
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
    register_family(interp, context, callback[model], ["model", "getNDM", "wipe", "puts", "print"])
    register_family(interp, context, callback[mass], ["mass"])
    register_family(interp, context, callback[nodes], ["node"])
    register_family(interp, context, callback[transforms], ["geomTransf"])
    register_family(
        interp,
        context,
        callback[constraints],
        ["fix", "fixX", "fixY", "fixZ", "equalDOF", "rigidDiaphragm", "rigidLink"],
    )
    register_family(interp, context, callback[materials], ["uniaxialMaterial"])
    register_family(interp, context, callback[nd_materials], ["nDMaterial"])
    register_family(interp, context, callback[sections], ["section", "patch", "layer", "fiber"])
    register_family(
        interp,
        context,
        callback[elements],
        ["element", "beamIntegration", "block2D", "block3D", "damageModel"],
    )
    register_family(interp, context, callback[friction], ["frictionModel"])
    register_family(
        interp,
        context,
        callback[patterns],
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
    register_family(interp, context, callback[loads], ["load", "eleLoad", "sp"])
    register_family(
        interp,
        context,
        callback[analysis],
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
        callback[parameters],
        ["updateMaterialStage", "parameter", "updateParameter", "setParameter"],
    )
    register_family(interp, context, callback[damping], ["damping", "rayleigh", "region"])
    register_family(interp, context, callback[recorders], ["recorder", "record"])
    register_family(
        interp,
        context,
        callback[environment],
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
    register_family(interp, context, callback[unsupported], ["eleForce", "nodeAccel", "nodeVel"])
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
