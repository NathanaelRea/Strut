from frontends.opensees.commands.log_file import configure_log, reset_tcl_log, write_diagnostic
from frontends.opensees.args import expect
from .files import LOG_PUTS
from frontends.opensees.dispatch import dispatch_builder
from frontends.opensees.state import CommandState
from frontends.opensees.commands.process_timer import tcl_timer_command
from .runtime import TclRuntime, is_serial_command
from .reliability import TclReliability
from .host import TclHost
from .model_print import print_tcl_model
from frontends.opensees.session import OpenSeesSession
from frontends.opensees.commands.model_print import ModelMetadata
from frontends.opensees.commands.class_types import register_object_class
from strut_io import CaseSourceInfo
from .fiber_body import handle_fiber_body_command
from .reply import set_default_units, render_load_data, render_reply, render_tester_result
from .case_json_export import write_case_json
from .recorder_metadata import RecorderSource, write_recorder_metadata
from frontends.opensees.commands.model import handle as model_command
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
    request_tcl_exit,
    tcl_string,
)


struct TclState:
    var runtime: TclRuntime
    var builder: CaseBuilder
    var reason: String
    var exit_code: Optional[Int]
    var commands: CommandState
    var reliability: TclReliability
    var next_recorder_tag: Int
    var recorder_sources: List[RecorderSource]
    var automatic: Bool
    var capture_recorders: Bool
    var evaluated_in_interpreter: Bool
    var model_metadata: ModelMetadata
    var object_classes: Dict[Tuple[String, Int], String]

    def __init__(out self, capture_recorders: Bool, automatic: Bool):
        self.builder = CaseBuilder()
        self.reason = ""
        self.exit_code = None
        self.commands = CommandState(scoped_patterns=True)
        self.runtime = TclRuntime()
        self.reliability = TclReliability()
        self.next_recorder_tag = 0
        self.automatic = automatic
        self.capture_recorders = capture_recorders
        self.evaluated_in_interpreter = False
        self.model_metadata = ModelMetadata()
        self.object_classes = {}
        self.recorder_sources = []


def tester_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var state = context.unsafe_bitcast[TclState]()
    var command = word(words, 0)
    try:
        var args = TclArgs(interp, words, Int(count))
        var reply = model_command(state[].builder, state[].commands, command, args)
        state[].evaluated_in_interpreter = True
        render_tester_result(interp, reply)
        return 0
    except error:
        result(interp, String(error))
        return 1


def callback[registered_as: String](context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    return _dispatch_callback(context, interp, count, words, registered_as)


@inline(.never)
def _dispatch_callback(
    context: Raw, interp: Raw, count: Int32, words: Words, registered_as: String
) -> Int32:
    # Each Tcl registration retains its family across renames. Share the
    # handler body while passing that family through the registration wrapper.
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
        if (
            state[].automatic
            and len(state[].builder.input.stages) > 0
            and command
            in [
                "nodeDisp",
                "nodePressure",
                "getTime",
                "getLoadFactor",
                "getEleLoadData",
                "eigen",
                "print",
                "printModel",
            ]
            and not (command in ["print", "printModel"] and end > 1 and args.token(1) == "-JSON")
        ):
            state[].reason = command + ": requires live analysis results"
            return cancel_staged_eval(interp)
        if command in ["exit", "quit"]:
            state[].exit_code = request_tcl_exit(args)
            return 1
        if command == "strut_log_puts":
            var message = args.word(1)
            if args.integer(2) == 1:
                message += "\n"
            write_diagnostic(message)
            result(interp, "")
            return 0
        if command == "sensitivityIntegrator":
            result(interp, "")
            return 0
        if command == "setMaxOpenFiles":
            if args.count() < 2:
                raise Error("setMaxOpenFiles expects a file limit")
            _ = args.integer(1)
            write_diagnostic("setMaxOpenFiles FAILED: - command not available on this machine\n")
            result(interp, "")
            return 0
        if command == "logFile":
            if state[].automatic and args.count() > 1:
                var name = String("::strut_pending_log")
                _ = external_call["Tcl_SetVar2Ex", Int](
                    interp, name.as_c_string_span().ptr(), Int(0), words[unsafe_offset=1], Int32(0)
                )
                if (
                    eval(
                        interp,
                        "::strut_io::save_for_replay [::strut_file normalize $::strut_pending_log]",
                    )
                    != 0
                ):
                    return 1
            if not configure_log(args):
                return 1
            state[].evaluated_in_interpreter = True
            return eval(interp, LOG_PUTS)
        if command in ["start", "stop", "setPrecision"]:
            if not tcl_timer_command(command, args):
                return 1
            state[].evaluated_in_interpreter = True
            result(interp, "")
            return 0
        if registered_as == "section" and command != "section":
            handle_fiber_body_command(args, command)
            return 0
        if command in ["reliability", "wipeReliability"]:
            state[].evaluated_in_interpreter = True
            state[].reliability.update(interp, command == "reliability")
            result(interp, "")
            return 0
        if is_serial_command(command):
            var response = state[].runtime.apply(command)
            state[].evaluated_in_interpreter = True
            render_reply(interp, response)
            return 0
        if command == "defaultUnits":
            set_default_units(interp, args)
            state[].model_metadata.set_units(args)
            state[].evaluated_in_interpreter = True
            return 0
        if command in ["print", "printModel"]:
            # The batch converter cannot print response values before its staged solve.
            if state[].builder.analysis_state.steps == 0 or (
                args.count() > 1 and args.token(1) == "-JSON"
            ):
                var snapshot = OpenSeesSession(CaseSourceInfo("", ""), "", False)
                swap(snapshot.builder, state[].builder)
                swap(snapshot.object_classes, state[].object_classes)
                try:
                    print_tcl_model(snapshot, state[].model_metadata, args)
                finally:
                    swap(snapshot.builder, state[].builder)
                    swap(snapshot.object_classes, state[].object_classes)
                state[].evaluated_in_interpreter = True
            result(interp, "")
            return 0
        if command == "remove" and args.count() >= 2 and args.token(1) == "cutset":
            expect(state[].reliability.enabled, "remove cutset requires reliability")
            state[].reliability.cutsets.remove(args)
            result(interp, "")
            return 0
        var previous_mode = state[].commands.tester_mode()
        var reply = dispatch_builder(
            state[].builder,
            state[].commands,
            command,
            args,
            TclHost(args, state[].automatic),
            registered_as,
        )
        if command in [
            "convertBinaryToText",
            "convertTextToBinary",
            "stripXML",
            "ShallowFoundationGen",
            "PySimple1Gen",
            "TzSimple1Gen",
            "printGID",
        ]:
            state[].evaluated_in_interpreter = True
        if command in ["uniaxialMaterial", "nDMaterial", "section", "damping"]:
            register_object_class(state[].builder, state[].object_classes, command, args)
        if command == "wipe":
            state[].object_classes.clear()
        if command == "model":
            state[].runtime.declare_model(interp)
        var current_mode = state[].commands.tester_mode()
        if previous_mode != current_mode:
            for name in state[].commands.commands_for_tester(previous_mode):
                _ = eval(interp, "rename " + name + " {}")
            var commands = state[].commands.commands_for_tester(current_mode)
            register_family(interp, context, tester_callback, commands)
        if command in ["getParamValue", "nodeCoord", "nodeMass", "getLoadFactor", "nodePressure"]:
            render_reply(interp, reply, "%35.20f", "")
            return 0
        if command in ["sectionLocation", "sectionWeight"]:
            if reply.value.isa[List[Float64]]():
                render_load_data(interp, reply)
            else:
                render_reply(interp, reply)
            return 0
        if command in ["getNodeLoadData", "getEleLoadData"]:
            render_load_data(interp, reply)
            return 0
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
            if state[].automatic:
                return cancel_staged_eval(interp)
        result(interp, message)
        return 1


def register_family(interp: Raw, context: Raw, callback: Command, names: List[String]):
    for name in names:
        register(interp, name, callback, context)


def cancel_staged_eval(interp: Raw) -> Int32:
    # Prevent catch, finally, and nested source from continuing with speculative results.
    _ = external_call["Tcl_CancelEval", Int32](interp, Int(0), Int(0), Int32(0x100000))
    return 1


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
    if state[].automatic:
        return cancel_staged_eval(interp)
    result(interp, message)
    return 1


@fieldwise_init
struct TclCaseResult(Movable):
    var input: CaseInput
    var exit_code: Int


def load_tcl_case(
    input_path: String, compute_only: Bool, recorder_path: String = "", case_json_path: String = ""
) raises -> CaseInput:
    var outcome = load_tcl_case_result(input_path, compute_only, recorder_path, case_json_path)
    var input = CaseInput()
    swap(input, outcome.input)
    return input^


def load_tcl_case_result(
    input_path: String,
    compute_only: Bool,
    recorder_path: String = "",
    case_json_path: String = "",
) raises -> TclCaseResult:
    var journal = String()
    return evaluate_tcl_case(
        input_path, compute_only, recorder_path, case_json_path, False, journal
    )


def evaluate_tcl_case(
    input_path: String,
    compute_only: Bool,
    recorder_path: String,
    case_json_path: String,
    automatic: Bool,
    mut journal: String,
) raises -> TclCaseResult:
    var path = realpath(input_path)
    var state = TclState(recorder_path != "" or case_json_path != "", automatic)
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
            "equalDOF_Mixed",
            "exec",
            "exit",
            "fiber",
            "Hfiber",
            "fill",
            "fix",
            "fixX",
            "fixY",
            "fixZ",
            "frictionModel",
            "geomTransf",
            "getNDM",
            "getNDF",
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
            "modalDampingQ",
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
            "setElementRayleighDampingFactors",
            "setElementRayleighFactors",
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
            "setCreep",
            "socket",
            "sp",
            "system",
            "test",
            "timeSeries",
            "hystereticBackbone",
            "limitCurve",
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
        interp,
        context,
        callback["model"],
        [
            "model",
            "getNDM",
            "getNDF",
            "wipe",
            "puts",
            "print",
            "printModel",
            "build",
            "version",
            "start",
            "stop",
            "setMaxOpenFiles",
            "sensitivityIntegrator",
            "setPrecision",
            "logFile",
            "strut_log_puts",
            "barrier",
            "partition",
            "send",
            "recv",
            "getPID",
            "getNP",
        ],
    )
    register_family(interp, context, callback["mass"], ["mass"])
    register_family(interp, context, callback["node"], ["node"])
    register_family(interp, context, callback["geomTransf"], ["geomTransf"])
    register_family(
        interp,
        context,
        callback["fix"],
        [
            "fix",
            "fixX",
            "fixY",
            "fixZ",
            "equalDOF",
            "equalDOF_Mixed",
            "rigidDiaphragm",
            "rigidLink",
        ],
    )
    register_family(interp, context, callback["hystereticBackbone"], ["hystereticBackbone"])
    register_family(interp, context, callback["limitCurve"], ["limitCurve"])
    register_family(interp, context, callback["strengthDegradation"], ["strengthDegradation"])
    register_family(interp, context, callback["stiffnessDegradation"], ["stiffnessDegradation"])
    register_family(interp, context, callback["unloadingRule"], ["unloadingRule"])
    register_family(interp, context, callback["uniaxialMaterial"], ["uniaxialMaterial"])
    register_family(interp, context, callback["nDMaterial"], ["nDMaterial"])
    register_family(
        interp,
        context,
        callback["yieldSurface_BC"],
        ["plasticMaterial", "ysEvolutionModel", "yieldSurface_BC", "cyclicModel"],
    )
    register_family(
        interp, context, callback["section"], ["section", "patch", "layer", "fiber", "Hfiber"]
    )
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
            "setCreep",
            "loadConst",
            "nodeDisp",
            "eigen",
            "modalDamping",
            "modalDampingQ",
            "InitialStateAnalysis",
            "initialize",
        ],
    )
    register_family(
        interp,
        context,
        callback["updateMaterialStage"],
        ["updateMaterialStage", "updateMaterials", "parameter", "updateParameter", "setParameter"],
    )
    register_family(
        interp,
        context,
        callback["damping"],
        [
            "damping",
            "rayleigh",
            "region",
            "setElementRayleighDampingFactors",
            "setElementRayleighFactors",
        ],
    )
    register_family(interp, context, callback["recorder"], ["recorder", "record"])
    register_family(interp, context, callback["exit"], ["exit", "quit"])
    register_family(
        interp,
        context,
        callback["getTime"],
        [
            "getTime",
            "getNodeTags",
            "nodeBounds",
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
            "setNodeCoord",
            "updateElementDomain",
            "domainChange",
            "nodeMass",
            "getEleClassTags",
            "nodePressure",
            "eleType",
            "getEleTags",
            "getNumElements",
            "reliability",
            "wipeReliability",
            "stripXML",
            "ShallowFoundationGen",
            "PySimple1Gen",
            "TzSimple1Gen",
            "convertBinaryToText",
            "convertTextToBinary",
            "printGID",
            "defaultUnits",
            "eleNodes",
            "getLoadFactor",
            "getNodeLoadTags",
            "getNodeLoadData",
            "getEleLoadTags",
            "getEleLoadClassTags",
            "getEleLoadData",
            "getParamTags",
            "getParamValue",
            "getCrdTransfTags",
            "sectionTag",
            "sectionWeight",
            "sectionLocation",
            "getFixedNodes",
            "getFixedDOFs",
            "getConstrainedNodes",
            "getConstrainedDOFs",
            "getRetainedNodes",
            "getRetainedDOFs",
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
            if {$kind in {MultipleSupport MultiSupport MultipleSupportExcitation}} {
                if {[llength $args] != 2} {
                    return -code error "pattern $kind expects tag body"
                }
                lassign $args tag body
                ::strut_begin_pattern $kind $tag
            } elseif {$kind eq "Plain"} {
                if {[llength $args] < 3} {
                    return -code error "pattern Plain expects tag, series, and body"
                }
                lassign $args tag series option factor
                set body [lindex $args end]
                if {[llength $args] == 5 && $option in {-fact -factor}} {
                    ::strut_begin_pattern $kind $tag $series $option $factor
                } else {
                    ::strut_begin_pattern $kind $tag $series
                }
            } else {
                return [::strut_begin_pattern $kind {*}$args]
            }
            try {
                set patternResult [uplevel 1 $body]
            } finally {
                ::strut_end_pattern
            }
            if {$kind ne "Plain"} {
                return $patternResult
            }
            return {}
        }
        proc pset {args} {
            if {[llength $args] ni {1 2}} {
                return -code error {wrong # args: should be "pset varName ?newValue?"}
            }
            tailcall set {*}$args
        }
        proc oldputs {args} {
            if {[llength [info commands ::strut_before_log_puts]]} {
                tailcall ::strut_before_log_puts {*}$args
            }
            tailcall puts {*}$args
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
    if code == 0 and automatic:
        code = eval(interp, "set ::strut_automatic 1")
    if code == 0:
        var bytes = path.as_c_string_span()
        code = external_call["Tcl_EvalFile", Int32](interp, bytes.ptr())
    var message = result_string(interp)
    if automatic:
        var key = String("::strut_io::journal")
        var entries = external_call["Tcl_GetVar2", Raw](
            interp, key.as_c_string_span().ptr(), Int(0), Int32(0)
        )
        if Int(entries) != 0:
            journal = tcl_string(entries)
        for stream in [4, 8]:
            var channel = external_call["Tcl_GetStdChannel", Raw](Int32(stream))
            if Int(channel) != 0:
                _ = external_call["Tcl_Flush", Int32](channel)
    external_call["Tcl_DeleteInterp", NoneType](interp)
    if state.reason != "":
        raise Error("unsupported: " + state.reason)
    if code != 0 and not state.exit_code:
        raise Error(message)
    var exit_code = state.exit_code.or_else(0)
    if state.exit_code and state.builder.dimension == 0 and len(state.builder.input.stages) == 0:
        return TclCaseResult(CaseInput(), exit_code)
    if (
        state.evaluated_in_interpreter
        and len(state.builder.input.stages) == 0
        and len(state.builder.input.elements) == 0
    ):
        # Standalone testers and recorder-file conversions finish in the interpreter.
        if state.builder.dimension == 0:
            state.builder.dimension = 3
            state.builder.dofs = 6
        return TclCaseResult(finish(state.builder, compute_only), exit_code)
    if state.builder.dimension == 0:
        raise Error("model was never defined")
    append_final_modal_stage(state.builder)
    try:
        if len(state.builder.input.stages) > 0:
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
        return TclCaseResult(input^, exit_code)
    except error:
        raise Error("finish: " + String(error))


def finish_tcl_journal(var journal: String, replay: Bool) raises:
    if replay:
        reset_tcl_log()
    if journal == "":
        return
    var interp = create_interpreter()
    try:
        var name = String("journal")
        var value = journal.as_c_string_span()
        var obj = external_call["Tcl_NewStringObj", Raw](value.ptr(), journal.byte_length())
        _ = external_call["Tcl_SetVar2Ex", Int](
            interp, name.as_c_string_span().ptr(), Int(0), obj, Int32(0)
        )
        var cleanup = """
            dict for {path backup} $journal {
                if {$replay} {
                    if {$backup eq {}} {
                        file delete -- $path
                    } else {
                        file copy -force -- $backup $path
                    }
                }
                if {$backup ne {}} {
                    file delete -- $backup
                }
            }
        """
        var code = eval(interp, ("set replay 1\n" if replay else "set replay 0\n") + cleanup)
        if code != 0:
            raise Error(result_string(interp))
    finally:
        external_call["Tcl_DeleteInterp", NoneType](interp)


def check_tcl() raises:
    external_call["Tcl_DeleteInterp", NoneType](create_interpreter())
