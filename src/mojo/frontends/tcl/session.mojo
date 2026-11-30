from std.ffi import external_call
from std.os.path import dirname, realpath
from std.pathlib import Path
from engine_api.builder.analysis import analyze as build_analysis, finish_static_analysis
from engine_api.builder.model import finish
from engine_api.case_builder import CaseBuilder
from engine_api.session import CaseSession
from strut_io import CaseSourceInfo, make_output_dir
from tag_types import ConstraintHandlerTag, IntegratorTypeTag, RecorderTypeTag
from .arguments import (
    Raw,
    Words,
    Command,
    create_interpreter,
    eval,
    expect,
    integer,
    number,
    optional_integer,
    register,
    require,
    result,
    result_string,
    word,
)
from .commands.damping import handle as damping
from .commands.sections import handle as sections
from .commands.nd_materials import handle as nd_materials
from .commands.friction import handle as friction
from .commands.environment import handle as environment
from .commands.analysis import handle as analysis
from .commands.constraints import handle as constraints
from .commands.elements import handle as elements
from .commands.loads import handle as loads
from .commands.mass import handle as mass
from .commands.materials import handle as materials
from .commands.model import handle as model
from .commands.nodes import handle as nodes
from .commands.patterns import handle as patterns
from .commands.recorders import handle as recorders
from .commands.transforms import handle as transforms
from .commands.queries import node_response, element_response, value_list


struct TclSession:
    var solver: CaseSession
    var source: CaseSourceInfo
    var output: String
    var opened: Bool
    var time: Float64
    var can_repeat: Bool
    var repeat_dt: Optional[Float64]
    var reported_transient_time: Optional[Float64]
    var integrator_changed: Bool
    var failed_increment: Optional[Float64]
    var failed_iterations: Int
    var settings_changed: Bool
    var live: Bool
    var compute_only: Bool
    var elements: Dict[Int, String]
    var reactions: Dict[Int, List[Float64]]

    def __init__(
        out self, var source: CaseSourceInfo, var output: String, live: Bool, compute_only: Bool
    ):
        self.solver = CaseSession()
        self.source = source^
        self.output = output^
        self.opened = False
        self.time = 0.0
        self.can_repeat = False
        self.repeat_dt = None
        self.reported_transient_time = None
        self.integrator_changed = True
        self.failed_increment = None
        self.failed_iterations = 0
        self.settings_changed = True
        self.live = live
        self.compute_only = compute_only
        self.elements = {}
        self.reactions = {}

    def advance_time(mut self, committed: Float64, steps: Int, dt: Optional[Float64]):
        if not dt:
            self.reported_transient_time = None
        elif steps > 0:
            var reported = self.reported_transient_time.or_else(self.time)
            for _ in range(steps):
                reported += dt.unsafe_value()
            self.reported_transient_time = reported
        self.time = committed

    def analyze(
        mut self, mut builder: CaseBuilder, steps: Int, dt: Optional[Float64]
    ) raises -> Int:
        expect(
            builder.analysis_state.static_analysis or builder.analysis_state.transient_analysis,
            "analysis type must be set before analyze",
        )
        expect(Bool(builder.analysis_state.integrator), "analysis requires an integrator")
        var integrator = builder.analysis_state.integrator.value()
        var tag = integrator.integrator_tag
        var transient = builder.analysis_state.transient_analysis
        var path = tag in [
            IntegratorTypeTag.DisplacementControl,
            IntegratorTypeTag.HSConstraint,
            IntegratorTypeTag.ArcLength,
            IntegratorTypeTag.ArcLength1,
            IntegratorTypeTag.MinUnbalDispNorm,
            IntegratorTypeTag.EQPath,
        ]
        require(
            (transient and Bool(dt) and tag == IntegratorTypeTag.Newmark)
            or (not transient and not dt and (tag == IntegratorTypeTag.LoadControl or path)),
            "session integrator " + integrator.integrator_type,
        )
        require(
            builder.input.analysis.constraints_tag != ConstraintHandlerTag.Penalty,
            "session Penalty constraints",
        )
        require(steps > 0, "analyze requires a positive step count")
        if self.opened and self.can_repeat and not self.settings_changed and self.repeat_dt == dt:
            var response = self.solver.repeat(steps)
            self.advance_time(response.time.or_else(self.time), response.steps, dt)
            builder.analysis_state.current_time = self.time
            self.can_repeat = response.status == 0
            if (
                not self.can_repeat
                and tag == IntegratorTypeTag.LoadControl
                and response.increment != 0.0
            ):
                self.failed_increment = response.increment
                self.failed_iterations = response.iterations
            return response.status
        builder.analysis_state.current_time = self.time
        build_analysis(builder, steps, dt)
        if not self.opened:
            finish_static_analysis(builder)
        var stage = builder.input.stages[0]
        builder.input.stages.clear()
        require(
            len(stage.analysis.supplemental.support_motions) == 0
            and len(stage.pattern.sp_constraints) == 0
            and len(stage.removed_nodes) == 0
            and len(stage.removed_elements) == 0,
            "session support motions, prescribed displacements, or topology removal",
        )
        for excitation in stage.pattern.excitations:
            require(excitation.initial_velocity == 0.0, "session UniformExcitation -vel0")
        if not self.opened:
            var analysis_settings = builder.input.analysis
            var pattern = builder.input.pattern
            for element in builder.input.elements:
                self.elements[element.id] = element.type
            var input = finish(builder, self.compute_only)
            builder.input.elements = input.elements.copy()
            builder.input.analysis = analysis_settings
            builder.input.pattern = pattern
            self.solver.open(input^, self.source, self.output.copy())
            self.opened = True
        else:
            stage.pattern.has_pattern = False
            stage.additional_plain_patterns.clear()
        builder.analysis_state.steps = 0
        stage.analysis.has_start_time = True
        stage.analysis.start_time = self.time
        stage.analysis.has_solver_chain_override = True
        if (
            self.failed_increment
            and not self.integrator_changed
            and tag == IntegratorTypeTag.LoadControl
        ):
            var increment = self.failed_increment.unsafe_value()
            if self.failed_iterations == 0:
                increment = (
                    integrator.integrator_min_step if increment
                    < 0.0 else integrator.integrator_max_step
                )
            else:
                var target = max(integrator.integrator_num_iter, 1)
                increment *= Float64(target) / Float64(self.failed_iterations)
            stage.analysis.integrator_step = increment
            stage.resume_load_control = False
        self.failed_increment = None
        var response = self.solver.analyze(
            stage^, resume_integrator=path and not self.integrator_changed
        )
        self.advance_time(response.time.or_else(self.time), response.steps, dt)
        self.can_repeat = response.status == 0
        self.repeat_dt = dt
        if (
            not self.can_repeat
            and tag == IntegratorTypeTag.LoadControl
            and response.increment != 0.0
        ):
            self.failed_increment = response.increment
            self.failed_iterations = response.iterations
        builder.analysis_state.current_time = self.time
        builder.analysis_state.load_control_has_run = tag == IntegratorTypeTag.LoadControl and (
            response.status == 0 or response.steps > 0
        )
        self.settings_changed = False
        self.integrator_changed = False
        return response.status

    def set_time(mut self, time: Float64) raises:
        self.reported_transient_time = None
        self.failed_increment = None
        self.time = time
        self.settings_changed = True
        if self.opened:
            self.solver.set_time(time)

    def load_const(mut self, time: Optional[Float64]) raises:
        require(self.opened, "loadConst before analyze")
        self.solver.load_const(time)
        self.time = time.or_else(self.time)
        self.settings_changed = True

    def wipe(mut self) raises:
        self.solver.wipe()
        self.elements.clear()
        self.reactions.clear()
        self.opened = False
        self.can_repeat = False
        self.repeat_dt = None
        self.reported_transient_time = None
        self.failed_increment = None
        self.integrator_changed = True
        self.settings_changed = True
        self.time = 0.0

    def handle(
        mut self, mut builder: CaseBuilder, interp: Raw, command: String, n: Int, words: Words
    ) raises:
        if command == "analyze":
            require(n in [2, 3], "analyze expects steps and optional time step")
            var dt: Optional[Float64] = None
            if n == 3:
                dt = number(interp, words, 2)
            result(interp, String(self.analyze(builder, integer(interp, words, 1), dt)))
        elif command in ["nodeDisp", "nodeVel", "nodeAccel", "nodeReaction"]:
            expect(n >= 2, "node query requires an existing node")
            var tag = integer(interp, words, 1)
            expect(tag in builder.nodes, "unknown node " + String(tag))
            var dofs = builder.nodes[tag].ndf
            if command == "nodeReaction":
                expect(2 <= n <= 3, "nodeReaction expects an optional DOF")
                var dof = optional_integer(interp, words, n, 2, 0)
                expect(dof <= dofs, "nodeReaction DOF out of range")
                var values: List[Float64] = []
                if tag in self.reactions:
                    values = self.reactions[tag].copy()
                else:
                    values.resize(dofs, 0.0)
                result(
                    interp,
                    value_list(
                        interp, values, dof - 1 if dof > 0 else 0, 1 if dof > 0 else dofs, "%.17g"
                    ),
                )
            else:
                result(
                    interp,
                    node_response(
                        self.solver, interp, command, n, words, dofs, self.opened, self.live
                    ),
                )
        elif command == "reactions":
            require(n == 1, "reactions with inertia or Rayleigh damping")
            self.reactions.clear()
            if self.opened:
                var forces = self.solver.reactions()
                var tags: List[Int] = []
                for tag in builder.nodes.keys():
                    tags.append(tag)
                sort(tags)
                var width = len(forces) // len(tags)
                for i in range(len(tags)):
                    var values: List[Float64] = []
                    for j in range(builder.nodes[tags[i]].ndf):
                        values.append(forces[i * width + j])
                    self.reactions[tags[i]] = values^
        elif command in ["eleForce", "eleResponse"]:
            require(self.opened, command + " before analyze")
            expect(n >= 2, command + " expects an element")
            var tag = integer(interp, words, 1)
            expect(tag in self.elements, "unknown element " + String(tag))
            result(
                interp,
                element_response(
                    self.solver,
                    interp,
                    command,
                    n,
                    words,
                    builder.dimension,
                    self.elements[tag],
                    self.live,
                ),
            )
        elif command == "getTime":
            require(n <= 2, "getTime argument count")
            var spec = "%f" if n == 1 else word(words, 1)
            require(spec in ["%f", "%g", "%.17g", "%.15g"], "getTime format " + spec)
            var clock = self.reported_transient_time.or_else(self.time)
            result(interp, value_list(interp, [clock], 0, 1, spec))
        elif command == "setTime":
            expect(n == 2, "setTime expects one argument")
            self.set_time(number(interp, words, 1))
        elif command == "loadConst":
            require(n == 1 or (n == 3 and word(words, 1) == "-time"), "loadConst arguments")
            var time: Optional[Float64] = None
            if n == 3:
                time = number(interp, words, 2)
            self.load_const(time)
        elif command == "remove":
            require(n == 2 and word(words, 1) == "recorders", "remove arguments")
            if self.opened:
                self.solver.remove_recorders()
            else:
                builder.input.recorders.clear()
                builder.input.recorder_nodes_pool.clear()
                builder.input.recorder_elements_pool.clear()
                builder.input.recorder_dofs_pool.clear()
                builder.input.recorder_modes_pool.clear()
                builder.input.recorder_sections_pool.clear()
        else:
            raise Error("unsupported command")


struct _RecorderGroup(Movable):
    var name: String
    var category: String
    var include_time: Bool
    var files: List[String]
    var lower_force: Bool

    def __init__(out self, var name: String, include_time: Bool):
        self.name = name^
        self.category = ""
        self.include_time = include_time
        self.files = []
        self.lower_force = False


struct _TclSessionScript:
    var builder: CaseBuilder
    var session: TclSession
    var in_pattern: Bool
    var recorder_tag: Int
    var unsupported: String
    var analyzed: Bool
    var output: String
    var domain: Int
    var recorder_groups: List[_RecorderGroup]
    var queries: Dict[String, String]
    var metadata: List[String]

    def __init__(
        out self, var source: CaseSourceInfo, var output: String, live: Bool, compute_only: Bool
    ):
        self.builder = CaseBuilder()
        self.output = output.copy()
        self.domain = 1
        self.recorder_groups = []
        self.queries = {}
        self.metadata = []
        self.session = TclSession(source^, output + "/.strut-session/1", live, compute_only)
        self.in_pattern = False
        self.recorder_tag = 0
        self.unsupported = ""
        self.analyzed = False

    def track_recorder(mut self, words: Words, count: Int, start: Int) raises:
        if self.session.compute_only or start == len(self.builder.input.recorders):
            return
        var name = String()
        var include_time = False
        for i in range(2, count - 1):
            var flag = word(words, i)
            if flag == "-file":
                name = word(words, i + 1)
            elif flag in ["-time", "-load"]:
                include_time = True
        require(name != "", "interactive recorder without -file")
        for char in name.as_bytes():
            require(
                (UInt8(48) <= char <= UInt8(57))
                or (UInt8(65) <= char <= UInt8(90))
                or (UInt8(97) <= char <= UInt8(122))
                or char in [UInt8(45), UInt8(46), UInt8(95)],
                "recorder filename for interactive output",
            )
        var group = _RecorderGroup(name^, include_time)
        for i in range(start, len(self.builder.input.recorders)):
            ref rec = self.builder.input.recorders[i]
            var stem = "__tcl_recorder_" + String(i)
            rec.output = stem
            if rec.type_tag in [
                RecorderTypeTag.NodeDisplacement,
                RecorderTypeTag.NodeReaction,
                RecorderTypeTag.NodeVelocity,
                RecorderTypeTag.NodeAcceleration,
            ]:
                var tag = self.builder.input.recorder_nodes_pool[rec.node_offset]
                group.files.append(stem + "_node" + String(tag) + ".out")
                if rec.type_tag == RecorderTypeTag.NodeDisplacement:
                    group.category = "node_displacement"
                elif rec.type_tag == RecorderTypeTag.NodeVelocity:
                    group.category = "node_velocity"
                elif rec.type_tag == RecorderTypeTag.NodeAcceleration:
                    group.category = "node_acceleration"
                else:
                    group.category = "node_reaction"
            else:
                require(
                    rec.type_tag
                    in [
                        RecorderTypeTag.ElementBasicForce,
                        RecorderTypeTag.ElementLocalForce,
                        RecorderTypeTag.ElementForce,
                    ],
                    "interactive recorder " + word(words, count - 1),
                )
                var tag = self.builder.input.recorder_elements_pool[rec.element_offset]
                group.files.append(stem + "_ele" + String(tag) + ".out")
                if rec.type_tag == RecorderTypeTag.ElementBasicForce:
                    group.category = "element_basic_force"
                elif rec.type_tag == RecorderTypeTag.ElementLocalForce:
                    group.category = "element_local_force"
                else:
                    group.category = "element_force"
                    group.lower_force = self.builder.dimension == 1
        self.recorder_groups.append(group^)

    def finish_domain(mut self, interp: Raw) raises:
        self.session.wipe()
        for group_index in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[group_index]
            var columns: List[List[String]] = []
            for name in group.files:
                var file = Path(self.session.output + "/" + name)
                var lines: List[String] = []
                if file.exists():
                    var contents = file.read_text()
                    for line_slice in contents.split("\n"):
                        if line_slice.byte_length() != 0:
                            lines.append(String(line_slice))
                columns.append(lines^)
            var buffer = String()
            for j in range(len(columns[0])):
                var row: List[Float64] = []
                for i in range(len(columns)):
                    expect(len(columns[i]) == len(columns[0]), "inconsistent recorder histories")
                    var step = 2 if group.lower_force else 1
                    var column = 0
                    for part in columns[i][j].split(" "):
                        if part.byte_length() != 0:
                            if column % step == 0:
                                row.append(Float64(part))
                            column += 1
                buffer += value_list(interp, row, 0, len(row), "%.17g") + "\n"
            var relative = group.name.copy()
            if self.session.live:
                var folder = "__strut_domains/" + String(self.domain)
                make_output_dir(self.output + "/" + folder)
                relative = folder + "/" + group.name
                self.metadata.append(
                    '"'
                    + relative
                    + '": {"category": "'
                    + group.category
                    + '", "include_time": '
                    + ("true" if group.include_time else "false")
                    + "}"
                )
            else:
                make_output_dir(self.output)
            Path(self.output + "/" + relative).write_text(buffer)
        self.recorder_groups.clear()
        self.domain += 1
        self.session.output = self.output + "/.strut-session/" + String(self.domain)

    def finish_output(mut self) raises:
        if not self.session.live:
            return
        make_output_dir(self.output)
        for name in self.queries.keys():
            var path = "__strut_query_" + name + ".out"
            Path(self.output + "/" + path).write_text(self.queries[name])
            self.metadata.append('"' + path + '": {"category": "raw_table"}')
        var index = "{\n"
        for i in range(len(self.metadata)):
            if i > 0:
                index += ",\n"
            index += self.metadata[i]
        Path(self.output + "/.direct_tcl_recorders.json").write_text(index + "\n}\n")

    def fail(mut self, interp: Raw, command: String, error: Error) -> Int32:
        var message = command + ": " + String(error)
        if String(error).startswith("unsupported ") and self.unsupported == "":
            self.unsupported = message
        result(interp, message)
        return 1


comptime BuilderCommand = def(mut CaseBuilder, mut Bool, Raw, String, Int, Words) thin raises


def _builder_callback[
    handle: BuilderCommand, controls: Bool = False
](context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var state = context.unsafe_bitcast[_TclSessionScript]()
    var command = word(words, 0)
    if command == "strut_begin_pattern" or command == "::strut_begin_pattern":
        command = "pattern"
    elif command == "strut_end_pattern":
        command = "::strut_end_pattern"
    elif command.startswith("::"):
        var unqualified = String(command[byte=2:])
        command = unqualified^
    try:
        if command == "wipe":
            expect(
                count == 1 or (count == 2 and word(words, 1).lower() == "all"),
                "expected wipe ?all?",
            )
            state[].finish_domain(interp)
            state[].recorder_tag = 0
        elif state[].session.opened and command not in ["print", "getNDM"]:
            require(
                controls and command != "constraints",
                command + " after the session opened",
            )
        var recorder_start = len(state[].builder.input.recorders)
        handle(state[].builder, state[].in_pattern, interp, command, Int(count), words)
        if controls:
            state[].session.settings_changed = True
            if command == "integrator" or command == "wipeAnalysis":
                state[].session.integrator_changed = True
                state[].session.failed_increment = None
        elif command == "recorder":
            state[].track_recorder(words, Int(count), recorder_start)
            result(interp, String(state[].recorder_tag))
            state[].recorder_tag += 1
        return 0
    except error:
        return state[].fail(interp, command, error)


def _session_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var state = context.unsafe_bitcast[_TclSessionScript]()
    var command = word(words, 0)
    if command.startswith("::"):
        var unqualified = String(command[byte=2:])
        command = unqualified^
    try:
        state[].session.handle(state[].builder, interp, command, Int(count), words)
        if command == "analyze":
            state[].analyzed = True
        if command == "remove" and not state[].session.opened:
            state[].recorder_groups.clear()
        if state[].session.live and command in [
            "analyze",
            "nodeDisp",
            "nodeVel",
            "nodeAccel",
            "nodeReaction",
            "eleResponse",
            "eleForce",
            "getTime",
            "eigen",
        ]:
            var row = result_string(interp) + "\n"
            if command in state[].queries:
                state[].queries[command] += row
            else:
                state[].queries[command] = row^
        return 0
    except error:
        return state[].fail(interp, command, error)


def _unsupported_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var state = context.unsafe_bitcast[_TclSessionScript]()
    var command = word(words, 0)
    if command in ["unknown", "::unknown"] and count > 1:
        command = word(words, 1)
    if command == "strut_unsupported_file":
        return state[].fail(interp, "file", Error("unsupported subcommand " + word(words, 1)))
    return state[].fail(interp, command, Error("unsupported command"))


def _register(interp: Raw, context: Raw, callback: Command, names: List[String]):
    for name in names:
        register(interp, name, callback, context)


def run_tcl_session_script(
    input_path: String, output_path: String, replay_mode: String, compute_only: Bool = False
) raises:
    if replay_mode != "live" and replay_mode != "":
        raise Error("unsupported: replay mode " + replay_mode)
    var script = realpath(input_path)
    var state = _TclSessionScript(
        CaseSourceInfo(script.copy(), dirname(script)),
        output_path.copy(),
        replay_mode == "live",
        compute_only,
    )
    var interp = create_interpreter()
    var context = Raw(unsafe_from_address=Int(Pointer(to=state)))
    try:
        var setup = """
            proc pattern {kind args} {
                if {$kind ne "Plain" || [llength $args] != 3} {
                    return [strut_begin_pattern $kind {*}$args]
                }
                lassign $args tag series body
                strut_begin_pattern $kind $tag $series
                try {
                    uplevel 1 $body
                } finally {
                    strut_end_pattern
                }
            }
            rename file ::strut_session_file
            proc file {subcommand args} {
                if {$subcommand ni {dirname tail join extension rootname normalize split pathtype}} {
                    return [strut_unsupported_file $subcommand]
                }
                tailcall ::strut_session_file $subcommand {*}$args
            }
            rename source ::strut_session_source
            proc source {path} {
                set caller [info script]
                if {$caller ne ""} {
                    set path [file join [file dirname $caller] $path]
                }
                uplevel 1 [list ::strut_session_source -encoding utf-8 $path]
            }
        """
        if eval(interp, setup) != 0:
            raise Error(result_string(interp))
        _register(
            interp,
            context,
            _unsupported_callback,
            [
                "unknown",
                "open",
                "close",
                "read",
                "exec",
                "exit",
                "interp",
                "loadTk",
                "socket",
                "strut_unsupported_file",
            ],
        )
        _register(interp, context, _builder_callback[model], ["model", "wipe", "getNDM", "print"])
        _register(interp, context, _builder_callback[nodes], ["node"])
        _register(interp, context, _builder_callback[mass], ["mass"])
        _register(
            interp,
            context,
            _builder_callback[constraints],
            [
                "fix",
                "fixX",
                "fixY",
                "fixZ",
                "equalDOF",
                "rigidLink",
                "rigidDiaphragm",
            ],
        )
        _register(interp, context, _builder_callback[transforms], ["geomTransf"])
        _register(interp, context, _builder_callback[materials], ["uniaxialMaterial"])
        _register(interp, context, _builder_callback[nd_materials], ["nDMaterial"])
        _register(
            interp, context, _builder_callback[sections], ["section", "patch", "layer", "fiber"]
        )
        _register(interp, context, _builder_callback[friction], ["frictionModel"])
        _register(
            interp,
            context,
            _builder_callback[elements],
            ["element", "beamIntegration", "block2D", "block3D"],
        )
        _register(interp, context, _builder_callback[damping, True], ["rayleigh", "region"])
        _register(
            interp, context, _builder_callback[environment, True], ["getNodeTags", "nodeBounds"]
        )
        _register(
            interp,
            context,
            _builder_callback[patterns],
            [
                "timeSeries",
                "strut_begin_pattern",
                "strut_end_pattern",
            ],
        )
        _register(interp, context, _builder_callback[loads], ["load", "eleLoad", "sp"])
        _register(interp, context, _builder_callback[recorders], ["recorder"])
        _register(
            interp,
            context,
            _builder_callback[analysis, True],
            [
                "analysis",
                "constraints",
                "algorithm",
                "integrator",
                "test",
                "system",
                "numberer",
                "wipeAnalysis",
            ],
        )
        _register(
            interp,
            context,
            _session_callback,
            [
                "analyze",
                "nodeDisp",
                "nodeVel",
                "nodeAccel",
                "nodeReaction",
                "reactions",
                "getTime",
                "setTime",
                "loadConst",
                "eleForce",
                "eleResponse",
                "remove",
            ],
        )
        var path = script.as_c_string_span()
        var code = external_call["Tcl_EvalFile", Int32](interp, path.ptr())
        if state.unsupported != "":
            raise Error("unsupported: " + state.unsupported)
        if code != 0:
            raise Error(result_string(interp))
        if not state.analyzed:
            raise Error("unsupported: no interactive analysis was run")
        state.finish_domain(interp)
        state.finish_output()
    finally:
        external_call["Tcl_DeleteInterp", NoneType](interp)
