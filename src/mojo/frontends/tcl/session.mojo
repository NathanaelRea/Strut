from engine_api.builder.modal import solve_eigen
from std.collections import Set
from std.ffi import external_call
from std.memory.alloc import unsafe_alloc
from std.math import isfinite
from std.os import getenv
from std.os.path import dirname, realpath
from std.pathlib import Path
from engine_api.builder.analysis import analyze as build_analysis, finish_static_analysis
from engine_api.builder.model import finish
from engine_api.case_builder import CaseBuilder
from engine_api.session import CaseSession
from strut_io import CaseSourceInfo, make_output_dir
from solver.run_case.input_types import (
    AnalysisInput,
    CaseInput,
    ElementLoadInput,
    NodalLoadInput,
    StageInput,
    PatternInput,
)
from engine_api.builder.patterns import finish_series
from engine_api.builder.analysis import (
    set_time as set_builder_time,
    promote_plain_constraints,
    set_system,
)
from tag_types import (
    AnalysisTypeTag,
    ConstraintHandlerTag,
    IntegratorTypeTag,
    PatternTypeTag,
    RecorderTypeTag,
)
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
    tcl_string,
    word,
)
from frontends.opensees.commands.damping import handle as damping
from frontends.opensees.commands.sections import handle as sections
from frontends.opensees.commands.nd_materials import handle as nd_materials
from frontends.opensees.commands.parameters import handle as parameters
from frontends.opensees.commands.friction import handle as friction
from frontends.opensees.commands.environment import handle as environment
from frontends.opensees.commands.analysis import handle as analysis
from frontends.opensees.commands.constraints import handle as constraints
from frontends.opensees.commands.elements import handle as elements
from frontends.opensees.commands.loads import handle as loads
from frontends.opensees.commands.mass import handle as mass
from frontends.opensees.commands.materials import handle as materials
from frontends.opensees.commands.model import handle as model
from frontends.opensees.commands.nodes import handle as nodes
from frontends.opensees.commands.patterns import handle as patterns
from frontends.opensees.commands.parameters import handle as parameters
from frontends.opensees.commands.recorders import handle as recorders
from frontends.opensees.commands.session_elements import (
    prepare_truss_section,
    add_uniform_elastic_hinge_beam,
)
from frontends.opensees.commands.transforms import handle as transforms
from frontends.opensees.commands.queries import node_response, element_response, value_list


def recorder_snapshot(input: CaseInput) -> CaseInput:
    var copy = CaseInput()
    copy.recorders = input.recorders.copy()
    copy.recorder_nodes_pool = input.recorder_nodes_pool.copy()
    copy.recorder_elements_pool = input.recorder_elements_pool.copy()
    copy.recorder_dofs_pool = input.recorder_dofs_pool.copy()
    copy.recorder_modes_pool = input.recorder_modes_pool.copy()
    copy.recorder_sections_pool = input.recorder_sections_pool.copy()
    return copy^


struct TclSession:
    var solver: CaseSession
    var source: CaseSourceInfo
    var output: String
    var opened: Bool
    var open_constraints: String
    var equivalent_plain_constraints: Bool
    var modal_count: Int
    var modal_standard: Bool
    var modes_ready: Bool
    var last_steps: Int
    var time: Float64
    var can_repeat: Bool
    var repeat_dt: Optional[Float64]
    var reported_transient_time: Optional[Float64]
    var integrator_changed: Bool
    var pattern_changed: Bool
    var frozen_loads: Bool
    var recorder_changed: Bool
    var known_series: Set[Int]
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
        self.open_constraints = ""
        self.equivalent_plain_constraints = False
        self.modal_count = 0
        self.modal_standard = False
        self.modes_ready = False
        self.last_steps = 0
        self.time = 0.0
        self.can_repeat = False
        self.repeat_dt = None
        self.reported_transient_time = None
        self.integrator_changed = True
        self.pattern_changed = False
        self.frozen_loads = False
        self.recorder_changed = False
        self.known_series = Set[Int]()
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
            (transient and Bool(dt) and not builder.analysis_state.static_integrator)
            or (not transient and not dt and (tag == IntegratorTypeTag.LoadControl or path)),
            "session integrator " + integrator.integrator_type,
        )
        self.last_steps = 0
        if self.live and steps == 0:
            return 0
        require(steps > 0, "analyze requires a positive step count")
        if self.opened and self.can_repeat and not self.settings_changed and self.repeat_dt == dt:
            var response = self.solver.repeat(steps)
            self.last_steps = response.steps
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
        var current_pattern = builder.input.pattern
        var current_loads = builder.input.loads.copy()
        var current_element_loads = builder.input.element_loads.copy()
        if self.frozen_loads and not current_pattern.has_pattern:
            builder.patterns_state.removed_pattern = True
        var path_has_run = builder.analysis_state.static_path_has_run
        build_analysis(builder, steps, dt)
        if not self.opened:
            finish_static_analysis(builder)
        var stage = builder.input.stages[0]
        builder.input.stages.clear()
        if (
            tag == IntegratorTypeTag.DisplacementControl
            and stage.pattern.type_tag == PatternTypeTag.Plain
            and stage.pattern.has_pattern
            and len(stage.loads) == 0
            and len(stage.element_loads) == 0
            and len(stage.additional_plain_patterns) == 0
        ):
            builder.analysis_state.static_path_has_run = path_has_run
            builder.analysis_state.current_time = self.time
            builder.analysis_state.steps = 0
            return -2
        require(len(stage.pattern.sp_constraints) == 0, "session prescribed displacements")
        if self.opened:
            if (
                stage.analysis.constraints != self.open_constraints
                and self.can_use_open_constraints(stage.analysis.constraints)
                and len(stage.analysis.supplemental.support_motions) == 0
                and len(stage.prescribed_pressures) == 0
            ):
                stage.analysis.constraints = self.open_constraints
                stage.analysis.constraints_tag = (
                    ConstraintHandlerTag.Plain if self.open_constraints
                    == "Plain" else ConstraintHandlerTag.Transformation
                )
            require(
                stage.analysis.constraints == self.open_constraints
                or stage.analysis.constraints_tag == ConstraintHandlerTag.Penalty,
                "changed session constraint handler",
            )
            for excitation in stage.pattern.excitations:
                require(excitation.initial_velocity == 0.0, "reconfigured UniformExcitation -vel0")
        var recorder_input: Optional[CaseInput] = None
        if not self.opened:
            if len(stage.analysis.supplemental.support_motions) > 0:
                builder.input.stages.append(stage)
            self.open_domain(builder, current_pattern, current_loads^, current_element_loads^)
        else:
            if not self.pattern_changed:
                stage.pattern.has_pattern = False
                stage.additional_plain_patterns.clear()
                stage.loads.clear()
                stage.element_loads.clear()
            if len(builder.patterns_state.tags) != len(self.known_series):
                finish_series(builder)
                for series in builder.input.time_series:
                    if series.tag not in self.known_series:
                        stage.time_series.append(series)
                        self.known_series.add(series.tag)
                swap(stage.time_series_values, builder.input.time_series_values)
                swap(stage.time_series_times, builder.input.time_series_times)
                builder.input.time_series.clear()
            if self.recorder_changed and not self.compute_only:
                recorder_input = recorder_snapshot(builder.input)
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
            stage^,
            resume_integrator=path and not self.integrator_changed,
            refresh_static_reference=self.pattern_changed,
            recorders=recorder_input^,
        )
        self.last_steps = response.steps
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
        self.pattern_changed = False
        self.recorder_changed = False
        return response.status

    def open_domain(
        mut self,
        mut builder: CaseBuilder,
        var current_pattern: PatternInput,
        var current_loads: List[NodalLoadInput],
        var current_element_loads: List[ElementLoadInput],
    ) raises:
        var analysis_settings = builder.input.analysis
        for element in builder.input.elements:
            self.elements[element.id] = element.type
        var recorders = recorder_snapshot(builder.input)
        var input = finish(builder, self.compute_only)
        for series in input.time_series:
            self.known_series.add(series.tag)
        builder.input.elements = input.elements.copy()
        builder.input.materials = input.materials.copy()
        builder.input.analysis = analysis_settings
        builder.input.pattern = current_pattern^
        builder.input.loads = current_loads^
        builder.input.element_loads = current_element_loads^
        builder.input.recorders = recorders.recorders.copy()
        builder.input.recorder_nodes_pool = recorders.recorder_nodes_pool.copy()
        builder.input.recorder_elements_pool = recorders.recorder_elements_pool.copy()
        builder.input.recorder_dofs_pool = recorders.recorder_dofs_pool.copy()
        builder.input.recorder_modes_pool = recorders.recorder_modes_pool.copy()
        builder.input.recorder_sections_pool = recorders.recorder_sections_pool.copy()
        if (
            not self.live
            and builder.analysis_state.static_analysis
            and builder.analysis_state.linear_algorithm
        ):
            builder.input.mp_constraints = input.mp_constraints.copy()
        self.open_constraints = input.analysis.constraints
        self.equivalent_plain_constraints = (
            len(input.mp_constraints) == 0 and len(input.analysis.supplemental.support_motions) == 0
        )
        self.solver.open(input^, self.source, self.output.copy())
        self.opened = True

    def can_use_open_constraints(self, requested: String) -> Bool:
        return requested == self.open_constraints or (
            self.equivalent_plain_constraints
            and requested in ["Plain", "Transformation"]
            and self.open_constraints in ["Plain", "Transformation"]
        )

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
        self.frozen_loads = True
        self.reported_transient_time = None
        self.time = time.or_else(self.time)
        self.settings_changed = True

    def wipe(mut self) raises:
        self.solver.wipe()
        self.elements.clear()
        self.reactions.clear()
        self.modal_count = 0
        self.modal_standard = False
        self.modes_ready = False
        self.last_steps = 0
        self.opened = False
        self.open_constraints = ""
        self.equivalent_plain_constraints = False
        self.can_repeat = False
        self.repeat_dt = None
        self.reported_transient_time = None
        self.failed_increment = None
        self.integrator_changed = True
        self.pattern_changed = False
        self.frozen_loads = False
        self.recorder_changed = False
        self.known_series.clear()
        self.settings_changed = True
        self.time = 0.0

    def eigen(mut self, mut builder: CaseBuilder, interp: Raw, n: Int, words: Words) raises:
        require(self.live, "eigen outside replay mode")
        expect(n >= 2, "eigen expects a mode count")
        var standard = False
        var largest = False
        var sorts_ascending = False
        for i in range(1, n - 1):
            var option = word(words, i).lower()
            require(
                option
                in [
                    "-standard",
                    "-frequency",
                    "-generalized",
                    "-findlargest",
                    "-findsmallest",
                    "-fullgenlapack",
                    "-fullgenlapackeigen",
                    "-symmbandlapack",
                    "-symmbandlapackeigen",
                    "-genbandarpack",
                    "-umfpack",
                    "-superlu",
                    "-profilespd",
                ],
                "eigen option " + option,
            )
            if option in ["-standard", "-frequency", "-generalized"]:
                standard = option == "-standard"
            largest = largest or option == "-findlargest"
            sorts_ascending = sorts_ascending or option in [
                "-fullgenlapack",
                "-fullgenlapackeigen",
                "-symmbandlapack",
                "-symmbandlapackeigen",
            ]
        var count = integer(interp, words, n - 1)
        expect(count > 0, "eigen requires a positive mode count")
        var eigenvalues: List[Float64]
        if not self.opened:
            eigenvalues = solve_eigen(builder, count, standard, largest and not sorts_ascending)
            self.modes_ready = False
        else:
            require(
                standard or not largest or sorts_ascending,
                "largest generalized eigenvalues after analyze",
            )
            eigenvalues = self.solve_session_modes(builder, count, standard)
        self.modal_count = len(eigenvalues)
        self.modal_standard = standard
        self.can_repeat = False
        var values: List[String] = []
        for value in eigenvalues:
            values.append(String(value))
        result(interp, String(" ").join(values))

    def solve_session_modes(
        mut self, builder: CaseBuilder, count: Int, standard: Bool
    ) raises -> List[Float64]:
        var stage = StageInput()
        stage.analysis.type = "modal_eigen"
        stage.analysis.type_tag = AnalysisTypeTag.ModalEigen
        stage.analysis.steps = 1
        stage.analysis.num_modes = count
        stage.analysis.standard_eigen = standard
        stage.analysis.constraints = builder.input.analysis.constraints
        stage.analysis.constraints_tag = builder.input.analysis.constraints_tag
        var values = self.solver.eigen(stage^)
        self.modes_ready = True
        return values^

    def ensure_mode_shapes(mut self, mut builder: CaseBuilder) raises:
        if self.modes_ready or self.modal_count == 0:
            return
        if not self.opened:
            if not builder.analysis_state.has_constraints:
                builder.input.analysis.constraints = "Transformation"
                builder.input.analysis.constraints_tag = ConstraintHandlerTag.Transformation
            promote_plain_constraints(builder)
            finish_series(builder)
            var current_pattern = builder.input.pattern
            var current_loads = builder.input.loads.copy()
            var current_element_loads = builder.input.element_loads.copy()
            self.open_domain(builder, current_pattern, current_loads^, current_element_loads^)
            self.pattern_changed = True
        _ = self.solve_session_modes(builder, self.modal_count, self.modal_standard)
        self.can_repeat = False

    def set_truss_parameter(
        mut self, mut builder: CaseBuilder, interp: Raw, n: Int, words: Words
    ) raises:
        require(
            not self.live
            and builder.analysis_state.static_analysis
            and builder.analysis_state.linear_algorithm
            and not self.frozen_loads
            and len(builder.input.recorders) == 0
            and len(builder.input.mp_constraints) == 0,
            "setParameter outside a linear static truss re-solve",
        )
        require(
            n >= 5 and word(words, 1) == "-value" and word(words, 3) == "-ele",
            "setParameter selection",
        )
        var name = word(words, n - 1)
        require(name in ["A", "rho"], "setParameter " + name)
        var value = number(interp, words, 2)
        require(
            isfinite(value) and (value > 0.0 if name == "A" else value >= 0.0),
            "setParameter nonpositive area or negative density",
        )
        var selected: List[Int] = []
        for i in range(4, n - 1):
            selected.append(integer(interp, words, i))
        var updated = 0
        for i in range(len(builder.input.elements)):
            ref element = builder.input.elements[i]
            require(element.type in ["truss", "corotTruss"], "setParameter non-truss model")
            if len(selected) == 0 or element.id in selected:
                if name == "A":
                    element.area = value
                else:
                    element.rho = value
                updated += 1
        expect(updated > 0, "setParameter matched no truss elements")
        if self.opened:
            self.wipe()
        builder.analysis_state.current_time = 0.0
        builder.analysis_state.load_control_has_run = False

    def handle(
        mut self, mut builder: CaseBuilder, interp: Raw, command: String, n: Int, words: Words
    ) raises:
        if command == "analyze":
            if (
                builder.analysis_state.eigen_initialized_transient
                and not builder.analysis_state.transient_analysis
            ):
                require(n == 3, "analyze arguments after eigen")
                builder.analysis_state.transient_analysis = True
                if not builder.analysis_state.integrator:
                    var integrator = AnalysisInput()
                    integrator.integrator_type = "Newmark"
                    integrator.integrator_tag = IntegratorTypeTag.Newmark
                    integrator.integrator_gamma = 0.5
                    integrator.integrator_beta = 0.25
                    builder.analysis_state.integrator = integrator
                if not builder.analysis_state.has_constraints:
                    builder.input.analysis.constraints = "Transformation"
                    builder.input.analysis.constraints_tag = ConstraintHandlerTag.Transformation
                if builder.analysis_state.numberer == "":
                    builder.analysis_state.numberer = "RCM"
                if not builder.analysis_state.has_system:
                    set_system(builder, "ProfileSPD", [])
            require(n in [2, 3], "analyze expects steps and optional time step")
            var dt: Optional[Float64] = None
            if n == 3:
                dt = number(interp, words, 2)
            result(interp, String(self.analyze(builder, integer(interp, words, 1), dt)))
        elif command == "eigen":
            self.eigen(builder, interp, n, words)
        elif command == "setParameter":
            var name = word(words, n - 1)
            var truss = len(builder.input.elements) > 0
            for element in builder.input.elements:
                truss = truss and element.type in ["truss", "corotTruss"]
            if name == "A" or (name == "rho" and truss):
                self.set_truss_parameter(builder, interp, n, words)
            else:
                var in_pattern = False
                parameters(builder, in_pattern, interp, command, n, words)
                self.settings_changed = True
        elif command == "exit":
            expect(n == 1, "exit takes no arguments")
            result(interp, "")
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
        elif command in [
            "prp",
            "vup",
            "vpn",
            "vrp",
            "projection",
            "plane",
            "port",
            "fill",
            "viewWindow",
            "display",
            "viewPort",
        ]:
            result(interp, "")
        elif command in ["getPID", "getNP"]:
            expect(n == 1, command + " takes no arguments")
            result(interp, "0" if command == "getPID" else "1")
        elif command == "setTime":
            expect(n == 2, "setTime expects one argument")
            self.set_time(number(interp, words, 1))
            set_builder_time(builder, self.time)
        elif command == "loadConst":
            require(n == 1 or (n == 3 and word(words, 1) == "-time"), "loadConst arguments")
            var time: Optional[Float64] = None
            if n == 3:
                time = number(interp, words, 2)
            self.load_const(time)
            builder.input.pattern = PatternInput()
            builder.input.loads.clear()
            builder.input.element_loads.clear()
            builder.patterns_state.earlier_plain.clear()
            builder.patterns_state.active_plain_tag = -1
            set_builder_time(builder, self.time)
        elif command == "remove":
            require(n >= 2, "remove arguments")
            var kind = word(words, 1)
            if kind == "recorders":
                require(n == 2, "remove recorders argument count")
                if self.opened:
                    for recorder in builder.input.recorders:
                        require(recorder.delta_t == 0.0, "changed sampled recorder set")
                    self.solver.remove_recorders()
                builder.input.recorders.clear()
                builder.input.recorder_nodes_pool.clear()
                builder.input.recorder_elements_pool.clear()
                builder.input.recorder_dofs_pool.clear()
                builder.input.recorder_modes_pool.clear()
                builder.input.recorder_sections_pool.clear()
            elif kind in ["node", "element", "ele"]:
                require(False, "remove " + kind + " requires a new domain after analyze")
            elif kind == "loadPattern":
                require(n == 3, "remove loadPattern expects a tag")
                require(not self.frozen_loads, "remove loadPattern with committed constant loads")
                var in_pattern = False
                patterns(builder, in_pattern, interp, command, n, words)
                self.pattern_changed = True
                self.settings_changed = True
            else:
                require(False, "remove " + kind)
        else:
            raise Error("unsupported command")


struct _RecorderGroup(Movable):
    var name: String
    var category: String
    var include_time: Bool
    var files: List[String]
    var lower_force: Bool
    var start_step: Int
    var explicit: List[Tuple[Int, String]]

    def __init__(out self, var name: String, include_time: Bool, start_step: Int):
        self.name = name^
        self.category = ""
        self.include_time = include_time
        self.files = []
        self.lower_force = False
        self.start_step = start_step
        self.explicit = []


def check_recorder_path(name: String) raises:
    require(name != "", "interactive recorder without -file")
    require(not name.startswith("/"), "absolute interactive recorder filename")
    for component in name.split("/"):
        var part = String(component)
        require(part != "" and part != "." and part != "..", "interactive recorder filename")
    for char in name.as_bytes():
        require(
            (UInt8(48) <= char <= UInt8(57))
            or (UInt8(65) <= char <= UInt8(90))
            or (UInt8(97) <= char <= UInt8(122))
            or char in [UInt8(45), UInt8(46), UInt8(47), UInt8(95)],
            "recorder filename for interactive output",
        )


struct _ModalRecorder(Movable):
    var name: String
    var nodes: List[Int]
    var dofs: List[Int]
    var mode: Int
    var include_time: Bool
    var text: String

    def __init__(
        out self,
        var name: String,
        var nodes: List[Int],
        var dofs: List[Int],
        mode: Int,
        include_time: Bool,
    ):
        self.name = name^
        self.nodes = nodes^
        self.dofs = dofs^
        self.mode = mode
        self.include_time = include_time
        self.text = ""


struct _TclSessionScript:
    var builder: CaseBuilder
    var session: TclSession
    var in_pattern: Bool
    var recorder_tag: Int
    var next_recorder_output: Int
    var unsupported: String
    var analyzed: Bool
    var committed_steps: Int
    var domain_replay: Bool
    var output: String
    var scratch: String
    var domain: Int
    var recorder_groups: List[_RecorderGroup]
    var modal_recorders: List[_ModalRecorder]
    var uniform_hinge_elements: Set[Int]
    var queries: Dict[String, String]
    var metadata: List[String]
    var registrations: List[Raw]
    var written_paths: List[String]

    def __init__(
        out self,
        var source: CaseSourceInfo,
        var output: String,
        replay_mode: String,
        compute_only: Bool,
        var scratch: String,
    ):
        self.builder = CaseBuilder()
        self.output = output^
        self.scratch = scratch^
        self.domain = 1
        self.recorder_groups = []
        self.modal_recorders = []
        self.uniform_hinge_elements = Set[Int]()
        self.queries = {}
        self.metadata = []
        self.registrations = []
        self.written_paths = []
        self.session = TclSession(source^, self.scratch + "/1", replay_mode != "", compute_only)
        self.domain_replay = replay_mode == "domains"
        self.in_pattern = False
        self.recorder_tag = 0
        self.next_recorder_output = 0
        self.unsupported = ""
        self.analyzed = False
        self.committed_steps = 0

    def track_modal(mut self, interp: Raw, words: Words, n: Int) raises -> Bool:
        if n < 3 or word(words, 1) != "Node":
            return False
        var response = word(words, n - 1)
        var response_index = n - 1
        var mode = 0
        if not response.startswith("eigen"):
            if n < 4 or word(words, n - 2) != "eigen":
                return False
            response_index = n - 2
            mode = integer(interp, words, n - 1)
        elif response != "eigen":
            var parts = response.split(" ")
            require(len(parts) == 2, "Node eigen recorder mode")
            mode = Int(parts[1])
        require(self.session.live, "Node eigen recorder outside replay mode")
        var name = String()
        var nodes: List[Int] = []
        var dofs: List[Int] = []
        var include_time = False
        var i = 2
        while i < response_index:
            var option = word(words, i)
            i += 1
            if option == "-file":
                require(i < response_index, "Node eigen recorder filename")
                name = word(words, i)
                i += 1
            elif option == "-precision":
                require(i < response_index, "Node eigen recorder precision")
                _ = integer(interp, words, i)
                i += 1
            elif option == "-time" or option == "-load":
                include_time = True
            elif option == "-nodeRange":
                require(i + 1 < response_index, "Node eigen recorder range")
                var first = integer(interp, words, i)
                var last = integer(interp, words, i + 1)
                for tag in range(first, last + 1):
                    nodes.append(tag)
                i += 2
            elif option == "-node" or option == "-nodes" or option == "-dof":
                while i < response_index and not word(words, i).startswith("-"):
                    var id = integer(interp, words, i)
                    if option == "-dof":
                        dofs.append(id)
                    else:
                        nodes.append(id)
                    i += 1
            else:
                require(False, "Node eigen recorder option " + option)
        check_recorder_path(name)
        expect(mode >= 0, "Node eigen recorder mode must be nonnegative")
        if len(nodes) == 0:
            for tag in self.builder.nodes.keys():
                nodes.append(tag)
            sort(nodes)
        if not self.session.compute_only:
            self.modal_recorders.append(_ModalRecorder(name^, nodes^, dofs^, mode, include_time))
        return True

    def sample_modes(mut self, interp: Raw, count: Int) raises:
        if self.session.modal_count == 0 or count <= 0:
            return
        for i in range(len(self.modal_recorders)):
            ref recorder = self.modal_recorders[i]
            var first = recorder.mode if recorder.mode > 0 else 1
            var last = recorder.mode if recorder.mode > 0 else self.session.modal_count
            require(last <= self.session.modal_count, "Node eigen recorder missing mode")
            var text = String()
            for mode in range(first, last + 1):
                var row: List[Float64] = []
                for tag in recorder.nodes:
                    if tag in self.builder.nodes:
                        var values = self.session.solver.node_eigenvector(tag, mode)
                        for dof in recorder.dofs:
                            expect(1 <= dof <= len(values), "Node eigen recorder DOF out of range")
                            row.append(values[dof - 1])
                text += value_list(interp, row, 0, len(row), "%.17g") + "\n"
            for _ in range(count):
                recorder.text += text

    def track_recorder(mut self, words: Words, count: Int, start: Int) raises:
        if self.session.compute_only or start == len(self.builder.input.recorders):
            return
        var name = String()
        var include_time = False
        var series = -1
        for i in range(2, count - 1):
            var flag = word(words, i)
            if flag in ["-file", "-xml"]:
                name = word(words, i + 1)
            elif flag in ["-time", "-load"]:
                include_time = True
            elif flag == "-timeSeries":
                series = Int(word(words, i + 1))
        check_recorder_path(name)
        for i in range(len(self.recorder_groups)):
            require(self.recorder_groups[i].name != name, "reused interactive recorder filename")
        var group = _RecorderGroup(name^, include_time, self.committed_steps)
        for i in range(start, len(self.builder.input.recorders)):
            ref rec = self.builder.input.recorders[i]
            if self.session.live and series >= 0:
                rec.time_series_tag = series
            var stem = "__tcl_recorder_" + String(self.next_recorder_output)
            self.next_recorder_output += 1
            rec.output = stem
            if rec.type_tag in [
                RecorderTypeTag.NodeDisplacement,
                RecorderTypeTag.NodeReaction,
                RecorderTypeTag.NodeVelocity,
                RecorderTypeTag.NodeAcceleration,
                RecorderTypeTag.EnvelopeNodeDisplacement,
                RecorderTypeTag.EnvelopeNodeAcceleration,
            ]:
                var tag = self.builder.input.recorder_nodes_pool[rec.node_offset]
                group.files.append(stem + "_node" + String(tag) + ".out")
                if rec.type_tag == RecorderTypeTag.NodeDisplacement:
                    group.category = "node_displacement"
                elif rec.type_tag == RecorderTypeTag.NodeVelocity:
                    group.category = "node_velocity"
                elif rec.type_tag == RecorderTypeTag.NodeAcceleration:
                    group.category = "node_acceleration"
                elif rec.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement:
                    group.category = "envelope_node_displacement"
                elif rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration:
                    group.category = "envelope_node_acceleration"
                else:
                    group.category = "node_reaction"
            elif rec.type_tag == RecorderTypeTag.Drift:
                group.files.append(
                    stem + "_i" + String(rec.i_node) + "_j" + String(rec.j_node) + ".out"
                )
                group.category = "drift"
            else:
                require(rec.element_count == 1, "interactive recorder " + word(words, count - 1))
                var tag = self.builder.input.recorder_elements_pool[rec.element_offset]
                var filename = stem + "_ele" + String(tag)
                if rec.type_tag in [
                    RecorderTypeTag.SectionForce,
                    RecorderTypeTag.SectionDeformation,
                    RecorderTypeTag.SectionFiberStressStrain,
                ]:
                    require(rec.section_count == 1, "interactive multi-section recorder")
                    var section = self.builder.input.recorder_sections_pool[rec.section_offset]
                    filename += "_sec" + String(section)
                    if rec.type_tag == RecorderTypeTag.SectionForce:
                        group.category = "section_force"
                    elif rec.type_tag == RecorderTypeTag.SectionDeformation:
                        group.category = "section_deformation"
                    else:
                        group.category = "section_fiber_stress_strain"
                elif rec.type_tag == RecorderTypeTag.ElementBasicForce:
                    group.category = "element_basic_force"
                elif rec.type_tag == RecorderTypeTag.ElementLocalForce:
                    group.category = "element_local_force"
                elif rec.type_tag == RecorderTypeTag.ElementDeformation:
                    group.category = "element_deformation"
                elif rec.type_tag == RecorderTypeTag.EnvelopeElementForce:
                    group.category = "envelope_element_force"
                elif rec.type_tag == RecorderTypeTag.EnvelopeElementLocalForce:
                    group.category = "envelope_element_local_force"
                elif rec.type_tag == RecorderTypeTag.QuadStress:
                    group.category = "quad_stress"
                elif rec.type_tag == RecorderTypeTag.QuadStrain:
                    group.category = "quad_strain"
                elif rec.type_tag == RecorderTypeTag.QuadState:
                    group.category = "quad_state"
                elif rec.type_tag == RecorderTypeTag.ElementForce:
                    group.category = "element_force"
                    group.lower_force = self.builder.dimension == 1
                else:
                    require(False, "interactive recorder " + word(words, count - 1))
                group.files.append(filename + ".out")
        self.recorder_groups.append(group^)

    def record_static(mut self, interp: Raw) raises:
        for index in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[index]
            var row: List[Float64] = []
            var active = False
            for rec in self.builder.input.recorders:
                var file = String()
                if rec.type_tag == RecorderTypeTag.NodeDisplacement:
                    var tag = self.builder.input.recorder_nodes_pool[rec.node_offset]
                    file = rec.output + "_node" + String(tag) + ".out"
                elif rec.type_tag == RecorderTypeTag.ElementForce:
                    var tag = self.builder.input.recorder_elements_pool[rec.element_offset]
                    file = rec.output + "_ele" + String(tag) + ".out"
                else:
                    require(False, "explicit static record response")
                if file not in group.files:
                    continue
                active = True
                require(rec.delta_t == 0.0, "explicit static record with -dT")
                if rec.type_tag == RecorderTypeTag.NodeDisplacement:
                    var tag = self.builder.input.recorder_nodes_pool[rec.node_offset]
                    var values: List[Float64] = []
                    if self.session.opened:
                        var response = self.session.solver.node_state(tag)
                        swap(values, response.values)
                    else:
                        values.resize(self.builder.nodes[tag].ndf, 0.0)
                    for i in range(rec.dof_count):
                        var dof = self.builder.input.recorder_dofs_pool[rec.dof_offset + i]
                        row.append(values[dof - 1])
                else:
                    var tag = self.builder.input.recorder_elements_pool[rec.element_offset]
                    var values: List[Float64] = []
                    if self.session.opened:
                        values = self.session.solver.element_response(tag, "element_force")
                        for i in range(len(values)):
                            if not group.lower_force or i % 2 == 0:
                                row.append(values[i])
                    else:
                        values.resize(2 * self.builder.dofs, 0.0)
                        for value in values:
                            row.append(value)
            if active:
                group.explicit.append(
                    (
                        self.committed_steps - group.start_step,
                        value_list(interp, row, 0, len(row), "%.17g") + "\n",
                    )
                )

    def recorder_text(self, interp: Raw, group: _RecorderGroup) raises -> String:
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
        var explicit = 0
        for j in range(len(columns[0]) + 1):
            while explicit < len(group.explicit) and group.explicit[explicit][0] == j:
                buffer += group.explicit[explicit][1]
                explicit += 1
            if j == len(columns[0]):
                break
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
            var fmt = (
                "%.15g" if not self.session.live
                and group.category.startswith("envelope_node_") else "%.17g"
            )
            buffer += value_list(interp, row, 0, len(row), fmt) + "\n"
        return buffer^

    def scratch_path(self, name: String) raises -> String:
        require(name != "" and not name.startswith("/") and not name.startswith("|"), "open path")
        for component in name.split("/"):
            require(String(component) != "..", "open path outside the script directory")
        return self.scratch + "/io/" + name

    def writable_path(mut self, name: String, mode: String) raises -> String:
        var path = self.scratch_path(name)
        for i in range(len(self.recorder_groups)):
            require(self.recorder_groups[i].name != name, "open for writing over a recorder")
        make_output_dir(dirname(path))
        if mode != "w" and not Path(path).exists():
            var original = Path(self.session.source.case_dir + "/" + name)
            if original.exists():
                Path(path).write_text(original.read_text())
        if name not in self.written_paths:
            self.written_paths.append(name.copy())
        return path

    def readable_path(mut self, interp: Raw, name: String) raises -> String:
        for i in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[i]
            if group.name != name:
                continue
            if self.session.opened:
                self.session.solver.flush_recorders()
            var path = self.session.output + "/published/" + name
            make_output_dir(dirname(path))
            Path(path).write_text(self.recorder_text(interp, group))
            return path
        var scratch = self.scratch_path(name)
        if Path(scratch).exists():
            return scratch
        return self.session.source.case_dir + "/" + name

    def finish_domain(mut self, interp: Raw) raises:
        self.session.wipe()
        for group_index in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[group_index]
            var buffer = self.recorder_text(interp, group)
            var relative = group.name.copy()
            if self.session.live:
                var folder = "__strut_domains/" + String(self.domain)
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
            var destination = self.output + "/" + relative
            make_output_dir(dirname(destination))
            Path(destination).write_text(buffer)
        for i in range(len(self.modal_recorders)):
            ref recorder = self.modal_recorders[i]
            var relative = "__strut_domains/" + String(self.domain) + "/" + recorder.name
            var destination = self.output + "/" + relative
            make_output_dir(dirname(destination))
            Path(destination).write_text(recorder.text)
            self.metadata.append(
                '"'
                + relative
                + '": {"category": "modal_eigen", "include_time": '
                + ("true" if recorder.include_time else "false")
                + "}"
            )
        self.modal_recorders.clear()
        self.uniform_hinge_elements.clear()
        self.recorder_groups.clear()
        self.committed_steps = 0
        self.domain += 1
        self.session.output = self.scratch + "/" + String(self.domain)

    def finish_output(mut self) raises:
        if not self.session.live:
            for name in self.written_paths:
                if name.endswith(".out") and Path(self.scratch_path(name)).exists():
                    var destination = self.output + "/" + name
                    make_output_dir(dirname(destination))
                    Path(destination).write_text(Path(self.scratch_path(name)).read_text())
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


@fieldwise_init
struct _RegisteredCommand(Movable):
    var state: Raw
    var name: String


def _release_command(context: Raw):
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    registration.unsafe_deinit_pointee()
    registration.unsafe_free()


comptime BuilderCommand = def(mut CaseBuilder, mut Bool, Raw, String, Int, Words) thin raises


def _builder_callback[
    handle: BuilderCommand, controls: Bool = False
](context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    if command == "strut_begin_pattern" or command == "::strut_begin_pattern":
        command = "pattern"
    elif command == "strut_end_pattern":
        command = "::strut_end_pattern"
    elif command == "strut_session_time_series":
        command = "timeSeries"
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
            state[].next_recorder_output = 0
        elif state[].session.opened and command not in ["print", "getNDM"]:
            require(
                (
                    controls
                    and (
                        command != "constraints"
                        or (count >= 2 and state[].session.can_use_open_constraints(word(words, 1)))
                    )
                )
                or command in ["recorder", "pattern", "timeSeries", "::strut_end_pattern"]
                or (
                    state[].in_pattern
                    and command
                    in ["load", "eleLoad", "groundMotion", "imposedMotion", "imposedSupportMotion"]
                ),
                command + " after the session opened",
            )
            if command == "recorder":
                for recorder in state[].builder.input.recorders:
                    require(recorder.delta_t == 0.0, "changed sampled recorder set")
            if command == "timeSeries" and count > 2:
                var tag = integer(interp, words, 2)
                require(tag not in state[].session.known_series, "time-series tag reassigned")
        if command == "recorder" and state[].track_modal(interp, words, Int(count)):
            result(interp, String(state[].recorder_tag))
            state[].recorder_tag += 1
            return 0
        if command == "element" and count >= 2:
            var kind = word(words, 1)
            if kind == "beamWithHinges" and state[].builder.dimension == 3:
                var tag = add_uniform_elastic_hinge_beam(state[].builder, interp, Int(count), words)
                state[].uniform_hinge_elements.add(tag)
                return 0
            if count == 6 and kind.lower() in ["truss", "corottruss"]:
                prepare_truss_section(state[].builder, integer(interp, words, 5))
        if len(state[].uniform_hinge_elements) > 0:
            if command == "eleLoad":
                require(False, "eleLoad with a lowered 3D beamWithHinges")
            if command == "recorder" and count > 3 and word(words, 1) == "Element":
                for i in range(2, Int(count)):
                    require(
                        word(words, i) != "section",
                        "section recorder with a lowered 3D beamWithHinges",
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
            state[].session.recorder_changed = True
            state[].session.settings_changed = True
            result(interp, String(state[].recorder_tag))
            state[].recorder_tag += 1
        if command in ["pattern", "timeSeries", "::strut_end_pattern"]:
            state[].session.pattern_changed = True
            state[].session.settings_changed = True
        return 0
    except error:
        return state[].fail(interp, command, error)


def _session_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    if command.startswith("::"):
        var unqualified = String(command[byte=2:])
        command = unqualified^
    try:
        if command == "initialize" or command == "record":
            expect(count == 1, command + " takes no arguments")
            require(
                state[].session.live and not state[].builder.analysis_state.transient_analysis,
                command + " outside static live analysis",
            )
            state[].record_static(interp)
            if len(state[].modal_recorders) > 0:
                state[].session.ensure_mode_shapes(state[].builder)
            state[].sample_modes(interp, 1)
            result(interp, "")
            return 0
        if command == "nodeEigenvector":
            expect(
                count == 3 or count == 4, "nodeEigenvector expects a node, mode and optional DOF"
            )
            var tag = integer(interp, words, 1)
            var mode = integer(interp, words, 2)
            if state[].session.modal_count > 0 and len(state[].modal_recorders) > 0:
                state[].session.ensure_mode_shapes(state[].builder)
                var values = state[].session.solver.node_eigenvector(tag, mode)
                var dof = optional_integer(interp, words, Int(count), 3, 0)
                expect(0 <= dof <= len(values), "nodeEigenvector DOF out of range")
                result(
                    interp,
                    value_list(
                        interp,
                        values,
                        dof - 1 if dof > 0 else 0,
                        1 if dof > 0 else len(values),
                        "%.17g",
                    ),
                )
            else:
                var values: List[String] = []
                for _ in range(1 if count == 4 else state[].builder.dofs):
                    values.append("1.0")
                result(interp, String(" ").join(values))
            return 0
        if command == "remove":
            require(len(state[].modal_recorders) == 0, "remove with modal recorders")
        if command == "analyze" and len(state[].modal_recorders) > 0:
            state[].session.ensure_mode_shapes(state[].builder)
        state[].session.handle(state[].builder, interp, command, Int(count), words)
        if command == "eigen":
            state[].analyzed = True
        if command == "analyze":
            state[].analyzed = True
            state[].committed_steps += state[].session.last_steps
            var status = result_string(interp)
            state[].sample_modes(interp, state[].session.last_steps)
            result(interp, status)
            if state[].domain_replay:
                require(result_string(interp) == "0", "failed analysis during domains replay")
                return 0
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


def _file_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    try:
        if command == "strut_session_write_path":
            expect(count == 3, "open expects a path and mode")
            result(interp, state[].writable_path(word(words, 1), word(words, 2)))
            return 0
        expect(count == 2, "expected a path")
        var name = word(words, 1)
        if command == "strut_session_delete_path":
            var target = state[].scratch_path(name)
            var original = Path(state[].session.source.case_dir + "/" + name)
            require(not original.exists(), "file delete of a source fixture")
            result(interp, target)
            return 0
        if command == "strut_session_series_path":
            # An unchanged path still uses the shared time-series resolver's
            # source-relative and parent-directory lookup.
            if name.startswith("/"):
                result(interp, name)
            else:
                var scratch = state[].scratch_path(name)
                if not Path(scratch).exists():
                    result(interp, name)
                else:
                    var text = Path(scratch).read_text()
                    var parts = text.split("*** End Data ***")
                    if len(parts) > 1:
                        var numeric = scratch + ".strut-values"
                        Path(numeric).write_text(String(parts[0]))
                        result(interp, numeric)
                    else:
                        result(interp, scratch)
            return 0
        if command == "strut_session_mkdir":
            require(name != "" and not name.startswith("/"), "file mkdir path")
            for component in name.split("/"):
                var part = String(component)
                require(part != "..", "file mkdir outside the output directory")
            make_output_dir(state[].scratch_path(name))
            result(interp, "")
        else:
            result(interp, state[].readable_path(interp, name))
        return 0
    except error:
        return state[].fail(interp, "file" if command == "strut_session_mkdir" else "open", error)


def _unsupported_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    if command in ["unknown", "::unknown"] and count > 1:
        command = word(words, 1)
    if command == "strut_unsupported_session":
        return state[].fail(interp, word(words, 1), Error("unsupported session form"))
    if command == "strut_unsupported_file":
        return state[].fail(interp, "file", Error("unsupported subcommand " + word(words, 1)))
    return state[].fail(interp, command, Error("unsupported command"))


def _register(interp: Raw, context: Raw, callback: Command, names: List[String]):
    for name in names:
        var registration = unsafe_alloc[_RegisteredCommand](1)
        registration.unsafe_write(_RegisteredCommand(context, name.copy()))
        var raw = registration.unsafe_bitcast[UInt8]()
        context.unsafe_bitcast[_TclSessionScript]()[].registrations.append(raw)
        register(interp, name, callback, raw)


def _remove_session_file(path: Raw, _stat: Raw, _kind: Int32, _entry: Raw) -> Int32:
    return external_call["remove", Int32](path)


def run_tcl_session_script(
    input_path: String, output_path: String, replay_mode: String, compute_only: Bool = False
) raises:
    if replay_mode not in ["live", "domains", ""]:
        raise Error("unsupported: replay mode " + replay_mode)
    var temp_dir = getenv("TMPDIR")
    if temp_dir == "":
        temp_dir = "/tmp"
    var template = temp_dir + "/strut-native-session-XXXXXX"
    var pattern = template.as_c_string_span()
    var created = external_call["mkdtemp", Raw](pattern.ptr())
    if Int(created) == 0:
        raise Error("could not create a temporary Tcl session directory")
    var scratch = tcl_string(created)
    try:
        _run_tcl_session_script(input_path, output_path, replay_mode, compute_only, scratch)
    finally:
        var remove_file: def(Raw, Raw, Int32, Raw) thin -> Int32 = _remove_session_file
        # FTW_DEPTH removes children first. FTW_PHYS prevents following symlinks.
        var directory = scratch.as_c_string_span()
        _ = external_call["nftw", Int32](directory.ptr(), remove_file, Int32(16), Int32(9))


def _run_tcl_session_script(
    input_path: String,
    output_path: String,
    replay_mode: String,
    compute_only: Bool,
    scratch: String,
) raises:
    var script = realpath(input_path)
    var state = _TclSessionScript(
        CaseSourceInfo(script.copy(), dirname(script)),
        output_path.copy(),
        replay_mode.copy(),
        compute_only,
        scratch.copy(),
    )
    var interp = create_interpreter()
    var context = Raw(unsafe_from_address=Int(Pointer(to=state)))
    try:
        var setup = """
            proc strut_session_series_args {args} {
                foreach flag {-filePath -fileTime} {
                    set i [lsearch -exact $args $flag]
                    if {$i >= 0 && $i + 1 < [llength $args]} {
                        incr i
                        lset args $i [strut_session_series_path [lindex $args $i]]
                    }
                }
                return $args
            }
            proc timeSeries {kind tag args} {
                if {$kind eq "Path"} {
                    set args [strut_session_series_args {*}$args]
                }
                return [strut_session_time_series $kind $tag {*}$args]
            }
            proc strut_session_pattern {kind args} {
                if {$kind eq "UniformExcitation"} {
                    set i [lsearch -exact $args -accel]
                    if {$i >= 0 && $i + 1 < [llength $args]} {
                        incr i
                        set spec [lindex $args $i]
                        if {[lindex $spec 0] eq "Path"} {
                            lset args $i [strut_session_series_args {*}$spec]
                        }
                    }
                }
                if {$kind eq "MultipleSupport" && [llength $args] == 2} {
                    lassign $args tag body
                    strut_begin_pattern $kind $tag
                    try {
                        uplevel 1 $body
                    } finally {
                        strut_end_pattern
                    }
                    return {}
                }
                if {$kind ne "Plain" || [llength $args] != 3} {
                    return [strut_begin_pattern $kind {*}$args]
                }
                lassign $args tag series body
                if {[lindex $series 0] eq "Path"} {
                    set series [strut_session_series_args {*}$series]
                }
                strut_begin_pattern $kind $tag $series
                try {
                    uplevel 1 $body
                } finally {
                    strut_end_pattern
                }
            }
            interp alias {} pattern {} strut_session_pattern
            rename file ::strut_session_file
            proc file {subcommand args} {
                if {$subcommand eq "delete"} {
                    set force [expr {[lindex $args 0] eq "-force"}]
                    foreach name [lrange $args $force end] {
                        set target [strut_session_delete_path $name]
                        ::strut_session_file delete {*}[lrange {-force} 0 [expr {$force-1}]] $target
                    }
                    return {}
                }
                if {$subcommand eq "mkdir" && [llength $args] == 1} {
                    return [strut_session_mkdir {*}$args]
                }
                if {$subcommand eq "exists" && [llength $args] == 1} {
                    return [::strut_session_file exists [strut_session_read_path {*}$args]]
                }
                if {$subcommand ni {dirname tail join extension rootname normalize split pathtype}} {
                    return [strut_unsupported_file $subcommand]
                }
                tailcall ::strut_session_file $subcommand {*}$args
            }
            rename open ::strut_session_open
            rename read ::strut_session_read
            rename close ::strut_session_close
            rename gets ::strut_session_gets
            namespace eval ::strut_session {variable readPaths {}}
            proc open {path {mode r}} {
                if {$mode eq "r"} {
                    set resolved [strut_session_read_path $path]
                    if {![::strut_session_file isfile $resolved]} {
                        return [strut_unsupported_session "open missing file $path"]
                    }
                } elseif {$mode in {w a a+}} {
                    set resolved [strut_session_write_path $path $mode]
                } else {
                    return [strut_unsupported_session "open mode $mode"]
                }
                set chan [::strut_session_open $resolved $mode]
                dict set ::strut_session::readPaths $chan $path
                return $chan
            }
            proc read {args} {
                set index [expr {[lindex $args 0] eq "-nonewline"}]
                set chan [lindex $args $index]
                if {![dict exists $::strut_session::readPaths $chan]} {
                    return [strut_unsupported_session "read channel $chan"]
                }
                strut_session_read_path [dict get $::strut_session::readPaths $chan]
                tailcall ::strut_session_read {*}$args
            }
            proc gets {chan args} {
                if {![dict exists $::strut_session::readPaths $chan]} {
                    return [strut_unsupported_session "gets channel $chan"]
                }
                strut_session_read_path [dict get $::strut_session::readPaths $chan]
                tailcall ::strut_session_gets $chan {*}$args
            }
            proc close {chan} {
                if {![dict exists $::strut_session::readPaths $chan]} {
                    return [strut_unsupported_session "close channel $chan"]
                }
                ::strut_session_close $chan
                dict unset ::strut_session::readPaths $chan
                return {}
            }
            rename source ::strut_session_source
            proc source {path} {
                set resolved $path
                if {[file pathtype $path] eq "relative"} {
                    set resolved [strut_session_series_path $path]
                    if {$resolved eq $path && [info script] ne ""} {
                        set resolved [file join [file dirname [info script]] $path]
                    }
                }
                if {![::strut_session_file isfile $resolved]} {
                    return [strut_unsupported_session "source missing file $path"]
                }
                uplevel 1 [list ::strut_session_source -encoding utf-8 $resolved]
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
                "exec",
                "interp",
                "loadTk",
                "socket",
                "strut_unsupported_file",
                "strut_unsupported_session",
            ],
        )
        _register(
            interp,
            context,
            _file_callback,
            [
                "strut_session_mkdir",
                "strut_session_read_path",
                "strut_session_write_path",
                "strut_session_series_path",
                "strut_session_delete_path",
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
        _register(interp, context, _builder_callback[parameters, True], ["updateMaterialStage"])
        _register(
            interp, context, _builder_callback[sections], ["section", "patch", "layer", "fiber"]
        )
        _register(interp, context, _builder_callback[friction], ["frictionModel"])
        _register(
            interp,
            context,
            _builder_callback[elements],
            ["element", "beamIntegration", "block2D", "block3D", "damageModel"],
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
                "strut_session_time_series",
                "strut_begin_pattern",
                "strut_end_pattern",
                "groundMotion",
                "imposedMotion",
                "imposedSupportMotion",
            ],
        )
        _register(interp, context, _builder_callback[loads], ["load", "eleLoad", "sp"])
        _register(
            interp,
            context,
            _builder_callback[parameters, True],
            ["parameter", "updateParameter"],
        )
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
                "modalDamping",
            ],
        )
        _register(
            interp,
            context,
            _session_callback,
            [
                "analyze",
                "eigen",
                "nodeEigenvector",
                "exit",
                "setParameter",
                "initialize",
                "record",
                "nodeDisp",
                "nodeVel",
                "nodeAccel",
                "nodeReaction",
                "reactions",
                "getTime",
                "getPID",
                "getNP",
                "prp",
                "vup",
                "vpn",
                "vrp",
                "projection",
                "plane",
                "port",
                "fill",
                "viewWindow",
                "display",
                "viewPort",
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
        for registration in state.registrations:
            _release_command(registration)
