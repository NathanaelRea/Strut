from engine_api.builder.modal import solve_eigen
from std.collections import Set
from std.math import isfinite
from engine_api.builder.analysis import analyze as build_analysis, finish_static_analysis
from engine_api.builder.model import finish
from engine_api.case_builder import CaseBuilder
from engine_api.session import CaseSession
from strut_io import CaseSourceInfo
from solver.run_case.input_types import (
    AnalysisInput,
    CaseInput,
    ElementLoadInput,
    NodalLoadInput,
    StageInput,
    PatternInput,
    SectionInput,
)
from engine_api.builder.patterns import finish_series
from engine_api.builder.analysis import (
    set_time as set_builder_time,
    promote_plain_constraints,
    set_system,
)
from tag_types import AnalysisTypeTag, ConstraintHandlerTag, IntegratorTypeTag, PatternTypeTag
from .args import CommandArgs, expect, optional_integer, require
from .commands.parameters import handle as parameters
from .commands.patterns import handle as patterns
from .commands.session_elements import prepare_truss_section, add_uniform_elastic_hinge_beam
from .commands.queries import node_response, element_response
from .dispatch import changes_settings, dispatch_builder
from .host import CommandHost, DefaultHost
from .reply import Reply, numeric_reply
from .state import CommandState, begin_fiber_section, end_fiber_section


def recorder_snapshot(input: CaseInput) -> CaseInput:
    var copy = CaseInput()
    copy.recorders = input.recorders.copy()
    copy.recorder_nodes_pool = input.recorder_nodes_pool.copy()
    copy.recorder_elements_pool = input.recorder_elements_pool.copy()
    copy.recorder_dofs_pool = input.recorder_dofs_pool.copy()
    copy.recorder_modes_pool = input.recorder_modes_pool.copy()
    copy.recorder_sections_pool = input.recorder_sections_pool.copy()
    return copy^


struct OpenSeesSession:
    var builder: CaseBuilder
    var commands: CommandState
    var recorder_tag: Int
    var uniform_hinge_elements: Set[Int]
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
        out self,
        var source: CaseSourceInfo,
        var output: String,
        live: Bool = True,
        compute_only: Bool = False,
        scoped_patterns: Bool = False,
    ):
        self.builder = CaseBuilder()
        self.commands = CommandState(scoped_patterns)
        self.recorder_tag = 0
        self.uniform_hinge_elements = Set[Int]()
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

    def analyze(mut self, steps: Int, dt: Optional[Float64]) raises -> Int:
        expect(
            self.builder.analysis_state.static_analysis
            or self.builder.analysis_state.transient_analysis,
            "analysis type must be set before analyze",
        )
        expect(Bool(self.builder.analysis_state.integrator), "analysis requires an integrator")
        var integrator = self.builder.analysis_state.integrator.value()
        var tag = integrator.integrator_tag
        var transient = self.builder.analysis_state.transient_analysis
        var path = tag in [
            IntegratorTypeTag.DisplacementControl,
            IntegratorTypeTag.HSConstraint,
            IntegratorTypeTag.ArcLength,
            IntegratorTypeTag.ArcLength1,
            IntegratorTypeTag.MinUnbalDispNorm,
            IntegratorTypeTag.EQPath,
        ]
        require(
            (transient and Bool(dt) and not self.builder.analysis_state.static_integrator)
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
            self.builder.analysis_state.current_time = self.time
            self.can_repeat = response.status == 0
            if (
                not self.can_repeat
                and tag == IntegratorTypeTag.LoadControl
                and response.increment != 0.0
            ):
                self.failed_increment = response.increment
                self.failed_iterations = response.iterations
            return response.status
        self.builder.analysis_state.current_time = self.time
        var current_pattern = self.builder.input.pattern
        var current_loads = self.builder.input.loads.copy()
        var current_element_loads = self.builder.input.element_loads.copy()
        if self.frozen_loads and not current_pattern.has_pattern:
            self.builder.patterns_state.removed_pattern = True
        var path_has_run = self.builder.analysis_state.static_path_has_run
        build_analysis(self.builder, steps, dt)
        if not self.opened:
            finish_static_analysis(self.builder)
        var stage = self.builder.input.stages[0]
        self.builder.input.stages.clear()
        if (
            tag == IntegratorTypeTag.DisplacementControl
            and stage.pattern.type_tag == PatternTypeTag.Plain
            and stage.pattern.has_pattern
            and len(stage.loads) == 0
            and len(stage.element_loads) == 0
            and len(stage.additional_plain_patterns) == 0
        ):
            self.builder.analysis_state.static_path_has_run = path_has_run
            self.builder.analysis_state.current_time = self.time
            self.builder.analysis_state.steps = 0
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
                self.builder.input.stages.append(stage)
            self.open_domain(current_pattern, current_loads^, current_element_loads^)
        else:
            if not self.pattern_changed:
                stage.pattern.has_pattern = False
                stage.additional_plain_patterns.clear()
                stage.loads.clear()
                stage.element_loads.clear()
            if len(self.builder.patterns_state.tags) != len(self.known_series):
                finish_series(self.builder)
                for series in self.builder.input.time_series:
                    if series.tag not in self.known_series:
                        stage.time_series.append(series)
                        self.known_series.add(series.tag)
                swap(stage.time_series_values, self.builder.input.time_series_values)
                swap(stage.time_series_times, self.builder.input.time_series_times)
                self.builder.input.time_series.clear()
            if self.recorder_changed and not self.compute_only:
                recorder_input = recorder_snapshot(self.builder.input)
        self.builder.analysis_state.steps = 0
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
        self.builder.analysis_state.current_time = self.time
        self.builder.analysis_state.load_control_has_run = (
            tag == IntegratorTypeTag.LoadControl and (response.status == 0 or response.steps > 0)
        )
        self.settings_changed = False
        self.integrator_changed = False
        self.pattern_changed = False
        self.recorder_changed = False
        return response.status

    def open_domain(
        mut self,
        var current_pattern: PatternInput,
        var current_loads: List[NodalLoadInput],
        var current_element_loads: List[ElementLoadInput],
    ) raises:
        var analysis_settings = self.builder.input.analysis
        for element in self.builder.input.elements:
            self.elements[element.id] = element.type
        var recorders = recorder_snapshot(self.builder.input)
        var input = finish(self.builder, self.compute_only)
        for series in input.time_series:
            self.known_series.add(series.tag)
        self.builder.input.elements = input.elements.copy()
        self.builder.input.materials = input.materials.copy()
        self.builder.input.analysis = analysis_settings
        self.builder.input.pattern = current_pattern^
        self.builder.input.loads = current_loads^
        self.builder.input.element_loads = current_element_loads^
        self.builder.input.recorders = recorders.recorders.copy()
        self.builder.input.recorder_nodes_pool = recorders.recorder_nodes_pool.copy()
        self.builder.input.recorder_elements_pool = recorders.recorder_elements_pool.copy()
        self.builder.input.recorder_dofs_pool = recorders.recorder_dofs_pool.copy()
        self.builder.input.recorder_modes_pool = recorders.recorder_modes_pool.copy()
        self.builder.input.recorder_sections_pool = recorders.recorder_sections_pool.copy()
        if (
            not self.live
            and self.builder.analysis_state.static_analysis
            and self.builder.analysis_state.linear_algorithm
        ):
            self.builder.input.mp_constraints = input.mp_constraints.copy()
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

    def close_domain(mut self) raises:
        self.solver.wipe()
        self.uniform_hinge_elements.clear()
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

    def eigen[A: CommandArgs](mut self, args: A) raises -> Reply:
        var n = args.count()
        require(self.live, "eigen outside replay mode")
        expect(n >= 2, "eigen expects a mode count")
        var standard = False
        var largest = False
        var sorts_ascending = False
        for i in range(1, n - 1):
            var option = args.word(i).lower()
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
        var count = args.integer(n - 1)
        expect(count > 0, "eigen requires a positive mode count")
        var eigenvalues: List[Float64]
        if not self.opened:
            eigenvalues = solve_eigen(
                self.builder, count, standard, largest and not sorts_ascending
            )
            self.modes_ready = False
        else:
            require(
                standard or not largest or sorts_ascending,
                "largest generalized eigenvalues after analyze",
            )
            eigenvalues = self.solve_session_modes(count, standard)
        self.modal_count = len(eigenvalues)
        self.modal_standard = standard
        self.can_repeat = False
        return Reply(eigenvalues^)

    def solve_session_modes(mut self, count: Int, standard: Bool) raises -> List[Float64]:
        var stage = StageInput()
        stage.analysis.type = "modal_eigen"
        stage.analysis.type_tag = AnalysisTypeTag.ModalEigen
        stage.analysis.steps = 1
        stage.analysis.num_modes = count
        stage.analysis.standard_eigen = standard
        stage.analysis.constraints = self.builder.input.analysis.constraints
        stage.analysis.constraints_tag = self.builder.input.analysis.constraints_tag
        var values = self.solver.eigen(stage^)
        self.modes_ready = True
        return values^

    def ensure_mode_shapes(mut self) raises:
        if self.modes_ready or self.modal_count == 0:
            return
        if not self.opened:
            if not self.builder.analysis_state.has_constraints:
                self.builder.input.analysis.constraints = "Transformation"
                self.builder.input.analysis.constraints_tag = ConstraintHandlerTag.Transformation
            promote_plain_constraints(self.builder)
            finish_series(self.builder)
            var current_pattern = self.builder.input.pattern
            var current_loads = self.builder.input.loads.copy()
            var current_element_loads = self.builder.input.element_loads.copy()
            self.open_domain(current_pattern, current_loads^, current_element_loads^)
            self.pattern_changed = True
        _ = self.solve_session_modes(self.modal_count, self.modal_standard)
        self.can_repeat = False

    def set_truss_parameter[A: CommandArgs](mut self, args: A) raises:
        var n = args.count()
        require(
            not self.live
            and self.builder.analysis_state.static_analysis
            and self.builder.analysis_state.linear_algorithm
            and not self.frozen_loads
            and len(self.builder.input.recorders) == 0
            and len(self.builder.input.mp_constraints) == 0,
            "setParameter outside a linear static truss re-solve",
        )
        require(
            n >= 5 and args.word(1) == "-value" and args.word(3) == "-ele",
            "setParameter selection",
        )
        var name = args.word(n - 1)
        require(name in ["A", "rho"], "setParameter " + name)
        var value = args.number(2)
        require(
            isfinite(value) and (value > 0.0 if name == "A" else value >= 0.0),
            "setParameter nonpositive area or negative density",
        )
        var selected: List[Int] = []
        for i in range(4, n - 1):
            selected.append(args.integer(i))
        var updated = 0
        for i in range(len(self.builder.input.elements)):
            ref element = self.builder.input.elements[i]
            require(element.type in ["truss", "corotTruss"], "setParameter non-truss model")
            if len(selected) == 0 or element.id in selected:
                if name == "A":
                    element.area = value
                else:
                    element.rho = value
                updated += 1
        expect(updated > 0, "setParameter matched no truss elements")
        if self.opened:
            self.close_domain()
        self.builder.analysis_state.current_time = 0.0
        self.builder.analysis_state.load_control_has_run = False

    def dispatch_session[
        A: CommandArgs, H: CommandHost
    ](mut self, command: String, args: A, host: H) raises -> Reply:
        var n = args.count()
        if command == "analyze":
            if (
                self.builder.analysis_state.eigen_initialized_transient
                and not self.builder.analysis_state.transient_analysis
            ):
                require(n == 3, "analyze arguments after eigen")
                self.builder.analysis_state.transient_analysis = True
                if not self.builder.analysis_state.integrator:
                    var integrator = AnalysisInput()
                    integrator.integrator_type = "Newmark"
                    integrator.integrator_tag = IntegratorTypeTag.Newmark
                    integrator.integrator_gamma = 0.5
                    integrator.integrator_beta = 0.25
                    self.builder.analysis_state.integrator = integrator
                if not self.builder.analysis_state.has_constraints:
                    self.builder.input.analysis.constraints = "Transformation"
                    self.builder.input.analysis.constraints_tag = (
                        ConstraintHandlerTag.Transformation
                    )
                if self.builder.analysis_state.numberer == "":
                    self.builder.analysis_state.numberer = "RCM"
                if not self.builder.analysis_state.has_system:
                    set_system(self.builder, "ProfileSPD", [])
            require(n in [2, 3], "analyze expects steps and optional time step")
            var dt: Optional[Float64] = None
            if n == 3:
                dt = args.number(2)
            return Reply(self.analyze(args.integer(1), dt))
        elif command == "eigen":
            return self.eigen(args)
        elif command == "setParameter":
            var name = args.word(n - 1)
            var truss = len(self.builder.input.elements) > 0
            for element in self.builder.input.elements:
                truss = truss and element.type in ["truss", "corotTruss"]
            if name == "A" or (name == "rho" and truss):
                self.set_truss_parameter(args)
            else:
                var reply = parameters(self.builder, command, args)
                self.settings_changed = True
                return reply^
        elif command == "exit":
            expect(n == 1, "exit takes no arguments")
            return Reply(clear=True)
        elif command in ["nodeDisp", "nodeVel", "nodeAccel", "nodeReaction"]:
            expect(n >= 2, "node query requires an existing node")
            var tag = args.integer(1)
            expect(tag in self.builder.nodes, "unknown node " + String(tag))
            var dofs = self.builder.nodes[tag].ndf
            if command == "nodeReaction":
                expect(2 <= n <= 3, "nodeReaction expects an optional DOF")
                var dof = optional_integer(args, n, 2, 0)
                expect(dof <= dofs, "nodeReaction DOF out of range")
                var values: List[Float64] = []
                if tag in self.reactions:
                    values = self.reactions[tag].copy()
                else:
                    values.resize(dofs, 0.0)
                return numeric_reply(values, dof - 1 if dof > 0 else 0, dofs, dof > 0)
            return node_response(self.solver, command, n, args, dofs, self.opened)
        elif command == "nodeEigenvector":
            expect(n in [3, 4], "nodeEigenvector expects a node, mode and optional DOF")
            var tag = args.integer(1)
            var mode = args.integer(2)
            self.ensure_mode_shapes()
            var values = self.solver.node_eigenvector(tag, mode)
            var dof = optional_integer(args, n, 3, 0)
            expect(0 <= dof <= len(values), "nodeEigenvector DOF out of range")
            return numeric_reply(values, dof - 1 if dof > 0 else 0, len(values), dof > 0)
        elif command == "reactions":
            require(n == 1, "reactions with inertia or Rayleigh damping")
            self.reactions.clear()
            if self.opened:
                var forces = self.solver.reactions()
                var tags: List[Int] = []
                for tag in self.builder.nodes.keys():
                    tags.append(tag)
                sort(tags)
                var width = len(forces) // len(tags)
                for i in range(len(tags)):
                    var values: List[Float64] = []
                    for j in range(self.builder.nodes[tags[i]].ndf):
                        values.append(forces[i * width + j])
                    self.reactions[tags[i]] = values^
        elif command in ["eleForce", "eleResponse"]:
            require(self.opened, command + " before analyze")
            expect(n >= 2, command + " expects an element")
            var tag = args.integer(1)
            expect(tag in self.elements, "unknown element " + String(tag))
            return element_response(
                self.solver, command, n, args, self.builder.dimension, self.elements[tag], self.live
            )
        elif command == "getTime":
            require(n == 1, "getTime argument count")
            return Reply(self.reported_transient_time.or_else(self.time))
        elif command in ["initialize", "record"]:
            expect(n == 1, command + " takes no arguments")
            require(
                self.live and not self.builder.analysis_state.transient_analysis,
                command + " outside static live analysis",
            )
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
            return Reply(clear=True)
        elif command in ["getPID", "getNP"]:
            expect(n == 1, command + " takes no arguments")
            return Reply(0 if command == "getPID" else 1)
        elif command == "setTime":
            expect(n == 2, "setTime expects one argument")
            self.set_time(args.number(1))
            set_builder_time(self.builder, self.time)
        elif command == "loadConst":
            require(n == 1 or (n == 3 and args.word(1) == "-time"), "loadConst arguments")
            var time: Optional[Float64] = None
            if n == 3:
                time = args.number(2)
            self.load_const(time)
            self.builder.input.pattern = PatternInput()
            self.builder.input.loads.clear()
            self.builder.input.element_loads.clear()
            self.builder.patterns_state.earlier_plain.clear()
            self.builder.patterns_state.active_plain_tag = -1
            if not self.commands.scoped_patterns:
                self.commands.end_pattern(self.builder)
            set_builder_time(self.builder, self.time)
        elif command == "remove":
            require(n >= 2, "remove arguments")
            var kind = args.word(1)
            if kind == "recorders":
                require(n == 2, "remove recorders argument count")
                if self.opened:
                    for recorder in self.builder.input.recorders:
                        require(recorder.delta_t == 0.0, "changed sampled recorder set")
                    self.solver.remove_recorders()
                self.builder.input.recorders.clear()
                self.builder.input.recorder_nodes_pool.clear()
                self.builder.input.recorder_elements_pool.clear()
                self.builder.input.recorder_dofs_pool.clear()
                self.builder.input.recorder_modes_pool.clear()
                self.builder.input.recorder_sections_pool.clear()
            elif kind in ["node", "element", "ele"]:
                require(False, "remove " + kind + " requires a new domain after analyze")
            elif kind == "loadPattern":
                require(n == 3, "remove loadPattern expects a tag")
                require(not self.frozen_loads, "remove loadPattern with committed constant loads")
                if (
                    not self.commands.scoped_patterns
                    and args.integer(2) == self.builder.patterns_state.active_plain_tag
                ):
                    self.commands.end_pattern(self.builder)
                _ = patterns(self.builder, self.commands, command, args, host)
                self.pattern_changed = True
                self.settings_changed = True
            else:
                require(False, "remove " + kind)
        else:
            raise Error("unsupported command")
        return Reply()

    def next_recorder_tag(mut self) -> Int:
        var tag = self.recorder_tag
        self.recorder_tag += 1
        return tag

    def begin_plain_pattern(mut self, tag: Int, series: Int) raises:
        self.commands.begin_plain_pattern(self.builder, tag, series)
        self.pattern_changed = True
        self.settings_changed = True

    def begin_support_pattern(mut self, tag: Int) raises:
        self.commands.begin_support_pattern(self.builder, tag)
        self.pattern_changed = True
        self.settings_changed = True

    def end_pattern(mut self):
        self.commands.end_pattern(self.builder)
        self.pattern_changed = True
        self.settings_changed = True

    def begin_fiber_section(mut self, var section: SectionInput) raises:
        require(not self.opened, "section after the session opened")
        begin_fiber_section(self.builder, self.commands.section, section^)

    def end_fiber_section(mut self):
        end_fiber_section(self.commands.section)

    def check_builder_command[A: CommandArgs](self, command: String, args: A) raises:
        if not self.opened or command in ["wipe", "print", "getNDM"]:
            return
        require(
            (
                changes_settings(command)
                and (
                    command != "constraints"
                    or (args.count() >= 2 and self.can_use_open_constraints(args.word(1)))
                )
            )
            or command in ["recorder", "pattern", "timeSeries"]
            or (
                self.commands.in_pattern
                and command
                in ["load", "eleLoad", "groundMotion", "imposedMotion", "imposedSupportMotion"]
            ),
            command + " after the session opened",
        )
        if command == "recorder":
            for recorder in self.builder.input.recorders:
                require(recorder.delta_t == 0.0, "changed sampled recorder set")
        if command == "timeSeries" and args.count() > 2:
            require(args.integer(2) not in self.known_series, "time-series tag reassigned")

    def dispatch[A: CommandArgs](mut self, command: String, args: A) raises -> Reply:
        return self.dispatch(command, args, DefaultHost())

    def dispatch[
        A: CommandArgs, H: CommandHost
    ](mut self, command: String, args: A, host: H) raises -> Reply:
        if command in [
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
        ]:
            return self.dispatch_session(command, args, host)
        if command == "wipe":
            expect(
                args.count() == 1 or (args.count() == 2 and args.word(1).lower() == "all"),
                "expected wipe ?all?",
            )
            self.close_domain()
            self.recorder_tag = 0
        self.check_builder_command(command, args)
        if command == "element" and args.count() >= 2:
            var kind = args.word(1)
            if kind == "beamWithHinges" and self.builder.dimension == 3:
                var tag = add_uniform_elastic_hinge_beam(self.builder, args.count(), args)
                self.uniform_hinge_elements.add(tag)
                return Reply()
            if args.count() == 6 and kind.lower() in ["truss", "corottruss"]:
                prepare_truss_section(self.builder, args.integer(5))
        if len(self.uniform_hinge_elements) > 0:
            if command == "eleLoad":
                require(False, "eleLoad with a lowered 3D beamWithHinges")
            if command == "recorder" and args.count() > 3 and args.word(1) == "Element":
                for i in range(2, args.count()):
                    require(
                        args.token(i) != "section",
                        "section recorder with a lowered 3D beamWithHinges",
                    )
        var reply = dispatch_builder(self.builder, self.commands, command, args, host)
        if changes_settings(command):
            self.settings_changed = True
            if command == "integrator" or command == "wipeAnalysis":
                self.integrator_changed = True
                self.failed_increment = None
        elif command == "recorder":
            self.recorder_changed = True
            self.settings_changed = True
            return Reply(self.next_recorder_tag())
        if command in ["pattern", "timeSeries"] or (
            not self.commands.scoped_patterns
            and command
            in ["load", "sp", "eleLoad", "groundMotion", "imposedMotion", "imposedSupportMotion"]
        ):
            self.pattern_changed = True
            self.settings_changed = True
        return reply^
