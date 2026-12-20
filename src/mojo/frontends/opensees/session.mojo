from engine_api.builder.wide_flange_parameters import refresh_inline_hinge_integrations
from solver.run_case.analysis.variable_time_step import VariableTimeStep
from solver.run_case.analysis.penalty import PenaltyEqualDof
from .commands.stochastic_process import define_process, definition_commands
from engine_api.builder.patterns_state import SeriesDefinition
from engine_api.builder.analysis_state import AnalysisState
from .commands.file_database_domain import FileDatabaseTags, save_file_domain, restore_file_domain
from .commands.file_database_model import (
    capture_database_domain,
    apply_database_domain,
    restored_truss_force,
)
from .commands.analysis import empty_analysis_response, read_analyze_time
from .commands.mass import read_mass
from .commands.loads import handle as loads
from .commands.model import is_basic_model
from engine_api.builder.mass import add_mass
from engine_api.builder.modal import configure_modal_solver, solve_eigen
from std.collections import Set
from std.math import isfinite, sqrt
from std.pathlib import Path
from std.ffi import external_call
from solver.run_case.session import SessionCommand, RecorderSeed
from .commands.modal_commands import (
    modal_dictionary,
    render_modal_report,
    modal_acceleration,
    modal_table_args,
)
from engine_api.builder.analysis import analyze as build_analysis, finish_static_analysis
from engine_api.builder.model import finish
from engine_api.case_builder import CaseBuilder
from engine_api.session import CaseSession
from solver.run_case.session import SessionQuery
from strut_io import CaseSourceInfo, resolve_analysis_backend
from solver.run_case.input_types import (
    AnalysisInput,
    constraint_handler_tag,
    numberer_tag,
    CaseInput,
    ElementLoadInput,
    ElementParameterUpdate,
    NodalLoadInput,
    StageInput,
    StaticSensitivityParameter,
    PatternInput,
    SectionInput,
)
from engine_api.builder.patterns import (
    finish_series,
    apply_element_load_queries,
    freeze_element_load_queries,
    freeze_plain_pattern_sps,
)
from engine_api.builder.analysis import (
    can_stage_diaphragm_lagrange,
    set_time as set_builder_time,
    promote_plain_constraints,
    set_system,
)
from tag_types import AnalysisTypeTag, ConstraintHandlerTag, IntegratorTypeTag, PatternTypeTag
from .args import CommandArgs, expect, optional_integer, require
from .commands.parameters import handle as parameters, update_truss_materials
from .commands.patterns import handle as patterns
from .commands.session_elements import prepare_truss_section
from .commands.queries import (
    node_response,
    element_response,
    initial_beam_matrix_query,
    element_output_query,
)
from .commands.domain_queries import is_domain_query, domain_query, external_nodes, tag_reply
from .commands.recorders import quad_field_response
from .commands.iga import IGAPatch, create_iga_patch
from solver.run_case.recorder.beam_displacement import (
    beam_has_point_displacement,
    beam_section_displacements,
)
from solver.run_case.recorder.beam_geometry import beam_section_tag_values
from .commands.element_responses import beam_geometry_response
from .commands.class_types import object_class_type, register_object_class
from .commands.sdf_response import sdf_response
from .command_table import CommandId, CommandSpec, command_spec
from .dispatch import changes_settings, dispatch_builder
from engine_api.debug import _dump_ConvergenceTestOptions, _dump_SolverAttemptInput
from std.memory import bitcast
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
    var preanalysis_recording: RecorderSeed
    var preanalysis_equations: Dict[Int, List[Int]]
    var preanalysis_system_size: Optional[Int]
    var pending_sfi_mvlem_initialization: List[Int]
    var recorder_tag: Int
    var iga_patches: Dict[Int, IGAPatch]
    var object_classes: Dict[Tuple[String, Int], String]
    var solver: CaseSession
    var source: CaseSourceInfo
    var output: String
    var backend: String
    var opened: Bool
    var query_test_fresh: Bool
    var query_algorithm_fresh: Bool
    var query_algorithm_configured: Bool
    var query_system_fresh: Bool
    var system_changed: Bool
    var query_numbered: Bool
    var open_constraints: String
    var equivalent_plain_constraints: Bool
    var open_promoted_plain: Bool
    var open_penalty_overlay: Bool
    var open_lagrange_overlay: Bool
    var pending_transformation: Bool
    var modal_count: Int
    var modal_data: List[Float64]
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
    var frozen_plain_pattern: Int
    var recorder_changed: Bool
    var known_series: Set[Int]
    var changed_process_series: Set[Int]
    var released_fixities: List[Tuple[Int, Int]]
    var failed_increment: Optional[Float64]
    var failed_iterations: Int
    var settings_changed: Bool
    var live: Bool
    var compute_only: Bool
    var track_energy: Bool
    var database_path: String
    var database_tags: FileDatabaseTags
    var database_registered: Bool
    var restored_database: Bool
    var interpreter_dimensions: Optional[Tuple[Int, Int]]
    var elements: Dict[Int, String]
    var reactions: Dict[Int, List[Float64]]
    var committed_node_edits: Dict[Int, List[Float64]]
    var trial_node_edits: Dict[Int, List[Float64]]
    var node_displacement_deltas: Dict[Int, List[Float64]]
    var reliability_enabled: Bool
    var sensitivity_mode: Int
    var sensitivities_ready: Bool
    # `analyze` refreshes the builder's element load queries (applied loads,
    # pattern factors, thermal data) lazily. Commands that read or change them
    # call `prepare_command`, which applies them at `load_queries_time` first.
    var load_queries_dirty: Bool
    var load_queries_time: Float64

    @inline(.never)
    def __deinit__(deinit self):
        # Keep the session's field cleanup in one function.
        pass

    def __init__(
        out self,
        var source: CaseSourceInfo,
        var output: String,
        live: Bool = True,
        compute_only: Bool = False,
        scoped_patterns: Bool = False,
        backend: String = "",
        track_energy: Bool = True,
    ):
        self.builder = CaseBuilder()
        self.database_path = ""
        self.database_tags = FileDatabaseTags()
        self.database_registered = False
        self.restored_database = False
        self.interpreter_dimensions = None
        self.commands = CommandState(scoped_patterns)
        self.preanalysis_recording = RecorderSeed()
        self.preanalysis_equations = {}
        self.preanalysis_system_size = None
        self.pending_sfi_mvlem_initialization = []
        self.recorder_tag = 0
        self.iga_patches = {}
        self.object_classes = {}
        self.solver = CaseSession()
        self.source = source^
        self.output = output^
        self.backend = backend.copy()
        self.opened = False
        self.query_test_fresh = True
        self.query_algorithm_fresh = True
        self.query_algorithm_configured = False
        self.query_system_fresh = True
        self.system_changed = True
        self.query_numbered = False
        self.open_constraints = ""
        self.equivalent_plain_constraints = False
        self.open_promoted_plain = False
        self.open_penalty_overlay = False
        self.open_lagrange_overlay = False
        self.pending_transformation = False
        self.modal_count = 0
        self.modal_data = []
        self.modal_standard = False
        self.modes_ready = False
        self.last_steps = 0
        self.reliability_enabled = False
        self.sensitivity_mode = 0
        self.sensitivities_ready = False
        self.load_queries_dirty = False
        self.load_queries_time = 0.0
        self.time = 0.0
        self.can_repeat = False
        self.repeat_dt = None
        self.reported_transient_time = None
        self.integrator_changed = True
        self.pattern_changed = False
        self.frozen_loads = False
        self.frozen_plain_pattern = -1
        self.recorder_changed = False
        self.known_series = Set[Int]()
        self.changed_process_series = Set[Int]()
        self.released_fixities = []
        self.failed_increment = None
        self.failed_iterations = 0
        self.settings_changed = True
        self.live = live
        self.compute_only = compute_only
        self.track_energy = track_energy
        self.elements = {}
        self.reactions = {}
        self.committed_node_edits = {}
        self.trial_node_edits = {}
        self.node_displacement_deltas = {}

    def solver_settings_signature(self, command: String) -> String:
        # The exact test or algorithm state a `test` or `algorithm` command writes.
        var out = String()
        ref state = self.builder.analysis_state
        if command == "test":
            out = String(
                state.has_test,
                " ",
                state.test_type.byte_length(),
                ":",
                state.test_type,
                " ",
                bitcast[DType.uint64](state.tolerance),
                " ",
                state.max_iterations,
                "\n",
            )
            _dump_ConvergenceTestOptions(out, state.test_options)
        elif command == "algorithm":
            out = String(state.linear_algorithm, "\n")
            _dump_SolverAttemptInput(out, state.algorithm)
        return out^

    def keeps_solver_settings(self, command: String, before: String) -> Bool:
        # OpenSees replaces the test or algorithm object. A test keeps no state
        # between steps, and a running driver resets the algorithm counters on
        # its next step. ExpressNewton -factorOnce keeps its tangent across steps,
        # so a new object must start a new stage.
        if command not in ["test", "algorithm"] or before == "":
            return False
        if before != self.solver_settings_signature(command):
            return False
        return not (
            command == "algorithm"
            and self.builder.analysis_state.algorithm.acceleration.factor_once
        )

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
        mut self,
        steps: Int,
        dt: Optional[Float64],
        variable_step: Optional[VariableTimeStep] = None,
    ) raises -> Int:
        expect(
            self.builder.analysis_state.static_analysis
            or self.builder.analysis_state.transient_analysis,
            "analysis type must be set before analyze",
        )
        expect(Bool(self.builder.analysis_state.integrator), "analysis requires an integrator")
        var integrator = self.builder.analysis_state.integrator.value()
        var tag = integrator.integrator_tag
        var reported_dt = Optional(0.0) if tag == IntegratorTypeTag.GimmeMCK else dt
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
        require(
            not self.opened or not self.builder.elements_state.wide_flange_pending,
            "reset before reanalyzing a changed wide-flange profile",
        )
        self.last_steps = 0
        if (self.live and steps == 0) or (variable_step and Float64(steps) * dt.value() <= 0.0):
            return 0
        require(steps > 0, "analyze requires a positive step count")
        if (
            not variable_step
            and self.opened
            and self.can_repeat
            and not self.settings_changed
            and self.repeat_dt == dt
        ):
            var response = self.solver.repeat(steps, self.query_algorithm_fresh)
            self.query_algorithm_fresh = False
            if response.reactions:
                self.reactions = response.reactions.take()
            self.last_steps = response.steps
            self.advance_time(response.time.or_else(self.time), response.steps, reported_dt)
            self.finish_node_edits(response.steps)
            if response.steps > 0:
                self.defer_load_queries()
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
        var sensitivity_parameters: List[StaticSensitivityParameter] = []
        if self.sensitivity_mode != 0:
            sensitivity_parameters = self.planar_fiber_sensitivity_parameters(
                tag == IntegratorTypeTag.DisplacementControl
            )
            if len(sensitivity_parameters) > 0:
                require(
                    not transient
                    and tag
                    in [IntegratorTypeTag.LoadControl, IntegratorTypeTag.DisplacementControl],
                    "planar fiber sensitivity requires static analysis",
                )
                require(
                    self.sensitivity_mode == 1,
                    "planar fiber sensitivity requires -computeAtEachStep",
                )
        self.builder.analysis_state.current_time = self.time
        var current_pattern = self.builder.input.pattern
        var current_loads = self.builder.input.loads.copy()
        var current_element_loads = self.builder.input.element_loads.copy()
        if self.frozen_loads and not current_pattern.has_pattern:
            self.builder.patterns_state.removed_pattern = True
        var path_has_run = self.builder.analysis_state.static_path_has_run
        var configured_lagrange = (
            self.builder.analysis_state.tcl_static_analysis
            and self.builder.input.analysis.constraints_tag == ConstraintHandlerTag.Lagrange
        )
        var configured_plain = (
            self.builder.input.analysis.constraints_tag == ConstraintHandlerTag.Plain
        )
        build_analysis(self.builder, steps, dt, variable_step=variable_step)
        if not self.opened:
            finish_static_analysis(self.builder)
        var stage = self.builder.input.stages[0]
        if (
            len(self.released_fixities) > 0
            or len(stage.analysis.supplemental.pattern_displacements) > 0
        ):
            require(
                transient
                and stage.analysis.constraints_tag == ConstraintHandlerTag.Transformation
                and tag == IntegratorTypeTag.Newmark
                and not variable_step,
                "pattern SPs and released fixities require fixed-step Newmark with Transformation",
            )
            stage.analysis.supplemental.released_fixities = self.released_fixities.copy()
            stage.analysis.type = "transient_nonlinear"
            stage.analysis.type_tag = AnalysisTypeTag.TransientNonlinear
        stage.analysis.supplemental.static_sensitivity_parameters = sensitivity_parameters^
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
        require(
            not self.open_lagrange_overlay
            or self.builder.input.analysis.constraints_tag != ConstraintHandlerTag.Lagrange
            or len(stage.pattern.sp_constraints) == 0,
            "cannot add a Lagrange SP after the session opened",
        )
        require(
            len(stage.pattern.sp_constraints) == 0
            or (
                tag == IntegratorTypeTag.LoadControl
                and (
                    stage.analysis.tcl_static_plain_handler
                    or stage.analysis.constraints_tag == ConstraintHandlerTag.Penalty
                )
            )
            or stage.analysis.constraints_tag
            in [ConstraintHandlerTag.Lagrange, ConstraintHandlerTag.Auto],
            "session prescribed displacements",
        )
        if self.opened:
            var equivalent_handler = (
                stage.analysis.constraints != self.open_constraints
                and (
                    self.can_use_equivalent_constraints(stage.analysis.constraints)
                    or (
                        stage.analysis.tcl_static_plain_handler
                        and self.open_constraints == "Transformation"
                    )
                )
                # The support motion carries the prescribed displacement
                # independently of the existing fixed-DOF equation layout.
                and (
                    len(stage.analysis.supplemental.support_motions) == 0
                    or stage.analysis.supplemental.impose_support_displacements
                )
                and len(stage.prescribed_pressures) == 0
            )
            # Newmark uses the requested Transformation handler to update
            # loaded elements even if the open domain uses the same equations.
            var preserve_transformation = (
                equivalent_handler
                and transient
                and tag == IntegratorTypeTag.Newmark
                and stage.analysis.integrator_form == "D"
                and stage.analysis.constraints_tag == ConstraintHandlerTag.Transformation
                and self.open_constraints == "Plain"
            )
            if equivalent_handler and not preserve_transformation:
                stage.analysis.constraints = self.open_constraints
                stage.analysis.constraints_tag = constraint_handler_tag(self.open_constraints)
            require(
                stage.analysis.constraints == self.open_constraints
                or preserve_transformation
                or (
                    not self.open_lagrange_overlay
                    and stage.analysis.constraints_tag == ConstraintHandlerTag.Penalty
                )
                or (
                    self.open_lagrange_overlay
                    and stage.analysis.constraints_tag == ConstraintHandlerTag.Lagrange
                ),
                "changed session constraint handler",
            )
        var recorder_input: Optional[CaseInput] = None
        if not self.opened:
            self.open_penalty_overlay = self.can_prepare_penalty_overlay(stage)
            self.open_lagrange_overlay = (
                stage.analysis.constraints_tag == ConstraintHandlerTag.Lagrange
                and can_stage_diaphragm_lagrange(self.builder, stage)
            )
            if (
                len(stage.analysis.supplemental.support_motions) > 0
                or len(stage.pattern.sp_constraints) > 0
                or len(stage.analysis.supplemental.pattern_displacements) > 0
                or self.open_penalty_overlay
                or self.open_lagrange_overlay
            ):
                self.builder.input.stages.append(stage)
            self.open_domain(
                current_pattern, current_loads^, current_element_loads^, configured_plain
            )
            if configured_lagrange and (
                self.open_lagrange_overlay
                or stage.analysis.constraints_tag == ConstraintHandlerTag.Penalty
            ):
                # Keep the configured Tcl handler across layout preparation.
                # The solver's Penalty layout does not configure a Tcl Penalty handler.
                self.builder.input.analysis.constraints = "Lagrange"
                self.builder.input.analysis.constraints_tag = ConstraintHandlerTag.Lagrange
            self.changed_process_series.clear()
        else:
            if not self.pattern_changed:
                stage.pattern.has_pattern = False
                stage.additional_plain_patterns.clear()
                stage.loads.clear()
                stage.element_loads.clear()
            self.sync_time_series(stage)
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
        var node_states = self.committed_node_edits.copy()
        if (
            self.query_numbered
            and not self.integrator_changed
            and not self.pattern_changed
            and transient
            and tag == IntegratorTypeTag.Newmark
        ):
            # Newmark::newStep predicts from the integrator's previous response.
            # Its predictor overwrites the other two nodal fields. domainChanged()
            # reloads all three fields when the integrator or the domain is replaced.
            var form = integrator.integrator_form
            var primary = 0 if form == "D" else (1 if form == "V" else 2)
            for node in self.committed_node_edits.keys():
                var current = self.solver.node_state(node)
                ref edited = self.committed_node_edits[node]
                var width = len(edited) // 3
                var primary_changed = False
                for i in range(width):
                    primary_changed = primary_changed or (
                        current.values[primary * current.node_dofs + i]
                        != edited[primary * width + i]
                    )
                if not primary_changed:
                    _ = node_states.pop(node)
        # The builder also resets a factor-once system that a new analysis
        # object or an OpenSeesPy numberer resizes.
        var reset_system = self.system_changed or stage.reset_modified_newton_system
        var response = self.solver.analyze(
            stage^,
            node_states=node_states^,
            reset_algorithm_stats=self.query_algorithm_fresh,
            reset_system=reset_system,
            resume_integrator=(
                path
                or (
                    transient
                    and (
                        tag == IntegratorTypeTag.TRBDF3
                        or (tag == IntegratorTypeTag.ExplicitDifference and not self.system_changed)
                    )
                )
            )
            and not self.integrator_changed,
            refresh_static_reference=self.pattern_changed,
            recorders=recorder_input^,
        )
        if response.reactions:
            self.reactions = response.reactions.take()
        self.query_algorithm_fresh = False
        self.system_changed = False
        self.last_steps = response.steps
        self.advance_time(
            response.time.or_else(self.time), response.steps, None if variable_step else reported_dt
        )
        self.finish_node_edits(response.steps)
        if response.steps > 0:
            self.defer_load_queries()
        self.can_repeat = not variable_step and response.status == 0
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

    def finish_node_edits(mut self, steps: Int):
        self.trial_node_edits.clear()
        self.node_displacement_deltas.clear()
        if steps > 0:
            self.committed_node_edits.clear()

    def set_node_state[A: CommandArgs](mut self, args: A, field: Int) raises -> Reply:
        expect(args.count() >= 4, "node state setter requires a node, DOF and value")
        var tag = args.integer(1)
        expect(tag in self.builder.nodes, "unknown node " + String(tag))
        var dof = args.integer(2)
        var value = args.number(3)
        var commit = args.count() > 4 and args.word(4) == "-commit"
        self.edit_node_state(tag, field, dof, value, commit)
        return Reply(clear=True)

    def edit_node_state(
        mut self, tag: Int, field: Int, dof: Int, value: Float64, commit: Bool
    ) raises:
        var width = self.builder.nodes[tag].ndf
        var valid = 1 <= dof <= width
        if not valid and not commit:
            return
        var committed: List[Float64] = []
        if tag in self.committed_node_edits:
            committed = self.committed_node_edits[tag].copy()
        elif self.opened:
            var current = self.solver.node_state(tag)
            for component in range(3):
                for i in range(width):
                    committed.append(current.values[component * current.node_dofs + i])
        else:
            committed.resize(3 * width, 0.0)
        var trial = (
            self.trial_node_edits[tag].copy() if tag in self.trial_node_edits else committed.copy()
        )
        if valid:
            if field == 0 and not commit:
                var deltas = List[Float64](length=width, fill=0.0)
                for i in range(width):
                    deltas[i] = (value if i == dof - 1 else committed[i]) - trial[i]
                self.node_displacement_deltas[tag] = deltas^
            # OpenSees copies the entire committed field before changing one component.
            for i in range(width):
                trial[field * width + i] = committed[field * width + i]
            trial[field * width + dof - 1] = value
        if commit:
            if tag in self.node_displacement_deltas:
                _ = self.node_displacement_deltas.pop(tag)
            self.committed_node_edits[tag] = trial^
            # A repeated solve reuses its in-flight state and cannot consume nodal edits.
            self.settings_changed = True
            if tag in self.trial_node_edits:
                _ = self.trial_node_edits.pop(tag)
        else:
            self.trial_node_edits[tag] = trial^

    def node_state_component(
        mut self, tag: Int, width: Int, field: Int, dof: Int
    ) raises -> Float64:
        var index = field * width + dof - 1
        if tag in self.committed_node_edits:
            return self.committed_node_edits[tag][index]
        if self.opened:
            var node = self.solver.node_state(tag)
            return node.values[field * node.node_dofs + dof - 1]
        return 0.0

    def penalty_constraint_displacement(mut self, tag: Int, dof: Int) raises -> Float64:
        if tag in self.trial_node_edits:
            return self.trial_node_edits[tag][dof - 1]
        return self.node_state_component(tag, self.builder.nodes[tag].ndf, 0, dof)

    def response_element_type(self, tag: Int) raises -> String:
        var kind = self.elements[tag]
        if kind in ["truss", "corotTruss"]:
            for element in self.builder.input.elements:
                if element.id != tag:
                    continue
                if element.section >= 0:
                    return kind + "Section"
                if element.truss_aux:
                    return kind + "2"
                break
        return kind^

    def update_element_domain(
        mut self, node_tag: Optional[Int] = None, axis: Int = 0, value: Float64 = 0.0
    ) raises:
        if self.opened:
            require(
                self.builder.analysis_state.static_analysis
                and self.builder.analysis_state.integrator
                and (
                    self.builder.analysis_state.integrator.value().integrator_tag
                    == IntegratorTypeTag.LoadControl
                )
                and not len(self.builder.input.mp_constraints)
                and not len(self.builder.input.equation_constraints),
                "live updateElementDomain requires static LoadControl without MPCs",
            )
            for element in self.builder.input.elements:
                require(
                    element.type in ["truss", "corotTruss"]
                    and not element.truss_aux
                    and not element.actuator
                    and element.rho == 0.0,
                    "live updateElementDomain requires massless truss or corotTruss elements",
                )
            var update = SessionCommand("updateElementDomain")
            update.node_states = self.committed_node_edits.copy()
            for tag in self.builder.stale_element_coordinates.keys():
                if tag in self.builder.analysis_state.removed_nodes:
                    continue
                ref node = self.builder.nodes[tag]
                update.node_coordinates[tag] = SIMD[DType.float64, 4](node.x, node.y, node.z, 0.0)
            if node_tag:
                ref node = self.builder.nodes[node_tag.value()]
                var coords = SIMD[DType.float64, 4](node.x, node.y, node.z, 0.0)
                coords[axis - 1] = value
                update.node_coordinates[node_tag.value()] = coords
            _ = self.solver.request(update^)
            self.settings_changed = True
        for i in range(len(self.builder.input.elements)):
            self.refresh_truss_reference(i)
        self.builder.stale_element_coordinates.clear()

    def refresh_truss_reference(mut self, index: Int) raises:
        ref element = self.builder.input.elements[index]
        if (
            element.type != "truss"
            or element.truss_aux
            or element.actuator
            or not element.truss_use_initial_displacement
        ):
            return
        var initial = element.truss_initial_displacement
        var first_tag = element.node_1
        var second_tag = element.node_2
        var shift = SIMD[DType.float64, 4](0.0)
        if initial == SIMD[DType.float64, 4](0.0):
            var first_width = self.builder.nodes[first_tag].ndf
            var second_width = self.builder.nodes[second_tag].ndf
            var dimension = self.builder.dimension
            if first_width >= dimension and second_width >= dimension:
                for i in range(dimension):
                    var first = self.node_state_component(first_tag, first_width, 0, i + 1)
                    var second = self.node_state_component(second_tag, second_width, 0, i + 1)
                    shift[i] = second - first
        self.builder.input.elements[index].truss_initial_displacement += shift
        self.builder.input.elements[index].truss_reference_shift = shift

    def nodal_rayleigh_force(mut self, tag: Int, width: Int, dof: Int) raises -> Float64:
        var alpha = self.builder.analysis_state.node_rayleigh.get(tag, 0.0)
        if alpha == 0.0:
            return 0.0
        var mass = 0.0
        var key = (tag, dof)
        if key in self.builder.mass_indices:
            mass = self.builder.input.masses[self.builder.mass_indices[key]].value
        elif self.opened:
            for entry in self.builder.input.masses:
                if entry.node == tag and entry.dof == dof:
                    mass = entry.value
                    break
        if mass == 0.0:
            return 0.0
        if tag in self.trial_node_edits:
            return -alpha * mass * self.trial_node_edits[tag][width + dof - 1]
        return -alpha * mass * self.node_state_component(tag, width, 1, dof)

    def open_domain(
        mut self,
        var current_pattern: PatternInput,
        var current_loads: List[NodalLoadInput],
        var current_element_loads: List[ElementLoadInput],
        configured_plain: Bool,
    ) raises:
        var backend = resolve_analysis_backend(self.backend)
        refresh_inline_hinge_integrations(self.builder)
        var analysis_settings = self.builder.input.analysis
        for element in self.builder.input.elements:
            var kind = element.type
            if element.actuator:
                kind = "corotActuator" if kind == "corotTruss" else "actuator"
            self.elements[element.id] = kind
        var recorders = recorder_snapshot(self.builder.input)
        var input = finish(self.builder, self.compute_only)
        if self.open_penalty_overlay or self.open_lagrange_overlay:
            # Keep the reduced layout for later Transformation stages. The
            # live Penalty stage uses the solver's physical penalty rows.
            input.analysis.constraints = "Transformation"
            input.analysis.constraints_tag = ConstraintHandlerTag.Transformation
        for series in input.time_series:
            self.known_series.add(series.tag)
        self.builder.input.masses = input.masses.copy()
        self.builder.input.elements = input.elements.copy()
        self.builder.input.materials = input.materials.copy()
        self.builder.input.sections = input.sections.copy()
        # Live XML recorders may need section geometry after the first analysis.
        self.builder.input.fiber_patches = input.fiber_patches.copy()
        self.builder.input.fiber_layers = input.fiber_layers.copy()
        self.builder.input.fibers = input.fibers.copy()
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
        self.builder.input.mp_constraints = input.mp_constraints.copy()
        self.open_constraints = input.analysis.constraints
        self.open_promoted_plain = configured_plain and self.open_constraints == "Transformation"
        self.equivalent_plain_constraints = (
            len(input.mp_constraints) == 0
            and len(input.equation_constraints) == 0
            and len(input.analysis.supplemental.support_motions) == 0
        )
        self.solver.open(
            input^, self.source, self.output.copy(), backend^, track_energy=self.track_energy
        )
        self.opened = True
        self.apply_sfi_mvlem_initialization()
        if len(self.preanalysis_recording.times):
            var cmd = SessionCommand("seedRecorders")
            cmd.recorder_seed = self.preanalysis_recording.copy()
            _ = self.solver.request(cmd^)
            self.preanalysis_recording = RecorderSeed()
        self.preanalysis_equations.clear()
        self.preanalysis_system_size = None

    def apply_sfi_mvlem_initialization(mut self) raises:
        if not self.opened or len(self.pending_sfi_mvlem_initialization) == 0:
            return
        var command = SessionCommand("initializeWallTangents")
        command.observation_tags = self.pending_sfi_mvlem_initialization.copy()
        _ = self.solver.request(command^)
        self.pending_sfi_mvlem_initialization.clear()

    def can_prepare_penalty_overlay(self, stage: StageInput) -> Bool:
        if (
            self.builder.dimension != 3
            or stage.analysis.constraints_tag != ConstraintHandlerTag.Penalty
            or len(self.builder.input.mp_constraints) == 0
            or len(self.builder.input.equation_constraints) > 0
            or len(stage.pattern.sp_constraints) > 0
            or len(stage.loads) > 0
            or len(stage.additional_plain_patterns) > 0
        ):
            return False
        # The Transformation layout for these diaphragms has a single
        # retained group per constrained node. Penalty still acts on all DOFs.
        var constrained = Set[Int]()
        for mp in self.builder.input.mp_constraints:
            if mp.type != "rigidDiaphragm" or mp.constrained_node in constrained:
                return False
            constrained.add(mp.constrained_node)
        for mp in self.builder.input.mp_constraints:
            if mp.retained_node in constrained:
                return False
        return True

    def can_use_equivalent_constraints(self, requested: String) -> Bool:
        # Plain identity constraints can already be stored in the reduced
        # Transformation layout when Plain is set again after wipeAnalysis.
        return (self.open_promoted_plain and requested == "Plain") or (
            self.equivalent_plain_constraints
            and requested in ["Plain", "Transformation"]
            and self.open_constraints in ["Plain", "Transformation"]
        )

    def can_use_open_constraints(self, requested: String) -> Bool:
        if (
            requested == self.open_constraints
            or self.can_use_equivalent_constraints(requested)
            or (self.open_penalty_overlay and requested in ["Penalty", "Lagrange"])
            or (self.open_lagrange_overlay and requested == "Lagrange")
        ):
            return True
        # Static 3D diaphragm stages lower Lagrange to Penalty in build_analysis.
        if requested == "Lagrange" and self.open_constraints == "Penalty":
            for constraint in self.builder.input.mp_constraints:
                if constraint.type == "rigidDiaphragm":
                    return True
        return False

    def defer_load_queries(mut self):
        # Live loops mostly query nodes between steps and never read applied
        # loads, so `analyze` leaves them to the first command that may.
        self.load_queries_dirty = True
        self.load_queries_time = self.time

    def flush_load_queries(mut self) raises:
        if self.load_queries_dirty:
            self.load_queries_dirty = False
            apply_element_load_queries(self.builder, self.load_queries_time)

    def prepare_command(mut self, command: CommandSpec) raises:
        """Applies deferred load queries unless `command` keeps them."""
        if self.load_queries_dirty and not command.keeps_load_queries():
            self.flush_load_queries()

    def reset(mut self) raises:
        var rebuild_wide_flange = (
            self.opened and len(self.builder.elements_state.local_wide_flange_elements) > 0
        )
        if rebuild_wide_flange:
            require(not self.frozen_loads, "reset of wide-flange beam domain with frozen loads")
            self.solver.wipe()
            self.opened = False
            self.known_series.clear()
            self.builder.analysis_state.load_control_has_run = False
            self.integrator_changed = True
        elif self.opened:
            self.solver.reset()
        # Applying at time zero replaces whatever `analyze` deferred.
        self.load_queries_dirty = False
        apply_element_load_queries(self.builder, 0.0)
        self.time = 0.0
        self.builder.analysis_state.current_time = 0.0
        self.reported_transient_time = None
        self.failed_increment = None
        self.failed_iterations = 0
        self.last_steps = 0
        self.can_repeat = False
        self.settings_changed = True
        self.committed_node_edits.clear()
        self.trial_node_edits.clear()
        self.node_displacement_deltas.clear()
        self.sensitivities_ready = False
        if rebuild_wide_flange:
            # The next analysis prepares load patterns and their time-series
            # pools before opening the reset model.
            self.pattern_changed = True

    def set_time(mut self, time: Float64) raises:
        self.reported_transient_time = None
        self.failed_increment = None
        self.time = time
        self.builder.analysis_state.current_time = time
        self.settings_changed = True
        if self.opened:
            self.solver.set_time(time)

    def add_frozen_nodal_load[
        A: CommandArgs, H: CommandHost
    ](mut self, args: A, host: H, pattern: Int, factor: Float64) raises -> Reply:
        expect(args.count() >= 3, "load expects a node and values")
        var node = args.integer(1)
        expect(node in self.builder.nodes, "load node not found")
        require(
            args.count() == 2 + self.builder.nodes[node].ndf, "load options in frozen Plain pattern"
        )
        var start = len(self.builder.input.loads)
        var previous_pattern = self.builder.patterns_state.active_plain_tag
        var stage = StageInput()
        self.builder.patterns_state.active_plain_tag = pattern
        try:
            _ = loads(self.builder, True, "load", args, host)
            for i in range(start, len(self.builder.input.loads)):
                var load = self.builder.input.loads[i]
                load.value *= factor
                stage.loads.append(load)
        finally:
            self.builder.patterns_state.active_plain_tag = previous_pattern
            while len(self.builder.input.loads) > start:
                _ = self.builder.input.loads.pop()
        if len(stage.loads):
            var command = SessionCommand("addFrozenNodalLoads")
            command.stage = stage^
            _ = self.solver.request(command^)
            self.settings_changed = True
        return Reply()

    def load_const(mut self, time: Optional[Float64]) raises:
        require(self.opened, "loadConst before analyze")
        self.solver.load_const(time)
        # Freezing keeps the factors of the last application.
        self.flush_load_queries()
        freeze_element_load_queries(self.builder)
        self.frozen_loads = True
        self.reported_transient_time = None
        self.time = time.or_else(self.time)
        self.settings_changed = True

    def close_domain(mut self) raises:
        # The builder outlives the domain, so it keeps the last applied loads.
        self.flush_load_queries()
        self.preanalysis_recording = RecorderSeed()
        self.preanalysis_equations.clear()
        self.preanalysis_system_size = None
        self.pending_sfi_mvlem_initialization.clear()
        self.database_path = ""
        self.database_tags = FileDatabaseTags()
        self.restored_database = False
        self.interpreter_dimensions = None
        self.solver.wipe()
        self.iga_patches.clear()
        self.object_classes.clear()
        self.elements.clear()
        self.reactions.clear()
        self.committed_node_edits.clear()
        self.trial_node_edits.clear()
        self.node_displacement_deltas.clear()
        self.modal_count = 0
        self.modal_data = []
        self.modal_standard = False
        self.modes_ready = False
        self.last_steps = 0
        self.reliability_enabled = False
        self.sensitivity_mode = 0
        self.sensitivities_ready = False
        self.opened = False
        self.query_test_fresh = True
        self.query_algorithm_fresh = True
        self.query_algorithm_configured = False
        self.query_system_fresh = True
        self.system_changed = True
        self.query_numbered = False
        self.open_constraints = ""
        self.equivalent_plain_constraints = False
        self.open_promoted_plain = False
        self.open_penalty_overlay = False
        self.open_lagrange_overlay = False
        self.pending_transformation = False
        self.can_repeat = False
        self.repeat_dt = None
        self.reported_transient_time = None
        self.failed_increment = None
        self.integrator_changed = True
        self.pattern_changed = False
        self.frozen_loads = False
        self.frozen_plain_pattern = -1
        self.recorder_changed = False
        self.known_series.clear()
        self.changed_process_series.clear()
        self.released_fixities.clear()
        self.settings_changed = True
        self.time = 0.0

    def eigen[A: CommandArgs](mut self, args: A, python: Bool) raises -> Reply:
        var n = args.count()
        expect(n >= 2, "eigen expects a mode count")
        var standard = False
        var largest = False
        var sorts_ascending = False
        var full_gen_lapack = False
        for i in range(1, n - 1):
            var option = args.word(i).lower()
            if option in [
                "standard",
                "generalized",
                "frequency",
                "fullgenlapack",
                "fullgenlapackeigen",
                "symmbandlapack",
                "symmbandlapackeigen",
                "genbandarpack",
                "genbandarpackeigen",
            ]:
                option = "-" + option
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
                    "-genbandarpackeigen",
                    "-umfpack",
                    "-superlu",
                    "-profilespd",
                ],
                "eigen option " + option,
            )
            if option in ["-standard", "-frequency", "-generalized"]:
                standard = option == "-standard"
            largest = largest or option == "-findlargest"
            if option in ["-genbandarpack", "-genbandarpackeigen"]:
                sorts_ascending = False
                full_gen_lapack = False
            elif option in ["-fullgenlapack", "-fullgenlapackeigen"]:
                sorts_ascending = True
                full_gen_lapack = True
            elif option in ["-symmbandlapack", "-symmbandlapackeigen"]:
                sorts_ascending = True
                full_gen_lapack = False
        var count = args.integer(n - 1)
        expect(count > 0, "eigen requires a positive mode count")
        if standard and not sorts_ascending and not python:
            # ArpackSolver rejects a standard problem; Tcl returns an empty successful result.
            return Reply()
        var eigenvalues: List[Float64]
        if not self.opened:
            eigenvalues = solve_eigen(
                self.builder,
                count,
                standard,
                largest and not sorts_ascending,
                not sorts_ascending,
                full_gen_lapack,
            )
            self.modes_ready = False
        else:
            eigenvalues = self.solve_session_modes(
                count,
                standard,
                largest and not sorts_ascending,
                not sorts_ascending,
                full_gen_lapack,
            )
            self.builder.analysis_state.eigen_modes = len(eigenvalues)
            self.builder.analysis_state.eigen_standard = standard
            self.builder.analysis_state.eigen_largest = largest and not sorts_ascending
            self.builder.analysis_state.eigen_arpack = not sorts_ascending
            self.builder.analysis_state.eigen_full_gen_lapack = full_gen_lapack
            if self.builder.analysis_state.transient_analysis:
                self.builder.analysis_state.transient_handler_initialized = True
            if (
                self.open_penalty_overlay or self.open_lagrange_overlay
            ) and self.builder.analysis_state.transient_analysis:
                # A pre-motion eigen query initializes the transient analysis.
                # Later patterns use the same motion rules as staged Tcl.
                self.builder.analysis_state.eigen_initialized_transient = True
        self.modal_data.clear()
        self.modal_count = len(eigenvalues)
        self.modal_standard = standard
        self.can_repeat = False
        return Reply(eigenvalues^)

    def solve_session_modes(
        mut self,
        count: Int,
        standard: Bool,
        largest: Bool,
        arpack: Bool,
        full_gen_lapack: Bool,
    ) raises -> List[Float64]:
        var stage = StageInput()
        stage.analysis.type = "modal_eigen"
        stage.analysis.type_tag = AnalysisTypeTag.ModalEigen
        stage.analysis.steps = 1
        stage.analysis.num_modes = count
        stage.analysis.standard_eigen = standard
        stage.analysis.largest_eigen = largest
        stage.analysis.arpack_selection = arpack
        stage.analysis.full_gen_lapack = full_gen_lapack
        configure_modal_solver(self.builder, stage.analysis, arpack)
        stage.analysis.tcl_static_plain_handler = (
            self.builder.input.analysis.tcl_static_plain_handler
        )
        var requested = self.builder.input.analysis.constraints
        stage.analysis.constraints = self.open_constraints if (
            stage.analysis.tcl_static_plain_handler
            or self.can_use_equivalent_constraints(requested)
        ) else requested
        stage.analysis.constraints_tag = constraint_handler_tag(stage.analysis.constraints)
        require(
            stage.analysis.constraints == self.open_constraints
            and stage.analysis.constraints_tag != ConstraintHandlerTag.Penalty,
            "eigen with the active session constraint handler",
        )
        var values = self.solver.eigen(stage^)
        self.modes_ready = True
        return values^

    def print_soe[
        A: CommandArgs, H: CommandHost
    ](mut self, command: String, args: A, host: H) raises -> Reply:
        var python = host.python_semantics()
        var matrix = command == "printA"
        var option_count = min(args.count(), 2) if python else args.count()
        var filename = String()
        var return_values = False
        var i = 1
        while i < option_count:
            var option = args.word(i)
            if option in ["-ret", "ret"]:
                return_values = True
            elif option in ["-file", "file"]:
                i += 1
                filename = args.word(i)
            i += 1
        var values: List[Float64] = []
        if (
            self.opened
            and self.query_numbered
            and not self.query_system_fresh
            and (not matrix or self.builder.analysis_state.system == "FullGeneral")
        ):
            ref analysis = self.builder.analysis_state
            require(
                analysis.static_analysis
                or (
                    analysis.transient_analysis
                    and analysis.integrator
                    and (
                        analysis.integrator.value().integrator_tag == IntegratorTypeTag.GimmeMCK
                        or (
                            (
                                not analysis.linear_algorithm
                                or analysis.system in ["Diagonal", "MPIDiagonal"]
                            )
                            and analysis.integrator.value().integrator_tag
                            == IntegratorTypeTag.Newmark
                        )
                    )
                ),
                command + " for this analysis or integrator",
            )
            require(
                self.open_constraints in ["Plain", "Transformation", "Lagrange", "Auto"],
                command + " with this constraint handler",
            )
            var response = self.solver.query(
                SessionQuery(command, Int(analysis.transient_analysis), "", python, 1)
            )
            values = response.values.copy()
        if return_values and python:
            return Reply(values^)
        if len(values) == 0:
            if python:
                return Reply(values^)
            return Reply(clear=not python)
        var text = "\n" if matrix and not return_values else ""
        var row_size = Int(sqrt(Float64(len(values)))) if matrix else len(values)
        for j in range(len(values)):
            var index = j
            if python and matrix:
                index = (j % row_size) * row_size + j // row_size
            var buffer = Array[Byte, 64](uninitialized=True)
            var format = "%.10e" if return_values else "%g"
            var count = external_call["strfromd", Int32](
                buffer.unsafe_ptr(),
                UInt(len(buffer)),
                format.as_c_string_span().ptr(),
                values[index],
            )
            text += String(
                StringSlice(
                    unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=Int(count))
                )
            )
            text += " "
            if not return_values and (j + 1) % row_size == 0:
                text += "\n"
        if return_values:
            return Reply(text^)
        if matrix:
            text += "\n"
        if filename == "":
            host.write_diagnostic(text)
        else:
            Path(filename).write_text(text)
        return Reply(clear=not python)

    def modal_properties[
        A: CommandArgs, H: CommandHost
    ](mut self, args: A, host: H,) raises -> Reply:
        var normalize = False
        var return_value = False
        var print_value = False
        var filename = String()
        var i = 1
        while i < args.count():
            var flag = args.word(i)
            if flag == "-unorm":
                normalize = True
            elif flag == "-return":
                return_value = True
            elif flag == "-print":
                print_value = True
            elif flag == "-file":
                i += 1
                filename = args.word(i)
            i += 1
        expect(self.modal_count > 0, "modalProperties requires eigen")
        self.ensure_mode_shapes()
        var data = self.solver.query(
            SessionQuery("modalProperties", self.builder.dimension, "", normalize, 0)
        )
        self.modal_data = data.values.copy()
        var table = modal_dictionary(self.modal_data)
        if filename != "" or print_value:
            var text = render_modal_report(table)
            if filename != "":
                Path(filename).write_text(text)
            if print_value:
                print(text)
        if return_value:
            return Reply(table^)
        return Reply(clear=not host.python_semantics())

    def response_spectrum[A: CommandArgs](mut self, args: A) raises -> Reply:
        expect(len(self.modal_data) > 0, "responseSpectrumAnalysis requires modalProperties")
        var n = args.count()
        expect(n >= 3, "responseSpectrumAnalysis expects a spectrum and direction")
        var has_table = False
        for i in range(2, n):
            has_table = has_table or args.token(i) in ["-Tn", "-fn", "-Sa"]
        var direction = args.integer(1 if has_table else 2)
        var dimension = Int(self.modal_data[0])
        var width = Int(self.modal_data[1])
        var count = Int(self.modal_data[2])
        expect(1 <= direction <= width, "responseSpectrumAnalysis direction out of range")
        var mode = 0
        var periods: List[Float64] = []
        var amplitudes: List[Float64] = []
        var i = 2 if has_table else 3
        while i < n:
            var flag = args.word(i)
            i += 1
            if flag == "-mode":
                mode = args.integer(i)
                expect(1 <= mode <= count, "responseSpectrumAnalysis mode out of range")
                i += 1
            elif flag == "-scale":
                # OpenSees parses this value but never scales the result.
                _ = args.number(i)
                i += 1
            elif flag == "-Tn" or flag == "-fn":
                periods.clear()
                var packed = False
                try:
                    _ = args.number(i)
                except:
                    packed = True
                i = modal_table_args(args, i, periods)
                if flag == "-fn" and not packed:
                    for j in range(len(periods)):
                        if periods[j] != 0.0:
                            periods[j] = 1.0 / periods[j]
            elif flag == "-Sa":
                amplitudes.clear()
                i = modal_table_args(args, i, amplitudes)
        if has_table:
            expect(
                len(periods) > 0 and len(periods) == len(amplitudes),
                "responseSpectrumAnalysis equal nonempty frequency and acceleration tables",
            )
            for j in range(len(periods)):
                expect(
                    periods[j] >= 0.0
                    and amplitudes[j] >= 0.0
                    and (j == 0 or periods[j] > periods[j - 1]),
                    "responseSpectrumAnalysis requires an increasing nonnegative period table",
                )
        var start = 0 if mode == 0 else mode - 1
        var stop = count if mode == 0 else mode
        var series_tag = args.integer(1) if not has_table else -1
        if not has_table:
            expect(
                series_tag in self.builder.patterns_state.series,
                "responseSpectrumAnalysis time series not found",
            )
        self.refresh_recorders()
        var offset = 3 + dimension + 2 * width
        var stride = 2 + 2 * width
        for j in range(start, stop):
            var entry = offset + j * stride
            var eigenvalue = self.modal_data[entry]
            expect(eigenvalue > 0.0, "responseSpectrumAnalysis requires positive eigenvalues")
            var period = 6.283185307179586 / sqrt(eigenvalue)
            var amplitude: Float64
            if has_table:
                amplitude = modal_acceleration(period, periods, amplitudes)
            else:
                ref history = self.builder.patterns_state.series[series_tag]
                amplitude = history.factor_at(period)
            var multiplier = (
                self.modal_data[entry + 1]
                * self.modal_data[entry + 1 + direction]
                * amplitude
                / eigenvalue
            )
            var request = SessionCommand("responseSpectrumAnalysis")
            request.query.section = j
            request.query.tag = width
            request.time = multiplier
            var response = self.solver.request(request^)
            if response.reactions:
                self.reactions = response.reactions.take()
        self.can_repeat = False
        return Reply(clear=True)

    def sync_time_series(mut self, mut stage: StageInput) raises:
        if (
            len(self.builder.patterns_state.tags) == len(self.known_series)
            and len(self.changed_process_series) == 0
        ):
            return
        finish_series(self.builder)
        for series in self.builder.input.time_series:
            if (
                series.tag not in self.known_series
                or series.tag in self.changed_process_series
                or series.replaces_tag
            ):
                stage.time_series.append(series)
                self.known_series.add(series.tag)
                self.builder.patterns_state.series[series.tag].input.replaces_tag = False
        swap(stage.time_series_values, self.builder.input.time_series_values)
        swap(stage.time_series_times, self.builder.input.time_series_times)
        self.builder.input.time_series.clear()
        self.changed_process_series.clear()

    def refresh_recorders(mut self) raises:
        if self.recorder_changed and not self.compute_only:
            var snapshot = recorder_snapshot(self.builder.input)
            var series = StageInput()
            self.sync_time_series(series)
            swap(snapshot.time_series, series.time_series)
            swap(snapshot.time_series_values, series.time_series_values)
            swap(snapshot.time_series_times, series.time_series_times)
            self.solver.replace_recorders(snapshot^)
            self.recorder_changed = False

    def ensure_mode_shapes(mut self) raises:
        if self.modes_ready or self.modal_count == 0:
            return
        if not self.opened:
            if not self.builder.analysis_state.has_constraints:
                self.builder.input.analysis.constraints = "Transformation"
                self.builder.input.analysis.constraints_tag = ConstraintHandlerTag.Transformation
            var configured_plain = (
                self.builder.input.analysis.constraints_tag == ConstraintHandlerTag.Plain
            )
            promote_plain_constraints(self.builder)
            finish_series(self.builder)
            var current_pattern = self.builder.input.pattern
            var current_loads = self.builder.input.loads.copy()
            var current_element_loads = self.builder.input.element_loads.copy()
            self.open_domain(
                current_pattern, current_loads^, current_element_loads^, configured_plain
            )
            self.changed_process_series.clear()
            self.pattern_changed = True
        _ = self.solve_session_modes(
            self.modal_count,
            self.modal_standard,
            self.builder.analysis_state.eigen_largest,
            self.builder.analysis_state.eigen_arpack,
            self.builder.analysis_state.eigen_full_gen_lapack,
        )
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

    def has_wide_flange_displacement_beams(self) -> Bool:
        ref input = self.builder.input
        ref removed = self.builder.analysis_state.removed_elements
        var wide_flange_sections = Set[Int]()
        for section in input.sections:
            if section.wide_flange:
                wide_flange_sections.add(section.id)
        var has_beam = False
        for beam in input.elements:
            if beam.id in removed:
                continue
            if beam.type != "dispBeamColumn2d" or beam.section not in wide_flange_sections:
                return False
            has_beam = True
        return has_beam

    def planar_fiber_sensitivity_parameters(
        self, force_based: Bool = False
    ) raises -> List[StaticSensitivityParameter]:
        ref state = self.builder.analysis_state
        var beam_type = "forceBeamColumn2d" if force_based else "dispBeamColumn2d"
        if force_based:
            for beam in self.builder.input.elements:
                if beam.id not in state.removed_elements and beam.type != beam_type:
                    return []
        var has_wide_flange = False
        for tag in state.solid_parameters.keys():
            for element, property in state.solid_parameters[tag]:
                if property.startswith("wideFlange."):
                    for beam in self.builder.input.elements:
                        if beam.id == element and beam.type == beam_type:
                            has_wide_flange = True
                            break
        var parameters: List[StaticSensitivityParameter] = []
        if not has_wide_flange and not (
            not force_based
            and len(state.solid_parameters) == 0
            and (len(state.node_parameters) > 0 or len(state.load_parameters) > 0)
            and self.has_wide_flange_displacement_beams()
        ):
            return parameters^
        for tag in state.parameter_values.keys():
            var parameter = StaticSensitivityParameter(tag)
            if tag in state.solid_parameters:
                for element, property in state.solid_parameters[tag]:
                    require(
                        property.startswith("wideFlange."),
                        "planar fiber sensitivity parameter " + property,
                    )
                    var name = String(property[byte=11:])
                    require(
                        name not in ["lpI", "lpJ", "lp"],
                        "planar fiber sensitivity integration length parameter",
                    )
                    if force_based and name == "b":
                        # FiberSection2d passes b to Steel01 and the wide-flange integration.
                        parameter.beam_material_properties.append((element, name.copy()))
                    if name in ["d", "db", "tf", "tw", "bf", "b"]:
                        parameter.beam_section_properties.append((element, name^))
                    else:
                        parameter.beam_material_properties.append((element, name^))
            if tag in state.node_parameters:
                var (node, axis, kind) = state.node_parameters[tag]
                require(
                    kind == "coord" and 1 <= axis <= 2,
                    "planar fiber sensitivity requires a planar coordinate parameter",
                )
                parameter.coordinate = (node, axis)
            if tag in state.load_parameters:
                var (_, target, axis) = state.load_parameters[tag]
                require(axis not in ["wy", "wx"], "planar fiber sensitivity element load")
                parameter.nodal_load = (target, Int(axis))
            parameters.append(parameter^)
        return parameters^

    def dispatch_analyze[A: CommandArgs](mut self, args: A) raises -> Int:
        var n = args.count()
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
                self.builder.input.analysis.constraints_tag = ConstraintHandlerTag.Transformation
            if self.builder.analysis_state.numberer == "":
                self.builder.analysis_state.numberer = "RCM"
            if not self.builder.analysis_state.has_system:
                set_system(self.builder, "ProfileSPD", [])
        var (dt, variable_step) = read_analyze_time(self.builder, args)
        var count = args.integer(1)
        var status = self.analyze(count, dt, variable_step)
        if count > 0 and self.opened:
            self.query_numbered = True
            self.query_system_fresh = False
            if not self.builder.analysis_state.linear_algorithm:
                self.query_test_fresh = False
        if self.last_steps > 0:
            self.sensitivities_ready = self.sensitivity_mode == 1
        return status

    def try_node_value[
        A: CommandArgs
    ](mut self, field: Int, args: A, mut value: Float64) raises -> Bool:
        """Answers a one-value `nodeDisp`, `nodeVel` or `nodeAccel` (`field` 0, 1
        or 2) from a parked driver, raising the errors `dispatch_command` would.
        False leaves the command to `dispatch_command`."""
        var n = args.count()
        if n < 2 or n > 3 or not self.opened or len(self.committed_node_edits) > 0:
            return False
        var tag = args.integer(1)
        if tag not in self.builder.nodes:
            raise Error("unknown node " + String(tag))
        var dofs = self.builder.nodes[tag].ndf
        var dof = args.integer(2) if n == 3 else 0
        if dof > dofs:
            raise Error("node " + String(tag) + " has " + String(dofs) + " DOFs")
        if dof > 0:
            return self.solver.try_parked_node_value(tag, field, dof, value)
        # A one-DOF node's list reply prints as its single value.
        return dofs == 1 and self.solver.try_parked_node_value(tag, field, 1, value)

    def dispatch_session_command[
        A: CommandArgs, H: CommandHost
    ](mut self, spec: CommandSpec, command: String, args: A, host: H) raises -> Reply:
        var n = args.count()
        var id = spec.id
        if id == CommandId.Analyze:
            return Reply(self.dispatch_analyze(args))
        elif id == CommandId.Reliability:
            expect(n == 1, "reliability takes no arguments")
            self.reliability_enabled = True
            return Reply()
        elif id == CommandId.SensitivityAlgorithm:
            expect(n == 2, "sensitivityAlgorithm expects a computation mode")
            require(
                host.python_semantics() or self.reliability_enabled,
                "sensitivityAlgorithm requires reliability",
            )
            ref integrator = self.builder.analysis_state.integrator
            var force_based = (
                Bool(integrator)
                and integrator.value().integrator_tag == IntegratorTypeTag.DisplacementControl
            )
            var fiber_sensitivity = len(self.planar_fiber_sensitivity_parameters(force_based)) > 0
            require(
                integrator
                and (
                    integrator.value().integrator_tag == IntegratorTypeTag.LoadControl
                    or (force_based and fiber_sensitivity)
                    or (
                        not host.python_semantics()
                        and args.token(1) == "-computeByCommand"
                        and self.builder.analysis_state.static_analysis
                    )
                ),
                "solid sensitivity analysis requires LoadControl",
            )
            var mode = args.word(1)
            require(mode in ["-computeAtEachStep", "-computeByCommand"], "sensitivity mode")
            if fiber_sensitivity:
                require(
                    mode == "-computeAtEachStep",
                    "planar fiber sensitivity requires -computeAtEachStep",
                )
                self.settings_changed = True
            self.sensitivity_mode = 1 if mode == "-computeAtEachStep" else 2
            return Reply()
        elif id == CommandId.ComputeGradients:
            expect(n == 1, "computeGradients takes no arguments")
            if not host.python_semantics():
                return Reply()
            require(
                self.opened and self.sensitivity_mode != 0, "computeGradients requires analysis"
            )
            self.sensitivities_ready = True
            return Reply()
        elif id == CommandId.SensSectionForce:
            expect(
                n >= 4, "sensSectionForce expects an element, optional section, DOF and parameter"
            )
            var tag = args.integer(1)
            var point = args.integer(2) if n >= 5 else 0
            var component = args.integer(3 if n >= 5 else 2)
            var parameter = args.integer(4 if n >= 5 else 3)
            ref parameters = self.builder.analysis_state
            expect(parameter in parameters.parameter_values, "sensitivity parameter not found")
            expect(
                tag in self.elements and tag not in parameters.removed_elements,
                "sensitivity element not found",
            )
            for element in self.builder.input.elements:
                if element.id != tag:
                    continue
                if (
                    point < 1
                    or point > element.num_int_pts
                    or element.sensitivity_beam_section >= 0
                ):
                    return Reply(0.0)
                if element.type != "dispBeamColumn2d":
                    return Reply(0.0)
                require(
                    not element.axial_equilibrium and element.geom_transf == "Linear",
                    "section sensitivity requires a linear planar displacement beam",
                )
                for section in self.builder.input.sections:
                    if section.id == element.section:
                        require(
                            section.type == "ElasticSection2d",
                            "section sensitivity requires an elastic section",
                        )
                        break
                expect(1 <= component <= 2, "sensitivity component is out of range")
                var values: List[Float64] = [0.0, 0.0]
                if self.opened and parameter in parameters.solid_parameters:
                    var targets = String("")
                    for target, property in parameters.solid_parameters[parameter]:
                        targets += String(target) + " " + property + "\n"
                    var response = self.solver.query(
                        SessionQuery(
                            "sensSectionForce", tag, targets^, self.sensitivities_ready, point
                        )
                    )
                    swap(values, response.values)
                if host.python_semantics():
                    if component == 2:
                        values[0] = values[1]
                        values[1] = 0.0
                    return Reply(values^)
                return Reply(values[component - 1])
            return Reply(0.0)
        elif id == CommandId.SensNodeDisp:
            expect(n == 4, "sensNodeDisp expects node, DOF and parameter tags")
            var node = args.integer(1)
            var dof = args.integer(2)
            var parameter = args.integer(3)
            expect(node in self.builder.nodes, "sensitivity node not found")
            expect(1 <= dof <= self.builder.nodes[node].ndf, "sensitivity DOF out of range")
            ref declared = self.builder.analysis_state.parameter_values
            ref solid_parameters = self.builder.analysis_state.solid_parameters
            expect(
                parameter in declared
                or parameter in self.builder.analysis_state.permeability_parameters,
                "sensitivity parameter not found",
            )
            if self.opened:
                var response = self.solver.query(
                    SessionQuery("sensPlanarFiberNodeDisp", node, String(parameter), False, dof)
                )
                if len(response.values) > 0:
                    return Reply(response.values[0])
            if not self.sensitivities_ready or parameter not in solid_parameters:
                return Reply(0.0)
            var targets = String("")
            for element, property in solid_parameters[parameter]:
                if property.startswith("wideFlange."):
                    return Reply(0.0)
                targets += String(element) + " " + property + "\n"
            var result = self.solver.query(SessionQuery("sensNodeDisp", node, targets^, False, dof))
            return Reply(result.values[0])
        elif id == CommandId.PrintA or id == CommandId.PrintB or id == CommandId.PrintX:
            return self.print_soe(command, args, host)
        elif id == CommandId.ModalProperties:
            return self.modal_properties(args, host)
        elif id == CommandId.ResponseSpectrumAnalysis:
            return self.response_spectrum(args)
        elif id == CommandId.Eigen:
            return self.eigen(args, host.python_semantics())
        elif id == CommandId.SetParameter:
            var name = args.word(n - 1)
            var truss = len(self.builder.input.elements) > 0
            for element in self.builder.input.elements:
                truss = truss and element.type in ["truss", "corotTruss"]
            if name == "A" or (name == "rho" and truss):
                self.set_truss_parameter(args)
            else:
                var reply = parameters(self.builder, command, args, host.python_semantics())
                self.settings_changed = True
                return reply^
        elif id == CommandId.Exit:
            expect(n == 1, "exit takes no arguments")
            return Reply(clear=True)
        elif (
            id == CommandId.NumIter
            or id == CommandId.NumFact
            or id == CommandId.SolveCPU
            or id == CommandId.AccelCPU
            or id == CommandId.TotalCPU
        ):
            expect(
                self.query_algorithm_configured
                or self.builder.analysis_state.static_analysis
                or self.builder.analysis_state.transient_analysis,
                "no algorithm is set",
            )
            if id == CommandId.SolveCPU or id == CommandId.AccelCPU or id == CommandId.TotalCPU:
                # The released algorithms inherit the base class timer queries, which return zero.
                return Reply(0.0)
            var value = 0
            if (
                self.opened
                and not self.query_algorithm_fresh
                and not self.builder.analysis_state.linear_algorithm
            ):
                var response = self.solver.query(SessionQuery(command, 0, "", False, 1))
                value = Int(response.values[0])
            if id == CommandId.NumFact and host.python_semantics():
                return Reply(Float64(value))
            return Reply(value)
        elif id == CommandId.FindNodeWithID:
            expect(n >= 2, "findNodeWithID expects an equation number")
            var equation = args.integer(1)
            var tags: List[Int] = []
            if self.query_numbered:
                var response = self.solver.query(SessionQuery(command, equation, "", False, 1))
                for value in response.values:
                    var tag = Int(value)
                    if (
                        tag in self.builder.nodes
                        and tag not in self.builder.analysis_state.removed_nodes
                    ):
                        tags.append(tag)
            else:
                for tag in self.preanalysis_equations.keys():
                    if (
                        tag not in self.builder.analysis_state.removed_nodes
                        and equation in self.preanalysis_equations[tag]
                    ):
                        tags.append(tag)
            sort(tags)
            return Reply(tags^)
        elif (
            id == CommandId.SystemSize
            or id == CommandId.NodeDOFs
            or id == CommandId.TestIter
            or id == CommandId.TestNorm
            or id == CommandId.TestNorms
        ):
            if id == CommandId.NodeDOFs:
                expect(n >= 2, "nodeDOFs expects a node tag")
                var node = args.integer(1)
                expect(node in self.builder.nodes, "unknown node")
                if self.query_numbered:
                    var response = self.solver.query(SessionQuery(command, node, "", False, 1))
                    var numbers: List[Int] = []
                    for i in range(self.builder.nodes[node].ndf):
                        numbers.append(Int(response.values[i]))
                    return Reply(numbers^)
                if node in self.preanalysis_equations:
                    return Reply(self.preanalysis_equations[node].copy())
            elif id == CommandId.SystemSize:
                if self.preanalysis_system_size:
                    return Reply(self.preanalysis_system_size.value())
                if self.query_numbered and not self.query_system_fresh:
                    var response = self.solver.query(SessionQuery(command, 0, "", False, 1))
                    return Reply(Int(response.values[0]))
            elif self.opened and not self.query_test_fresh:
                var query = "testIter" if id == CommandId.TestIter else "testNorm"
                var response = self.solver.query(SessionQuery(query, 0, "", False, 1))
                if id == CommandId.TestIter:
                    return Reply(Int(response.values[0]))
                if len(response.values):
                    return Reply(response.values.copy())
            return empty_analysis_response(self.builder, command, host.python_semantics())
        elif id == CommandId.NodePressure or id == CommandId.SetNodePressure:
            var setter = id == CommandId.SetNodePressure
            expect(
                n >= (3 if setter else 2), command + " expects a node tag and pressure if setting"
            )
            var tag = args.integer(1)
            var value = args.number(2) if setter else 0.0
            var pressure_node = self.builder.elements_state.pressure_nodes.get(tag, tag)
            if pressure_node != tag and pressure_node in self.builder.nodes:
                if setter:
                    # A PFEM pressure DOF stores and commits pressure as nodal velocity.
                    self.edit_node_state(pressure_node, 1, 1, value, True)
                else:
                    var width = self.builder.nodes[pressure_node].ndf
                    return Reply(self.node_state_component(pressure_node, width, 1, 1))
            return Reply() if setter else Reply(0.0)
        elif id == CommandId.NodeResponse or id == CommandId.NodeUnbalance:
            var single = id == CommandId.NodeResponse
            expect(n >= (4 if single else 2), command + " expects a node and an optional DOF")
            var tag = args.integer(1)
            expect(tag in self.builder.nodes, "unknown node " + String(tag))
            var width = self.builder.nodes[tag].ndf
            var dof = args.integer(2) if n > 2 else 0
            var code = args.integer(3) if single else 7
            expect(dof <= width and (not single or dof >= 1), "node response DOF out of range")
            expect(1 <= code <= 8, "unknown node response code")
            if dof <= 0:
                var values: List[Float64] = []
                for i in range(1, width + 1):
                    values.append(
                        self.builder.patterns_state.applied_nodal_loads.get((tag, i), 0.0)
                    )
                return Reply(values^)
            if code <= 3:
                return Reply(self.node_state_component(tag, width, code - 1, dof))
            if code == 4:
                if tag in self.trial_node_edits:
                    var trial = self.trial_node_edits[tag][dof - 1]
                    return Reply(trial - self.node_state_component(tag, width, 0, dof))
                return Reply(0.0)
            if code == 5:
                return Reply(
                    self.node_displacement_deltas[tag][dof - 1] if tag
                    in self.node_displacement_deltas else 0.0
                )
            if code == 6:
                return Reply(self.reactions[tag][dof - 1] if tag in self.reactions else 0.0)
            if code == 7:
                return Reply(self.builder.patterns_state.applied_nodal_loads.get((tag, dof), 0.0))
            return Reply(self.nodal_rayleigh_force(tag, width, dof))
        elif (
            id == CommandId.SetNodeDisp
            or id == CommandId.SetNodeVel
            or id == CommandId.SetNodeAccel
        ):
            var field = 0 if id == CommandId.SetNodeDisp else (
                1 if id == CommandId.SetNodeVel else 2
            )
            return self.set_node_state(args, field)
        elif (
            id == CommandId.NodeDisp
            or id == CommandId.NodeVel
            or id == CommandId.NodeAccel
            or id == CommandId.NodeReaction
        ):
            expect(n >= 2, "node query requires an existing node")
            var tag = args.integer(1)
            expect(tag in self.builder.nodes, "unknown node " + String(tag))
            var dofs = self.builder.nodes[tag].ndf
            if id == CommandId.NodeReaction:
                expect(2 <= n <= 3, "nodeReaction expects an optional DOF")
                var dof = optional_integer(args, n, 2, 0)
                expect(dof <= dofs, "nodeReaction DOF out of range")
                var values: List[Float64] = []
                if tag in self.reactions:
                    values = self.reactions[tag].copy()
                else:
                    values.resize(dofs, 0.0)
                return numeric_reply(values, dof - 1 if dof > 0 else 0, dofs, dof > 0)
            if tag in self.committed_node_edits:
                expect(n in [2, 3], "node query expects a node and optional DOF")
                var dof = optional_integer(args, n, 2, 0)
                expect(dof <= dofs, "node " + String(tag) + " has " + String(dofs) + " DOFs")
                var field = 0 if id == CommandId.NodeDisp else (1 if id == CommandId.NodeVel else 2)
                return numeric_reply(
                    self.committed_node_edits[tag],
                    field * dofs + (dof - 1 if dof > 0 else 0),
                    1 if dof > 0 else dofs,
                    dof > 0,
                )
            return node_response(self.solver, command, n, args, dofs, self.opened)
        elif id == CommandId.NodeEigenvector:
            expect(n in [3, 4], "nodeEigenvector expects a node, mode and optional DOF")
            var tag = args.integer(1)
            var mode = args.integer(2)
            expect(1 <= mode <= self.modal_count, "nodeEigenvector mode out of range")
            expect(tag in self.builder.nodes, "unknown node")
            var width = self.builder.nodes[tag].ndf
            var dof = optional_integer(args, n, 3, 0)
            expect(0 <= dof <= width, "nodeEigenvector DOF out of range")
            self.ensure_mode_shapes()
            var values = self.solver.node_eigenvector(tag, mode)
            return numeric_reply(values, dof - 1 if dof > 0 else 0, width, dof > 0)
        elif id == CommandId.Reactions:
            require(n == 1, "reactions with inertia or Rayleigh damping")
            self.reactions.clear()
            if self.opened:
                var forces = self.solver.reactions()
                if (
                    host.python_semantics()
                    and self.frozen_plain_pattern in self.builder.patterns_state.load_queries
                ):
                    apply_element_load_queries(self.builder, self.time)
                var tags: List[Int] = []
                for tag in self.builder.nodes.keys():
                    tags.append(tag)
                sort(tags)
                var width = len(forces) // len(tags)
                for i in range(len(tags)):
                    var values: List[Float64] = []
                    for j in range(self.builder.nodes[tags[i]].ndf):
                        var node_width = self.builder.nodes[tags[i]].ndf
                        values.append(
                            forces[i * width + j]
                            - self.nodal_rayleigh_force(tags[i], node_width, j + 1)
                        )
                    self.reactions[tags[i]] = values^
        elif spec.element_output():
            expect(n >= 2, command + " expects an element")
            var tag = args.integer(1)
            if spec.beam_matrix():
                var python = host.python_semantics()
                expect(
                    python or id != CommandId.SectionResponseType,
                    "unsupported command sectionResponseType",
                )
                expect(
                    n >= 3 or id == CommandId.BasicStiffness,
                    command + " expects an element and section",
                )
                if not self.opened:
                    return initial_beam_matrix_query(self.builder, command, args, tag, python)
            if id == CommandId.LocalForce and tag not in self.elements:
                return Reply(clear=True)
            require(self.opened, command + " before analyze")
            expect(tag in self.elements, "unknown element " + String(tag))
            return element_output_query(
                self.solver,
                command,
                args,
                self.elements[tag],
                host.python_semantics(),
            )
        elif id == CommandId.EleDynamicalForce:
            expect(n >= 2, "eleDynamicalForce expects an element")
            var tag = args.integer(1)
            var dof = optional_integer(args, n, 2, 0)
            var values = self.dynamical_force(tag)
            expect(dof <= len(values), "eleDynamicalForce DOF out of range")
            if dof > 0:
                if host.python_semantics():
                    return Reply([values[dof - 1]])
                return Reply(values[dof - 1])
            return Reply(values^)
        elif id == CommandId.EleForce or id == CommandId.EleResponse:
            if id == CommandId.EleForce and self.restored_database and not self.opened:
                var values = self.restored_element_force(args.integer(1))
                var dof = args.integer(2) if n > 2 else 0
                expect(dof <= len(values), "element force DOF out of range")
                return Reply(values[dof - 1]) if dof > 0 else Reply(values^)
            expect(n >= 2, command + " expects an element")
            var tag = args.integer(1)
            if id == CommandId.EleResponse and n == 3 and args.token(2) == "nodeTags":
                var values: List[Float64] = []
                for node in external_nodes(self.builder, tag):
                    values.append(Float64(node))
                return Reply(values^)
            if id == CommandId.EleResponse and not self.opened and n >= 3:
                var field_element = self.field_response_element(tag, args.word(2))
                if field_element != "":
                    return element_response(
                        self.solver, command, n, args, self.builder.dimension, field_element, False
                    )
            if (
                id == CommandId.EleResponse
                and not self.opened
                and n >= 3
                and args.token(2)
                in [
                    "sectionTags",
                    "sectionDisplacements",
                ]
            ):
                return self.initial_beam_section_response(
                    tag, args.token(2), args.token(3) if n > 3 else String("")
                )
            require(self.opened, command + " before analyze")
            expect(tag in self.elements, "unknown element " + String(tag))
            var kind = self.response_element_type(tag)
            return element_response(
                self.solver, command, n, args, self.builder.dimension, kind, self.live
            )
        elif id == CommandId.DomainChange:
            self.settings_changed = True
        elif id == CommandId.UpdateElementDomain:
            self.update_element_domain()
        elif id == CommandId.GetTime:
            require(n == 1, "getTime argument count")
            return Reply(self.reported_transient_time.or_else(self.time))
        elif id == CommandId.Reset:
            self.reset()
            return Reply(clear=not host.python_semantics())
        elif id == CommandId.Record:
            expect(n == 1, "record takes no arguments")
            self.record_current(False)
        elif id == CommandId.Initialize:
            expect(n == 1, "initialize takes no arguments")
            require(
                not self.builder.analysis_state.transient_analysis,
                "initialize outside static live analysis",
            )
            if self.builder.analysis_state.static_analysis:
                if not self.opened:
                    var configured_plain = (
                        self.builder.input.analysis.constraints_tag == ConstraintHandlerTag.Plain
                    )
                    promote_plain_constraints(self.builder)
                    finish_series(self.builder)
                    self.builder.input.analysis.numberer_tag = numberer_tag(
                        self.builder.analysis_state.numberer
                    )
                    var pattern = self.builder.input.pattern
                    var loads = self.builder.input.loads.copy()
                    var element_loads = self.builder.input.element_loads.copy()
                    self.open_domain(pattern, loads^, element_loads^, configured_plain)
                    self.pattern_changed = True
                _ = self.solver.query(
                    SessionQuery(
                        "initializeNumbering",
                        self.builder.input.analysis.constraints_tag,
                        "",
                        False,
                        numberer_tag(self.builder.analysis_state.numberer),
                    )
                )
                self.query_numbered = True
                self.query_system_fresh = False
            self.pending_sfi_mvlem_initialization.clear()
            for element in self.builder.input.elements:
                if (
                    element.type == "SFI_MVLEM"
                    and element.id not in self.builder.analysis_state.removed_elements
                ):
                    self.pending_sfi_mvlem_initialization.append(element.id)
            self.apply_sfi_mvlem_initialization()
        elif id == CommandId.Display:
            return Reply(clear=True)
        elif id == CommandId.GetPID or id == CommandId.GetNP:
            expect(n == 1, command + " takes no arguments")
            return Reply(0 if id == CommandId.GetPID else 1)
        elif id == CommandId.SetTime:
            expect(n == 2, "setTime expects one argument")
            self.set_time(args.number(1))
            set_builder_time(self.builder, self.time)
        elif id == CommandId.LoadConst:
            require(n == 1 or (n == 3 and args.word(1) == "-time"), "loadConst arguments")
            var time: Optional[Float64] = None
            if n == 3:
                time = args.number(2)
            self.load_const(time)
            if host.python_semantics() and self.builder.patterns_state.active_plain_tag >= 0:
                self.frozen_plain_pattern = self.builder.patterns_state.active_plain_tag
            freeze_plain_pattern_sps(self.builder)
            self.builder.input.pattern = PatternInput()
            self.builder.input.loads.clear()
            self.builder.input.element_loads.clear()
            self.builder.patterns_state.earlier_plain.clear()
            self.builder.patterns_state.active_plain_tag = -1
            if not self.commands.scoped_patterns:
                self.commands.end_pattern(self.builder)
            set_builder_time(self.builder, self.time)
        elif id == CommandId.Remove:
            require(n >= 2, "remove arguments")
            var kind = args.word(1)
            if kind == "recorders":
                require(n == 2, "remove recorders argument count")
                if self.opened:
                    self.solver.remove_recorders()
                self.preanalysis_recording = RecorderSeed()
                self.builder.input.recorders.clear()
                self.builder.input.recorder_nodes_pool.clear()
                self.builder.input.recorder_elements_pool.clear()
                self.builder.input.recorder_dofs_pool.clear()
                self.builder.input.recorder_modes_pool.clear()
                self.builder.input.recorder_sections_pool.clear()
            elif kind in ["mp", "MPconstraint"]:
                require(not self.opened, "remove mp requires a new domain after analyze")
                return dispatch_builder(self.builder, self.commands, command, args, host)
            elif kind in ["sp", "SPconstraint"]:
                require(n == 4, "remove sp expects node and DOF")
                var key = (args.integer(2), args.integer(3))
                if self.opened:
                    require(
                        self.open_constraints == "Transformation"
                        and self.builder.analysis_state.transient_analysis,
                        "remove sp after the session opened requires transient Transformation",
                    )
                    if key in self.builder.fixed_node_dofs:
                        self.released_fixities.append(key)
                    self.settings_changed = True
                    self.system_changed = True
                return patterns(self.builder, self.commands, command, args, host)
            elif kind == "timeSeries":
                require(n == 3, "remove timeSeries expects a tag")
                return patterns(self.builder, self.commands, command, args, host)
            elif kind == "parameter":
                return patterns(self.builder, self.commands, command, args, host)
            elif kind in ["node", "element", "ele"]:
                if self.opened:
                    ref state = self.builder.analysis_state
                    var supported = (
                        self.builder.dimension == 1
                        and self.builder.dofs == 1
                        and state.static_analysis
                        and state.linear_algorithm
                        and self.open_constraints in ["Plain", "Transformation"]
                        and state.integrator
                        and state.integrator.value().integrator_tag == IntegratorTypeTag.LoadControl
                        and len(self.builder.input.mp_constraints) == 0
                    )
                    for element in self.builder.input.elements:
                        supported = supported and element.type == "truss" and not element.truss_aux
                    require(supported, "remove " + kind + " requires a new domain after analyze")
                    require(n == 3, "remove " + kind + " expects a tag")
                    var tag = args.integer(2)
                    if kind == "node":
                        for element in self.builder.input.elements:
                            require(
                                element.id in state.removed_elements
                                or (element.node_1 != tag and element.node_2 != tag),
                                "remove all attached elements before removing a node",
                            )
                    self.settings_changed = True
                    self.reactions.clear()
                return patterns(self.builder, self.commands, command, args, host)
            elif kind == "loadPattern":
                require(n == 3, "remove loadPattern expects a tag")
                var tag = args.integer(2)
                if tag in self.builder.patterns_state.load_queries:
                    ref rows = self.builder.patterns_state.load_queries[tag]
                    require(
                        not rows.frozen
                        or (len(rows.node_tags) == 0 and len(rows.element_loads) == 0),
                        "remove loadPattern with committed constant loads",
                    )
                else:
                    require(
                        not self.frozen_loads, "remove loadPattern with committed constant loads"
                    )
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

    def point_displacement[
        A: CommandArgs
    ](mut self, command: String, args: A, python: Bool) raises -> Reply:
        var arbitrary = command == "cbdiDisplacement"
        expect(python or not arbitrary, "unknown command cbdiDisplacement")
        expect(args.count() >= 3, command + " expects an element and a location")
        var tag = args.integer(1)
        var xi = args.number(2) if arbitrary else 0.0
        var station = 1 if arbitrary else args.integer(2)
        if not self.opened:
            for elem in self.builder.input.elements:
                if elem.id != tag or tag in self.builder.analysis_state.removed_elements:
                    continue
                for section in self.builder.input.sections:
                    if section.id == elem.section and beam_has_point_displacement(
                        elem, section, arbitrary
                    ):
                        expect(
                            not arbitrary or 0.0 <= xi <= 1.0,
                            "cbdiDisplacement position out of range",
                        )
                        expect(
                            arbitrary or 1 <= station <= elem.num_int_pts,
                            "sectionDisplacement section index out of range",
                        )
                        return Reply(List[Float64](length=3, fill=0.0))
                return Reply(clear=True)
            raise Error("unknown element " + String(tag))
        var local = not arbitrary and args.count() >= 4 and "local" in args.word(3)
        var kind = (
            "section_point_local" if local else "section_point_global"
        ) if not arbitrary else "cbdi_point " + String(xi)
        var values = self.solver.element_response(tag, kind^, station)
        if len(values) == 0:
            return Reply(clear=True)
        return Reply(values^)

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
        if (
            not self.opened
            or is_domain_query(command)
            or command in ["wipe", "print", "getNDM", "getNDF", "setNodeCoord"]
        ):
            return
        # Reissuing BasicBuilder can change the default node width without
        # touching the assembled domain or the widths of its existing nodes.
        if (
            command == "model"
            and args.count() >= 4
            and is_basic_model(args.word(1))
            and args.word(2) == "-ndm"
            and args.integer(3) == self.builder.dimension
        ):
            return
        require(
            (
                changes_settings(command)
                and (
                    command != "constraints"
                    or self.builder.analysis_state.tcl_static_analysis
                    or (args.count() >= 2 and self.can_use_open_constraints(args.word(1)))
                )
            )
            or command
            in [
                "recorder",
                "pattern",
                "timeSeries",
                "stripXML",
                "ShallowFoundationGen",
                "PySimple1Gen",
                "TzSimple1Gen",
                "convertBinaryToText",
                "convertTextToBinary",
                "printGID",
            ]
            or (
                command == "equalDOF"
                and self.open_constraints == "Penalty"
                and self.builder.input.analysis.constraints == "Penalty"
            )
            or (
                self.commands.in_pattern
                and (
                    command
                    in ["load", "eleLoad", "groundMotion", "imposedMotion", "imposedSupportMotion"]
                    or (
                        command == "sp"
                        and (
                            self.builder.input.analysis.tcl_static_plain_handler
                            or (
                                self.open_constraints == "Transformation"
                                and self.builder.analysis_state.transient_analysis
                            )
                        )
                    )
                )
            ),
            command + " after the session opened",
        )
        if (
            command == "timeSeries"
            and args.count() > 2
            and args.word(1) not in ["SimulatedRandomProcess", "DiscretizedRandomProcess"]
        ):
            var tag = args.integer(2)
            require(
                tag not in self.known_series
                or (
                    tag in self.builder.patterns_state.series
                    and self.builder.patterns_state.series[tag].generated
                ),
                "time-series tag reassigned",
            )

    def static_sensitivity[
        A: CommandArgs
    ](mut self, command: String, args: A, python: Bool) raises -> Reply:
        var velocity = command in ["sensNodeVel", "sensNodeAccel"]
        var pressure = command == "sensNodePressure"
        expect(args.count() >= (4 if velocity else 3), command + " argument count")
        var node = args.integer(1)
        if pressure and node not in self.builder.elements_state.pressure_nodes:
            return Reply(0.0)
        if velocity:
            expect(node in self.builder.nodes, "unknown sensitivity node")
            _ = args.integer(2)
        var parameter = args.integer(3 if velocity else 2)
        ref state = self.builder.analysis_state
        expect(parameter in state.parameter_values, "unknown sensitivity parameter")
        var structural = (
            parameter in state.solid_parameters or parameter in state.permeability_parameters
        )
        if command == "sensLambda":
            expect(
                node in self.builder.patterns_state.pattern_tags,
                "unknown sensitivity load pattern",
            )
            if python and self.sensitivity_mode == 0:
                if self.opened:
                    var result = self.solver.query(
                        SessionQuery("sensPlanarFiberLambda", parameter, "", False, 1)
                    )
                    return Reply(result.values[0])
                return Reply(0.0)
            if structural and self.opened and state.integrator:
                if (
                    self.sensitivities_ready
                    and state.integrator.value().integrator_tag
                    == IntegratorTypeTag.DisplacementControl
                    and len(self.planar_fiber_sensitivity_parameters(True)) > 0
                ):
                    var result = self.solver.query(
                        SessionQuery("sensPlanarFiberLambda", parameter, "", False, 1)
                    )
                    return Reply(result.values[0])
                expect(
                    state.integrator.value().integrator_tag == IntegratorTypeTag.LoadControl,
                    "load factor sensitivity requires LoadControl",
                )
        elif structural and self.opened:
            expect(not state.transient_analysis, "transient response sensitivity is unavailable")
        return Reply(0.0)

    def database_command[
        A: CommandArgs
    ](mut self, command: String, args: A, python: Bool) raises -> Reply:
        if command == "database":
            self.database_registered = True
            expect(args.count() >= 3, "database expects File and a path")
            expect(args.word(1) == "File", "no database type exists for " + args.word(1))
            self.database_path = args.word(2)
            return Reply()
        expect(python or self.database_registered, 'invalid command name "' + command + '"')
        expect(args.count() >= 2, command + " expects a commit tag")
        var commit = args.integer(1)
        if self.database_path == "":
            expect(not python, command + " has no database")
            return Reply()
        if command == "save":
            var states = self.committed_node_edits.copy()
            if self.opened:
                for tag in self.builder.nodes.keys():
                    if tag in states or tag in self.builder.analysis_state.removed_nodes:
                        continue
                    var response = self.solver.node_state(tag)
                    var width = self.builder.nodes[tag].ndf
                    var values = List[Float64]()
                    for component in range(3):
                        for i in range(width):
                            values.append(response.values[component * response.node_dofs + i])
                    states[tag] = values^
            var domain = capture_database_domain(self.builder, self.time, self.opened, states)
            save_file_domain(self.database_path, commit, domain, self.database_tags)
            return Reply()
        var prefix = self.database_path.copy()
        var domain = restore_file_domain(prefix, commit)
        # Restore the solver layout from the saved nodes. Python's model
        # defaults survive wipe and are independent of that layout.
        var defaults = self.interpreter_dimensions.or_else(
            (self.builder.dimension, self.builder.dofs)
        )
        var restored = apply_database_domain(domain, 0, 0)
        var analysis = self.builder.input.analysis
        var state = AnalysisState()
        swap(state, self.builder.analysis_state)
        var scoped = self.commands.scoped_patterns
        self.close_domain()
        self.database_path = prefix^
        self.restored_database = True
        self.interpreter_dimensions = defaults
        swap(self.builder, restored.builder)
        self.builder.input.analysis = analysis
        self.builder.analysis_state = state^
        self.builder.analysis_state.steps = 0
        self.builder.analysis_state.removed_nodes.clear()
        self.builder.analysis_state.removed_elements.clear()
        swap(self.committed_node_edits, restored.states)
        self.commands = CommandState(scoped)
        self.commands.in_pattern = not scoped and self.builder.input.pattern.has_pattern
        for element in self.builder.input.elements:
            self.elements[element.id] = element.type
        self.set_time(domain.time)
        return Reply()

    def dynamical_force(mut self, tag: Int) raises -> List[Float64]:
        expect(
            tag in self.builder.elements_state.element_tags
            and tag not in self.builder.analysis_state.removed_elements,
            "unknown element " + String(tag),
        )
        var query = SessionQuery("element", tag, "element_dynamic_force", False, 1)
        query.dynamic_rayleigh = self.builder.analysis_state.rayleigh
        var edits = self.committed_node_edits.copy()
        for node in self.trial_node_edits.keys():
            edits[node] = self.trial_node_edits[node].copy()
        for node in self.builder.analysis_state.removed_nodes:
            if node in edits:
                _ = edits.pop(node)
        if len(edits):
            query.dynamic_node_states = edits^
        if self.opened:
            var response = self.solver.query(query^)
            return response.values.copy()

        # A query on the model does not freeze the builder or start an analysis.
        var temporary = CaseSession()
        temporary.open(self.recording_input(), self.source, self.output.copy())
        var response = temporary.query(query^)
        return response.values.copy()

    def restored_element_force(self, tag: Int) raises -> List[Float64]:
        return restored_truss_force(self.builder, self.committed_node_edits, tag)

    def number_for_recording(mut self, mut solver: CaseSession, capture: Bool) raises:
        _ = solver.query(
            SessionQuery(
                "initializeNumbering",
                self.builder.input.analysis.constraints_tag,
                "",
                False,
                numberer_tag(self.builder.analysis_state.numberer),
            )
        )
        if not capture:
            self.query_numbered = True
            self.query_system_fresh = False
            return
        self.preanalysis_equations.clear()
        var response = solver.query(SessionQuery("systemSize", 0, "", False, 1))
        self.preanalysis_system_size = Int(response.values[0])
        for tag in self.builder.nodes.keys():
            if tag in self.builder.analysis_state.removed_nodes:
                continue
            var values = solver.query(SessionQuery("nodeDOFs", tag, "", False, 1))
            var equations = List[Int]()
            for value in values.values:
                equations.append(Int(value))
            self.preanalysis_equations[tag] = equations^

    def recording_input(mut self) raises -> CaseInput:
        var snapshot = CaseBuilder()
        snapshot.dimension = self.builder.dimension
        snapshot.dofs = self.builder.dofs
        snapshot.nodes = self.builder.nodes.copy()
        for tag in self.builder.analysis_state.removed_nodes:
            if tag in snapshot.nodes:
                _ = snapshot.nodes.pop(tag)
        snapshot.stale_element_coordinates = self.builder.stale_element_coordinates.copy()
        var input = recorder_snapshot(self.builder.input)
        ref active = self.builder.input
        input.analysis = active.analysis
        input.analysis.type = "staged"
        input.analysis.type_tag = AnalysisTypeTag.Staged
        input.analysis.numberer_tag = numberer_tag(self.builder.analysis_state.numberer)
        input.sections = active.sections.copy()
        input.fiber_patches = active.fiber_patches.copy()
        input.fiber_layers = active.fiber_layers.copy()
        input.fibers = active.fibers.copy()
        input.shell_layers = active.shell_layers.copy()
        input.pimy_definitions = active.pimy_definitions.copy()
        input.pdmy_definitions = active.pdmy_definitions.copy()
        input.materials = active.materials.copy()
        for item in active.elements:
            if item.id not in self.builder.analysis_state.removed_elements:
                input.elements.append(item.copy())
        input.masses = active.masses.copy()
        input.mp_constraints = active.mp_constraints.copy()
        input.equation_constraints = active.equation_constraints.copy()
        input.dampings = active.dampings.copy()
        input.rayleigh = active.rayleigh
        snapshot.input = input^
        snapshot.patterns_state.tags = self.builder.patterns_state.tags.copy()
        for tag in snapshot.patterns_state.tags:
            ref series = self.builder.patterns_state.series[tag]
            var times: Optional[List[Float64]] = None
            if series.times:
                times = series.times.value().copy()
            snapshot.patterns_state.series[tag] = SeriesDefinition(
                series.input, series.generated, series.values.copy(), times^
            )
        finish_series(snapshot)
        if self.builder.input.analysis.constraints_tag == ConstraintHandlerTag.Plain:
            promote_plain_constraints(snapshot)
        return finish(snapshot, False)

    def record_current(mut self, initialize: Bool) raises:
        var command = SessionCommand("recordCurrent")
        command.time = self.time
        command.node_states = self.committed_node_edits.copy()
        for tag in self.trial_node_edits.keys():
            command.node_states[tag] = self.trial_node_edits[tag].copy()
        if self.opened:
            if initialize:
                # The live solver already owns the analysis numbering.
                var solver = CaseSession()
                swap(solver, self.solver)
                try:
                    self.number_for_recording(solver, False)
                finally:
                    swap(solver, self.solver)
            self.refresh_recorders()
            if len(self.builder.input.recorders):
                var response = self.solver.request(command^)
                if response.reactions:
                    self.reactions = response.reactions.take()
            return
        if not initialize and not len(self.builder.input.recorders):
            return
        var temporary = CaseSession()
        temporary.open(self.recording_input(), self.source, self.output.copy(), recording_only=True)
        try:
            if initialize:
                self.number_for_recording(temporary, True)
            if len(self.builder.input.recorders):
                command.steps = 0
                command.recorder_seed = self.preanalysis_recording.copy()
                var result = temporary.request(command^)
                self.preanalysis_recording = result.recorder_seed.take()
                if result.reactions:
                    self.reactions = result.reactions.take()
        finally:
            temporary.wipe()

    def iga_element_query[
        A: CommandArgs
    ](self, command: String, args: A, python: Bool) raises -> Reply:
        var reply = domain_query(self.builder, command, args, True)
        var values = reply.value[List[Int]].copy()
        if command == "getNumElements":
            values[0] += len(self.iga_patches)
            return tag_reply(values^, python)
        if command == "getEleTags":
            for tag in self.iga_patches.keys():
                values.append(tag)
            sort(values)
            return tag_reply(values^, python)
        var tags: List[Int] = []
        for element in self.builder.input.elements:
            if element.id not in self.builder.analysis_state.removed_elements:
                tags.append(element.id)
        sort(tags)
        var identities = Dict[Int, Int]()
        for i in range(len(tags)):
            identities[tags[i]] = values[i]
        for tag in self.iga_patches.keys():
            tags.append(tag)
            identities[tag] = 1
        sort(tags)
        values.clear()
        for tag in tags:
            values.append(identities[tag])
        return tag_reply(values^, python)

    def initial_beam_section_response(self, tag: Int, name: String, option: String) raises -> Reply:
        for elem in self.builder.input.elements:
            if elem.id != tag or tag in self.builder.analysis_state.removed_elements:
                continue
            var response = beam_geometry_response(elem.type, name, option)
            if not response or not len(elem.beam_section_tags):
                break
            if name == "sectionTags":
                return Reply(beam_section_tag_values(elem))
            ref a = self.builder.nodes[elem.node_1]
            ref b = self.builder.nodes[elem.node_2]
            for section in self.builder.input.sections:
                if section.id != elem.section:
                    continue
                var zeros = List[Float64](length=elem.num_int_pts, fill=0.0)
                var node_i = self.trial_node_edits.get(
                    elem.node_1, self.committed_node_edits.get(elem.node_1, [0.0, 0.0, 0.0])
                )
                var node_j = self.trial_node_edits.get(
                    elem.node_2, self.committed_node_edits.get(elem.node_2, [0.0, 0.0, 0.0])
                )
                return Reply(
                    beam_section_displacements(
                        elem,
                        a,
                        b,
                        section,
                        node_i,
                        node_j,
                        zeros,
                        zeros,
                        response.value() == "sectionDisplacements local",
                    )
                )
            break
        return Reply(List[Float64]())

    def field_response_element(self, tag: Int, response: String) raises -> String:
        if (
            quad_field_response(response) == ""
            or tag in self.builder.analysis_state.removed_elements
        ):
            return ""
        if self.opened:
            var kind = self.elements.get(tag, "")
            return kind if kind in ["fourNodeQuad", "quad", "tri6n"] else ""
        for element in self.builder.input.elements:
            if element.id == tag and element.type in ["fourNodeQuad", "quad", "tri6n"]:
                return element.type
        return ""

    def dispatch[A: CommandArgs](mut self, command: String, args: A) raises -> Reply:
        return self.dispatch(command, args, DefaultHost())

    def dispatch[
        A: CommandArgs, H: CommandHost
    ](mut self, command: String, args: A, host: H) raises -> Reply:
        return self.dispatch_command(command_spec(command), command, args, host)

    def dispatch_command[
        A: CommandArgs, H: CommandHost
    ](mut self, spec: CommandSpec, command: String, args: A, host: H) raises -> Reply:
        """Dispatches `command`, whose table row the caller has looked up."""
        self.prepare_command(spec)
        if spec.session() and len(self.iga_patches) == 0:
            return self.dispatch_session_command(spec, command, args, host)
        if command == "IGA":
            if not host.python_semantics():
                expect(args.count() >= 3, "IGA requires a subcommand and tag")
                if args.word(1) != "Patch":
                    return Reply(clear=True)
            self.check_builder_command(command, args)
            create_iga_patch(self.builder, self.iga_patches, args)
            return Reply()
        if len(self.iga_patches):
            if (
                command in ["eleType", "getEleClassTags", "eleNodes", "eleResponse", "eleForce"]
                and args.count() >= 2
            ):
                var tag = args.integer(1)
                if tag in self.iga_patches:
                    if command == "eleType":
                        return Reply(String("IGASurfacePatch"))
                    if command == "getEleClassTags":
                        return tag_reply(List[Int](length=1, fill=1), host.python_semantics())
                    if command == "eleResponse":
                        return self.iga_patches[tag].response(args.word(2))
                    return Reply(List[Int]())
            if command in ["getEleTags", "getEleClassTags", "getNumElements"] and args.count() == 1:
                return self.iga_element_query(command, args, host.python_semantics())
            if command == "remove" and args.count() == 3 and args.token(1) in ["element", "ele"]:
                var tag = args.integer(2)
                if tag in self.iga_patches:
                    _ = self.iga_patches.pop(tag)
                    self.builder.elements_state.element_tags.remove(tag)
                    return Reply()
        if command in ["sensNodeVel", "sensNodeAccel", "sensNodePressure", "sensLambda"]:
            return self.static_sensitivity(command, args, host.python_semantics())
        if command == "load" and self.opened and host.python_semantics():
            var tag = self.frozen_plain_pattern
            if tag in self.builder.patterns_state.load_queries:
                ref pattern = self.builder.patterns_state.load_queries[tag]
                if pattern.frozen:
                    var factor = pattern.applied_factor
                    return self.add_frozen_nodal_load(args, host, tag, factor)
        if command == "updateMaterials" and self.opened:
            var updates = update_truss_materials(self.builder, args, host.python_semantics(), True)
            if len(updates):
                var request = SessionCommand("updateTrussParameters")
                request.truss_parameter_updates = updates^
                _ = self.solver.request(request^)
                self.settings_changed = True
            return Reply()
        if command == "updateParameter" and args.count() == 3:
            var parameter = args.integer(1)
            if parameter in self.builder.analysis_state.node_parameters:
                var (node, dof, kind) = self.builder.analysis_state.node_parameters[parameter]
                var value = args.number(2)
                if (
                    kind == "coord"
                    and self.opened
                    and (value != self.builder.analysis_state.parameter_values[parameter])
                ):
                    self.update_element_domain(node, dof, value)
        if command in ["database", "save", "restore"]:
            return self.database_command(command, args, host.python_semantics())

        if command in definition_commands():
            require(host.python_semantics() or self.reliability_enabled, "reliability is required")
            define_process(self.builder, command, args, host.python_semantics())
            return Reply()
        if command == "mass" and self.opened:
            var parsed = read_mass(self.builder, args, host.python_semantics())
            var update = SessionCommand("setNodalMass")
            update.query.tag = parsed[0]
            update.nodal_mass = parsed[1].copy()
            _ = self.solver.request(update^)
            add_mass(self.builder, parsed[0], parsed[1])
            self.settings_changed = True
            return Reply()
        if command == "classType" and host.python_semantics():
            return object_class_type(self.object_classes, args)
        if command == "sdfResponse":
            return sdf_response(self.builder, args, host)
        if command in ["cbdiDisplacement", "sectionDisplacement"]:
            return self.point_displacement(command, args, host.python_semantics())
        if spec.session():
            return self.dispatch_session_command(spec, command, args, host)
        if command == "wipe":
            self.close_domain()
            self.recorder_tag = 0
        self.check_builder_command(command, args)
        if (
            command == "constraints"
            and (self.open_penalty_overlay or self.open_lagrange_overlay)
            and self.builder.input.analysis.constraints != "Transformation"
            and args.count() >= 2
            and args.word(1) == "Transformation"
            and (
                self.builder.analysis_state.static_analysis
                or self.builder.analysis_state.transient_analysis
            )
        ):
            if host.python_semantics():
                host.write_diagnostic("WARNING can't set handler after analysis is created\n")
            else:
                # Tcl keeps the current handler until a different analysis is created.
                # The prepared Transformation layout retains the committed gravity state.
                self.pending_transformation = True
            return Reply()
        if command == "model":
            self.interpreter_dimensions = None
        if command == "element" and args.count() >= 2:
            var kind = args.word(1)
            if args.count() == 6 and kind.lower() in ["truss", "corottruss"]:
                prepare_truss_section(self.builder, args.integer(5))
        if command == "equalDOF" and self.opened:
            require(
                self.open_constraints == "Penalty"
                and self.builder.input.analysis.constraints == "Penalty",
                "equalDOF after the session opened",
            )
            var reply = dispatch_builder(self.builder, self.commands, command, args, host)
            var retained = args.integer(1)
            var constrained = args.integer(2)
            var dofs: List[Int] = []
            var retained_displacement: List[Float64] = []
            var constrained_displacement: List[Float64] = []
            for i in range(3, min(args.count(), 9)):
                var dof = args.integer(i)
                dofs.append(dof)
                retained_displacement.append(self.penalty_constraint_displacement(retained, dof))
                constrained_displacement.append(
                    self.penalty_constraint_displacement(constrained, dof)
                )
            var update = SessionCommand("addPenaltyEqualDof")
            update.penalty_equal_dof = PenaltyEqualDof(
                retained, constrained, dofs^, retained_displacement^, constrained_displacement^
            )
            _ = self.solver.request(update^)
            self.settings_changed = True
            return reply^
        var settings_before = self.solver_settings_signature(command)
        var static_before = self.builder.analysis_state.static_analysis
        var transient_before = self.builder.analysis_state.transient_analysis
        var variable_before = self.builder.analysis_state.variable_transient_analysis
        var reply = dispatch_builder(self.builder, self.commands, command, args, host)
        if (
            command in ["integrator", "wipeAnalysis"]
            and host.python_semantics()
            and self.sensitivity_mode != 0
        ):
            # OpenSeesPy activates sensitivities on the integrator instance.
            self.sensitivity_mode = 0
            self.sensitivities_ready = False
            self.settings_changed = True
            self.integrator_changed = True
        if command == "pattern":
            self.frozen_plain_pattern = -1
        if command in ["constraints", "wipeAnalysis"]:
            self.pending_transformation = False
        elif (
            command == "analysis"
            and self.pending_transformation
            and (
                static_before != self.builder.analysis_state.static_analysis
                or transient_before != self.builder.analysis_state.transient_analysis
                or variable_before != self.builder.analysis_state.variable_transient_analysis
            )
        ):
            var previous_analysis = "StaticAnalysis" if static_before else "TransientAnalysis"
            host.write_diagnostic(
                "WARNING: analysis .. "
                + previous_analysis
                + " already exists => wipeAnalysis not invoked, problems may arise\n"
            )
            self.builder.input.analysis.constraints = "Transformation"
            self.builder.input.analysis.constraints_tag = ConstraintHandlerTag.Transformation
            self.builder.analysis_state.has_constraints = True
            self.pending_transformation = False
        if command == "pattern" and args.count() >= 2 and args.token(1) == "UniformExcitation":
            var latest = len(self.builder.input.pattern.excitations) - 1
            var excitation = self.builder.input.pattern.excitations[latest]
            if excitation.initial_velocity != 0.0:
                var tags: List[Int] = []
                for tag in self.builder.nodes.keys():
                    tags.append(tag)
                for tag in tags:
                    ref node = self.builder.nodes[tag]
                    if excitation.direction > node.ndf:
                        continue
                    var fixed = False
                    for i in range(node.constraint_count):
                        fixed = fixed or node.constraint_dof(i) == excitation.direction
                    if not fixed:
                        self.edit_node_state(
                            tag, 1, excitation.direction, excitation.initial_velocity, True
                        )
                # Apply the velocity when the pattern is added, once per domain.
                self.builder.input.pattern.excitations[latest].initial_velocity = 0.0
        if command == "element" and args.word(1) in [
            "truss",
            "Truss",
            "trussSection",
            "TrussSection",
        ]:
            self.refresh_truss_reference(len(self.builder.input.elements) - 1)
        if command in ["parameter", "updateParameter"] and args.count() >= 2:
            var parameter = args.integer(1)
            if command == "updateParameter" and self.opened:
                var request = SessionCommand("updateTrussParameters")
                for element, property in self.builder.analysis_state.solid_parameters.get(
                    parameter, []
                ):
                    if property == "trussArea" and element in self.elements:
                        request.truss_parameter_updates.append(
                            ElementParameterUpdate(element, property, args.number(2))
                        )
                if request.truss_parameter_updates:
                    _ = self.solver.request(request^)
                    self.settings_changed = True
            if (
                command == "updateParameter"
                and parameter in self.builder.analysis_state.load_parameters
            ):
                self.pattern_changed = True
            if parameter in self.builder.stochastic.parameters:
                var (pattern_tag, _) = self.builder.stochastic.parameters[parameter]
                self.changed_process_series.add(
                    self.builder.patterns_state.load_queries[pattern_tag].time_series
                )
        if command in ["uniaxialMaterial", "nDMaterial", "section", "damping"]:
            register_object_class(self.builder, self.object_classes, command, args)
        if command == "wipeAnalysis":
            self.preanalysis_equations.clear()
            self.preanalysis_system_size = None
        if command == "test" or command == "wipeAnalysis":
            self.query_test_fresh = True
        if command == "algorithm" or command == "wipeAnalysis":
            self.query_algorithm_fresh = True
            self.query_algorithm_configured = command == "algorithm"
        if command == "system" or command == "wipeAnalysis":
            self.query_system_fresh = True
        if command in ["system", "wipeAnalysis"]:
            self.system_changed = True
        if command == "wipeAnalysis":
            self.query_numbered = False
        if changes_settings(command) and not self.keeps_solver_settings(command, settings_before):
            self.settings_changed = True
            if command == "integrator" or command == "wipeAnalysis":
                self.integrator_changed = True
                self.failed_increment = None
            elif (
                command in ["numberer", "analysis", "constraints"]
                and self.builder.analysis_state.integrator
                and self.builder.analysis_state.integrator.value().integrator_tag
                == IntegratorTypeTag.ExplicitDifference
            ):
                self.integrator_changed = True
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
