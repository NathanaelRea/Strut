from std.collections import Set
from solver.run_case.analysis.variable_time_step import VariableTimeStep
from .nd_materials_state import same_nd_material_stages
from engine_api.builder.analysis_state import AnalysisState
from solver.run_case.input_types import nonlinear_test_type_tag
from std.math import abs, isfinite
from engine_api.debug import same_stage_loads, same_stage_settings
from engine_api.builder.constraints import fix_node
from solver.run_case.input_types import (
    MPConstraintInput,
    is_single_update_integrator,
    SolverAttemptInput,
    StageInput,
    analysis_system_tag,
    _apply_analysis_system_options,
    numberer_tag,
)
from tag_types import (
    AnalysisAlgorithmTag,
    AnalysisSystemTag,
    AnalysisTypeTag,
    ConstraintHandlerTag,
    IntegratorTypeTag,
    PatternTypeTag,
)
from engine_api.case_builder import CaseBuilder, require_builder
from engine_api.builder.patterns import (
    finish_series,
    freeze_plain_pattern_sps,
    stage_plain_patterns,
)
from tag_types import TimeSeriesTypeTag
from solver.run_case.input_types import PatternInput


def analyze(
    mut self: CaseBuilder,
    steps: Int,
    dt: Optional[Float64] = None,
    retries: List[SolverAttemptInput] = [],
    continuation: Optional[Tuple[Float64, Int]] = None,
    displacement_limit: Optional[Float64] = None,
    variable_step: Optional[VariableTimeStep] = None,
) raises:
    require_builder(steps > 0)
    var attempt = self.analysis_state.algorithm
    var stage = StageInput()
    stage.reset_superlu_order = self.analysis_state.superlu_replaced
    require_builder(Bool(self.analysis_state.integrator))
    stage.analysis = self.analysis_state.integrator.value()
    stage.analysis.creep_enabled = self.analysis_state.creep_enabled
    stage.analysis.displacement_limit = displacement_limit
    var integrator_tag = stage.analysis.integrator_tag
    if self.analysis_state.transient_analysis:
        require_builder(Bool(dt) and not self.analysis_state.static_integrator)
        var explicit = is_single_update_integrator(stage.analysis.integrator_tag)
        var matrix_only = integrator_tag == IntegratorTypeTag.GimmeMCK
        require_builder(isfinite(dt.value()) and (matrix_only or dt.value() > 0.0))
        if matrix_only:
            require_builder(
                self.analysis_state.system == "FullGeneral"
                and not variable_step
                and self.input.analysis.constraints_tag
                in [ConstraintHandlerTag.Plain, ConstraintHandlerTag.Transformation]
                and (self.analysis_state.linear_algorithm or attempt.algorithm == "Newton")
            )
        require_builder(not explicit or self.analysis_state.linear_algorithm)
        stage.analysis.supplemental.modal_damping_matrix = self.analysis_state.modal_damping_matrix
        stage.analysis.supplemental.modal_damping = self.analysis_state.modal_damping.copy()
        stage.analysis.supplemental.modal_damping_num_modes = (
            self.analysis_state.modal_damping_modes
        )
        var has_truss_reference_offset = False
        for element in self.input.elements:
            if element.truss_initial_displacement != SIMD[DType.float64, 4](0.0):
                has_truss_reference_offset = True
                break
        var nonlinear = (
            matrix_only
            or analysis_system_tag(self.analysis_state.system) == AnalysisSystemTag.Diagonal
            or has_truss_reference_offset
            or self.analysis_state.creep_enabled
            or self.analysis_state.modal_damping_modes > 0
            or not self.analysis_state.linear_algorithm
            or self.input.analysis.constraints_tag == ConstraintHandlerTag.Penalty
        )
        stage.analysis.type = "transient_nonlinear" if nonlinear else "transient_linear"
        stage.analysis.type_tag = (
            AnalysisTypeTag.TransientNonlinear if nonlinear else AnalysisTypeTag.TransientLinear
        )
        stage.analysis.dt = 0.0 if matrix_only else dt.value()
        stage.analysis.variable_time_step = variable_step
        stage.analysis.has_start_time = not self.analysis_state.adaptive_time_unresolved
        stage.analysis.start_time = self.analysis_state.current_time
        if self.analysis_state.linear_algorithm and (
            nonlinear
            or variable_step
            or stage.analysis.integrator_tag != IntegratorTypeTag.Newmark
            or stage.analysis.integrator_form != "D"
        ):
            attempt.algorithm = "Linear"
            attempt.algorithm_tag = AnalysisAlgorithmTag.Unknown
    else:
        require_builder(
            self.analysis_state.static_analysis
            and not dt
            and self.analysis_state.static_integrator
            and (
                self.input.pattern.type_tag == PatternTypeTag.Plain
                or (
                    integrator_tag == IntegratorTypeTag.DisplacementControl
                    and self.input.pattern.type_tag == PatternTypeTag.UniformExcitation
                )
            )
        )
        stage.analysis.type = "static_nonlinear"
        stage.analysis.type_tag = AnalysisTypeTag.StaticNonlinear
        if integrator_tag == IntegratorTypeTag.LoadControl:
            stage.resume_load_control = self.analysis_state.load_control_has_run
        else:
            require_builder(
                self.input.analysis.constraints_tag != ConstraintHandlerTag.Penalty
                or integrator_tag == IntegratorTypeTag.DisplacementControl
            )
            stage.has_resume_static_path = (
                integrator_tag
                in [
                    IntegratorTypeTag.ArcLength,
                    IntegratorTypeTag.ArcLength1,
                    IntegratorTypeTag.MinUnbalDispNorm,
                    IntegratorTypeTag.EQPath,
                ]
                or stage.analysis.integrator_signed_bounds
                or stage.analysis.integrator_initial_tangent
            )
            if integrator_tag == IntegratorTypeTag.DisplacementControl:
                for material in self.input.materials:
                    if material.type in ["CycLiqCP", "CycLiqCPSP", "ASDConcrete1D", "ASDSteel1D"]:
                        stage.has_resume_static_path = True
                        break
            stage.resume_static_path = (
                stage.has_resume_static_path and self.analysis_state.static_path_has_run
            )
    stage.analysis.constraints = self.input.analysis.constraints
    stage.analysis.constraints_tag = self.input.analysis.constraints_tag
    stage.analysis.tcl_static_plain_handler = self.input.analysis.tcl_static_plain_handler
    stage.analysis.auto_constraints = self.input.analysis.auto_constraints
    stage.analysis.lagrange_sp = self.input.analysis.lagrange_sp
    stage.analysis.lagrange_mp = self.input.analysis.lagrange_mp
    if stage.analysis.constraints_tag == ConstraintHandlerTag.Penalty:
        stage.analysis.penalty_sp = self.analysis_state.penalty_sp
        stage.analysis.penalty_mp = self.analysis_state.penalty_mp
    if len(self.patterns_state.imposed_motions) > 0:
        require_builder(self.analysis_state.transient_analysis)
        # The Transformation handler only enforces displacements from SPs it saw at setup.
        var first_late = len(self.patterns_state.imposed_motions)
        if self.patterns_state.first_late_imposed_motion:
            first_late = self.patterns_state.first_late_imposed_motion.value()
        if stage.analysis.constraints_tag != ConstraintHandlerTag.Penalty:
            require_builder(
                stage.analysis.constraints_tag
                in [ConstraintHandlerTag.Plain, ConstraintHandlerTag.Transformation]
            )
            require_builder(self.dimension != 2 or self.analysis_state.has_constraints)
            for index in range(len(self.patterns_state.imposed_motions)):
                if (
                    stage.analysis.constraints_tag == ConstraintHandlerTag.Transformation
                    and index < first_late
                ):
                    # The imposed-motion SP itself removes this equation.
                    continue
                ref motion = self.patterns_state.imposed_motions[index]
                var node = self.nodes[motion.node]
                var fixed = List[Int]()
                for i in range(node.constraint_count):
                    fixed.append(node.constraint_dof(i))
                require_builder(motion.dof in fixed)
        stage.analysis.supplemental.support_motions = self.patterns_state.imposed_motions.copy()
        if stage.analysis.constraints_tag == ConstraintHandlerTag.Transformation:
            stage.analysis.supplemental.impose_support_displacements = first_late > 0
            stage.analysis.supplemental.support_displacement_count = first_late
        stage.analysis.type = "transient_nonlinear"
        stage.analysis.type_tag = AnalysisTypeTag.TransientNonlinear
    stage.analysis.steps = steps
    if self.analysis_state.start_time and (
        self.analysis_state.transient_analysis
        or integrator_tag == IntegratorTypeTag.LoadControl
        or stage.has_resume_static_path
    ):
        stage.analysis.has_start_time = True
        stage.analysis.start_time = self.analysis_state.start_time.value()
    stage.analysis.system = self.analysis_state.system
    if (
        not self.analysis_state.has_system
        and integrator_tag == IntegratorTypeTag.MinUnbalDispNorm
        and stage.analysis.min_unbal_disp_norm.use_determinant
    ):
        stage.analysis.system = "ProfileSPD"
    stage.analysis.system_tag = analysis_system_tag(stage.analysis.system)
    _apply_analysis_system_options(stage.analysis, self.analysis_state.system_options)
    for option in self.analysis_state.system_options:
        if stage.analysis.system_options_serialized != "":
            stage.analysis.system_options_serialized += "\x1f"
        stage.analysis.system_options_serialized += option
    stage.analysis.numberer_tag = numberer_tag(self.analysis_state.numberer)
    stage.analysis.algorithm = attempt.algorithm
    if self.analysis_state.static_analysis and self.analysis_state.linear_algorithm:
        stage.analysis.algorithm = "Linear"
    stage.analysis.algorithm_tag = attempt.algorithm_tag
    stage.analysis.test_type = self.analysis_state.test_type
    stage.analysis.test_type_tag = nonlinear_test_type_tag(self.analysis_state.test_type)
    stage.analysis.test_options = self.analysis_state.test_options
    stage.analysis.tol = self.analysis_state.tolerance
    stage.analysis.max_iters = self.analysis_state.max_iterations
    if self.analysis_state.linear_algorithm and (
        stage.analysis.integrator_type == "HarmonicSteadyState"
        or (
            self.analysis_state.static_analysis
            and stage.analysis.system_tag == AnalysisSystemTag.Diagonal
        )
    ):
        stage.analysis.test_type = "FixedNumIter"
        stage.analysis.test_type_tag = nonlinear_test_type_tag("FixedNumIter")
        stage.analysis.max_iters = 1
    stage.analysis.solver_chain_count = 1 + len(retries)
    stage.analysis.has_solver_chain_override = len(retries) > 0
    if continuation:
        var (target, max_steps) = continuation.value()
        stage.analysis.step_retry_enabled = True
        stage.analysis.step_retry_continue_after_failure = True
        stage.analysis.step_retry_continue_target_disp = target
        stage.analysis.step_retry_continue_max_steps = max_steps
    if integrator_tag == IntegratorTypeTag.DisplacementControl:
        # A failed Newton step returns to the Tcl caller. Do not insert a
        # ModifiedNewtonInitial attempt or an implicit displacement cutback.
        if attempt.algorithm_tag == AnalysisAlgorithmTag.Newton:
            stage.analysis.has_solver_chain_override = True
            stage.analysis.integrator_max_cutbacks = 0
        elif continuation:
            stage.analysis.integrator_max_cutbacks = 0
    attempt.test_type = stage.analysis.test_type
    attempt.test_type_tag = stage.analysis.test_type_tag
    attempt.test_options = stage.analysis.test_options
    attempt.tol = stage.analysis.tol
    attempt.max_iters = stage.analysis.max_iters
    stage.analysis_solver_chain_pool.append(attempt)
    for retry in retries:
        stage.analysis_solver_chain_pool.append(retry)
    if len(self.analysis_state.prescribed_pressures) > 0:
        require_builder(
            self.analysis_state.transient_analysis
            and stage.analysis.constraints_tag == ConstraintHandlerTag.Transformation
        )
        stage.prescribed_pressures = self.analysis_state.prescribed_pressures.copy()
        stage.analysis.type = "transient_nonlinear"
        stage.analysis.type_tag = AnalysisTypeTag.TransientNonlinear
    stage.sample_before = self.analysis_state.pending_samples.copy()
    stage.material_stages = self.analysis_state.material_stages.copy()
    self.analysis_state.nd_material_stages.snapshot(stage)
    stage.permeability_updates = self.analysis_state.permeability_updates.copy()
    stage.quad_up_parameter_updates = self.analysis_state.quad_up_parameter_updates.copy()
    stage.asd_boundary_updates = self.analysis_state.asd_boundary_updates.copy()
    stage.lysmer_updates = self.analysis_state.lysmer_updates.copy()
    stage.rocking_updates = self.analysis_state.rocking_updates.copy()
    stage.contact_friction = self.analysis_state.pending_contact_friction
    if self.analysis_state.initial_state_reset:
        stage.has_initial_state_reset = True
        stage.capture_initial_state = self.analysis_state.initial_state_reset.value()
        stage.preserve_newmark_on_initial_state_reset = (
            self.analysis_state.preserve_newmark_on_initial_state_reset
        )
    stage.rayleigh = self.analysis_state.rayleigh
    stage.removed_nodes = self.analysis_state.pending_removed_nodes.copy()
    stage.removed_elements = self.analysis_state.pending_removed_elements.copy()
    stage_plain_patterns(self, stage)
    if len(stage.analysis.supplemental.pattern_displacements) > 0:
        require_builder(integrator_tag == IntegratorTypeTag.Newmark and not variable_step)
        stage.analysis.type = "transient_nonlinear"
        stage.analysis.type_tag = AnalysisTypeTag.TransientNonlinear
    if (
        not self.analysis_state.transient_analysis
        and self.dimension == 3
        and stage.analysis.constraints_tag == ConstraintHandlerTag.Lagrange
        and integrator_tag in [IntegratorTypeTag.LoadControl, IntegratorTypeTag.DisplacementControl]
        and not can_stage_diaphragm_lagrange(self, stage)
    ):
        for constraint in self.input.mp_constraints:
            if constraint.type == "rigidDiaphragm":
                stage.analysis.constraints = "Penalty"
                stage.analysis.constraints_tag = ConstraintHandlerTag.Penalty
                stage.analysis.penalty_sp = 1.0e10
                stage.analysis.penalty_mp = 1.0e10
                break
    if (
        not self.analysis_state.transient_analysis
        and integrator_tag != IntegratorTypeTag.LoadControl
    ):
        require_builder(len(stage.additional_plain_patterns) == 0)
    if integrator_tag == IntegratorTypeTag.LoadControl:
        self.analysis_state.load_control_has_run = True
    if stage.has_resume_static_path:
        self.analysis_state.static_path_has_run = True
    if (
        stage.analysis.algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
        and self.analysis_state.algorithm.acceleration.factor_once
    ):
        stage.resume_modified_newton = self.analysis_state.modified_newton_has_run
        # A resized SOE zeroes its matrix, except UmfPack, which keeps its values.
        var resized = (
            self.analysis_state.modified_newton_system_resized
            and stage.analysis.system_tag != AnalysisSystemTag.UmfPack
        )
        stage.reset_modified_newton_system = stage.resume_modified_newton and (
            self.analysis_state.modified_newton_system_changed or resized
        )
        self.analysis_state.modified_newton_has_run = True
        self.analysis_state.modified_newton_system_changed = False
        self.analysis_state.modified_newton_system_resized = False
    append_analysis_stage(self, stage^)
    self.analysis_state.superlu_replaced = False
    if self.analysis_state.transient_analysis:
        self.analysis_state.transient_handler_initialized = True
    self.analysis_state.pending_samples.clear()
    self.analysis_state.permeability_updates.clear()
    self.analysis_state.quad_up_parameter_updates.clear()
    self.analysis_state.asd_boundary_updates.clear()
    self.analysis_state.lysmer_updates.clear()
    self.analysis_state.rocking_updates.clear()
    self.analysis_state.initial_state_reset = None
    self.analysis_state.preserve_newmark_on_initial_state_reset = False
    self.analysis_state.pending_contact_friction = None
    self.analysis_state.previous_initialize = self.analysis_state.pending_initialize
    self.analysis_state.pending_initialize = False
    self.analysis_state.pending_removed_nodes.clear()
    self.analysis_state.pending_removed_elements.clear()
    self.analysis_state.steps += steps
    self.analysis_state.start_time = None
    self.patterns_state.removed_pattern = False
    if dt:
        self.analysis_state.adaptive_time_unresolved = (
            self.analysis_state.adaptive_time_unresolved or Bool(variable_step)
        )
        self.analysis_state.current_time += Float64(steps) * dt.value()
    elif integrator_tag == IntegratorTypeTag.LoadControl:
        self.analysis_state.current_time += (
            Float64(steps) * self.analysis_state.integrator.value().integrator_step
        )
    elif integrator_tag == IntegratorTypeTag.DisplacementControl:
        var integrator = self.analysis_state.integrator.value()
        var key = (integrator.integrator_node, integrator.integrator_dof)
        var previous = self.analysis_state.displacements.get(key, 0.0)
        self.analysis_state.displacements[key] = (
            previous + Float64(steps) * integrator.integrator_du
        )


def append_analysis_stage(mut self: CaseBuilder, var stage: StageInput):
    var count = len(self.input.stages)
    if count > 0:
        ref previous = self.input.stages[count - 1]
        var same_loads = (
            self.analysis_state.previous_pattern_tag == self.patterns_state.active_plain_tag
            and same_stage_loads(previous, stage)
        )
        stage.refresh_static_reference = stage.resume_static_path and (
            previous.has_load_const or not same_loads
        )
        if can_merge_analysis_stage(self, previous, stage, same_loads):
            self.input.stages[count - 1].analysis.steps += stage.analysis.steps
            return
    self.analysis_state.previous_pattern_tag = self.patterns_state.active_plain_tag
    self.input.stages.append(stage^)


def can_merge_analysis_stage(
    self: CaseBuilder, previous: StageInput, stage: StageInput, same_loads: Bool
) -> Bool:
    if (
        not same_loads
        or stage.reset_modified_newton_system
        or stage.reset_superlu_order
        or (
            stage.analysis.algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
            and stage.analysis_solver_chain_pool[
                stage.analysis.solver_chain_offset
            ].acceleration.factor_once
            and not stage.resume_modified_newton
        )
        or previous.analysis.variable_time_step
        or stage.analysis.variable_time_step
        or len(stage.removed_nodes) > 0
        or len(stage.removed_elements) > 0
        or len(stage.sample_before) > 0
        or len(stage.permeability_updates) > 0
        or len(stage.quad_up_parameter_updates) > 0
        or len(stage.asd_boundary_updates) > 0
        or len(stage.lysmer_updates) > 0
        or len(stage.rocking_updates) > 0
        or stage.has_initial_state_reset
        or Bool(stage.contact_friction)
        or (self.analysis_state.pending_initialize != self.analysis_state.previous_initialize)
        or (stage.has_resume_static_path and not stage.resume_static_path)
        or stage.refresh_static_reference
        or (stage.has_resume_static_path and stage.analysis.has_start_time)
    ):
        return False
    if stage.analysis.has_start_time:
        var end_time = previous.analysis.start_time + (
            Float64(previous.analysis.steps) * previous.analysis.dt
        )
        if abs(end_time - stage.analysis.start_time) > 1e-12:
            return False
    var count = len(self.input.stages)
    if (
        len(self.input.recorders) > 0
        and self.input.recorders[len(self.input.recorders) - 1].start_stage == count
    ):
        return False
    for recorder in self.input.recorders:
        if recorder.end_stage == count or recorder.start_stage == count + 1:
            return False
    return same_nd_material_stages(previous, stage) and same_stage_settings(previous, stage)


def can_stage_diaphragm_lagrange(self: CaseBuilder, stage: StageInput) -> Bool:
    if (
        self.dimension != 3
        or stage.analysis.type_tag != AnalysisTypeTag.StaticNonlinear
        or stage.analysis.integrator_tag
        not in [IntegratorTypeTag.LoadControl, IntegratorTypeTag.DisplacementControl]
        or len(self.input.mp_constraints) == 0
        or len(self.input.equation_constraints) != 0
        or len(stage.pattern.sp_constraints) != 0
        or (
            stage.analysis.integrator_tag != IntegratorTypeTag.LoadControl
            and len(stage.additional_plain_patterns) != 0
        )
    ):
        return False
    var constrained = Set[Int]()
    for mp in self.input.mp_constraints:
        if mp.type != "rigidDiaphragm" or mp.constrained_node in constrained:
            return False
        constrained.add(mp.constrained_node)
    for mp in self.input.mp_constraints:
        if mp.retained_node in constrained:
            return False
    return True


def _uses_lagrange_diaphragm_layout(self: CaseBuilder) -> Bool:
    if self.input.stages[0].analysis.constraints_tag != ConstraintHandlerTag.Lagrange:
        return False
    if self.input.analysis.constraints_tag not in [
        ConstraintHandlerTag.Lagrange,
        ConstraintHandlerTag.Transformation,
    ]:
        return False
    var transformed = False
    for stage in self.input.stages:
        if stage.analysis.constraints_tag == ConstraintHandlerTag.Lagrange:
            if transformed or not can_stage_diaphragm_lagrange(self, stage):
                return False
        elif (
            stage.analysis.constraints_tag == ConstraintHandlerTag.Transformation
            or stage.analysis.type_tag == AnalysisTypeTag.ModalEigen
        ):
            transformed = True
        else:
            return False
    return True


def finish_static_analysis(mut self: CaseBuilder) raises:
    finish_series(self)
    require_builder(len(self.input.stages) > 0 and len(self.input.elements) > 0)
    # Give the static Lagrange stages the same physical domain as later
    # Transformation stages. Only their active equation layout changes.
    var lagrange_diaphragm_layout = _uses_lagrange_diaphragm_layout(self)
    if lagrange_diaphragm_layout:
        self.input.analysis.constraints = "Transformation"
        self.input.analysis.constraints_tag = ConstraintHandlerTag.Transformation
    # Use the effective stage handler for domains whose entire analysis uses Penalty.
    var all_penalty = True
    for stage in self.input.stages:
        if stage.analysis.constraints_tag != ConstraintHandlerTag.Penalty:
            all_penalty = False
            if self.input.analysis.constraints_tag == ConstraintHandlerTag.Penalty:
                self.input.analysis.constraints = stage.analysis.constraints
                self.input.analysis.constraints_tag = stage.analysis.constraints_tag
            break
    if all_penalty:
        self.input.analysis.constraints = "Penalty"
        self.input.analysis.constraints_tag = ConstraintHandlerTag.Penalty
    promote_plain_constraints(self)
    self.input.analysis.type = "staged"
    self.input.analysis.type_tag = AnalysisTypeTag.Staged
    var attempt = SolverAttemptInput()
    attempt.algorithm = self.input.analysis.algorithm
    attempt.algorithm_tag = self.input.analysis.algorithm_tag
    self.input.analysis.solver_chain_count = 1
    self.input.analysis_solver_chain_pool.append(attempt)
    for i in range(len(self.input.stages)):
        var stage_handler = self.input.stages[i].analysis.constraints_tag
        if stage_handler != ConstraintHandlerTag.Penalty and not (
            lagrange_diaphragm_layout and stage_handler == ConstraintHandlerTag.Lagrange
        ):
            self.input.stages[i].analysis.constraints = self.input.analysis.constraints
            self.input.stages[i].analysis.constraints_tag = self.input.analysis.constraints_tag
    self.input.pattern = PatternInput()
    self.input.loads.clear()
    self.input.element_loads.clear()
    ref first = self.input.stages[0]
    if self.input.analysis.constraints_tag == ConstraintHandlerTag.Auto:
        self.input.analysis.auto_constraints = first.analysis.auto_constraints
    if self.input.analysis.constraints_tag == ConstraintHandlerTag.Lagrange:
        self.input.analysis.lagrange_sp = first.analysis.lagrange_sp
        self.input.analysis.lagrange_mp = first.analysis.lagrange_mp
        self.input.analysis.numberer_tag = first.analysis.numberer_tag
    if (
        first.pattern.type_tag == PatternTypeTag.Plain
        or first.pattern.type_tag == PatternTypeTag.UniformExcitation
    ):
        self.input.pattern = first.pattern
    if first.pattern.type_tag == PatternTypeTag.Plain:
        self.input.loads = first.loads.copy()
        self.input.element_loads = first.element_loads.copy()


def wipe_analysis(mut self: CaseBuilder):
    var defaults = AnalysisState()
    ref state = self.analysis_state
    # The converter keeps the option payload when it clears the algorithm name.
    defaults.algorithm.broyden_count = state.algorithm.broyden_count
    if state.algorithm.algorithm == "BFGS" and state.algorithm.broyden_count == -1:
        defaults.algorithm.broyden_count = 0
    defaults.algorithm.krylov_max_dim = state.algorithm.krylov_max_dim
    state.algorithm = defaults.algorithm
    state.load_control_has_run = False
    state.static_path_has_run = False
    state.has_system = False
    state.superlu_replaced = False
    state.system = defaults.system
    state.system_options.clear()
    state.has_constraints = False
    state.penalty_sp = 0.0
    state.penalty_mp = 0.0
    state.numberer = ""
    state.pending_tcl_numberer = None
    state.transient_analysis = False
    state.variable_transient_analysis = False
    state.eigen_initialized_transient = False
    state.transient_handler_initialized = False
    self.patterns_state.first_late_imposed_motion = None
    state.pending_initialize = False
    state.preserve_newmark_on_initial_state_reset = False
    state.integrator = None
    state.static_integrator = False
    state.linear_algorithm = False
    state.static_analysis = False
    state.tcl_static_analysis = False
    self.input.analysis.tcl_static_plain_handler = False
    state.pending_tcl_handler = None
    state.has_test = False
    state.test_type = defaults.test_type
    state.test_options = defaults.test_options
    state.tolerance = defaults.tolerance
    state.max_iterations = defaults.max_iterations
    self.input.analysis.lagrange_sp = 1.0
    self.input.analysis.lagrange_mp = 1.0
    self.input.analysis.constraints = "Plain"
    self.input.analysis.constraints_tag = ConstraintHandlerTag.Plain


def set_initial_state(mut self: CaseBuilder, active: Bool) raises:
    if not active:
        self.analysis_state.initial_state_reset = self.analysis_state.initial_state_active
        var last = len(self.input.stages) - 1
        var integrator = self.analysis_state.integrator
        self.analysis_state.preserve_newmark_on_initial_state_reset = (
            self.analysis_state.transient_analysis
            and Bool(integrator)
            and integrator.value().integrator_tag == IntegratorTypeTag.Newmark
            and last >= 0
            and self.input.stages[last].analysis.type_tag
            in [
                AnalysisTypeTag.TransientLinear,
                AnalysisTypeTag.TransientNonlinear,
            ]
        )
        set_time(self, 0.0)
    self.analysis_state.initial_state_active = active


def set_time(mut self: CaseBuilder, time: Float64) raises:
    require_builder(isfinite(time))
    self.analysis_state.current_time = time
    self.analysis_state.start_time = time
    self.analysis_state.adaptive_time_unresolved = False


def load_const(mut self: CaseBuilder, time: Float64) raises:
    require_builder(isfinite(time))
    if (
        not self.patterns_state.removed_pattern
        or self.input.pattern.has_pattern
        or len(self.patterns_state.earlier_plain) > 0
    ):
        var index = len(self.input.stages) - 1
        if index >= 0:
            self.input.stages[index].has_load_const = True
            self.input.stages[index].load_const_time = time
        freeze_plain_pattern_sps(self)
        if self.input.pattern.type_tag == PatternTypeTag.Plain:
            self.input.pattern = PatternInput()
            self.input.loads.clear()
            self.input.element_loads.clear()
            self.patterns_state.active_plain_tag = -1
        self.patterns_state.earlier_plain.clear()
    set_time(self, time)


def set_system(mut self: CaseBuilder, kind: String, var options: List[String]) raises:
    var i = 0
    while i < len(options):
        var option = options[i]
        if kind == "SuperLU":
            if option in [
                "p",
                "piv",
                "-piv",
                "s",
                "symmetric",
                "-symmetric",
                "-symm",
                "u",
                "unsymmetric",
                "-unsymm",
            ]:
                i += 1
                continue
            if option not in [
                "np",
                "-np",
                "npRow",
                "-npRow",
                "npCol",
                "-npCol",
                "permSpec",
                "-permSpec",
            ]:
                raise Error("unsupported system SuperLU option " + option)
        elif kind == "UmfPack":
            if option in ["-factorOnce", "-FactorOnce", "-printTime", "-time"]:
                i += 1
                continue
            if option not in ["-lValueFact", "-lvalueFact", "-LVALUE"]:
                raise Error("unsupported system UmfPack option " + option)
        elif kind == "Diagonal" and len(options) == 1 and option in ["lumped", "-lumped"]:
            break
        elif kind == "SparseSYM" and len(options) == 1:
            var ordering = Int(option)
            if not 1 <= ordering <= 3:
                raise Error("unsupported system SparseSYM ordering " + option)
            break
        else:
            raise Error("unsupported system " + kind + " option " + option)
        if i + 1 >= len(options):
            raise Error("system " + kind + " option " + option + " expects an integer")
        _ = Int(options[i + 1])
        i += 2
    self.analysis_state.has_system = True
    self.analysis_state.superlu_replaced = kind == "SuperLU"
    self.analysis_state.modified_newton_system_changed = True
    self.analysis_state.system = kind
    self.analysis_state.system_options = options^


def promote_plain_constraints(mut self: CaseBuilder) raises:
    if self.input.analysis.constraints_tag != ConstraintHandlerTag.Plain:
        return
    for equation in self.input.equation_constraints:
        if len(equation.retained) != 1 or equation.retained[0][2] != 1.0:
            continue
        # PlainHandler excludes the equation's constrained DOF without
        # assigning it a retained equation in the pinned numberer.
        var fixities = List[Int](length=self.nodes[equation.node].ndf, fill=0)
        fixities[equation.dof - 1] = 1
        var steps = self.analysis_state.steps
        self.analysis_state.steps = 0
        fix_node(self, equation.node, fixities)
        self.analysis_state.steps = steps
    if not len(self.input.mp_constraints):
        return
    for constraint in self.input.mp_constraints:
        if constraint.type == "equalDOF_Mixed":
            self.input.analysis.constraints = "Transformation"
            self.input.analysis.constraints_tag = ConstraintHandlerTag.Transformation
            return
    var aliases = Dict[Tuple[Int, Int], Int]()
    var order: List[Tuple[Int, Int]] = []
    for constraint in self.input.mp_constraints:
        require_builder(constraint.type == "equalDOF")
        var dofs = [
            constraint.dof_1,
            constraint.dof_2,
            constraint.dof_3,
            constraint.dof_4,
            constraint.dof_5,
            constraint.dof_6,
        ]
        for i in range(constraint.dof_count):
            var key = (constraint.constrained_node, dofs[i])
            if key not in aliases:
                order.append(key)
            aliases[key] = constraint.retained_node
    var groups = Dict[Tuple[Int, Int], List[Int]]()
    var group_order: List[Tuple[Int, Int]] = []
    for key in order:
        var (dependent, dof) = key
        var root = dependent
        var hops = 0
        while (root, dof) in aliases:
            root = aliases[(root, dof)]
            hops += 1
            if hops > len(aliases):
                raise Error("cyclic equalDOF constraints")
        var pair = (root, dependent)
        if pair not in groups:
            group_order.append(pair)
            groups[pair] = []
        groups[pair].append(dof)
    self.input.mp_constraints.clear()
    for pair in group_order:
        var (retained, dependent) = pair
        var constraint = MPConstraintInput("equalDOF", retained, dependent)
        var dofs = groups[pair].copy()
        constraint.dof_count = len(dofs)
        dofs.resize(6, 0)
        constraint.dof_1 = dofs[0]
        constraint.dof_2 = dofs[1]
        constraint.dof_3 = dofs[2]
        constraint.dof_4 = dofs[3]
        constraint.dof_5 = dofs[4]
        constraint.dof_6 = dofs[5]
        self.input.mp_constraints.append(constraint)
    self.input.analysis.constraints = "Transformation"
    self.input.analysis.constraints_tag = ConstraintHandlerTag.Transformation


def remove_node(mut self: CaseBuilder, tag: Int):
    if tag in self.nodes and tag not in self.analysis_state.removed_nodes:
        self.analysis_state.removed_nodes.append(tag)
        self.analysis_state.pending_removed_nodes.append(tag)


def remove_element(mut self: CaseBuilder, tag: Int):
    if tag in self.elements_state.element_tags and tag not in self.analysis_state.removed_elements:
        self.analysis_state.removed_elements.append(tag)
        if self.analysis_state.steps == 0:
            for i in range(len(self.input.elements)):
                if self.input.elements[i].id == tag and self.input.elements[i].pfem:
                    # Pressure constraints registered by the legacy fluid
                    # constructor survive deletion of the priming element.
                    _ = self.input.elements.pop(i)
                    return
        self.analysis_state.pending_removed_elements.append(tag)
