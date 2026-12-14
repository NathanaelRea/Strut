from materials.uniaxial.ops import fsam_set_trial_strain
from tag_types import NumbererTag
from solver.run_case.recorder import RecorderMode, RecorderSampler, records_each_algorithm_update
from solver.assembly.context import (
    ActiveElementLoadState,
    AssemblyModel,
    AssemblyScratch,
    AssemblyState,
)
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel, AnalysisStepBase
from tag_types import ConstraintHandlerTag
from solver.reorder import uses_single_rank_graph_numberer, single_rank_equations
from solver.rocking_numeric import has_rocking_umfpack, use_frame_lapack
from solver.superlu import has_superlu
from solver.run_case.joint2d_transform import (
    Joint2DStep,
    project_joint2d_arms,
    refresh_joint2d_scatter,
)
from solver.assembly.frame_mass import add_frame_mass_sparse, clear_frame_excitation
from solver.assembly.shell_mass import add_shell_mass_sparse
from solver.sparse_pattern import build_reduced_mass_values
from solver.run_case.nonlinear_acceleration import (
    apply_tangent_weights,
    lagrange_multiplier_slots,
    is_accelerated_newton,
    is_weighted_newton,
    NewtonTangent,
    SecantHistory,
)
from solver.run_case.nonlinear_line_search import LineSearch
from solver.run_case.analysis.static_step_size import adapt_static_increment
from solver.run_case.analysis.planar_fiber_sensitivity import compute_planar_fiber_sensitivities
from solver.run_case.analysis.force_beam_sensitivity import compute_force_beam_sensitivities
from solver.run_case.session import SessionProgress
from solver.run_case.nonlinear_convergence import (
    ConvergenceTestState,
    line_search_required,
    test_needs_updated_residual,
)
from std.collections import List
from solver.run_case.analysis.penalty import PenaltyConstraints, PenaltyMPRows
from elements import (
    ForceBeamColumn2dScratch,
    reset_force_beam_column2d_scratch,
    invalidate_force_beam_column2d_load_cache,
)
from std.os import abort, getenv
from std.math import hypot
from elements.beam_loads import beam2d_basic_fixed_end_and_reactions
from elements.utils import _beam2d_transform_force_local_to_global_in_place

from solver.assembly.frame3d_scratch import (
    Frame3dAssemblyScratch,
    reset_frame3d_assembly_scratch,
    invalidate_frame3d_assembly_load_cache,
)
from solver.run_case.linear_solver_backend import (
    collect_linear_solver_stats,
    LinearSolverBackend,
    clear,
    initialize_symbolic_from_element_dof_map,
    initialize_symbolic_from_pattern,
    save_sparse_stage,
    initialize_structure,
    refactor_from_pattern_if_needed,
    refactor_loaded_if_needed,
    try_factorize_loaded,
    load_pattern_values,
    static_determinant_sign,
    solve,
)
from solver.sparse_pattern import (
    ElementScatterMap,
    NullMatrixSink,
    SparseAssembler,
    SparsePattern,
    build_elem_free_pool,
    build_sparse_assembler,
    copy_values,
)
from solver.assembly.stiffness_internal_frame2d import update_reverted_force_beams_2d
from solver.assembly.stiffness_internal_bearings import (
    bearing_history_state_ids,
    bearing_update_failed,
)
from solver.assembly import (
    assemble_global_stiffness_and_internal_native_soa,
    assemble_internal_forces_typed_soa,
)
from solver.analysis_failure import analysis_failure
from solver.band_lapack import has_band_lapack
from solver.banded import (
    banded_matrix,
    estimate_bandwidth_typed,
    timed_banded_gaussian_elimination,
)
from solver.dof import node_dof_index, require_dof_in_range
from solver.profile import (
    AnalysisProfile,
    PROFILE_FRAME_ASSEMBLE_STIFFNESS,
    PROFILE_FRAME_KFF_EXTRACT,
    PROFILE_FRAME_NONLINEAR_ITER,
    PROFILE_FRAME_NONLINEAR_STEP,
    PROFILE_FRAME_SOLVE_NONLINEAR,
    PROFILE_FRAME_UNIAXIAL_COMMIT_ALL,
    PROFILE_FRAME_UNIAXIAL_COPY_RESET,
    PROFILE_FRAME_UNIAXIAL_REVERT_ALL,
)
from solver.simd_contiguous import dot_float64_contiguous, sum_sq_float64_contiguous
from solver.run_case.input_types import (
    AnalysisInput,
    ElementLoadInput,
    is_arc_length_integrator,
    RecorderInput,
    SolverAttemptInput,
)
from tag_types import (
    AnalysisAlgorithmTag,
    AnalysisSystemTag,
    ElementTypeTag,
    GeomTransfTag,
    IntegratorTypeTag,
    NonlinearAlgorithmMode,
    NonlinearTestTypeTag,
    RecorderTypeTag,
)

from solver.run_case.helpers import (
    _copy_nonlinear_vector,
    _append_output,
    _collapse_vector_by_mpc,
    _collapse_vector_by_mpc_reusing,
    _enforce_mpc_values,
    _has_recorder_type,
    _write_run_progress_throttled,
)
from solver.run_case.load_state import StageLoads, build_active_element_load_state
from solver.run_case.nonlinear_bfgs import BFGSHistory, bfgs_update_count, is_bfgs
from solver.run_case.nonlinear_broyden import BroydenHistory, default_broyden_count
from solver.run_case.nonlinear_solver_chain import resolve_solver_chain
from solver.run_case.nonlinear_krylov import (
    default_krylov_max_dim,
    KrylovHistory,
)


def _planar_beam_reference_reactions(
    assembly: AssemblyModel,
    loads: StageLoads[_],
    beam_indices: List[Int],
    load_increment: Float64,
    u: List[Float64],
) raises -> List[Float64]:
    # DomainChanged applies the new element loads before requesting the
    # resisting force. The force-based section resultants are still cached.
    var no_constant_loads: List[ElementLoadInput] = []
    var increment = build_active_element_load_state(
        no_constant_loads,
        loads.pattern_elements,
        load_increment,
        assembly.typed_elements,
        assembly.elem_id_to_index,
        assembly.ndm,
        assembly.ndf,
    )
    var reactions: List[Float64] = []
    reactions.resize(len(u), 0.0)
    var force: List[Float64] = []
    force.resize(6, 0.0)
    for e in beam_indices:
        ref offsets = increment.elem_load_offsets
        if offsets[e] == offsets[e + 1]:
            continue
        var kind = assembly.elem_type_tags[e]
        if kind not in [ElementTypeTag.ForceBeamColumn2d, ElementTypeTag.DispBeamColumn2d]:
            continue
        var n = assembly.elem_node_offsets[e]
        var i = assembly.elem_node_pool[n]
        var j = assembly.elem_node_pool[n + 1]
        var dx = assembly.node_x[j] - assembly.node_x[i]
        var dy = assembly.node_y[j] - assembly.node_y[i]
        var length = hypot(dx, dy)
        var c = dx / length
        var s = dy / length
        var (axial, moment_i, moment_j, px, py_i, py_j) = beam2d_basic_fixed_end_and_reactions(
            increment.element_loads,
            offsets,
            increment.elem_load_pool,
            e,
            1.0,
            length,
        )
        var start = assembly.elem_dof_offsets[e]
        force[0] = px
        force[1] = py_i
        force[2] = 0.0
        force[3] = 0.0
        force[4] = py_j
        force[5] = 0.0
        if kind == ElementTypeTag.DispBeamColumn2d:
            var geom = assembly.elem_geom_tags[e]
            var dux = u[assembly.elem_dof_pool[start + 3]] - u[assembly.elem_dof_pool[start]]
            var duy = u[assembly.elem_dof_pool[start + 4]] - u[assembly.elem_dof_pool[start + 1]]
            var along = c * dux + s * duy
            var across = -s * dux + c * duy
            var end_x = -axial
            var end_y = (moment_i + moment_j) / length
            if geom == GeomTransfTag.Corotational:
                var deformed_length = hypot(length + along, across)
                var cos_alpha = (length + along) / deformed_length
                var sin_alpha = across / deformed_length
                var shear = (moment_i + moment_j) / deformed_length
                end_x = -axial * cos_alpha - shear * sin_alpha
                end_y = -axial * sin_alpha + shear * cos_alpha
            elif geom == GeomTransfTag.PDelta:
                end_y -= axial * across / length
            force[0] += end_x
            force[1] += end_y
            force[2] = moment_i
            force[3] -= end_x
            force[4] -= end_y
            force[5] = moment_j
        _beam2d_transform_force_local_to_global_in_place(force, c, s)
        for dof in range(6):
            reactions[assembly.elem_dof_pool[start + dof]] += force[dof]
    return reactions^


def _solve_displacement_control_augmented_from_factorized_backend(
    mut backend: LinearSolverBackend,
    rhs_free: List[Float64],
    load_column_free: List[Float64],
    control_free: Int,
    control_row: List[Float64],
    disp_constraint_rhs: Float64,
    mut solution_aug: List[Float64],
    mut rhs_solve: List[Float64],
    mut load_solve: List[Float64],
    exact_update: Bool = False,
    predictor: Bool = False,
) -> Bool:
    var free_count = len(rhs_free)
    if len(load_column_free) != free_count:
        abort("DisplacementControl load column size mismatch")
    if len(control_row) == 0 and (control_free < 0 or control_free >= free_count):
        abort("DisplacementControl control free index out of range")
    if exact_update and len(control_row) == 0:
        var reference = load_column_free.copy()
        for i in range(free_count):
            reference[i] = -reference[i]
        if not predictor:
            solve(backend, rhs_free, rhs_solve)
        solve(backend, reference, load_solve)
        var denominator = load_solve[control_free]
        if denominator == 0.0:
            return False
        var delta_lambda: Float64
        if predictor:
            delta_lambda = disp_constraint_rhs / denominator
            for i in range(free_count):
                solution_aug[i] = load_solve[i] * delta_lambda
        else:
            delta_lambda = -rhs_solve[control_free] / denominator
            for i in range(free_count):
                solution_aug[i] = rhs_solve[i] + delta_lambda * load_solve[i]
        solution_aug[free_count] = delta_lambda
        # Accelerated corrections reuse the solved negative load column.
        for i in range(free_count):
            load_solve[i] = -load_solve[i]
        return True
    solve(backend, rhs_free, rhs_solve)
    solve(backend, load_column_free, load_solve)
    return _apply_displacement_control(
        rhs_solve,
        load_solve,
        control_free,
        control_row,
        disp_constraint_rhs,
        solution_aug,
        exact_update,
    )


def _apply_displacement_control(
    rhs_solve: List[Float64],
    load_solve: List[Float64],
    control_free: Int,
    control_row: List[Float64],
    disp_constraint_rhs: Float64,
    mut solution_aug: List[Float64],
    exact_update: Bool = False,
) -> Bool:
    var free_count = len(rhs_solve)
    var control_rhs: Float64
    var denom: Float64
    if len(control_row) > 0:
        control_rhs = dot_float64_contiguous(control_row, rhs_solve, free_count)
        denom = dot_float64_contiguous(control_row, load_solve, free_count)
    else:
        control_rhs = rhs_solve[control_free]
        denom = load_solve[control_free]
    if denom == 0.0:
        return False
    var delta_lambda = (control_rhs - disp_constraint_rhs) / denom
    if len(solution_aug) != free_count + 1:
        solution_aug.resize(free_count + 1, 0.0)
    for i in range(free_count):
        solution_aug[i] = rhs_solve[i] - load_solve[i] * delta_lambda
    # The bordered equation prescribes this entry exactly. Avoid
    # cancellation when the two solved vectors have large components here.
    # A slaved control DOF (control_row) has no single free entry to pin.
    if len(control_row) == 0 and not exact_update:
        solution_aug[control_free] = disp_constraint_rhs
    solution_aug[free_count] = delta_lambda
    return True


def _static_load_control_residual(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    active_loads: ActiveElementLoadState,
    model: AnalysisModel,
    frame2d_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    u: List[Float64],
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    F_step: List[Float64],
    free: List[Int],
    free_count: Int,
    has_transformation_mpc: Bool,
    mpc_coeff_pool: List[Float64],
    mut residual: List[Float64],
    domain_time: Float64,
    domain_step: Float64,
) raises -> List[Float64]:
    ref mpc_row_offsets = model.mpc_row_offsets
    ref mpc_dof_pool = model.mpc_dof_pool
    var F_int = assemble_internal_forces_typed_soa(
        assembly_model,
        assembly_state,
        active_loads,
        frame2d_elem_indices,
        quad_elem_indices,
        1.0,
        u,
        force_beam_column2d_scratch,
        force_beam_column3d_scratch,
        material_domain_step=domain_step,
        domain_time=domain_time,
    )
    var reduced: List[Float64] = []
    if has_transformation_mpc:
        reduced = _collapse_vector_by_mpc(F_int, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool)
    ref forces = reduced if has_transformation_mpc else F_int
    for i in range(free_count):
        var row_i = free[i]
        residual[i] = F_step[row_i] - forces[row_i]
    return F_int^


def _static_displacement_control_residual(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    model: AnalysisModel,
    frame2d_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    loads: StageLoads[_],
    u: List[Float64],
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    free: List[Int],
    free_count: Int,
    has_transformation_mpc: Bool,
    mpc_coeff_pool: List[Float64],
    F_const_free: List[Float64],
    F_pattern_free: List[Float64],
    load_scale: Float64,
    attempt_target: Float64,
    control_idx: Int,
    mut residual_aug: List[Float64],
    domain_time: Float64,
    domain_step: Float64,
) raises:
    ref mpc_row_offsets = model.mpc_row_offsets
    ref mpc_dof_pool = model.mpc_dof_pool
    var active_element_load_state = loads.reference_elements(load_scale)
    var F_int = assemble_internal_forces_typed_soa(
        assembly_model,
        assembly_state,
        active_element_load_state,
        frame2d_elem_indices,
        quad_elem_indices,
        1.0,
        u,
        force_beam_column2d_scratch,
        force_beam_column3d_scratch,
        material_domain_step=domain_step,
        domain_time=domain_time,
    )
    if has_transformation_mpc:
        F_int = _collapse_vector_by_mpc(F_int, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool)
    if loads.has_uniform_excitation():
        var active: List[Float64] = []
        loads.static_excitation_at(
            domain_time,
            has_transformation_mpc,
            mpc_coeff_pool,
            active,
            assembly_state.shell_cache.frame_masses,
        )
        for i in range(free_count):
            residual_aug[i] = active[free[i]] - F_int[free[i]]
    else:
        for i in range(free_count):
            residual_aug[i] = F_const_free[i] + load_scale * F_pattern_free[i] - F_int[free[i]]
    residual_aug[free_count] = attempt_target - u[control_idx]


def run_static_nonlinear_load_control(
    model: AnalysisModel,
    mut domain: AnalysisDomain,
    mut profile: AnalysisProfile,
    analysis: AnalysisInput,
    steps: Int,
    loads: StageLoads[_],
    analysis_solver_chain_pool: List[SolverAttemptInput],
    frame2d_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    penalty_sp_dofs: List[Int],
    penalty_sp_values: List[Float64],
    base_free: List[Int],
    base_free_index: List[Int],
    recorders: List[RecorderInput],
    mut static_output_files: List[String],
    mut static_output_buffers: List[String],
    progress_path: String,
    progress_stage_number: Int,
    progress_stage_count: Int,
    mut progress_last_ns: Int,
    constrained: List[Bool],
    mut session: SessionProgress,
    previous_step_size: Float64 = 0.0,
    previous_iterations: Int = -1,
    committed_rayleigh: Bool = False,
    hold_pattern_sp: Bool = False,
) raises -> Tuple[Float64, Float64, Int]:
    ref time_series = model.time_series
    ref time_series_values = model.time_series_values
    ref time_series_times = model.time_series_times
    ref typed_nodes = model.assembly.typed_nodes
    ref typed_elements = model.assembly.typed_elements
    ref elem_dof_offsets = model.assembly.elem_dof_offsets
    ref elem_dof_pool = model.assembly.elem_dof_pool
    ref two_node_link_elem_indices = model.assembly.two_node_link_elem_indices
    ref shell_elem_indices = model.assembly.shell_elem_indices
    ref typed_sections_by_id = model.assembly.typed_sections_by_id
    ref id_to_index = model.assembly.id_to_index
    var node_count = model.assembly.node_count
    var ndf = model.assembly.ndf
    var ndm = model.assembly.ndm
    ref u = domain.u
    ref committed_motion = domain.transient_state
    ref uniaxial_defs = model.assembly.uniaxial_defs
    ref uniaxial_state_defs = model.assembly.uniaxial_state_defs
    ref uniaxial_states = domain.assembly.uniaxial_states
    ref elem_uniaxial_offsets = model.assembly.elem_uniaxial_offsets
    ref elem_uniaxial_counts = model.assembly.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = model.assembly.elem_uniaxial_state_ids
    ref fiber_section_defs = domain.assembly.fiber_section_defs
    ref fiber_section_cells = model.assembly.fiber_section_cells
    ref fiber_section_index_by_id = model.assembly.fiber_section_index_by_id
    ref fiber_section3d_defs = domain.assembly.fiber_section3d_defs
    ref fiber_section3d_cells = model.assembly.fiber_section3d_cells
    ref fiber_section3d_index_by_id = model.assembly.fiber_section3d_index_by_id
    ref layered_shell_section_defs = model.assembly.layered_shell_section_defs
    ref shell_cache = domain.assembly.shell_cache
    shell_cache.continuum.set_rocking_dynamic(False)
    var total_dofs = model.total_dofs
    ref prescribed_dofs = model.prescribed_dofs
    ref prescribed_values = model.prescribed_values
    ref penalty_mp_rows = model.penalty_mp_rows
    ref recorder_nodes_pool = model.recorder_nodes_pool
    ref recorder_elements_pool = model.recorder_elements_pool
    ref recorder_dofs_pool = model.recorder_dofs_pool
    ref recorder_sections_pool = model.recorder_sections_pool
    var base_has_transformation_mpc = model.has_transformation_mpc
    ref mpc_slave_dof = model.mpc_slave_dof
    ref mpc_row_offsets = model.mpc_row_offsets
    ref mpc_dof_pool = model.mpc_dof_pool
    ref base_mpc_coeff_pool = model.mpc_coeff_pool
    ref force_beam_column3d_scratch = domain.frame3d_scratch
    ref runtime_metrics = profile.metrics
    domain.assembly.creep_enabled = analysis.creep_enabled
    shell_cache.start_material_time(analysis.start_time)
    clear_frame_excitation(shell_cache.frame_masses)
    var bearing_state_ids = bearing_history_state_ids(
        typed_elements, two_node_link_elem_indices, elem_uniaxial_offsets, elem_uniaxial_state_ids
    )
    _write_run_progress_throttled(
        progress_path,
        "running_stage",
        "static_nonlinear",
        progress_stage_number,
        progress_stage_count,
        0,
        steps,
        progress_last_ns,
    )
    var assembly_scratch = AssemblyScratch()
    var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
    var has_force_beam_column2d = False
    for i in range(len(typed_elements)):
        if typed_elements[i].type_tag == ElementTypeTag.ForceBeamColumn2d:
            has_force_beam_column2d = True
            break
    var attempts = resolve_solver_chain(
        analysis, analysis_solver_chain_pool, False, has_force_beam_column2d, False
    )
    var retry_attempt_count = len(attempts)
    var express_tangent_formed: List[Bool] = []
    express_tangent_formed.resize(retry_attempt_count, False)
    var modified_tangent_formed: List[Bool] = []
    modified_tangent_formed.resize(retry_attempt_count, False)
    var primary_factor_once = (
        attempts[0].algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
        and attempts[0].acceleration.factor_once
    )
    if primary_factor_once:
        modified_tangent_formed[0] = session.modified_newton_tangent_formed
    var primary_algorithm_tag = attempts[0].algorithm_tag
    var primary_algorithm_mode = attempts[0].algorithm_mode
    var primary_test_mode = attempts[0].test_mode
    var max_iters = attempts[0].max_iters
    var tol = attempts[0].tol
    var primary_broyden_count = attempts[0].broyden_count
    var primary_line_search = attempts[0].line_search
    var primary_krylov_max_dim = default_krylov_max_dim(attempts[0].krylov_max_dim)
    var chain_has_weighted_newton = False
    for i in range(retry_attempt_count):
        if is_weighted_newton(attempts[i].algorithm_tag):
            chain_has_weighted_newton = True
            break
    var chain_has_modified_newton_initial = False
    for i in range(retry_attempt_count):
        if (
            attempts[i].algorithm_mode == NonlinearAlgorithmMode.ModifiedNewtonInitial
            or attempts[i].acceleration.uses_initial()
        ):
            chain_has_modified_newton_initial = True
            break
    var use_penalty = analysis.constraints == "Penalty"
    var use_lagrange_overlay = (
        model.assembly.lagrange_overlay_node_start >= 0
        and analysis.constraints_tag == ConstraintHandlerTag.Lagrange
    )
    var use_full_constraint_layout = use_penalty or use_lagrange_overlay
    var has_transformation_mpc = base_has_transformation_mpc and not use_full_constraint_layout
    var capture_frame_increment = has_force_beam_column2d and not has_transformation_mpc
    ref joint_arms = shell_cache.continuum.joint2d_arms
    var use_joint_constraint = (
        len(joint_arms) > 0 or len(shell_cache.continuum.joint3d_arms) > 0
    ) and analysis.constraints_tag == ConstraintHandlerTag.Transformation
    var joint_step = Joint2DStep()
    joint_step.spatial_arms = shell_cache.continuum.joint3d_arms.copy()
    var mpc_coeff_pool = base_mpc_coeff_pool.copy()
    var penalty = PenaltyConstraints()
    var penalty_free: List[Int] = []
    var penalty_free_index: List[Int] = []
    var rocking = len(shell_cache.continuum.rocking_entries) != 0
    var numberer = (
        NumbererTag.ParallelRCM if rocking
        and analysis.numberer_tag == NumbererTag.RCM else analysis.numberer_tag
    )
    var reference_band = analysis.system_tag == AnalysisSystemTag.BandGeneral and (
        ElementTypeTag.SFIMVLEM in model.assembly.elem_type_tags
        or (
            use_frame_lapack()
            and (
                has_force_beam_column2d
                or ElementTypeTag.DispBeamColumn2d in model.assembly.elem_type_tags
                or ElementTypeTag.ForceBeamColumn3d in model.assembly.elem_type_tags
            )
        )
    )
    # Preserve the selected equation ordering and pivot strategy through
    # softening, when the corotational beam can lose positive definiteness.
    var displacement_beam_umfpack = (
        analysis.system_tag == AnalysisSystemTag.UmfPack
        and ElementTypeTag.DispBeamColumn2d in model.assembly.elem_type_tags
        and has_rocking_umfpack()
    )
    # Tied DOFs and soil reactions can involve cancellation of large
    # opposing forces. Preserve SuperLU's pivoting even on symmetric systems.
    var reference_superlu = (
        (has_transformation_mpc or len(shell_cache.quads) > 0)
        and analysis.system_tag == AnalysisSystemTag.SuperLU
        and not analysis.superlu_prefer_symmetric
        and analysis.superlu_perm_spec <= 3
        and has_superlu()
    )
    # The penalty FE graph includes the diaphragm constraint edges.
    var parallel_numbering = uses_single_rank_graph_numberer(
        numberer,
        include_rcm=reference_band
        or displacement_beam_umfpack
        or reference_superlu
        or use_lagrange_overlay
        or (use_penalty and len(penalty_mp_rows.blocks) > 0),
    )
    if use_penalty:
        if analysis.penalty_sp <= 0.0 or analysis.penalty_mp <= 0.0:
            abort("Penalty coefficients must be positive")
        if (
            analysis.integrator_tag != IntegratorTypeTag.LoadControl
            and analysis.integrator_tag != IntegratorTypeTag.Unknown
        ):
            abort("static Penalty requires LoadControl")
    if use_full_constraint_layout:
        penalty_free_index.resize(total_dofs, -1)
        for node in range(node_count):
            for dof in range(1, typed_nodes[node].ndf + 1):
                var index = node_dof_index(node, dof, ndf)
                penalty_free_index[index] = len(penalty_free)
                penalty_free.append(index)
    if parallel_numbering:
        var extra: List[Int] = []
        if use_penalty:
            extra = penalty_mp_rows.reordering_edges()
        var parallel = single_rank_equations(
            numberer,
            typed_nodes,
            typed_elements,
            ndf,
            base_free_index,
            use_full_constraint_layout,
            extra,
        )
        penalty_free = parallel[0].copy()
        penalty_free_index = parallel[1].copy()
    ref free = (
        Pointer(to=penalty_free).as_imm() if use_full_constraint_layout
        or parallel_numbering else Pointer(to=base_free).as_imm()
    )[]
    ref free_index = (
        penalty_free_index if use_full_constraint_layout or parallel_numbering else base_free_index
    )
    var free_count = len(free)
    session.number_equations(
        free_index,
        free_count,
        ConstraintHandlerTag.Plain if hold_pattern_sp else analysis.constraints_tag,
    )
    if session.enabled and domain.assembly.lagrange_zero_row:
        session.fail(0, analysis.start_time)
        return (analysis.start_time, previous_step_size, previous_iterations)
    var F_const_free: List[Float64] = []
    F_const_free.resize(free_count, 0.0)
    var F_pattern_free: List[Float64] = []
    F_pattern_free.resize(free_count, 0.0)
    for i in range(free_count):
        F_const_free[i] = loads.constant_nodal[free[i]]
        F_pattern_free[i] = loads.pattern_nodal[free[i]]

    var F_int: List[Float64] = []
    F_int.resize(total_dofs, 0.0)

    var integrator_tag = analysis.integrator_tag
    if integrator_tag == IntegratorTypeTag.Unknown:
        integrator_tag = IntegratorTypeTag.LoadControl
    var harmonic = analysis.integrator_type == "HarmonicSteadyState"
    # The copying band solver discards its factors after every solve.
    var needs_persistent_tangent = False
    for i in range(retry_attempt_count):
        ref attempt = attempts[i]
        if attempt.algorithm_tag == AnalysisAlgorithmTag.ModifiedNewtonSecant or (
            attempt.algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
            and attempt.acceleration.factor_once
        ):
            needs_persistent_tangent = True
            break
    # Multiplier rows can require row swaps even when the system is nonsingular.
    var use_banded_loadcontrol = (
        not needs_persistent_tangent
        and not reference_band
        and not session.enabled
        and not harmonic
        and analysis.system_tag == AnalysisSystemTag.BandGeneral
        and len(model.assembly.lagrange_groups) == 0
        and len(shell_cache.simple_contacts) == 0
        and len(shell_cache.simple_contacts_3d) == 0
        and not use_penalty
        and not has_transformation_mpc
        and integrator_tag == IntegratorTypeTag.LoadControl
        and primary_algorithm_mode != NonlinearAlgorithmMode.ModifiedNewtonInitial
        and not chain_has_modified_newton_initial
        and not chain_has_weighted_newton
    )
    var bw_nl = 0
    if use_banded_loadcontrol:
        bw_nl = estimate_bandwidth_typed(elem_dof_offsets, elem_dof_pool, free_index)
        if bw_nl > free_count - 1:
            bw_nl = free_count - 1
        if runtime_metrics.enabled:
            runtime_metrics.active_bandwidth = bw_nl * 2 + 1
            runtime_metrics.active_nnz = 0
            runtime_metrics.active_profile_size = 0
    var backend = LinearSolverBackend()
    backend.use_superlu = reference_superlu
    # Only parity reproduces the reference's stale ordering after a resize.
    var retain_superlu_tree = reference_superlu and getenv("STRUT_SUPERLU_REUSE_TREE") == "1"
    backend.use_rocking_umfpack = displacement_beam_umfpack or (rocking and has_rocking_umfpack())
    backend.use_band_lapack = reference_band and has_band_lapack()
    # Thermal shells count the sweeps that form a tangent, so they keep it.
    var tangent_sweeps_counted = model.assembly.state_counts_tangent_sweeps()
    var native_direct_backend_available = (
        not harmonic
        and not use_penalty
        and not has_transformation_mpc
        and not use_banded_loadcontrol
        and (
            analysis.system_tag == AnalysisSystemTag.FullGeneral
            or analysis.system_tag == AnalysisSystemTag.Diagonal
            or analysis.system_tag == AnalysisSystemTag.BandGeneral
            or analysis.system_tag == AnalysisSystemTag.BandSPD
            or analysis.system_tag == AnalysisSystemTag.ProfileSPD
            or analysis.system_tag == AnalysisSystemTag.SuperLU
            or analysis.system_tag == AnalysisSystemTag.UmfPack
            or analysis.system_tag == AnalysisSystemTag.SparseSYM
        )
    )
    # Global tangent over the shared reduced sparse pattern (MPC-expanded) for
    # every path that does not assemble straight into the backend.
    var needs_sparse_global_matrix = (
        use_banded_loadcontrol
        or not native_direct_backend_available
        or chain_has_modified_newton_initial
        or chain_has_weighted_newton
    )
    var sparse_pattern = SparsePattern()
    var sparse_assembler = SparseAssembler(ElementScatterMap(), 0)
    var elem_free_pool_sparse: List[Int] = []
    var K_ff_values: List[Float64] = []
    var K_init_values: List[Float64] = []
    var harmonic_mass: List[Float64] = []
    if needs_sparse_global_matrix:
        var no_mass: List[Float64] = []
        var penalty_offsets: List[Int] = []
        var penalty_pool: List[Int] = []
        if use_penalty and len(penalty_mp_rows.dofs) > 0:
            penalty_offsets = elem_dof_offsets.copy()
            penalty_pool = elem_dof_pool.copy()
            penalty_mp_rows.append_pattern(penalty_offsets, penalty_pool)
        sparse_assembler = build_sparse_assembler(
            (
                Pointer(to=penalty_offsets).as_imm() if len(penalty_offsets)
                > 0 else Pointer(to=elem_dof_offsets).as_imm()
            )[],
            (
                Pointer(to=penalty_pool).as_imm() if len(penalty_pool)
                > 0 else Pointer(to=elem_dof_pool).as_imm()
            )[],
            free_index,
            free_count,
            has_transformation_mpc,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            no_mass,
            no_mass,
            sparse_pattern,
            lump_columns=analysis.diagonal_lumped(),
            band_general_column_order=analysis.system_tag == AnalysisSystemTag.BandGeneral,
        )
        if use_penalty:
            penalty.prepare(
                sparse_pattern,
                free_index,
                penalty_sp_dofs,
                penalty_mp_rows,
                analysis.penalty_sp,
                analysis.penalty_mp,
                penalty_sp_values,
            )
            penalty.add_motions(
                analysis.supplemental.support_motions,
                typed_nodes,
                id_to_index,
                ndf,
                free_index,
                sparse_pattern,
                time_series,
            )
        elem_free_pool_sparse = build_elem_free_pool(elem_dof_pool, free_index)
        if backend.use_band_lapack and has_transformation_mpc and not use_penalty:
            sparse_assembler.prepare_element_assembly_order(
                model.assembly.spatial_frame_assembly_order(), elem_dof_offsets
            )
        if harmonic:
            # HarmonicSteadyState adds -omega² M only to the elemental
            # tangent. The residual and separate nodal masses stay static.
            var element_mass = model.M_total.copy()
            for mass in model.nodal_masses:
                var index = node_dof_index(id_to_index[mass.node], mass.dof, ndf)
                element_mass[index] -= mass.value
            harmonic_mass = build_reduced_mass_values(
                sparse_pattern,
                element_mass,
                free_index,
                has_transformation_mpc,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
            )
            shell_cache.continuum.add_consistent_mass(
                sparse_assembler, harmonic_mass, elem_dof_offsets, elem_free_pool_sparse
            )
            add_shell_mass_sparse(shell_cache.shell.masses, sparse_assembler, harmonic_mass)
            add_frame_mass_sparse(shell_cache.frame_masses, sparse_assembler, harmonic_mass)
            var frequency = (2.0 * 3.14159265358979323846) / analysis.integrator_theta
            for slot in range(len(harmonic_mass)):
                harmonic_mass[slot] *= -frequency * frequency
    var multiplier_slots: List[Bool] = []
    if chain_has_weighted_newton:
        multiplier_slots = lagrange_multiplier_slots(
            model.assembly.lagrange_groups, free_index, sparse_pattern
        )
    var elem_free_pool_native: List[Int] = []
    if native_direct_backend_available:
        elem_free_pool_native = build_elem_free_pool(elem_dof_pool, free_index)
    var lu_rhs: List[Float64] = []
    var u_f: List[Float64] = []
    if not use_banded_loadcontrol:
        initialize_structure(backend, analysis, free_count)
        var truss_width = model.assembly.truss_equation_half_width(
            free_index, has_transformation_mpc, mpc_row_offsets, mpc_dof_pool
        ) if backend.use_band_lapack else 0
        if needs_sparse_global_matrix:
            initialize_symbolic_from_pattern(
                backend, sparse_pattern, domain.assembly.sparse_stage_cache, truss_width
            )
        else:
            initialize_symbolic_from_element_dof_map(
                backend, elem_dof_offsets, elem_dof_pool, free_index, truss_width
            )
        backend.band_general_expect_pivot = session.band_general_expect_pivot
        if primary_factor_once and modified_tangent_formed[0]:
            session.restore_modified_newton_backend(backend)
        if retain_superlu_tree:
            backend.superlu.retain_elimination_tree = True
            backend.superlu.elimination_tree = domain.assembly.superlu_elimination_tree.copy()
        lu_rhs.resize(free_count, 0.0)
        u_f.resize(free_count, 0.0)
    var K_ff_banded: List[List[Float64]] = []
    var K_ff_banded_step: List[List[Float64]] = []
    var banded_rhs: List[Float64] = []
    if use_banded_loadcontrol:
        K_ff_banded = banded_matrix(free_count, bw_nl)
        K_ff_banded_step = banded_matrix(free_count, bw_nl)
        banded_rhs.resize(free_count, 0.0)
    if chain_has_modified_newton_initial:
        var initial_element_load_state = loads.reference_elements(0.0)
        profile.open(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
        reset_force_beam_column2d_scratch(force_beam_column2d_scratch)
        reset_frame3d_assembly_scratch(force_beam_column3d_scratch)
        profile.close(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
        assemble_global_stiffness_and_internal_native_soa(
            model.assembly,
            domain.assembly,
            profile,
            initial_element_load_state,
            elem_dof_offsets,
            elem_free_pool_sparse,
            frame2d_elem_indices,
            quad_elem_indices,
            1.0,
            u,
            force_beam_column2d_scratch,
            force_beam_column3d_scratch,
            assembly_scratch,
            sparse_assembler,
            F_int,
            initial_wall_tangent=True,
            initial_element_tangent=True,
            preserve_sfi_mvlem_tangent=True,
            domain_time=analysis.start_time,
        )
        if not use_banded_loadcontrol:
            copy_values(K_init_values, sparse_assembler.values)
            for slot in range(len(penalty.stiffness)):
                K_init_values[slot] += penalty.stiffness[slot]
        profile.open(PROFILE_FRAME_UNIAXIAL_REVERT_ALL)
        domain.revert_initial_tangent[load_control=True](elem_uniaxial_state_ids)
        profile.close(PROFILE_FRAME_UNIAXIAL_REVERT_ALL)
    var F_f: List[Float64] = []
    F_f.resize(free_count, 0.0)
    var has_algorithm_recorders = False
    for recorder in recorders:
        has_algorithm_recorders = has_algorithm_recorders or (
            analysis.algorithm != "Linear" and recorder.algorithm_iteration
        )
    var sampler = RecorderSampler[RecorderMode.LoadControl](model, recorders, committed_motion)
    var base_step_size = 1.0 / Float64(steps)
    if analysis.has_integrator_step:
        base_step_size = analysis.integrator_step
    var replay_failure_path = getenv("STRUT_TCL_LOAD_CONTROL_FAILURE")
    var adaptive_step = (
        analysis.has_integrator_num_iter
        or analysis.has_integrator_min_step
        or analysis.has_integrator_max_step
    )
    var step_target_iters = analysis.integrator_num_iter
    if step_target_iters == 0:
        step_target_iters = 1
    var last_step_iters = previous_iterations if previous_iterations >= 0 else step_target_iters
    var min_step_size = base_step_size
    if analysis.has_integrator_min_step:
        min_step_size = analysis.integrator_min_step
    var max_step_size = base_step_size
    if analysis.has_integrator_max_step:
        max_step_size = analysis.integrator_max_step
    var current_step_size = previous_step_size if previous_iterations >= 0 else base_step_size
    var load_control_time = analysis.start_time
    var active_element_load_state = loads.reference_elements(0.0)
    reset_force_beam_column2d_scratch(force_beam_column2d_scratch)
    reset_frame3d_assembly_scratch(force_beam_column3d_scratch)
    var has_pattern_element_loads = loads.has_pattern_elements()
    var reuse_loaded_beam_state = len(loads.constant_elements) > 0 or has_pattern_element_loads
    var F_step = List[Float64]()
    var mpc_force_work = List[Float64]()
    var step_base = AnalysisStepBase()
    var krylov_history = KrylovHistory()
    var bfgs_history = BFGSHistory()
    var bfgs_aux: List[Float64] = []
    var krylov_base_direction: List[Float64] = []
    var record_updated_shell_reactions = (
        len(shell_cache.shell.nonlinear) > 0
        or shell_cache.shell.has_asd_concrete
        or shell_cache.shell.has_nonlinear_asd_drilling
    ) and _has_recorder_type(recorders, RecorderTypeTag.NodeReaction)
    var step_limit = steps
    var step = 0
    for i in range(len(shell_cache.contacts)):
        ref contact = shell_cache.contacts[i]
        contact.update_when_applying_load = False
        if analysis.constraints_tag == ConstraintHandlerTag.Transformation:
            for dof in contact.dofs:
                if constrained[dof] or (has_transformation_mpc and mpc_slave_dof[dof]):
                    contact.update_when_applying_load = True
                    break
    var quads_with_committed_strain_rate: List[Int] = []
    for e in quad_elem_indices:
        var quad_index = shell_cache.quad_index[e]
        if quad_index < 0:
            continue
        ref quad = shell_cache.quads[quad_index]
        if (
            quad.stage != 1
            or len(quad.initial_state_points) == 0
            or quad.pressure_dependent_definition < 0
            or not shell_cache.pdmy_definitions[
                quad.pressure_dependent_definition
            ].variant_02.enabled
        ):
            continue
        var handler_updates_quad = False
        if analysis.constraints_tag == ConstraintHandlerTag.Transformation:
            for j in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                var dof = elem_dof_pool[j]
                if constrained[dof] or (has_transformation_mpc and mpc_slave_dof[dof]):
                    handler_updates_quad = True
                    break
        if not handler_updates_quad:
            quads_with_committed_strain_rate.append(quad_index)
    while step < step_limit:
        _write_run_progress_throttled(
            progress_path,
            "running_step",
            "static_nonlinear",
            progress_stage_number,
            progress_stage_count,
            step + 1,
            steps,
            progress_last_ns,
        )
        profile.open(PROFILE_FRAME_NONLINEAR_STEP)
        if use_joint_constraint:
            joint_step.begin(
                joint_arms, u, constrained, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
            )
            if needs_sparse_global_matrix:
                refresh_joint2d_scatter(
                    sparse_assembler.scatter,
                    elem_dof_pool,
                    free_index,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                )
        var step_size = current_step_size
        if adaptive_step:
            step_size = adapt_static_increment(
                current_step_size, step_target_iters, last_step_iters, min_step_size, max_step_size
            )
        current_step_size = step_size
        var committed_time = load_control_time
        load_control_time += step_size
        shell_cache.update_asd_base_motion(
            load_control_time, time_series, time_series_values, time_series_times
        )
        var scale = loads.load_control_factor(load_control_time)
        if use_penalty:
            penalty.update_targets(
                load_control_time, scale, time_series, time_series_values, time_series_times
            )
        else:
            for i in range(len(prescribed_dofs)):
                u[prescribed_dofs[i]] = scale * prescribed_values[i]
        if has_transformation_mpc:
            _enforce_mpc_values(
                u,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                hold_pattern_sp or len(prescribed_dofs) > 0,
            )
            if use_joint_constraint:
                joint_step.restore(joint_arms, u)
        loads.plain_nodal_at[False](load_control_time, scale, F_step)
        if has_pattern_element_loads:
            active_element_load_state = loads.elements_at(load_control_time, scale)
        if use_joint_constraint:
            var collapsed = _collapse_vector_by_mpc(
                F_step, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
            )
            for row in free:
                F_step[row] = collapsed[row]
        profile.open(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
        if has_pattern_element_loads:
            invalidate_force_beam_column2d_load_cache(force_beam_column2d_scratch)
            invalidate_frame3d_assembly_load_cache(force_beam_column3d_scratch)
        profile.close(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
        if retry_attempt_count > 1 or session.enabled:
            domain.save_step_base(step_base)
        var converged = False
        var converged_with_linear = False
        var attempt_algorithm_tag = primary_algorithm_tag
        var attempt_algorithm_mode = primary_algorithm_mode
        var attempt_line_search = primary_line_search
        var attempt_test_mode = primary_test_mode
        var attempt_max_iters = max_iters
        var attempt_tol = tol
        var attempt_broyden_count = primary_broyden_count
        var attempt_krylov_max_dim = primary_krylov_max_dim
        var step_converged_iters = 0
        var completed_updates = 0
        var F_int_reaction: List[Float64] = []
        for attempt in range(retry_attempt_count):
            force_beam_column2d_scratch.pending_displacement_increment.clear()
            force_beam_column3d_scratch.begin_attempt()
            F_int_reaction.clear()
            if attempt > 0:
                domain.restore_step_base_in_place(step_base, total_dofs)
                domain.revert_element_trials()
                attempt_algorithm_tag = attempts[attempt].algorithm_tag
                attempt_algorithm_mode = attempts[attempt].algorithm_mode
                attempt_line_search = attempts[attempt].line_search
                attempt_test_mode = attempts[attempt].test_mode
                attempt_max_iters = attempts[attempt].max_iters
                attempt_tol = attempts[attempt].tol
                attempt_broyden_count = attempts[attempt].broyden_count
                attempt_krylov_max_dim = default_krylov_max_dim(attempts[attempt].krylov_max_dim)

            var test_options = attempts[attempt].test_options
            var test_state = ConvergenceTestState()
            session.begin_algorithm_step(attempt_algorithm_tag)
            test_state.history = session.begin_test(attempt_test_mode, attempt_max_iters)
            var tangent_initialized = False
            var tangent_factored = False
            var broyden_history = BroydenHistory()
            krylov_history.reset()
            var accelerated = is_accelerated_newton(attempt_algorithm_tag)
            var acceleration_options = attempts[attempt].acceleration
            var linear = attempt == 0 and analysis.algorithm == "Linear"
            var express = attempt_algorithm_tag == AnalysisAlgorithmTag.ExpressNewton
            var reuse_express_tangent = (
                express and acceleration_options.factor_once and express_tangent_formed[attempt]
            )
            if accelerated and acceleration_options.increment == NewtonTangent.NoTangent:
                abort(
                    "Newton acceleration -increment noTangent needs a static displacement predictor"
                )
            var modified_factor_once = (
                attempt_algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
                and acceleration_options.factor_once
            )
            var reuse_modified_tangent = (
                modified_factor_once and modified_tangent_formed[attempt]
            ) or attempt_algorithm_tag == AnalysisAlgorithmTag.ModifiedNewtonSecant
            if reuse_modified_tangent:
                tangent_initialized = True
                tangent_factored = backend.factorized
            var secant_history = SecantHistory()
            # KrylovNewton tests the updated residual before requesting a restart tangent.
            var test_before_wall_tangent = (
                attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton
                and attempt_test_mode == NonlinearTestTypeTag.NormUnbalance
                and ElementTypeTag.SFIMVLEM in model.assembly.elem_type_tags
            )
            var checks_residual = (
                not linear
                and not express
                and attempt_test_mode == NonlinearTestTypeTag.NormUnbalance
            )
            completed_updates = 0
            var broyden = attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden
            var bfgs_secant_load = attempt_algorithm_tag == AnalysisAlgorithmTag.BFGSSecant
            if bfgs_secant_load and (
                use_penalty
                or analysis.system_tag
                not in [
                    AnalysisSystemTag.BandGeneral,
                    AnalysisSystemTag.FullGeneral,
                ]
            ):
                abort(
                    "BFGS -secant LoadControl requires BandGeneral or FullGeneral without Penalty"
                )
            var bfgs = is_bfgs(attempt_algorithm_tag)
            var bfgs_count = bfgs_update_count(attempt_broyden_count) if bfgs else 0
            if bfgs:
                bfgs_history.reset_attempt()
                bfgs_history.outer_test.history = test_state.history
            var broyden_count = default_broyden_count(attempt_broyden_count)
            var max_updates = (
                1 if linear else acceleration_options.fixed_iterations if express else attempt_max_iters
                * (1 + bfgs_count) if bfgs else attempt_max_iters
                * (1 + broyden_count) if broyden else attempt_max_iters
            )
            if express:
                tangent_factored = reuse_express_tangent
                converged = max_updates == 0
            for iter_idx in range(max_updates + Int(checks_residual)):
                if runtime_metrics.enabled:
                    runtime_metrics.global_nonlinear_iterations += 1
                profile.open(PROFILE_FRAME_NONLINEAR_ITER)
                var krylov_max_dim = attempt_krylov_max_dim
                if krylov_max_dim > free_count:
                    krylov_max_dim = free_count
                var acceleration_tangent = secant_history.tangent(
                    attempt_algorithm_tag, acceleration_options, iter_idx
                ) if accelerated else NewtonTangent.Reuse
                var initial_acceleration_tangent = acceleration_tangent == NewtonTangent.Initial
                var refresh_tangent: Bool
                if express:
                    refresh_tangent = iter_idx == 0 and not reuse_express_tangent
                elif accelerated:
                    refresh_tangent = (
                        acceleration_tangent == NewtonTangent.Current
                        or initial_acceleration_tangent
                    )
                elif bfgs:
                    refresh_tangent = bfgs_history.refresh
                elif attempt_algorithm_mode == NonlinearAlgorithmMode.Newton:
                    if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                        refresh_tangent = (
                            not tangent_initialized or broyden_history.updates == broyden_count
                        )
                    elif attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                        refresh_tangent = (
                            not tangent_initialized or len(krylov_history.updates) > krylov_max_dim
                        )
                    else:
                        refresh_tangent = True
                elif attempt_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewton:
                    refresh_tangent = not tangent_initialized
                else:
                    refresh_tangent = not tangent_initialized
                if refresh_tangent and attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                    krylov_history.reset()
                var use_native_direct_solve = (
                    native_direct_backend_available
                    and attempt_algorithm_mode != NonlinearAlgorithmMode.ModifiedNewtonInitial
                    and not acceleration_options.uses_initial()
                    and not is_weighted_newton(attempt_algorithm_tag)
                )
                var use_native_tangent_assembly = use_native_direct_solve and refresh_tangent
                var use_native_internal_force_only = (
                    use_native_direct_solve and not use_native_tangent_assembly
                )
                profile.open(PROFILE_FRAME_ASSEMBLE_STIFFNESS)
                # LoadControl::newStep changes the load without updating elements.
                # EnergyIncr assembles the trial state after each correction.
                var reuse_trial_state = (
                    len(prescribed_dofs)
                    == 0 if iter_idx
                    == 0 else test_needs_updated_residual(attempt_test_mode)
                )
                if reuse_loaded_beam_state:
                    force_beam_column2d_scratch.reuse_trial_state = reuse_trial_state
                    # Plain equalDOF constraints condense equations without
                    # refreshing element forces during LoadControl::newStep.
                    force_beam_column3d_scratch.set_reuse_trial_state(
                        reuse_trial_state
                        and (
                            not has_transformation_mpc
                            or analysis.tcl_static_plain_handler
                            or analysis.constraints_tag == ConstraintHandlerTag.Plain
                        )
                    )
                if iter_idx == 0:
                    # LoadControl::newStep applies the handler without a domain update.
                    shell_cache.set_cyclic_soil_trial_mode(False, True)
                    shell_cache.continuum.use_drucker_prager_trial(len(prescribed_dofs) == 0)
                    domain.assembly.reuse_td_concrete_response = len(prescribed_dofs) == 0
                shell_cache.reuse_static_beam_contact_trial = (
                    iter_idx == 0 and len(prescribed_dofs) == 0
                )
                if iter_idx == 0 and len(prescribed_dofs) == 0:
                    for quad_index in quads_with_committed_strain_rate:
                        shell_cache.quads[quad_index].reuse_committed_strain_rate = True
                if use_native_tangent_assembly:
                    assemble_global_stiffness_and_internal_native_soa(
                        model.assembly,
                        domain.assembly,
                        profile,
                        active_element_load_state,
                        elem_dof_offsets,
                        elem_free_pool_native,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        1.0,
                        u,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        assembly_scratch,
                        backend,
                        F_int,
                        material_domain_step=load_control_time - committed_time,
                        domain_time=load_control_time,
                        reuse_sfi_mvlem_trial=iter_idx == 0 and len(prescribed_dofs) == 0,
                    )
                elif use_native_internal_force_only:
                    F_int = assemble_internal_forces_typed_soa(
                        model.assembly,
                        domain.assembly,
                        active_element_load_state,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        1.0,
                        u,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        material_domain_step=load_control_time - committed_time,
                        domain_time=load_control_time,
                    )
                elif (
                    not refresh_tangent
                    or attempt_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewtonInitial
                ) and not tangent_sweeps_counted:
                    # This iteration reads no assembled tangent: it keeps the
                    # previous one, or ModifiedNewton -initial uses K_init.
                    var force_only_sink = NullMatrixSink()
                    assemble_global_stiffness_and_internal_native_soa(
                        model.assembly,
                        domain.assembly,
                        profile,
                        active_element_load_state,
                        elem_dof_offsets,
                        elem_free_pool_sparse,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        1.0,
                        u,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        assembly_scratch,
                        force_only_sink,
                        F_int,
                        material_domain_step=load_control_time - committed_time,
                        domain_time=load_control_time,
                        reuse_sfi_mvlem_trial=iter_idx == 0 and len(prescribed_dofs) == 0,
                    )
                    if has_transformation_mpc:
                        _collapse_vector_by_mpc_reusing(
                            F_int,
                            mpc_row_offsets,
                            mpc_dof_pool,
                            mpc_coeff_pool,
                            mpc_force_work,
                        )
                else:
                    assemble_global_stiffness_and_internal_native_soa(
                        model.assembly,
                        domain.assembly,
                        profile,
                        active_element_load_state,
                        elem_dof_offsets,
                        elem_free_pool_sparse,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        1.0,
                        u,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        assembly_scratch,
                        sparse_assembler,
                        F_int,
                        material_domain_step=load_control_time - committed_time,
                        domain_time=load_control_time,
                        reuse_sfi_mvlem_trial=iter_idx == 0 and len(prescribed_dofs) == 0,
                    )
                    if has_transformation_mpc:
                        _collapse_vector_by_mpc_reusing(
                            F_int,
                            mpc_row_offsets,
                            mpc_dof_pool,
                            mpc_coeff_pool,
                            mpc_force_work,
                        )
                if (
                    attempt_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewtonInitial
                    or initial_acceleration_tangent
                ):
                    domain.assembly.initialize_sfi_mvlem_tangents(model.assembly)
                if iter_idx == 0:
                    shell_cache.set_cyclic_soil_trial_mode(False, False)
                    shell_cache.continuum.use_drucker_prager_trial(False)
                    domain.assembly.reuse_td_concrete_response = False
                    for quad_index in quads_with_committed_strain_rate:
                        shell_cache.quads[quad_index].reuse_committed_strain_rate = False
                if reuse_loaded_beam_state:
                    force_beam_column2d_scratch.reuse_trial_state = False
                    force_beam_column3d_scratch.set_reuse_trial_state(False)
                if (
                    bearing_update_failed(bearing_state_ids, uniaxial_states)
                    or shell_cache.asd_update_failed(uniaxial_states)
                    or force_beam_column3d_scratch.compatibility_failed()
                ):
                    break
                if use_penalty and refresh_tangent:
                    for slot in range(len(penalty.stiffness)):
                        sparse_assembler.values[slot] += penalty.stiffness[slot]
                shell_cache.reuse_static_beam_contact_trial = False
                profile.close(PROFILE_FRAME_ASSEMBLE_STIFFNESS)
                profile.open(PROFILE_FRAME_KFF_EXTRACT)
                if use_banded_loadcontrol:
                    if refresh_tangent:
                        var width = bw_nl * 2 + 1
                        for i in range(free_count):
                            for j in range(width):
                                K_ff_banded[i][j] = 0.0
                            var row_i = free[i]
                            F_f[i] = F_step[row_i] - F_int[row_i]
                            for slot in range(
                                sparse_pattern.row_start[i], sparse_pattern.row_start[i + 1]
                            ):
                                var band_offset = sparse_pattern.col_index[slot] - i + bw_nl
                                if band_offset < 0 or band_offset >= width:
                                    abort(
                                        "static_nonlinear banded tangent entry outside"
                                        " the estimated bandwidth"
                                    )
                                K_ff_banded[i][band_offset] = sparse_assembler.values[slot]
                        tangent_initialized = True
                    else:
                        for i in range(free_count):
                            F_f[i] = F_step[free[i]] - F_int[free[i]]
                else:
                    if attempt_algorithm_mode == NonlinearAlgorithmMode.Newton:
                        if refresh_tangent:
                            for i in range(free_count):
                                var row_i = free[i]
                                F_f[i] = F_step[row_i] - F_int[row_i]
                            if initial_acceleration_tangent:
                                copy_values(K_ff_values, K_init_values)
                            elif not use_native_direct_solve:
                                copy_values(K_ff_values, sparse_assembler.values)
                            if is_weighted_newton(attempt_algorithm_tag):
                                var weights = acceleration_options.tangent_weights(iter_idx)
                                apply_tangent_weights(
                                    K_ff_values,
                                    K_init_values,
                                    penalty.stiffness,
                                    multiplier_slots,
                                    weights[0],
                                    weights[1],
                                )
                                if express:
                                    express_tangent_formed[attempt] = True
                            tangent_initialized = True
                            tangent_factored = False
                        else:
                            for i in range(free_count):
                                F_f[i] = F_step[free[i]] - F_int[free[i]]
                    elif attempt_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewton:
                        if not tangent_initialized:
                            for i in range(free_count):
                                var row_i = free[i]
                                F_f[i] = F_step[row_i] - F_int[row_i]
                            if not use_native_direct_solve:
                                copy_values(K_ff_values, sparse_assembler.values)
                            if attempt_algorithm_tag == AnalysisAlgorithmTag.ModifiedNewtonHall:
                                apply_tangent_weights(
                                    K_ff_values,
                                    K_init_values,
                                    penalty.stiffness,
                                    multiplier_slots,
                                    acceleration_options.initial_weight,
                                    acceleration_options.current_weight,
                                )
                            tangent_initialized = True
                            tangent_factored = False
                            if modified_factor_once:
                                modified_tangent_formed[attempt] = True
                        else:
                            for i in range(free_count):
                                F_f[i] = F_step[free[i]] - F_int[free[i]]
                    else:
                        if not tangent_initialized:
                            copy_values(K_ff_values, K_init_values)
                            tangent_initialized = True
                            tangent_factored = False
                        for i in range(free_count):
                            F_f[i] = F_step[free[i]] - F_int[free[i]]
                if use_penalty:
                    penalty.subtract_force(u, F_f, free)
                profile.close(PROFILE_FRAME_KFF_EXTRACT)

                if attempt_test_mode == NonlinearTestTypeTag.RelativeNormUnbalance:
                    if iter_idx == 0:
                        test_state.denominator = test_options.norm(F_f, free_count)
                    elif bfgs and bfgs_history.updates == 0:
                        bfgs_history.local_test.denominator = test_options.norm(F_f, free_count)
                if (
                    checks_residual
                    and not test_before_wall_tangent
                    and iter_idx > 0
                    and not bfgs
                    and (not broyden or broyden_history.updates > 0)
                ):
                    var test_result = test_state.residual_result(
                        test_options,
                        test_options.norm(F_f, free_count),
                        iter_idx,
                        max_updates,
                        attempt_tol,
                    )
                    converged = test_result > 0
                    if test_result != -1:
                        if modified_factor_once and not converged:
                            modified_tangent_formed[attempt] = False
                        profile.close(PROFILE_FRAME_NONLINEAR_ITER)
                        step_converged_iters = max(1, iter_idx)
                        break

                session.note_algorithm_tangent(refresh_tangent)
                profile.open(PROFILE_FRAME_SOLVE_NONLINEAR)
                if bfgs_secant_load:
                    _copy_nonlinear_vector(u_f, F_f, free_count)
                elif use_banded_loadcontrol:
                    var width = bw_nl * 2 + 1
                    for i in range(free_count):
                        banded_rhs[i] = F_f[i]
                        for j in range(width):
                            K_ff_banded_step[i][j] = K_ff_banded[i][j]
                    if runtime_metrics.enabled:
                        runtime_metrics.tangent_factorizations += 1
                    u_f = timed_banded_gaussian_elimination(
                        K_ff_banded_step, bw_nl, banded_rhs, runtime_metrics.linear
                    )
                else:
                    var direct_newton_solve = (
                        attempt_algorithm_mode == NonlinearAlgorithmMode.Newton
                        and not bfgs
                        and attempt_algorithm_tag != AnalysisAlgorithmTag.Broyden
                        and attempt_algorithm_tag != AnalysisAlgorithmTag.KrylovNewton
                        and not accelerated
                        and not express
                    )
                    if not tangent_factored:
                        for slot in range(len(harmonic_mass)):
                            K_ff_values[slot] += harmonic_mass[slot]
                    var force_refactor = direct_newton_solve or not tangent_factored
                    if reuse_modified_tangent:
                        # The backend holds the reused tangent. A resumed call
                        # has not assembled K_ff_values. OpenSees' UmfPack
                        # factors it again before every solve, which would give
                        # the same factors, so the backend keeps them.
                        if not refactor_loaded_if_needed(backend, False, runtime_metrics):
                            break
                    elif analysis.system_tag == AnalysisSystemTag.Diagonal:
                        if force_refactor or refresh_tangent:
                            if not use_native_direct_solve:
                                load_pattern_values(backend, sparse_pattern, K_ff_values)
                            if not try_factorize_loaded(backend, runtime_metrics):
                                break
                    elif use_native_direct_solve:
                        if not refactor_loaded_if_needed(
                            backend, refresh_tangent, runtime_metrics, force_refactor
                        ):
                            break
                    else:
                        if not refactor_from_pattern_if_needed(
                            backend,
                            sparse_pattern,
                            K_ff_values,
                            refresh_tangent,
                            runtime_metrics,
                            force_refactor,
                        ):
                            break
                    if harmonic and refresh_tangent and session.enabled:
                        session.assembled_soe_pattern = sparse_pattern.copy()
                        session.assembled_soe_values = K_ff_values.copy()
                    tangent_factored = True
                    for i in range(free_count):
                        lu_rhs[i] = F_f[i]
                    solve(backend, lu_rhs, u_f)
                if attempt_algorithm_tag == AnalysisAlgorithmTag.SecantNewton:
                    secant_history.accelerate(acceleration_options, u_f, F_f, free_count)
                if attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                    _copy_nonlinear_vector(krylov_base_direction, u_f, free_count)
                    krylov_history.accelerate_qr(u_f)
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    if refresh_tangent:
                        broyden_history.begin_cycle()
                    elif broyden_history.has_step:
                        broyden_history.form_residual_difference(F_f, free_count)
                        if use_banded_loadcontrol:
                            var width = bw_nl * 2 + 1
                            for i in range(free_count):
                                banded_rhs[i] = broyden_history.residual_difference[i]
                                for j in range(width):
                                    K_ff_banded_step[i][j] = K_ff_banded[i][j]
                            if runtime_metrics.enabled:
                                runtime_metrics.tangent_factorizations += 1
                            broyden_history.secant = timed_banded_gaussian_elimination(
                                K_ff_banded_step,
                                bw_nl,
                                banded_rhs,
                                runtime_metrics.linear,
                            )
                        else:
                            for i in range(free_count):
                                lu_rhs[i] = broyden_history.residual_difference[i]
                            solve(backend, lu_rhs, broyden_history.secant)
                        broyden_history.update(u_f)
                elif bfgs:
                    if refresh_tangent:
                        bfgs_history.begin_cycle()
                    else:
                        bfgs_history.form_residual_difference(F_f, free_count)
                        if bfgs_secant_load:
                            _copy_nonlinear_vector(
                                bfgs_aux, bfgs_history.residual_difference, free_count
                            )
                        elif use_banded_loadcontrol:
                            var width = bw_nl * 2 + 1
                            for i in range(free_count):
                                banded_rhs[i] = bfgs_history.residual_difference[i]
                                for j in range(width):
                                    K_ff_banded_step[i][j] = K_ff_banded[i][j]
                            if runtime_metrics.enabled:
                                runtime_metrics.tangent_factorizations += 1
                            bfgs_aux = timed_banded_gaussian_elimination(
                                K_ff_banded_step,
                                bw_nl,
                                banded_rhs,
                                runtime_metrics.linear,
                            )
                        else:
                            solve(backend, bfgs_history.residual_difference, bfgs_aux)
                        bfgs_history.update(u_f, F_f, bfgs_aux, free_count)
                    bfgs_history.record(u_f, F_f, free_count)
                session.record_soe_solution(u_f, free_count)
                profile.close(PROFILE_FRAME_SOLVE_NONLINEAR)
                for i in range(free_count):
                    var idx = free[i]
                    var du = u_f[i]
                    var value = u[idx] + du
                    u[idx] = value
                if capture_frame_increment:
                    force_beam_column2d_scratch.set_static_increment(free, u_f, total_dofs)
                if has_transformation_mpc:
                    if use_joint_constraint:
                        joint_step.prepare_increment(
                            joint_arms, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
                        )
                    _enforce_mpc_values(
                        u,
                        constrained,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        hold_pattern_sp or len(prescribed_dofs) > 0,
                    )
                    if use_joint_constraint:
                        joint_step.restore(joint_arms, u)
                shell_cache.continuum.update_beam_gt(u)
                var line_search = attempt_algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch
                var check_updated_residual = (
                    test_before_wall_tangent
                    or test_needs_updated_residual(attempt_test_mode)
                    or (session.enabled and attempt_test_mode == NonlinearTestTypeTag.FixedNumIter)
                )
                var check_bfgs_residual = bfgs and checks_residual and not refresh_tangent
                F_int_reaction.clear()
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    broyden_history.record_residual(F_f, free_count)
                if line_search or check_updated_residual or check_bfgs_residual:
                    var s0 = -dot_float64_contiguous(u_f, F_f, free_count)
                    F_int_reaction = _static_load_control_residual(
                        model.assembly,
                        domain.assembly,
                        active_element_load_state,
                        model,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        u,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        F_step,
                        free,
                        free_count,
                        has_transformation_mpc,
                        mpc_coeff_pool,
                        F_f,
                        domain_step=load_control_time - committed_time,
                        domain_time=load_control_time,
                    )
                    if use_penalty:
                        penalty.subtract_force(u, F_f, free)
                    if (
                        bearing_update_failed(bearing_state_ids, uniaxial_states)
                        or shell_cache.asd_update_failed(uniaxial_states)
                        or force_beam_column3d_scratch.compatibility_failed()
                    ):
                        break
                    var search = LineSearch(
                        attempt_line_search,
                        line_search
                        and line_search_required(
                            attempt_test_mode, test_options, u_f, F_f, free_count, attempt_tol
                        ),
                        s0,
                        -dot_float64_contiguous(u_f, F_f, free_count),
                    )
                    while True:
                        var delta_eta = search.next_delta()
                        if delta_eta == 0.0:
                            break
                        for i in range(free_count):
                            u[free[i]] += delta_eta * u_f[i]
                        if capture_frame_increment:
                            force_beam_column2d_scratch.set_static_increment(
                                free, u_f, total_dofs, delta_eta
                            )
                        if has_transformation_mpc:
                            if use_joint_constraint:
                                joint_step.prepare_increment(
                                    joint_arms, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
                                )
                            _enforce_mpc_values(
                                u,
                                constrained,
                                mpc_slave_dof,
                                mpc_row_offsets,
                                mpc_dof_pool,
                                mpc_coeff_pool,
                                hold_pattern_sp or len(prescribed_dofs) > 0,
                            )
                            if use_joint_constraint:
                                joint_step.restore(joint_arms, u)
                        shell_cache.continuum.update_beam_gt(u)
                        F_int_reaction = _static_load_control_residual(
                            model.assembly,
                            domain.assembly,
                            active_element_load_state,
                            model,
                            frame2d_elem_indices,
                            quad_elem_indices,
                            u,
                            force_beam_column2d_scratch,
                            force_beam_column3d_scratch,
                            F_step,
                            free,
                            free_count,
                            has_transformation_mpc,
                            mpc_coeff_pool,
                            F_f,
                            domain_step=load_control_time - committed_time,
                            domain_time=load_control_time,
                        )
                        if (
                            bearing_update_failed(bearing_state_ids, uniaxial_states)
                            or shell_cache.asd_update_failed(uniaxial_states)
                            or force_beam_column3d_scratch.compatibility_failed()
                        ):
                            break
                        if use_penalty:
                            penalty.subtract_force(u, F_f, free)
                        if not force_beam_column2d_scratch.compatibility_failed:
                            completed_updates += 1
                        search.evaluate(u_f, F_f, free_count)
                    for i in range(free_count):
                        u_f[i] *= search.solution_eta
                if (
                    bearing_update_failed(bearing_state_ids, uniaxial_states)
                    or shell_cache.asd_update_failed(uniaxial_states)
                    or force_beam_column3d_scratch.compatibility_failed()
                ):
                    break
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    broyden_history.record_step(u_f, free_count)
                elif attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                    krylov_history.push(krylov_base_direction, u_f, free_count)
                session.note_algorithm_update()
                var cycle_result = -1
                var cycle_ended = False
                if bfgs and not refresh_tangent:
                    cycle_result = bfgs_history.test(
                        attempt_test_mode,
                        test_options,
                        u_f,
                        F_f,
                        free_count,
                        attempt_tol,
                        bfgs_count,
                        attempt_max_iters,
                    )
                    cycle_ended = bfgs_history.refresh
                elif broyden and not refresh_tangent:
                    if not checks_residual:
                        cycle_result = test_state.evaluate(
                            attempt_test_mode,
                            test_options,
                            u_f,
                            F_f,
                            free_count,
                            iter_idx + 1,
                            attempt_max_iters,
                            attempt_tol,
                        )
                    cycle_ended = cycle_result != -1 or broyden_history.updates == broyden_count
                if has_algorithm_recorders and (
                    records_each_algorithm_update(attempt_algorithm_tag) or cycle_ended
                ):
                    sampler.sample(
                        model,
                        domain.assembly,
                        u,
                        committed_motion,
                        force_beam_column3d_scratch,
                        active_element_load_state,
                        recorders,
                        0.0,
                        static_output_files,
                        static_output_buffers,
                        F_int_reaction,
                        F_step,
                        session.reaction_sample,
                        Bool(session.callbacks),
                        algorithm_iteration=True,
                    )
                completed_updates += 1
                profile.close(PROFILE_FRAME_NONLINEAR_ITER)
                if linear:
                    converged = True
                    converged_with_linear = True
                    step_converged_iters = completed_updates
                    break
                elif express:
                    if completed_updates == max_updates:
                        step_converged_iters = completed_updates
                        converged = True
                        break
                elif bfgs or broyden:
                    if cycle_result != -1:
                        converged = cycle_result > 0
                        step_converged_iters = completed_updates if bfgs else iter_idx + 1
                        break
                elif not checks_residual or test_before_wall_tangent:
                    var result = test_state.evaluate(
                        attempt_test_mode,
                        test_options,
                        u_f,
                        F_f,
                        free_count,
                        iter_idx + 1,
                        attempt_max_iters,
                        attempt_tol,
                    )
                    if result != -1:
                        step_converged_iters = iter_idx + 1
                        converged = result > 0
                        if modified_factor_once and not converged:
                            modified_tangent_formed[attempt] = False
                        break
            if converged:
                break
        profile.close(PROFILE_FRAME_NONLINEAR_STEP)
        # Reaction recorders read the updated shell geometry, drilling state, and ASDConcrete3D stress.
        var evaluations = 2 if record_updated_shell_reactions else 1
        for evaluation in range(evaluations if converged else 0):
            if len(F_int_reaction) == 0 or evaluation > 0:
                var linear_quad = converged_with_linear and evaluation == 0
                if linear_quad:
                    for i in range(len(shell_cache.quads)):
                        ref quad = shell_cache.quads[i]
                        quad.preserve_linear_soil_stress = (
                            quad.pressure_dependent_definition >= 0 and quad.stage == 0
                        )
                F_int_reaction = assemble_internal_forces_typed_soa(
                    model.assembly,
                    domain.assembly,
                    active_element_load_state,
                    frame2d_elem_indices,
                    quad_elem_indices,
                    1.0,
                    u,
                    force_beam_column2d_scratch,
                    force_beam_column3d_scratch,
                    material_domain_step=load_control_time - committed_time,
                    domain_time=load_control_time,
                    update_bearing=evaluation == 0,
                )
                if linear_quad:
                    for i in range(len(shell_cache.quads)):
                        shell_cache.quads[i].preserve_linear_soil_stress = False
            if evaluation > 0:
                break
            if (
                bearing_update_failed(bearing_state_ids, uniaxial_states)
                or shell_cache.asd_update_failed(uniaxial_states)
                or force_beam_column3d_scratch.compatibility_failed()
            ):
                converged = False
                break
            profile.open(PROFILE_FRAME_UNIAXIAL_COMMIT_ALL)
            if committed_rayleigh:
                shell_cache.shell.refresh_nldkgt_commit_sections(
                    shell_elem_indices,
                    u,
                    elem_dof_offsets,
                    elem_dof_pool,
                    layered_shell_section_defs,
                    uniaxial_defs,
                    uniaxial_states,
                )
            if len(analysis.supplemental.static_sensitivity_parameters) > 0:
                compute_planar_fiber_sensitivities(
                    model,
                    domain,
                    analysis.supplemental.static_sensitivity_parameters,
                    free,
                    backend,
                    session.planar_fiber_history,
                    session.planar_fiber_displacements,
                )
            domain.commit_static(model, active_element_load_state)
            profile.close(PROFILE_FRAME_UNIAXIAL_COMMIT_ALL)
        if not converged:
            if session.enabled:
                domain.restore_step_base(step_base)
                domain.revert_element_trials()
                load_control_time = committed_time
                if adaptive_step:
                    last_step_iters = completed_updates
                session.fail(
                    step,
                    committed_time,
                    current_step_size if adaptive_step else 0.0,
                    completed_updates,
                )
                break
            if adaptive_step and replay_failure_path != "":
                with open(replay_failure_path, "w") as failure:
                    failure.write(String(current_step_size) + " " + String(completed_updates))
            raise analysis_failure("static_nonlinear did not converge")
        if adaptive_step:
            last_step_iters = max(step_converged_iters, completed_updates)
        domain.sync_committed_2d_beam_displacements(
            model.assembly, force_beam_column2d_scratch.u_local
        )
        if use_joint_constraint:
            project_joint2d_arms(joint_arms, u)
            joint_step.project_spatial_arms(u)
        sampler.sample(
            model,
            domain.assembly,
            u,
            committed_motion,
            force_beam_column3d_scratch,
            active_element_load_state,
            recorders,
            load_control_time,
            static_output_files,
            static_output_buffers,
            F_int_reaction,
            F_step,
            session.reaction_sample,
            Bool(session.callbacks),
            refresh_updated_reactions=record_updated_shell_reactions,
            rayleigh=session.applied_rayleigh,
        )
        step += 1
        session.trace_committed_step(step, load_control_time, loads)
        if session.enabled and step == step_limit:
            var more_steps = session.continue_steps(
                step,
                load_control_time,
                scale,
                u,
                committed_motion.velocity,
                committed_motion.acceleration,
                domain.assembly,
                force_beam_column3d_scratch,
                static_output_files,
                static_output_buffers,
                sampler.output.envelope_files,
                sampler.output.envelope_min,
                sampler.output.envelope_max,
                sampler.output.envelope_abs,
            )
            step_limit += more_steps
    collect_linear_solver_stats(backend, runtime_metrics)
    if retain_superlu_tree:
        swap(backend.superlu.elimination_tree, domain.assembly.superlu_elimination_tree)
    session.band_general_expect_pivot = backend.band_general_expect_pivot
    if primary_factor_once:
        session.modified_newton_tangent_formed = modified_tangent_formed[0]
        session.modified_newton_backend = backend^
    else:
        save_sparse_stage(domain.assembly.sparse_stage_cache, backend, sparse_pattern)
        clear(backend)
    sampler.output.finish(static_output_files, static_output_buffers)
    _write_run_progress_throttled(
        progress_path,
        "stage_complete",
        "static_nonlinear",
        progress_stage_number,
        progress_stage_count,
        steps,
        steps,
        progress_last_ns,
    )
    return (load_control_time, current_step_size, last_step_iters)


def run_static_nonlinear_displacement_control(
    model: AnalysisModel,
    mut domain: AnalysisDomain,
    mut profile: AnalysisProfile,
    analysis: AnalysisInput,
    mut steps: Int,
    loads: StageLoads[_],
    analysis_integrator_targets_pool: List[Float64],
    analysis_solver_chain_pool: List[SolverAttemptInput],
    penalty_sp_dofs: List[Int],
    penalty_sp_values: List[Float64],
    recorders: List[RecorderInput],
    mut static_output_files: List[String],
    mut static_output_buffers: List[String],
    progress_path: String,
    progress_stage_number: Int,
    progress_stage_count: Int,
    mut progress_last_ns: Int,
    mut session: SessionProgress,
    committed_rayleigh: Bool = False,
    use_domain_reference: Bool = False,
) raises -> Float64:
    ref time_series = model.time_series
    ref typed_nodes = model.assembly.typed_nodes
    ref typed_elements = model.assembly.typed_elements
    ref elem_dof_offsets = model.assembly.elem_dof_offsets
    ref elem_dof_pool = model.assembly.elem_dof_pool
    ref frame2d_elem_indices = model.assembly.frame2d_elem_indices
    ref two_node_link_elem_indices = model.assembly.two_node_link_elem_indices
    ref quad_elem_indices = model.assembly.quad_elem_indices
    ref shell_elem_indices = model.assembly.shell_elem_indices
    ref typed_sections_by_id = model.assembly.typed_sections_by_id
    ref id_to_index = model.assembly.id_to_index
    var node_count = model.assembly.node_count
    var ndf = model.assembly.ndf
    var ndm = model.assembly.ndm
    ref u = domain.u
    ref committed_motion = domain.transient_state
    ref uniaxial_defs = model.assembly.uniaxial_defs
    ref uniaxial_state_defs = model.assembly.uniaxial_state_defs
    ref uniaxial_states = domain.assembly.uniaxial_states
    ref elem_uniaxial_offsets = model.assembly.elem_uniaxial_offsets
    ref elem_uniaxial_counts = model.assembly.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = model.assembly.elem_uniaxial_state_ids
    ref fiber_section_defs = domain.assembly.fiber_section_defs
    ref fiber_section_cells = model.assembly.fiber_section_cells
    ref fiber_section_index_by_id = model.assembly.fiber_section_index_by_id
    ref fiber_section3d_defs = domain.assembly.fiber_section3d_defs
    ref fiber_section3d_cells = model.assembly.fiber_section3d_cells
    ref fiber_section3d_index_by_id = model.assembly.fiber_section3d_index_by_id
    ref layered_shell_section_defs = model.assembly.layered_shell_section_defs
    ref shell_cache = domain.assembly.shell_cache
    shell_cache.continuum.set_rocking_dynamic(False)
    var total_dofs = model.total_dofs
    ref constrained = model.constrained
    ref penalty_mp_rows = model.penalty_mp_rows
    ref base_free = model.free
    ref recorder_nodes_pool = model.recorder_nodes_pool
    ref recorder_elements_pool = model.recorder_elements_pool
    ref recorder_dofs_pool = model.recorder_dofs_pool
    ref recorder_sections_pool = model.recorder_sections_pool
    var base_has_transformation_mpc = model.has_transformation_mpc
    ref mpc_slave_dof = model.mpc_slave_dof
    ref mpc_row_offsets = model.mpc_row_offsets
    ref mpc_dof_pool = model.mpc_dof_pool
    ref base_mpc_coeff_pool = model.mpc_coeff_pool
    ref force_beam_column3d_scratch = domain.frame3d_scratch
    ref runtime_metrics = profile.metrics
    domain.assembly.creep_enabled = analysis.creep_enabled
    shell_cache.start_material_time(analysis.start_time)
    clear_frame_excitation(shell_cache.frame_masses)
    var bearing_state_ids = bearing_history_state_ids(
        typed_elements, two_node_link_elem_indices, elem_uniaxial_offsets, elem_uniaxial_state_ids
    )
    _write_run_progress_throttled(
        progress_path,
        "running_stage",
        "static_nonlinear",
        progress_stage_number,
        progress_stage_count,
        0,
        steps,
        progress_last_ns,
    )
    var assembly_scratch = AssemblyScratch()
    var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
    var has_force_beam_column2d = False
    var has_fiber_beam_column2d = False
    var revert_force_beam_indices: List[Int] = []
    for i in range(len(typed_elements)):
        if typed_elements[i].type_tag == ElementTypeTag.ForceBeamColumn2d:
            has_force_beam_column2d = True
            var sec_id = typed_elements[i].section
            if (
                sec_id >= 0
                and sec_id < len(typed_sections_by_id)
                and (
                    typed_sections_by_id[sec_id].type == "FiberSection2d"
                    or typed_elements[i].uses_elastic_force_compatibility(
                        typed_sections_by_id[sec_id]
                    )
                )
            ):
                has_fiber_beam_column2d = True
                revert_force_beam_indices.append(i)
        elif typed_elements[i].type_tag == ElementTypeTag.DispBeamColumn2d:
            var sec_id = typed_elements[i].section
            if (
                sec_id >= 0
                and sec_id < len(typed_sections_by_id)
                and typed_sections_by_id[sec_id].type == "FiberSection2d"
            ):
                has_fiber_beam_column2d = True
    var attempts = resolve_solver_chain(
        analysis, analysis_solver_chain_pool, False, has_force_beam_column2d, True
    )
    var retry_attempt_count = len(attempts)
    var express_tangent_formed: List[Bool] = []
    express_tangent_formed.resize(retry_attempt_count, False)
    var modified_tangent_formed: List[Bool] = []
    modified_tangent_formed.resize(retry_attempt_count, False)
    var primary_factor_once = (
        attempts[0].algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
        and attempts[0].acceleration.factor_once
    )
    if primary_factor_once:
        modified_tangent_formed[0] = session.modified_newton_tangent_formed
    var primary_algorithm_tag = attempts[0].algorithm_tag
    var primary_algorithm_mode = attempts[0].algorithm_mode
    var primary_test_mode = attempts[0].test_mode
    var max_iters = attempts[0].max_iters
    var tol = attempts[0].tol
    var primary_broyden_count = attempts[0].broyden_count
    var primary_line_search = attempts[0].line_search
    var primary_krylov_max_dim = default_krylov_max_dim(attempts[0].krylov_max_dim)
    var chain_has_weighted_newton = False
    for i in range(retry_attempt_count):
        if is_weighted_newton(attempts[i].algorithm_tag):
            chain_has_weighted_newton = True
            break
    var chain_has_modified_newton_initial = False
    for i in range(retry_attempt_count):
        if (
            attempts[i].algorithm_mode == NonlinearAlgorithmMode.ModifiedNewtonInitial
            or attempts[i].acceleration.uses_initial()
        ):
            chain_has_modified_newton_initial = True
            break
    var use_penalty = analysis.constraints == "Penalty"
    var use_lagrange_overlay = (
        model.assembly.lagrange_overlay_node_start >= 0
        and analysis.constraints_tag == ConstraintHandlerTag.Lagrange
    )
    var use_full_constraint_layout = use_penalty or use_lagrange_overlay
    var has_transformation_mpc = base_has_transformation_mpc and not use_full_constraint_layout
    ref joint_arms = shell_cache.continuum.joint2d_arms
    var use_joint_constraint = (
        len(joint_arms) > 0 or len(shell_cache.continuum.joint3d_arms) > 0
    ) and analysis.constraints_tag == ConstraintHandlerTag.Transformation
    var joint_step = Joint2DStep()
    joint_step.spatial_arms = shell_cache.continuum.joint3d_arms.copy()
    var mpc_coeff_pool = base_mpc_coeff_pool.copy()
    var penalty = PenaltyConstraints()
    var penalty_free: List[Int] = []
    var no_series_data: List[Float64] = []
    if use_penalty:
        if analysis.penalty_sp <= 0.0 or analysis.penalty_mp <= 0.0:
            abort("Penalty coefficients must be positive")
    if use_full_constraint_layout:
        for node in range(node_count):
            for dof in range(1, typed_nodes[node].ndf + 1):
                penalty_free.append(node_dof_index(node, dof, ndf))
    var rocking = len(shell_cache.continuum.rocking_entries) != 0
    var numberer = (
        NumbererTag.ParallelRCM if rocking
        and analysis.numberer_tag == NumbererTag.RCM else analysis.numberer_tag
    )
    var reference_band = analysis.system_tag == AnalysisSystemTag.BandGeneral and (
        (has_force_beam_column2d and use_frame_lapack())
        or ElementTypeTag.SFIMVLEM in model.assembly.elem_type_tags
    )
    # The penalty FE graph includes the diaphragm constraint edges.
    var parallel_numbering = uses_single_rank_graph_numberer(
        numberer,
        include_rcm=reference_band
        or use_lagrange_overlay
        or (use_penalty and len(penalty_mp_rows.blocks) > 0),
    )
    if parallel_numbering:
        var extra: List[Int] = []
        if use_penalty:
            extra = penalty_mp_rows.reordering_edges()
        var parallel = single_rank_equations(
            numberer,
            typed_nodes,
            typed_elements,
            ndf,
            model.free_index,
            use_full_constraint_layout,
            extra,
        )
        penalty_free = parallel[0].copy()
    ref free = (
        Pointer(to=penalty_free).as_imm() if use_full_constraint_layout
        or parallel_numbering else Pointer(to=base_free).as_imm()
    )[]
    var free_count = len(free)
    var F_const_free: List[Float64] = []
    F_const_free.resize(free_count, 0.0)
    var F_pattern_free: List[Float64] = []
    F_pattern_free.resize(free_count, 0.0)
    for i in range(free_count):
        F_const_free[i] = loads.constant_nodal[free[i]]
        F_pattern_free[i] = loads.pattern_nodal[free[i]]

    var F_int: List[Float64] = []
    F_int.resize(total_dofs, 0.0)

    var backend = LinearSolverBackend()
    backend.use_rocking_umfpack = rocking and has_rocking_umfpack()
    backend.use_band_lapack = reference_band and has_band_lapack()
    # Thermal shells count the sweeps that form a tangent, so they keep it.
    var tangent_sweeps_counted = model.assembly.state_counts_tangent_sweeps()
    var native_direct_backend_available = (
        not use_penalty
        and not has_transformation_mpc
        and (
            analysis.system_tag == AnalysisSystemTag.FullGeneral
            or analysis.system_tag == AnalysisSystemTag.Diagonal
            or analysis.system_tag == AnalysisSystemTag.BandGeneral
            or analysis.system_tag == AnalysisSystemTag.BandSPD
            or analysis.system_tag == AnalysisSystemTag.ProfileSPD
            or analysis.system_tag == AnalysisSystemTag.SuperLU
            or analysis.system_tag == AnalysisSystemTag.UmfPack
            or analysis.system_tag == AnalysisSystemTag.SparseSYM
        )
    )
    # Global tangent over the shared reduced sparse pattern (MPC-expanded) for
    # every path that does not assemble straight into the backend.
    var chain_uses_tangent_scratch = False
    for i in range(retry_attempt_count):
        if (
            attempts[i].algorithm_tag
            in [
                AnalysisAlgorithmTag.BFGSSecant,
                AnalysisAlgorithmTag.ModifiedNewtonSecant,
            ]
            or attempts[i].acceleration.increment == NewtonTangent.NoTangent
        ):
            chain_uses_tangent_scratch = True
            break
    var initial_predictor = analysis.integrator_initial_tangent
    var needs_initial_tangent = initial_predictor or chain_has_modified_newton_initial
    var needs_sparse_global_matrix = (
        not native_direct_backend_available
        or needs_initial_tangent
        or chain_uses_tangent_scratch
        or chain_has_weighted_newton
    )
    var free_index_native: List[Int] = []
    free_index_native.resize(total_dofs, -1)
    for i in range(free_count):
        free_index_native[free[i]] = i
    session.number_equations(free_index_native, free_count, analysis.constraints_tag)
    var sparse_pattern = SparsePattern()
    var sparse_assembler = SparseAssembler(ElementScatterMap(), 0)
    var elem_free_pool_sparse: List[Int] = []
    var K_ff_values: List[Float64] = []
    var K_init_values: List[Float64] = []
    if needs_sparse_global_matrix:
        var no_mass: List[Float64] = []
        var penalty_offsets: List[Int] = []
        var penalty_pool: List[Int] = []
        if use_penalty and len(penalty_mp_rows.dofs) > 0:
            penalty_offsets = elem_dof_offsets.copy()
            penalty_pool = elem_dof_pool.copy()
            penalty_mp_rows.append_pattern(penalty_offsets, penalty_pool)
        sparse_assembler = build_sparse_assembler(
            (
                Pointer(to=penalty_offsets).as_imm() if len(penalty_offsets)
                > 0 else Pointer(to=elem_dof_offsets).as_imm()
            )[],
            (
                Pointer(to=penalty_pool).as_imm() if len(penalty_pool)
                > 0 else Pointer(to=elem_dof_pool).as_imm()
            )[],
            free_index_native,
            free_count,
            has_transformation_mpc,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            no_mass,
            no_mass,
            sparse_pattern,
            lump_columns=analysis.diagonal_lumped(),
            band_general_column_order=analysis.system_tag == AnalysisSystemTag.BandGeneral,
        )
        if use_penalty:
            penalty.prepare(
                sparse_pattern,
                free_index_native,
                penalty_sp_dofs,
                penalty_mp_rows,
                analysis.penalty_sp,
                analysis.penalty_mp,
                penalty_sp_values,
            )
        elem_free_pool_sparse = build_elem_free_pool(elem_dof_pool, free_index_native)
        if chain_uses_tangent_scratch:
            var elem_ids: List[Int] = []
            for e in range(len(typed_elements)):
                elem_ids.append(typed_elements[e].id)
            sparse_assembler.prepare_tangent_scratch(elem_dof_offsets, elem_ids)
    var multiplier_slots: List[Bool] = []
    if chain_has_weighted_newton:
        multiplier_slots = lagrange_multiplier_slots(
            model.assembly.lagrange_groups, free_index_native, sparse_pattern
        )
    var elem_free_pool_native: List[Int] = []
    if native_direct_backend_available:
        elem_free_pool_native = build_elem_free_pool(elem_dof_pool, free_index_native)
    initialize_structure(backend, analysis, free_count)
    if needs_sparse_global_matrix:
        initialize_symbolic_from_pattern(
            backend, sparse_pattern, domain.assembly.sparse_stage_cache
        )
    else:
        initialize_symbolic_from_element_dof_map(
            backend, elem_dof_offsets, elem_dof_pool, free_index_native
        )
    backend.band_general_expect_pivot = session.band_general_expect_pivot

    var hs_active = analysis.integrator_tag == IntegratorTypeTag.HSConstraint
    var arc_active = is_arc_length_integrator(analysis.integrator_tag)
    var min_unbal_active = analysis.integrator_tag == IntegratorTypeTag.MinUnbalDispNorm
    var eq_path_active = analysis.integrator_tag == IntegratorTypeTag.EQPath
    var project_line_search = arc_active or min_unbal_active or eq_path_active
    var path_active = hs_active or project_line_search
    var hs = analysis.hs_constraint
    var arc = analysis.arc_length
    var min_unbal = analysis.min_unbal_disp_norm
    var eq_path = analysis.eq_path
    var min_unbal_state = min_unbal.initial_state()
    if min_unbal_active and session.min_unbal_state:
        min_unbal_state = session.min_unbal_state.value()
    var integrator_name = analysis.integrator_type
    var write_hs_window_times = (
        hs_active
        and progress_stage_number == progress_stage_count
        and getenv("STRUT_TCL_REPLAY") == "hs-window"
    )
    if hs_active and (
        hs.length <= 0.0
        or hs.reference_displacement == 0.0
        or (hs.force_weight == 0.0 and hs.displacement_weight == 0.0)
    ):
        abort("HSConstraint requires a positive arc length and valid weights")
    if path_active and len(loads.pattern_elements) != 0:
        abort(integrator_name + " currently requires a nodal reference load")
    var load_scale_derivative = loads.linear_reference_derivative(integrator_name)
    var control_idx = 0
    var control_free = -1
    var control_row: List[Float64] = []
    if not path_active:
        if analysis.integrator_node < 0 or analysis.integrator_dof < 0:
            abort("DisplacementControl requires node and dof")
        var control_node = analysis.integrator_node
        var control_dof = analysis.integrator_dof
        require_dof_in_range(control_dof, ndf, "DisplacementControl")
        if control_node >= len(id_to_index) or id_to_index[control_node] < 0:
            abort("DisplacementControl node not found")
        control_idx = node_dof_index(id_to_index[control_node], control_dof, ndf)
        control_free = free_index_native[control_idx]
        if ndm == 3 and has_transformation_mpc and mpc_slave_dof[control_idx]:
            # The physical control displacement is a row of the MPC transformation.
            var has_free_term = False
            control_row.resize(free_count, 0.0)
            for slot in range(mpc_row_offsets[control_idx], mpc_row_offsets[control_idx + 1]):
                var reduced_index = free_index_native[mpc_dof_pool[slot]]
                if reduced_index >= 0 and mpc_coeff_pool[slot] != 0.0:
                    control_row[reduced_index] = mpc_coeff_pool[slot]
                    has_free_term = True
            if not has_free_term:
                abort("DisplacementControl dof is constrained")
        elif constrained[control_idx] and not use_full_constraint_layout:
            abort("DisplacementControl dof is constrained")
        elif has_transformation_mpc and mpc_slave_dof[control_idx]:
            abort("DisplacementControl dof must be retained for transformation mp_constraints")
        elif control_free < 0:
            abort("DisplacementControl dof is not free")

    var cutback = analysis.integrator_cutback
    var max_cutbacks = analysis.integrator_max_cutbacks
    var signed_bounds = analysis.integrator_signed_bounds
    var min_du = 1.0e-10 if signed_bounds else analysis.integrator_min_du
    var adaptive_du = (
        analysis.has_integrator_num_iter
        or analysis.has_integrator_min_du
        or analysis.has_integrator_max_du
    )
    var du_target_iters = analysis.integrator_num_iter
    if du_target_iters == 0 or (not signed_bounds and du_target_iters < 0):
        du_target_iters = 1
    var du_last_iters = du_target_iters
    if analysis.step_retry_enabled or path_active:
        max_cutbacks = 0
    var bulk_retry_attempt_count = retry_attempt_count
    if analysis.step_retry_continue_after_failure and retry_attempt_count > 1:
        bulk_retry_attempt_count = 1
    var continuation_active = False
    var target_tol = 1.0e-14
    if cutback <= 0.0 or cutback >= 1.0:
        abort("DisplacementControl cutback must be in (0, 1)")
    if max_cutbacks < 0:
        abort("DisplacementControl max_cutbacks must be >= 0")
    if min_du < 0.0:
        abort("DisplacementControl min_du must be >= 0")
    if not signed_bounds and analysis.has_integrator_max_du and analysis.integrator_max_du < 0.0:
        abort("DisplacementControl max_du must be >= 0")

    var has_explicit_targets = not path_active and analysis.integrator_targets_count > 0
    var target_disps: List[Float64] = []
    var current_du_step = 0.0
    var du_min_mag = 0.0
    var du_max_mag = 0.0
    var du_min_step = 0.0
    var du_max_step = 0.0
    if has_explicit_targets:
        for i in range(analysis.integrator_targets_count):
            target_disps.append(
                analysis_integrator_targets_pool[analysis.integrator_targets_offset + i]
            )
        if len(target_disps) == 0:
            abort("DisplacementControl targets must not be empty")
        steps = len(target_disps)
    elif not path_active:
        if not analysis.has_integrator_du:
            abort("DisplacementControl requires du or targets")
        var du_step = analysis.integrator_du
        current_du_step = du_step
        du_min_step = analysis.integrator_min_du if analysis.has_integrator_min_du else du_step
        du_max_step = analysis.integrator_max_du if analysis.has_integrator_max_du else du_step
        du_min_mag = abs(du_step)
        if analysis.has_integrator_min_du:
            du_min_mag = abs(analysis.integrator_min_du)
        du_max_mag = abs(du_step)
        if analysis.has_integrator_max_du:
            du_max_mag = abs(analysis.integrator_max_du)
        if du_max_mag < du_min_mag:
            du_max_mag = du_min_mag
        if adaptive_du and session.displacement_increment:
            current_du_step = session.displacement_increment.value()
            du_last_iters = session.displacement_iterations

    var reference_displacement_increment = rocking or (
        (
            len(revert_force_beam_indices) > 0
            or ElementTypeTag.SFIMVLEM in model.assembly.elem_type_tags
        )
        and not has_explicit_targets
        and len(control_row) == 0
    )
    var capture_frame_increment = (
        len(revert_force_beam_indices) > 0
        and reference_displacement_increment
        and not has_transformation_mpc
        and not path_active
    )
    var uniform_excitation = loads.has_uniform_excitation()
    var excitation_load: List[Float64] = []
    var load_factor = analysis.start_time
    var path_previous_increment = session.path_increment
    var has_pattern_reference_load = False
    if use_joint_constraint:
        var initial_pattern = _collapse_vector_by_mpc(
            loads.pattern_nodal, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
        )
        for i in range(free_count):
            F_pattern_free[i] = initial_pattern[free[i]]
    var has_constant_nodal_load = False
    for i in range(free_count):
        has_pattern_reference_load = has_pattern_reference_load or F_pattern_free[i] != 0.0
        has_constant_nodal_load = has_constant_nodal_load or F_const_free[i] != 0.0
        if has_pattern_reference_load and has_constant_nodal_load:
            break
    if path_active and not has_pattern_reference_load:
        abort(integrator_name + " reference load is zero")
    if (
        not has_pattern_reference_load
        and not (session.enabled and has_constant_nodal_load)
        and not uniform_excitation
        and len(loads.pattern_elements) == 0
        and not has_fiber_beam_column2d
    ):
        collect_linear_solver_stats(backend, runtime_metrics)
        return load_factor
    var R_f: List[Float64] = []
    R_f.resize(free_count, 0.0)
    var aug_size = free_count + 1
    var rhs_aug: List[Float64] = []
    rhs_aug.resize(aug_size, 0.0)
    var updated_rhs_aug: List[Float64] = []
    updated_rhs_aug.resize(aug_size, 0.0)
    var sol_aug: List[Float64] = []
    sol_aug.resize(aug_size, 0.0)
    var aug_load_column_free: List[Float64] = []
    aug_load_column_free.resize(free_count, 0.0)
    var has_planar_beam_reference = False
    for load in loads.pattern_elements:
        var element = model.assembly.elem_id_to_index[load.element]
        if model.assembly.elem_type_tags[element] in [
            ElementTypeTag.ForceBeamColumn2d,
            ElementTypeTag.DispBeamColumn2d,
        ]:
            has_planar_beam_reference = True
            break
    # Live Tcl supplies the committed domain time. Independent batch stages
    # may restart pseudo-time while carrying the prior displacement state.
    var establish_reference = (
        not path_active
        and (
            session.enabled
            or uniform_excitation
            or use_domain_reference
            or signed_bounds
            or initial_predictor
            or getenv("STRUT_TCL_REPLAY") != ""
        )
        and (len(loads.pattern_elements) == 0 or has_planar_beam_reference)
        and len(session.displacement_reference) != free_count
    )
    if not path_active and len(session.displacement_reference) == free_count:
        _copy_nonlinear_vector(aug_load_column_free, session.displacement_reference)
    else:
        for i in range(free_count):
            aug_load_column_free[i] = -load_scale_derivative * F_pattern_free[i]
    var path_reference: List[Float64] = []
    var path_displacement: List[Float64] = []
    var eq_predictor: List[Float64] = []
    var eq_previous_predictor: List[Float64] = []
    var eq_initial_displacement: List[Float64] = []
    var has_session_path_reference = len(session.path_reference) == free_count
    if path_active:
        if has_session_path_reference:
            path_reference = session.path_reference.copy()
        else:
            path_reference.resize(free_count, 0.0)
        if eq_path_active and len(session.eq_path_step) == free_count:
            path_displacement = session.eq_path_step.copy()
            eq_predictor = session.eq_path_predictor.copy()
        else:
            path_displacement.resize(free_count, 0.0)
    var aug_rhs_solve: List[Float64] = []
    aug_rhs_solve.resize(free_count, 0.0)
    var aug_load_solve: List[Float64] = []
    aug_load_solve.resize(free_count, 0.0)
    var has_reaction_recorder = _has_recorder_type(recorders, RecorderTypeTag.NodeReaction)
    var has_algorithm_recorders = False
    for recorder in recorders:
        has_algorithm_recorders = has_algorithm_recorders or (
            analysis.algorithm != "Linear" and recorder.algorithm_iteration
        )
    var sampler = RecorderSampler[RecorderMode.DisplacementControl](
        model, recorders, committed_motion
    )
    if needs_initial_tangent:
        var initial_element_load_state = loads.reference_elements(0.0)
        profile.open(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
        reset_force_beam_column2d_scratch(force_beam_column2d_scratch)
        reset_frame3d_assembly_scratch(force_beam_column3d_scratch)
        profile.close(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
        assemble_global_stiffness_and_internal_native_soa(
            model.assembly,
            domain.assembly,
            profile,
            initial_element_load_state,
            elem_dof_offsets,
            elem_free_pool_sparse,
            frame2d_elem_indices,
            quad_elem_indices,
            1.0,
            u,
            force_beam_column2d_scratch,
            force_beam_column3d_scratch,
            assembly_scratch,
            sparse_assembler,
            F_int,
            initial_wall_tangent=True,
            initial_element_tangent=True,
            preserve_sfi_mvlem_tangent=True,
            domain_time=analysis.start_time,
        )
        copy_values(K_init_values, sparse_assembler.values)
        for slot in range(len(penalty.stiffness)):
            K_init_values[slot] += penalty.stiffness[slot]
        profile.open(PROFILE_FRAME_UNIAXIAL_REVERT_ALL)
        domain.revert_initial_tangent[displacement_control=True](elem_uniaxial_state_ids)
        profile.close(PROFILE_FRAME_UNIAXIAL_REVERT_ALL)

    var bulk_steps = steps
    var continuation_steps = steps
    if analysis.step_retry_continue_after_failure and not has_explicit_targets:
        continuation_steps = max(steps, analysis.step_retry_continue_max_steps)
    var active_element_load_state = loads.reference_elements(0.0)
    reset_force_beam_column2d_scratch(force_beam_column2d_scratch)
    reset_frame3d_assembly_scratch(force_beam_column3d_scratch)
    var has_pattern_element_loads = len(loads.pattern_elements) > 0
    var reuse_loaded_beam_state = len(loads.constant_elements) > 0 or has_pattern_element_loads
    var F_step = List[Float64]()
    var mpc_force_work = List[Float64]()
    var step_base = AnalysisStepBase()
    var krylov_history = KrylovHistory()
    var bfgs_history = BFGSHistory()
    var bfgs_aux: List[Float64] = []
    var broyden_history = BroydenHistory()
    var krylov_base_direction: List[Float64] = []
    var step_limit = continuation_steps
    var step = 0
    while step < step_limit:
        if step >= bulk_steps and not continuation_active:
            break
        if continuation_active and analysis.step_retry_continue_target_disp > 0.0:
            if abs(u[control_idx]) >= analysis.step_retry_continue_target_disp:
                break
        if analysis.displacement_limit:
            var limit = analysis.displacement_limit.value()
            if (current_du_step > 0.0 and u[control_idx] >= limit) or (
                current_du_step < 0.0 and u[control_idx] <= limit
            ):
                break
        _write_run_progress_throttled(
            progress_path,
            "running_step",
            "static_nonlinear",
            progress_stage_number,
            progress_stage_count,
            step + 1,
            steps,
            progress_last_ns,
        )
        profile.open(PROFILE_FRAME_NONLINEAR_STEP)
        if use_joint_constraint:
            joint_step.begin(
                joint_arms, u, constrained, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
            )
            if needs_sparse_global_matrix:
                refresh_joint2d_scatter(
                    sparse_assembler.scatter,
                    elem_dof_pool,
                    free_index_native,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                )
            var pattern = _collapse_vector_by_mpc(
                loads.pattern_nodal, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
            )
            var held = _collapse_vector_by_mpc(
                loads.constant_nodal, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
            )
            for i in range(free_count):
                F_const_free[i] = held[free[i]]
                F_pattern_free[i] = pattern[free[i]]
                aug_load_column_free[i] = -load_scale_derivative * F_pattern_free[i]
        if has_transformation_mpc:
            _enforce_mpc_values(
                u,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
            )
            if use_joint_constraint:
                joint_step.restore(joint_arms, u)

        var target: Float64
        if path_active:
            target = 0.0
        elif has_explicit_targets:
            target = target_disps[step]
        else:
            if adaptive_du and signed_bounds:
                current_du_step = adapt_static_increment(
                    current_du_step, du_target_iters, du_last_iters, du_min_step, du_max_step
                )
            elif adaptive_du:
                var du_next = current_du_step
                if du_last_iters > 0:
                    du_next = current_du_step * Float64(du_target_iters) / Float64(du_last_iters)
                var du_sign = 1.0
                if du_next < 0.0:
                    du_sign = -1.0
                var du_mag = abs(du_next)
                if du_mag < du_min_mag:
                    du_mag = du_min_mag
                if du_mag > du_max_mag:
                    du_mag = du_max_mag
                current_du_step = du_sign * du_mag
            target = u[control_idx] + current_du_step
        var committed_F_int: List[Float64] = []
        var step_converged_iters = 0
        var step_accepted_attempt = 0
        var displacement_updates = 0
        var failure_status = -3
        # Even a zero increment takes a predictor and equilibrium corrections.
        var zero_increment = not path_active and not has_explicit_targets and current_du_step == 0.0
        var pending_live_increment = (
            session.enabled and not path_active and not has_explicit_targets
        )
        var prescribed_increment = (
            reference_displacement_increment and not path_active and not has_explicit_targets
        )
        while True:
            var remaining = hs.length if hs_active else target - u[control_idx]
            # Each live increment takes a predictor before checking whether
            # a successful cutback reached the target.
            if (
                not project_line_search
                and abs(remaining) <= target_tol
                and not zero_increment
                and not pending_live_increment
            ):
                break
            pending_live_increment = False

            domain.save_step_displacement(step_base)
            if retry_attempt_count > 1 or max_cutbacks > 0 or session.enabled:
                domain.save_element_step_base(step_base)
            var lambda_base = load_factor
            # The first predictor uses the integrator increment directly.
            var attempt_du = current_du_step if prescribed_increment else remaining
            prescribed_increment = False
            var attempt_ok = False

            for cutback_idx in range(max_cutbacks + 1):
                var attempt_target = target
                if cutback_idx > 0:
                    attempt_target = step_base.u[control_idx] + attempt_du
                var converged = False
                var converged_iters = 0
                var attempt_algorithm_tag = primary_algorithm_tag
                var attempt_algorithm_mode = primary_algorithm_mode
                var attempt_line_search = primary_line_search
                var attempt_test_mode = primary_test_mode
                var attempt_max_iters = max_iters
                var attempt_tol = tol
                var attempt_broyden_count = primary_broyden_count
                var attempt_krylov_max_dim = primary_krylov_max_dim
                var current_retry_attempt_count = retry_attempt_count
                if not continuation_active:
                    current_retry_attempt_count = bulk_retry_attempt_count
                for attempt in range(current_retry_attempt_count):
                    force_beam_column2d_scratch.pending_displacement_increment.clear()
                    force_beam_column3d_scratch.begin_attempt()
                    failure_status = -3
                    if attempt > 0 or cutback_idx > 0:
                        domain.restore_step_base(step_base)
                    domain.revert_element_trials()
                    if (attempt > 0 or cutback_idx > 0) and len(revert_force_beam_indices) > 0:
                        update_reverted_force_beams_2d(
                            model.assembly,
                            domain.assembly,
                            loads.reference_elements(load_scale_derivative * lambda_base),
                            revert_force_beam_indices,
                            u,
                        )
                    load_factor = lambda_base
                    if attempt > 0:
                        attempt_algorithm_tag = attempts[attempt].algorithm_tag
                        attempt_algorithm_mode = attempts[attempt].algorithm_mode
                        attempt_line_search = attempts[attempt].line_search
                        attempt_test_mode = attempts[attempt].test_mode
                        attempt_max_iters = attempts[attempt].max_iters
                        attempt_tol = attempts[attempt].tol
                        attempt_broyden_count = attempts[attempt].broyden_count
                        attempt_krylov_max_dim = default_krylov_max_dim(
                            attempts[attempt].krylov_max_dim
                        )

                    var path_step_load = 0.0
                    var test_options = attempts[attempt].test_options
                    var test_state = ConvergenceTestState()
                    session.begin_algorithm_step(attempt_algorithm_tag)
                    test_state.history = session.begin_test(attempt_test_mode, attempt_max_iters)
                    var tangent_initialized = False
                    var tangent_factored = False
                    broyden_history.begin_cycle()
                    krylov_history.reset()
                    var acceleration_options = attempts[attempt].acceleration
                    var express = attempt_algorithm_tag == AnalysisAlgorithmTag.ExpressNewton
                    var reuse_express_tangent = (
                        express
                        and acceleration_options.factor_once
                        and express_tangent_formed[attempt]
                    )
                    var modified_factor_once = (
                        attempt_algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
                        and acceleration_options.factor_once
                    )
                    # DisplacementControl's predictor replaces the SOE tangent
                    # before ModifiedNewton decides whether to form its own.
                    var reuse_modified_tangent = (
                        modified_factor_once and modified_tangent_formed[attempt]
                    )
                    var secant_history = SecantHistory()
                    # OpenSees DisplacementControl takes a predictor with the
                    # current tangent in newStep(), before the solution algorithm
                    # applies its own tangent policy and convergence test.
                    var test_before_wall_tangent = (
                        attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton
                        and attempt_test_mode == NonlinearTestTypeTag.NormUnbalance
                        and ElementTypeTag.SFIMVLEM in model.assembly.elem_type_tags
                    )
                    var checks_residual = (
                        not express and attempt_test_mode == NonlinearTestTypeTag.NormUnbalance
                    )
                    var broyden = attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden
                    var bfgs = is_bfgs(attempt_algorithm_tag)
                    var bfgs_secant = attempt_algorithm_tag == AnalysisAlgorithmTag.BFGSSecant
                    var modified_secant = (
                        attempt_algorithm_tag == AnalysisAlgorithmTag.ModifiedNewtonSecant
                    )
                    var uses_tangent_scratch = (
                        bfgs_secant
                        or modified_secant
                        or acceleration_options.increment == NewtonTangent.NoTangent
                    )
                    var bfgs_count = bfgs_update_count(attempt_broyden_count) if bfgs else 0
                    if bfgs:
                        bfgs_history.reset_attempt()
                        bfgs_history.outer_test.history = test_state.history
                    var broyden_count = default_broyden_count(attempt_broyden_count)
                    var max_updates = (
                        acceleration_options.fixed_iterations if express else attempt_max_iters
                        * (1 + bfgs_count) if bfgs else attempt_max_iters
                        * (1 + broyden_count) if broyden else attempt_max_iters
                    )
                    for iter_idx in range(max_updates + 1 + Int(checks_residual)):
                        var is_predictor = iter_idx == 0
                        var iteration_algorithm_mode = attempt_algorithm_mode
                        var iteration_algorithm_tag = attempt_algorithm_tag
                        if is_predictor:
                            iteration_algorithm_mode = (
                                NonlinearAlgorithmMode.ModifiedNewtonInitial if initial_predictor else NonlinearAlgorithmMode.Newton
                            )
                            iteration_algorithm_tag = AnalysisAlgorithmTag.Newton
                        if runtime_metrics.enabled:
                            runtime_metrics.global_nonlinear_iterations += 1
                        profile.open(PROFILE_FRAME_NONLINEAR_ITER)
                        var krylov_max_dim = attempt_krylov_max_dim
                        var krylov_size = free_count + Int(path_active)
                        if krylov_max_dim > krylov_size:
                            krylov_max_dim = krylov_size
                        var accelerated = is_accelerated_newton(iteration_algorithm_tag)
                        var acceleration_tangent = secant_history.tangent(
                            iteration_algorithm_tag, acceleration_options, iter_idx - 1
                        ) if accelerated else NewtonTangent.Reuse
                        var initial_acceleration_tangent = (
                            acceleration_tangent == NewtonTangent.Initial
                        )
                        var refresh_tangent: Bool
                        if express and not is_predictor:
                            refresh_tangent = iter_idx == 1 and not reuse_express_tangent
                        elif accelerated:
                            refresh_tangent = acceleration_tangent != NewtonTangent.Reuse
                        elif bfgs and not is_predictor:
                            refresh_tangent = bfgs_history.refresh
                        elif iteration_algorithm_mode == NonlinearAlgorithmMode.Newton:
                            if iteration_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                                refresh_tangent = (
                                    not tangent_initialized
                                    or broyden_history.updates == broyden_count
                                )
                            elif iteration_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                                refresh_tangent = (
                                    not tangent_initialized
                                    or len(krylov_history.updates) > krylov_max_dim
                                )
                            else:
                                refresh_tangent = True
                        elif iteration_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewton:
                            refresh_tangent = not tangent_initialized
                        else:
                            refresh_tangent = not tangent_initialized
                        if (
                            refresh_tangent
                            and iteration_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton
                        ):
                            krylov_history.reset()
                        var use_native_direct_solve = (
                            native_direct_backend_available
                            and not acceleration_options.uses_initial()
                            and not is_weighted_newton(attempt_algorithm_tag)
                            and not uses_tangent_scratch
                        )
                        var use_native_tangent_assembly = (
                            use_native_direct_solve
                            and refresh_tangent
                            and iteration_algorithm_mode
                            != NonlinearAlgorithmMode.ModifiedNewtonInitial
                        )
                        var use_native_internal_force_only = (
                            use_native_direct_solve and not use_native_tangent_assembly
                        )
                        profile.open(PROFILE_FRAME_ASSEMBLE_STIFFNESS)
                        var load_scale = load_scale_derivative * load_factor
                        if has_pattern_element_loads:
                            active_element_load_state = loads.reference_elements(load_scale)
                        profile.open(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
                        if has_pattern_element_loads:
                            invalidate_force_beam_column2d_load_cache(force_beam_column2d_scratch)
                            invalidate_frame3d_assembly_load_cache(force_beam_column3d_scratch)
                        profile.close(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
                        force_beam_column2d_scratch.compatibility_failed = False
                        if reuse_loaded_beam_state:
                            # The predictor takes the committed tangent. EnergyIncr
                            # and line search have already evaluated the last correction.
                            var reuse_trial_state = is_predictor or (
                                iter_idx > 1
                                and (
                                    test_needs_updated_residual(attempt_test_mode)
                                    or iteration_algorithm_tag
                                    == AnalysisAlgorithmTag.NewtonLineSearch
                                )
                            )
                            force_beam_column2d_scratch.reuse_trial_state = reuse_trial_state
                            force_beam_column3d_scratch.set_reuse_trial_state(reuse_trial_state)
                        sparse_assembler.capture_tangent_scratch = (
                            uses_tangent_scratch and is_predictor
                        )
                        # OpenSees newStep takes the committed tangent. A fresh
                        # domain reference first updates the elements at the committed strain.
                        if is_predictor:
                            # DisplacementControl::domainChanged applies the unit
                            # load before forming the predictor. Transformation
                            # updates only elements on constrained nodes. A new
                            # FSAM trial at unchanged slip restores the interlock
                            # stiffness after a crack reached the friction limit.
                            if (
                                establish_reference
                                and analysis.constraints_tag == ConstraintHandlerTag.Transformation
                                and ElementTypeTag.SFIMVLEM in model.assembly.elem_type_tags
                            ):
                                for e in range(len(typed_elements)):
                                    if typed_elements[e].type_tag != ElementTypeTag.SFIMVLEM:
                                        continue
                                    for k in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                                        if not constrained[elem_dof_pool[k]]:
                                            continue
                                        for j in range(len(typed_elements[e].wall.fibers)):
                                            var slot = elem_uniaxial_offsets[e] + j
                                            ref material = uniaxial_states[
                                                elem_uniaxial_state_ids[slot]
                                            ]
                                            var strain = material.fsam[0].trial.strain
                                            fsam_set_trial_strain(material, strain)
                                        break
                            # DisplacementControl::newStep forms its tangent before
                            # calling updateDomain. Retain the ASD stress and tangent
                            # evaluated at the preceding accepted time increment.
                            shell_cache.reuse_asd_1d_response = not path_active
                            shell_cache.continuum.use_committed_rocking_tangent(
                                not establish_reference
                            )
                            shell_cache.set_cyclic_soil_trial_mode(
                                not establish_reference, establish_reference
                            )
                        if use_native_tangent_assembly:
                            assemble_global_stiffness_and_internal_native_soa(
                                model.assembly,
                                domain.assembly,
                                profile,
                                active_element_load_state,
                                elem_dof_offsets,
                                elem_free_pool_native,
                                frame2d_elem_indices,
                                quad_elem_indices,
                                1.0,
                                u,
                                force_beam_column2d_scratch,
                                force_beam_column3d_scratch,
                                assembly_scratch,
                                backend,
                                F_int,
                                material_domain_step=load_factor - lambda_base,
                                domain_time=load_factor,
                                # DisplacementControl forms the predictor tangent before updating the domain.
                                reuse_sfi3d_trial=is_predictor,
                            )
                        elif use_native_internal_force_only:
                            F_int = assemble_internal_forces_typed_soa(
                                model.assembly,
                                domain.assembly,
                                active_element_load_state,
                                frame2d_elem_indices,
                                quad_elem_indices,
                                1.0,
                                u,
                                force_beam_column2d_scratch,
                                force_beam_column3d_scratch,
                                material_domain_step=load_factor - lambda_base,
                                domain_time=load_factor,
                            )
                        elif (
                            (
                                not refresh_tangent
                                or iteration_algorithm_mode
                                == NonlinearAlgorithmMode.ModifiedNewtonInitial
                            )
                            and not sparse_assembler.capture_tangent_scratch
                            and acceleration_tangent != NewtonTangent.NoTangent
                            and not tangent_sweeps_counted
                        ):
                            # This iteration reads no assembled tangent: it keeps
                            # the previous one, or ModifiedNewton -initial uses K_init.
                            var force_only_sink = NullMatrixSink()
                            assemble_global_stiffness_and_internal_native_soa(
                                model.assembly,
                                domain.assembly,
                                profile,
                                active_element_load_state,
                                elem_dof_offsets,
                                elem_free_pool_sparse,
                                frame2d_elem_indices,
                                quad_elem_indices,
                                1.0,
                                u,
                                force_beam_column2d_scratch,
                                force_beam_column3d_scratch,
                                assembly_scratch,
                                force_only_sink,
                                F_int,
                                material_domain_step=load_factor - lambda_base,
                                domain_time=load_factor,
                                reuse_sfi3d_trial=is_predictor,
                            )
                            if has_transformation_mpc:
                                _collapse_vector_by_mpc_reusing(
                                    F_int,
                                    mpc_row_offsets,
                                    mpc_dof_pool,
                                    mpc_coeff_pool,
                                    mpc_force_work,
                                )
                        else:
                            assemble_global_stiffness_and_internal_native_soa(
                                model.assembly,
                                domain.assembly,
                                profile,
                                active_element_load_state,
                                elem_dof_offsets,
                                elem_free_pool_sparse,
                                frame2d_elem_indices,
                                quad_elem_indices,
                                1.0,
                                u,
                                force_beam_column2d_scratch,
                                force_beam_column3d_scratch,
                                assembly_scratch,
                                sparse_assembler,
                                F_int,
                                material_domain_step=load_factor - lambda_base,
                                domain_time=load_factor,
                                reuse_sfi3d_trial=is_predictor,
                            )
                            if has_transformation_mpc:
                                _collapse_vector_by_mpc_reusing(
                                    F_int,
                                    mpc_row_offsets,
                                    mpc_dof_pool,
                                    mpc_coeff_pool,
                                    mpc_force_work,
                                )
                        if (
                            iteration_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewtonInitial
                            or initial_acceleration_tangent
                        ):
                            domain.assembly.initialize_sfi_mvlem_tangents(model.assembly)
                        if is_predictor:
                            shell_cache.reuse_asd_1d_response = False
                            shell_cache.continuum.use_committed_rocking_tangent(False)
                            shell_cache.set_cyclic_soil_trial_mode(False, False)
                        profile.close(PROFILE_FRAME_ASSEMBLE_STIFFNESS)

                        profile.open(PROFILE_FRAME_KFF_EXTRACT)
                        if reuse_loaded_beam_state:
                            force_beam_column2d_scratch.reuse_trial_state = False
                            force_beam_column3d_scratch.set_reuse_trial_state(False)
                        if (
                            bearing_update_failed(bearing_state_ids, uniaxial_states)
                            or shell_cache.asd_update_failed(uniaxial_states)
                            or force_beam_column3d_scratch.compatibility_failed()
                        ):
                            if iter_idx <= 1:
                                failure_status = -2
                            break
                        # An incompatible element fails the integrator update.
                        if force_beam_column2d_scratch.compatibility_failed:
                            if iter_idx <= 1:
                                failure_status = -2
                            break
                        if (
                            (bfgs_secant or modified_secant)
                            and not is_predictor
                            and refresh_tangent
                        ) or acceleration_tangent == NewtonTangent.NoTangent:
                            sparse_assembler.assemble_tangent_scratch(
                                elem_dof_offsets, elem_free_pool_sparse
                            )
                        if use_penalty and refresh_tangent:
                            for slot in range(len(penalty.stiffness)):
                                sparse_assembler.values[slot] += penalty.stiffness[slot]
                        if uniform_excitation:
                            loads.static_excitation_at(
                                load_factor,
                                has_transformation_mpc,
                                mpc_coeff_pool,
                                excitation_load,
                                shell_cache.frame_masses,
                            )
                            for i in range(free_count):
                                F_const_free[i] = excitation_load[free[i]]
                        var load_ext_scale = load_scale
                        if iteration_algorithm_mode == NonlinearAlgorithmMode.Newton:
                            if refresh_tangent:
                                for i in range(free_count):
                                    var row_i = free[i]
                                    R_f[i] = (
                                        F_const_free[i]
                                        + load_ext_scale * F_pattern_free[i]
                                        - F_int[row_i]
                                    )
                                if initial_acceleration_tangent:
                                    copy_values(K_ff_values, K_init_values)
                                elif not use_native_direct_solve:
                                    copy_values(K_ff_values, sparse_assembler.values)
                                if is_weighted_newton(iteration_algorithm_tag):
                                    var weights = acceleration_options.tangent_weights(iter_idx - 1)
                                    apply_tangent_weights(
                                        K_ff_values,
                                        K_init_values,
                                        penalty.stiffness,
                                        multiplier_slots,
                                        weights[0],
                                        weights[1],
                                    )
                                    if express:
                                        express_tangent_formed[attempt] = True
                                tangent_initialized = True
                                tangent_factored = False
                            else:
                                for i in range(free_count):
                                    R_f[i] = (
                                        F_const_free[i]
                                        + load_ext_scale * F_pattern_free[i]
                                        - F_int[free[i]]
                                    )
                        elif iteration_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewton:
                            if not tangent_initialized:
                                for i in range(free_count):
                                    var row_i = free[i]
                                    R_f[i] = (
                                        F_const_free[i]
                                        + load_ext_scale * F_pattern_free[i]
                                        - F_int[row_i]
                                    )
                                if not use_native_direct_solve:
                                    copy_values(K_ff_values, sparse_assembler.values)
                                if attempt_algorithm_tag == AnalysisAlgorithmTag.ModifiedNewtonHall:
                                    apply_tangent_weights(
                                        K_ff_values,
                                        K_init_values,
                                        penalty.stiffness,
                                        multiplier_slots,
                                        acceleration_options.initial_weight,
                                        acceleration_options.current_weight,
                                    )
                                tangent_initialized = True
                                tangent_factored = False
                                if modified_factor_once:
                                    modified_tangent_formed[attempt] = True
                            else:
                                for i in range(free_count):
                                    R_f[i] = (
                                        F_const_free[i]
                                        + load_ext_scale * F_pattern_free[i]
                                        - F_int[free[i]]
                                    )
                        else:
                            if not tangent_initialized:
                                if not use_native_direct_solve:
                                    copy_values(K_ff_values, K_init_values)
                                tangent_initialized = True
                                tangent_factored = False
                            for i in range(free_count):
                                R_f[i] = (
                                    F_const_free[i]
                                    + load_ext_scale * F_pattern_free[i]
                                    - F_int[free[i]]
                                )
                        if use_penalty:
                            penalty.update_targets(
                                load_factor, load_scale, time_series, no_series_data, no_series_data
                            )
                            penalty.subtract_force(u, R_f, free)
                        profile.close(PROFILE_FRAME_KFF_EXTRACT)

                        if attempt_test_mode == NonlinearTestTypeTag.RelativeNormUnbalance:
                            if iter_idx == 1:
                                test_state.denominator = test_options.norm(R_f, free_count)
                            elif bfgs and bfgs_history.updates == 0:
                                bfgs_history.local_test.denominator = test_options.norm(
                                    R_f, free_count
                                )

                        # The first convergence test follows a correction,
                        # after the integrator has applied its predictor.
                        if (
                            checks_residual
                            and not test_before_wall_tangent
                            and not bfgs
                            and iter_idx > 1
                            and (not broyden or broyden_history.updates > 0)
                        ):
                            var test_result = test_state.residual_result(
                                test_options,
                                test_options.norm(R_f, free_count),
                                iter_idx - 1,
                                max_updates,
                                attempt_tol,
                            )
                            if test_result != -1:
                                profile.close(PROFILE_FRAME_NONLINEAR_ITER)
                                converged_iters = iter_idx - 1
                                converged = test_result > 0
                                if modified_factor_once and not converged:
                                    modified_tangent_formed[attempt] = False
                                break

                        if not is_predictor:
                            session.note_algorithm_tangent(refresh_tangent)
                        for i in range(free_count):
                            rhs_aug[i] = R_f[i]
                        rhs_aug[free_count] = (
                            0.0 if path_active
                            or (
                                reference_displacement_increment and not is_predictor
                            ) else attempt_du if reference_displacement_increment else attempt_target
                            - u[control_idx]
                        )

                        profile.open(PROFILE_FRAME_SOLVE_NONLINEAR)
                        var solved: Bool
                        if analysis.system_tag == AnalysisSystemTag.Diagonal:
                            if not tangent_factored or refresh_tangent:
                                if not use_native_direct_solve:
                                    load_pattern_values(
                                        backend,
                                        sparse_pattern,
                                        K_init_values if iteration_algorithm_mode
                                        == NonlinearAlgorithmMode.ModifiedNewtonInitial else K_ff_values,
                                    )
                                if not try_factorize_loaded(backend, runtime_metrics):
                                    break
                        elif (
                            iteration_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewtonInitial
                        ):
                            if not refactor_from_pattern_if_needed(
                                backend,
                                sparse_pattern,
                                K_init_values,
                                not tangent_factored,
                                runtime_metrics,
                                False,
                            ):
                                break
                        else:
                            var direct_newton_solve = (
                                iteration_algorithm_mode == NonlinearAlgorithmMode.Newton
                                and not (bfgs and not is_predictor)
                                and iteration_algorithm_tag != AnalysisAlgorithmTag.Broyden
                                and iteration_algorithm_tag != AnalysisAlgorithmTag.KrylovNewton
                                and not accelerated
                                and not express
                            )
                            var force_refactor = direct_newton_solve or not tangent_factored
                            if use_native_direct_solve:
                                if not refactor_loaded_if_needed(
                                    backend,
                                    refresh_tangent,
                                    runtime_metrics,
                                    force_refactor,
                                ):
                                    break
                            else:
                                if not refactor_from_pattern_if_needed(
                                    backend,
                                    sparse_pattern,
                                    K_ff_values,
                                    refresh_tangent,
                                    runtime_metrics,
                                    force_refactor,
                                ):
                                    break
                        tangent_factored = True
                        # Bordered solve of the augmented DisplacementControl
                        # system with the factorized reduced tangent.
                        var path_s0 = 0.0
                        if path_active:
                            var path_line_search = (
                                iteration_algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch
                            )
                            if (
                                is_bfgs(iteration_algorithm_tag)
                                or iteration_algorithm_tag == AnalysisAlgorithmTag.Broyden
                                or iteration_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton
                                or (hs_active and path_line_search)
                                or accelerated
                                or is_weighted_newton(iteration_algorithm_tag)
                            ):
                                abort(integrator_name + " does not support the selected algorithm")
                            if (
                                step == 0
                                and attempt == 0
                                and is_predictor
                                and not has_session_path_reference
                            ):
                                for i in range(free_count):
                                    path_reference[i] = R_f[i] - aug_load_column_free[i]
                            solve(backend, path_reference, aug_load_solve)
                            var delta_lambda: Optional[Float64]
                            if is_predictor:
                                if hs_active:
                                    delta_lambda = hs.predict(
                                        aug_load_solve, path_reference, path_previous_increment
                                    )
                                elif min_unbal_active:
                                    var determinant_sign = static_determinant_sign(
                                        backend
                                    ) if min_unbal.use_determinant else 1.0
                                    delta_lambda = min_unbal.predict(
                                        min_unbal_state, path_previous_increment, determinant_sign
                                    )
                                elif eq_path_active:
                                    delta_lambda = eq_path.predict(
                                        aug_load_solve, path_displacement
                                    )
                                    swap(eq_previous_predictor, eq_predictor)
                                    _copy_nonlinear_vector(eq_predictor, aug_load_solve)
                                else:
                                    delta_lambda = arc.predict(
                                        aug_load_solve, path_previous_increment
                                    )
                                for i in range(free_count):
                                    aug_rhs_solve[i] = 0.0
                                    path_displacement[i] = 0.0
                            else:
                                solve(backend, R_f, aug_rhs_solve)
                                if hs_active:
                                    for i in range(free_count):
                                        path_displacement[i] = u[free[i]] - step_base.u[free[i]]
                                    delta_lambda = hs.correct(
                                        aug_load_solve,
                                        aug_rhs_solve,
                                        path_displacement,
                                        path_reference,
                                        load_factor - lambda_base,
                                    )
                                elif min_unbal_active:
                                    delta_lambda = min_unbal.correct(aug_load_solve, aug_rhs_solve)
                                elif eq_path_active:
                                    delta_lambda = eq_path.correct(
                                        aug_load_solve,
                                        aug_rhs_solve,
                                        path_displacement,
                                        eq_initial_displacement,
                                        eq_previous_predictor,
                                    )
                                else:
                                    delta_lambda = arc.correct(
                                        aug_load_solve,
                                        aug_rhs_solve,
                                        path_displacement,
                                        path_step_load,
                                    )
                                if path_line_search:
                                    path_s0 = -dot_float64_contiguous(
                                        aug_rhs_solve, R_f, free_count
                                    )
                            solved = Bool(delta_lambda)
                            if solved:
                                var dl = delta_lambda.value()
                                path_step_load += dl
                                if project_line_search:
                                    path_previous_increment = path_step_load
                                sol_aug[free_count] = dl
                                for i in range(free_count):
                                    sol_aug[i] = aug_rhs_solve[i] + dl * aug_load_solve[i]
                                if eq_path_active:
                                    if is_predictor:
                                        _copy_nonlinear_vector(
                                            eq_initial_displacement, sol_aug, free_count
                                        )
                                    else:
                                        eq_path.correct_normal_flow(
                                            sol_aug, aug_load_solve, eq_predictor
                                        )
                                for i in range(free_count):
                                    path_displacement[i] += sol_aug[i]
                        else:
                            if is_predictor:
                                # DisplacementControl::newStep advances in
                                # the reference-load direction. The first
                                # corrector resolves the residual.
                                if establish_reference:
                                    # domainChanged() forms the reference from
                                    # the unbalance at the committed time plus one.
                                    var unit_load_time = load_factor + 1.0
                                    var unit_load_scale = load_scale_derivative * unit_load_time
                                    if uniform_excitation:
                                        loads.static_excitation_at(
                                            unit_load_time,
                                            has_transformation_mpc,
                                            mpc_coeff_pool,
                                            excitation_load,
                                            shell_cache.frame_masses,
                                        )
                                        for i in range(free_count):
                                            aug_load_column_free[i] = (
                                                excitation_load[free[i]] - F_int[free[i]]
                                            )
                                    else:
                                        for i in range(free_count):
                                            aug_load_column_free[i] = (
                                                F_const_free[i]
                                                + unit_load_scale * F_pattern_free[i]
                                                - F_int[free[i]]
                                            )
                                    if has_planar_beam_reference:
                                        var reference_reactions = _planar_beam_reference_reactions(
                                            model.assembly,
                                            loads,
                                            frame2d_elem_indices,
                                            load_scale_derivative,
                                            u,
                                        )
                                        if has_transformation_mpc:
                                            _collapse_vector_by_mpc_reusing(
                                                reference_reactions,
                                                mpc_row_offsets,
                                                mpc_dof_pool,
                                                mpc_coeff_pool,
                                                mpc_force_work,
                                            )
                                        for i in range(free_count):
                                            aug_load_column_free[i] -= reference_reactions[free[i]]
                                    if use_penalty:
                                        penalty.update_targets(
                                            unit_load_time,
                                            unit_load_scale,
                                            time_series,
                                            no_series_data,
                                            no_series_data,
                                        )
                                        penalty.subtract_force(u, aug_load_column_free, free)
                                    for i in range(free_count):
                                        aug_load_column_free[i] = -aug_load_column_free[i]
                                    _copy_nonlinear_vector(
                                        session.displacement_reference, aug_load_column_free
                                    )
                                    if (
                                        reference_displacement_increment
                                        and len(revert_force_beam_indices) > 0
                                    ):
                                        # domainChanged writes back the rounded pseudo-time.
                                        load_factor = unit_load_time - 1.0
                                    establish_reference = False
                                for i in range(free_count):
                                    R_f[i] = 0.0
                            if (broyden or bfgs) and not refresh_tangent:
                                # The reference-load solution is fixed for this tangent.
                                # Project after the secant correction has updated the raw direction.
                                solve(backend, R_f, aug_rhs_solve)
                                solved = True
                            else:
                                solved = (
                                    _solve_displacement_control_augmented_from_factorized_backend(
                                        backend,
                                        R_f,
                                        aug_load_column_free,
                                        control_free,
                                        control_row,
                                        rhs_aug[free_count],
                                        sol_aug,
                                        aug_rhs_solve,
                                        aug_load_solve,
                                        reference_displacement_increment,
                                        is_predictor,
                                    )
                                )
                        profile.close(PROFILE_FRAME_SOLVE_NONLINEAR)
                        if not solved:
                            if is_predictor:
                                failure_status = -2
                            break
                        if iteration_algorithm_tag == AnalysisAlgorithmTag.SecantNewton:
                            secant_history.accelerate(
                                acceleration_options, aug_rhs_solve, R_f, free_count
                            )
                            if not _apply_displacement_control(
                                aug_rhs_solve,
                                aug_load_solve,
                                control_free,
                                control_row,
                                rhs_aug[free_count],
                                sol_aug,
                                reference_displacement_increment,
                            ):
                                break
                        if iteration_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                            if path_active:
                                _copy_nonlinear_vector(krylov_base_direction, sol_aug, krylov_size)
                                _ = krylov_history.accelerate(sol_aug, krylov_size)
                            else:
                                # KrylovNewton accelerates the SOE solution before
                                # DisplacementControl::update projects the increment.
                                _copy_nonlinear_vector(
                                    krylov_base_direction, aug_rhs_solve, krylov_size
                                )
                                krylov_history.accelerate_qr(aug_rhs_solve)
                                if not _apply_displacement_control(
                                    aug_rhs_solve,
                                    aug_load_solve,
                                    control_free,
                                    control_row,
                                    rhs_aug[free_count],
                                    sol_aug,
                                    reference_displacement_increment,
                                ):
                                    break
                        if iteration_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                            if refresh_tangent:
                                broyden_history.begin_cycle()
                                broyden_history.record_step(sol_aug, free_count)
                                # DisplacementControl::update leaves the reference load
                                # in the SOE RHS after projecting the Newton direction.
                                broyden_history.record_negative_residual(
                                    aug_load_column_free, free_count
                                )
                            else:
                                broyden_history.form_residual_difference(R_f, free_count)
                                solve(
                                    backend,
                                    broyden_history.residual_difference,
                                    broyden_history.secant,
                                )
                                # Broyden updates the raw SOE solution. Project it onto
                                # the prescribed displacement only in the integrator.
                                broyden_history.update(aug_rhs_solve)
                                broyden_history.record_step(aug_rhs_solve, free_count)
                                broyden_history.record_residual(R_f, free_count)
                                if not _apply_displacement_control(
                                    aug_rhs_solve,
                                    aug_load_solve,
                                    control_free,
                                    control_row,
                                    rhs_aug[free_count],
                                    sol_aug,
                                    reference_displacement_increment,
                                ):
                                    break
                        elif bfgs and not is_predictor:
                            if refresh_tangent:
                                bfgs_history.begin_cycle()
                            else:
                                bfgs_history.form_residual_difference(R_f, free_count)
                                solve(backend, bfgs_history.residual_difference, bfgs_aux)
                                bfgs_history.update(aug_rhs_solve, R_f, bfgs_aux, free_count)
                                bfgs_history.record(aug_rhs_solve, R_f, free_count)
                                if not _apply_displacement_control(
                                    aug_rhs_solve,
                                    aug_load_solve,
                                    control_free,
                                    control_row,
                                    rhs_aug[free_count],
                                    sol_aug,
                                    reference_displacement_increment,
                                ):
                                    break

                        if (
                            not reference_displacement_increment
                            and not path_active
                            and len(control_row) == 0
                        ):
                            # A slaved control DOF is met through control_row
                            # in the augmented solve instead.
                            sol_aug[control_free] = rhs_aug[free_count]
                        if bfgs and not is_predictor and refresh_tangent:
                            # DisplacementControl::update leaves the projected direction
                            # and reference load in the SOE after the cycle's Newton seed.
                            bfgs_history.record(sol_aug, aug_load_column_free, free_count, -1.0)
                        var update_eta = 1.0
                        for i in range(free_count):
                            var idx = free[i]
                            var du = sol_aug[i] * update_eta
                            var value = u[idx] + du
                            u[idx] = value
                        if capture_frame_increment:
                            force_beam_column2d_scratch.set_static_increment(
                                free, sol_aug, total_dofs, update_eta
                            )
                        if not path_active and not reference_displacement_increment:
                            u[control_idx] = attempt_target
                        load_factor += sol_aug[free_count] * update_eta
                        if adaptive_du and not path_active:
                            if is_predictor:
                                displacement_updates = 0
                            else:
                                displacement_updates += 1
                        if has_transformation_mpc:
                            if use_joint_constraint:
                                joint_step.prepare_increment(
                                    joint_arms, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
                                )
                            _enforce_mpc_values(
                                u,
                                constrained,
                                mpc_slave_dof,
                                mpc_row_offsets,
                                mpc_dof_pool,
                                mpc_coeff_pool,
                            )
                            if use_joint_constraint:
                                joint_step.restore(joint_arms, u)
                        shell_cache.continuum.update_beam_gt(u)
                        var line_search = (
                            iteration_algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch
                        )
                        var check_updated_residual = (
                            test_before_wall_tangent
                            or test_needs_updated_residual(attempt_test_mode)
                        ) and not is_predictor
                        var check_bfgs_residual = (
                            bfgs and checks_residual and not is_predictor and not refresh_tangent
                        )
                        if line_search or check_updated_residual or check_bfgs_residual:
                            _static_displacement_control_residual(
                                model.assembly,
                                domain.assembly,
                                model,
                                frame2d_elem_indices,
                                quad_elem_indices,
                                loads,
                                u,
                                force_beam_column2d_scratch,
                                force_beam_column3d_scratch,
                                free,
                                free_count,
                                has_transformation_mpc,
                                mpc_coeff_pool,
                                F_const_free,
                                F_pattern_free,
                                load_scale_derivative * load_factor,
                                attempt_target,
                                control_idx,
                                updated_rhs_aug,
                                domain_step=load_factor - lambda_base,
                                domain_time=load_factor,
                            )
                            if (
                                bearing_update_failed(bearing_state_ids, uniaxial_states)
                                or shell_cache.asd_update_failed(uniaxial_states)
                                or force_beam_column3d_scratch.compatibility_failed()
                            ):
                                break
                            if force_beam_column2d_scratch.compatibility_failed:
                                break
                            if use_penalty:
                                penalty.update_targets(
                                    load_factor,
                                    load_scale_derivative * load_factor,
                                    time_series,
                                    no_series_data,
                                    no_series_data,
                                )
                                penalty.subtract_force(u, updated_rhs_aug, free)
                        if line_search:
                            var search_size = free_count if project_line_search else free_count + 1
                            var s0 = path_s0 if project_line_search else -dot_float64_contiguous(
                                sol_aug, rhs_aug, search_size
                            )
                            if s0 != 0.0 and line_search_required(
                                attempt_test_mode,
                                test_options,
                                sol_aug,
                                updated_rhs_aug,
                                free_count,
                                attempt_tol,
                            ):
                                var search = LineSearch(
                                    attempt_line_search,
                                    line_search,
                                    s0,
                                    -dot_float64_contiguous(sol_aug, updated_rhs_aug, search_size),
                                )
                                while True:
                                    var delta_eta = search.next_delta()
                                    if delta_eta == 0.0:
                                        break
                                    if project_line_search:
                                        # The line search borrows the SOE solution. Each integrator
                                        # update replaces that direction with the projected increment.
                                        for i in range(free_count):
                                            aug_rhs_solve[i] = delta_eta * sol_aug[i]
                                        var dl: Optional[Float64]
                                        if eq_path_active:
                                            dl = eq_path.correct(
                                                aug_load_solve,
                                                aug_rhs_solve,
                                                path_displacement,
                                                eq_initial_displacement,
                                                eq_previous_predictor,
                                            )
                                        elif min_unbal_active:
                                            dl = min_unbal.correct(aug_load_solve, aug_rhs_solve)
                                        else:
                                            dl = arc.correct(
                                                aug_load_solve,
                                                aug_rhs_solve,
                                                path_displacement,
                                                path_step_load,
                                            )
                                        if not dl:
                                            break
                                        path_step_load += dl.value()
                                        path_previous_increment = path_step_load
                                        load_factor += dl.value()
                                        for i in range(free_count):
                                            sol_aug[i] = (
                                                aug_rhs_solve[i] + dl.value() * aug_load_solve[i]
                                            )
                                        if eq_path_active:
                                            eq_path.correct_normal_flow(
                                                sol_aug, aug_load_solve, eq_predictor
                                            )
                                        for i in range(free_count):
                                            path_displacement[i] += sol_aug[i]
                                            u[free[i]] += sol_aug[i]
                                    else:
                                        for i in range(free_count):
                                            u[free[i]] += delta_eta * sol_aug[i]
                                        if capture_frame_increment:
                                            force_beam_column2d_scratch.set_static_increment(
                                                free, sol_aug, total_dofs, delta_eta
                                            )
                                        load_factor += delta_eta * sol_aug[free_count]
                                    if has_transformation_mpc:
                                        if use_joint_constraint:
                                            joint_step.prepare_increment(
                                                joint_arms,
                                                mpc_row_offsets,
                                                mpc_dof_pool,
                                                mpc_coeff_pool,
                                            )
                                        _enforce_mpc_values(
                                            u,
                                            constrained,
                                            mpc_slave_dof,
                                            mpc_row_offsets,
                                            mpc_dof_pool,
                                            mpc_coeff_pool,
                                        )
                                        if use_joint_constraint:
                                            joint_step.restore(joint_arms, u)
                                    shell_cache.continuum.update_beam_gt(u)
                                    _static_displacement_control_residual(
                                        model.assembly,
                                        domain.assembly,
                                        model,
                                        frame2d_elem_indices,
                                        quad_elem_indices,
                                        loads,
                                        u,
                                        force_beam_column2d_scratch,
                                        force_beam_column3d_scratch,
                                        free,
                                        free_count,
                                        has_transformation_mpc,
                                        mpc_coeff_pool,
                                        F_const_free,
                                        F_pattern_free,
                                        load_scale_derivative * load_factor,
                                        attempt_target,
                                        control_idx,
                                        updated_rhs_aug,
                                        domain_step=load_factor - lambda_base,
                                        domain_time=load_factor,
                                    )
                                    if (
                                        bearing_update_failed(bearing_state_ids, uniaxial_states)
                                        or shell_cache.asd_update_failed(uniaxial_states)
                                        or force_beam_column3d_scratch.compatibility_failed()
                                    ):
                                        break
                                    if use_penalty:
                                        penalty.update_targets(
                                            load_factor,
                                            load_scale_derivative * load_factor,
                                            time_series,
                                            no_series_data,
                                            no_series_data,
                                        )
                                        penalty.subtract_force(u, updated_rhs_aug, free)
                                    if (
                                        min_unbal_active
                                        and not force_beam_column2d_scratch.compatibility_failed
                                    ):
                                        min_unbal_state.updates += 1
                                    elif (
                                        adaptive_du
                                        and not path_active
                                        and not force_beam_column2d_scratch.compatibility_failed
                                    ):
                                        displacement_updates += 1
                                    search.evaluate(sol_aug, updated_rhs_aug, search_size)
                                for i in range(search_size):
                                    sol_aug[i] *= search.solution_eta
                        if (
                            bearing_update_failed(bearing_state_ids, uniaxial_states)
                            or shell_cache.asd_update_failed(uniaxial_states)
                            or force_beam_column3d_scratch.compatibility_failed()
                        ):
                            break
                        if force_beam_column2d_scratch.compatibility_failed:
                            break
                        if min_unbal_active and not is_predictor:
                            min_unbal_state.updates += 1
                        if iteration_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                            if path_active:
                                krylov_history.push(krylov_base_direction, sol_aug, krylov_size)
                            else:
                                krylov_history.push(
                                    krylov_base_direction, aug_rhs_solve, krylov_size
                                )
                        profile.close(PROFILE_FRAME_NONLINEAR_ITER)
                        if is_predictor:
                            tangent_initialized = reuse_modified_tangent
                            if express and max_updates == 0:
                                converged = True
                                break
                            tangent_factored = reuse_express_tangent or reuse_modified_tangent
                            continue
                        session.record_soe_solution(sol_aug, free_count)
                        session.note_algorithm_update()
                        var cycle_result = -1
                        var cycle_ended = False
                        if bfgs and not refresh_tangent:
                            cycle_result = bfgs_history.test(
                                attempt_test_mode,
                                test_options,
                                sol_aug,
                                updated_rhs_aug,
                                free_count,
                                attempt_tol,
                                bfgs_count,
                                attempt_max_iters,
                            )
                            cycle_ended = bfgs_history.refresh
                        elif broyden and not refresh_tangent:
                            if not checks_residual:
                                cycle_result = test_state.evaluate(
                                    attempt_test_mode,
                                    test_options,
                                    sol_aug,
                                    updated_rhs_aug,
                                    free_count,
                                    iter_idx,
                                    attempt_max_iters,
                                    attempt_tol,
                                )
                            cycle_ended = (
                                cycle_result != -1 or broyden_history.updates == broyden_count
                            )
                        if has_algorithm_recorders and (
                            records_each_algorithm_update(iteration_algorithm_tag) or cycle_ended
                        ):
                            var unused_reaction: List[Float64] = []
                            sampler.sample(
                                model,
                                domain.assembly,
                                u,
                                committed_motion,
                                force_beam_column3d_scratch,
                                active_element_load_state,
                                recorders,
                                0.0,
                                static_output_files,
                                static_output_buffers,
                                unused_reaction,
                                F_step,
                                session.reaction_sample,
                                Bool(session.callbacks),
                                algorithm_iteration=True,
                            )
                        if express:
                            if iter_idx == max_updates:
                                converged_iters = iter_idx
                                converged = True
                                break
                        elif bfgs or broyden:
                            if cycle_result != -1:
                                converged = cycle_result > 0
                                converged_iters = iter_idx
                                break
                        elif not checks_residual or test_before_wall_tangent:
                            var result = test_state.evaluate(
                                attempt_test_mode,
                                test_options,
                                sol_aug,
                                updated_rhs_aug,
                                free_count,
                                iter_idx,
                                attempt_max_iters,
                                attempt_tol,
                            )
                            if result != -1:
                                converged_iters = iter_idx
                                converged = result > 0
                                if modified_factor_once and not converged:
                                    modified_tangent_formed[attempt] = False
                                break
                    if converged:
                        step_accepted_attempt = attempt
                        break
                if converged:
                    attempt_ok = True
                    step_converged_iters = converged_iters
                    break
                attempt_du *= cutback
                if abs(attempt_du) <= min_du:
                    break

            if attempt_ok:
                var committed_load_scale = load_scale_derivative * load_factor
                if has_pattern_element_loads:
                    active_element_load_state = loads.reference_elements(committed_load_scale)
                if reuse_loaded_beam_state:
                    var accepted_test = attempts[step_accepted_attempt].test_mode
                    var reuse_trial_state = (
                        accepted_test == NonlinearTestTypeTag.NormUnbalance
                        or test_needs_updated_residual(accepted_test)
                        or (
                            attempts[step_accepted_attempt].algorithm_tag
                            == AnalysisAlgorithmTag.NewtonLineSearch
                        )
                    )
                    force_beam_column2d_scratch.reuse_trial_state = reuse_trial_state
                    force_beam_column3d_scratch.set_reuse_trial_state(reuse_trial_state)
                committed_F_int = assemble_internal_forces_typed_soa(
                    model.assembly,
                    domain.assembly,
                    active_element_load_state,
                    frame2d_elem_indices,
                    quad_elem_indices,
                    1.0,
                    u,
                    force_beam_column2d_scratch,
                    force_beam_column3d_scratch,
                    material_domain_step=load_factor - lambda_base,
                    domain_time=load_factor,
                )
                if reuse_loaded_beam_state:
                    force_beam_column2d_scratch.reuse_trial_state = False
                    force_beam_column3d_scratch.set_reuse_trial_state(False)
                attempt_ok = not (
                    bearing_update_failed(bearing_state_ids, uniaxial_states)
                    or shell_cache.asd_update_failed(uniaxial_states)
                    or force_beam_column3d_scratch.compatibility_failed()
                )

            if not attempt_ok:
                if (
                    analysis.step_retry_continue_after_failure
                    and not continuation_active
                    and retry_attempt_count > bulk_retry_attempt_count
                ):
                    continuation_active = True
                    domain.restore_step_base_in_place(step_base, total_dofs)
                    domain.revert_element_trials()
                    if len(revert_force_beam_indices) > 0:
                        update_reverted_force_beams_2d(
                            model.assembly,
                            domain.assembly,
                            loads.reference_elements(load_scale_derivative * lambda_base),
                            revert_force_beam_indices,
                            u,
                        )
                    load_factor = lambda_base
                    continue
                if session.enabled:
                    domain.restore_step_base(step_base)
                    domain.revert_element_trials()
                    # Domain::revertToLastCommit reapplies the committed loads
                    # and updates the reverted elements before returning.
                    if len(revert_force_beam_indices) > 0:
                        update_reverted_force_beams_2d(
                            model.assembly,
                            domain.assembly,
                            loads.reference_elements(load_scale_derivative * lambda_base),
                            revert_force_beam_indices,
                            u,
                        )
                    if hs_active:
                        path_previous_increment = load_factor - lambda_base
                    elif adaptive_du:
                        du_last_iters = displacement_updates
                    load_factor = lambda_base
                    session.fail(step, lambda_base, status=failure_status)
                    break
                if path_active:
                    raise analysis_failure(
                        "static_nonlinear did not converge (" + integrator_name + ")"
                    )
                if failure_status == -2:
                    raise analysis_failure(
                        "static_nonlinear did not converge (DisplacementControl predictor)"
                    )
                raise analysis_failure("static_nonlinear did not converge (DisplacementControl)")

            if len(analysis.supplemental.static_sensitivity_parameters) > 0:
                if path_active or not native_direct_backend_available or control_free < 0:
                    raise Error(
                        "force-beam sensitivity requires DisplacementControl with fixed supports"
                    )
                force_beam_column2d_scratch.reuse_trial_state = True
                assemble_global_stiffness_and_internal_native_soa(
                    model.assembly,
                    domain.assembly,
                    profile,
                    active_element_load_state,
                    elem_dof_offsets,
                    elem_free_pool_native,
                    frame2d_elem_indices,
                    quad_elem_indices,
                    1.0,
                    u,
                    force_beam_column2d_scratch,
                    force_beam_column3d_scratch,
                    assembly_scratch,
                    backend,
                    F_int,
                    domain_time=load_factor,
                )
                force_beam_column2d_scratch.reuse_trial_state = False
                if not refactor_loaded_if_needed(backend, True, runtime_metrics, True):
                    raise Error("force-beam sensitivity could not factor the converged tangent")
                compute_force_beam_sensitivities(
                    model,
                    domain,
                    analysis.supplemental.static_sensitivity_parameters,
                    free,
                    control_free,
                    aug_load_column_free,
                    -aug_load_solve[control_free],
                    backend,
                    session.planar_fiber_history,
                    session.planar_fiber_displacements,
                    session.planar_fiber_load_factors,
                    session.reset_planar_fiber_load_factors,
                )
                session.reset_planar_fiber_load_factors = False

            profile.open(PROFILE_FRAME_UNIAXIAL_COMMIT_ALL)
            if committed_rayleigh:
                shell_cache.shell.refresh_nldkgt_commit_sections(
                    shell_elem_indices,
                    u,
                    elem_dof_offsets,
                    elem_dof_pool,
                    layered_shell_section_defs,
                    uniaxial_defs,
                    uniaxial_states,
                )
            domain.commit_static(model, active_element_load_state)
            profile.close(PROFILE_FRAME_UNIAXIAL_COMMIT_ALL)
            domain.sync_committed_2d_beam_displacements(
                model.assembly, force_beam_column2d_scratch.u_local
            )

            if path_active:
                if hs_active:
                    path_previous_increment = load_factor - lambda_base
                break
            # A live DisplacementControl step commits once. Only an explicit
            # target or cutback needs another solve for a displacement remainder.
            if zero_increment or (
                session.enabled and not has_explicit_targets and max_cutbacks == 0
            ):
                break

        if session.failed:
            break
        if not path_active and not has_explicit_targets and adaptive_du:
            if step_converged_iters < 1:
                step_converged_iters = du_target_iters
            du_last_iters = max(step_converged_iters, displacement_updates)

        profile.close(PROFILE_FRAME_NONLINEAR_STEP)

        if write_hs_window_times:
            _append_output(
                static_output_files,
                static_output_buffers,
                "__strut_hs_window_times.out",
                String(load_factor) + " " + String(step_accepted_attempt) + "\n",
            )

        var final_load_scale = load_scale_derivative * load_factor
        if has_reaction_recorder:
            if uniform_excitation:
                loads.static_excitation_at(
                    load_factor,
                    has_transformation_mpc,
                    mpc_coeff_pool,
                    F_step,
                    shell_cache.frame_masses,
                )
            else:
                loads.reference_nodal[False](final_load_scale, F_step)
        if has_pattern_element_loads:
            active_element_load_state = loads.reference_elements(final_load_scale)
        profile.open(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
        if has_pattern_element_loads:
            invalidate_force_beam_column2d_load_cache(force_beam_column2d_scratch)
            invalidate_frame3d_assembly_load_cache(force_beam_column3d_scratch)
        profile.close(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
        var F_int_reaction: List[Float64] = []
        var reassemble_reactions = (
            len(committed_F_int) != total_dofs
            or len(shell_cache.shell.nonlinear) > 0
            or shell_cache.shell.has_asd_concrete
            or shell_cache.shell.has_nonlinear_asd_drilling
        )
        if has_reaction_recorder:
            if not reassemble_reactions:
                F_int_reaction = committed_F_int^
            else:
                F_int_reaction = assemble_internal_forces_typed_soa(
                    model.assembly,
                    domain.assembly,
                    active_element_load_state,
                    frame2d_elem_indices,
                    quad_elem_indices,
                    1.0,
                    u,
                    force_beam_column2d_scratch,
                    force_beam_column3d_scratch,
                    domain_time=load_factor,
                )

        if use_joint_constraint:
            project_joint2d_arms(joint_arms, u)
            joint_step.project_spatial_arms(u)
        sampler.sample(
            model,
            domain.assembly,
            u,
            committed_motion,
            force_beam_column3d_scratch,
            active_element_load_state,
            recorders,
            load_factor,
            static_output_files,
            static_output_buffers,
            F_int_reaction,
            F_step,
            session.reaction_sample,
            Bool(session.callbacks),
            refresh_updated_reactions=reassemble_reactions,
            rayleigh=session.applied_rayleigh,
        )
        step += 1
        session.trace_committed_step(step, load_factor, loads)
        if session.enabled and step == step_limit:
            var more_steps = session.continue_steps(
                step,
                load_factor,
                final_load_scale,
                u,
                committed_motion.velocity,
                committed_motion.acceleration,
                domain.assembly,
                force_beam_column3d_scratch,
                static_output_files,
                static_output_buffers,
                sampler.output.envelope_files,
                sampler.output.envelope_min,
                sampler.output.envelope_max,
                sampler.output.envelope_abs,
                not has_explicit_targets and not analysis.step_retry_continue_after_failure,
            )
            step_limit += more_steps
            bulk_steps += more_steps
    sampler.output.finish(static_output_files, static_output_buffers)
    _write_run_progress_throttled(
        progress_path,
        "stage_complete",
        "static_nonlinear",
        progress_stage_number,
        progress_stage_count,
        steps,
        steps,
        progress_last_ns,
    )
    if path_active:
        session.path_increment = path_previous_increment
        session.path_reference = path_reference^
        if min_unbal_active:
            session.min_unbal_state = min_unbal_state
        elif eq_path_active:
            session.eq_path_step = path_displacement^
            session.eq_path_predictor = eq_predictor^
    elif adaptive_du:
        session.displacement_increment = current_du_step
        session.displacement_iterations = du_last_iters
    collect_linear_solver_stats(backend, runtime_metrics)
    session.band_general_expect_pivot = backend.band_general_expect_pivot
    if primary_factor_once:
        session.modified_newton_tangent_formed = modified_tangent_formed[0]
        session.modified_newton_backend = backend^
    else:
        save_sparse_stage(domain.assembly.sparse_stage_cache, backend, sparse_pattern)
        if session.enabled:
            clear(backend)
    return load_scale_derivative * load_factor
