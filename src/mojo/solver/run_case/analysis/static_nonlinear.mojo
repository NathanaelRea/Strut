from tag_types import ConstraintHandlerTag
from solver.run_case.joint2d_transform import (
    Joint2DStep,
    project_joint2d_arms,
    refresh_joint2d_scatter,
)
from solver.assembly.frame_mass import clear_frame_excitation
from solver.run_case.nonlinear_acceleration import (
    AccelerationOptions,
    apply_tangent_weights,
    is_accelerated_newton,
    is_weighted_newton,
    NewtonTangent,
    SecantHistory,
)
from solver.run_case.nonlinear_line_search import LineSearch, LineSearchKind, LineSearchOptions
from solver.run_case.analysis.transient_state import TransientState
from solver.run_case.analysis.static_step_size import adapt_static_increment
from solver.run_case.session import SessionProgress
from solver.run_case.nonlinear_convergence import (
    ConvergenceTestOptions,
    ConvergenceTestState,
    line_search_required,
    nonlinear_test_mode,
    test_needs_updated_residual,
)
from std.collections import List
from solver.run_case.analysis.penalty import PenaltyConstraints, PenaltyMPRows
from elements import (
    ForceBeamColumn2dScratch,
    reset_force_beam_column2d_scratch,
    invalidate_force_beam_column2d_load_cache,
)
from materials import UniMaterialDef, UniMaterialState, uniaxial_commit, uniaxial_revert_trial
from std.os import abort, getenv
from std.time import perf_counter_ns

from solver.assembly.frame3d_scratch import (
    Frame3dAssemblyScratch,
    reset_frame3d_assembly_scratch,
    invalidate_frame3d_assembly_load_cache,
)
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    clear,
    initialize_symbolic_from_element_dof_map,
    initialize_symbolic_from_pattern,
    initialize_structure,
    refactor_from_pattern_if_needed,
    refactor_loaded_if_needed,
    static_determinant_sign,
    solve,
)
from solver.sparse_pattern import (
    ElementScatterMap,
    SparseAssembler,
    SparsePattern,
    build_elem_free_pool,
    build_sparse_assembler,
    copy_values,
)
from solver.assembly.stiffness_internal_bearings import (
    bearing_history_state_ids,
    bearing_update_failed,
)
from solver.assembly import (
    assemble_global_stiffness_and_internal_native_soa,
    assemble_global_stiffness_and_internal_soa,
    assemble_internal_forces_typed_soa,
)
from solver.banded import banded_gaussian_elimination, banded_matrix, estimate_bandwidth_typed
from solver.dof import node_dof_index, require_dof_in_range
from solver.profile import (
    PROFILE_FRAME_UNIAXIAL_COPY_RESET,
    RuntimeProfileMetrics,
    _append_event,
)
from solver.simd_contiguous import dot_float64_contiguous, sum_sq_float64_contiguous
from solver.run_case.input_types import (
    AnalysisInput,
    is_arc_length_integrator,
    ElementLoadInput,
    ElementInput,
    MaterialInput,
    NodeInput,
    RecorderInput,
    SectionInput,
    SolverAttemptInput,
)
from solver.time_series import TimeSeriesInput, eval_time_series_input, find_time_series_input
from sections import (
    FiberCell,
    FiberSection2dDef,
    FiberSection3dDef,
    LayeredShellSectionDef,
    fiber_section2d_commit_runtime_all,
    fiber_section2d_revert_trial_runtime_all,
    fiber_section3d_commit_runtime_all,
    fiber_section3d_revert_trial_runtime_all,
)
from tag_types import (
    AnalysisAlgorithmTag,
    AnalysisSystemTag,
    ElementTypeTag,
    IntegratorTypeTag,
    NonlinearAlgorithmMode,
    NonlinearTestTypeTag,
    RecorderTypeTag,
    TimeSeriesTypeTag,
)

from solver.run_case.helpers import (
    _update_active_nodal_load,
    _copy_uniaxial_states,
    _copy_nonlinear_vector,
    _KrylovHistory,
    _append_output,
    _collapse_vector_by_mpc,
    _collapse_vector_by_mpc_reusing,
    _drift_value,
    _element_basic_force_for_recorder,
    _element_deformation_for_recorder,
    _element_force_global_for_recorder,
    _force_beam_column2d_end_forces_from_basic_state,
    _force_beam_column2d_section_response_from_basic_state,
    _element_local_force_for_recorder,
    _enforce_mpc_values,
    _flush_envelope_outputs,
    _append_recorder_row,
    _append_material_recorder_rows,
    _has_recorder_type,
    _solid_response_for_recorder,
    _refresh_sfi_reactions,
    _section_response_for_recorder,
    _sync_force_beam_column2d_committed_basic_states,
    _write_run_progress_throttled,
    _update_envelope,
)
from solver.run_case.load_state import (
    build_active_element_load_state,
    PlainPatternLoads,
    add_plain_pattern_nodal_loads,
    has_plain_pattern_element_loads,
)
from solver.run_case.nonlinear_bfgs import BFGSHistory, bfgs_update_count, is_bfgs
from solver.run_case.nonlinear_krylov import (
    default_krylov_max_dim,
    krylov_apply_acceleration,
)


def _static_nonlinear_algorithm_mode(algorithm_tag: Int, algorithm: String, label: String) -> Int:
    if algorithm_tag == AnalysisAlgorithmTag.Newton:
        return NonlinearAlgorithmMode.Newton
    if algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton:
        return NonlinearAlgorithmMode.ModifiedNewton
    if (
        algorithm_tag == AnalysisAlgorithmTag.ModifiedNewtonInitial
        or algorithm_tag == AnalysisAlgorithmTag.BFGSInitial
    ):
        return NonlinearAlgorithmMode.ModifiedNewtonInitial
    if (
        algorithm_tag == AnalysisAlgorithmTag.Broyden
        or algorithm_tag == AnalysisAlgorithmTag.BFGS
        or algorithm_tag == AnalysisAlgorithmTag.BFGSSecant
        or algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch
        or algorithm_tag == AnalysisAlgorithmTag.KrylovNewton
        or is_accelerated_newton(algorithm_tag)
        or is_weighted_newton(algorithm_tag)
    ):
        # These algorithms still use Newton tangents, but add their own
        # per-iteration correction logic below.
        return NonlinearAlgorithmMode.Newton
    abort("unsupported " + label + " algorithm: " + algorithm)


@always_inline
def _default_broyden_count(count: Int) -> Int:
    if count < 1:
        return 10
    return count


def _copy_vector(src: List[Float64], count: Int) -> List[Float64]:
    var dst: List[Float64] = []
    dst.resize(count, 0.0)
    for i in range(count):
        dst[i] = src[i]
    return dst^


@always_inline
def _broyden_update_direction(
    mut du: List[Float64],
    history_s: List[List[Float64]],
    history_z: List[List[Float64]],
    mut current_z: List[Float64],
    count: Int,
):
    var eps = 1.0e-16
    for i in range(count):
        var p = -dot_float64_contiguous(history_s[i], history_z[i], len(du))
        if abs(p) < eps:
            break
        var scale = (1.0 / p) * dot_float64_contiguous(history_s[i], current_z, len(du))
        for j in range(len(du)):
            current_z[j] += (history_s[i][j] + history_z[i][j]) * scale
    var current_pair = count
    for i in range(current_pair):
        var p = -dot_float64_contiguous(history_s[i], history_z[i], len(du))
        if abs(p) < eps:
            return
        var scale = (1.0 / p) * dot_float64_contiguous(history_s[i], du, len(du))
        for j in range(len(du)):
            du[j] += (history_s[i][j] + history_z[i][j]) * scale
    var current_p = -dot_float64_contiguous(history_s[current_pair], current_z, len(du))
    if abs(current_p) >= eps:
        var scale = (1.0 / current_p) * dot_float64_contiguous(history_s[current_pair], du, len(du))
        for j in range(len(du)):
            du[j] += (history_s[current_pair][j] + current_z[j]) * scale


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
) -> Bool:
    var free_count = len(rhs_free)
    if len(load_column_free) != free_count:
        abort("DisplacementControl load column size mismatch")
    if len(control_row) == 0 and (control_free < 0 or control_free >= free_count):
        abort("DisplacementControl control free index out of range")
    solve(backend, rhs_free, rhs_solve)
    solve(backend, load_column_free, load_solve)
    return _apply_displacement_control(
        rhs_solve, load_solve, control_free, control_row, disp_constraint_rhs, solution_aug
    )


def _apply_displacement_control(
    rhs_solve: List[Float64],
    load_solve: List[Float64],
    control_free: Int,
    control_row: List[Float64],
    disp_constraint_rhs: Float64,
    mut solution_aug: List[Float64],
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
    if len(control_row) == 0:
        solution_aug[control_free] = disp_constraint_rhs
    solution_aug[free_count] = delta_lambda
    return True


def _static_load_control_residual(
    typed_nodes: List[NodeInput],
    typed_elements: List[ElementInput],
    node_x: List[Float64],
    node_y: List[Float64],
    node_z: List[Float64],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    elem_node_offsets: List[Int],
    elem_node_pool: List[Int],
    elem_primary_material_ids: List[Int],
    elem_type_tags: List[Int],
    elem_geom_tags: List[Int],
    elem_section_ids: List[Int],
    elem_integration_tags: List[Int],
    elem_num_int_pts: List[Int],
    elem_area: List[Float64],
    elem_thickness: List[Float64],
    frame2d_elem_indices: List[Int],
    frame3d_elem_indices: List[Int],
    truss_elem_indices: List[Int],
    zero_length_elem_indices: List[Int],
    two_node_link_elem_indices: List[Int],
    zero_length_section_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    shell_elem_indices: List[Int],
    active_element_load_state_element_loads: List[ElementLoadInput],
    active_element_load_state_elem_load_offsets: List[Int],
    active_element_load_state_elem_load_pool: List[Int],
    typed_sections_by_id: List[SectionInput],
    typed_materials_by_id: List[MaterialInput],
    id_to_index: List[Int],
    node_count: Int,
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    layered_shell_section_defs: List[LayeredShellSectionDef],
    mut shell_cache: SurfaceAssemblyCache,
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    F_step: List[Float64],
    free: List[Int],
    free_count: Int,
    has_transformation_mpc: Bool,
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    mpc_coeff_pool: List[Float64],
    mut residual: List[Float64],
    domain_time: Float64,
    domain_step: Float64,
) raises -> List[Float64]:
    var F_int = assemble_internal_forces_typed_soa(
        typed_nodes,
        typed_elements,
        node_x,
        node_y,
        node_z,
        elem_dof_offsets,
        elem_dof_pool,
        elem_node_offsets,
        elem_node_pool,
        elem_primary_material_ids,
        elem_type_tags,
        elem_geom_tags,
        elem_section_ids,
        elem_integration_tags,
        elem_num_int_pts,
        elem_area,
        elem_thickness,
        frame2d_elem_indices,
        frame3d_elem_indices,
        truss_elem_indices,
        zero_length_elem_indices,
        two_node_link_elem_indices,
        zero_length_section_elem_indices,
        quad_elem_indices,
        shell_elem_indices,
        active_element_load_state_element_loads,
        active_element_load_state_elem_load_offsets,
        active_element_load_state_elem_load_pool,
        1.0,
        typed_sections_by_id,
        typed_materials_by_id,
        id_to_index,
        node_count,
        ndf,
        ndm,
        u,
        uniaxial_defs,
        uniaxial_state_defs,
        uniaxial_states,
        elem_uniaxial_offsets,
        elem_uniaxial_counts,
        elem_uniaxial_state_ids,
        force_basic_offsets,
        force_basic_counts,
        force_basic_q,
        fiber_section_defs,
        fiber_section_cells,
        fiber_section_index_by_id,
        fiber_section3d_defs,
        fiber_section3d_cells,
        fiber_section3d_index_by_id,
        layered_shell_section_defs,
        shell_cache,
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
    typed_nodes: List[NodeInput],
    typed_elements: List[ElementInput],
    node_x: List[Float64],
    node_y: List[Float64],
    node_z: List[Float64],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    elem_node_offsets: List[Int],
    elem_node_pool: List[Int],
    elem_primary_material_ids: List[Int],
    elem_type_tags: List[Int],
    elem_geom_tags: List[Int],
    elem_section_ids: List[Int],
    elem_integration_tags: List[Int],
    elem_num_int_pts: List[Int],
    elem_area: List[Float64],
    elem_thickness: List[Float64],
    frame2d_elem_indices: List[Int],
    frame3d_elem_indices: List[Int],
    truss_elem_indices: List[Int],
    zero_length_elem_indices: List[Int],
    two_node_link_elem_indices: List[Int],
    zero_length_section_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    shell_elem_indices: List[Int],
    const_element_loads: List[ElementLoadInput],
    pattern_element_loads: List[ElementLoadInput],
    elem_id_to_index: List[Int],
    typed_sections_by_id: List[SectionInput],
    typed_materials_by_id: List[MaterialInput],
    id_to_index: List[Int],
    node_count: Int,
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    layered_shell_section_defs: List[LayeredShellSectionDef],
    mut shell_cache: SurfaceAssemblyCache,
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    free: List[Int],
    free_count: Int,
    has_transformation_mpc: Bool,
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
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
    var active_element_load_state = build_active_element_load_state(
        const_element_loads,
        pattern_element_loads,
        load_scale,
        typed_elements,
        elem_id_to_index,
        ndm,
        ndf,
    )
    var F_int = assemble_internal_forces_typed_soa(
        typed_nodes,
        typed_elements,
        node_x,
        node_y,
        node_z,
        elem_dof_offsets,
        elem_dof_pool,
        elem_node_offsets,
        elem_node_pool,
        elem_primary_material_ids,
        elem_type_tags,
        elem_geom_tags,
        elem_section_ids,
        elem_integration_tags,
        elem_num_int_pts,
        elem_area,
        elem_thickness,
        frame2d_elem_indices,
        frame3d_elem_indices,
        truss_elem_indices,
        zero_length_elem_indices,
        two_node_link_elem_indices,
        zero_length_section_elem_indices,
        quad_elem_indices,
        shell_elem_indices,
        active_element_load_state.element_loads,
        active_element_load_state.elem_load_offsets,
        active_element_load_state.elem_load_pool,
        1.0,
        typed_sections_by_id,
        typed_materials_by_id,
        id_to_index,
        node_count,
        ndf,
        ndm,
        u,
        uniaxial_defs,
        uniaxial_state_defs,
        uniaxial_states,
        elem_uniaxial_offsets,
        elem_uniaxial_counts,
        elem_uniaxial_state_ids,
        force_basic_offsets,
        force_basic_counts,
        force_basic_q,
        fiber_section_defs,
        fiber_section_cells,
        fiber_section_index_by_id,
        fiber_section3d_defs,
        fiber_section3d_cells,
        fiber_section3d_index_by_id,
        layered_shell_section_defs,
        shell_cache,
        force_beam_column2d_scratch,
        force_beam_column3d_scratch,
        material_domain_step=domain_step,
        domain_time=domain_time,
    )
    if has_transformation_mpc:
        F_int = _collapse_vector_by_mpc(F_int, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool)
    for i in range(free_count):
        residual_aug[i] = F_const_free[i] + load_scale * F_pattern_free[i] - F_int[free[i]]
    residual_aug[free_count] = attempt_target - u[control_idx]


def _append_static_retry_attempt(
    algorithm: String,
    algorithm_tag: Int,
    broyden_count: Int,
    line_search_options: LineSearchOptions,
    acceleration_options: AccelerationOptions,
    krylov_max_dim: Int,
    test_type: String,
    test_type_tag: Int,
    test_options: ConvergenceTestOptions,
    max_iters: Int,
    tol: Float64,
    label: String,
    mut retry_algorithm_tags: List[Int],
    mut retry_algorithm_modes: List[Int],
    mut retry_test_modes: List[Int],
    mut retry_test_optionss: List[ConvergenceTestOptions],
    mut retry_max_iters: List[Int],
    mut retry_tols: List[Float64],
    mut retry_broyden_counts: List[Int],
    mut retry_line_search_options: List[LineSearchOptions],
    mut retry_acceleration_options: List[AccelerationOptions],
    mut retry_krylov_max_dims: List[Int],
):
    if algorithm.byte_length() == 0:
        return
    retry_algorithm_tags.append(algorithm_tag)
    retry_algorithm_modes.append(_static_nonlinear_algorithm_mode(algorithm_tag, algorithm, label))
    retry_test_modes.append(nonlinear_test_mode(test_type_tag, test_type, label))
    retry_test_optionss.append(test_options)
    if max_iters < 1:
        abort(label + "_max_iters must be >= 1")
    retry_max_iters.append(max_iters)
    retry_tols.append(tol)
    retry_broyden_counts.append(broyden_count)
    retry_line_search_options.append(line_search_options)
    retry_acceleration_options.append(acceleration_options)
    retry_krylov_max_dims.append(krylov_max_dim)


def _append_static_retry_attempt_from_input(
    attempt: SolverAttemptInput,
    label: String,
    mut retry_algorithm_tags: List[Int],
    mut retry_algorithm_modes: List[Int],
    mut retry_test_modes: List[Int],
    mut retry_test_optionss: List[ConvergenceTestOptions],
    mut retry_max_iters: List[Int],
    mut retry_tols: List[Float64],
    mut retry_broyden_counts: List[Int],
    mut retry_line_search_options: List[LineSearchOptions],
    mut retry_acceleration_options: List[AccelerationOptions],
    mut retry_krylov_max_dims: List[Int],
):
    _append_static_retry_attempt(
        attempt.algorithm,
        attempt.algorithm_tag,
        attempt.broyden_count,
        attempt.line_search,
        attempt.acceleration,
        attempt.krylov_max_dim,
        attempt.test_type,
        attempt.test_type_tag,
        attempt.test_options,
        attempt.max_iters,
        attempt.tol,
        label,
        retry_algorithm_tags,
        retry_algorithm_modes,
        retry_test_modes,
        retry_test_optionss,
        retry_max_iters,
        retry_tols,
        retry_broyden_counts,
        retry_line_search_options,
        retry_acceleration_options,
        retry_krylov_max_dims,
    )


def _collect_static_solver_chain(
    analysis: AnalysisInput,
    analysis_solver_chain_pool: List[SolverAttemptInput],
    has_force_beam_column2d: Bool,
    prefer_modified_newton_initial: Bool,
    mut retry_algorithm_tags: List[Int],
    mut retry_algorithm_modes: List[Int],
    mut retry_test_modes: List[Int],
    mut retry_test_optionss: List[ConvergenceTestOptions],
    mut retry_max_iters: List[Int],
    mut retry_tols: List[Float64],
    mut retry_broyden_counts: List[Int],
    mut retry_line_search_options: List[LineSearchOptions],
    mut retry_acceleration_options: List[AccelerationOptions],
    mut retry_krylov_max_dims: List[Int],
):
    for i in range(analysis.solver_chain_count):
        _append_static_retry_attempt_from_input(
            analysis_solver_chain_pool[analysis.solver_chain_offset + i],
            "static_nonlinear solver_chain",
            retry_algorithm_tags,
            retry_algorithm_modes,
            retry_test_modes,
            retry_test_optionss,
            retry_max_iters,
            retry_tols,
            retry_broyden_counts,
            retry_line_search_options,
            retry_acceleration_options,
            retry_krylov_max_dims,
        )
    if len(retry_algorithm_modes) == 0:
        _append_static_retry_attempt(
            analysis.algorithm,
            analysis.algorithm_tag,
            0,
            LineSearchOptions(LineSearchKind.InitialInterpolated, 0.8, 10, 0.1, 10.0, 1),
            AccelerationOptions(),
            0,
            analysis.test_type,
            analysis.test_type_tag,
            analysis.test_options,
            analysis.max_iters,
            analysis.tol,
            "static_nonlinear primary",
            retry_algorithm_tags,
            retry_algorithm_modes,
            retry_test_modes,
            retry_test_optionss,
            retry_max_iters,
            retry_tols,
            retry_broyden_counts,
            retry_line_search_options,
            retry_acceleration_options,
            retry_krylov_max_dims,
        )
    if (
        analysis.has_solver_chain_override
        or len(retry_algorithm_modes) != 1
        or is_bfgs(retry_algorithm_tags[0])
    ):
        return

    var primary_algorithm_mode = retry_algorithm_modes[0]
    var auto_algorithm = ""
    var auto_algorithm_tag = AnalysisAlgorithmTag.Unknown
    var auto_test_type = analysis.test_type
    var auto_test_type_tag = analysis.test_type_tag
    var auto_max_iters = retry_max_iters[0]
    var auto_tol = retry_tols[0]
    if has_force_beam_column2d and (
        primary_algorithm_mode == NonlinearAlgorithmMode.Newton
        or primary_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewton
    ):
        if primary_algorithm_mode == NonlinearAlgorithmMode.Newton:
            if prefer_modified_newton_initial:
                auto_algorithm = "ModifiedNewtonInitial"
                auto_algorithm_tag = AnalysisAlgorithmTag.ModifiedNewtonInitial
            else:
                auto_algorithm = "ModifiedNewton"
                auto_algorithm_tag = AnalysisAlgorithmTag.ModifiedNewton
        else:
            auto_algorithm = "ModifiedNewtonInitial"
            auto_algorithm_tag = AnalysisAlgorithmTag.ModifiedNewtonInitial
        auto_test_type = "NormDispIncr"
        auto_test_type_tag = NonlinearTestTypeTag.NormDispIncr
        if auto_max_iters < 100:
            auto_max_iters = 100
        if auto_max_iters < retry_max_iters[0] * 5:
            auto_max_iters = retry_max_iters[0] * 5
        auto_tol = retry_tols[0]
        if not prefer_modified_newton_initial and auto_tol < 1.0e-10:
            auto_tol = 1.0e-10
    elif primary_algorithm_mode != NonlinearAlgorithmMode.Newton:
        auto_algorithm = "Newton"
        auto_algorithm_tag = AnalysisAlgorithmTag.Newton
    if auto_algorithm.byte_length() == 0:
        return
    _append_static_retry_attempt(
        auto_algorithm,
        auto_algorithm_tag,
        0,
        LineSearchOptions(LineSearchKind.InitialInterpolated, 0.8, 10, 0.1, 10.0, 1),
        AccelerationOptions(),
        0,
        auto_test_type,
        auto_test_type_tag,
        analysis.test_options,
        auto_max_iters,
        auto_tol,
        "static_nonlinear auto_fallback",
        retry_algorithm_tags,
        retry_algorithm_modes,
        retry_test_modes,
        retry_test_optionss,
        retry_max_iters,
        retry_tols,
        retry_broyden_counts,
        retry_line_search_options,
        retry_acceleration_options,
        retry_krylov_max_dims,
    )


def _uniaxial_revert_trial_active_states(
    mut uniaxial_states: List[UniMaterialState], elem_uniaxial_state_ids: List[Int]
):
    for i in range(len(elem_uniaxial_state_ids)):
        var state_id = elem_uniaxial_state_ids[i]
        if state_id < 0:
            continue
        if state_id >= len(uniaxial_states):
            abort("active uniaxial state id out of range")
        ref state = uniaxial_states[state_id]
        uniaxial_revert_trial(state)


def _uniaxial_commit_active_states(
    mut uniaxial_states: List[UniMaterialState], elem_uniaxial_state_ids: List[Int]
):
    for i in range(len(elem_uniaxial_state_ids)):
        var state_id = elem_uniaxial_state_ids[i]
        if state_id < 0:
            continue
        if state_id >= len(uniaxial_states):
            abort("active uniaxial state id out of range")
        ref state = uniaxial_states[state_id]
        uniaxial_commit(state)


def run_static_nonlinear_load_control(
    analysis: AnalysisInput,
    steps: Int,
    ts_index: Int,
    time_series: List[TimeSeriesInput],
    time_series_values: List[Float64],
    time_series_times: List[Float64],
    analysis_solver_chain_pool: List[SolverAttemptInput],
    typed_nodes: List[NodeInput],
    typed_elements: List[ElementInput],
    node_x: List[Float64],
    node_y: List[Float64],
    node_z: List[Float64],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    elem_node_offsets: List[Int],
    elem_node_pool: List[Int],
    elem_primary_material_ids: List[Int],
    elem_type_tags: List[Int],
    elem_geom_tags: List[Int],
    elem_section_ids: List[Int],
    elem_integration_tags: List[Int],
    elem_num_int_pts: List[Int],
    elem_area: List[Float64],
    elem_thickness: List[Float64],
    frame2d_elem_indices: List[Int],
    frame3d_elem_indices: List[Int],
    truss_elem_indices: List[Int],
    zero_length_elem_indices: List[Int],
    two_node_link_elem_indices: List[Int],
    zero_length_section_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    shell_elem_indices: List[Int],
    const_element_loads: List[ElementLoadInput],
    pattern_element_loads: List[ElementLoadInput],
    typed_sections_by_id: List[SectionInput],
    typed_materials_by_id: List[MaterialInput],
    id_to_index: List[Int],
    node_count: Int,
    ndf: Int,
    ndm: Int,
    mut u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    layered_shell_section_defs: List[LayeredShellSectionDef],
    mut shell_cache: SurfaceAssemblyCache,
    total_dofs: Int,
    F_const: List[Float64],
    F_pattern: List[Float64],
    prescribed_dofs: List[Int],
    prescribed_values: List[Float64],
    penalty_sp_dofs: List[Int],
    penalty_mp_rows: PenaltyMPRows,
    penalty_sp_values: List[Float64],
    base_free: List[Int],
    base_free_index: List[Int],
    recorders: List[RecorderInput],
    recorder_nodes_pool: List[Int],
    recorder_elements_pool: List[Int],
    recorder_dofs_pool: List[Int],
    recorder_sections_pool: List[Int],
    elem_id_to_index: List[Int],
    mut static_output_files: List[String],
    mut static_output_buffers: List[String],
    progress_path: String,
    progress_stage_number: Int,
    progress_stage_count: Int,
    mut progress_last_ns: Int,
    do_profile: Bool,
    t0: Int,
    mut events: String,
    mut events_need_comma: Bool,
    frame_assemble_stiffness: Int,
    frame_assemble_uniaxial: Int,
    frame_assemble_fiber: Int,
    frame_kff_extract: Int,
    frame_solve_nonlinear: Int,
    frame_nonlinear_step: Int,
    frame_nonlinear_iter: Int,
    frame_uniaxial_revert_all: Int,
    frame_uniaxial_commit_all: Int,
    base_has_transformation_mpc: Bool,
    mpc_slave_dof: List[Bool],
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    base_mpc_coeff_pool: List[Float64],
    constrained: List[Bool],
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    mut runtime_metrics: RuntimeProfileMetrics,
    mut session: SessionProgress,
    committed_motion: TransientState,
    previous_step_size: Float64 = 0.0,
    previous_iterations: Int = -1,
    additional_plain_loads: List[PlainPatternLoads] = [],
    committed_rayleigh: Bool = False,
) raises -> Tuple[Float64, Float64, Int]:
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
    var asm_dof_map6: List[Int] = []
    var asm_dof_map12: List[Int] = []
    var asm_u_elem6: List[Float64] = []
    var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
    var has_force_beam_column2d = False
    for i in range(len(typed_elements)):
        if typed_elements[i].type_tag == ElementTypeTag.ForceBeamColumn2d:
            has_force_beam_column2d = True
            break
    var retry_algorithm_tags: List[Int] = []
    var retry_algorithm_modes: List[Int] = []
    var retry_test_modes: List[Int] = []
    var retry_test_optionss: List[ConvergenceTestOptions] = []
    var retry_max_iters: List[Int] = []
    var retry_tols: List[Float64] = []
    var retry_broyden_counts: List[Int] = []
    var retry_line_search_options: List[LineSearchOptions] = []
    var retry_acceleration_options: List[AccelerationOptions] = []
    var retry_krylov_max_dims: List[Int] = []
    _collect_static_solver_chain(
        analysis,
        analysis_solver_chain_pool,
        has_force_beam_column2d,
        False,
        retry_algorithm_tags,
        retry_algorithm_modes,
        retry_test_modes,
        retry_test_optionss,
        retry_max_iters,
        retry_tols,
        retry_broyden_counts,
        retry_line_search_options,
        retry_acceleration_options,
        retry_krylov_max_dims,
    )
    if len(retry_algorithm_modes) == 0:
        abort("static_nonlinear solver_chain must contain at least one attempt")
    var retry_attempt_count = len(retry_algorithm_modes)
    var express_tangent_formed: List[Bool] = []
    express_tangent_formed.resize(retry_attempt_count, False)
    var primary_algorithm_tag = retry_algorithm_tags[0]
    var primary_algorithm_mode = retry_algorithm_modes[0]
    var primary_test_mode = retry_test_modes[0]
    var max_iters = retry_max_iters[0]
    var tol = retry_tols[0]
    var primary_broyden_count = retry_broyden_counts[0]
    var primary_line_search = retry_line_search_options[0]
    var primary_krylov_max_dim = default_krylov_max_dim(retry_krylov_max_dims[0])
    var chain_has_weighted_newton = False
    for tag in retry_algorithm_tags:
        if is_weighted_newton(tag):
            chain_has_weighted_newton = True
            break
    var chain_has_modified_newton_initial = False
    for i in range(retry_attempt_count):
        if (
            retry_algorithm_modes[i] == NonlinearAlgorithmMode.ModifiedNewtonInitial
            or retry_acceleration_options[i].uses_initial()
        ):
            chain_has_modified_newton_initial = True
            break
    var use_penalty = analysis.constraints == "Penalty"
    var has_transformation_mpc = base_has_transformation_mpc and not use_penalty
    ref joint_arms = shell_cache.continuum.joint2d_arms
    var use_joint_constraint = (
        len(joint_arms) > 0 and analysis.constraints_tag == ConstraintHandlerTag.Transformation
    )
    var joint_step = Joint2DStep()
    var mpc_coeff_pool = base_mpc_coeff_pool.copy()
    var penalty = PenaltyConstraints()
    var penalty_free: List[Int] = []
    var penalty_free_index: List[Int] = []
    if use_penalty:
        if analysis.penalty_sp <= 0.0 or analysis.penalty_mp <= 0.0:
            abort("Penalty coefficients must be positive")
        if (
            analysis.integrator_tag != IntegratorTypeTag.LoadControl
            and analysis.integrator_tag != IntegratorTypeTag.Unknown
        ):
            abort("static Penalty requires LoadControl")
        penalty_free_index.resize(total_dofs, -1)
        for node in range(node_count):
            for dof in range(1, typed_nodes[node].ndf + 1):
                var index = node_dof_index(node, dof, ndf)
                penalty_free_index[index] = len(penalty_free)
                penalty_free.append(index)
    ref free = penalty_free if use_penalty else base_free
    ref free_index = penalty_free_index if use_penalty else base_free_index
    var free_count = len(free)
    var F_const_free: List[Float64] = []
    F_const_free.resize(free_count, 0.0)
    var F_pattern_free: List[Float64] = []
    F_pattern_free.resize(free_count, 0.0)
    for i in range(free_count):
        F_const_free[i] = F_const[free[i]]
        F_pattern_free[i] = F_pattern[free[i]]

    var F_int: List[Float64] = []
    F_int.resize(total_dofs, 0.0)

    var integrator_tag = analysis.integrator_tag
    if integrator_tag == IntegratorTypeTag.Unknown:
        integrator_tag = IntegratorTypeTag.LoadControl
    var use_banded_loadcontrol = (
        analysis.system_tag == AnalysisSystemTag.BandGeneral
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
    var native_direct_backend_available = (
        not use_penalty
        and not has_transformation_mpc
        and not use_banded_loadcontrol
        and (
            analysis.system_tag == AnalysisSystemTag.FullGeneral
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
    if needs_sparse_global_matrix:
        var no_mass: List[Float64] = []
        var penalty_offsets: List[Int] = []
        var penalty_pool: List[Int] = []
        if use_penalty and len(penalty_mp_rows.dofs) > 0:
            penalty_offsets = elem_dof_offsets.copy()
            penalty_pool = elem_dof_pool.copy()
            penalty_mp_rows.append_pattern(penalty_offsets, penalty_pool)
        sparse_assembler = build_sparse_assembler(
            penalty_offsets if len(penalty_offsets) > 0 else elem_dof_offsets,
            penalty_pool if len(penalty_pool) > 0 else elem_dof_pool,
            free_index,
            free_count,
            has_transformation_mpc,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            no_mass,
            no_mass,
            sparse_pattern,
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
    var elem_free_pool_native: List[Int] = []
    if native_direct_backend_available:
        elem_free_pool_native = build_elem_free_pool(elem_dof_pool, free_index)
    var lu_rhs: List[Float64] = []
    var u_f: List[Float64] = []
    if not use_banded_loadcontrol:
        initialize_structure(backend, analysis, free_count)
        if needs_sparse_global_matrix:
            initialize_symbolic_from_pattern(backend, sparse_pattern)
        else:
            initialize_symbolic_from_element_dof_map(
                backend, elem_dof_offsets, elem_dof_pool, free_index
            )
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
        var initial_element_load_state = build_active_element_load_state(
            const_element_loads,
            pattern_element_loads,
            0.0,
            typed_elements,
            elem_id_to_index,
            ndm,
            ndf,
        )
        if do_profile:
            var t_reset_start = Int(perf_counter_ns())
            _append_event(
                events,
                events_need_comma,
                "O",
                PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                (t_reset_start - t0) // 1000,
            )
        reset_force_beam_column2d_scratch(force_beam_column2d_scratch)
        reset_frame3d_assembly_scratch(force_beam_column3d_scratch)
        if do_profile:
            var t_reset_end = Int(perf_counter_ns())
            _append_event(
                events,
                events_need_comma,
                "C",
                PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                (t_reset_end - t0) // 1000,
            )
        assemble_global_stiffness_and_internal_native_soa(
            typed_nodes,
            typed_elements,
            node_x,
            node_y,
            node_z,
            elem_dof_offsets,
            elem_dof_pool,
            elem_dof_offsets,
            elem_free_pool_sparse,
            elem_node_offsets,
            elem_node_pool,
            elem_primary_material_ids,
            elem_type_tags,
            elem_geom_tags,
            elem_section_ids,
            elem_integration_tags,
            elem_num_int_pts,
            elem_area,
            elem_thickness,
            frame2d_elem_indices,
            frame3d_elem_indices,
            truss_elem_indices,
            zero_length_elem_indices,
            two_node_link_elem_indices,
            zero_length_section_elem_indices,
            quad_elem_indices,
            shell_elem_indices,
            initial_element_load_state.element_loads,
            initial_element_load_state.elem_load_offsets,
            initial_element_load_state.elem_load_pool,
            1.0,
            typed_sections_by_id,
            typed_materials_by_id,
            id_to_index,
            node_count,
            ndf,
            ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            fiber_section_defs,
            fiber_section_cells,
            fiber_section_index_by_id,
            fiber_section3d_defs,
            fiber_section3d_cells,
            fiber_section3d_index_by_id,
            layered_shell_section_defs,
            shell_cache,
            force_beam_column2d_scratch,
            force_beam_column3d_scratch,
            asm_dof_map6,
            asm_dof_map12,
            asm_u_elem6,
            sparse_assembler,
            F_int,
            do_profile,
            t0,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            frame_assemble_fiber,
            runtime_metrics,
            initial_wall_tangent=True,
            initial_element_tangent=True,
            domain_time=analysis.start_time,
        )
        if not use_banded_loadcontrol:
            copy_values(K_init_values, sparse_assembler.values)
            for slot in range(len(penalty.stiffness)):
                K_init_values[slot] += penalty.stiffness[slot]
        if do_profile:
            var t_revert_start = Int(perf_counter_ns())
            var revert_start_us = (t_revert_start - t0) // 1000
            _append_event(
                events,
                events_need_comma,
                "O",
                frame_uniaxial_revert_all,
                revert_start_us,
            )
        _uniaxial_revert_trial_active_states(uniaxial_states, elem_uniaxial_state_ids)
        shell_cache.revert_trial()
        force_beam_column3d_scratch.revert_corotational()
        fiber_section2d_revert_trial_runtime_all(fiber_section_defs)
        fiber_section3d_revert_trial_runtime_all(fiber_section3d_defs)
        if do_profile:
            var t_revert_end = Int(perf_counter_ns())
            var revert_end_us = (t_revert_end - t0) // 1000
            _append_event(
                events,
                events_need_comma,
                "C",
                frame_uniaxial_revert_all,
                revert_end_us,
            )
    var F_f: List[Float64] = []
    F_f.resize(free_count, 0.0)
    var envelope_files: List[String] = []
    var envelope_min: List[List[Float64]] = []
    var envelope_max: List[List[Float64]] = []
    var envelope_abs: List[List[Float64]] = []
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
    var next_recorder_time: List[Float64] = []
    next_recorder_time.resize(len(recorders), 0.0)
    var active_element_load_state = build_active_element_load_state(
        const_element_loads, pattern_element_loads, 0.0, typed_elements, elem_id_to_index, ndm, ndf
    )
    reset_force_beam_column2d_scratch(force_beam_column2d_scratch)
    reset_frame3d_assembly_scratch(force_beam_column3d_scratch)
    var has_pattern_element_loads = len(
        pattern_element_loads
    ) > 0 or has_plain_pattern_element_loads(additional_plain_loads)
    var reuse_loaded_beam_state = len(const_element_loads) > 0 or has_pattern_element_loads
    var F_step = List[Float64]()
    var mpc_force_work = List[Float64]()
    var u_base = List[Float64]()
    var force_basic_q_base = List[Float64]()
    var uniaxial_states_base = List[UniMaterialState]()
    var krylov_history = _KrylovHistory()
    var bfgs_history = BFGSHistory()
    var bfgs_aux: List[Float64] = []
    var krylov_normal_matrix_flat: List[Float64] = []
    var krylov_normal_rhs: List[Float64] = []
    var krylov_coeffs: List[Float64] = []
    var krylov_factor_work: List[Float64] = []
    var krylov_rhs_work: List[Float64] = []
    var krylov_base_direction: List[Float64] = []
    var record_updated_shell_reactions = (
        len(shell_cache.shell.nonlinear) > 0
        or shell_cache.shell.has_asd_concrete
        or shell_cache.shell.has_nonlinear_asd_drilling
    ) and _has_recorder_type(recorders, RecorderTypeTag.NodeReaction)
    var step_limit = steps
    var step = 0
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
        if do_profile:
            var t_step_start = Int(perf_counter_ns())
            var step_start_us = (t_step_start - t0) // 1000
            _append_event(events, events_need_comma, "O", frame_nonlinear_step, step_start_us)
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
        var scale = load_control_time
        if ts_index >= 0:
            scale = eval_time_series_input(
                time_series[ts_index], scale, time_series_values, time_series_times
            )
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
                len(prescribed_dofs) > 0,
            )
            if use_joint_constraint:
                joint_step.restore(joint_arms, u)
        _update_active_nodal_load(F_const, F_pattern, scale, F_step)
        if len(additional_plain_loads) > 0:
            add_plain_pattern_nodal_loads(
                additional_plain_loads,
                load_control_time,
                time_series,
                time_series_values,
                time_series_times,
                F_step,
            )
        if has_pattern_element_loads:
            active_element_load_state = build_active_element_load_state(
                const_element_loads,
                pattern_element_loads,
                scale,
                typed_elements,
                elem_id_to_index,
                ndm,
                ndf,
                additional_plain_loads,
                load_control_time,
                time_series,
                time_series_values,
                time_series_times,
            )
        if use_joint_constraint:
            var collapsed = _collapse_vector_by_mpc(
                F_step, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
            )
            for row in free:
                F_step[row] = collapsed[row]
        if do_profile:
            var t_reset_start = Int(perf_counter_ns())
            _append_event(
                events,
                events_need_comma,
                "O",
                PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                (t_reset_start - t0) // 1000,
            )
        if has_pattern_element_loads:
            invalidate_force_beam_column2d_load_cache(force_beam_column2d_scratch)
            invalidate_frame3d_assembly_load_cache(force_beam_column3d_scratch)
        if do_profile:
            var t_reset_end = Int(perf_counter_ns())
            _append_event(
                events,
                events_need_comma,
                "C",
                PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                (t_reset_end - t0) // 1000,
            )
        if retry_attempt_count > 1 or session.enabled:
            _copy_nonlinear_vector(u_base, u)
            _copy_nonlinear_vector(force_basic_q_base, force_basic_q)
            _copy_uniaxial_states(uniaxial_states_base, uniaxial_states)
        var converged = False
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
            F_int_reaction.clear()
            if attempt > 0:
                for i in range(total_dofs):
                    u[i] = u_base[i]
                _copy_nonlinear_vector(force_basic_q, force_basic_q_base)
                _copy_uniaxial_states(uniaxial_states, uniaxial_states_base)
                shell_cache.revert_trial()
                force_beam_column3d_scratch.revert_corotational()
                fiber_section2d_revert_trial_runtime_all(fiber_section_defs)
                fiber_section3d_revert_trial_runtime_all(fiber_section3d_defs)
                attempt_algorithm_tag = retry_algorithm_tags[attempt]
                attempt_algorithm_mode = retry_algorithm_modes[attempt]
                attempt_line_search = retry_line_search_options[attempt]
                attempt_test_mode = retry_test_modes[attempt]
                attempt_max_iters = retry_max_iters[attempt]
                attempt_tol = retry_tols[attempt]
                attempt_broyden_count = retry_broyden_counts[attempt]
                attempt_krylov_max_dim = default_krylov_max_dim(retry_krylov_max_dims[attempt])

            var test_options = retry_test_optionss[attempt]
            var test_state = ConvergenceTestState()
            var tangent_initialized = False
            var tangent_factored = False
            var broyden_history_s: List[List[Float64]] = []
            var broyden_history_z: List[List[Float64]] = []
            var broyden_prev_residual: List[Float64] = []
            var has_broyden_prev_residual = False
            krylov_history.reset()
            var accelerated = is_accelerated_newton(attempt_algorithm_tag)
            var acceleration_options = retry_acceleration_options[attempt]
            var express = attempt_algorithm_tag == AnalysisAlgorithmTag.ExpressNewton
            var reuse_express_tangent = (
                express and acceleration_options.factor_once and express_tangent_formed[attempt]
            )
            if accelerated and acceleration_options.increment == NewtonTangent.NoTangent:
                abort(
                    "Newton acceleration -increment noTangent needs a static displacement predictor"
                )
            var secant_history = SecantHistory()
            var checks_residual = (
                not express and attempt_test_mode == NonlinearTestTypeTag.NormUnbalance
            )
            completed_updates = 0
            var broyden = attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden
            if attempt_algorithm_tag == AnalysisAlgorithmTag.BFGSSecant:
                abort("static BFGS -secant requires DisplacementControl")
            var bfgs = is_bfgs(attempt_algorithm_tag)
            var bfgs_count = bfgs_update_count(attempt_broyden_count) if bfgs else 0
            if bfgs:
                bfgs_history.reset_attempt()
            var broyden_count = _default_broyden_count(attempt_broyden_count)
            var max_updates = (
                acceleration_options.fixed_iterations if express else attempt_max_iters
                * (1 + bfgs_count) if bfgs else attempt_max_iters
                * (1 + broyden_count) if broyden else attempt_max_iters
            )
            if express:
                tangent_factored = reuse_express_tangent
                converged = max_updates == 0
            for iter_idx in range(max_updates + Int(checks_residual)):
                if runtime_metrics.enabled:
                    runtime_metrics.global_nonlinear_iterations += 1
                if do_profile:
                    var t_iter_start = Int(perf_counter_ns())
                    var iter_start_us = (t_iter_start - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "O",
                        frame_nonlinear_iter,
                        iter_start_us,
                    )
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
                            not tangent_initialized or len(broyden_history_z) == broyden_count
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
                if do_profile:
                    var t_asm_start = Int(perf_counter_ns())
                    var asm_start_us = (t_asm_start - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "O",
                        frame_assemble_stiffness,
                        asm_start_us,
                    )
                # LoadControl::newStep changes the load without updating elements.
                # EnergyIncr assembles the trial state after each correction.
                var reuse_trial_state = (
                    len(prescribed_dofs)
                    == 0 if iter_idx
                    == 0 else test_needs_updated_residual(attempt_test_mode)
                )
                if reuse_loaded_beam_state:
                    force_beam_column2d_scratch.reuse_trial_state = reuse_trial_state
                    # The condensed 3D gravity assembly evaluates the force state
                    # with its transformed displacements.
                    force_beam_column3d_scratch.set_reuse_trial_state(
                        reuse_trial_state and not has_transformation_mpc
                    )
                if iter_idx == 0:
                    # LoadControl::newStep applies the handler without a domain update.
                    shell_cache.set_cyclic_soil_trial_mode(False, True)
                if use_native_tangent_assembly:
                    assemble_global_stiffness_and_internal_native_soa(
                        typed_nodes,
                        typed_elements,
                        node_x,
                        node_y,
                        node_z,
                        elem_dof_offsets,
                        elem_dof_pool,
                        elem_dof_offsets,
                        elem_free_pool_native,
                        elem_node_offsets,
                        elem_node_pool,
                        elem_primary_material_ids,
                        elem_type_tags,
                        elem_geom_tags,
                        elem_section_ids,
                        elem_integration_tags,
                        elem_num_int_pts,
                        elem_area,
                        elem_thickness,
                        frame2d_elem_indices,
                        frame3d_elem_indices,
                        truss_elem_indices,
                        zero_length_elem_indices,
                        two_node_link_elem_indices,
                        zero_length_section_elem_indices,
                        quad_elem_indices,
                        shell_elem_indices,
                        active_element_load_state.element_loads,
                        active_element_load_state.elem_load_offsets,
                        active_element_load_state.elem_load_pool,
                        1.0,
                        typed_sections_by_id,
                        typed_materials_by_id,
                        id_to_index,
                        node_count,
                        ndf,
                        ndm,
                        u,
                        uniaxial_defs,
                        uniaxial_state_defs,
                        uniaxial_states,
                        elem_uniaxial_offsets,
                        elem_uniaxial_counts,
                        elem_uniaxial_state_ids,
                        force_basic_offsets,
                        force_basic_counts,
                        force_basic_q,
                        fiber_section_defs,
                        fiber_section_cells,
                        fiber_section_index_by_id,
                        fiber_section3d_defs,
                        fiber_section3d_cells,
                        fiber_section3d_index_by_id,
                        layered_shell_section_defs,
                        shell_cache,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        asm_dof_map6,
                        asm_dof_map12,
                        asm_u_elem6,
                        backend,
                        F_int,
                        do_profile,
                        t0,
                        events,
                        events_need_comma,
                        frame_assemble_uniaxial,
                        frame_assemble_fiber,
                        runtime_metrics,
                        material_domain_step=load_control_time - committed_time,
                        domain_time=load_control_time,
                    )
                elif use_native_internal_force_only:
                    F_int = assemble_internal_forces_typed_soa(
                        typed_nodes,
                        typed_elements,
                        node_x,
                        node_y,
                        node_z,
                        elem_dof_offsets,
                        elem_dof_pool,
                        elem_node_offsets,
                        elem_node_pool,
                        elem_primary_material_ids,
                        elem_type_tags,
                        elem_geom_tags,
                        elem_section_ids,
                        elem_integration_tags,
                        elem_num_int_pts,
                        elem_area,
                        elem_thickness,
                        frame2d_elem_indices,
                        frame3d_elem_indices,
                        truss_elem_indices,
                        zero_length_elem_indices,
                        two_node_link_elem_indices,
                        zero_length_section_elem_indices,
                        quad_elem_indices,
                        shell_elem_indices,
                        active_element_load_state.element_loads,
                        active_element_load_state.elem_load_offsets,
                        active_element_load_state.elem_load_pool,
                        1.0,
                        typed_sections_by_id,
                        typed_materials_by_id,
                        id_to_index,
                        node_count,
                        ndf,
                        ndm,
                        u,
                        uniaxial_defs,
                        uniaxial_state_defs,
                        uniaxial_states,
                        elem_uniaxial_offsets,
                        elem_uniaxial_counts,
                        elem_uniaxial_state_ids,
                        force_basic_offsets,
                        force_basic_counts,
                        force_basic_q,
                        fiber_section_defs,
                        fiber_section_cells,
                        fiber_section_index_by_id,
                        fiber_section3d_defs,
                        fiber_section3d_cells,
                        fiber_section3d_index_by_id,
                        layered_shell_section_defs,
                        shell_cache,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        material_domain_step=load_control_time - committed_time,
                        domain_time=load_control_time,
                    )
                else:
                    assemble_global_stiffness_and_internal_native_soa(
                        typed_nodes,
                        typed_elements,
                        node_x,
                        node_y,
                        node_z,
                        elem_dof_offsets,
                        elem_dof_pool,
                        elem_dof_offsets,
                        elem_free_pool_sparse,
                        elem_node_offsets,
                        elem_node_pool,
                        elem_primary_material_ids,
                        elem_type_tags,
                        elem_geom_tags,
                        elem_section_ids,
                        elem_integration_tags,
                        elem_num_int_pts,
                        elem_area,
                        elem_thickness,
                        frame2d_elem_indices,
                        frame3d_elem_indices,
                        truss_elem_indices,
                        zero_length_elem_indices,
                        two_node_link_elem_indices,
                        zero_length_section_elem_indices,
                        quad_elem_indices,
                        shell_elem_indices,
                        active_element_load_state.element_loads,
                        active_element_load_state.elem_load_offsets,
                        active_element_load_state.elem_load_pool,
                        1.0,
                        typed_sections_by_id,
                        typed_materials_by_id,
                        id_to_index,
                        node_count,
                        ndf,
                        ndm,
                        u,
                        uniaxial_defs,
                        uniaxial_state_defs,
                        uniaxial_states,
                        elem_uniaxial_offsets,
                        elem_uniaxial_counts,
                        elem_uniaxial_state_ids,
                        force_basic_offsets,
                        force_basic_counts,
                        force_basic_q,
                        fiber_section_defs,
                        fiber_section_cells,
                        fiber_section_index_by_id,
                        fiber_section3d_defs,
                        fiber_section3d_cells,
                        fiber_section3d_index_by_id,
                        layered_shell_section_defs,
                        shell_cache,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        asm_dof_map6,
                        asm_dof_map12,
                        asm_u_elem6,
                        sparse_assembler,
                        F_int,
                        do_profile,
                        t0,
                        events,
                        events_need_comma,
                        frame_assemble_uniaxial,
                        frame_assemble_fiber,
                        runtime_metrics,
                        material_domain_step=load_control_time - committed_time,
                        domain_time=load_control_time,
                    )
                    if has_transformation_mpc:
                        _collapse_vector_by_mpc_reusing(
                            F_int,
                            mpc_row_offsets,
                            mpc_dof_pool,
                            mpc_coeff_pool,
                            mpc_force_work,
                        )
                if iter_idx == 0:
                    shell_cache.set_cyclic_soil_trial_mode(False, False)
                if reuse_loaded_beam_state:
                    force_beam_column2d_scratch.reuse_trial_state = False
                    force_beam_column3d_scratch.set_reuse_trial_state(False)
                if (
                    bearing_update_failed(bearing_state_ids, uniaxial_states)
                    or shell_cache.asd_update_failed()
                ):
                    break
                if use_penalty and refresh_tangent:
                    for slot in range(len(penalty.stiffness)):
                        sparse_assembler.values[slot] += penalty.stiffness[slot]
                if do_profile:
                    var t_asm_end = Int(perf_counter_ns())
                    var asm_end_us = (t_asm_end - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "C",
                        frame_assemble_stiffness,
                        asm_end_us,
                    )
                if do_profile:
                    var t_kff_start = Int(perf_counter_ns())
                    var kff_start_us = (t_kff_start - t0) // 1000
                    _append_event(events, events_need_comma, "O", frame_kff_extract, kff_start_us)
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
                            tangent_initialized = True
                            tangent_factored = False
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
                if do_profile:
                    var t_kff_end = Int(perf_counter_ns())
                    var kff_end_us = (t_kff_end - t0) // 1000
                    _append_event(events, events_need_comma, "C", frame_kff_extract, kff_end_us)

                if attempt_test_mode == NonlinearTestTypeTag.RelativeNormUnbalance:
                    if iter_idx == 0:
                        test_state.denominator = test_options.norm(F_f, free_count)
                    elif bfgs and bfgs_history.updates == 0:
                        bfgs_history.local_test.denominator = test_options.norm(F_f, free_count)
                if (
                    checks_residual
                    and iter_idx > 0
                    and not bfgs
                    and (not broyden or len(broyden_history_z) > 0)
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
                        if do_profile:
                            var t_iter_end = Int(perf_counter_ns())
                            var iter_end_us = (t_iter_end - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "C",
                                frame_nonlinear_iter,
                                iter_end_us,
                            )
                        step_converged_iters = max(1, iter_idx)
                        break

                if do_profile:
                    var t_solve_nl_start = Int(perf_counter_ns())
                    var solve_nl_start_us = (t_solve_nl_start - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "O",
                        frame_solve_nonlinear,
                        solve_nl_start_us,
                    )
                if use_banded_loadcontrol:
                    var width = bw_nl * 2 + 1
                    for i in range(free_count):
                        banded_rhs[i] = F_f[i]
                        for j in range(width):
                            K_ff_banded_step[i][j] = K_ff_banded[i][j]
                    if runtime_metrics.enabled:
                        runtime_metrics.tangent_factorizations += 1
                    u_f = banded_gaussian_elimination(K_ff_banded_step, bw_nl, banded_rhs)
                else:
                    var direct_newton_solve = (
                        attempt_algorithm_mode == NonlinearAlgorithmMode.Newton
                        and not bfgs
                        and attempt_algorithm_tag != AnalysisAlgorithmTag.Broyden
                        and attempt_algorithm_tag != AnalysisAlgorithmTag.KrylovNewton
                        and not accelerated
                        and not express
                    )
                    var force_refactor = direct_newton_solve or not tangent_factored
                    if use_native_direct_solve:
                        _ = refactor_loaded_if_needed(
                            backend, refresh_tangent, runtime_metrics, force_refactor
                        )
                    else:
                        _ = refactor_from_pattern_if_needed(
                            backend,
                            sparse_pattern,
                            K_ff_values,
                            refresh_tangent,
                            runtime_metrics,
                            force_refactor,
                        )
                    tangent_factored = True
                    for i in range(free_count):
                        lu_rhs[i] = F_f[i]
                    solve(backend, lu_rhs, u_f)
                if attempt_algorithm_tag == AnalysisAlgorithmTag.SecantNewton:
                    secant_history.accelerate(acceleration_options, u_f, F_f, free_count)
                if attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                    _copy_nonlinear_vector(krylov_base_direction, u_f, free_count)
                    _ = krylov_apply_acceleration(
                        u_f,
                        krylov_history.updates,
                        krylov_history.directions,
                        free_count,
                        krylov_normal_matrix_flat,
                        krylov_normal_rhs,
                        krylov_coeffs,
                        krylov_factor_work,
                        krylov_rhs_work,
                    )
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    if refresh_tangent:
                        broyden_history_s = []
                        broyden_history_z = []
                        broyden_prev_residual = []
                        has_broyden_prev_residual = False
                    elif has_broyden_prev_residual and len(broyden_history_s) > len(
                        broyden_history_z
                    ):
                        var delta_residual: List[Float64] = []
                        delta_residual.resize(free_count, 0.0)
                        for i in range(free_count):
                            delta_residual[i] = F_f[i] - broyden_prev_residual[i]
                        var current_z: List[Float64]
                        if use_banded_loadcontrol:
                            var width = bw_nl * 2 + 1
                            for i in range(free_count):
                                banded_rhs[i] = delta_residual[i]
                                for j in range(width):
                                    K_ff_banded_step[i][j] = K_ff_banded[i][j]
                            if runtime_metrics.enabled:
                                runtime_metrics.tangent_factorizations += 1
                            current_z = banded_gaussian_elimination(
                                K_ff_banded_step, bw_nl, banded_rhs
                            )
                        else:
                            for i in range(free_count):
                                lu_rhs[i] = delta_residual[i]
                            current_z = List[Float64](capacity=free_count)
                            solve(backend, lu_rhs, current_z)
                        _broyden_update_direction(
                            u_f,
                            broyden_history_s,
                            broyden_history_z,
                            current_z,
                            len(broyden_history_z),
                        )
                        broyden_history_z.append(current_z^)
                elif bfgs:
                    if refresh_tangent:
                        bfgs_history.begin_cycle()
                    else:
                        bfgs_history.form_residual_difference(F_f, free_count)
                        if use_banded_loadcontrol:
                            var width = bw_nl * 2 + 1
                            for i in range(free_count):
                                banded_rhs[i] = bfgs_history.residual_difference[i]
                                for j in range(width):
                                    K_ff_banded_step[i][j] = K_ff_banded[i][j]
                            if runtime_metrics.enabled:
                                runtime_metrics.tangent_factorizations += 1
                            bfgs_aux = banded_gaussian_elimination(
                                K_ff_banded_step, bw_nl, banded_rhs
                            )
                        else:
                            solve(backend, bfgs_history.residual_difference, bfgs_aux)
                        bfgs_history.update(u_f, F_f, bfgs_aux, free_count)
                    bfgs_history.record(u_f, F_f, free_count)
                if do_profile:
                    var t_solve_nl_end = Int(perf_counter_ns())
                    var solve_nl_end_us = (t_solve_nl_end - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "C",
                        frame_solve_nonlinear,
                        solve_nl_end_us,
                    )
                for i in range(free_count):
                    var idx = free[i]
                    var du = u_f[i]
                    var value = u[idx] + du
                    u[idx] = value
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
                        len(prescribed_dofs) > 0,
                    )
                    if use_joint_constraint:
                        joint_step.restore(joint_arms, u)
                var line_search = attempt_algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch
                var check_updated_residual = test_needs_updated_residual(attempt_test_mode)
                var check_bfgs_residual = bfgs and checks_residual and not refresh_tangent
                F_int_reaction.clear()
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    broyden_prev_residual = _copy_vector(F_f, free_count)
                    has_broyden_prev_residual = True
                if line_search or check_updated_residual or check_bfgs_residual:
                    var s0 = -dot_float64_contiguous(u_f, F_f, free_count)
                    F_int_reaction = _static_load_control_residual(
                        typed_nodes,
                        typed_elements,
                        node_x,
                        node_y,
                        node_z,
                        elem_dof_offsets,
                        elem_dof_pool,
                        elem_node_offsets,
                        elem_node_pool,
                        elem_primary_material_ids,
                        elem_type_tags,
                        elem_geom_tags,
                        elem_section_ids,
                        elem_integration_tags,
                        elem_num_int_pts,
                        elem_area,
                        elem_thickness,
                        frame2d_elem_indices,
                        frame3d_elem_indices,
                        truss_elem_indices,
                        zero_length_elem_indices,
                        two_node_link_elem_indices,
                        zero_length_section_elem_indices,
                        quad_elem_indices,
                        shell_elem_indices,
                        active_element_load_state.element_loads,
                        active_element_load_state.elem_load_offsets,
                        active_element_load_state.elem_load_pool,
                        typed_sections_by_id,
                        typed_materials_by_id,
                        id_to_index,
                        node_count,
                        ndf,
                        ndm,
                        u,
                        uniaxial_defs,
                        uniaxial_state_defs,
                        uniaxial_states,
                        elem_uniaxial_offsets,
                        elem_uniaxial_counts,
                        elem_uniaxial_state_ids,
                        force_basic_offsets,
                        force_basic_counts,
                        force_basic_q,
                        fiber_section_defs,
                        fiber_section_cells,
                        fiber_section_index_by_id,
                        fiber_section3d_defs,
                        fiber_section3d_cells,
                        fiber_section3d_index_by_id,
                        layered_shell_section_defs,
                        shell_cache,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        F_step,
                        free,
                        free_count,
                        has_transformation_mpc,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        F_f,
                        domain_step=load_control_time - committed_time,
                        domain_time=load_control_time,
                    )
                    if use_penalty:
                        penalty.subtract_force(u, F_f, free)
                    if (
                        bearing_update_failed(bearing_state_ids, uniaxial_states)
                        or shell_cache.asd_update_failed()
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
                                len(prescribed_dofs) > 0,
                            )
                            if use_joint_constraint:
                                joint_step.restore(joint_arms, u)
                        F_int_reaction = _static_load_control_residual(
                            typed_nodes,
                            typed_elements,
                            node_x,
                            node_y,
                            node_z,
                            elem_dof_offsets,
                            elem_dof_pool,
                            elem_node_offsets,
                            elem_node_pool,
                            elem_primary_material_ids,
                            elem_type_tags,
                            elem_geom_tags,
                            elem_section_ids,
                            elem_integration_tags,
                            elem_num_int_pts,
                            elem_area,
                            elem_thickness,
                            frame2d_elem_indices,
                            frame3d_elem_indices,
                            truss_elem_indices,
                            zero_length_elem_indices,
                            two_node_link_elem_indices,
                            zero_length_section_elem_indices,
                            quad_elem_indices,
                            shell_elem_indices,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            typed_sections_by_id,
                            typed_materials_by_id,
                            id_to_index,
                            node_count,
                            ndf,
                            ndm,
                            u,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            fiber_section_defs,
                            fiber_section_cells,
                            fiber_section_index_by_id,
                            fiber_section3d_defs,
                            fiber_section3d_cells,
                            fiber_section3d_index_by_id,
                            layered_shell_section_defs,
                            shell_cache,
                            force_beam_column2d_scratch,
                            force_beam_column3d_scratch,
                            F_step,
                            free,
                            free_count,
                            has_transformation_mpc,
                            mpc_row_offsets,
                            mpc_dof_pool,
                            mpc_coeff_pool,
                            F_f,
                            domain_step=load_control_time - committed_time,
                            domain_time=load_control_time,
                        )
                        if (
                            bearing_update_failed(bearing_state_ids, uniaxial_states)
                            or shell_cache.asd_update_failed()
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
                    or shell_cache.asd_update_failed()
                ):
                    break
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    broyden_history_s.append(_copy_vector(u_f, free_count))
                elif attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                    krylov_history.push(krylov_base_direction, u_f, free_count)
                completed_updates += 1
                ref test_correction = (
                    krylov_base_direction if attempt_algorithm_tag
                    == AnalysisAlgorithmTag.KrylovNewton else u_f
                )
                if do_profile:
                    var t_iter_end = Int(perf_counter_ns())
                    var iter_end_us = (t_iter_end - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "C",
                        frame_nonlinear_iter,
                        iter_end_us,
                    )
                if express:
                    if completed_updates == max_updates:
                        step_converged_iters = completed_updates
                        converged = True
                        break
                elif bfgs:
                    if not refresh_tangent:
                        var result = bfgs_history.test(
                            attempt_test_mode,
                            test_options,
                            u_f,
                            F_f,
                            free_count,
                            attempt_tol,
                            bfgs_count,
                            attempt_max_iters,
                        )
                        if result != -1:
                            converged = result > 0
                            step_converged_iters = completed_updates
                            break
                elif not checks_residual and (not broyden or not refresh_tangent):
                    var result = test_state.evaluate(
                        attempt_test_mode,
                        test_options,
                        test_correction,
                        F_f,
                        free_count,
                        iter_idx + 1,
                        attempt_max_iters,
                        attempt_tol,
                    )
                    if result != -1:
                        step_converged_iters = iter_idx + 1
                        converged = result > 0
                        break
            if converged:
                break
        if do_profile:
            var t_step_end = Int(perf_counter_ns())
            var step_end_us = (t_step_end - t0) // 1000
            _append_event(events, events_need_comma, "C", frame_nonlinear_step, step_end_us)
        # Reaction recorders read the updated shell geometry, drilling state, and ASDConcrete3D stress.
        var evaluations = 2 if record_updated_shell_reactions else 1
        for evaluation in range(evaluations if converged else 0):
            if len(F_int_reaction) == 0 or evaluation > 0:
                F_int_reaction = assemble_internal_forces_typed_soa(
                    typed_nodes,
                    typed_elements,
                    node_x,
                    node_y,
                    node_z,
                    elem_dof_offsets,
                    elem_dof_pool,
                    elem_node_offsets,
                    elem_node_pool,
                    elem_primary_material_ids,
                    elem_type_tags,
                    elem_geom_tags,
                    elem_section_ids,
                    elem_integration_tags,
                    elem_num_int_pts,
                    elem_area,
                    elem_thickness,
                    frame2d_elem_indices,
                    frame3d_elem_indices,
                    truss_elem_indices,
                    zero_length_elem_indices,
                    two_node_link_elem_indices,
                    zero_length_section_elem_indices,
                    quad_elem_indices,
                    shell_elem_indices,
                    active_element_load_state.element_loads,
                    active_element_load_state.elem_load_offsets,
                    active_element_load_state.elem_load_pool,
                    1.0,
                    typed_sections_by_id,
                    typed_materials_by_id,
                    id_to_index,
                    node_count,
                    ndf,
                    ndm,
                    u,
                    uniaxial_defs,
                    uniaxial_state_defs,
                    uniaxial_states,
                    elem_uniaxial_offsets,
                    elem_uniaxial_counts,
                    elem_uniaxial_state_ids,
                    force_basic_offsets,
                    force_basic_counts,
                    force_basic_q,
                    fiber_section_defs,
                    fiber_section_cells,
                    fiber_section_index_by_id,
                    fiber_section3d_defs,
                    fiber_section3d_cells,
                    fiber_section3d_index_by_id,
                    layered_shell_section_defs,
                    shell_cache,
                    force_beam_column2d_scratch,
                    force_beam_column3d_scratch,
                    material_domain_step=load_control_time - committed_time,
                    domain_time=load_control_time,
                    update_bearing=evaluation == 0,
                )
            if evaluation > 0:
                break
            if (
                bearing_update_failed(bearing_state_ids, uniaxial_states)
                or shell_cache.asd_update_failed()
            ):
                converged = False
                break
            if do_profile:
                var t_commit_start = Int(perf_counter_ns())
                var commit_start_us = (t_commit_start - t0) // 1000
                _append_event(
                    events,
                    events_need_comma,
                    "O",
                    frame_uniaxial_commit_all,
                    commit_start_us,
                )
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
            _uniaxial_commit_active_states(uniaxial_states, elem_uniaxial_state_ids)
            shell_cache.commit_zero_length_contacts(u)
            shell_cache.commit()
            force_beam_column3d_scratch.commit_corotational()
            fiber_section2d_commit_runtime_all(fiber_section_defs)
            fiber_section3d_commit_runtime_all(fiber_section3d_defs)
            if do_profile:
                var t_commit_end = Int(perf_counter_ns())
                var commit_end_us = (t_commit_end - t0) // 1000
                _append_event(
                    events,
                    events_need_comma,
                    "C",
                    frame_uniaxial_commit_all,
                    commit_end_us,
                )
        if not converged:
            if session.enabled:
                _copy_nonlinear_vector(u, u_base)
                _copy_nonlinear_vector(force_basic_q, force_basic_q_base)
                _copy_uniaxial_states(uniaxial_states, uniaxial_states_base)
                shell_cache.revert_trial()
                force_beam_column3d_scratch.revert_corotational()
                fiber_section2d_revert_trial_runtime_all(fiber_section_defs)
                fiber_section3d_revert_trial_runtime_all(fiber_section3d_defs)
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
            abort("static_nonlinear did not converge")
        if adaptive_step:
            last_step_iters = max(step_converged_iters, completed_updates)
        _sync_force_beam_column2d_committed_basic_states(
            typed_nodes,
            typed_elements,
            ndf,
            u,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            force_beam_column2d_scratch.u_local,
        )
        if use_joint_constraint:
            project_joint2d_arms(joint_arms, u)
        var sfi_reactions_updated = False
        for r in range(len(recorders)):
            var rec = recorders[r]
            if rec.delta_t > 0.0:
                if load_control_time - next_recorder_time[r] < -rec.delta_t * 1.0e-5:
                    continue
                next_recorder_time[r] = load_control_time + rec.delta_t
            if rec.type_tag == RecorderTypeTag.ElementMaterialStressStrain:
                _append_material_recorder_rows(
                    static_output_files,
                    static_output_buffers,
                    rec,
                    recorder_elements_pool,
                    elem_id_to_index,
                    elem_uniaxial_offsets,
                    elem_uniaxial_counts,
                    elem_uniaxial_state_ids,
                    uniaxial_states,
                )
                continue
            if rec.type_tag == RecorderTypeTag.SessionTime:
                _append_recorder_row(
                    static_output_files, static_output_buffers, rec.output, [load_control_time]
                )
                continue
            if (
                rec.type_tag == RecorderTypeTag.NodeDisplacement
                or rec.type_tag == RecorderTypeTag.NodeVelocity
                or rec.type_tag == RecorderTypeTag.NodeAcceleration
                or rec.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement
                or rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration
            ):
                var series_term = 0.0
                if rec.time_series_tag >= 0:
                    var recorder_ts = find_time_series_input(time_series, rec.time_series_tag)
                    if recorder_ts < 0:
                        abort("recorder time series not found")
                    series_term = eval_time_series_input(
                        time_series[recorder_ts],
                        load_control_time,
                        time_series_values,
                        time_series_times,
                    )
                for nidx in range(rec.node_count):
                    var node_id = recorder_nodes_pool[rec.node_offset + nidx]
                    var i = id_to_index[node_id]
                    var values: List[Float64] = []
                    values.resize(rec.dof_count, 0.0)
                    for j in range(rec.dof_count):
                        var dof = recorder_dofs_pool[rec.dof_offset + j]
                        require_dof_in_range(dof, ndf, "recorder")
                        var value = series_term
                        if (
                            rec.type_tag == RecorderTypeTag.NodeDisplacement
                            or rec.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement
                        ):
                            value += u[node_dof_index(i, dof, ndf)]
                        values[j] = value
                    var filename = rec.output + "_node" + String(node_id) + ".out"
                    if (
                        rec.type_tag != RecorderTypeTag.EnvelopeNodeDisplacement
                        and rec.type_tag != RecorderTypeTag.EnvelopeNodeAcceleration
                    ):
                        _append_recorder_row(
                            static_output_files,
                            static_output_buffers,
                            filename,
                            values,
                        )
                    else:
                        _update_envelope(
                            filename,
                            values,
                            envelope_files,
                            envelope_min,
                            envelope_max,
                            envelope_abs,
                        )
            elif (
                rec.type_tag == RecorderTypeTag.QuadStress
                or rec.type_tag == RecorderTypeTag.QuadStrain
                or rec.type_tag == RecorderTypeTag.QuadState
                or rec.type_tag == RecorderTypeTag.SfiWallResponse
                or rec.type_tag == RecorderTypeTag.ContinuumResponse
                or rec.type_tag == RecorderTypeTag.ASDResponse
            ):
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var e = elem_id_to_index[elem_id]
                    var values = _solid_response_for_recorder(
                        e,
                        typed_elements[e],
                        rec,
                        elem_dof_offsets[e],
                        elem_dof_pool,
                        u,
                        shell_cache,
                        typed_nodes,
                        typed_sections_by_id,
                        layered_shell_section_defs,
                        uniaxial_defs,
                        uniaxial_states,
                        elem_uniaxial_offsets,
                        elem_uniaxial_state_ids,
                    )
                    _append_recorder_row(
                        static_output_files,
                        static_output_buffers,
                        rec.output + "_ele" + String(elem_id) + ".out",
                        values,
                    )
            elif (
                rec.type_tag == RecorderTypeTag.ContactSecondaryForce
                or rec.type_tag == RecorderTypeTag.ContactFrictionForce
                or rec.type_tag == RecorderTypeTag.ContactScalarForce
                or rec.type_tag == RecorderTypeTag.ContactPrimaryForce
            ):
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var e = elem_id_to_index[elem_id]
                    if typed_elements[e].type_tag != ElementTypeTag.BeamContact2D:
                        abort("contact force recorder requires BeamContact2D")
                    ref contact = shell_cache.contacts[shell_cache.contact_index[e]]
                    var values: List[Float64]
                    if rec.type_tag == RecorderTypeTag.ContactSecondaryForce:
                        values = contact.secondary_force()
                    elif rec.type_tag == RecorderTypeTag.ContactFrictionForce:
                        values = contact.friction_force()
                    elif rec.type_tag == RecorderTypeTag.ContactScalarForce:
                        values = contact.contact_force()
                    else:
                        values = contact.primary_force()
                    _append_recorder_row(
                        static_output_files,
                        static_output_buffers,
                        rec.output + "_ele" + String(elem_id) + ".out",
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.ElementForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var f_elem: List[Float64]
                    if elem.type_tag == ElementTypeTag.ForceBeamColumn2d and (
                        typed_sections_by_id[elem.section].type == "FiberSection2d"
                        or typed_sections_by_id[elem.section].hinge_radau.is_defined()
                    ):
                        f_elem = _force_beam_column2d_end_forces_from_basic_state(
                            elem_index,
                            elem,
                            typed_nodes,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                        )
                    else:
                        f_elem = _element_force_global_for_recorder(
                            elem_index,
                            elem,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            typed_nodes,
                            typed_sections_by_id,
                            fiber_section_defs,
                            fiber_section_cells,
                            fiber_section_index_by_id,
                            fiber_section3d_defs,
                            fiber_section3d_cells,
                            fiber_section3d_index_by_id,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            shell_cache,
                            layered_shell_section_defs,
                            force_beam_column3d_scratch,
                        )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _append_recorder_row(
                        static_output_files, static_output_buffers, filename, f_elem
                    )
            elif (
                rec.type_tag == RecorderTypeTag.ElementLocalForce
                or rec.type_tag == RecorderTypeTag.EnvelopeElementLocalForce
            ):
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var values: List[Float64]
                    if (
                        elem.type_tag == ElementTypeTag.ForceBeamColumn2d
                        and typed_sections_by_id[elem.section].type == "FiberSection2d"
                    ):
                        values = _force_beam_column2d_end_forces_from_basic_state(
                            elem_index,
                            elem,
                            typed_nodes,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            local_coordinates=True,
                        )
                    else:
                        values = _element_local_force_for_recorder(
                            elem_index,
                            elem,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            typed_nodes,
                            typed_sections_by_id,
                            fiber_section_defs,
                            fiber_section_cells,
                            fiber_section_index_by_id,
                            fiber_section3d_defs,
                            fiber_section3d_cells,
                            fiber_section3d_index_by_id,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            force_beam_column3d_scratch,
                            shell_cache,
                            rec.local_element_response,
                        )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    if rec.type_tag == RecorderTypeTag.ElementLocalForce:
                        _append_recorder_row(
                            static_output_files,
                            static_output_buffers,
                            filename,
                            values,
                        )
                    else:
                        _update_envelope(
                            filename,
                            values,
                            envelope_files,
                            envelope_min,
                            envelope_max,
                            envelope_abs,
                        )
            elif rec.type_tag == RecorderTypeTag.ElementBasicForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var values = _element_basic_force_for_recorder(
                        elem_index,
                        elem,
                        ndf,
                        u,
                        typed_nodes,
                        uniaxial_defs,
                        uniaxial_state_defs,
                        uniaxial_states,
                        elem_uniaxial_offsets,
                        elem_uniaxial_counts,
                        elem_uniaxial_state_ids,
                        rec.material_stress,
                    )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _append_recorder_row(
                        static_output_files,
                        static_output_buffers,
                        filename,
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.ElementDeformation:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var values = _element_deformation_for_recorder(
                        elem_index,
                        elem,
                        ndf,
                        u,
                        typed_nodes,
                        uniaxial_defs,
                        uniaxial_state_defs,
                        uniaxial_states,
                        elem_uniaxial_offsets,
                        elem_uniaxial_state_ids,
                    )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _append_recorder_row(
                        static_output_files,
                        static_output_buffers,
                        filename,
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.NodeReaction:
                if not sfi_reactions_updated and len(shell_cache.sfi_wall_indices) > 0:
                    _refresh_sfi_reactions(
                        shell_cache.sfi_wall_indices,
                        typed_elements,
                        elem_uniaxial_offsets,
                        elem_uniaxial_state_ids,
                        uniaxial_states,
                        F_int_reaction,
                        record_updated_shell_reactions,
                    )
                    sfi_reactions_updated = True
                for nidx in range(rec.node_count):
                    var node_id = recorder_nodes_pool[rec.node_offset + nidx]
                    var i = id_to_index[node_id]
                    var values: List[Float64] = []
                    values.resize(rec.dof_count, 0.0)
                    for j in range(rec.dof_count):
                        var dof = recorder_dofs_pool[rec.dof_offset + j]
                        require_dof_in_range(dof, ndf, "recorder")
                        var idx = node_dof_index(i, dof, ndf)
                        values[j] = F_int_reaction[idx] - F_step[idx]
                    var filename = rec.output + "_node" + String(node_id) + ".out"
                    _append_recorder_row(
                        static_output_files,
                        static_output_buffers,
                        filename,
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.Drift:
                var i_node = rec.i_node
                var j_node = rec.j_node
                var value = _drift_value(rec, typed_nodes, id_to_index, ndf, u)
                var filename = rec.output + "_i" + String(i_node) + "_j" + String(j_node) + ".out"
                _append_recorder_row(
                    static_output_files,
                    static_output_buffers,
                    filename,
                    [value],
                )
            elif rec.type_tag == RecorderTypeTag.EnvelopeElementForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var f_elem: List[Float64]
                    if elem.type_tag == ElementTypeTag.ForceBeamColumn2d and (
                        typed_sections_by_id[elem.section].type == "FiberSection2d"
                        or typed_sections_by_id[elem.section].hinge_radau.is_defined()
                    ):
                        f_elem = _force_beam_column2d_end_forces_from_basic_state(
                            elem_index,
                            elem,
                            typed_nodes,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                        )
                    else:
                        f_elem = _element_force_global_for_recorder(
                            elem_index,
                            elem,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            typed_nodes,
                            typed_sections_by_id,
                            fiber_section_defs,
                            fiber_section_cells,
                            fiber_section_index_by_id,
                            fiber_section3d_defs,
                            fiber_section3d_cells,
                            fiber_section3d_index_by_id,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            shell_cache,
                            layered_shell_section_defs,
                            force_beam_column3d_scratch,
                        )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _update_envelope(
                        filename,
                        f_elem,
                        envelope_files,
                        envelope_min,
                        envelope_max,
                        envelope_abs,
                    )
            elif (
                rec.type_tag == RecorderTypeTag.SectionForce
                or rec.type_tag == RecorderTypeTag.SectionDeformation
                or rec.type_tag == RecorderTypeTag.SectionFiberStressStrain
            ):
                var want_defo = rec.type_tag == RecorderTypeTag.SectionDeformation
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    for sidx in range(rec.section_count):
                        var sec_no = recorder_sections_pool[rec.section_offset + sidx]
                        var values: List[Float64]
                        if (
                            rec.fiber_material < 0
                            and elem.type_tag == ElementTypeTag.ForceBeamColumn2d
                            and (
                                typed_sections_by_id[elem.section].type == "FiberSection2d"
                                or typed_sections_by_id[elem.section].hinge_radau.is_defined()
                            )
                        ):
                            values = _force_beam_column2d_section_response_from_basic_state(
                                elem_index,
                                elem,
                                sec_no,
                                active_element_load_state.element_loads,
                                active_element_load_state.elem_load_offsets,
                                active_element_load_state.elem_load_pool,
                                1.0,
                                typed_nodes,
                                typed_sections_by_id,
                                fiber_section_defs,
                                fiber_section_index_by_id,
                                elem_uniaxial_offsets,
                                force_basic_offsets,
                                force_basic_counts,
                                force_basic_q,
                                want_defo,
                            )
                        else:
                            values = _section_response_for_recorder(
                                elem_index,
                                elem,
                                sec_no,
                                ndf,
                                u,
                                active_element_load_state.element_loads,
                                active_element_load_state.elem_load_offsets,
                                active_element_load_state.elem_load_pool,
                                1.0,
                                typed_nodes,
                                typed_sections_by_id,
                                fiber_section_defs,
                                fiber_section_cells,
                                fiber_section_index_by_id,
                                fiber_section3d_defs,
                                fiber_section3d_cells,
                                fiber_section3d_index_by_id,
                                uniaxial_defs,
                                uniaxial_states,
                                elem_uniaxial_offsets,
                                elem_uniaxial_counts,
                                elem_uniaxial_state_ids,
                                force_basic_offsets,
                                force_basic_counts,
                                force_basic_q,
                                want_defo,
                                shell_cache.coupled_sections,
                                rec.fiber_material,
                                rec.fiber_y,
                                rec.fiber_z,
                            )
                        var filename = (
                            rec.output + "_ele" + String(elem_id) + "_sec" + String(sec_no) + ".out"
                        )
                        _append_recorder_row(
                            static_output_files,
                            static_output_buffers,
                            filename,
                            values,
                        )
            elif rec.type_tag != RecorderTypeTag.ModalEigen:
                abort("unsupported recorder type")
        step += 1
        if session.enabled and step == step_limit:
            var more_steps = session.continue_steps(
                step,
                load_control_time,
                scale,
                u,
                committed_motion.velocity,
                committed_motion.acceleration,
                uniaxial_states,
                force_basic_q,
                fiber_section_defs,
                fiber_section3d_defs,
                shell_cache,
                force_beam_column3d_scratch,
                static_output_files,
                static_output_buffers,
                envelope_files,
                envelope_min,
                envelope_max,
                envelope_abs,
            )
            step_limit += more_steps
    clear(backend)
    _flush_envelope_outputs(
        envelope_files,
        envelope_min,
        envelope_max,
        envelope_abs,
        static_output_files,
        static_output_buffers,
    )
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
    analysis: AnalysisInput,
    mut steps: Int,
    ts_index: Int,
    time_series: List[TimeSeriesInput],
    analysis_integrator_targets_pool: List[Float64],
    analysis_solver_chain_pool: List[SolverAttemptInput],
    typed_nodes: List[NodeInput],
    typed_elements: List[ElementInput],
    node_x: List[Float64],
    node_y: List[Float64],
    node_z: List[Float64],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    elem_node_offsets: List[Int],
    elem_node_pool: List[Int],
    elem_primary_material_ids: List[Int],
    elem_type_tags: List[Int],
    elem_geom_tags: List[Int],
    elem_section_ids: List[Int],
    elem_integration_tags: List[Int],
    elem_num_int_pts: List[Int],
    elem_area: List[Float64],
    elem_thickness: List[Float64],
    frame2d_elem_indices: List[Int],
    frame3d_elem_indices: List[Int],
    truss_elem_indices: List[Int],
    zero_length_elem_indices: List[Int],
    two_node_link_elem_indices: List[Int],
    zero_length_section_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    shell_elem_indices: List[Int],
    const_element_loads: List[ElementLoadInput],
    pattern_element_loads: List[ElementLoadInput],
    typed_sections_by_id: List[SectionInput],
    typed_materials_by_id: List[MaterialInput],
    id_to_index: List[Int],
    node_count: Int,
    ndf: Int,
    ndm: Int,
    mut u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    layered_shell_section_defs: List[LayeredShellSectionDef],
    mut shell_cache: SurfaceAssemblyCache,
    total_dofs: Int,
    F_const: List[Float64],
    F_pattern: List[Float64],
    constrained: List[Bool],
    penalty_sp_dofs: List[Int],
    penalty_mp_rows: PenaltyMPRows,
    penalty_sp_values: List[Float64],
    base_free: List[Int],
    recorders: List[RecorderInput],
    recorder_nodes_pool: List[Int],
    recorder_elements_pool: List[Int],
    recorder_dofs_pool: List[Int],
    recorder_sections_pool: List[Int],
    elem_id_to_index: List[Int],
    mut static_output_files: List[String],
    mut static_output_buffers: List[String],
    progress_path: String,
    progress_stage_number: Int,
    progress_stage_count: Int,
    mut progress_last_ns: Int,
    do_profile: Bool,
    t0: Int,
    mut events: String,
    mut events_need_comma: Bool,
    frame_assemble_stiffness: Int,
    frame_assemble_uniaxial: Int,
    frame_assemble_fiber: Int,
    frame_kff_extract: Int,
    frame_solve_nonlinear: Int,
    frame_nonlinear_step: Int,
    frame_nonlinear_iter: Int,
    frame_uniaxial_revert_all: Int,
    frame_uniaxial_commit_all: Int,
    base_has_transformation_mpc: Bool,
    mpc_slave_dof: List[Bool],
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    base_mpc_coeff_pool: List[Float64],
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    mut runtime_metrics: RuntimeProfileMetrics,
    mut session: SessionProgress,
    committed_motion: TransientState,
    committed_rayleigh: Bool = False,
    use_domain_reference: Bool = False,
) raises -> Float64:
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
    var asm_dof_map6: List[Int] = []
    var asm_dof_map12: List[Int] = []
    var asm_u_elem6: List[Float64] = []
    var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
    var has_force_beam_column2d = False
    var has_fiber_beam_column2d = False
    for i in range(len(typed_elements)):
        if typed_elements[i].type_tag == ElementTypeTag.ForceBeamColumn2d:
            has_force_beam_column2d = True
            var sec_id = typed_elements[i].section
            if (
                sec_id >= 0
                and sec_id < len(typed_sections_by_id)
                and typed_sections_by_id[sec_id].type == "FiberSection2d"
            ):
                has_fiber_beam_column2d = True
        elif typed_elements[i].type_tag == ElementTypeTag.DispBeamColumn2d:
            var sec_id = typed_elements[i].section
            if (
                sec_id >= 0
                and sec_id < len(typed_sections_by_id)
                and typed_sections_by_id[sec_id].type == "FiberSection2d"
            ):
                has_fiber_beam_column2d = True
    var retry_algorithm_tags: List[Int] = []
    var retry_algorithm_modes: List[Int] = []
    var retry_test_modes: List[Int] = []
    var retry_test_optionss: List[ConvergenceTestOptions] = []
    var retry_max_iters: List[Int] = []
    var retry_tols: List[Float64] = []
    var retry_broyden_counts: List[Int] = []
    var retry_line_search_options: List[LineSearchOptions] = []
    var retry_acceleration_options: List[AccelerationOptions] = []
    var retry_krylov_max_dims: List[Int] = []
    _collect_static_solver_chain(
        analysis,
        analysis_solver_chain_pool,
        has_force_beam_column2d,
        True,
        retry_algorithm_tags,
        retry_algorithm_modes,
        retry_test_modes,
        retry_test_optionss,
        retry_max_iters,
        retry_tols,
        retry_broyden_counts,
        retry_line_search_options,
        retry_acceleration_options,
        retry_krylov_max_dims,
    )
    if len(retry_algorithm_modes) == 0:
        abort("static_nonlinear solver_chain must contain at least one attempt")
    var retry_attempt_count = len(retry_algorithm_modes)
    var express_tangent_formed: List[Bool] = []
    express_tangent_formed.resize(retry_attempt_count, False)
    var primary_algorithm_tag = retry_algorithm_tags[0]
    var primary_algorithm_mode = retry_algorithm_modes[0]
    var primary_test_mode = retry_test_modes[0]
    var max_iters = retry_max_iters[0]
    var tol = retry_tols[0]
    var primary_broyden_count = retry_broyden_counts[0]
    var primary_line_search = retry_line_search_options[0]
    var primary_krylov_max_dim = default_krylov_max_dim(retry_krylov_max_dims[0])
    var chain_has_weighted_newton = False
    for tag in retry_algorithm_tags:
        if is_weighted_newton(tag):
            chain_has_weighted_newton = True
            break
    var chain_has_modified_newton_initial = False
    for i in range(retry_attempt_count):
        if (
            retry_algorithm_modes[i] == NonlinearAlgorithmMode.ModifiedNewtonInitial
            or retry_acceleration_options[i].uses_initial()
        ):
            chain_has_modified_newton_initial = True
            break
    var use_penalty = analysis.constraints == "Penalty"
    var has_transformation_mpc = base_has_transformation_mpc and not use_penalty
    ref joint_arms = shell_cache.continuum.joint2d_arms
    var use_joint_constraint = (
        len(joint_arms) > 0 and analysis.constraints_tag == ConstraintHandlerTag.Transformation
    )
    var joint_step = Joint2DStep()
    var mpc_coeff_pool = base_mpc_coeff_pool.copy()
    var penalty = PenaltyConstraints()
    var penalty_free: List[Int] = []
    var no_series_data: List[Float64] = []
    if use_penalty:
        if analysis.penalty_sp <= 0.0 or analysis.penalty_mp <= 0.0:
            abort("Penalty coefficients must be positive")
        for node in range(node_count):
            for dof in range(1, typed_nodes[node].ndf + 1):
                penalty_free.append(node_dof_index(node, dof, ndf))
    ref free = penalty_free if use_penalty else base_free
    var free_count = len(free)
    var F_const_free: List[Float64] = []
    F_const_free.resize(free_count, 0.0)
    var F_pattern_free: List[Float64] = []
    F_pattern_free.resize(free_count, 0.0)
    for i in range(free_count):
        F_const_free[i] = F_const[free[i]]
        F_pattern_free[i] = F_pattern[free[i]]

    var F_int: List[Float64] = []
    F_int.resize(total_dofs, 0.0)

    var backend = LinearSolverBackend()
    var native_direct_backend_available = (
        not use_penalty
        and not has_transformation_mpc
        and (
            analysis.system_tag == AnalysisSystemTag.FullGeneral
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
            retry_algorithm_tags[i] == AnalysisAlgorithmTag.BFGSSecant
            or retry_acceleration_options[i].increment == NewtonTangent.NoTangent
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
            penalty_offsets if len(penalty_offsets) > 0 else elem_dof_offsets,
            penalty_pool if len(penalty_pool) > 0 else elem_dof_pool,
            free_index_native,
            free_count,
            has_transformation_mpc,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            no_mass,
            no_mass,
            sparse_pattern,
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
    var elem_free_pool_native: List[Int] = []
    if native_direct_backend_available:
        elem_free_pool_native = build_elem_free_pool(elem_dof_pool, free_index_native)
    initialize_structure(backend, analysis, free_count)
    if needs_sparse_global_matrix:
        initialize_symbolic_from_pattern(backend, sparse_pattern)
    else:
        initialize_symbolic_from_element_dof_map(
            backend, elem_dof_offsets, elem_dof_pool, free_index_native
        )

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
    if path_active and len(pattern_element_loads) != 0:
        abort(integrator_name + " currently requires a nodal reference load")
    var load_scale_derivative = 1.0
    if ts_index >= 0:
        var ts = time_series[ts_index]
        if ts.type_tag != TimeSeriesTypeTag.Linear:
            abort(integrator_name + " requires a Linear reference time series")
        load_scale_derivative = ts.factor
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
        elif constrained[control_idx] and not use_penalty:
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

    var load_factor = analysis.start_time
    var path_previous_increment = session.path_increment
    var has_pattern_reference_load = False
    if use_joint_constraint:
        var initial_pattern = _collapse_vector_by_mpc(
            F_pattern, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
        )
        for i in range(free_count):
            F_pattern_free[i] = initial_pattern[free[i]]
    for i in range(free_count):
        if abs(F_pattern_free[i]) > 0.0:
            has_pattern_reference_load = True
            break
    if path_active and not has_pattern_reference_load:
        abort(integrator_name + " reference load is zero")
    if (
        not has_pattern_reference_load
        and len(pattern_element_loads) == 0
        and not has_fiber_beam_column2d
    ):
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
    # Live Tcl supplies the committed domain time. Independent batch stages
    # may restart pseudo-time while carrying the prior displacement state.
    var establish_reference = (
        not path_active
        and (
            session.enabled
            or use_domain_reference
            or signed_bounds
            or initial_predictor
            or getenv("STRUT_TCL_REPLAY") != ""
        )
        and len(pattern_element_loads) == 0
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
    var envelope_files: List[String] = []
    var envelope_min: List[List[Float64]] = []
    var envelope_max: List[List[Float64]] = []
    var envelope_abs: List[List[Float64]] = []
    if needs_initial_tangent:
        var initial_element_load_state = build_active_element_load_state(
            const_element_loads,
            pattern_element_loads,
            0.0,
            typed_elements,
            elem_id_to_index,
            ndm,
            ndf,
        )
        if do_profile:
            var t_reset_start = Int(perf_counter_ns())
            _append_event(
                events,
                events_need_comma,
                "O",
                PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                (t_reset_start - t0) // 1000,
            )
        reset_force_beam_column2d_scratch(force_beam_column2d_scratch)
        reset_frame3d_assembly_scratch(force_beam_column3d_scratch)
        if do_profile:
            var t_reset_end = Int(perf_counter_ns())
            _append_event(
                events,
                events_need_comma,
                "C",
                PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                (t_reset_end - t0) // 1000,
            )
        assemble_global_stiffness_and_internal_native_soa(
            typed_nodes,
            typed_elements,
            node_x,
            node_y,
            node_z,
            elem_dof_offsets,
            elem_dof_pool,
            elem_dof_offsets,
            elem_free_pool_sparse,
            elem_node_offsets,
            elem_node_pool,
            elem_primary_material_ids,
            elem_type_tags,
            elem_geom_tags,
            elem_section_ids,
            elem_integration_tags,
            elem_num_int_pts,
            elem_area,
            elem_thickness,
            frame2d_elem_indices,
            frame3d_elem_indices,
            truss_elem_indices,
            zero_length_elem_indices,
            two_node_link_elem_indices,
            zero_length_section_elem_indices,
            quad_elem_indices,
            shell_elem_indices,
            initial_element_load_state.element_loads,
            initial_element_load_state.elem_load_offsets,
            initial_element_load_state.elem_load_pool,
            1.0,
            typed_sections_by_id,
            typed_materials_by_id,
            id_to_index,
            node_count,
            ndf,
            ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            fiber_section_defs,
            fiber_section_cells,
            fiber_section_index_by_id,
            fiber_section3d_defs,
            fiber_section3d_cells,
            fiber_section3d_index_by_id,
            layered_shell_section_defs,
            shell_cache,
            force_beam_column2d_scratch,
            force_beam_column3d_scratch,
            asm_dof_map6,
            asm_dof_map12,
            asm_u_elem6,
            sparse_assembler,
            F_int,
            do_profile,
            t0,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            frame_assemble_fiber,
            runtime_metrics,
            initial_wall_tangent=True,
            initial_element_tangent=True,
            domain_time=analysis.start_time,
        )
        copy_values(K_init_values, sparse_assembler.values)
        for slot in range(len(penalty.stiffness)):
            K_init_values[slot] += penalty.stiffness[slot]
        if do_profile:
            var t_revert_start = Int(perf_counter_ns())
            var revert_start_us = (t_revert_start - t0) // 1000
            _append_event(
                events,
                events_need_comma,
                "O",
                frame_uniaxial_revert_all,
                revert_start_us,
            )
        _uniaxial_revert_trial_active_states(uniaxial_states, elem_uniaxial_state_ids)
        fiber_section2d_revert_trial_runtime_all(fiber_section_defs)
        force_beam_column3d_scratch.revert_corotational()
        fiber_section3d_revert_trial_runtime_all(fiber_section3d_defs)
        if do_profile:
            var t_revert_end = Int(perf_counter_ns())
            var revert_end_us = (t_revert_end - t0) // 1000
            _append_event(
                events,
                events_need_comma,
                "C",
                frame_uniaxial_revert_all,
                revert_end_us,
            )

    var bulk_steps = steps
    var continuation_steps = steps
    if analysis.step_retry_continue_after_failure and not has_explicit_targets:
        continuation_steps = max(steps, analysis.step_retry_continue_max_steps)
    var active_element_load_state = build_active_element_load_state(
        const_element_loads, pattern_element_loads, 0.0, typed_elements, elem_id_to_index, ndm, ndf
    )
    reset_force_beam_column2d_scratch(force_beam_column2d_scratch)
    reset_frame3d_assembly_scratch(force_beam_column3d_scratch)
    var has_pattern_element_loads = len(pattern_element_loads) > 0
    var reuse_loaded_beam_state = len(const_element_loads) > 0 or has_pattern_element_loads
    var F_step = List[Float64]()
    var mpc_force_work = List[Float64]()
    var u_base = List[Float64]()
    var force_basic_q_base = List[Float64]()
    var uniaxial_states_base = List[UniMaterialState]()
    var krylov_history = _KrylovHistory()
    var bfgs_history = BFGSHistory()
    var bfgs_aux: List[Float64] = []
    var broyden_history_s: List[List[Float64]] = []
    var broyden_history_z: List[List[Float64]] = []
    var broyden_prev_residual: List[Float64] = []
    var broyden_delta_residual: List[Float64] = []
    var broyden_secant: List[Float64] = []
    var krylov_normal_matrix_flat: List[Float64] = []
    var krylov_normal_rhs: List[Float64] = []
    var krylov_coeffs: List[Float64] = []
    var krylov_factor_work: List[Float64] = []
    var krylov_rhs_work: List[Float64] = []
    var krylov_base_sol_aug: List[Float64] = []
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
        if do_profile:
            var t_step_start = Int(perf_counter_ns())
            var step_start_us = (t_step_start - t0) // 1000
            _append_event(events, events_need_comma, "O", frame_nonlinear_step, step_start_us)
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
                F_pattern, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
            )
            var held = _collapse_vector_by_mpc(
                F_const, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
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
        while True:
            var remaining = hs.length if hs_active else target - u[control_idx]
            # `min_du` is the cutback floor, not the target-reached tolerance.
            # Using it here skips exact-size displacement steps whenever
            # `remaining == min_du`, which is common for fixed-increment pushover.
            if not project_line_search and abs(remaining) <= target_tol and not zero_increment:
                break

            _copy_nonlinear_vector(u_base, u)
            if retry_attempt_count > 1 or max_cutbacks > 0 or session.enabled:
                _copy_nonlinear_vector(force_basic_q_base, force_basic_q)
                _copy_uniaxial_states(uniaxial_states_base, uniaxial_states)
            var lambda_base = load_factor
            var attempt_du = remaining
            var attempt_ok = False

            for cutback_idx in range(max_cutbacks + 1):
                var attempt_target = target
                if cutback_idx > 0:
                    attempt_target = u_base[control_idx] + attempt_du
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
                    failure_status = -3
                    if attempt > 0 or cutback_idx > 0:
                        _copy_nonlinear_vector(u, u_base)
                        _copy_nonlinear_vector(force_basic_q, force_basic_q_base)
                        _copy_uniaxial_states(uniaxial_states, uniaxial_states_base)
                    shell_cache.revert_trial()
                    force_beam_column3d_scratch.revert_corotational()
                    fiber_section2d_revert_trial_runtime_all(fiber_section_defs)
                    fiber_section3d_revert_trial_runtime_all(fiber_section3d_defs)
                    load_factor = lambda_base
                    if attempt > 0:
                        attempt_algorithm_tag = retry_algorithm_tags[attempt]
                        attempt_algorithm_mode = retry_algorithm_modes[attempt]
                        attempt_line_search = retry_line_search_options[attempt]
                        attempt_test_mode = retry_test_modes[attempt]
                        attempt_max_iters = retry_max_iters[attempt]
                        attempt_tol = retry_tols[attempt]
                        attempt_broyden_count = retry_broyden_counts[attempt]
                        attempt_krylov_max_dim = default_krylov_max_dim(
                            retry_krylov_max_dims[attempt]
                        )

                    var path_step_load = 0.0
                    var test_options = retry_test_optionss[attempt]
                    var test_state = ConvergenceTestState()
                    var tangent_initialized = False
                    var tangent_factored = False
                    var broyden_updates = 0
                    krylov_history.reset()
                    var acceleration_options = retry_acceleration_options[attempt]
                    var express = attempt_algorithm_tag == AnalysisAlgorithmTag.ExpressNewton
                    var reuse_express_tangent = (
                        express
                        and acceleration_options.factor_once
                        and express_tangent_formed[attempt]
                    )
                    var secant_history = SecantHistory()
                    # OpenSees DisplacementControl takes a predictor with the
                    # current tangent in newStep(), before the solution algorithm
                    # applies its own tangent policy and convergence test.
                    var checks_residual = (
                        not express and attempt_test_mode == NonlinearTestTypeTag.NormUnbalance
                    )
                    var broyden = attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden
                    var bfgs = is_bfgs(attempt_algorithm_tag)
                    var bfgs_secant = attempt_algorithm_tag == AnalysisAlgorithmTag.BFGSSecant
                    var uses_tangent_scratch = (
                        bfgs_secant or acceleration_options.increment == NewtonTangent.NoTangent
                    )
                    var bfgs_count = bfgs_update_count(attempt_broyden_count) if bfgs else 0
                    if bfgs:
                        bfgs_history.reset_attempt()
                    var broyden_count = _default_broyden_count(attempt_broyden_count)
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
                        if do_profile:
                            var t_iter_start = Int(perf_counter_ns())
                            var iter_start_us = (t_iter_start - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "O",
                                frame_nonlinear_iter,
                                iter_start_us,
                            )
                        var krylov_max_dim = attempt_krylov_max_dim
                        if krylov_max_dim > free_count + 1:
                            krylov_max_dim = free_count + 1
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
                                    not tangent_initialized or broyden_updates == broyden_count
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
                        if do_profile:
                            var t_asm_start = Int(perf_counter_ns())
                            var asm_start_us = (t_asm_start - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "O",
                                frame_assemble_stiffness,
                                asm_start_us,
                            )
                        var load_scale = load_scale_derivative * load_factor
                        if has_pattern_element_loads:
                            active_element_load_state = build_active_element_load_state(
                                const_element_loads,
                                pattern_element_loads,
                                load_scale,
                                typed_elements,
                                elem_id_to_index,
                                ndm,
                                ndf,
                            )
                        if do_profile:
                            var t_reset_start = Int(perf_counter_ns())
                            _append_event(
                                events,
                                events_need_comma,
                                "O",
                                PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                                (t_reset_start - t0) // 1000,
                            )
                        if has_pattern_element_loads:
                            invalidate_force_beam_column2d_load_cache(force_beam_column2d_scratch)
                            invalidate_frame3d_assembly_load_cache(force_beam_column3d_scratch)
                        if do_profile:
                            var t_reset_end = Int(perf_counter_ns())
                            _append_event(
                                events,
                                events_need_comma,
                                "C",
                                PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                                (t_reset_end - t0) // 1000,
                            )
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
                            shell_cache.set_cyclic_soil_trial_mode(
                                not establish_reference, establish_reference
                            )
                        if use_native_tangent_assembly:
                            assemble_global_stiffness_and_internal_native_soa(
                                typed_nodes,
                                typed_elements,
                                node_x,
                                node_y,
                                node_z,
                                elem_dof_offsets,
                                elem_dof_pool,
                                elem_dof_offsets,
                                elem_free_pool_native,
                                elem_node_offsets,
                                elem_node_pool,
                                elem_primary_material_ids,
                                elem_type_tags,
                                elem_geom_tags,
                                elem_section_ids,
                                elem_integration_tags,
                                elem_num_int_pts,
                                elem_area,
                                elem_thickness,
                                frame2d_elem_indices,
                                frame3d_elem_indices,
                                truss_elem_indices,
                                zero_length_elem_indices,
                                two_node_link_elem_indices,
                                zero_length_section_elem_indices,
                                quad_elem_indices,
                                shell_elem_indices,
                                active_element_load_state.element_loads,
                                active_element_load_state.elem_load_offsets,
                                active_element_load_state.elem_load_pool,
                                1.0,
                                typed_sections_by_id,
                                typed_materials_by_id,
                                id_to_index,
                                node_count,
                                ndf,
                                ndm,
                                u,
                                uniaxial_defs,
                                uniaxial_state_defs,
                                uniaxial_states,
                                elem_uniaxial_offsets,
                                elem_uniaxial_counts,
                                elem_uniaxial_state_ids,
                                force_basic_offsets,
                                force_basic_counts,
                                force_basic_q,
                                fiber_section_defs,
                                fiber_section_cells,
                                fiber_section_index_by_id,
                                fiber_section3d_defs,
                                fiber_section3d_cells,
                                fiber_section3d_index_by_id,
                                layered_shell_section_defs,
                                shell_cache,
                                force_beam_column2d_scratch,
                                force_beam_column3d_scratch,
                                asm_dof_map6,
                                asm_dof_map12,
                                asm_u_elem6,
                                backend,
                                F_int,
                                do_profile,
                                t0,
                                events,
                                events_need_comma,
                                frame_assemble_uniaxial,
                                frame_assemble_fiber,
                                runtime_metrics,
                                material_domain_step=load_factor - lambda_base,
                                domain_time=load_factor,
                                # DisplacementControl forms the predictor tangent before updating the domain.
                                reuse_sfi3d_trial=is_predictor,
                            )
                        elif use_native_internal_force_only:
                            F_int = assemble_internal_forces_typed_soa(
                                typed_nodes,
                                typed_elements,
                                node_x,
                                node_y,
                                node_z,
                                elem_dof_offsets,
                                elem_dof_pool,
                                elem_node_offsets,
                                elem_node_pool,
                                elem_primary_material_ids,
                                elem_type_tags,
                                elem_geom_tags,
                                elem_section_ids,
                                elem_integration_tags,
                                elem_num_int_pts,
                                elem_area,
                                elem_thickness,
                                frame2d_elem_indices,
                                frame3d_elem_indices,
                                truss_elem_indices,
                                zero_length_elem_indices,
                                two_node_link_elem_indices,
                                zero_length_section_elem_indices,
                                quad_elem_indices,
                                shell_elem_indices,
                                active_element_load_state.element_loads,
                                active_element_load_state.elem_load_offsets,
                                active_element_load_state.elem_load_pool,
                                1.0,
                                typed_sections_by_id,
                                typed_materials_by_id,
                                id_to_index,
                                node_count,
                                ndf,
                                ndm,
                                u,
                                uniaxial_defs,
                                uniaxial_state_defs,
                                uniaxial_states,
                                elem_uniaxial_offsets,
                                elem_uniaxial_counts,
                                elem_uniaxial_state_ids,
                                force_basic_offsets,
                                force_basic_counts,
                                force_basic_q,
                                fiber_section_defs,
                                fiber_section_cells,
                                fiber_section_index_by_id,
                                fiber_section3d_defs,
                                fiber_section3d_cells,
                                fiber_section3d_index_by_id,
                                layered_shell_section_defs,
                                shell_cache,
                                force_beam_column2d_scratch,
                                force_beam_column3d_scratch,
                                material_domain_step=load_factor - lambda_base,
                                domain_time=load_factor,
                            )
                        else:
                            assemble_global_stiffness_and_internal_native_soa(
                                typed_nodes,
                                typed_elements,
                                node_x,
                                node_y,
                                node_z,
                                elem_dof_offsets,
                                elem_dof_pool,
                                elem_dof_offsets,
                                elem_free_pool_sparse,
                                elem_node_offsets,
                                elem_node_pool,
                                elem_primary_material_ids,
                                elem_type_tags,
                                elem_geom_tags,
                                elem_section_ids,
                                elem_integration_tags,
                                elem_num_int_pts,
                                elem_area,
                                elem_thickness,
                                frame2d_elem_indices,
                                frame3d_elem_indices,
                                truss_elem_indices,
                                zero_length_elem_indices,
                                two_node_link_elem_indices,
                                zero_length_section_elem_indices,
                                quad_elem_indices,
                                shell_elem_indices,
                                active_element_load_state.element_loads,
                                active_element_load_state.elem_load_offsets,
                                active_element_load_state.elem_load_pool,
                                1.0,
                                typed_sections_by_id,
                                typed_materials_by_id,
                                id_to_index,
                                node_count,
                                ndf,
                                ndm,
                                u,
                                uniaxial_defs,
                                uniaxial_state_defs,
                                uniaxial_states,
                                elem_uniaxial_offsets,
                                elem_uniaxial_counts,
                                elem_uniaxial_state_ids,
                                force_basic_offsets,
                                force_basic_counts,
                                force_basic_q,
                                fiber_section_defs,
                                fiber_section_cells,
                                fiber_section_index_by_id,
                                fiber_section3d_defs,
                                fiber_section3d_cells,
                                fiber_section3d_index_by_id,
                                layered_shell_section_defs,
                                shell_cache,
                                force_beam_column2d_scratch,
                                force_beam_column3d_scratch,
                                asm_dof_map6,
                                asm_dof_map12,
                                asm_u_elem6,
                                sparse_assembler,
                                F_int,
                                do_profile,
                                t0,
                                events,
                                events_need_comma,
                                frame_assemble_uniaxial,
                                frame_assemble_fiber,
                                runtime_metrics,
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
                        if is_predictor:
                            shell_cache.set_cyclic_soil_trial_mode(False, False)
                        if do_profile:
                            var t_asm_end = Int(perf_counter_ns())
                            var asm_end_us = (t_asm_end - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "C",
                                frame_assemble_stiffness,
                                asm_end_us,
                            )

                        if do_profile:
                            var t_kff_start = Int(perf_counter_ns())
                            var kff_start_us = (t_kff_start - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "O",
                                frame_kff_extract,
                                kff_start_us,
                            )
                        if reuse_loaded_beam_state:
                            force_beam_column2d_scratch.reuse_trial_state = False
                            force_beam_column3d_scratch.set_reuse_trial_state(False)
                        if (
                            bearing_update_failed(bearing_state_ids, uniaxial_states)
                            or shell_cache.asd_update_failed()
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
                            bfgs_secant and not is_predictor and refresh_tangent
                        ) or acceleration_tangent == NewtonTangent.NoTangent:
                            sparse_assembler.assemble_tangent_scratch(
                                elem_dof_offsets, elem_free_pool_sparse
                            )
                        if use_penalty and refresh_tangent:
                            for slot in range(len(penalty.stiffness)):
                                sparse_assembler.values[slot] += penalty.stiffness[slot]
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
                                tangent_initialized = True
                                tangent_factored = False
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
                        if do_profile:
                            var t_kff_end = Int(perf_counter_ns())
                            var kff_end_us = (t_kff_end - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "C",
                                frame_kff_extract,
                                kff_end_us,
                            )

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
                            and not bfgs
                            and iter_idx > 1
                            and (not broyden or broyden_updates > 0)
                        ):
                            var test_result = test_state.residual_result(
                                test_options,
                                test_options.norm(R_f, free_count),
                                iter_idx - 1,
                                max_updates,
                                attempt_tol,
                            )
                            if test_result != -1:
                                if do_profile:
                                    var t_iter_end = Int(perf_counter_ns())
                                    _append_event(
                                        events,
                                        events_need_comma,
                                        "C",
                                        frame_nonlinear_iter,
                                        (t_iter_end - t0) // 1000,
                                    )
                                converged_iters = iter_idx - 1
                                converged = test_result > 0
                                break

                        for i in range(free_count):
                            rhs_aug[i] = R_f[i]
                        rhs_aug[free_count] = (
                            0.0 if path_active else attempt_target - u[control_idx]
                        )

                        if do_profile:
                            var t_solve_nl_start = Int(perf_counter_ns())
                            var solve_nl_start_us = (t_solve_nl_start - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "O",
                                frame_solve_nonlinear,
                                solve_nl_start_us,
                            )
                        var solved: Bool
                        if iteration_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewtonInitial:
                            _ = refactor_from_pattern_if_needed(
                                backend,
                                sparse_pattern,
                                K_init_values,
                                not tangent_factored,
                                runtime_metrics,
                                False,
                            )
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
                                _ = refactor_loaded_if_needed(
                                    backend,
                                    refresh_tangent,
                                    runtime_metrics,
                                    force_refactor,
                                )
                            else:
                                _ = refactor_from_pattern_if_needed(
                                    backend,
                                    sparse_pattern,
                                    K_ff_values,
                                    refresh_tangent,
                                    runtime_metrics,
                                    force_refactor,
                                )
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
                                        path_displacement[i] = u[free[i]] - u_base[free[i]]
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
                                    var unit_load_scale = load_scale_derivative * (
                                        load_factor + 1.0
                                    )
                                    for i in range(free_count):
                                        aug_load_column_free[i] = (
                                            F_const_free[i]
                                            + unit_load_scale * F_pattern_free[i]
                                            - F_int[free[i]]
                                        )
                                    if use_penalty:
                                        penalty.update_targets(
                                            load_factor + 1.0,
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
                                    )
                                )
                        if do_profile:
                            var t_solve_nl_end = Int(perf_counter_ns())
                            var solve_nl_end_us = (t_solve_nl_end - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "C",
                                frame_solve_nonlinear,
                                solve_nl_end_us,
                            )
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
                            ):
                                break
                        if iteration_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                            _copy_nonlinear_vector(krylov_base_sol_aug, sol_aug, free_count + 1)
                            _ = krylov_apply_acceleration(
                                sol_aug,
                                krylov_history.updates,
                                krylov_history.directions,
                                free_count + 1,
                                krylov_normal_matrix_flat,
                                krylov_normal_rhs,
                                krylov_coeffs,
                                krylov_factor_work,
                                krylov_rhs_work,
                            )
                        if iteration_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                            if refresh_tangent:
                                broyden_updates = 0
                                if len(broyden_history_s) == 0:
                                    broyden_history_s.append(List[Float64]())
                                _copy_nonlinear_vector(broyden_history_s[0], sol_aug, free_count)
                                # DisplacementControl::update leaves the reference load
                                # in the SOE RHS after projecting the Newton direction.
                                broyden_prev_residual.resize(free_count, 0.0)
                                for i in range(free_count):
                                    broyden_prev_residual[i] = -aug_load_column_free[i]
                            else:
                                if len(broyden_delta_residual) != free_count:
                                    broyden_delta_residual.resize(free_count, 0.0)
                                for i in range(free_count):
                                    broyden_delta_residual[i] = R_f[i] - broyden_prev_residual[i]
                                solve(backend, broyden_delta_residual, broyden_secant)
                                # Broyden updates the raw SOE solution. Project it onto
                                # the prescribed displacement only in the integrator.
                                _broyden_update_direction(
                                    aug_rhs_solve,
                                    broyden_history_s,
                                    broyden_history_z,
                                    broyden_secant,
                                    broyden_updates,
                                )
                                if len(broyden_history_z) <= broyden_updates:
                                    broyden_history_z.append(List[Float64]())
                                    broyden_history_s.append(List[Float64]())
                                swap(broyden_history_z[broyden_updates], broyden_secant)
                                broyden_updates += 1
                                _copy_nonlinear_vector(
                                    broyden_history_s[broyden_updates], aug_rhs_solve, free_count
                                )
                                _copy_nonlinear_vector(broyden_prev_residual, R_f, free_count)
                                if not _apply_displacement_control(
                                    aug_rhs_solve,
                                    aug_load_solve,
                                    control_free,
                                    control_row,
                                    rhs_aug[free_count],
                                    sol_aug,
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
                                ):
                                    break

                        if not path_active and len(control_row) == 0:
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
                        if not path_active:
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
                        var line_search = (
                            iteration_algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch
                        )
                        var check_updated_residual = (
                            test_needs_updated_residual(attempt_test_mode) and not is_predictor
                        )
                        var check_bfgs_residual = (
                            bfgs and checks_residual and not is_predictor and not refresh_tangent
                        )
                        if line_search or check_updated_residual or check_bfgs_residual:
                            _static_displacement_control_residual(
                                typed_nodes,
                                typed_elements,
                                node_x,
                                node_y,
                                node_z,
                                elem_dof_offsets,
                                elem_dof_pool,
                                elem_node_offsets,
                                elem_node_pool,
                                elem_primary_material_ids,
                                elem_type_tags,
                                elem_geom_tags,
                                elem_section_ids,
                                elem_integration_tags,
                                elem_num_int_pts,
                                elem_area,
                                elem_thickness,
                                frame2d_elem_indices,
                                frame3d_elem_indices,
                                truss_elem_indices,
                                zero_length_elem_indices,
                                two_node_link_elem_indices,
                                zero_length_section_elem_indices,
                                quad_elem_indices,
                                shell_elem_indices,
                                const_element_loads,
                                pattern_element_loads,
                                elem_id_to_index,
                                typed_sections_by_id,
                                typed_materials_by_id,
                                id_to_index,
                                node_count,
                                ndf,
                                ndm,
                                u,
                                uniaxial_defs,
                                uniaxial_state_defs,
                                uniaxial_states,
                                elem_uniaxial_offsets,
                                elem_uniaxial_counts,
                                elem_uniaxial_state_ids,
                                force_basic_offsets,
                                force_basic_counts,
                                force_basic_q,
                                fiber_section_defs,
                                fiber_section_cells,
                                fiber_section_index_by_id,
                                fiber_section3d_defs,
                                fiber_section3d_cells,
                                fiber_section3d_index_by_id,
                                layered_shell_section_defs,
                                shell_cache,
                                force_beam_column2d_scratch,
                                force_beam_column3d_scratch,
                                free,
                                free_count,
                                has_transformation_mpc,
                                mpc_row_offsets,
                                mpc_dof_pool,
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
                                or shell_cache.asd_update_failed()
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
                                    _static_displacement_control_residual(
                                        typed_nodes,
                                        typed_elements,
                                        node_x,
                                        node_y,
                                        node_z,
                                        elem_dof_offsets,
                                        elem_dof_pool,
                                        elem_node_offsets,
                                        elem_node_pool,
                                        elem_primary_material_ids,
                                        elem_type_tags,
                                        elem_geom_tags,
                                        elem_section_ids,
                                        elem_integration_tags,
                                        elem_num_int_pts,
                                        elem_area,
                                        elem_thickness,
                                        frame2d_elem_indices,
                                        frame3d_elem_indices,
                                        truss_elem_indices,
                                        zero_length_elem_indices,
                                        two_node_link_elem_indices,
                                        zero_length_section_elem_indices,
                                        quad_elem_indices,
                                        shell_elem_indices,
                                        const_element_loads,
                                        pattern_element_loads,
                                        elem_id_to_index,
                                        typed_sections_by_id,
                                        typed_materials_by_id,
                                        id_to_index,
                                        node_count,
                                        ndf,
                                        ndm,
                                        u,
                                        uniaxial_defs,
                                        uniaxial_state_defs,
                                        uniaxial_states,
                                        elem_uniaxial_offsets,
                                        elem_uniaxial_counts,
                                        elem_uniaxial_state_ids,
                                        force_basic_offsets,
                                        force_basic_counts,
                                        force_basic_q,
                                        fiber_section_defs,
                                        fiber_section_cells,
                                        fiber_section_index_by_id,
                                        fiber_section3d_defs,
                                        fiber_section3d_cells,
                                        fiber_section3d_index_by_id,
                                        layered_shell_section_defs,
                                        shell_cache,
                                        force_beam_column2d_scratch,
                                        force_beam_column3d_scratch,
                                        free,
                                        free_count,
                                        has_transformation_mpc,
                                        mpc_row_offsets,
                                        mpc_dof_pool,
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
                                        or shell_cache.asd_update_failed()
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
                            or shell_cache.asd_update_failed()
                        ):
                            break
                        if force_beam_column2d_scratch.compatibility_failed:
                            break
                        if min_unbal_active and not is_predictor:
                            min_unbal_state.updates += 1
                        if iteration_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                            krylov_history.push(krylov_base_sol_aug, sol_aug, free_count + 1)
                        if do_profile:
                            var t_iter_end = Int(perf_counter_ns())
                            var iter_end_us = (t_iter_end - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "C",
                                frame_nonlinear_iter,
                                iter_end_us,
                            )
                        if is_predictor:
                            tangent_initialized = False
                            if express and max_updates == 0:
                                converged = True
                                break
                            tangent_factored = reuse_express_tangent
                            continue
                        if express:
                            if iter_idx == max_updates:
                                converged_iters = iter_idx
                                converged = True
                                break
                        elif bfgs:
                            if not refresh_tangent:
                                var result = bfgs_history.test(
                                    attempt_test_mode,
                                    test_options,
                                    sol_aug,
                                    updated_rhs_aug,
                                    free_count,
                                    attempt_tol,
                                    bfgs_count,
                                    attempt_max_iters,
                                )
                                if result != -1:
                                    converged = result > 0
                                    converged_iters = iter_idx
                                    break
                        elif not checks_residual and (not broyden or not refresh_tangent):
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
                    active_element_load_state = build_active_element_load_state(
                        const_element_loads,
                        pattern_element_loads,
                        committed_load_scale,
                        typed_elements,
                        elem_id_to_index,
                        ndm,
                        ndf,
                    )
                if reuse_loaded_beam_state:
                    var accepted_test = retry_test_modes[step_accepted_attempt]
                    var reuse_trial_state = (
                        accepted_test == NonlinearTestTypeTag.NormUnbalance
                        or test_needs_updated_residual(accepted_test)
                        or (
                            retry_algorithm_tags[step_accepted_attempt]
                            == AnalysisAlgorithmTag.NewtonLineSearch
                        )
                    )
                    force_beam_column2d_scratch.reuse_trial_state = reuse_trial_state
                    force_beam_column3d_scratch.set_reuse_trial_state(reuse_trial_state)
                committed_F_int = assemble_internal_forces_typed_soa(
                    typed_nodes,
                    typed_elements,
                    node_x,
                    node_y,
                    node_z,
                    elem_dof_offsets,
                    elem_dof_pool,
                    elem_node_offsets,
                    elem_node_pool,
                    elem_primary_material_ids,
                    elem_type_tags,
                    elem_geom_tags,
                    elem_section_ids,
                    elem_integration_tags,
                    elem_num_int_pts,
                    elem_area,
                    elem_thickness,
                    frame2d_elem_indices,
                    frame3d_elem_indices,
                    truss_elem_indices,
                    zero_length_elem_indices,
                    two_node_link_elem_indices,
                    zero_length_section_elem_indices,
                    quad_elem_indices,
                    shell_elem_indices,
                    active_element_load_state.element_loads,
                    active_element_load_state.elem_load_offsets,
                    active_element_load_state.elem_load_pool,
                    1.0,
                    typed_sections_by_id,
                    typed_materials_by_id,
                    id_to_index,
                    node_count,
                    ndf,
                    ndm,
                    u,
                    uniaxial_defs,
                    uniaxial_state_defs,
                    uniaxial_states,
                    elem_uniaxial_offsets,
                    elem_uniaxial_counts,
                    elem_uniaxial_state_ids,
                    force_basic_offsets,
                    force_basic_counts,
                    force_basic_q,
                    fiber_section_defs,
                    fiber_section_cells,
                    fiber_section_index_by_id,
                    fiber_section3d_defs,
                    fiber_section3d_cells,
                    fiber_section3d_index_by_id,
                    layered_shell_section_defs,
                    shell_cache,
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
                    or shell_cache.asd_update_failed()
                )

            if not attempt_ok:
                if (
                    analysis.step_retry_continue_after_failure
                    and not continuation_active
                    and retry_attempt_count > bulk_retry_attempt_count
                ):
                    continuation_active = True
                    for i in range(total_dofs):
                        u[i] = u_base[i]
                    _copy_nonlinear_vector(force_basic_q, force_basic_q_base)
                    _copy_uniaxial_states(uniaxial_states, uniaxial_states_base)
                    shell_cache.revert_trial()
                    force_beam_column3d_scratch.revert_corotational()
                    fiber_section2d_revert_trial_runtime_all(fiber_section_defs)
                    fiber_section3d_revert_trial_runtime_all(fiber_section3d_defs)
                    load_factor = lambda_base
                    continue
                if session.enabled:
                    _copy_nonlinear_vector(u, u_base)
                    _copy_nonlinear_vector(force_basic_q, force_basic_q_base)
                    _copy_uniaxial_states(uniaxial_states, uniaxial_states_base)
                    shell_cache.revert_trial()
                    force_beam_column3d_scratch.revert_corotational()
                    fiber_section2d_revert_trial_runtime_all(fiber_section_defs)
                    fiber_section3d_revert_trial_runtime_all(fiber_section3d_defs)
                    if hs_active:
                        path_previous_increment = load_factor - lambda_base
                    elif adaptive_du:
                        du_last_iters = displacement_updates
                    load_factor = lambda_base
                    session.fail(step, lambda_base, status=failure_status)
                    break
                if path_active:
                    abort("static_nonlinear did not converge (" + integrator_name + ")")
                if failure_status == -2:
                    abort("static_nonlinear did not converge (DisplacementControl predictor)")
                abort("static_nonlinear did not converge (DisplacementControl)")

            if do_profile:
                var t_commit_start = Int(perf_counter_ns())
                var commit_start_us = (t_commit_start - t0) // 1000
                _append_event(
                    events,
                    events_need_comma,
                    "O",
                    frame_uniaxial_commit_all,
                    commit_start_us,
                )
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
            _uniaxial_commit_active_states(uniaxial_states, elem_uniaxial_state_ids)
            shell_cache.commit_zero_length_contacts(u)
            shell_cache.commit()
            force_beam_column3d_scratch.commit_corotational()
            fiber_section2d_commit_runtime_all(fiber_section_defs)
            fiber_section3d_commit_runtime_all(fiber_section3d_defs)
            if do_profile:
                var t_commit_end = Int(perf_counter_ns())
                var commit_end_us = (t_commit_end - t0) // 1000
                _append_event(
                    events,
                    events_need_comma,
                    "C",
                    frame_uniaxial_commit_all,
                    commit_end_us,
                )
            _sync_force_beam_column2d_committed_basic_states(
                typed_nodes,
                typed_elements,
                ndf,
                u,
                force_basic_offsets,
                force_basic_counts,
                force_basic_q,
                force_beam_column2d_scratch.u_local,
            )

            if path_active:
                if hs_active:
                    path_previous_increment = load_factor - lambda_base
                break
            if zero_increment:
                break

        if session.failed:
            break
        if not path_active and not has_explicit_targets and adaptive_du:
            if step_converged_iters < 1:
                step_converged_iters = du_target_iters
            du_last_iters = max(step_converged_iters, displacement_updates)

        if do_profile:
            var t_step_end = Int(perf_counter_ns())
            var step_end_us = (t_step_end - t0) // 1000
            _append_event(events, events_need_comma, "C", frame_nonlinear_step, step_end_us)

        if write_hs_window_times:
            _append_output(
                static_output_files,
                static_output_buffers,
                "__strut_hs_window_times.out",
                String(load_factor) + " " + String(step_accepted_attempt) + "\n",
            )

        var final_load_scale = load_scale_derivative * load_factor
        if has_reaction_recorder:
            _update_active_nodal_load(F_const, F_pattern, final_load_scale, F_step)
        if has_pattern_element_loads:
            active_element_load_state = build_active_element_load_state(
                const_element_loads,
                pattern_element_loads,
                final_load_scale,
                typed_elements,
                elem_id_to_index,
                ndm,
                ndf,
            )
        if do_profile:
            var t_reset_start = Int(perf_counter_ns())
            _append_event(
                events,
                events_need_comma,
                "O",
                PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                (t_reset_start - t0) // 1000,
            )
        if has_pattern_element_loads:
            invalidate_force_beam_column2d_load_cache(force_beam_column2d_scratch)
            invalidate_frame3d_assembly_load_cache(force_beam_column3d_scratch)
        if do_profile:
            var t_reset_end = Int(perf_counter_ns())
            _append_event(
                events,
                events_need_comma,
                "C",
                PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                (t_reset_end - t0) // 1000,
            )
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
                    typed_nodes,
                    typed_elements,
                    node_x,
                    node_y,
                    node_z,
                    elem_dof_offsets,
                    elem_dof_pool,
                    elem_node_offsets,
                    elem_node_pool,
                    elem_primary_material_ids,
                    elem_type_tags,
                    elem_geom_tags,
                    elem_section_ids,
                    elem_integration_tags,
                    elem_num_int_pts,
                    elem_area,
                    elem_thickness,
                    frame2d_elem_indices,
                    frame3d_elem_indices,
                    truss_elem_indices,
                    zero_length_elem_indices,
                    two_node_link_elem_indices,
                    zero_length_section_elem_indices,
                    quad_elem_indices,
                    shell_elem_indices,
                    active_element_load_state.element_loads,
                    active_element_load_state.elem_load_offsets,
                    active_element_load_state.elem_load_pool,
                    1.0,
                    typed_sections_by_id,
                    typed_materials_by_id,
                    id_to_index,
                    node_count,
                    ndf,
                    ndm,
                    u,
                    uniaxial_defs,
                    uniaxial_state_defs,
                    uniaxial_states,
                    elem_uniaxial_offsets,
                    elem_uniaxial_counts,
                    elem_uniaxial_state_ids,
                    force_basic_offsets,
                    force_basic_counts,
                    force_basic_q,
                    fiber_section_defs,
                    fiber_section_cells,
                    fiber_section_index_by_id,
                    fiber_section3d_defs,
                    fiber_section3d_cells,
                    fiber_section3d_index_by_id,
                    layered_shell_section_defs,
                    shell_cache,
                    force_beam_column2d_scratch,
                    force_beam_column3d_scratch,
                    domain_time=load_factor,
                )

        if use_joint_constraint:
            project_joint2d_arms(joint_arms, u)
        var sfi_reactions_updated = False
        for r in range(len(recorders)):
            var rec = recorders[r]
            if rec.type_tag == RecorderTypeTag.ElementMaterialStressStrain:
                _append_material_recorder_rows(
                    static_output_files,
                    static_output_buffers,
                    rec,
                    recorder_elements_pool,
                    elem_id_to_index,
                    elem_uniaxial_offsets,
                    elem_uniaxial_counts,
                    elem_uniaxial_state_ids,
                    uniaxial_states,
                )
                continue
            if rec.type_tag == RecorderTypeTag.SessionTime:
                _append_recorder_row(
                    static_output_files, static_output_buffers, rec.output, [load_factor]
                )
                continue
            if (
                rec.type_tag == RecorderTypeTag.NodeDisplacement
                or rec.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement
                or rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration
            ):
                for nidx in range(rec.node_count):
                    var node_id = recorder_nodes_pool[rec.node_offset + nidx]
                    var i = id_to_index[node_id]
                    var values: List[Float64] = []
                    values.resize(rec.dof_count, 0.0)
                    for j in range(rec.dof_count):
                        var dof = recorder_dofs_pool[rec.dof_offset + j]
                        require_dof_in_range(dof, ndf, "recorder")
                        var value = u[node_dof_index(i, dof, ndf)]
                        if rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration:
                            value = 0.0
                        values[j] = value
                    var filename = rec.output + "_node" + String(node_id) + ".out"
                    if rec.type_tag == RecorderTypeTag.NodeDisplacement:
                        _append_recorder_row(
                            static_output_files,
                            static_output_buffers,
                            filename,
                            values,
                        )
                    else:
                        _update_envelope(
                            filename,
                            values,
                            envelope_files,
                            envelope_min,
                            envelope_max,
                            envelope_abs,
                        )
            elif (
                rec.type_tag == RecorderTypeTag.QuadStress
                or rec.type_tag == RecorderTypeTag.QuadStrain
                or rec.type_tag == RecorderTypeTag.QuadState
                or rec.type_tag == RecorderTypeTag.SfiWallResponse
                or rec.type_tag == RecorderTypeTag.ContinuumResponse
                or rec.type_tag == RecorderTypeTag.ASDResponse
            ):
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var e = elem_id_to_index[elem_id]
                    var values = _solid_response_for_recorder(
                        e,
                        typed_elements[e],
                        rec,
                        elem_dof_offsets[e],
                        elem_dof_pool,
                        u,
                        shell_cache,
                        typed_nodes,
                        typed_sections_by_id,
                        layered_shell_section_defs,
                        uniaxial_defs,
                        uniaxial_states,
                        elem_uniaxial_offsets,
                        elem_uniaxial_state_ids,
                    )
                    _append_recorder_row(
                        static_output_files,
                        static_output_buffers,
                        rec.output + "_ele" + String(elem_id) + ".out",
                        values,
                    )
            elif (
                rec.type_tag == RecorderTypeTag.ContactSecondaryForce
                or rec.type_tag == RecorderTypeTag.ContactFrictionForce
                or rec.type_tag == RecorderTypeTag.ContactScalarForce
                or rec.type_tag == RecorderTypeTag.ContactPrimaryForce
            ):
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var e = elem_id_to_index[elem_id]
                    if typed_elements[e].type_tag != ElementTypeTag.BeamContact2D:
                        abort("contact force recorder requires BeamContact2D")
                    ref contact = shell_cache.contacts[shell_cache.contact_index[e]]
                    var values: List[Float64]
                    if rec.type_tag == RecorderTypeTag.ContactSecondaryForce:
                        values = contact.secondary_force()
                    elif rec.type_tag == RecorderTypeTag.ContactFrictionForce:
                        values = contact.friction_force()
                    elif rec.type_tag == RecorderTypeTag.ContactScalarForce:
                        values = contact.contact_force()
                    else:
                        values = contact.primary_force()
                    _append_recorder_row(
                        static_output_files,
                        static_output_buffers,
                        rec.output + "_ele" + String(elem_id) + ".out",
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.ElementForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var f_elem: List[Float64]
                    if elem.type_tag == ElementTypeTag.ForceBeamColumn2d and (
                        typed_sections_by_id[elem.section].type == "FiberSection2d"
                        or typed_sections_by_id[elem.section].hinge_radau.is_defined()
                    ):
                        f_elem = _force_beam_column2d_end_forces_from_basic_state(
                            elem_index,
                            elem,
                            typed_nodes,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                        )
                    else:
                        f_elem = _element_force_global_for_recorder(
                            elem_index,
                            elem,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            typed_nodes,
                            typed_sections_by_id,
                            fiber_section_defs,
                            fiber_section_cells,
                            fiber_section_index_by_id,
                            fiber_section3d_defs,
                            fiber_section3d_cells,
                            fiber_section3d_index_by_id,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            shell_cache,
                            layered_shell_section_defs,
                            force_beam_column3d_scratch,
                        )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _append_recorder_row(
                        static_output_files, static_output_buffers, filename, f_elem
                    )
            elif (
                rec.type_tag == RecorderTypeTag.ElementLocalForce
                or rec.type_tag == RecorderTypeTag.EnvelopeElementLocalForce
            ):
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var values: List[Float64]
                    if (
                        elem.type_tag == ElementTypeTag.ForceBeamColumn2d
                        and typed_sections_by_id[elem.section].type == "FiberSection2d"
                    ):
                        values = _force_beam_column2d_end_forces_from_basic_state(
                            elem_index,
                            elem,
                            typed_nodes,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            local_coordinates=True,
                        )
                    else:
                        values = _element_local_force_for_recorder(
                            elem_index,
                            elem,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            typed_nodes,
                            typed_sections_by_id,
                            fiber_section_defs,
                            fiber_section_cells,
                            fiber_section_index_by_id,
                            fiber_section3d_defs,
                            fiber_section3d_cells,
                            fiber_section3d_index_by_id,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            force_beam_column3d_scratch,
                            shell_cache,
                            rec.local_element_response,
                        )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    if rec.type_tag == RecorderTypeTag.ElementLocalForce:
                        _append_recorder_row(
                            static_output_files,
                            static_output_buffers,
                            filename,
                            values,
                        )
                    else:
                        _update_envelope(
                            filename,
                            values,
                            envelope_files,
                            envelope_min,
                            envelope_max,
                            envelope_abs,
                        )
            elif rec.type_tag == RecorderTypeTag.ElementBasicForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var values = _element_basic_force_for_recorder(
                        elem_index,
                        elem,
                        ndf,
                        u,
                        typed_nodes,
                        uniaxial_defs,
                        uniaxial_state_defs,
                        uniaxial_states,
                        elem_uniaxial_offsets,
                        elem_uniaxial_counts,
                        elem_uniaxial_state_ids,
                        rec.material_stress,
                    )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _append_recorder_row(
                        static_output_files,
                        static_output_buffers,
                        filename,
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.ElementDeformation:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var values = _element_deformation_for_recorder(
                        elem_index,
                        elem,
                        ndf,
                        u,
                        typed_nodes,
                        uniaxial_defs,
                        uniaxial_state_defs,
                        uniaxial_states,
                        elem_uniaxial_offsets,
                        elem_uniaxial_state_ids,
                    )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _append_recorder_row(
                        static_output_files,
                        static_output_buffers,
                        filename,
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.NodeReaction:
                if not sfi_reactions_updated and len(shell_cache.sfi_wall_indices) > 0:
                    _refresh_sfi_reactions(
                        shell_cache.sfi_wall_indices,
                        typed_elements,
                        elem_uniaxial_offsets,
                        elem_uniaxial_state_ids,
                        uniaxial_states,
                        F_int_reaction,
                        reassemble_reactions,
                    )
                    sfi_reactions_updated = True
                for nidx in range(rec.node_count):
                    var node_id = recorder_nodes_pool[rec.node_offset + nidx]
                    var i = id_to_index[node_id]
                    var values: List[Float64] = []
                    values.resize(rec.dof_count, 0.0)
                    for j in range(rec.dof_count):
                        var dof = recorder_dofs_pool[rec.dof_offset + j]
                        require_dof_in_range(dof, ndf, "recorder")
                        var idx = node_dof_index(i, dof, ndf)
                        values[j] = F_int_reaction[idx] - F_step[idx]
                    var filename = rec.output + "_node" + String(node_id) + ".out"
                    _append_recorder_row(
                        static_output_files,
                        static_output_buffers,
                        filename,
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.Drift:
                var i_node = rec.i_node
                var j_node = rec.j_node
                var value = _drift_value(rec, typed_nodes, id_to_index, ndf, u)
                var filename = rec.output + "_i" + String(i_node) + "_j" + String(j_node) + ".out"
                _append_recorder_row(
                    static_output_files,
                    static_output_buffers,
                    filename,
                    [value],
                )
            elif rec.type_tag == RecorderTypeTag.EnvelopeElementForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var f_elem: List[Float64]
                    if elem.type_tag == ElementTypeTag.ForceBeamColumn2d and (
                        typed_sections_by_id[elem.section].type == "FiberSection2d"
                        or typed_sections_by_id[elem.section].hinge_radau.is_defined()
                    ):
                        f_elem = _force_beam_column2d_end_forces_from_basic_state(
                            elem_index,
                            elem,
                            typed_nodes,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                        )
                    else:
                        f_elem = _element_force_global_for_recorder(
                            elem_index,
                            elem,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            typed_nodes,
                            typed_sections_by_id,
                            fiber_section_defs,
                            fiber_section_cells,
                            fiber_section_index_by_id,
                            fiber_section3d_defs,
                            fiber_section3d_cells,
                            fiber_section3d_index_by_id,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            shell_cache,
                            layered_shell_section_defs,
                            force_beam_column3d_scratch,
                        )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _update_envelope(
                        filename,
                        f_elem,
                        envelope_files,
                        envelope_min,
                        envelope_max,
                        envelope_abs,
                    )
            elif (
                rec.type_tag == RecorderTypeTag.SectionForce
                or rec.type_tag == RecorderTypeTag.SectionDeformation
                or rec.type_tag == RecorderTypeTag.SectionFiberStressStrain
            ):
                var want_defo = rec.type_tag == RecorderTypeTag.SectionDeformation
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    for sidx in range(rec.section_count):
                        var sec_no = recorder_sections_pool[rec.section_offset + sidx]
                        var values: List[Float64]
                        if (
                            rec.fiber_material < 0
                            and elem.type_tag == ElementTypeTag.ForceBeamColumn2d
                            and (
                                typed_sections_by_id[elem.section].type == "FiberSection2d"
                                or typed_sections_by_id[elem.section].hinge_radau.is_defined()
                            )
                        ):
                            values = _force_beam_column2d_section_response_from_basic_state(
                                elem_index,
                                elem,
                                sec_no,
                                active_element_load_state.element_loads,
                                active_element_load_state.elem_load_offsets,
                                active_element_load_state.elem_load_pool,
                                1.0,
                                typed_nodes,
                                typed_sections_by_id,
                                fiber_section_defs,
                                fiber_section_index_by_id,
                                elem_uniaxial_offsets,
                                force_basic_offsets,
                                force_basic_counts,
                                force_basic_q,
                                want_defo,
                            )
                        else:
                            values = _section_response_for_recorder(
                                elem_index,
                                elem,
                                sec_no,
                                ndf,
                                u,
                                active_element_load_state.element_loads,
                                active_element_load_state.elem_load_offsets,
                                active_element_load_state.elem_load_pool,
                                1.0,
                                typed_nodes,
                                typed_sections_by_id,
                                fiber_section_defs,
                                fiber_section_cells,
                                fiber_section_index_by_id,
                                fiber_section3d_defs,
                                fiber_section3d_cells,
                                fiber_section3d_index_by_id,
                                uniaxial_defs,
                                uniaxial_states,
                                elem_uniaxial_offsets,
                                elem_uniaxial_counts,
                                elem_uniaxial_state_ids,
                                force_basic_offsets,
                                force_basic_counts,
                                force_basic_q,
                                want_defo,
                                shell_cache.coupled_sections,
                                rec.fiber_material,
                                rec.fiber_y,
                                rec.fiber_z,
                            )
                        var filename = (
                            rec.output + "_ele" + String(elem_id) + "_sec" + String(sec_no) + ".out"
                        )
                        _append_recorder_row(
                            static_output_files,
                            static_output_buffers,
                            filename,
                            values,
                        )
            elif rec.type_tag != RecorderTypeTag.ModalEigen:
                abort("unsupported recorder type")
        step += 1
        if session.enabled and step == step_limit:
            var more_steps = session.continue_steps(
                step,
                load_factor,
                final_load_scale,
                u,
                committed_motion.velocity,
                committed_motion.acceleration,
                uniaxial_states,
                force_basic_q,
                fiber_section_defs,
                fiber_section3d_defs,
                shell_cache,
                force_beam_column3d_scratch,
                static_output_files,
                static_output_buffers,
                envelope_files,
                envelope_min,
                envelope_max,
                envelope_abs,
                not has_explicit_targets and not analysis.step_retry_continue_after_failure,
            )
            step_limit += more_steps
            bulk_steps += more_steps
    _flush_envelope_outputs(
        envelope_files,
        envelope_min,
        envelope_max,
        envelope_abs,
        static_output_files,
        static_output_buffers,
    )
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
    if session.enabled:
        clear(backend)
    return load_scale_derivative * load_factor
