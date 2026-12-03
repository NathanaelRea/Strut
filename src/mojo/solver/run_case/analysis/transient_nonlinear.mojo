from solver.run_case.analysis.transient_state import HHTEndpointHistory
from solver.run_case.commit_limit_curves import commit_limit_surfaces
from tag_types import GeomTransfTag
from solver.run_case.recorder import RecorderMode, RecorderSampler, records_each_algorithm_update
from solver.assembly.context import (
    ActiveElementLoadState,
    AssemblyModel,
    AssemblyScratch,
    AssemblyState,
)
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel
from materials.uniaxial.core import uni_mat_needs_trial_rate, uni_mat_has_trial_damping
from solver.assembly.stiffness_internal_links import (
    matrix_link_inerter_pdelta_tangent,
    matrix_link_rate_pdelta,
)
from solver.assembly.frame_mass import add_frame_mass_sparse, clear_frame_excitation
from solver.run_case.analysis.wall3d_inertia import (
    add_sfi_wall_inertia_correction,
    add_component_inertia_correction,
)
from solver.run_case.analysis.wall3d_rayleigh import (
    capture_wall3d_committed_rayleigh,
    replace_wall3d_rayleigh,
)
from solver.run_case.nonlinear_acceleration import (
    AccelerationOptions,
    apply_tangent_weights,
    is_accelerated_newton,
    is_weighted_newton,
    NewtonTangent,
    SecantHistory,
)
from solver.run_case.nonlinear_line_search import LineSearch, LineSearchKind, LineSearchOptions
from elements.shell_asd_transform import asd_corotational_response
from elements.shell4 import SHELL4_DOFS, SHELL4_MATRIX_SIZE, SHELL4_SCRATCH_SIZE
from solver.assembly.stiffness_internal_surface import _ShellComputeData
from solver.parallel import unsafe_untrack
from std.collections import Array
from solver.run_case.session import SessionProgress, transient_pattern_scale
from solver.run_case.nonlinear_convergence import (
    ConvergenceTestOptions,
    ConvergenceTestState,
    line_search_required,
    nonlinear_test_mode,
    test_needs_updated_residual,
)
from elements.shell_mass import ShellMass
from solver.assembly.shell_mass import (
    add_shell_excitation_mass,
    add_shell_mass_sparse,
    shell_excitation_mass,
)
from solver.run_case.analysis.transient_integrator import KRAlphaOperators, TransientIntegrator
from solver.run_case.analysis.transient_state import TRBDF3History
from std.algorithm import vectorize
from std.collections import Dict, List
from std.memory import bitcast
from elements import (
    ForceBeamColumn2dScratch,
    invalidate_force_beam_column2d_load_cache,
    reset_force_beam_column2d_scratch,
)
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_commit,
    uniaxial_revert_trial,
)
from std.math import sqrt
from std.os import abort
from std.time import perf_counter_ns
from sections import (
    LayeredShellSectionDef,
    fiber_section2d_commit_runtime_all,
    fiber_section2d_revert_trial_runtime_all,
    fiber_section3d_commit_runtime_all,
    fiber_section3d_revert_trial_runtime_all,
)
from std.sys import simd_width_of

from solver.assembly.frame3d_scratch import (
    Frame3dAssemblyScratch,
    invalidate_frame3d_assembly_load_cache,
    reset_frame3d_assembly_scratch,
)
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    clear,
    try_factorize_loaded,
    initialize_symbolic_from_pattern,
    initialize_structure,
    load_pattern_values,
    solve,
)
from solver.assembly.stiffness_internal_bearings import (
    bearing_history_state_ids,
    bearing_update_failed,
)
from solver.assembly import (
    assemble_global_stiffness_and_internal_native_soa,
    assemble_link_stiffness_native,
    assemble_internal_forces_typed_soa,
    assemble_zero_length_damping_history_sparse,
    commit_zero_length_damping,
    assemble_zero_length_damping_sparse,
)
from solver.sparse_pattern import (
    ElementMatrixSink,
    NullMatrixSink,
    SparsePattern,
    SparseAssembler,
    build_elem_free_pool,
    build_reduced_mass_values,
    build_sparse_assembler,
    copy_values,
    link_filtered_values,
    sparse_values_any_nonzero,
    zero_values,
)
from solver.run_case.analysis.modal_damping import build_modal_damping
from solver.run_case.analysis.penalty import PenaltyMPRows
from solver.run_case.analysis.support_motion import SupportKinematics
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.run_case.analysis.regional_rayleigh import assemble_regional_rayleigh
from solver.dof import node_dof_index, require_dof_in_range
from solver.reorder import (
    uses_single_rank_graph_numberer,
    opensees_rcm_node_order,
    single_rank_node_order,
)
from solver.profile import (
    AnalysisProfile,
    PROFILE_FRAME_ASSEMBLE_STIFFNESS,
    PROFILE_FRAME_CONSTRAINTS,
    PROFILE_FRAME_FACTORIZE,
    PROFILE_FRAME_NONLINEAR_ITER,
    PROFILE_FRAME_NONLINEAR_STEP,
    PROFILE_FRAME_RECORDERS,
    PROFILE_FRAME_SOLVE_NONLINEAR,
    PROFILE_FRAME_TIME_SERIES_EVAL,
    PROFILE_FRAME_TRANSIENT_STEP,
    PROFILE_FRAME_UNIAXIAL_COMMIT_ALL,
    PROFILE_FRAME_UNIAXIAL_COPY_RESET,
    PROFILE_FRAME_UNIAXIAL_REVERT_ALL,
    _append_event,
)
from solver.simd_contiguous import (
    copy_float64_contiguous,
    dot_float64_contiguous,
    load_float64_contiguous_simd,
    store_float64_contiguous_simd,
)
from solver.simd_indexed import (
    gather_float64_by_index_simd,
    scatter_float64_by_index_simd,
)
from solver.run_case.input_types import (
    AnalysisInput,
    uses_default_newmark,
    ElementLoadInput,
    ElementInput,
    RayleighInput,
    UniformExcitationInput,
    SolverAttemptInput,
    PrescribedPressureInput,
)
from solver.run_case.load_state import (
    add_uniform_excitation_load,
    set_uniform_excitation_initial_velocity,
    build_active_element_load_state,
    PlainPatternLoads,
    add_plain_pattern_nodal_loads,
    has_plain_pattern_element_loads,
)
from solver.run_case.nonlinear_krylov_qr import krylov_apply_qr_acceleration
from solver.run_case.nonlinear_bfgs import BFGSHistory, bfgs_update_count, is_bfgs
from solver.run_case.nonlinear_krylov import (
    default_krylov_max_dim,
    krylov_apply_acceleration,
)
from solver.time_series import TimeSeriesInput, eval_time_series_input, find_time_series_input

from solver.run_case.helpers import (
    _update_active_nodal_load,
    _copy_uniaxial_states,
    _copy_nonlinear_vector,
    _KrylovHistory,
    _collapse_vector_by_mpc,
    _collapse_vector_by_mpc_reusing,
    _collapse_vector_by_mpc_into,
    _enforce_mpc_values,
    _has_recorder_type,
    _sync_force_beam_column2d_committed_basic_states,
    _write_run_progress_throttled,
)
from tag_types import (
    AnalysisSystemTag,
    AnalysisAlgorithmTag,
    ConstraintHandlerTag,
    NumbererTag,
    ElementTypeTag,
    AnalysisTypeTag,
    IntegratorTypeTag,
    NonlinearAlgorithmMode,
    NonlinearTestTypeTag,
    PatternTypeTag,
    RecorderTypeTag,
    UniMaterialTypeTag,
)


def _can_record_trial_reactions(
    elements: List[ElementInput], uniaxial_defs: List[UniMaterialDef]
) -> Bool:
    # These assembly paths use the same force before and after commit at an
    # unchanged displacement. Other elements may depend on history advanced
    # by commit, or on velocity that a recorder-only sweep does not supply.
    for elem in elements:
        if elem.type_tag == ElementTypeTag.ElasticBeamColumn2d:
            if elem.geom_tag != GeomTransfTag.PDelta:
                return False
        elif elem.type_tag != ElementTypeTag.Truss and elem.type != "zeroLength":
            return False
    for material in uniaxial_defs:
        if (
            (
                material.mat_type != UniMaterialTypeTag.Elastic
                and material.mat_type != UniMaterialTypeTag.Bilin
            )
            or (material.mat_type == UniMaterialTypeTag.Elastic and material.p1 != 0.0)
            or material.fatigue.enabled
            or material.strain_limits
        ):
            return False
    return True


@always_inline
def _has_nonparticipating_link_for_rayleigh(elements: List[ElementInput]) -> Bool:
    for e in range(len(elements)):
        var elem = elements[e].copy()
        if elem.exclude_frame_rayleigh:
            return True
        if elem.type in [
            "zeroLengthND",
            "beamColumnJoint",
            "Joint2D",
            "LagrangeConstraint",
            "AutoConstraint",
        ]:
            return True
        if (
            elem.type_tag == ElementTypeTag.ZeroLengthContact2D
            or elem.type_tag == ElementTypeTag.BeamContact3D
            or elem.type == "BeamContact2Dp"
            or elem.type_tag == ElementTypeTag.ZeroLengthContact3D
            or elem.type_tag == ElementTypeTag.ZeroLengthContactNTS2D
            or elem.type_tag == ElementTypeTag.ZeroLengthInterface2D
            or elem.type_tag == ElementTypeTag.ZeroLengthContactASDimplex
            or elem.type_tag == ElementTypeTag.ASDEmbeddedNode
            or elem.type_tag == ElementTypeTag.PileToe3D
        ):
            return True
        if (
            elem.type_tag == ElementTypeTag.ZeroLength
            or elem.type_tag == ElementTypeTag.TwoNodeLink
            or elem.type == "twoNodeLinkSection"
            or elem.type_tag == ElementTypeTag.Bearing
            or elem.type_tag == ElementTypeTag.Truss
        ) and not elem.do_rayleigh:
            return True
    return False


def _has_linear_material_damping(elements: List[ElementInput]) -> Bool:
    for i in range(len(elements)):
        var elem = elements[i].copy()
        if elem.damp_material_count > 0 or elem.has_viscous_material:
            return True
    return False


def _has_zero_length_dampers(elements: List[ElementInput]) -> Bool:
    for i in range(len(elements)):
        var elem = elements[i].copy()
        if elem.type_tag == ElementTypeTag.ZeroLength and elem.damping_tag >= 0:
            return True
    return False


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
    for i in range(count):
        var p = -dot_float64_contiguous(history_s[i], history_z[i], len(du))
        if abs(p) < eps:
            return
        var scale = (1.0 / p) * dot_float64_contiguous(history_s[i], du, len(du))
        for j in range(len(du)):
            du[j] += (history_s[i][j] + history_z[i][j]) * scale
    var current_p = -dot_float64_contiguous(history_s[count], current_z, len(du))
    if abs(current_p) >= eps:
        var scale = (1.0 / current_p) * dot_float64_contiguous(history_s[count], du, len(du))
        for j in range(len(du)):
            du[j] += (history_s[count][j] + current_z[j]) * scale


def _matrix_link_trial_forces(
    model: AnalysisModel,
    supports: SupportKinematics,
    matrix_link_pdelta: List[Int],
    free: List[Int],
    constrained: List[Bool],
    has_transformation_mpc: Bool,
    u: List[Float64],
    velocity: List[Float64],
    acceleration: List[Float64],
    mut link_rate_acceleration: List[Float64],
    mut link_rate_force: List[Float64],
    mut mpc_force_work: List[Float64],
    mut force_free: List[Float64],
):
    if len(matrix_link_pdelta) == 0:
        return
    ref assembly = model.assembly
    zero_values(link_rate_force, model.total_dofs)
    _scatter_free_vector_to_full(free, acceleration, link_rate_acceleration)
    for i in range(len(supports.dofs)):
        link_rate_acceleration[supports.dofs[i]] = supports.acceleration[i]
    if has_transformation_mpc:
        _enforce_mpc_values(
            link_rate_acceleration,
            constrained,
            model.mpc_slave_dof,
            model.mpc_row_offsets,
            model.mpc_dof_pool,
            model.mpc_coeff_pool,
            len(supports.dofs) > 0,
        )
    for e in matrix_link_pdelta:
        matrix_link_rate_pdelta(
            assembly.typed_elements[e],
            assembly.typed_nodes,
            assembly.ndm,
            assembly.ndf,
            u,
            velocity,
            link_rate_acceleration,
            link_rate_force,
        )
    if has_transformation_mpc:
        _collapse_vector_by_mpc_reusing(
            link_rate_force,
            model.mpc_row_offsets,
            model.mpc_dof_pool,
            model.mpc_coeff_pool,
            mpc_force_work,
        )
    for i in range(len(free)):
        force_free[i] += link_rate_force[free[i]]


def _transient_residual(
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    active_loads: ActiveElementLoadState,
    model: AnalysisModel,
    frame2d_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    u: List[Float64],
    u_f: List[Float64],
    u_n: List[Float64],
    v_n: List[Float64],
    a_n: List[Float64],
    a0: Float64,
    a2: Float64,
    a3: Float64,
    gamma: Float64,
    dt: Float64,
    P_ext_f: List[Float64],
    mut mats: TransientSparseMatrices,
    elem_free_pool: List[Int],
    mut k_flat_scratch: List[Float64],
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    has_transformation_mpc: Bool,
    constrained: List[Bool],
    mpc_coeff_pool: List[Float64],
    free: List[Int],
    free_count: Int,
    t: Float64,
    has_zero_length_dampers: Bool,
    mut v_full: List[Float64],
    mut R_f: List[Float64],
    mut a_trial: List[Float64],
    mut v_trial: List[Float64],
    mut F_zero_length_damp_f: List[Float64],
    use_incremental_newmark: Bool,
    assemble_tangent: Bool,
    mut assembly_scratch: AssemblyScratch,
    mut F_int_full: List[Float64],
    mut F_int_probe: List[Float64],
    mut F_zero_length_damp: List[Float64],
    mut mpc_force_work: List[Float64],
    matrix_link_pdelta: List[Int],
    mut link_rate_acceleration: List[Float64],
    mut link_rate_force: List[Float64],
    integration: TransientIntegrator,
) raises:
    """R_f at the current trial state.

    With `assemble_tangent`, the tangent is assembled into `mats.assembler` and
    the uncollapsed internal force left in `F_int_full`, so the next Newton
    iteration can use them instead of evaluating every element again at the
    same displacement.
    """
    ref assembly_model = model.assembly
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    ref elem_dof_pool = assembly_model.elem_dof_pool
    ref shell_elem_indices = assembly_model.shell_elem_indices
    var node_count = assembly_model.node_count
    var ndf = assembly_model.ndf
    ref shell_cache = assembly_state.shell_cache
    ref mpc_slave_dof = model.mpc_slave_dof
    ref mpc_row_offsets = model.mpc_row_offsets
    ref mpc_dof_pool = model.mpc_dof_pool
    if not use_incremental_newmark:
        _build_trial_state_newmark_simd(u_f, u_n, v_n, a_n, a0, a2, a3, gamma, dt, a_trial, v_trial)
    if len(assembly_state.clients):
        assembly_state.client_accel.resize(len(u), 0.0)
        _scatter_free_vector_to_full(free, a_trial, assembly_state.client_accel)
        if has_transformation_mpc:
            _enforce_mpc_values(
                assembly_state.client_accel,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                len(mats.supports.dofs) > 0,
            )
    _scatter_free_vector_to_full(free, v_trial, v_full)
    if has_transformation_mpc:
        _enforce_mpc_values(
            v_full,
            constrained,
            mpc_slave_dof,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            len(mats.supports.dofs) > 0,
        )
    var capture = mats.has_trial_element_rayleigh
    if assemble_tangent or capture:
        var saved_matrix: List[Float64] = []
        var saved_support: List[Float64] = []
        if not assemble_tangent:
            saved_matrix = mats.assembler.values.copy()
            saved_support = mats.assembler.support_values.copy()
        ref output = (Pointer(to=F_int_full) if assemble_tangent else Pointer(to=F_int_probe))[]
        if not assemble_tangent:
            output.resize(len(u), 0.0)
        mats.assembler.capture_element_rayleigh = capture
        assemble_global_stiffness_and_internal_native_soa(
            assembly_model,
            assembly_state,
            profile,
            active_loads,
            elem_dof_offsets,
            elem_free_pool,
            frame2d_elem_indices,
            quad_elem_indices,
            1.0,
            u,
            force_beam_column2d_scratch,
            force_beam_column3d_scratch,
            assembly_scratch,
            mats.assembler,
            output,
            v_full,
            dt,
            domain_time=t,
            record_events=False,
        )
        mats.assembler.capture_element_rayleigh = False
        if capture:
            _add_element_rayleigh_tangents(
                mats.assembler,
                mats.element_rayleigh,
                1,
                elem_dof_offsets,
                elem_free_pool,
                mats.element_rayleigh_trial,
                mats.element_rayleigh_support_trial,
            )
        if not assemble_tangent:
            mats.assembler.values = saved_matrix^
            mats.assembler.support_values = saved_support^
    else:
        F_int_probe = assemble_internal_forces_typed_soa(
            assembly_model,
            assembly_state,
            active_loads,
            frame2d_elem_indices,
            quad_elem_indices,
            1.0,
            u,
            force_beam_column2d_scratch,
            force_beam_column3d_scratch,
            v_full,
            dt,
            domain_time=t,
        )
    var controlled_v = assembly_state.adapter_trial_free_kinematics(free, v_trial, False)
    var controlled_a = assembly_state.adapter_trial_free_kinematics(free, a_trial, True)
    ref effective_v = controlled_v if len(controlled_v) else v_trial
    ref effective_a = controlled_a if len(controlled_a) else a_trial
    if has_zero_length_dampers:
        F_zero_length_damp.resize(node_count * ndf, 0.0)
        # Only the force is needed here; the tangent is not assembled.
        assemble_zero_length_damping_history_sparse(
            model,
            assembly_state,
            t,
            dt,
            elem_free_pool,
            True,
            False,
            k_flat_scratch,
            mats.assembler,
            F_zero_length_damp,
        )
        if has_transformation_mpc:
            _collapse_vector_by_mpc_reusing(
                F_zero_length_damp,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                mpc_force_work,
            )
        for i in range(free_count):
            F_zero_length_damp_f[i] = F_zero_length_damp[free[i]]
    else:
        for i in range(free_count):
            F_zero_length_damp_f[i] = 0.0
    _matrix_link_trial_forces(
        model,
        mats.supports,
        matrix_link_pdelta,
        free,
        constrained,
        has_transformation_mpc,
        u,
        v_full,
        a_trial,
        link_rate_acceleration,
        link_rate_force,
        mpc_force_work,
        F_zero_length_damp_f,
    )
    ref raw_force = (Pointer(to=F_int_full) if assemble_tangent else Pointer(to=F_int_probe))[]
    if has_transformation_mpc:
        _collapse_vector_by_mpc_into(
            raw_force, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool, mpc_force_work
        )
    ref force = (Pointer(to=mpc_force_work) if has_transformation_mpc else Pointer(to=raw_force))[]
    if len(mats.updating_shell_masses) > 0:
        _update_nonlinear_shell_mass(mats, shell_cache, u)
    if len(mats.asd_initial_tangents) > 0 or len(mats.asd_t3_initial_tangents) > 0:
        _update_asd_initial_stiffness(
            mats,
            shell_cache,
            shell_elem_indices,
            elem_dof_offsets,
            elem_dof_pool,
            elem_free_pool,
            u,
        )
    mats.ssp_quad_up_rayleigh.update(mats.assembler, shell_cache, elem_dof_offsets, elem_free_pool)
    _assemble_transient_residual(
        mats, P_ext_f, force, free, F_zero_length_damp_f, effective_v, effective_a, u_f, R_f
    )
    if integration.endpoint_weighted:
        _weight_hht_endpoint(
            mats, integration.displacement_weight, integration.endpoint_trial_mass_weight(), R_f
        )
        for i in range(len(R_f)):
            R_f[i] += integration.endpoint_residual[i]


def _restore_asd_t3_committed_rayleigh(
    mut mats: TransientSparseMatrices,
    mut shell_cache: SurfaceAssemblyCache,
    shell_indices: List[Int],
    elem_dof_offsets: List[Int],
    elem_free_pool: List[Int],
):
    # ASDShellT3 never calls Element::commitState, so the element's
    # betaKcomm contribution stays at the stiffness captured on activation.
    ref cache = shell_cache.shell
    if len(cache.asd_triangles) == 0:
        return
    swap(mats.assembler.values, mats.k_comm)
    swap(mats.assembler.support_values, mats.support_k_comm)
    var delta = Array[Float64, 18 * 18](fill=0.0)
    for e in shell_indices:
        ref entry = cache.entries[cache.entry_by_element[e]]
        if entry.asd_triangle_index < 0:
            continue
        ref state = cache.asd_triangles[entry.asd_triangle_index]
        if len(state.rayleigh_frozen_tangent) == 0:
            state.rayleigh_frozen_tangent = state.rayleigh_trial_tangent.copy()
            continue
        for i in range(len(delta)):
            delta[i] = state.rayleigh_frozen_tangent[i] - state.rayleigh_trial_tangent[i]
        mats.assembler.add_element_matrix_borrowed(
            e, elem_free_pool, elem_dof_offsets[e], 18, Pointer(to=delta[0]), len(delta)
        )
    swap(mats.assembler.values, mats.k_comm)
    swap(mats.assembler.support_values, mats.support_k_comm)


def _replace_nldkgq_initial_stiffness(
    mut mats: TransientSparseMatrices,
    mut shell_cache: SurfaceAssemblyCache,
    section_defs: List[LayeredShellSectionDef],
    definitions: List[UniMaterialDef],
    mut states: List[UniMaterialState],
    shell_indices: List[Int],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    elem_free_pool: List[Int],
    u: List[Float64],
):
    ref cache = shell_cache.shell
    var kernel = _ShellComputeData(
        unsafe_untrack(section_defs.unsafe_ptr()),
        unsafe_untrack(definitions.unsafe_ptr()),
        unsafe_untrack(states.unsafe_ptr()),
        unsafe_untrack(cache.concrete_states.unsafe_ptr()),
        0.0,
        unsafe_untrack(cache.j2_states.unsafe_ptr()),
        unsafe_untrack(cache.layered_geometry.unsafe_ptr()),
        unsafe_untrack(cache.elastic_matrices.unsafe_ptr()),
        unsafe_untrack(cache.nonlinear.unsafe_ptr()),
        unsafe_untrack(cache.corotational.unsafe_ptr()),
        unsafe_untrack(cache.asd_triangles.unsafe_ptr()),
    )
    swap(mats.assembler.values, mats.k_init)
    swap(mats.assembler.support_values, mats.support_k_init)
    var displacement = Array[Float64, SHELL4_DOFS](fill=0.0)
    var current = Array[Float64, SHELL4_MATRIX_SIZE](fill=0.0)
    var force = Array[Float64, SHELL4_DOFS](fill=0.0)
    var scratch = Array[Float64, SHELL4_SCRATCH_SIZE](fill=0.0)
    for e in shell_indices:
        ref entry = cache.entries[cache.entry_by_element[e]]
        if entry.nonlinear_index < 0:
            continue
        var offset = elem_dof_offsets[e]
        var dof_count = entry.dof_count
        var matrix_size = dof_count * dof_count
        for i in range(dof_count):
            displacement[i] = u[elem_dof_pool[offset + i]]
        _ = kernel.evaluate_special[True](
            entry,
            Pointer(to=displacement[0]),
            Pointer(to=current[0]),
            Pointer(to=force[0]),
            Pointer(to=scratch[0]),
        )
        # ShellNLDKGQ caches its first initial stiffness and omits the
        # initial-stress part of the tangent while forming it.
        ref initial = cache.nonlinear[entry.nonlinear_index].initial_stiffness
        if len(initial) == 0:
            initial.resize(SHELL4_MATRIX_SIZE, 0.0)
            _ = kernel.evaluate_special[True, True](
                entry,
                Pointer(to=displacement[0]),
                initial.unsafe_ptr(),
                Pointer(to=force[0]),
                Pointer(to=scratch[0]),
            )
        for i in range(matrix_size):
            current[i] = initial[i] - current[i]
        mats.assembler.add_element_matrix_borrowed(
            e, elem_free_pool, offset, dof_count, Pointer(to=current[0]), matrix_size
        )
    swap(mats.assembler.values, mats.k_init)
    swap(mats.assembler.support_values, mats.support_k_init)


def _update_asd_initial_stiffness[
    capture: Bool = False
](
    mut mats: TransientSparseMatrices,
    mut shell_cache: SurfaceAssemblyCache,
    shell_indices: List[Int],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    elem_free_pool: List[Int],
    u: List[Float64],
):
    ref cache = shell_cache.shell
    var displacement = Array[Float64, SHELL4_DOFS](fill=0.0)
    var local = Array[Float64, SHELL4_DOFS](fill=0.0)
    var force = Array[Float64, SHELL4_DOFS](fill=0.0)
    var current = Array[Float64, SHELL4_MATRIX_SIZE](fill=0.0)
    swap(mats.assembler.values, mats.k_init)
    swap(mats.assembler.support_values, mats.support_k_init)
    for e in shell_indices:
        ref entry = cache.entries[cache.entry_by_element[e]]
        if entry.asd_triangle_index >= 0:
            var triangle = entry.asd_triangle_index
            ref state = cache.asd_triangles[triangle]
            ref previous = mats.asd_t3_initial_tangents[triangle]
            var delta = Array[Float64, 18 * 18](fill=0.0)
            for i in range(len(delta)):
                delta[i] = state.rayleigh_trial_tangent[i] - previous[i]
                previous[i] = state.rayleigh_trial_tangent[i]
            comptime if not capture:
                var offset = elem_dof_offsets[e]
                mats.assembler.add_element_matrix_borrowed(
                    e, elem_free_pool, offset, 18, Pointer(to=delta[0]), len(delta)
                )
                if mats.use_k_init_damp:
                    swap(mats.assembler.values, mats.k_init_damp)
                    var support_count = mats.assembler.support_count
                    mats.assembler.support_count = 0
                    mats.assembler.add_element_matrix_borrowed(
                        e, elem_free_pool, offset, 18, Pointer(to=delta[0]), len(delta)
                    )
                    mats.assembler.support_count = support_count
                    swap(mats.assembler.values, mats.k_init_damp)
            continue
        var index = entry.corotational_index
        if index < 0:
            continue
        var offset = elem_dof_offsets[e]
        for i in range(SHELL4_DOFS):
            displacement[i] = u[elem_dof_pool[offset + i]]
        var frame = cache.corotational[index].local_displacement(
            Pointer(to=displacement[0]), Pointer(to=local[0])
        )
        asd_corotational_response[True](
            frame,
            Pointer(to=local[0]),
            cache.elastic_matrices.unsafe_ptr().unsafe_offset(entry.offset),
            Pointer(to=current[0]),
            Pointer(to=force[0]),
        )
        ref previous = mats.asd_initial_tangents[index]
        comptime if capture:
            previous = current.copy()
        else:
            for i in range(SHELL4_MATRIX_SIZE):
                var delta = current[i] - previous[i]
                previous[i] = current[i]
                current[i] = delta
            mats.assembler.add_element_matrix_borrowed(
                e, elem_free_pool, offset, SHELL4_DOFS, Pointer(to=current[0]), SHELL4_MATRIX_SIZE
            )
            if mats.use_k_init_damp:
                swap(mats.assembler.values, mats.k_init_damp)
                # The support contribution is independent of the link filter.
                var support_count = mats.assembler.support_count
                mats.assembler.support_count = 0
                mats.assembler.add_element_matrix_borrowed(
                    e,
                    elem_free_pool,
                    offset,
                    SHELL4_DOFS,
                    Pointer(to=current[0]),
                    SHELL4_MATRIX_SIZE,
                )
                mats.assembler.support_count = support_count
                swap(mats.assembler.values, mats.k_init_damp)
    swap(mats.assembler.values, mats.k_init)
    swap(mats.assembler.support_values, mats.support_k_init)


def _update_nonlinear_shell_mass(
    mut mats: TransientSparseMatrices, shell_cache: SurfaceAssemblyCache, u: List[Float64]
):
    var deltas: List[ShellMass] = []
    for i in range(len(mats.updating_shell_masses)):
        ref mass = mats.updating_shell_masses[i]
        ref entry = shell_cache.shell.entries[shell_cache.shell.entry_by_element[mass.element]]
        ref state = shell_cache.shell.nonlinear[entry.nonlinear_index]
        var weights = state.mass_weights(u, mass.dofs, mass.rho_area)
        var delta = mass.copy()
        var changed = False
        for j in range(16):
            delta.weights[j] = weights[j] - mass.weights[j]
            changed = changed or delta.weights[j] != 0.0
        if changed:
            deltas.append(delta^)
            mass.weights = weights^
    if len(deltas) == 0:
        return
    var tangent_support = mats.assembler.support_values.copy()
    zero_values(mats.assembler.support_values, len(tangent_support))
    add_shell_mass_sparse(deltas, mats.assembler, mats.mass)
    for i in range(len(mats.support_mass)):
        mats.support_mass[i] += mats.assembler.support_values[i]
    if len(mats.mass_rayleigh) > 0:
        zero_values(mats.assembler.support_values, len(tangent_support))
        add_shell_mass_sparse(deltas, mats.assembler, mats.mass_rayleigh)
        for i in range(len(mats.support_mass_rayleigh)):
            mats.support_mass_rayleigh[i] += mats.assembler.support_values[i]
    mats.assembler.support_values = tangent_support^


def _add_element_rayleigh_tangents(
    mut assembler: SparseAssembler,
    overrides: List[Tuple[Int, SIMD[DType.float64, 4]]],
    component: Int,
    offsets: List[Int],
    free_pool: List[Int],
    mut values: List[Float64],
    mut supports: List[Float64],
):
    if not len(overrides):
        return
    swap(assembler.values, values)
    swap(assembler.support_values, supports)
    if component != 2:
        assembler.zero_matrix()
    for i in range(len(overrides)):
        var entry = overrides[i]
        var scale = entry[1][component]
        if scale == 0.0:
            continue
        var element = entry[0]
        var tangent = assembler.element_rayleigh_tangents[i].copy()
        for j in range(len(tangent)):
            tangent[j] *= scale
        var offset = offsets[element]
        assembler.add_element_matrix_flat(
            element, free_pool, offset, offsets[element + 1] - offset, tangent
        )
    swap(assembler.values, values)
    swap(assembler.support_values, supports)


def _prepare_element_rayleigh(
    mut mats: TransientSparseMatrices,
    model: AnalysisModel,
    assembly_state: AssemblyState,
    rayleigh: RayleighInput,
    offsets: List[Int],
    free_pool: List[Int],
) -> Tuple[Bool, Bool, Bool]:
    if not len(rayleigh.element_factors):
        return (False, False, False)
    ref assembly = model.assembly
    ref elements = assembly.typed_elements
    ref ids = assembly.elem_id_to_index
    var global_factors = SIMD[DType.float64, 4](
        rayleigh.alpha_m, rayleigh.beta_k, rayleigh.beta_k_init, rayleigh.beta_k_comm
    )
    var use_current = False
    var use_initial = False
    var use_committed = False
    mats.assembler.element_rayleigh_index.resize(len(elements), -1)
    var mass_matrices: List[List[Float64]] = []
    for override in rayleigh.element_factors:
        if override.tag < 0 or override.tag >= len(ids) or ids[override.tag] < 0:
            abort("Rayleigh damping element not found")
        var element = ids[override.tag]
        ref elem = elements[element]
        if (
            elem.type_tag == ElementTypeTag.Truss or elem.type_tag == ElementTypeTag.ZeroLength
        ) and not elem.do_rayleigh:
            continue
        var delta = override.factors - global_factors
        if delta[0] == 0.0 and delta[1] == 0.0 and delta[2] == 0.0 and delta[3] == 0.0:
            continue
        var width = offsets[element + 1] - offsets[element]
        mats.assembler.element_rayleigh_index[element] = len(mats.element_rayleigh)
        mats.assembler.element_rayleigh_tangents.append(
            List[Float64](length=width * width, fill=0.0)
        )
        mats.element_rayleigh.append((element, delta))
        use_current = use_current or delta[1] != 0.0
        use_initial = use_initial or delta[2] != 0.0
        use_committed = use_committed or delta[3] != 0.0
        var mass: List[Float64] = []
        if delta[0] != 0.0 and elem.rho != 0.0:
            for i in range(len(assembly_state.shell_cache.frame_masses)):
                ref entry = assembly_state.shell_cache.frame_masses[i]
                if entry.element == element:
                    mass = entry.matrix.copy()
                    break
            if not len(mass) and elem.type_tag == ElementTypeTag.ElasticBeamColumn2d:
                ref a = assembly.typed_nodes[elem.node_index_1]
                ref b = assembly.typed_nodes[elem.node_index_2]
                var x = b.x - a.x
                var y = b.y - a.y
                var lump = elem.rho * sqrt(x * x + y * y) / 2.0
                mass.resize(width * width, 0.0)
                for i in [0, 1, 3, 4]:
                    mass[i * width + i] = lump
        for i in range(len(mass)):
            mass[i] *= delta[0]
        mass_matrices.append(mass^)
    if not len(mats.element_rayleigh):
        return (False, False, False)
    var support_count = len(mats.assembler.support_values)
    mats.element_rayleigh_fixed.resize(mats.nnz(), 0.0)
    mats.element_rayleigh_trial.resize(mats.nnz(), 0.0)
    mats.element_rayleigh_committed.resize(mats.nnz(), 0.0)
    mats.element_rayleigh_support_fixed.resize(support_count, 0.0)
    mats.element_rayleigh_support_trial.resize(support_count, 0.0)
    mats.element_rayleigh_support_committed.resize(support_count, 0.0)
    swap(mats.assembler.values, mats.element_rayleigh_fixed)
    swap(mats.assembler.support_values, mats.element_rayleigh_support_fixed)
    for i in range(len(mats.element_rayleigh)):
        if not len(mass_matrices[i]):
            continue
        var element = mats.element_rayleigh[i][0]
        var offset = offsets[element]
        mats.assembler.add_element_matrix_flat(
            element, free_pool, offset, offsets[element + 1] - offset, mass_matrices[i]
        )
    swap(mats.assembler.values, mats.element_rayleigh_fixed)
    swap(mats.assembler.support_values, mats.element_rayleigh_support_fixed)
    return (use_current, use_initial, use_committed)


def _assemble_transient_residual(
    mut mats: TransientSparseMatrices,
    P_ext_f: List[Float64],
    F_int: List[Float64],
    free: List[Int],
    F_zero_length_damp_f: List[Float64],
    v_trial: List[Float64],
    a_trial: List[Float64],
    u_f: List[Float64],
    mut R_f: List[Float64],
    omit_inertia_and_damping: Bool = False,
):
    """R = P - F_int - F_damper - C v - M a over the free equations."""
    if omit_inertia_and_damping:
        for i in range(len(free)):
            R_f[i] = P_ext_f[i] - F_int[free[i]]
        mats.penalty.subtract_force(u_f, R_f)
        return
    mats.compute_damping_force(v_trial)
    mats.compute_inertia_force(a_trial)
    for i in range(len(free)):
        R_f[i] = (
            P_ext_f[i]
            - F_int[free[i]]
            - F_zero_length_damp_f[i]
            - mats.damping_force[i]
            - mats.inertia_force[i]
        )
    mats.penalty.subtract_force(u_f, R_f)
    if len(mats.supports.dofs) > 0:
        mats.supports.subtract_force(
            mats.element_rayleigh_support_fixed, mats.supports.velocity, 1.0, R_f
        )
        mats.supports.subtract_force(
            mats.element_rayleigh_support_trial, mats.supports.velocity, 1.0, R_f
        )
        mats.supports.subtract_force(
            mats.element_rayleigh_support_committed, mats.supports.velocity, 1.0, R_f
        )
        mats.supports.subtract_force(
            mats.support_k_current, mats.supports.velocity, mats.beta_k, R_f
        )
        mats.supports.subtract_force(
            mats.support_k_init, mats.supports.velocity, mats.beta_k_init, R_f
        )
        mats.supports.subtract_force(
            mats.support_k_comm, mats.supports.velocity, mats.beta_k_comm, R_f
        )
        mats.supports.subtract_force(
            mats.support_lysmer_stiffness,
            mats.supports.velocity,
            -(mats.beta_k + mats.beta_k_init + mats.beta_k_comm),
            R_f,
        )
        mats.supports.subtract_force(
            mats.support_mass_rayleigh, mats.supports.velocity, mats.alpha_m, R_f
        )
        mats.supports.subtract_force(
            mats.ssp_quad_up_rayleigh.support_values, mats.supports.velocity, 1.0, R_f
        )
        if mats.has_c_zero_length:
            mats.supports.subtract_force(mats.support_c_material, mats.supports.velocity, 1.0, R_f)
        mats.supports.subtract_force(mats.support_c_boundary, mats.supports.velocity, 1.0, R_f)
        mats.supports.subtract_force(mats.support_mass, mats.supports.acceleration, 1.0, R_f)
        if len(mats.support_inertia_correction) > 0:
            mats.supports.subtract_force(
                mats.support_inertia_correction, mats.supports.acceleration, 1.0, R_f
            )


def _weight_hht_endpoint(
    mats: TransientSparseMatrices,
    force_weight: Float64,
    mass_weight: Float64,
    mut residual: List[Float64],
):
    var mass_correction = force_weight - mass_weight
    for i in range(len(residual)):
        residual[i] = force_weight * residual[i] + mass_correction * mats.inertia_force[i]
    if len(mats.supports.dofs) > 0:
        mats.supports.subtract_force(
            mats.support_mass, mats.supports.acceleration, -mass_correction, residual
        )
        if len(mats.support_inertia_correction) > 0:
            mats.supports.subtract_force(
                mats.support_inertia_correction,
                mats.supports.acceleration,
                -mass_correction,
                residual,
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


@always_inline
def _scatter_free_vector_to_full_simd_impl[
    width: Int
](free: List[Int], src: List[Float64], mut dst: List[Float64]):
    var n = len(free)

    def scatter_chunk[chunk: Int](i: Int) {ref}:
        var src_vec = load_float64_contiguous_simd[chunk](src, i)
        scatter_float64_by_index_simd[chunk](free, i, dst, src_vec)

    vectorize[width](n, scatter_chunk)


@always_inline
def _scatter_free_vector_to_full(free: List[Int], src: List[Float64], mut dst: List[Float64]):
    _scatter_free_vector_to_full_simd_impl[simd_width_of[DType.float64]()](free, src, dst)


@always_inline
def _gather_from_free_simd_impl[
    width: Int
](free: List[Int], src: List[Float64], mut dst: List[Float64]):
    var n = len(free)

    def gather_chunk[chunk: Int](i: Int) {ref}:
        var gathered_vec = gather_float64_by_index_simd[chunk](free, i, src)
        store_float64_contiguous_simd[chunk](dst, i, gathered_vec)

    vectorize[width](n, gather_chunk)


@always_inline
def _gather_from_free_simd(free: List[Int], src: List[Float64], mut dst: List[Float64]):
    _gather_from_free_simd_impl[simd_width_of[DType.float64]()](free, src, dst)


@always_inline
def _build_trial_state_newmark_simd_impl[
    width: Int
](
    u_f: List[Float64],
    u_n: List[Float64],
    v_n: List[Float64],
    a_n: List[Float64],
    a0: Float64,
    a2: Float64,
    a3: Float64,
    gamma: Float64,
    dt: Float64,
    mut a_trial: List[Float64],
    mut v_trial: List[Float64],
):
    var n = len(u_f)
    var one_minus_gamma = 1.0 - gamma

    def build_chunk[chunk: Int](i: Int) {imm, mut a_trial, mut v_trial}:
        var u_curr = load_float64_contiguous_simd[chunk](u_f, i)
        var u_prev = load_float64_contiguous_simd[chunk](u_n, i)
        var v_prev = load_float64_contiguous_simd[chunk](v_n, i)
        var a_prev = load_float64_contiguous_simd[chunk](a_n, i)
        var a_next = (
            SIMD[DType.float64, chunk](a0) * (u_curr - u_prev)
            - SIMD[DType.float64, chunk](a2) * v_prev
            - SIMD[DType.float64, chunk](a3) * a_prev
        )
        var v_next = v_prev + SIMD[DType.float64, chunk](dt) * (
            SIMD[DType.float64, chunk](one_minus_gamma) * a_prev
            + SIMD[DType.float64, chunk](gamma) * a_next
        )
        store_float64_contiguous_simd[chunk](a_trial, i, a_next)
        store_float64_contiguous_simd[chunk](v_trial, i, v_next)

    vectorize[width](n, build_chunk)


@always_inline
def _build_trial_state_newmark_simd(
    u_f: List[Float64],
    u_n: List[Float64],
    v_n: List[Float64],
    a_n: List[Float64],
    a0: Float64,
    a2: Float64,
    a3: Float64,
    gamma: Float64,
    dt: Float64,
    mut a_trial: List[Float64],
    mut v_trial: List[Float64],
):
    _build_trial_state_newmark_simd_impl[simd_width_of[DType.float64]()](
        u_f, u_n, v_n, a_n, a0, a2, a3, gamma, dt, a_trial, v_trial
    )


@always_inline
def _update_post_step_newmark_simd_impl[
    width: Int
](
    u_f: List[Float64],
    u_n: List[Float64],
    v_n: List[Float64],
    a_n: List[Float64],
    a0: Float64,
    a2: Float64,
    a3: Float64,
    gamma: Float64,
    dt: Float64,
    mut v_f: List[Float64],
    mut a_f: List[Float64],
):
    var n = len(u_f)
    var one_minus_gamma = 1.0 - gamma

    def update_chunk[chunk: Int](i: Int) {imm, mut a_f, mut v_f}:
        var u_curr = load_float64_contiguous_simd[chunk](u_f, i)
        var u_prev = load_float64_contiguous_simd[chunk](u_n, i)
        var v_prev = load_float64_contiguous_simd[chunk](v_n, i)
        var a_prev = load_float64_contiguous_simd[chunk](a_n, i)
        var a_next = (
            SIMD[DType.float64, chunk](a0) * (u_curr - u_prev)
            - SIMD[DType.float64, chunk](a2) * v_prev
            - SIMD[DType.float64, chunk](a3) * a_prev
        )
        var v_next = v_prev + SIMD[DType.float64, chunk](dt) * (
            SIMD[DType.float64, chunk](one_minus_gamma) * a_prev
            + SIMD[DType.float64, chunk](gamma) * a_next
        )
        store_float64_contiguous_simd[chunk](a_f, i, a_next)
        store_float64_contiguous_simd[chunk](v_f, i, v_next)

    vectorize[width](n, update_chunk)


@always_inline
def _update_post_step_newmark_simd(
    u_f: List[Float64],
    u_n: List[Float64],
    v_n: List[Float64],
    a_n: List[Float64],
    a0: Float64,
    a2: Float64,
    a3: Float64,
    gamma: Float64,
    dt: Float64,
    mut v_f: List[Float64],
    mut a_f: List[Float64],
):
    _update_post_step_newmark_simd_impl[simd_width_of[DType.float64]()](
        u_f, u_n, v_n, a_n, a0, a2, a3, gamma, dt, v_f, a_f
    )


def _transient_nonlinear_algorithm_mode(
    algorithm_tag: Int, algorithm: String, label: String
) -> Int:
    if algorithm_tag == AnalysisAlgorithmTag.Newton or algorithm == "Linear":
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
        or is_bfgs(algorithm_tag)
        or algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch
        or algorithm_tag == AnalysisAlgorithmTag.KrylovNewton
        or is_accelerated_newton(algorithm_tag)
        or is_weighted_newton(algorithm_tag)
    ):
        # These algorithms still use Newton tangents, but add their own
        # per-iteration correction logic below.
        return NonlinearAlgorithmMode.Newton
    abort("unsupported " + label + " algorithm: " + algorithm)


def _append_transient_solver_attempt(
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
    retry_algorithm_modes.append(
        _transient_nonlinear_algorithm_mode(algorithm_tag, algorithm, label)
    )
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


def _append_transient_solver_attempt_from_input(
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
    _append_transient_solver_attempt(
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


def _collect_transient_solver_chain(
    analysis: AnalysisInput,
    analysis_solver_chain_pool: List[SolverAttemptInput],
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
        _append_transient_solver_attempt_from_input(
            analysis_solver_chain_pool[analysis.solver_chain_offset + i],
            "transient_nonlinear solver_chain",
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
        _append_transient_solver_attempt(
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
            "transient_nonlinear primary",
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
    if analysis.has_solver_chain_override or len(retry_algorithm_modes) != 1:
        return
    if retry_algorithm_modes[0] == NonlinearAlgorithmMode.Newton or is_bfgs(
        retry_algorithm_tags[0]
    ):
        return
    _append_transient_solver_attempt(
        "Newton",
        AnalysisAlgorithmTag.Newton,
        0,
        LineSearchOptions(LineSearchKind.InitialInterpolated, 0.8, 10, 0.1, 10.0, 1),
        AccelerationOptions(),
        0,
        analysis.test_type,
        analysis.test_type_tag,
        analysis.test_options,
        retry_max_iters[0],
        retry_tols[0],
        "transient_nonlinear auto_fallback",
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


def _assemble_link_filter_pair(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut mats: TransientSparseMatrices,
    u: List[Float64],
    elem_free_pool: List[Int],
    mut F_link_scratch: List[Float64],
):
    """Assemble all-link and Rayleigh-participating-link tangents into
    `mats.k_link_all` / `mats.k_link_rayleigh` (assembler target restored)."""
    ref typed_elements = assembly_model.typed_elements
    ref shell_cache = assembly_state.shell_cache
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    var support_tangent = mats.assembler.support_values.copy()
    swap(mats.assembler.values, mats.k_link_all)
    assemble_link_stiffness_native(
        assembly_model,
        assembly_state,
        u,
        elem_dof_offsets,
        elem_free_pool,
        False,
        mats.assembler,
        F_link_scratch,
    )
    shell_cache.continuum.add_nonrayleigh_stiffness(
        typed_elements,
        elem_dof_offsets,
        elem_free_pool,
        mats.assembler,
    )
    mats.assembler.add_excluded_frame_tangents(elem_dof_offsets, elem_free_pool)
    var matrix: List[Float64] = []
    for e in shell_cache.zero_length_contact_elements:
        if typed_elements[e].type_tag == ElementTypeTag.ASDEmbeddedNode:
            mats.assembler.add_element_matrix_flat(
                e,
                elem_free_pool,
                elem_dof_offsets[e],
                typed_elements[e].dof_count,
                shell_cache.penalty_matrices[shell_cache.penalty_matrix_index[e]],
            )
            continue
        if (
            typed_elements[e].type_tag == ElementTypeTag.ZeroLengthContactNTS2D
            or typed_elements[e].type_tag == ElementTypeTag.ZeroLengthInterface2D
        ):
            _ = shell_cache.evaluate_segment_contact(e, u, True, matrix)
        else:
            _ = shell_cache.evaluate_zero_length_contact(e, u, True, matrix)
        mats.assembler.add_element_matrix_flat(
            e, elem_free_pool, elem_dof_offsets[e], typed_elements[e].dof_count, matrix
        )
    for e in shell_cache.beam_contact_3d_elements:
        if typed_elements[e].type == "BeamContact3Dp":
            ref contact = shell_cache.beam_contacts_3d[shell_cache.beam_contact_3d_index[e]]
            _ = contact.evaluate(u, shell_cache.contact_friction, True, matrix)
            mats.assembler.add_element_matrix_flat(
                e, elem_free_pool, elem_dof_offsets[e], typed_elements[e].dof_count, matrix
            )
    for index in range(len(shell_cache.contacts)):
        var e = shell_cache.contacts[index].element
        if typed_elements[e].type == "BeamContact2Dp":
            _ = shell_cache.evaluate_contact(e, u, True, matrix)
            mats.assembler.add_element_matrix_flat(
                e, elem_free_pool, elem_dof_offsets[e], typed_elements[e].dof_count, matrix
            )
    for e in shell_cache.pile_toe_elements:
        mats.assembler.add_element_matrix_flat(
            e,
            elem_free_pool,
            elem_dof_offsets[e],
            6,
            shell_cache.penalty_matrices[shell_cache.penalty_matrix_index[e]],
        )
    swap(mats.assembler.values, mats.k_link_all)
    var support_link_all = mats.assembler.support_values.copy()
    swap(mats.assembler.values, mats.k_link_rayleigh)
    assemble_link_stiffness_native(
        assembly_model,
        assembly_state,
        u,
        elem_dof_offsets,
        elem_free_pool,
        True,
        mats.assembler,
        F_link_scratch,
    )
    swap(mats.assembler.values, mats.k_link_rayleigh)
    for i in range(len(support_tangent)):
        support_tangent[i] += mats.assembler.support_values[i] - support_link_all[i]
    mats.assembler.support_values = support_tangent^


def _set_asd_t3_damping_step(
    mut surface: SurfaceAssemblyCache,
    time: Float64,
    dt: Float64,
    time_series: List[TimeSeriesInput],
    time_series_values: List[Float64],
    time_series_times: List[Float64],
    retain_force: Bool = False,
) raises:
    if not surface.shell.has_damped_asd_t3:
        return
    for i in range(len(surface.shell.asd_triangles)):
        ref state = surface.shell.asd_triangles[i]
        if len(state.damping) == 0:
            continue
        ref damping = state.damping[0]
        var factor = 1.0
        if dt > 0.0 and damping.factor_series >= 0:
            factor = eval_time_series_input(
                time_series[damping.factor_series], time, time_series_values, time_series_times
            )
        damping.set_step(dt, time, factor, retain_force)


def run_transient_nonlinear(
    model: AnalysisModel,
    mut domain: AnalysisDomain,
    mut profile: AnalysisProfile,
    analysis: AnalysisInput,
    prescribed_pressures: List[PrescribedPressureInput],
    penalty_sp_dofs: List[Int],
    penalty_sp_values: List[Float64],
    steps: Int,
    ts_index: Int,
    analysis_solver_chain_pool: List[SolverAttemptInput],
    rayleigh: RayleighInput,
    pattern_type: String,
    pattern_type_tag: Int,
    uniform_excitations: List[UniformExcitationInput],
    rayleigh_alpha_m: Float64,
    rayleigh_beta_k: Float64,
    rayleigh_beta_k_init: Float64,
    rayleigh_beta_k_comm: Float64,
    const_element_loads: List[ElementLoadInput],
    pattern_element_loads: List[ElementLoadInput],
    F_const: List[Float64],
    F_pattern: List[Float64],
    mut transient_output_files: List[String],
    mut transient_output_buffers: List[String],
    progress_path: String,
    progress_stage_number: Int,
    progress_stage_count: Int,
    mut progress_last_ns: Int,
    mut session: SessionProgress,
    additional_plain_loads: List[PlainPatternLoads] = [],
) raises:
    ref transient_state = domain.transient_state
    ref penalty_mp_rows = model.penalty_mp_rows
    ref time_series = model.time_series
    ref time_series_values = model.time_series_values
    ref time_series_times = model.time_series_times
    ref nodal_masses = model.nodal_masses
    ref typed_nodes = model.assembly.typed_nodes
    ref typed_elements = model.assembly.typed_elements
    ref node_x = model.assembly.node_x
    ref node_y = model.assembly.node_y
    ref elem_dof_offsets = model.assembly.elem_dof_offsets
    ref elem_dof_pool = model.assembly.elem_dof_pool
    ref elem_type_tags = model.assembly.elem_type_tags
    ref elem_geom_tags = model.assembly.elem_geom_tags
    ref frame2d_elem_indices = model.assembly.frame2d_elem_indices
    ref zero_length_elem_indices = model.assembly.zero_length_elem_indices
    ref two_node_link_elem_indices = model.assembly.two_node_link_elem_indices
    ref quad_elem_indices = model.assembly.quad_elem_indices
    ref shell_elem_indices = model.assembly.shell_elem_indices
    ref typed_sections_by_id = model.assembly.typed_sections_by_id
    ref id_to_index = model.assembly.id_to_index
    var node_count = model.assembly.node_count
    var ndf = model.assembly.ndf
    var ndm = model.assembly.ndm
    var total_dofs = model.total_dofs
    ref u = domain.u
    ref uniaxial_defs = model.assembly.uniaxial_defs
    ref uniaxial_state_defs = model.assembly.uniaxial_state_defs
    ref uniaxial_states = domain.assembly.uniaxial_states
    ref elem_uniaxial_offsets = model.assembly.elem_uniaxial_offsets
    ref elem_uniaxial_counts = model.assembly.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = model.assembly.elem_uniaxial_state_ids
    ref force_basic_offsets = model.assembly.force_basic_offsets
    ref force_basic_counts = model.assembly.force_basic_counts
    ref force_basic_q = domain.assembly.force_basic_q
    ref M_total = model.M_total
    ref M_rayleigh_total = model.M_rayleigh_total
    ref base_free = model.free
    ref recorders = model.recorders
    ref recorder_nodes_pool = model.recorder_nodes_pool
    ref recorder_elements_pool = model.recorder_elements_pool
    ref recorder_dofs_pool = model.recorder_dofs_pool
    ref recorder_sections_pool = model.recorder_sections_pool
    ref elem_id_to_index = model.assembly.elem_id_to_index
    ref fiber_section_defs = domain.assembly.fiber_section_defs
    ref fiber_section_cells = model.assembly.fiber_section_cells
    ref fiber_section_index_by_id = model.assembly.fiber_section_index_by_id
    ref fiber_section3d_defs = domain.assembly.fiber_section3d_defs
    ref fiber_section3d_cells = model.assembly.fiber_section3d_cells
    ref fiber_section3d_index_by_id = model.assembly.fiber_section3d_index_by_id
    ref layered_shell_section_defs = model.assembly.layered_shell_section_defs
    ref shell_cache = domain.assembly.shell_cache
    var base_has_transformation_mpc = model.has_transformation_mpc
    ref mpc_slave_dof = model.mpc_slave_dof
    ref mpc_row_offsets = model.mpc_row_offsets
    ref mpc_dof_pool = model.mpc_dof_pool
    ref mpc_coeff_pool = model.mpc_coeff_pool
    ref constrained = model.constrained
    var do_profile = profile.enabled
    var t0 = profile.t0
    ref events = profile.events
    ref events_need_comma = profile.events_need_comma
    var frame_assemble_stiffness = PROFILE_FRAME_ASSEMBLE_STIFFNESS
    var frame_solve_nonlinear = PROFILE_FRAME_SOLVE_NONLINEAR
    var frame_nonlinear_step = PROFILE_FRAME_NONLINEAR_STEP
    var frame_nonlinear_iter = PROFILE_FRAME_NONLINEAR_ITER
    var frame_time_series_eval = PROFILE_FRAME_TIME_SERIES_EVAL
    var frame_constraints = PROFILE_FRAME_CONSTRAINTS
    var frame_recorders = PROFILE_FRAME_RECORDERS
    var frame_factorize = PROFILE_FRAME_FACTORIZE
    var frame_transient_step = PROFILE_FRAME_TRANSIENT_STEP
    var frame_uniaxial_revert_all = PROFILE_FRAME_UNIAXIAL_REVERT_ALL
    var frame_uniaxial_commit_all = PROFILE_FRAME_UNIAXIAL_COMMIT_ALL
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
        "transient_nonlinear",
        progress_stage_number,
        progress_stage_count,
        0,
        steps,
        progress_last_ns,
    )
    var assembly_scratch = AssemblyScratch()
    var force_beam_column2d_scratch = ForceBeamColumn2dScratch()

    var dt = analysis.dt
    var matrix_only = analysis.integrator_tag == IntegratorTypeTag.GimmeMCK
    var adaptive = Bool(analysis.variable_time_step)
    var target_time_increment = Float64(steps) * dt
    var current_time_increment = 0.0
    var next_dt = dt
    if dt <= 0.0 and not matrix_only:
        abort("transient_nonlinear requires dt > 0")
    if (
        pattern_type_tag != PatternTypeTag.Plain
        and pattern_type_tag != PatternTypeTag.UniformExcitation
    ):
        abort("unsupported pattern type: " + pattern_type)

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
    _collect_transient_solver_chain(
        analysis,
        analysis_solver_chain_pool,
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
        abort("transient_nonlinear solver_chain must contain at least one attempt")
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

    var standard_newmark = uses_default_newmark(analysis)
    var one_correction = analysis.algorithm == "Linear" or (
        not standard_newmark and analysis.type_tag == AnalysisTypeTag.TransientLinear
    )
    var gamma = analysis.integrator_gamma
    var beta = analysis.integrator_beta
    if standard_newmark and beta <= 0.0:
        abort("Newmark beta must be > 0")
    for i in range(len(shell_cache.pml_elements)):
        ref entry = shell_cache.pml_elements[i]
        if len(entry.integral) > 0 and not standard_newmark:
            abort("viscous PML histories require displacement-form Newmark")
        entry.configure_3d_rayleigh(
            rayleigh_alpha_m, max(rayleigh_beta_k, rayleigh_beta_k_init, rayleigh_beta_k_comm)
        )
        entry.form_tangent(dt)

    var use_penalty = analysis.constraints_tag == ConstraintHandlerTag.Penalty
    var has_transformation_mpc = base_has_transformation_mpc and not use_penalty
    if use_penalty and (analysis.penalty_sp <= 0.0 or analysis.penalty_mp <= 0.0):
        abort("Penalty coefficients must be positive")
    var has_coupled_elements = shell_cache.has_coupled_elements()
    var has_soil_materials = shell_cache.has_soil_materials()
    var has_rate_material = False
    var has_trial_material_damping = False
    for i in range(len(uniaxial_defs)):
        has_rate_material = has_rate_material or uni_mat_needs_trial_rate(uniaxial_defs[i])
        has_trial_material_damping = has_trial_material_damping or uni_mat_has_trial_damping(
            uniaxial_defs[i]
        )
        if has_rate_material and has_trial_material_damping:
            break

    var has_bearings_using_trial_velocity = False
    for element in typed_elements:
        if element.friction.kind != 0 or len(element.rubber_bearing) != 0:
            has_bearings_using_trial_velocity = True
        if len(element.n4_biaxial) != 0 and element.has_viscous_material:
            has_rate_material = True
            has_trial_material_damping = True
    var matrix_link_pdelta: List[Int] = []
    var has_inerter_pdelta = False
    for e in range(len(typed_elements)):
        ref elem = typed_elements[e]
        if elem.has_pdelta and (len(elem.link_damping) != 0 or elem.type == "inerter"):
            matrix_link_pdelta.append(e)
            has_inerter_pdelta = has_inerter_pdelta or elem.type == "inerter"
    var link_rate_force: List[Float64] = []
    var link_rate_acceleration: List[Float64] = []
    if len(matrix_link_pdelta) != 0:
        link_rate_force.resize(total_dofs, 0.0)
        link_rate_acceleration.resize(total_dofs, 0.0)
    var needs_trial_velocity = (
        has_rate_material
        or has_bearings_using_trial_velocity
        or len(matrix_link_pdelta) != 0
        or len(domain.assembly.clients) > 0
    )
    var incremental_newmark = not standard_newmark or (
        one_correction or needs_trial_velocity or has_soil_materials or (ndm == 3 and ndf == 6)
    )
    var parallel_numbering = uses_single_rank_graph_numberer(analysis.numberer_tag)
    var use_opensees_numbering = parallel_numbering or (
        (has_coupled_elements or has_soil_materials) and analysis.numberer_tag == NumbererTag.RCM
    )
    var has_prescribed_pressures = len(prescribed_pressures) > 0
    var pressure_dofs: List[Int] = []
    var pressure_load: List[Float64] = []
    var prescribed_velocity: List[Float64] = []
    var prescribed_acceleration: List[Float64] = []
    if has_prescribed_pressures:
        if (
            not has_coupled_elements
            or analysis.constraints_tag != ConstraintHandlerTag.Transformation
        ):
            abort("prescribed pore pressure requires coupled elements and Transformation")
        prescribed_velocity.resize(total_dofs, 0.0)
        prescribed_acceleration.resize(total_dofs, 0.0)
        pressure_load.resize(total_dofs, 0.0)
        for pressure in prescribed_pressures:
            if (
                pressure.node < 0
                or pressure.node >= len(id_to_index)
                or id_to_index[pressure.node] < 0
            ):
                abort("prescribed pore pressure refers to an unknown node")
            var node = id_to_index[pressure.node]
            if pressure.dof != ndm + 1 or typed_nodes[node].ndf != pressure.dof:
                abort("prescribed pore pressure requires a pressure DOF")
            var index = node_dof_index(node, pressure.dof, ndf)
            if constrained[index] or mpc_slave_dof[index]:
                abort("prescribed pore pressure overlaps an existing constraint")
            pressure_dofs.append(index)
            prescribed_velocity[index] = pressure.velocity
            prescribed_acceleration[index] = pressure.acceleration
            u[index] = pressure.displacement
        for i in range(total_dofs):
            if mpc_slave_dof[i]:
                for term in range(mpc_row_offsets[i], mpc_row_offsets[i + 1]):
                    if mpc_dof_pool[term] in pressure_dofs:
                        abort("prescribed pore pressure cannot retain an MPC")
        shell_cache.add_up_prescribed_pressure_load(
            elem_dof_offsets,
            elem_dof_pool,
            prescribed_velocity,
            prescribed_acceleration,
            pressure_load,
        )
        if has_transformation_mpc:
            pressure_load = _collapse_vector_by_mpc(
                pressure_load, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
            )
    var reordered_free: List[Int] = []
    if use_opensees_numbering or use_penalty or has_prescribed_pressures:
        var active: List[Bool] = []
        active.resize(total_dofs, use_penalty)
        if not use_penalty:
            for dof in base_free:
                active[dof] = True
        for index in pressure_dofs:
            active[index] = False
        var node_order: List[Int] = []
        if use_opensees_numbering:
            var extra_edges: List[Int] = []
            if use_penalty:
                extra_edges = penalty_mp_rows.reordering_edges()
            if parallel_numbering:
                node_order = single_rank_node_order(
                    analysis.numberer_tag, typed_elements, node_count, extra_edges, ndf
                )
            else:
                node_order = opensees_rcm_node_order(typed_elements, node_count, extra_edges, ndf)
        else:
            for i in range(node_count):
                node_order.append(i)
        for i in node_order:
            for dof in range(1, typed_nodes[i].ndf + 1):
                var index = node_dof_index(i, dof, ndf)
                if active[index]:
                    reordered_free.append(index)
    ref free = (
        Pointer(to=reordered_free).as_imm() if use_penalty
        or use_opensees_numbering
        or has_prescribed_pressures else Pointer(to=base_free).as_imm()
    )[]
    var free_count = len(free)
    var free_index: List[Int] = []
    free_index.resize(total_dofs, -1)
    for i in range(free_count):
        free_index[free[i]] = i
    session.number_equations(free_index, free_count, analysis.constraints_tag)
    if session.enabled and domain.assembly.lagrange_zero_row:
        session.fail(0, analysis.start_time)
        return
    var elem_free_pool = build_elem_free_pool(elem_dof_pool, free_index)
    var k_flat_scratch: List[Float64] = []
    var F_link_scratch: List[Float64] = []
    F_link_scratch.resize(total_dofs, 0.0)
    var M_rayleigh_for_pattern: List[Float64] = []
    if rayleigh_alpha_m != 0.0:
        M_rayleigh_for_pattern = M_rayleigh_total.copy()
    var penalty_offsets: List[Int] = []
    var penalty_pool: List[Int] = []
    if use_penalty and len(penalty_mp_rows.dofs) > 0:
        # The penalty terms need pattern entries even when the two nodes
        # never appear in the same element.
        penalty_offsets = elem_dof_offsets.copy()
        penalty_pool = elem_dof_pool.copy()
        penalty_mp_rows.append_pattern(penalty_offsets, penalty_pool)
    var has_modal_damping = len(analysis.supplemental.modal_damping) > 0
    if has_modal_damping:
        if len(penalty_offsets) == 0:
            penalty_offsets = elem_dof_offsets.copy()
            penalty_pool = elem_dof_pool.copy()
        # The modal damping matrix couples all participating equations.
        for dof in free:
            penalty_pool.append(dof)
        penalty_offsets.append(len(penalty_pool))
    var use_expanded_pattern = len(penalty_pool) > 0
    var pattern = SparsePattern()
    var assembler = build_sparse_assembler(
        (
            Pointer(to=penalty_offsets)
            .as_imm() if use_expanded_pattern else Pointer(to=elem_dof_offsets)
            .as_imm()
        )[],
        (
            Pointer(to=penalty_pool)
            .as_imm() if use_expanded_pattern else Pointer(to=elem_dof_pool)
            .as_imm()
        )[],
        free_index,
        free_count,
        has_transformation_mpc,
        mpc_row_offsets,
        mpc_dof_pool,
        mpc_coeff_pool,
        M_total,
        M_rayleigh_for_pattern,
        pattern,
        lump_columns=analysis.diagonal_lumped(),
    )
    var mats = TransientSparseMatrices(pattern^, assembler^)
    if rayleigh_beta_k != 0.0 or rayleigh_beta_k_init != 0.0 or rayleigh_beta_k_comm != 0.0:
        for e in range(len(typed_elements)):
            if typed_elements[e].exclude_frame_rayleigh:
                mats.assembler.exclude_frame_from_damping(
                    e, elem_dof_offsets[e + 1] - elem_dof_offsets[e]
                )

    if use_penalty:
        mats.penalty.prepare(
            mats.pattern,
            free_index,
            penalty_sp_dofs,
            penalty_mp_rows,
            analysis.penalty_sp,
            analysis.penalty_mp,
            penalty_sp_values,
        )
        mats.penalty.add_motions(
            analysis.supplemental.support_motions,
            typed_nodes,
            id_to_index,
            ndf,
            free_index,
            mats.pattern,
            time_series,
        )
    mats.mass = build_reduced_mass_values(
        mats.pattern,
        M_total,
        free_index,
        has_transformation_mpc,
        mpc_row_offsets,
        mpc_dof_pool,
        mpc_coeff_pool,
    )
    # Newmark zeros the physical element tangent for CURRENT_SECANT, while
    # still assembling the nodal mass, nodal Rayleigh damping and constraints.
    var secant_mass: List[Float64] = []
    for i in range(retry_attempt_count):
        if (
            retry_algorithm_tags[i] == AnalysisAlgorithmTag.BFGSSecant
            or retry_acceleration_options[i].increment == NewtonTangent.NoTangent
        ):
            var nodal_mass: List[Float64] = []
            nodal_mass.resize(total_dofs, 0.0)
            for mass in nodal_masses:
                var index = node_dof_index(id_to_index[mass.node], mass.dof, ndf)
                nodal_mass[index] += mass.value
            secant_mass = build_reduced_mass_values(
                mats.pattern,
                nodal_mass,
                free_index,
                has_transformation_mpc,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
            )
            break
    if rayleigh_alpha_m != 0.0:
        mats.mass_rayleigh = build_reduced_mass_values(
            mats.pattern,
            M_rayleigh_total,
            free_index,
            has_transformation_mpc,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
        )
    var excitation_mass: List[Float64] = []
    var has_boundary_dynamics = (
        len(domain.assembly.clients) > 0
        or len(shell_cache.asd_boundaries) > 0
        or len(shell_cache.pml_elements) > 0
        or len(shell_cache.acoustic_boundaries) > 0
    )
    if has_boundary_dynamics:
        for entry in shell_cache.pml_elements:
            mats.assembler.add_element_matrix_flat(
                entry.element,
                elem_free_pool,
                elem_dof_offsets[entry.element],
                entry.dofs,
                entry.mass,
            )
        for entry in shell_cache.asd_boundaries:
            if not entry.absorbing:
                continue
            var offset = elem_dof_offsets[entry.element]
            mats.assembler.add_element_matrix_flat(
                entry.element, elem_free_pool, offset, entry.dofs, entry.input_matrix(entry.mass)
            )
        for i in range(len(mats.mass)):
            mats.mass[i] += mats.assembler.values[i]
            mats.assembler.values[i] = 0.0

    if has_coupled_elements:
        shell_cache.add_up_transient_matrices(
            mats.assembler,
            elem_dof_offsets,
            elem_free_pool,
            mats.mass,
            mats.mass_rayleigh,
            mats.c_coupled,
        )
        excitation_mass = M_total.copy()
        shell_cache.add_up_excitation_mass(elem_dof_offsets, elem_dof_pool, excitation_mass)
    # A live session can open its model before the first transient stage exists.
    for i in range(len(domain.assembly.clients)):
        ref client = domain.assembly.clients[i]
        if client.mass_fetched:
            continue
        var e = client.element
        ref entry = shell_cache.continuum.entries[shell_cache.continuum.index_by_element[e]]
        entry.element.mass = client.request_matrix(
            15, typed_elements[e].adapter.value(), len(entry.dofs)
        )
    shell_cache.continuum.add_consistent_mass(
        mats.assembler, mats.mass, elem_dof_offsets, elem_free_pool
    )
    if rayleigh_alpha_m != 0.0:
        shell_cache.continuum.add_consistent_mass(
            mats.assembler, mats.mass_rayleigh, elem_dof_offsets, elem_free_pool
        )
    add_shell_mass_sparse(shell_cache.shell.masses, mats.assembler, mats.mass)
    add_frame_mass_sparse(shell_cache.frame_masses, mats.assembler, mats.mass)
    if rayleigh_alpha_m != 0.0:
        add_shell_mass_sparse(shell_cache.shell.masses, mats.assembler, mats.mass_rayleigh)
        add_frame_mass_sparse(
            shell_cache.frame_masses, mats.assembler, mats.mass_rayleigh, rayleigh_only=True
        )
    if len(analysis.supplemental.support_motions) > 0:
        mats.supports = SupportKinematics(
            analysis.supplemental.support_motions, typed_nodes, id_to_index, ndf, time_series
        )
    if not use_penalty and len(mats.supports.dofs) > 0:
        for dof in mats.supports.dofs:
            if free_index[dof] >= 0:
                abort("imposed motion requires an existing fixed DOF with this constraint handler")
        mats.assembler.prepare_support_columns(elem_dof_pool, mats.supports.dofs, free_count)

        # The diagonal masses of independent fixed DOFs have no free row.
        # Retain the columns of consistent element masses when present.
        var support_mass_scratch: List[Float64] = []
        support_mass_scratch.resize(mats.nnz(), 0.0)
        shell_cache.continuum.add_consistent_mass(
            mats.assembler, support_mass_scratch, elem_dof_offsets, elem_free_pool
        )
        add_shell_mass_sparse(shell_cache.shell.masses, mats.assembler, support_mass_scratch)
        add_frame_mass_sparse(shell_cache.frame_masses, mats.assembler, support_mass_scratch)
        mats.support_mass = mats.assembler.support_values.copy()
        if rayleigh_alpha_m != 0.0:
            mats.support_mass_rayleigh = mats.support_mass.copy()
    add_sfi_wall_inertia_correction(
        mats, typed_elements, two_node_link_elem_indices, elem_dof_offsets, elem_free_pool
    )
    add_component_inertia_correction(
        mats, typed_elements, shell_cache.frame_masses, elem_dof_offsets, elem_free_pool
    )
    if len(uniform_excitations) > 0 and len(shell_cache.shell.masses) > 0:
        if len(excitation_mass) > 0:
            excitation_mass = shell_excitation_mass(shell_cache.shell.masses, excitation_mass)
        else:
            excitation_mass = shell_excitation_mass(shell_cache.shell.masses, M_total)
    if len(uniform_excitations) > 0:
        for e in shell_cache.sfi_wall_indices:
            ref elem = typed_elements[e]
            if elem.type != "E_SFI" or elem.element_mass == 0.0:
                continue
            if len(excitation_mass) == 0:
                excitation_mass = M_total.copy()
            # E_SFI supplies a lumped mass to the integrator, but its
            # addInertiaLoadToUnbalance leaves the element load unchanged.
            var offset = elem_dof_offsets[e]
            for local in [0, 1, 3, 4]:
                excitation_mass[elem_dof_pool[offset + local]] -= 0.5 * elem.element_mass
    var fixed_excitation_mass: List[Float64] = []
    if len(shell_cache.shell.nonlinear) > 0:
        for mass in shell_cache.shell.masses:
            var entry = shell_cache.shell.entry_by_element[mass.element]
            if entry >= 0 and shell_cache.shell.entries[entry].nonlinear_index >= 0:
                mats.updating_shell_masses.append(mass.copy())
        if len(excitation_mass) > 0 and len(mats.updating_shell_masses) > 0:
            fixed_excitation_mass = excitation_mass.copy()
            add_shell_excitation_mass(mats.updating_shell_masses, fixed_excitation_mass, -1.0)
        _update_nonlinear_shell_mass(mats, shell_cache, u)
    # PFEM assembles element inertia with its coupled pressure and velocity
    # residual. Fluid-only domains need no separate mass contribution.
    if (
        not matrix_only
        and analysis.integrator_tag != IntegratorTypeTag.PFEM
        and not sparse_values_any_nonzero(mats.mass)
    ):
        abort("transient_nonlinear requires masses on free dofs")
    if rayleigh.has_regional_damping():
        assemble_regional_rayleigh(
            rayleigh,
            nodal_masses,
            typed_elements,
            typed_sections_by_id,
            node_x,
            node_y,
            ndf,
            id_to_index,
            elem_id_to_index,
            elem_dof_offsets,
            elem_free_pool,
            free_index,
            has_transformation_mpc,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            mats,
        )

    var a0 = 0.0 if matrix_only else 1.0 / (beta * dt * dt)
    var a1 = 0.0 if matrix_only else gamma / (beta * dt)
    var a2 = 0.0 if matrix_only else 1.0 / (beta * dt)
    var a3 = 1.0 / (2.0 * beta) - 1.0
    var integration = TransientIntegrator(analysis, free_count)
    if integration.tag == IntegratorTypeTag.TRBDF3 and transient_state.trbdf3:
        var history = transient_state.trbdf3.take()
        if history.dt == dt and len(history.u_previous) == free_count:
            integration.same_dt_steps = history.steps
            swap(integration.u_previous, history.u_previous)
            swap(integration.u_older, history.u_older)
            swap(integration.v_previous, history.v_previous)
    if integration.single_update and not one_correction:
        abort(analysis.integrator_type + " requires algorithm Linear")
    var uses_explicit_diagonal = (
        analysis.system_tag == AnalysisSystemTag.Diagonal
        and integration.single_update
        and not analysis.diagonal_lumped()
    )
    var is_kr_alpha = integration.tag == IntegratorTypeTag.KRAlphaExplicit
    var kr_alpha = KRAlphaOperators()
    var keep_element_displacement = integration.keeps_element_displacement()
    var node_displacement: List[Float64] = []
    if keep_element_displacement:
        node_displacement.resize(total_dofs, 0.0)
    var tangent_u = 1.0
    var tangent_v = a1
    var tangent_a = a0
    var beta_sum = rayleigh_beta_k + rayleigh_beta_k_init + rayleigh_beta_k_comm
    if len(shell_cache.lysmer_triangles) > 0:
        var support_tangent: List[Float64] = []
        shell_cache.form_lysmer_matrix[False](
            mats.assembler,
            elem_dof_offsets,
            elem_free_pool,
            mats.lysmer_tangent_damping,
            support_tangent,
        )
        if beta_sum != 0.0:
            shell_cache.form_lysmer_matrix[True](
                mats.assembler,
                elem_dof_offsets,
                elem_free_pool,
                mats.lysmer_stiffness,
                mats.support_lysmer_stiffness,
            )

    if has_boundary_dynamics:
        mats.c_boundary.resize(mats.nnz(), 0.0)
        mats.support_c_boundary.resize(len(mats.assembler.support_values), 0.0)
        swap(mats.assembler.values, mats.c_boundary)
        swap(mats.assembler.support_values, mats.support_c_boundary)
        for i in range(len(domain.assembly.clients)):
            ref client = domain.assembly.clients[i]
            var e = client.element
            ref elem = typed_elements[e]
            var damping = client.request_matrix(14, elem.adapter.value(), elem.dof_count)
            mats.assembler.add_element_matrix_flat(
                e, elem_free_pool, elem_dof_offsets[e], elem.dof_count, damping
            )
        for e in shell_cache.acoustic_boundaries:
            ref elem = typed_elements[e]
            mats.assembler.add_element_matrix_flat(
                e,
                elem_free_pool,
                elem_dof_offsets[e],
                elem.dof_count,
                elem.acoustic_matrices.value().damping,
            )
        for entry in shell_cache.pml_elements:
            var damping = entry.damping.copy()
            if beta_sum != 0.0:
                for i in range(len(damping)):
                    damping[i] -= beta_sum * entry.tangent[i]
            mats.assembler.add_element_matrix_flat(
                entry.element, elem_free_pool, elem_dof_offsets[entry.element], entry.dofs, damping
            )
        for entry in shell_cache.asd_boundaries:
            var alpha_ff = rayleigh_alpha_m
            var beta_ff = rayleigh_beta_k
            if beta_ff == 0.0:
                beta_ff = (
                    rayleigh_beta_k_init if rayleigh_beta_k_init != 0.0 else rayleigh_beta_k_comm
                )
            for override in rayleigh.element_beta_k_init:
                if override.tag == typed_elements[entry.element].id:
                    alpha_ff = 0.0
                    beta_ff = override.coefficient
            var damping = entry.damping.copy()
            for i in range(entry.dofs * entry.dofs):
                damping[i] += (
                    alpha_ff * entry.mass[i]
                    + beta_ff * entry.free_field_stiffness[i]
                    - beta_sum * entry.stiffness[i]
                )
            mats.assembler.add_element_matrix_flat(
                entry.element,
                elem_free_pool,
                elem_dof_offsets[entry.element],
                entry.dofs,
                entry.input_matrix(damping),
            )
        swap(mats.assembler.values, mats.c_boundary)
        swap(mats.assembler.support_values, mats.support_c_boundary)

    mats.prepare_pile_toe_damping(shell_cache, elem_free_pool, elem_dof_offsets, beta_sum)
    var element_rayleigh = _prepare_element_rayleigh(
        mats, model, domain.assembly, rayleigh, elem_dof_offsets, elem_free_pool
    )
    mats.has_trial_element_rayleigh = element_rayleigh[0]
    var need_comm_tangent = rayleigh_beta_k_comm != 0.0 or element_rayleigh[2]
    var rayleigh_wall_indices: List[Int] = []
    if need_comm_tangent or rayleigh_beta_k_init != 0.0:
        for e in two_node_link_elem_indices:
            if (
                typed_elements[e].type_tag == ElementTypeTag.MVLEM3D
                or typed_elements[e].type_tag == ElementTypeTag.SFIMVLEM3D
            ):
                rayleigh_wall_indices.append(e)
    for i in range(len(shell_cache.shell.asd_triangles)):
        ref state = shell_cache.shell.asd_triangles[i]
        if need_comm_tangent or rayleigh_beta_k_init != 0.0:
            state.rayleigh_trial_tangent.resize(18 * 18, 0.0)
        else:
            state.rayleigh_trial_tangent.clear()
        if not need_comm_tangent:
            state.rayleigh_frozen_tangent.clear()
    var need_link_rayleigh_filter = beta_sum != 0.0 and _has_nonparticipating_link_for_rayleigh(
        typed_elements
    )
    var has_linear_material_damping = _has_linear_material_damping(typed_elements)
    var has_zero_length_dampers = _has_zero_length_dampers(typed_elements)
    var has_effective_damping = (
        rayleigh_alpha_m != 0.0
        or rayleigh_beta_k != 0.0
        or rayleigh_beta_k_init != 0.0
        or rayleigh_beta_k_comm != 0.0
        or has_boundary_dynamics
        or has_linear_material_damping
        or has_coupled_elements
        or rayleigh.has_regional_damping()
        or has_modal_damping
    )
    var has_weighted_newton = False
    for tag in retry_algorithm_tags:
        if is_weighted_newton(tag):
            has_weighted_newton = True
            break
    var need_current_damp_tangent = (
        has_coupled_elements
        or need_link_rayleigh_filter
        or not standard_newmark
        or has_weighted_newton
    ) and rayleigh_beta_k != 0.0
    var need_acceleration_initial = matrix_only and (
        analysis.integrator_theta != 0.0 or rayleigh_beta_k_init != 0.0
    )
    for options in retry_acceleration_options:
        if options.uses_initial():
            need_acceleration_initial = True
            break
    var acceleration_initial: List[Float64] = []
    var no_tangent_constraints: List[Float64] = []
    var need_initial_tangent = rayleigh_beta_k_init != 0.0 or is_kr_alpha
    for i in range(retry_attempt_count):
        if retry_algorithm_modes[i] == NonlinearAlgorithmMode.ModifiedNewtonInitial:
            need_initial_tangent = True
            break
    var need_initial_damp_tangent = need_link_rayleigh_filter and (
        rayleigh_beta_k_init != 0.0 or need_initial_tangent
    )
    var need_comm_damp_tangent = need_link_rayleigh_filter and rayleigh_beta_k_comm != 0.0
    var backend = LinearSolverBackend()
    if not uses_explicit_diagonal:
        initialize_structure(backend, analysis, free_count)
        # OpenSees' profile LDLᵀ factorization accepts negative pivots beyond the
        # first equation. The coupled pressure mass and permeability are negative.
        backend.profile_uses_ldlt = has_coupled_elements or has_soil_materials
        initialize_symbolic_from_pattern(backend, mats.pattern)

    var F_int: List[Float64] = []
    F_int.resize(total_dofs, 0.0)
    mats.alpha_m = rayleigh_alpha_m
    mats.beta_k = rayleigh_beta_k
    mats.beta_k_init = rayleigh_beta_k_init
    mats.beta_k_comm = rayleigh_beta_k_comm
    mats.use_k_damp = need_current_damp_tangent
    mats.use_current_k_damp = (
        has_coupled_elements or not standard_newmark or has_weighted_newton
    ) and need_current_damp_tangent
    mats.use_k_init_damp = need_initial_damp_tangent
    mats.use_k_comm_damp = need_comm_damp_tangent
    mats.has_c_zero_length = has_linear_material_damping
    mats.has_effective_damping = has_effective_damping
    if has_trial_material_damping:
        zero_values(mats.c_trial_material, mats.nnz())
    zero_values(mats.k_tangent, mats.nnz())
    if need_link_rayleigh_filter:
        zero_values(mats.k_link_all, mats.nnz())
        zero_values(mats.k_link_rayleigh, mats.nnz())
    if need_current_damp_tangent:
        zero_values(mats.k_damp, mats.nnz())
        zero_values(mats.k_current_damp, mats.nnz())
    if need_initial_tangent:
        zero_values(mats.k_init, mats.nnz())
    if need_initial_damp_tangent:
        zero_values(mats.k_init_damp, mats.nnz())
    if need_comm_tangent:
        zero_values(mats.k_comm, mats.nnz())
    if need_comm_damp_tangent:
        zero_values(mats.k_comm_damp, mats.nnz())
    if has_linear_material_damping:
        zero_values(mats.c_zero_length, mats.nnz())
    if has_zero_length_dampers:
        zero_values(mats.k_zero_length_damp, mats.nnz())
    var F_zero_length_damp_f: List[Float64] = []
    F_zero_length_damp_f.resize(free_count, 0.0)

    if do_profile:
        var t_asm_start = Int(perf_counter_ns())
        var asm_start_us = (t_asm_start - t0) // 1000
        _append_event(events, events_need_comma, "O", frame_assemble_stiffness, asm_start_us)
    var initial_pattern_scale = 0.0
    if pattern_type_tag == PatternTypeTag.Plain:
        if ts_index >= 0:
            initial_pattern_scale = eval_time_series_input(
                time_series[ts_index], 0.0, time_series_values, time_series_times
            )
        else:
            initial_pattern_scale = 1.0
    var has_element_loads = len(pattern_element_loads) > 0 or has_plain_pattern_element_loads(
        additional_plain_loads
    )
    var active_element_load_state = build_active_element_load_state(
        const_element_loads,
        pattern_element_loads,
        initial_pattern_scale,
        typed_elements,
        elem_id_to_index,
        ndm,
        ndf,
        additional_plain_loads,
        0.0,
        time_series,
        time_series_values,
        time_series_times,
    )
    var refresh_step_element_load_cache = (
        pattern_type_tag == PatternTypeTag.Plain and ts_index >= 0 and has_element_loads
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
    if need_acceleration_initial:
        zero_values(acceleration_initial, mats.nnz())
    # Form the true initial tangent for Newton algorithms on staged models.
    # Form the current tangent last for committed stiffness and damping setup.
    var need_true_initial = need_acceleration_initial or element_rayleigh[1]
    for tangent_pass in range(1 + Int(need_true_initial)):
        var initial_tangent = need_true_initial and tangent_pass == 0
        mats.assembler.capture_element_rayleigh = element_rayleigh[1] if initial_tangent else (
            element_rayleigh[0] or element_rayleigh[2]
        )
        assemble_global_stiffness_and_internal_native_soa(
            model.assembly,
            domain.assembly,
            profile,
            active_element_load_state,
            elem_dof_offsets,
            elem_free_pool,
            frame2d_elem_indices,
            quad_elem_indices,
            1.0,
            u,
            force_beam_column2d_scratch,
            force_beam_column3d_scratch,
            assembly_scratch,
            mats.assembler,
            F_int,
            initial_wall_tangent=initial_tangent,
            initial_element_tangent=initial_tangent,
            domain_time=analysis.start_time,
        )
        mats.assembler.capture_element_rayleigh = False
        if initial_tangent:
            _add_element_rayleigh_tangents(
                mats.assembler,
                mats.element_rayleigh,
                2,
                elem_dof_offsets,
                elem_free_pool,
                mats.element_rayleigh_fixed,
                mats.element_rayleigh_support_fixed,
            )
            if has_coupled_elements:
                shell_cache.replace_quad_up_stiffness_with_initial(
                    mats.assembler, elem_dof_offsets, elem_free_pool
                )
            if need_acceleration_initial:
                swap(mats.assembler.values, acceleration_initial)
        else:
            _add_element_rayleigh_tangents(
                mats.assembler,
                mats.element_rayleigh,
                1,
                elem_dof_offsets,
                elem_free_pool,
                mats.element_rayleigh_trial,
                mats.element_rayleigh_support_trial,
            )
            _add_element_rayleigh_tangents(
                mats.assembler,
                mats.element_rayleigh,
                3,
                elem_dof_offsets,
                elem_free_pool,
                mats.element_rayleigh_committed,
                mats.element_rayleigh_support_committed,
            )
    if do_profile:
        var t_asm_end = Int(perf_counter_ns())
        var asm_end_us = (t_asm_end - t0) // 1000
        _append_event(events, events_need_comma, "C", frame_assemble_stiffness, asm_end_us)
    if has_modal_damping:
        var modal_stiffness = mats.assembler.values.copy()
        for s in range(len(mats.penalty.stiffness)):
            modal_stiffness[s] += mats.penalty.stiffness[s]
        mats.modal_damping_matrix = analysis.supplemental.modal_damping_matrix
        mats.modal_damping = build_modal_damping(
            mats.pattern,
            modal_stiffness,
            mats.mass,
            analysis.supplemental.modal_damping,
            analysis.supplemental.modal_damping_num_modes,
        )
    if has_linear_material_damping:
        swap(mats.assembler.values, mats.c_zero_length)
        mats.support_c_material.resize(len(mats.assembler.support_values), 0.0)
        swap(mats.assembler.support_values, mats.support_c_material)
        assemble_zero_length_damping_sparse(
            model.assembly,
            domain.assembly,
            elem_free_pool,
            k_flat_scratch,
            mats.assembler,
        )
        swap(mats.assembler.support_values, mats.support_c_material)
        swap(mats.assembler.values, mats.c_zero_length)
    if need_initial_tangent:
        if matrix_only:
            copy_values(mats.k_init, acceleration_initial)
        else:
            copy_values(mats.k_init, mats.assembler.values)
        if has_coupled_elements:
            swap(mats.assembler.values, mats.k_init)
            shell_cache.replace_quad_up_stiffness_with_initial(
                mats.assembler, elem_dof_offsets, elem_free_pool
            )
            swap(mats.assembler.values, mats.k_init)
    if need_comm_tangent:
        capture_wall3d_committed_rayleigh(
            shell_cache.shell,
            True,
            typed_elements,
            rayleigh_wall_indices,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_state_ids,
        )
        copy_values(mats.k_comm, mats.assembler.values)
        mats.support_k_comm = mats.assembler.support_values.copy()
        _restore_asd_t3_committed_rayleigh(
            mats, shell_cache, shell_elem_indices, elem_dof_offsets, elem_free_pool
        )
        replace_wall3d_rayleigh(
            mats,
            typed_elements,
            rayleigh_wall_indices,
            elem_dof_offsets,
            elem_free_pool,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_state_ids,
            shell_cache.shell,
            False,
        )
    if need_link_rayleigh_filter:
        _assemble_link_filter_pair(
            model.assembly,
            domain.assembly,
            mats,
            u,
            elem_free_pool,
            F_link_scratch,
        )
        if need_comm_damp_tangent:
            link_filtered_values(
                mats.k_comm_damp,
                mats.k_comm,
                mats.k_link_all,
                mats.k_link_rayleigh,
            )
    else:
        if need_comm_damp_tangent:
            copy_values(mats.k_comm_damp, mats.k_comm)
    if rayleigh_beta_k_init != 0.0:
        mats.support_k_init = mats.assembler.support_values.copy()
        replace_wall3d_rayleigh(
            mats,
            typed_elements,
            rayleigh_wall_indices,
            elem_dof_offsets,
            elem_free_pool,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_state_ids,
            shell_cache.shell,
            True,
        )
        if len(shell_cache.shell.nonlinear) > 0:
            _replace_nldkgq_initial_stiffness(
                mats,
                shell_cache,
                layered_shell_section_defs,
                uniaxial_defs,
                uniaxial_states,
                shell_elem_indices,
                elem_dof_offsets,
                elem_dof_pool,
                elem_free_pool,
                u,
            )
        if len(shell_cache.shell.corotational) > 0 or len(shell_cache.shell.asd_triangles) > 0:
            mats.asd_t3_initial_tangents.resize(
                len(shell_cache.shell.asd_triangles),
                Array[Float64, 18 * 18](fill=0.0),
            )
            mats.asd_initial_tangents.resize(
                len(shell_cache.shell.corotational),
                Array[Float64, SHELL4_MATRIX_SIZE](fill=0.0),
            )
            _update_asd_initial_stiffness[True](
                mats,
                shell_cache,
                shell_elem_indices,
                elem_dof_offsets,
                elem_dof_pool,
                elem_free_pool,
                u,
            )
    if need_initial_damp_tangent:
        link_filtered_values(mats.k_init_damp, mats.k_init, mats.k_link_all, mats.k_link_rayleigh)
    mats.ssp_quad_up_rayleigh.initialize(
        mats.assembler,
        shell_cache,
        elem_dof_offsets,
        elem_free_pool,
        rayleigh_beta_k_init,
        rayleigh_beta_k_comm,
    )
    if is_kr_alpha:
        if need_current_damp_tangent:
            if need_link_rayleigh_filter:
                link_filtered_values(
                    mats.k_current_damp,
                    mats.assembler.values,
                    mats.k_link_all,
                    mats.k_link_rayleigh,
                )
            else:
                copy_values(mats.k_current_damp, mats.assembler.values)
        kr_alpha.initialize(analysis, mats, integration, runtime_metrics)
        if not uses_explicit_diagonal:
            kr_alpha.load_effective_mass(backend, mats)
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

    ref v = transient_state.velocity
    ref a = transient_state.acceleration
    for index in pressure_dofs:
        v[index] = prescribed_velocity[index]
        a[index] = prescribed_acceleration[index]
    var u_f: List[Float64] = []
    u_f.resize(free_count, 0.0)
    var v_f: List[Float64] = []
    v_f.resize(free_count, 0.0)
    var a_f: List[Float64] = []
    a_f.resize(free_count, 0.0)
    _gather_from_free_simd(free, u, u_f)
    _gather_from_free_simd(free, v, v_f)
    _gather_from_free_simd(free, a, a_f)
    set_uniform_excitation_initial_velocity(uniform_excitations, free, ndf, v_f)

    var u_n: List[Float64] = []
    u_n.resize(free_count, 0.0)
    var v_n: List[Float64] = []
    v_n.resize(free_count, 0.0)
    var a_n: List[Float64] = []
    a_n.resize(free_count, 0.0)
    var u_step_base_f: List[Float64] = []
    u_step_base_f.resize(free_count, 0.0)
    var v_trial: List[Float64] = []
    v_trial.resize(free_count, 0.0)
    var a_trial: List[Float64] = []
    a_trial.resize(free_count, 0.0)

    var F_ext_step: List[Float64] = []
    F_ext_step.resize(total_dofs, 0.0)
    var P_ext_f: List[Float64] = []
    P_ext_f.resize(free_count, 0.0)
    var R_f: List[Float64] = []
    R_f.resize(free_count, 0.0)
    var R_step: List[Float64] = []
    R_step.resize(free_count, 0.0)
    var du_f: List[Float64] = []
    du_f.resize(free_count, 0.0)
    var lu_rhs: List[Float64] = []
    lu_rhs.resize(free_count, 0.0)

    var has_algorithm_recorders = False
    for recorder in recorders:
        has_algorithm_recorders = has_algorithm_recorders or recorder.algorithm_iteration
    var recorder_trial_v = List[Float64]()
    var recorder_trial_a = List[Float64]()
    var recorder_free_v = List[Float64]()
    var recorder_free_a = List[Float64]()
    if has_algorithm_recorders:
        recorder_trial_v.resize(total_dofs, 0.0)
        recorder_trial_a.resize(total_dofs, 0.0)
        recorder_free_v.resize(free_count, 0.0)
        recorder_free_a.resize(free_count, 0.0)
    var sampler = RecorderSampler[RecorderMode.TransientNonlinear](
        model, recorders, transient_state
    )
    var record_reactions = _has_recorder_type(recorders, RecorderTypeTag.NodeReaction)
    var can_record_trial_reactions = (
        standard_newmark
        and record_reactions
        and not has_zero_length_dampers
        and _can_record_trial_reactions(typed_elements, uniaxial_defs)
    )
    var can_record_bilin_trial = can_record_trial_reactions and ndm == 2 and ndf == 3
    var bilin_trial_elements: List[Bool] = []
    var F_int_probe: List[Float64] = []
    var elem_count = len(typed_elements)
    if can_record_bilin_trial:
        bilin_trial_elements.resize(elem_count, False)
        for e in zero_length_elem_indices:
            ref elem = typed_elements[e]
            if (
                elem.type != "zeroLength"
                or typed_nodes[elem.node_index_1].has_z
                or typed_nodes[elem.node_index_2].has_z
                or elem.dir_count != elem_uniaxial_counts[e]
            ):
                continue
            var is_bilin = True
            for m in range(elem_uniaxial_counts[e]):
                var state_id = elem_uniaxial_state_ids[elem_uniaxial_offsets[e] + m]
                if (
                    uniaxial_defs[uniaxial_state_defs[state_id]].mat_type
                    != UniMaterialTypeTag.Bilin
                ):
                    is_bilin = False
                    break
            bilin_trial_elements[e] = is_bilin
    sampler.output.prepare_indexed_outputs(
        model,
        transient_state,
        standard_newmark,
        force_beam_column2d_scratch,
        transient_output_files,
        transient_output_buffers,
    )

    var force_basic_q_base = List[Float64]()
    var uniaxial_states_base = List[UniMaterialState]()
    var F_zero_length_damp = List[Float64]()
    var mpc_force_work = List[Float64]()
    var predictor_v = List[Float64]()
    var predictor_a = List[Float64]()
    var t = analysis.start_time
    if integration.endpoint_weighted:
        if (
            transient_state.hht
            and transient_state.hht.value().integrator_tag == integration.tag
            and transient_state.hht.value().alpha_f == integration.displacement_weight
            and transient_state.hht.value().alpha_m == integration.mass_weight
            and transient_state.hht.value().time == t
            and len(transient_state.hht.value().residual) == free_count
        ):
            integration.endpoint_residual = transient_state.hht.value().residual.copy()
        else:
            # Before the first step of a newly-created analysis the domain has
            # only the previously applied load, not the upcoming trial load.
            _gather_from_free_simd(free, F_const, P_ext_f)
            if has_transformation_mpc:
                _collapse_vector_by_mpc_reusing(
                    F_int, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool, mpc_force_work
                )
            _assemble_transient_residual(
                mats,
                P_ext_f,
                F_int,
                free,
                F_zero_length_damp_f,
                v_f,
                a_f,
                u_f,
                integration.endpoint_residual,
            )
            _weight_hht_endpoint(
                mats,
                1.0 - integration.displacement_weight,
                1.0 - integration.mass_weight,
                integration.endpoint_residual,
            )
    var krylov_history = _KrylovHistory()
    var bfgs_history = BFGSHistory()
    var krylov_normal_matrix_flat: List[Float64] = []
    var krylov_normal_rhs: List[Float64] = []
    var krylov_coeffs: List[Float64] = []
    var krylov_factor_work: List[Float64] = []
    var krylov_rhs_work: List[Float64] = []
    var krylov_qr_columns: List[List[Float64]] = []
    var krylov_qr_rhs: List[Float64] = []
    var linear_correction: List[Float64] = []
    var step_limit = steps
    var step = 0
    while current_time_increment < target_time_increment if adaptive else step < step_limit:
        if dt != next_dt:
            dt = next_dt
            integration.dt = dt
            if integration.is_multistep():
                integration.same_dt_steps = 0
            a0 = 1.0 / (beta * dt * dt)
            a1 = gamma / (beta * dt)
            a2 = 1.0 / (beta * dt)
            tangent_v = a1
            tangent_a = a0
            for i in range(len(shell_cache.pml_elements)):
                shell_cache.pml_elements[i].form_tangent(dt)
            if is_kr_alpha:
                kr_alpha = KRAlphaOperators()
                kr_alpha.initialize(analysis, mats, integration, runtime_metrics)
        _write_run_progress_throttled(
            progress_path,
            "running_step",
            "transient_nonlinear",
            progress_stage_number,
            progress_stage_count,
            step + 1,
            steps,
            progress_last_ns,
        )
        if do_profile:
            var t_step_start = Int(perf_counter_ns())
            var step_start_us = (t_step_start - t0) // 1000
            _append_event(events, events_need_comma, "O", frame_transient_step, step_start_us)
            _append_event(events, events_need_comma, "O", frame_nonlinear_step, step_start_us)
        if has_transformation_mpc:
            if do_profile:
                var t_constraints_start = Int(perf_counter_ns())
                var constraints_start_us = (t_constraints_start - t0) // 1000
                _append_event(
                    events,
                    events_need_comma,
                    "O",
                    frame_constraints,
                    constraints_start_us,
                )
            _enforce_mpc_values(
                u,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
            )
            _enforce_mpc_values(
                v,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                len(mats.supports.dofs) > 0,
            )
            _enforce_mpc_values(
                a,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                len(mats.supports.dofs) > 0,
            )
            if do_profile:
                var t_constraints_end = Int(perf_counter_ns())
                var constraints_end_us = (t_constraints_end - t0) // 1000
                _append_event(
                    events,
                    events_need_comma,
                    "C",
                    frame_constraints,
                    constraints_end_us,
                )

        for i in range(len(shell_cache.pml_elements)):
            ref entry = shell_cache.pml_elements[i]
            entry.begin_step(dt, beta, u, v, a, elem_dof_pool, elem_dof_offsets[entry.element])
        copy_float64_contiguous(u_n, u_f, free_count)
        copy_float64_contiguous(v_n, v_f, free_count)
        copy_float64_contiguous(a_n, a_f, free_count)
        if standard_newmark:
            copy_float64_contiguous(u_f, u_n, free_count)
        else:
            if is_kr_alpha:
                kr_alpha.predict(a_n, integration)
            integration.predict(u_n, v_n, a_n, u_f, v_trial, a_trial)
            var coefficients = integration.tangent()
            tangent_u = coefficients[0]
            tangent_v = coefficients[1]
            tangent_a = coefficients[2]
        _scatter_free_vector_to_full(free, u_f, u)
        if has_transformation_mpc:
            if do_profile:
                var t_constraints_start = Int(perf_counter_ns())
                var constraints_start_us = (t_constraints_start - t0) // 1000
                _append_event(
                    events,
                    events_need_comma,
                    "O",
                    frame_constraints,
                    constraints_start_us,
                )
            _enforce_mpc_values(
                u,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
            )
            if do_profile:
                var t_constraints_end = Int(perf_counter_ns())
                var constraints_end_us = (t_constraints_end - t0) // 1000
                _append_event(
                    events,
                    events_need_comma,
                    "C",
                    frame_constraints,
                    constraints_end_us,
                )
        copy_float64_contiguous(u_step_base_f, u_f, free_count)
        if retry_attempt_count > 1 or session.enabled or adaptive:
            _copy_nonlinear_vector(force_basic_q_base, force_basic_q)
            _copy_uniaxial_states(uniaxial_states_base, uniaxial_states)

        var committed_time = t
        t += dt if standard_newmark else integration.time_fraction * dt
        _set_asd_t3_damping_step(
            shell_cache, t, dt, time_series, time_series_values, time_series_times
        )
        shell_cache.update_asd_base_motion(t, time_series, time_series_values, time_series_times)

        if len(mats.supports.dofs) > 0:
            mats.supports.update(t, time_series, time_series_values, time_series_times)
            if not use_penalty:
                mats.supports.apply(v, a)
        if use_penalty:
            var factor = 1.0
            if ts_index >= 0:
                factor = eval_time_series_input(
                    time_series[ts_index], t, time_series_values, time_series_times
                )
            mats.penalty.update_targets(
                t, factor, time_series, time_series_values, time_series_times
            )
        if pattern_type_tag == PatternTypeTag.UniformExcitation:
            if len(fixed_excitation_mass) > 0:
                copy_values(excitation_mass, fixed_excitation_mass)
                add_shell_excitation_mass(mats.updating_shell_masses, excitation_mass, 1.0)
            if has_coupled_elements:
                _update_active_nodal_load[True](F_const, F_pattern, 1.0, F_ext_step)
            else:
                copy_float64_contiguous(F_ext_step, F_const, len(F_ext_step))
            if do_profile:
                var t_ts_start = Int(perf_counter_ns())
                var ts_start_us = (t_ts_start - t0) // 1000
                _append_event(
                    events,
                    events_need_comma,
                    "O",
                    frame_time_series_eval,
                    ts_start_us,
                )
            add_uniform_excitation_load(
                uniform_excitations,
                t,
                time_series,
                time_series_values,
                time_series_times,
                (
                    Pointer(to=excitation_mass).as_imm() if len(excitation_mass)
                    > 0 else Pointer(to=M_total).as_imm()
                )[],
                typed_nodes,
                ndm,
                ndf,
                has_transformation_mpc,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                F_ext_step,
                shell_cache.frame_masses,
            )
            if len(additional_plain_loads) > 0:
                add_plain_pattern_nodal_loads(
                    additional_plain_loads,
                    t,
                    time_series,
                    time_series_values,
                    time_series_times,
                    F_ext_step,
                )
                if has_element_loads:
                    active_element_load_state = build_active_element_load_state(
                        const_element_loads,
                        pattern_element_loads,
                        0.0,
                        typed_elements,
                        elem_id_to_index,
                        ndm,
                        ndf,
                        additional_plain_loads,
                        t,
                        time_series,
                        time_series_values,
                        time_series_times,
                    )
                    invalidate_force_beam_column2d_load_cache(force_beam_column2d_scratch)
                    invalidate_frame3d_assembly_load_cache(force_beam_column3d_scratch)
            if do_profile:
                var t_ts_end = Int(perf_counter_ns())
                var ts_end_us = (t_ts_end - t0) // 1000
                _append_event(
                    events,
                    events_need_comma,
                    "C",
                    frame_time_series_eval,
                    ts_end_us,
                )
        else:
            if ts_index >= 0:
                if do_profile:
                    var t_ts_start = Int(perf_counter_ns())
                    var ts_start_us = (t_ts_start - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "O",
                        frame_time_series_eval,
                        ts_start_us,
                    )
                var factor = eval_time_series_input(
                    time_series[ts_index],
                    t,
                    time_series_values,
                    time_series_times,
                )
                if do_profile:
                    var t_ts_end = Int(perf_counter_ns())
                    var ts_end_us = (t_ts_end - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "C",
                        frame_time_series_eval,
                        ts_end_us,
                    )
                _update_active_nodal_load[True](F_const, F_pattern, factor, F_ext_step)
                if len(additional_plain_loads) > 0:
                    add_plain_pattern_nodal_loads(
                        additional_plain_loads,
                        t,
                        time_series,
                        time_series_values,
                        time_series_times,
                        F_ext_step,
                    )
                if has_element_loads:
                    active_element_load_state = build_active_element_load_state(
                        const_element_loads,
                        pattern_element_loads,
                        factor,
                        typed_elements,
                        elem_id_to_index,
                        ndm,
                        ndf,
                        additional_plain_loads,
                        t,
                        time_series,
                        time_series_values,
                        time_series_times,
                    )
            else:
                _update_active_nodal_load[True](F_const, F_pattern, 1.0, F_ext_step)
        if refresh_step_element_load_cache:
            invalidate_force_beam_column2d_load_cache(force_beam_column2d_scratch)
            invalidate_frame3d_assembly_load_cache(force_beam_column3d_scratch)
        _gather_from_free_simd(free, F_ext_step, P_ext_f)
        if has_prescribed_pressures:
            for i in range(free_count):
                P_ext_f[i] += pressure_load[free[i]]

        var converged = False
        var reaction_internal_current = False
        var reaction_probe_current = False
        var attempt_algorithm_tag = primary_algorithm_tag
        var attempt_algorithm_mode = primary_algorithm_mode
        var attempt_line_search = primary_line_search
        var attempt_test_mode = primary_test_mode
        var attempt_max_iters = max_iters
        var attempt_tol = tol
        var attempt_broyden_count = primary_broyden_count
        var attempt_krylov_max_dim = primary_krylov_max_dim
        for attempt in range(retry_attempt_count):
            if attempt > 0:
                shell_cache.revert_trial()
                force_beam_column3d_scratch.revert_corotational()
                copy_float64_contiguous(u_f, u_step_base_f, free_count)
                _scatter_free_vector_to_full(free, u_f, u)
                if has_transformation_mpc:
                    _enforce_mpc_values(
                        u,
                        constrained,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                    )
                _copy_nonlinear_vector(force_basic_q, force_basic_q_base)
                _copy_uniaxial_states(uniaxial_states, uniaxial_states_base)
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
                reaction_internal_current = False
                reaction_probe_current = False

            shell_cache.continuum.update_beam_gt(u)
            var test_options = retry_test_optionss[attempt]
            var test_state = ConvergenceTestState()
            session.begin_algorithm_step(attempt_algorithm_tag)
            test_state.history = session.begin_test(attempt_test_mode, attempt_max_iters, adaptive)
            var accelerated = is_accelerated_newton(attempt_algorithm_tag)
            var acceleration_options = retry_acceleration_options[attempt]
            var express = attempt_algorithm_tag == AnalysisAlgorithmTag.ExpressNewton
            var reuse_express_tangent = (
                express and acceleration_options.factor_once and express_tangent_formed[attempt]
            )
            var secant_history = SecantHistory()
            var tangent_initialized = False
            # Set when the previous iteration's updated residual already assembled
            # the tangent and internal force at the current trial state.
            var assembled_at_trial = False
            var use_mass_tangent = attempt_algorithm_tag == AnalysisAlgorithmTag.BFGSSecant
            var k_eff_initialized = reuse_express_tangent
            var k_eff_factored = reuse_express_tangent
            var broyden_history_s: List[List[Float64]] = []
            var broyden_history_z: List[List[Float64]] = []
            var broyden_prev_residual: List[Float64] = []
            var has_broyden_prev_residual = False
            krylov_history.reset()
            if not standard_newmark:
                if attempt > 0:
                    integration.predict(u_n, v_n, a_n, u_f, v_trial, a_trial)
            elif incremental_newmark:
                for i in range(free_count):
                    a_trial[i] = -a3 * a_n[i] - a2 * v_n[i]
                    v_trial[i] = (1.0 - gamma / beta) * v_n[i] + dt * (
                        1.0 - 0.5 * gamma / beta
                    ) * a_n[i]
            var broyden = attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden
            var bfgs = is_bfgs(attempt_algorithm_tag)
            var bfgs_count = bfgs_update_count(attempt_broyden_count) if bfgs else 0
            if bfgs:
                bfgs_history.reset_attempt()
                bfgs_history.outer_test.history = test_state.history
            var broyden_count = _default_broyden_count(attempt_broyden_count)
            var max_updates = (
                acceleration_options.fixed_iterations if express else attempt_max_iters
                * (1 + bfgs_count) if bfgs else attempt_max_iters
                * (1 + broyden_count) if broyden else attempt_max_iters
            )
            if express:
                converged = max_updates == 0
            var iterations = 1 if one_correction else (
                max_updates
                + Int(
                    not express
                    and not bfgs
                    and attempt_test_mode == NonlinearTestTypeTag.NormUnbalance
                )
            )
            for iteration in range(iterations):
                var iter_closed = False
                var use_imposed_predictor = (
                    iteration == 0 and use_penalty and len(mats.supports.dofs) > 0
                )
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
                if not incremental_newmark:
                    _build_trial_state_newmark_simd(
                        u_f, u_n, v_n, a_n, a0, a2, a3, gamma, dt, a_trial, v_trial
                    )
                if use_imposed_predictor:
                    # Newmark applies the domain load after setting its predictor.
                    # The first correction restores Newmark kinematics at penalty DOFs.
                    _copy_nonlinear_vector(predictor_v, v_trial)
                    _copy_nonlinear_vector(predictor_a, a_trial)
                    for i in range(len(mats.supports.dofs)):
                        var eq = free_index[mats.supports.dofs[i]]
                        if mats.supports.velocities[i] >= 0:
                            v_trial[eq] = mats.supports.velocity[i]
                        if mats.supports.accelerations[i] >= 0:
                            a_trial[eq] = mats.supports.acceleration[i]
                if len(domain.assembly.clients):
                    domain.assembly.client_accel.resize(len(u), 0.0)
                    _scatter_free_vector_to_full(free, a_trial, domain.assembly.client_accel)
                    if has_transformation_mpc:
                        _enforce_mpc_values(
                            domain.assembly.client_accel,
                            constrained,
                            mpc_slave_dof,
                            mpc_row_offsets,
                            mpc_dof_pool,
                            mpc_coeff_pool,
                            len(mats.supports.dofs) > 0,
                        )
                if needs_trial_velocity:
                    _scatter_free_vector_to_full(free, v_trial, v)
                    if has_transformation_mpc:
                        _enforce_mpc_values(
                            v,
                            constrained,
                            mpc_slave_dof,
                            mpc_row_offsets,
                            mpc_dof_pool,
                            mpc_coeff_pool,
                            len(mats.supports.dofs) > 0,
                        )
                if do_profile:
                    var t_asm_iter_start = Int(perf_counter_ns())
                    var asm_start_us = (t_asm_iter_start - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "O",
                        frame_assemble_stiffness,
                        asm_start_us,
                    )
                if assembled_at_trial:
                    assembled_at_trial = False
                else:
                    mats.assembler.capture_element_rayleigh = element_rayleigh[0]
                    assemble_global_stiffness_and_internal_native_soa(
                        model.assembly,
                        domain.assembly,
                        profile,
                        active_element_load_state,
                        elem_dof_offsets,
                        elem_free_pool,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        1.0,
                        u,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        assembly_scratch,
                        mats.assembler,
                        F_int,
                        v,
                        dt,
                        domain_time=t,
                    )
                    mats.assembler.capture_element_rayleigh = False
                    if element_rayleigh[0]:
                        _add_element_rayleigh_tangents(
                            mats.assembler,
                            mats.element_rayleigh,
                            1,
                            elem_dof_offsets,
                            elem_free_pool,
                            mats.element_rayleigh_trial,
                            mats.element_rayleigh_support_trial,
                        )
                if do_profile:
                    var t_asm_iter_end = Int(perf_counter_ns())
                    var asm_end_us = (t_asm_iter_end - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "C",
                        frame_assemble_stiffness,
                        asm_end_us,
                    )
                if bearing_update_failed(
                    bearing_state_ids, uniaxial_states
                ) or shell_cache.asd_update_failed(uniaxial_states):
                    break
                var krylov_max_dim = attempt_krylov_max_dim
                if krylov_max_dim > free_count:
                    krylov_max_dim = free_count
                var acceleration_tangent = secant_history.tangent(
                    attempt_algorithm_tag, acceleration_options, iteration
                ) if accelerated else NewtonTangent.Reuse
                var need_tangent_matrix: Bool
                if express:
                    need_tangent_matrix = iteration == 0 and not reuse_express_tangent
                elif accelerated:
                    need_tangent_matrix = acceleration_tangent != NewtonTangent.Reuse
                elif bfgs:
                    need_tangent_matrix = bfgs_history.refresh
                elif attempt_algorithm_mode == NonlinearAlgorithmMode.Newton:
                    if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                        need_tangent_matrix = (
                            not tangent_initialized or len(broyden_history_z) == broyden_count
                        )
                    elif attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                        need_tangent_matrix = (
                            not tangent_initialized or len(krylov_history.updates) > krylov_max_dim
                        )
                    else:
                        need_tangent_matrix = True
                elif attempt_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewton:
                    need_tangent_matrix = not tangent_initialized
                else:
                    need_tangent_matrix = not tangent_initialized
                if (
                    need_tangent_matrix
                    and attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton
                ):
                    krylov_history.reset()
                if has_transformation_mpc:
                    if do_profile:
                        var t_constraints_start = Int(perf_counter_ns())
                        var constraints_start_us = (t_constraints_start - t0) // 1000
                        _append_event(
                            events,
                            events_need_comma,
                            "O",
                            frame_constraints,
                            constraints_start_us,
                        )
                    _collapse_vector_by_mpc_reusing(
                        F_int,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        mpc_force_work,
                    )
                    if do_profile:
                        var t_constraints_end = Int(perf_counter_ns())
                        var constraints_end_us = (t_constraints_end - t0) // 1000
                        _append_event(
                            events,
                            events_need_comma,
                            "C",
                            frame_constraints,
                            constraints_end_us,
                        )
                reaction_internal_current = True
                if need_link_rayleigh_filter:
                    _assemble_link_filter_pair(
                        model.assembly,
                        domain.assembly,
                        mats,
                        u,
                        elem_free_pool,
                        F_link_scratch,
                    )
                    if need_current_damp_tangent:
                        link_filtered_values(
                            mats.k_current_damp,
                            mats.assembler.values,
                            mats.k_link_all,
                            mats.k_link_rayleigh,
                        )
                elif need_current_damp_tangent:
                    copy_values(mats.k_current_damp, mats.assembler.values)
                if rayleigh_beta_k != 0.0 and len(mats.assembler.support_values) > 0:
                    mats.support_k_current = mats.assembler.support_values.copy()
                var refresh_material_damping = has_trial_material_damping and (
                    (
                        attempt_algorithm_mode == NonlinearAlgorithmMode.Newton
                        and need_tangent_matrix
                    )
                    or not tangent_initialized
                )
                if attempt_algorithm_mode == NonlinearAlgorithmMode.Newton:
                    if need_tangent_matrix:
                        if acceleration_tangent == NewtonTangent.Initial:
                            copy_values(mats.k_tangent, acceleration_initial)
                        else:
                            copy_values(mats.k_tangent, mats.assembler.values)
                        if is_weighted_newton(attempt_algorithm_tag):
                            var weights = acceleration_options.tangent_weights(iteration)
                            apply_tangent_weights(
                                mats.k_tangent,
                                acceleration_initial,
                                no_tangent_constraints,
                                weights[0],
                                weights[1],
                            )
                            if express:
                                express_tangent_formed[attempt] = True
                        if need_current_damp_tangent:
                            copy_values(mats.k_damp, mats.k_current_damp)
                        tangent_initialized = True
                        k_eff_factored = False
                elif attempt_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewton:
                    if not tangent_initialized:
                        copy_values(mats.k_tangent, mats.assembler.values)
                        if need_current_damp_tangent:
                            copy_values(mats.k_damp, mats.k_current_damp)
                        tangent_initialized = True
                        k_eff_factored = False
                else:
                    if not tangent_initialized:
                        if not need_initial_tangent:
                            abort("transient_nonlinear initial tangent storage was not allocated")
                        copy_values(mats.k_tangent, mats.k_init)
                        if need_current_damp_tangent:
                            if bfgs:
                                copy_values(mats.k_damp, mats.k_current_damp)
                            else:
                                copy_values(mats.k_damp, mats.k_init_damp)
                        tangent_initialized = True
                        k_eff_factored = False

                if refresh_material_damping:
                    var support_values = mats.assembler.support_values.copy()
                    var capture_tangent = mats.assembler.capture_tangent_scratch
                    mats.assembler.capture_tangent_scratch = False
                    mats.c_trial_material.resize(mats.nnz(), 0.0)
                    swap(mats.assembler.values, mats.c_trial_material)
                    assemble_zero_length_damping_sparse[trial_materials=True](
                        model.assembly,
                        domain.assembly,
                        elem_free_pool,
                        k_flat_scratch,
                        mats.assembler,
                        u,
                    )
                    swap(mats.assembler.values, mats.c_trial_material)
                    mats.assembler.support_values = support_values^
                    mats.assembler.capture_tangent_scratch = capture_tangent

                if has_zero_length_dampers:
                    F_zero_length_damp.resize(total_dofs, 0.0)
                    swap(mats.assembler.values, mats.k_zero_length_damp)
                    assemble_zero_length_damping_history_sparse(
                        model,
                        domain.assembly,
                        t,
                        dt,
                        elem_free_pool,
                        True,
                        True,
                        k_flat_scratch,
                        mats.assembler,
                        F_zero_length_damp,
                    )
                    swap(mats.assembler.values, mats.k_zero_length_damp)
                    if has_transformation_mpc:
                        _collapse_vector_by_mpc_reusing(
                            F_zero_length_damp,
                            mpc_row_offsets,
                            mpc_dof_pool,
                            mpc_coeff_pool,
                            mpc_force_work,
                        )
                    for i in range(free_count):
                        F_zero_length_damp_f[i] = F_zero_length_damp[free[i]]
                else:
                    for i in range(free_count):
                        F_zero_length_damp_f[i] = 0.0

                if len(matrix_link_pdelta) != 0:
                    _matrix_link_trial_forces(
                        model,
                        mats.supports,
                        matrix_link_pdelta,
                        free,
                        constrained,
                        has_transformation_mpc,
                        u,
                        v,
                        a_trial,
                        link_rate_acceleration,
                        link_rate_force,
                        mpc_force_work,
                        F_zero_length_damp_f,
                    )
                    if has_inerter_pdelta and (need_tangent_matrix or not k_eff_initialized):
                        mats.m_matrix_link_tangent.resize(mats.nnz(), 0.0)
                        mats.c_matrix_link_tangent.resize(mats.nnz(), 0.0)
                        var saved_support = mats.assembler.support_values.copy()
                        var saved_scratch = mats.assembler.capture_tangent_scratch
                        var saved_damping_index: List[Int] = []
                        swap(mats.assembler.frame_damping_index, saved_damping_index)
                        mats.assembler.capture_tangent_scratch = False
                        for rate_kind in range(2):
                            if rate_kind == 0:
                                swap(mats.assembler.values, mats.m_matrix_link_tangent)
                            else:
                                swap(mats.assembler.values, mats.c_matrix_link_tangent)
                            zero_values(mats.assembler.values, mats.nnz())
                            for e in matrix_link_pdelta:
                                ref elem = typed_elements[e]
                                if elem.type != "inerter":
                                    continue
                                var tangent: List[Float64]
                                if rate_kind == 0:
                                    tangent = matrix_link_inerter_pdelta_tangent(
                                        elem,
                                        typed_nodes,
                                        ndm,
                                        ndf,
                                        link_rate_acceleration,
                                        elem.link_matrix,
                                    )
                                elif len(elem.link_damping) != 0:
                                    tangent = matrix_link_inerter_pdelta_tangent(
                                        elem,
                                        typed_nodes,
                                        ndm,
                                        ndf,
                                        v,
                                        elem.link_damping,
                                    )
                                else:
                                    continue
                                mats.assembler.add_element_matrix_flat(
                                    e,
                                    elem_free_pool,
                                    elem_dof_offsets[e],
                                    elem.dof_count,
                                    tangent,
                                )
                            if rate_kind == 0:
                                swap(mats.assembler.values, mats.m_matrix_link_tangent)
                            else:
                                swap(mats.assembler.values, mats.c_matrix_link_tangent)
                        mats.assembler.support_values = saved_support^
                        mats.assembler.capture_tangent_scratch = saved_scratch
                        swap(mats.assembler.frame_damping_index, saved_damping_index)
                if len(mats.updating_shell_masses) > 0:
                    _update_nonlinear_shell_mass(mats, shell_cache, u)
                if len(mats.asd_initial_tangents) > 0 or len(mats.asd_t3_initial_tangents) > 0:
                    _update_asd_initial_stiffness(
                        mats,
                        shell_cache,
                        shell_elem_indices,
                        elem_dof_offsets,
                        elem_dof_pool,
                        elem_free_pool,
                        u,
                    )
                mats.ssp_quad_up_rayleigh.update(
                    mats.assembler, shell_cache, elem_dof_offsets, elem_free_pool
                )
                _assemble_transient_residual(
                    mats,
                    P_ext_f,
                    F_int,
                    free,
                    F_zero_length_damp_f,
                    v_trial,
                    a_trial,
                    u_f,
                    R_f,
                    integration.tag == IntegratorTypeTag.CentralDifferenceNoDamping,
                )
                if matrix_only:
                    # GimmeMCK solves the assembled system but discards the correction.
                    # FullGeneral converts a singular LAPACK pivot to 1 - INFO.
                    # Only a failure at the first pivot passes the algorithm's check.
                    mats.k_effective.resize(mats.nnz(), 0.0)
                    for s in range(mats.nnz()):
                        var value = mats.effective_value(
                            s,
                            analysis.integrator_alpha_m,
                            analysis.integrator_alpha_f,
                            False,
                            analysis.integrator_step,
                        )
                        if analysis.integrator_theta != 0.0:
                            value += analysis.integrator_theta * acceleration_initial[s]
                        mats.k_effective[s] = value
                    load_pattern_values(backend, mats.pattern, mats.k_effective)
                    var factored = try_factorize_loaded(
                        backend, runtime_metrics, minimum_dense_pivot=0.0
                    )
                    if factored:
                        solve(backend, R_f, du_f)
                    else:
                        copy_values(du_f, R_f)
                    if session.enabled:
                        session.assembled_soe_pattern = mats.pattern.copy()
                        session.assembled_soe_values = mats.k_effective.copy()
                        session.assembled_soe_rhs = R_f.copy()
                        session.record_soe_solution(du_f, free_count)
                    session.note_algorithm_tangent(True)
                    if not factored and backend.dense_failed_pivot != 0:
                        break
                    session.note_algorithm_update()
                    converged = (
                        one_correction
                        or test_state.evaluate(
                            attempt_test_mode,
                            test_options,
                            du_f,
                            R_f,
                            free_count,
                            1,
                            attempt_max_iters,
                            attempt_tol,
                        )
                        > 0
                    )
                    break
                if integration.endpoint_weighted:
                    _weight_hht_endpoint(
                        mats,
                        integration.displacement_weight,
                        integration.endpoint_trial_mass_weight(),
                        R_f,
                    )
                    for i in range(free_count):
                        R_f[i] += integration.endpoint_residual[i]
                elif integration.operator_split_tp:
                    for i in range(free_count):
                        R_f[i] = (
                            integration.endpoint_residual[i]
                            + integration.displacement_weight * R_f[i]
                        )
                elif integration.operator_split and integration.displacement_weight < 1.0:
                    mats.subtract_stiffness_force(
                        integration.operator_split_error, 1.0 - integration.displacement_weight, R_f
                    )
                if use_imposed_predictor:
                    swap(v_trial, predictor_v)
                    swap(a_trial, predictor_a)
                if attempt_test_mode == NonlinearTestTypeTag.RelativeNormUnbalance:
                    if iteration == 0:
                        test_state.denominator = test_options.norm(R_f, free_count)
                    elif bfgs and bfgs_history.updates == 0:
                        bfgs_history.local_test.denominator = test_options.norm(R_f, free_count)
                if (
                    attempt_test_mode == NonlinearTestTypeTag.NormUnbalance
                    and not one_correction
                    and iteration > 0
                    and not bfgs
                    and not express
                    and (not broyden or len(broyden_history_z) > 0)
                ):
                    var test_result = test_state.residual_result(
                        test_options,
                        test_options.norm(R_f, free_count),
                        iteration,
                        max_updates,
                        attempt_tol,
                    )
                    if test_result != -1:
                        if do_profile and not iter_closed:
                            var t_iter_end = Int(perf_counter_ns())
                            var iter_end_us = (t_iter_end - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "C",
                                frame_nonlinear_iter,
                                iter_end_us,
                            )
                        converged = test_result > 0
                        break

                session.note_algorithm_tangent(need_tangent_matrix)
                if accelerated and need_tangent_matrix:
                    use_mass_tangent = acceleration_tangent == NewtonTangent.NoTangent
                var effective_matrix_changed = (
                    need_tangent_matrix
                    or not k_eff_initialized
                    or (
                        not bfgs
                        and not accelerated
                        and not express
                        and (has_zero_length_dampers or len(mats.asd_initial_tangents) > 0)
                    )
                )

                var direct_newton_solve = (
                    attempt_algorithm_mode == NonlinearAlgorithmMode.Newton
                    and not bfgs
                    and attempt_algorithm_tag != AnalysisAlgorithmTag.Broyden
                    and attempt_algorithm_tag != AnalysisAlgorithmTag.KrylovNewton
                    and not accelerated
                    and not express
                )
                if uses_explicit_diagonal:
                    var singular = False
                    for i in range(free_count):
                        var diagonal = kr_alpha.mass[i][i] if is_kr_alpha else mats.effective_value(
                            mats.pattern.diag_slot[i],
                            tangent_a,
                            tangent_v,
                            has_zero_length_dampers,
                            tangent_u,
                        )
                        if analysis.system != "MPIDiagonal" and abs(diagonal) <= 1.0e-18:
                            singular = True
                            break
                        du_f[i] = (1.0 / diagonal) * R_f[i]
                    if singular:
                        break
                elif direct_newton_solve:
                    if do_profile:
                        var t_solve_start = Int(perf_counter_ns())
                        var solve_start_us = (t_solve_start - t0) // 1000
                        _append_event(
                            events,
                            events_need_comma,
                            "O",
                            frame_solve_nonlinear,
                            solve_start_us,
                        )
                        _append_event(
                            events,
                            events_need_comma,
                            "O",
                            frame_factorize,
                            solve_start_us,
                        )
                    if not is_kr_alpha:
                        mats.load_effective(
                            backend, tangent_a, tangent_v, has_zero_length_dampers, tangent_u
                        )
                    if not backend.factorized and not try_factorize_loaded(
                        backend, runtime_metrics
                    ):
                        break
                    k_eff_initialized = True
                    k_eff_factored = True
                    for i in range(free_count):
                        R_step[i] = R_f[i]
                    solve(backend, R_step, du_f)
                    if do_profile:
                        var t_solve_end = Int(perf_counter_ns())
                        var solve_end_us = (t_solve_end - t0) // 1000
                        _append_event(
                            events,
                            events_need_comma,
                            "C",
                            frame_factorize,
                            solve_end_us,
                        )
                        _append_event(
                            events,
                            events_need_comma,
                            "C",
                            frame_solve_nonlinear,
                            solve_end_us,
                        )
                else:
                    var fac_start_us = 0
                    if do_profile:
                        var t_fac_start = Int(perf_counter_ns())
                        fac_start_us = (t_fac_start - t0) // 1000
                    var did_factor = effective_matrix_changed or not k_eff_factored
                    if did_factor:
                        if use_mass_tangent:
                            mats.k_effective.resize(len(secant_mass), 0.0)
                            for slot in range(len(secant_mass)):
                                var value = tangent_v * (rayleigh_alpha_m * secant_mass[slot])
                                value += tangent_a * secant_mass[slot]
                                if len(mats.penalty.stiffness) > 0:
                                    value += mats.penalty.stiffness[slot]
                                mats.k_effective[slot] = value
                            load_pattern_values(backend, mats.pattern, mats.k_effective)
                        else:
                            mats.load_effective(
                                backend, tangent_a, tangent_v, has_zero_length_dampers, tangent_u
                            )
                        if not try_factorize_loaded(backend, runtime_metrics):
                            break
                        k_eff_initialized = True
                    if did_factor:
                        if do_profile:
                            var t_fac_end = Int(perf_counter_ns())
                            var fac_end_us = (t_fac_end - t0) // 1000
                            _append_event(
                                events,
                                events_need_comma,
                                "O",
                                frame_factorize,
                                fac_start_us,
                            )
                            _append_event(
                                events,
                                events_need_comma,
                                "C",
                                frame_factorize,
                                fac_end_us,
                            )
                        k_eff_factored = True
                    for i in range(free_count):
                        lu_rhs[i] = R_f[i]
                    if do_profile:
                        var t_solve_start = Int(perf_counter_ns())
                        var solve_start_us = (t_solve_start - t0) // 1000
                        _append_event(
                            events,
                            events_need_comma,
                            "O",
                            frame_solve_nonlinear,
                            solve_start_us,
                        )
                    solve(backend, lu_rhs, du_f)
                    if do_profile:
                        var t_solve_end = Int(perf_counter_ns())
                        var solve_end_us = (t_solve_end - t0) // 1000
                        _append_event(
                            events,
                            events_need_comma,
                            "C",
                            frame_solve_nonlinear,
                            solve_end_us,
                        )

                session.record_soe_solution(du_f, free_count)
                if attempt_algorithm_tag == AnalysisAlgorithmTag.SecantNewton:
                    _copy_nonlinear_vector(linear_correction, du_f, free_count)
                    secant_history.accelerate(acceleration_options, du_f, R_f, free_count)
                if attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                    _copy_nonlinear_vector(linear_correction, du_f, free_count)
                    if has_coupled_elements:
                        krylov_apply_qr_acceleration(
                            du_f,
                            krylov_history.updates,
                            krylov_history.directions,
                            krylov_qr_columns,
                            krylov_qr_rhs,
                        )
                    else:
                        _ = krylov_apply_acceleration(
                            du_f,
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
                    if need_tangent_matrix:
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
                            delta_residual[i] = R_f[i] - broyden_prev_residual[i]
                        var current_z: List[Float64] = []
                        current_z.resize(free_count, 0.0)
                        for i in range(free_count):
                            lu_rhs[i] = delta_residual[i]
                        solve(backend, lu_rhs, current_z)
                        # Newmark::update leaves X at the auxiliary SOE
                        # solve for the residual difference.
                        _copy_nonlinear_vector(linear_correction, current_z, free_count)
                        _broyden_update_direction(
                            du_f,
                            broyden_history_s,
                            broyden_history_z,
                            current_z,
                            len(broyden_history_z),
                        )
                        broyden_history_z.append(current_z^)
                elif bfgs:
                    if need_tangent_matrix:
                        bfgs_history.begin_cycle()
                    else:
                        bfgs_history.form_residual_difference(R_f, free_count)
                        solve(backend, bfgs_history.residual_difference, linear_correction)
                        bfgs_history.update(du_f, R_f, linear_correction, free_count)
                    bfgs_history.record(du_f, R_f, free_count)
                # OpenSees keeps the linear correction in the SOE during the
                # Krylov update. CTestNormDispIncr reads that correction.
                ref test_update = linear_correction if (
                    attempt_algorithm_tag == AnalysisAlgorithmTag.SecantNewton
                    or attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton
                    or ((broyden or bfgs) and not need_tangent_matrix)
                ) else du_f

                if standard_newmark:
                    for i in range(free_count):
                        var previous = u_f[i]
                        u_f[i] = previous + du_f[i]
                        if reaction_probe_current:
                            reaction_probe_current = bitcast[DType.uint64](u_f[i]) == bitcast[
                                DType.uint64
                            ](previous)
                        if incremental_newmark:
                            v_trial[i] += a1 * du_f[i]
                            a_trial[i] += a0 * du_f[i]
                elif integration.single_update:
                    integration.correct_single_update(du_f, u_n, v_n, a_n, u_f, v_trial, a_trial)
                else:
                    integration.apply_correction(du_f, 1.0, u_f, v_trial, a_trial)
                if one_correction:
                    if integration.operator_split_tp:
                        # The previous endpoint residual is captured before updating
                        # element displacement, with an endpoint tangent correction.
                        _assemble_transient_residual(
                            mats,
                            P_ext_f,
                            F_int,
                            free,
                            F_zero_length_damp_f,
                            v_trial,
                            a_trial,
                            u_f,
                            integration.endpoint_residual,
                        )
                        var af = integration.displacement_weight
                        var am = integration.mass_weight
                        for i in range(free_count):
                            integration.endpoint_residual[i] = (
                                1.0 - af
                            ) * integration.endpoint_residual[i] + (am - af) * mats.inertia_force[i]
                        mats.subtract_stiffness_force(
                            du_f,
                            1.0 - af,
                            integration.endpoint_residual,
                        )
                    reaction_internal_current = False
                    converged = True
                    if do_profile and not iter_closed:
                        _append_event(
                            events,
                            events_need_comma,
                            "C",
                            frame_nonlinear_iter,
                            (Int(perf_counter_ns()) - t0) // 1000,
                        )
                    break
                _scatter_free_vector_to_full(free, u_f, u)
                if has_transformation_mpc:
                    if do_profile:
                        var t_constraints_start = Int(perf_counter_ns())
                        var constraints_start_us = (t_constraints_start - t0) // 1000
                        _append_event(
                            events,
                            events_need_comma,
                            "O",
                            frame_constraints,
                            constraints_start_us,
                        )
                    _enforce_mpc_values(
                        u,
                        constrained,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                    )
                    if do_profile:
                        var t_constraints_end = Int(perf_counter_ns())
                        var constraints_end_us = (t_constraints_end - t0) // 1000
                        _append_event(
                            events,
                            events_need_comma,
                            "C",
                            frame_constraints,
                            constraints_end_us,
                        )
                shell_cache.continuum.update_beam_gt(u)
                var line_search = attempt_algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch
                # OpenSees tests half the work against the residual after the update.
                var check_updated_residual = test_needs_updated_residual(attempt_test_mode) or (
                    session.enabled and attempt_test_mode == NonlinearTestTypeTag.FixedNumIter
                )
                var check_bfgs_residual = (
                    bfgs
                    and attempt_test_mode == NonlinearTestTypeTag.NormUnbalance
                    and not need_tangent_matrix
                )
                # That residual evaluates every element at the updated
                # displacement. Assemble the tangent with it, as OpenSees forms
                # both from one state determination, so the next iteration does
                # not evaluate the same state again.
                var reuse_updated_assembly = (
                    (check_updated_residual or check_bfgs_residual)
                    and not line_search
                    and not has_zero_length_dampers
                )
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    broyden_prev_residual = _copy_vector(R_f, free_count)
                    has_broyden_prev_residual = True
                if line_search or check_updated_residual or check_bfgs_residual:
                    var s0 = -dot_float64_contiguous(du_f, R_f, free_count)
                    _transient_residual(
                        domain.assembly,
                        profile,
                        active_element_load_state,
                        model,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        u,
                        u_f,
                        u_n,
                        v_n,
                        a_n,
                        a0,
                        a2,
                        a3,
                        gamma,
                        dt,
                        P_ext_f,
                        mats,
                        elem_free_pool,
                        k_flat_scratch,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        has_transformation_mpc,
                        constrained,
                        mpc_coeff_pool,
                        free,
                        free_count,
                        t,
                        has_zero_length_dampers,
                        v,
                        R_f,
                        a_trial,
                        v_trial,
                        F_zero_length_damp_f,
                        incremental_newmark,
                        reuse_updated_assembly,
                        assembly_scratch,
                        F_int,
                        F_int_probe,
                        F_zero_length_damp,
                        mpc_force_work,
                        matrix_link_pdelta,
                        link_rate_acceleration,
                        link_rate_force,
                        integration,
                    )
                    if bearing_update_failed(
                        bearing_state_ids, uniaxial_states
                    ) or shell_cache.asd_update_failed(uniaxial_states):
                        break
                    assembled_at_trial = reuse_updated_assembly
                    reaction_probe_current = (
                        can_record_trial_reactions and not reuse_updated_assembly
                    )
                    var search = LineSearch(
                        attempt_line_search,
                        line_search
                        and line_search_required(
                            attempt_test_mode, test_options, du_f, R_f, free_count, attempt_tol
                        ),
                        s0,
                        -dot_float64_contiguous(du_f, R_f, free_count),
                    )
                    while True:
                        var delta_eta = search.next_delta()
                        if delta_eta == 0.0:
                            break
                        if standard_newmark:
                            for i in range(free_count):
                                var delta = delta_eta * du_f[i]
                                u_f[i] += delta
                                if incremental_newmark:
                                    v_trial[i] += a1 * delta
                                    a_trial[i] += a0 * delta
                        else:
                            integration.apply_correction(du_f, delta_eta, u_f, v_trial, a_trial)
                        _scatter_free_vector_to_full(free, u_f, u)
                        if has_transformation_mpc:
                            _enforce_mpc_values(
                                u,
                                constrained,
                                mpc_slave_dof,
                                mpc_row_offsets,
                                mpc_dof_pool,
                                mpc_coeff_pool,
                            )
                        shell_cache.continuum.update_beam_gt(u)
                        _transient_residual(
                            domain.assembly,
                            profile,
                            active_element_load_state,
                            model,
                            frame2d_elem_indices,
                            quad_elem_indices,
                            u,
                            u_f,
                            u_n,
                            v_n,
                            a_n,
                            a0,
                            a2,
                            a3,
                            gamma,
                            dt,
                            P_ext_f,
                            mats,
                            elem_free_pool,
                            k_flat_scratch,
                            force_beam_column2d_scratch,
                            force_beam_column3d_scratch,
                            has_transformation_mpc,
                            constrained,
                            mpc_coeff_pool,
                            free,
                            free_count,
                            t,
                            has_zero_length_dampers,
                            v,
                            R_f,
                            a_trial,
                            v_trial,
                            F_zero_length_damp_f,
                            incremental_newmark,
                            False,
                            assembly_scratch,
                            F_int,
                            F_int_probe,
                            F_zero_length_damp,
                            mpc_force_work,
                            matrix_link_pdelta,
                            link_rate_acceleration,
                            link_rate_force,
                            integration,
                        )
                        if bearing_update_failed(
                            bearing_state_ids, uniaxial_states
                        ) or shell_cache.asd_update_failed(uniaxial_states):
                            break
                        reaction_probe_current = can_record_trial_reactions
                        search.evaluate(du_f, R_f, free_count)
                    for i in range(free_count):
                        du_f[i] *= search.solution_eta
                if bearing_update_failed(
                    bearing_state_ids, uniaxial_states
                ) or shell_cache.asd_update_failed(uniaxial_states):
                    break
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    broyden_history_s.append(_copy_vector(du_f, free_count))
                elif attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                    krylov_history.push(linear_correction, du_f, free_count)
                reaction_internal_current = assembled_at_trial

                session.note_algorithm_update()
                var cycle_result = -1
                var cycle_ended = False
                if bfgs and not need_tangent_matrix:
                    cycle_result = bfgs_history.test(
                        attempt_test_mode,
                        test_options,
                        test_update,
                        R_f,
                        free_count,
                        attempt_tol,
                        bfgs_count,
                        attempt_max_iters,
                    )
                    cycle_ended = bfgs_history.refresh
                elif broyden and not need_tangent_matrix:
                    if attempt_test_mode != NonlinearTestTypeTag.NormUnbalance:
                        cycle_result = test_state.evaluate(
                            attempt_test_mode,
                            test_options,
                            test_update,
                            R_f,
                            free_count,
                            iteration + 1,
                            attempt_max_iters,
                            attempt_tol,
                        )
                    cycle_ended = cycle_result != -1 or len(broyden_history_z) == broyden_count
                if has_algorithm_recorders and (
                    records_each_algorithm_update(attempt_algorithm_tag) or cycle_ended
                ):
                    copy_float64_contiguous(recorder_trial_v, v, total_dofs)
                    copy_float64_contiguous(recorder_trial_a, a, total_dofs)
                    if not standard_newmark or incremental_newmark:
                        _scatter_free_vector_to_full(free, v_trial, recorder_trial_v)
                        _scatter_free_vector_to_full(free, a_trial, recorder_trial_a)
                    else:
                        _update_post_step_newmark_simd(
                            u_f,
                            u_n,
                            v_n,
                            a_n,
                            a0,
                            a2,
                            a3,
                            gamma,
                            dt,
                            recorder_free_v,
                            recorder_free_a,
                        )
                        _scatter_free_vector_to_full(free, recorder_free_v, recorder_trial_v)
                        _scatter_free_vector_to_full(free, recorder_free_a, recorder_trial_a)
                    var trial_reactions: List[Float64] = []
                    sampler.sample(
                        model,
                        domain.assembly,
                        u,
                        transient_state,
                        force_beam_column3d_scratch,
                        active_element_load_state,
                        recorders,
                        0.0,
                        transient_output_files,
                        transient_output_buffers,
                        trial_reactions,
                        F_ext_step,
                        algorithm_iteration=True,
                        trial_velocity=recorder_trial_v,
                        trial_acceleration=recorder_trial_a,
                    )
                if express:
                    if iteration + 1 == max_updates:
                        converged = True
                        break
                elif bfgs or broyden:
                    if cycle_result != -1:
                        converged = cycle_result > 0
                        if do_profile and not iter_closed:
                            _append_event(
                                events,
                                events_need_comma,
                                "C",
                                frame_nonlinear_iter,
                                (Int(perf_counter_ns()) - t0) // 1000,
                            )
                        break
                elif attempt_test_mode != NonlinearTestTypeTag.NormUnbalance:
                    var result = test_state.evaluate(
                        attempt_test_mode,
                        test_options,
                        test_update,
                        R_f,
                        free_count,
                        iteration + 1,
                        attempt_max_iters,
                        attempt_tol,
                    )
                    if result != -1:
                        if do_profile and not iter_closed:
                            _append_event(
                                events,
                                events_need_comma,
                                "C",
                                frame_nonlinear_iter,
                                (Int(perf_counter_ns()) - t0) // 1000,
                            )
                        converged = result > 0
                        break
                if do_profile and not iter_closed:
                    var t_iter_end = Int(perf_counter_ns())
                    var iter_end_us = (t_iter_end - t0) // 1000
                    _append_event(events, events_need_comma, "C", frame_nonlinear_iter, iter_end_us)
            if converged:
                break

        var refresh_accepted_state = (
            not standard_newmark
            or need_comm_tangent
            # Displacement-only tests can accept without assembling the final
            # correction. Update trial material state before committing it.
            or (not reaction_internal_current and len(elem_uniaxial_state_ids) > 0)
            or needs_trial_velocity
            or len(bearing_state_ids) > 0
            or has_soil_materials
            or len(shell_cache.continuum.nonlinear) > 0
            or len(shell_cache.shell.j2_states) > 0
            or len(shell_cache.coupled_sections.elements) > 0
            or has_boundary_dynamics
            or len(shell_cache.lysmer_triangles) > 0
            or len(shell_cache.sfi_wall_indices) > 0
            or len(shell_cache.shell.asd_triangles) > 0
        )
        if converged:
            if not standard_newmark:
                integration.commit(u_n, v_n, a_n, u_f, v_trial, a_trial)
                reaction_internal_current = False
            if incremental_newmark:
                copy_float64_contiguous(v_f, v_trial, free_count)
                copy_float64_contiguous(a_f, a_trial, free_count)
            else:
                _update_post_step_newmark_simd(u_f, u_n, v_n, a_n, a0, a2, a3, gamma, dt, v_f, a_f)
            _scatter_free_vector_to_full(free, u_f, u)
            _scatter_free_vector_to_full(free, v_f, v)
            _scatter_free_vector_to_full(free, a_f, a)
            if has_transformation_mpc:
                if do_profile:
                    var t_constraints_start = Int(perf_counter_ns())
                    var constraints_start_us = (t_constraints_start - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "O",
                        frame_constraints,
                        constraints_start_us,
                    )
                _enforce_mpc_values(
                    u,
                    constrained,
                    mpc_slave_dof,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                )
                _enforce_mpc_values(
                    v,
                    constrained,
                    mpc_slave_dof,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                    len(mats.supports.dofs) > 0,
                )
                _enforce_mpc_values(
                    a,
                    constrained,
                    mpc_slave_dof,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                    len(mats.supports.dofs) > 0,
                )
                if do_profile:
                    var t_constraints_end = Int(perf_counter_ns())
                    var constraints_end_us = (t_constraints_end - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "C",
                        frame_constraints,
                        constraints_end_us,
                    )

            if len(domain.assembly.clients):
                domain.assembly.client_accel = a.copy()
            if need_comm_tangent and len(shell_cache.shell.nonlinear) > 0:
                # OpenSees commits node positions before Element::commitState
                # requests Kc. ShellNLDKGT then sees a zero nodal increment.
                for i in range(len(shell_cache.shell.nonlinear)):
                    ref state = shell_cache.shell.nonlinear[i]
                    if state.node_count == 3:
                        state.evaluating_committed_tangent = True
                        reaction_internal_current = False
            if refresh_accepted_state and not reaction_internal_current:
                if do_profile:
                    var t_asm_post_start = Int(perf_counter_ns())
                    var asm_start_us = (t_asm_post_start - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "O",
                        frame_assemble_stiffness,
                        asm_start_us,
                    )

                ref assembly_state = domain.assembly

                def assemble_accepted_state[
                    S: ElementMatrixSink
                ](mut sink: S) raises {
                    imm,
                    mut assembly_state,
                    mut force_beam_column2d_scratch,
                    mut force_beam_column3d_scratch,
                    mut assembly_scratch,
                    mut F_int,
                    mut profile,
                }:
                    assemble_global_stiffness_and_internal_native_soa(
                        model.assembly,
                        assembly_state,
                        profile,
                        active_element_load_state,
                        elem_dof_offsets,
                        elem_free_pool,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        1.0,
                        u,
                        force_beam_column2d_scratch,
                        force_beam_column3d_scratch,
                        assembly_scratch,
                        sink,
                        F_int,
                        v,
                        dt,
                        domain_time=t,
                    )

                # The soil state still needs a final trial update. Use the same
                # tangent path for other integrators, bearings and reaction output.
                if (
                    standard_newmark
                    and has_soil_materials
                    and not need_comm_tangent
                    and not record_reactions
                    and len(bearing_state_ids) == 0
                ):
                    var force_only_sink = NullMatrixSink()
                    assemble_accepted_state(force_only_sink)
                else:
                    mats.assembler.capture_element_rayleigh = element_rayleigh[2]
                    assemble_accepted_state(mats.assembler)
                    mats.assembler.capture_element_rayleigh = False
                if do_profile:
                    var t_asm_post_end = Int(perf_counter_ns())
                    var asm_end_us = (t_asm_post_end - t0) // 1000
                    _append_event(
                        events,
                        events_need_comma,
                        "C",
                        frame_assemble_stiffness,
                        asm_end_us,
                    )
                if need_comm_tangent:
                    for i in range(len(shell_cache.shell.nonlinear)):
                        shell_cache.shell.nonlinear[i].evaluating_committed_tangent = False
                converged = not (
                    bearing_update_failed(bearing_state_ids, uniaxial_states)
                    or shell_cache.asd_update_failed(uniaxial_states)
                )

        if not converged:
            if integration.tag == IntegratorTypeTag.TRBDF3:
                integration.same_dt_steps = 0
            if session.enabled or adaptive:
                _scatter_free_vector_to_full(free, u_n, u)
                _scatter_free_vector_to_full(free, v_n, v)
                _scatter_free_vector_to_full(free, a_n, a)
                if len(mats.supports.dofs) > 0 and not use_penalty:
                    mats.supports.update(
                        committed_time, time_series, time_series_values, time_series_times
                    )
                    mats.supports.apply(v, a)
                if has_transformation_mpc:
                    _enforce_mpc_values(
                        u, constrained, mpc_slave_dof, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
                    )
                    _enforce_mpc_values(
                        v,
                        constrained,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        len(mats.supports.dofs) > 0,
                    )
                    _enforce_mpc_values(
                        a,
                        constrained,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        len(mats.supports.dofs) > 0,
                    )
                _copy_nonlinear_vector(force_basic_q, force_basic_q_base)
                _copy_uniaxial_states(uniaxial_states, uniaxial_states_base)
                shell_cache.revert_trial()
                force_beam_column3d_scratch.revert_corotational()
                fiber_section2d_revert_trial_runtime_all(fiber_section_defs)
                fiber_section3d_revert_trial_runtime_all(fiber_section3d_defs)
                if adaptive and dt > analysis.variable_time_step.value().minimum:
                    next_dt = analysis.variable_time_step.value().next_step(
                        dt, session.test_history.iterations
                    )
                    if next_dt <= 0.0:
                        session.fail(step, committed_time, status=-2)
                        break
                    copy_float64_contiguous(u_f, u_n, free_count)
                    copy_float64_contiguous(v_f, v_n, free_count)
                    copy_float64_contiguous(a_f, a_n, free_count)
                    t = committed_time
                    continue
                session.fail(step, committed_time)
                break
            abort(
                "transient_nonlinear did not converge at step "
                + String(step + 1)
                + " (time "
                + String(t)
                + ")"
            )

        if refresh_accepted_state:
            reaction_internal_current = True
            if need_comm_tangent:
                if element_rayleigh[2]:
                    _add_element_rayleigh_tangents(
                        mats.assembler,
                        mats.element_rayleigh,
                        3,
                        elem_dof_offsets,
                        elem_free_pool,
                        mats.element_rayleigh_committed,
                        mats.element_rayleigh_support_committed,
                    )
                copy_values(mats.k_comm, mats.assembler.values)
                mats.support_k_comm = mats.assembler.support_values.copy()
                mats.ssp_quad_up_rayleigh.capture_committed(
                    mats.assembler, shell_cache, elem_dof_offsets, elem_free_pool
                )
                _restore_asd_t3_committed_rayleigh(
                    mats, shell_cache, shell_elem_indices, elem_dof_offsets, elem_free_pool
                )
                replace_wall3d_rayleigh(
                    mats,
                    typed_elements,
                    rayleigh_wall_indices,
                    elem_dof_offsets,
                    elem_free_pool,
                    u,
                    uniaxial_defs,
                    uniaxial_state_defs,
                    uniaxial_states,
                    elem_uniaxial_offsets,
                    elem_uniaxial_state_ids,
                    shell_cache.shell,
                    False,
                )
                if need_link_rayleigh_filter:
                    _assemble_link_filter_pair(
                        model.assembly,
                        domain.assembly,
                        mats,
                        u,
                        elem_free_pool,
                        F_link_scratch,
                    )
                    if need_comm_damp_tangent:
                        link_filtered_values(
                            mats.k_comm_damp,
                            mats.k_comm,
                            mats.k_link_all,
                            mats.k_link_rayleigh,
                        )
                else:
                    if need_comm_damp_tangent:
                        copy_values(mats.k_comm_damp, mats.k_comm)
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
        if len(mats.updating_shell_masses) > 0:
            _update_nonlinear_shell_mass(mats, shell_cache, u)
        if not standard_newmark:
            t += (1.0 - integration.time_fraction) * dt
            shell_cache.update_asd_base_motion(
                t, time_series, time_series_values, time_series_times
            )
        if integration.endpoint_weighted:
            if has_zero_length_dampers:
                F_zero_length_damp.resize(total_dofs, 0.0)
                assemble_zero_length_damping_history_sparse(
                    model,
                    domain.assembly,
                    t,
                    dt,
                    elem_free_pool,
                    True,
                    False,
                    k_flat_scratch,
                    mats.assembler,
                    F_zero_length_damp,
                )
                if has_transformation_mpc:
                    _collapse_vector_by_mpc_reusing(
                        F_zero_length_damp,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        mpc_force_work,
                    )
                _gather_from_free_simd(free, F_zero_length_damp, F_zero_length_damp_f)
            if has_transformation_mpc:
                _collapse_vector_by_mpc_into(
                    F_int, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool, mpc_force_work
                )
            ref endpoint_force = (
                Pointer(to=mpc_force_work) if has_transformation_mpc else Pointer(to=F_int)
            )[]
            _assemble_transient_residual(
                mats,
                P_ext_f,
                endpoint_force,
                free,
                F_zero_length_damp_f,
                v_f,
                a_f,
                u_f,
                integration.endpoint_residual,
            )
            _weight_hht_endpoint(
                mats,
                1.0 - integration.displacement_weight,
                1.0 - integration.mass_weight,
                integration.endpoint_residual,
            )
            transient_state.hht = HHTEndpointHistory(
                integration.endpoint_residual.copy(),
                integration.tag,
                integration.displacement_weight,
                integration.mass_weight,
                t,
            )

        commit_limit_surfaces(
            shell_cache, model.assembly, active_element_load_state, u, uniaxial_states
        )
        commit_zero_length_damping(model, uniaxial_states, domain.assembly.frequency_damping, t, dt)
        _uniaxial_commit_active_states(uniaxial_states, elem_uniaxial_state_ids)
        for i in range(len(domain.assembly.clients)):
            domain.assembly.clients[i].command(5)
        shell_cache.commit_zero_length_contacts(u)
        for i in range(len(shell_cache.pml_elements)):
            ref entry = shell_cache.pml_elements[i]
            entry.commit_step(u, elem_dof_pool, elem_dof_offsets[entry.element])
        shell_cache.commit(t, v)
        # Domain::commit zeros getDT before reactions read the retained damping force.
        _set_asd_t3_damping_step(
            shell_cache,
            t,
            0.0,
            time_series,
            time_series_values,
            time_series_times,
            retain_force=True,
        )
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

        if do_profile:
            var t_rec_start = Int(perf_counter_ns())
            var rec_start_us = (t_rec_start - t0) // 1000
            _append_event(events, events_need_comma, "O", frame_recorders, rec_start_us)
        if keep_element_displacement:
            copy_float64_contiguous(node_displacement, u, total_dofs)
            _scatter_free_vector_to_full(free, integration.full_u, node_displacement)
            if has_transformation_mpc:
                _enforce_mpc_values(
                    node_displacement,
                    constrained,
                    mpc_slave_dof,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                )
        var F_int_reaction: List[Float64] = []
        var use_solver_internal_for_reaction = (
            record_reactions
            and reaction_internal_current
            and len(shell_cache.shell.nonlinear) == 0
            and not shell_cache.shell.has_asd_concrete
            and not shell_cache.shell.has_nonlinear_asd_drilling
            and not shell_cache.shell.has_massive_wall
            and not shell_cache.shell.has_damped_asd_t3
        )
        var use_probe_for_reaction = reaction_probe_current and not use_solver_internal_for_reaction
        if record_reactions and not use_solver_internal_for_reaction and not use_probe_for_reaction:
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
            )
            if len(mats.updating_shell_masses) > 0:
                _update_nonlinear_shell_mass(mats, shell_cache, u)
        var recorder_forces_current = standard_newmark and (
            record_reactions or reaction_internal_current
        )
        ref cached_beam_slots = force_beam_column2d_scratch.recorder_force_slots
        ref cached_beam_forces = force_beam_column2d_scratch.recorder_forces
        sampler.sample(
            model,
            domain.assembly,
            u,
            transient_state,
            force_beam_column3d_scratch,
            active_element_load_state,
            recorders,
            t,
            transient_output_files,
            transient_output_buffers,
            F_int_reaction,
            F_ext_step,
            node_displacement=node_displacement,
            keep_element_displacement=keep_element_displacement,
            F_int=F_int,
            F_int_probe=F_int_probe,
            use_solver_internal_for_reaction=use_solver_internal_for_reaction,
            use_probe_for_reaction=use_probe_for_reaction,
            recorder_forces_current=recorder_forces_current,
            bilin_trial_elements=bilin_trial_elements,
            cached_beam_slots=cached_beam_slots,
            cached_beam_forces=cached_beam_forces,
            wall_damping=SIMD[DType.float64, 4](
                mats.alpha_m, mats.beta_k, mats.beta_k_init, mats.beta_k_comm
            ),
        )
        if do_profile:
            var t_rec_end = Int(perf_counter_ns())
            var rec_end_us = (t_rec_end - t0) // 1000
            _append_event(events, events_need_comma, "C", frame_recorders, rec_end_us)
            _append_event(events, events_need_comma, "C", frame_nonlinear_step, rec_end_us)
            _append_event(events, events_need_comma, "C", frame_transient_step, rec_end_us)
        if keep_element_displacement:
            copy_float64_contiguous(u_f, integration.full_u, free_count)
            swap(u, node_displacement)
        step += 1
        var command_finished = step == step_limit
        if adaptive:
            current_time_increment += dt
            command_finished = current_time_increment >= target_time_increment
            session.has_driver_time = True
            session.time = t
            if command_finished:
                session.requested_steps = step
            else:
                next_dt = analysis.variable_time_step.value().next_step(
                    dt, session.test_history.iterations
                )
                if next_dt <= 0.0:
                    session.fail(step, t, status=-2)
                    break
        if session.enabled and command_finished:
            # Both Newmark query forms use the current tangent and the native mass
            # and damping matrices. Exclude dynamic element forces requiring their
            # own trial-rate or prescribed support response.
            if (
                standard_newmark
                and pattern_type_tag == PatternTypeTag.Plain
                and not use_penalty
                and not has_coupled_elements
                and not has_boundary_dynamics
                and not has_inerter_pdelta
                and not has_zero_length_dampers
                and not has_linear_material_damping
                and not has_trial_material_damping
                and not has_modal_damping
                and not rayleigh.has_regional_damping()
                and not (element_rayleigh[0] or element_rayleigh[1] or element_rayleigh[2])
                and rayleigh_beta_k == 0.0
                and len(mats.inertia_mass_correction) == 0
                and len(mats.supports.dofs) == 0
            ):
                session.bind_transient_soe(mats, a0, a1)
            var more_steps = session.continue_steps(
                step,
                t,
                transient_pattern_scale(
                    pattern_type_tag,
                    ts_index,
                    t,
                    time_series,
                    time_series_values,
                    time_series_times,
                ),
                u,
                v,
                a,
                domain.assembly,
                force_beam_column3d_scratch,
                transient_output_files,
                transient_output_buffers,
                sampler.output.envelope_files,
                sampler.output.envelope_min,
                sampler.output.envelope_max,
                sampler.output.envelope_abs,
                can_continue=not adaptive,
                element_displacement=node_displacement,
            )
            session.transient_soe = None
            step_limit += more_steps
    if integration.tag == IntegratorTypeTag.TRBDF3:
        transient_state.trbdf3 = TRBDF3History(
            dt,
            integration.same_dt_steps,
            integration.u_previous.copy(),
            integration.u_older.copy(),
            integration.v_previous.copy(),
        )
    _set_asd_t3_damping_step(
        shell_cache, t, 0.0, time_series, time_series_values, time_series_times
    )
    clear(backend)
    sampler.output.finish(transient_output_files, transient_output_buffers)
    _write_run_progress_throttled(
        progress_path,
        "stage_complete",
        "transient_nonlinear",
        progress_stage_number,
        progress_stage_count,
        steps,
        steps,
        progress_last_ns,
    )
