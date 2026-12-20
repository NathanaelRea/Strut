from solver.run_case.analysis.transient_window import TransientWindow
from solver.assembly.stiffness_internal_frame3d import (
    matches_predictor_displacement,
    prepare_predictor_frames,
)
from elements.sfi_mvlem import sfi_mvlem_2d_form_tangent
from elements.beam2d import beam2d_corotational_global_tangent_and_internal_array
from solver.band_lapack import has_band_lapack
from solver.superlu import has_superlu
from solver.rocking_numeric import has_rocking_umfpack, use_frame_lapack
from solver.huge_pages import resize_huge
from solver.run_case.analysis.transient_state import HHTEndpointHistory
from solver.analysis_failure import analysis_failure
from tag_types import GeomTransfTag
from solver.run_case.recorder import RecorderMode, RecorderSampler, records_each_algorithm_update
from solver.assembly.stiffness_internal_shared import _assembly_filter_accepts_element, _elem_dir
from solver.assembly.context import (
    ActiveElementLoadState,
    AssemblyModel,
    AssemblyScratch,
    AssemblyState,
)
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel, AnalysisStepBase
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
    apply_tangent_weights,
    lagrange_multiplier_slots,
    is_accelerated_newton,
    is_weighted_newton,
    NewtonTangent,
    SecantHistory,
)
from solver.run_case.nonlinear_line_search import LineSearch
from elements.shell_asd_transform import asd_corotational_response
from elements.shell4 import SHELL4_DOFS, SHELL4_MATRIX_SIZE, SHELL4_SCRATCH_SIZE
from solver.assembly.stiffness_internal_surface import _ShellComputeData
from solver.parallel import unsafe_untrack
from solver.sparse_ldlt import LDLTFirstRHS
from std.collections import Array
from solver.run_case.session import SessionProgress
from solver.run_case.nonlinear_convergence import (
    ConvergenceTestState,
    line_search_required,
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
from std.collections import Dict, List, Set
from std.memory import bitcast
from elements import (
    ForceBeamColumn2dScratch,
    invalidate_force_beam_column2d_load_cache,
    reset_force_beam_column2d_scratch,
)
from materials import (
    UniMaterialDef,
    UniMaterialState,
)
from std.math import sqrt
from std.utils import StaticTuple
from std.os import abort, getenv
from sections import (
    LayeredShellSectionDef,
)
from std.sys import simd_width_of
from std.time import perf_counter_ns

from solver.assembly.frame3d_scratch import (
    Frame3dAssemblyScratch,
    invalidate_frame3d_assembly_load_cache,
    reset_frame3d_assembly_scratch,
)
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.assembly.shell_cache import ShellAssemblyCache
from sections.shell_rebar_bank import ShellRebarKind
from elements.quad_up import QuadUPVector
from solver.assembly.frame2d_scratch import Frame2dAssemblyScratch
from solver.assembly.stiffness_internal_frame2d import _assemble_frame2d_native_soa_indices
from solver.assembly.stiffness_internal_frame3d import _assemble_frame3d_native_soa_indices
from solver.run_case.linear_solver_backend import (
    collect_linear_solver_stats,
    LinearSolverBackend,
    clear,
    try_factorize_loaded,
    try_factorize_pattern,
    initialize_symbolic_from_pattern,
    save_sparse_stage,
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
    zero_values,
)
from solver.run_case.analysis.modal_damping import build_modal_damping
from solver.run_case.analysis.penalty import PenaltyMPRows
from solver.run_case.analysis.support_motion import PatternedSlaveDisplacement, SupportKinematics
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.run_case.analysis.regional_rayleigh import assemble_regional_rayleigh
from solver.dof import node_dof_index, require_dof_in_range
from solver.reorder import (
    uses_single_rank_graph_numberer,
    opensees_rcm_node_order,
    single_rank_node_order,
)
from tuning.execution import LINEAR_TIMING_MIN_EQUATIONS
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
    ElementInput,
    RayleighInput,
    SolverAttemptInput,
    PrescribedPressureInput,
)
from solver.run_case.load_state import StageLoads, uniform_excitation_acceleration
from solver.run_case.nonlinear_bfgs import BFGSHistory, bfgs_update_count, is_bfgs
from solver.run_case.nonlinear_broyden import BroydenHistory, default_broyden_count
from solver.run_case.nonlinear_solver_chain import resolve_solver_chain
from solver.run_case.nonlinear_krylov import (
    default_krylov_max_dim,
    KrylovHistory,
)
from solver.run_case.helpers import (
    _copy_nonlinear_vector,
    _collapse_vector_by_mpc,
    _collapse_vector_by_mpc_reusing,
    _collapse_vector_by_mpc_into,
    _enforce_mpc_values,
    _has_recorder_type,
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
            "RockingBC",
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


@fieldwise_init
struct _AcceptedStateSweep(ImplicitlyCopyable, Movable):
    """The element sweep at the accepted displacement before a step commits.

    It runs when `needed` and the solver's last sweep did not already leave
    `F_int` at that displacement (`reaction_internal_current`).
    """

    var needed: Bool
    var force_only: Bool


def _accepted_state_sweep(
    standard_newmark: Bool,
    need_comm_tangent: Bool,
    has_uniaxial_states: Bool,
    needs_trial_velocity: Bool,
    has_bearing_states: Bool,
    has_soil_materials: Bool,
    has_boundary_dynamics: Bool,
    record_reactions: Bool,
    tangent_sweeps_counted: Bool,
    shell_cache: SurfaceAssemblyCache,
) -> _AcceptedStateSweep:
    var needed = (
        not standard_newmark
        or need_comm_tangent
        # Displacement-only tests can accept without assembling the final
        # correction. Update trial material state before committing it.
        # Compact shell rebar is material state outside the uniaxial list.
        or has_uniaxial_states
        or shell_cache.shell.rebars.compact_count > 0
        or needs_trial_velocity
        or has_bearing_states
        or has_soil_materials
        or len(shell_cache.continuum.nonlinear) > 0
        or len(shell_cache.shell.j2_states) > 0
        or len(shell_cache.coupled_sections.elements) > 0
        or has_boundary_dynamics
        or len(shell_cache.lysmer_triangles) > 0
        or len(shell_cache.sfi_wall_indices) > 0
        or len(shell_cache.shell.asd_triangles) > 0
    )
    # Only committed-stiffness damping reads the matrix of this sweep. Keep
    # the tangent path for other integrators, bearings and reaction output,
    # and for thermal shells, which count the sweeps that form a tangent.
    # Soil models took this path first.
    var force_only = (
        standard_newmark
        and not need_comm_tangent
        and not record_reactions
        and not has_bearing_states
        and (has_soil_materials or not tangent_sweeps_counted)
    )
    return _AcceptedStateSweep(needed, force_only)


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
    nodal_acceleration: List[Float64],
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
    material_dt: Float64,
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
    mut F_link_scratch: List[Float64],
    mut F_zero_length_damp: List[Float64],
    mut mpc_force_work: List[Float64],
    matrix_link_pdelta: List[Int],
    mut link_rate_acceleration: List[Float64],
    mut link_rate_force: List[Float64],
    integration: TransientIntegrator,
    force_only: Bool = False,
    capture_predictor: Bool = False,
    skip_residual: Bool = False,
) raises:
    """R_f at the current trial state.

    With `assemble_tangent`, the tangent is assembled into `mats.assembler` and
    the uncollapsed internal force left in `F_int_full`, so the next Newton
    iteration can use them instead of evaluating every element again at the
    same displacement. `force_only` leaves the internal force there but no
    tangent, for a next iteration that keeps its tangent.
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
    if (
        mats.local_quad_full_rates
        or len(assembly_state.clients)
        or len(shell_cache.continuum.rocking_entries)
    ):
        assembly_state.client_accel.resize(len(u), 0.0)
        if mats.local_quad_full_rates or len(shell_cache.continuum.rocking_entries):
            copy_float64_contiguous(assembly_state.client_accel, nodal_acceleration, len(u))
            mats.supports.apply(v_full, assembly_state.client_accel)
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
    shell_cache.continuum.set_rocking_trial_motion(v_full, assembly_state.client_accel)
    # A residual test can accept this assembly without another stiffness sweep.
    # Save its element tangents for the next step's committed damping matrix.
    var capture = mats.has_trial_element_rayleigh or (
        assemble_tangent and mats.has_committed_element_rayleigh
    )
    if assemble_tangent and force_only and not capture:
        var force_only_sink = NullMatrixSink()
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
            force_only_sink,
            F_int_full,
            v_full,
            material_dt,
            domain_time=t,
            record_events=False,
        )
    elif assemble_tangent or capture or mats.use_current_k_damp:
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
            material_dt,
            domain_time=t,
            record_events=False,
            capture_predictor=capture_predictor,
        )
        mats.assembler.capture_element_rayleigh = False
        if mats.has_trial_element_rayleigh:
            _add_element_rayleigh_tangents(
                mats.assembler,
                mats.element_rayleigh,
                1,
                elem_dof_offsets,
                elem_free_pool,
                mats.element_rayleigh_trial,
                mats.element_rayleigh_support_trial,
            )
        # OpenSees forms the updated unbalance with the new trial tangent in
        # each element's current-stiffness Rayleigh force. The algorithm's own
        # tangent can still be from the previous trial or the initial state.
        if mats.use_current_k_damp:
            mats.support_k_current = mats.assembler.support_values.copy()
            if len(mats.k_link_all) > 0:
                var support_adjustment = _assemble_link_filter_pair(
                    assembly_model, assembly_state, mats, u, elem_free_pool, F_link_scratch
                )
                _apply_rayleigh_support_adjustment(mats.support_k_current, support_adjustment)
                link_filtered_values(
                    mats.k_current_damp,
                    mats.assembler.values,
                    mats.k_link_all,
                    mats.k_link_rayleigh,
                )
            else:
                copy_values(mats.k_current_damp, mats.assembler.values)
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
            material_dt,
            domain_time=t,
        )
    if skip_residual:
        return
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
    if has_transformation_mpc and len(force_beam_column2d_scratch.newmark_force):
        _collapse_frame_forces(
            assembly_model,
            force_beam_column2d_scratch.newmark_force,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            mpc_force_work,
        )
    elif has_transformation_mpc:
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
    if mats.local_quad_newmark:
        _assemble_quad_newmark(
            assembly_model,
            assembly_state,
            shell_cache,
            elem_dof_offsets,
            elem_dof_pool,
            free,
            u_f,
            effective_v,
            effective_a,
            v_full,
            assembly_state.client_accel,
            P_ext_f,
            0.0,
            0.0,
            mats,
            R_f,
            False,
        )
    elif len(mats.force_beam_committed_tangent):
        _assemble_force_beam_newmark(
            elem_dof_offsets,
            elem_dof_pool,
            elem_free_pool,
            force_beam_column2d_scratch,
            effective_v,
            v_full,
            effective_a,
            P_ext_f,
            0.0,
            0.0,
            mats,
            R_f,
            False,
        )
    elif len(mats.source_ordered_elements):
        _assemble_lumped_rocking_newmark(
            assembly_model,
            assembly_state,
            elem_free_pool,
            u,
            effective_v,
            effective_a,
            P_ext_f,
            0.0,
            0.0,
            mats,
            R_f,
            False,
        )
    else:
        _assemble_transient_residual(
            mats, P_ext_f, force, free, F_zero_length_damp_f, effective_v, effective_a, u_f, R_f
        )
    if integration.endpoint_weighted:
        _weight_hht_endpoint(
            mats, integration.displacement_weight, integration.endpoint_trial_mass_weight(), R_f
        )
        for i in range(len(R_f)):
            R_f[i] += integration.endpoint_residual[i]


def _restore_asd_committed_rayleigh(
    mut mats: TransientSparseMatrices,
    mut shell_cache: SurfaceAssemblyCache,
    shell_indices: List[Int],
    elem_dof_offsets: List[Int],
    elem_free_pool: List[Int],
):
    # The ASD shells omit Element::commitState and retain the stiffness
    # captured when betaKcomm was activated.
    ref cache = shell_cache.shell
    if len(cache.asd_triangles) == 0 and len(cache.corotational) == 0:
        return
    swap(mats.assembler.values, mats.k_comm)
    swap(mats.assembler.support_values, mats.support_k_comm)
    var delta = Array[Float64, SHELL4_MATRIX_SIZE](fill=0.0)
    for e in shell_indices:
        ref entry = cache.entries[cache.entry_by_element[e]]
        if entry.asd_triangle_index >= 0:
            ref state = cache.asd_triangles[entry.asd_triangle_index]
            if len(state.rayleigh_frozen_tangent) == 0:
                state.rayleigh_frozen_tangent = state.rayleigh_trial_tangent.copy()
                continue
            for i in range(len(state.rayleigh_frozen_tangent)):
                delta[i] = state.rayleigh_frozen_tangent[i] - state.rayleigh_trial_tangent[i]
        elif entry.corotational_index >= 0:
            ref state = cache.corotational[entry.corotational_index]
            if len(state.rayleigh_frozen_tangent) == 0:
                continue
            for i in range(SHELL4_MATRIX_SIZE):
                delta[i] = state.rayleigh_frozen_tangent[i] - state.rayleigh_trial_tangent[i]
        else:
            continue
        mats.assembler.add_element_matrix_borrowed(
            e,
            elem_free_pool,
            elem_dof_offsets[e],
            entry.dof_count,
            Pointer(to=delta[0]),
            entry.dof_count * entry.dof_count,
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
        cache.rebars.states(states),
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
        if elem.type == "RockingBC":
            continue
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
    resize_huge(mats.element_rayleigh_fixed, mats.nnz(), 0.0)
    resize_huge(mats.element_rayleigh_trial, mats.nnz(), 0.0)
    resize_huge(mats.element_rayleigh_committed, mats.nnz(), 0.0)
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


def _assemble_lumped_rocking_newmark(
    model: AssemblyModel,
    state: AssemblyState,
    elem_free_pool: List[Int],
    u: List[Float64],
    v: List[Float64],
    a: List[Float64],
    load: List[Float64],
    coefficient_mass: Float64,
    coefficient_damping: Float64,
    mut mats: TransientSparseMatrices,
    mut residual: List[Float64],
    form_matrix: Bool,
):
    # The Newmark tangent starts with nodal mass. Add each element's stiffness
    # and damping together before accumulating its tangent and internal forces.
    if form_matrix:
        zero_values(mats.k_effective, mats.pattern.value_count())
        for i in range(len(residual)):
            var slot = mats.pattern.diag_slot[i]
            mats.k_effective[slot] = coefficient_mass * mats.mass[slot]
    for i in range(len(residual)):
        residual[i] = 0.0
    for e in mats.source_ordered_elements:
        var offset = model.elem_dof_offsets[e]
        var tangent = Array[Float64, 36](fill=0.0)
        var force = Array[Float64, 6](fill=0.0)
        var damping = 0.0
        if model.typed_elements[e].rocking_bc:
            ref cache = state.shell_cache.continuum
            ref element = cache.entries[cache.index_by_element[e]].element.rocking_bc.value()
            var global_force = element.trial_global_force()
            for i in range(6):
                force[i] = global_force[i]
            for i in range(36):
                tangent[i] = element.trial_stiffness[i]
        else:
            var local = Array[Float64, 6](fill=0.0)
            for i in range(6):
                local[i] = u[model.elem_dof_pool[offset + i]]
            var node_offset = model.elem_node_offsets[e]
            var first = model.elem_node_pool[node_offset]
            var second = model.elem_node_pool[node_offset + 1]
            ref section = model.typed_sections_by_id[model.elem_section_ids[e]]
            beam2d_corotational_global_tangent_and_internal_array(
                section.E,
                section.A,
                section.I,
                model.node_x[first],
                model.node_y[first],
                model.node_x[second],
                model.node_y[second],
                local,
                tangent,
                force,
                section.bending_z,
            )
            if not model.typed_elements[e].exclude_frame_rayleigh:
                damping = mats.beta_k
        for i in range(6):
            var row = elem_free_pool[offset + i]
            if row < 0:
                continue
            var damping_force = 0.0
            for j in range(6):
                var col = elem_free_pool[offset + j]
                if col < 0:
                    continue
                var stiffness = tangent[6 * i + j]
                var damping_term = damping * stiffness
                damping_force += damping_term * v[col]
                if form_matrix:
                    var slot = mats.pattern.require_slot(row, col)
                    mats.k_effective[slot] += stiffness + coefficient_damping * damping_term
            residual[row] -= force[i] + damping_force
    for i in range(len(residual)):
        var mass = mats.mass[mats.pattern.diag_slot[i]]
        var inertia = mass * a[i]
        mats.inertia_force[i] = inertia
        residual[i] += load[i] - inertia


def _collapse_frame_forces(
    model: AssemblyModel,
    forces: List[Float64],
    row_offsets: List[Int],
    dofs: List[Int],
    coefficients: List[Float64],
    mut work: List[Float64],
):
    # TransformationFE contributes each element directly to the retained
    # equations. Grouping the two ends of a stiff beam by node first loses
    # the small unbalanced moment when both rotations share an equation.
    zero_values(work, model.node_count * model.ndf)
    for e in range(len(model.typed_elements)):
        for i in range(6):
            var dof = model.elem_dof_pool[model.elem_dof_offsets[e] + i]
            for j in range(row_offsets[dof], row_offsets[dof + 1]):
                work[dofs[j]] += coefficients[j] * forces[6 * e + i]


def _assemble_force_beam_newmark(
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    elem_free_pool: List[Int],
    scratch: ForceBeamColumn2dScratch,
    velocity: List[Float64],
    nodal_velocity: List[Float64],
    acceleration: List[Float64],
    load: List[Float64],
    mass_scale: Float64,
    damping_scale: Float64,
    mut mats: TransientSparseMatrices,
    mut residual: List[Float64],
    form_matrix: Bool,
):
    # TransientIntegrator adds nodal tangent rows first, then the complete
    # tangent of each element. The residual uses the reverse contribution order.
    zero_values(residual, len(residual))
    if form_matrix:
        zero_values(mats.k_effective, mats.pattern.value_count())
        for i in range(len(residual)):
            var slot = mats.pattern.diag_slot[i]
            var mass = mats.mass[slot]
            mats.k_effective[slot] = damping_scale * (mats.alpha_m * mass) + mass_scale * mass
    for e in mats.source_ordered_elements:
        var offset = elem_dof_offsets[e]
        for i in range(6):
            var row = elem_free_pool[offset + i]
            if row < 0:
                continue
            var damping_force = 0.0
            for j in range(6):
                var col = elem_free_pool[offset + j]
                var local = e * 36 + i * 6 + j
                var damping = mats.beta_k_comm * mats.force_beam_committed_tangent[local]
                var rate = velocity[col] if col >= 0 else nodal_velocity[elem_dof_pool[offset + j]]
                damping_force += damping * rate
                if form_matrix and col >= 0:
                    var slot = mats.pattern.require_slot(row, col)
                    mats.k_effective[slot] += (
                        scratch.newmark_tangent[local] + damping_scale * damping
                    )
            residual[row] -= scratch.newmark_force[e * 6 + i] + damping_force
    for i in range(len(residual)):
        var mass = mats.mass[mats.pattern.diag_slot[i]]
        var inertia = mass * acceleration[i]
        mats.inertia_force[i] = inertia
        var unbalanced = load[i] - inertia
        if mats.alpha_m != 0.0:
            unbalanced -= mass * (mats.alpha_m * velocity[i])
        residual[i] += unbalanced


def _is_soil_link(model: AssemblyModel, element: Int) -> Bool:
    ref elem = model.typed_elements[element]
    var offset = model.elem_uniaxial_offsets[element]
    var count = model.elem_uniaxial_counts[element]
    for m in range(count):
        var state_id = model.elem_uniaxial_state_ids[offset + m]
        ref definition = model.uniaxial_defs[model.uniaxial_state_defs[state_id]]
        if uni_mat_needs_trial_rate(definition):
            return False
    if elem.type == "truss":
        return model.ndm == 2 and elem.rho == 0.0 and not elem.truss_aux
    if (
        elem.type != "zeroLength"
        or elem.has_orient_x
        or elem.has_orient_y
        or elem.damp_material_count != 0
        or elem.damping_tag >= 0
        or elem.vertical_gate
    ):
        return False
    var directions = Set[Int]()
    for m in range(count):
        var direction = _elem_dir(elem, m)
        if direction < 1 or direction > 2 or direction in directions:
            return False
        directions.add(direction)
    return True


def _assemble_soil_link_newmark(
    model: AssemblyModel,
    analysis: AssemblyState,
    element: Int,
    mut mats: TransientSparseMatrices,
    mut residual: List[Float64],
    form_matrix: Bool,
):
    ref elem = model.typed_elements[element]
    ref equations = mats.local_quad_equations
    var offset = model.elem_dof_offsets[element]
    var nodes_width = elem.dof_count // 2
    var state_offset = model.elem_uniaxial_offsets[element]
    if elem.type == "zeroLength":
        for m in range(model.elem_uniaxial_counts[element]):
            var direction = _elem_dir(elem, m) - 1
            var first = equations[offset + direction]
            var last = equations[offset + nodes_width + direction]
            ref state = analysis.uniaxial_states[model.elem_uniaxial_state_ids[state_offset + m]]
            if first >= 0:
                residual[first] += state.sig_t
                if form_matrix:
                    mats.k_effective[mats.pattern.diag_slot[first]] += state.tangent_t
            if last >= 0:
                residual[last] -= state.sig_t
                if form_matrix:
                    mats.k_effective[mats.pattern.diag_slot[last]] += state.tangent_t
            if form_matrix and first >= 0 and last >= 0:
                mats.k_effective[mats.pattern.require_slot(first, last)] -= state.tangent_t
                mats.k_effective[mats.pattern.require_slot(last, first)] -= state.tangent_t
        return

    ref first = model.typed_nodes[elem.node_index_1]
    ref last = model.typed_nodes[elem.node_index_2]
    var dx = last.x - first.x + elem.truss_reference_shift[0]
    var dy = last.y - first.y + elem.truss_reference_shift[1]
    var length = sqrt(dx * dx + dy * dy)
    var directions = SIMD[DType.float64, 4](dx / length, dy / length, -dx / length, -dy / length)
    ref state = analysis.uniaxial_states[model.elem_uniaxial_state_ids[state_offset]]
    var force = state.sig_t * elem.area
    var stiffness = state.tangent_t * elem.area / length
    var dofs = StaticTuple[Int, 4](
        equations[offset],
        equations[offset + 1],
        equations[offset + nodes_width],
        equations[offset + nodes_width + 1],
    )
    for i in range(4):
        var row = dofs[i]
        if row < 0:
            continue
        residual[row] += directions[i] * force
        if form_matrix:
            for j in range(4):
                var col = dofs[j]
                if col >= 0:
                    mats.k_effective[mats.pattern.require_slot(row, col)] += (
                        directions[i] * directions[j] * stiffness
                    )


def _assemble_quad_newmark(
    model: AssemblyModel,
    state: AssemblyState,
    cache: SurfaceAssemblyCache,
    offsets: List[Int],
    element_dofs: List[Int],
    free_dofs: List[Int],
    u: List[Float64],
    v: List[Float64],
    a: List[Float64],
    full_v: List[Float64],
    full_a: List[Float64],
    load: List[Float64],
    mass_scale: Float64,
    damping_scale: Float64,
    mut mats: TransientSparseMatrices,
    mut residual: List[Float64],
    form_matrix: Bool,
):
    # Combine mass, damping and stiffness before scattering each element.
    # In the residual, the quadrilaterals assemble their element forces before
    # the equation system combines the contributions of equalDOF nodes.
    ref equations = mats.local_quad_equations
    zero_values(residual, len(load))
    if form_matrix:
        zero_values(mats.k_effective, mats.nnz())
        # Newmark scatters each nodal tangent before the element tangents.
        for i in range(len(load)):
            var mass = mats.local_quad_nodal_mass[i]
            var damping = mass * mats.alpha_m
            mats.k_effective[mats.pattern.diag_slot[i]] = (
                damping_scale * damping + mass_scale * mass
            )
    for element in mats.source_ordered_elements:
        var up_index = cache.up_quad_index[element]
        var quad_index = cache.quad_index[element]
        if quad_index >= 0:
            ref quad = cache.quads[quad_index]
            var offset = offsets[element]
            for i in range(8):
                var row = equations[offset + i]
                if row < 0:
                    continue
                var quake_load = 0.0
                for direction, acceleration in mats.local_quad_excitation:
                    if i % 2 == direction:
                        quake_load -= quad.mass[i] * acceleration
                var force = quad.local_force[i] - quake_load
                var damping_force = 0.0
                if quad.mass[i] != 0.0:
                    force += quad.mass[i] * a[row]
                for j in range(8):
                    var col = equations[offset + j]
                    if col < 0:
                        continue
                    var index = 8 * i + j
                    var damping = mats.beta_k * quad.local_tangent[index]
                    if mats.local_standard_quad_up:
                        damping += mats.beta_k_init * quad.local_initial_tangent[index]
                    if i == j:
                        damping = mats.alpha_m * quad.mass[i] + damping
                    damping_force += damping * v[col]
                residual[row] -= force + damping_force
            if form_matrix:
                for j in range(8):
                    var col = equations[offset + j]
                    if col < 0:
                        continue
                    for i in range(8):
                        var row = equations[offset + i]
                        if row < 0:
                            continue
                        var index = 8 * i + j
                        var tangent = quad.local_tangent[index]
                        var damping = mats.beta_k * tangent
                        if mats.local_standard_quad_up:
                            damping += mats.beta_k_init * quad.local_initial_tangent[index]
                        if i == j:
                            damping = mats.alpha_m * quad.mass[i] + damping
                        var value = tangent + damping_scale * damping
                        if i == j:
                            value += mass_scale * quad.mass[i]
                        mats.k_effective[mats.pattern.require_slot(row, col)] += value
            continue
        var brick_index = cache.up_brick_index[element]
        if brick_index >= 0:
            ref entry = cache.up_bricks[brick_index]
            var offset = offsets[element]
            for i in range(32):
                var row = equations[offset + i]
                var force = entry.local_force[i]
                for j in range(32):
                    var col = equations[offset + j]
                    force += entry.mass[32 * i + j] * a[col]
                for j in range(32):
                    var col = equations[offset + j]
                    var damping = entry.newmark_damping(32 * i + j, mats.alpha_m, mats.beta_k)
                    force += damping * v[col]
                residual[row] -= force
            if form_matrix:
                for j in range(32):
                    var col = equations[offset + j]
                    for i in range(32):
                        var row = equations[offset + i]
                        var index = 32 * i + j
                        var damping = entry.newmark_damping(index, mats.alpha_m, mats.beta_k)
                        var value = entry.local_tangent[index] + damping_scale * damping
                        value += mass_scale * entry.mass[index]
                        mats.k_effective[mats.pattern.require_slot(row, col)] += value
            continue
        if up_index < 0:
            if mats.local_standard_quad_up:
                _assemble_soil_link_newmark(model, state, element, mats, residual, form_matrix)
                continue
            var (first, second, coefficient) = mats.local_quad_dashpots[element]
            var first_velocity = v[first] if first >= 0 else 0.0
            var second_velocity = v[second] if second >= 0 else 0.0
            var force = coefficient * (second_velocity - first_velocity)
            if first >= 0:
                residual[first] += force
            if second >= 0:
                residual[second] -= force
            if form_matrix:
                var damping = damping_scale * coefficient
                if first >= 0:
                    mats.k_effective[mats.pattern.diag_slot[first]] += damping
                if second >= 0:
                    mats.k_effective[mats.pattern.diag_slot[second]] += damping
                if first >= 0 and second >= 0:
                    mats.k_effective[mats.pattern.require_slot(first, second)] -= damping
                    mats.k_effective[mats.pattern.require_slot(second, first)] -= damping
            continue
        ref entry = cache.up_quads[up_index]
        var offset = offsets[element]
        var size = entry.dofs
        # The u-p element adds inertia and damping, including imposed rates,
        # before Transformation projects its residual into the equation system.
        ref kinematic_dofs = (
            Pointer(to=element_dofs) if mats.local_quad_full_rates else Pointer(to=equations)
        )[]
        ref velocity = (Pointer(to=full_v) if mats.local_quad_full_rates else Pointer(to=v))[]
        ref acceleration = (Pointer(to=full_a) if mats.local_quad_full_rates else Pointer(to=a))[]
        for i in range(size):
            var row = equations[offset + i]
            if row < 0:
                continue
            var quake_load = 0.0
            for direction, acceleration in mats.local_quad_excitation:
                for j in range(direction, size, 3):
                    quake_load -= entry.mass[i * size + j] * acceleration
            var force = entry.local_force[i] - quake_load
            for j in range(size):
                force += entry.mass[i * size + j] * acceleration[kinematic_dofs[offset + j]]
            for j in range(size):
                var index = i * size + j
                var damping = entry.newmark_damping(
                    index, mats.alpha_m, mats.beta_k, mats.beta_k_init
                )
                force += damping * velocity[kinematic_dofs[offset + j]]
            residual[row] -= force
        if form_matrix:
            for j in range(size):
                var col = equations[offset + j]
                if col < 0:
                    continue
                for i in range(size):
                    var row = equations[offset + i]
                    if row < 0:
                        continue
                    var index = i * size + j
                    var damping = entry.newmark_damping(
                        index, mats.alpha_m, mats.beta_k, mats.beta_k_init
                    )
                    var value = entry.local_tangent[index] + damping_scale * damping
                    value += mass_scale * entry.mass[index]
                    mats.k_effective[mats.pattern.require_slot(row, col)] += value
    mats.penalty.subtract_force(u, residual, multiply_mp_before_subtraction=True)
    for i in range(len(load)):
        # The node combines its load and inertia before Newmark scatters it.
        var mass = mats.local_quad_nodal_mass[i]
        var nodal_load = load[i]
        for direction, acceleration in mats.local_quad_excitation:
            if free_dofs[i] % model.ndf == direction:
                nodal_load -= mass * acceleration
        var nodal_force = nodal_load - mass * a[i]
        if mats.alpha_m != 0.0:
            nodal_force += mass * (-mats.alpha_m * v[i])
        residual[i] += nodal_force
    if form_matrix:
        mats.penalty.add_tangent_to(mats.pattern, mats.k_effective)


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
    mats.newmark_residual(P_ext_f, F_int, free, F_zero_length_damp_f, v_trial, a_trial, R_f)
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


def _form_sfi_mvlem_newmark_tangents(
    model: AssemblyModel,
    mut state: AssemblyState,
    elements: List[Int],
    elem_free_pool: List[Int],
    mut mats: TransientSparseMatrices,
) raises:
    # The residual has already advanced each wall once. Newmark::formEleTangent
    # then reads K through addKtToTang, followed by another getter for betaK in
    # addCtoTang. The residual continues to use its earlier damping matrix.
    var support = mats.assembler.support_values.copy()
    var capture = mats.assembler.capture_tangent_scratch
    mats.assembler.capture_tangent_scratch = False
    for e in elements:
        ref elem = model.typed_elements[e]
        ref tangent = state.sfi_mvlem_tangents[e]
        var residual_tangent = tangent.copy()
        var difference = tangent.copy()
        for damping_pass in range(2):
            sfi_mvlem_2d_form_tangent(
                elem.wall,
                model.elem_uniaxial_offsets[e],
                model.elem_uniaxial_state_ids,
                state.uniaxial_states,
                False,
                tangent,
            )
            for i in range(elem.dof_count):
                for j in range(elem.dof_count):
                    difference[i][j] = tangent[i][j] - residual_tangent[i][j]
            if damping_pass == 0:
                swap(mats.assembler.values, mats.k_tangent)
            else:
                swap(mats.assembler.values, mats.k_damp)
            mats.assembler.add_element_matrix(
                e, elem_free_pool, model.elem_dof_offsets[e], elem.dof_count, difference
            )
            if damping_pass == 0:
                swap(mats.assembler.values, mats.k_tangent)
            else:
                swap(mats.assembler.values, mats.k_damp)
    mats.assembler.capture_tangent_scratch = capture
    mats.assembler.support_values = support^


def _can_filter_committed_links_in_place(mats: TransientSparseMatrices) -> Bool:
    var count = len(mats.k_comm)
    return (
        count > 0
        and len(mats.k_link_rayleigh) == 0
        and mats.use_k_comm_damp
        and mats.assembler.constrained_column_offset < 0
        and not mats.assembler.buffer_element_assembly
        and len(mats.k_comm_damp) == count
        and len(mats.k_link_all) == count
        and len(mats.assembler.scatter.elem_slot_start) == mats.assembler.scatter.elem_count + 1
    )


def _assemble_link_filter_pair(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut mats: TransientSparseMatrices,
    u: List[Float64],
    elem_free_pool: List[Int],
    mut F_link_scratch: List[Float64],
    track_elements: Bool = False,
) -> List[Float64]:
    """Assemble the link tangents for Rayleigh damping and return their support adjustment."""
    ref typed_elements = assembly_model.typed_elements
    ref shell_cache = assembly_state.shell_cache
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    var support_tangent = mats.assembler.support_values.copy()
    swap(mats.assembler.values, mats.k_link_all)
    # `_filter_committed_links` reads the elements scattered into k_link_all,
    # and leaves it all +0.0 when it has cleared them again.
    mats.assembler.values_are_zero = mats.link_all_clean and len(mats.assembler.values) > 0
    mats.link_all_clean = False
    mats.assembler.tracked_elements.clear()
    mats.assembler.track_elements = track_elements
    assemble_link_stiffness_native(
        assembly_model,
        assembly_state,
        u,
        elem_dof_offsets,
        elem_free_pool,
        False,
        mats.assembler,
        F_link_scratch,
        skip_participating_sfi_mvlem=True,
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
    mats.assembler.track_elements = False
    mats.assembler.values_are_zero = False
    swap(mats.assembler.values, mats.k_link_all)
    var support_link_all = mats.assembler.support_values.copy()
    swap(mats.assembler.values, mats.k_link_rayleigh)
    if len(mats.assembler.values) == 0:
        # Still reset the support and element Rayleigh scratch.
        mats.assembler.zero_matrix()
    else:
        assemble_link_stiffness_native(
            assembly_model,
            assembly_state,
            u,
            elem_dof_offsets,
            elem_free_pool,
            True,
            mats.assembler,
            F_link_scratch,
            skip_participating_sfi_mvlem=True,
        )
    swap(mats.assembler.values, mats.k_link_rayleigh)
    for i in range(len(support_link_all)):
        support_link_all[i] = mats.assembler.support_values[i] - support_link_all[i]
    mats.assembler.support_values = support_tangent^
    return support_link_all^


def _filter_committed_links(mut mats: TransientSparseMatrices, tracked: Bool):
    """Form the committed damping tangent from the freshly assembled link pair.

    For the tracked path, slots outside the scattered elements receive
    (k - +0.0) + +0.0. The assembled k is accumulated from +0.0, so it
    cannot be -0.0. Swap the buffers, then update the scattered slots
    and clear them for the next assembly. While filtering is active,
    damping reads k_comm_damp and the next commit replaces k_comm.
    """
    if not tracked:
        link_filtered_values(mats.k_comm_damp, mats.k_comm, mats.k_link_all, mats.k_link_rayleigh)
        return
    swap(mats.k_comm_damp, mats.k_comm)
    for i in range(len(mats.assembler.tracked_elements)):
        var e = mats.assembler.tracked_elements[i]
        var first = mats.assembler.scatter.elem_slot_start[e]
        var last = mats.assembler.scatter.elem_slot_start[e + 1]
        for p in range(first, last):
            var s = Int(mats.assembler.scatter.slots[p])
            # A slot shared by two links is formed once: its second visit
            # subtracts the cleared +0.0 from a value that is not -0.0.
            mats.k_comm_damp[s] = (mats.k_comm_damp[s] - mats.k_link_all[s]) + 0.0
            mats.k_link_all[s] = 0.0
    mats.link_all_clean = True


def _filter_committed_links_preserving_assembly(mut mats: TransientSparseMatrices, tracked: Bool):
    """Form `k_comm_damp` from `mats.assembler.values` without copying 61 MB when tracked.

    Swaps `k_comm_damp` with `assembler.values`, filters the sparse link slots in place,
    and records the pre-filtered values so the next predictor can read `k_comm_damp` once
    (or materialize `assembler.values` on demand for non-fast paths).
    """
    if not tracked:
        mats.predictor_uses_comm_storage = False
        copy_values(mats.k_comm, mats.assembler.values)
        link_filtered_values(mats.k_comm_damp, mats.k_comm, mats.k_link_all, mats.k_link_rayleigh)
        return
    swap(mats.k_comm_damp, mats.assembler.values)
    mats.predictor_link_slots.clear()
    mats.predictor_link_full_values.clear()
    for i in range(len(mats.assembler.tracked_elements)):
        var e = mats.assembler.tracked_elements[i]
        var first = mats.assembler.scatter.elem_slot_start[e]
        var last = mats.assembler.scatter.elem_slot_start[e + 1]
        for p in range(first, last):
            var s = Int(mats.assembler.scatter.slots[p])
            var old_val = mats.k_comm_damp[s]
            var new_val = (old_val - mats.k_link_all[s]) + 0.0
            if bitcast[DType.uint64](new_val) != bitcast[DType.uint64](old_val):
                mats.predictor_link_slots.append(s)
                mats.predictor_link_full_values.append(old_val)
                mats.k_comm_damp[s] = new_val
            mats.k_link_all[s] = 0.0
    mats.link_all_clean = True
    mats.predictor_uses_comm_storage = True


@always_inline
def _adaptive_gmres_tol(test_mode: Int, attempt_tol: Float64) -> Float64:
    if (
        test_mode == NonlinearTestTypeTag.NormDispIncr
        or test_mode == NonlinearTestTypeTag.MaxDispIncr
        or test_mode == NonlinearTestTypeTag.RelativeNormDispIncr
        or test_mode == NonlinearTestTypeTag.RelativeTotalNormDispIncr
    ):
        return max(1.0e-11, min(1.0e-7, attempt_tol * 1.0e-4))
    return max(1.0e-11, min(1.0e-9, attempt_tol * 1.0e-3))


def _whole_predictor_shells_eligible(model: AssemblyModel, cache: ShellAssemblyCache) -> Bool:
    if (
        cache.has_alternative_shells
        or len(cache.thermal_elements) != 0
        or cache.gpu_shells.active()
        or cache.gpu_shells.pending
    ):
        return False
    ref sections = model.layered_shell_section_defs
    ref defs = model.uniaxial_defs
    for e in model.shell_elem_indices:
        ref entry = cache.entries[cache.entry_by_element[e]]
        if entry.section < 0:
            continue
        ref sec = sections[entry.section]
        if not sec.batch or len(sec.j2_layers) != 0:
            return False
        for r in range(len(sec.rebars)):
            ref layer = sec.rebars[r]
            if layer.thermal:
                return False
            ref mat_def = defs[layer.definition]
            if mat_def.mat_type == UniMaterialTypeTag.Steel02 and mat_def.p10 != 0.0:
                return False
        var rebar_total = 4 * len(sec.rebars)
        for i in range(rebar_total):
            if cache.rebars.points[entry.state_offset + i].kind == ShellRebarKind.Generic:
                return False
    return True


def _whole_predictor_all_captured_valid(
    frame_scratch: Frame3dAssemblyScratch,
    assembly_scratch: AssemblyScratch,
    shell_cache: ShellAssemblyCache,
    frame_count: Int,
    truss_count: Int,
) -> Bool:
    if shell_cache.concrete_s_yielded_in_sweep:
        return False
    if len(frame_scratch.predictor_valid) != frame_count:
        return False
    for i in range(frame_count):
        if not frame_scratch.predictor_valid[i]:
            return False
    if len(assembly_scratch.predictor_trusses) != truss_count:
        return False
    for i in range(truss_count):
        if not assembly_scratch.predictor_trusses[i].valid:
            return False
    return True


def _whole_predictor_trusses_match(
    model: AssemblyModel,
    state: AssemblyState,
    assembly_scratch: AssemblyScratch,
) -> Bool:
    ref truss_indices = model.truss_elem_indices
    if len(assembly_scratch.predictor_trusses) != len(truss_indices):
        return False
    for idx in range(len(truss_indices)):
        var e = truss_indices[idx]
        var state_index = model.elem_uniaxial_state_ids[model.elem_uniaxial_offsets[e]]
        ref mat_state = state.uniaxial_states[state_index]
        ref prev = assembly_scratch.predictor_trusses[idx]
        if (
            not prev.valid
            or bitcast[DType.uint64](prev.response[0]) != bitcast[DType.uint64](mat_state.eps_t)
            or bitcast[DType.uint64](prev.response[1]) != bitcast[DType.uint64](mat_state.sig_t)
            or bitcast[DType.uint64](prev.response[2]) != bitcast[DType.uint64](mat_state.tangent_t)
        ):
            return False
    return True


def _apply_rayleigh_support_adjustment(mut tangent: List[Float64], adjustment: List[Float64]):
    for i in range(len(tangent)):
        tangent[i] += adjustment[i]


def run_transient_nonlinear(
    model: AnalysisModel,
    mut domain: AnalysisDomain,
    mut profile: AnalysisProfile,
    analysis: AnalysisInput,
    prescribed_pressures: List[PrescribedPressureInput],
    penalty_sp_dofs: List[Int],
    penalty_sp_values: List[Float64],
    steps: Int,
    loads: StageLoads[_],
    analysis_solver_chain_pool: List[SolverAttemptInput],
    rayleigh: RayleighInput,
    rayleigh_alpha_m: Float64,
    rayleigh_beta_k: Float64,
    rayleigh_beta_k_init: Float64,
    rayleigh_beta_k_comm: Float64,
    mut transient_output_files: List[String],
    mut transient_output_buffers: List[String],
    progress_path: String,
    progress_stage_number: Int,
    progress_stage_count: Int,
    mut progress_last_ns: Int,
    mut session: SessionProgress,
    mut transient_window: TransientWindow,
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
    shell_cache.continuum.set_rocking_damping(rayleigh_beta_k, rayleigh, typed_elements)
    var base_has_transformation_mpc = model.has_transformation_mpc
    ref mpc_slave_dof = model.mpc_slave_dof
    var released = Set[Int]()
    for key in analysis.supplemental.released_fixities:
        var index = node_dof_index(id_to_index[key[0]], key[1], ndf)
        if mpc_slave_dof[index]:
            raise Error("cannot release a fixed DOF that is also an MP slave")
        released.add(index)
    var released_offsets: List[Int] = []
    var released_pool: List[Int] = []
    var released_coeffs: List[Float64] = []
    var released_mask: List[Bool] = []
    if len(released) > 0:
        released_mask = model.constrained.copy()
        for dof in range(total_dofs):
            released_offsets.append(len(released_pool))
            if dof in released:
                released_mask[dof] = False
                released_pool.append(dof)
                released_coeffs.append(1.0)
            else:
                for row in range(model.mpc_row_offsets[dof], model.mpc_row_offsets[dof + 1]):
                    released_pool.append(model.mpc_dof_pool[row])
                    released_coeffs.append(model.mpc_coeff_pool[row])
        released_offsets.append(len(released_pool))
    ref mpc_row_offsets = (
        Pointer(to=released_offsets).as_imm() if len(released)
        > 0 else Pointer(to=model.mpc_row_offsets).as_imm()
    )[]
    ref mpc_dof_pool = (
        Pointer(to=released_pool).as_imm() if len(released)
        > 0 else Pointer(to=model.mpc_dof_pool).as_imm()
    )[]
    ref mpc_coeff_pool = (
        Pointer(to=released_coeffs).as_imm() if len(released)
        > 0 else Pointer(to=model.mpc_coeff_pool).as_imm()
    )[]
    ref constrained = (
        Pointer(to=released_mask).as_imm() if len(released)
        > 0 else Pointer(to=model.constrained).as_imm()
    )[]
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
    loads.validate_transient()

    var attempts = resolve_solver_chain(analysis, analysis_solver_chain_pool, True)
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

    var standard_newmark = uses_default_newmark(analysis)
    transient_window.expect(steps, standard_newmark and not adaptive)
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

    var has_thermal_pendulum = False
    var has_bearings_using_trial_velocity = False
    var has_incremental_element = False
    for element in typed_elements:
        if element.type_tag in [ElementTypeTag.ForceBeamColumn2d, ElementTypeTag.ZeroLength]:
            has_incremental_element = True
        if element.type == "TripleFrictionPendulumX":
            has_thermal_pendulum = True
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
    var has_rocking = len(shell_cache.continuum.rocking_entries) > 0
    var needs_trial_velocity = (
        has_rocking
        or has_rate_material
        or has_bearings_using_trial_velocity
        or len(matrix_link_pdelta) != 0
        or len(domain.assembly.clients) > 0
    )
    # With small corrections, subtracting absolute displacements loses
    # precision in the inertia residual. Follow Newmark::update and
    # accumulate each correction in velocity and acceleration.
    var incremental_newmark = (
        not standard_newmark
        or one_correction
        or needs_trial_velocity
        or has_soil_materials
        or has_incremental_element
        or (ndm == 3 and ndf == 6)
    )
    var force_beam_band = (
        analysis.system_tag == AnalysisSystemTag.BandGeneral
        and use_frame_lapack()
        and (
            ElementTypeTag.ForceBeamColumn2d in model.assembly.elem_type_tags
            or ElementTypeTag.ForceBeamColumn3d in model.assembly.elem_type_tags
        )
    )
    var rate_umfpack = has_rate_material and analysis.system_tag == AnalysisSystemTag.UmfPack
    var parallel_numbering = uses_single_rank_graph_numberer(
        analysis.numberer_tag, include_rcm=use_penalty and len(penalty_mp_rows.blocks) > 0
    )
    var use_opensees_numbering = parallel_numbering or (
        (
            has_coupled_elements
            or has_soil_materials
            or has_rocking
            or rate_umfpack
            or force_beam_band
        )
        and analysis.numberer_tag == NumbererTag.RCM
    )
    var has_prescribed_pressures = len(prescribed_pressures) > 0
    var patterned_dofs = Set[Int]()
    var blocked_dofs = Set[Int]()
    var support_kinematics = SupportKinematics(
        analysis.supplemental.support_motions,
        typed_nodes,
        id_to_index,
        ndf,
        time_series,
        not use_penalty and analysis.supplemental.impose_support_displacements,
        analysis.supplemental.support_displacement_count,
    )
    # At handler setup, Transformation numbers all SP constraints,
    # including imposed motions on previously free support DOFs.
    if not use_penalty and analysis.supplemental.impose_support_displacements:
        for i in range(len(support_kinematics.dofs)):
            var index = support_kinematics.dofs[i]
            if (
                not constrained[index]
                and not mpc_slave_dof[index]
                and (
                    analysis.supplemental.support_displacement_count < 0
                    or i < analysis.supplemental.support_displacement_count
                )
            ):
                blocked_dofs.add(index)
    var slave_sp_dofs = Set[Int]()
    var slave_sp_nodes = Set[Int]()
    for sp in analysis.supplemental.pattern_displacements:
        var node = id_to_index[sp.node]
        var index = node_dof_index(node, sp.dof, ndf)
        if not mpc_slave_dof[index]:
            patterned_dofs.add(index)
        else:
            slave_sp_dofs.add(index)
            slave_sp_nodes.add(node)
            # TransformationDOF_Group::addSP_Constraint writes this dependent
            # SP's ID into the next independent slot, if there is one.
            for dof in range(sp.dof + 1, typed_nodes[node].ndf + 1):
                var candidate = node_dof_index(node, dof, ndf)
                if not mpc_slave_dof[candidate]:
                    blocked_dofs.add(candidate)
                    break
    var has_patterned_displacements = len(patterned_dofs) > 0
    var has_prescribed_loads = has_prescribed_pressures or (
        has_patterned_displacements and has_coupled_elements
    )
    var pressure_dofs: List[Int] = []
    var pressure_load: List[Float64] = []
    var prescribed_velocity: List[Float64] = []
    var prescribed_acceleration: List[Float64] = []
    if has_prescribed_loads:
        prescribed_velocity.resize(total_dofs, 0.0)
        prescribed_acceleration.resize(total_dofs, 0.0)
        pressure_load.resize(total_dofs, 0.0)
        # Pattern SPs change only displacement. The rates left behind when an
        # equation becomes constrained still contribute to the u-p residual.
        for index in patterned_dofs:
            prescribed_velocity[index] = transient_state.velocity[index]
            prescribed_acceleration[index] = transient_state.acceleration[index]
        if has_patterned_displacements and has_transformation_mpc:
            _enforce_mpc_values(
                prescribed_velocity,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                True,
            )
            _enforce_mpc_values(
                prescribed_acceleration,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                True,
            )
        if (
            not has_coupled_elements
            or analysis.constraints_tag != ConstraintHandlerTag.Transformation
        ):
            abort("prescribed pore pressure requires coupled elements and Transformation")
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
    var layout_changed = has_patterned_displacements or len(released) > 0 or len(blocked_dofs) > 0
    if use_opensees_numbering or use_penalty or has_prescribed_pressures or layout_changed:
        var active: List[Bool] = []
        active.resize(total_dofs, use_penalty)
        if not use_penalty:
            for dof in base_free:
                active[dof] = True
        for index in released:
            active[index] = True
        for index in patterned_dofs:
            active[index] = False
        for index in blocked_dofs:
            active[index] = False
        for index in pressure_dofs:
            active[index] = False
        var node_order: List[Int] = []
        if use_opensees_numbering:
            var extra_edges: List[Int] = []
            if use_penalty:
                extra_edges = penalty_mp_rows.reordering_edges()
            # The Transformation handler numbers only the active elements.
            # The saved Lagrange overlay serves the preceding gravity stage.
            var include_lagrange = (
                model.assembly.lagrange_overlay_node_start < 0
                or analysis.constraints_tag == ConstraintHandlerTag.Lagrange
            )
            if parallel_numbering:
                node_order = single_rank_node_order(
                    analysis.numberer_tag,
                    typed_elements,
                    node_count,
                    extra_edges,
                    ndf,
                    include_lagrange=include_lagrange,
                )
            else:
                node_order = opensees_rcm_node_order(
                    typed_elements, node_count, extra_edges, ndf, include_lagrange=include_lagrange
                )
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
        or has_prescribed_pressures
        or layout_changed else Pointer(to=base_free).as_imm()
    )[]
    var free_count = len(free)
    var free_index: List[Int] = []
    free_index.resize(total_dofs, -1)
    for i in range(free_count):
        free_index[free[i]] = i
    var slave_displacements: List[PatternedSlaveDisplacement] = []
    if standard_newmark:
        for node in slave_sp_nodes:
            var fixed_retained = False
            for dof in range(1, typed_nodes[node].ndf + 1):
                var index = node_dof_index(node, dof, ndf)
                if mpc_slave_dof[index]:
                    for term in range(mpc_row_offsets[index], mpc_row_offsets[index + 1]):
                        fixed_retained = fixed_retained or free_index[mpc_dof_pool[term]] < 0
            if fixed_retained:
                for dof in range(1, typed_nodes[node].ndf + 1):
                    var index = node_dof_index(node, dof, ndf)
                    if mpc_slave_dof[index]:
                        var count = mpc_row_offsets[index + 1] - mpc_row_offsets[index]
                        slave_displacements.append(
                            PatternedSlaveDisplacement(
                                index,
                                index in slave_sp_dofs,
                                0.0,
                                List[Float64](length=count, fill=0.0),
                                0.0,
                            )
                        )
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
    var local_quad_up = len(shell_cache.up_quads) > 0 and use_penalty
    var local_four_node_quad = (
        len(shell_cache.quads) > 0
        and analysis.constraints_tag == ConstraintHandlerTag.Transformation
        and len(nodal_masses) == 0
        and len(patterned_dofs) == 0
        and len(released) == 0
        and not loads.has_uniform_excitation()
    )
    var local_ssp_quad_up = (
        len(shell_cache.up_quads) > 0
        and len(shell_cache.up_quads) == len(typed_elements)
        and analysis.constraints_tag == ConstraintHandlerTag.Transformation
        and analysis.system_tag == AnalysisSystemTag.FullGeneral
        and len(nodal_masses) == 0
        and not loads.has_uniform_excitation()
    )
    var translational_excitation = True
    for motion in loads.excitations:
        translational_excitation = translational_excitation and 1 <= motion.direction <= ndm
    var local_standard_quad_up = (
        len(shell_cache.up_quads) > 0
        and analysis.constraints_tag == ConstraintHandlerTag.Transformation
        and analysis.system_tag == AnalysisSystemTag.ProfileSPD
        and translational_excitation
        and not loads.has_pattern_elements()
        and len(loads.constant_elements) == 0
        and not has_patterned_displacements
        and len(released) == 0
        and rayleigh_alpha_m == 0.0
        and rayleigh_beta_k == 0.0
    )
    var local_ssp_brick_up = (
        len(shell_cache.up_bricks) > 0
        and use_penalty
        and analysis.system_tag in [AnalysisSystemTag.SuperLU, AnalysisSystemTag.BandGeneral]
        and not loads.has_uniform_excitation()
        and not loads.has_pattern_elements()
        and len(loads.constant_elements) == 0
    )
    mats.local_quad_newmark = (
        (
            local_quad_up
            or local_four_node_quad
            or local_ssp_quad_up
            or local_ssp_brick_up
            or local_standard_quad_up
        )
        and standard_newmark
        and (
            local_ssp_quad_up
            or local_ssp_brick_up
            or analysis.system_tag in [AnalysisSystemTag.BandGeneral, AnalysisSystemTag.ProfileSPD]
        )
        and len(attempts) == 1
        and primary_algorithm_tag
        in [
            AnalysisAlgorithmTag.Newton,
            AnalysisAlgorithmTag.KrylovNewton,
        ]
        and not has_modal_damping
        and (local_standard_quad_up or not has_prescribed_pressures)
        and len(analysis.supplemental.support_motions) == 0
        and (local_standard_quad_up or rayleigh_beta_k_init == 0.0)
        and rayleigh_beta_k_comm == 0.0
        and not rayleigh.has_regional_damping()
    )
    if mats.local_quad_newmark:
        mats.local_quad_equations = elem_free_pool.copy()
        if (
            local_four_node_quad or local_ssp_quad_up or local_standard_quad_up
        ) and has_transformation_mpc:
            for i in range(len(elem_dof_pool)):
                var dof = elem_dof_pool[i]
                if not mpc_slave_dof[dof]:
                    continue
                var term = mpc_row_offsets[dof]
                if mpc_row_offsets[dof + 1] != term + 1 or mpc_coeff_pool[term] != 1.0:
                    mats.local_quad_newmark = False
                    break
                mats.local_quad_equations[i] = free_index[mpc_dof_pool[term]]
    if mats.local_quad_newmark:
        mats.local_quad_dashpots.resize(len(typed_elements), (0, 0, 0.0))
        for e in range(len(typed_elements)):
            var up_index = shell_cache.up_quad_index[e]
            if up_index >= 0 and (
                (local_quad_up and shell_cache.up_quads[up_index].nodes == 9)
                or (local_ssp_quad_up and shell_cache.up_quads[up_index].stabilized)
                or (local_standard_quad_up and shell_cache.up_quads[up_index].standard_four_node)
            ):
                continue
            var brick_index = shell_cache.up_brick_index[e]
            if (
                local_ssp_brick_up
                and brick_index >= 0
                and shell_cache.up_bricks[brick_index].geometry
            ):
                continue
            var quad_index = shell_cache.quad_index[e]
            if (local_four_node_quad or local_standard_quad_up) and quad_index >= 0:
                if (
                    rayleigh_beta_k_init != 0.0
                    and shell_cache.quads[quad_index].soil_definition < 0
                ):
                    mats.local_quad_newmark = False
                    break
                continue
            ref elem = typed_elements[e]
            if local_standard_quad_up:
                if not _is_soil_link(model.assembly, e) or (
                    rayleigh_beta_k_init != 0.0 and elem.do_rayleigh
                ):
                    mats.local_quad_newmark = False
                    break
                continue
            if (
                elem.type != "zeroLength"
                or elem.material_count != 1
                or elem.damp_material_count != 0
                or elem.damping_tag >= 0
                or elem.has_orient_x
                or elem.has_orient_y
            ):
                mats.local_quad_newmark = False
                break
            var state_id = elem_uniaxial_state_ids[elem_uniaxial_offsets[e]]
            ref material = uniaxial_defs[uniaxial_state_defs[state_id]]
            var node_dofs = typed_nodes[elem.node_index_1].ndf
            if material.mat_type != UniMaterialTypeTag.Viscous or not (
                1 <= elem.dir_1 <= node_dofs
            ):
                mats.local_quad_newmark = False
                break
            var offset = elem_dof_offsets[e] + elem.dir_1 - 1
            # The element pool pads both nodes to the model width, including
            # the unused pressure slot of a two-DOF dashpot node.
            var first = mats.local_quad_equations[offset]
            var second = mats.local_quad_equations[offset + elem.dof_count // 2]
            mats.local_quad_dashpots[e] = (first, second, material.p0)
    mats.local_quad_full_rates = mats.local_quad_newmark and (
        local_ssp_quad_up or local_standard_quad_up
    )
    var local_ssp_quad_newmark = mats.local_quad_newmark and local_ssp_quad_up
    mats.local_standard_quad_up = mats.local_quad_newmark and local_standard_quad_up
    if mats.local_quad_newmark:
        mats.local_quad_nodal_mass.resize(free_count, 0.0)
        if local_quad_up or local_ssp_brick_up:
            for i in range(free_count):
                mats.local_quad_nodal_mass[i] = M_total[free[i]]
        elif local_standard_quad_up:
            for mass in nodal_masses:
                var dof = node_dof_index(id_to_index[mass.node], mass.dof, ndf)
                if mpc_slave_dof[dof]:
                    dof = mpc_dof_pool[mpc_row_offsets[dof]]
                var equation = free_index[dof]
                if equation >= 0:
                    mats.local_quad_nodal_mass[equation] += mass.value
    for i in range(len(shell_cache.up_quads)):
        ref entry = shell_cache.up_quads[i]
        if mats.local_quad_newmark:
            entry.local_tangent.resize(entry.dofs * entry.dofs, 0.0)
        else:
            entry.local_tangent.clear()
    for i in range(len(shell_cache.quads)):
        ref entry = shell_cache.quads[i]
        if mats.local_quad_newmark:
            entry.local_tangent.resize(64, 0.0)
            if mats.local_standard_quad_up and rayleigh_beta_k_init != 0.0:
                entry.save_initial_soil_tangent()
        else:
            entry.local_tangent.clear()
    for i in range(len(shell_cache.up_bricks)):
        ref entry = shell_cache.up_bricks[i]
        if mats.local_quad_newmark:
            entry.local_tangent.resize(32 * 32, 0.0)
        else:
            entry.local_tangent.clear()
    var local_frame_newmark = (
        standard_newmark
        and len(frame2d_elem_indices) > 0
        and len(frame2d_elem_indices) == len(typed_elements)
        and not analysis.diagonal_lumped()
        and not use_penalty
        and analysis.constraints_tag
        in [ConstraintHandlerTag.Plain, ConstraintHandlerTag.Transformation]
        and not has_transformation_mpc
        and not has_modal_damping
        and len(analysis.supplemental.pattern_displacements) == 0
        and len(analysis.supplemental.released_fixities) == 0
        and len(domain.assembly.clients) == 0
        and rayleigh_beta_k == 0.0
        and rayleigh_beta_k_init == 0.0
        and rayleigh_beta_k_comm != 0.0
        and not rayleigh.has_regional_damping()
    )
    if local_frame_newmark:
        for element in typed_elements:
            if (
                element.type_tag != ElementTypeTag.ForceBeamColumn2d
                or element.rho != 0.0
                or element.damping_tag >= 0
                or element.exclude_frame_rayleigh
                or element.thermal_beam
                or element.geom_tag != GeomTransfTag.Linear
                or (
                    typed_sections_by_id[element.section].type != "FiberSection2d"
                    and not element.uses_elastic_force_compatibility(
                        typed_sections_by_id[element.section]
                    )
                )
            ):
                local_frame_newmark = False
                break
    var native_superlu = (
        analysis.system_tag == AnalysisSystemTag.SuperLU
        and (local_frame_newmark or ElementTypeTag.SSPBrickUP in model.assembly.elem_type_tags)
        and not analysis.superlu_prefer_symmetric
        and analysis.superlu_perm_spec <= 3
        and has_superlu()
    )
    if analysis.system_tag == AnalysisSystemTag.SuperLU and not native_superlu:
        # The sparse fallback uses a different factorization and assembly path.
        local_frame_newmark = False
    if (
        local_frame_newmark
        or mats.local_quad_newmark
        or (
            len(shell_cache.continuum.rocking_entries) > 0
            and standard_newmark
            and not analysis.diagonal_lumped()
            and not use_penalty
            and not has_transformation_mpc
            and not has_modal_damping
            and len(analysis.supplemental.support_motions) == 0
            and len(domain.assembly.clients) == 0
            and len(loads.constant_elements) == 0
            and not loads.has_pattern_elements()
            and rayleigh_alpha_m == 0.0
            and rayleigh_beta_k_init == 0.0
            and rayleigh_beta_k_comm == 0.0
            and not rayleigh.has_regional_damping()
        )
    ):
        for e in range(len(typed_elements)):
            if (
                not mats.local_quad_newmark
                and not local_frame_newmark
                and not typed_elements[e].rocking_bc
                and (
                    elem_type_tags[e] != ElementTypeTag.ElasticBeamColumn2d
                    or elem_geom_tags[e] != GeomTransfTag.Corotational
                    or typed_elements[e].rho != 0.0
                    or typed_sections_by_id[model.assembly.elem_section_ids[e]].timoshenko
                )
            ):
                mats.source_ordered_elements.clear()
                break
            var index = len(mats.source_ordered_elements)
            mats.source_ordered_elements.append(e)
            while (
                index > 0
                and typed_elements[mats.source_ordered_elements[index - 1]].id
                > typed_elements[e].id
            ):
                mats.source_ordered_elements[index] = mats.source_ordered_elements[index - 1]
                index -= 1
            mats.source_ordered_elements[index] = e
    var transformed_pm4sand_elements: List[Int] = []
    if local_ssp_quad_newmark:
        for e in mats.source_ordered_elements:
            if len(shell_cache.up_quads[shell_cache.up_quad_index[e]].pm4sand) == 0:
                continue
            for i in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                var dof = elem_dof_pool[i]
                if constrained[dof] or mpc_slave_dof[dof] or dof in patterned_dofs:
                    transformed_pm4sand_elements.append(e)
                    break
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
            attempts[i].algorithm_tag
            in [
                AnalysisAlgorithmTag.BFGSSecant,
                AnalysisAlgorithmTag.ModifiedNewtonSecant,
            ]
            or attempts[i].acceleration.increment == NewtonTangent.NoTangent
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
    var impose_support_displacements = not use_penalty and (
        analysis.supplemental.impose_support_displacements or has_patterned_displacements
    )
    mats.supports = support_kinematics^
    for sp in analysis.supplemental.pattern_displacements:
        var index = node_dof_index(id_to_index[sp.node], sp.dof, ndf)
        if not mpc_slave_dof[index]:
            mats.supports.append_pattern_displacement(index, sp.time_series, sp.value, time_series)
    if has_patterned_displacements and has_transformation_mpc:
        for index in range(total_dofs):
            if mpc_slave_dof[index]:
                var row = mpc_row_offsets[index]
                if mpc_row_offsets[index + 1] == row + 1 and mpc_dof_pool[row] in patterned_dofs:
                    # The slave contributes its own element damping and mass
                    # columns for the retained equation's fixed rates.
                    mats.supports.append_pattern_displacement(index, -1, 0.0, time_series)
    if not use_penalty and len(mats.supports.dofs) > 0:
        for dof in mats.supports.dofs:
            if free_index[dof] >= 0:
                abort("imposed motion requires an existing fixed DOF with this constraint handler")
        mats.assembler.prepare_support_columns(elem_dof_pool, mats.supports.dofs, free_count)

        # The diagonal masses of independent fixed DOFs have no free row.
        # Retain the columns of consistent element masses when present.
        var support_mass_scratch: List[Float64] = []
        resize_huge(support_mass_scratch, mats.nnz(), 0.0)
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
    if len(loads.excitations) > 0 and len(shell_cache.shell.masses) > 0:
        if len(excitation_mass) > 0:
            excitation_mass = shell_excitation_mass(shell_cache.shell.masses, excitation_mass)
        else:
            excitation_mass = shell_excitation_mass(shell_cache.shell.masses, M_total)
    if len(loads.excitations) > 0:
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
    var explicit_difference = integration.tag == IntegratorTypeTag.ExplicitDifference
    if integration.tag == IntegratorTypeTag.TRBDF3 and transient_state.trbdf3:
        var history = transient_state.trbdf3.take()
        if history.dt == dt and len(history.u_previous) == free_count:
            integration.same_dt_steps = history.steps
            swap(integration.u_previous, history.u_previous)
            swap(integration.u_older, history.u_older)
            swap(integration.v_previous, history.v_previous)
    if explicit_difference and len(transient_state.explicit_half_velocity) == free_count:
        integration.same_dt_steps = 1
        swap(integration.v_previous, transient_state.explicit_half_velocity)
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
        resize_huge(mats.c_boundary, mats.nnz(), 0.0)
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
    mats.has_committed_element_rayleigh = element_rayleigh[2]
    var need_comm_tangent = rayleigh_beta_k_comm != 0.0 or element_rayleigh[2]
    var rayleigh_wall_indices: List[Int] = []
    if need_comm_tangent or rayleigh_beta_k_init != 0.0:
        for e in two_node_link_elem_indices:
            if (
                typed_elements[e].type_tag == ElementTypeTag.MVLEM3D
                or typed_elements[e].type_tag == ElementTypeTag.SFIMVLEM3D
            ):
                rayleigh_wall_indices.append(e)
    shell_cache.shell.capture_asd_q4_committed_rayleigh(
        rayleigh_beta_k_comm != 0.0, shell_elem_indices, elem_dof_offsets, elem_dof_pool, u
    )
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
    for i in range(retry_attempt_count):
        if is_weighted_newton(attempts[i].algorithm_tag):
            has_weighted_newton = True
            break
    var sfi_mvlem_newmark_elements: List[Int] = []
    if (
        standard_newmark
        and rayleigh_beta_k != 0.0
        and rayleigh_beta_k_init == 0.0
        and rayleigh_beta_k_comm == 0.0
        and not rayleigh.has_regional_damping()
        and not has_weighted_newton
    ):
        for e in two_node_link_elem_indices:
            if typed_elements[e].type == "SFI_MVLEM" and typed_elements[e].do_rayleigh:
                sfi_mvlem_newmark_elements.append(e)
    var has_sfi_mvlem_newmark = len(sfi_mvlem_newmark_elements) > 0
    var need_current_damp_tangent = (
        has_sfi_mvlem_newmark
        or has_coupled_elements
        or need_link_rayleigh_filter
        or not standard_newmark
        or has_weighted_newton
    ) and rayleigh_beta_k != 0.0
    var need_acceleration_initial = matrix_only and (
        analysis.integrator_theta != 0.0 or rayleigh_beta_k_init != 0.0
    )
    for i in range(retry_attempt_count):
        if attempts[i].acceleration.uses_initial():
            need_acceleration_initial = True
            break
    var acceleration_initial: List[Float64] = []
    # The transient tangent arrays exclude penalty stiffness, which
    # effective_value() adds unweighted. Lagrange terms sit in the tangent.
    var no_tangent_constraints: List[Float64] = []
    var multiplier_slots: List[Bool] = []
    if has_weighted_newton:
        multiplier_slots = lagrange_multiplier_slots(
            model.assembly.lagrange_groups, free_index, mats.pattern
        )
    var need_initial_tangent = rayleigh_beta_k_init != 0.0 or is_kr_alpha
    for i in range(retry_attempt_count):
        if attempts[i].algorithm_mode == NonlinearAlgorithmMode.ModifiedNewtonInitial:
            need_initial_tangent = True
            break
    var need_initial_damp_tangent = need_link_rayleigh_filter and (
        rayleigh_beta_k_init != 0.0 or need_initial_tangent
    )
    var need_comm_damp_tangent = need_link_rayleigh_filter and rayleigh_beta_k_comm != 0.0
    # This path consumes a freshly assembled tangent only in the direct
    # Newton factorization. Algorithms that reuse or transform it copy it.
    var newton_reads_assembly = (
        standard_newmark
        and rayleigh_beta_k == 0.0
        and not has_weighted_newton
        and not has_sfi_mvlem_newmark
        and not matrix_only
        and not uses_explicit_diagonal
        and not is_kr_alpha
        and not local_frame_newmark
        and not mats.local_quad_newmark
        and len(mats.source_ordered_elements) == 0
    )
    var backend = LinearSolverBackend()
    backend.use_band_lapack = (
        (mats.local_quad_newmark or force_beam_band)
        and analysis.system_tag == AnalysisSystemTag.BandGeneral
        and has_band_lapack()
    )
    if backend.use_band_lapack and has_transformation_mpc and not use_expanded_pattern:
        mats.assembler.prepare_element_assembly_order(
            model.assembly.spatial_frame_assembly_order(), elem_dof_offsets
        )
    backend.use_superlu = native_superlu
    backend.use_rocking_umfpack = (has_rocking or rate_umfpack) and has_rocking_umfpack()
    # SSPquadUP pressure corrections retain the reference LAPACK summation order.
    backend.dense_netlib_lu = local_ssp_quad_newmark
    if not uses_explicit_diagonal:
        initialize_structure(backend, analysis, free_count)
        # OpenSees' profile LDLᵀ factorization accepts negative pivots beyond the
        # first equation. The coupled pressure mass and permeability are negative.
        backend.profile_uses_ldlt = has_coupled_elements or has_soil_materials
        var truss_width = model.assembly.truss_equation_half_width(
            free_index, has_transformation_mpc, mpc_row_offsets, mpc_dof_pool
        ) if backend.use_band_lapack else 0
        initialize_symbolic_from_pattern(
            backend, mats.pattern, domain.assembly.sparse_stage_cache, truss_width
        )
        backend.band_general_expect_pivot = session.band_general_expect_pivot

    if primary_factor_once and modified_tangent_formed[0]:
        session.restore_modified_newton_backend(backend)

    var F_int: List[Float64] = []
    F_int.resize(total_dofs, 0.0)
    mats.alpha_m = rayleigh_alpha_m
    mats.beta_k = rayleigh_beta_k
    mats.beta_k_init = rayleigh_beta_k_init
    mats.beta_k_comm = rayleigh_beta_k_comm
    mats.use_k_damp = need_current_damp_tangent
    mats.use_current_k_damp = rayleigh_beta_k != 0.0
    mats.use_k_init_damp = need_initial_damp_tangent
    mats.use_k_comm_damp = need_comm_damp_tangent
    mats.has_c_zero_length = has_linear_material_damping
    mats.has_effective_damping = has_effective_damping
    mats.nodal_inertia_only = (
        standard_newmark
        and has_rate_material
        and model.assembly.ndm == 2
        and model.assembly.ndf == 3
        and not has_modal_damping
        and not use_penalty
        and not has_linear_material_damping
        and rayleigh_beta_k == 0.0
        and rayleigh_beta_k_init == 0.0
        and rayleigh_beta_k_comm == 0.0
        and not rayleigh.has_regional_damping()
        and len(mats.modal_damping) == 0
    )
    if mats.nodal_inertia_only:
        for e in range(len(typed_elements)):
            if (
                typed_elements[e].rho != 0.0
                or typed_elements[e].dof_count != 6
                or (
                    elem_type_tags[e] == ElementTypeTag.TwoNodeLink
                    and typed_elements[e].type != "twoNodeLink"
                )
                or elem_type_tags[e]
                not in [
                    ElementTypeTag.ElasticBeamColumn2d,
                    ElementTypeTag.TwoNodeLink,
                ]
            ):
                mats.nodal_inertia_only = False
                break
    if mats.nodal_inertia_only and has_transformation_mpc:
        # An eccentric constraint can couple translation and rotation in Tᵀ M T.
        for i in range(mats.pattern.nnz()):
            if mats.mass[i] != 0.0 and i != mats.pattern.diag_slot[mats.pattern.col_index[i]]:
                mats.nodal_inertia_only = False
                break
    if has_trial_material_damping:
        zero_values(mats.c_trial_material, mats.nnz())
    zero_values(mats.k_tangent, mats.nnz())
    if need_link_rayleigh_filter:
        zero_values(mats.k_link_all, mats.nnz())
        # An empty second filter has a zero tangent. Avoid clearing and
        # streaming a full matrix of zeros on every committed sweep.
        for e in range(len(typed_elements)):
            if _assembly_filter_accepts_element(typed_elements[e], 2):
                zero_values(mats.k_link_rayleigh, mats.nnz())
                break
    if need_current_damp_tangent:
        zero_values(mats.k_damp, mats.nnz())
    if mats.use_current_k_damp:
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

    profile.open(PROFILE_FRAME_ASSEMBLE_STIFFNESS)
    var has_element_loads = loads.has_pattern_elements()
    var active_element_load_state = loads.elements_at(0.0, loads.plain_factor(0.0))
    var transformed_force_beams: List[Int] = []
    var transformed_spatial_force_beams: List[Int] = []
    if standard_newmark and analysis.constraints_tag == ConstraintHandlerTag.Transformation:
        for e in frame2d_elem_indices:
            if elem_type_tags[e] != ElementTypeTag.ForceBeamColumn2d:
                continue
            for local in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                var dof = elem_dof_pool[local]
                if constrained[dof] or mpc_slave_dof[dof]:
                    transformed_force_beams.append(e)
                    break
        if has_element_loads or active_element_load_state.element_loads:
            for e in model.assembly.frame3d_elem_indices:
                if elem_type_tags[e] != ElementTypeTag.ForceBeamColumn3d:
                    continue
                ref section = typed_sections_by_id[typed_elements[e].section]
                if (
                    elem_geom_tags[e] != GeomTransfTag.Linear
                    or typed_elements[e].thermal_beam
                    or section.type != "FiberSection3d"
                    or section.nd_fiber
                    or section.mixed_fiber
                ):
                    continue
                for local in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                    var dof = elem_dof_pool[local]
                    if constrained[dof] or mpc_slave_dof[dof]:
                        transformed_spatial_force_beams.append(e)
                        break
    var transformation_beam_sweep = Frame2dAssemblyScratch()
    var transformation_spatial_beam_sweep = Frame3dAssemblyScratch()
    var active_transformed_force_beams: List[Int] = []
    var active_transformed_spatial_force_beams: List[Int] = []
    var support_step_increment: List[Float64] = []
    if (
        len(transformed_force_beams) > 0
        and impose_support_displacements
        and len(mats.supports.dofs) > 0
    ):
        support_step_increment.resize(total_dofs, 0.0)
    var refresh_step_element_load_cache = (
        not loads.has_uniform_excitation() and loads.has_reference_series() and has_element_loads
    )
    profile.open(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
    reset_force_beam_column2d_scratch(force_beam_column2d_scratch)
    reset_frame3d_assembly_scratch(force_beam_column3d_scratch)
    if local_frame_newmark or (mats.nodal_inertia_only and has_transformation_mpc):
        force_beam_column2d_scratch.newmark_force.resize(len(typed_elements) * 6, 0.0)
    if local_frame_newmark:
        force_beam_column2d_scratch.newmark_tangent.resize(len(typed_elements) * 36, 0.0)
    profile.close(PROFILE_FRAME_UNIAXIAL_COPY_RESET)
    if need_acceleration_initial:
        zero_values(acceleration_initial, mats.nnz())
    # Form the true initial tangent for Newton algorithms on staged models.
    # Form the current tangent last for committed stiffness and damping setup.
    shell_cache.continuum.set_rocking_trial_motion(
        transient_state.velocity, transient_state.acceleration
    )
    var need_true_initial = need_acceleration_initial or element_rayleigh[1]
    for tangent_pass in range(1 + Int(need_true_initial)):
        var initial_tangent = need_true_initial and tangent_pass == 0
        mats.assembler.capture_element_rayleigh = element_rayleigh[1] if initial_tangent else (
            element_rayleigh[0] or element_rayleigh[2]
        )
        # A changed Tcl analyze timestep restarts this driver. OpenSees continues
        # from the existing committed element state until Newmark advances time.
        var read_committed_rocking = session.enabled and standard_newmark and not initial_tangent
        if read_committed_rocking:
            shell_cache.continuum.reuse_committed_rocking_at_driver_start(u)
        # Rayleigh setup reads the accepted beam tangent. Newmark advances
        # time and applies the next load before updating the element again.
        var read_committed_frame3d = standard_newmark and not initial_tangent
        force_beam_column2d_scratch.read_committed_tangent = read_committed_frame3d
        if read_committed_frame3d:
            force_beam_column3d_scratch.set_reuse_trial_state(True)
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
            preserve_sfi_mvlem_tangent=has_sfi_mvlem_newmark,
            domain_time=analysis.start_time,
        )
        if read_committed_rocking:
            shell_cache.continuum.use_committed_rocking_tangent(False)
        force_beam_column2d_scratch.read_committed_tangent = False
        if read_committed_frame3d:
            force_beam_column3d_scratch.set_reuse_trial_state(False)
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
    profile.close(PROFILE_FRAME_ASSEMBLE_STIFFNESS)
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
        if local_frame_newmark:
            mats.force_beam_committed_tangent = force_beam_column2d_scratch.newmark_tangent.copy()
        copy_values(mats.k_comm, mats.assembler.values)
        mats.support_k_comm = mats.assembler.support_values.copy()
        _restore_asd_committed_rayleigh(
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
    var initial_support_adjustment: List[Float64] = []
    if need_link_rayleigh_filter:
        initial_support_adjustment = _assemble_link_filter_pair(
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
            _apply_rayleigh_support_adjustment(mats.support_k_comm, initial_support_adjustment)
    if rayleigh_beta_k_init != 0.0:
        mats.support_k_init = mats.assembler.support_values.copy()
        if need_link_rayleigh_filter:
            _apply_rayleigh_support_adjustment(mats.support_k_init, initial_support_adjustment)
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
        try:
            kr_alpha.initialize(analysis, mats, integration, runtime_metrics)
        except error:
            if not session.enabled:
                raise error
            session.fail(0, analysis.start_time)
            return
        if not uses_explicit_diagonal:
            kr_alpha.load_effective_mass(backend, mats)
    profile.open(PROFILE_FRAME_UNIAXIAL_REVERT_ALL)
    domain.revert_initial_tangent(elem_uniaxial_state_ids)
    profile.close(PROFILE_FRAME_UNIAXIAL_REVERT_ALL)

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
    loads.set_initial_velocity(free, ndf, v_f)

    var u_n: List[Float64] = []
    u_n.resize(free_count, 0.0)
    var v_n: List[Float64] = []
    v_n.resize(free_count, 0.0)
    var a_n: List[Float64] = []
    a_n.resize(free_count, 0.0)
    var step_base = AnalysisStepBase()
    step_base.u.resize(free_count, 0.0)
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
        model, recorders, transient_state, rayleigh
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
            _gather_from_free_simd(free, loads.constant_nodal, P_ext_f)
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
    # Both mass arrays are final here unless a shell updates its mass.
    mats.prepare_sparse_mass()
    var krylov_history = KrylovHistory()
    var bfgs_history = BFGSHistory()
    var linear_correction: List[Float64] = []
    # An iteration that keeps its tangent may sweep the elements for forces
    # only. Besides the algorithm's own tangent, the assembled stiffness is
    # read by current-stiffness damping, by the matrix updates in the
    # iteration, and at commit by committed-stiffness damping, which takes
    # the last iteration's matrix when the converged state was assembled.
    var tangent_sweeps_counted = model.assembly.state_counts_tangent_sweeps()
    var force_only_allowed = (
        not need_current_damp_tangent
        and rayleigh_beta_k == 0.0
        and not need_comm_tangent
        and not element_rayleigh[0]
        and not matrix_only
        and not is_kr_alpha
        and len(mats.asd_initial_tangents) == 0
        and len(mats.asd_t3_initial_tangents) == 0
        and len(mats.updating_shell_masses) == 0
        and len(mats.ssp_quad_up_rayleigh.initial) == 0
        and not tangent_sweeps_counted
    )
    var accepted_sweep = _accepted_state_sweep(
        standard_newmark,
        need_comm_tangent,
        len(elem_uniaxial_state_ids) > 0,
        needs_trial_velocity,
        len(bearing_state_ids) > 0,
        has_soil_materials,
        has_boundary_dynamics,
        record_reactions,
        tangent_sweeps_counted,
        shell_cache,
    )
    # NewtonLineSearch sweeps the elements at each updated displacement, for
    # forces only, to test the line search. The next iteration then sweeps
    # the same displacement again for its tangent, as does the accepted-state
    # sweep after the last update. OpenSees determines each trial state once.
    # So in steps that run the accepted-state sweep, the update's sweep also
    # does the work of the sweep that follows it:
    # - NormDispIncr and MaxDispIncr read only the correction. When it passes,
    #   no line search runs and the test accepts the update, so the sweep
    #   forms what the accepted state needs, with or without the tangent.
    # - Otherwise it forms the tangent too, for the next iteration, or for the
    #   accepted state when a residual test then passes. A line search move
    #   leaves that tangent at a displacement no later sweep uses, so after a
    #   move the next update's sweep forms forces only.
    # Steps without the accepted-state sweep keep the separate sweeps: their
    # recorders take forces assembled after commit, and a fused update would
    # hand them the solver's instead. STRUT_FUSE_LINE_SEARCH_SWEEP=0 keeps the
    # separate sweeps everywhere, for debugging.
    var fuse_line_search_sweep = (
        standard_newmark
        and accepted_sweep.needed
        and not has_zero_length_dampers
        # Sweeps capture current (iteration) and committed (accepted-state)
        # element Rayleigh tangents into different buffers.
        and not (element_rayleigh[0] or element_rayleigh[2])
        and len(domain.assembly.clients) == 0
        # NLDKGT shells form their committed tangent in a sweep of its own.
        and not (need_comm_tangent and len(shell_cache.shell.nonlinear) > 0)
        and not tangent_sweeps_counted
        and getenv("STRUT_FUSE_LINE_SEARCH_SWEEP") != "0"
    )
    # The snapshot lives within one fixed-model driver invocation. Across
    # invocations, setup and the first predictor always run normally.
    var has_element_recorders = False
    for recorder in recorders:
        has_element_recorders |= recorder.element_count > 0 or recorder.section_count > 0
    var cache_predictor = (
        ndm == 3
        and ndf == 6
        and standard_newmark
        and not adaptive
        # These algorithms accept only after a correction. A real trial at
        # the updated displacement precedes commit even for a zero correction.
        # This preserves the lazy commit and energy update at each boundary.
        and primary_algorithm_tag
        in [AnalysisAlgorithmTag.Newton, AnalysisAlgorithmTag.NewtonLineSearch]
        and primary_test_mode
        in [NonlinearTestTypeTag.NormDispIncr, NonlinearTestTypeTag.MaxDispIncr]
        and accepted_sweep.needed
        and not accepted_sweep.force_only
        and not has_element_loads
        and len(active_element_load_state.element_loads) == 0
        and len(domain.assembly.clients) == 0
        and len(domain.assembly.adapters) == 0
        and len(model.assembly.generic_copies) == 0
        and not has_algorithm_recorders
        and not has_element_recorders
        and prepare_predictor_frames(model.assembly, domain.assembly, force_beam_column3d_scratch)
    )
    var all_frames_predictor_eligible = cache_predictor and len(
        force_beam_column3d_scratch.predictor_frames
    ) == len(model.assembly.frame3d_elem_indices)
    if all_frames_predictor_eligible:
        for i in range(len(force_beam_column3d_scratch.predictor_frames)):
            if not force_beam_column3d_scratch.predictor_frames[i].eligible:
                all_frames_predictor_eligible = False
                break
    var whole_predictor_model_eligible = (
        all_frames_predictor_eligible
        and len(model.assembly.typed_elements)
        == len(model.assembly.frame3d_elem_indices)
        + len(model.assembly.truss_elem_indices)
        + len(model.assembly.shell_elem_indices)
        and len(frame2d_elem_indices) == 0
        and len(quad_elem_indices) == 0
        and len(shell_cache.continuum.entries) == 0
        and not shell_cache.has_viscous_j2
        and not has_zero_length_dampers
        and not has_coupled_elements
        and not has_boundary_dynamics
        and not has_inerter_pdelta
        and not has_linear_material_damping
        and not has_trial_material_damping
        and not use_penalty
        and len(mats.supports.dofs) == 0
        and not (element_rayleigh[0] or element_rayleigh[2])
        and not local_frame_newmark
        and len(mats.ssp_quad_up_rayleigh.values) == 0
        and len(rayleigh_wall_indices) == 0
        and len(mats.updating_shell_masses) == 0
        and len(mats.asd_initial_tangents) == 0
        and len(mats.asd_t3_initial_tangents) == 0
        and len(matrix_link_pdelta) == 0
        and not mats.use_current_k_damp
        and len(slave_displacements) == 0
        and not domain.assembly.gpu_fibers.batches
        and not domain.assembly.gpu_fibers.pending
        and _whole_predictor_shells_eligible(model.assembly, shell_cache.shell)
    )
    backend.symmetric_tangents = whole_predictor_model_eligible
    var enable_predictor_tangent_reuse = getenv("STRUT_PREDICTOR_TANGENT_REUSE") != "0"
    var predictor_shell_force_only = getenv("STRUT_PREDICTOR_SHELL_FORCE") == "1"
    var enable_skip_commit_residual = getenv("STRUT_SKIP_COMMIT_RESIDUAL") != "0"
    var env_fp32_reuse = getenv("STRUT_LDLT_FP32_REUSE")
    # 0 = off, 1 = forced on, 2 = auto on large supernodal SparseSYM models.
    var fp32_gmres_mode = 2
    if env_fp32_reuse == "0":
        fp32_gmres_mode = 0
    elif env_fp32_reuse == "1":
        fp32_gmres_mode = 1
    var fp32_explicit_iters = 0
    var env_fp32_iters = getenv("STRUT_LDLT_FP32_MAX_ITERS")
    if env_fp32_iters != "":
        try:
            var parsed_iters = atol(env_fp32_iters)
            if 1 <= parsed_iters <= 32:
                fp32_explicit_iters = parsed_iters
        except:
            pass
    var fp32_explicit_tol = 0.0
    var env_fp32_tol = getenv("STRUT_LDLT_FP32_TOL")
    if env_fp32_tol != "":
        try:
            var parsed_tol = atof(env_fp32_tol)
            if parsed_tol > 0.0:
                fp32_explicit_tol = parsed_tol
        except:
            pass
    var predictor_tangent_ready = False
    var predictor_tangent_reused_count = 0
    var concrete_s_yielded_steps = 0
    var fp32_gmres_reused = 0
    var fp32_gmres_refactors = 0
    var fp32_gmres_total_iters = 0
    var fp32_gmres_fallback_iters = 0
    var predictor_ready = False
    var line_search_moved = False
    var step_limit = steps
    var step = 0
    while current_time_increment < target_time_increment if adaptive else step < step_limit:
        var window_start = transient_window.start_step()
        var window_elapsed = 0
        var window_iterations = 0
        for i in range(len(slave_displacements)):
            ref slave = slave_displacements[i]
            slave.begin_step(u, mpc_row_offsets[slave.dof], mpc_dof_pool)
        if dt != next_dt:
            dt = next_dt
            backend.sparse_ldlt.invalidate_fp32_factor()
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
                try:
                    kr_alpha.initialize(analysis, mats, integration, runtime_metrics)
                except error:
                    if not session.enabled:
                        raise error
                    session.fail(step, t)
                    break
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
        profile.open_together(PROFILE_FRAME_TRANSIENT_STEP, PROFILE_FRAME_NONLINEAR_STEP)
        if has_transformation_mpc:
            profile.open(PROFILE_FRAME_CONSTRAINTS)
            _enforce_mpc_values(
                u,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                impose_support_displacements,
            )
            for slave_index in range(len(slave_displacements)):
                ref slave = slave_displacements[slave_index]
                slave.restore_committed(u)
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
            profile.close(PROFILE_FRAME_CONSTRAINTS)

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
            profile.open(PROFILE_FRAME_CONSTRAINTS)
            _enforce_mpc_values(
                u,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                impose_support_displacements,
            )
            profile.close(PROFILE_FRAME_CONSTRAINTS)
        domain.save_reduced_step_displacement(step_base, u_f, free_count)
        if retry_attempt_count > 1 or session.enabled or adaptive:
            domain.save_element_step_base(step_base)

        var committed_time = t
        t += dt if standard_newmark else integration.time_fraction * dt
        # Domain::update publishes currentTime - committedTime as ops_Dt.
        # Keep the requested dt for Newmark coefficients, but integrate rate
        # materials over the actual increment of the domain clock.
        var material_dt = (
            t - committed_time if standard_newmark
            and (has_rate_material or has_thermal_pendulum) else dt
        )
        domain.set_asd_t3_damping_step(t, dt, time_series, time_series_values, time_series_times)
        shell_cache.update_asd_base_motion(t, time_series, time_series_values, time_series_times)

        if len(mats.supports.dofs) > 0:
            if support_step_increment:
                copy_float64_contiguous(support_step_increment, u, total_dofs)
            if not use_penalty:
                mats.supports.save_committed_rates(v, a)
            mats.supports.update(t, time_series, time_series_values, time_series_times)
            if not use_penalty:
                mats.supports.apply(v, a)
                mats.supports.apply_step_displacement(
                    t, time_series, time_series_values, time_series_times, u
                )
                if impose_support_displacements and has_transformation_mpc:
                    _enforce_mpc_values(
                        u,
                        constrained,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        True,
                    )
                    # The handler first copies constrained retained values to
                    # the slave. Newmark applies a transformed increment later.
                    for i in range(len(slave_displacements)):
                        ref slave = slave_displacements[i]
                        slave.predict(
                            u, mpc_row_offsets[slave.dof], mpc_dof_pool, mpc_coeff_pool, free_index
                        )
            for i in range(len(support_step_increment)):
                support_step_increment[i] = u[i] - support_step_increment[i]
        if use_penalty:
            var factor = loads.reference_factor(t)
            mats.penalty.update_targets(
                t, factor, time_series, time_series_values, time_series_times
            )
        if loads.has_uniform_excitation():
            if len(fixed_excitation_mass) > 0:
                copy_values(excitation_mass, fixed_excitation_mass)
                add_shell_excitation_mass(mats.updating_shell_masses, excitation_mass, 1.0)
            loads.prepare_excitation(has_coupled_elements, F_ext_step)
            profile.open(PROFILE_FRAME_TIME_SERIES_EVAL)
            if mats.local_standard_quad_up:
                mats.local_quad_excitation.clear()
                for motion in loads.excitations:
                    var acceleration = uniform_excitation_acceleration(
                        motion, t, time_series, time_series_values, time_series_times
                    )
                    mats.local_quad_excitation.append((motion.direction - 1, acceleration))
            else:
                loads.add_excitation_at(
                    t,
                    (
                        Pointer(to=excitation_mass).as_imm() if len(excitation_mass)
                        > 0 else Pointer(to=M_total).as_imm()
                    )[],
                    ndf,
                    has_transformation_mpc,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                    F_ext_step,
                    shell_cache.frame_masses,
                )
            if len(loads.extra_plain) > 0:
                loads.add_extra_plain_nodal(t, F_ext_step)
                if has_element_loads:
                    active_element_load_state = loads.elements_at(t, 0.0)
                    invalidate_force_beam_column2d_load_cache(force_beam_column2d_scratch)
                    invalidate_frame3d_assembly_load_cache(force_beam_column3d_scratch)
                    invalidate_frame3d_assembly_load_cache(transformation_spatial_beam_sweep)
            profile.close(PROFILE_FRAME_TIME_SERIES_EVAL)
        else:
            if loads.has_reference_series():
                profile.open(PROFILE_FRAME_TIME_SERIES_EVAL)
                var factor = loads.reference_factor(t)
                profile.close(PROFILE_FRAME_TIME_SERIES_EVAL)
                loads.plain_nodal_at(t, factor, F_ext_step)
                if has_element_loads:
                    active_element_load_state = loads.elements_at(t, factor)
            else:
                loads.reference_nodal(1.0, F_ext_step)
        if refresh_step_element_load_cache:
            invalidate_force_beam_column2d_load_cache(force_beam_column2d_scratch)
            invalidate_frame3d_assembly_load_cache(force_beam_column3d_scratch)
            invalidate_frame3d_assembly_load_cache(transformation_spatial_beam_sweep)
        _gather_from_free_simd(free, F_ext_step, P_ext_f)
        if has_prescribed_loads and not mats.local_quad_full_rates:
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
        var predictor_captured = False
        for attempt in range(retry_attempt_count):
            predictor_captured = False
            force_beam_column3d_scratch.begin_attempt()
            if attempt > 0:
                predictor_ready = False
                predictor_tangent_ready = False
                mats.predictor_uses_comm_storage = False
                domain.revert_surface_and_transformation()
                domain.restore_reduced_step_displacement(step_base, u_f, free_count)
                _scatter_free_vector_to_full(free, u_f, u)
                if has_transformation_mpc:
                    _enforce_mpc_values(
                        u,
                        constrained,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        impose_support_displacements,
                    )
                    for slave_index in range(len(slave_displacements)):
                        ref slave = slave_displacements[slave_index]
                        u[slave.dof] = slave.predictor
                domain.restore_element_step_base(step_base)
                domain.revert_fibers()
                attempt_algorithm_tag = attempts[attempt].algorithm_tag
                attempt_algorithm_mode = attempts[attempt].algorithm_mode
                attempt_line_search = attempts[attempt].line_search
                attempt_test_mode = attempts[attempt].test_mode
                attempt_max_iters = attempts[attempt].max_iters
                attempt_tol = attempts[attempt].tol
                attempt_broyden_count = attempts[attempt].broyden_count
                attempt_krylov_max_dim = default_krylov_max_dim(attempts[attempt].krylov_max_dim)
                reaction_internal_current = False
                reaction_probe_current = False

            if transformed_force_beams:
                active_transformed_force_beams.clear()
                ref load_offsets = active_element_load_state.elem_load_offsets
                for e in transformed_force_beams:
                    if load_offsets[e] < load_offsets[e + 1]:
                        active_transformed_force_beams.append(e)
                    elif support_step_increment:
                        for i in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                            if support_step_increment[elem_dof_pool[i]] != 0.0:
                                active_transformed_force_beams.append(e)
                                break
                if active_transformed_force_beams:
                    # The constraint handler and Domain::update both read the
                    # same nodal increment during the Newmark predictor.
                    if support_step_increment:
                        copy_values(
                            force_beam_column2d_scratch.pending_displacement_increment,
                            support_step_increment,
                        )
                    var update_sink = NullMatrixSink()
                    _assemble_frame2d_native_soa_indices(
                        model.assembly,
                        domain.assembly,
                        profile,
                        active_element_load_state,
                        active_transformed_force_beams,
                        elem_dof_offsets,
                        elem_dof_pool,
                        1.0,
                        u,
                        force_beam_column2d_scratch,
                        transformation_beam_sweep,
                        assembly_scratch.dof_map6,
                        assembly_scratch.u_elem6,
                        k_flat_scratch,
                        update_sink,
                        F_int,
                        record_events=False,
                    )
                    if support_step_increment:
                        copy_values(
                            force_beam_column2d_scratch.pending_displacement_increment,
                            support_step_increment,
                        )

            if transformed_spatial_force_beams:
                active_transformed_spatial_force_beams.clear()
                ref load_offsets = active_element_load_state.elem_load_offsets
                for e in transformed_spatial_force_beams:
                    if load_offsets[e] < load_offsets[e + 1]:
                        active_transformed_spatial_force_beams.append(e)
                if active_transformed_spatial_force_beams:
                    # The Transformation handler updates loaded spatial force
                    # beams before the regular Domain::update sweep.
                    transformation_spatial_beam_sweep.begin_attempt()
                    var update_sink = NullMatrixSink()
                    _assemble_frame3d_native_soa_indices(
                        model.assembly,
                        domain.assembly,
                        profile,
                        active_element_load_state,
                        active_transformed_spatial_force_beams,
                        elem_dof_offsets,
                        elem_dof_pool,
                        1.0,
                        u,
                        transformation_spatial_beam_sweep,
                        update_sink,
                        F_int,
                        record_events=False,
                    )

            shell_cache.continuum.update_beam_gt(u)
            var test_options = attempts[attempt].test_options
            var test_state = ConvergenceTestState()
            session.begin_algorithm_step(attempt_algorithm_tag)
            test_state.history = session.begin_test(attempt_test_mode, attempt_max_iters, adaptive)
            var accelerated = is_accelerated_newton(attempt_algorithm_tag)
            var acceleration_options = attempts[attempt].acceleration
            var express = attempt_algorithm_tag == AnalysisAlgorithmTag.ExpressNewton
            var reuse_express_tangent = (
                express and acceleration_options.factor_once and express_tangent_formed[attempt]
            )
            var modified_factor_once = (
                attempt_algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
                and acceleration_options.factor_once
            )
            var reuse_modified_tangent = modified_factor_once and modified_tangent_formed[attempt]
            var secant_history = SecantHistory()
            var tangent_initialized = reuse_modified_tangent
            # Set when the previous iteration's updated residual already assembled
            # the tangent and internal force at the current trial state.
            var assembled_at_trial = False
            var use_mass_tangent = attempt_algorithm_tag in [
                AnalysisAlgorithmTag.BFGSSecant,
                AnalysisAlgorithmTag.ModifiedNewtonSecant,
            ]
            var k_eff_initialized = reuse_express_tangent or reuse_modified_tangent
            var k_eff_factored = reuse_express_tangent or (
                reuse_modified_tangent and backend.factorized
            )
            var broyden_history = BroydenHistory()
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
            var broyden_count = default_broyden_count(attempt_broyden_count)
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
                window_iterations += Int(window_start != 0)
                var iter_closed = False
                var use_imposed_predictor = (
                    iteration == 0 and use_penalty and len(mats.supports.dofs) > 0
                )
                if runtime_metrics.enabled:
                    runtime_metrics.global_nonlinear_iterations += 1
                profile.open(PROFILE_FRAME_NONLINEAR_ITER)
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
                if mats.local_quad_full_rates or len(domain.assembly.clients) or has_rocking:
                    domain.assembly.client_accel.resize(len(u), 0.0)
                    if mats.local_quad_full_rates or has_rocking:
                        copy_float64_contiguous(domain.assembly.client_accel, a, len(u))
                        mats.supports.apply(v, domain.assembly.client_accel)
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
                if needs_trial_velocity or mats.local_quad_full_rates:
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
                shell_cache.continuum.set_rocking_trial_motion(v, domain.assembly.client_accel)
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
                            not tangent_initialized or broyden_history.updates == broyden_count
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
                # An iteration that keeps its tangent, or ModifiedNewton -initial,
                # which takes K_init, reads no assembled stiffness.
                var skip_tangent_assembly = force_only_allowed and (
                    not need_tangent_matrix
                    or attempt_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewtonInitial
                )
                if iteration == 0:
                    # Transformation enforces SPs and updates its transformed elements
                    # before Domain::update evaluates the Newmark predictor again.
                    for e in transformed_pm4sand_elements:
                        ref entry = shell_cache.up_quads[shell_cache.up_quad_index[e]]
                        var local_u = QuadUPVector(fill=0.0)
                        var offset = elem_dof_offsets[e]
                        for i in range(entry.dofs):
                            local_u[i] = u[elem_dof_pool[offset + i]]
                        entry.update_pm4sand_trial(local_u)
                profile.open(PROFILE_FRAME_ASSEMBLE_STIFFNESS)
                if runtime_metrics.enabled and not assembled_at_trial:
                    runtime_metrics.transient_iteration_sweeps += 1
                var reuse_predictor = (
                    iteration == 0
                    and attempt == 0
                    and predictor_ready
                    and not assembled_at_trial
                    and not skip_tangent_assembly
                    and matches_predictor_displacement(force_beam_column3d_scratch, u)
                )
                # The retained result is eligible only at this first sweep.
                predictor_ready = False
                var reuse_whole_tangent = (
                    reuse_predictor
                    and predictor_tangent_ready
                    and _whole_predictor_trusses_match(
                        model.assembly, domain.assembly, assembly_scratch
                    )
                )
                predictor_tangent_ready = False
                if not reuse_whole_tangent:
                    mats.predictor_uses_comm_storage = False
                if assembled_at_trial:
                    assembled_at_trial = False
                elif reuse_whole_tangent:
                    predictor_tangent_reused_count += 1
                    if predictor_shell_force_only:
                        var force_only_sink = NullMatrixSink()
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
                            force_only_sink,
                            F_int,
                            v,
                            material_dt,
                            domain_time=t,
                            reuse_predictor=True,
                        )
                elif skip_tangent_assembly:
                    var force_only_sink = NullMatrixSink()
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
                        force_only_sink,
                        F_int,
                        v,
                        material_dt,
                        domain_time=t,
                    )
                else:
                    mats.assembler.capture_element_rayleigh = (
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
                        v,
                        material_dt,
                        domain_time=t,
                        reuse_predictor=reuse_predictor,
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
                profile.close(PROFILE_FRAME_ASSEMBLE_STIFFNESS)
                if (
                    force_beam_column3d_scratch.compatibility_failed()
                    or bearing_update_failed(bearing_state_ids, uniaxial_states)
                    or shell_cache.asd_update_failed(uniaxial_states)
                ):
                    break
                if has_transformation_mpc and len(force_beam_column2d_scratch.newmark_force):
                    _collapse_frame_forces(
                        model.assembly,
                        force_beam_column2d_scratch.newmark_force,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        mpc_force_work,
                    )
                    swap(F_int, mpc_force_work)
                elif has_transformation_mpc:
                    profile.open(PROFILE_FRAME_CONSTRAINTS)
                    _collapse_vector_by_mpc_reusing(
                        F_int,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        mpc_force_work,
                    )
                    profile.close(PROFILE_FRAME_CONSTRAINTS)
                reaction_internal_current = True
                if mats.use_current_k_damp:
                    if mats.predictor_uses_comm_storage:
                        mats.materialize_predictor_assembly()
                    mats.support_k_current = mats.assembler.support_values.copy()
                    if need_link_rayleigh_filter:
                        var support_adjustment = _assemble_link_filter_pair(
                            model.assembly,
                            domain.assembly,
                            mats,
                            u,
                            elem_free_pool,
                            F_link_scratch,
                        )
                        link_filtered_values(
                            mats.k_current_damp,
                            mats.assembler.values,
                            mats.k_link_all,
                            mats.k_link_rayleigh,
                        )
                        _apply_rayleigh_support_adjustment(
                            mats.support_k_current, support_adjustment
                        )
                    else:
                        copy_values(mats.k_current_damp, mats.assembler.values)
                var refresh_material_damping = has_trial_material_damping and (
                    (
                        attempt_algorithm_mode == NonlinearAlgorithmMode.Newton
                        and need_tangent_matrix
                    )
                    or not tangent_initialized
                )
                var use_assembled_tangent = (
                    newton_reads_assembly
                    and need_tangent_matrix
                    and attempt_algorithm_mode == NonlinearAlgorithmMode.Newton
                    and attempt_algorithm_tag
                    in [AnalysisAlgorithmTag.Newton, AnalysisAlgorithmTag.NewtonLineSearch]
                    and acceleration_tangent != NewtonTangent.Initial
                    and not accelerated
                    and not bfgs
                    and not broyden
                    and not express
                )
                if attempt_algorithm_mode == NonlinearAlgorithmMode.Newton:
                    if need_tangent_matrix:
                        if acceleration_tangent == NewtonTangent.Initial:
                            copy_values(mats.k_tangent, acceleration_initial)
                        elif not use_assembled_tangent:
                            if mats.predictor_uses_comm_storage:
                                mats.materialize_predictor_assembly()
                            copy_values(mats.k_tangent, mats.assembler.values)
                        if is_weighted_newton(attempt_algorithm_tag):
                            var weights = acceleration_options.tangent_weights(iteration)
                            apply_tangent_weights(
                                mats.k_tangent,
                                acceleration_initial,
                                no_tangent_constraints,
                                multiplier_slots,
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
                        if mats.predictor_uses_comm_storage:
                            mats.materialize_predictor_assembly()
                        copy_values(mats.k_tangent, mats.assembler.values)
                        if attempt_algorithm_tag == AnalysisAlgorithmTag.ModifiedNewtonHall:
                            apply_tangent_weights(
                                mats.k_tangent,
                                acceleration_initial,
                                no_tangent_constraints,
                                multiplier_slots,
                                acceleration_options.initial_weight,
                                acceleration_options.current_weight,
                            )
                        if need_current_damp_tangent:
                            copy_values(mats.k_damp, mats.k_current_damp)
                        tangent_initialized = True
                        k_eff_factored = False
                        if modified_factor_once:
                            modified_tangent_formed[attempt] = True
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
                    resize_huge(mats.c_trial_material, mats.nnz(), 0.0)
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
                        resize_huge(mats.m_matrix_link_tangent, mats.nnz(), 0.0)
                        resize_huge(mats.c_matrix_link_tangent, mats.nnz(), 0.0)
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
                var form_source_frame_tangent = (
                    local_frame_newmark
                    and attempt_algorithm_mode != NonlinearAlgorithmMode.ModifiedNewtonInitial
                    and acceleration_tangent != NewtonTangent.Initial
                    and not is_weighted_newton(attempt_algorithm_tag)
                )
                var source_ordered = len(mats.source_ordered_elements) > 0 and (
                    not local_frame_newmark or form_source_frame_tangent
                )
                if mats.local_quad_newmark:
                    _assemble_quad_newmark(
                        model.assembly,
                        domain.assembly,
                        shell_cache,
                        elem_dof_offsets,
                        elem_dof_pool,
                        free,
                        u_f,
                        v_trial,
                        a_trial,
                        v,
                        domain.assembly.client_accel,
                        P_ext_f,
                        tangent_a,
                        tangent_v,
                        mats,
                        R_f,
                        True,
                    )
                elif local_frame_newmark:
                    _assemble_force_beam_newmark(
                        elem_dof_offsets,
                        elem_dof_pool,
                        elem_free_pool,
                        force_beam_column2d_scratch,
                        v_trial,
                        v,
                        a_trial,
                        P_ext_f,
                        tangent_a,
                        tangent_v,
                        mats,
                        R_f,
                        form_source_frame_tangent,
                    )
                elif source_ordered:
                    _assemble_lumped_rocking_newmark(
                        model.assembly,
                        domain.assembly,
                        elem_free_pool,
                        u,
                        v_trial,
                        a_trial,
                        P_ext_f,
                        tangent_a,
                        tangent_v,
                        mats,
                        R_f,
                        True,
                    )
                else:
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
                    resize_huge(mats.k_effective, mats.nnz(), 0.0)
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
                    and (not broyden or broyden_history.updates > 0)
                ):
                    var test_result = test_state.residual_result(
                        test_options,
                        test_options.norm(R_f, free_count),
                        iteration,
                        max_updates,
                        attempt_tol,
                    )
                    if test_result != -1:
                        if not iter_closed:
                            profile.close(PROFILE_FRAME_NONLINEAR_ITER)
                        converged = test_result > 0
                        if modified_factor_once and not converged:
                            modified_tangent_formed[attempt] = False
                        break

                if (
                    has_sfi_mvlem_newmark
                    and need_tangent_matrix
                    and attempt_algorithm_mode != NonlinearAlgorithmMode.ModifiedNewtonInitial
                    and acceleration_tangent != NewtonTangent.Initial
                ):
                    _form_sfi_mvlem_newmark_tangents(
                        model.assembly,
                        domain.assembly,
                        sfi_mvlem_newmark_elements,
                        elem_free_pool,
                        mats,
                    )

                session.note_algorithm_tangent(need_tangent_matrix)
                if accelerated and need_tangent_matrix:
                    use_mass_tangent = acceleration_tangent == NewtonTangent.NoTangent
                var effective_matrix_changed = (
                    need_tangent_matrix
                    or not k_eff_initialized
                    or (
                        not modified_factor_once
                        and not bfgs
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
                    var diagonal_timed = free_count >= LINEAR_TIMING_MIN_EQUATIONS
                    var diagonal_start = Int(perf_counter_ns()) if diagonal_timed else 0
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
                    var diagonal_ns = (
                        Int(perf_counter_ns()) - diagonal_start if diagonal_timed else 0
                    )
                    backend.stats.note_diagonal_solve(analysis.system_tag, free_count, diagonal_ns)
                elif direct_newton_solve:
                    profile.open_together(PROFILE_FRAME_SOLVE_NONLINEAR, PROFILE_FRAME_FACTORIZE)
                    var first_rhs = LDLTFirstRHS(
                        unsafe_untrack(R_f.unsafe_ptr()), free_count, False
                    )
                    var request = unsafe_untrack(Pointer(to=first_rhs))
                    var use_fp32_gmres = False
                    if (
                        fp32_gmres_mode != 0
                        and use_assembled_tangent
                        and not source_ordered
                        and backend.system_tag == AnalysisSystemTag.SparseSYM
                        and attempt == 0
                    ):
                        if fp32_gmres_mode == 1:
                            use_fp32_gmres = True
                        elif not backend.sparse_ldlt.uses_gpu() and free_count >= 10_000:
                            var f_flops = backend.sparse_ldlt.factor_flops()
                            var f_nnz = backend.sparse_ldlt.factor_nnz()
                            use_fp32_gmres = f_flops >= 1_000_000_000 and f_flops >= 40 * f_nnz
                    if use_fp32_gmres:
                        var solve_tol = (
                            fp32_explicit_tol if fp32_explicit_tol
                            > 0.0 else _adaptive_gmres_tol(attempt_test_mode, attempt_tol)
                        )
                        var solve_max_iters = fp32_explicit_iters if fp32_explicit_iters > 0 else (
                            10 if solve_tol >= 1.0e-9 else 12
                        )
                        var gmres_status = mats.solve_assembled_effective_gmres_fp32(
                            backend,
                            tangent_a,
                            tangent_v,
                            has_zero_length_dampers,
                            runtime_metrics,
                            tangent_u,
                            R_f,
                            du_f,
                            request,
                            solve_max_iters,
                            solve_tol,
                        )
                        if not gmres_status[0]:
                            break
                        if gmres_status[1]:
                            fp32_gmres_reused += 1
                            fp32_gmres_total_iters += gmres_status[2]
                        else:
                            fp32_gmres_refactors += 1
                            fp32_gmres_fallback_iters += gmres_status[2]
                        k_eff_initialized = True
                        k_eff_factored = True
                        mats.predictor_uses_comm_storage = False
                    else:
                        if source_ordered:
                            if not try_factorize_pattern(
                                backend,
                                mats.pattern,
                                mats.k_effective,
                                runtime_metrics,
                                request,
                            ):
                                break
                        elif use_assembled_tangent:
                            if not mats.factorize_assembled_effective(
                                backend,
                                tangent_a,
                                tangent_v,
                                has_zero_length_dampers,
                                runtime_metrics,
                                tangent_u,
                                request,
                            ):
                                break
                        elif not is_kr_alpha:
                            if not mats.factorize_effective(
                                backend,
                                tangent_a,
                                tangent_v,
                                has_zero_length_dampers,
                                runtime_metrics,
                                tangent_u,
                                request,
                            ):
                                break
                        elif not backend.factorized and not try_factorize_loaded(
                            backend, runtime_metrics
                        ):
                            break
                        k_eff_initialized = True
                        k_eff_factored = True
                        mats.predictor_uses_comm_storage = False
                        solve(backend, R_f, du_f, first_rhs.forwarded)
                    profile.close_together(PROFILE_FRAME_FACTORIZE, PROFILE_FRAME_SOLVE_NONLINEAR)
                else:
                    var fac_start_us = profile.elapsed_us()
                    var did_factor = effective_matrix_changed or not k_eff_factored
                    if did_factor:
                        if use_mass_tangent:
                            resize_huge(mats.k_effective, len(secant_mass), 0.0)
                            for slot in range(len(secant_mass)):
                                var value = tangent_v * (rayleigh_alpha_m * secant_mass[slot])
                                value += tangent_a * secant_mass[slot]
                                if len(mats.penalty.stiffness) > 0:
                                    value += mats.penalty.stiffness[slot]
                                mats.k_effective[slot] = value
                            if not try_factorize_pattern(
                                backend, mats.pattern, mats.k_effective, runtime_metrics
                            ):
                                break
                        elif attempt_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewtonInitial:
                            # The same K_eff at every step while dt and the damping stay
                            # fixed, so the backend keeps its factors.
                            if not mats.factorize_effective(
                                backend,
                                tangent_a,
                                tangent_v,
                                has_zero_length_dampers,
                                runtime_metrics,
                                tangent_u,
                            ):
                                break
                        elif mats.local_quad_newmark or form_source_frame_tangent:
                            if not try_factorize_pattern(
                                backend, mats.pattern, mats.k_effective, runtime_metrics
                            ):
                                break
                        elif reuse_modified_tangent:
                            # -factorOnce factors the matrix the backend already holds.
                            if not try_factorize_loaded(backend, runtime_metrics):
                                break
                        else:
                            if not mats.factorize_effective(
                                backend,
                                tangent_a,
                                tangent_v,
                                has_zero_length_dampers,
                                runtime_metrics,
                                tangent_u,
                            ):
                                break
                        k_eff_initialized = True
                    if did_factor:
                        profile.record_interval(PROFILE_FRAME_FACTORIZE, fac_start_us)
                        k_eff_factored = True
                    for i in range(free_count):
                        lu_rhs[i] = R_f[i]
                    profile.open(PROFILE_FRAME_SOLVE_NONLINEAR)
                    solve(backend, lu_rhs, du_f)
                    profile.close(PROFILE_FRAME_SOLVE_NONLINEAR)

                session.record_soe_solution(du_f, free_count)
                if attempt_algorithm_tag == AnalysisAlgorithmTag.SecantNewton:
                    _copy_nonlinear_vector(linear_correction, du_f, free_count)
                    secant_history.accelerate(acceleration_options, du_f, R_f, free_count)
                if attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton:
                    _copy_nonlinear_vector(linear_correction, du_f, free_count)
                    # KrylovNewton::leastSquares uses DGELS. Regularizing
                    # the normal equations suppresses small displacement
                    # corrections that still affect the trial velocity.
                    if has_coupled_elements or has_rate_material:
                        krylov_history.accelerate_qr(du_f)
                    else:
                        _ = krylov_history.accelerate(du_f, free_count)
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    if need_tangent_matrix:
                        broyden_history.begin_cycle()
                    elif broyden_history.has_step:
                        broyden_history.form_residual_difference(R_f, free_count)
                        for i in range(free_count):
                            lu_rhs[i] = broyden_history.residual_difference[i]
                        solve(backend, lu_rhs, broyden_history.secant)
                        # Newmark::update leaves X at the auxiliary SOE
                        # solve for the residual difference.
                        _copy_nonlinear_vector(
                            linear_correction, broyden_history.secant, free_count
                        )
                        broyden_history.update(du_f)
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
                    if not iter_closed:
                        profile.close(PROFILE_FRAME_NONLINEAR_ITER)
                    break
                _scatter_free_vector_to_full(free, u_f, u)
                if has_transformation_mpc:
                    profile.open(PROFILE_FRAME_CONSTRAINTS)
                    _enforce_mpc_values(
                        u,
                        constrained,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        impose_support_displacements,
                    )
                    for slave_index in range(len(slave_displacements)):
                        ref slave = slave_displacements[slave_index]
                        slave.correct(u, mpc_row_offsets[slave.dof], mpc_dof_pool, mpc_coeff_pool)
                    profile.close(PROFILE_FRAME_CONSTRAINTS)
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
                # The next iteration of ModifiedNewton keeps its tangent, and
                # KrylovNewton keeps it until its subspace is full.
                var next_keeps_tangent = (
                    not bfgs
                    and not accelerated
                    and not express
                    and (
                        attempt_algorithm_mode != NonlinearAlgorithmMode.Newton
                        or (
                            attempt_algorithm_tag == AnalysisAlgorithmTag.KrylovNewton
                            and len(krylov_history.updates)
                            < min(attempt_krylov_max_dim, free_count)
                        )
                    )
                )
                var updated_force_only = (
                    reuse_updated_assembly and force_only_allowed and next_keeps_tangent
                )
                var commits_update = False
                if line_search and fuse_line_search_sweep:
                    # The update's sweep stands in for the one that follows it.
                    commits_update = (
                        attempt_test_mode == NonlinearTestTypeTag.NormDispIncr
                        or attempt_test_mode == NonlinearTestTypeTag.MaxDispIncr
                    ) and not line_search_required(
                        attempt_test_mode, test_options, du_f, R_f, free_count, attempt_tol
                    )
                    if commits_update:
                        reuse_updated_assembly = True
                        updated_force_only = accepted_sweep.force_only
                    else:
                        reuse_updated_assembly = not line_search_moved
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    broyden_history.record_residual(R_f, free_count)
                if line_search or check_updated_residual or check_bfgs_residual:
                    if runtime_metrics.enabled:
                        if reuse_updated_assembly and not updated_force_only:
                            runtime_metrics.transient_update_tangent_sweeps += 1
                        else:
                            runtime_metrics.transient_update_force_sweeps += 1
                    var skip_commit_residual = (
                        commits_update
                        and enable_skip_commit_residual
                        and not session.enabled
                        and not check_updated_residual
                        and not check_bfgs_residual
                        and not integration.endpoint_weighted
                        and not mats.local_quad_newmark
                        and len(mats.force_beam_committed_tangent) == 0
                        and len(mats.source_ordered_elements) == 0
                        and len(mats.updating_shell_masses) == 0
                        and len(mats.asd_initial_tangents) == 0
                        and len(mats.asd_t3_initial_tangents) == 0
                        and len(mats.ssp_quad_up_rayleigh.values) == 0
                        and not has_zero_length_dampers
                        and len(matrix_link_pdelta) == 0
                    )
                    var s0 = 0.0 if skip_commit_residual else -dot_float64_contiguous(
                        du_f, R_f, free_count
                    )
                    predictor_captured = (
                        cache_predictor and commits_update and not updated_force_only
                    )
                    _transient_residual(
                        domain.assembly,
                        profile,
                        active_element_load_state,
                        model,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        u,
                        a,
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
                        material_dt,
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
                        F_link_scratch,
                        F_zero_length_damp,
                        mpc_force_work,
                        matrix_link_pdelta,
                        link_rate_acceleration,
                        link_rate_force,
                        integration,
                        force_only=updated_force_only,
                        capture_predictor=predictor_captured,
                        skip_residual=skip_commit_residual,
                    )
                    if (
                        force_beam_column3d_scratch.compatibility_failed()
                        or bearing_update_failed(bearing_state_ids, uniaxial_states)
                        or shell_cache.asd_update_failed(uniaxial_states)
                    ):
                        break
                    assembled_at_trial = reuse_updated_assembly
                    reaction_probe_current = (
                        can_record_trial_reactions and not reuse_updated_assembly
                    )
                    var need_ls = (
                        not skip_commit_residual
                        and line_search
                        and line_search_required(
                            attempt_test_mode, test_options, du_f, R_f, free_count, attempt_tol
                        )
                    )
                    var search = LineSearch(
                        attempt_line_search,
                        need_ls,
                        s0,
                        -dot_float64_contiguous(du_f, R_f, free_count) if need_ls else 0.0,
                    )
                    var moved = False
                    while True:
                        var delta_eta = search.next_delta()
                        if delta_eta == 0.0:
                            break
                        if assembled_at_trial:
                            # The tangent formed at the update is not at the new state.
                            assembled_at_trial = False
                            if runtime_metrics.enabled:
                                runtime_metrics.transient_update_tangent_discarded += 1
                        moved = True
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
                                impose_support_displacements,
                            )
                            for slave_index in range(len(slave_displacements)):
                                ref slave = slave_displacements[slave_index]
                                slave.correct(
                                    u, mpc_row_offsets[slave.dof], mpc_dof_pool, mpc_coeff_pool
                                )
                        shell_cache.continuum.update_beam_gt(u)
                        if runtime_metrics.enabled:
                            runtime_metrics.transient_line_search_sweeps += 1
                        _transient_residual(
                            domain.assembly,
                            profile,
                            active_element_load_state,
                            model,
                            frame2d_elem_indices,
                            quad_elem_indices,
                            u,
                            a,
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
                            material_dt,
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
                            F_link_scratch,
                            F_zero_length_damp,
                            mpc_force_work,
                            matrix_link_pdelta,
                            link_rate_acceleration,
                            link_rate_force,
                            integration,
                        )
                        if (
                            force_beam_column3d_scratch.compatibility_failed()
                            or bearing_update_failed(bearing_state_ids, uniaxial_states)
                            or shell_cache.asd_update_failed(uniaxial_states)
                        ):
                            break
                        reaction_probe_current = can_record_trial_reactions
                        search.evaluate(du_f, R_f, free_count)
                    if line_search:
                        line_search_moved = moved
                    for i in range(free_count):
                        du_f[i] *= search.solution_eta
                if (
                    force_beam_column3d_scratch.compatibility_failed()
                    or bearing_update_failed(bearing_state_ids, uniaxial_states)
                    or shell_cache.asd_update_failed(uniaxial_states)
                ):
                    break
                if attempt_algorithm_tag == AnalysisAlgorithmTag.Broyden:
                    broyden_history.record_step(du_f, free_count)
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
                    cycle_ended = cycle_result != -1 or broyden_history.updates == broyden_count
                if has_algorithm_recorders and (
                    records_each_algorithm_update(attempt_algorithm_tag) or cycle_ended
                ):
                    window_elapsed += TransientWindow.elapsed(window_start)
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
                        session.reaction_sample,
                        Bool(session.callbacks),
                        algorithm_iteration=True,
                        trial_velocity=recorder_trial_v,
                        trial_acceleration=recorder_trial_a,
                    )
                    window_start = Int(perf_counter_ns()) if window_start != 0 else 0
                if express:
                    if iteration + 1 == max_updates:
                        converged = True
                        break
                elif bfgs or broyden:
                    if cycle_result != -1:
                        converged = cycle_result > 0
                        if not iter_closed:
                            profile.close(PROFILE_FRAME_NONLINEAR_ITER)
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
                        if not iter_closed:
                            profile.close(PROFILE_FRAME_NONLINEAR_ITER)
                        converged = result > 0
                        if modified_factor_once and not converged:
                            modified_tangent_formed[attempt] = False
                        break
                if not iter_closed:
                    profile.close(PROFILE_FRAME_NONLINEAR_ITER)
            if converged:
                break

        if converged:
            if not standard_newmark:
                if not explicit_difference:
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
                profile.open(PROFILE_FRAME_CONSTRAINTS)
                _enforce_mpc_values(
                    u,
                    constrained,
                    mpc_slave_dof,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                    impose_support_displacements,
                )
                for slave_index in range(len(slave_displacements)):
                    ref slave = slave_displacements[slave_index]
                    slave.correct(u, mpc_row_offsets[slave.dof], mpc_dof_pool, mpc_coeff_pool)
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
                profile.close(PROFILE_FRAME_CONSTRAINTS)

            shell_cache.continuum.set_rocking_trial_motion(v, a)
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
            if accepted_sweep.needed and not reaction_internal_current:
                if runtime_metrics.enabled:
                    runtime_metrics.transient_accepted_sweeps += 1
                profile.open(PROFILE_FRAME_ASSEMBLE_STIFFNESS)

                predictor_captured = cache_predictor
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
                        material_dt,
                        domain_time=t,
                        capture_predictor=predictor_captured,
                    )

                if accepted_sweep.force_only and not has_sfi_mvlem_newmark:
                    var force_only_sink = NullMatrixSink()
                    assemble_accepted_state(force_only_sink)
                else:
                    mats.assembler.capture_element_rayleigh = element_rayleigh[2]
                    assemble_accepted_state(mats.assembler)
                    mats.assembler.capture_element_rayleigh = False
                profile.close(PROFILE_FRAME_ASSEMBLE_STIFFNESS)
                if need_comm_tangent:
                    for i in range(len(shell_cache.shell.nonlinear)):
                        shell_cache.shell.nonlinear[i].evaluating_committed_tangent = False
                converged = not (
                    force_beam_column3d_scratch.compatibility_failed()
                    or bearing_update_failed(bearing_state_ids, uniaxial_states)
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
                    mats.supports.restore_committed(u, v, a)
                if has_transformation_mpc:
                    _enforce_mpc_values(
                        u,
                        constrained,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        impose_support_displacements,
                    )
                    for slave_index in range(len(slave_displacements)):
                        ref slave = slave_displacements[slave_index]
                        slave.restore_committed(u)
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
                domain.restore_element_step_base(step_base)
                predictor_ready = False
                predictor_tangent_ready = False
                mats.predictor_uses_comm_storage = False
                domain.revert_element_trials()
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
            raise analysis_failure(
                "transient_nonlinear did not converge at step "
                + String(step + 1)
                + " (time "
                + String(t)
                + ")"
            )

        if explicit_difference:
            integration.commit(u_n, v_n, a_n, u_f, v_trial, a_trial)
        var keep_predictor_tangent = False
        if accepted_sweep.needed:
            reaction_internal_current = True
            if shell_cache.shell.concrete_s_yielded_in_sweep:
                concrete_s_yielded_steps += 1
            keep_predictor_tangent = (
                predictor_captured
                and whole_predictor_model_eligible
                and enable_predictor_tangent_reuse
                and _whole_predictor_all_captured_valid(
                    force_beam_column3d_scratch,
                    assembly_scratch,
                    shell_cache.shell,
                    len(model.assembly.frame3d_elem_indices),
                    len(model.assembly.truss_elem_indices),
                )
            )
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
                if local_frame_newmark:
                    copy_values(
                        mats.force_beam_committed_tangent,
                        force_beam_column2d_scratch.newmark_tangent,
                    )
                if keep_predictor_tangent:
                    mats.support_k_comm = mats.assembler.support_values.copy()
                    if need_comm_damp_tangent:
                        var track_links = _can_filter_committed_links_in_place(mats)
                        var support_adjustment = _assemble_link_filter_pair(
                            model.assembly,
                            domain.assembly,
                            mats,
                            u,
                            elem_free_pool,
                            F_link_scratch,
                            track_elements=track_links,
                        )
                        _filter_committed_links_preserving_assembly(mats, track_links)
                        _apply_rayleigh_support_adjustment(mats.support_k_comm, support_adjustment)
                    else:
                        if len(mats.k_comm) == len(mats.assembler.values):
                            swap(mats.k_comm, mats.assembler.values)
                            mats.predictor_link_slots.clear()
                            mats.predictor_link_full_values.clear()
                            mats.predictor_uses_comm_storage = True
                        else:
                            mats.predictor_uses_comm_storage = False
                            copy_values(mats.k_comm, mats.assembler.values)
                else:
                    mats.predictor_uses_comm_storage = False
                    # This sweep is complete. With committed damping enabled the
                    # next iteration always assembles a fresh tangent.
                    swap(mats.k_comm, mats.assembler.values)
                    mats.support_k_comm = mats.assembler.support_values.copy()
                    mats.ssp_quad_up_rayleigh.capture_committed(
                        mats.assembler, shell_cache, elem_dof_offsets, elem_free_pool
                    )
                    _restore_asd_committed_rayleigh(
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
                    if need_comm_damp_tangent:
                        var track_links = _can_filter_committed_links_in_place(mats)
                        var support_adjustment = _assemble_link_filter_pair(
                            model.assembly,
                            domain.assembly,
                            mats,
                            u,
                            elem_free_pool,
                            F_link_scratch,
                            track_elements=track_links,
                        )
                        _filter_committed_links(mats, track_links)
                        _apply_rayleigh_support_adjustment(mats.support_k_comm, support_adjustment)
        profile.open(PROFILE_FRAME_UNIAXIAL_COMMIT_ALL)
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

        domain.commit_transient(model, active_element_load_state, t, dt)
        predictor_ready = predictor_captured
        predictor_tangent_ready = keep_predictor_tangent
        profile.close(PROFILE_FRAME_UNIAXIAL_COMMIT_ALL)
        domain.sync_committed_2d_beam_displacements(
            model.assembly, force_beam_column2d_scratch.u_local
        )

        window_elapsed += TransientWindow.elapsed(window_start)
        profile.open(PROFILE_FRAME_RECORDERS)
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
                    impose_support_displacements,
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
            predictor_ready = False
            predictor_tangent_ready = False
            mats.predictor_uses_comm_storage = False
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
            session.reaction_sample,
            Bool(session.callbacks),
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
            rayleigh=rayleigh,
            wall_damping=SIMD[DType.float64, 4](
                mats.alpha_m, mats.beta_k, mats.beta_k_init, mats.beta_k_comm
            ),
        )
        profile.close_together(
            PROFILE_FRAME_RECORDERS, PROFILE_FRAME_NONLINEAR_STEP, PROFILE_FRAME_TRANSIENT_STEP
        )
        if keep_element_displacement:
            copy_float64_contiguous(u_f, integration.full_u, free_count)
            swap(u, node_displacement)
        transient_window.commit(window_elapsed, window_iterations)
        step += 1
        session.trace_committed_step(step, t, loads)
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
                and not loads.has_uniform_excitation()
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
                loads.plain_factor(t),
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
    if explicit_difference and integration.same_dt_steps > 0:
        swap(transient_state.explicit_half_velocity, integration.v_previous)
    domain.set_asd_t3_damping_step(t, 0.0, time_series, time_series_values, time_series_times)
    if getenv("STRUT_VERBOSE") == "1":
        print(
            "transient perf: whole_eligible=",
            whole_predictor_model_eligible,
            " predictor_tangent_reused=",
            predictor_tangent_reused_count,
            " concrete_s_yielded=",
            concrete_s_yielded_steps,
            " fp32_gmres_reused=",
            fp32_gmres_reused,
            " fp32_gmres_refactors=",
            fp32_gmres_refactors,
            " fp32_gmres_iters=",
            fp32_gmres_total_iters,
            " fp32_fallback_iters=",
            fp32_gmres_fallback_iters,
        )
    collect_linear_solver_stats(backend, runtime_metrics)
    session.band_general_expect_pivot = backend.band_general_expect_pivot
    if primary_factor_once:
        session.modified_newton_tangent_formed = modified_tangent_formed[0]
        session.modified_newton_backend = backend^
    else:
        save_sparse_stage(domain.assembly.sparse_stage_cache, backend, mats.pattern)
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
