from elements.elastic_timoshenko import add_timoshenko_uniform_load
from solver.assembly.frame_mass import add_frame_mass_sparse, clear_frame_excitation
from solver.run_case.session import SessionProgress, transient_pattern_scale
from solver.assembly.shell_mass import add_shell_mass_sparse, shell_excitation_mass
from solver.run_case.analysis.transient_state import TransientRecorderPlan, TransientState
from std.algorithm import vectorize
from std.collections import List
from elements import (
    ForceBeamColumn2dScratch,
    beam2d_element_load_global,
    reset_force_beam_column2d_scratch,
    invalidate_force_beam_column2d_load_cache,
)
from materials import UniMaterialDef, UniMaterialState, uniaxial_commit_all
from std.os import abort
from std.time import perf_counter_ns
from sections import (
    FiberCell,
    FiberSection2dDef,
    FiberSection3dDef,
    LayeredShellSectionDef,
    fiber_section2d_commit_runtime_all,
    fiber_section3d_commit_runtime_all,
)
from std.sys import simd_width_of

from solver.assembly.frame3d_scratch import (
    Frame3dAssemblyScratch,
    reset_frame3d_assembly_scratch,
    invalidate_frame3d_assembly_load_cache,
)
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    clear,
    factorize_loaded,
    initialize_symbolic_from_pattern,
    initialize_structure,
    solve,
)
from solver.assembly import (
    assemble_global_stiffness_and_internal_native_soa,
    assemble_internal_forces_typed_soa,
    assemble_link_stiffness_native,
    assemble_zero_length_damping_secstif_sparse,
    assemble_zero_length_damping_sparse,
)
from solver.sparse_pattern import (
    SparsePattern,
    build_elem_free_pool,
    build_reduced_mass_values,
    build_sparse_assembler,
    copy_values,
    link_filtered_values,
    sparse_values_any_nonzero,
    zero_values,
)
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.dof import node_dof_index, require_dof_in_range
from solver.profile import (
    PROFILE_FRAME_UNIAXIAL_COPY_RESET,
    RuntimeProfileMetrics,
    _append_event,
)
from solver.simd_contiguous import (
    copy_float64_contiguous,
    dot_float64_contiguous,
    load_float64_contiguous_simd,
    store_float64_contiguous_simd,
)
from solver.simd_indexed import scatter_float64_by_index_simd
from solver.run_case.input_types import (
    AnalysisInput,
    DampingInput,
    ElementLoadInput,
    ElementInput,
    MaterialInput,
    NodeInput,
    RecorderInput,
    SectionInput,
    UniformExcitationInput,
)
from solver.run_case.load_state import (
    add_uniform_excitation_load,
    set_uniform_excitation_initial_velocity,
    build_active_element_load_state,
    PlainPatternLoads,
    add_plain_pattern_nodal_loads,
    has_plain_pattern_element_loads,
)
from solver.time_series import TimeSeriesInput, eval_time_series_input, find_time_series_input

from solver.run_case.helpers import (
    _update_active_nodal_load,
    _collapse_vector_by_mpc_reusing,
    _element_basic_force_for_recorder,
    _element_deformation_for_recorder,
    _element_force_global_for_recorder,
    _element_local_force_for_recorder,
    _enforce_mpc_values,
    _flush_envelope_outputs,
    _append_recorder_row,
    _append_material_recorder_rows,
    _has_recorder_type,
    _solid_response_for_recorder,
    _drift_value,
    _section_response_for_recorder,
    _update_envelope,
)
from tag_types import (
    ElementTypeTag,
    IntegratorTypeTag,
    PatternTypeTag,
    RecorderTypeTag,
)


@always_inline
def _has_nonparticipating_link_for_rayleigh(elements: List[ElementInput]) -> Bool:
    for e in range(len(elements)):
        var elem = elements[e].copy()
        if elem.exclude_frame_rayleigh:
            return True
        if elem.type_tag == ElementTypeTag.PileToe3D:
            return True
        if elem.type_tag == ElementTypeTag.ASDEmbeddedNode:
            return True
        if elem.type == "zeroLengthND" or elem.type == "beamColumnJoint" or elem.type == "Joint2D":
            return True
        if (
            elem.type_tag == ElementTypeTag.ZeroLength
            or elem.type_tag == ElementTypeTag.TwoNodeLink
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


def _build_solver_load_vector_with_element_loads(
    typed_nodes: List[NodeInput],
    typed_elements: List[ElementInput],
    sections: List[SectionInput],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    active_element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    source: List[Float64],
    mut dst: List[Float64],
):
    copy_float64_contiguous(dst, source, len(dst))
    for elem_index in range(len(typed_elements)):
        if elem_load_offsets[elem_index] == elem_load_offsets[elem_index + 1]:
            continue
        var elem = typed_elements[elem_index].copy()
        if (
            elem.type_tag == ElementTypeTag.ElasticBeamColumn2d
            or elem.type_tag == ElementTypeTag.ElasticBeamColumn3d
        ) and sections[elem.section].timoshenko:
            ref a = typed_nodes[elem.node_index_1]
            ref b = typed_nodes[elem.node_index_2]
            var offset = elem_dof_offsets[elem_index]
            var width = elem_dof_offsets[elem_index + 1] - offset
            var fixed: List[Float64] = []
            fixed.resize(width, 0.0)
            add_timoshenko_uniform_load(
                active_element_loads,
                elem_load_offsets,
                elem_load_pool,
                elem_index,
                1.0,
                b.x - a.x,
                b.y - a.y,
                b.z - a.z,
                fixed,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
            )
            for d in range(width):
                dst[elem_dof_pool[offset + d]] -= fixed[d]
            continue
        if elem.type_tag != ElementTypeTag.ElasticBeamColumn2d:
            abort(
                "transient_linear solver load assembly supports active element loads "
                "on elasticBeamColumn2d only"
            )
        var node1 = typed_nodes[elem.node_index_1]
        var node2 = typed_nodes[elem.node_index_2]
        var f_load = beam2d_element_load_global(
            active_element_loads,
            elem_load_offsets,
            elem_load_pool,
            elem_index,
            1.0,
            node1.x,
            node1.y,
            node2.x,
            node2.y,
        )
        var dof_offset = elem_dof_offsets[elem_index]
        for a in range(6):
            dst[elem_dof_pool[dof_offset + a]] += f_load[a]


struct _NewmarkRowForces:
    var resisting: Float64
    var damping: Float64
    var inertia: Float64

    def __init__(out self):
        self.resisting = 0.0
        self.damping = 0.0
        self.inertia = 0.0

    @always_inline
    def accumulate(
        mut self,
        slot: Int,
        mats: TransientSparseMatrices,
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
    ):
        var col = mats.pattern.col_index[slot]
        self.accumulate_values(slot, mats, u[col], v[col], a[col])

    @always_inline
    def accumulate_values(
        mut self, slot: Int, mats: TransientSparseMatrices, u: Float64, v: Float64, a: Float64
    ):
        self.resisting += mats.k_tangent[slot] * u
        self.damping += mats.frozen_damping[slot] * v
        self.inertia += mats.mass[slot] * a

    @always_inline
    def residual(self, load: Float64) -> Float64:
        return load - self.resisting - self.damping - self.inertia


def _newmark_row_pairs_share_columns(pattern: SparsePattern) -> List[Bool]:
    var pairs: List[Bool] = []
    for row in range(0, pattern.n - 1, 2):
        var first = pattern.row_start[row]
        var second = pattern.row_start[row + 1]
        var after = pattern.row_start[row + 2]
        var same = second - first == after - second
        if same:
            for offset in range(second - first):
                if pattern.col_index[first + offset] != pattern.col_index[second + offset]:
                    same = False
                    break
        pairs.append(same)
    return pairs^


def _newmark_residual_paired_rows(
    mats: TransientSparseMatrices,
    pairs_share_columns: List[Bool],
    free: List[Int],
    loads: List[Float64],
    u: List[Float64],
    v: List[Float64],
    a: List[Float64],
    mut residual: List[Float64],
):
    var n = mats.pattern.n
    if n < 4:
        mats.newmark_residual_frozen(free, loads, u, v, a, residual)
        return

    # Each row keeps its CSR traversal order. Alternating the rows exposes
    # more independent loads and arithmetic to the CPU.
    ref starts = mats.pattern.row_start
    var paired = n - n % 2
    for row in range(0, paired, 2):
        var first = starts[row]
        var second = starts[row + 1]
        var after = starts[row + 2]
        var common = min(second - first, after - second)
        var forces0 = _NewmarkRowForces()
        var forces1 = _NewmarkRowForces()
        if pairs_share_columns[row // 2]:
            # Degrees of freedom on the same node often share the CSR columns.
            for offset in range(second - first):
                var col = mats.pattern.col_index[first + offset]
                var u_col = u[col]
                var v_col = v[col]
                var a_col = a[col]
                forces0.accumulate_values(first + offset, mats, u_col, v_col, a_col)
                forces1.accumulate_values(second + offset, mats, u_col, v_col, a_col)
        else:
            for offset in range(common):
                forces0.accumulate(first + offset, mats, u, v, a)
                forces1.accumulate(second + offset, mats, u, v, a)
            for slot in range(first + common, second):
                forces0.accumulate(slot, mats, u, v, a)
            for slot in range(second + common, after):
                forces1.accumulate(slot, mats, u, v, a)
        residual[row] = forces0.residual(loads[free[row]])
        residual[row + 1] = forces1.residual(loads[free[row + 1]])

    if paired != n:
        var forces = _NewmarkRowForces()
        for slot in range(starts[paired], starts[n]):
            forces.accumulate(slot, mats, u, v, a)
        residual[paired] = forces.residual(loads[free[paired]])


def _build_newmark_residual(
    free: List[Int],
    u_f: List[Float64],
    v_f: List[Float64],
    a_f: List[Float64],
    F_ext_step: List[Float64],
    mats: TransientSparseMatrices,
    pairs_share_columns: List[Bool],
    beta: Float64,
    gamma: Float64,
    dt: Float64,
    mut v_predict: List[Float64],
    mut a_predict: List[Float64],
    mut residual: List[Float64],
):
    # Displacement-form Newmark keeps the committed displacement for the
    # predictor. Solving directly for its correction avoids cancellation
    # between the old and new displacements when dt is small.
    var velocity_scale = 1.0 - gamma / beta
    var velocity_accel_scale = dt * (1.0 - 0.5 * gamma / beta)
    var accel_scale = 1.0 - 0.5 / beta
    var accel_velocity_scale = -1.0 / (beta * dt)
    for i in range(len(free)):
        v_predict[i] = velocity_scale * v_f[i] + velocity_accel_scale * a_f[i]
        a_predict[i] = accel_scale * a_f[i] + accel_velocity_scale * v_f[i]
    # The matrices do not change during a linear transient, so C is formed once.
    _newmark_residual_paired_rows(
        mats, pairs_share_columns, free, F_ext_step, u_f, v_predict, a_predict, residual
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


def run_transient_linear(
    analysis: AnalysisInput,
    mut transient_state: TransientState,
    steps: Int,
    ts_index: Int,
    time_series: List[TimeSeriesInput],
    time_series_values: List[Float64],
    time_series_times: List[Float64],
    dampings: List[DampingInput],
    pattern_type: String,
    pattern_type_tag: Int,
    uniform_excitations: List[UniformExcitationInput],
    rayleigh_alpha_m: Float64,
    rayleigh_beta_k: Float64,
    rayleigh_beta_k_init: Float64,
    rayleigh_beta_k_comm: Float64,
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
    total_dofs: Int,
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
    F_const: List[Float64],
    F_pattern: List[Float64],
    M_total: List[Float64],
    M_rayleigh_total: List[Float64],
    free: List[Int],
    recorders: List[RecorderInput],
    recorder_nodes_pool: List[Int],
    recorder_elements_pool: List[Int],
    recorder_dofs_pool: List[Int],
    recorder_sections_pool: List[Int],
    elem_id_to_index: List[Int],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    layered_shell_section_defs: List[LayeredShellSectionDef],
    mut shell_cache: SurfaceAssemblyCache,
    mut transient_output_files: List[String],
    mut transient_output_buffers: List[String],
    has_transformation_mpc: Bool,
    mpc_slave_dof: List[Bool],
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    mpc_coeff_pool: List[Float64],
    constrained: List[Bool],
    do_profile: Bool,
    t0: Int,
    mut events: String,
    mut events_need_comma: Bool,
    frame_assemble_stiffness: Int,
    frame_solve_linear: Int,
    frame_time_series_eval: Int,
    frame_constraints: Int,
    frame_recorders: Int,
    frame_factorize: Int,
    frame_transient_step: Int,
    frame_uniaxial_commit_all: Int,
    mut runtime_metrics: RuntimeProfileMetrics,
    mut session: SessionProgress,
    additional_plain_loads: List[PlainPatternLoads] = [],
) raises:
    clear_frame_excitation(shell_cache.frame_masses)
    var dt = analysis.dt
    if dt <= 0.0:
        abort("transient_linear requires dt > 0")
    if (
        pattern_type_tag != PatternTypeTag.Plain
        and pattern_type_tag != PatternTypeTag.UniformExcitation
    ):
        abort("unsupported pattern type: " + pattern_type)
    var integrator_tag = analysis.integrator_tag
    if integrator_tag == IntegratorTypeTag.Unknown:
        integrator_tag = IntegratorTypeTag.Newmark
    if integrator_tag != IntegratorTypeTag.Newmark:
        abort("transient_linear only supports Newmark integrator")
    var gamma = analysis.integrator_gamma
    var beta = analysis.integrator_beta
    if beta <= 0.0:
        abort("Newmark beta must be > 0")

    var free_count = len(free)
    var free_index: List[Int] = []
    free_index.resize(total_dofs, -1)
    for i in range(free_count):
        free_index[free[i]] = i
    var elem_free_pool = build_elem_free_pool(elem_dof_pool, free_index)
    var k_flat_scratch: List[Float64] = []
    var pattern = SparsePattern()
    var assembler = build_sparse_assembler(
        elem_dof_offsets,
        elem_dof_pool,
        free_index,
        free_count,
        has_transformation_mpc,
        mpc_row_offsets,
        mpc_dof_pool,
        mpc_coeff_pool,
        M_total,
        M_rayleigh_total,
        pattern,
    )
    var mats = TransientSparseMatrices(pattern^, assembler^)
    if rayleigh_beta_k != 0.0 or rayleigh_beta_k_init != 0.0 or rayleigh_beta_k_comm != 0.0:
        for e in range(len(typed_elements)):
            if typed_elements[e].exclude_frame_rayleigh:
                mats.assembler.exclude_frame_from_damping(
                    e, elem_dof_offsets[e + 1] - elem_dof_offsets[e]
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
    mats.mass_rayleigh = build_reduced_mass_values(
        mats.pattern,
        M_rayleigh_total,
        free_index,
        has_transformation_mpc,
        mpc_row_offsets,
        mpc_dof_pool,
        mpc_coeff_pool,
    )
    shell_cache.continuum.add_consistent_mass(
        mats.assembler, mats.mass, elem_dof_offsets, elem_free_pool
    )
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
    var excitation_mass: List[Float64] = []
    if len(uniform_excitations) > 0:
        excitation_mass = shell_excitation_mass(shell_cache.shell.masses, M_total)
    if not sparse_values_any_nonzero(mats.mass):
        abort("transient_linear requires masses on free dofs")
    var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
    var force_beam_column3d_scratch = Frame3dAssemblyScratch()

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
    var asm_dof_map6: List[Int] = []
    var asm_dof_map12: List[Int] = []
    var asm_u_elem6: List[Float64] = []
    var F_int_assembly: List[Float64] = []
    F_int_assembly.resize(total_dofs, 0.0)
    var asm_profile_events = String()
    var asm_profile_events_need_comma = False
    assemble_global_stiffness_and_internal_native_soa(
        typed_nodes,
        typed_elements,
        node_x,
        node_y,
        node_z,
        elem_dof_offsets,
        elem_dof_pool,
        elem_dof_offsets,
        elem_free_pool,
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
        mats.assembler,
        F_int_assembly,
        False,
        t0,
        asm_profile_events,
        asm_profile_events_need_comma,
        0,
        0,
        runtime_metrics,
    )
    if do_profile:
        var t_asm_end = Int(perf_counter_ns())
        var asm_end_us = (t_asm_end - t0) // 1000
        _append_event(events, events_need_comma, "C", frame_assemble_stiffness, asm_end_us)
    # The assembled (MPC-reduced) stiffness is the constant tangent.
    copy_values(mats.k_tangent, mats.assembler.values)

    var a0 = 1.0 / (beta * dt * dt)
    var a1 = gamma / (beta * dt)
    var beta_sum = rayleigh_beta_k + rayleigh_beta_k_init + rayleigh_beta_k_comm
    mats.prepare_pile_toe_damping(shell_cache, elem_free_pool, elem_dof_offsets, beta_sum)
    var need_link_rayleigh_filter = beta_sum != 0.0 and _has_nonparticipating_link_for_rayleigh(
        typed_elements
    )
    var has_linear_material_damping = _has_linear_material_damping(typed_elements)
    var has_zero_length_dampers = _has_zero_length_dampers(typed_elements)
    if need_link_rayleigh_filter:
        var F_link_scratch: List[Float64] = []
        F_link_scratch.resize(total_dofs, 0.0)
        zero_values(mats.k_link_all, mats.nnz())
        zero_values(mats.k_link_rayleigh, mats.nnz())
        swap(mats.assembler.values, mats.k_link_all)
        assemble_link_stiffness_native(
            typed_nodes,
            typed_elements,
            zero_length_elem_indices,
            two_node_link_elem_indices,
            ndf,
            ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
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
        for e in shell_cache.pile_toe_elements:
            mats.assembler.add_element_matrix_flat(
                e,
                elem_free_pool,
                elem_dof_offsets[e],
                6,
                shell_cache.penalty_matrices[shell_cache.penalty_matrix_index[e]],
            )
        for e in shell_cache.zero_length_contact_elements:
            if typed_elements[e].type_tag == ElementTypeTag.ASDEmbeddedNode:
                mats.assembler.add_element_matrix_flat(
                    e,
                    elem_free_pool,
                    elem_dof_offsets[e],
                    typed_elements[e].dof_count,
                    shell_cache.penalty_matrices[shell_cache.penalty_matrix_index[e]],
                )
        swap(mats.assembler.values, mats.k_link_all)
        swap(mats.assembler.values, mats.k_link_rayleigh)
        assemble_link_stiffness_native(
            typed_nodes,
            typed_elements,
            zero_length_elem_indices,
            two_node_link_elem_indices,
            ndf,
            ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            elem_dof_offsets,
            elem_free_pool,
            True,
            mats.assembler,
            F_link_scratch,
        )
        swap(mats.assembler.values, mats.k_link_rayleigh)
        link_filtered_values(mats.k_damp, mats.k_tangent, mats.k_link_all, mats.k_link_rayleigh)
        mats.use_k_damp = True

    # C = alphaM * M_rayleigh + (betaK + betaKInit + betaKComm) * K_damping + C_zl,
    # formed slot-wise by TransientSparseMatrices.damping_value.
    mats.alpha_m = rayleigh_alpha_m
    mats.beta_k = beta_sum
    mats.has_c_zero_length = has_linear_material_damping
    mats.has_effective_damping = True
    if has_linear_material_damping:
        zero_values(mats.c_zero_length, mats.nnz())
        swap(mats.assembler.values, mats.c_zero_length)
        assemble_zero_length_damping_sparse(
            typed_nodes,
            typed_elements,
            typed_materials_by_id,
            ndf,
            ndm,
            elem_dof_offsets,
            elem_free_pool,
            k_flat_scratch,
            mats.assembler,
        )
        swap(mats.assembler.values, mats.c_zero_length)

    var backend = LinearSolverBackend()
    initialize_structure(backend, analysis, free_count)
    initialize_symbolic_from_pattern(backend, mats.pattern)
    if has_zero_length_dampers:
        zero_values(mats.k_zero_length_damp, mats.nnz())
    var F_zero_length_damp_committed_f: List[Float64] = []
    F_zero_length_damp_committed_f.resize(free_count, 0.0)
    if not has_zero_length_dampers:
        if do_profile:
            var t_fac_start = Int(perf_counter_ns())
            var fac_start_us = (t_fac_start - t0) // 1000
            _append_event(events, events_need_comma, "O", frame_factorize, fac_start_us)
        mats.load_effective(backend, a0, a1, False)
        factorize_loaded(backend, runtime_metrics)
        if do_profile:
            var t_fac_end = Int(perf_counter_ns())
            var fac_end_us = (t_fac_end - t0) // 1000
            _append_event(events, events_need_comma, "C", frame_factorize, fac_end_us)

    ref v = transient_state.velocity
    ref a = transient_state.acceleration
    var u_f: List[Float64] = []
    u_f.resize(free_count, 0.0)
    var v_f: List[Float64] = []
    v_f.resize(free_count, 0.0)
    var a_f: List[Float64] = []
    a_f.resize(free_count, 0.0)
    for i in range(free_count):
        u_f[i] = u[free[i]]
        v_f[i] = v[free[i]]
        a_f[i] = a[free[i]]
    set_uniform_excitation_initial_velocity(uniform_excitations, free, ndf, v_f)

    var F_ext_step: List[Float64] = []
    F_ext_step.resize(total_dofs, 0.0)
    var F_solve_step: List[Float64] = []
    F_solve_step.resize(total_dofs, 0.0)
    var v_predict: List[Float64] = []
    v_predict.resize(free_count, 0.0)
    var a_predict: List[Float64] = []
    a_predict.resize(free_count, 0.0)
    var lu_rhs: List[Float64] = []
    lu_rhs.resize(free_count, 0.0)
    var delta_u_f: List[Float64] = []
    delta_u_f.resize(free_count, 0.0)
    var recorder_plan = TransientRecorderPlan(recorders, transient_state)
    var record_reactions = _has_recorder_type(recorders, RecorderTypeTag.NodeReaction)
    var record_any_element_force = _has_recorder_type(
        recorders, RecorderTypeTag.ElementForce
    ) or _has_recorder_type(recorders, RecorderTypeTag.EnvelopeElementForce)
    var elem_count = len(typed_elements)
    var elem_force_cached: List[Bool] = []
    var elem_force_values: List[List[Float64]] = []
    if record_any_element_force:
        elem_force_cached.resize(elem_count, False)
        for _ in range(elem_count):
            var empty_force: List[Float64] = []
            elem_force_values.append(empty_force^)
    var envelope_files: List[String] = []
    var envelope_min: List[List[Float64]] = []
    var envelope_max: List[List[Float64]] = []
    var envelope_abs: List[List[Float64]] = []

    mats.freeze_damping()
    var pairs_share_columns = _newmark_row_pairs_share_columns(mats.pattern)
    var t = analysis.start_time
    var F_zero_length_damp_committed = List[Float64]()
    var mpc_force_work = List[Float64]()
    var step_limit = steps
    var step = 0
    while step < step_limit:
        if do_profile:
            var t_step_start = Int(perf_counter_ns())
            var step_start_us = (t_step_start - t0) // 1000
            _append_event(events, events_need_comma, "O", frame_transient_step, step_start_us)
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
            )
            _enforce_mpc_values(
                a,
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
        t += dt
        if pattern_type_tag == PatternTypeTag.UniformExcitation:
            copy_float64_contiguous(F_ext_step, F_const, len(F_ext_step))
            if do_profile:
                var t_reset_start = Int(perf_counter_ns())
                _append_event(
                    events,
                    events_need_comma,
                    "O",
                    PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                    (t_reset_start - t0) // 1000,
                )
            if do_profile:
                var t_reset_end = Int(perf_counter_ns())
                _append_event(
                    events,
                    events_need_comma,
                    "C",
                    PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                    (t_reset_end - t0) // 1000,
                )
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
                excitation_mass,
                ndf,
                has_transformation_mpc,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                F_ext_step,
                shell_cache.frame_masses,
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
                if do_profile:
                    var t_reset_start = Int(perf_counter_ns())
                    _append_event(
                        events,
                        events_need_comma,
                        "O",
                        PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                        (t_reset_start - t0) // 1000,
                    )
                if has_element_loads:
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
            else:
                _update_active_nodal_load[True](F_const, F_pattern, 1.0, F_ext_step)
                if do_profile:
                    var t_reset_start = Int(perf_counter_ns())
                    _append_event(
                        events,
                        events_need_comma,
                        "O",
                        PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                        (t_reset_start - t0) // 1000,
                    )
                if do_profile:
                    var t_reset_end = Int(perf_counter_ns())
                    _append_event(
                        events,
                        events_need_comma,
                        "C",
                        PROFILE_FRAME_UNIAXIAL_COPY_RESET,
                        (t_reset_end - t0) // 1000,
                    )
        _build_solver_load_vector_with_element_loads(
            typed_nodes,
            typed_elements,
            typed_sections_by_id,
            elem_dof_offsets,
            elem_dof_pool,
            active_element_load_state.element_loads,
            active_element_load_state.elem_load_offsets,
            active_element_load_state.elem_load_pool,
            F_ext_step,
            F_solve_step,
        )
        _build_newmark_residual(
            free,
            u_f,
            v_f,
            a_f,
            F_solve_step,
            mats,
            pairs_share_columns,
            beta,
            gamma,
            dt,
            v_predict,
            a_predict,
            lu_rhs,
        )
        if has_zero_length_dampers:
            F_zero_length_damp_committed.resize(total_dofs, 0.0)
            swap(mats.assembler.values, mats.k_zero_length_damp)
            assemble_zero_length_damping_secstif_sparse(
                typed_nodes,
                typed_elements,
                dampings,
                time_series,
                time_series_values,
                time_series_times,
                ndf,
                ndm,
                t,
                dt,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                elem_dof_offsets,
                elem_free_pool,
                False,
                True,
                k_flat_scratch,
                mats.assembler,
                F_zero_length_damp_committed,
            )
            swap(mats.assembler.values, mats.k_zero_length_damp)
            if has_transformation_mpc:
                _collapse_vector_by_mpc_reusing(
                    F_zero_length_damp_committed,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                    mpc_force_work,
                )
            for i in range(free_count):
                F_zero_length_damp_committed_f[i] = F_zero_length_damp_committed[free[i]]
            if do_profile:
                var t_fac_start = Int(perf_counter_ns())
                var fac_start_us = (t_fac_start - t0) // 1000
                _append_event(events, events_need_comma, "O", frame_factorize, fac_start_us)
            mats.load_effective(backend, a0, a1, True)
            factorize_loaded(backend, runtime_metrics)
            if do_profile:
                var t_fac_end = Int(perf_counter_ns())
                var fac_end_us = (t_fac_end - t0) // 1000
                _append_event(events, events_need_comma, "C", frame_factorize, fac_end_us)
        if has_zero_length_dampers:
            for i in range(free_count):
                # The affine damper force is K_d * u - F_d,committed.
                var damp_force = 0.0
                for slot in range(mats.pattern.row_start[i], mats.pattern.row_start[i + 1]):
                    damp_force += mats.k_zero_length_damp[slot] * u_f[mats.pattern.col_index[slot]]
                lu_rhs[i] += F_zero_length_damp_committed_f[i] - damp_force
        if do_profile:
            var t_solve_start = Int(perf_counter_ns())
            var solve_start_us = (t_solve_start - t0) // 1000
            _append_event(events, events_need_comma, "O", frame_solve_linear, solve_start_us)
        solve(backend, lu_rhs, delta_u_f)
        if do_profile:
            var t_solve_end = Int(perf_counter_ns())
            var solve_end_us = (t_solve_end - t0) // 1000
            _append_event(events, events_need_comma, "C", frame_solve_linear, solve_end_us)
        for i in range(free_count):
            u_f[i] += delta_u_f[i]
            v_f[i] = v_predict[i] + a1 * delta_u_f[i]
            a_f[i] = a_predict[i] + a0 * delta_u_f[i]
        var need_full_state = (
            has_transformation_mpc
            or record_reactions
            or len(recorders) > 0
            or step == step_limit - 1
        )
        if need_full_state:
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
            )
            _enforce_mpc_values(
                a,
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

        var F_int_reaction: List[Float64] = []
        if do_profile:
            var t_rec_start = Int(perf_counter_ns())
            var rec_start_us = (t_rec_start - t0) // 1000
            _append_event(events, events_need_comma, "O", frame_recorders, rec_start_us)
        if record_reactions:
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
            )
        elif has_zero_length_dampers:
            _ = assemble_internal_forces_typed_soa(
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
            )
        if record_any_element_force:
            for i in range(elem_count):
                elem_force_cached[i] = False

        for slot in range(len(recorder_plan.indices) if recorder_plan.begin_step(t) else 0):
            var r = recorder_plan.indices[slot]
            ref rec = recorders[r]
            if not recorder_plan.should_sample(transient_state, rec.delta_t, r, t):
                continue
            if rec.type_tag == RecorderTypeTag.ElementMaterialStressStrain:
                _append_material_recorder_rows(
                    transient_output_files,
                    transient_output_buffers,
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
                    transient_output_files, transient_output_buffers, rec.output, [t]
                )
                continue
            if (
                rec.type_tag == RecorderTypeTag.NodeDisplacement
                or rec.type_tag == RecorderTypeTag.NodeVelocity
                or rec.type_tag == RecorderTypeTag.NodeAcceleration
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
                        var dof_index = node_dof_index(i, dof, ndf)
                        var value = u[dof_index]
                        if rec.type_tag == RecorderTypeTag.NodeVelocity:
                            value = v[dof_index]
                        if (
                            rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration
                            or rec.type_tag == RecorderTypeTag.NodeAcceleration
                        ):
                            value = a[node_dof_index(i, dof, ndf)]
                            if rec.time_series_tag >= 0:
                                var ts_index = find_time_series_input(
                                    time_series, rec.time_series_tag
                                )
                                if ts_index < 0:
                                    abort("recorder time series not found")
                                value += eval_time_series_input(
                                    time_series[ts_index],
                                    t,
                                    time_series_values,
                                    time_series_times,
                                )
                        values[j] = value
                    var filename = rec.output + "_node" + String(node_id) + ".out"
                    if (
                        rec.type_tag != RecorderTypeTag.EnvelopeNodeDisplacement
                        and rec.type_tag != RecorderTypeTag.EnvelopeNodeAcceleration
                    ):
                        _append_recorder_row(
                            transient_output_files,
                            transient_output_buffers,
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
                    var elem_index = elem_id_to_index[elem_id]
                    var values = _solid_response_for_recorder(
                        elem_index,
                        typed_elements[elem_index],
                        rec,
                        elem_dof_offsets[elem_index],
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
                        transient_output_files,
                        transient_output_buffers,
                        rec.output + "_ele" + String(elem_id) + ".out",
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.ElementForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    if not elem_force_cached[elem_index]:
                        var elem = typed_elements[elem_index].copy()
                        elem_force_values[elem_index] = _element_force_global_for_recorder(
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
                            velocity=v,
                        )
                        elem_force_cached[elem_index] = True
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _append_recorder_row(
                        transient_output_files,
                        transient_output_buffers,
                        filename,
                        elem_force_values[elem_index],
                    )
            elif rec.type_tag == RecorderTypeTag.ElementLocalForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var values = _element_local_force_for_recorder(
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
                        velocity=v,
                    )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _append_recorder_row(
                        transient_output_files,
                        transient_output_buffers,
                        filename,
                        values,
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
                        velocity=v,
                    )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _append_recorder_row(
                        transient_output_files,
                        transient_output_buffers,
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
                        transient_output_files,
                        transient_output_buffers,
                        filename,
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.NodeReaction:
                if not record_reactions:
                    abort("internal error: reaction recorder flag mismatch")
                for nidx in range(rec.node_count):
                    var node_id = recorder_nodes_pool[rec.node_offset + nidx]
                    var i = id_to_index[node_id]
                    var values: List[Float64] = []
                    values.resize(rec.dof_count, 0.0)
                    for j in range(rec.dof_count):
                        var dof = recorder_dofs_pool[rec.dof_offset + j]
                        require_dof_in_range(dof, ndf, "recorder")
                        var idx = node_dof_index(i, dof, ndf)
                        values[j] = F_int_reaction[idx] - F_ext_step[idx]
                    var filename = rec.output + "_node" + String(node_id) + ".out"
                    _append_recorder_row(
                        transient_output_files, transient_output_buffers, filename, values
                    )
            elif rec.type_tag == RecorderTypeTag.Drift:
                var i_node = rec.i_node
                var j_node = rec.j_node
                var value = _drift_value(rec, typed_nodes, id_to_index, ndf, u)
                var filename = rec.output + "_i" + String(i_node) + "_j" + String(j_node) + ".out"
                _append_recorder_row(
                    transient_output_files,
                    transient_output_buffers,
                    filename,
                    [value],
                )
            elif rec.type_tag == RecorderTypeTag.EnvelopeElementForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    if not elem_force_cached[elem_index]:
                        var elem = typed_elements[elem_index].copy()
                        elem_force_values[elem_index] = _element_force_global_for_recorder(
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
                            velocity=v,
                        )
                        elem_force_cached[elem_index] = True
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _update_envelope(
                        filename,
                        elem_force_values[elem_index],
                        envelope_files,
                        envelope_min,
                        envelope_max,
                        envelope_abs,
                    )
            elif rec.type_tag == RecorderTypeTag.EnvelopeElementLocalForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var values = _element_local_force_for_recorder(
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
                        velocity=v,
                    )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    _update_envelope(
                        filename,
                        values,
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
                        var values = _section_response_for_recorder(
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
                            transient_output_files,
                            transient_output_buffers,
                            filename,
                            values,
                        )
            elif rec.type_tag != RecorderTypeTag.ModalEigen:
                abort("unsupported recorder type")
        if do_profile:
            var t_rec_end = Int(perf_counter_ns())
            var rec_end_us = (t_rec_end - t0) // 1000
            _append_event(events, events_need_comma, "C", frame_recorders, rec_end_us)
            _append_event(events, events_need_comma, "C", frame_transient_step, rec_end_us)
        if has_zero_length_dampers:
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
            uniaxial_commit_all(uniaxial_states)
            shell_cache.commit()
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
        step += 1
        if session.enabled and step == step_limit:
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
                uniaxial_states,
                force_basic_q,
                fiber_section_defs,
                fiber_section3d_defs,
                shell_cache,
                force_beam_column3d_scratch,
                transient_output_files,
                transient_output_buffers,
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
        transient_output_files,
        transient_output_buffers,
    )
