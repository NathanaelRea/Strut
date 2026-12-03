from solver.assembly.context import AssemblyScratch
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel
from solver.assembly.frame_mass import clear_frame_excitation
from std.collections import List
from elements import (
    ForceBeamColumn2dScratch,
    reset_force_beam_column2d_scratch,
)
from solver.assembly.frame3d_scratch import (
    Frame3dAssemblyScratch,
    reset_frame3d_assembly_scratch,
)
from solver.run_case.input_types import ElementLoadInput
from std.time import perf_counter_ns

from solver.assembly import (
    assemble_global_stiffness_banded_frame2d_soa,
    assemble_global_stiffness_and_internal_native_soa,
    assemble_global_stiffness_and_internal,
    assemble_global_stiffness_and_internal_soa,
)
from solver.banded import banded_gaussian_elimination, estimate_bandwidth_typed
from solver.profile import (
    AnalysisProfile,
    PROFILE_FRAME_ASSEMBLE_STIFFNESS,
    PROFILE_FRAME_KFF_EXTRACT,
    PROFILE_FRAME_SOLVE_LINEAR,
    PROFILE_FRAME_UNIAXIAL_COPY_RESET,
    _append_event,
)
from solver.run_case.input_types import AnalysisInput
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    clear,
    factorize_loaded,
    factorize_from_full_matrix,
    initialize_structure,
    initialize_symbolic_from_element_free_map,
    solve,
)
from solver.run_case.helpers import (
    _collapse_matrix_by_mpc,
    _collapse_vector_by_mpc,
    _enforce_mpc_values,
)
from solver.run_case.load_state import (
    build_active_element_load_state,
    build_active_nodal_load,
)
from solver.time_series import eval_time_series_input
from tag_types import AnalysisSystemTag, ElementTypeTag


def run_static_linear(
    model: AnalysisModel,
    mut domain: AnalysisDomain,
    mut profile: AnalysisProfile,
    const_element_loads: List[ElementLoadInput],
    pattern_element_loads: List[ElementLoadInput],
    F_const: List[Float64],
    F_pattern: List[Float64],
    analysis: AnalysisInput,
    ts_index: Int,
) raises:
    ref typed_elements = model.assembly.typed_elements
    ref elem_dof_offsets = model.assembly.elem_dof_offsets
    ref elem_dof_pool = model.assembly.elem_dof_pool
    ref elem_free_offsets = model.elem_free_offsets
    ref elem_free_pool = model.elem_free_pool
    ref frame2d_elem_indices = model.assembly.frame2d_elem_indices
    ref quad_elem_indices = model.assembly.quad_elem_indices
    ref elem_id_to_index = model.assembly.elem_id_to_index
    var ndf = model.assembly.ndf
    var ndm = model.assembly.ndm
    ref u = domain.u
    ref shell_cache = domain.assembly.shell_cache
    ref free_index = model.free_index
    ref free = model.free
    ref time_series = model.time_series
    ref time_series_values = model.time_series_values
    ref time_series_times = model.time_series_times
    var do_profile = profile.enabled
    var t0 = profile.t0
    ref events = profile.events
    ref events_need_comma = profile.events_need_comma
    var frame_assemble_stiffness = PROFILE_FRAME_ASSEMBLE_STIFFNESS
    var frame_kff_extract = PROFILE_FRAME_KFF_EXTRACT
    var frame_solve_linear = PROFILE_FRAME_SOLVE_LINEAR
    var total_dofs = model.total_dofs
    var has_transformation_mpc = model.has_transformation_mpc
    ref mpc_slave_dof = model.mpc_slave_dof
    ref mpc_row_offsets = model.mpc_row_offsets
    ref mpc_dof_pool = model.mpc_dof_pool
    ref mpc_coeff_pool = model.mpc_coeff_pool
    ref constrained = model.constrained
    ref runtime_metrics = profile.metrics
    clear_frame_excitation(shell_cache.frame_masses)
    var free_count = len(free)
    var assembly_scratch = AssemblyScratch()
    var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
    var force_beam_column3d_scratch = Frame3dAssemblyScratch()
    var asm_free_map6: List[Int] = []
    var asm_f_dummy: List[Float64] = []
    var load_scale = 1.0
    if ts_index >= 0:
        load_scale = eval_time_series_input(
            time_series[ts_index], 1.0, time_series_values, time_series_times
        )
    var F_active = build_active_nodal_load(F_const, F_pattern, load_scale)
    var active_element_load_state = build_active_element_load_state(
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
    if do_profile:
        var t_asm_start = Int(perf_counter_ns())
        var asm_start_us = (t_asm_start - t0) // 1000
        _append_event(events, events_need_comma, "O", frame_assemble_stiffness, asm_start_us)
    var bw = 0
    var use_typed_banded = False
    var K_ff_banded: List[List[Float64]] = []
    var K: List[List[Float64]] = []
    var use_native_backend_assembly = not has_transformation_mpc and (
        analysis.system_tag == AnalysisSystemTag.FullGeneral
        or analysis.system_tag == AnalysisSystemTag.Diagonal
        or analysis.system_tag == AnalysisSystemTag.BandGeneral
        or analysis.system_tag == AnalysisSystemTag.BandSPD
        or analysis.system_tag == AnalysisSystemTag.ProfileSPD
        or analysis.system_tag == AnalysisSystemTag.SuperLU
        or analysis.system_tag == AnalysisSystemTag.UmfPack
        or analysis.system_tag == AnalysisSystemTag.SparseSYM
    )
    var backend = LinearSolverBackend()
    var use_native_backend_solver = False
    var F_int_dummy: List[Float64] = []
    F_int_dummy.resize(total_dofs, 0.0)
    var use_bandgeneral_banded = (
        analysis.system_tag == AnalysisSystemTag.BandGeneral
        and not has_transformation_mpc
        and len(model.assembly.lagrange_groups) == 0
    )
    if use_bandgeneral_banded:
        bw = estimate_bandwidth_typed(elem_dof_offsets, elem_dof_pool, free_index)
        if bw > free_count - 1:
            bw = free_count - 1
        if runtime_metrics.enabled:
            runtime_metrics.active_bandwidth = bw * 2 + 1
            runtime_metrics.active_nnz = 0
            runtime_metrics.active_profile_size = 0
        use_typed_banded = True
        for e in range(len(typed_elements)):
            var elem_type = typed_elements[e].type_tag
            if (
                elem_type != ElementTypeTag.ElasticBeamColumn2d
                and elem_type != ElementTypeTag.ForceBeamColumn2d
                and elem_type != ElementTypeTag.DispBeamColumn2d
            ):
                use_typed_banded = False
                break
        if use_typed_banded:
            if len(active_element_load_state.element_loads) > 0:
                use_typed_banded = False
        if use_typed_banded:
            K_ff_banded = assemble_global_stiffness_banded_frame2d_soa(
                model.assembly,
                domain.assembly,
                active_element_load_state,
                1.0,
                u,
                free_count,
                bw,
                elem_free_offsets,
                elem_free_pool,
                asm_free_map6,
                assembly_scratch.u_elem6,
                asm_f_dummy,
            )
    if use_bandgeneral_banded and use_typed_banded:
        use_native_backend_assembly = False
    if use_native_backend_assembly:
        initialize_structure(backend, analysis, free_count)
        initialize_symbolic_from_element_free_map(backend, elem_free_offsets, elem_free_pool)
        assemble_global_stiffness_and_internal_native_soa(
            model.assembly,
            domain.assembly,
            profile,
            active_element_load_state,
            elem_free_offsets,
            elem_free_pool,
            frame2d_elem_indices,
            quad_elem_indices,
            1.0,
            u,
            force_beam_column2d_scratch,
            force_beam_column3d_scratch,
            assembly_scratch,
            backend,
            F_int_dummy,
        )
        use_native_backend_solver = True
    elif not (use_bandgeneral_banded and use_typed_banded):
        for _ in range(total_dofs):
            var row: List[Float64] = []
            row.resize(total_dofs, 0.0)
            K.append(row^)
        if len(model.assembly.generic_copies) != 0:
            assemble_global_stiffness_and_internal(
                model.assembly,
                domain.assembly,
                active_element_load_state,
                1.0,
                u,
                K,
                F_int_dummy,
            )
        else:
            assemble_global_stiffness_and_internal_soa(
                model.assembly,
                domain.assembly,
                profile,
                active_element_load_state,
                frame2d_elem_indices,
                quad_elem_indices,
                1.0,
                u,
                force_beam_column2d_scratch,
                force_beam_column3d_scratch,
                assembly_scratch,
                K,
                F_int_dummy,
            )
        if has_transformation_mpc:
            K = _collapse_matrix_by_mpc(K, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool)
            F_int_dummy = _collapse_vector_by_mpc(
                F_int_dummy, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
            )
    if do_profile:
        var t_asm_end = Int(perf_counter_ns())
        var asm_end_us = (t_asm_end - t0) // 1000
        _append_event(events, events_need_comma, "C", frame_assemble_stiffness, asm_end_us)
    var F_f: List[Float64] = []
    F_f.resize(free_count, 0.0)
    if do_profile:
        var t_kff_start = Int(perf_counter_ns())
        var kff_start_us = (t_kff_start - t0) // 1000
        _append_event(events, events_need_comma, "O", frame_kff_extract, kff_start_us)
    if use_native_backend_solver or not (use_bandgeneral_banded and use_typed_banded):
        for i in range(free_count):
            var row_i = free[i]
            F_f[i] = F_active[row_i] - F_int_dummy[row_i]
    else:
        for i in range(free_count):
            F_f[i] = F_active[free[i]]
    if do_profile:
        var t_kff_end = Int(perf_counter_ns())
        var kff_end_us = (t_kff_end - t0) // 1000
        _append_event(events, events_need_comma, "C", frame_kff_extract, kff_end_us)
    if do_profile:
        var t_solve_lin_start = Int(perf_counter_ns())
        var solve_lin_start_us = (t_solve_lin_start - t0) // 1000
        _append_event(events, events_need_comma, "O", frame_solve_linear, solve_lin_start_us)
    var u_f: List[Float64] = []
    if use_bandgeneral_banded and use_typed_banded:
        if runtime_metrics.enabled:
            runtime_metrics.tangent_factorizations += 1
        u_f = banded_gaussian_elimination(K_ff_banded, bw, F_f)
    elif use_native_backend_solver:
        factorize_loaded(backend, runtime_metrics)
        solve(backend, F_f, u_f)
        clear(backend)
    else:
        initialize_structure(backend, analysis, free_count)
        initialize_symbolic_from_element_free_map(backend, elem_free_offsets, elem_free_pool)
        factorize_from_full_matrix(backend, K, free, runtime_metrics)
        solve(backend, F_f, u_f)
        clear(backend)
    if do_profile:
        var t_solve_lin_end = Int(perf_counter_ns())
        var solve_lin_end_us = (t_solve_lin_end - t0) // 1000
        _append_event(events, events_need_comma, "C", frame_solve_linear, solve_lin_end_us)
    for i in range(free_count):
        u[free[i]] = u_f[i]
    if has_transformation_mpc:
        _enforce_mpc_values(
            u,
            constrained,
            mpc_slave_dof,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
        )
