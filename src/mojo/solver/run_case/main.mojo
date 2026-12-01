from elements.asd_absorbing_boundary import BoundaryVector
from solver.assembly.frame3d_scratch import Frame3dAssemblyScratch
from solver.run_case.analysis.transient_state import TransientState
from std.collections import List
from std.os import abort, getenv
from std.pathlib import Path
from std.time import perf_counter_ns

from solver.assembly import assemble_internal_forces_typed_soa
from solver.dof import node_dof_index, require_dof_in_range
from strut_gpu import require_gpu_backend
from solver.profile import (
    PROFILE_FRAME_ASSEMBLE,
    PROFILE_FRAME_ASSEMBLE_FIBER,
    PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
    PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
    PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
    PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
    PROFILE_FRAME_ASSEMBLE_STIFFNESS,
    PROFILE_FRAME_ASSEMBLE_UNIAXIAL,
    PROFILE_FRAME_CASE_LOAD_PARSE,
    PROFILE_FRAME_CONSTRAINTS,
    PROFILE_FRAME_FACTORIZE,
    PROFILE_FRAME_KFF_EXTRACT,
    PROFILE_FRAME_MODEL_BUILD_DOF_MAP,
    PROFILE_FRAME_NONLINEAR_ITER,
    PROFILE_FRAME_NONLINEAR_STEP,
    PROFILE_FRAME_OUTPUT,
    PROFILE_FRAME_RECORDERS,
    PROFILE_FRAME_SOLVE,
    PROFILE_FRAME_SOLVE_LINEAR,
    PROFILE_FRAME_SOLVE_NONLINEAR,
    PROFILE_FRAME_TIME_SERIES_EVAL,
    PROFILE_FRAME_TOTAL,
    PROFILE_FRAME_TRANSIENT_STEP,
    PROFILE_FRAME_UNIAXIAL_COMMIT_ALL,
    PROFILE_FRAME_UNIAXIAL_COPY_RESET,
    PROFILE_FRAME_UNIAXIAL_REVERT_ALL,
    PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
    RuntimeProfileMetrics,
    _append_event,
    _append_frame,
    _profile_metrics_element_type_name,
    _profile_enabled,
    _write_speedscope,
)

from solver.run_case.analysis.static_linear import run_static_linear
from solver.run_case.analysis.static_nonlinear import (
    run_static_nonlinear_displacement_control,
    run_static_nonlinear_load_control,
)
from solver.run_case.analysis.transient_linear import run_transient_linear
from solver.run_case.analysis.transient_nonlinear import run_transient_nonlinear
from solver.run_case.analysis.wall3d_rayleigh import capture_wall3d_committed_rayleigh
from solver.run_case.analysis.modal_eigen import run_modal_eigen
from solver.run_case.input_types import (
    is_arc_length_integrator,
    AnalysisInput,
    uses_default_newmark,
    CaseInput,
    ElementLoadInput,
    ElementInput,
    NodalLoadInput,
    PrescribedPressureInput,
    NodeInput,
    RecorderInput,
    StageInput,
    _json_get_string,
    parse_case_input_native_from_source,
)
from solver.run_case.helpers import (
    _append_output,
    _collapse_load_keeping_restrained,
    _drift_value,
    _element_basic_force_for_recorder,
    _element_force_global_for_recorder,
    _element_local_force_for_recorder,
    _element_deformation_for_recorder,
    _enforce_mpc_values,
    _format_values_line,
    _has_recorder_type,
    _solid_response_for_recorder,
    _section_response_for_recorder,
    _write_run_progress,
    _write_run_progress_throttled,
    _update_envelope,
)
from strut_io import CaseSourceInfo, make_output_dir, output_file_path
from json_native import JsonDocument
from solver.run_case.load_state import (
    ActiveElementLoadState,
    PlainPatternLoads,
    add_plain_pattern_nodal_loads,
    add_uniform_excitation_load,
    append_plain_pattern_element_loads,
    append_scaled_element_loads,
    build_active_element_load_state,
    build_active_nodal_load,
)
from materials.uniaxial.core import CoupledForceHistory, UniMaterialState
from solver.run_case.loader import (
    _remap_compact_index_or_abort,
    load_case_state_from_input,
    remap_fiber_recorder_materials,
    resolve_uniform_excitations,
)
from solver.run_case.precheck import precheck_case_input_native
from solver.run_case.quad_stage_domain import QuadStageDomain
from solver.run_case.session import (
    SessionProtocol,
    SessionProgress,
)
from solver.time_series import TimeSeriesInput, eval_time_series_input, find_time_series_input
from tag_types import (
    ConstraintHandlerTag,
    AnalysisTypeTag,
    AnalysisSystemTag,
    ElementTypeTag,
    IntegratorTypeTag,
    PatternTypeTag,
    RecorderTypeTag,
)


def _write_output_chunk_files(out_dir: Path, filenames: List[String], buffers: List[String]) raises:
    for i in range(len(filenames)):
        output_file_path(out_dir, filenames[i]).write_text(buffers[i])


def _build_penalty_sp(
    fixed_dofs: List[Int],
    constraints: List[NodalLoadInput],
    id_to_index: List[Int],
    nodes: List[NodeInput],
    ndf: Int,
) -> Tuple[List[Int], List[Float64]]:
    var dofs = fixed_dofs.copy()
    var values: List[Float64] = []
    for sp in constraints:
        if sp.node < 0 or sp.node >= len(id_to_index) or id_to_index[sp.node] < 0:
            abort("sp constraint node not found")
        var node = id_to_index[sp.node]
        require_dof_in_range(sp.dof, nodes[node].ndf, "sp constraint")
        dofs.append(node_dof_index(node, sp.dof, ndf))
        values.append(sp.value)
    return Tuple(dofs^, values^)


def _build_stage_nodal_force_vector(
    loads: List[NodalLoadInput],
    id_to_index: List[Int],
    ndf: Int,
    total_dofs: Int,
    has_transformation_mpc: Bool,
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    mpc_coeff_pool: List[Float64],
) raises -> List[Float64]:
    var F_stage: List[Float64] = []
    F_stage.resize(total_dofs, 0.0)
    for i in range(len(loads)):
        var load = loads[i]
        var node_id = load.node
        if node_id >= len(id_to_index) or id_to_index[node_id] < 0:
            abort("load node not found")
        var dof = load.dof
        require_dof_in_range(dof, ndf, "load")
        var idx = node_dof_index(id_to_index[node_id], dof, ndf)
        F_stage[idx] += load.value
    if has_transformation_mpc:
        return _collapse_load_keeping_restrained(
            F_stage, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
        )
    return F_stage^


def _zero_nodal_force_vector(total_dofs: Int) -> List[Float64]:
    var F_stage: List[Float64] = []
    F_stage.resize(total_dofs, 0.0)
    return F_stage^


def _append_stage_time_series(
    stage: StageInput,
    mut time_series: List[TimeSeriesInput],
    mut time_series_values: List[Float64],
    mut time_series_times: List[Float64],
) raises:
    var values_offset = len(time_series_values)
    var time_offset = len(time_series_times)
    for i in range(len(stage.time_series_values)):
        time_series_values.append(stage.time_series_values[i])
    for i in range(len(stage.time_series_times)):
        time_series_times.append(stage.time_series_times[i])

    for i in range(len(stage.time_series)):
        var ts = stage.time_series[i]
        if find_time_series_input(time_series, ts.tag) >= 0:
            abort("duplicate time_series tag in staged analysis")
        ts.values_offset += values_offset
        ts.time_offset += time_offset
        time_series.append(ts)


def run_case_input(
    var input: CaseInput,
    output_path: String,
    profile_path: String,
    case_load_us: Int,
    mut step_result: SessionProgress,
    source_info: CaseSourceInfo,
    backend: String = "",
    explain_backend: Bool = False,
    modal_query: Optional[Pointer[List[Float64], MutUntrackedOrigin]] = None,
) raises:
    var session = step_result.enabled
    var out_dir = Path(output_path)
    if not session and not modal_query:
        make_output_dir(output_path)
    var progress_path = output_path + "/run_progress.json"
    var replay = getenv("STRUT_TCL_REPLAY")
    if replay == "1" or session or modal_query:
        progress_path = ""
    var replay_time = 0.0
    var t_start = Int(perf_counter_ns())
    var safe_case_load_us = case_load_us
    if safe_case_load_us < 0:
        safe_case_load_us = 0
    var t0 = t_start - safe_case_load_us * 1000
    var do_profile = _profile_enabled(profile_path)
    var runtime_metrics = RuntimeProfileMetrics()
    runtime_metrics.enabled = do_profile
    _write_run_progress(progress_path, "loading", "case", 0, 0, 0, 0)
    var progress_last_ns = Int(perf_counter_ns())
    if replay != "" and replay != "1":
        # The `progress` and `hs-window` replays read the failed step back.
        progress_last_ns = -1

    var frame_total = PROFILE_FRAME_TOTAL
    var frame_assemble = PROFILE_FRAME_ASSEMBLE
    var frame_solve = PROFILE_FRAME_SOLVE
    var frame_output = PROFILE_FRAME_OUTPUT
    var frame_assemble_stiffness = PROFILE_FRAME_ASSEMBLE_STIFFNESS
    var frame_kff_extract = PROFILE_FRAME_KFF_EXTRACT
    var frame_solve_linear = PROFILE_FRAME_SOLVE_LINEAR
    var frame_solve_nonlinear = PROFILE_FRAME_SOLVE_NONLINEAR
    var frame_nonlinear_step = PROFILE_FRAME_NONLINEAR_STEP
    var frame_nonlinear_iter = PROFILE_FRAME_NONLINEAR_ITER
    var frame_time_series_eval = PROFILE_FRAME_TIME_SERIES_EVAL
    var frame_constraints = PROFILE_FRAME_CONSTRAINTS
    var frame_recorders = PROFILE_FRAME_RECORDERS
    var frame_factorize = PROFILE_FRAME_FACTORIZE
    var frame_transient_step = PROFILE_FRAME_TRANSIENT_STEP
    var frame_case_load_parse = PROFILE_FRAME_CASE_LOAD_PARSE
    var frame_model_build_dof_map = PROFILE_FRAME_MODEL_BUILD_DOF_MAP
    var frame_assemble_uniaxial = PROFILE_FRAME_ASSEMBLE_UNIAXIAL
    var frame_assemble_fiber = PROFILE_FRAME_ASSEMBLE_FIBER
    var frame_uniaxial_revert_all = PROFILE_FRAME_UNIAXIAL_REVERT_ALL
    var frame_uniaxial_commit_all = PROFILE_FRAME_UNIAXIAL_COMMIT_ALL

    var frames = String()
    var events = String()
    var frames_need_comma = False
    var events_need_comma = False
    if do_profile:
        _append_frame(frames, frames_need_comma, "total")
        _append_frame(frames, frames_need_comma, "assemble")
        _append_frame(frames, frames_need_comma, "solve")
        _append_frame(frames, frames_need_comma, "output")
        _append_frame(frames, frames_need_comma, "assemble_stiffness")
        _append_frame(frames, frames_need_comma, "kff_extract")
        _append_frame(frames, frames_need_comma, "solve_linear")
        _append_frame(frames, frames_need_comma, "solve_nonlinear")
        _append_frame(frames, frames_need_comma, "nonlinear_step")
        _append_frame(frames, frames_need_comma, "nonlinear_iter")
        _append_frame(frames, frames_need_comma, "time_series_eval")
        _append_frame(frames, frames_need_comma, "constraints")
        _append_frame(frames, frames_need_comma, "recorders")
        _append_frame(frames, frames_need_comma, "factorize")
        _append_frame(frames, frames_need_comma, "transient_step")
        _append_frame(frames, frames_need_comma, "case_load_parse")
        _append_frame(frames, frames_need_comma, "model_build_dof_map")
        _append_frame(frames, frames_need_comma, "assemble_uniaxial")
        _append_frame(frames, frames_need_comma, "assemble_fiber")
        _append_frame(frames, frames_need_comma, "uniaxial_revert_all")
        _append_frame(frames, frames_need_comma, "uniaxial_commit_all")
        _append_frame(frames, frames_need_comma, "assemble_fiber_geometry")
        _append_frame(frames, frames_need_comma, "assemble_fiber_section_response")
        _append_frame(frames, frames_need_comma, "assemble_fiber_matrix_scatter")
        _append_frame(frames, frames_need_comma, "assemble_fiber_internal_force")
        _append_frame(frames, frames_need_comma, "uniaxial_trial_update")
        _append_frame(frames, frames_need_comma, "uniaxial_copy_reset")
        _append_event(events, events_need_comma, "O", frame_total, 0)
        _append_event(events, events_need_comma, "O", frame_case_load_parse, 0)
        _append_event(events, events_need_comma, "C", frame_case_load_parse, safe_case_load_us)
        _append_event(events, events_need_comma, "O", frame_assemble, safe_case_load_us)
        _append_event(
            events,
            events_need_comma,
            "O",
            frame_model_build_dof_map,
            safe_case_load_us,
        )

    var root_sp_constraints = input.pattern.sp_constraints.copy()
    var state = load_case_state_from_input(input^, progress_path)

    var ndm = state.ndm
    var ndf = state.ndf
    ref typed_nodes = state.typed_nodes
    var node_count = state.node_count
    ref typed_elements = state.typed_elements
    var total_dofs = state.total_dofs
    ref analysis = state.analysis
    ref analysis_type = state.analysis_type
    var analysis_type_tag = state.analysis_type_tag
    var steps = state.steps
    var modal_num_modes = state.modal_num_modes
    var has_transformation_mpc = state.has_transformation_mpc
    var supports_linear_transient_fast_path = state.supports_linear_transient_fast_path
    var has_boundary_dynamics = (
        len(state.shell_cache.asd_boundaries) > 0 or len(state.shell_cache.pml_elements) > 0
    )
    var has_lysmer_triangles = len(state.shell_cache.lysmer_triangles) > 0
    ref time_series = state.time_series
    ref time_series_values = state.time_series_values
    ref time_series_times = state.time_series_times
    ref dampings = state.dampings
    var ts_index = state.ts_index
    ref pattern_type = state.pattern_type
    var pattern_type_tag = state.pattern_type_tag
    ref uniform_excitations = state.uniform_excitations
    var rayleigh_alpha_m = state.rayleigh_alpha_m
    var rayleigh_beta_k = state.rayleigh_beta_k
    var rayleigh_beta_k_init = state.rayleigh_beta_k_init
    var rayleigh_beta_k_comm = state.rayleigh_beta_k_comm
    ref rayleigh = state.rayleigh
    ref nodal_masses = state.nodal_masses
    ref recorder_nodes_pool = state.recorder_nodes_pool
    ref recorder_elements_pool = state.recorder_elements_pool
    ref recorder_dofs_pool = state.recorder_dofs_pool
    ref recorder_modes_pool = state.recorder_modes_pool
    ref recorder_sections_pool = state.recorder_sections_pool
    ref recorders = state.recorders
    ref stages = state.stages

    ref id_to_index = state.id_to_index
    ref typed_sections_by_id = state.typed_sections_by_id
    ref typed_materials_by_id = state.typed_materials_by_id
    ref uniaxial_defs = state.uniaxial_defs
    ref uniaxial_state_defs = state.uniaxial_state_defs
    ref uniaxial_states = state.uniaxial_states
    ref fiber_section_defs = state.fiber_section_defs
    ref fiber_section_cells = state.fiber_section_cells
    ref fiber_section_index_by_id = state.fiber_section_index_by_id
    ref fiber_section3d_defs = state.fiber_section3d_defs
    ref fiber_section3d_cells = state.fiber_section3d_cells
    ref fiber_section3d_index_by_id = state.fiber_section3d_index_by_id
    ref layered_shell_section_defs = state.layered_shell_section_defs
    ref shell_cache = state.shell_cache
    var frame3d_scratch = Frame3dAssemblyScratch()
    ref elem_id_to_index = state.elem_id_to_index
    ref pattern_element_loads = state.element_loads
    ref node_x = state.node_x
    ref node_y = state.node_y
    ref node_z = state.node_z
    ref elem_dof_offsets = state.elem_dof_offsets
    ref elem_dof_pool = state.elem_dof_pool
    ref elem_free_offsets = state.elem_free_offsets
    ref elem_free_pool = state.elem_free_pool
    ref elem_node_offsets = state.elem_node_offsets
    ref elem_node_pool = state.elem_node_pool
    ref elem_primary_material_ids = state.elem_primary_material_ids
    ref elem_type_tags = state.elem_type_tags
    ref elem_geom_tags = state.elem_geom_tags
    ref elem_section_ids = state.elem_section_ids
    ref elem_integration_tags = state.elem_integration_tags
    ref elem_num_int_pts = state.elem_num_int_pts
    ref elem_area = state.elem_area
    ref elem_thickness = state.elem_thickness
    ref frame2d_elem_indices = state.frame2d_elem_indices
    ref frame3d_elem_indices = state.frame3d_elem_indices
    ref truss_elem_indices = state.truss_elem_indices
    ref zero_length_elem_indices = state.zero_length_elem_indices
    ref two_node_link_elem_indices = state.two_node_link_elem_indices
    ref zero_length_section_elem_indices = state.zero_length_section_elem_indices
    ref quad_elem_indices = state.quad_elem_indices
    ref shell_elem_indices = state.shell_elem_indices
    ref elem_uniaxial_offsets = state.elem_uniaxial_offsets
    ref elem_uniaxial_counts = state.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = state.elem_uniaxial_state_ids
    ref force_basic_offsets = state.force_basic_offsets
    ref force_basic_counts = state.force_basic_counts
    ref force_basic_q = state.force_basic_q
    ref F_pattern = state.F_total
    ref constrained = state.constrained
    ref free = state.free
    ref free_index = state.free_index
    ref mpc_row_offsets = state.mpc_row_offsets
    ref mpc_dof_pool = state.mpc_dof_pool
    ref mpc_coeff_pool = state.mpc_coeff_pool
    ref mpc_slave_dof = state.mpc_slave_dof
    ref M_total = state.M_total
    ref M_rayleigh_total = state.M_rayleigh_total
    ref analysis_integrator_targets_pool = state.analysis_integrator_targets_pool
    ref analysis_solver_chain_pool = state.analysis_solver_chain_pool
    var F_const: List[Float64] = []
    F_const.resize(total_dofs, 0.0)
    var const_element_loads: List[ElementLoadInput] = []

    var u: List[Float64] = []
    u.resize(total_dofs, 0.0)
    var transient_state = TransientState(total_dofs, len(recorders))
    var transient_output_files: List[String] = []
    var transient_output_buffers: List[String] = []
    var static_output_files: List[String] = []
    var static_output_buffers: List[String] = []

    var t_solve_start = Int(perf_counter_ns())
    var model_build_dof_map_us = (t_solve_start - t_start) // 1000
    if do_profile:
        var assemble_end = (t_solve_start - t0) // 1000
        _append_event(
            events,
            events_need_comma,
            "C",
            frame_model_build_dof_map,
            assemble_end,
        )
        _append_event(events, events_need_comma, "C", frame_assemble, assemble_end)
        _append_event(events, events_need_comma, "O", frame_solve, assemble_end)

    if session and analysis_type_tag != AnalysisTypeTag.Staged:
        abort("--session requires staged analysis input")
    if analysis_type_tag != AnalysisTypeTag.Staged:
        shell_cache.configure_cpsp_transformation(
            analysis.constraints == "Transformation",
            elem_dof_offsets,
            elem_dof_pool,
            constrained,
            mpc_slave_dof,
        )
    if analysis_type_tag == AnalysisTypeTag.StaticLinear:
        run_static_linear(
            typed_nodes,
            typed_elements,
            node_x,
            node_y,
            node_z,
            elem_dof_offsets,
            elem_dof_pool,
            elem_free_offsets,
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
            const_element_loads,
            pattern_element_loads,
            typed_sections_by_id,
            typed_materials_by_id,
            id_to_index,
            elem_id_to_index,
            node_count,
            ndf,
            ndm,
            u,
            F_const,
            F_pattern,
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
            analysis,
            free_index,
            free,
            ts_index,
            time_series,
            time_series_values,
            time_series_times,
            do_profile,
            t0,
            events,
            events_need_comma,
            frame_assemble_stiffness,
            frame_assemble_uniaxial,
            frame_assemble_fiber,
            frame_kff_extract,
            frame_solve_linear,
            total_dofs,
            has_transformation_mpc,
            mpc_slave_dof,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            constrained,
            runtime_metrics,
        )
    elif analysis_type_tag == AnalysisTypeTag.StaticNonlinear:
        var integrator_type = analysis.integrator_type
        var integrator_tag = analysis.integrator_tag
        if integrator_tag == IntegratorTypeTag.Unknown:
            integrator_type = "LoadControl"
            integrator_tag = IntegratorTypeTag.LoadControl
        if integrator_tag == IntegratorTypeTag.LoadControl:
            var penalty_sp = _build_penalty_sp(
                state.penalty_sp_dofs, root_sp_constraints, id_to_index, typed_nodes, ndf
            )
            _ = run_static_nonlinear_load_control(
                analysis,
                steps,
                ts_index,
                time_series,
                time_series_values,
                time_series_times,
                analysis_solver_chain_pool,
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
                total_dofs,
                F_const,
                F_pattern,
                state.prescribed_dofs,
                state.prescribed_values,
                penalty_sp[0],
                state.penalty_mp_rows,
                penalty_sp[1],
                free,
                free_index,
                recorders,
                recorder_nodes_pool,
                recorder_elements_pool,
                recorder_dofs_pool,
                recorder_sections_pool,
                elem_id_to_index,
                static_output_files,
                static_output_buffers,
                progress_path,
                1,
                1,
                progress_last_ns,
                do_profile,
                t0,
                events,
                events_need_comma,
                frame_assemble_stiffness,
                frame_assemble_uniaxial,
                frame_assemble_fiber,
                frame_kff_extract,
                frame_solve_nonlinear,
                frame_nonlinear_step,
                frame_nonlinear_iter,
                frame_uniaxial_revert_all,
                frame_uniaxial_commit_all,
                has_transformation_mpc,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                constrained,
                frame3d_scratch,
                runtime_metrics,
                step_result,
                transient_state,
                committed_rayleigh=rayleigh_beta_k_comm != 0.0,
            )
        elif (
            integrator_tag == IntegratorTypeTag.DisplacementControl
            or integrator_tag == IntegratorTypeTag.HSConstraint
            or is_arc_length_integrator(integrator_tag)
            or integrator_tag == IntegratorTypeTag.MinUnbalDispNorm
            or integrator_tag == IntegratorTypeTag.EQPath
        ):
            var penalty_sp = _build_penalty_sp(
                state.penalty_sp_dofs, root_sp_constraints, id_to_index, typed_nodes, ndf
            )
            _ = run_static_nonlinear_displacement_control(
                analysis,
                steps,
                ts_index,
                time_series,
                analysis_integrator_targets_pool,
                analysis_solver_chain_pool,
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
                total_dofs,
                F_const,
                F_pattern,
                constrained,
                penalty_sp[0],
                state.penalty_mp_rows,
                penalty_sp[1],
                free,
                recorders,
                recorder_nodes_pool,
                recorder_elements_pool,
                recorder_dofs_pool,
                recorder_sections_pool,
                elem_id_to_index,
                static_output_files,
                static_output_buffers,
                progress_path,
                1,
                1,
                progress_last_ns,
                do_profile,
                t0,
                events,
                events_need_comma,
                frame_assemble_stiffness,
                frame_assemble_uniaxial,
                frame_assemble_fiber,
                frame_kff_extract,
                frame_solve_nonlinear,
                frame_nonlinear_step,
                frame_nonlinear_iter,
                frame_uniaxial_revert_all,
                frame_uniaxial_commit_all,
                has_transformation_mpc,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                frame3d_scratch,
                runtime_metrics,
                step_result,
                transient_state,
                committed_rayleigh=rayleigh_beta_k_comm != 0.0,
            )
        else:
            abort("unsupported static_nonlinear integrator: " + integrator_type)
    elif (
        (
            analysis_type_tag == AnalysisTypeTag.TransientLinear
            or (
                analysis_type_tag == AnalysisTypeTag.TransientNonlinear
                and supports_linear_transient_fast_path
                and len(analysis.supplemental.support_motions) == 0
                and analysis.constraints_tag != ConstraintHandlerTag.Penalty
                and len(analysis.supplemental.modal_damping) == 0
            )
        )
        and not has_boundary_dynamics
        and not has_lysmer_triangles
        and not rayleigh.has_regional_damping()
        and uses_default_newmark(analysis)
    ):
        run_transient_linear(
            analysis,
            transient_state,
            steps,
            ts_index,
            time_series,
            time_series_values,
            time_series_times,
            dampings,
            pattern_type,
            pattern_type_tag,
            uniform_excitations,
            rayleigh_alpha_m,
            rayleigh_beta_k,
            rayleigh_beta_k_init,
            rayleigh_beta_k_comm,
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
            typed_sections_by_id,
            typed_materials_by_id,
            id_to_index,
            node_count,
            ndf,
            ndm,
            total_dofs,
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
            F_const,
            F_pattern,
            M_total,
            M_rayleigh_total,
            free,
            recorders,
            recorder_nodes_pool,
            recorder_elements_pool,
            recorder_dofs_pool,
            recorder_sections_pool,
            elem_id_to_index,
            fiber_section_defs,
            fiber_section_cells,
            fiber_section_index_by_id,
            fiber_section3d_defs,
            fiber_section3d_cells,
            fiber_section3d_index_by_id,
            layered_shell_section_defs,
            shell_cache,
            transient_output_files,
            transient_output_buffers,
            has_transformation_mpc,
            mpc_slave_dof,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            constrained,
            do_profile,
            t0,
            events,
            events_need_comma,
            frame_assemble_stiffness,
            frame_solve_linear,
            frame_time_series_eval,
            frame_constraints,
            frame_recorders,
            frame_factorize,
            frame_transient_step,
            frame_uniaxial_commit_all,
            runtime_metrics,
            step_result,
        )
    elif analysis_type_tag == AnalysisTypeTag.TransientNonlinear or (
        analysis_type_tag == AnalysisTypeTag.TransientLinear
        and (
            has_boundary_dynamics
            or has_lysmer_triangles
            or rayleigh.has_regional_damping()
            or not uses_default_newmark(analysis)
        )
    ):
        var penalty_sp = _build_penalty_sp(
            state.penalty_sp_dofs, root_sp_constraints, id_to_index, typed_nodes, ndf
        )
        run_transient_nonlinear(
            analysis,
            transient_state,
            List[PrescribedPressureInput](),
            penalty_sp[0],
            state.penalty_mp_rows,
            penalty_sp[1],
            steps,
            ts_index,
            time_series,
            time_series_values,
            time_series_times,
            analysis_solver_chain_pool,
            rayleigh,
            nodal_masses,
            dampings,
            pattern_type,
            pattern_type_tag,
            uniform_excitations,
            rayleigh_alpha_m,
            rayleigh_beta_k,
            rayleigh_beta_k_init,
            rayleigh_beta_k_comm,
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
            typed_sections_by_id,
            typed_materials_by_id,
            id_to_index,
            node_count,
            ndf,
            ndm,
            total_dofs,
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
            F_const,
            F_pattern,
            M_total,
            M_rayleigh_total,
            free,
            recorders,
            recorder_nodes_pool,
            recorder_elements_pool,
            recorder_dofs_pool,
            recorder_sections_pool,
            elem_id_to_index,
            fiber_section_defs,
            fiber_section_cells,
            fiber_section_index_by_id,
            fiber_section3d_defs,
            fiber_section3d_cells,
            fiber_section3d_index_by_id,
            layered_shell_section_defs,
            shell_cache,
            transient_output_files,
            transient_output_buffers,
            progress_path,
            1,
            1,
            progress_last_ns,
            has_transformation_mpc,
            mpc_slave_dof,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            constrained,
            do_profile,
            t0,
            events,
            events_need_comma,
            frame_assemble_stiffness,
            frame_assemble_uniaxial,
            frame_assemble_fiber,
            frame_solve_nonlinear,
            frame_nonlinear_step,
            frame_nonlinear_iter,
            frame_time_series_eval,
            frame_constraints,
            frame_recorders,
            frame_factorize,
            frame_transient_step,
            frame_uniaxial_revert_all,
            frame_uniaxial_commit_all,
            frame3d_scratch,
            runtime_metrics,
            step_result,
        )
    elif analysis_type_tag == AnalysisTypeTag.Staged:
        var stage_sp_constraints = root_sp_constraints.copy()
        var stage_pattern_type = pattern_type
        var stage_pattern_type_tag = pattern_type_tag
        var stage_ts_index = ts_index
        var stage_uniform_excitations = uniform_excitations.copy()
        var stage_rayleigh_alpha_m = rayleigh_alpha_m
        var stage_rayleigh_beta_k = rayleigh_beta_k
        var stage_rayleigh_beta_k_init = rayleigh_beta_k_init
        var stage_rayleigh_beta_k_comm = rayleigh_beta_k_comm
        var stage_rayleigh = rayleigh.copy()
        var stage_F = F_pattern.copy()
        var stage_element_loads = pattern_element_loads.copy()
        var stage_plain_loads: List[PlainPatternLoads] = []
        var committed_pattern_scale = 0.0
        var committed_const_F = F_const.copy()
        var committed_const_element_loads = const_element_loads.copy()
        var reduced_quad_domain = QuadStageDomain(
            quad_elem_indices, frame2d_elem_indices, free, free_index, constrained
        )
        var has_removed_entities = False

        var load_control_time = 0.0
        var load_control_step = 0.0
        var load_control_iterations = -1
        var last_load_control_stage = -2
        var last_load_control_series = -1

        if session:
            step_result.source = source_info
            step_result.recorder_output_path = output_path
            step_result.model = Pointer(to=state).as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
            step_result.acknowledge(opened=True)
        var stage_idx = -1
        var session_stage = StageInput()
        while session or stage_idx + 1 < len(stages):
            var stage: StageInput
            if session:
                var command = step_result.read(replay_time)
                var op = command.query.operation
                if op == "discard":
                    return
                if op == "flush_recorders":
                    step_result.write_recorder_files(
                        transient_output_files, transient_output_buffers
                    )
                    step_result.acknowledge()
                    continue
                if op == "close":
                    make_output_dir(output_path)
                    _write_output_chunk_files(
                        out_dir, transient_output_files, transient_output_buffers
                    )
                    return
                var query_F: List[Float64] = []
                var query_element_loads: List[ElementLoadInput] = []
                if len(stage_plain_loads) > 0 and (
                    op == "element" or op == "reactions" or op == "nodeReaction"
                ):
                    query_F = committed_const_F.copy()
                    query_element_loads = committed_const_element_loads.copy()
                    add_plain_pattern_nodal_loads(
                        stage_plain_loads,
                        replay_time,
                        time_series,
                        time_series_values,
                        time_series_times,
                        query_F,
                    )
                    append_plain_pattern_element_loads(
                        stage_plain_loads,
                        replay_time,
                        time_series,
                        time_series_values,
                        time_series_times,
                        query_element_loads,
                    )
                step_result.bind_loads(
                    query_F if len(query_F) > 0 else committed_const_F,
                    stage_F,
                    query_element_loads if len(query_F) > 0 else committed_const_element_loads,
                    stage_element_loads,
                    stage_uniform_excitations,
                    stage_pattern_type_tag,
                )
                if step_result.answer_query(
                    command.query,
                    replay_time,
                    committed_pattern_scale,
                    u,
                    transient_state.velocity,
                    transient_state.acceleration,
                    uniaxial_states,
                    force_basic_q,
                    fiber_section_defs,
                    fiber_section3d_defs,
                    shell_cache,
                    frame3d_scratch,
                ):
                    continue
                if op == "setTime":
                    replay_time = command.time.or_else(replay_time)
                    step_result.acknowledge()
                    continue
                if op == "loadConst":
                    step_result.path_reference.clear()
                    F_const = committed_const_F.copy()
                    const_element_loads = committed_const_element_loads.copy()
                    if stage_pattern_type_tag == PatternTypeTag.Plain:
                        F_const = build_active_nodal_load(F_const, stage_F, committed_pattern_scale)
                        append_scaled_element_loads(
                            const_element_loads, stage_element_loads, committed_pattern_scale
                        )
                        add_plain_pattern_nodal_loads(
                            stage_plain_loads,
                            replay_time,
                            time_series,
                            time_series_values,
                            time_series_times,
                            F_const,
                        )
                        append_plain_pattern_element_loads(
                            stage_plain_loads,
                            replay_time,
                            time_series,
                            time_series_values,
                            time_series_times,
                            const_element_loads,
                        )
                    stage_F = _zero_nodal_force_vector(total_dofs)
                    stage_element_loads = []
                    stage_plain_loads = []
                    committed_pattern_scale = 0.0
                    stage_pattern_type = "Plain"
                    stage_pattern_type_tag = PatternTypeTag.Plain
                    stage_ts_index = -1
                    stage_uniform_excitations = []
                    committed_const_F = F_const.copy()
                    committed_const_element_loads = const_element_loads.copy()
                    replay_time = command.time.or_else(replay_time)
                    step_result.acknowledge()
                    continue
                if command.recorders and (command.stage or op == "replaceRecorders"):
                    var recorder_input = command.recorders.take()
                    remap_fiber_recorder_materials(
                        recorder_input.recorders, state.recorder_material_by_id
                    )
                    swap(recorders, recorder_input.recorders)
                    swap(recorder_nodes_pool, recorder_input.recorder_nodes_pool)
                    swap(recorder_elements_pool, recorder_input.recorder_elements_pool)
                    swap(recorder_dofs_pool, recorder_input.recorder_dofs_pool)
                    swap(recorder_modes_pool, recorder_input.recorder_modes_pool)
                    swap(recorder_sections_pool, recorder_input.recorder_sections_pool)
                    transient_state.next_sample_times = []
                    transient_state.next_sample_times.resize(len(recorders), 0.0)
                if op == "replaceRecorders":
                    step_result.acknowledge()
                    continue
                if op == "repeat":
                    stage = session_stage
                    stage.analysis.steps = command.steps
                    stage.analysis.start_time = command.time.or_else(replay_time)
                    stage.resume_load_control = command.resume
                elif op != "analyze" and op != "eigen":
                    step_result.acknowledge(error="unknown session command")
                    continue
                else:
                    if not command.stage:
                        step_result.acknowledge(error="missing stage")
                        continue
                    stage = command.stage.take()
                    for i in range(len(stage.material_stages)):
                        ref update = stage.material_stages[i]
                        update.material = _remap_compact_index_or_abort(
                            update.material, state.material_index_by_raw_id, "staged material"
                        )
                    for i in range(len(stage.nd_material_parameters)):
                        ref update = stage.nd_material_parameters[i]
                        update.material = _remap_compact_index_or_abort(
                            update.material, state.material_index_by_raw_id, "staged nD material"
                        )
                    if op == "analyze":
                        if not command.resume_integrator:
                            step_result.reset_static_integrator()
                        elif command.refresh_static_reference:
                            step_result.path_reference.clear()
                            step_result.displacement_reference.clear()
                        session_stage = stage
                        session_stage.pattern.has_pattern = False
                        session_stage.additional_plain_patterns = []
                        session_stage.loads = []
                        session_stage.element_loads = []
                        session_stage.time_series = []
                        session_stage.rayleigh.has_rayleigh = False
                        session_stage.nd_material_parameters.clear()
                        session_stage.material_stages.clear()
                        session_stage.cyc_liq_cp_stage = None
                        session_stage.cyc_liq_cpsp_stage = None
                        session_stage.j2_cyclic_bounding_surface_stage = None
                        session_stage.permeability_updates.clear()
                        session_stage.quad_up_parameter_updates.clear()
                        session_stage.soil_parameter_updates.clear()
                step_result.begin(command.observation_tags, stage.analysis.steps)
            else:
                stage = stages[stage_idx + 1]
            stage_idx += 1
            if len(stage.removed_nodes) != 0 or len(stage.removed_elements) != 0:
                if (
                    len(shell_cache.quads) + len(shell_cache.contacts) + len(frame2d_elem_indices)
                    != len(typed_elements)
                    or has_transformation_mpc
                ):
                    abort("staged removals require a planar quad/beam/contact domain without MPCs")
                reduced_quad_domain.apply_removals(
                    stage.removed_nodes,
                    stage.removed_elements,
                    quad_elem_indices,
                    frame2d_elem_indices,
                    id_to_index,
                    elem_id_to_index,
                    elem_node_offsets,
                    elem_node_pool,
                    free,
                    constrained,
                    ndf,
                )
                for i in range(len(shell_cache.contacts)):
                    ref contact = shell_cache.contacts[i]
                    contact.removed = reduced_quad_domain.removed_elements[contact.element]
                has_removed_entities = True
            if stage.has_initial_state_reset:
                if len(shell_cache.quads) + len(shell_cache.contacts) + len(
                    shell_cache.up_quads
                ) + len(frame2d_elem_indices) + len(zero_length_elem_indices) != len(
                    typed_elements
                ):
                    abort("InitialStateAnalysis reset requires a planar quad/beam/contact domain")
                for e in zero_length_elem_indices:
                    for i in range(elem_uniaxial_counts[e]):
                        var p = elem_uniaxial_state_ids[elem_uniaxial_offsets[e] + i]
                        ref definition = uniaxial_defs[uniaxial_state_defs[p]]
                        var reset = UniMaterialState(definition)
                        if uniaxial_states[p].coupled_force:
                            reset.coupled_force = CoupledForceHistory()
                        uniaxial_states[p] = reset^
                shell_cache.py_liq_stage = 0
                shell_cache.tz_liq_stage = 0
                for e in frame2d_elem_indices:
                    ref beam = typed_elements[e]
                    if typed_sections_by_id[beam.section].type != "ElasticSection2d":
                        abort("InitialStateAnalysis reset currently requires elastic beam sections")
                for i in range(len(shell_cache.contacts)):
                    if not shell_cache.contacts[i].removed:
                        shell_cache.contacts[i].reset()

                if stage.capture_initial_state:
                    shell_cache.capture_initial_state()
                if stage.preserve_newmark_on_initial_state_reset:
                    for i in range(len(transient_state.next_sample_times)):
                        transient_state.next_sample_times[i] = 0.0
                else:
                    u = _zero_nodal_force_vector(total_dofs)
                    transient_state = TransientState(total_dofs, len(recorders))
                committed_pattern_scale = 0.0
                for i in range(len(force_basic_q)):
                    force_basic_q[i] = 0.0
                load_control_time = 0.0
                load_control_step = 0.0
                load_control_iterations = -1
            if stage.contact_friction:
                shell_cache.contact_friction = stage.contact_friction.value()
            var stage_recorders: List[RecorderInput] = []
            for recorder in recorders:
                if recorder.start_stage <= stage_idx and stage_idx < recorder.end_stage:
                    if has_removed_entities:
                        for j in range(recorder.node_count):
                            var node = recorder_nodes_pool[recorder.node_offset + j]
                            if reduced_quad_domain.removed_nodes[id_to_index[node]]:
                                abort("remove the recorder before removing its node")
                        for j in range(recorder.element_count):
                            var element = recorder_elements_pool[recorder.element_offset + j]
                            if reduced_quad_domain.removed_elements[elem_id_to_index[element]]:
                                abort("remove the recorder before removing its element")
                    stage_recorders.append(recorder)
            transient_state.stage = stage_idx
            for update in stage.material_stages:
                ref material = typed_materials_by_id[update.material]
                var stage_material = (
                    material.base_material if material.type
                    == "InitialStateAnalysisWrapper" else update.material
                )
                if material.type == "PyLiq1" or material.type == "TzLiq1":
                    if update.stage != 0 and update.stage != 1:
                        abort("liquefied spring material stage must be 0 or 1")
                    if material.type == "PyLiq1":
                        shell_cache.py_liq_stage = update.stage
                    else:
                        shell_cache.tz_liq_stage = update.stage
                elif material.type == "stressDensity":
                    shell_cache.update_stress_density_stage(update.stage)
                elif material.pm4sand:
                    shell_cache.update_pm4sand_stage(
                        update.material, update.stage, material.type == "PM4Silt"
                    )
                elif material.manzari:
                    shell_cache.update_manzari_stage(
                        update.material, update.stage, memory=material.type == "SAniSandMS"
                    )
                else:
                    shell_cache.update_material_stage(stage_material, update.stage)
            if stage.cyc_liq_cp_stage:
                shell_cache.update_cyclic_soil_stage(stage.cyc_liq_cp_stage.value(), False)
            if stage.cyc_liq_cpsp_stage:
                shell_cache.update_cyclic_soil_stage(stage.cyc_liq_cpsp_stage.value(), True)
            if stage.bounding_cam_clay_stage:
                shell_cache.update_bounding_surface_stage(
                    stage.bounding_cam_clay_stage.value(), True
                )
            if stage.j2_cyclic_bounding_surface_stage:
                shell_cache.update_bounding_surface_stage(
                    stage.j2_cyclic_bounding_surface_stage.value(), False
                )
            for update in stage.soil_parameter_updates:
                var id = update.element
                if id < 0 or id >= len(elem_id_to_index) or elem_id_to_index[id] < 0:
                    abort("soil parameter update references a missing element")
                shell_cache.update_soil_parameter(
                    elem_id_to_index[id], update.point, update.name, update.value
                )
            for update in stage.nd_material_parameters:
                ref material = typed_materials_by_id[update.material]
                var id = update.element
                var element = elem_id_to_index[id] if 0 <= id and id < len(elem_id_to_index) else -1
                if update.name == "updateMaterialStage" or update.name == "materialState":
                    if material.type == "stressDensity":
                        if element < 0:
                            shell_cache.update_stress_density_stage(Int(update.value))
                        else:
                            shell_cache.apply_pm4sand_parameter(
                                element, update.material, update.point, update.name, update.value
                            )
                    elif material.manzari:
                        shell_cache.update_manzari_stage(
                            update.material,
                            Int(update.value),
                            element,
                            update.point,
                            material.type == "SAniSandMS",
                        )
                    else:
                        shell_cache.update_pm4sand_stage(
                            update.material, Int(update.value), material.type == "PM4Silt"
                        )
                    continue
                if element < 0:
                    abort("nD material update references a missing element")
                if material.manzari:
                    shell_cache.apply_manzari_parameter(
                        element, update.material, update.point, update.name, update.value
                    )
                elif material.type == "PressureDependMultiYield03":
                    shell_cache.apply_pdmy03_parameter(
                        element,
                        update.material,
                        material.pdmy_index,
                        update.point,
                        update.name,
                        update.value,
                    )
                else:
                    shell_cache.apply_pm4sand_parameter(
                        element, update.material, update.point, update.name, update.value
                    )
            for update in stage.permeability_updates:
                var id = update.element
                if id < 0 or id >= len(elem_id_to_index) or elem_id_to_index[id] < 0:
                    abort("permeability update references a missing element")
                var idx = elem_id_to_index[id]
                var type_tag = typed_elements[idx].type_tag
                if type_tag == ElementTypeTag.QuadUP:
                    shell_cache.up_quads[shell_cache.up_quad_index[idx]].update_permeability(
                        update.axis, update.value
                    )
                elif type_tag == ElementTypeTag.SSPBrickUP:
                    shell_cache.up_bricks[shell_cache.up_brick_index[idx]].update_permeability(
                        update.axis, update.value
                    )
                else:
                    abort("permeability update requires a coupled soil element")
            for update in stage.quad_up_parameter_updates:
                var id = update.element
                if id < 0 or id >= len(elem_id_to_index) or elem_id_to_index[id] < 0:
                    abort("u-p quadrilateral update references a missing element")
                var idx = elem_id_to_index[id]
                if (
                    typed_elements[idx].type != "SSPquadUP"
                    and typed_elements[idx].type != "bbarQuadUP"
                ):
                    abort("u-p quadrilateral parameter update requires an SSPquadUP or bbarQuadUP")
                shell_cache.up_quads[shell_cache.up_quad_index[idx]].update_quad_up_parameter(
                    update.parameter, update.value
                )
            for update in stage.asd_boundary_updates:
                var id = update.element
                if id < 0 or id >= len(elem_id_to_index) or elem_id_to_index[id] < 0:
                    abort("ASD boundary update references a missing element")
                var idx = elem_id_to_index[id]
                if typed_elements[idx].type_tag != ElementTypeTag.ASDAbsorbingBoundary:
                    abort("ASD boundary update requires an ASD absorbing boundary element")
                ref entry = shell_cache.asd_boundaries[shell_cache.asd_boundary_index[idx]]
                var local = BoundaryVector(fill=0.0)
                for i in range(entry.dofs if len(u) > 0 else 0):
                    local[i] = u[elem_dof_pool[elem_dof_offsets[idx] + entry.input_dof(i)]]
                entry.update_parameter(update.parameter, update.value, local)
            for update in stage.lysmer_updates:
                var id = update.element
                if id < 0 or id >= len(elem_id_to_index) or elem_id_to_index[id] < 0:
                    abort("LysmerTriangle update references a missing element")
                var idx = elem_id_to_index[id]
                if typed_elements[idx].type_tag != ElementTypeTag.LysmerTriangle:
                    abort("LysmerTriangle parameter update requires a LysmerTriangle element")
                shell_cache.lysmer_triangles[
                    shell_cache.lysmer_triangle_index[idx]
                ].update_parameter(update.parameter, update.value)
            var stage_analysis_targets_pool = stage.analysis_integrator_targets_pool.copy()
            var stage_analysis_solver_chain_pool = stage.analysis_solver_chain_pool.copy()
            var stage_analysis = stage.analysis
            shell_cache.configure_cpsp_transformation(
                stage_analysis.constraints == "Transformation",
                elem_dof_offsets,
                elem_dof_pool,
                constrained,
                mpc_slave_dof,
            )
            if shell_cache.has_viscous_j2 and stage_analysis.has_start_time:
                shell_cache.reset_j2_time(stage_analysis.start_time)
            if (
                len(shell_cache.contacts) > 0
                and stage_analysis.system_tag == AnalysisSystemTag.SuperLU
            ):
                # Active Lagrange constraints have a zero diagonal entry.
                stage_analysis.superlu_enable_pivot = True
            var stage_type = stage_analysis.type
            var stage_type_tag = stage_analysis.type_tag
            if has_removed_entities and (
                stage_type_tag != AnalysisTypeTag.StaticNonlinear
                or (
                    stage_analysis.integrator_tag != IntegratorTypeTag.Unknown
                    and stage_analysis.integrator_tag != IntegratorTypeTag.LoadControl
                )
            ):
                abort("staged removals require a static LoadControl analysis")
            if stage_analysis.steps < 1:
                abort("analysis steps must be >= 1")
            if (
                stage_analysis.constraints != "Plain"
                and stage_analysis.constraints != "Transformation"
                and stage_analysis.constraints != "Lagrange"
                and stage_analysis.constraints != "Penalty"
            ):
                abort("unsupported staged constraints handler: " + stage_analysis.constraints)
            var stage_is_penalty = stage_analysis.constraints_tag == ConstraintHandlerTag.Penalty
            if stage_is_penalty and (
                stage_type_tag != AnalysisTypeTag.TransientNonlinear
                and stage_type_tag != AnalysisTypeTag.StaticNonlinear
            ):
                abort("Penalty requires static or transient nonlinear analysis")
            if not stage_is_penalty and stage_analysis.constraints != state.constraints_handler:
                abort("staged analysis requires compatible constraints handlers")

            if len(stage.time_series) > 0:
                _append_stage_time_series(
                    stage,
                    time_series,
                    time_series_values,
                    time_series_times,
                )
                if shell_cache.has_liq_stress_series:
                    shell_cache.liq_time_series = time_series.copy()
                    shell_cache.liq_series_values = time_series_values.copy()
                    shell_cache.liq_series_times = time_series_times.copy()

            var has_stage_loads = len(stage.loads) > 0
            var has_stage_element_loads = len(stage.element_loads) > 0

            if stage.pattern.has_pattern:
                stage_plain_loads = []
                stage_sp_constraints = stage.pattern.sp_constraints.copy()
                var stage_pattern_type_next = stage.pattern.type
                var stage_pattern_type_next_tag = stage.pattern.type_tag
                if stage_pattern_type_next_tag == PatternTypeTag.Plain:
                    if not stage.pattern.has_time_series:
                        abort("pattern missing time_series")
                    var stage_ts_tag = stage.pattern.time_series
                    stage_ts_index = find_time_series_input(time_series, stage_ts_tag)
                    if stage_ts_index < 0:
                        abort("time_series tag not found")
                    for plain in stage.additional_plain_patterns:
                        var index = find_time_series_input(time_series, plain.time_series)
                        if index < 0:
                            abort("Plain pattern time_series tag not found")
                        var nodal: List[Float64] = []
                        if len(plain.loads) > 0:
                            nodal = _build_stage_nodal_force_vector(
                                plain.loads,
                                id_to_index,
                                ndf,
                                total_dofs,
                                has_transformation_mpc
                                and not stage_is_penalty
                                and not (
                                    len(shell_cache.continuum.joint2d_arms) > 0
                                    and stage_analysis.type_tag == AnalysisTypeTag.StaticNonlinear
                                    and stage_analysis.constraints_tag
                                    == ConstraintHandlerTag.Transformation
                                ),
                                mpc_row_offsets,
                                mpc_dof_pool,
                                mpc_coeff_pool,
                            )
                        stage_plain_loads.append(
                            PlainPatternLoads(index, nodal^, plain.element_loads.copy())
                        )
                    if has_stage_loads:
                        stage_F = _build_stage_nodal_force_vector(
                            stage.loads,
                            id_to_index,
                            ndf,
                            total_dofs,
                            has_transformation_mpc
                            and not stage_is_penalty
                            and not (
                                len(shell_cache.continuum.joint2d_arms) > 0
                                and stage_analysis.type_tag == AnalysisTypeTag.StaticNonlinear
                                and stage_analysis.constraints_tag
                                == ConstraintHandlerTag.Transformation
                            ),
                            mpc_row_offsets,
                            mpc_dof_pool,
                            mpc_coeff_pool,
                        )
                    elif stage_idx > 0:
                        stage_F = _zero_nodal_force_vector(total_dofs)
                    if has_stage_element_loads:
                        stage_element_loads = stage.element_loads.copy()
                    elif stage_idx > 0:
                        stage_element_loads = []
                    stage_pattern_type = "Plain"
                    stage_pattern_type_tag = PatternTypeTag.Plain
                    stage_uniform_excitations = []
                elif stage_pattern_type_next_tag == PatternTypeTag.UniformExcitation:
                    if has_stage_element_loads or (
                        has_stage_loads and not shell_cache.has_coupled_elements()
                    ):
                        abort("UniformExcitation does not support these concurrent loads")
                    stage_uniform_excitations = resolve_uniform_excitations(
                        stage.pattern.excitations, time_series, ndm
                    )
                    stage_F = _build_stage_nodal_force_vector(
                        stage.loads,
                        id_to_index,
                        ndf,
                        total_dofs,
                        has_transformation_mpc
                        and not stage_is_penalty
                        and not (
                            len(shell_cache.continuum.joint2d_arms) > 0
                            and stage_analysis.type_tag == AnalysisTypeTag.StaticNonlinear
                            and stage_analysis.constraints_tag
                            == ConstraintHandlerTag.Transformation
                        ),
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                    )
                    stage_element_loads = []
                    stage_pattern_type = "UniformExcitation"
                    stage_pattern_type_tag = PatternTypeTag.UniformExcitation
                    stage_ts_index = -1
                elif stage_pattern_type_next_tag == PatternTypeTag.`None`:
                    if has_stage_loads or has_stage_element_loads:
                        abort("None pattern does not support nodal/element loads")
                    stage_F = _zero_nodal_force_vector(total_dofs)
                    stage_element_loads = []
                    stage_pattern_type = "Plain"
                    stage_pattern_type_tag = PatternTypeTag.Plain
                    stage_ts_index = -1
                    stage_uniform_excitations = []
                else:
                    abort("unsupported staged pattern type: " + stage_pattern_type_next)
            elif stage_idx > 0 and (has_stage_loads or has_stage_element_loads):
                abort("staged analysis stage loads require an explicit stage pattern")

            if stage.rayleigh.has_rayleigh:
                stage_rayleigh = stage.rayleigh
                stage_rayleigh_alpha_m = stage.rayleigh.alpha_m
                stage_rayleigh_beta_k = stage.rayleigh.beta_k
                stage_rayleigh_beta_k_init = stage.rayleigh.beta_k_init
                stage_rayleigh_beta_k_comm = stage.rayleigh.beta_k_comm
            capture_wall3d_committed_rayleigh(
                shell_cache.shell,
                stage_rayleigh_beta_k_comm != 0.0,
                typed_elements,
                two_node_link_elem_indices,
                u,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_state_ids,
            )
            _write_run_progress_throttled(
                progress_path,
                "running_stage",
                stage_type,
                stage_idx + 1,
                len(stages),
                0,
                stage_analysis.steps,
                progress_last_ns,
            )
            var stage_const_F = F_const.copy()
            if len(stage.constant_loads) > 0:
                var extra = _build_stage_nodal_force_vector(
                    stage.constant_loads,
                    id_to_index,
                    ndf,
                    total_dofs,
                    has_transformation_mpc,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                )
                stage_const_F = build_active_nodal_load(F_const, extra, 1.0)
            var stage_const_element_loads = const_element_loads.copy()
            append_scaled_element_loads(
                stage_const_element_loads, stage.constant_element_loads, 1.0
            )
            for index in stage.sample_before:
                if index < 0 or index >= len(stage_recorders):
                    abort("explicit recorder index out of range")
                ref recorder = stage_recorders[index]
                if recorder.type_tag != RecorderTypeTag.NodeDisplacement:
                    abort("explicit recorder sample requires a node displacement recorder")
                if not transient_state.should_sample(recorder, index, stage_analysis.start_time):
                    continue
                for node_slot in range(recorder.node_count):
                    var node_id = recorder_nodes_pool[recorder.node_offset + node_slot]
                    var values: List[Float64] = []
                    for dof_slot in range(recorder.dof_count):
                        var dof = recorder_dofs_pool[recorder.dof_offset + dof_slot]
                        values.append(u[node_dof_index(id_to_index[node_id], dof, ndf)])
                    var filename = recorder.output + "_node" + String(node_id) + ".out"
                    _append_output(
                        transient_output_files,
                        transient_output_buffers,
                        filename,
                        _format_values_line(values),
                    )
            if session:
                step_result.bind_loads(
                    stage_const_F,
                    stage_F,
                    stage_const_element_loads,
                    stage_element_loads,
                    stage_uniform_excitations,
                    stage_pattern_type_tag,
                )
            var stage_final_pattern_scale = 0.0
            if stage_type_tag == AnalysisTypeTag.StaticLinear:
                if stage_pattern_type_tag != PatternTypeTag.Plain:
                    abort("staged static_linear only supports Plain pattern")
                var linear_const_F = stage_const_F.copy()
                var linear_const_element_loads = stage_const_element_loads.copy()
                add_plain_pattern_nodal_loads(
                    stage_plain_loads,
                    1.0,
                    time_series,
                    time_series_values,
                    time_series_times,
                    linear_const_F,
                )
                append_plain_pattern_element_loads(
                    stage_plain_loads,
                    1.0,
                    time_series,
                    time_series_values,
                    time_series_times,
                    linear_const_element_loads,
                )
                run_static_linear(
                    typed_nodes,
                    typed_elements,
                    node_x,
                    node_y,
                    node_z,
                    elem_dof_offsets,
                    elem_dof_pool,
                    elem_free_offsets,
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
                    linear_const_element_loads,
                    stage_element_loads,
                    typed_sections_by_id,
                    typed_materials_by_id,
                    id_to_index,
                    elem_id_to_index,
                    node_count,
                    ndf,
                    ndm,
                    u,
                    linear_const_F,
                    stage_F,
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
                    stage_analysis,
                    free_index,
                    free,
                    stage_ts_index,
                    time_series,
                    time_series_values,
                    time_series_times,
                    do_profile,
                    t0,
                    events,
                    events_need_comma,
                    frame_assemble_stiffness,
                    frame_assemble_uniaxial,
                    frame_assemble_fiber,
                    frame_kff_extract,
                    frame_solve_linear,
                    total_dofs,
                    has_transformation_mpc,
                    mpc_slave_dof,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                    constrained,
                    runtime_metrics,
                )
                stage_final_pattern_scale = 1.0
                if stage_ts_index >= 0:
                    stage_final_pattern_scale = eval_time_series_input(
                        time_series[stage_ts_index],
                        1.0,
                        time_series_values,
                        time_series_times,
                    )
                replay_time = 1.0
            elif stage_type_tag == AnalysisTypeTag.StaticNonlinear:
                var stage_integrator_type = stage_analysis.integrator_type
                var stage_integrator_tag = stage_analysis.integrator_tag
                if stage_integrator_tag == IntegratorTypeTag.Unknown:
                    stage_integrator_type = "LoadControl"
                    stage_integrator_tag = IntegratorTypeTag.LoadControl
                if stage_integrator_tag == IntegratorTypeTag.LoadControl:
                    if not session and not stage_analysis.has_start_time:
                        var follows_path_control = False
                        var resumes_load = stage.resume_load_control
                        if stage_idx > 0:
                            ref previous_stage = stages[stage_idx - 1]
                            follows_path_control = previous_stage.has_resume_static_path
                            resumes_load = resumes_load or (
                                last_load_control_stage == stage_idx - 1
                                and last_load_control_series == stage_ts_index
                                and not previous_stage.has_load_const
                            )
                        if follows_path_control:
                            stage_analysis.start_time = replay_time
                        elif resumes_load:
                            stage_analysis.start_time = load_control_time
                    if not stage.resume_load_control:
                        load_control_iterations = -1
                    var penalty_sp = _build_penalty_sp(
                        state.penalty_sp_dofs, stage_sp_constraints, id_to_index, typed_nodes, ndf
                    )
                    var completed = run_static_nonlinear_load_control(
                        stage_analysis,
                        stage_analysis.steps,
                        stage_ts_index,
                        time_series,
                        time_series_values,
                        time_series_times,
                        stage_analysis_solver_chain_pool,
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
                        reduced_quad_domain.beams,
                        frame3d_elem_indices,
                        truss_elem_indices,
                        zero_length_elem_indices,
                        two_node_link_elem_indices,
                        zero_length_section_elem_indices,
                        reduced_quad_domain.elements,
                        shell_elem_indices,
                        stage_const_element_loads,
                        stage_element_loads,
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
                        total_dofs,
                        stage_const_F,
                        stage_F,
                        state.prescribed_dofs,
                        state.prescribed_values,
                        penalty_sp[0],
                        state.penalty_mp_rows,
                        penalty_sp[1],
                        reduced_quad_domain.free,
                        reduced_quad_domain.free_index,
                        stage_recorders,
                        recorder_nodes_pool,
                        recorder_elements_pool,
                        recorder_dofs_pool,
                        recorder_sections_pool,
                        elem_id_to_index,
                        transient_output_files,
                        transient_output_buffers,
                        progress_path,
                        stage_idx + 1,
                        len(stages),
                        progress_last_ns,
                        do_profile,
                        t0,
                        events,
                        events_need_comma,
                        frame_assemble_stiffness,
                        frame_assemble_uniaxial,
                        frame_assemble_fiber,
                        frame_kff_extract,
                        frame_solve_nonlinear,
                        frame_nonlinear_step,
                        frame_nonlinear_iter,
                        frame_uniaxial_revert_all,
                        frame_uniaxial_commit_all,
                        has_transformation_mpc,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        reduced_quad_domain.constrained,
                        frame3d_scratch,
                        runtime_metrics,
                        step_result,
                        transient_state,
                        load_control_step,
                        load_control_iterations,
                        stage_plain_loads,
                        committed_rayleigh=stage_rayleigh_beta_k_comm != 0.0,
                    )
                    load_control_time = completed[0]
                    load_control_step = completed[1]
                    load_control_iterations = completed[2]
                    last_load_control_stage = stage_idx
                    last_load_control_series = stage_ts_index
                    stage_final_pattern_scale = load_control_time
                    replay_time = load_control_time
                    if stage_ts_index >= 0:
                        stage_final_pattern_scale = eval_time_series_input(
                            time_series[stage_ts_index],
                            load_control_time,
                            time_series_values,
                            time_series_times,
                        )
                elif (
                    stage_integrator_tag == IntegratorTypeTag.DisplacementControl
                    or stage_integrator_tag == IntegratorTypeTag.HSConstraint
                    or is_arc_length_integrator(stage_integrator_tag)
                    or stage_integrator_tag == IntegratorTypeTag.MinUnbalDispNorm
                    or stage_integrator_tag == IntegratorTypeTag.EQPath
                ):
                    if len(stage_plain_loads) > 0:
                        abort(
                            "Static path-following integrators require proportional Plain"
                            " pattern loads"
                        )
                    if not session:
                        if not stage.resume_static_path:
                            step_result.reset_static_integrator()
                        elif stage.refresh_static_reference:
                            step_result.path_reference.clear()
                            step_result.displacement_reference.clear()
                        if stage.has_resume_static_path and not stage_analysis.has_start_time:
                            stage_analysis.start_time = replay_time
                    var stage_disp_steps = stage_analysis.steps
                    if session:
                        stage_analysis.integrator_max_cutbacks = 0
                    var penalty_sp = _build_penalty_sp(
                        state.penalty_sp_dofs, stage_sp_constraints, id_to_index, typed_nodes, ndf
                    )
                    stage_final_pattern_scale = run_static_nonlinear_displacement_control(
                        stage_analysis,
                        stage_disp_steps,
                        stage_ts_index,
                        time_series,
                        stage_analysis_targets_pool,
                        stage_analysis_solver_chain_pool,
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
                        stage_const_element_loads,
                        stage_element_loads,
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
                        total_dofs,
                        stage_const_F,
                        stage_F,
                        constrained,
                        penalty_sp[0],
                        state.penalty_mp_rows,
                        penalty_sp[1],
                        free,
                        stage_recorders,
                        recorder_nodes_pool,
                        recorder_elements_pool,
                        recorder_dofs_pool,
                        recorder_sections_pool,
                        elem_id_to_index,
                        transient_output_files,
                        transient_output_buffers,
                        progress_path,
                        stage_idx + 1,
                        len(stages),
                        progress_last_ns,
                        do_profile,
                        t0,
                        events,
                        events_need_comma,
                        frame_assemble_stiffness,
                        frame_assemble_uniaxial,
                        frame_assemble_fiber,
                        frame_kff_extract,
                        frame_solve_nonlinear,
                        frame_nonlinear_step,
                        frame_nonlinear_iter,
                        frame_uniaxial_revert_all,
                        frame_uniaxial_commit_all,
                        has_transformation_mpc,
                        mpc_slave_dof,
                        mpc_row_offsets,
                        mpc_dof_pool,
                        mpc_coeff_pool,
                        frame3d_scratch,
                        runtime_metrics,
                        step_result,
                        transient_state,
                        committed_rayleigh=stage_rayleigh_beta_k_comm != 0.0,
                        use_domain_reference=stage.has_resume_static_path,
                    )
                    replay_time = stage_final_pattern_scale
                    if (
                        replay != "" or session or stage.has_resume_static_path
                    ) and stage_ts_index >= 0:
                        var factor = time_series[stage_ts_index].factor
                        if factor != 0.0:
                            replay_time /= factor
                else:
                    abort("unsupported static_nonlinear integrator: " + stage_integrator_type)
            elif (
                (
                    stage_type_tag == AnalysisTypeTag.TransientLinear
                    or (
                        stage_type_tag == AnalysisTypeTag.TransientNonlinear
                        and supports_linear_transient_fast_path
                        and len(stage_analysis.supplemental.support_motions) == 0
                        and not stage_is_penalty
                        and len(stage_analysis.supplemental.modal_damping) == 0
                    )
                )
                and not has_boundary_dynamics
                and not has_lysmer_triangles
                and not stage_rayleigh.has_regional_damping()
                and uses_default_newmark(stage_analysis)
            ):
                run_transient_linear(
                    stage_analysis,
                    transient_state,
                    stage_analysis.steps,
                    stage_ts_index,
                    time_series,
                    time_series_values,
                    time_series_times,
                    dampings,
                    stage_pattern_type,
                    stage_pattern_type_tag,
                    stage_uniform_excitations,
                    stage_rayleigh_alpha_m,
                    stage_rayleigh_beta_k,
                    stage_rayleigh_beta_k_init,
                    stage_rayleigh_beta_k_comm,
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
                    stage_const_element_loads,
                    stage_element_loads,
                    typed_sections_by_id,
                    typed_materials_by_id,
                    id_to_index,
                    node_count,
                    ndf,
                    ndm,
                    total_dofs,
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
                    stage_const_F,
                    stage_F,
                    M_total,
                    M_rayleigh_total,
                    free,
                    recorders,
                    recorder_nodes_pool,
                    recorder_elements_pool,
                    recorder_dofs_pool,
                    recorder_sections_pool,
                    elem_id_to_index,
                    fiber_section_defs,
                    fiber_section_cells,
                    fiber_section_index_by_id,
                    fiber_section3d_defs,
                    fiber_section3d_cells,
                    fiber_section3d_index_by_id,
                    layered_shell_section_defs,
                    shell_cache,
                    transient_output_files,
                    transient_output_buffers,
                    has_transformation_mpc,
                    mpc_slave_dof,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                    constrained,
                    do_profile,
                    t0,
                    events,
                    events_need_comma,
                    frame_assemble_stiffness,
                    frame_solve_linear,
                    frame_time_series_eval,
                    frame_constraints,
                    frame_recorders,
                    frame_factorize,
                    frame_transient_step,
                    frame_uniaxial_commit_all,
                    runtime_metrics,
                    step_result,
                    stage_plain_loads,
                )
                if stage_pattern_type_tag == PatternTypeTag.Plain:
                    stage_final_pattern_scale = 1.0
                    if stage_ts_index >= 0:
                        stage_final_pattern_scale = eval_time_series_input(
                            time_series[stage_ts_index],
                            step_result.time if step_result.has_driver_time else (
                                stage_analysis.start_time
                                + Float64(stage_analysis.steps) * stage_analysis.dt
                            ),
                            time_series_values,
                            time_series_times,
                        )
            elif stage_type_tag == AnalysisTypeTag.TransientNonlinear or (
                stage_type_tag == AnalysisTypeTag.TransientLinear
                and (
                    has_boundary_dynamics
                    or has_lysmer_triangles
                    or stage_rayleigh.has_regional_damping()
                    or not uses_default_newmark(stage_analysis)
                )
            ):
                var penalty_sp = _build_penalty_sp(
                    state.penalty_sp_dofs, stage_sp_constraints, id_to_index, typed_nodes, ndf
                )
                run_transient_nonlinear(
                    stage_analysis,
                    transient_state,
                    stage.prescribed_pressures,
                    penalty_sp[0],
                    state.penalty_mp_rows,
                    penalty_sp[1],
                    stage_analysis.steps,
                    stage_ts_index,
                    time_series,
                    time_series_values,
                    time_series_times,
                    stage_analysis_solver_chain_pool,
                    stage_rayleigh,
                    nodal_masses,
                    dampings,
                    stage_pattern_type,
                    stage_pattern_type_tag,
                    stage_uniform_excitations,
                    stage_rayleigh_alpha_m,
                    stage_rayleigh_beta_k,
                    stage_rayleigh_beta_k_init,
                    stage_rayleigh_beta_k_comm,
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
                    stage_const_element_loads,
                    stage_element_loads,
                    typed_sections_by_id,
                    typed_materials_by_id,
                    id_to_index,
                    node_count,
                    ndf,
                    ndm,
                    total_dofs,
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
                    stage_const_F,
                    stage_F,
                    M_total,
                    M_rayleigh_total,
                    free,
                    recorders,
                    recorder_nodes_pool,
                    recorder_elements_pool,
                    recorder_dofs_pool,
                    recorder_sections_pool,
                    elem_id_to_index,
                    fiber_section_defs,
                    fiber_section_cells,
                    fiber_section_index_by_id,
                    fiber_section3d_defs,
                    fiber_section3d_cells,
                    fiber_section3d_index_by_id,
                    layered_shell_section_defs,
                    shell_cache,
                    transient_output_files,
                    transient_output_buffers,
                    progress_path,
                    stage_idx + 1,
                    len(stages),
                    progress_last_ns,
                    has_transformation_mpc,
                    mpc_slave_dof,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                    constrained,
                    do_profile,
                    t0,
                    events,
                    events_need_comma,
                    frame_assemble_stiffness,
                    frame_assemble_uniaxial,
                    frame_assemble_fiber,
                    frame_solve_nonlinear,
                    frame_nonlinear_step,
                    frame_nonlinear_iter,
                    frame_time_series_eval,
                    frame_constraints,
                    frame_recorders,
                    frame_factorize,
                    frame_transient_step,
                    frame_uniaxial_revert_all,
                    frame_uniaxial_commit_all,
                    frame3d_scratch,
                    runtime_metrics,
                    step_result,
                    stage_plain_loads,
                )
                if stage_pattern_type_tag == PatternTypeTag.Plain:
                    stage_final_pattern_scale = 1.0
                    if stage_ts_index >= 0:
                        stage_final_pattern_scale = eval_time_series_input(
                            time_series[stage_ts_index],
                            step_result.time if step_result.has_driver_time else (
                                stage_analysis.start_time
                                + Float64(stage_analysis.steps) * stage_analysis.dt
                            ),
                            time_series_values,
                            time_series_times,
                        )
            elif stage_type_tag == AnalysisTypeTag.ModalEigen:
                if stage_analysis.num_modes < 1:
                    abort("modal_eigen requires num_modes >= 1")
                var active_element_loads = build_active_element_load_state(
                    stage_const_element_loads,
                    stage_element_loads,
                    committed_pattern_scale,
                    typed_elements,
                    elem_id_to_index,
                    ndm,
                    ndf,
                    stage_plain_loads,
                    replay_time,
                    time_series,
                    time_series_values,
                    time_series_times,
                )
                if session:
                    swap(transient_output_files, static_output_files)
                    swap(transient_output_buffers, static_output_buffers)
                var modal_values = run_modal_eigen(
                    stage_analysis.num_modes,
                    typed_nodes,
                    typed_elements,
                    typed_sections_by_id,
                    typed_materials_by_id,
                    id_to_index,
                    node_count,
                    ndf,
                    ndm,
                    total_dofs,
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
                    active_element_loads,
                    M_total,
                    constrained,
                    free,
                    has_transformation_mpc,
                    mpc_slave_dof,
                    mpc_row_offsets,
                    mpc_dof_pool,
                    mpc_coeff_pool,
                    stage_recorders,
                    recorder_nodes_pool,
                    recorder_dofs_pool,
                    recorder_modes_pool,
                    transient_output_files,
                    transient_output_buffers,
                    finite_modes=replay != "" or session or stage_idx > 0 or Bool(modal_query),
                    standard=stage_analysis.standard_eigen,
                    session_result=Optional(
                        Pointer(to=step_result.modes).unsafe_origin_cast[MutUntrackedOrigin]()
                    ) if step_result.callbacks else None,
                )
                if modal_query:
                    modal_query.value()[] = modal_values^
                    return
                if session:
                    var reply = '{"values":['
                    for i in range(len(transient_output_files)):
                        if transient_output_files[i] == "__strut_session_eigen_eigenvalues.out":
                            var lines = transient_output_buffers[i].split("\n")
                            for j in range(len(lines)):
                                if lines[j] == "":
                                    continue
                                if j > 0:
                                    reply += ","
                                reply += lines[j]
                            break
                    transient_output_files.clear()
                    transient_output_buffers.clear()
                    swap(transient_output_files, static_output_files)
                    swap(transient_output_buffers, static_output_buffers)
                    if step_result.callbacks:
                        step_result.reply_eigen(step_result.modes.eigenvalues)
                    else:
                        step_result.protocol.reply(reply + "]}")
                    continue
            else:
                abort("unsupported staged analysis type: " + stage_type)

            if (
                stage_type_tag == AnalysisTypeTag.TransientLinear
                or stage_type_tag == AnalysisTypeTag.TransientNonlinear
            ):
                replay_time = step_result.time if step_result.has_driver_time else (
                    stage_analysis.start_time + Float64(stage_analysis.steps) * stage_analysis.dt
                )
            if stage_type_tag != AnalysisTypeTag.ModalEigen:
                committed_pattern_scale = stage_final_pattern_scale
            if session:
                committed_const_F = stage_const_F^
                committed_const_element_loads = stage_const_element_loads^
                if not step_result.replied:
                    step_result.reply_result(
                        replay_time, u, transient_state.velocity, transient_state.acceleration
                    )
                continue
            if stage.has_load_const:
                F_const = stage_const_F^
                const_element_loads = stage_const_element_loads^
                if stage_pattern_type_tag == PatternTypeTag.Plain:
                    F_const = build_active_nodal_load(F_const, stage_F, stage_final_pattern_scale)
                    append_scaled_element_loads(
                        const_element_loads,
                        stage_element_loads,
                        stage_final_pattern_scale,
                    )
                    add_plain_pattern_nodal_loads(
                        stage_plain_loads,
                        replay_time,
                        time_series,
                        time_series_values,
                        time_series_times,
                        F_const,
                    )
                    append_plain_pattern_element_loads(
                        stage_plain_loads,
                        replay_time,
                        time_series,
                        time_series_values,
                        time_series_times,
                        const_element_loads,
                    )
                stage_F = _zero_nodal_force_vector(total_dofs)
                stage_element_loads = []
                stage_plain_loads = []
                committed_pattern_scale = 0.0
                stage_pattern_type = "Plain"
                stage_pattern_type_tag = PatternTypeTag.Plain
                stage_ts_index = -1
                stage_uniform_excitations = []
                replay_time = stage.load_const_time
    elif analysis_type_tag == AnalysisTypeTag.ModalEigen:
        _ = run_modal_eigen(
            modal_num_modes,
            typed_nodes,
            typed_elements,
            typed_sections_by_id,
            typed_materials_by_id,
            id_to_index,
            node_count,
            ndf,
            ndm,
            total_dofs,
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
            ActiveElementLoadState(),
            M_total,
            constrained,
            free,
            has_transformation_mpc,
            mpc_slave_dof,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            recorders,
            recorder_nodes_pool,
            recorder_dofs_pool,
            recorder_modes_pool,
            static_output_files,
            static_output_buffers,
            standard=analysis.standard_eigen,
        )
    else:
        abort("unsupported analysis type: " + analysis_type)
    var t_solve_end = Int(perf_counter_ns())
    if do_profile:
        var solve_end_us = (t_solve_end - t0) // 1000
        _append_event(events, events_need_comma, "C", frame_solve, solve_end_us)
        _append_event(events, events_need_comma, "O", frame_output, solve_end_us)

    var analysis_us = (t_solve_end - t_solve_start) // 1000

    var gpu_factors = runtime_metrics.gpu_factorizations
    if backend == "gpu" and gpu_factors == 0:
        raise Error("GPU backend performed no factorizations for this analysis")
    if explain_backend or backend == "gpu":
        if gpu_factors > 0:
            print(
                "Backend used for",
                output_path,
                "- GPU sparse LDLT factorizations:",
                gpu_factors,
                "(CPU assembly and triangular solves)",
            )
        else:
            print("Backend used for", output_path, "- CPU")
    _write_run_progress(progress_path, "writing_output", analysis_type, 0, 0, 0, 0)
    if replay != "":
        var replay_time_path = output_file_path(out_dir, "__strut_domain_time")
        replay_time_path.write_text(String(replay_time) + "\n")
    var analysis_path = output_file_path(out_dir, "analysis_time_us.txt")
    analysis_path.write_text(String(analysis_us) + "\n")
    if (
        analysis_type_tag == AnalysisTypeTag.TransientLinear
        or analysis_type_tag == AnalysisTypeTag.TransientNonlinear
        or (analysis_type_tag == AnalysisTypeTag.Staged and len(transient_output_files) > 0)
    ):
        _write_output_chunk_files(out_dir, transient_output_files, transient_output_buffers)
    elif analysis_type_tag == AnalysisTypeTag.ModalEigen:
        _write_output_chunk_files(out_dir, static_output_files, static_output_buffers)
    elif analysis_type_tag == AnalysisTypeTag.StaticNonlinear and len(static_output_files) > 0:
        _write_output_chunk_files(out_dir, static_output_files, static_output_buffers)
    else:
        if has_transformation_mpc:
            _enforce_mpc_values(
                u,
                constrained,
                mpc_slave_dof,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
            )
        var has_reaction_recorder = _has_recorder_type(recorders, RecorderTypeTag.NodeReaction)
        var final_load_scale = 1.0
        if analysis_type_tag == AnalysisTypeTag.StaticLinear and ts_index >= 0:
            final_load_scale = eval_time_series_input(
                time_series[ts_index], 1.0, time_series_values, time_series_times
            )
        var final_F = build_active_nodal_load(F_const, F_pattern, final_load_scale)
        var final_element_load_state = build_active_element_load_state(
            const_element_loads,
            pattern_element_loads,
            final_load_scale,
            typed_elements,
            elem_id_to_index,
            ndm,
            ndf,
        )
        var F_int_reaction: List[Float64] = []
        var F_ext_reaction: List[Float64] = []
        if has_reaction_recorder:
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
                final_element_load_state.element_loads,
                final_element_load_state.elem_load_offsets,
                final_element_load_state.elem_load_pool,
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
            )
            F_ext_reaction = final_F.copy()
        var envelope_files: List[String] = []
        var envelope_min: List[List[Float64]] = []
        var envelope_max: List[List[Float64]] = []
        var envelope_abs: List[List[Float64]] = []
        for r in range(len(recorders)):
            var rec = recorders[r]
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
                            if rec.time_series_tag >= 0:
                                var ts_index = find_time_series_input(
                                    time_series, rec.time_series_tag
                                )
                                if ts_index < 0:
                                    abort("recorder time series not found")
                                value += eval_time_series_input(
                                    time_series[ts_index],
                                    0.0,
                                    time_series_values,
                                    time_series_times,
                                )
                        values[j] = value
                    var filename = rec.output + "_node" + String(node_id) + ".out"
                    if rec.type_tag == RecorderTypeTag.NodeDisplacement:
                        var file_path = output_file_path(out_dir, filename)
                        file_path.write_text(_format_values_line(values))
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
                    var file_path = output_file_path(
                        out_dir, rec.output + "_ele" + String(elem_id) + ".out"
                    )
                    file_path.write_text(_format_values_line(values))
            elif rec.type_tag == RecorderTypeTag.ElementForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var f_elem = _element_force_global_for_recorder(
                        elem_index,
                        elem,
                        ndf,
                        u,
                        final_element_load_state.element_loads,
                        final_element_load_state.elem_load_offsets,
                        final_element_load_state.elem_load_pool,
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
                        frame3d_scratch,
                    )
                    var line = _format_values_line(f_elem)
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    var file_path = output_file_path(out_dir, filename)
                    file_path.write_text(line)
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
                        final_element_load_state.element_loads,
                        final_element_load_state.elem_load_offsets,
                        final_element_load_state.elem_load_pool,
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
                        frame3d_scratch,
                        shell_cache,
                        rec.local_element_response,
                    )
                    var filename = rec.output + "_ele" + String(elem_id) + ".out"
                    var file_path = output_file_path(out_dir, filename)
                    file_path.write_text(_format_values_line(values))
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
                    var file_path = output_file_path(out_dir, filename)
                    file_path.write_text(_format_values_line(values))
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
                    var file_path = output_file_path(out_dir, filename)
                    file_path.write_text(_format_values_line(values))
            elif rec.type_tag == RecorderTypeTag.NodeReaction:
                for nidx in range(rec.node_count):
                    var node_id = recorder_nodes_pool[rec.node_offset + nidx]
                    var i = id_to_index[node_id]
                    var values: List[Float64] = []
                    values.resize(rec.dof_count, 0.0)
                    for j in range(rec.dof_count):
                        var dof = recorder_dofs_pool[rec.dof_offset + j]
                        require_dof_in_range(dof, ndf, "recorder")
                        var idx = node_dof_index(i, dof, ndf)
                        values[j] = F_int_reaction[idx] - F_ext_reaction[idx]
                    var filename = rec.output + "_node" + String(node_id) + ".out"
                    var file_path = output_file_path(out_dir, filename)
                    file_path.write_text(_format_values_line(values))
            elif rec.type_tag == RecorderTypeTag.Drift:
                var i_node = rec.i_node
                var j_node = rec.j_node
                var value = _drift_value(rec, typed_nodes, id_to_index, ndf, u)
                var filename = rec.output + "_i" + String(i_node) + "_j" + String(j_node) + ".out"
                var file_path = output_file_path(out_dir, filename)
                file_path.write_text(_format_values_line([value]))
            elif rec.type_tag == RecorderTypeTag.EnvelopeElementForce:
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    var elem = typed_elements[elem_index].copy()
                    var f_elem = _element_force_global_for_recorder(
                        elem_index,
                        elem,
                        ndf,
                        u,
                        final_element_load_state.element_loads,
                        final_element_load_state.elem_load_offsets,
                        final_element_load_state.elem_load_pool,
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
                        frame3d_scratch,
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
                        final_element_load_state.element_loads,
                        final_element_load_state.elem_load_offsets,
                        final_element_load_state.elem_load_pool,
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
                        frame3d_scratch,
                        shell_cache,
                        rec.local_element_response,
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
                            final_element_load_state.element_loads,
                            final_element_load_state.elem_load_offsets,
                            final_element_load_state.elem_load_pool,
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
                        var file_path = output_file_path(out_dir, filename)
                        file_path.write_text(_format_values_line(values))
            elif rec.type_tag != RecorderTypeTag.ModalEigen:
                abort("unsupported recorder type")
        for i in range(len(envelope_files)):
            var line = String()
            line += _format_values_line(envelope_min[i])
            line += _format_values_line(envelope_max[i])
            line += _format_values_line(envelope_abs[i])
            var file_path = output_file_path(out_dir, envelope_files[i])
            file_path.write_text(line)

    var t2 = Int(perf_counter_ns())
    var total_us = (t2 - t0) // 1000
    var output_write_us = (t2 - t_solve_end) // 1000
    var predictor_section_eval_us = runtime_metrics.predictor_section_eval_ns // 1000
    var corrector_section_eval_us = runtime_metrics.corrector_section_eval_ns // 1000
    var local_flexibility_accumulation_us = (
        runtime_metrics.local_flexibility_accumulation_ns // 1000
    )
    var local_3x3_solve_us = runtime_metrics.local_3x3_solve_ns // 1000
    var local_commit_revert_us = runtime_metrics.local_commit_revert_ns // 1000
    var element_state_update_ns = (
        runtime_metrics.predictor_section_eval_ns
        + runtime_metrics.corrector_section_eval_ns
        + runtime_metrics.local_flexibility_accumulation_ns
        + runtime_metrics.local_3x3_solve_ns
        + runtime_metrics.local_commit_revert_ns
    )
    var element_state_update_us = element_state_update_ns // 1000
    var phase_json = String()
    phase_json += "{\n"
    phase_json += '  "case_load_parse_us": ' + String(safe_case_load_us) + ",\n"
    phase_json += '  "model_build_dof_map_us": ' + String(model_build_dof_map_us) + ",\n"
    phase_json += '  "analysis_us": ' + String(analysis_us) + ",\n"
    phase_json += '  "element_state_update_us": ' + String(element_state_update_us) + ",\n"
    phase_json += '  "predictor_section_eval_us": ' + String(predictor_section_eval_us) + ",\n"
    phase_json += '  "corrector_section_eval_us": ' + String(corrector_section_eval_us) + ",\n"
    phase_json += (
        '  "local_flexibility_accumulation_us": '
        + String(local_flexibility_accumulation_us)
        + ",\n"
    )
    phase_json += '  "local_3x3_solve_us": ' + String(local_3x3_solve_us) + ",\n"
    phase_json += '  "local_commit_revert_us": ' + String(local_commit_revert_us) + ",\n"
    phase_json += '  "solve_total_us": ' + String(analysis_us) + ",\n"
    phase_json += (
        '  "global_nonlinear_iterations": '
        + String(runtime_metrics.global_nonlinear_iterations)
        + ",\n"
    )
    phase_json += (
        '  "local_force_beam_column_iterations": '
        + String(runtime_metrics.local_force_beam_column_iterations)
        + ",\n"
    )
    phase_json += (
        '  "subdivision_fallback_iterations": '
        + String(runtime_metrics.subdivision_fallback_iterations)
        + ",\n"
    )
    phase_json += (
        '  "tangent_factorizations": ' + String(runtime_metrics.tangent_factorizations) + ",\n"
    )
    phase_json += '  "gpu_factorizations": ' + String(gpu_factors) + ",\n"
    phase_json += '  "section_evaluations": ' + String(runtime_metrics.section_evaluations) + ",\n"
    phase_json += '  "active_bandwidth": ' + String(runtime_metrics.active_bandwidth) + ",\n"
    phase_json += '  "active_nnz": ' + String(runtime_metrics.active_nnz) + ",\n"
    phase_json += '  "active_profile_size": ' + String(runtime_metrics.active_profile_size) + ",\n"
    phase_json += '  "output_write_us": ' + String(output_write_us) + ",\n"
    phase_json += '  "total_case_us": ' + String(total_us) + ",\n"
    if runtime_metrics.enabled:
        phase_json += (
            '  "shell_compute_us": ' + String(runtime_metrics.shell_compute_ns // 1000) + ",\n"
        )
        phase_json += (
            '  "shell_scatter_us": ' + String(runtime_metrics.shell_scatter_ns // 1000) + ",\n"
        )
    phase_json += '  "element_type_timing_us": {\n'
    var need_elem_comma = False
    for element_type in range(len(runtime_metrics.element_type_total_ns)):
        var total_type_us = runtime_metrics.element_type_total_ns[element_type] // 1000
        var type_name = _profile_metrics_element_type_name(element_type)
        if total_type_us <= 0 or type_name == "":
            continue
        if need_elem_comma:
            phase_json += ",\n"
        phase_json += '    "' + type_name + '": ' + String(total_type_us)
        need_elem_comma = True
    phase_json += "\n  },\n"
    phase_json += '  "element_type_call_counts": {\n'
    need_elem_comma = False
    for element_type in range(len(runtime_metrics.element_type_call_counts)):
        var total_calls = runtime_metrics.element_type_call_counts[element_type]
        var type_name = _profile_metrics_element_type_name(element_type)
        if total_calls <= 0 or type_name == "":
            continue
        if need_elem_comma:
            phase_json += ",\n"
        phase_json += '    "' + type_name + '": ' + String(total_calls)
        need_elem_comma = True
    phase_json += "\n  }\n"
    phase_json += "}\n"
    var phase_path = output_file_path(out_dir, "phase_times_us.json")
    phase_path.write_text(phase_json)
    _write_run_progress(progress_path, "completed", analysis_type, 0, 0, 0, 0)

    if do_profile:
        _append_event(events, events_need_comma, "C", frame_output, total_us)
        _append_event(events, events_need_comma, "C", frame_total, total_us)
        _write_speedscope(profile_path, frames, events, total_us)


def _supports_gpu_factorization(analysis: AnalysisInput) -> Bool:
    return analysis.type_tag != AnalysisTypeTag.ModalEigen and (
        analysis.system_tag == AnalysisSystemTag.SparseSYM
        or analysis.system_tag == AnalysisSystemTag.SuperLU
        or analysis.system_tag == AnalysisSystemTag.UmfPack
    )


def run_case_from_native_source(
    doc: JsonDocument,
    source_info: CaseSourceInfo,
    output_path: String,
    profile_path: String,
    case_load_us: Int,
    include_recorders: Bool,
    session: Bool = False,
    backend: String = "",
    explain_backend: Bool = False,
) raises:
    var step_result = SessionProgress(session)
    run_case_document(
        doc,
        source_info,
        output_path,
        profile_path,
        case_load_us,
        include_recorders,
        step_result,
        backend,
        explain_backend,
    )
    if session:
        step_result.acknowledge()


def run_case_document(
    doc: JsonDocument,
    source_info: CaseSourceInfo,
    output_path: String,
    profile_path: String,
    case_load_us: Int,
    include_recorders: Bool,
    mut step_result: SessionProgress,
    backend: String = "",
    explain_backend: Bool = False,
) raises:
    precheck_case_input_native(doc, include_recorders)
    var input = parse_case_input_native_from_source(doc, source_info, include_recorders)
    run_typed_case(
        input^,
        source_info,
        output_path,
        profile_path,
        case_load_us,
        step_result,
        backend,
        explain_backend,
    )


def run_typed_case(
    var input: CaseInput,
    source_info: CaseSourceInfo,
    output_path: String,
    profile_path: String,
    case_load_us: Int,
    mut step_result: SessionProgress,
    backend: String = "",
    explain_backend: Bool = False,
) raises:
    var supports_gpu = _supports_gpu_factorization(input.analysis)
    if input.analysis.type_tag == AnalysisTypeTag.Staged:
        supports_gpu = len(input.stages) > 0
        for stage in input.stages:
            supports_gpu = supports_gpu and _supports_gpu_factorization(stage.analysis)

    if backend == "gpu":
        if not supports_gpu:
            raise Error(
                "GPU backend requires SparseSYM, SuperLU, or UmfPack in every stage "
                "(modal eigen analysis uses the CPU)"
            )
        require_gpu_backend()
        input.analysis.gpu_requested = True
        for i in range(len(input.stages)):
            input.stages[i].analysis.gpu_requested = True

    var explain = explain_backend or getenv("STRUT_VERBOSE") == "1" and backend != ""
    if explain:
        if backend == "gpu":
            print("Backend requested for", output_path, "- GPU symmetric sparse LDLT")
        elif backend == "cpu":
            print("Backend requested for", output_path, "- CPU")
        elif not supports_gpu:
            print("Backend selected for", output_path, "- CPU. Analysis needs a CPU solver.")
        elif len(input.nodes) * input.model.ndf < 256:
            print(
                "Backend selected for", output_path, "- CPU. Model has fewer than 256 nodal DOFs."
            )
        elif backend == "auto":
            print(
                "Backend selected for",
                output_path,
                "- CPU. No validated automatic GPU rule for this solver.",
            )
        else:
            print(
                "Backend selected for",
                output_path,
                (
                    "- CPU by default. You can benchmark --backend gpu for a large symmetric sparse"
                    " case."
                ),
            )
    run_case_input(
        input^, output_path, profile_path, case_load_us, step_result, source_info, backend, explain
    )


def run_case_session(backend: String = "", explain_backend: Bool = False) raises:
    var protocol = SessionProtocol(True)
    while True:
        var line = protocol.read_line()
        if line == "":
            return
        var doc = protocol.decode(line)
        var root = doc.root_index
        var op = _json_get_string(doc, root, "op", "")
        if op != "open" and op != "solve":
            protocol.reply('{"error":"expected a session open or solve command"}')
            continue
        var output_path = _json_get_string(doc, root, "output_path", "")
        if output_path == "":
            protocol.reply('{"error":"missing session output path"}')
            continue
        var source_info = CaseSourceInfo(
            _json_get_string(doc, root, "source_path", ""),
            _json_get_string(doc, root, "source_dir", ""),
        )
        var step_result = SessionProgress(False)
        if op == "open":
            swap(step_result.protocol, protocol)
            step_result.enabled = True
        run_case_document(
            doc, source_info, output_path, "", 0, True, step_result, backend, explain_backend
        )
        if step_result.enabled:
            swap(step_result.protocol, protocol)
        protocol.reply('{"status":0}')
