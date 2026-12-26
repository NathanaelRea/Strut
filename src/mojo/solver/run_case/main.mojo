from solver.run_case.analysis.transient_window import TransientWindow
from tuning.gpu import GPU_SPARSE_MIN_DOFS
from solver.assembly.shell_plan import ShellPlan
from solver.run_case.analysis.auto_constraints import prepare_auto_constraints
from solver.run_case.helpers import _collapse_load_keeping_restrained
from solver.run_case.truss_material_update import apply_truss_material_update
from solver.run_case.session import RecorderSeed
from solver.run_case.analysis.beam_sensitivity import update_beam_sensitivity_section
from materials.von_papa_damage import von_papa_parameter
from materials import uniaxial_commit_all
from solver.run_case.recorder import RecorderMode, RecorderSampler
from solver.run_case.recorder import RecorderTarget, recorder_filename, sample_explicit_displacement
from solver.run_case.recorder.node_reaction import dynamic_reaction_error
from solver.assembly.context import ActiveElementLoadState, SparseStageStorage
from elements import ForceBeamColumn2dScratch
from elements.asd_absorbing_boundary import BoundaryVector
from solver.assembly.frame3d_scratch import Frame3dAssemblyScratch
from solver.run_case.analysis.transient_state import TransientState
from std.collections import List, Set
from std.os import abort, getenv
from std.pathlib import Path
from std.time import perf_counter_ns

from solver.assembly import assemble_internal_forces_typed_soa
from solver.dof import node_dof_index, require_dof_in_range
from solver.reorder import uses_single_rank_graph_numberer, single_rank_equations
from strut_gpu import require_gpu_backend
from solver.profile import (
    AnalysisProfile,
    PROFILE_BUILD,
    _profile_enabled,
    _profile_metrics_element_type_name,
    linear_kernel_name,
    linear_system_name,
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
    NodalLoadInput,
    PrescribedPressureInput,
    NodeInput,
    RecorderInput,
    RayleighInput,
    StageInput,
    _json_get_string,
    parse_case_input_native_from_source,
)
from solver.run_case.helpers import (
    _enforce_mpc_values,
    _has_recorder_type,
    _write_run_progress,
    _write_run_progress_throttled,
)
from strut_io import CaseSourceInfo, make_output_dir, output_file_path
from json_native import JsonDocument
from solver.run_case.load_state import (
    StageLoads,
    append_scaled_element_loads,
    build_active_nodal_load,
)
from materials.uniaxial.core import CoupledForceHistory, UniMaterialState
from solver.run_case.loader import (
    _remap_compact_index_or_abort,
    load_case_state_from_input,
    remap_fiber_recorder_materials,
)
from solver.run_case.precheck import precheck_case_input_native
from solver.run_case.quad_stage_domain import QuadStageDomain, last_structural_row
from solver.run_case.recorder_sink import RecorderStageCallback
from solver.run_case.session import (
    SessionProtocol,
    SessionProgress,
)
from solver.time_series import TimeSeriesInput, find_time_series_input
from tag_types import (
    ConstraintHandlerTag,
    AnalysisTypeTag,
    AnalysisSystemTag,
    ElementTypeTag,
    IntegratorTypeTag,
    PatternTypeTag,
    RecorderTypeTag,
    TimeSeriesTypeTag,
    UniMaterialTypeTag,
)

comptime _GPU_SYSTEM_ERROR = (
    "GPU backend requires SparseSYM, SuperLU, or UmfPack in every stage "
    "(modal eigen analysis uses the CPU)"
)


def _use_linear_transient_driver(
    analysis_type_tag: Int,
    analysis: AnalysisInput,
    supports_linear_transient_fast_path: Bool,
    has_boundary_dynamics: Bool,
    has_lysmer_triangles: Bool,
    rayleigh: RayleighInput,
) -> Bool:
    return (
        (
            analysis_type_tag == AnalysisTypeTag.TransientLinear
            or (
                analysis_type_tag == AnalysisTypeTag.TransientNonlinear
                and supports_linear_transient_fast_path
                and len(analysis.supplemental.support_motions) == 0
                and len(analysis.supplemental.pattern_displacements) == 0
                and len(analysis.supplemental.released_fixities) == 0
                and analysis.constraints_tag != ConstraintHandlerTag.Penalty
                and len(analysis.supplemental.modal_damping) == 0
            )
        )
        and not has_boundary_dynamics
        and not has_lysmer_triangles
        and not rayleigh.has_regional_damping()
        and not analysis.variable_time_step
        and uses_default_newmark(analysis)
    )


def _add_envelope_files(
    mut files: Set[String],
    recorders: List[RecorderInput],
    nodes: List[Int],
    elements: List[Int],
):
    for recorder in recorders:
        if recorder.type_tag in [
            RecorderTypeTag.EnvelopeNodeDisplacement,
            RecorderTypeTag.EnvelopeNodeAcceleration,
        ]:
            for i in range(recorder.node_offset, recorder.node_offset + recorder.node_count):
                files.add(recorder_filename[RecorderTarget.Node](recorder.output, nodes[i]))
            if recorder.query_time and recorder.node_count > 0:
                files.add(recorder.output + "_time.out")
        elif recorder.type_tag in [
            RecorderTypeTag.EnvelopeElementForce,
            RecorderTypeTag.EnvelopeElementLocalForce,
        ]:
            for i in range(
                recorder.element_offset, recorder.element_offset + recorder.element_count
            ):
                files.add(recorder_filename[RecorderTarget.Element](recorder.output, elements[i]))
            if recorder.query_time and recorder.element_count > 0:
                files.add(recorder.output + "_time.out")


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


def _apply_lagrange_sp_loads(
    entries: Dict[Tuple[Int, Int], Int],
    constraints: List[NodalLoadInput],
    node_indices: List[Int],
    ndf: Int,
    alpha: Float64,
    mut force: List[Float64],
) raises:
    if len(entries) == 0:
        return
    for key in entries.keys():
        force[node_dof_index(node_indices[entries[key]], 1, ndf)] = 0.0
    for sp in constraints:
        var key = (sp.node, sp.dof)
        if key not in entries:
            raise Error("cannot add a Lagrange SP to an open analysis domain")
        var dof = node_dof_index(node_indices[entries[key]], 1, ndf)
        force[dof] += alpha * sp.value


def _zero_nodal_force_vector(total_dofs: Int) -> List[Float64]:
    var F_stage: List[Float64] = []
    F_stage.resize(total_dofs, 0.0)
    return F_stage^


def _append_time_series(
    series: List[TimeSeriesInput],
    values: List[Float64],
    times: List[Float64],
    mut time_series: List[TimeSeriesInput],
    mut time_series_values: List[Float64],
    mut time_series_times: List[Float64],
) raises:
    var values_offset = len(time_series_values)
    var time_offset = len(time_series_times)
    for value in values:
        time_series_values.append(value)
    for time in times:
        time_series_times.append(time)

    for entry in series:
        var ts = entry
        var existing = find_time_series_input(time_series, ts.tag)
        ts.values_offset += values_offset
        ts.time_offset += time_offset
        if existing < 0:
            time_series.append(ts)
        elif ts.replaces_tag or (
            ts.type_tag == TimeSeriesTypeTag.DiscretizedRandomProcess
            and time_series[existing].type_tag == ts.type_tag
        ):
            time_series[existing] = ts
        else:
            abort("duplicate time_series tag in staged analysis")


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
    recorder_stage: Optional[RecorderStageCallback] = None,
) raises:
    var session = step_result.enabled
    var out_dir = Path(output_path)
    if not session and not modal_query:
        make_output_dir(output_path)
    var transient_window = TransientWindow()
    transient_window.configure(output_path, session or Bool(modal_query))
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
    var profile = AnalysisProfile(_profile_enabled(profile_path), t0)
    ref runtime_metrics = profile.metrics
    _write_run_progress(progress_path, "loading", "case", 0, 0, 0, 0)
    var progress_last_ns = Int(perf_counter_ns())
    if replay != "" and replay != "1":
        # The `progress` and `hs-window` replays read the failed step back.
        progress_last_ns = -1

    profile.start(safe_case_load_us)

    var root_sp_constraints = input.pattern.sp_constraints.copy()
    var embedded_1d = input.model.embedded_1d
    var state = load_case_state_from_input(input^, progress_path, step_result.recording_only)
    if state.analysis.constraints_tag == ConstraintHandlerTag.Auto:
        prepare_auto_constraints(state.model, state.domain, state.analysis.auto_constraints)

    var ndm = state.model.assembly.ndm
    var ndf = state.model.assembly.ndf
    ref typed_nodes = state.model.assembly.typed_nodes
    ref typed_elements = state.model.assembly.typed_elements
    var total_dofs = state.model.total_dofs
    ref analysis = state.analysis
    ref analysis_type = state.analysis_type
    var analysis_type_tag = state.analysis_type_tag
    var steps = state.steps
    var modal_num_modes = state.modal_num_modes
    var has_transformation_mpc = state.model.has_transformation_mpc
    var supports_linear_transient_fast_path = state.supports_linear_transient_fast_path
    var has_boundary_dynamics = (
        len(state.domain.assembly.shell_cache.asd_boundaries) > 0
        or len(state.domain.assembly.shell_cache.pml_elements) > 0
        or len(state.domain.assembly.shell_cache.acoustic_boundaries) > 0
    )
    var has_lysmer_triangles = len(state.domain.assembly.shell_cache.lysmer_triangles) > 0
    ref time_series = state.model.time_series
    ref time_series_values = state.model.time_series_values
    ref time_series_times = state.model.time_series_times
    var rayleigh_alpha_m = state.rayleigh_alpha_m
    var rayleigh_beta_k = state.rayleigh_beta_k
    var rayleigh_beta_k_init = state.rayleigh_beta_k_init
    var rayleigh_beta_k_comm = state.rayleigh_beta_k_comm
    ref rayleigh = state.rayleigh
    ref recorder_nodes_pool = state.model.recorder_nodes_pool
    ref recorder_elements_pool = state.model.recorder_elements_pool
    ref recorder_dofs_pool = state.model.recorder_dofs_pool
    ref recorder_modes_pool = state.model.recorder_modes_pool
    ref recorder_sections_pool = state.model.recorder_sections_pool
    ref recorders = state.model.recorders
    ref stages = state.stages
    if analysis_type_tag in [AnalysisTypeTag.TransientLinear, AnalysisTypeTag.TransientNonlinear]:
        var error = dynamic_reaction_error(state.model, recorders, rayleigh)
        if error:
            raise Error(error)

    ref id_to_index = state.model.assembly.id_to_index
    ref typed_sections_by_id = state.model.assembly.typed_sections_by_id
    ref typed_materials_by_id = state.model.assembly.typed_materials_by_id
    var private_truss_materials = Dict[Int, Int]()
    ref uniaxial_defs = state.model.assembly.uniaxial_defs
    ref uniaxial_state_defs = state.model.assembly.uniaxial_state_defs
    ref uniaxial_states = state.domain.assembly.uniaxial_states
    ref fiber_section_defs = state.domain.assembly.fiber_section_defs
    ref fiber_section_cells = state.model.assembly.fiber_section_cells
    ref fiber_section_index_by_id = state.model.assembly.fiber_section_index_by_id
    ref fiber_section3d_defs = state.domain.assembly.fiber_section3d_defs
    # Batch recorders are known up front. A live query can arrive after any commit.
    # Device histories are private to a complete nonlinear batch. A session,
    # element recorder or a later change of topology may need host histories.
    if backend == "gpu" and not session and not state.element_loads:
        var supported = analysis_type_tag in [
            AnalysisTypeTag.StaticNonlinear,
            AnalysisTypeTag.TransientNonlinear,
            AnalysisTypeTag.Staged,
        ]
        for stage in stages:
            if (
                stage.analysis.type_tag
                not in [AnalysisTypeTag.StaticNonlinear, AnalysisTypeTag.TransientNonlinear]
                or stage.element_loads
                or stage.constant_element_loads
                or stage.additional_plain_patterns
                or stage.has_initial_state_reset
                or stage.capture_initial_state
                or stage.removed_nodes
                or stage.removed_elements
                or stage.material_stages
            ):
                supported = False
        for recorder in recorders:
            if recorder.element_count:
                supported = False
        state.domain.assembly.shell_cache.shell.gpu_shells.pending = (
            supported and ShellPlan.enabled(4 * len(state.model.assembly.shell_elem_indices))
        )
        state.domain.assembly.gpu_fibers.pending = supported and getenv("STRUT_GPU_STEEL") != "0"

    var track_beam_energy = session and step_result.track_energy
    var track_fiber_energy = session and step_result.track_energy
    for recorder in recorders:
        track_beam_energy = (
            track_beam_energy or recorder.local_element_response == "beamLocal energy"
        )
        track_fiber_energy = (
            track_fiber_energy
            or recorder.continuum_response == "energy"
            or recorder.continuum_response.endswith(" energy")
        )
    for i in range(len(fiber_section_defs)):
        fiber_section_defs[i].track_beam_energy = track_beam_energy
        fiber_section_defs[i].track_fiber_energy = track_fiber_energy
    for i in range(len(fiber_section3d_defs)):
        fiber_section3d_defs[i].track_beam_energy = track_beam_energy
        fiber_section3d_defs[i].track_fiber_energy = track_fiber_energy
    ref fiber_section3d_cells = state.model.assembly.fiber_section3d_cells
    ref fiber_section3d_index_by_id = state.model.assembly.fiber_section3d_index_by_id
    ref layered_shell_section_defs = state.model.assembly.layered_shell_section_defs
    ref shell_cache = state.domain.assembly.shell_cache
    ref frame3d_scratch = state.domain.frame3d_scratch
    ref elem_id_to_index = state.model.assembly.elem_id_to_index
    ref elem_dof_offsets = state.model.assembly.elem_dof_offsets
    ref elem_dof_pool = state.model.assembly.elem_dof_pool
    ref elem_node_offsets = state.model.assembly.elem_node_offsets
    ref elem_node_pool = state.model.assembly.elem_node_pool
    ref frame2d_elem_indices = state.model.assembly.frame2d_elem_indices
    ref zero_length_elem_indices = state.model.assembly.zero_length_elem_indices
    ref two_node_link_elem_indices = state.model.assembly.two_node_link_elem_indices
    ref quad_elem_indices = state.model.assembly.quad_elem_indices
    ref elem_uniaxial_offsets = state.model.assembly.elem_uniaxial_offsets
    ref elem_uniaxial_counts = state.model.assembly.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = state.model.assembly.elem_uniaxial_state_ids
    ref force_basic_offsets = state.model.assembly.force_basic_offsets
    ref force_basic_counts = state.model.assembly.force_basic_counts
    ref force_basic_q = state.domain.assembly.force_basic_q
    ref F_pattern = state.F_total
    _apply_lagrange_sp_loads(
        state.model.assembly.lagrange_pattern_sp,
        root_sp_constraints,
        id_to_index,
        ndf,
        state.domain.assembly.lagrange_sp,
        F_pattern,
    )
    ref constrained = state.model.constrained
    ref free = state.model.free
    ref free_index = state.model.free_index
    ref mpc_row_offsets = state.model.mpc_row_offsets
    ref mpc_dof_pool = state.model.mpc_dof_pool
    ref mpc_coeff_pool = state.model.mpc_coeff_pool
    ref mpc_slave_dof = state.model.mpc_slave_dof
    ref analysis_integrator_targets_pool = state.analysis_integrator_targets_pool
    ref analysis_solver_chain_pool = state.analysis_solver_chain_pool
    var loads = StageLoads(
        Pointer(to=state.model).as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
        state.pattern_type,
        state.pattern_type_tag,
        state.ts_index,
        [],
        [],
        [],
        _zero_nodal_force_vector(total_dofs),
        [],
        [],
    )
    if analysis_type_tag == AnalysisTypeTag.Staged:
        loads.excitations = state.uniform_excitations.copy()
        loads.pattern_elements = state.element_loads.copy()
        loads.pattern_nodal = state.F_total.copy()
    else:
        swap(loads.excitations, state.uniform_excitations)
        swap(loads.pattern_elements, state.element_loads)
        swap(loads.pattern_nodal, state.F_total)

    ref u = state.domain.u
    u.resize(total_dofs, 0.0)
    state.domain.transient_state = TransientState(total_dofs, len(recorders))
    ref transient_state = state.domain.transient_state
    var transient_output_files: List[String] = []
    var transient_output_buffers: List[String] = []
    var static_output_files: List[String] = []
    var static_output_buffers: List[String] = []

    var t_solve_start = Int(perf_counter_ns())
    var model_build_dof_map_us = (t_solve_start - t_start) // 1000
    profile.start_solve(t_solve_start)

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
            state.model,
            state.domain,
            profile,
            loads,
            analysis,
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
                state.model,
                state.domain,
                profile,
                analysis,
                steps,
                loads,
                analysis_solver_chain_pool,
                frame2d_elem_indices,
                quad_elem_indices,
                penalty_sp[0],
                penalty_sp[1],
                free,
                free_index,
                recorders,
                static_output_files,
                static_output_buffers,
                progress_path,
                1,
                1,
                progress_last_ns,
                constrained,
                step_result,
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
                state.model,
                state.domain,
                profile,
                analysis,
                steps,
                loads,
                analysis_integrator_targets_pool,
                analysis_solver_chain_pool,
                penalty_sp[0],
                penalty_sp[1],
                recorders,
                static_output_files,
                static_output_buffers,
                progress_path,
                1,
                1,
                progress_last_ns,
                step_result,
                committed_rayleigh=rayleigh_beta_k_comm != 0.0,
            )
        else:
            abort("unsupported static_nonlinear integrator: " + integrator_type)
    elif _use_linear_transient_driver(
        analysis_type_tag,
        analysis,
        supports_linear_transient_fast_path,
        has_boundary_dynamics,
        has_lysmer_triangles,
        rayleigh,
    ):
        run_transient_linear[record_events=PROFILE_BUILD](
            state.model,
            state.domain,
            profile,
            analysis,
            steps,
            loads,
            rayleigh_alpha_m,
            rayleigh_beta_k,
            rayleigh_beta_k_init,
            rayleigh_beta_k_comm,
            transient_output_files,
            transient_output_buffers,
            step_result,
            transient_window,
        )
    elif analysis_type_tag == AnalysisTypeTag.TransientNonlinear or (
        analysis_type_tag == AnalysisTypeTag.TransientLinear
        and (
            has_boundary_dynamics
            or has_lysmer_triangles
            or rayleigh.has_regional_damping()
            or analysis.variable_time_step
            or not uses_default_newmark(analysis)
        )
    ):
        var penalty_sp = _build_penalty_sp(
            state.penalty_sp_dofs, root_sp_constraints, id_to_index, typed_nodes, ndf
        )
        run_transient_nonlinear(
            state.model,
            state.domain,
            profile,
            analysis,
            List[PrescribedPressureInput](),
            penalty_sp[0],
            penalty_sp[1],
            steps,
            loads,
            analysis_solver_chain_pool,
            rayleigh,
            rayleigh_alpha_m,
            rayleigh_beta_k,
            rayleigh_beta_k_init,
            rayleigh_beta_k_comm,
            transient_output_files,
            transient_output_buffers,
            progress_path,
            1,
            1,
            progress_last_ns,
            step_result,
            transient_window,
        )
    elif analysis_type_tag == AnalysisTypeTag.Staged:
        var stage_sp_constraints = root_sp_constraints.copy()
        var had_plain_sp = False
        var active_auto_options = state.analysis.auto_constraints
        var stage_rayleigh_alpha_m = rayleigh_alpha_m
        var stage_rayleigh_beta_k = rayleigh_beta_k
        var stage_rayleigh_beta_k_init = rayleigh_beta_k_init
        var stage_rayleigh_beta_k_comm = rayleigh_beta_k_comm
        var stage_rayleigh = rayleigh.copy()
        step_result.applied_rayleigh = stage_rayleigh
        var committed_pattern_scale = 0.0
        # The frozen loads are the baseline for each command. The active state
        # also retains the last command's stage-local constants for session queries.
        var frozen_nodal = loads.constant_nodal.copy()
        var frozen_elements: List[ElementLoadInput] = []
        var reduced_quad_domain = QuadStageDomain(
            quad_elem_indices, frame2d_elem_indices, free, free_index, constrained
        )
        var has_removed_entities = False
        var truss_only = len(state.model.assembly.truss_elem_indices) == len(typed_elements)
        var umfpack_last_rows: List[Int] = []

        var load_control_time = 0.0
        var load_control_step = 0.0
        var load_control_iterations = -1
        var last_load_control_stage = -2
        var last_load_control_series = -1

        if session:
            step_result.source = source_info
            step_result.recorder_output_path = output_path
            step_result.model = (
                Pointer(to=state.model).as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
            )
            step_result.bind_loads(loads)
            step_result.acknowledge(opened=True)
        var stage_idx = -1
        var session_stage = StageInput()
        while session or stage_idx + 1 < len(stages):
            var stage: StageInput
            var replaced_system = False
            if session:
                var command = step_result.read(replay_time)
                var op = command.query.operation
                if op == "discard":
                    return
                if op == "initializeWallTangents":
                    for tag in command.observation_tags:
                        if 0 <= tag < len(elem_id_to_index) and elem_id_to_index[tag] >= 0:
                            var element = elem_id_to_index[tag]
                            if typed_elements[element].type == "SFI_MVLEM":
                                state.domain.assembly.initialize_sfi_mvlem_tangent(
                                    state.model.assembly, element
                                )
                    step_result.acknowledge()
                    continue
                if op == "updatePipeTemperatures":
                    for i in range(len(typed_elements)):
                        ref element = state.model.assembly.typed_elements[i]
                        if element.id in command.pipe_updates:
                            element.pipe = command.pipe_updates[element.id].copy()
                    step_result.acknowledge()
                    continue
                if op == "addPenaltyEqualDof":
                    var equality = command.penalty_equal_dof.take()
                    var retained = id_to_index[equality.retained_node]
                    var constrained_node = id_to_index[equality.constrained_node]
                    for i in range(len(equality.dofs)):
                        var dof = equality.dofs[i]
                        state.model.penalty_mp_rows.append_equality(
                            node_dof_index(retained, dof, ndf),
                            node_dof_index(constrained_node, dof, ndf),
                            equality.retained_displacement[i],
                            equality.constrained_displacement[i],
                        )
                    state.domain.assembly.sparse_stage_cache = SparseStageStorage()
                    step_result.modified_newton_backend = None
                    step_result.modified_newton_tangent_formed = False
                    step_result.acknowledge()
                    continue
                if op == "updateElementDomain":
                    var new_shifts = Dict[Int, SIMD[DType.float64, 4]]()
                    var valid = True
                    for index in state.model.assembly.truss_elem_indices:
                        ref element = typed_elements[index]
                        var delta = SIMD[DType.float64, 4](0.0)
                        var initial = element.truss_initial_displacement
                        if (
                            element.type == "truss"
                            and element.truss_use_initial_displacement
                            and initial == SIMD[DType.float64, 4](0.0)
                        ):
                            for d in range(ndm):
                                var first = node_dof_index(element.node_index_1, d + 1, ndf)
                                var second = node_dof_index(element.node_index_2, d + 1, ndf)
                                var tag1 = typed_nodes[element.node_index_1].id
                                var tag2 = typed_nodes[element.node_index_2].id
                                var u1 = (
                                    command.node_states[tag1][d] if tag1
                                    in command.node_states else u[first]
                                )
                                var u2 = (
                                    command.node_states[tag2][d] if tag2
                                    in command.node_states else u[second]
                                )
                                delta[d] = u2 - u1
                        var chord = delta
                        for end in range(2):
                            var node_index = (
                                element.node_index_1 if end == 0 else element.node_index_2
                            )
                            ref node = typed_nodes[node_index]
                            var coordinate = command.node_coordinates.get(
                                node.id, SIMD[DType.float64, 4](node.x, node.y, node.z, 0.0)
                            )
                            chord += coordinate if end == 1 else -coordinate
                        if not (chord * chord).reduce_add() > 0.0:
                            valid = False
                            break
                        if element.type == "truss":
                            new_shifts[index] = delta
                    if not valid:
                        step_result.acknowledge(error="zero-length truss after updateElementDomain")
                        continue
                    for index in new_shifts.keys():
                        var shift = new_shifts[index]
                        ref element = state.model.assembly.typed_elements[index]
                        element.truss_reference_shift = shift
                        element.truss_geometry_refreshed = True
                        element.truss_initial_displacement += shift
                    for tag in command.node_coordinates.keys():
                        var index = id_to_index[tag]
                        var coordinates = command.node_coordinates[tag]
                        ref assembly = state.model.assembly
                        assembly.typed_nodes[index].x = coordinates[0]
                        assembly.typed_nodes[index].y = coordinates[1]
                        assembly.typed_nodes[index].z = coordinates[2]
                        assembly.node_x[index] = coordinates[0]
                        assembly.node_y[index] = coordinates[1]
                        assembly.node_z[index] = coordinates[2]
                    step_result.acknowledge()
                    continue
                if op == "initializeNumbering":
                    var penalty = command.query.tag == ConstraintHandlerTag.Penalty
                    var lagrange_overlay = (
                        command.query.tag == ConstraintHandlerTag.Lagrange
                        and state.model.assembly.lagrange_overlay_node_start >= 0
                    )
                    var full_layout = penalty or lagrange_overlay
                    if uses_single_rank_graph_numberer(
                        command.query.section,
                        include_rcm=lagrange_overlay
                        or (penalty and len(state.model.penalty_mp_rows.blocks) > 0),
                    ):
                        var extra: List[Int] = []
                        if penalty:
                            extra = state.model.penalty_mp_rows.reordering_edges()
                        var parallel = single_rank_equations(
                            command.query.section,
                            typed_nodes,
                            typed_elements,
                            ndf,
                            free_index,
                            full_layout,
                            extra,
                        )
                        step_result.number_equations(
                            parallel[1], len(parallel[0]), command.query.tag
                        )
                    elif full_layout:
                        var numbers = List[Int](length=len(free_index), fill=-1)
                        var count = 0
                        for i in range(len(typed_nodes)):
                            for d in range(typed_nodes[i].ndf):
                                numbers[ndf * i + d] = count
                                count += 1
                        step_result.number_equations(numbers, count, command.query.tag)
                    else:
                        step_result.number_equations(free_index, len(free), command.query.tag)
                    step_result.acknowledge()
                    continue
                if op == "flush_recorders":
                    step_result.write_recorder_files(
                        transient_output_files, transient_output_buffers
                    )
                    step_result.acknowledge()
                    continue
                if op == "close":
                    step_result.write_recorder_files(
                        transient_output_files, transient_output_buffers
                    )
                    if (
                        step_result.callbacks
                        and backend == "gpu"
                        and getenv("STRUT_VERBOSE") == "1"
                    ):
                        print("GPU sparse LDLT factorizations:", runtime_metrics.gpu_factorizations)
                    return
                var answered = step_result.answer_query(
                    command.query,
                    replay_time,
                    committed_pattern_scale,
                    u,
                    transient_state.velocity,
                    transient_state.acceleration,
                    state.domain.assembly,
                    frame3d_scratch,
                )
                if answered:
                    continue
                if op in ["recordCurrent", "seedRecorders"]:
                    if command.recorder_seed:
                        var seed = command.recorder_seed.take()
                        for i in range(len(recorders)):
                            transient_state.next_sample_times[i] = seed.times.get(
                                recorders[i].output, 0.0
                            )
                    if op == "seedRecorders":
                        step_result.acknowledge()
                        continue
                    var sample_time = command.time.or_else(replay_time)
                    var sample_u = u.copy()
                    var sample_state = TransientState(total_dofs, len(recorders))
                    sample_state.velocity = transient_state.velocity.copy()
                    sample_state.acceleration = transient_state.acceleration.copy()
                    sample_state.next_sample_times = transient_state.next_sample_times.copy()
                    sample_state.stage = transient_state.stage
                    for tag in command.node_states.keys():
                        if tag < 0 or tag >= len(id_to_index) or id_to_index[tag] < 0:
                            continue
                        var node = id_to_index[tag]
                        ref values = command.node_states[tag]
                        var width = len(values) // 3
                        for component in range(width):
                            var dof = state.model.assembly.node_response_dof(node, component + 1)
                            sample_u[dof] = values[component]
                            sample_state.velocity[dof] = values[width + component]
                            sample_state.acceleration[dof] = values[2 * width + component]
                    var active = loads.elements_at(sample_time, committed_pattern_scale)
                    var local_scratch = ForceBeamColumn2dScratch()
                    var internal = assemble_internal_forces_typed_soa(
                        state.model.assembly,
                        state.domain.assembly,
                        active,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        1.0,
                        sample_u,
                        local_scratch,
                        frame3d_scratch,
                    )
                    var external = _zero_nodal_force_vector(total_dofs)
                    loads.plain_nodal_at(sample_time, committed_pattern_scale, external)
                    var sampler = RecorderSampler[RecorderMode.TransientNonlinear](
                        state.model,
                        recorders,
                        sample_state,
                    )
                    sampler.output.prepare_indexed_outputs(
                        state.model,
                        sample_state,
                        False,
                        local_scratch,
                        transient_output_files,
                        transient_output_buffers,
                    )
                    sampler.sample(
                        state.model,
                        state.domain.assembly,
                        sample_u,
                        sample_state,
                        frame3d_scratch,
                        active,
                        recorders,
                        sample_time,
                        transient_output_files,
                        transient_output_buffers,
                        internal,
                        external,
                        step_result.reaction_sample,
                        Bool(step_result.callbacks),
                        F_int=internal.copy(),
                        use_solver_internal_for_reaction=True,
                        rayleigh=step_result.applied_rayleigh,
                    )
                    sampler.output.finish(transient_output_files, transient_output_buffers, out_dir)
                    swap(transient_state.next_sample_times, sample_state.next_sample_times)
                    if command.steps == 0:
                        var times = Dict[String, Float64]()
                        for i in range(len(recorders)):
                            times[recorders[i].output] = transient_state.next_sample_times[i]
                        step_result.reply_recording(RecorderSeed(times^))
                    else:
                        step_result.reply_recording()
                    continue
                if op == "responseSpectrumAnalysis":
                    var index = command.query.section
                    if index < 0 or index >= len(step_result.modes.mode_shapes):
                        step_result.acknowledge(error="unknown response spectrum mode")
                        continue
                    var width = command.query.tag
                    var scale = command.time.or_else(0.0)
                    ref mode = step_result.modes.mode_shapes[index]
                    for node in range(state.model.assembly.node_count):
                        var count = min(width, state.model.assembly.typed_nodes[node].ndf)
                        for j in range(count):
                            if width != 6 or count != 4 or j != 3:
                                var dof = node * ndf + j
                                u[dof] = mode[dof] * scale
                    var active = loads.elements_at(replay_time, committed_pattern_scale)
                    var local_scratch = ForceBeamColumn2dScratch()
                    var internal = assemble_internal_forces_typed_soa(
                        state.model.assembly,
                        state.domain.assembly,
                        active,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        1.0,
                        u,
                        local_scratch,
                        frame3d_scratch,
                    )
                    uniaxial_commit_all(uniaxial_states)
                    shell_cache.shell.rebars.commit()
                    shell_cache.commit(replay_time, transient_state.velocity)
                    var external = _zero_nodal_force_vector(total_dofs)
                    loads.plain_nodal_at(replay_time, committed_pattern_scale, external)
                    var sampler = RecorderSampler[RecorderMode.TransientNonlinear](
                        state.model,
                        recorders,
                        transient_state,
                    )
                    sampler.output.prepare_indexed_outputs(
                        state.model,
                        transient_state,
                        False,
                        local_scratch,
                        transient_output_files,
                        transient_output_buffers,
                    )
                    sampler.sample(
                        state.model,
                        state.domain.assembly,
                        u,
                        transient_state,
                        frame3d_scratch,
                        active,
                        recorders,
                        replay_time,
                        transient_output_files,
                        transient_output_buffers,
                        internal,
                        external,
                        step_result.reaction_sample,
                        Bool(step_result.callbacks),
                        F_int=internal.copy(),
                        use_solver_internal_for_reaction=True,
                        rayleigh=step_result.applied_rayleigh,
                    )
                    sampler.output.finish(transient_output_files, transient_output_buffers, out_dir)
                    step_result.path_reference.clear()
                    step_result.reply_recording()
                    continue
                if op == "reset":
                    var supported = not has_removed_entities
                    for element in typed_elements:
                        supported = (
                            supported
                            and (
                                element.type_tag == ElementTypeTag.Truss
                                or element.type_tag == ElementTypeTag.ZeroLength
                                or element.type_tag == ElementTypeTag.ElasticBeamColumn2d
                                or element.type_tag == ElementTypeTag.ElasticBeamColumn3d
                                or (
                                    element.type_tag == ElementTypeTag.ForceBeamColumn2d
                                    and element.section >= 0
                                    and typed_sections_by_id[element.section].type
                                    == "ElasticSection2d"
                                )
                            )
                            and not element.actuator
                        )
                    if not supported:
                        step_result.acknowledge(error="unsupported reset for this element domain")
                        continue
                    for i in range(len(uniaxial_states)):
                        var reset = UniMaterialState(uniaxial_defs[uniaxial_state_defs[i]])
                        if reset.material_type in [
                            UniMaterialTypeTag.Steel01,
                            UniMaterialTypeTag.Concrete01,
                        ]:
                            reset.response_energy = uniaxial_states[i].response_energy
                        if uniaxial_states[i].coupled_force:
                            reset.coupled_force = CoupledForceHistory()
                        if uniaxial_states[i].gate_gap:
                            reset.gate_gap = SIMD[DType.float64, 2](0.0)
                        uniaxial_states[i] = reset^
                    for i in range(total_dofs):
                        u[i] = 0.0
                        transient_state.velocity[i] = 0.0
                        transient_state.acceleration[i] = 0.0
                    for i in range(len(force_basic_q)):
                        force_basic_q[i] = 0.0
                    frame3d_scratch = Frame3dAssemblyScratch()
                    replay_time = 0.0
                    load_control_time = 0.0
                    committed_pattern_scale = loads.plain_factor(replay_time)
                    for rec in recorders:
                        if rec.sink and rec.sink.value()[].envelope:
                            var sink = rec.sink.value()
                            for row in range(3):
                                for column in range(len(sink[].envelope_rows[row])):
                                    sink[].envelope_rows[row][column] = 0.0
                            sink[].envelope_reset = True
                    var reset_files = Set[String]()
                    _add_envelope_files(
                        reset_files,
                        recorders,
                        recorder_nodes_pool,
                        recorder_elements_pool,
                    )
                    for i in range(len(transient_output_files)):
                        if transient_output_files[i] in reset_files:
                            transient_output_buffers[i] = ""
                    var active = loads.elements_at(replay_time, committed_pattern_scale)
                    var scratch2d = ForceBeamColumn2dScratch()
                    _ = assemble_internal_forces_typed_soa(
                        state.model.assembly,
                        state.domain.assembly,
                        active,
                        frame2d_elem_indices,
                        quad_elem_indices,
                        1.0,
                        u,
                        scratch2d,
                        frame3d_scratch,
                    )
                    step_result.acknowledge()
                    continue
                if op == "setNodalMass":
                    if not state.model.set_nodal_mass(command.query.tag, command.nodal_mass):
                        step_result.acknowledge(error="unknown node or incompatible nodal mass")
                        continue
                    transient_state.hht = None
                    step_result.acknowledge()
                    continue
                if op == "updateTrussParameters":
                    for update in command.truss_parameter_updates:
                        if update.parameter == "trussArea":
                            var index = elem_id_to_index[update.element]
                            typed_elements[index].area = update.value
                            state.model.assembly.elem_area[index] = update.value
                            supports_linear_transient_fast_path = False
                            continue
                        apply_truss_material_update(
                            state.model.assembly,
                            state.domain.assembly,
                            private_truss_materials,
                            update,
                            u,
                            transient_state.velocity,
                        )
                    step_result.acknowledge()
                    continue
                if op == "setTime":
                    replay_time = command.time.or_else(replay_time)
                    step_result.acknowledge()
                    continue
                if op == "addFrozenNodalLoads":
                    var delta = loads.stage_nodal(
                        command.stage.value().loads, has_transformation_mpc
                    )
                    for i in range(total_dofs):
                        loads.constant_nodal[i] += delta[i]
                        frozen_nodal[i] += delta[i]
                    step_result.displacement_reference.clear()
                    step_result.path_reference.clear()
                    step_result.acknowledge()
                    continue
                if op == "loadConst":
                    step_result.path_reference.clear()
                    loads.fold(committed_pattern_scale, replay_time)
                    if not had_plain_sp:
                        stage_sp_constraints.clear()
                    frozen_nodal = loads.constant_nodal.copy()
                    frozen_elements = loads.constant_elements.copy()
                    committed_pattern_scale = 0.0
                    replay_time = command.time.or_else(replay_time)
                    step_result.acknowledge()
                    continue
                if op == "analyze" and backend == "gpu" and command.stage:
                    # Live domains receive their system and integrator with each analysis.
                    if not _supports_gpu_factorization(command.stage.unsafe_value().analysis):
                        step_result.acknowledge(error=_GPU_SYSTEM_ERROR)
                        continue
                    try:
                        require_gpu_backend()
                    except error:
                        step_result.acknowledge(error=String(error))
                        continue
                if command.recorders and (command.stage or op == "replaceRecorders"):
                    var recorder_input = command.recorders.take()
                    if len(recorder_input.time_series) > 0:
                        _append_time_series(
                            recorder_input.time_series,
                            recorder_input.time_series_values,
                            recorder_input.time_series_times,
                            time_series,
                            time_series_values,
                            time_series_times,
                        )
                    remap_fiber_recorder_materials(
                        recorder_input.recorders, state.recorder_material_by_id
                    )
                    var deadlines: Dict[String, Float64] = {}
                    for i in range(len(recorders)):
                        deadlines[recorders[i].output] = transient_state.next_sample_times[i]
                    swap(recorders, recorder_input.recorders)
                    swap(recorder_nodes_pool, recorder_input.recorder_nodes_pool)
                    swap(recorder_elements_pool, recorder_input.recorder_elements_pool)
                    swap(recorder_dofs_pool, recorder_input.recorder_dofs_pool)
                    swap(recorder_modes_pool, recorder_input.recorder_modes_pool)
                    swap(recorder_sections_pool, recorder_input.recorder_sections_pool)
                    transient_state.next_sample_times = []
                    for rec in recorders:
                        transient_state.next_sample_times.append(deadlines.get(rec.output, 0.0))
                if op == "replaceRecorders":
                    step_result.acknowledge()
                    continue
                if op == "repeat":
                    stage = session_stage
                    stage.reset_superlu_order = False
                    stage.analysis.steps = command.steps
                    stage.analysis.start_time = command.time.or_else(replay_time)
                    stage.resume_load_control = command.resume
                    if command.reset_algorithm_stats:
                        step_result.reset_algorithm_stats()
                elif op != "analyze" and op != "eigen":
                    step_result.acknowledge(error="unknown session command")
                    continue
                else:
                    if not command.stage:
                        step_result.acknowledge(error="missing stage")
                        continue
                    stage = command.stage.take()
                    stage.analysis.gpu_requested = op == "analyze" and backend == "gpu"
                    replaced_system = command.reset_system
                    for i in range(len(stage.material_stages)):
                        ref update = stage.material_stages[i]
                        update.material = _remap_compact_index_or_abort(
                            state.nd_material_alias.get(update.material, update.material),
                            state.material_index_by_raw_id,
                            "staged material",
                        )
                    for i in range(len(stage.nd_material_parameters)):
                        ref update = stage.nd_material_parameters[i]
                        if not von_papa_parameter(update.name):
                            update.material = _remap_compact_index_or_abort(
                                state.nd_material_alias.get(update.material, update.material),
                                state.material_index_by_raw_id,
                                "staged nD material",
                            )
                    if op == "analyze":
                        if not command.resume_integrator:
                            transient_state.explicit_half_velocity.clear()
                            transient_state.trbdf3 = None
                        if command.reset_algorithm_stats:
                            step_result.reset_algorithm_stats()
                            step_result.modified_newton_tangent_formed = False
                            step_result.modified_newton_backend = None
                        elif command.reset_system:
                            step_result.modified_newton_backend = None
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
                        session_stage.removed_nodes.clear()
                        session_stage.removed_elements.clear()
                for tag in command.node_states.keys():
                    if tag < 0 or tag >= len(id_to_index) or id_to_index[tag] < 0:
                        abort("node state update references an unknown node")
                    var node_index = id_to_index[tag]
                    ref values = command.node_states[tag]
                    var width = len(values) // 3
                    for component in range(width):
                        var dof = state.model.assembly.node_response_dof(node_index, component + 1)
                        u[dof] = values[component]
                        transient_state.velocity[dof] = values[width + component]
                        transient_state.acceleration[dof] = values[2 * width + component]
                if len(command.node_states) > 0:
                    shell_cache.continuum.sync_pfem_node_state(u, transient_state.velocity)
                step_result.begin(command.observation_tags, stage.analysis.steps)
            else:
                stage = stages[stage_idx + 1]
                if not stage.resume_modified_newton:
                    step_result.modified_newton_tangent_formed = False
                    step_result.modified_newton_backend = None
                elif stage.reset_modified_newton_system:
                    step_result.modified_newton_backend = None
            if stage.analysis.type_tag in [
                AnalysisTypeTag.TransientLinear,
                AnalysisTypeTag.TransientNonlinear,
            ]:
                var error = dynamic_reaction_error(
                    state.model,
                    recorders,
                    stage.rayleigh if stage.rayleigh.has_rayleigh else stage_rayleigh,
                )
                if error:
                    if not session:
                        raise Error(error)
                    step_result.acknowledge(error=error)
                    continue
            stage_idx += 1
            if recorder_stage:
                ref callback = recorder_stage.unsafe_value()
                callback.activate(callback.context, stage_idx)
            if len(stage.removed_nodes) != 0 or len(stage.removed_elements) != 0:
                step_result.modified_newton_backend = None
                if (
                    not truss_only
                    and len(shell_cache.quads)
                    + len(shell_cache.contacts)
                    + len(frame2d_elem_indices)
                    != len(typed_elements)
                ) or has_transformation_mpc:
                    abort(
                        "staged removals require a truss or planar quad/beam/contact domain without"
                        " MPCs"
                    )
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
                if truss_only:
                    var trusses = reduced_quad_domain.surviving_elements(
                        state.model.assembly.truss_elem_indices, elem_node_offsets, elem_node_pool
                    )
                    swap(state.model.assembly.truss_elem_indices, trusses)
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
                shell_cache.qz_liq_stage = 0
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
            if stage.analysis.integrator_tag != IntegratorTypeTag.ExplicitDifference:
                transient_state.explicit_half_velocity.clear()
            if stage.analysis.integrator_tag != IntegratorTypeTag.TRBDF3:
                transient_state.trbdf3 = None
            transient_state.stage = stage_idx
            for update in stage.material_stages:
                ref material = typed_materials_by_id[update.material]
                var stage_material = (
                    material.base_material if material.type
                    == "InitialStateAnalysisWrapper" else update.material
                )
                if material.type in ["PyLiq1", "TzLiq1", "QzLiq1"]:
                    if update.stage != 0 and update.stage != 1:
                        abort("liquefied spring material stage must be 0 or 1")
                    if material.type == "PyLiq1":
                        shell_cache.py_liq_stage = update.stage
                    elif material.type == "QzLiq1":
                        shell_cache.qz_liq_stage = update.stage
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
                var id = update.element
                var element = elem_id_to_index[id] if 0 <= id and id < len(elem_id_to_index) else -1
                if von_papa_parameter(update.name):
                    if element >= 0:
                        shell_cache.update_von_papa(
                            element,
                            update.point,
                            update.name,
                            update.value,
                            layered_shell_section_defs,
                        )
                    continue
                ref material = typed_materials_by_id[update.material]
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
                if update.parameter == "trussArea":
                    var index = elem_id_to_index[update.element]
                    typed_elements[index].area = update.value
                    state.model.assembly.elem_area[index] = update.value
                    supports_linear_transient_fast_path = False
                    continue
                if update.parameter.startswith("trussMaterial."):
                    supports_linear_transient_fast_path = False
                    var material_update = update
                    material_update.parameter = String(update.parameter[byte=14:])
                    apply_truss_material_update(
                        state.model.assembly,
                        state.domain.assembly,
                        private_truss_materials,
                        material_update,
                        u,
                        transient_state.velocity,
                    )
                    continue
                var id = update.element
                if id < 0 or id >= len(elem_id_to_index) or elem_id_to_index[id] < 0:
                    abort("u-p quadrilateral update references a missing element")
                var idx = elem_id_to_index[id]
                if update.parameter.startswith("sensitivityBeam."):
                    var section = typed_elements[idx].section
                    update_beam_sensitivity_section(
                        typed_sections_by_id[section],
                        String(update.parameter[byte=16:]),
                        update.value,
                    )
                    if 0 <= section < len(fiber_section_index_by_id):
                        var slot = fiber_section_index_by_id[section]
                        if slot >= 0 and fiber_section_defs[slot].elastic_rigidity:
                            ref sec = typed_sections_by_id[section]
                            fiber_section_defs[slot].set_elastic_rigidity(
                                sec.E * sec.A, sec.E * sec.I
                            )
                    continue
                if update.parameter.startswith("sensitivitySolid."):
                    var property = String(update.parameter[byte=17:])
                    ref elem = typed_elements[idx]
                    if property == "rho":
                        if elem.type == "quadWithSensitivity" and shell_cache.quad_index[idx] >= 0:
                            if elem.quad_density == 0.0:
                                ref quad = shell_cache.quads[shell_cache.quad_index[idx]]
                                var old_mass = quad.mass.copy()
                                quad.update_sensitivity_density(update.value)
                                var offset = state.model.assembly.elem_dof_offsets[idx]
                                for i in range(8):
                                    var d = state.model.assembly.elem_dof_pool[offset + i]
                                    var delta = quad.mass[i] - old_mass[i]
                                    state.model.M_total[d] += delta
                                    state.model.M_rayleigh_total[d] += delta
                        elif elem.type == "bbarBrickWithSensitivity":
                            var entry = shell_cache.continuum.index_by_element[idx]
                            shell_cache.continuum.entries[entry].element.update_isotropic_density(
                                update.value
                            )
                    elif elem.type == "quadWithSensitivity" and shell_cache.quad_index[idx] >= 0:
                        shell_cache.quads[shell_cache.quad_index[idx]].update_sensitivity_parameter(
                            property, update.value, elem.formulation == "PlaneStrain"
                        )
                    elif elem.type == "bbarBrickWithSensitivity" and property in ["E", "nu"]:
                        var entry = shell_cache.continuum.index_by_element[idx]
                        shell_cache.continuum.entries[
                            entry
                        ].element.update_isotropic_elastic_parameter(property, update.value)
                    continue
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
            for update in stage.rocking_updates:
                var id = update.element
                if id < 0 or id >= len(elem_id_to_index) or elem_id_to_index[id] < 0:
                    abort("rocking parameter references a missing element")
                var idx = elem_id_to_index[id]
                if not typed_elements[idx].rocking:
                    abort("rocking parameter requires a zeroLengthRocking element")
                ref rocking = shell_cache.continuum.entries[
                    shell_cache.continuum.index_by_element[idx]
                ].element.rocking.value()
                if update.parameter == "kr":
                    rocking.properties.rotational = update.value
                elif update.parameter == "xi":
                    rocking.properties.smoothing = update.value
                elif update.parameter == "kappa":
                    rocking.properties.penalty = update.value
                else:
                    abort("invalid zeroLengthRocking parameter")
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
            if (
                stage.reset_superlu_order
                or stage_analysis.system_tag != AnalysisSystemTag.SuperLU
                or stage_analysis.type_tag != AnalysisTypeTag.StaticNonlinear
                or stage_analysis.integrator_tag
                not in [IntegratorTypeTag.Unknown, IntegratorTypeTag.LoadControl]
            ):
                state.domain.assembly.superlu_elimination_tree.clear()
            if (
                not session
                and not stage_analysis.has_start_time
                and stage_analysis.type_tag
                in [AnalysisTypeTag.TransientLinear, AnalysisTypeTag.TransientNonlinear]
            ):
                stage_analysis.start_time = replay_time
            if not session:
                step_result.has_driver_time = False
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
                and stage_analysis.constraints != "Auto"
                and stage_analysis.constraints != "Penalty"
            ):
                abort("unsupported staged constraints handler: " + stage_analysis.constraints)
            var stage_is_penalty = stage_analysis.constraints_tag == ConstraintHandlerTag.Penalty
            if stage_is_penalty and (
                stage_type_tag != AnalysisTypeTag.TransientNonlinear
                and stage_type_tag != AnalysisTypeTag.StaticNonlinear
            ):
                abort("Penalty requires static or transient nonlinear analysis")
            var has_lagrange_overlay = state.model.assembly.lagrange_overlay_node_start >= 0
            var stage_is_lagrange_overlay = (
                has_lagrange_overlay
                and stage_analysis.constraints_tag == ConstraintHandlerTag.Lagrange
            )
            if stage_is_lagrange_overlay and stage_type_tag != AnalysisTypeTag.StaticNonlinear:
                abort("Lagrange overlay requires a nonlinear static stage")
            # A Newmark stage may select Transformation after Plain
            # when both handlers operate on the same fixed-DOF layout.
            var equivalent_newmark_constraints = (
                state.constraints_handler == "Plain"
                and stage_analysis.constraints_tag == ConstraintHandlerTag.Transformation
                and stage_type_tag
                in [AnalysisTypeTag.TransientLinear, AnalysisTypeTag.TransientNonlinear]
                and uses_default_newmark(stage_analysis)
                and not has_transformation_mpc
                and len(state.model.penalty_mp_rows.blocks) == 0
            )
            if (
                not stage_is_penalty
                and not stage_is_lagrange_overlay
                and not equivalent_newmark_constraints
                and stage_analysis.constraints != state.constraints_handler
            ):
                abort("staged analysis requires compatible constraints handlers")
            if stage_analysis.constraints_tag == ConstraintHandlerTag.Auto:
                var options = stage_analysis.auto_constraints
                if (
                    options.user_penalty != active_auto_options.user_penalty
                    or options.orders_of_magnitude != active_auto_options.orders_of_magnitude
                    or options.verbose != active_auto_options.verbose
                ):
                    prepare_auto_constraints(state.model, state.domain, options)
                    active_auto_options = options
            var active_lagrange_sp = (
                0.0 if has_lagrange_overlay
                and not stage_is_lagrange_overlay else stage_analysis.lagrange_sp
            )
            var active_lagrange_mp = (
                0.0 if has_lagrange_overlay
                and not stage_is_lagrange_overlay else stage_analysis.lagrange_mp
            )
            if len(state.model.assembly.lagrange_groups) and (
                active_lagrange_sp != state.domain.assembly.lagrange_sp
                or active_lagrange_mp != state.domain.assembly.lagrange_mp
            ):
                var old_sp = state.domain.assembly.lagrange_sp
                var new_sp = active_lagrange_sp
                if old_sp != 0.0 and old_sp != new_sp:
                    var scale = new_sp / old_sp
                    ref entries = state.model.assembly.lagrange_pattern_sp
                    for key in entries.keys():
                        var dof = node_dof_index(id_to_index[entries[key]], 1, ndf)
                        frozen_nodal[dof] *= scale
                        loads.constant_nodal[dof] *= scale
                state.domain.assembly.lagrange_sp = active_lagrange_sp
                state.domain.assembly.lagrange_mp = active_lagrange_mp
                state.domain.assembly.lagrange_zero_row = False
                for group in state.model.assembly.lagrange_groups:
                    var alpha = active_lagrange_sp if group.sp else active_lagrange_mp
                    ref entry = shell_cache.continuum.entries[
                        shell_cache.continuum.index_by_element[elem_id_to_index[group.element]]
                    ]
                    for i in range(len(group.tangent)):
                        entry.element.stiffness[i] = alpha * group.tangent[i]
                    for i in range(group.multiplier_count):
                        var dof = group.multiplier_dof + i
                        u[dof] = 0.0
                        transient_state.velocity[dof] = 0.0
                        transient_state.acceleration[dof] = 0.0
                    state.domain.assembly.lagrange_zero_row = (
                        state.domain.assembly.lagrange_zero_row
                        or (
                            (not has_lagrange_overlay or stage_is_lagrange_overlay)
                            and (group.has_zero_row or alpha == 0.0)
                        )
                    )

            if len(stage.time_series) > 0:
                _append_time_series(
                    stage.time_series,
                    stage.time_series_values,
                    stage.time_series_times,
                    time_series,
                    time_series_values,
                    time_series_times,
                )
                if shell_cache.has_liq_stress_series:
                    shell_cache.liq_time_series = time_series.copy()
                    shell_cache.liq_series_values = time_series_values.copy()
                    shell_cache.liq_series_times = time_series_times.copy()

            var collapse_stage_loads = (
                has_transformation_mpc
                and not stage_is_penalty
                and not stage_is_lagrange_overlay
                and not (
                    len(shell_cache.continuum.joint2d_arms) > 0
                    and stage_analysis.type_tag == AnalysisTypeTag.StaticNonlinear
                    and stage_analysis.constraints_tag == ConstraintHandlerTag.Transformation
                )
            )
            if stage.pattern.has_pattern:
                if (
                    len(state.model.assembly.lagrange_pattern_sp)
                    and len(stage_sp_constraints) > 0
                    and len(stage.pattern.sp_constraints) == 0
                ):
                    raise Error("cannot remove a Lagrange SP from an open analysis domain")
                stage_sp_constraints = stage.pattern.sp_constraints.copy()
            loads.replace_pattern(
                stage, stage_idx <= 0, collapse_stage_loads, shell_cache.has_coupled_elements()
            )

            var has_plain_sp = len(stage_sp_constraints) > 0 and (
                stage_analysis.tcl_static_plain_handler
                or stage_analysis.constraints_tag == ConstraintHandlerTag.Plain
            )
            if has_plain_sp:
                if stage_type_tag != AnalysisTypeTag.ModalEigen and (
                    stage_type_tag != AnalysisTypeTag.StaticNonlinear
                    or stage_analysis.integrator_tag
                    not in [IntegratorTypeTag.Unknown, IntegratorTypeTag.LoadControl]
                ):
                    raise Error("Plain pattern SP constraints require static LoadControl")
                # PlainHandler excludes the SP equation from the increment
                # solve, leaving its committed displacement at domain change.
                reduced_quad_domain.apply_sp_constraints(
                    stage_sp_constraints, id_to_index, free, constrained, ndf
                )
                if has_transformation_mpc:
                    for sp in stage_sp_constraints:
                        var dof = state.model.assembly.node_response_dof(
                            id_to_index[sp.node], sp.dof
                        )
                        if mpc_slave_dof[dof]:
                            raise Error("Plain pattern SP on an MP constrained DOF is unsupported")
                        for slave in range(len(mpc_slave_dof)):
                            if mpc_slave_dof[slave]:
                                for j in range(mpc_row_offsets[slave], mpc_row_offsets[slave + 1]):
                                    if mpc_dof_pool[j] == dof:
                                        raise Error(
                                            "Plain pattern SP on an MP retained DOF is unsupported"
                                        )
            elif had_plain_sp:
                reduced_quad_domain.apply_sp_constraints([], id_to_index, free, constrained, ndf)
            had_plain_sp = has_plain_sp

            if stage.rayleigh.has_rayleigh:
                stage_rayleigh = stage.rayleigh
                stage_rayleigh_alpha_m = stage.rayleigh.alpha_m
                stage_rayleigh_beta_k = stage.rayleigh.beta_k
                stage_rayleigh_beta_k_init = stage.rayleigh.beta_k_init
                stage_rayleigh_beta_k_comm = stage.rayleigh.beta_k_comm
            shell_cache.shell.capture_asd_q4_committed_rayleigh(
                stage_rayleigh_beta_k_comm != 0.0,
                state.model.assembly.shell_elem_indices,
                state.model.assembly.elem_dof_offsets,
                state.model.assembly.elem_dof_pool,
                u,
            )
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
            _apply_lagrange_sp_loads(
                state.model.assembly.lagrange_pattern_sp,
                stage_sp_constraints,
                id_to_index,
                ndf,
                state.domain.assembly.lagrange_sp,
                loads.pattern_nodal,
            )
            var previous_nodal: List[Float64] = []
            var previous_elements: List[ElementLoadInput] = []
            if session and stage_type_tag == AnalysisTypeTag.ModalEigen:
                swap(previous_nodal, loads.constant_nodal)
                swap(previous_elements, loads.constant_elements)
            loads.constant_nodal = frozen_nodal.copy()
            if has_lagrange_overlay and collapse_stage_loads:
                loads.constant_nodal = _collapse_load_keeping_restrained(
                    loads.constant_nodal, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
                )
            if len(stage.constant_loads) > 0:
                var extra = loads.stage_nodal(
                    stage.constant_loads,
                    collapse_stage_loads if has_lagrange_overlay else has_transformation_mpc,
                )
                loads.constant_nodal = build_active_nodal_load(loads.constant_nodal, extra, 1.0)
            loads.constant_elements = frozen_elements.copy()
            append_scaled_element_loads(loads.constant_elements, stage.constant_element_loads, 1.0)
            sample_explicit_displacement(
                state.model,
                u,
                transient_state,
                stage_recorders,
                stage.sample_before,
                stage_analysis.start_time,
                transient_output_files,
                transient_output_buffers,
            )
            step_result.applied_rayleigh = stage_rayleigh
            var stage_final_pattern_scale = 0.0
            if stage_type_tag == AnalysisTypeTag.StaticLinear:
                step_result.number_equations(free_index, len(free), stage_analysis.constraints_tag)
                if loads.pattern_type != PatternTypeTag.Plain:
                    abort("staged static_linear only supports Plain pattern")
                try:
                    run_static_linear(state.model, state.domain, profile, loads, stage_analysis)
                    stage_final_pattern_scale = loads.reference_factor(1.0)
                    replay_time = 1.0
                    step_result.trace_committed_step(1, replay_time, loads)
                except error:
                    if not session or stage_analysis.gpu_requested:
                        raise error
                    step_result.fail(0, stage_analysis.start_time)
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
                                and last_load_control_series == loads.series_index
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
                    if replaced_system or stage_analysis.system_tag != AnalysisSystemTag.UmfPack:
                        umfpack_last_rows.clear()
                    # UmfPack appends resized CSC columns without clearing the old
                    # ones. SuiteSparse rejects a retained row outside the new size.
                    if (
                        session
                        and truss_only
                        and (embedded_1d or (ndm == 1 and ndf == 1))
                        and stage_analysis.system_tag == AnalysisSystemTag.UmfPack
                    ):
                        var size = len(reduced_quad_domain.free)
                        if len(umfpack_last_rows) == 0:
                            umfpack_last_rows = last_structural_row(
                                state.model.assembly.truss_elem_indices,
                                elem_dof_offsets,
                                elem_dof_pool,
                                reduced_quad_domain.free_index,
                                size,
                            )
                        elif size < len(umfpack_last_rows):
                            var invalid_row = False
                            for column in range(size):
                                invalid_row = invalid_row or umfpack_last_rows[column] >= size
                            if invalid_row:
                                step_result.begin_command(stage_analysis.steps, 0, False)
                                step_result.number_equations(
                                    reduced_quad_domain.free_index,
                                    size,
                                    stage_analysis.constraints_tag,
                                )
                                step_result.fail(0, replay_time, status=-1)
                                step_result.reply_result(
                                    replay_time,
                                    u,
                                    transient_state.velocity,
                                    transient_state.acceleration,
                                )
                                continue
                    var completed = run_static_nonlinear_load_control(
                        state.model,
                        state.domain,
                        profile,
                        stage_analysis,
                        stage_analysis.steps,
                        loads,
                        stage_analysis_solver_chain_pool,
                        reduced_quad_domain.beams,
                        reduced_quad_domain.elements,
                        penalty_sp[0],
                        penalty_sp[1],
                        reduced_quad_domain.free,
                        reduced_quad_domain.free_index,
                        stage_recorders,
                        transient_output_files,
                        transient_output_buffers,
                        progress_path,
                        stage_idx + 1,
                        len(stages),
                        progress_last_ns,
                        reduced_quad_domain.constrained,
                        step_result,
                        load_control_step,
                        load_control_iterations,
                        committed_rayleigh=stage_rayleigh_beta_k_comm != 0.0,
                        hold_pattern_sp=has_plain_sp,
                    )
                    load_control_time = completed[0]
                    load_control_step = completed[1]
                    load_control_iterations = completed[2]
                    last_load_control_stage = stage_idx
                    last_load_control_series = loads.series_index
                    stage_final_pattern_scale = loads.load_control_factor(load_control_time)
                    replay_time = load_control_time
                elif (
                    stage_integrator_tag == IntegratorTypeTag.DisplacementControl
                    or stage_integrator_tag == IntegratorTypeTag.HSConstraint
                    or is_arc_length_integrator(stage_integrator_tag)
                    or stage_integrator_tag == IntegratorTypeTag.MinUnbalDispNorm
                    or stage_integrator_tag == IntegratorTypeTag.EQPath
                ):
                    if len(loads.extra_plain) > 0:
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
                        state.model,
                        state.domain,
                        profile,
                        stage_analysis,
                        stage_disp_steps,
                        loads,
                        stage_analysis_targets_pool,
                        stage_analysis_solver_chain_pool,
                        penalty_sp[0],
                        penalty_sp[1],
                        stage_recorders,
                        transient_output_files,
                        transient_output_buffers,
                        progress_path,
                        stage_idx + 1,
                        len(stages),
                        progress_last_ns,
                        step_result,
                        committed_rayleigh=stage_rayleigh_beta_k_comm != 0.0,
                        use_domain_reference=stage.has_resume_static_path,
                    )
                    replay_time = stage_final_pattern_scale
                    if (
                        replay != "" or session or stage.has_resume_static_path
                    ) and loads.series_index >= 0:
                        ref series = time_series[loads.series_index]
                        var factor = series.factor * series.pattern_scale
                        if factor != 0.0:
                            replay_time /= factor
                else:
                    abort("unsupported static_nonlinear integrator: " + stage_integrator_type)
            elif _use_linear_transient_driver(
                stage_type_tag,
                stage_analysis,
                # A session exposes the iterations of transient Newton solves.
                supports_linear_transient_fast_path and not session,
                has_boundary_dynamics,
                has_lysmer_triangles,
                stage_rayleigh,
            ):
                run_transient_linear[record_events=PROFILE_BUILD](
                    state.model,
                    state.domain,
                    profile,
                    stage_analysis,
                    stage_analysis.steps,
                    loads,
                    stage_rayleigh_alpha_m,
                    stage_rayleigh_beta_k,
                    stage_rayleigh_beta_k_init,
                    stage_rayleigh_beta_k_comm,
                    transient_output_files,
                    transient_output_buffers,
                    step_result,
                    transient_window,
                )
                stage_final_pattern_scale = loads.plain_factor(
                    step_result.time if step_result.has_driver_time else (
                        stage_analysis.start_time
                        + Float64(stage_analysis.steps) * stage_analysis.dt
                    )
                )
            elif stage_type_tag == AnalysisTypeTag.TransientNonlinear or (
                stage_type_tag == AnalysisTypeTag.TransientLinear
                and (
                    has_boundary_dynamics
                    or has_lysmer_triangles
                    or stage_rayleigh.has_regional_damping()
                    or stage_analysis.variable_time_step
                    or not uses_default_newmark(stage_analysis)
                )
            ):
                var penalty_sp = _build_penalty_sp(
                    state.penalty_sp_dofs, stage_sp_constraints, id_to_index, typed_nodes, ndf
                )
                run_transient_nonlinear(
                    state.model,
                    state.domain,
                    profile,
                    stage_analysis,
                    stage.prescribed_pressures,
                    penalty_sp[0],
                    penalty_sp[1],
                    stage_analysis.steps,
                    loads,
                    stage_analysis_solver_chain_pool,
                    stage_rayleigh,
                    stage_rayleigh_alpha_m,
                    stage_rayleigh_beta_k,
                    stage_rayleigh_beta_k_init,
                    stage_rayleigh_beta_k_comm,
                    transient_output_files,
                    transient_output_buffers,
                    progress_path,
                    stage_idx + 1,
                    len(stages),
                    progress_last_ns,
                    step_result,
                    transient_window,
                )
                stage_final_pattern_scale = loads.plain_factor(
                    step_result.time if step_result.has_driver_time else (
                        stage_analysis.start_time
                        + Float64(stage_analysis.steps) * stage_analysis.dt
                    )
                )
            elif stage_type_tag == AnalysisTypeTag.ModalEigen:
                if has_plain_sp:
                    step_result.number_equations(
                        reduced_quad_domain.free_index,
                        len(reduced_quad_domain.free),
                        ConstraintHandlerTag.Plain,
                    )
                else:
                    step_result.number_equations(
                        free_index, len(free), stage_analysis.constraints_tag
                    )
                if stage_analysis.num_modes < 1:
                    abort("modal_eigen requires num_modes >= 1")
                var active_element_loads = loads.elements_at(replay_time, committed_pattern_scale)
                if session:
                    swap(transient_output_files, static_output_files)
                    swap(transient_output_buffers, static_output_buffers)
                var modal_values = run_modal_eigen(
                    state.model,
                    state.domain,
                    stage_analysis.num_modes,
                    active_element_loads,
                    stage_recorders,
                    transient_output_files,
                    transient_output_buffers,
                    finite_modes=replay != "" or session or stage_idx > 0 or Bool(modal_query),
                    standard=stage_analysis.standard_eigen,
                    largest=stage_analysis.largest_eigen,
                    rocking_arpack=stage_analysis.rocking_arpack,
                    arpack_selection=stage_analysis.arpack_selection,
                    full_gen_lapack=stage_analysis.full_gen_lapack,
                    system_tag=stage_analysis.system_tag,
                    numberer_tag=stage_analysis.numberer_tag,
                    stage_free=Optional(
                        Pointer(to=reduced_quad_domain.free)
                        .as_imm()
                        .unsafe_origin_cast[ImmUntrackedOrigin]()
                    ) if has_plain_sp else None,
                    stage_constrained=Optional(
                        Pointer(to=reduced_quad_domain.constrained)
                        .as_imm()
                        .unsafe_origin_cast[ImmUntrackedOrigin]()
                    ) if has_plain_sp else None,
                    session_result=Optional(
                        Pointer(to=step_result.modes).unsafe_origin_cast[MutUntrackedOrigin]()
                    ) if step_result.callbacks else None,
                )
                if modal_query:
                    modal_query.value()[] = modal_values^
                    return
                if session:
                    var reply = '{"values":['
                    var eigenvalues_filename = recorder_filename[RecorderTarget.Eigenvalues](
                        "__strut_session_eigen"
                    )
                    for i in range(len(transient_output_files)):
                        if transient_output_files[i] == eigenvalues_filename:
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
                    swap(previous_nodal, loads.constant_nodal)
                    swap(previous_elements, loads.constant_elements)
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
                if not step_result.replied:
                    step_result.reply_result(
                        replay_time, u, transient_state.velocity, transient_state.acceleration
                    )
                continue
            if stage.has_load_const:
                loads.fold(stage_final_pattern_scale, replay_time)
                if not has_plain_sp:
                    stage_sp_constraints.clear()
                swap(frozen_nodal, loads.constant_nodal)
                swap(frozen_elements, loads.constant_elements)
                committed_pattern_scale = 0.0
                replay_time = stage.load_const_time
        if len(transient_output_files) == 0:
            swap(frozen_nodal, loads.constant_nodal)
            swap(frozen_elements, loads.constant_elements)
            swap(loads.pattern_nodal, state.F_total)
            swap(loads.pattern_elements, state.element_loads)
    elif analysis_type_tag == AnalysisTypeTag.ModalEigen:
        _ = run_modal_eigen(
            state.model,
            state.domain,
            modal_num_modes,
            ActiveElementLoadState(),
            recorders,
            static_output_files,
            static_output_buffers,
            standard=analysis.standard_eigen,
            largest=analysis.largest_eigen,
        )
    else:
        abort("unsupported analysis type: " + analysis_type)
    var t_solve_end = Int(perf_counter_ns())
    transient_window.validate()
    profile.start_output(t_solve_end)

    var analysis_us = (t_solve_end - t_solve_start) // 1000

    var gpu_factors = runtime_metrics.gpu_factorizations
    var tuned_cpu = runtime_metrics.calibrated_cpu_factorizations
    if backend == "gpu" and gpu_factors == 0 and tuned_cpu == 0:
        raise Error("GPU backend performed no factorizations for this analysis")
    if explain_backend or backend == "gpu":
        if gpu_factors > 0:
            print(
                "Backend used for",
                output_path,
                "- GPU sparse LDLT factorizations:",
                gpu_factors,
                "(GPU fiber sections, CPU assembly and triangular solves)" if state.domain.assembly.gpu_fibers.batches else "(CPU assembly and triangular solves)",
            )
        elif tuned_cpu > 0:
            print(
                "Backend used for",
                output_path,
                "- GPU backend selected CPU sparse LDLT factorizations:",
                tuned_cpu,
            )
        else:
            print("Backend used for", output_path, "- CPU")
    _write_run_progress(progress_path, "writing_output", analysis_type, 0, 0, 0, 0)
    if replay != "":
        var replay_time_path = output_file_path(out_dir, "__strut_domain_time")
        replay_time_path.write_text(String(replay_time) + "\n")
    var analysis_path = output_file_path(out_dir, "analysis_time_us.txt")
    analysis_path.write_text(String(analysis_us) + "\n")
    var staged_output = len(transient_output_files) > 0
    if analysis_type_tag == AnalysisTypeTag.Staged and not staged_output:
        # File sinks receive the committed steps directly and leave the buffers empty.
        for recorder in recorders:
            if recorder.sink:
                staged_output = True
                break
    if (
        analysis_type_tag == AnalysisTypeTag.TransientLinear
        or analysis_type_tag == AnalysisTypeTag.TransientNonlinear
        or (analysis_type_tag == AnalysisTypeTag.Staged and staged_output)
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
        var final_load_scale = (
            loads.reference_factor(1.0) if analysis_type_tag
            == AnalysisTypeTag.StaticLinear else 1.0
        )
        var final_F = loads.reference_nodal_values(final_load_scale)
        var final_element_load_state = loads.reference_elements(final_load_scale)
        var F_int_reaction: List[Float64] = []
        var F_ext_reaction: List[Float64] = []
        if has_reaction_recorder:
            var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
            var force_beam_column3d_scratch = Frame3dAssemblyScratch()
            F_int_reaction = assemble_internal_forces_typed_soa(
                state.model.assembly,
                state.domain.assembly,
                final_element_load_state,
                frame2d_elem_indices,
                quad_elem_indices,
                1.0,
                u,
                force_beam_column2d_scratch,
                force_beam_column3d_scratch,
            )
            F_ext_reaction = final_F.copy()
        var sampler = RecorderSampler[RecorderMode.StaticFinal](
            state.model, recorders, transient_state
        )
        sampler.sample(
            state.model,
            state.domain.assembly,
            u,
            transient_state,
            frame3d_scratch,
            final_element_load_state,
            recorders,
            replay_time,
            static_output_files,
            static_output_buffers,
            F_int_reaction,
            F_ext_reaction,
            step_result.reaction_sample,
            Bool(step_result.callbacks),
            rayleigh=rayleigh,
            out_dir=out_dir,
        )
        sampler.output.finish(static_output_files, static_output_buffers, out_dir)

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
    phase_json += (
        '  "tangent_factorizations_skipped": '
        + String(runtime_metrics.tangent_factorizations_skipped)
        + ",\n"
    )
    phase_json += '  "gpu_factorizations": ' + String(gpu_factors) + ",\n"
    phase_json += '  "calibrated_cpu_factorizations": ' + String(tuned_cpu) + ",\n"
    phase_json += '  "section_evaluations": ' + String(runtime_metrics.section_evaluations) + ",\n"
    phase_json += '  "active_bandwidth": ' + String(runtime_metrics.active_bandwidth) + ",\n"
    phase_json += '  "active_nnz": ' + String(runtime_metrics.active_nnz) + ",\n"
    phase_json += '  "active_profile_size": ' + String(runtime_metrics.active_profile_size) + ",\n"
    ref linear = runtime_metrics.linear
    phase_json += '  "linear_system": "' + String(linear_system_name(linear.system_tag)) + '",\n'
    phase_json += '  "linear_solver_kernel": "' + String(linear_kernel_name(linear.kernel)) + '",\n'
    phase_json += '  "linear_equations": ' + String(linear.equations) + ",\n"
    phase_json += '  "linear_factor_nnz": ' + String(linear.factor_nnz) + ",\n"
    phase_json += '  "linear_factor_flops": ' + String(linear.factor_flops) + ",\n"
    phase_json += '  "linear_supernodes": ' + String(linear.supernodes) + ",\n"
    phase_json += '  "linear_largest_supernode": ' + String(linear.largest_supernode) + ",\n"
    phase_json += '  "linear_largest_front": ' + String(linear.largest_front) + ",\n"
    phase_json += '  "linear_etree_height": ' + String(linear.etree_height) + ",\n"
    phase_json += '  "linear_etree_leaves": ' + String(linear.etree_leaves) + ",\n"
    phase_json += '  "linear_etree_roots": ' + String(linear.etree_roots) + ",\n"
    phase_json += '  "linear_symbolic_analyses": ' + String(linear.symbolic_analyses) + ",\n"
    phase_json += '  "linear_factorizations": ' + String(linear.factorizations) + ",\n"
    phase_json += '  "linear_solves": ' + String(linear.solves) + ",\n"
    phase_json += '  "linear_symbolic_us": ' + String(linear.symbolic_ns // 1000) + ",\n"
    phase_json += '  "linear_factor_us": ' + String(linear.factor_ns // 1000) + ",\n"
    phase_json += '  "linear_solve_us": ' + String(linear.solve_ns // 1000) + ",\n"
    phase_json += '  "output_write_us": ' + String(output_write_us) + ",\n"
    phase_json += '  "total_case_us": ' + String(total_us) + ",\n"
    if runtime_metrics.enabled:
        phase_json += (
            '  "shell_compute_us": ' + String(runtime_metrics.shell_compute_ns // 1000) + ",\n"
        )
        phase_json += (
            '  "shell_scatter_us": ' + String(runtime_metrics.shell_scatter_ns // 1000) + ",\n"
        )
        var sweep_names: List[String] = [
            "transient_iteration_sweeps",
            "transient_update_force_sweeps",
            "transient_update_tangent_sweeps",
            "transient_line_search_sweeps",
            "transient_accepted_sweeps",
            "transient_update_tangent_discarded",
        ]
        var sweep_counts: List[Int] = [
            runtime_metrics.transient_iteration_sweeps,
            runtime_metrics.transient_update_force_sweeps,
            runtime_metrics.transient_update_tangent_sweeps,
            runtime_metrics.transient_line_search_sweeps,
            runtime_metrics.transient_accepted_sweeps,
            runtime_metrics.transient_update_tangent_discarded,
        ]
        for i in range(len(sweep_names)):
            phase_json += '  "' + sweep_names[i] + '": ' + String(sweep_counts[i]) + ",\n"
        # The part of shell_scatter_us that ran while workers computed the next batch.
        phase_json += (
            '  "shell_scatter_overlapped_us": '
            + String(runtime_metrics.shell_scatter_overlapped_ns // 1000)
            + ",\n"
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

    profile.finish(profile_path, total_us)
    transient_window.write(out_dir)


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
    recorder_stage: Optional[RecorderStageCallback] = None,
) raises:
    var supports_gpu = _supports_gpu_factorization(input.analysis)
    if input.analysis.type_tag == AnalysisTypeTag.Staged:
        supports_gpu = len(input.stages) > 0
        for stage in input.stages:
            supports_gpu = supports_gpu and _supports_gpu_factorization(stage.analysis)

    if backend == "gpu" and not step_result.enabled:
        if not supports_gpu:
            raise Error(_GPU_SYSTEM_ERROR)
        require_gpu_backend()
        input.analysis.gpu_requested = True
        for i in range(len(input.stages)):
            input.stages[i].analysis.gpu_requested = True

    var explain = not step_result.enabled and (
        explain_backend or getenv("STRUT_VERBOSE") == "1" and backend != ""
    )
    if explain:
        if backend == "gpu":
            print("Backend requested for", output_path, "- GPU symmetric sparse LDLT")
        elif backend == "cpu":
            print("Backend requested for", output_path, "- CPU")
        elif not supports_gpu:
            print("Backend selected for", output_path, "- CPU. Analysis needs a CPU solver.")
        elif len(input.nodes) * input.model.ndf < GPU_SPARSE_MIN_DOFS:
            print(
                "Backend selected for",
                output_path,
                "- CPU. Model has fewer than " + String(GPU_SPARSE_MIN_DOFS) + " nodal DOFs.",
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
        input^,
        output_path,
        profile_path,
        case_load_us,
        step_result,
        source_info,
        backend,
        explain,
        recorder_stage=recorder_stage,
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
