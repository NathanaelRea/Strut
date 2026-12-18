from solver.threads import assembly_batch_capacity, positive_hint
from solver.assembly.context import (
    ActiveElementLoadState,
    AssemblyModel,
    AssemblyState,
)
from elements.elastic_timoshenko import add_timoshenko_uniform_load
from elements.elastic_timoshenko import elastic_timoshenko_2d
from elements.beam2d import beam2d_global_internal_force_array
from elements.force_beam_column2d import force_beam_column2d_initial_global_stiffness
from elements.force_beam_column2d import (
    elastic_beam_column2d_global_tangent_and_internal,
    force_beam_column2d_has_element_load,
)
from std.collections import Array, List
from std.os import abort
from std.time import perf_counter_ns

from elements import (
    ForceBeamColumn2dScratch,
    beam2d_element_load_global,
    beam2d_element_load_global_array,
    beam2d_global_stiffness_flat,
    beam2d_pdelta_global_stiffness_flat,
    beam2d_corotational_global_tangent_and_internal,
    beam2d_pdelta_global_stiffness,
    beam2d_pdelta_global_internal_force,
    beam_global_stiffness,
    disp_beam_column2d_global_tangent_and_internal,
    force_beam_column2d_global_tangent_and_internal,
)
from materials import UniMaterialDef, UniMaterialState
from solver.parallel import unsafe_untrack
from tuning.assembly import (
    FRAME2D_BATCH,
    FRAME2D_MINIMUM_WORK,
)
from solver.assembly.frame2d_scratch import (
    FRAME2D_DOFS,
    Frame2dAssemblyScratch,
    Frame2dWorker,
)
from solver.assembly.parallel_elements import ParallelElementWork
from solver.assembly.stiffness_internal_shared import (
    _beam_integration_name_from_tag,
    _dot_row_simd,
    _elem_dof,
    _geom_transf_name_from_tag,
    _profile_scope_close,
    _profile_scope_open,
    _scatter_add_and_dot_row_simd,
    _scatter_add_row,
)
from solver.profile import (
    AnalysisProfile,
    PROFILE_FRAME_ASSEMBLE_FIBER,
    PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
    PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
    PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
    PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
    _profile_metrics_note_element_timing,
)
from solver.sparse_pattern import ElementMatrixSink, NullMatrixSink
from solver.run_case.input_types import (
    ElementInput,
    ElementLoadInput,
    NodeInput,
    SectionInput,
    beam_integration_tag,
)
from sections import FiberCell, FiberSection2dDef
from tag_types import BeamIntegrationTag, ElementTypeTag, GeomTransfTag


@fieldwise_init
struct _Frame2dComputeContext(ImplicitlyCopyable):
    var elements: Pointer[List[ElementInput], ImmUntrackedOrigin]
    var frame2d_elem_indices: Pointer[List[Int], ImmUntrackedOrigin]
    var node_x: Pointer[List[Float64], ImmUntrackedOrigin]
    var node_y: Pointer[List[Float64], ImmUntrackedOrigin]
    var elem_dof_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_dof_pool: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_node_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_node_pool: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_type_tags: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_geom_tags: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_section_ids: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_integration_tags: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_num_int_pts: Pointer[List[Int], ImmUntrackedOrigin]
    var element_loads: Pointer[List[ElementLoadInput], ImmUntrackedOrigin]
    var elem_load_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_load_pool: Pointer[List[Int], ImmUntrackedOrigin]
    var load_scale: Float64
    var sections_by_id: Pointer[List[SectionInput], ImmUntrackedOrigin]
    var u: Pointer[List[Float64], ImmUntrackedOrigin]
    var displacement_increment: Pointer[List[Float64], ImmUntrackedOrigin]
    var uniaxial_defs: Pointer[List[UniMaterialDef], ImmUntrackedOrigin]
    var uniaxial_states: Pointer[List[UniMaterialState], MutUntrackedOrigin]
    var elem_uniaxial_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_uniaxial_counts: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_uniaxial_state_ids: Pointer[List[Int], ImmUntrackedOrigin]
    var force_basic_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var force_basic_counts: Pointer[List[Int], ImmUntrackedOrigin]
    var force_basic_q: Pointer[List[Float64], MutUntrackedOrigin]
    var fiber_section_defs: Pointer[List[FiberSection2dDef], MutUntrackedOrigin]
    var fiber_section_cells: Pointer[List[FiberCell], ImmUntrackedOrigin]
    var fiber_section_index_by_id: Pointer[List[Int], ImmUntrackedOrigin]
    var workers: Pointer[Frame2dWorker, MutUntrackedOrigin]
    var tangent: Bool
    var cooling_predictor: Bool


def _uses_tabulated_elastic_disp_stiffness(
    elem_type: Int, geom: Int, integration: Int, points: Int, sec: SectionInput
) -> Bool:
    return (
        elem_type == ElementTypeTag.DispBeamColumn2d
        and geom == GeomTransfTag.Linear
        and integration == BeamIntegrationTag.Legendre
        and 1 <= points <= 10
        and sec.type == "ElasticSection2d"
        and not sec.bending_z
        and sec.shear_rigidity_y == 0.0
    )


def _evaluate_frame2d_fiber(
    ctx: _Frame2dComputeContext,
    e: Int,
    elem_type: Int,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem6: List[Float64],
    mut scratch: ForceBeamColumn2dScratch,
    mut k_global: List[List[Float64]],
    mut f_global: List[Float64],
):
    var sec_index = ctx.fiber_section_index_by_id[][ctx.elem_section_ids[][e]]
    ref sec = ctx.sections_by_id[][ctx.elem_section_ids[][e]]
    ref sec_def = ctx.fiber_section_defs[][sec_index]
    var elem_offset = ctx.elem_uniaxial_offsets[][e]
    var elem_state_count = ctx.elem_uniaxial_counts[][e]
    var geom_name = _geom_transf_name_from_tag(ctx.elem_geom_tags[][e])
    var integration_name = _beam_integration_name_from_tag(ctx.elem_integration_tags[][e])
    if elem_type == ElementTypeTag.ForceBeamColumn2d:
        if sec_def.reference_order and ctx.displacement_increment[]:
            var increment = Array[Float64, 6](uninitialized=True)
            var first = ctx.elem_dof_offsets[][e]
            for i in range(6):
                increment[i] = ctx.displacement_increment[][ctx.elem_dof_pool[][first + i]]
            scratch.element_displacement_increment = Optional(increment^)
        force_beam_column2d_global_tangent_and_internal(
            e,
            x1,
            y1,
            x2,
            y2,
            u_elem6,
            ctx.element_loads[],
            ctx.elem_load_offsets[],
            ctx.elem_load_pool[],
            ctx.load_scale,
            sec_def,
            ctx.fiber_section_cells[],
            ctx.uniaxial_defs[],
            ctx.uniaxial_states[],
            ctx.elem_uniaxial_state_ids[],
            elem_offset,
            elem_state_count,
            geom_name,
            integration_name,
            ctx.elem_num_int_pts[][e],
            ctx.force_basic_q[],
            ctx.force_basic_offsets[][e],
            ctx.force_basic_counts[][e],
            scratch,
            k_global,
            f_global,
            sec.hinge_radau,
            ctx.elements[][e].force_beam_iterations,
        )
        scratch.element_displacement_increment = None
    else:
        disp_beam_column2d_global_tangent_and_internal(
            e,
            x1,
            y1,
            x2,
            y2,
            u_elem6,
            ctx.element_loads[],
            ctx.elem_load_offsets[],
            ctx.elem_load_pool[],
            ctx.load_scale,
            sec_def,
            ctx.fiber_section_cells[],
            ctx.uniaxial_defs[],
            ctx.uniaxial_states[],
            ctx.elem_uniaxial_state_ids[],
            elem_offset,
            elem_state_count,
            geom_name,
            integration_name,
            ctx.elem_num_int_pts[][e],
            k_global,
            f_global,
            cooling_predictor=ctx.cooling_predictor,
            integrated_shear=sec.integrated_shear,
            geometric=sec.integrated_nonlinear,
        )


def _compute_frame2d_fiber(
    ctx: _Frame2dComputeContext,
    idx: Int,
    worker: Int,
    matrix: Pointer[Float64, MutUntrackedOrigin],
    force: Pointer[Float64, MutUntrackedOrigin],
    _scratch: Pointer[Float64, MutUntrackedOrigin],
):
    var e = ctx.frame2d_elem_indices[][idx]
    if ctx.elem_uniaxial_counts[][e] <= 0:
        return
    var node_offset = ctx.elem_node_offsets[][e]
    var i1 = ctx.elem_node_pool[][node_offset]
    var i2 = ctx.elem_node_pool[][node_offset + 1]
    ref local = ctx.workers[unsafe_offset=worker]
    var dof_offset = ctx.elem_dof_offsets[][e]
    for a in range(FRAME2D_DOFS):
        local.u[a] = ctx.u[][ctx.elem_dof_pool[][dof_offset + a]]
    _evaluate_frame2d_fiber(
        ctx,
        e,
        ctx.elem_type_tags[][e],
        ctx.node_x[][i1],
        ctx.node_y[][i1],
        ctx.node_x[][i2],
        ctx.node_y[][i2],
        local.u,
        local.kernel,
        local.matrix,
        local.force,
    )
    for a in range(FRAME2D_DOFS):
        force[unsafe_offset=a] = local.force[a]
    if ctx.tangent:
        for a in range(FRAME2D_DOFS):
            var row = local.matrix[a].unsafe_ptr()
            for b in range(FRAME2D_DOFS):
                matrix[unsafe_offset=a * FRAME2D_DOFS + b] = row[unsafe_offset=b]


def _assemble_frame2d_native_soa_indices[
    S: ElementMatrixSink
](
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    active_loads: ActiveElementLoadState,
    frame2d_elem_indices: List[Int],
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    load_scale: Float64,
    u: List[Float64],
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut sweep: Frame2dAssemblyScratch,
    mut dof_map6: List[Int],
    mut u_elem6: List[Float64],
    mut k_flat: List[Float64],
    mut backend: S,
    mut F_int: List[Float64],
    initial_tangent: Bool = False,
    record_events: Bool = True,
) raises:
    ref node_x = assembly_model.node_x
    ref node_y = assembly_model.node_y
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    ref elem_dof_pool = assembly_model.elem_dof_pool
    ref elem_node_offsets = assembly_model.elem_node_offsets
    ref elem_node_pool = assembly_model.elem_node_pool
    ref elem_type_tags = assembly_model.elem_type_tags
    ref elem_geom_tags = assembly_model.elem_geom_tags
    ref elem_section_ids = assembly_model.elem_section_ids
    ref elem_integration_tags = assembly_model.elem_integration_tags
    ref elem_num_int_pts = assembly_model.elem_num_int_pts
    ref element_loads = active_loads.element_loads
    ref elem_load_offsets = active_loads.elem_load_offsets
    ref elem_load_pool = active_loads.elem_load_pool
    ref sections_by_id = assembly_model.typed_sections_by_id
    ref uniaxial_defs = assembly_model.uniaxial_defs
    ref uniaxial_states = assembly_state.uniaxial_states
    ref elem_uniaxial_offsets = assembly_model.elem_uniaxial_offsets
    ref elem_uniaxial_counts = assembly_model.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = assembly_model.elem_uniaxial_state_ids
    ref force_basic_offsets = assembly_model.force_basic_offsets
    ref force_basic_counts = assembly_model.force_basic_counts
    ref force_basic_q = assembly_state.force_basic_q
    ref fiber_section_defs = assembly_state.fiber_section_defs
    ref fiber_section_cells = assembly_model.fiber_section_cells
    ref fiber_section_index_by_id = assembly_model.fiber_section_index_by_id
    var do_profile = record_events and profile.enabled
    var t0 = profile.t0
    ref events = profile.events
    ref events_need_comma = profile.events_need_comma
    var frame_assemble_fiber = PROFILE_FRAME_ASSEMBLE_FIBER
    ref runtime_metrics = profile.metrics
    var count = len(frame2d_elem_indices)
    if count == 0:
        return
    var workers = 1
    if count > 1 and len(fiber_section_defs) > 0 and not initial_tangent and not do_profile:
        if len(sweep.work.plan.cumulative) != count + 1:
            var capacity = min(
                count, assembly_batch_capacity(FRAME2D_BATCH, FRAME2D_DOFS * (FRAME2D_DOFS + 1))
            )
            sweep.work = ParallelElementWork(
                capacity,
                FRAME2D_DOFS * FRAME2D_DOFS,
                FRAME2D_DOFS,
                0,
                positive_hint["STRUT_FRAME2D_MIN_WORK", 1 << 30](FRAME2D_MINIMUM_WORK),
            )
            sweep.work.plan.cumulative.reserve(count + 1)
            for e in frame2d_elem_indices:
                sweep.work.plan.append(elem_uniaxial_counts[e])
        workers = sweep.work.plan.worker_count(0, count)
    if len(fiber_section_defs) > 0:
        sweep.ensure_workers(workers)
    if workers > 1:
        for worker in range(len(sweep.workers)):
            sweep.workers[
                worker
            ].kernel.reuse_trial_state = force_beam_column2d_scratch.reuse_trial_state
            sweep.workers[
                worker
            ].kernel.read_committed_tangent = force_beam_column2d_scratch.read_committed_tangent
            sweep.workers[
                worker
            ].kernel.update_after_revert = force_beam_column2d_scratch.update_after_revert
            sweep.workers[worker].kernel.compatibility_failed = False
    var tangent = backend.accepts_element_matrices()
    var capture_newmark = len(force_beam_column2d_scratch.newmark_force) > 0
    var ctx = _Frame2dComputeContext(
        unsafe_untrack(Pointer(to=assembly_model.typed_elements)),
        unsafe_untrack(Pointer(to=frame2d_elem_indices)),
        unsafe_untrack(Pointer(to=node_x)),
        unsafe_untrack(Pointer(to=node_y)),
        unsafe_untrack(Pointer(to=elem_dof_offsets)),
        unsafe_untrack(Pointer(to=elem_dof_pool)),
        unsafe_untrack(Pointer(to=elem_node_offsets)),
        unsafe_untrack(Pointer(to=elem_node_pool)),
        unsafe_untrack(Pointer(to=elem_type_tags)),
        unsafe_untrack(Pointer(to=elem_geom_tags)),
        unsafe_untrack(Pointer(to=elem_section_ids)),
        unsafe_untrack(Pointer(to=elem_integration_tags)),
        unsafe_untrack(Pointer(to=elem_num_int_pts)),
        unsafe_untrack(Pointer(to=element_loads)),
        unsafe_untrack(Pointer(to=elem_load_offsets)),
        unsafe_untrack(Pointer(to=elem_load_pool)),
        load_scale,
        unsafe_untrack(Pointer(to=sections_by_id)),
        unsafe_untrack(Pointer(to=u)),
        unsafe_untrack(
            Pointer(to=force_beam_column2d_scratch.pending_displacement_increment).as_imm()
        ),
        unsafe_untrack(Pointer(to=uniaxial_defs)),
        unsafe_untrack(Pointer(to=uniaxial_states)),
        unsafe_untrack(Pointer(to=elem_uniaxial_offsets)),
        unsafe_untrack(Pointer(to=elem_uniaxial_counts)),
        unsafe_untrack(Pointer(to=elem_uniaxial_state_ids)),
        unsafe_untrack(Pointer(to=force_basic_offsets)),
        unsafe_untrack(Pointer(to=force_basic_counts)),
        unsafe_untrack(Pointer(to=force_basic_q)),
        unsafe_untrack(Pointer(to=fiber_section_defs)),
        unsafe_untrack(Pointer(to=fiber_section_cells)),
        unsafe_untrack(Pointer(to=fiber_section_index_by_id)),
        unsafe_untrack(sweep.workers.unsafe_ptr()),
        tangent or capture_newmark,
        assembly_state.reuse_td_concrete_response,
    )
    var batch_start = 0
    var batch_end = 0
    var per_element_ns = 0
    for idx in range(count):
        var e = frame2d_elem_indices[idx]
        if workers > 1:
            if idx == batch_end:
                batch_start = idx
                batch_end = min(count, idx + sweep.work.capacity)
                var start_ns = 0
                if runtime_metrics.enabled:
                    start_ns = Int(perf_counter_ns())
                sweep.work.compute[_Frame2dComputeContext, _compute_frame2d_fiber](
                    ctx, batch_start, batch_end - batch_start
                )
                if runtime_metrics.enabled:
                    per_element_ns = (Int(perf_counter_ns()) - start_ns) // (
                        batch_end - batch_start
                    )
            if elem_uniaxial_counts[e] > 0:
                var slot = idx - batch_start
                if tangent:
                    backend.add_element_matrix_flat(
                        e,
                        elem_free_pool,
                        elem_free_offsets[e],
                        FRAME2D_DOFS,
                        sweep.work.matrices,
                        slot * FRAME2D_DOFS * FRAME2D_DOFS,
                    )
                for a in range(FRAME2D_DOFS):
                    var force = sweep.work.forces[slot * FRAME2D_DOFS + a]
                    F_int[elem_dof_pool[elem_dof_offsets[e] + a]] += force
                    if capture_newmark:
                        force_beam_column2d_scratch.newmark_force[e * FRAME2D_DOFS + a] = force
                if capture_newmark:
                    comptime MATRIX_SIZE = FRAME2D_DOFS * FRAME2D_DOFS
                    for a in range(MATRIX_SIZE):
                        force_beam_column2d_scratch.newmark_tangent[
                            e * MATRIX_SIZE + a
                        ] = sweep.work.matrices[slot * MATRIX_SIZE + a]
                if runtime_metrics.enabled:
                    _profile_metrics_note_element_timing(
                        runtime_metrics, elem_type_tags[e], per_element_ns
                    )
                continue
        var t_elem_start = 0
        if runtime_metrics.enabled:
            t_elem_start = Int(perf_counter_ns())
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
            t0,
        )
        var node_offset = elem_node_offsets[e]
        var i1 = elem_node_pool[node_offset]
        var i2 = elem_node_pool[node_offset + 1]
        var x1 = node_x[i1]
        var y1 = node_y[i1]
        var x2 = node_x[i2]
        var y2 = node_y[i2]
        var sec = sections_by_id[elem_section_ids[e]]
        var dof_offset = elem_dof_offsets[e]
        var free_offset = elem_free_offsets[e]
        for i in range(6):
            dof_map6[i] = elem_dof_pool[dof_offset + i]
        var elem_type = elem_type_tags[e]
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
            t0,
        )
        if elem_type == ElementTypeTag.ElasticBeamColumn2d and sec.timoshenko:
            for a in range(6):
                u_elem6[a] = u[dof_map6[a]]
            var tangent: List[List[Float64]] = []
            var force: List[Float64] = []
            elastic_timoshenko_2d(sec, x2 - x1, y2 - y1, u_elem6, tangent, force, initial_tangent)
            add_timoshenko_uniform_load(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                e,
                load_scale,
                x2 - x1,
                y2 - y1,
                0.0,
                force,
            )
            backend.add_element_matrix(e, elem_free_pool, free_offset, 6, tangent)
            if not initial_tangent:
                for a in range(6):
                    F_int[dof_map6[a]] += force[a]
                    if capture_newmark:
                        force_beam_column2d_scratch.newmark_force[e * 6 + a] = force[a]
            continue
        var tabulated_elastic_disp = _uses_tabulated_elastic_disp_stiffness(
            elem_type, elem_geom_tags[e], elem_integration_tags[e], elem_num_int_pts[e], sec
        )
        if initial_tangent:
            var initial: List[List[Float64]] = []
            if (
                tabulated_elastic_disp
                or sec.elastic_force
                or sec.mixed_elastic
                or sec.cbdi.include_shear
                or (
                    (sec.integrated_shear or sec.integrated_nonlinear)
                    and sec.type == "ElasticSection2d"
                )
            ):
                var zero: List[Float64] = []
                zero.resize(6, 0.0)
                var force: List[Float64] = []
                var _ = elastic_beam_column2d_global_tangent_and_internal(
                    e,
                    x1,
                    y1,
                    x2,
                    y2,
                    zero,
                    _geom_transf_name_from_tag(elem_geom_tags[e]),
                    _beam_integration_name_from_tag(elem_integration_tags[e]),
                    elem_num_int_pts[e],
                    sec,
                    not tabulated_elastic_disp,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    0.0,
                    force_beam_column2d_scratch,
                    initial,
                    force,
                )
                backend.add_element_matrix(e, elem_free_pool, free_offset, 6, initial)
                continue
            if elem_type == ElementTypeTag.ElasticBeamColumn2d or (
                sec.type == "ElasticSection2d"
                and not assembly_model.typed_elements[e].uses_elastic_force_compatibility(sec)
            ):
                initial = beam_global_stiffness(sec.E, sec.A, sec.I, x1, y1, x2, y2, sec.bending_z)
                backend.add_element_matrix(e, elem_free_pool, free_offset, 6, initial)
                continue
            if sec.integrated_shear or sec.integrated_nonlinear:
                var section_index = fiber_section_index_by_id[elem_section_ids[e]]
                var zero: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                var force: List[Float64] = []
                disp_beam_column2d_global_tangent_and_internal(
                    e,
                    x1,
                    y1,
                    x2,
                    y2,
                    zero,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    0.0,
                    fiber_section_defs[section_index],
                    fiber_section_cells,
                    uniaxial_defs,
                    uniaxial_states,
                    elem_uniaxial_state_ids,
                    elem_uniaxial_offsets[e],
                    elem_uniaxial_counts[e],
                    _geom_transf_name_from_tag(elem_geom_tags[e]),
                    _beam_integration_name_from_tag(elem_integration_tags[e]),
                    elem_num_int_pts[e],
                    initial,
                    force,
                    integrated_shear=sec.integrated_shear,
                    initial=True,
                    geometric=sec.integrated_nonlinear,
                )
                backend.add_element_matrix(e, elem_free_pool, free_offset, 6, initial)
                continue
            if elem_type == ElementTypeTag.ForceBeamColumn2d and not sec.hinge_radau.is_defined():
                var section_index = fiber_section_index_by_id[elem_section_ids[e]]
                force_beam_column2d_initial_global_stiffness(
                    x1,
                    y1,
                    x2,
                    y2,
                    _beam_integration_name_from_tag(elem_integration_tags[e]),
                    elem_num_int_pts[e],
                    fiber_section_defs[section_index],
                    fiber_section_cells,
                    uniaxial_defs,
                    force_beam_column2d_scratch,
                    initial,
                )
                backend.add_element_matrix(e, elem_free_pool, free_offset, 6, initial)
                continue
        if elem_type == ElementTypeTag.ElasticBeamColumn2d:
            var f_load_global = beam2d_element_load_global_array(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                e,
                load_scale,
                x1,
                y1,
                x2,
                y2,
                thermal=sec.modified_beam_temperature(),
            )
            if elem_geom_tags[e] == GeomTransfTag.Corotational:
                var k_global: List[List[Float64]] = []
                var f_elem: List[Float64] = []
                for i in range(6):
                    u_elem6[i] = u[dof_map6[i]]
                beam2d_corotational_global_tangent_and_internal(
                    sec.E, sec.A, sec.I, x1, y1, x2, y2, u_elem6, k_global, f_elem, sec.bending_z
                )
                backend.add_element_matrix(e, elem_free_pool, free_offset, 6, k_global)
                for a in range(6):
                    F_int[dof_map6[a]] += f_elem[a] - f_load_global[a]
                    if capture_newmark:
                        force_beam_column2d_scratch.newmark_force[e * 6 + a] = (
                            f_elem[a] - f_load_global[a]
                        )
            else:
                for i in range(6):
                    u_elem6[i] = u[dof_map6[i]]
                if elem_geom_tags[e] == GeomTransfTag.Linear:
                    beam2d_global_stiffness_flat(
                        sec.E, sec.A, sec.I, x1, y1, x2, y2, k_flat, sec.bending_z
                    )
                elif elem_geom_tags[e] == GeomTransfTag.PDelta:
                    beam2d_pdelta_global_stiffness_flat(
                        sec.E, sec.A, sec.I, x1, y1, x2, y2, u_elem6, k_flat, sec.bending_z
                    )
                else:
                    abort("unsupported geomTransf tag")
                backend.add_element_matrix_flat(e, elem_free_pool, free_offset, 6, k_flat)
                var f_elem = beam2d_global_internal_force_array(
                    sec.E,
                    sec.A,
                    sec.I,
                    x1,
                    y1,
                    x2,
                    y2,
                    u_elem6,
                    sec.bending_z,
                    pdelta=elem_geom_tags[e] == GeomTransfTag.PDelta,
                )
                for a in range(6):
                    f_elem[a] -= f_load_global[a]
                    F_int[dof_map6[a]] += f_elem[a]
                    if capture_newmark:
                        force_beam_column2d_scratch.newmark_force[e * 6 + a] = f_elem[a]
                if len(force_beam_column2d_scratch.recorder_force_slots) > 0:
                    var slot = force_beam_column2d_scratch.recorder_force_slots[e]
                    if slot >= 0:
                        force_beam_column2d_scratch.recorder_forces[slot] = f_elem^
            if runtime_metrics.enabled:
                _profile_metrics_note_element_timing(
                    runtime_metrics,
                    elem_type,
                    Int(perf_counter_ns()) - t_elem_start,
                )
            continue

        for i in range(6):
            u_elem6[i] = u[dof_map6[i]]
        var k_global: List[List[Float64]] = []
        var f_global: List[Float64] = []
        if sec.type == "ElasticSection2d" and not assembly_model.typed_elements[
            e
        ].uses_elastic_force_compatibility(sec):
            if (
                tabulated_elastic_disp
                or sec.cbdi.enabled()
                or sec.elastic_force
                or sec.mixed_elastic
                or sec.shear_rigidity_y != 0.0
                or sec.integrated_shear
                or sec.integrated_nonlinear
                or sec.hinge_radau.is_defined()
                or elem_geom_tags[e] == GeomTransfTag.Corotational
                or force_beam_column2d_has_element_load(e, elem_type, elem_load_offsets)
            ):
                var q_offset = force_basic_offsets[e]
                var state_offset = max(0, q_offset)
                var q = elastic_beam_column2d_global_tangent_and_internal(
                    e,
                    x1,
                    y1,
                    x2,
                    y2,
                    u_elem6,
                    _geom_transf_name_from_tag(elem_geom_tags[e]),
                    _beam_integration_name_from_tag(elem_integration_tags[e]),
                    elem_num_int_pts[e],
                    sec,
                    elem_type == ElementTypeTag.ForceBeamColumn2d,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    load_scale,
                    force_beam_column2d_scratch,
                    k_global,
                    f_global,
                    Span(force_basic_q)[state_offset : state_offset + force_basic_counts[e]],
                )
                if elem_type == ElementTypeTag.ForceBeamColumn2d and q_offset >= 0:
                    force_basic_q[q_offset] = q[0]
                    force_basic_q[q_offset + 1] = q[1]
                    force_basic_q[q_offset + 2] = q[2]
                backend.add_element_matrix(e, elem_free_pool, free_offset, 6, k_global)
                for a in range(6):
                    F_int[dof_map6[a]] += f_global[a]
                continue
            var f_load_global = beam2d_element_load_global(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                e,
                load_scale,
                x1,
                y1,
                x2,
                y2,
                thermal=sec.modified_beam_temperature(),
            )
            if elem_geom_tags[e] == GeomTransfTag.Linear:
                k_global = beam_global_stiffness(sec.E, sec.A, sec.I, x1, y1, x2, y2, sec.bending_z)
            elif elem_geom_tags[e] == GeomTransfTag.PDelta:
                k_global = beam2d_pdelta_global_stiffness(
                    sec.E, sec.A, sec.I, x1, y1, x2, y2, u_elem6, sec.bending_z
                )
            else:
                abort("forceBeamColumn2d/dispBeamColumn2d supports geomTransf Linear or PDelta")
            f_global.resize(6, 0.0)
            for a in range(6):
                f_global[a] = _dot_row_simd(k_global[a], dof_map6, u, 6)
            backend.add_element_matrix(e, elem_free_pool, free_offset, 6, k_global)
            for a in range(6):
                F_int[dof_map6[a]] += f_global[a] - f_load_global[a]
            if runtime_metrics.enabled:
                _profile_metrics_note_element_timing(
                    runtime_metrics,
                    elem_type,
                    Int(perf_counter_ns()) - t_elem_start,
                )
            continue

        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_fiber,
            t0,
        )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
            t0,
        )
        ref output = sweep.workers[0]
        _evaluate_frame2d_fiber(
            ctx,
            e,
            elem_type,
            x1,
            y1,
            x2,
            y2,
            u_elem6,
            force_beam_column2d_scratch,
            output.matrix,
            output.force,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
            t0,
        )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
            t0,
        )
        backend.add_element_matrix(e, elem_free_pool, free_offset, 6, output.matrix)
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
            t0,
        )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
            t0,
        )
        for a in range(6):
            F_int[dof_map6[a]] += output.force[a]
            if capture_newmark:
                force_beam_column2d_scratch.newmark_force[e * 6 + a] = output.force[a]
                for b in range(6):
                    force_beam_column2d_scratch.newmark_tangent[e * 36 + a * 6 + b] = output.matrix[
                        a
                    ][b]
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
            t0,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_fiber,
            t0,
        )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                elem_type,
                Int(perf_counter_ns()) - t_elem_start,
            )

    if workers > 1:
        for worker in range(len(sweep.workers)):
            if sweep.workers[worker].kernel.compatibility_failed:
                force_beam_column2d_scratch.compatibility_failed = True
                break

    if not initial_tangent:
        force_beam_column2d_scratch.pending_displacement_increment.clear()


def update_reverted_force_beams_2d(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    active_loads: ActiveElementLoadState,
    force_beam_indices: List[Int],
    u: List[Float64],
) raises:
    if not force_beam_indices:
        return
    var profile = AnalysisProfile()
    var scratch = ForceBeamColumn2dScratch()
    scratch.update_after_revert = True
    var sweep = Frame2dAssemblyScratch()
    var dof_map = List[Int](length=6, fill=0)
    var displacements = List[Float64](length=6, fill=0.0)
    var tangent: List[Float64] = []
    var force = List[Float64](length=len(u), fill=0.0)
    var sink = NullMatrixSink()
    _assemble_frame2d_native_soa_indices(
        assembly_model,
        assembly_state,
        profile,
        active_loads,
        force_beam_indices,
        assembly_model.elem_dof_offsets,
        assembly_model.elem_dof_pool,
        1.0,
        u,
        scratch,
        sweep,
        dof_map,
        displacements,
        tangent,
        sink,
        force,
        record_events=False,
    )


def _assemble_frame2d_soa_indices(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    active_loads: ActiveElementLoadState,
    frame2d_elem_indices: List[Int],
    load_scale: Float64,
    u: List[Float64],
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut dof_map6: List[Int],
    mut u_elem6: List[Float64],
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
    record_events: Bool = True,
) raises:
    ref node_x = assembly_model.node_x
    ref node_y = assembly_model.node_y
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    ref elem_dof_pool = assembly_model.elem_dof_pool
    ref elem_node_offsets = assembly_model.elem_node_offsets
    ref elem_node_pool = assembly_model.elem_node_pool
    ref elem_type_tags = assembly_model.elem_type_tags
    ref elem_geom_tags = assembly_model.elem_geom_tags
    ref elem_section_ids = assembly_model.elem_section_ids
    ref elem_integration_tags = assembly_model.elem_integration_tags
    ref elem_num_int_pts = assembly_model.elem_num_int_pts
    ref element_loads = active_loads.element_loads
    ref elem_load_offsets = active_loads.elem_load_offsets
    ref elem_load_pool = active_loads.elem_load_pool
    ref sections_by_id = assembly_model.typed_sections_by_id
    ref uniaxial_defs = assembly_model.uniaxial_defs
    ref uniaxial_states = assembly_state.uniaxial_states
    ref elem_uniaxial_offsets = assembly_model.elem_uniaxial_offsets
    ref elem_uniaxial_counts = assembly_model.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = assembly_model.elem_uniaxial_state_ids
    ref force_basic_offsets = assembly_model.force_basic_offsets
    ref force_basic_counts = assembly_model.force_basic_counts
    ref force_basic_q = assembly_state.force_basic_q
    ref fiber_section_defs = assembly_state.fiber_section_defs
    ref fiber_section_cells = assembly_model.fiber_section_cells
    ref fiber_section_index_by_id = assembly_model.fiber_section_index_by_id
    var do_profile = record_events and profile.enabled
    var t0 = profile.t0
    ref events = profile.events
    ref events_need_comma = profile.events_need_comma
    var frame_assemble_fiber = PROFILE_FRAME_ASSEMBLE_FIBER
    ref runtime_metrics = profile.metrics
    for idx in range(len(frame2d_elem_indices)):
        var e = frame2d_elem_indices[idx]
        var t_elem_start = 0
        if runtime_metrics.enabled:
            t_elem_start = Int(perf_counter_ns())
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
            t0,
        )
        var node_offset = elem_node_offsets[e]
        var i1 = elem_node_pool[node_offset]
        var i2 = elem_node_pool[node_offset + 1]
        var x1 = node_x[i1]
        var y1 = node_y[i1]
        var x2 = node_x[i2]
        var y2 = node_y[i2]
        var sec = sections_by_id[elem_section_ids[e]]
        var dof_offset = elem_dof_offsets[e]
        for i in range(6):
            dof_map6[i] = elem_dof_pool[dof_offset + i]
        var elem_type = elem_type_tags[e]
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
            t0,
        )
        if elem_type == ElementTypeTag.ElasticBeamColumn2d and sec.timoshenko:
            for a in range(6):
                u_elem6[a] = u[dof_map6[a]]
            var tangent: List[List[Float64]] = []
            var force: List[Float64] = []
            elastic_timoshenko_2d(sec, x2 - x1, y2 - y1, u_elem6, tangent, force)
            add_timoshenko_uniform_load(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                e,
                load_scale,
                x2 - x1,
                y2 - y1,
                0.0,
                force,
            )
            for a in range(6):
                _scatter_add_row[6](K, dof_map6[a], tangent[a], dof_map6)
                F_int[dof_map6[a]] += force[a]
            continue
        if elem_type == ElementTypeTag.ElasticBeamColumn2d:
            var k_global: List[List[Float64]] = []
            var f_elem: List[Float64] = []
            var f_load_global = beam2d_element_load_global(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                e,
                load_scale,
                x1,
                y1,
                x2,
                y2,
                thermal=sec.modified_beam_temperature(),
            )
            if elem_geom_tags[e] == GeomTransfTag.Linear:
                k_global = beam_global_stiffness(sec.E, sec.A, sec.I, x1, y1, x2, y2, sec.bending_z)
            elif elem_geom_tags[e] == GeomTransfTag.PDelta:
                for i in range(6):
                    u_elem6[i] = u[dof_map6[i]]
                k_global = beam2d_pdelta_global_stiffness(
                    sec.E, sec.A, sec.I, x1, y1, x2, y2, u_elem6, sec.bending_z
                )
                f_elem = beam2d_pdelta_global_internal_force(
                    sec.E, sec.A, sec.I, x1, y1, x2, y2, u_elem6, sec.bending_z
                )
            elif elem_geom_tags[e] == GeomTransfTag.Corotational:
                for i in range(6):
                    u_elem6[i] = u[dof_map6[i]]
                beam2d_corotational_global_tangent_and_internal(
                    sec.E, sec.A, sec.I, x1, y1, x2, y2, u_elem6, k_global, f_elem, sec.bending_z
                )
            else:
                abort("unsupported geomTransf tag")

            if len(f_elem) != 0:
                for a in range(6):
                    var Aidx = dof_map6[a]
                    _scatter_add_row[6](K, Aidx, k_global[a], dof_map6)
                    F_int[Aidx] += f_elem[a] - f_load_global[a]
            else:
                for a in range(6):
                    var Aidx = dof_map6[a]
                    F_int[Aidx] += (
                        _scatter_add_and_dot_row_simd(K, Aidx, k_global[a], dof_map6, u, 6)
                        - f_load_global[a]
                    )
            if runtime_metrics.enabled:
                _profile_metrics_note_element_timing(
                    runtime_metrics,
                    elem_type,
                    Int(perf_counter_ns()) - t_elem_start,
                )
            continue

        for i in range(6):
            u_elem6[i] = u[dof_map6[i]]
        var k_global: List[List[Float64]] = []
        var f_global: List[Float64] = []
        if sec.type == "ElasticSection2d" and not assembly_model.typed_elements[
            e
        ].uses_elastic_force_compatibility(sec):
            if (
                _uses_tabulated_elastic_disp_stiffness(
                    elem_type, elem_geom_tags[e], elem_integration_tags[e], elem_num_int_pts[e], sec
                )
                or sec.cbdi.enabled()
                or sec.elastic_force
                or sec.mixed_elastic
                or sec.shear_rigidity_y != 0.0
                or sec.integrated_shear
                or sec.integrated_nonlinear
                or sec.hinge_radau.is_defined()
                or elem_geom_tags[e] == GeomTransfTag.Corotational
                or force_beam_column2d_has_element_load(e, elem_type, elem_load_offsets)
            ):
                var q_offset = force_basic_offsets[e]
                var state_offset = max(0, q_offset)
                var q = elastic_beam_column2d_global_tangent_and_internal(
                    e,
                    x1,
                    y1,
                    x2,
                    y2,
                    u_elem6,
                    _geom_transf_name_from_tag(elem_geom_tags[e]),
                    _beam_integration_name_from_tag(elem_integration_tags[e]),
                    elem_num_int_pts[e],
                    sec,
                    elem_type == ElementTypeTag.ForceBeamColumn2d,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    load_scale,
                    force_beam_column2d_scratch,
                    k_global,
                    f_global,
                    Span(force_basic_q)[state_offset : state_offset + force_basic_counts[e]],
                )
                if elem_type == ElementTypeTag.ForceBeamColumn2d and q_offset >= 0:
                    force_basic_q[q_offset] = q[0]
                    force_basic_q[q_offset + 1] = q[1]
                    force_basic_q[q_offset + 2] = q[2]
                for a in range(6):
                    var Aidx = dof_map6[a]
                    _scatter_add_row[6](K, Aidx, k_global[a], dof_map6)
                    F_int[Aidx] += f_global[a]
                continue
            var f_load_global = beam2d_element_load_global(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                e,
                load_scale,
                x1,
                y1,
                x2,
                y2,
                thermal=sec.modified_beam_temperature(),
            )
            if elem_geom_tags[e] == GeomTransfTag.Linear:
                k_global = beam_global_stiffness(sec.E, sec.A, sec.I, x1, y1, x2, y2, sec.bending_z)
            elif elem_geom_tags[e] == GeomTransfTag.PDelta:
                k_global = beam2d_pdelta_global_stiffness(
                    sec.E, sec.A, sec.I, x1, y1, x2, y2, u_elem6, sec.bending_z
                )
            else:
                abort("forceBeamColumn2d/dispBeamColumn2d supports geomTransf Linear or PDelta")
            f_global.resize(6, 0.0)
            for a in range(6):
                var sum = 0.0
                for b in range(6):
                    sum += k_global[a][b] * u_elem6[b]
                f_global[a] = sum
            for a in range(6):
                var Aidx = dof_map6[a]
                _scatter_add_row[6](K, Aidx, k_global[a], dof_map6)
                F_int[Aidx] += f_global[a] - f_load_global[a]
            if runtime_metrics.enabled:
                _profile_metrics_note_element_timing(
                    runtime_metrics,
                    elem_type,
                    Int(perf_counter_ns()) - t_elem_start,
                )
            continue

        var sec_index = fiber_section_index_by_id[elem_section_ids[e]]
        ref sec_def = fiber_section_defs[sec_index]
        var elem_offset = elem_uniaxial_offsets[e]
        var elem_state_count = elem_uniaxial_counts[e]
        var geom_name = _geom_transf_name_from_tag(elem_geom_tags[e])
        var integration_name = _beam_integration_name_from_tag(elem_integration_tags[e])
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_fiber,
            t0,
        )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
            t0,
        )
        var k_elem6: List[List[Float64]] = []
        var f_elem6: List[Float64] = []
        if elem_type == ElementTypeTag.ForceBeamColumn2d:
            force_beam_column2d_global_tangent_and_internal(
                e,
                x1,
                y1,
                x2,
                y2,
                u_elem6,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                sec_def,
                fiber_section_cells,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_offset,
                elem_state_count,
                geom_name,
                integration_name,
                elem_num_int_pts[e],
                force_basic_q,
                force_basic_offsets[e],
                force_basic_counts[e],
                runtime_metrics,
                force_beam_column2d_scratch,
                k_elem6,
                f_elem6,
                sec.hinge_radau,
                assembly_model.typed_elements[e].force_beam_iterations,
            )
        else:
            disp_beam_column2d_global_tangent_and_internal(
                e,
                x1,
                y1,
                x2,
                y2,
                u_elem6,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                sec_def,
                fiber_section_cells,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_offset,
                elem_state_count,
                geom_name,
                integration_name,
                elem_num_int_pts[e],
                k_elem6,
                f_elem6,
                cooling_predictor=assembly_state.reuse_td_concrete_response,
                integrated_shear=sec.integrated_shear,
                geometric=sec.integrated_nonlinear,
            )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
            t0,
        )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
            t0,
        )
        for a in range(6):
            var Aidx = dof_map6[a]
            _scatter_add_row[6](K, Aidx, k_elem6[a], dof_map6)
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
            t0,
        )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
            t0,
        )
        for a in range(6):
            var Aidx = dof_map6[a]
            F_int[Aidx] += f_elem6[a]
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
            t0,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_fiber,
            t0,
        )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                elem_type,
                Int(perf_counter_ns()) - t_elem_start,
            )


def _assemble_frame2d_element(
    e: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    sections_by_id: List[SectionInput],
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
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
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut dof_map6: List[Int],
    mut u_elem6: List[Float64],
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
) raises:
    var elem_type = elem.type_tag
    if (
        elem_type != ElementTypeTag.ElasticBeamColumn2d
        and elem_type != ElementTypeTag.ForceBeamColumn2d
        and elem_type != ElementTypeTag.DispBeamColumn2d
    ):
        return

    var node1 = nodes[elem.node_index_1]
    var node2 = nodes[elem.node_index_2]
    var dof_offset = elem_dof_offsets[e]
    for i in range(6):
        dof_map6[i] = elem_dof_pool[dof_offset + i]

    var sec = sections_by_id[elem.section]
    if elem_type == ElementTypeTag.ElasticBeamColumn2d and sec.timoshenko:
        for a in range(6):
            u_elem6[a] = u[dof_map6[a]]
        var tangent: List[List[Float64]] = []
        var force: List[Float64] = []
        elastic_timoshenko_2d(sec, node2.x - node1.x, node2.y - node1.y, u_elem6, tangent, force)
        add_timoshenko_uniform_load(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            e,
            load_scale,
            node2.x - node1.x,
            node2.y - node1.y,
            0.0,
            force,
        )
        for a in range(6):
            _scatter_add_row[6](K, dof_map6[a], tangent[a], dof_map6)
            F_int[dof_map6[a]] += force[a]
        return
    if elem_type == ElementTypeTag.ElasticBeamColumn2d:
        var k_global: List[List[Float64]] = []
        var f_elem: List[Float64] = []
        var f_load_global = beam2d_element_load_global(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            e,
            load_scale,
            node1.x,
            node1.y,
            node2.x,
            node2.y,
            thermal=sec.modified_beam_temperature(),
        )
        var geom = elem.geom_transf
        if geom == "Linear":
            k_global = beam_global_stiffness(
                sec.E, sec.A, sec.I, node1.x, node1.y, node2.x, node2.y, sec.bending_z
            )
        elif geom == "PDelta":
            for i in range(6):
                u_elem6[i] = u[dof_map6[i]]
            k_global = beam2d_pdelta_global_stiffness(
                sec.E, sec.A, sec.I, node1.x, node1.y, node2.x, node2.y, u_elem6, sec.bending_z
            )
            f_elem = beam2d_pdelta_global_internal_force(
                sec.E, sec.A, sec.I, node1.x, node1.y, node2.x, node2.y, u_elem6, sec.bending_z
            )
        elif geom == "Corotational":
            for i in range(6):
                u_elem6[i] = u[dof_map6[i]]
            beam2d_corotational_global_tangent_and_internal(
                sec.E,
                sec.A,
                sec.I,
                node1.x,
                node1.y,
                node2.x,
                node2.y,
                u_elem6,
                k_global,
                f_elem,
                sec.bending_z,
            )
        else:
            abort("unsupported geomTransf: " + geom)

        if len(f_elem) != 0:
            for a in range(6):
                var Aidx = dof_map6[a]
                _scatter_add_row[6](K, Aidx, k_global[a], dof_map6)
                F_int[Aidx] += f_elem[a] - f_load_global[a]
        else:
            for a in range(6):
                var Aidx = dof_map6[a]
                F_int[Aidx] += (
                    _scatter_add_and_dot_row_simd(K, Aidx, k_global[a], dof_map6, u, 6)
                    - f_load_global[a]
                )
        return

    for i in range(6):
        u_elem6[i] = u[dof_map6[i]]
    var k_global: List[List[Float64]] = []
    var f_global: List[Float64] = []
    if sec.type == "ElasticSection2d" and not elem.uses_elastic_force_compatibility(sec):
        if (
            _uses_tabulated_elastic_disp_stiffness(
                elem_type,
                elem.geom_tag,
                beam_integration_tag(elem.integration),
                elem.num_int_pts,
                sec,
            )
            or sec.cbdi.enabled()
            or sec.elastic_force
            or sec.mixed_elastic
            or sec.shear_rigidity_y != 0.0
            or sec.integrated_shear
            or sec.integrated_nonlinear
            or sec.hinge_radau.is_defined()
            or elem.geom_tag == GeomTransfTag.Corotational
            or force_beam_column2d_has_element_load(e, elem_type, elem_load_offsets)
        ):
            var q_offset = force_basic_offsets[e]
            var state_offset = max(0, q_offset)
            var q = elastic_beam_column2d_global_tangent_and_internal(
                e,
                node1.x,
                node1.y,
                node2.x,
                node2.y,
                u_elem6,
                elem.geom_transf,
                elem.integration,
                elem.num_int_pts,
                sec,
                elem_type == ElementTypeTag.ForceBeamColumn2d,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                force_beam_column2d_scratch,
                k_global,
                f_global,
                Span(force_basic_q)[state_offset : state_offset + force_basic_counts[e]],
            )
            if elem_type == ElementTypeTag.ForceBeamColumn2d and q_offset >= 0:
                force_basic_q[q_offset] = q[0]
                force_basic_q[q_offset + 1] = q[1]
                force_basic_q[q_offset + 2] = q[2]
            for a in range(6):
                var Aidx = dof_map6[a]
                _scatter_add_row[6](K, Aidx, k_global[a], dof_map6)
                F_int[Aidx] += f_global[a]
            return
        var f_load_global = beam2d_element_load_global(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            e,
            load_scale,
            node1.x,
            node1.y,
            node2.x,
            node2.y,
            thermal=sec.modified_beam_temperature(),
        )
        var geom = elem.geom_transf
        if geom == "Linear":
            k_global = beam_global_stiffness(
                sec.E, sec.A, sec.I, node1.x, node1.y, node2.x, node2.y, sec.bending_z
            )
        elif geom == "PDelta":
            k_global = beam2d_pdelta_global_stiffness(
                sec.E, sec.A, sec.I, node1.x, node1.y, node2.x, node2.y, u_elem6, sec.bending_z
            )
        else:
            abort("forceBeamColumn2d/dispBeamColumn2d supports geomTransf Linear or PDelta")
        f_global.resize(6, 0.0)
        for a in range(6):
            var sum = 0.0
            for b in range(6):
                sum += k_global[a][b] * u_elem6[b]
            f_global[a] = sum
        for a in range(6):
            var Aidx = dof_map6[a]
            _scatter_add_row[6](K, Aidx, k_global[a], dof_map6)
            F_int[Aidx] += f_global[a] - f_load_global[a]
        return

    var sec_index = fiber_section_index_by_id[elem.section]
    ref sec_def = fiber_section_defs[sec_index]
    var elem_offset = elem_uniaxial_offsets[e]
    var elem_state_count = elem_uniaxial_counts[e]
    var k_elem6: List[List[Float64]] = []
    var f_elem6: List[Float64] = []
    if elem_type == ElementTypeTag.ForceBeamColumn2d:
        force_beam_column2d_global_tangent_and_internal(
            e,
            node1.x,
            node1.y,
            node2.x,
            node2.y,
            u_elem6,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            sec_def,
            fiber_section_cells,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_offset,
            elem_state_count,
            elem.geom_transf,
            elem.integration,
            elem.num_int_pts,
            force_basic_q,
            force_basic_offsets[e],
            force_basic_counts[e],
            force_beam_column2d_scratch,
            k_elem6,
            f_elem6,
            sec.hinge_radau,
            elem.force_beam_iterations,
        )
    else:
        disp_beam_column2d_global_tangent_and_internal(
            e,
            node1.x,
            node1.y,
            node2.x,
            node2.y,
            u_elem6,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            sec_def,
            fiber_section_cells,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_offset,
            elem_state_count,
            elem.geom_transf,
            elem.integration,
            elem.num_int_pts,
            k_elem6,
            f_elem6,
            integrated_shear=sec.integrated_shear,
            geometric=sec.integrated_nonlinear,
        )
    for a in range(6):
        var Aidx = dof_map6[a]
        _scatter_add_row[6](K, Aidx, k_elem6[a], dof_map6)
        F_int[Aidx] += f_elem6[a]
