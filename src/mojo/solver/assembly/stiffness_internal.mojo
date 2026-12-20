from elements.sfi_mvlem import sfi_mvlem_2d_form_tangent
from solver.run_case.recorder.responses import _element_force_global_for_recorder
from materials.uniaxial.core import has_asd_concrete_1d
from solver.run_case.input_types import ElementInput, NodeInput
from solver.assembly.section_link import _initial_fiber_section_tangent, section_link_response
from solver.assembly.context import (
    ActiveElementLoadState,
    AssemblyModel,
    AssemblyScratch,
    AssemblyState,
    PredictorTruss,
)
from materials.uniaxial.core import uni_mat_needs_trial_rate
from std.collections import List
from std.math import hypot, isfinite, sqrt
from sections.fiber_kernels import fiber_same_bits
from std.os import abort
from std.time import perf_counter_ns

from elements import ForceBeamColumn2dScratch
from solver.assembly.truss_trial import set_truss2_trial
from elements.corot_truss import CorotTrussChord, TrussVector
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_set_trial_strain,
    uniaxial_set_trial_strain_rate,
)
from solver.assembly.frame3d_scratch import (
    Frame3dAssemblyScratch,
)
from solver.assembly.stiffness_internal_frame2d import (
    _assemble_frame2d_element,
    _assemble_frame2d_native_soa_indices,
    _assemble_frame2d_soa_indices,
)
from solver.assembly.stiffness_internal_frame3d import (
    _assemble_frame3d_element,
    _assemble_frame3d_native_soa_indices,
    prepare_gpu_fibers,
    _assemble_frame3d_soa_indices,
)
from solver.assembly.stiffness_internal_links import (
    _assemble_two_node_link_element_native,
    _assemble_two_node_link_element,
    _assemble_zero_length_element_native,
    _assemble_zero_length_element,
)
from solver.assembly.stiffness_internal_shared import (
    _assembly_filter_accepts_element,
    _beam_integration_name_from_tag,
    _build_elem_dof_soa,
    _elem_dof,
    _elem_dof_map,
    _geom_transf_name_from_tag,
    _profile_scope_close,
    _profile_scope_open,
    _scatter_add_and_dot_row_simd,
    _scatter_add_row,
    _zero_matrix,
    _zero_vector,
)
from solver.assembly.stiffness_internal_surface import (
    _assemble_surface_element,
    _assemble_surface_native_soa_indices,
    _assemble_surface_soa_indices,
)
from solver.dof import node_dof_index
from elements.corotational3d import Corotational3dState
from solver.profile import (
    AnalysisProfile,
    PROFILE_FRAME_ASSEMBLE_FIBER,
    PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
    PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
    PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
    PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
    PROFILE_FRAME_ASSEMBLE_UNIAXIAL,
    PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
    _profile_metrics_note_element_timing,
)
from solver.run_case.helpers import (
    aggregator_section2d_set_trial_from_offset,
    eval_zero_length_section2d,
    eval_zero_length_section3d,
)
from solver.sparse_pattern import ElementMatrixSink, NullMatrixSink
from sections import fiber_section2d_set_trial_from_offset
from tag_types import BeamIntegrationTag, ElementTypeTag, GeomTransfTag, UniMaterialTypeTag


def assemble_global_stiffness_typed[
    use_cached_frame2d_tangent: Bool = False,
    use_sfi_mvlem_current_tangent: Bool = False,
    use_corot_truss_tangent: Bool = False,
](
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    u: List[Float64],
    active_loads: ActiveElementLoadState = ActiveElementLoadState(),
    load_scale: Float64 = 0.0,
    corotational_states: List[Corotational3dState] = List[Corotational3dState](),
) raises -> List[List[Float64]]:
    var node_count = assembly_model.node_count
    var ndf = assembly_model.ndf
    var total_dofs = node_count * ndf
    var K: List[List[Float64]] = []
    for _ in range(total_dofs):
        var row: List[Float64] = []
        row.resize(total_dofs, 0.0)
        K.append(row^)
    var F_int: List[Float64] = []
    F_int.resize(total_dofs, 0.0)
    assemble_global_stiffness_and_internal[
        use_cached_frame3d_tangent=True,
        use_cached_frame2d_tangent=use_cached_frame2d_tangent,
        use_sfi_mvlem_current_tangent=use_sfi_mvlem_current_tangent,
        use_corot_truss_tangent=use_corot_truss_tangent,
    ](
        assembly_model,
        assembly_state,
        active_loads,
        load_scale,
        u,
        K,
        F_int,
        corotational_states=corotational_states,
    )
    return K^


def assemble_link_stiffness_typed(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    u: List[Float64],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    mut assembly_scratch: AssemblyScratch,
    only_rayleigh_participating: Bool,
    mut K: List[List[Float64]],
) raises:
    var node_count = assembly_model.node_count
    var ndf = assembly_model.ndf
    var total_dofs = node_count * ndf
    var F_dummy: List[Float64] = []
    F_dummy.resize(total_dofs, 0.0)
    var filter_mode = 1
    if only_rayleigh_participating:
        filter_mode = 2
    _assemble_global_stiffness_and_internal_filtered(
        assembly_model,
        assembly_state,
        ActiveElementLoadState(),
        0.0,
        u,
        elem_dof_offsets,
        elem_dof_pool,
        assembly_scratch,
        filter_mode,
        K,
        F_dummy,
    )


def assemble_internal_forces_typed_soa(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    active_loads: ActiveElementLoadState,
    frame2d_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    load_scale: Float64,
    u: List[Float64],
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    v: List[Float64] = List[Float64](),
    dt: Float64 = 0.0,
    domain_time: Optional[Float64] = None,
    material_domain_step: Optional[Float64] = None,
    update_bearing: Bool = True,
) raises -> List[Float64]:
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    ref elem_dof_pool = assembly_model.elem_dof_pool
    var node_count = assembly_model.node_count
    var ndf = assembly_model.ndf
    var total_dofs = node_count * ndf
    # No tangent is needed here, so element matrices go to a sink that drops
    # them. The sink ignores the free-equation map; the DOF map stands in for it.
    var matrix_sink = NullMatrixSink()
    var F_int: List[Float64] = []
    F_int.resize(total_dofs, 0.0)
    var assembly_scratch = AssemblyScratch()
    var profile = AnalysisProfile()
    assemble_global_stiffness_and_internal_native_soa(
        assembly_model,
        assembly_state,
        profile,
        active_loads,
        elem_dof_offsets,
        elem_dof_pool,
        frame2d_elem_indices,
        quad_elem_indices,
        load_scale,
        u,
        force_beam_column2d_scratch,
        force_beam_column3d_scratch,
        assembly_scratch,
        matrix_sink,
        F_int,
        v,
        dt,
        domain_time=domain_time,
        material_domain_step=material_domain_step,
        update_bearing=update_bearing,
        record_events=False,
    )
    return F_int^


def assemble_internal_forces_typed(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    u: List[Float64],
    active_loads: ActiveElementLoadState = ActiveElementLoadState(),
    load_scale: Float64 = 0.0,
) raises -> List[Float64]:
    var node_count = assembly_model.node_count
    var ndf = assembly_model.ndf
    var total_dofs = node_count * ndf
    var K_dummy: List[List[Float64]] = []
    for _ in range(total_dofs):
        var row: List[Float64] = []
        row.resize(total_dofs, 0.0)
        K_dummy.append(row^)
    var F_int: List[Float64] = []
    F_int.resize(total_dofs, 0.0)
    assemble_global_stiffness_and_internal(
        assembly_model,
        assembly_state,
        active_loads,
        load_scale,
        u,
        K_dummy,
        F_int,
    )
    return F_int^


def assemble_global_stiffness_typed_soa(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    frame2d_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    u: List[Float64],
    active_loads: ActiveElementLoadState = ActiveElementLoadState(),
    load_scale: Float64 = 0.0,
) raises -> List[List[Float64]]:
    var node_count = assembly_model.node_count
    var ndf = assembly_model.ndf
    var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
    var force_beam_column3d_scratch = Frame3dAssemblyScratch()
    var total_dofs = node_count * ndf
    var K: List[List[Float64]] = []
    for _ in range(total_dofs):
        var row: List[Float64] = []
        row.resize(total_dofs, 0.0)
        K.append(row^)
    var F_int_dummy: List[Float64] = []
    F_int_dummy.resize(total_dofs, 0.0)
    var assembly_scratch = AssemblyScratch()
    var profile = AnalysisProfile()
    assemble_global_stiffness_and_internal_soa(
        assembly_model,
        assembly_state,
        profile,
        active_loads,
        frame2d_elem_indices,
        quad_elem_indices,
        load_scale,
        u,
        force_beam_column2d_scratch,
        force_beam_column3d_scratch,
        assembly_scratch,
        K,
        F_int_dummy,
        record_events=False,
    )
    return K^


def assemble_global_stiffness_and_internal_soa(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    active_loads: ActiveElementLoadState,
    frame2d_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    load_scale: Float64,
    u: List[Float64],
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    mut assembly_scratch: AssemblyScratch,
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
    record_events: Bool = True,
) raises:
    ref nodes = assembly_model.typed_nodes
    ref elements = assembly_model.typed_elements
    ref node_x = assembly_model.node_x
    ref node_y = assembly_model.node_y
    ref node_z = assembly_model.node_z
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    ref elem_dof_pool = assembly_model.elem_dof_pool
    ref elem_node_offsets = assembly_model.elem_node_offsets
    ref elem_node_pool = assembly_model.elem_node_pool
    ref elem_section_ids = assembly_model.elem_section_ids
    ref elem_area = assembly_model.elem_area
    ref truss_elem_indices = assembly_model.truss_elem_indices
    ref zero_length_elem_indices = assembly_model.zero_length_elem_indices
    ref two_node_link_elem_indices = assembly_model.two_node_link_elem_indices
    ref zero_length_section_elem_indices = assembly_model.zero_length_section_elem_indices
    ref element_loads = active_loads.element_loads
    ref elem_load_offsets = active_loads.elem_load_offsets
    ref elem_load_pool = active_loads.elem_load_pool
    ref sections_by_id = assembly_model.typed_sections_by_id
    var ndf = assembly_model.ndf
    var ndm = assembly_model.ndm
    ref uniaxial_defs = assembly_model.uniaxial_defs
    ref uniaxial_state_defs = assembly_model.uniaxial_state_defs
    ref uniaxial_states = assembly_state.uniaxial_states
    ref elem_uniaxial_offsets = assembly_model.elem_uniaxial_offsets
    ref elem_uniaxial_counts = assembly_model.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = assembly_model.elem_uniaxial_state_ids
    ref fiber_section_defs = assembly_state.fiber_section_defs
    ref fiber_section_index_by_id = assembly_model.fiber_section_index_by_id
    ref fiber_section3d_defs = assembly_state.fiber_section3d_defs
    ref fiber_section3d_index_by_id = assembly_model.fiber_section3d_index_by_id
    ref shell_cache = assembly_state.shell_cache
    shell_cache.set_pinching_limit_state_flex(u, uniaxial_states)
    var do_profile = record_events and profile.enabled
    var t0 = profile.t0
    ref events = profile.events
    ref events_need_comma = profile.events_need_comma
    var frame_assemble_uniaxial = PROFILE_FRAME_ASSEMBLE_UNIAXIAL
    var frame_assemble_fiber = PROFILE_FRAME_ASSEMBLE_FIBER
    ref runtime_metrics = profile.metrics
    _zero_matrix(K)
    _zero_vector(F_int)

    if len(assembly_scratch.dof_map6) != 6:
        assembly_scratch.dof_map6.resize(6, 0)
    if len(assembly_scratch.dof_map12) != 12:
        assembly_scratch.dof_map12.resize(12, 0)
    if len(assembly_scratch.u_elem6) != 6:
        assembly_scratch.u_elem6.resize(6, 0.0)

    _assemble_frame2d_soa_indices(
        assembly_model,
        assembly_state,
        profile,
        active_loads,
        frame2d_elem_indices,
        load_scale,
        u,
        force_beam_column2d_scratch,
        assembly_scratch.dof_map6,
        assembly_scratch.u_elem6,
        K,
        F_int,
        record_events=record_events,
    )

    _assemble_frame3d_soa_indices(
        assembly_model,
        assembly_state,
        profile,
        active_loads,
        load_scale,
        u,
        force_beam_column3d_scratch,
        assembly_scratch.dof_map12,
        K,
        F_int,
        record_events=record_events,
    )

    for idx in range(len(truss_elem_indices)):
        var e = truss_elem_indices[idx]
        var t_elem_start = 0
        if runtime_metrics.enabled:
            t_elem_start = Int(perf_counter_ns())
        var node_offset = elem_node_offsets[e]
        var i1 = elem_node_pool[node_offset]
        var i2 = elem_node_pool[node_offset + 1]
        var initial = elements[e].truss_initial_displacement
        var shift = elements[e].truss_reference_shift
        var x1 = node_x[i1]
        var y1 = node_y[i1]
        var z1 = node_z[i1]
        var x2 = node_x[i2]
        var y2 = node_y[i2]
        var z2 = node_z[i2]
        var offset = elem_uniaxial_offsets[e]
        var state_index = elem_uniaxial_state_ids[offset]
        var def_index = uniaxial_state_defs[state_index]
        var mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        var A = elem_area[e]
        var dof_offset = elem_dof_offsets[e]
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        if elements[e].type == "corotTruss":
            var dof_count = elements[e].dof_count
            var k_flat: List[Float64] = []
            k_flat.resize(dof_count * dof_count, 0.0)
            _assemble_corot_truss(
                ndm,
                dof_count,
                dof_offset,
                elem_dof_pool,
                TrussVector(x2 - x1, y2 - y1, z2 - z1, 0.0),
                u,
                List[Float64](),
                0.0,
                A,
                mat_def,
                state,
                k_flat,
                F_int,
                elements[e],
                nodes,
                ndf,
            )
            for i in range(dof_count):
                var row = elem_dof_pool[dof_offset + i]
                for j in range(dof_count):
                    var col = elem_dof_pool[dof_offset + j]
                    K[row][col] += k_flat[i * dof_count + j]
        elif ndf == 2:
            var d0 = elem_dof_pool[dof_offset]
            var d1 = elem_dof_pool[dof_offset + 1]
            var d2 = elem_dof_pool[dof_offset + 2]
            var d3 = elem_dof_pool[dof_offset + 3]
            var dx = x2 - x1 + shift[0]
            var dy = y2 - y1 + shift[1]
            var L = hypot(dx, dy)
            if L == 0.0:
                abort("zero-length element")
            var c = dx / L
            var s = dy / L
            var du = (u[d2] - u[d0] - initial[0]) * c + (u[d3] - u[d1] - initial[1]) * s
            var eps = du / L
            _profile_scope_open(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
            if elements[e].truss_aux:
                set_truss2_trial(elements[e], nodes, ndm, ndf, u, mat_def, state, eps)
            else:
                uniaxial_set_trial_strain(mat_def, state, eps)
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
            var N = state.sig_t * A
            var k = state.tangent_t * A / L
            var dof_map: List[_] = [d0, d1, d2, d3]
            var k_global: List[_] = [
                [k * c * c, k * c * s, -k * c * c, -k * c * s],
                [k * c * s, k * s * s, -k * c * s, -k * s * s],
                [-k * c * c, -k * c * s, k * c * c, k * c * s],
                [-k * c * s, -k * s * s, k * c * s, k * s * s],
            ]
            for a in range(4):
                var Aidx = dof_map[a]
                for b in range(4):
                    var Bidx = dof_map[b]
                    K[Aidx][Bidx] += k_global[a][b]
            F_int[d0] -= N * c
            F_int[d1] -= N * s
            F_int[d2] += N * c
            F_int[d3] += N * s
        else:
            var d0 = elem_dof_pool[dof_offset]
            var d1 = elem_dof_pool[dof_offset + 1]
            var d2 = elem_dof_pool[dof_offset + 2]
            var d3 = elem_dof_pool[dof_offset + 3]
            var d4 = elem_dof_pool[dof_offset + 4]
            var d5 = elem_dof_pool[dof_offset + 5]
            var dx = x2 - x1 + shift[0]
            var dy = y2 - y1 + shift[1]
            var dz = z2 - z1 + shift[2]
            var L = sqrt(dx * dx + dy * dy + dz * dz)
            if L == 0.0:
                abort("zero-length element")
            var l = dx / L
            var m = dy / L
            var n = dz / L
            var du = (
                (u[d3] - u[d0] - initial[0]) * l
                + (u[d4] - u[d1] - initial[1]) * m
                + (u[d5] - u[d2] - initial[2]) * n
            )
            var eps = du / L
            _profile_scope_open(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
            if elements[e].truss_aux:
                set_truss2_trial(elements[e], nodes, ndm, ndf, u, mat_def, state, eps)
            else:
                uniaxial_set_trial_strain(mat_def, state, eps)
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
            var N = state.sig_t * A
            var k = state.tangent_t * A / L
            var dof_map: List[_] = [d0, d1, d2, d3, d4, d5]
            var k_global: List[_] = [
                [k * l * l, k * l * m, k * l * n, -k * l * l, -k * l * m, -k * l * n],
                [k * l * m, k * m * m, k * m * n, -k * l * m, -k * m * m, -k * m * n],
                [k * l * n, k * m * n, k * n * n, -k * l * n, -k * m * n, -k * n * n],
                [-k * l * l, -k * l * m, -k * l * n, k * l * l, k * l * m, k * l * n],
                [-k * l * m, -k * m * m, -k * m * n, k * l * m, k * m * m, k * m * n],
                [-k * l * n, -k * m * n, -k * n * n, k * l * n, k * m * n, k * n * n],
            ]
            for a in range(6):
                var Aidx = dof_map[a]
                for b in range(6):
                    var Bidx = dof_map[b]
                    K[Aidx][Bidx] += k_global[a][b]
            F_int[d0] -= N * l
            F_int[d1] -= N * m
            F_int[d2] -= N * n
            F_int[d3] += N * l
            F_int[d4] += N * m
            F_int[d5] += N * n
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                ElementTypeTag.Truss,
                Int(perf_counter_ns()) - t_elem_start,
            )

    for idx in range(len(zero_length_elem_indices)):
        var e = zero_length_elem_indices[idx]
        var t_elem_start = 0
        if runtime_metrics.enabled:
            t_elem_start = Int(perf_counter_ns())
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
            t0,
        )
        _assemble_zero_length_element(
            e,
            elements[e],
            nodes,
            ndf,
            ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            K,
            F_int,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
            t0,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                ElementTypeTag.ZeroLength,
                Int(perf_counter_ns()) - t_elem_start,
            )
    for idx in range(len(two_node_link_elem_indices)):
        var e = two_node_link_elem_indices[idx]
        var t_elem_start = 0
        if runtime_metrics.enabled:
            t_elem_start = Int(perf_counter_ns())
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
            t0,
        )
        _assemble_two_node_link_element(
            e,
            elements[e],
            nodes,
            ndf,
            ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            K,
            F_int,
            element_loads=element_loads,
            elem_load_offsets=elem_load_offsets,
            elem_load_pool=elem_load_pool,
            load_scale=load_scale,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
            t0,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                elements[e].type_tag,
                Int(perf_counter_ns()) - t_elem_start,
            )

    var zls_f_sec6: List[Float64] = []
    var zls_k_sec36: List[Float64] = []
    if len(zero_length_section_elem_indices) > 0:
        zls_f_sec6.resize(6, 0.0)
        zls_k_sec36.resize(36, 0.0)
    for idx in range(len(zero_length_section_elem_indices)):
        var e = zero_length_section_elem_indices[idx]
        ref element = elements[e]
        if element.type == "twoNodeLinkSection":
            var result = section_link_response(
                element,
                sections_by_id[element.section],
                nodes,
                ndm,
                u,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_uniaxial_offsets[e],
                elem_uniaxial_counts[e],
                fiber_section_index_by_id,
                fiber_section_defs,
                fiber_section3d_index_by_id,
                fiber_section3d_defs,
                False,
            )
            var dofs = element.dof_count
            for a in range(dofs):
                var da = _elem_dof(element, a)
                F_int[da] += result.global_force[a]
                for b in range(dofs):
                    K[da][_elem_dof(element, b)] += result.tangent[a * dofs + b]
            continue
        if shell_cache.coupled_sections.contains(e):
            ref entry = shell_cache.coupled_sections.elements[
                shell_cache.coupled_sections.index_by_element[e]
            ]
            var result = entry.evaluate(u, False)
            var dofs = len(entry.dofs)
            for a in range(dofs):
                F_int[entry.dofs[a]] += result.force[a]
                for b in range(dofs):
                    K[entry.dofs[a]][entry.dofs[b]] += result.tangent[a * dofs + b]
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
        var dof_offset = elem_dof_offsets[e]
        var elem_ndof = elem_dof_offsets[e + 1] - dof_offset
        var sec_id = elem_section_ids[e]
        var sec = sections_by_id[sec_id]
        var elem_offset = elem_uniaxial_offsets[e]
        var elem_state_count = elem_uniaxial_counts[e]
        if elem_ndof == 12:
            var d0 = elem_dof_pool[dof_offset]
            var d1 = elem_dof_pool[dof_offset + 1]
            var d2 = elem_dof_pool[dof_offset + 2]
            var d3 = elem_dof_pool[dof_offset + 3]
            var d4 = elem_dof_pool[dof_offset + 4]
            var d5 = elem_dof_pool[dof_offset + 5]
            var d6 = elem_dof_pool[dof_offset + 6]
            var d7 = elem_dof_pool[dof_offset + 7]
            var d8 = elem_dof_pool[dof_offset + 8]
            var d9 = elem_dof_pool[dof_offset + 9]
            var d10 = elem_dof_pool[dof_offset + 10]
            var d11 = elem_dof_pool[dof_offset + 11]
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
                t0,
            )
            eval_zero_length_section3d(
                sec,
                sec_id,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_offset,
                elem_state_count,
                fiber_section3d_index_by_id,
                fiber_section3d_defs,
                u[d6] - u[d0],
                u[d7] - u[d1],
                u[d8] - u[d2],
                u[d9] - u[d3],
                u[d10] - u[d4],
                u[d11] - u[d5],
                zls_f_sec6,
                zls_k_sec36,
            )
            for a in range(6):
                var da1 = elem_dof_pool[dof_offset + a]
                var da2 = elem_dof_pool[dof_offset + 6 + a]
                for b in range(6):
                    var kab = zls_k_sec36[a * 6 + b]
                    if kab != 0.0:
                        var db1 = elem_dof_pool[dof_offset + b]
                        var db2 = elem_dof_pool[dof_offset + 6 + b]
                        K[da1][db1] += kab
                        K[da1][db2] -= kab
                        K[da2][db1] -= kab
                        K[da2][db2] += kab
                var fa = zls_f_sec6[a]
                F_int[da1] -= fa
                F_int[da2] += fa
            if runtime_metrics.enabled:
                _profile_metrics_note_element_timing(
                    runtime_metrics,
                    ElementTypeTag.ZeroLengthSection,
                    Int(perf_counter_ns()) - t_elem_start,
                )
            continue

        var u1 = elem_dof_pool[dof_offset]
        var v1 = elem_dof_pool[dof_offset + 1]
        var r1 = elem_dof_pool[dof_offset + 2]
        var u2 = elem_dof_pool[dof_offset + 3]
        var v2 = elem_dof_pool[dof_offset + 4]
        var r2 = elem_dof_pool[dof_offset + 5]
        var delta_axial = u[u2] - u[u1]
        var delta_shear_y = u[v2] - u[v1]
        var delta_curv = u[r2] - u[r1]
        var axial_force = 0.0
        var shear_y = 0.0
        var moment_z = 0.0
        var k11 = 0.0
        var k12 = 0.0
        var k22 = 0.0
        var k_vy = 0.0
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
            t0,
        )
        if sec.type == "ElasticSection2d":
            k11 = sec.E * sec.A
            k22 = sec.E * sec.I
            axial_force = k11 * delta_axial
            moment_z = k22 * delta_curv
            k_vy = sec.shear_rigidity_y
            shear_y = k_vy * delta_shear_y
        elif sec.type == "AggregatorSection2d":
            _profile_scope_open(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
            (
                axial_force,
                shear_y,
                moment_z,
                k11,
                k_vy,
                k22,
            ) = aggregator_section2d_set_trial_from_offset(
                sec,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_offset,
                elem_state_count,
                delta_axial,
                delta_shear_y,
                delta_curv,
            )
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
        elif sec.type == "FiberSection2d":
            var sec_index = fiber_section_index_by_id[sec_id]
            if sec_index < 0 or sec_index >= len(fiber_section_defs):
                abort("zeroLengthSection fiber section not found")
            ref sec_def = fiber_section_defs[sec_index]
            if elem_state_count != sec_def.fiber_count:
                abort("zeroLengthSection fiber state count mismatch")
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
            var resp = fiber_section2d_set_trial_from_offset(
                sec_def,
                uniaxial_states,
                elem_offset,
                elem_state_count,
                delta_axial,
                delta_curv,
            )
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
                t0,
            )
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                frame_assemble_fiber,
                t0,
            )
            axial_force = resp.axial_force
            moment_z = resp.moment_z
            k11 = resp.k11
            k12 = resp.k12
            k22 = resp.k22
        else:
            abort(
                "zeroLengthSection requires FiberSection2d, ElasticSection2d, or"
                " AggregatorSection2d"
            )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
            t0,
        )
        K[u1][u1] += k11
        K[u1][r1] += k12
        K[u1][u2] -= k11
        K[u1][r2] -= k12
        K[r1][u1] += k12
        K[r1][r1] += k22
        K[r1][u2] -= k12
        K[r1][r2] -= k22
        K[u2][u1] -= k11
        K[u2][r1] -= k12
        K[u2][u2] += k11
        K[u2][r2] += k12
        K[r2][u1] -= k12
        K[r2][r1] -= k22
        K[r2][u2] += k12
        K[r2][r2] += k22
        if k_vy != 0.0:
            K[v1][v1] += k_vy
            K[v1][v2] -= k_vy
            K[v2][v1] -= k_vy
            K[v2][v2] += k_vy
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
        F_int[u1] -= axial_force
        F_int[v1] -= shear_y
        F_int[r1] -= moment_z
        F_int[u2] += axial_force
        F_int[v2] += shear_y
        F_int[r2] += moment_z
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
            t0,
        )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                ElementTypeTag.ZeroLengthSection,
                Int(perf_counter_ns()) - t_elem_start,
            )

    shell_cache.apply_up_self_weight(element_loads, elem_load_offsets, elem_load_pool)
    shell_cache.shell.apply_temperature(
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        assembly_model.layered_shell_section_defs,
        assembly_model.uniaxial_defs,
        active_loads.time,
        active_loads.factor,
        elements,
        u,
    )
    _assemble_surface_soa_indices(
        assembly_model,
        assembly_state,
        profile,
        quad_elem_indices,
        u,
        K,
        F_int,
    )


@always_inline
def _truss_flat_stiffness[
    dim: Int
](k: Float64, cosines: SIMD[DType.float64, 4], mut k_flat: List[Float64]):
    """Truss global stiffness into `k_flat` (row-major, 2*dim square).

    Entry (a, b) is `+-k * u[min] * u[max]` with `u` the direction cosines of
    the local DOFs, evaluated in the same order as the list-literal form.
    """
    comptime count = 2 * dim
    for a in range(count):
        var ia = a % dim
        for b in range(count):
            var ib = b % dim
            var lo = ia
            var hi = ib
            if lo > hi:
                lo = ib
                hi = ia
            var value = k * cosines[lo] * cosines[hi]
            if (a < dim) != (b < dim):
                value = -value
            k_flat[a * count + b] = value


def _assemble_corot_truss(
    ndm: Int,
    dof_count: Int,
    dof_offset: Int,
    elem_dof_pool: List[Int],
    reference: TrussVector,
    u: List[Float64],
    v: List[Float64],
    dt: Float64,
    area: Float64,
    mat_def: UniMaterialDef,
    mut state: UniMaterialState,
    mut k_flat: List[Float64],
    mut F_int: List[Float64],
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    initial_tangent: Bool = False,
    reuse_material_response: Bool = False,
):
    var stride = dof_count // 2
    var relative_disp = TrussVector(0.0)
    var relative_vel = TrussVector(0.0)
    for i in range(ndm):
        var node_i_dof = elem_dof_pool[dof_offset + i]
        var node_j_dof = elem_dof_pool[dof_offset + stride + i]
        relative_disp[i] = u[node_j_dof] - u[node_i_dof]
        if len(v) == len(u):
            relative_vel[i] = v[node_j_dof] - v[node_i_dof]
    var chord = CorotTrussChord(reference, relative_disp)
    if not reuse_material_response:
        if elem.truss_aux:
            set_truss2_trial(
                elem,
                nodes,
                ndm,
                ndf,
                u,
                mat_def,
                state,
                chord.strain(),
                chord.strain_rate(relative_vel),
                dt,
            )
        else:
            uniaxial_set_trial_strain_rate(
                mat_def, state, chord.strain(), chord.strain_rate(relative_vel), dt
            )
    var force = area * state.sig_t
    var axial = area * state.tangent_t / chord.initial_length
    var geometric = force / chord.length
    var direction = chord.direction
    if initial_tangent:
        direction = reference / chord.initial_length
        axial = area * uni_mat_initial_tangent(mat_def) / chord.initial_length
        geometric = 0.0
    for row in range(dof_count):
        for col in range(dof_count):
            k_flat[row * dof_count + col] = 0.0
    for i in range(ndm):
        var fi = force * chord.direction[i]
        F_int[elem_dof_pool[dof_offset + i]] -= fi
        F_int[elem_dof_pool[dof_offset + stride + i]] += fi
        for j in range(ndm):
            var kij = (axial - geometric) * direction[i] * direction[j]
            if i == j:
                kij += geometric
            k_flat[i * dof_count + j] = kij
            k_flat[i * dof_count + stride + j] = -kij
            k_flat[(i + stride) * dof_count + j] = -kij
            k_flat[(i + stride) * dof_count + stride + j] = kij


def _add_generic_copy_forces(
    model: AssemblyModel,
    mut state: AssemblyState,
    loads: ActiveElementLoadState,
    load_scale: Float64,
    u: List[Float64],
    v: List[Float64],
    mut frame3d: Frame3dAssemblyScratch,
    mut force: List[Float64],
) raises:
    for pair in model.generic_copies:
        var source = pair[0]
        var destination = pair[1]
        ref copy = model.typed_elements[destination]
        var values = _element_force_global_for_recorder(
            source,
            model.typed_elements[source],
            model.ndf,
            u,
            loads.element_loads,
            loads.elem_load_offsets,
            loads.elem_load_pool,
            load_scale,
            model.typed_nodes,
            model.typed_sections_by_id,
            state.fiber_section_defs,
            model.fiber_section_cells,
            model.fiber_section_index_by_id,
            state.fiber_section3d_defs,
            model.fiber_section3d_cells,
            model.fiber_section3d_index_by_id,
            model.uniaxial_defs,
            model.uniaxial_state_defs,
            state.uniaxial_states,
            model.elem_uniaxial_offsets,
            model.elem_uniaxial_counts,
            model.elem_uniaxial_state_ids,
            model.force_basic_offsets,
            model.force_basic_counts,
            state.force_basic_q,
            state.shell_cache,
            model.layered_shell_section_defs,
            frame3d,
            velocity=v,
            use_bilin_trial=True,
        )
        if len(values) != copy.dof_count:
            abort("genericCopy source resisting force has an unsupported layout")
        for i in range(copy.dof_count):
            force[_elem_dof(copy, i)] += values[i]


def assemble_global_stiffness_and_internal_native_soa[
    S: ElementMatrixSink, use_cached_frame3d_tangent: Bool = False
](
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    active_loads: ActiveElementLoadState,
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    frame2d_elem_indices: List[Int],
    quad_elem_indices: List[Int],
    load_scale: Float64,
    u: List[Float64],
    mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    mut assembly_scratch: AssemblyScratch,
    mut backend: S,
    mut F_int: List[Float64],
    v: List[Float64] = List[Float64](),
    dt: Float64 = 0.0,
    initial_wall_tangent: Bool = False,
    initial_element_tangent: Bool = False,
    domain_time: Optional[Float64] = None,
    material_domain_step: Optional[Float64] = None,
    update_bearing: Bool = True,
    reuse_sfi3d_trial: Bool = False,
    record_events: Bool = True,
    preserve_sfi_mvlem_tangent: Bool = False,
    reuse_sfi_mvlem_trial: Bool = False,
    capture_predictor: Bool = False,
    reuse_predictor: Bool = False,
) raises:
    ref nodes = assembly_model.typed_nodes
    ref elements = assembly_model.typed_elements
    ref node_x = assembly_model.node_x
    ref node_y = assembly_model.node_y
    ref node_z = assembly_model.node_z
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    ref elem_dof_pool = assembly_model.elem_dof_pool
    ref elem_node_offsets = assembly_model.elem_node_offsets
    ref elem_node_pool = assembly_model.elem_node_pool
    ref elem_section_ids = assembly_model.elem_section_ids
    ref elem_area = assembly_model.elem_area
    ref truss_elem_indices = assembly_model.truss_elem_indices
    ref zero_length_elem_indices = assembly_model.zero_length_elem_indices
    ref two_node_link_elem_indices = assembly_model.two_node_link_elem_indices
    ref zero_length_section_elem_indices = assembly_model.zero_length_section_elem_indices
    ref element_loads = active_loads.element_loads
    ref elem_load_offsets = active_loads.elem_load_offsets
    ref elem_load_pool = active_loads.elem_load_pool
    ref sections_by_id = assembly_model.typed_sections_by_id
    var ndf = assembly_model.ndf
    var ndm = assembly_model.ndm
    ref uniaxial_defs = assembly_model.uniaxial_defs
    ref uniaxial_state_defs = assembly_model.uniaxial_state_defs
    ref uniaxial_states = assembly_state.uniaxial_states
    ref elem_uniaxial_offsets = assembly_model.elem_uniaxial_offsets
    ref elem_uniaxial_counts = assembly_model.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = assembly_model.elem_uniaxial_state_ids
    ref fiber_section_defs = assembly_state.fiber_section_defs
    ref fiber_section_cells = assembly_model.fiber_section_cells
    ref fiber_section_index_by_id = assembly_model.fiber_section_index_by_id
    ref fiber_section3d_defs = assembly_state.fiber_section3d_defs
    ref fiber_section3d_cells = assembly_model.fiber_section3d_cells
    ref fiber_section3d_index_by_id = assembly_model.fiber_section3d_index_by_id
    ref shell_cache = assembly_state.shell_cache
    shell_cache.set_pinching_limit_state_flex(u, uniaxial_states)
    var do_profile = record_events and profile.enabled
    var t0 = profile.t0
    ref events = profile.events
    ref events_need_comma = profile.events_need_comma
    var frame_assemble_uniaxial = PROFILE_FRAME_ASSEMBLE_UNIAXIAL
    var frame_assemble_fiber = PROFILE_FRAME_ASSEMBLE_FIBER
    ref runtime_metrics = profile.metrics
    if shell_cache.has_viscous_j2:
        shell_cache.update_j2_time(domain_time.value() if domain_time else load_scale, dt)
    _zero_vector(F_int)
    backend.configure_copies(assembly_model.generic_copies, elem_free_offsets)
    backend.begin_element_assembly()
    if shell_cache.shell.gpu_shells.pending:
        shell_cache.shell.prepare_device(
            assembly_model.shell_elem_indices,
            assembly_model.layered_shell_section_defs,
            assembly_model.uniaxial_defs,
        )
    if shell_cache.shell.gpu_shells.active():
        shell_cache.shell.gpu_shells.trial(
            assembly_model.shell_elem_indices,
            assembly_model.elem_dof_offsets,
            assembly_model.elem_dof_pool,
            shell_cache.shell.layered_geometry,
            u,
        )
    if assembly_state.gpu_fibers.pending:
        prepare_gpu_fibers(assembly_model, assembly_state)
    if assembly_state.gpu_fibers.batches:
        assembly_state.gpu_fibers.trial(assembly_model.elem_dof_pool, u)
    var late_frames = Bool(assembly_state.gpu_fibers.batches)
    backend.zero_matrix()
    shell_cache.set_material_time(
        domain_time.value() if domain_time else shell_cache.material_committed_time
    )
    assembly_state.update_remote_elements(
        shell_cache.material_trial_time, elements, u, v, initial_element_tangent
    )
    var controlled_velocity = assembly_state.adapter_trial_velocity(v, len(u))
    ref v_effective = controlled_velocity if len(controlled_velocity) else v
    assembly_state.set_td_concrete_time(shell_cache.material_trial_time)
    for i in range(len(fiber_section_defs)):
        if fiber_section_defs[i].nd_section:
            fiber_section_defs[i].nd_section.value().dt = shell_cache.continuum.material_dt
    for i in range(len(fiber_section3d_defs)):
        if fiber_section3d_defs[i].nd_section:
            fiber_section3d_defs[i].nd_section.value().dt = shell_cache.continuum.material_dt

    var elem_count = len(elements)
    if len(elem_dof_offsets) != elem_count + 1:
        abort("invalid elem_dof_offsets size for native global assembly")
    if len(elem_free_offsets) != elem_count + 1:
        abort("invalid elem_free_offsets size for native global assembly")
    if len(elem_dof_pool) != elem_dof_offsets[elem_count]:
        abort("invalid elem_dof_pool size for native global assembly")
    if len(elem_free_pool) != elem_free_offsets[elem_count]:
        abort("invalid elem_free_pool size for native global assembly")
    if len(assembly_scratch.dof_map6) != 6:
        assembly_scratch.dof_map6.resize(6, 0)
    if len(assembly_scratch.dof_map12) != 12:
        assembly_scratch.dof_map12.resize(12, 0)
    if len(assembly_scratch.u_elem6) != 6:
        assembly_scratch.u_elem6.resize(6, 0.0)
    # Flat element-matrix scratch reused by the truss and zeroLengthSection loops.
    var k_flat: List[Float64] = []
    k_flat.resize(144, 0.0)

    _assemble_frame2d_native_soa_indices(
        assembly_model,
        assembly_state,
        profile,
        active_loads,
        frame2d_elem_indices,
        elem_free_offsets,
        elem_free_pool,
        load_scale,
        u,
        force_beam_column2d_scratch,
        force_beam_column3d_scratch.frame2d,
        assembly_scratch.dof_map6,
        assembly_scratch.u_elem6,
        k_flat,
        backend,
        F_int,
        initial_element_tangent,
        record_events=record_events,
    )

    if not late_frames:
        _assemble_frame3d_native_soa_indices[use_cached_tangent=use_cached_frame3d_tangent](
            assembly_model,
            assembly_state,
            profile,
            active_loads,
            assembly_model.frame3d_elem_indices,
            elem_free_offsets,
            elem_free_pool,
            load_scale,
            u,
            force_beam_column3d_scratch,
            backend,
            F_int,
            record_events=record_events,
            capture_predictor=capture_predictor,
            reuse_predictor=reuse_predictor,
        )

    # A plain spatial truss has three translational DOFs at each end.
    var truss_dim = ndm
    var truss_dofs = 2 * truss_dim
    var truss_matrix_size = truss_dofs * truss_dofs
    if capture_predictor:
        assembly_scratch.predictor_trusses.resize(
            len(truss_elem_indices), PredictorTruss(False, 0.0, 0.0)
        )
        assembly_scratch.predictor_truss_matrices.resize(
            len(truss_elem_indices) * truss_matrix_size, 0.0
        )

    for idx in range(len(truss_elem_indices)):
        var e = truss_elem_indices[idx]
        var t_elem_start = 0
        if runtime_metrics.enabled:
            t_elem_start = Int(perf_counter_ns())
        var offset = elem_uniaxial_offsets[e]
        var state_index = elem_uniaxial_state_ids[offset]
        var def_index = uniaxial_state_defs[state_index]
        var mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        var dof_offset = elem_dof_offsets[e]
        var free_offset = elem_free_offsets[e]
        if reuse_predictor:
            # Plain Steel02 returns immediately for its retained trial strain.
            # Verify the retained response before using the stored products.
            ref previous = assembly_scratch.predictor_trusses[idx]
            if (
                previous.valid
                and fiber_same_bits(previous.response[0], state.eps_t)
                and fiber_same_bits(previous.response[1], state.sig_t)
                and fiber_same_bits(previous.response[2], state.tangent_t)
            ):
                backend.add_element_matrix_flat(
                    e,
                    elem_free_pool,
                    free_offset,
                    truss_dofs,
                    assembly_scratch.predictor_truss_matrices,
                    idx * truss_matrix_size,
                )
                for axis in range(truss_dim):
                    F_int[elem_dof_pool[dof_offset + axis]] -= previous.force[axis]
                for axis in range(truss_dim):
                    F_int[elem_dof_pool[dof_offset + truss_dim + axis]] += previous.force[axis]
                continue
        if capture_predictor:
            assembly_scratch.predictor_trusses[idx].valid = False
        var node_offset = elem_node_offsets[e]
        var i1 = elem_node_pool[node_offset]
        var i2 = elem_node_pool[node_offset + 1]
        var initial = elements[e].truss_initial_displacement
        var shift = elements[e].truss_reference_shift
        var x1 = node_x[i1]
        var y1 = node_y[i1]
        var z1 = node_z[i1]
        var x2 = node_x[i2]
        var y2 = node_y[i2]
        var z2 = node_z[i2]
        var asd_time = has_asd_concrete_1d(state)
        var trial_dt = material_domain_step.value() if asd_time and material_domain_step else dt
        var reuse_asd_response = asd_time and shell_cache.reuse_asd_1d_response
        var A = elem_area[e]
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        if elements[e].type == "corotTruss":
            var dof_count = elements[e].dof_count
            _assemble_corot_truss(
                ndm,
                dof_count,
                dof_offset,
                elem_dof_pool,
                TrussVector(x2 - x1, y2 - y1, z2 - z1, 0.0),
                u,
                v_effective,
                trial_dt,
                A,
                mat_def,
                state,
                k_flat,
                F_int,
                elements[e],
                nodes,
                ndf,
                initial_tangent=initial_element_tangent,
                reuse_material_response=reuse_asd_response,
            )
            backend.add_element_matrix_flat(e, elem_free_pool, free_offset, dof_count, k_flat)
        elif ndf == 2:
            var d0 = elem_dof_pool[dof_offset]
            var d1 = elem_dof_pool[dof_offset + 1]
            var d2 = elem_dof_pool[dof_offset + 2]
            var d3 = elem_dof_pool[dof_offset + 3]
            var dx = x2 - x1 + shift[0]
            var dy = y2 - y1 + shift[1]
            var L = hypot(dx, dy)
            if L == 0.0:
                abort("zero-length element")
            var c = dx / L
            var s = dy / L
            var du = (u[d2] - u[d0] - initial[0]) * c + (u[d3] - u[d1] - initial[1]) * s
            var eps = du / L
            _profile_scope_open(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
            if not reuse_asd_response:
                if elements[e].truss_aux:
                    var rate = (
                        (
                            (v_effective[d2] - v_effective[d0]) * c
                            + (v_effective[d3] - v_effective[d1]) * s
                        )
                        / L
                    ) if len(v_effective) != 0 else 0.0
                    set_truss2_trial(
                        elements[e], nodes, ndm, ndf, u, mat_def, state, eps, rate, trial_dt
                    )
                elif len(v_effective) != 0 and uni_mat_needs_trial_rate(mat_def):
                    var rate = (
                        (v_effective[d2] - v_effective[d0]) * c
                        + (v_effective[d3] - v_effective[d1]) * s
                    ) / L
                    uniaxial_set_trial_strain_rate(mat_def, state, eps, rate, trial_dt)
                elif asd_time:
                    uniaxial_set_trial_strain_rate(mat_def, state, eps, 0.0, trial_dt)
                else:
                    uniaxial_set_trial_strain(mat_def, state, eps)
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
            var N = state.sig_t * A
            var E = uni_mat_initial_tangent(mat_def) if initial_element_tangent else state.tangent_t
            var k = E * A / L
            _truss_flat_stiffness[2](k, SIMD[DType.float64, 4](c, s, 0.0, 0.0), k_flat)
            backend.add_element_matrix_flat(e, elem_free_pool, free_offset, 4, k_flat)
            F_int[d0] -= N * c
            F_int[d1] -= N * s
            F_int[d2] += N * c
            F_int[d3] += N * s
        else:
            var d0 = elem_dof_pool[dof_offset]
            var d1 = elem_dof_pool[dof_offset + 1]
            var d2 = elem_dof_pool[dof_offset + 2]
            var d3 = elem_dof_pool[dof_offset + 3]
            var d4 = elem_dof_pool[dof_offset + 4]
            var d5 = elem_dof_pool[dof_offset + 5]
            var dx = x2 - x1 + shift[0]
            var dy = y2 - y1 + shift[1]
            var dz = z2 - z1 + shift[2]
            var L = sqrt(dx * dx + dy * dy + dz * dz)
            if L == 0.0:
                abort("zero-length element")
            var l = dx / L
            var m = dy / L
            var n = dz / L
            var du = (
                (u[d3] - u[d0] - initial[0]) * l
                + (u[d4] - u[d1] - initial[1]) * m
                + (u[d5] - u[d2] - initial[2]) * n
            )
            var eps = du / L
            _profile_scope_open(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
            if not reuse_asd_response:
                if elements[e].truss_aux:
                    var rate = (
                        (
                            (v_effective[d3] - v_effective[d0]) * l
                            + (v_effective[d4] - v_effective[d1]) * m
                            + (v_effective[d5] - v_effective[d2]) * n
                        )
                        / L
                    ) if len(v_effective) != 0 else 0.0
                    set_truss2_trial(
                        elements[e], nodes, ndm, ndf, u, mat_def, state, eps, rate, trial_dt
                    )
                elif len(v_effective) != 0 and uni_mat_needs_trial_rate(mat_def):
                    var rate = (
                        (v_effective[d3] - v_effective[d0]) * l
                        + (v_effective[d4] - v_effective[d1]) * m
                        + (v_effective[d5] - v_effective[d2]) * n
                    ) / L
                    uniaxial_set_trial_strain_rate(mat_def, state, eps, rate, trial_dt)
                elif asd_time:
                    uniaxial_set_trial_strain_rate(mat_def, state, eps, 0.0, trial_dt)
                else:
                    uniaxial_set_trial_strain(mat_def, state, eps)
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
            var N = state.sig_t * A
            var E = uni_mat_initial_tangent(mat_def) if initial_element_tangent else state.tangent_t
            var k = E * A / L
            _truss_flat_stiffness[3](k, SIMD[DType.float64, 4](l, m, n, 0.0), k_flat)
            backend.add_element_matrix_flat(e, elem_free_pool, free_offset, 6, k_flat)
            var fx = N * l
            var fy = N * m
            var fz = N * n
            F_int[d0] -= fx
            F_int[d1] -= fy
            F_int[d2] -= fz
            F_int[d3] += fx
            F_int[d4] += fy
            F_int[d5] += fz
            if (
                capture_predictor
                and elements[e].type == "truss"
                and not elements[e].truss_aux
                and mat_def.mat_type == UniMaterialTypeTag.Steel02
                and mat_def.p10 == 0.0
                and not mat_def.components
                and not mat_def.fatigue.enabled
                and not state.min_max
                and not uni_mat_needs_trial_rate(mat_def)
                and isfinite(eps)
                and eps == state.eps_t
            ):
                assembly_scratch.predictor_trusses[idx] = PredictorTruss(
                    True,
                    SIMD[DType.float64, 4](state.eps_t, state.sig_t, state.tangent_t, 0.0),
                    SIMD[DType.float64, 4](fx, fy, fz, 0.0),
                )
                for i in range(truss_matrix_size):
                    assembly_scratch.predictor_truss_matrices[idx * truss_matrix_size + i] = k_flat[
                        i
                    ]
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                ElementTypeTag.Truss,
                Int(perf_counter_ns()) - t_elem_start,
            )

    for idx in range(len(zero_length_elem_indices)):
        var e = zero_length_elem_indices[idx]
        var t_elem_start = 0
        if runtime_metrics.enabled:
            t_elem_start = Int(perf_counter_ns())
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
            t0,
        )
        if shell_cache.has_liquefied_springs and (dt != 0.0 or material_domain_step):
            for m in range(elem_uniaxial_counts[e]):
                var state_index = elem_uniaxial_state_ids[elem_uniaxial_offsets[e] + m]
                ref state = uniaxial_states[state_index]
                if len(state.liquefied_spring) == 0:
                    continue
                ref definition = uniaxial_defs[uniaxial_state_defs[state_index]]
                ref history = state.liquefied_spring[0]
                if definition.mat_type == UniMaterialTypeTag.PyLiq1:
                    history.stage = shell_cache.py_liq_stage
                elif definition.mat_type == UniMaterialTypeTag.QzLiq1:
                    history.stage = shell_cache.qz_liq_stage
                else:
                    history.stage = shell_cache.tz_liq_stage
                if history.stage == 0:
                    continue
                var mean: Float64
                if definition.p8 >= 0.0:
                    mean = shell_cache.liquefied_spring_series_stress(
                        Int(definition.p8), domain_time.value() if domain_time else 0.0
                    )
                else:
                    var first = Int(definition.p6)
                    var second = Int(definition.p7)
                    mean = shell_cache.liquefied_spring_soil_stress(
                        first,
                        second,
                        elements[e].id,
                        elements,
                        elem_dof_offsets,
                        elem_dof_pool,
                        u,
                    )
                history.mean_stress = mean
        _assemble_zero_length_element_native(
            e,
            elements[e],
            nodes,
            ndf,
            ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            elem_free_offsets,
            elem_free_pool,
            backend,
            F_int,
            initial_element_tangent,
            v=v_effective,
            dt=dt,
            material_domain_step=material_domain_step,
            reuse_asd_response=shell_cache.reuse_asd_1d_response,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
            t0,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                ElementTypeTag.ZeroLength,
                Int(perf_counter_ns()) - t_elem_start,
            )

    for idx in range(len(two_node_link_elem_indices)):
        var e = two_node_link_elem_indices[idx]
        var t_elem_start = 0
        if runtime_metrics.enabled:
            t_elem_start = Int(perf_counter_ns())
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
            t0,
        )
        _assemble_two_node_link_element_native(
            e,
            elements[e],
            nodes,
            ndf,
            ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            elem_free_offsets,
            elem_free_pool,
            backend,
            F_int,
            force_beam_column2d_scratch.newmark_force,
            assembly_state.sfi_mvlem_tangents,
            v_effective,
            material_domain_step.value() if elements[e].triple_pendulum.sliding
            and material_domain_step else dt,
            initial_wall_tangent,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            initial_tangent=initial_element_tangent,
            update_bearing=update_bearing,
            domain_time=domain_time,
            reuse_sfi3d_trial=reuse_sfi3d_trial,
            preserve_sfi_mvlem_tangent=preserve_sfi_mvlem_tangent,
            reuse_sfi_mvlem_trial=reuse_sfi_mvlem_trial,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
            t0,
        )
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            frame_assemble_uniaxial,
            t0,
        )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                elements[e].type_tag,
                Int(perf_counter_ns()) - t_elem_start,
            )

    var zls_f_sec6: List[Float64] = []
    var zls_k_sec36: List[Float64] = []
    if len(zero_length_section_elem_indices) > 0:
        zls_f_sec6.resize(6, 0.0)
        zls_k_sec36.resize(36, 0.0)
    for idx in range(len(zero_length_section_elem_indices)):
        var e = zero_length_section_elem_indices[idx]
        ref element = elements[e]
        if element.type == "twoNodeLinkSection":
            var result = section_link_response(
                element,
                sections_by_id[element.section],
                nodes,
                ndm,
                u,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_uniaxial_offsets[e],
                elem_uniaxial_counts[e],
                fiber_section_index_by_id,
                fiber_section_defs,
                fiber_section3d_index_by_id,
                fiber_section3d_defs,
                initial_element_tangent,
                fiber_section_cells,
                fiber_section3d_cells,
            )
            var dofs = element.dof_count
            backend.add_element_matrix_flat(
                e, elem_free_pool, elem_free_offsets[e], dofs, result.tangent
            )
            for a in range(dofs):
                var da = _elem_dof(element, a)
                F_int[da] += result.global_force[a]
            continue
        if shell_cache.coupled_sections.contains(e):
            ref entry = shell_cache.coupled_sections.elements[
                shell_cache.coupled_sections.index_by_element[e]
            ]
            var result = entry.evaluate(u, initial_element_tangent)
            var dofs = len(entry.dofs)
            backend.add_element_matrix_flat(
                e, elem_free_pool, elem_free_offsets[e], dofs, result.tangent
            )
            for a in range(dofs):
                F_int[entry.dofs[a]] += result.force[a]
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
        var dof_offset = elem_dof_offsets[e]
        var elem_ndof = elem_dof_offsets[e + 1] - dof_offset
        var free_offset = elem_free_offsets[e]
        var sec_id = elem_section_ids[e]
        var sec = sections_by_id[sec_id]
        var elem_offset = elem_uniaxial_offsets[e]
        var elem_state_count = elem_uniaxial_counts[e]
        if elem_ndof == 12:
            var d0 = elem_dof_pool[dof_offset]
            var d1 = elem_dof_pool[dof_offset + 1]
            var d2 = elem_dof_pool[dof_offset + 2]
            var d3 = elem_dof_pool[dof_offset + 3]
            var d4 = elem_dof_pool[dof_offset + 4]
            var d5 = elem_dof_pool[dof_offset + 5]
            var d6 = elem_dof_pool[dof_offset + 6]
            var d7 = elem_dof_pool[dof_offset + 7]
            var d8 = elem_dof_pool[dof_offset + 8]
            var d9 = elem_dof_pool[dof_offset + 9]
            var d10 = elem_dof_pool[dof_offset + 10]
            var d11 = elem_dof_pool[dof_offset + 11]
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
                t0,
            )
            eval_zero_length_section3d(
                sec,
                sec_id,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_offset,
                elem_state_count,
                fiber_section3d_index_by_id,
                fiber_section3d_defs,
                u[d6] - u[d0],
                u[d7] - u[d1],
                u[d8] - u[d2],
                u[d9] - u[d3],
                u[d10] - u[d4],
                u[d11] - u[d5],
                zls_f_sec6,
                zls_k_sec36,
            )
            if initial_element_tangent and sec.type == "FiberSection3d":
                ref section = fiber_section3d_defs[fiber_section3d_index_by_id[sec_id]]
                var ki = _initial_fiber_section_tangent(
                    fiber_section3d_cells,
                    uniaxial_defs,
                    section.fiber_offset,
                    section.fiber_count,
                    section.y_bar,
                    section.z_bar,
                )
                zls_k_sec36[0] = ki[0]
                zls_k_sec36[4] = ki[1]
                zls_k_sec36[5] = ki[2]
                zls_k_sec36[24] = ki[1]
                zls_k_sec36[28] = ki[3]
                zls_k_sec36[29] = ki[4]
                zls_k_sec36[30] = ki[2]
                zls_k_sec36[34] = ki[4]
                zls_k_sec36[35] = ki[5]
            for a in range(6):
                for b in range(6):
                    var kab = zls_k_sec36[a * 6 + b]
                    k_flat[a * 12 + b] = kab
                    k_flat[a * 12 + (b + 6)] = -kab
                    k_flat[(a + 6) * 12 + b] = -kab
                    k_flat[(a + 6) * 12 + (b + 6)] = kab
            backend.add_element_matrix_flat(e, elem_free_pool, free_offset, 12, k_flat)
            for a in range(6):
                var da1 = elem_dof_pool[dof_offset + a]
                var da2 = elem_dof_pool[dof_offset + 6 + a]
                var fa = zls_f_sec6[a]
                F_int[da1] -= fa
                F_int[da2] += fa
            if runtime_metrics.enabled:
                _profile_metrics_note_element_timing(
                    runtime_metrics,
                    ElementTypeTag.ZeroLengthSection,
                    Int(perf_counter_ns()) - t_elem_start,
                )
            continue

        var u1 = elem_dof_pool[dof_offset]
        var v1 = elem_dof_pool[dof_offset + 1]
        var r1 = elem_dof_pool[dof_offset + 2]
        var u2 = elem_dof_pool[dof_offset + 3]
        var v2 = elem_dof_pool[dof_offset + 4]
        var r2 = elem_dof_pool[dof_offset + 5]
        var delta_axial = u[u2] - u[u1]
        var delta_shear_y = u[v2] - u[v1]
        var delta_curv = u[r2] - u[r1]
        var axial_force = 0.0
        var shear_y = 0.0
        var moment_z = 0.0
        var k11 = 0.0
        var k12 = 0.0
        var k22 = 0.0
        var k_vy = 0.0
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
            t0,
        )
        if sec.type == "ElasticSection2d":
            k11 = sec.E * sec.A
            k22 = sec.E * sec.I
            axial_force = k11 * delta_axial
            moment_z = k22 * delta_curv
            k_vy = sec.shear_rigidity_y
            shear_y = k_vy * delta_shear_y
        elif sec.type == "AggregatorSection2d":
            _profile_scope_open(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
            (
                axial_force,
                shear_y,
                moment_z,
                k11,
                k_vy,
                k22,
            ) = aggregator_section2d_set_trial_from_offset(
                sec,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_offset,
                elem_state_count,
                delta_axial,
                delta_shear_y,
                delta_curv,
            )
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE,
                t0,
            )
        elif sec.type == "FiberSection2d":
            var sec_index = fiber_section_index_by_id[sec_id]
            if sec_index < 0 or sec_index >= len(fiber_section_defs):
                abort("zeroLengthSection fiber section not found")
            ref sec_def = fiber_section_defs[sec_index]
            if elem_state_count != sec_def.fiber_count:
                abort("zeroLengthSection fiber state count mismatch")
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
            var resp = fiber_section2d_set_trial_from_offset(
                sec_def,
                uniaxial_states,
                elem_offset,
                elem_state_count,
                delta_axial,
                delta_curv,
            )
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
                t0,
            )
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                frame_assemble_fiber,
                t0,
            )
            axial_force = resp.axial_force
            moment_z = resp.moment_z
            k11 = resp.k11
            k12 = resp.k12
            k22 = resp.k22
            if initial_element_tangent:
                var ki = _initial_fiber_section_tangent(
                    fiber_section_cells,
                    uniaxial_defs,
                    sec_def.fiber_offset,
                    sec_def.fiber_count,
                    sec_def.y_bar,
                    0.0,
                )
                k11 = ki[0]
                k12 = ki[2]
                k22 = ki[5]
        else:
            abort(
                "zeroLengthSection requires FiberSection2d, ElasticSection2d, or"
                " AggregatorSection2d"
            )
        var zls_row0 = SIMD[DType.float64, 8](k11, 0.0, k12, -k11, 0.0, -k12, 0.0, 0.0)
        var zls_row1 = SIMD[DType.float64, 8](0.0, k_vy, 0.0, 0.0, -k_vy, 0.0, 0.0, 0.0)
        var zls_row2 = SIMD[DType.float64, 8](k12, 0.0, k22, -k12, 0.0, -k22, 0.0, 0.0)
        for b in range(6):
            k_flat[0 * 6 + b] = zls_row0[b]
            k_flat[1 * 6 + b] = zls_row1[b]
            k_flat[2 * 6 + b] = zls_row2[b]
            k_flat[3 * 6 + b] = -zls_row0[b]
            k_flat[4 * 6 + b] = -zls_row1[b]
            k_flat[5 * 6 + b] = -zls_row2[b]
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
            t0,
        )
        backend.add_element_matrix_flat(e, elem_free_pool, free_offset, 6, k_flat)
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
        F_int[u1] -= axial_force
        F_int[v1] -= shear_y
        F_int[r1] -= moment_z
        F_int[u2] += axial_force
        F_int[v2] += shear_y
        F_int[r2] += moment_z
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
            t0,
        )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                ElementTypeTag.ZeroLengthSection,
                Int(perf_counter_ns()) - t_elem_start,
            )

    shell_cache.apply_up_self_weight(element_loads, elem_load_offsets, elem_load_pool)
    shell_cache.shell.apply_temperature(
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        assembly_model.layered_shell_section_defs,
        assembly_model.uniaxial_defs,
        active_loads.time,
        active_loads.factor,
        elements,
        u,
    )
    _assemble_surface_native_soa_indices(
        assembly_model,
        assembly_state,
        profile,
        quad_elem_indices,
        elem_free_offsets,
        elem_free_pool,
        u,
        backend,
        F_int,
        initial_element_tangent,
    )
    if late_frames:
        # The GPU evaluates the fiber sections during the other element
        # sweeps. Only this frame sweep needs their assembled responses.
        assembly_state.gpu_fibers.finish(assembly_state.fiber_section3d_defs)
        _assemble_frame3d_native_soa_indices[use_cached_tangent=use_cached_frame3d_tangent](
            assembly_model,
            assembly_state,
            profile,
            active_loads,
            assembly_model.frame3d_elem_indices,
            elem_free_offsets,
            elem_free_pool,
            load_scale,
            u,
            force_beam_column3d_scratch,
            backend,
            F_int,
            record_events=record_events,
            capture_predictor=capture_predictor,
            reuse_predictor=reuse_predictor,
        )

    _add_generic_copy_forces(
        assembly_model,
        assembly_state,
        active_loads,
        load_scale,
        u,
        v_effective,
        force_beam_column3d_scratch,
        F_int,
    )
    backend.finish_element_assembly(elem_free_offsets, elem_free_pool)
    backend.configure_copies([], [])


def assemble_global_stiffness_and_internal[
    use_cached_frame3d_tangent: Bool = False,
    use_cached_frame2d_tangent: Bool = False,
    use_sfi_mvlem_current_tangent: Bool = False,
    use_corot_truss_tangent: Bool = False,
](
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    active_loads: ActiveElementLoadState,
    load_scale: Float64,
    u: List[Float64],
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
    corotational_states: List[Corotational3dState] = List[Corotational3dState](),
) raises:
    var elem_dof_offsets: List[Int] = []
    var elem_dof_pool: List[Int] = []
    _build_elem_dof_soa(assembly_model.typed_elements, elem_dof_offsets, elem_dof_pool)
    var assembly_scratch = AssemblyScratch()
    _assemble_global_stiffness_and_internal_filtered[
        use_cached_frame3d_tangent,
        use_cached_frame2d_tangent,
        use_sfi_mvlem_current_tangent,
        use_corot_truss_tangent,
    ](
        assembly_model,
        assembly_state,
        active_loads,
        load_scale,
        u,
        elem_dof_offsets,
        elem_dof_pool,
        assembly_scratch,
        0,
        K,
        F_int,
        corotational_states=corotational_states,
    )


def _record_copy_matrix(
    width: Int, offset: Int, dofs: List[Int], k: List[List[Float64]], mut original: List[Float64]
):
    for i in range(width):
        for j in range(width):
            var index = i * width + j
            original[index] = k[dofs[offset + i]][dofs[offset + j]] - original[index]


def _assemble_global_stiffness_and_internal_filtered[
    use_cached_frame3d_tangent: Bool = False,
    use_cached_frame2d_tangent: Bool = False,
    use_sfi_mvlem_current_tangent: Bool = False,
    use_corot_truss_tangent: Bool = False,
](
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    active_loads: ActiveElementLoadState,
    load_scale: Float64,
    u: List[Float64],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    mut assembly_scratch: AssemblyScratch,
    filter_mode: Int,
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
    corotational_states: List[Corotational3dState] = List[Corotational3dState](),
) raises:
    ref nodes = assembly_model.typed_nodes
    ref elements = assembly_model.typed_elements
    ref element_loads = active_loads.element_loads
    ref elem_load_offsets = active_loads.elem_load_offsets
    ref elem_load_pool = active_loads.elem_load_pool
    ref sections_by_id = assembly_model.typed_sections_by_id
    ref materials_by_id = assembly_model.typed_materials_by_id
    var ndf = assembly_model.ndf
    var ndm = assembly_model.ndm
    ref uniaxial_defs = assembly_model.uniaxial_defs
    ref uniaxial_state_defs = assembly_model.uniaxial_state_defs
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
    ref fiber_section3d_defs = assembly_state.fiber_section3d_defs
    ref fiber_section3d_cells = assembly_model.fiber_section3d_cells
    ref fiber_section3d_index_by_id = assembly_model.fiber_section3d_index_by_id
    ref layered_shell_section_defs = assembly_model.layered_shell_section_defs
    ref shell_cache = assembly_state.shell_cache
    shell_cache.set_pinching_limit_state_flex(u, uniaxial_states)
    _zero_matrix(K)
    _zero_vector(F_int)

    var elem_count = len(elements)
    if len(elem_dof_offsets) != elem_count + 1:
        abort("invalid elem_dof_offsets size for global assembly")
    if len(elem_dof_pool) != elem_dof_offsets[elem_count]:
        abort("invalid elem_dof_pool size for global assembly")
    if len(assembly_scratch.dof_map6) != 6:
        assembly_scratch.dof_map6.resize(6, 0)
    if len(assembly_scratch.dof_map12) != 12:
        assembly_scratch.dof_map12.resize(12, 0)
    if len(assembly_scratch.u_elem6) != 6:
        assembly_scratch.u_elem6.resize(6, 0.0)
    var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
    var force_beam_column3d_scratch = Frame3dAssemblyScratch()
    # A modal sweep reads the already updated element transformations.
    force_beam_column3d_scratch.main.corotational_states = corotational_states.copy()

    force_beam_column2d_scratch.reuse_trial_state = use_cached_frame2d_tangent
    var copy_matrices: Dict[Int, List[Float64]] = {}
    for e in range(elem_count):
        var elem = elements[e].copy()
        if elem.type_tag == ElementTypeTag.GenericCopy or not _assembly_filter_accepts_element(
            elem, filter_mode
        ):
            continue
        var original: List[Float64] = []
        for pair in assembly_model.generic_copies:
            if pair[0] == e:
                original.resize(elem.dof_count * elem.dof_count, 0.0)
                for i in range(elem.dof_count):
                    for j in range(elem.dof_count):
                        original[i * elem.dof_count + j] = K[
                            elem_dof_pool[elem_dof_offsets[e] + i]
                        ][elem_dof_pool[elem_dof_offsets[e] + j]]
                break
        var elem_type = elem.type_tag
        if (
            elem_type == ElementTypeTag.ElasticBeamColumn2d
            or elem_type == ElementTypeTag.ForceBeamColumn2d
            or elem_type == ElementTypeTag.DispBeamColumn2d
        ):
            _assemble_frame2d_element(
                e,
                elem,
                nodes,
                elem_dof_offsets,
                elem_dof_pool,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                sections_by_id,
                u,
                uniaxial_defs,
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
                force_beam_column2d_scratch,
                assembly_scratch.dof_map6,
                assembly_scratch.u_elem6,
                K,
                F_int,
            )
        elif (
            elem_type == ElementTypeTag.ElasticBeamColumn3d
            or elem_type == ElementTypeTag.ForceBeamColumn3d
            or elem_type == ElementTypeTag.DispBeamColumn3d
        ):
            _assemble_frame3d_element[use_cached_frame3d_tangent](
                e,
                elem,
                nodes,
                elem_dof_offsets,
                elem_dof_pool,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                sections_by_id,
                u,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                force_basic_offsets,
                force_basic_counts,
                force_basic_q,
                fiber_section3d_defs,
                fiber_section3d_cells,
                fiber_section3d_index_by_id,
                force_beam_column3d_scratch,
                assembly_scratch.dof_map12,
                K,
                F_int,
            )
        elif elem_type == ElementTypeTag.Truss:
            var initial = elem.truss_initial_displacement
            var shift = elem.truss_reference_shift
            var i1 = elem.node_index_1
            var i2 = elem.node_index_2
            var node1 = nodes[i1]
            var node2 = nodes[i2]

            var offset = elem_uniaxial_offsets[e]
            var state_index = elem_uniaxial_state_ids[offset]
            var def_index = uniaxial_state_defs[state_index]
            var mat_def = uniaxial_defs[def_index]
            ref state = uniaxial_states[state_index]
            var A = elem.area

            if use_corot_truss_tangent and ndm == 2 and elem.type == "corotTruss":
                var width = elem.dof_count
                var dof_offset = elem_dof_offsets[e]
                var tangent = List[Float64](length=width * width, fill=0.0)
                _assemble_corot_truss(
                    ndm,
                    width,
                    dof_offset,
                    elem_dof_pool,
                    TrussVector(node2.x - node1.x, node2.y - node1.y, 0.0, 0.0),
                    u,
                    List[Float64](),
                    0.0,
                    A,
                    mat_def,
                    state,
                    tangent,
                    F_int,
                    elem,
                    nodes,
                    ndf,
                    reuse_material_response=True,
                )
                for i in range(width):
                    var row = elem_dof_pool[dof_offset + i]
                    for j in range(width):
                        K[row][elem_dof_pool[dof_offset + j]] += tangent[i * width + j]
            elif ndf == 2:
                var dx = node2.x - node1.x + shift[0]
                var dy = node2.y - node1.y + shift[1]
                var L = hypot(dx, dy)
                if L == 0.0:
                    abort("zero-length element")
                var c = dx / L
                var s = dy / L
                var dof_map: List[_] = [
                    _elem_dof(elem, 0),
                    _elem_dof(elem, 1),
                    _elem_dof(elem, 2),
                    _elem_dof(elem, 3),
                ]
                var du = (u[dof_map[2]] - u[dof_map[0]] - initial[0]) * c + (
                    u[dof_map[3]] - u[dof_map[1]] - initial[1]
                ) * s
                var eps = du / L
                if elem.truss_aux:
                    set_truss2_trial(elem, nodes, ndm, ndf, u, mat_def, state, eps)
                else:
                    uniaxial_set_trial_strain(mat_def, state, eps)
                var N = state.sig_t * A
                var k = state.tangent_t * A / L
                var k_global: List[_] = [
                    [k * c * c, k * c * s, -k * c * c, -k * c * s],
                    [k * c * s, k * s * s, -k * c * s, -k * s * s],
                    [-k * c * c, -k * c * s, k * c * c, k * c * s],
                    [-k * c * s, -k * s * s, k * c * s, k * s * s],
                ]
                for a in range(4):
                    var Aidx = dof_map[a]
                    for b in range(4):
                        var Bidx = dof_map[b]
                        K[Aidx][Bidx] += k_global[a][b]
                F_int[dof_map[0]] -= N * c
                F_int[dof_map[1]] -= N * s
                F_int[dof_map[2]] += N * c
                F_int[dof_map[3]] += N * s
            else:
                var dx = node2.x - node1.x + shift[0]
                var dy = node2.y - node1.y + shift[1]
                var dz = node2.z - node1.z + shift[2]
                var L = sqrt(dx * dx + dy * dy + dz * dz)
                if L == 0.0:
                    abort("zero-length element")
                var l = dx / L
                var m = dy / L
                var n = dz / L
                var dof_map: List[_] = [
                    _elem_dof(elem, 0),
                    _elem_dof(elem, 1),
                    _elem_dof(elem, 2),
                    _elem_dof(elem, 3),
                    _elem_dof(elem, 4),
                    _elem_dof(elem, 5),
                ]
                var du = (
                    (u[dof_map[3]] - u[dof_map[0]] - initial[0]) * l
                    + (u[dof_map[4]] - u[dof_map[1]] - initial[1]) * m
                    + (u[dof_map[5]] - u[dof_map[2]] - initial[2]) * n
                )
                var eps = du / L
                if elem.truss_aux:
                    set_truss2_trial(elem, nodes, ndm, ndf, u, mat_def, state, eps)
                else:
                    uniaxial_set_trial_strain(mat_def, state, eps)
                var N = state.sig_t * A
                var k = state.tangent_t * A / L
                var k_global: List[_] = [
                    [k * l * l, k * l * m, k * l * n, -k * l * l, -k * l * m, -k * l * n],
                    [k * l * m, k * m * m, k * m * n, -k * l * m, -k * m * m, -k * m * n],
                    [k * l * n, k * m * n, k * n * n, -k * l * n, -k * m * n, -k * n * n],
                    [-k * l * l, -k * l * m, -k * l * n, k * l * l, k * l * m, k * l * n],
                    [-k * l * m, -k * m * m, -k * m * n, k * l * m, k * m * m, k * m * n],
                    [-k * l * n, -k * m * n, -k * n * n, k * l * n, k * m * n, k * n * n],
                ]
                for a in range(6):
                    var Aidx = dof_map[a]
                    for b in range(6):
                        var Bidx = dof_map[b]
                        K[Aidx][Bidx] += k_global[a][b]
                F_int[dof_map[0]] -= N * l
                F_int[dof_map[1]] -= N * m
                F_int[dof_map[2]] -= N * n
                F_int[dof_map[3]] += N * l
                F_int[dof_map[4]] += N * m
                F_int[dof_map[5]] += N * n
        elif elem_type == ElementTypeTag.ZeroLength:
            _assemble_zero_length_element(
                e,
                elem,
                nodes,
                ndf,
                ndm,
                u,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                K,
                F_int,
            )
        elif use_sfi_mvlem_current_tangent and elem.type == "SFI_MVLEM":
            # FE_Element::addKtToTang reads the existing FSAM trial tangent.
            if e not in assembly_state.sfi_mvlem_tangents:
                assembly_state.sfi_mvlem_tangents[e] = List[List[Float64]]()
            ref tangent = assembly_state.sfi_mvlem_tangents[e]
            sfi_mvlem_2d_form_tangent(
                elem.wall,
                elem_uniaxial_offsets[e],
                elem_uniaxial_state_ids,
                uniaxial_states,
                False,
                tangent,
            )
            for i in range(elem.dof_count):
                var row = _elem_dof(elem, i)
                for k in range(elem.dof_count):
                    K[row][_elem_dof(elem, k)] += tangent[i][k]
        elif (
            elem_type == ElementTypeTag.TwoNodeLink
            or elem_type == ElementTypeTag.MVLEM
            or elem_type == ElementTypeTag.MVLEM3D
            or elem_type == ElementTypeTag.SFIMVLEM3D
            or elem_type == ElementTypeTag.SFIMVLEM
            or elem_type == ElementTypeTag.CatenaryCable
            or elem_type == ElementTypeTag.Bearing
        ):
            _assemble_two_node_link_element(
                e,
                elem,
                nodes,
                ndf,
                ndm,
                u,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                K,
                F_int,
                element_loads=element_loads,
                elem_load_offsets=elem_load_offsets,
                elem_load_pool=elem_load_pool,
                load_scale=load_scale,
                update_bearing=filter_mode == 0,
            )
        elif elem.type == "twoNodeLinkSection":
            var result = section_link_response(
                elem,
                sections_by_id[elem.section],
                nodes,
                ndm,
                u,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_uniaxial_offsets[e],
                elem_uniaxial_counts[e],
                fiber_section_index_by_id,
                fiber_section_defs,
                fiber_section3d_index_by_id,
                fiber_section3d_defs,
                False,
            )
            var dofs = elem.dof_count
            for a in range(dofs):
                var da = _elem_dof(elem, a)
                F_int[da] += result.global_force[a]
                for b in range(dofs):
                    K[da][_elem_dof(elem, b)] += result.tangent[a * dofs + b]
        elif elem_type == ElementTypeTag.ZeroLengthSection:
            if shell_cache.coupled_sections.contains(e):
                ref entry = shell_cache.coupled_sections.elements[
                    shell_cache.coupled_sections.index_by_element[e]
                ]
                var result = entry.evaluate(u, False)
                var dofs = len(entry.dofs)
                for a in range(dofs):
                    F_int[entry.dofs[a]] += result.force[a]
                    for b in range(dofs):
                        K[entry.dofs[a]][entry.dofs[b]] += result.tangent[a * dofs + b]
                if len(original) != 0:
                    _record_copy_matrix(
                        elem.dof_count, elem_dof_offsets[e], elem_dof_pool, K, original
                    )
                    copy_matrices[e] = original^
                continue
            var sec = sections_by_id[elem.section]
            var elem_offset = elem_uniaxial_offsets[e]
            var elem_state_count = elem_uniaxial_counts[e]
            if elem.dof_count == 12:
                var d: List[_] = [
                    _elem_dof(elem, 0),
                    _elem_dof(elem, 1),
                    _elem_dof(elem, 2),
                    _elem_dof(elem, 3),
                    _elem_dof(elem, 4),
                    _elem_dof(elem, 5),
                    _elem_dof(elem, 6),
                    _elem_dof(elem, 7),
                    _elem_dof(elem, 8),
                    _elem_dof(elem, 9),
                    _elem_dof(elem, 10),
                    _elem_dof(elem, 11),
                ]
                var f_sec6: List[Float64] = []
                var k_sec36: List[Float64] = []
                f_sec6.resize(6, 0.0)
                k_sec36.resize(36, 0.0)
                eval_zero_length_section3d(
                    sec,
                    elem.section,
                    uniaxial_defs,
                    uniaxial_state_defs,
                    uniaxial_states,
                    elem_uniaxial_state_ids,
                    elem_offset,
                    elem_state_count,
                    fiber_section3d_index_by_id,
                    fiber_section3d_defs,
                    u[d[6]] - u[d[0]],
                    u[d[7]] - u[d[1]],
                    u[d[8]] - u[d[2]],
                    u[d[9]] - u[d[3]],
                    u[d[10]] - u[d[4]],
                    u[d[11]] - u[d[5]],
                    f_sec6,
                    k_sec36,
                )
                for a in range(6):
                    var da1 = d[a]
                    var da2 = d[6 + a]
                    for b in range(6):
                        var kab = k_sec36[a * 6 + b]
                        if kab != 0.0:
                            var db1 = d[b]
                            var db2 = d[6 + b]
                            K[da1][db1] += kab
                            K[da1][db2] -= kab
                            K[da2][db1] -= kab
                            K[da2][db2] += kab
                    var fa = f_sec6[a]
                    F_int[da1] -= fa
                    F_int[da2] += fa
                if len(original) != 0:
                    _record_copy_matrix(
                        elem.dof_count, elem_dof_offsets[e], elem_dof_pool, K, original
                    )
                    copy_matrices[e] = original^
                continue

            var dof_map: List[_] = [
                _elem_dof(elem, 0),
                _elem_dof(elem, 1),
                _elem_dof(elem, 2),
                _elem_dof(elem, 3),
                _elem_dof(elem, 4),
                _elem_dof(elem, 5),
            ]
            var delta_axial = u[dof_map[3]] - u[dof_map[0]]
            var delta_shear_y = u[dof_map[4]] - u[dof_map[1]]
            var delta_curv = u[dof_map[5]] - u[dof_map[2]]

            var (axial_force, shear_y, moment_z, k11, k12, k22, k_vy) = eval_zero_length_section2d(
                sec,
                elem.section,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_offset,
                elem_state_count,
                fiber_section_index_by_id,
                fiber_section_defs,
                delta_axial,
                delta_shear_y,
                delta_curv,
            )

            var u1 = dof_map[0]
            var v1 = dof_map[1]
            var r1 = dof_map[2]
            var u2 = dof_map[3]
            var v2 = dof_map[4]
            var r2 = dof_map[5]

            K[u1][u1] += k11
            K[u1][r1] += k12
            K[u1][u2] -= k11
            K[u1][r2] -= k12

            K[r1][u1] += k12
            K[r1][r1] += k22
            K[r1][u2] -= k12
            K[r1][r2] -= k22

            K[u2][u1] -= k11
            K[u2][r1] -= k12
            K[u2][u2] += k11
            K[u2][r2] += k12

            K[r2][u1] -= k12
            K[r2][r1] -= k22
            K[r2][u2] += k12
            K[r2][r2] += k22

            if k_vy != 0.0:
                K[v1][v1] += k_vy
                K[v1][v2] -= k_vy
                K[v2][v1] -= k_vy
                K[v2][v2] += k_vy

            F_int[u1] -= axial_force
            F_int[v1] -= shear_y
            F_int[r1] -= moment_z
            F_int[u2] += axial_force
            F_int[v2] += shear_y
            F_int[r2] += moment_z
        elif elem_type == ElementTypeTag.Continuum:
            shell_cache.continuum.assemble_dense_element(e, u, K, F_int)
        elif (
            elem_type == ElementTypeTag.FourNodeQuad
            or elem_type == ElementTypeTag.Acoustic
            or elem_type == ElementTypeTag.SimpleContact3D
            or elem_type == ElementTypeTag.SimpleContact2D
            or elem_type == ElementTypeTag.BeamContact2D
            or elem_type == ElementTypeTag.QuadBeamEmbedContact
            or elem_type == ElementTypeTag.BeamContact3D
            or elem_type == ElementTypeTag.ZeroLengthContact2D
            or elem_type == ElementTypeTag.ZeroLengthContact3D
            or elem_type == ElementTypeTag.ZeroLengthContactNTS2D
            or elem_type == ElementTypeTag.ZeroLengthInterface2D
            or elem_type == ElementTypeTag.ZeroLengthContactASDimplex
            or elem_type == ElementTypeTag.PileToe3D
            or elem_type == ElementTypeTag.ASDEmbeddedNode
            or elem_type == ElementTypeTag.QuadUP
            or elem_type == ElementTypeTag.SSPBrickUP
            or elem_type == ElementTypeTag.Tri31
            or elem_type == ElementTypeTag.Shell
        ):
            _assemble_surface_element(
                e,
                elem,
                nodes,
                materials_by_id,
                shell_cache,
                layered_shell_section_defs,
                uniaxial_defs,
                uniaxial_states,
                u,
                K,
                F_int,
            )
        else:
            abort("unsupported element type tag")
        if len(original) != 0:
            _record_copy_matrix(elem.dof_count, elem_dof_offsets[e], elem_dof_pool, K, original)
            copy_matrices[e] = original^
    for pair in assembly_model.generic_copies:
        if pair[0] not in copy_matrices:
            continue
        ref values = copy_matrices[pair[0]]
        ref copy = elements[pair[1]]
        for i in range(copy.dof_count):
            for j in range(copy.dof_count):
                K[_elem_dof(copy, i)][_elem_dof(copy, j)] += values[i * copy.dof_count + j]
    if filter_mode == 0:
        _add_generic_copy_forces(
            assembly_model,
            assembly_state,
            active_loads,
            load_scale,
            u,
            [],
            force_beam_column3d_scratch,
            F_int,
        )


def assemble_link_stiffness_native[
    S: ElementMatrixSink
](
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    u: List[Float64],
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    only_rayleigh_participating: Bool,
    mut sink: S,
    mut F_scratch: List[Float64],
    skip_participating_sfi_mvlem: Bool = False,
):
    """Link-element (zeroLength, twoNodeLink, truss) tangent scattered into `sink`.

    Sparse counterpart of `assemble_link_stiffness_typed`: filter mode 1
    (all links) or 2 (links with `do_rayleigh`). Internal forces go to
    `F_scratch`, which callers discard.
    """
    ref nodes = assembly_model.typed_nodes
    ref elements = assembly_model.typed_elements
    ref zero_length_elem_indices = assembly_model.zero_length_elem_indices
    ref two_node_link_elem_indices = assembly_model.two_node_link_elem_indices
    var ndf = assembly_model.ndf
    var ndm = assembly_model.ndm
    ref sections_by_id = assembly_model.typed_sections_by_id
    ref fiber_section_index_by_id = assembly_model.fiber_section_index_by_id
    ref fiber_section3d_index_by_id = assembly_model.fiber_section3d_index_by_id
    ref fiber_section_defs = assembly_state.fiber_section_defs
    ref fiber_section3d_defs = assembly_state.fiber_section3d_defs
    ref uniaxial_defs = assembly_model.uniaxial_defs
    ref uniaxial_state_defs = assembly_model.uniaxial_state_defs
    ref uniaxial_states = assembly_state.uniaxial_states
    ref elem_uniaxial_offsets = assembly_model.elem_uniaxial_offsets
    ref elem_uniaxial_counts = assembly_model.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = assembly_model.elem_uniaxial_state_ids
    var filter_mode = 1
    if only_rayleigh_participating:
        filter_mode = 2
    sink.zero_matrix()
    _zero_vector(F_scratch)
    # Trusses use the tangent of their current trial state, which the main
    # assembly has just set at this displacement.
    var truss_k_flat: List[Float64] = []
    truss_k_flat.resize(36, 0.0)
    for e in range(len(elements)):
        ref elem = elements[e]
        if elem.type == "twoNodeLinkSection" and _assembly_filter_accepts_element(
            elem, filter_mode
        ):
            try:
                var result = section_link_response(
                    elem,
                    sections_by_id[elem.section],
                    nodes,
                    ndm,
                    u,
                    uniaxial_defs,
                    uniaxial_state_defs,
                    uniaxial_states,
                    elem_uniaxial_state_ids,
                    elem_uniaxial_offsets[e],
                    elem_uniaxial_counts[e],
                    fiber_section_index_by_id,
                    fiber_section_defs,
                    fiber_section3d_index_by_id,
                    fiber_section3d_defs,
                )
                sink.add_element_matrix_flat(
                    e, elem_free_pool, elem_free_offsets[e], elem.dof_count, result.tangent
                )
            except error:
                abort(String(error))
        if elem.type_tag != ElementTypeTag.Truss:
            continue
        if not _assembly_filter_accepts_element(elem, filter_mode):
            continue
        ref n1 = nodes[elem.node_index_1]
        ref n2 = nodes[elem.node_index_2]
        var dx = n2.x - n1.x + elem.truss_reference_shift[0]
        var dy = n2.y - n1.y + elem.truss_reference_shift[1]
        var state_index = elem_uniaxial_state_ids[elem_uniaxial_offsets[e]]
        var tangent = uniaxial_states[state_index].tangent_t
        if ndf == 2:
            var L = hypot(dx, dy)
            if L == 0.0:
                abort("zero-length element")
            _truss_flat_stiffness[2](
                tangent * elem.area / L,
                SIMD[DType.float64, 4](dx / L, dy / L, 0.0, 0.0),
                truss_k_flat,
            )
            sink.add_element_matrix_flat(e, elem_free_pool, elem_free_offsets[e], 4, truss_k_flat)
        else:
            var dz = n2.z - n1.z + elem.truss_reference_shift[2]
            var L = sqrt(dx * dx + dy * dy + dz * dz)
            if L == 0.0:
                abort("zero-length element")
            _truss_flat_stiffness[3](
                tangent * elem.area / L,
                SIMD[DType.float64, 4](dx / L, dy / L, dz / L, 0.0),
                truss_k_flat,
            )
            sink.add_element_matrix_flat(e, elem_free_pool, elem_free_offsets[e], 6, truss_k_flat)
    for idx in range(len(zero_length_elem_indices)):
        var e = zero_length_elem_indices[idx]
        if not _assembly_filter_accepts_element(elements[e], filter_mode):
            continue
        _assemble_zero_length_element_native(
            e,
            elements[e],
            nodes,
            ndf,
            ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            elem_free_offsets,
            elem_free_pool,
            sink,
            F_scratch,
            reuse_rate_response=True,
        )
    for idx in range(len(two_node_link_elem_indices)):
        var e = two_node_link_elem_indices[idx]
        if (
            skip_participating_sfi_mvlem
            and elements[e].do_rayleigh
            and elements[e].type == "SFI_MVLEM"
        ):
            continue
        if not _assembly_filter_accepts_element(elements[e], filter_mode):
            continue
        var unused_newmark_force: List[Float64] = []
        _assemble_two_node_link_element_native(
            e,
            elements[e],
            nodes,
            ndf,
            ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            elem_free_offsets,
            elem_free_pool,
            sink,
            F_scratch,
            unused_newmark_force,
            assembly_state.sfi_mvlem_tangents,
            update_bearing=False,
            reuse_rate_response=True,
        )
