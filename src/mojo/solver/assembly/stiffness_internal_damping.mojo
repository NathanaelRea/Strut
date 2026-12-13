from solver.frequency_damping import FrequencyDampingHistory
from solver.assembly.context import (
    AssemblyModel,
    AssemblyState,
)
from solver.run_case.analysis_context import AnalysisModel
from elements.corot_truss import CorotTrussChord, TrussVector
from std.collections import List
from std.os import abort
from std.math import sqrt

from elements import link_orientation_matrix
from materials import UniMaterialState
from solver.assembly.stiffness_internal_links import (
    _LinkVector,
    _zero_length_row,
    _two_node_link_tgl,
    _matrix_link_geometry,
    link_global_matrix,
    _two_node_link_tlb,
)
from solver.assembly.stiffness_internal_shared import (
    _elem_damp_material,
    _elem_material,
    _elem_dir,
    _elem_dof,
    _elem_dof_map,
    _zero_matrix,
    _zero_vector,
)
from solver.run_case.input_types import (
    DampingInput,
    ElementInput,
    MaterialInput,
    NodeInput,
)
from solver.sparse_pattern import ElementMatrixSink
from solver.time_series import TimeSeriesInput, eval_time_series_input
from tag_types import ElementTypeTag


def _linear_link_damping(elem: ElementInput, m: Int, materials: List[MaterialInput]) -> Float64:
    var result = 0.0
    if elem.has_viscous_material:
        result = materials[_elem_material(elem, m)].viscous_coefficient
    if m < elem.damp_material_count:
        result += materials[_elem_damp_material(elem, m)].E
    return result


def _assemble_zero_length_damping_element(
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    materials_by_id: List[MaterialInput],
    mut C: List[List[Float64]],
):
    if elem.damp_material_count <= 0 and not elem.has_viscous_material:
        return
    var node1 = nodes[elem.node_index_1]
    var node2 = nodes[elem.node_index_2]
    var trans = link_orientation_matrix(
        ndm,
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        False,
    )
    var dof_map = _elem_dof_map(elem)
    for m in range(elem.material_count):
        var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
        var eta = _linear_link_damping(elem, m, materials_by_id)
        for i in range(elem.dof_count):
            var ri = row[i]
            if ri == 0.0:
                continue
            for j in range(elem.dof_count):
                var rj = row[j]
                if rj != 0.0:
                    C[dof_map[i]][dof_map[j]] += ri * eta * rj


def assemble_zero_length_damping_typed(
    nodes: List[NodeInput],
    elements: List[ElementInput],
    materials_by_id: List[MaterialInput],
    node_count: Int,
    ndf: Int,
    ndm: Int,
    mut C: List[List[Float64]],
):
    _zero_matrix(C)
    var total_dofs = node_count * ndf
    if len(C) != total_dofs:
        abort("invalid damping matrix row count")
    for i in range(total_dofs):
        if len(C[i]) != total_dofs:
            abort("invalid damping matrix column count")
    for e in range(len(elements)):
        var elem = elements[e].copy()
        if elem.type_tag != ElementTypeTag.ZeroLength:
            continue
        if elem.damp_material_count <= 0 and not elem.has_viscous_material:
            continue
        _assemble_zero_length_damping_element(elem, nodes, ndf, ndm, materials_by_id, C)


def _find_damping_input(dampings: List[DampingInput], tag: Int) -> Int:
    for i in range(len(dampings)):
        if dampings[i].tag == tag:
            return i
    return -1


def _zero_length_damping_factor(
    damping: DampingInput,
    time: Float64,
    dt: Float64,
    time_series: List[TimeSeriesInput],
    time_series_values: List[Float64],
    time_series_times: List[Float64],
) raises -> Float64:
    if dt <= 0.0:
        return 0.0
    if time <= damping.activate_time or time >= damping.deactivate_time:
        return 0.0
    var factor = 1.0
    if damping.factor_ts_index >= 0:
        factor = eval_time_series_input(
            time_series[damping.factor_ts_index],
            time,
            time_series_values,
            time_series_times,
        )
    return factor


def assemble_zero_length_damping_committed_typed(
    nodes: List[NodeInput],
    elements: List[ElementInput],
    dampings: List[DampingInput],
    time_series: List[TimeSeriesInput],
    time_series_values: List[Float64],
    time_series_times: List[Float64],
    ndf: Int,
    ndm: Int,
    time: Float64,
    dt: Float64,
    uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    mut K_damp: List[List[Float64]],
    mut F_committed: List[Float64],
) raises:
    _zero_matrix(K_damp)
    _zero_vector(F_committed)
    for e in range(len(elements)):
        var elem = elements[e].copy()
        if elem.type_tag != ElementTypeTag.ZeroLength or elem.damping_tag < 0:
            continue
        var damping_index = _find_damping_input(dampings, elem.damping_tag)
        if damping_index < 0:
            abort("zeroLength damping not found")
        ref damping = dampings[damping_index]
        if damping.type != "SecStif":
            abort("unsupported zeroLength damping type")
        var factor = _zero_length_damping_factor(
            damping,
            time,
            dt,
            time_series,
            time_series_values,
            time_series_times,
        )
        if factor == 0.0:
            continue
        var km = damping.beta / dt
        var node1 = nodes[elem.node_index_1]
        var node2 = nodes[elem.node_index_2]
        var trans = link_orientation_matrix(
            ndm,
            node1.x,
            node1.y,
            node1.z,
            node2.x,
            node2.y,
            node2.z,
            elem.has_orient_x,
            elem.orient_x_1,
            elem.orient_x_2,
            elem.orient_x_3,
            elem.has_orient_y,
            elem.orient_y_1,
            elem.orient_y_2,
            elem.orient_y_3,
            False,
        )
        var dof_map = _elem_dof_map(elem)
        var offset = elem_uniaxial_offsets[e]
        var count = elem_uniaxial_counts[e]
        for m in range(count):
            var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
            var state_index = elem_uniaxial_state_ids[offset + m]
            ref state = uniaxial_states[state_index]
            var force_committed = factor * km * state.sig_c
            var tangent = km * state.tangent_c
            for i in range(elem.dof_count):
                var ri = row[i]
                if ri == 0.0:
                    continue
                F_committed[dof_map[i]] += ri * force_committed
                for j in range(elem.dof_count):
                    var rj = row[j]
                    if rj != 0.0:
                        K_damp[dof_map[i]][dof_map[j]] += ri * tangent * rj


def assemble_zero_length_damping_trial_typed(
    nodes: List[NodeInput],
    elements: List[ElementInput],
    dampings: List[DampingInput],
    time_series: List[TimeSeriesInput],
    time_series_values: List[Float64],
    time_series_times: List[Float64],
    ndf: Int,
    ndm: Int,
    time: Float64,
    dt: Float64,
    uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    mut K_damp: List[List[Float64]],
    mut F_damp: List[Float64],
) raises:
    _zero_matrix(K_damp)
    _zero_vector(F_damp)
    for e in range(len(elements)):
        var elem = elements[e].copy()
        if elem.type_tag != ElementTypeTag.ZeroLength or elem.damping_tag < 0:
            continue
        var damping_index = _find_damping_input(dampings, elem.damping_tag)
        if damping_index < 0:
            abort("zeroLength damping not found")
        ref damping = dampings[damping_index]
        if damping.type != "SecStif":
            abort("unsupported zeroLength damping type")
        var factor = _zero_length_damping_factor(
            damping,
            time,
            dt,
            time_series,
            time_series_values,
            time_series_times,
        )
        if factor == 0.0:
            continue
        var km = damping.beta / dt
        var node1 = nodes[elem.node_index_1]
        var node2 = nodes[elem.node_index_2]
        var trans = link_orientation_matrix(
            ndm,
            node1.x,
            node1.y,
            node1.z,
            node2.x,
            node2.y,
            node2.z,
            elem.has_orient_x,
            elem.orient_x_1,
            elem.orient_x_2,
            elem.orient_x_3,
            elem.has_orient_y,
            elem.orient_y_1,
            elem.orient_y_2,
            elem.orient_y_3,
            False,
        )
        var dof_map = _elem_dof_map(elem)
        var offset = elem_uniaxial_offsets[e]
        var count = elem_uniaxial_counts[e]
        for m in range(count):
            var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
            var state_index = elem_uniaxial_state_ids[offset + m]
            ref state = uniaxial_states[state_index]
            var force = factor * km * (state.sig_t - state.sig_c)
            var tangent = km * state.tangent_t
            for i in range(elem.dof_count):
                var ri = row[i]
                if ri == 0.0:
                    continue
                F_damp[dof_map[i]] += ri * force
                for j in range(elem.dof_count):
                    var rj = row[j]
                    if rj != 0.0:
                        K_damp[dof_map[i]][dof_map[j]] += ri * tangent * rj


def _zero_flat_prefix(mut values: List[Float64], count: Int):
    if len(values) < count:
        values.resize(count, 0.0)
    for i in range(count):
        values[i] = 0.0


def _zero_length_trial_damping(elem: ElementInput, state: UniMaterialState) -> Float64:
    if elem.do_rayleigh or elem.damp_material_count > 0:
        return state.damping_tangent
    if len(state.imk_peak_history) > 0:
        # ModIMKPeakOriented::setTrialStrain writes ekP and Tangent together.
        # ZeroLength uses getDampTangent in the matrix only, never as eta*v.
        return state.tangent_t
    if len(state.py_simple3) > 0:
        return state.py_simple3[1].damping_tangent
    return state.damping_tangent + state.py_tz_qz.t_damp_tangent


def assemble_zero_length_damping_sparse[
    S: ElementMatrixSink, trial_materials: Bool = False
](
    assembly_model: AssemblyModel,
    assembly_state: AssemblyState,
    elem_free_pool: List[Int],
    mut k_flat: List[Float64],
    mut sink: S,
    u: List[Float64] = List[Float64](),
    include_n4_linear: Bool = False,
):
    """Constant uniaxial damping scattered into the transient matrix."""
    ref nodes = assembly_model.typed_nodes
    ref elements = assembly_model.typed_elements
    ref materials_by_id = assembly_model.typed_materials_by_id
    var ndf = assembly_model.ndf
    var ndm = assembly_model.ndm
    ref elem_free_offsets = assembly_model.elem_dof_offsets
    ref uniaxial_states = assembly_state.uniaxial_states
    ref elem_uniaxial_offsets = assembly_model.elem_uniaxial_offsets
    ref elem_uniaxial_state_ids = assembly_model.elem_uniaxial_state_ids
    sink.zero_matrix()
    for e in range(len(elements)):
        var elem = elements[e].copy()
        if elem.masonry_panel:
            continue
        if len(elem.n4_biaxial) != 0:
            ref geometry = elem.n4_biaxial[0]
            var eta = materials_by_id[elem.material].viscous_coefficient
            var eta1 = eta
            var eta2 = eta
            var second_axis = geometry.axis_second
            comptime if trial_materials:
                var offset = elem_uniaxial_offsets[e]
                eta1 += uniaxial_states[elem_uniaxial_state_ids[offset]].damping_tangent
                eta2 += uniaxial_states[elem_uniaxial_state_ids[offset + 1]].damping_tangent
                # OpenSees' damping tangent projects both blocks along the first diagonal.
                second_axis = geometry.axis_first
            else:
                if not include_n4_linear:
                    continue
            if eta1 != 0.0 or eta2 != 0.0:
                var n = elem.dof_count
                _zero_flat_prefix(k_flat, n * n)
                geometry.add_block(
                    ndf, 0, geometry.axis_first, eta1 * elem.area / geometry.length, k_flat
                )
                geometry.add_block(ndf, 1, second_axis, eta2 * elem.area / geometry.length, k_flat)
                sink.add_element_matrix_flat(e, elem_free_pool, elem_free_offsets[e], n, k_flat)
            continue
        comptime if trial_materials:
            if (
                elem.type_tag != ElementTypeTag.Truss
                and elem.type_tag != ElementTypeTag.ZeroLength
                and elem.type_tag != ElementTypeTag.TwoNodeLink
            ):
                continue
            var offset = elem_uniaxial_offsets[e]
            var has_damping = False
            var material_count = 1 if elem.type_tag == ElementTypeTag.Truss else elem.material_count
            for i in range(material_count):
                ref state = uniaxial_states[elem_uniaxial_state_ids[offset + i]]
                var eta = (
                    _zero_length_trial_damping(elem, state) if elem.type_tag
                    == ElementTypeTag.ZeroLength else state.damping_tangent
                )
                if eta != 0.0:
                    has_damping = True
                    break
            if not has_damping or len(elem.link_matrix) != 0:
                continue
        else:
            if elem.damp_material_count <= 0 and not elem.has_viscous_material:
                continue
        var node1 = nodes[elem.node_index_1]
        var node2 = nodes[elem.node_index_2]
        var n = elem.dof_count
        _zero_flat_prefix(k_flat, n * n)
        var shift = elem.truss_reference_shift
        var dx = node2.x - node1.x + shift[0]
        var dy = node2.y - node1.y + shift[1]
        var dz = node2.z - node1.z + shift[2] if ndm == 3 else 0.0
        var length = sqrt(dx * dx + dy * dy + dz * dz)
        if elem.type_tag == ElementTypeTag.Truss:
            var axis = _LinkVector(fill=0.0)
            axis[0] = dx / length
            axis[1] = dy / length
            axis[2] = dz / length
            var row = _LinkVector(fill=0.0)
            for d in range(n // 2):
                row[d] = -axis[d]
                row[d + n // 2] = axis[d]
            var eta: Float64
            comptime if trial_materials:
                eta = uniaxial_states[
                    elem_uniaxial_state_ids[elem_uniaxial_offsets[e]]
                ].damping_tangent
                if elem.type == "corotTruss":
                    var reference = TrussVector(dx, dy, dz, 0.0)
                    var displacement = TrussVector(0.0)
                    for d in range(ndm):
                        displacement[d] = u[_elem_dof(elem, n // 2 + d)] - u[_elem_dof(elem, d)]
                    var chord = CorotTrussChord(reference, displacement)
                    for d in range(ndm):
                        row[d] = -chord.direction[d]
                        row[n // 2 + d] = chord.direction[d]
            else:
                eta = materials_by_id[elem.material].viscous_coefficient
            _add_damping_row(row, eta * elem.area / length, n, k_flat)
            sink.add_element_matrix_flat(e, elem_free_pool, elem_free_offsets[e], n, k_flat)
            continue
        var two_node_link = elem.type_tag == ElementTypeTag.TwoNodeLink
        var trans = link_orientation_matrix(
            ndm,
            node1.x,
            node1.y,
            node1.z,
            node2.x,
            node2.y,
            node2.z,
            elem.has_orient_x,
            elem.orient_x_1,
            elem.orient_x_2,
            elem.orient_x_3,
            elem.has_orient_y,
            elem.orient_y_1,
            elem.orient_y_2,
            elem.orient_y_3,
            two_node_link,
        )
        if two_node_link:
            var tgl = _two_node_link_tgl(ndm, ndf, trans)
            var tlb = _two_node_link_tlb(ndm, ndf, elem, length)
            if len(elem.link_damping) != 0:
                var geometry = _matrix_link_geometry(elem, nodes, ndm, ndf)
                var coupled = link_global_matrix(
                    elem, ndf, ndm, geometry[1], geometry[2], elem.link_damping
                )
                for i in range(n * n):
                    k_flat[i] += coupled[i]
            for m in range(elem.material_count):
                var row = _LinkVector(fill=0.0)
                for i in range(n):
                    for j in range(n):
                        row[i] += tlb[m][j] * tgl[j][i]
                var eta: Float64
                comptime if trial_materials:
                    eta = uniaxial_states[
                        elem_uniaxial_state_ids[elem_uniaxial_offsets[e] + m]
                    ].damping_tangent
                else:
                    eta = _linear_link_damping(elem, m, materials_by_id)
                _add_damping_row(row, eta, n, k_flat)
        else:
            for m in range(elem.material_count):
                var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
                var eta: Float64
                comptime if trial_materials:
                    eta = _zero_length_trial_damping(
                        elem,
                        uniaxial_states[elem_uniaxial_state_ids[elem_uniaxial_offsets[e] + m]],
                    )
                else:
                    eta = _linear_link_damping(elem, m, materials_by_id)
                _add_damping_row(row, eta, n, k_flat)
        sink.add_element_matrix_flat(e, elem_free_pool, elem_free_offsets[e], n, k_flat)


def _add_damping_row(row: _LinkVector, eta: Float64, n: Int, mut matrix: List[Float64]):
    for i in range(n):
        var ri = row[i]
        if ri == 0.0:
            continue
        for j in range(n):
            var rj = row[j]
            if rj != 0.0:
                matrix[i * n + j] += ri * eta * rj


def assemble_zero_length_damping_history_sparse[
    S: ElementMatrixSink
](
    model: AnalysisModel,
    assembly_state: AssemblyState,
    time: Float64,
    dt: Float64,
    elem_free_pool: List[Int],
    use_trial_state: Bool,
    assemble_matrix: Bool,
    mut k_flat: List[Float64],
    mut sink: S,
    mut F_damp: List[Float64],
) raises:
    ref nodes = model.assembly.typed_nodes
    ref elements = model.assembly.typed_elements
    ref dampings = model.dampings
    ref time_series = model.time_series
    ref time_series_values = model.time_series_values
    ref time_series_times = model.time_series_times
    var ndf = model.assembly.ndf
    var ndm = model.assembly.ndm
    ref elem_free_offsets = model.assembly.elem_dof_offsets
    ref elem_uniaxial_offsets = model.assembly.elem_uniaxial_offsets
    ref elem_uniaxial_counts = model.assembly.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = model.assembly.elem_uniaxial_state_ids
    ref uniaxial_states = assembly_state.uniaxial_states
    if assemble_matrix:
        sink.zero_matrix()
    _zero_vector(F_damp)
    for e in range(len(elements)):
        var elem = elements[e].copy()
        if elem.type_tag != ElementTypeTag.ZeroLength or elem.damping_tag < 0:
            continue
        var damping_index = _find_damping_input(dampings, elem.damping_tag)
        if damping_index < 0:
            abort("zeroLength damping not found")
        ref damping = dampings[damping_index]
        var factor = _zero_length_damping_factor(
            damping,
            time,
            dt,
            time_series,
            time_series_values,
            time_series_times,
        )
        if factor == 0.0:
            continue
        var km = damping.beta / dt
        var node1 = nodes[elem.node_index_1]
        var node2 = nodes[elem.node_index_2]
        var trans = link_orientation_matrix(
            ndm,
            node1.x,
            node1.y,
            node1.z,
            node2.x,
            node2.y,
            node2.z,
            elem.has_orient_x,
            elem.orient_x_1,
            elem.orient_x_2,
            elem.orient_x_3,
            elem.has_orient_y,
            elem.orient_y_1,
            elem.orient_y_2,
            elem.orient_y_3,
            False,
        )
        var dof_map = _elem_dof_map(elem)
        var n = elem.dof_count
        if assemble_matrix:
            _zero_flat_prefix(k_flat, n * n)
        var offset = elem_uniaxial_offsets[e]
        var count = elem_uniaxial_counts[e]
        for m in range(count):
            var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
            var state_index = elem_uniaxial_state_ids[offset + m]
            ref state = uniaxial_states[state_index]
            var force: Float64
            var tangent: Float64
            if len(damping.filters):
                ref history = assembly_state.frequency_damping[offset + m]
                var stress = state.sig_t if use_trial_state else state.sig_c
                var (damping_force, gain) = history.trial(
                    damping.filters, stress, state.sig_c, dt, factor
                )
                if use_trial_state:
                    force = damping_force
                    tangent = gain * state.tangent_t
                else:
                    # The linear driver uses K_d * u minus this affine constant.
                    force = gain * stress - damping_force
                    tangent = gain * state.tangent_c
            elif use_trial_state:
                force = factor * km * (state.sig_t - state.sig_c)
                tangent = km * state.tangent_t
            else:
                force = factor * km * state.sig_c
                tangent = km * state.tangent_c
            for i in range(n):
                var ri = row[i]
                if ri == 0.0:
                    continue
                F_damp[dof_map[i]] += ri * force
                if not assemble_matrix:
                    continue
                for j in range(n):
                    var rj = row[j]
                    if rj != 0.0:
                        k_flat[i * n + j] += ri * tangent * rj
        if assemble_matrix:
            sink.add_element_matrix_flat(e, elem_free_pool, elem_free_offsets[e], n, k_flat)


def commit_zero_length_damping(
    model: AnalysisModel,
    states: List[UniMaterialState],
    mut histories: List[FrequencyDampingHistory],
    time: Float64,
    dt: Float64,
    static_step: Bool = False,
) raises:
    if len(histories) == 0 or (not static_step and dt <= 0.0):
        return
    for e in range(len(model.assembly.typed_elements)):
        ref elem = model.assembly.typed_elements[e]
        if elem.type_tag != ElementTypeTag.ZeroLength or elem.damping_tag < 0:
            continue
        var index = _find_damping_input(model.dampings, elem.damping_tag)
        ref damping = model.dampings[index]
        if len(damping.filters) == 0:
            continue
        var factor = _zero_length_damping_factor(
            damping, time, dt, model.time_series, model.time_series_values, model.time_series_times
        )
        var before_activation = static_step or (
            time < damping.deactivate_time and time <= damping.activate_time
        )
        var active = (
            not static_step and damping.activate_time < time and time < damping.deactivate_time
        )
        var offset = model.assembly.elem_uniaxial_offsets[e]
        for m in range(model.assembly.elem_uniaxial_counts[e]):
            ref state = states[model.assembly.elem_uniaxial_state_ids[offset + m]]
            histories[offset + m].commit(
                damping.filters, state.sig_t, state.sig_c, dt, factor, before_activation, active
            )


def zero_length_frequency_damping_response(
    model: AnalysisModel, state: AssemblyState, element: Int, basic: Bool
) -> List[Float64]:
    ref elem = model.assembly.typed_elements[element]
    var index = _find_damping_input(model.dampings, elem.damping_tag)
    var values: List[Float64] = []
    if (
        elem.type_tag != ElementTypeTag.ZeroLength
        or index < 0
        or len(model.dampings[index].filters) == 0
    ):
        return values^
    var offset = model.assembly.elem_uniaxial_offsets[element]
    var count = model.assembly.elem_uniaxial_counts[element]
    if basic:
        for i in range(count):
            values.append(state.frequency_damping[offset + i].force)
        return values^
    ref nodes = model.assembly.typed_nodes
    ref node1 = nodes[elem.node_index_1]
    ref node2 = nodes[elem.node_index_2]
    var ndm = model.assembly.ndm
    var ndf = model.assembly.ndf
    var trans = link_orientation_matrix(
        ndm,
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        False,
    )
    values.resize(elem.dof_count, 0.0)
    for i in range(count):
        var row = _zero_length_row(_elem_dir(elem, i), ndm, ndf, trans)
        var force = state.frequency_damping[offset + i].force
        for j in range(len(values)):
            values[j] += row[j] * force
    if elem.link_reduced_1d:
        # The internal plane model has one padding DOF at each node.
        values[1] = values[2]
        values.resize(2, 0.0)
    return values^
