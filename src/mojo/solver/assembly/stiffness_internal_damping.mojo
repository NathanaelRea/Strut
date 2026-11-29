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


def _zero_length_secstif_active(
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
        var damping = dampings[damping_index]
        if damping.type != "SecStif":
            abort("unsupported zeroLength damping type")
        var factor = _zero_length_secstif_active(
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
        var damping = dampings[damping_index]
        if damping.type != "SecStif":
            abort("unsupported zeroLength damping type")
        var factor = _zero_length_secstif_active(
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


def assemble_zero_length_damping_sparse[
    S: ElementMatrixSink, trial_materials: Bool = False
](
    nodes: List[NodeInput],
    elements: List[ElementInput],
    materials_by_id: List[MaterialInput],
    ndf: Int,
    ndm: Int,
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    mut k_flat: List[Float64],
    mut sink: S,
    uniaxial_states: List[UniMaterialState] = List[UniMaterialState](),
    elem_uniaxial_offsets: List[Int] = List[Int](),
    elem_uniaxial_state_ids: List[Int] = List[Int](),
    u: List[Float64] = List[Float64](),
):
    """Constant uniaxial damping scattered into the transient matrix."""
    sink.zero_matrix()
    for e in range(len(elements)):
        var elem = elements[e].copy()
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
                if uniaxial_states[elem_uniaxial_state_ids[offset + i]].damping_tangent != 0.0:
                    has_damping = True
                    break
            if not has_damping:
                continue
        else:
            if elem.damp_material_count <= 0 and not elem.has_viscous_material:
                continue
        var node1 = nodes[elem.node_index_1]
        var node2 = nodes[elem.node_index_2]
        var n = elem.dof_count
        _zero_flat_prefix(k_flat, n * n)
        var dx = node2.x - node1.x
        var dy = node2.y - node1.y
        var dz = node2.z - node1.z if ndm == 3 else 0.0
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
                    eta = uniaxial_states[
                        elem_uniaxial_state_ids[elem_uniaxial_offsets[e] + m]
                    ].damping_tangent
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


def assemble_zero_length_damping_secstif_sparse[
    S: ElementMatrixSink
](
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
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    use_trial_state: Bool,
    assemble_matrix: Bool,
    mut k_flat: List[Float64],
    mut sink: S,
    mut F_damp: List[Float64],
) raises:
    """SecStif zero-length damper force and tangent.

    `use_trial_state=False` reproduces `assemble_zero_length_damping_committed_typed`
    (force from committed stress, committed tangent); `True` reproduces
    `assemble_zero_length_damping_trial_typed` (incremental trial force, trial
    tangent). The matrix goes to `sink` only when `assemble_matrix` is set.
    """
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
        var damping = dampings[damping_index]
        if damping.type != "SecStif":
            abort("unsupported zeroLength damping type")
        var factor = _zero_length_secstif_active(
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
            if use_trial_state:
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


def assemble_zero_length_trial_material_damping[
    S: ElementMatrixSink
](
    nodes: List[NodeInput],
    elements: List[ElementInput],
    zero_length_elem_indices: List[Int],
    ndf: Int,
    ndm: Int,
    states: List[UniMaterialState],
    state_offsets: List[Int],
    state_counts: List[Int],
    state_ids: List[Int],
    free_offsets: List[Int],
    free_pool: List[Int],
    mut k_flat: List[Float64],
    mut sink: S,
):
    # The material stress already includes its dashpot force. Scatter only
    # the rate derivative for the effective tangent.
    sink.zero_matrix()
    for e in zero_length_elem_indices:
        ref elem = elements[e]
        if elem.do_rayleigh or elem.damp_material_count > 0:
            continue
        ref node1 = nodes[elem.node_index_1]
        ref node2 = nodes[elem.node_index_2]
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
        var n = elem.dof_count
        var has_damping = False
        _zero_flat_prefix(k_flat, n * n)
        for m in range(state_counts[e]):
            ref state = states[state_ids[state_offsets[e] + m]]
            var eta = state.py_tz_qz.t_damp_tangent
            if len(state.py_simple3) > 0:
                eta = state.py_simple3[1].damping_tangent
            if eta != 0.0:
                has_damping = True
                var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
                _add_damping_row(row, eta, n, k_flat)
        if has_damping:
            sink.add_element_matrix_flat(e, free_pool, free_offsets[e], n, k_flat)
