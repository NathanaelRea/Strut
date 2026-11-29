from materials.uniaxial.core import uni_mat_needs_trial_rate
from elements.sfi_mvlem_3d import sfi_mvlem_3d_response
from elements.mvlem_3d import mvlem_3d_response
from solver.assembly.stiffness_internal_bearings import bearing_response
from elements.coupled_zero_length import evaluate_coupled_zero_length
from std.collections import List
from std.math import sqrt
from std.os import abort

from elements import link_orientation_matrix
from elements.link import LinkOrientation
from elements.catenary_cable import CableResponse, CableVector, catenary_cable_response
from elements.sfi_mvlem import sfi_mvlem_response
from elements.mvlem import mvlem_response
from tag_types import ElementTypeTag
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_set_trial_strain,
    uniaxial_set_trial_strain_rate,
)
from solver.assembly.stiffness_internal_shared import (
    _elem_dir,
    _elem_dof,
    _elem_dof_map,
    _gather_element_u,
)
from solver.sparse_pattern import ElementMatrixSink
from solver.run_case.input_types import ElementInput, ElementLoadInput, NodeInput
from tag_types import UniMaterialTypeTag


comptime _LinkVector = Array[Float64, 12]
comptime _LinkMatrix = Array[_LinkVector, 12]
comptime _LinkFlatMatrix = Array[Float64, 12 * 12]


def _zero_length_row(dir: Int, ndm: Int, ndf: Int, trans: LinkOrientation) -> _LinkVector:
    var row = _LinkVector(fill=0.0)
    if ndm == 1 and ndf == 1:
        row[0] = -trans[0][0]
        row[1] = trans[0][0]
        return row^
    if ndm == 2 and ndf == 2:
        var axis = dir - 1
        row[0] = -trans[axis][0]
        row[1] = -trans[axis][1]
        row[2] = trans[axis][0]
        row[3] = trans[axis][1]
        return row^
    if ndm == 2 and ndf == 3:
        if dir == 1 or dir == 2:
            var axis = dir - 1
            row[0] = -trans[axis][0]
            row[1] = -trans[axis][1]
            row[3] = trans[axis][0]
            row[4] = trans[axis][1]
        else:
            row[2] = -trans[2][2]
            row[5] = trans[2][2]
        return row^
    if ndm == 3 and (ndf == 3 or ndf == 4):
        var axis = dir - 1
        for i in range(3):
            row[i] = -trans[axis][i]
            row[ndf + i] = trans[axis][i]
        return row^
    if ndm == 3 and ndf == 6:
        if dir <= 3:
            var axis = dir - 1
            row[0] = -trans[axis][0]
            row[1] = -trans[axis][1]
            row[2] = -trans[axis][2]
            row[6] = trans[axis][0]
            row[7] = trans[axis][1]
            row[8] = trans[axis][2]
        else:
            var axis = dir - 4
            row[3] = -trans[axis][0]
            row[4] = -trans[axis][1]
            row[5] = -trans[axis][2]
            row[9] = trans[axis][0]
            row[10] = trans[axis][1]
            row[11] = trans[axis][2]
        return row^
    abort("unsupported zeroLength ndm/ndf combination")


def _two_node_link_tgl(ndm: Int, ndf: Int, trans: LinkOrientation) -> _LinkMatrix:
    var tgl = _LinkMatrix(fill=_LinkVector(fill=0.0))
    if ndm == 2 and ndf == 2:
        tgl[0][0] = trans[0][0]
        tgl[0][1] = trans[0][1]
        tgl[1][0] = trans[1][0]
        tgl[1][1] = trans[1][1]
        tgl[2][2] = trans[0][0]
        tgl[2][3] = trans[0][1]
        tgl[3][2] = trans[1][0]
        tgl[3][3] = trans[1][1]
        return tgl^
    if ndm == 2 and ndf == 3:
        tgl[0][0] = trans[0][0]
        tgl[0][1] = trans[0][1]
        tgl[1][0] = trans[1][0]
        tgl[1][1] = trans[1][1]
        tgl[2][2] = trans[2][2]
        tgl[3][3] = trans[0][0]
        tgl[3][4] = trans[0][1]
        tgl[4][3] = trans[1][0]
        tgl[4][4] = trans[1][1]
        tgl[5][5] = trans[2][2]
        return tgl^
    if ndm == 3 and ndf == 3:
        for i in range(3):
            for j in range(3):
                tgl[i][j] = trans[i][j]
                tgl[i + 3][j + 3] = trans[i][j]
        return tgl^
    if ndm == 3 and ndf == 6:
        for i in range(3):
            for j in range(3):
                tgl[i][j] = trans[i][j]
                tgl[i + 3][j + 3] = trans[i][j]
                tgl[i + 6][j + 6] = trans[i][j]
                tgl[i + 9][j + 9] = trans[i][j]
        return tgl^
    abort("unsupported twoNodeLink ndm/ndf combination")


def _two_node_link_tlb(ndm: Int, ndf: Int, elem: ElementInput, length: Float64) -> _LinkMatrix:
    var tlb = _LinkMatrix(fill=_LinkVector(fill=0.0))
    var half = elem.dof_count // 2
    for i in range(elem.dir_count):
        var dir_id = _elem_dir(elem, i) - 1
        tlb[i][dir_id] = -1.0
        tlb[i][dir_id + half] = 1.0
        if ndm == 2 and ndf == 3 and dir_id == 1:
            tlb[i][2] = -elem.shear_dist_1 * length
            tlb[i][5] = -(1.0 - elem.shear_dist_1) * length
        elif ndm == 3 and ndf == 6 and dir_id == 1:
            tlb[i][5] = -elem.shear_dist_1 * length
            tlb[i][11] = -(1.0 - elem.shear_dist_1) * length
        elif ndm == 3 and ndf == 6 and dir_id == 2:
            tlb[i][4] = elem.shear_dist_2 * length
            tlb[i][10] = (1.0 - elem.shear_dist_2) * length
    return tlb^


def _two_node_link_add_pdelta_forces(
    ndm: Int,
    ndf: Int,
    elem: ElementInput,
    length: Float64,
    ul: _LinkVector,
    q_basic: _LinkVector,
    mut p_local: _LinkVector,
):
    if not elem.has_pdelta or length == 0.0:
        return
    var axial = 0.0
    var delta_y = 0.0
    var delta_z = 0.0
    var half = elem.dof_count // 2
    for i in range(elem.dir_count):
        var dir_id = _elem_dir(elem, i)
        if dir_id == 1:
            axial = q_basic[i]
        elif dir_id == 2:
            delta_y = ul[1 + half] - ul[1]
        elif dir_id == 3 and ndm == 3:
            delta_z = ul[2 + half] - ul[2]
    if axial == 0.0:
        return
    for i in range(elem.dir_count):
        var dir_id = _elem_dir(elem, i)
        if elem.dof_count == 4 and dir_id == 2:
            var vp = axial * delta_y / length
            vp *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            p_local[1] -= vp
            p_local[3] += vp
        elif ndm == 2 and ndf == 3 and dir_id == 2:
            var vp = axial * delta_y / length
            vp *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            p_local[1] -= vp
            p_local[4] += vp
        elif ndm == 2 and ndf == 3 and dir_id == 3:
            var mp = axial * delta_y
            p_local[2] += elem.pdelta_3 * mp
            p_local[5] += elem.pdelta_4 * mp
        elif ndm == 3 and ndf == 3 and dir_id == 2:
            var vp = axial * delta_y / length
            vp *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            p_local[1] -= vp
            p_local[4] += vp
        elif ndm == 3 and ndf == 3 and dir_id == 3:
            var vp = axial * delta_z / length
            vp *= 1.0 - elem.pdelta_1 - elem.pdelta_2
            p_local[2] -= vp
            p_local[5] += vp
        elif elem.dof_count == 12 and dir_id == 2:
            var vp = axial * delta_y / length
            vp *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            p_local[1] -= vp
            p_local[7] += vp
        elif elem.dof_count == 12 and dir_id == 3:
            var vp = axial * delta_z / length
            vp *= 1.0 - elem.pdelta_1 - elem.pdelta_2
            p_local[2] -= vp
            p_local[8] += vp
        elif elem.dof_count == 12 and dir_id == 5:
            var mp = axial * delta_z
            p_local[4] -= elem.pdelta_1 * mp
            p_local[10] -= elem.pdelta_2 * mp
        elif elem.dof_count == 12 and dir_id == 6:
            var mp = axial * delta_y
            p_local[5] += elem.pdelta_3 * mp
            p_local[11] += elem.pdelta_4 * mp


def _two_node_link_add_pdelta_stiff(
    ndm: Int,
    ndf: Int,
    elem: ElementInput,
    length: Float64,
    q_basic: _LinkVector,
    mut k_local: _LinkMatrix,
):
    if not elem.has_pdelta or length == 0.0:
        return
    var axial = 0.0
    for i in range(elem.dir_count):
        if _elem_dir(elem, i) == 1:
            axial = q_basic[i]
    if axial == 0.0:
        return
    for i in range(elem.dir_count):
        var dir_id = _elem_dir(elem, i)
        if elem.dof_count == 4 and dir_id == 2:
            var noverl = axial / length
            noverl *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            k_local[1][1] += noverl
            k_local[1][3] -= noverl
            k_local[3][1] -= noverl
            k_local[3][3] += noverl
        elif ndm == 2 and ndf == 3 and dir_id == 2:
            var noverl = axial / length
            noverl *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            k_local[1][1] += noverl
            k_local[1][4] -= noverl
            k_local[4][1] -= noverl
            k_local[4][4] += noverl
        elif ndm == 2 and ndf == 3 and dir_id == 3:
            k_local[2][1] -= elem.pdelta_3 * axial
            k_local[2][4] += elem.pdelta_3 * axial
            k_local[5][1] -= elem.pdelta_4 * axial
            k_local[5][4] += elem.pdelta_4 * axial
        elif ndm == 3 and ndf == 3 and dir_id == 2:
            var noverl = axial / length
            noverl *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            k_local[1][1] += noverl
            k_local[1][4] -= noverl
            k_local[4][1] -= noverl
            k_local[4][4] += noverl
        elif ndm == 3 and ndf == 3 and dir_id == 3:
            var noverl = axial / length
            noverl *= 1.0 - elem.pdelta_1 - elem.pdelta_2
            k_local[2][2] += noverl
            k_local[2][5] -= noverl
            k_local[5][2] -= noverl
            k_local[5][5] += noverl
        elif elem.dof_count == 12 and dir_id == 2:
            var noverl = axial / length
            noverl *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            k_local[1][1] += noverl
            k_local[1][7] -= noverl
            k_local[7][1] -= noverl
            k_local[7][7] += noverl
        elif elem.dof_count == 12 and dir_id == 3:
            var noverl = axial / length
            noverl *= 1.0 - elem.pdelta_1 - elem.pdelta_2
            k_local[2][2] += noverl
            k_local[2][8] -= noverl
            k_local[8][2] -= noverl
            k_local[8][8] += noverl
        elif elem.dof_count == 12 and dir_id == 5:
            k_local[4][2] += elem.pdelta_1 * axial
            k_local[4][8] -= elem.pdelta_1 * axial
            k_local[10][2] += elem.pdelta_2 * axial
            k_local[10][8] -= elem.pdelta_2 * axial
        elif elem.dof_count == 12 and dir_id == 6:
            k_local[5][1] -= elem.pdelta_3 * axial
            k_local[5][7] += elem.pdelta_3 * axial
            k_local[11][1] -= elem.pdelta_4 * axial
            k_local[11][7] += elem.pdelta_4 * axial


def _coupled_zero_length_system(
    element: ElementInput,
    ndf: Int,
    u: List[Float64],
    material: UniMaterialDef,
    mut state: UniMaterialState,
    initial_tangent: Bool = False,
) -> Tuple[_LinkVector, _LinkFlatMatrix]:
    var first = _elem_dir(element, 0) - 1
    var second = _elem_dir(element, 1) - 1
    var dx = u[_elem_dof(element, first + ndf)] - u[_elem_dof(element, first)]
    var dy = u[_elem_dof(element, second + ndf)] - u[_elem_dof(element, second)]
    var force = evaluate_coupled_zero_length(material, state, dx, dy)
    var residual = _LinkVector(fill=0.0)
    var stiffness = _LinkFlatMatrix(fill=0.0)
    var count = element.dof_count
    var tangent = uni_mat_initial_tangent(material) if initial_tangent else state.tangent_t
    for axis in range(2):
        var i = first if axis == 0 else second
        var j = i + ndf
        var component = force[0] if axis == 0 else force[1]
        residual[i] = -component
        residual[j] = component
        stiffness[i * count + i] = tangent
        stiffness[j * count + j] = tangent
        stiffness[i * count + j] = -tangent
        stiffness[j * count + i] = -tangent
    return (residual^, stiffness^)


def _assemble_zero_length_element(
    e: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
):
    if elem.type == "CoupledZeroLength":
        var index = elem_uniaxial_state_ids[elem_uniaxial_offsets[e]]
        var system = _coupled_zero_length_system(
            elem,
            ndf,
            u,
            uniaxial_defs[uniaxial_state_defs[index]],
            uniaxial_states[index],
        )
        ref residual = system[0]
        ref stiffness = system[1]
        for i in range(elem.dof_count):
            var dof = _elem_dof(elem, i)
            F_int[dof] += residual[i]
            for j in range(elem.dof_count):
                K[dof][_elem_dof(elem, j)] += stiffness[i * elem.dof_count + j]
        return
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
    var dof_map = Array[Int, 12](fill=0)
    var ug = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        dof_map[i] = _elem_dof(elem, i)
        ug[i] = u[dof_map[i]]
    var offset = elem_uniaxial_offsets[e]
    var count = elem_uniaxial_counts[e]
    for m in range(count):
        var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
        var strain = 0.0
        for i in range(elem.dof_count):
            strain += row[i] * ug[i]
        var state_index = elem_uniaxial_state_ids[offset + m]
        var def_index = uniaxial_state_defs[state_index]
        ref mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        uniaxial_set_trial_strain(mat_def, state, strain)
        var force = state.sig_t
        var tangent = state.tangent_t
        for i in range(elem.dof_count):
            var ri = row[i]
            if ri == 0.0:
                continue
            F_int[dof_map[i]] += ri * force
            for j in range(elem.dof_count):
                var rj = row[j]
                if rj != 0.0:
                    K[dof_map[i]][dof_map[j]] += ri * tangent * rj


def _assemble_zero_length_element_native[
    S: ElementMatrixSink
](
    e: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    mut backend: S,
    mut F_int: List[Float64],
    initial_tangent: Bool = False,
    v: List[Float64] = List[Float64](),
    dt: Float64 = 0.0,
    reuse_rate_response: Bool = False,
    material_domain_step: Optional[Float64] = None,
):
    if elem.type == "CoupledZeroLength":
        var index = elem_uniaxial_state_ids[elem_uniaxial_offsets[e]]
        var system = _coupled_zero_length_system(
            elem,
            ndf,
            u,
            uniaxial_defs[uniaxial_state_defs[index]],
            uniaxial_states[index],
            initial_tangent,
        )
        ref residual = system[0]
        ref tangent = system[1]
        for i in range(elem.dof_count):
            F_int[_elem_dof(elem, i)] += residual[i]
        backend.add_element_matrix_borrowed(
            e,
            elem_free_pool,
            elem_free_offsets[e],
            elem.dof_count,
            Pointer(to=tangent[0]),
            len(tangent),
        )
        return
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
    var dof_map = Array[Int, 12](fill=0)
    var ug = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        dof_map[i] = _elem_dof(elem, i)
        ug[i] = u[dof_map[i]]
    var offset = elem_uniaxial_offsets[e]
    var count = elem_uniaxial_counts[e]
    var assemble_tangent = backend.accepts_element_matrices()
    var k_global = _LinkFlatMatrix(fill=0.0)
    for m in range(count):
        var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
        var strain = 0.0
        for i in range(elem.dof_count):
            strain += row[i] * ug[i]
        var state_index = elem_uniaxial_state_ids[offset + m]
        var def_index = uniaxial_state_defs[state_index]
        ref mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        if uni_mat_needs_trial_rate(mat_def):
            if not reuse_rate_response:
                var rate = 0.0
                if len(v) != 0:
                    for i in range(elem.dof_count):
                        rate += row[i] * v[dof_map[i]]
                var trial_dt = (
                    material_domain_step.value() if mat_def.mat_type == UniMaterialTypeTag.PySimple3
                    and material_domain_step else dt
                )
                uniaxial_set_trial_strain_rate(mat_def, state, strain, rate, trial_dt)
        else:
            uniaxial_set_trial_strain(mat_def, state, strain)
        var force = state.sig_t
        var tangent = uni_mat_initial_tangent(mat_def) if initial_tangent else state.tangent_t
        for i in range(elem.dof_count):
            var ri = row[i]
            if ri == 0.0:
                continue
            F_int[dof_map[i]] += ri * force
            if not assemble_tangent:
                continue
            for j in range(elem.dof_count):
                var rj = row[j]
                if rj != 0.0:
                    k_global[i * elem.dof_count + j] += ri * tangent * rj
    if assemble_tangent:
        backend.add_element_matrix_borrowed(
            e,
            elem_free_pool,
            elem_free_offsets[e],
            elem.dof_count,
            Pointer(to=k_global[0]),
            len(k_global),
        )


def _catenary_response(
    e: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
) -> CableResponse:
    ref first = nodes[elem.node_index_1]
    ref last = nodes[elem.node_index_2]
    var dofs = _elem_dof_map(elem)
    var chord = CableVector(
        last.x + u[dofs[3]] - (first.x + u[dofs[0]]),
        last.y + u[dofs[4]] - (first.y + u[dofs[1]]),
        last.z + u[dofs[5]] - (first.z + u[dofs[2]]),
        0.0,
    )
    var weight = CableVector(0.0, 0.0, elem.cable.weight, 0.0)
    if len(elem_load_offsets) > e + 1 and elem_load_offsets[e + 1] > elem_load_offsets[e]:
        ref load = element_loads[elem_load_pool[elem_load_offsets[e + 1] - 1]]
        # CatenaryCable reads the three uniform-load entries in global order.
        weight = load_scale * CableVector(load.wy, load.wz, load.wx, 0.0)
    return catenary_cable_response(elem.cable, chord, weight)


def _assemble_two_node_link_element(
    e: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
    v: List[Float64] = List[Float64](),
    dt: Float64 = 0.0,
    element_loads: List[ElementLoadInput] = List[ElementLoadInput](),
    elem_load_offsets: List[Int] = List[Int](),
    elem_load_pool: List[Int] = List[Int](),
    load_scale: Float64 = 1.0,
    update_bearing: Bool = True,
):
    if elem.type_tag == ElementTypeTag.Bearing:
        var response = bearing_response(
            elem,
            nodes,
            ndf,
            u,
            v,
            dt,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[e],
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            True,
            False,
            update_bearing,
            load_scale,
        )
        for i in range(elem.dof_count):
            var row = _elem_dof(elem, i)
            F_int[row] += response[0][i]
            for j in range(elem.dof_count):
                K[row][_elem_dof(elem, j)] += response[1][i * elem.dof_count + j]
        return
    if elem.type_tag == ElementTypeTag.CatenaryCable:
        var response = _catenary_response(
            e,
            elem,
            nodes,
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
        )
        var dofs = _elem_dof_map(elem)
        var force = response.force()
        var tangent = response.tangent()
        for i in range(6):
            F_int[dofs[i]] += force[i]
            for j in range(6):
                K[dofs[i]][dofs[j]] += tangent[i][j]
        return
    if elem.type_tag == ElementTypeTag.SFIMVLEM:
        var dof_map = _elem_dof_map(elem)
        var response = sfi_mvlem_response(
            elem.wall,
            _gather_element_u(dof_map, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_states,
        )
        for i in range(elem.dof_count):
            F_int[dof_map[i]] += response.force[i]
            for j in range(elem.dof_count):
                K[dof_map[i]][dof_map[j]] += response.tangent[i][j]
        return
    if elem.type_tag == ElementTypeTag.SFIMVLEM3D:
        var dofs = _elem_dof_map(elem)
        var response = sfi_mvlem_3d_response(
            elem.wall3d[0],
            elem.wall,
            _gather_element_u(dofs, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_states,
            False,
            True,
            dt > 0.0,
        )
        var count = elem.dof_count
        for i in range(count):
            F_int[dofs[i]] += response.force[i]
            for j in range(count):
                K[dofs[i]][dofs[j]] += response.tangent[i * count + j]
        return
    if elem.type_tag == ElementTypeTag.MVLEM3D:
        var dofs = _elem_dof_map(elem)
        var response = mvlem_3d_response(
            elem.wall3d[0],
            elem.wall,
            _gather_element_u(dofs, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_state_defs,
            uniaxial_defs,
            uniaxial_states,
            False,
            True,
            dt > 0.0,
        )
        for i in range(elem.dof_count):
            F_int[dofs[i]] += response.force[i]
            for j in range(elem.dof_count):
                K[dofs[i]][dofs[j]] += response.tangent[i * elem.dof_count + j]
        return
    if elem.type_tag == ElementTypeTag.MVLEM:
        var dof_map = Array[Int, 6](fill=0)
        var elem_u = Array[Float64, 6](fill=0.0)
        for i in range(6):
            dof_map[i] = _elem_dof(elem, i)
            elem_u[i] = u[dof_map[i]]
        var response = mvlem_response(
            elem.wall,
            Span(unsafe_ptr=Pointer(to=elem_u[0]), length=6),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_state_defs,
            uniaxial_defs,
            uniaxial_states,
        )
        for i in range(6):
            F_int[dof_map[i]] += response.force[i]
            for j in range(6):
                K[dof_map[i]][dof_map[j]] += response.tangent[i][j]
        return
    ref node1 = nodes[elem.node_index_1]
    ref node2 = nodes[elem.node_index_2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var dz = node2.z - node1.z
    var length: Float64
    if ndm == 2:
        length = sqrt(dx * dx + dy * dy)
    else:
        length = sqrt(dx * dx + dy * dy + dz * dz)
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
        True,
    )
    var tgl = _two_node_link_tgl(ndm, ndf, trans)
    var tlb = _two_node_link_tlb(ndm, ndf, elem, length)
    var dof_map = Array[Int, 12](fill=0)
    var ug = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        dof_map[i] = _elem_dof(elem, i)
        ug[i] = u[dof_map[i]]
    var ul = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            ul[i] += tgl[i][j] * ug[j]
    var has_vel = len(v) > 0 and dt > 0.0
    var vl = _LinkVector(fill=0.0)
    if has_vel:
        var vg = _LinkVector(fill=0.0)
        for i in range(elem.dof_count):
            vg[i] = v[dof_map[i]]
        for i in range(elem.dof_count):
            for j in range(elem.dof_count):
                vl[i] += tgl[i][j] * vg[j]
    var offset = elem_uniaxial_offsets[e]
    var count = elem_uniaxial_counts[e]
    var q_basic = _LinkVector(fill=0.0)
    var k_basic = _LinkVector(fill=0.0)
    for m in range(count):
        var ub = 0.0
        for j in range(elem.dof_count):
            ub += tlb[m][j] * ul[j]
        var state_index = elem_uniaxial_state_ids[offset + m]
        var def_index = uniaxial_state_defs[state_index]
        ref mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        if has_vel and uni_mat_needs_trial_rate(mat_def):
            var vb = 0.0
            for j in range(elem.dof_count):
                vb += tlb[m][j] * vl[j]
            uniaxial_set_trial_strain_rate(mat_def, state, ub, vb, dt)
            q_basic[m] = state.sig_t
            k_basic[m] = state.tangent_t
        elif (
            mat_def.mat_type == UniMaterialTypeTag.ViscousDamper
            or mat_def.mat_type == UniMaterialTypeTag.BilinearOilDamper
        ):
            q_basic[m] = state.sig_c
            k_basic[m] = 0.0
        else:
            uniaxial_set_trial_strain(mat_def, state, ub)
            q_basic[m] = state.sig_t
            k_basic[m] = state.tangent_t
    var k_local = _LinkMatrix(fill=_LinkVector(fill=0.0))
    for m in range(count):
        for i in range(elem.dof_count):
            var ti = tlb[m][i]
            if ti == 0.0:
                continue
            for j in range(elem.dof_count):
                var tj = tlb[m][j]
                if tj != 0.0:
                    k_local[i][j] += ti * k_basic[m] * tj
    var p_local = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        for m in range(count):
            p_local[i] += tlb[m][i] * q_basic[m]
    _two_node_link_add_pdelta_forces(ndm, ndf, elem, length, ul, q_basic, p_local)
    _two_node_link_add_pdelta_stiff(ndm, ndf, elem, length, q_basic, k_local)
    var p_global = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            p_global[i] += tgl[j][i] * p_local[j]
    for i in range(elem.dof_count):
        F_int[dof_map[i]] += p_global[i]
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            var kij = 0.0
            for p in range(elem.dof_count):
                if tgl[p][i] == 0.0:
                    continue
                for q in range(elem.dof_count):
                    if tgl[q][j] != 0.0:
                        kij += tgl[p][i] * k_local[p][q] * tgl[q][j]
            K[dof_map[i]][dof_map[j]] += kij


def _assemble_two_node_link_element_native[
    S: ElementMatrixSink
](
    e: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    mut backend: S,
    mut F_int: List[Float64],
    v: List[Float64] = List[Float64](),
    dt: Float64 = 0.0,
    initial_wall_tangent: Bool = False,
    element_loads: List[ElementLoadInput] = List[ElementLoadInput](),
    elem_load_offsets: List[Int] = List[Int](),
    elem_load_pool: List[Int] = List[Int](),
    load_scale: Float64 = 1.0,
    update_bearing: Bool = True,
    initial_tangent: Bool = False,
    reuse_rate_response: Bool = False,
    domain_time: Optional[Float64] = None,
    reuse_sfi3d_trial: Bool = False,
):
    if elem.type_tag == ElementTypeTag.Bearing:
        var response = bearing_response(
            elem,
            nodes,
            ndf,
            u,
            v,
            dt,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[e],
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            backend.accepts_element_matrices(),
            initial_wall_tangent,
            update_bearing,
            domain_time.value() if domain_time else load_scale,
        )
        for i in range(elem.dof_count):
            F_int[_elem_dof(elem, i)] += response[0][i]
        if backend.accepts_element_matrices():
            backend.add_element_matrix_borrowed(
                e,
                elem_free_pool,
                elem_free_offsets[e],
                elem.dof_count,
                Pointer(to=response[1][0]),
                len(response[1]),
            )
        return
    if elem.type_tag == ElementTypeTag.CatenaryCable:
        var response = _catenary_response(
            e,
            elem,
            nodes,
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
        )
        var dofs = _elem_dof_map(elem)
        var force = response.force()
        var tangent = response.tangent()
        for i in range(6):
            F_int[dofs[i]] += force[i]
        backend.add_element_matrix(e, elem_free_pool, elem_free_offsets[e], 6, tangent)
        return
    if elem.type_tag == ElementTypeTag.SFIMVLEM:
        var dof_map = _elem_dof_map(elem)
        var response = sfi_mvlem_response(
            elem.wall,
            _gather_element_u(dof_map, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_states,
            initial_wall_tangent,
        )
        for i in range(elem.dof_count):
            F_int[dof_map[i]] += response.force[i]
        backend.add_element_matrix(
            e,
            elem_free_pool,
            elem_free_offsets[e],
            elem.dof_count,
            response.tangent,
        )
        return
    if elem.type_tag == ElementTypeTag.SFIMVLEM3D:
        var dofs = _elem_dof_map(elem)
        var form_tangent = backend.accepts_element_matrices()
        var response = sfi_mvlem_3d_response(
            elem.wall3d[0],
            elem.wall,
            _gather_element_u(dofs, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_states,
            initial_wall_tangent,
            form_tangent,
            dt > 0.0,
            update_materials=not reuse_sfi3d_trial,
        )
        for i in range(elem.dof_count):
            F_int[dofs[i]] += response.force[i]
        if form_tangent:
            backend.add_element_matrix_borrowed(
                e,
                elem_free_pool,
                elem_free_offsets[e],
                elem.dof_count,
                response.tangent.unsafe_ptr(),
                len(response.tangent),
            )
        return
    if elem.type_tag == ElementTypeTag.MVLEM3D:
        var dofs = _elem_dof_map(elem)
        var form_tangent = backend.accepts_element_matrices()
        var response = mvlem_3d_response(
            elem.wall3d[0],
            elem.wall,
            _gather_element_u(dofs, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_state_defs,
            uniaxial_defs,
            uniaxial_states,
            initial_wall_tangent,
            form_tangent,
            dt > 0.0,
        )
        for i in range(elem.dof_count):
            F_int[dofs[i]] += response.force[i]
        if form_tangent:
            backend.add_element_matrix_borrowed(
                e,
                elem_free_pool,
                elem_free_offsets[e],
                elem.dof_count,
                Pointer(to=response.tangent[0]),
                len(response.tangent),
            )
        return
    if elem.type_tag == ElementTypeTag.MVLEM:
        var dof_map = Array[Int, 6](fill=0)
        var elem_u = Array[Float64, 6](fill=0.0)
        for i in range(6):
            dof_map[i] = _elem_dof(elem, i)
            elem_u[i] = u[dof_map[i]]
        var form_tangent = backend.accepts_element_matrices()
        var response = mvlem_response(
            elem.wall,
            Span(unsafe_ptr=Pointer(to=elem_u[0]), length=6),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_state_defs,
            uniaxial_defs,
            uniaxial_states,
            initial_wall_tangent,
            form_tangent,
        )
        for i in range(6):
            F_int[dof_map[i]] += response.force[i]
        if form_tangent:
            var tangent = Array[Float64, 36](fill=0.0)
            for i in range(6):
                for j in range(6):
                    tangent[i * 6 + j] = response.tangent[i][j]
            backend.add_element_matrix_borrowed(
                e,
                elem_free_pool,
                elem_free_offsets[e],
                6,
                Pointer(to=tangent[0]),
                len(tangent),
            )
        return
    ref node1 = nodes[elem.node_index_1]
    ref node2 = nodes[elem.node_index_2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var dz = node2.z - node1.z
    var length: Float64
    if ndm == 2:
        length = sqrt(dx * dx + dy * dy)
    else:
        length = sqrt(dx * dx + dy * dy + dz * dz)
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
        True,
    )
    var tgl = _two_node_link_tgl(ndm, ndf, trans)
    var tlb = _two_node_link_tlb(ndm, ndf, elem, length)
    var dof_map = Array[Int, 12](fill=0)
    var ug = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        dof_map[i] = _elem_dof(elem, i)
        ug[i] = u[dof_map[i]]
    var ul = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            ul[i] += tgl[i][j] * ug[j]
    var has_vel = len(v) > 0 and dt > 0.0
    var vl = _LinkVector(fill=0.0)
    if has_vel:
        var vg = _LinkVector(fill=0.0)
        for i in range(elem.dof_count):
            vg[i] = v[dof_map[i]]
        for i in range(elem.dof_count):
            for j in range(elem.dof_count):
                vl[i] += tgl[i][j] * vg[j]
    var offset = elem_uniaxial_offsets[e]
    var count = elem_uniaxial_counts[e]
    var q_basic = _LinkVector(fill=0.0)
    var k_basic = _LinkVector(fill=0.0)
    for m in range(count):
        var ub = 0.0
        for j in range(elem.dof_count):
            ub += tlb[m][j] * ul[j]
        var state_index = elem_uniaxial_state_ids[offset + m]
        var def_index = uniaxial_state_defs[state_index]
        ref mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        if reuse_rate_response and uni_mat_needs_trial_rate(mat_def):
            q_basic[m] = state.sig_t
            k_basic[m] = state.tangent_t
        elif has_vel and uni_mat_needs_trial_rate(mat_def):
            var vb = 0.0
            for j in range(elem.dof_count):
                vb += tlb[m][j] * vl[j]
            uniaxial_set_trial_strain_rate(mat_def, state, ub, vb, dt)
            q_basic[m] = state.sig_t
            k_basic[m] = uni_mat_initial_tangent(mat_def) if initial_tangent else state.tangent_t
        elif (
            mat_def.mat_type == UniMaterialTypeTag.ViscousDamper
            or mat_def.mat_type == UniMaterialTypeTag.BilinearOilDamper
        ):
            q_basic[m] = state.sig_c
            k_basic[m] = 0.0
        else:
            uniaxial_set_trial_strain(mat_def, state, ub)
            q_basic[m] = state.sig_t
            k_basic[m] = uni_mat_initial_tangent(mat_def) if initial_tangent else state.tangent_t
    var k_local = _LinkMatrix(fill=_LinkVector(fill=0.0))
    for m in range(count):
        for i in range(elem.dof_count):
            var ti = tlb[m][i]
            if ti == 0.0:
                continue
            for j in range(elem.dof_count):
                var tj = tlb[m][j]
                if tj != 0.0:
                    k_local[i][j] += ti * k_basic[m] * tj
    var p_local = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        for m in range(count):
            p_local[i] += tlb[m][i] * q_basic[m]
    _two_node_link_add_pdelta_forces(ndm, ndf, elem, length, ul, q_basic, p_local)
    if not initial_tangent:
        _two_node_link_add_pdelta_stiff(ndm, ndf, elem, length, q_basic, k_local)
    var p_global = _LinkVector(fill=0.0)
    var assemble_tangent = backend.accepts_element_matrices()
    var k_global = _LinkFlatMatrix(fill=0.0)
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            p_global[i] += tgl[j][i] * p_local[j]
            if not assemble_tangent:
                continue
            var kij = 0.0
            for p in range(elem.dof_count):
                if tgl[p][i] == 0.0:
                    continue
                for q in range(elem.dof_count):
                    if tgl[q][j] != 0.0:
                        kij += tgl[p][i] * k_local[p][q] * tgl[q][j]
            k_global[i * elem.dof_count + j] = kij
    for i in range(elem.dof_count):
        F_int[dof_map[i]] += p_global[i]
    if assemble_tangent:
        backend.add_element_matrix_borrowed(
            e,
            elem_free_pool,
            elem_free_offsets[e],
            elem.dof_count,
            Pointer(to=k_global[0]),
            len(k_global),
        )
