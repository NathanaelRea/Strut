from materials.uniaxial.core import has_asd_concrete_1d
from materials.uniaxial.core import uni_mat_needs_trial_rate
from elements.updated_lagrangian_beam import GnlVector, gnl_response, gnl_global_force
from elements.py_macro2d import py_macro_axis, py_macro_update
from elements.component_beam import (
    ComponentBasic,
    ComponentRow,
    ComponentKinematics,
    component_kinematics,
    component_corot_offset_tangent,
    component_update,
)
from elements.beam_loads import beam2d_basic_fixed_end_and_reactions
from elements.sfi_mvlem_3d import sfi_mvlem_3d_response
from elements.mvlem_3d import mvlem_3d_response
from solver.assembly.stiffness_internal_bearings import bearing_response
from elements.coupled_zero_length import evaluate_coupled_zero_length
from std.collections import List
from std.math import cos, inf, pi, sin, sqrt
from solver.assembly.n4_biaxial_trial import n4_biaxial_response
from std.os import abort

from elements import link_orientation_matrix
from elements.link import LinkOrientation
from elements.catenary_cable import CableResponse, CableVector, catenary_cable_response
from elements.sfi_mvlem import sfi_mvlem_response, sfi_mvlem_2d_force, sfi_mvlem_2d_form_tangent
from elements.mvlem import mvlem_response
from tag_types import ElementTypeTag, GeomTransfTag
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


comptime SpringAxis = Array[Float64, 3]


@fieldwise_init
struct MultipleSpringResponse(Movable):
    var global_force: List[Float64]
    var local_force: List[Float64]
    var basic_force: List[Float64]
    var local_displacement: List[Float64]
    var basic_deformation: List[Float64]
    var tangent: List[Float64]


def _spring_bessel(x: Float64) -> Tuple[Float64, Float64]:
    var factor = x * x / 4.0
    var term0 = 1.0
    var term1 = x / 2.0
    var i0 = term0
    var i1 = term1
    for order in range(1, 1024):
        var n = Float64(order)
        term0 *= factor / (n * n)
        term1 *= factor / (n * (n + 1.0))
        i0 += term0
        i1 += term1
        if term0 <= 2.22e-16 * i0 and term1 <= 2.22e-16 * i1:
            break
    return (i0, i1)


def _shear_spring_weights(count: Int) -> List[SpringAxis]:
    var weights = List[SpringAxis](capacity=count)
    for i in range(count):
        var angle = Float64(pi) * Float64(i) / Float64(count)
        weights.append([1.0, cos(angle), sin(angle)])
    return weights^


def _normal_spring_weights(
    count: Int, diameter: Float64, distribution_lambda: Float64
) -> List[SpringAxis]:
    # Represent each circular sector by its area and its centroid in the section plane.
    var weights = List[SpringAxis](capacity=count * count)
    var area = Float64(pi) * diameter * diameter / (4.0 * Float64(count * count))
    var parity = count % 2
    var bessel = _spring_bessel(distribution_lambda) if distribution_lambda > 0.0 else (1.0, 0.0)
    var normalization = (
        1.0 - 2.0 * bessel[1] / (distribution_lambda * bessel[0]) if distribution_lambda
        > 0.0 else 1.0
    )
    for ring in range(1, (count + parity) // 2 + 1):
        var sectors = 4 * (2 * ring - 1 - parity)
        var half_angle = Float64(pi) / Float64(sectors) if sectors > 0 else 0.0
        var radius = 0.0
        if sectors > 0:
            var inner = Float64(2 * ring - 2 - parity) * diameter / Float64(2 * count)
            var outer = Float64(2 * ring - parity) * diameter / Float64(2 * count)
            radius = (
                2.0
                / 3.0
                * sin(half_angle)
                / half_angle
                * (inner * inner + inner * outer + outer * outer)
                / (inner + outer)
            )
        var normalized_radius = 2.0 * radius / diameter
        var distribution = 1.0
        if distribution_lambda == 0.0:
            distribution = 2.0 * (1.0 - normalized_radius * normalized_radius)
        elif distribution_lambda > 0.0:
            distribution = (
                1.0 - _spring_bessel(distribution_lambda * normalized_radius)[0] / bessel[0]
            ) / normalization
        for sector in range(max(1, sectors)):
            var angle = Float64(2 * sector + 1) * half_angle
            weights.append([area * distribution, radius * sin(angle), radius * cos(angle)])
    return weights^


def _shear_spring_scale(
    material: UniMaterialDef, reference: Float64, weights: List[SpringAxis]
) -> Tuple[Float64, Float64]:
    # The reference material is a separate copy which is evaluated but never committed.
    var state = UniMaterialState(material)
    uniaxial_set_trial_strain(material, state, reference)
    var reference_force = state.sig_t
    var reference_tangent = state.tangent_t
    var force = 0.0
    var tangent = 0.0
    for axis in weights:
        var cosine = axis[1]
        uniaxial_set_trial_strain(material, state, reference * cosine)
        force += state.sig_t * cosine
        tangent += state.tangent_t * cosine * cosine
    return (reference_force / force, reference_tangent / tangent)


def multiple_spring_response(
    elem: ElementInput,
    nodes: List[NodeInput],
    u: List[Float64],
    v: List[Float64],
    dt: Float64,
    materials: List[UniMaterialDef],
    state_defs: List[Int],
    mut states: List[UniMaterialState],
    state_ids: List[Int],
    offset: Int,
    initial_tangent: Bool = False,
    form_tangent: Bool = False,
    update_materials: Bool = True,
) -> MultipleSpringResponse:
    var geometry = _matrix_link_geometry(elem, nodes, 3, 6)
    ref tgl = geometry[1]
    ref tlb = geometry[2]
    var ul = _matrix_link_local(elem, tgl, u)
    var ub = _matrix_link_relative(elem, tlb, ul)
    var vb = _matrix_link_relative(elem, tlb, _matrix_link_local(elem, tgl, v))
    var normal = elem.type == "multipleNormalSpring"
    var weights = _normal_spring_weights(
        elem.spring_count, elem.spring_diameter, elem.spring_lambda
    ) if normal else _shear_spring_weights(elem.spring_count)
    var active = [0, 4, 5] if normal else [0, 1, 2]
    var scale = 1.0 / geometry[3] if normal else 1.0
    # OpenSeesPy constructs the initial normal-spring stiffness before assigning the height.
    var tangent_scale = inf[DType.float64]() if normal and initial_tangent else scale
    var q = _LinkVector(fill=0.0)
    var k = List[Float64]()
    if form_tangent:
        k.resize(36, 0.0)
    for i in range(len(weights)):
        ref weight = weights[i]
        var axis: SpringAxis = [1.0 if normal else 0.0, weight[1], weight[2]]
        var strain = 0.0
        var rate = 0.0
        for j in range(3):
            strain += axis[j] * ub[active[j]]
            rate += axis[j] * vb[active[j]]
        var state_index = state_ids[offset + i]
        ref material = materials[state_defs[state_index]]
        ref state = states[state_index]
        if update_materials:
            if len(v) != 0 and uni_mat_needs_trial_rate(material):
                uniaxial_set_trial_strain_rate(material, state, strain * scale, rate * scale, dt)
            else:
                uniaxial_set_trial_strain(material, state, strain * scale)
        var force = weight[0] * state.sig_t
        var tangent = (
            weight[0]
            * tangent_scale
            * (uni_mat_initial_tangent(material) if initial_tangent else state.tangent_t)
        )
        for j in range(3):
            q[active[j]] += axis[j] * force
            if form_tangent:
                for l in range(3):
                    k[6 * active[j] + active[l]] += axis[j] * tangent * axis[l]
    if not normal and elem.spring_limit > 0.0:
        var reference = max(elem.spring_limit, sqrt(ub[1] * ub[1] + ub[2] * ub[2]))
        ref material = materials[state_defs[state_ids[offset]]]
        var scale = _shear_spring_scale(material, reference, weights)
        q[1] *= scale[0]
        q[2] *= scale[0]
        if form_tangent:
            var tangent_scale = scale[1]
            if initial_tangent:
                tangent_scale = _shear_spring_scale(material, elem.spring_limit, weights)[1]
            for i in range(len(k)):
                k[i] *= tangent_scale

    var local = _LinkVector(fill=0.0)
    var global_force = List[Float64](capacity=12)
    var local_force = List[Float64](capacity=12)
    var basic_force = List[Float64](capacity=6)
    var local_displacement = List[Float64](capacity=12)
    var basic_deformation = List[Float64](capacity=6)
    for i in range(6):
        basic_force.append(q[i])
        basic_deformation.append(ub[i])
    for i in range(12):
        for j in range(6):
            local[i] += tlb[j][i] * q[j]
        local_force.append(local[i])
        local_displacement.append(ul[i])
    for i in range(12):
        var force = 0.0
        for j in range(12):
            force += tgl[j][i] * local[j]
        global_force.append(force)
    var tangent = link_global_matrix(elem, 6, 3, tgl, tlb, k) if form_tangent else List[Float64]()
    return MultipleSpringResponse(
        global_force^, local_force^, basic_force^, local_displacement^, basic_deformation^, tangent^
    )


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


def _zero_length_relative_dofs(elem: ElementInput, values: List[Float64]) -> _LinkVector:
    var relative = _LinkVector(fill=0.0)
    if len(values) != 0:
        var half = elem.dof_count // 2
        for i in range(half):
            relative[i] = values[_elem_dof(elem, half + i)] - values[_elem_dof(elem, i)]
    return relative^


def _zero_length_projection(row: _LinkVector, relative: _LinkVector, ndf: Int) -> Float64:
    # ZeroLength updates the material from the relative nodal motion before
    # projecting it onto the oriented spring axis.
    var result = 0.0
    for i in range(ndf):
        result += -relative[i] * row[i]
    return result


def _two_node_link_tgl(ndm: Int, ndf: Int, trans: LinkOrientation) -> _LinkMatrix:
    var tgl = _LinkMatrix(fill=_LinkVector(fill=0.0))
    if ndm == 1 and ndf == 1:
        tgl[0][0] = trans[0][0]
        tgl[1][1] = trans[0][0]
        return tgl^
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
        if len(elem.link_matrix) != 0:
            continue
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


def link_global_matrix(
    elem: ElementInput,
    ndf: Int,
    ndm: Int,
    tgl: _LinkMatrix,
    tlb: _LinkMatrix,
    basic: List[Float64],
) -> List[Float64]:
    var rows = _LinkMatrix(fill=_LinkVector(fill=0.0))
    var n = elem.dof_count
    var count = elem.dir_count
    for a in range(count):
        for j in range(n):
            for i in range(n):
                rows[a][j] += tlb[a][i] * tgl[i][j]
    var result: List[Float64] = []
    result.resize(n * n, 0.0)
    for a in range(count):
        for b in range(count):
            for i in range(n):
                for j in range(n):
                    result[i * n + j] += rows[a][i] * basic[a * count + b] * rows[b][j]
    return result^


def _matrix_link_geometry(
    elem: ElementInput,
    nodes: List[NodeInput],
    ndm: Int,
    ndf: Int,
) -> Tuple[LinkOrientation, _LinkMatrix, _LinkMatrix, Float64]:
    ref a = nodes[elem.node_index_1]
    ref b = nodes[elem.node_index_2]
    var dx = b.x - a.x
    var dy = b.y - a.y
    var dz = b.z - a.z
    var length = sqrt(dx * dx + dy * dy + dz * dz)
    var use_y = elem.has_orient_y or (length > 0.0 and (ndm > 1 or elem.has_orient_x))
    var yx = elem.orient_y_1 if elem.has_orient_y else -dy
    var yy = elem.orient_y_2 if elem.has_orient_y else dx
    var yz = elem.orient_y_3 if elem.has_orient_y else 0.0
    var trans = link_orientation_matrix(
        ndm,
        a.x,
        a.y,
        a.z,
        b.x,
        b.y,
        b.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        use_y,
        yx,
        yy,
        yz,
        True,
    )
    var tgl = _two_node_link_tgl(ndm, ndf, trans)
    return (trans^, tgl^, _two_node_link_tlb(ndm, ndf, elem, length), length)


def _matrix_link_local(elem: ElementInput, tgl: _LinkMatrix, value: List[Float64]) -> _LinkVector:
    var local = _LinkVector(fill=0.0)
    if len(value) != 0:
        for i in range(elem.dof_count):
            for j in range(elem.dof_count):
                local[i] += tgl[i][j] * value[_elem_dof(elem, j)]
    return local^


def _matrix_link_relative(elem: ElementInput, tlb: _LinkMatrix, local: _LinkVector) -> _LinkVector:
    var basic = _LinkVector(fill=0.0)
    for i in range(elem.dir_count):
        for j in range(elem.dof_count):
            basic[i] += tlb[i][j] * local[j]
    return basic^


def _matrix_link_force(
    elem: ElementInput, basic: _LinkVector, matrix: List[Float64]
) -> _LinkVector:
    var force = _LinkVector(fill=0.0)
    if len(matrix) != 0:
        for i in range(elem.dir_count):
            for j in range(elem.dir_count):
                force[i] += matrix[i * elem.dir_count + j] * basic[j]
    return force^


def matrix_link_rate_pdelta(
    elem: ElementInput,
    nodes: List[NodeInput],
    ndm: Int,
    ndf: Int,
    u: List[Float64],
    v: List[Float64],
    a: List[Float64],
    mut force: List[Float64],
):
    var geometry = _matrix_link_geometry(elem, nodes, ndm, ndf)
    ref tgl = geometry[1]
    ref tlb = geometry[2]
    var ul = _matrix_link_local(elem, tgl, u)
    var q = _matrix_link_force(
        elem,
        _matrix_link_relative(elem, tlb, _matrix_link_local(elem, tgl, v)),
        elem.link_damping,
    )
    if elem.type == "inerter":
        var inertia = _matrix_link_force(
            elem,
            _matrix_link_relative(elem, tlb, _matrix_link_local(elem, tgl, a)),
            elem.link_matrix,
        )
        for i in range(elem.dir_count):
            q[i] += inertia[i]
    var local = _LinkVector(fill=0.0)
    _two_node_link_add_pdelta_forces(ndm, ndf, elem, geometry[3], ul, q, local)
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            force[_elem_dof(elem, i)] += tgl[j][i] * local[j]


def matrix_link_inerter_pdelta_tangent(
    elem: ElementInput,
    nodes: List[NodeInput],
    ndm: Int,
    ndf: Int,
    value: List[Float64],
    basic_matrix: List[Float64],
) -> List[Float64]:
    var geometry = _matrix_link_geometry(elem, nodes, ndm, ndf)
    ref tgl = geometry[1]
    var q = _matrix_link_force(
        elem,
        _matrix_link_relative(elem, geometry[2], _matrix_link_local(elem, tgl, value)),
        basic_matrix,
    )
    var local = _LinkMatrix(fill=_LinkVector(fill=0.0))
    _two_node_link_add_pdelta_stiff(ndm, ndf, elem, geometry[3], q, local)
    var tangent: List[Float64] = []
    var n = elem.dof_count
    tangent.resize(n * n, 0.0)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if tgl[k][i] != 0.0:
                    for m in range(n):
                        tangent[i * n + j] += tgl[k][i] * local[k][m] * tgl[m][j]
    return tangent^


def matrix_link_response(
    elem: ElementInput,
    nodes: List[NodeInput],
    ndm: Int,
    response: String,
    u: List[Float64],
    v: List[Float64],
    a: List[Float64],
) -> List[Float64]:
    var ndf = elem.dof_count // 2
    var geometry = _matrix_link_geometry(elem, nodes, ndm, ndf)
    ref tgl = geometry[1]
    ref tlb = geometry[2]
    var ul = _matrix_link_local(elem, tgl, u)
    var ub = _matrix_link_relative(elem, tlb, ul)
    var acceleration = _matrix_link_relative(elem, tlb, _matrix_link_local(elem, tgl, a))
    var q = _matrix_link_force(
        elem, acceleration, elem.link_matrix
    ) if elem.type == "inerter" else _matrix_link_force(elem, ub, elem.link_matrix)
    var values: List[Float64] = []
    if response in [
        "basicForce",
        "basicDeformation",
        "basicVelocity",
        "basicAcceleration",
        "accelANDforce",
        "defoANDforce",
    ]:
        var first = q.copy()
        if response in ["basicDeformation", "defoANDforce"]:
            first = ub^
        elif response == "basicVelocity":
            first = _matrix_link_relative(elem, tlb, _matrix_link_local(elem, tgl, v))
        elif response in ["basicAcceleration", "accelANDforce"]:
            first = acceleration^
        for i in range(elem.dir_count):
            values.append(first[i])
        if response in ["accelANDforce", "defoANDforce"]:
            for i in range(elem.dir_count):
                values.append(q[i])
        return values^
    if response in ["xaxis", "yaxis", "zaxis"]:
        var axis = 0 if response == "xaxis" else 1 if response == "yaxis" else 2
        for j in range(3):
            values.append(geometry[0][axis][j])
        return values^
    if response == "localDisplacement":
        for i in range(elem.dof_count):
            if not elem.link_reduced_1d or i % ndf == 0:
                values.append(ul[i])
        return values^
    var local = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        for j in range(elem.dir_count):
            local[i] += tlb[j][i] * q[j]
    _two_node_link_add_pdelta_forces(ndm, ndf, elem, geometry[3], ul, q, local)
    for i in range(elem.dof_count):
        if elem.link_reduced_1d and i % ndf != 0:
            continue
        if response == "localForce":
            values.append(local[i])
        else:
            var value = 0.0
            for j in range(elem.dof_count):
                value += tgl[j][i] * local[j]
            values.append(value)
    return values^


def matrix_link_inertance(
    elem: ElementInput, nodes: List[NodeInput], ndf: Int, ndm: Int
) -> List[Float64]:
    var geometry = _matrix_link_geometry(elem, nodes, ndm, ndf)
    return link_global_matrix(elem, ndf, ndm, geometry[1], geometry[2], elem.link_matrix)


def _matrix_link_basic_stiffness(
    elem: ElementInput,
    tlb: _LinkMatrix,
    ul: _LinkVector,
    mut q_basic: _LinkVector,
    mut k_local: _LinkMatrix,
):
    if elem.type != "linearElasticSpring":
        return
    var count = elem.dir_count
    var n = elem.dof_count
    for a in range(count):
        for b in range(count):
            var value = elem.link_matrix[a * count + b]
            for j in range(n):
                var right = value * tlb[b][j]
                q_basic[a] += right * ul[j]
                for i in range(n):
                    k_local[i][j] += tlb[a][i] * right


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


def _evaluate_vertical_gate(
    elem: ElementInput,
    u: List[Float64],
    mut local_u: _LinkVector,
    mut state: UniMaterialState,
) -> Bool:
    var gate, tolerance = elem.vertical_gate.value()
    var gap = local_u[4] - u[gate]
    ref history = state.gate_gap.value()
    history[0] = gap
    var active = gap < tolerance
    if active and history[1] > tolerance:
        # The source clears the horizontal trial displacement at reclosure.
        local_u[3] = 0.0
    return active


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
    var relative = _zero_length_relative_dofs(elem, u)
    var dof_map = Array[Int, 12](fill=0)
    for i in range(elem.dof_count):
        dof_map[i] = _elem_dof(elem, i)
    var offset = elem_uniaxial_offsets[e]
    var count = elem_uniaxial_counts[e]
    var gate_active = True
    if elem.vertical_gate:
        var ug = _LinkVector(fill=0.0)
        for i in range(elem.dof_count):
            ug[i] = u[dof_map[i]]
        gate_active = _evaluate_vertical_gate(
            elem,
            u,
            ug,
            uniaxial_states[elem_uniaxial_state_ids[offset]],
        )
    for m in range(count):
        var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
        var strain = _zero_length_projection(row, relative, ndf)
        var state_index = elem_uniaxial_state_ids[offset + m]
        var def_index = uniaxial_state_defs[state_index]
        ref mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        uniaxial_set_trial_strain(mat_def, state, strain)
        if not gate_active:
            continue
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
    reuse_asd_response: Bool = False,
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
    var relative = _zero_length_relative_dofs(elem, u)
    var dof_map = Array[Int, 12](fill=0)
    for i in range(elem.dof_count):
        dof_map[i] = _elem_dof(elem, i)
    var offset = elem_uniaxial_offsets[e]
    var count = elem_uniaxial_counts[e]
    var gate_active = True
    if elem.vertical_gate and not initial_tangent:
        var ug = _LinkVector(fill=0.0)
        for i in range(elem.dof_count):
            ug[i] = u[dof_map[i]]
        gate_active = _evaluate_vertical_gate(
            elem,
            u,
            ug,
            uniaxial_states[elem_uniaxial_state_ids[offset]],
        )
    var relative_velocity = _zero_length_relative_dofs(elem, v)
    var assemble_tangent = backend.accepts_element_matrices()
    var k_global = _LinkFlatMatrix(fill=0.0)
    for m in range(count):
        var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
        var strain = _zero_length_projection(row, relative, ndf)
        var state_index = elem_uniaxial_state_ids[offset + m]
        var def_index = uniaxial_state_defs[state_index]
        ref mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        if uni_mat_needs_trial_rate(mat_def):
            if not reuse_rate_response and not (reuse_asd_response and has_asd_concrete_1d(state)):
                var rate = _zero_length_projection(row, relative_velocity, ndf)
                var trial_dt = (
                    material_domain_step.value() if material_domain_step
                    and (
                        mat_def.mat_type == UniMaterialTypeTag.PySimple3
                        or has_asd_concrete_1d(state)
                    ) else dt
                )
                uniaxial_set_trial_strain_rate(mat_def, state, strain, rate, trial_dt)
        else:
            uniaxial_set_trial_strain(mat_def, state, strain)
        if not gate_active:
            continue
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


def component_element_kinematics(
    elem: ElementInput, nodes: List[NodeInput], u: List[Float64], initial: Bool = False
) -> ComponentKinematics:
    ref first = nodes[elem.node_index_1]
    ref last = nodes[elem.node_index_2]
    var offsets = elem.component_offsets
    var row = ComponentRow(fill=0.0)
    for i in range(6):
        row[i] = u[_elem_dof(elem, i)]
    return component_kinematics(
        last.x - first.x + offsets[2] - offsets[0],
        last.y - first.y + offsets[3] - offsets[1],
        row,
        offsets,
        elem.geom_tag == GeomTransfTag.Corotational,
        initial,
    )


def updated_lagrangian_beam_response(
    elem: ElementInput,
    nodes: List[NodeInput],
    u: List[Float64],
    mut state: UniMaterialState,
    initial: Bool,
    form_tangent: Bool,
) -> Tuple[List[Float64], List[Float64]]:
    ref first = nodes[elem.node_index_1]
    ref last = nodes[elem.node_index_2]
    var displacement = GnlVector(fill=0.0)
    for i in range(6):
        displacement[i] = u[_elem_dof(elem, i)]
    var ea, ei, linear = elem.gnl_beam.value()
    return gnl_response(
        ea,
        ei,
        last.x - first.x,
        last.y - first.y,
        linear,
        displacement,
        state.gnl_beam,
        initial,
        form_tangent,
    )


def updated_lagrangian_beam_force(
    elem: ElementInput,
    nodes: List[NodeInput],
    u: List[Float64],
    state: UniMaterialState,
) -> List[Float64]:
    ref first = nodes[elem.node_index_1]
    ref last = nodes[elem.node_index_2]
    var dx = last.x - first.x
    var dy = last.y - first.y
    if not elem.gnl_beam.value()[2]:
        dx += u[_elem_dof(elem, 3)] - u[_elem_dof(elem, 0)]
        dy += u[_elem_dof(elem, 4)] - u[_elem_dof(elem, 1)]
    return gnl_global_force(state.gnl_beam[2], dx, dy)


def component_response(
    e: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    u: List[Float64],
    definitions: List[UniMaterialDef],
    definition_ids: List[Int],
    mut states: List[UniMaterialState],
    state_ids: List[Int],
    offset: Int,
    loads: List[ElementLoadInput],
    load_offsets: List[Int],
    load_pool: List[Int],
    load_scale: Float64,
    initial: Bool,
) -> Tuple[List[Float64], List[Float64]]:
    var axes = component_element_kinematics(elem, nodes, u)
    var length = axes.length
    var basic = axes.basic
    var ea, ei = elem.component_stiffness.value()
    ea /= length
    ei /= length
    var loads0 = beam2d_basic_fixed_end_and_reactions(
        loads, load_offsets, load_pool, e, load_scale, length
    )
    var id1 = state_ids[offset]
    var id2 = state_ids[offset + 1]
    var data = component_update(
        basic,
        ea,
        2.0 * ei,
        ComponentBasic(loads0[0], loads0[1], loads0[2], 0.0),
        definitions[definition_ids[id1]],
        definitions[definition_ids[id2]],
        states,
        id1,
        id2,
        initial,
    )
    var pdelta = elem.geom_tag == GeomTransfTag.PDelta
    var corot = elem.geom_tag == GeomTransfTag.Corotational
    var force = axes.global_force(
        data.force,
        ComponentBasic(loads0[3], loads0[4], loads0[5], 0.0),
        elem.component_offsets,
        pdelta,
    )
    var tangent_axes = axes.copy()
    if corot and initial:
        tangent_axes = component_element_kinematics(elem, nodes, u, True)
    var offsets = elem.component_offsets
    var has_corot_offsets = corot and abs(offsets).reduce_add() > 0.0
    if has_corot_offsets:
        # OpenSees applies rigid offsets after forming its global tangent.
        for row in range(3):
            tangent_axes.projection[row][2] += (
                offsets[1] * tangent_axes.projection[row][0]
                - offsets[0] * tangent_axes.projection[row][1]
            )
            tangent_axes.projection[row][5] += (
                offsets[3] * tangent_axes.projection[row][3]
                - offsets[2] * tangent_axes.projection[row][4]
            )
        tangent_axes.transverse[2] = 0.0
        tangent_axes.transverse[5] = 0.0
    ref projection = tangent_axes.projection
    var matrix: List[Float64] = []
    var tangent = data.basic_tangent
    for row in range(6):
        for col in range(6):
            var geometric = (
                tangent_axes.geometric(data.force, row, col, corot) if (pdelta or corot)
                and not initial else 0.0
            )
            matrix.append(
                ea * projection[0][row] * projection[0][col]
                + tangent[0] * projection[1][row] * projection[1][col]
                + tangent[1] * projection[2][row] * projection[2][col]
                + tangent[2]
                * (
                    projection[1][row] * projection[2][col]
                    + projection[2][row] * projection[1][col]
                )
                + geometric
            )
    if has_corot_offsets:
        component_corot_offset_tangent(matrix, offsets)
    return (force^, matrix^)


def _py_macro_response(
    elem: ElementInput,
    nodes: List[NodeInput],
    u: List[Float64],
    mut state: UniMaterialState,
    domain_time: Optional[Float64],
    initial_tangent: Bool = False,
    reuse_trial: Bool = False,
) -> Tuple[SIMD[DType.float64, 4], Float64]:
    ref first = nodes[elem.node_index_1]
    ref second = nodes[elem.node_index_2]
    var direction = py_macro_axis(second.x - first.x, second.y - first.y)
    ref history = state.py_macro[0]
    ref parameters = elem.py_macro.value()
    if not reuse_trial:
        var displacement = 0.0
        for i in range(2):
            displacement -= (u[_elem_dof(elem, i + 2)] - u[_elem_dof(elem, i)]) * direction[i]
        var time = domain_time.value() if domain_time else history.committed.time
        history.trial = py_macro_update(
            parameters, history.committed, displacement, u[_elem_dof(elem, 1)], time
        )
    var tangent = parameters.stiffness if initial_tangent else history.trial.tangent
    return (direction, tangent)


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
    if elem.masonry_panel:
        var dofs = _elem_dof_map(elem)
        var response = elem.masonry_panel.value().evaluate(
            _gather_element_u(dofs, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            True,
            False,
        )
        for i in range(elem.dof_count):
            F_int[dofs[i]] += response[0][i]
            for j in range(elem.dof_count):
                K[dofs[i]][dofs[j]] += response[1][elem.dof_count * i + j]
        return
    if elem.lehigh_joint:
        var dofs = _elem_dof_map(elem)
        var response = elem.lehigh_joint.value().evaluate(
            _gather_element_u(dofs, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            True,
            False,
        )
        for i in range(12):
            F_int[dofs[i]] += response[0][i]
            for j in range(12):
                K[dofs[i]][dofs[j]] += response[1][i * 12 + j]
        return
    if elem.gnl_beam:
        var dofs = _elem_dof_map(elem)
        var response = updated_lagrangian_beam_response(
            elem,
            nodes,
            u,
            uniaxial_states[elem_uniaxial_state_ids[elem_uniaxial_offsets[e]]],
            False,
            True,
        )
        for i in range(6):
            F_int[dofs[i]] += response[0][i]
            for j in range(6):
                K[dofs[i]][dofs[j]] += response[1][i * 6 + j]
        return
    if elem.component_stiffness:
        var result = component_response(
            e,
            elem,
            nodes,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[e],
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            False,
        )
        for i in range(6):
            var row = _elem_dof(elem, i)
            F_int[row] += result[0][i]
            for j in range(6):
                K[row][_elem_dof(elem, j)] += result[1][i * 6 + j]
        return
    if elem.py_macro:
        ref state = uniaxial_states[elem_uniaxial_state_ids[elem_uniaxial_offsets[e]]]
        var direction, tangent = _py_macro_response(elem, nodes, u, state, None)
        for i in range(4):
            var row = _elem_dof(elem, i)
            F_int[row] += direction[i] * state.py_macro[0].trial.force
            for j in range(4):
                K[row][_elem_dof(elem, j)] += tangent * direction[i] * direction[j]
        return
    if len(elem.n4_biaxial) != 0:
        var response = n4_biaxial_response(
            elem,
            u,
            v,
            dt,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[e],
            True,
        )
        for i in range(elem.dof_count):
            var row = _elem_dof(elem, i)
            F_int[row] += response[0][i]
            for j in range(elem.dof_count):
                K[row][_elem_dof(elem, j)] += response[1][i * elem.dof_count + j]
        return
    if elem.spring_count > 0:
        var response = multiple_spring_response(
            elem,
            nodes,
            u,
            v,
            dt,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[e],
            form_tangent=True,
        )
        for i in range(12):
            var row = _elem_dof(elem, i)
            F_int[row] += response.global_force[i]
            for j in range(12):
                K[row][_elem_dof(elem, j)] += response.tangent[12 * i + j]
        return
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
            closed_form=elem.type == "E_SFI",
            use_horizontal_ratio=False,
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
    if len(elem.link_matrix) != 0:
        var geometry = _matrix_link_geometry(elem, nodes, ndm, ndf)
        tgl = geometry[1].copy()
        tlb = geometry[2].copy()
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
    if len(elem.link_matrix) != 0:
        _matrix_link_basic_stiffness(elem, tlb, ul, q_basic, k_local)
        count = elem.dir_count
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
    mut newmark_force: List[Float64],
    mut sfi_mvlem_tangents: Dict[Int, List[List[Float64]]],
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
    preserve_sfi_mvlem_tangent: Bool = False,
    reuse_sfi_mvlem_trial: Bool = False,
):
    if elem.masonry_panel:
        var dofs = _elem_dof_map(elem)
        var form_tangent = backend.accepts_element_matrices()
        var response = elem.masonry_panel.value().evaluate(
            _gather_element_u(dofs, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            form_tangent,
            initial_tangent,
        )
        for i in range(elem.dof_count):
            F_int[dofs[i]] += response[0][i]
        if form_tangent:
            backend.add_element_matrix_flat(
                e, elem_free_pool, elem_free_offsets[e], elem.dof_count, response[1]
            )
        return
    if elem.lehigh_joint:
        var dofs = _elem_dof_map(elem)
        var form_tangent = backend.accepts_element_matrices()
        var response = elem.lehigh_joint.value().evaluate(
            _gather_element_u(dofs, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            form_tangent,
            initial_tangent,
        )
        for i in range(12):
            F_int[dofs[i]] += response[0][i]
        if form_tangent:
            backend.add_element_matrix_flat(
                e, elem_free_pool, elem_free_offsets[e], 12, response[1]
            )
        return
    if elem.gnl_beam:
        var dofs = _elem_dof_map(elem)
        var form_tangent = backend.accepts_element_matrices()
        var response = updated_lagrangian_beam_response(
            elem,
            nodes,
            u,
            uniaxial_states[elem_uniaxial_state_ids[elem_uniaxial_offsets[e]]],
            initial_tangent,
            form_tangent,
        )
        for i in range(6):
            F_int[dofs[i]] += response[0][i]
        if form_tangent:
            backend.add_element_matrix_flat(e, elem_free_pool, elem_free_offsets[e], 6, response[1])
        return
    if elem.component_stiffness:
        var result = component_response(
            e,
            elem,
            nodes,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[e],
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            initial_tangent,
        )
        for i in range(6):
            F_int[_elem_dof(elem, i)] += result[0][i]
        if backend.accepts_element_matrices():
            backend.add_element_matrix_flat(e, elem_free_pool, elem_free_offsets[e], 6, result[1])
        return
    if elem.py_macro:
        ref state = uniaxial_states[elem_uniaxial_state_ids[elem_uniaxial_offsets[e]]]
        var direction, tangent = _py_macro_response(
            elem, nodes, u, state, domain_time, initial_tangent, reuse_rate_response
        )
        var matrix: List[Float64] = []
        var form_tangent = backend.accepts_element_matrices()
        for i in range(4):
            F_int[_elem_dof(elem, i)] += direction[i] * state.py_macro[0].trial.force
            if form_tangent:
                for j in range(4):
                    matrix.append(tangent * direction[i] * direction[j])
        if form_tangent:
            backend.add_element_matrix_flat(e, elem_free_pool, elem_free_offsets[e], 4, matrix)
        return
    if len(elem.n4_biaxial) != 0:
        var form_tangent = backend.accepts_element_matrices()
        var response = n4_biaxial_response(
            elem,
            u,
            v,
            dt,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[e],
            form_tangent,
            initial_tangent,
        )
        for i in range(elem.dof_count):
            F_int[_elem_dof(elem, i)] += response[0][i]
        if form_tangent:
            backend.add_element_matrix_flat(
                e, elem_free_pool, elem_free_offsets[e], elem.dof_count, response[1]
            )
        return
    if elem.spring_count > 0:
        var response = multiple_spring_response(
            elem,
            nodes,
            u,
            v,
            dt,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[e],
            initial_tangent,
            backend.accepts_element_matrices(),
        )
        for i in range(12):
            F_int[_elem_dof(elem, i)] += response.global_force[i]
        if backend.accepts_element_matrices():
            backend.add_element_matrix_flat(
                e, elem_free_pool, elem_free_offsets[e], 12, response.tangent
            )
        return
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
    if elem.type == "SFI_MVLEM":
        var dof_map = _elem_dof_map(elem)
        var force = sfi_mvlem_2d_force(
            elem.wall,
            _gather_element_u(dof_map, u),
            elem_uniaxial_offsets[e],
            elem_uniaxial_state_ids,
            uniaxial_states,
            not (reuse_sfi3d_trial or reuse_sfi_mvlem_trial),
        )
        for i in range(elem.dof_count):
            F_int[dof_map[i]] += force[i]
        if backend.accepts_element_matrices():
            if preserve_sfi_mvlem_tangent:
                var tangent = List[List[Float64]]()
                sfi_mvlem_2d_form_tangent(
                    elem.wall,
                    elem_uniaxial_offsets[e],
                    elem_uniaxial_state_ids,
                    uniaxial_states,
                    initial_wall_tangent,
                    tangent,
                    update_trial_tangent=False,
                )
                backend.add_element_matrix(
                    e, elem_free_pool, elem_free_offsets[e], elem.dof_count, tangent
                )
            else:
                if e not in sfi_mvlem_tangents:
                    sfi_mvlem_tangents[e] = List[List[Float64]]()
                try:
                    ref tangent = sfi_mvlem_tangents[e]
                    sfi_mvlem_2d_form_tangent(
                        elem.wall,
                        elem_uniaxial_offsets[e],
                        elem_uniaxial_state_ids,
                        uniaxial_states,
                        initial_wall_tangent,
                        tangent,
                    )
                    backend.add_element_matrix(
                        e, elem_free_pool, elem_free_offsets[e], elem.dof_count, tangent
                    )
                except:
                    abort("missing SFI_MVLEM tangent after initialization")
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
            closed_form=elem.type == "E_SFI",
            use_horizontal_ratio=False,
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
    if len(elem.link_matrix) != 0:
        var geometry = _matrix_link_geometry(elem, nodes, ndm, ndf)
        tgl = geometry[1].copy()
        tlb = geometry[2].copy()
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
    if len(elem.link_matrix) != 0:
        _matrix_link_basic_stiffness(elem, tlb, ul, q_basic, k_local)
        count = elem.dir_count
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
        if len(newmark_force) != 0:
            newmark_force[e * 6 + i] = p_global[i]
    if assemble_tangent:
        backend.add_element_matrix_borrowed(
            e,
            elem_free_pool,
            elem_free_offsets[e],
            elem.dof_count,
            Pointer(to=k_global[0]),
            len(k_global),
        )
