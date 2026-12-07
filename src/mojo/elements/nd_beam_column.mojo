from dense_linalg import invert_section_matrix
from std.collections import List
from std.os import abort

from sections.nd_fiber import (
    NDFiberSection,
    NDFiberBeamState,
    NDSectionResponse,
    SectionMatrix,
    SectionVector,
)


def nd_beam_section_map(
    dimensions: Int, xi: Float64, inv_length: Float64, force_based: Bool, asymmetric: Bool = False
) -> SectionMatrix:
    var map = SectionMatrix(fill=0.0)
    var slope_i = xi - 1.0 if force_based else (6.0 * xi - 4.0) * inv_length
    var slope_j = xi if force_based else (6.0 * xi - 2.0) * inv_length
    map[0] = 1.0 if force_based else inv_length
    map[7] = slope_i
    map[8] = slope_j
    if dimensions == 2:
        if force_based:
            map[13] = inv_length
            map[14] = inv_length
    else:
        map[15] = slope_i
        map[16] = slope_j
        if asymmetric:
            map[29] = map[0]
            return map^
        map[35] = map[0]
        if force_based:
            map[19] = inv_length
            map[20] = inv_length
            map[27] = inv_length
            map[28] = inv_length
    return map^


def _section_beam_map(
    section: NDFiberSection, xi: Float64, inv_length: Float64, force_based: Bool
) -> SectionMatrix:
    var standard = nd_beam_section_map(
        section.dimensions, xi, inv_length, force_based, Bool(section.asymmetric_torsion)
    )
    if len(section.resultant_materials) == 0:
        return standard^
    var map = standard.copy()
    for i in range(len(section.resultant_materials)):
        var row = section.resultant_start + i
        var response = section.resultant_materials[i].response
        for j in range(3):
            map[6 * row + j] = standard[6 * response + j] if response >= 0 else 0.0
    return map^


def timoshenko_section_map(xi: Float64, length: Float64, ei: Float64, ga: Float64) -> SectionMatrix:
    var phi = 12.0 * ei / (ga * length * length) if ga != 0.0 else 0.0
    var map = SectionMatrix(fill=0.0)
    map[0] = 1.0 / length
    map[7] = (6.0 * xi - 4.0 - phi) / ((1.0 + phi) * length)
    map[8] = (6.0 * xi - 2.0 + phi) / ((1.0 + phi) * length)
    map[13] = 0.5 * phi / (1.0 + phi)
    map[14] = map[13]
    return map^


def timoshenko_3d_section_map(
    xi: Float64, length: Float64, eiz: Float64, eiy: Float64, gay: Float64, gaz: Float64
) -> SectionMatrix:
    var z = timoshenko_section_map(xi, length, eiz, gay)
    var y = timoshenko_section_map(xi, length, eiy, gaz)
    var map = SectionMatrix(fill=0.0)
    map[0] = z[0]
    map[7] = z[7]
    map[8] = z[8]
    map[15] = y[7]
    map[16] = y[8]
    map[19] = z[13]
    map[20] = z[14]
    map[27] = y[13]
    map[28] = y[14]
    map[35] = map[0]
    return map^


def spatial_section_kinematics(
    xi: Float64,
    length: Float64,
    eiz: Float64,
    eiy: Float64,
    gay: Float64,
    gaz: Float64,
    basic: SectionVector,
    geometric: Bool,
) -> Tuple[SectionMatrix, SectionVector]:
    var map = timoshenko_3d_section_map(
        xi, length, eiz, eiy, 0.0 if geometric else gay, 0.0 if geometric else gaz
    )
    var e = section_matvec(map, basic, 6)
    if geometric:
        var c1 = 3.0 * xi * xi - 4.0 * xi + 1.0
        var c2 = 3.0 * xi * xi - 2.0 * xi
        for i in [1, 3]:
            var angle = c1 * basic[i] + c2 * basic[i + 1]
            e[0] += 0.5 * angle * angle
            map[i] = angle * c1
            map[i + 1] = angle * c2
    return (map^, e^)


def add_spatial_axial_tangent(mut tangent: SectionMatrix, axial_weighted: Float64, xi: Float64):
    var c1 = 3.0 * xi * xi - 4.0 * xi + 1.0
    var c2 = 3.0 * xi * xi - 2.0 * xi
    for i in [1, 3]:
        var offset = 7 * i
        tangent[offset] += axial_weighted * c1 * c1
        tangent[offset + 1] += axial_weighted * c1 * c2
        tangent[offset + 6] += axial_weighted * c2 * c1
        tangent[offset + 7] += axial_weighted * c2 * c2


def spatial_integrated_elastic_basic(
    length: Float64,
    xi: List[Float64],
    weights: List[Float64],
    section_stiffness: SectionVector,
    basic: SectionVector,
    geometric: Bool = False,
) -> NDSectionResponse:
    var tangent = SectionMatrix(fill=0.0)
    for i in range(6):
        tangent[7 * i] = section_stiffness[i]
    var result = NDSectionResponse()
    for p in range(len(xi)):
        var kin = spatial_section_kinematics(
            xi[p],
            length,
            section_stiffness[1],
            section_stiffness[2],
            section_stiffness[3],
            section_stiffness[4],
            basic,
            geometric,
        )
        var force = section_matvec(tangent, kin[1], 6)
        var weight = length * weights[p]
        integrate_beam_section(result, kin[0], force, tangent, 6, 6, weight)
        if geometric:
            add_spatial_axial_tangent(result.tangent, force[0] * weight, xi[p])
    return result^


def planar_section_kinematics(
    xi: Float64,
    length: Float64,
    ei: Float64,
    ga: Float64,
    basic: SectionVector,
    geometric: Bool,
) -> Tuple[SectionMatrix, SectionVector]:
    var map = timoshenko_section_map(xi, length, ei, 0.0 if geometric else ga)
    var e = section_matvec(map, basic, 3, 3)
    if geometric:
        var c1 = 3.0 * xi * xi - 4.0 * xi + 1.0
        var c2 = 3.0 * xi * xi - 2.0 * xi
        var angle = c1 * basic[1] + c2 * basic[2]
        e[0] += 0.5 * angle * angle
        map[1] = angle * c1
        map[2] = angle * c2
    return (map^, e^)


def integrate_planar_beam_section(
    mut result: NDSectionResponse,
    map: SectionMatrix,
    force: SectionVector,
    tangent: SectionMatrix,
    order: Int,
    weight: Float64,
    xi: Float64,
    geometric: Bool,
):
    integrate_beam_section(result, map, force, tangent, order, 3, weight)
    if geometric:
        var c1 = 3.0 * xi * xi - 4.0 * xi + 1.0
        var c2 = 3.0 * xi * xi - 2.0 * xi
        var axial = force[0] * weight
        result.tangent[7] += axial * c1 * c1
        result.tangent[8] += axial * c1 * c2
        result.tangent[13] += axial * c2 * c1
        result.tangent[14] += axial * c2 * c2


def planar_integrated_elastic_basic(
    length: Float64,
    xi: List[Float64],
    weights: List[Float64],
    ea: Float64,
    ei: Float64,
    ga: Float64,
    basic: SectionVector,
    geometric: Bool = False,
) -> NDSectionResponse:
    var tangent = SectionMatrix(fill=0.0)
    tangent[0] = ea
    tangent[7] = ei
    tangent[14] = ga
    var result = NDSectionResponse()
    for p in range(len(xi)):
        var kin = planar_section_kinematics(xi[p], length, ei, ga, basic, geometric)
        var force = section_matvec(tangent, kin[1], 3)
        integrate_planar_beam_section(
            result, kin[0], force, tangent, 3, length * weights[p], xi[p], geometric
        )
    return result^


def section_matvec(
    matrix: SectionMatrix, vector: SectionVector, order: Int, width: Int = -1
) -> SectionVector:
    var result = SectionVector(fill=0.0)
    for row in range(order):
        for col in range(order if width < 0 else width):
            result[row] += matrix[6 * row + col] * vector[col]
    return result^


def integrate_beam_section(
    mut integrated: NDSectionResponse,
    projection: SectionMatrix,
    vector: SectionVector,
    matrix: SectionMatrix,
    order: Int,
    basic_order: Int,
    weight: Float64,
):
    var weighted_projection = SectionMatrix(fill=0.0)
    for row in range(order):
        for col in range(basic_order):
            for k in range(order):
                weighted_projection[6 * row + col] += (weight * matrix[6 * row + k]) * projection[
                    6 * k + col
                ]
    for row in range(basic_order):
        for col in range(order):
            integrated.force[row] += weight * projection[6 * col + row] * vector[col]
            for k in range(basic_order):
                integrated.tangent[6 * row + k] += (
                    projection[6 * col + row] * weighted_projection[6 * col + k]
                )


def nd_disp_beam_response(
    mut section: NDFiberSection,
    offset: Int,
    length: Float64,
    xi: List[Float64],
    weights: List[Float64],
    basic: SectionVector,
    integrated_shear: Bool = False,
    initial: Bool = False,
    geometric: Bool = False,
) -> NDSectionResponse:
    var result = NDSectionResponse()
    var order = section.order()
    var basic_order = 3 if section.dimensions == 2 else 6
    for p in range(len(xi)):
        var map: SectionMatrix
        var deformation = SectionVector(fill=0.0)
        if geometric and section.dimensions == 3:
            var kin = spatial_section_kinematics(xi[p], length, 0.0, 0.0, 0.0, 0.0, basic, True)
            map = kin[0].copy()
            deformation = kin[1].copy()
        elif geometric:
            var kin = planar_section_kinematics(xi[p], length, 0.0, 0.0, basic, True)
            map = kin[0].copy()
            deformation = kin[1].copy()
        elif integrated_shear and section.dimensions == 3:
            map = timoshenko_3d_section_map(
                xi[p],
                length,
                section.initial_tangent[7],
                section.initial_tangent[14],
                section.initial_tangent[21],
                section.initial_tangent[28],
            )
        elif integrated_shear:
            map = timoshenko_section_map(
                xi[p], length, section.initial_tangent[7], section.initial_tangent[14]
            )
        else:
            map = _section_beam_map(section, xi[p], 1.0 / length, False)
        if not geometric:
            deformation = section_matvec(map, basic, order, basic_order)
        var point = NDSectionResponse()
        if initial:
            point.tangent = section.initial_tangent.copy()
        else:
            point = section.evaluate(offset + p * section.stride(), deformation)
        if len(section.resultant_group_orders) > 1:
            section.apply_nested_aggregator_workspace(point.tangent)
        if geometric and section.dimensions == 2:
            integrate_planar_beam_section(
                result, map, point.force, point.tangent, order, length * weights[p], xi[p], True
            )
        else:
            integrate_beam_section(
                result, map, point.force, point.tangent, order, basic_order, length * weights[p]
            )
            if geometric:
                add_spatial_axial_tangent(
                    result.tangent, point.force[0] * length * weights[p], xi[p]
                )
    return result^


def nd_initial_basic_stiffness(
    section: NDFiberSection,
    length: Float64,
    xi: List[Float64],
    weights: List[Float64],
) -> SectionMatrix:
    var order = section.order()
    var basic_order = 3 if section.dimensions == 2 else 6
    var initial_flexibility = SectionMatrix(fill=0.0)
    if not section.flexibility(section.initial_tangent, initial_flexibility, initial=True):
        abort("singular initial NDFiber section tangent")
    var initial = NDSectionResponse()
    var zero = SectionVector(fill=0.0)
    for p in range(len(xi)):
        var map = _section_beam_map(section, xi[p], 1.0 / length, True)
        integrate_beam_section(
            initial, map, zero, initial_flexibility, order, basic_order, length * weights[p]
        )
    var stiffness = SectionMatrix(fill=0.0)
    if not invert_section_matrix(initial.tangent, basic_order, stiffness):
        abort("singular initial NDFiber element flexibility")
    return stiffness^


def nd_force_beam_response(
    mut section: NDFiberSection,
    offset: Int,
    length: Float64,
    xi: List[Float64],
    weights: List[Float64],
    basic: SectionVector,
    loads: List[SectionVector],
    max_iters: Int = 10,
    tolerance: Float64 = 1.0e-12,
    warping_maps: List[SectionMatrix] = [],
) -> NDSectionResponse:
    var order = section.order()
    var basic_order = 5 if len(warping_maps) else (3 if section.dimensions == 2 else 6)
    var stride = section.stride()
    var maps: List[SectionMatrix] = []
    var initial_flexibility = SectionMatrix(fill=0.0)
    if not section.flexibility(section.initial_tangent, initial_flexibility, initial=True):
        abort("singular initial NDFiber section tangent")
    var section_loads = loads.copy()
    if len(section.resultant_materials):
        for p in range(len(loads)):
            for i in range(len(section.resultant_materials)):
                var response = section.resultant_materials[i].response
                section_loads[p][section.resultant_start + i] = (
                    loads[p][response] if response >= 0 else 0.0
                )
    var initial = NDSectionResponse()
    var zero = SectionVector(fill=0.0)
    for p in range(len(xi)):
        var map = warping_maps[p].copy() if len(warping_maps) else _section_beam_map(
            section, xi[p], 1.0 / length, True
        )
        integrate_beam_section(
            initial, map, zero, initial_flexibility, order, basic_order, length * weights[p]
        )
        maps.append(map^)

    var current = NDSectionResponse()
    if not invert_section_matrix(initial.tangent, basic_order, current.tangent):
        abort("singular initial NDFiber element flexibility")

    var instance = offset // stride
    var initialized = Bool(section.beam_trial[instance])
    var base = zero.copy()
    if initialized:
        ref prior = section.beam_trial[instance].value()
        current = prior.response
        base = prior.basic.copy()
    var remaining = basic.copy()
    var norm = 0.0
    for i in range(basic_order):
        remaining[i] -= base[i]
        norm += remaining[i] * remaining[i]
    if initialized and norm <= 4.930380657631324e-32:
        var has_load = False
        for load in section_loads:
            for i in range(order):
                has_load = has_load or load[i] != 0.0
        if not has_load:
            return current^
    var increment = remaining.copy()
    var point_force: List[SectionVector] = []
    var point_deformation: List[SectionVector] = []
    var point_flexibility: List[SectionMatrix] = []
    for p in range(len(xi)):
        if initialized:
            ref response = section.responses[instance + p]
            point_force.append(response.force.copy())
            point_deformation.append(section.deformations[instance + p].copy())
            var flexibility = SectionMatrix(fill=0.0)
            if not section.flexibility(response.tangent, flexibility):
                abort("singular stored NDFiber section tangent")
            point_flexibility.append(flexibility^)
        else:
            point_force.append(zero.copy())
            point_deformation.append(zero.copy())
            point_flexibility.append(initial_flexibility.copy())

    var subdivisions = 1
    while subdivisions <= 4:
        var target = SectionVector(fill=0.0)
        for j in range(basic_order):
            target[j] = base[j] + increment[j]
        var prediction = section_matvec(current.tangent, increment, basic_order)
        var accepted = False
        for scheme in range(3):
            var estimate = current
            for j in range(basic_order):
                estimate.force[j] += prediction[j]
            var force = point_force.copy()
            var deformation = point_deformation.copy()
            var flexibility = point_flexibility.copy()
            for iteration in range(10 * max_iters if scheme == 1 else max_iters):
                var integrated = NDSectionResponse()
                for p in range(len(xi)):
                    var target_force = section_matvec(maps[p], estimate.force, order, basic_order)
                    var residual = SectionVector(fill=0.0)
                    for j in range(order):
                        target_force[j] += section_loads[p][j]
                        residual[j] = target_force[j] - force[p][j]
                    var correction = section_matvec(
                        initial_flexibility.copy() if scheme == 1
                        or (scheme == 2 and iteration == 0) else flexibility[p].copy(),
                        residual,
                        order,
                    )
                    for j in range(order):
                        deformation[p][j] += correction[j]
                    var point = section.evaluate(offset + p * stride, deformation[p])
                    force[p] = point.force.copy()
                    if not section.flexibility(point.tangent, flexibility[p]):
                        abort("singular trial NDFiber section tangent")
                    for j in range(order):
                        residual[j] = target_force[j] - point.force[j]
                    correction = section_matvec(flexibility[p], residual, order)
                    for j in range(order):
                        correction[j] += deformation[p][j]
                    integrate_beam_section(
                        integrated,
                        maps[p],
                        correction,
                        flexibility[p],
                        order,
                        basic_order,
                        length * weights[p],
                    )
                if not invert_section_matrix(integrated.tangent, basic_order, estimate.tangent):
                    abort("singular trial NDFiber element flexibility")
                var residual = SectionVector(fill=0.0)
                for j in range(basic_order):
                    residual[j] = target[j] - integrated.force[j]
                var correction = section_matvec(estimate.tangent, residual, basic_order)
                var work = 0.0
                for j in range(basic_order):
                    estimate.force[j] += correction[j]
                    work += correction[j] * residual[j]
                if abs(work) < tolerance:
                    current = estimate
                    point_force = force^
                    point_deformation = deformation^
                    point_flexibility = flexibility^
                    accepted = True
                    break
            if accepted:
                break
        if accepted:
            var norm = 0.0
            for j in range(basic_order):
                base[j] = target[j]
                remaining[j] -= increment[j]
                norm += remaining[j] * remaining[j]
            if norm <= 4.930380657631324e-32:
                section.beam_trial[instance] = NDFiberBeamState(basic.copy(), current)
                return current^
            increment = remaining.copy()
            subdivisions = 1
        else:
            for j in range(basic_order):
                increment[j] *= 0.1
            subdivisions += 1
    abort("NDFiber force-beam compatibility did not converge")


def nd_section_record(
    section: NDFiberSection,
    offset: Int,
    point: Int,
    deformation: Bool,
) -> List[Float64]:
    var index = offset // section.stride() + point
    var result: List[Float64] = []
    if deformation and section.parallel_deformation:
        # OpenSees ParallelSection returns its last written shared deformation.
        ref shared = section.parallel_deformation.value()
        for i in range(section.order()):
            result.append(shared[i])
        return result^
    for i in range(section.order()):
        result.append(
            section.deformations[index][i] if deformation else section.responses[index].force[i]
        )
    return result^
