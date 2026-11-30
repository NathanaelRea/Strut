from std.collections import List
from std.os import abort

from sections.nd_fiber import (
    NDFiberSection,
    NDFiberBeamState,
    NDSectionResponse,
    SectionMatrix,
    SectionVector,
    invert_section_matrix,
)


def nd_beam_section_map(
    dimensions: Int, xi: Float64, inv_length: Float64, force_based: Bool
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
        map[35] = map[0]
        if force_based:
            map[19] = inv_length
            map[20] = inv_length
            map[27] = inv_length
            map[28] = inv_length
    return map^


def section_matvec(matrix: SectionMatrix, vector: SectionVector, order: Int) -> SectionVector:
    var result = SectionVector(fill=0.0)
    for row in range(order):
        for col in range(order):
            result[row] += matrix[6 * row + col] * vector[col]
    return result^


def _integrate_section(
    mut integrated: NDSectionResponse,
    projection: SectionMatrix,
    vector: SectionVector,
    matrix: SectionMatrix,
    order: Int,
    weight: Float64,
):
    var weighted_projection = SectionMatrix(fill=0.0)
    for row in range(order):
        for col in range(order):
            for k in range(order):
                weighted_projection[6 * row + col] += (weight * matrix[6 * row + k]) * projection[
                    6 * k + col
                ]
    for row in range(order):
        for col in range(order):
            integrated.force[row] += weight * projection[6 * col + row] * vector[col]
            for k in range(order):
                integrated.tangent[6 * row + col] += (
                    projection[6 * k + row] * weighted_projection[6 * k + col]
                )


def nd_disp_beam_response(
    mut section: NDFiberSection,
    offset: Int,
    length: Float64,
    xi: List[Float64],
    weights: List[Float64],
    basic: SectionVector,
) -> NDSectionResponse:
    var result = NDSectionResponse()
    var order = section.order()
    for p in range(len(xi)):
        var map = nd_beam_section_map(section.dimensions, xi[p], 1.0 / length, False)
        var deformation = section_matvec(map, basic, order)
        var point = section.evaluate(offset + p * len(section.cells), deformation)
        _integrate_section(result, map, point.force, point.tangent, order, length * weights[p])
    return result^


def nd_initial_basic_stiffness(
    section: NDFiberSection,
    length: Float64,
    xi: List[Float64],
    weights: List[Float64],
) -> SectionMatrix:
    var order = section.order()
    var initial_flexibility = SectionMatrix(fill=0.0)
    if not invert_section_matrix(section.initial_tangent, order, initial_flexibility):
        abort("singular initial NDFiber section tangent")
    var initial = NDSectionResponse()
    var zero = SectionVector(fill=0.0)
    for p in range(len(xi)):
        var map = nd_beam_section_map(section.dimensions, xi[p], 1.0 / length, True)
        _integrate_section(initial, map, zero, initial_flexibility, order, length * weights[p])
    var stiffness = SectionMatrix(fill=0.0)
    if not invert_section_matrix(initial.tangent, order, stiffness):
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
) -> NDSectionResponse:
    var order = section.order()
    var stride = len(section.cells)
    var maps: List[SectionMatrix] = []
    var initial_flexibility = SectionMatrix(fill=0.0)
    if not invert_section_matrix(section.initial_tangent, order, initial_flexibility):
        abort("singular initial NDFiber section tangent")
    var initial = NDSectionResponse()
    var zero = SectionVector(fill=0.0)
    for p in range(len(xi)):
        var map = nd_beam_section_map(section.dimensions, xi[p], 1.0 / length, True)
        _integrate_section(initial, map, zero, initial_flexibility, order, length * weights[p])
        maps.append(map^)

    var current = NDSectionResponse()
    if not invert_section_matrix(initial.tangent, order, current.tangent):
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
    for i in range(order):
        remaining[i] -= base[i]
        norm += remaining[i] * remaining[i]
    if initialized and norm <= 4.930380657631324e-32:
        var has_load = False
        for load in loads:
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
            if not invert_section_matrix(response.tangent, order, flexibility):
                abort("singular stored NDFiber section tangent")
            point_flexibility.append(flexibility^)
        else:
            point_force.append(zero.copy())
            point_deformation.append(zero.copy())
            point_flexibility.append(initial_flexibility.copy())

    var subdivisions = 1
    while subdivisions <= 4:
        var target = SectionVector(fill=0.0)
        for j in range(order):
            target[j] = base[j] + increment[j]
        var prediction = section_matvec(current.tangent, increment, order)
        var accepted = False
        for scheme in range(3):
            var estimate = current
            for j in range(order):
                estimate.force[j] += prediction[j]
            var force = point_force.copy()
            var deformation = point_deformation.copy()
            var flexibility = point_flexibility.copy()
            for iteration in range(10 * max_iters if scheme == 1 else max_iters):
                var integrated = NDSectionResponse()
                for p in range(len(xi)):
                    var target_force = section_matvec(maps[p], estimate.force, order)
                    var residual = SectionVector(fill=0.0)
                    for j in range(order):
                        target_force[j] += loads[p][j]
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
                    if not invert_section_matrix(point.tangent, order, flexibility[p]):
                        abort("singular trial NDFiber section tangent")
                    for j in range(order):
                        residual[j] = target_force[j] - point.force[j]
                    correction = section_matvec(flexibility[p], residual, order)
                    for j in range(order):
                        correction[j] += deformation[p][j]
                    _integrate_section(
                        integrated,
                        maps[p],
                        correction,
                        flexibility[p],
                        order,
                        length * weights[p],
                    )
                if not invert_section_matrix(integrated.tangent, order, estimate.tangent):
                    abort("singular trial NDFiber element flexibility")
                var residual = SectionVector(fill=0.0)
                for j in range(order):
                    residual[j] = target[j] - integrated.force[j]
                var correction = section_matvec(estimate.tangent, residual, order)
                var work = 0.0
                for j in range(order):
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
            for j in range(order):
                base[j] = target[j]
                remaining[j] -= increment[j]
                norm += remaining[j] * remaining[j]
            if norm <= 4.930380657631324e-32:
                section.beam_trial[instance] = NDFiberBeamState(basic.copy(), current)
                return current^
            increment = remaining.copy()
            subdivisions = 1
        else:
            for j in range(order):
                increment[j] *= 0.1
            subdivisions += 1
    abort("NDFiber force-beam compatibility did not converge")


def nd_section_record(
    section: NDFiberSection,
    offset: Int,
    point: Int,
    deformation: Bool,
) -> List[Float64]:
    var index = offset // len(section.cells) + point
    var result: List[Float64] = []
    for i in range(section.order()):
        result.append(
            section.deformations[index][i] if deformation else section.responses[index].force[i]
        )
    return result^
