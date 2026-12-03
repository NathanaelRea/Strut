from elements.mixed_beam_column import (
    MixedBeamLinearization,
    MixedBeamState,
    MixedSectionShape,
    MixedSectionState,
)
from elements.utils import _zero_matrix
from sections.nd_fiber import NDFiberSection, NDSectionResponse, SectionVector


def _mixed_asym_shape(
    xi: Float64,
    length: Float64,
    basic: List[Float64],
    axial: Float64,
    center: SIMD[DType.float64, 2],
) -> MixedSectionShape:
    var inverse = 1.0 / length
    var ys = center[0]
    var zs = center[1]
    var slope_i = 1.0 + 3.0 * xi * xi - 4.0 * xi
    var slope_j = 3.0 * xi * xi - 2.0 * xi
    var curvature_i = (6.0 * xi - 4.0) * inverse
    var curvature_j = (6.0 * xi - 2.0) * inverse
    var lever_i = length * xi * (1.0 - xi) * (1.0 - xi)
    var lever_j = length * xi * xi * (xi - 1.0)
    var slope_z = slope_i * basic[1] + slope_j * basic[2]
    var slope_y = slope_i * basic[3] + slope_j * basic[4]
    var moment_z = curvature_i * basic[1] + curvature_j * basic[2]
    var moment_y = curvature_i * basic[3] + curvature_j * basic[4]
    var phi = xi * basic[5]
    var twist = inverse * basic[5]
    var shift = zs * slope_z + ys * slope_y
    var strain: List[Float64] = [
        inverse * basic[0] + 0.5 * (slope_z * slope_z + slope_y * slope_y) + shift * twist,
        moment_z - moment_y * phi,
        moment_y + moment_z * phi,
        0.5 * twist * twist,
        twist,
    ]
    var n = _zero_matrix(5, 7)
    n[0][0] = 1.0
    n[1][0] = lever_i * basic[1] + lever_j * basic[2]
    n[1][1] = xi - 1.0
    n[1][2] = xi
    n[2][0] = lever_i * basic[3] + lever_j * basic[4]
    n[2][3] = xi - 1.0
    n[2][4] = xi
    n[3][6] = 1.0
    n[4][5] = 1.0
    var derivative = _zero_matrix(5, 6)
    derivative[1][1] = axial * lever_i
    derivative[1][2] = axial * lever_j
    derivative[2][3] = axial * lever_i
    derivative[2][4] = axial * lever_j
    var gradients = _zero_matrix(5, 6)
    gradients[0][0] = inverse
    gradients[0][1] = slope_i * (slope_z + zs * twist)
    gradients[0][2] = slope_j * (slope_z + zs * twist)
    gradients[0][3] = slope_i * (slope_y + ys * twist)
    gradients[0][4] = slope_j * (slope_y + ys * twist)
    gradients[0][5] = shift * inverse
    gradients[1][1] = curvature_i
    gradients[1][2] = curvature_j
    gradients[1][3] = -curvature_i * phi
    gradients[1][4] = -curvature_j * phi
    gradients[1][5] = -moment_y * xi
    gradients[2][1] = curvature_i * phi
    gradients[2][2] = curvature_j * phi
    gradients[2][3] = curvature_i
    gradients[2][4] = curvature_j
    gradients[2][5] = moment_z * xi
    gradients[3][5] = twist * inverse
    gradients[4][5] = inverse
    return MixedSectionShape(
        n^, derivative^, gradients^, strain^, lever_i, lever_j, slope_i, slope_j
    )


def _add_asym_geometry(
    mut response: MixedBeamLinearization,
    shape: MixedSectionShape,
    point: MixedSectionState,
    measure: Float64,
    xi: Float64,
    length: Float64,
    center: SIMD[DType.float64, 2],
):
    var inverse = 1.0 / length
    var n = measure * point.stress[0]
    var mz = measure * point.stress[1]
    var my = measure * point.stress[2]
    var bimoment = measure * point.stress[3]
    var dy = shape.strain[1] - point.deformation[1]
    var dz = shape.strain[2] - point.deformation[2]
    response.coupling[0][1] += measure * shape.lever_i * dy
    response.coupling[0][2] += measure * shape.lever_j * dy
    response.coupling[0][3] += measure * shape.lever_i * dz
    response.coupling[0][4] += measure * shape.lever_j * dz
    var slopes: List[Float64] = [shape.slope_i, shape.slope_j]
    var curvatures: List[Float64] = [(6.0 * xi - 4.0) * inverse, (6.0 * xi - 2.0) * inverse]
    for i in range(2):
        for j in range(2):
            var axial = n * slopes[i] * slopes[j]
            response.geometric[i + 1][j + 1] += axial
            response.geometric[i + 3][j + 3] += axial
        var z = my * curvatures[i] * xi + n * center[1] * slopes[i] * inverse
        var y = -mz * curvatures[i] * xi + n * center[0] * slopes[i] * inverse
        response.geometric[i + 1][5] += z
        response.geometric[5][i + 1] += z
        response.geometric[i + 3][5] += y
        response.geometric[5][i + 3] += y
    response.geometric[5][5] += bimoment * inverse * inverse


def mixed_asym_basic_response(
    mut section: NDFiberSection,
    offset: Int,
    length: Float64,
    xis: List[Float64],
    weights: List[Float64],
    v: SectionVector,
    center: SIMD[DType.float64, 2],
    reuse_trial: Bool,
) -> NDSectionResponse:
    var instance = offset // section.stride()
    var basic: List[Float64] = [v[0], v[1], v[2], v[3], v[4], v[5]]
    var index = section.mixed_asym_indices.get(instance, -1)
    var initialized = Bool(section.mixed_asym_trial[index])
    var state = (
        section.mixed_asym_trial[index].value().copy() if initialized else MixedBeamState(7, 6)
    )
    if not initialized:
        var initial = MixedBeamLinearization(7, 6)
        for p in range(len(xis)):
            var matrix = _zero_matrix(5, 5)
            for i in range(5):
                for j in range(5):
                    matrix[i][j] = section.initial_tangent[6 * i + j]
            var point = MixedSectionState(5, [])
            point.set_response([0.0, 0.0, 0.0, 0.0, 0.0], matrix^)
            var shape = _mixed_asym_shape(xis[p], length, state.basic, 0.0, center)
            initial.add_section(shape, point, length * weights[p], length, False)
            state.sections.append(point^)
        initial.finish(state)
    if not reuse_trial or basic != state.basic:
        var axial = state.force[0]
        state.predict(basic)
        var integrated = MixedBeamLinearization(7, 6)
        for p in range(len(xis)):
            var shape = _mixed_asym_shape(xis[p], length, basic, axial, center)
            ref point = state.sections[p]
            point.predict(shape, state.natural, [0.0, 0.0, 0.0, 0.0, 0.0])
            var deformation = SectionVector(fill=0.0)
            for a in range(5):
                deformation[a] = point.deformation[a]
            var material = section.evaluate(offset + p * section.stride(), deformation)
            var matrix = _zero_matrix(5, 5)
            var stress: List[Float64] = []
            for i in range(5):
                stress.append(material.force[i])
                for j in range(5):
                    matrix[i][j] = material.tangent[6 * i + j]
            point.set_response(stress^, matrix^)
            var measure = length * weights[p]
            integrated.add_section(shape, point, measure, length, False)
            _add_asym_geometry(integrated, shape, point, measure, xis[p], length, center)
        integrated.finish(state)

    var result = NDSectionResponse()
    var shift: List[Float64] = [0.0, -center[0], center[0], center[1], -center[1], 0.0]
    for i in range(6):
        result.force[i] = state.force[i] + shift[i] * state.force[0]
        for j in range(6):
            result.tangent[6 * i + j] = (
                state.tangent[i][j]
                + shift[i] * state.tangent[0][j]
                + shift[j] * state.tangent[i][0]
                + shift[i] * shift[j] * state.tangent[0][0]
            )
    section.mixed_asym_trial[index] = state^
    return result^
