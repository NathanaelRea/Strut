from std.math import abs, fma, pow, sqrt
from elements.beam_integration import BeamPointQuadrature, beam_integration_rule
from engine_api.case_builder import CaseBuilder, require_builder
from solver.run_case.input_types import ElementInput


@fieldwise_init
struct HingeIntegration(Copyable, Movable):
    var rule: String
    var left: Float64
    var right: Float64


def add_hinge_integration(
    mut s: CaseBuilder,
    tag: Int,
    var hinge: HingeIntegration,
    left: Int,
    right: Int,
    interior: Int,
):
    var sections: List[Int]
    if hinge.rule == "HingeRadau":
        sections = [left, interior, interior, interior, interior, right]
    elif hinge.rule == "HingeRadauTwo":
        sections = [left, left, interior, interior, right, right]
    elif hinge.rule in ["ConcentratedCurvature", "ConcentratedPlasticity"]:
        sections = [left, interior, interior, interior, right]
    else:
        sections = [left, interior, interior, right]
    s.elements_state.beam_integrations[tag] = ("Custom", sections^, BeamPointQuadrature())
    s.elements_state.hinge_integrations[tag] = hinge^


def hinge_quadrature(
    s: CaseBuilder, beam: ElementInput, hinge: HingeIntegration
) raises -> BeamPointQuadrature:
    ref a = s.nodes[beam.node_1]
    ref b = s.nodes[beam.node_2]
    var dx = b.x - a.x
    var dy = b.y - a.y
    var dz = b.z - a.z
    var length = sqrt(dx * dx + dy * dy + dz * dz)
    require_builder(length > 0.0)
    var li = hinge.left
    var lj = hinge.right
    if hinge.rule in ["ConcentratedCurvature", "ConcentratedPlasticity"]:
        return concentrated_quadrature(hinge.rule == "ConcentratedCurvature", li, lj, length)
    var gauss = 1.0 / sqrt(3.0)
    var radau = hinge.rule == "HingeRadau"
    var radau_two = hinge.rule == "HingeRadauTwo"
    var scale = 2.0 if radau else 0.5
    var alpha_shift = -scale * (li + lj)
    var beta_shift = scale * (li - lj)
    var left_interior = 0.5 * (1.0 - gauss)
    var right_interior = 0.5 * (1.0 + gauss)
    var left_shift = beta_shift - gauss * alpha_shift
    var right_shift = beta_shift + gauss * alpha_shift
    var interior_weight = 0.5 + alpha_shift / length
    var base: List[Float64]
    var shifts: List[Float64]
    var weights: List[Float64]
    if radau or radau_two:
        var ratio = 8.0 / 3.0 if radau else 2.0 / 3.0
        var outer_weight = 1.0 if radau else 0.25
        var hinge_weight = 3.0 * outer_weight
        base = [0.0, 0.0, left_interior, right_interior, 1.0, 1.0]
        shifts = [0.0, ratio * li, left_shift, right_shift, -ratio * lj, 0.0]
        weights = [
            outer_weight * li / length,
            hinge_weight * li / length,
            interior_weight,
            interior_weight,
            hinge_weight * lj / length,
            outer_weight * lj / length,
        ]
    else:
        var midpoint = hinge.rule == "HingeMidpoint"
        base = [0.0, left_interior, right_interior, 1.0]
        shifts = [
            0.5 * li if midpoint else 0.0,
            left_shift,
            right_shift,
            -0.5 * lj if midpoint else 0.0,
        ]
        weights = [li / length, interior_weight, interior_weight, lj / length]
    var quadrature = BeamPointQuadrature()
    quadrature.count = len(base)
    for i in range(quadrature.count):
        quadrature.locations[i] = base[i] + shifts[i] / length
        quadrature.shifts[i] = shifts[i]
        quadrature.weights[i] = weights[i]
    return quadrature


def user_hinge_interior(mut quadrature: BeamPointQuadrature, left_count: Int):
    var left = 0.0
    var right = 0.0
    for i in range(left_count):
        left += quadrature.weights[i]
    for i in range(left_count, quadrature.count):
        right += quadrature.weights[i]
    var alpha = 0.5 - 0.5 * (left + right)
    var beta = 0.5 + 0.5 * (left - right)
    var offset = alpha / sqrt(3.0)
    var interior = quadrature.count
    quadrature.locations[interior] = beta - offset
    quadrature.locations[interior + 1] = beta + offset
    quadrature.weights[interior] = alpha
    quadrature.weights[interior + 1] = alpha
    quadrature.count += 2


def concentrated_quadrature(
    curvature: Bool, li: Float64, lj: Float64, length: Float64
) raises -> BeamPointQuadrature:
    var quadrature = BeamPointQuadrature()
    quadrature.count = 5
    quadrature.locations[2] = 0.5
    quadrature.locations[3] = 1.0
    quadrature.locations[4] = 1.0
    if curvature:
        quadrature.shifts[1] = li
        quadrature.shifts[2] = 0.5 * (li - lj)
        quadrature.shifts[3] = -lj
        for i in range(1, 4):
            quadrature.locations[i] += quadrature.shifts[i] / length
    var locations: List[Float64] = [
        0.0,
        1.0,
        quadrature.locations[1],
        quadrature.locations[2],
        quadrature.locations[3],
    ]
    var weights: List[Float64] = [li / length, lj / length]
    complete_moment_weights(locations, weights)
    quadrature.weights[0] = weights[0]
    quadrature.weights[4] = weights[1]
    for i in range(1, 4):
        quadrature.weights[i] = weights[i + 1]
    return quadrature


def complete_moment_weights(locations: List[Float64], mut weights: List[Float64]) raises:
    var fixed = len(weights)
    var free = len(locations) - fixed
    var matrix: List[List[Float64]] = []
    var moments: List[Float64] = []
    for i in range(free):
        var power = Float64(i)
        var contribution = 0.0
        for j in range(fixed):
            contribution += pow(locations[j], power) * weights[j]
        moments.append(1.0 / Float64(i + 1) - contribution)
        var row: List[Float64] = []
        for j in range(fixed, len(locations)):
            row.append(pow(locations[j], power))
        matrix.append(row^)

    # Form one Vandermonde column at a time. This preserves the operation
    # order of the converter's small dense LU solve for the supported rules.
    for column in range(free):
        for i in range(1, free):
            var dot = 0.0
            for j in range(min(i, column)):
                dot = fma(matrix[i][j], matrix[j][column], dot)
            matrix[i][column] -= dot
        var pivot = column
        for i in range(column + 1, free):
            if abs(matrix[i][column]) > abs(matrix[pivot][column]):
                pivot = i
        require_builder(matrix[pivot][column] != 0.0)
        if pivot != column:
            var row = matrix[column].copy()
            matrix[column] = matrix[pivot].copy()
            matrix[pivot] = row^
            var moment = moments[column]
            moments[column] = moments[pivot]
            moments[pivot] = moment
        var reciprocal = 1.0 / matrix[column][column]
        for i in range(column + 1, free):
            matrix[i][column] *= reciprocal
    for i in range(free):
        for j in range(i):
            moments[i] = fma(-matrix[i][j], moments[j], moments[i])
    for i in range(free - 1, -1, -1):
        for j in range(free - 1, i, -1):
            moments[i] = fma(-matrix[i][j], moments[j], moments[i])
        moments[i] /= matrix[i][i]
    for moment in moments:
        weights.append(moment)


@fieldwise_init
struct RegularizedHinge(ImplicitlyCopyable):
    var base: Int
    var left: Float64
    var zeta_left: Float64
    var right: Float64
    var zeta_right: Float64


def element_quadrature(s: CaseBuilder, beam: ElementInput, tag: Int) raises -> BeamPointQuadrature:
    ref definition = s.elements_state.beam_integrations[tag]
    if tag in s.elements_state.hinge_integrations:
        return hinge_quadrature(s, beam, s.elements_state.hinge_integrations[tag])
    if tag not in s.elements_state.regularized_hinges:
        return definition[2]

    ref hinge = s.elements_state.regularized_hinges[tag]
    var base = element_quadrature(s, beam, hinge.base)
    if not base.count:
        ref inner = s.elements_state.beam_integrations[hinge.base]
        var xis: List[Float64] = []
        var weights: List[Float64] = []
        base.count = len(inner[1])
        beam_integration_rule(inner[0], base.count, xis, weights)
        for i in range(base.count):
            base.locations[i] = xis[i]
            base.weights[i] = weights[i]

    ref a = s.nodes[beam.node_1]
    ref b = s.nodes[beam.node_2]
    var length = sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
    require_builder(length > 0.0)
    var last = base.count - 1
    var result = BeamPointQuadrature()
    result.count = base.count + 2
    var locations: List[Float64] = [
        base.locations[0],
        hinge.zeta_left / length,
        1.0 - hinge.zeta_right / length,
        base.locations[last],
    ]
    result.shifts[0] = base.shifts[0]
    result.shifts[1] = hinge.zeta_left
    result.shifts[2] = -hinge.zeta_right
    result.shifts[3] = base.shifts[last]
    for i in range(1, last):
        locations.append(base.locations[i])
        result.shifts[i + 3] = base.shifts[i]
    var left = hinge.left / length
    var right = hinge.right / length
    # On a two-point base the pinned routine has overwritten the second
    # endpoint weight with the residual at the left end before reading it.
    var residual = base.weights[0] - left
    var end = residual if last == 1 else base.weights[last]
    var weights: List[Float64] = [left, residual, end - right, right]
    complete_moment_weights(locations, weights)
    for i in range(result.count):
        result.locations[i] = locations[i]
        result.weights[i] = weights[i]
    return result
