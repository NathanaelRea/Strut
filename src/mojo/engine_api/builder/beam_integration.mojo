from std.math import sqrt
from elements.beam_integration import BeamPointQuadrature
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
