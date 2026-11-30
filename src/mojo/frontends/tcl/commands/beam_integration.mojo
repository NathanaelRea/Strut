from engine_api.case_builder import CaseBuilder
from engine_api.builder.beam_integration import (
    HingeIntegration,
    add_hinge_integration,
    user_hinge_interior,
)
from elements.beam_integration import BeamPointQuadrature
from ..arguments import Raw, Words, integer, number, require


def define_hinge_integration(
    mut s: CaseBuilder, interp: Raw, n: Int, w: Words, var rule: String, tag: Int
) raises:
    require(n == 8, rule + " integration data form")
    var left = integer(interp, w, 3)
    var li = number(interp, w, 4)
    var right = integer(interp, w, 5)
    var lj = number(interp, w, 6)
    var interior = integer(interp, w, 7)
    add_hinge_integration(s, tag, HingeIntegration(rule^, li, lj), left, right, interior)


def define_user_hinge(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, tag: Int) raises:
    require(n >= 5, "UserHinge integration data form")
    var interior = integer(interp, w, 3)
    var left = integer(interp, w, 4)
    require(1 <= left <= 17 and 5 + 3 * left < n, "UserHinge left hinge data form")
    var right_start = 5 + 3 * left
    var right = integer(interp, w, right_start)
    require(
        1 <= right <= 18 - left and n == right_start + 1 + 3 * right,
        "UserHinge right hinge data form",
    )
    var sections: List[Int] = []
    var quadrature = BeamPointQuadrature()
    for start, count in [(5, left), (right_start + 1, right)]:
        for i in range(count):
            var point = quadrature.count
            sections.append(integer(interp, w, start + i))
            quadrature.locations[point] = number(interp, w, start + count + i)
            quadrature.weights[point] = number(interp, w, start + 2 * count + i)
            quadrature.count += 1
    sections.append(interior)
    sections.append(interior)
    user_hinge_interior(quadrature, left)
    s.elements_state.beam_integrations[tag] = ("Custom", sections^, quadrature)
