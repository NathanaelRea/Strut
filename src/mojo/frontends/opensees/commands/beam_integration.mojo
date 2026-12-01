from engine_api.case_builder import CaseBuilder
from engine_api.builder.beam_integration import (
    HingeIntegration,
    add_hinge_integration,
    user_hinge_interior,
    complete_moment_weights,
)
from elements.beam_integration import BeamPointQuadrature
from ..args import CommandArgs, doubles, integers, require


def define_hinge_integration[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, var rule: String, tag: Int) raises:
    if rule == "ConcentratedPlasticity":
        require(n == 6, rule + " integration data form")
        add_hinge_integration(
            s,
            tag,
            HingeIntegration(rule^, 1.0, 1.0),
            args.integer(3),
            args.integer(4),
            args.integer(5),
        )
        return
    require(n == 8, rule + " integration data form")
    var left = args.integer(3)
    var li = args.number(4)
    var right = args.integer(5)
    var lj = args.number(6)
    var interior = args.integer(7)
    add_hinge_integration(s, tag, HingeIntegration(rule^, li, lj), left, right, interior)


def define_user_hinge[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, tag: Int) raises:
    require(n >= 5, "UserHinge integration data form")
    var interior = args.integer(3)
    var left = args.integer(4)
    require(1 <= left <= 17 and 5 + 3 * left < n, "UserHinge left hinge data form")
    var right_start = 5 + 3 * left
    var right = args.integer(right_start)
    require(
        1 <= right <= 18 - left and n == right_start + 1 + 3 * right,
        "UserHinge right hinge data form",
    )
    var sections: List[Int] = []
    var quadrature = BeamPointQuadrature()
    for start, count in [(5, left), (right_start + 1, right)]:
        for i in range(count):
            var point = quadrature.count
            sections.append(args.integer(start + i))
            quadrature.locations[point] = args.number(start + count + i)
            quadrature.weights[point] = args.number(start + 2 * count + i)
            quadrature.count += 1
    sections.append(interior)
    sections.append(interior)
    user_hinge_interior(quadrature, left)
    s.elements_state.beam_integrations[tag] = ("Custom", sections^, quadrature)


def define_moment_integration[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, tag: Int, fixed: Bool) raises:
    require(n >= 4, "beamIntegration moment rule data form")
    var count = args.integer(3)
    require(1 <= count <= 20, "beamIntegration moment rule point count")
    var start = 4 + count
    var end = start + count
    require(end <= n <= end + (0 if fixed else count), "beamIntegration moment rule weight count")
    var sections = integers(args, 4, start)
    var locations = doubles(args, start, end)
    var weights = doubles(args, end, n)
    complete_moment_weights(locations, weights)
    var quadrature = BeamPointQuadrature()
    quadrature.count = count
    for i in range(count):
        quadrature.locations[i] = locations[i]
        quadrature.weights[i] = weights[i]
    s.elements_state.beam_integrations[tag] = ("Custom", sections^, quadrature)
