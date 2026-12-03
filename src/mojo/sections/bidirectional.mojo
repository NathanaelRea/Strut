"""Circular two-component yield surface with isotropic and kinematic hardening."""

from std.math import sqrt
from sections.elliptical import EllipticalDefinition
from sections.nd_fiber import NDSectionResponse, SectionVector


@fieldwise_init
struct BidirectionalHistory(ImplicitlyCopyable):
    var plastic1: Float64
    var plastic2: Float64
    var backstress1: Float64
    var backstress2: Float64
    var alpha: Float64


def bidirectional_trial(
    definition: EllipticalDefinition,
    committed: BidirectionalHistory,
    deformation: SectionVector,
    mut trial: BidirectionalHistory,
) -> NDSectionResponse:
    var response = NDSectionResponse()
    var e = definition.e1
    var hkin = definition.kinematic_1
    var hiso = definition.isotropic
    response.force[0] = e * (deformation[0] - committed.plastic1)
    response.force[1] = e * (deformation[1] - committed.plastic2)
    var x1 = response.force[0] - committed.backstress1
    var x2 = response.force[1] - committed.backstress2
    var norm = sqrt(x1 * x1 + x2 * x2)
    var residual = norm - (definition.yield_1 + committed.alpha * hiso)
    if residual < 0.0:
        response.tangent = definition.initial_tangent()
        return response^
    var dl = residual / (e + hkin + hiso)
    var n1 = x1 / norm
    var n2 = x2 / norm
    var a = e * (e / (hiso + hkin + e))
    var b = e * (e * dl / norm)
    response.tangent[0] = (e - b) + (b - a) * n1 * n1
    response.tangent[7] = (e - b) + (b - a) * n2 * n2
    response.tangent[1] = (b - a) * n1 * n2
    response.tangent[6] = response.tangent[1]
    var dp1 = n1 * dl
    var dp2 = n2 * dl
    response.force[0] -= e * dp1
    response.force[1] -= e * dp2
    trial = BidirectionalHistory(
        committed.plastic1 + dp1,
        committed.plastic2 + dp2,
        committed.backstress1 + hkin * dp1,
        committed.backstress2 + hkin * dp2,
        committed.alpha + dl,
    )
    return response^
