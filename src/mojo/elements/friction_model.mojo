from std.collections import List
from std.math import cosh, exp, pow, tanh


struct FrictionModelTag:
    comptime Coulomb = 1
    comptime VelDependent = 2
    comptime VelPressureDep = 3
    comptime VelNormalFrcDep = 4
    comptime VelDepMultiLinear = 5


@fieldwise_init
struct FrictionModel(Copyable, Movable):
    var kind: Int
    var parameters: Array[Float64, 8]
    var velocities: List[Float64]
    var coefficients: List[Float64]

    def __init__(out self, kind: Int = 0):
        self = FrictionModel(kind, Array[Float64, 8](fill=0), [], [])


@fieldwise_init
struct FrictionResponse(ImplicitlyCopyable):
    var coefficient: Float64
    var force: Float64
    var normal_tangent: Float64
    var velocity_tangent: Float64


def friction_response(
    model: FrictionModel, normal: Float64, velocity: Float64, mut interval: Int
) -> FrictionResponse:
    ref p = model.parameters
    var speed = abs(velocity)
    var mu = p[0]
    var dmu_dn = 0.0
    var dmu_dv = 0.0
    if model.kind == FrictionModelTag.VelDepMultiLinear:
        ref points = model.velocities
        var last = len(points) - 2
        if speed >= points[interval + 1]:
            while interval < last and speed >= points[interval + 1]:
                interval += 1
        elif speed < points[interval]:
            while interval > 0 and speed <= points[interval]:
                interval -= 1
        var mu1 = model.coefficients[interval]
        var mu2 = model.coefficients[interval + 1]
        dmu_dv = (mu2 - mu1) / (points[interval + 1] - points[interval])
        mu = mu1 + dmu_dv * (speed - points[interval])
    elif model.kind != FrictionModelTag.Coulomb:
        var slow = p[0]
        var fast = p[1]
        var rate = p[2]
        if model.kind == FrictionModelTag.VelPressureDep:
            if normal > 0.0:
                fast -= p[3] * tanh(p[4] * normal / p[2])
            rate = p[5]
        elif model.kind == FrictionModelTag.VelNormalFrcDep:
            slow = p[0] * pow(normal, p[1] - 1.0)
            fast = p[2] * pow(normal, p[3] - 1.0)
            rate = p[4] + p[5] * normal + p[6] * pow(normal, 2.0)

        var exponential = exp(-rate * speed)
        var difference = (fast - slow) * exponential
        mu = fast - difference
        if speed != 0.0:
            dmu_dv = rate * velocity / speed * difference
        if model.kind == FrictionModelTag.VelPressureDep:
            dmu_dn = p[3] * p[4] / p[2] / pow(cosh(p[4] * normal / p[2]), 2.0) * (exponential - 1.0)
        elif model.kind == FrictionModelTag.VelNormalFrcDep:
            var cap = p[7] * fast
            if mu > cap or normal <= 0.0:
                mu = cap
            var slow_tangent = p[0] * (p[1] - 1.0) * pow(normal, p[1] - 2.0)
            var fast_tangent = p[2] * (p[3] - 1.0) * pow(normal, p[3] - 2.0)
            dmu_dn = (
                fast_tangent
                - (fast_tangent - slow_tangent) * exponential
                + ((p[5] + 2.0 * p[6] * normal) * speed * difference)
            )
    var normal_tangent = 0.0
    if normal >= 0.0:
        normal_tangent = mu
        if (
            model.kind == FrictionModelTag.VelPressureDep
            or model.kind == FrictionModelTag.VelNormalFrcDep
        ):
            normal_tangent += dmu_dn * normal
    if normal > 0.0:
        return FrictionResponse(mu, mu * normal, normal_tangent, dmu_dv * normal)
    return FrictionResponse(mu, 0.0, normal_tangent, 0.0)
