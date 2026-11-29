from std.collections import Array
from std.math import atan, cos, exp, sin, sqrt

from materials.j2_plasticity import J2Vector, J2Tangent
from materials.plastic_damage_concrete import (
    PlasticDamageConcrete,
    ConcreteDamageHistory,
    ConcreteDamageTrial,
)

comptime PlaneVector = Array[Float64, 3]
comptime PlaneMatrix = Array[Float64, 9]
comptime PlanePrincipals = Array[Float64, 2]


def _component(i: Int) -> Int:
    return 3 if i == 2 else i


def _initial_tangent(mat: PlasticDamageConcrete) -> PlaneMatrix:
    var normal = mat.E / (1.0 - mat.nu * mat.nu)
    var coupling = mat.nu * mat.E / (1.0 - mat.nu * mat.nu)
    var shear = mat.E / 2.0 / (1.0 + mat.nu)
    return [normal, coupling, 0.0, coupling, normal, 0.0, 0.0, 0.0, shear]


def plane_damage_initial_tangent(mat: PlasticDamageConcrete) -> J2Tangent:
    var plane = _initial_tangent(mat)
    var tangent = J2Tangent(fill=0.0)
    for i in range(3):
        for j in range(3):
            tangent[6 * _component(i) + _component(j)] = plane[3 * i + j]
    return tangent^


def plane_damage_initial_history(mat: PlasticDamageConcrete) -> ConcreteDamageHistory:
    var history = ConcreteDamageHistory(mat)
    history.rp = mat.ft
    history.rn = (-mat.compression_factor() + sqrt(2.0)) * mat.fc / sqrt(3.0)
    return history^


def plane_damage_trial(
    mat: PlasticDamageConcrete, committed: ConcreteDamageHistory, strain: J2Vector
) -> ConcreteDamageTrial:
    comptime TOL = 1.0e-14
    comptime CAP = 0.99999999999999
    var history = committed
    history.strain = strain.copy()
    var initial = plane_damage_initial_history(mat)
    var elastic = _initial_tangent(mat)
    var inv: PlaneMatrix = [
        1.0 / mat.E,
        -mat.nu / mat.E,
        0.0,
        -mat.nu / mat.E,
        1.0 / mat.E,
        0.0,
        0.0,
        0.0,
        1.0 / elastic[8],
    ]
    var increment = PlaneVector(fill=0.0)
    var trial = PlaneVector(fill=0.0)
    for i in range(3):
        increment[i] = strain[_component(i)] - committed.strain[_component(i)]
        for j in range(3):
            var component = _component(j)
            trial[i] += elastic[3 * i + j] * (strain[component] - committed.plastic[component])

    var difference = trial[0] - trial[1]
    var angle = 0.0
    var angle_gradient = PlaneVector(fill=0.0)
    if abs(difference) > TOL:
        angle = 0.5 * atan(2.0 * trial[2] / difference)
        var denominator = difference * difference + 4.0 * (trial[2] * trial[2])
        angle_gradient = [-trial[2] / denominator, trial[2] / denominator, difference / denominator]
    elif abs(trial[2]) > TOL:
        angle = 0.78539816339744828
        angle_gradient = [-1.0 / (4.0 * trial[2]), 1.0 / (4.0 * trial[2]), 0.0]
    if abs(angle) < TOL:
        angle = 0.0
        angle_gradient = PlaneVector(fill=0.0)
    var c = cos(angle)
    var s = sin(angle)
    var cc = c * c
    var ss = s * s
    var cs = c * s
    var principal: PlanePrincipals = [
        (trial[0] * cc + trial[1] * ss) + 2.0 * trial[2] * c * s,
        (trial[0] * ss + trial[1] * cc) - 2.0 * trial[2] * c * s,
    ]
    var positive = PlanePrincipals(fill=0.0)
    var negative = PlanePrincipals(fill=0.0)
    for i in range(2):
        negative[i] = (principal[i] - abs(principal[i])) / 2.0
        positive[i] = (principal[i] + abs(principal[i])) / 2.0
    var diff = negative[0] - negative[1]
    var tau_oct = sqrt(diff * diff + negative[1] * negative[1] + negative[0] * negative[0]) / 3.0
    var k = mat.compression_factor()
    var compression_trial = sqrt(3.0) * (k * ((negative[0] + negative[1]) / 3.0) + tau_oct)
    var tension_trial = sqrt(
        positive[0] * positive[0]
        + positive[1] * positive[1]
        - 2.0 * mat.nu * positive[0] * positive[1]
    )
    var compression = compression_trial
    var tension = tension_trial
    var scale = 0.0
    var norm = 0.0
    var direction = PlaneVector(fill=0.0)
    var projection = 0.0
    if compression_trial - history.rn > TOL:
        norm = sqrt(trial[0] * trial[0] + trial[1] * trial[1] + 2.0 * (trial[2] * trial[2]))
        if abs(norm) >= TOL:
            for i in range(3):
                direction[i] = trial[i] / norm
                projection += direction[i] * increment[i]
        if projection > 0.0:
            scale = 1.0 - mat.beta * mat.E * projection / norm
            compression = compression_trial * scale
            tension = tension_trial * scale
            if tension - history.rp > TOL or compression - history.rn > TOL:
                for i in range(3):
                    var flow = 0.0
                    for j in range(3):
                        flow += inv[3 * i + j] * direction[j]
                    history.plastic[_component(i)] += mat.beta * mat.E * projection * flow
            else:
                scale = 0.0

    var dp_slope = 0.0
    if tension - history.rp > TOL:
        history.rp = tension
        var softening = exp(mat.Ap * (1.0 - tension / initial.rp))
        history.dp = 1.0 - initial.rp / tension * softening
        dp_slope = (initial.rp / (tension * tension) + mat.Ap / tension) * softening
        if history.dp > CAP:
            history.dp = CAP
            dp_slope = 0.0
    var dn_slope = 0.0
    if compression - history.rn > TOL:
        history.rn = compression
        var softening = exp(mat.Bn * (1.0 - sqrt(compression / initial.rn)))
        history.dn = (1.0 - sqrt(initial.rn / compression) * (1.0 - mat.An)) - mat.An * softening
        dn_slope = (1.0 - mat.An) * sqrt(initial.rn) / (
            2.0 * (compression**1.5)
        ) + mat.An * mat.Bn * softening / (2.0 * sqrt(compression * initial.rn))
        if history.dn > CAP:
            history.dn = CAP
            dn_slope = 0.0

    var principal_stress = PlanePrincipals(fill=0.0)
    var scaled_positive = positive.copy()
    var scaled_negative = negative.copy()
    for i in range(2):
        if scale > 0.0:
            scaled_positive[i] *= scale
            scaled_negative[i] *= scale
        principal_stress[i] = (1.0 - history.dn) * scaled_negative[i] + (
            1.0 - history.dp
        ) * scaled_positive[i]
    var stress = J2Vector(fill=0.0)
    stress[0] = principal_stress[0] * cc + principal_stress[1] * s * s
    stress[1] = principal_stress[0] * ss + principal_stress[1] * c * c
    stress[3] = (principal_stress[0] - principal_stress[1]) * cs

    var rotation_slope: PlanePrincipals = [
        2.0 * (trial[1] - trial[0]) * c * s + 2.0 * trial[2] * (cc - ss),
        2.0 * (trial[0] - trial[1]) * c * s + 2.0 * trial[2] * (ss - cc),
    ]
    var direct: Array[Float64, 6] = [cc, ss, 2.0 * cs, ss, cc, -2.0 * cs]
    var principal_derivative = Array[Float64, 6](fill=0.0)
    var positive_derivative = Array[Float64, 6](fill=0.0)
    var negative_derivative = Array[Float64, 6](fill=0.0)
    for i in range(2):
        for j in range(3):
            var ij = 3 * i + j
            principal_derivative[ij] = direct[ij] + rotation_slope[i] * angle_gradient[j]
            if principal[i] >= 0.0:
                positive_derivative[ij] = principal_derivative[ij]
            else:
                negative_derivative[ij] = principal_derivative[ij]

    var scale_gradient = PlaneVector(fill=0.0)
    if projection > 0.0 and scale != 0.0:
        var norm_gradient: PlaneVector = [trial[0] / norm, trial[1] / norm, 2.0 * trial[2] / norm]
        for i in range(3):
            var projection_gradient = 0.0
            var elastic_gradient = 0.0
            for j in range(3):
                var identity = 1.0 / norm if i == j else 0.0
                projection_gradient += increment[j] * (
                    identity - trial[j] * norm_gradient[i] / (norm * norm)
                )
                elastic_gradient += direction[j] * inv[3 * j + i]
            scale_gradient[i] = (
                -mat.beta * mat.E / norm * (projection_gradient + elastic_gradient)
                + mat.beta * mat.E * projection / (norm * norm) * norm_gradient[i]
            )

    var dp_gradient = PlaneVector(fill=0.0)
    var dn_gradient = PlaneVector(fill=0.0)
    for j in range(3):
        var tensile_gradient = 0.0
        var compressive_gradient = 0.0
        if tension_trial > 0.0:
            tensile_gradient = (
                positive[0] - mat.nu * positive[1]
            ) / tension_trial * positive_derivative[j] + (
                positive[1] - mat.nu * positive[0]
            ) / tension_trial * positive_derivative[
                3 + j
            ]
        if compression_trial > 0.0:
            var mean = (
                0.333333333 * negative_derivative[j] + 0.333333333 * negative_derivative[3 + j]
            )
            var oct = 0.0
            if tau_oct > 0.0:
                oct = (2.0 * negative[0] - negative[1]) / (9.0 * tau_oct) * negative_derivative[
                    j
                ] + (2.0 * negative[1] - negative[0]) / (9.0 * tau_oct) * negative_derivative[3 + j]
            compressive_gradient = sqrt(3.0) * k * mean + sqrt(3.0) * oct
        if projection > 0.0 and scale != 0.0:
            tensile_gradient = scale * tensile_gradient + tension * scale_gradient[j] / scale
            compressive_gradient = (
                scale * compressive_gradient + compression * scale_gradient[j] / scale
            )
        dp_gradient[j] = dp_slope * tensile_gradient
        dn_gradient[j] = dn_slope * compressive_gradient

    var damaged_derivative = Array[Float64, 6](fill=0.0)
    for i in range(2):
        for j in range(3):
            var ij = 3 * i + j
            var dp = positive_derivative[ij]
            var dn = negative_derivative[ij]
            if scale > 0.0:
                dp = scale * dp + positive[i] * scale_gradient[j]
                dn = scale * dn + negative[i] * scale_gradient[j]
            damaged_derivative[ij] = (
                -scaled_negative[i] * dn_gradient[j]
                - scaled_positive[i] * dp_gradient[j]
                + (1.0 - history.dn) * dn
                + (1.0 - history.dp) * dp
            )

    var gradient = PlaneMatrix(fill=0.0)
    var delta = principal_stress[0] - principal_stress[1]
    for j in range(3):
        var first = damaged_derivative[j]
        var second = damaged_derivative[3 + j]
        gradient[j] = cc * first + ss * second - 2.0 * delta * s * c * angle_gradient[j]
        gradient[3 + j] = ss * first + cc * second + 2.0 * delta * s * c * angle_gradient[j]
        gradient[6 + j] = cs * (first - second) + delta * (cc - ss) * angle_gradient[j] if abs(
            trial[2]
        ) >= 1.0e-13 else (1.0 if j == 2 else 0.0)
    var tangent = J2Tangent(fill=0.0)
    for i in range(3):
        for j in range(3):
            var stiffness = 0.0
            for k_index in range(3):
                stiffness += gradient[3 * i + k_index] * elastic[3 * k_index + j]
            tangent[6 * _component(i) + _component(j)] = stiffness + 1.0e-12 * elastic[3 * i + j]
    return ConcreteDamageTrial(history^, stress^, tangent^)
