from std.math import log, pow, sqrt
from elements.bearing_state import (
    BEARING_EPSILON,
    BearingHistory,
    BearingLaw,
    BearingShear,
    BearingShearMatrix,
    bearing_sign,
)


def _spatial_correction(
    j11: Float64, j12: Float64, j21: Float64, j22: Float64, f1: Float64, f2: Float64
) -> BearingShear:
    # OpenSees' Vector / Matrix uses DGESV. For two rows this is one
    # partial-pivoting elimination followed by triangular substitution.
    var pivot = j11
    var upper = j12
    var lower = j21
    var diagonal = j22
    var rhs1 = f1
    var rhs2 = f2
    if abs(lower) > abs(pivot):
        swap(pivot, lower)
        swap(upper, diagonal)
        swap(rhs1, rhs2)
    var multiplier = lower * (1.0 / pivot)
    diagonal -= multiplier * upper
    if diagonal == 0.0:
        # DGESV skips the solve on a singular factorization. Matrix::Solve
        # initializes the result with the original right-hand side.
        return [f1, f2]
    var correction2 = (rhs2 - multiplier * rhs1) / diagonal
    return [(rhs1 - upper * correction2) / pivot, correction2]


def _evolve_planar(
    law: BearingLaw, increment: Float64, uy: Float64, mut history: BearingHistory
) -> Bool:
    var z = history.internal[0]
    var count = 0
    while True:
        var magnitude = abs(z)
        if magnitude == 0.0:
            magnitude = BEARING_EPSILON
        var factor = law.gamma + law.beta * bearing_sign(z * increment)
        var residual = (
            z
            - history.committed_internal[0]
            - increment / uy * (1.0 - pow(magnitude, law.eta) * factor)
        )
        var derivative = (
            1.0
            + increment / uy * law.eta * pow(magnitude, law.eta - 1.0) * bearing_sign(z) * factor
        )
        if abs(derivative) <= BEARING_EPSILON:
            return False
        var correction = residual / derivative
        z -= correction
        history.internal[0] = z
        count += 1
        if count >= law.iterations:
            return False
        if not (abs(correction) >= law.tolerance):
            break

    var dzdu = 1.0 - pow(abs(z), law.eta) * (law.gamma + law.beta * bearing_sign(z * increment))
    history.shear_tangent[0][0] = dzdu
    return True


def _evolve_spatial[
    modified: Bool = False
](law: BearingLaw, du1: Float64, du2: Float64, uy: Float64, mut history: BearingHistory) -> Bool:
    var z1 = history.internal[0]
    var z2 = history.internal[1]
    var norm: Float64
    var factor: Float64
    var count = 0
    while True:
        norm = sqrt(z1 * z1 + z2 * z2)
        if norm == 0.0:
            norm = BEARING_EPSILON
        var dot = z1 * du1 + z2 * du2
        factor = law.gamma + law.beta * bearing_sign(dot)
        var h = pow(norm, law.eta - 2.0) * dot * factor
        var d = pow(norm, law.eta - 4.0) * factor / uy
        var f1 = z1 - history.committed_internal[0] - 1.0 / uy * (du1 - z1 * h)
        var f2 = z2 - history.committed_internal[1] - 1.0 / uy * (du2 - z2 * h)
        var z1sq = z1 * z1
        var z2sq = z2 * z2
        var j11 = 1.0 + d * (
            z2sq * z2 * du2
            + 2.0 * z2sq * z1 * du1
            + z2 * z1sq * du2 * (law.eta - 1.0)
            + z1sq * z1 * du1 * law.eta
        )
        var j21 = (
            z2 * d * (z2sq * du1 + z1 * z2 * du2 * (law.eta - 2.0) + z1sq * du1 * (law.eta - 1.0))
        )
        var j12 = (
            z1 * d * (z1sq * du2 + z1 * z2 * du1 * (law.eta - 2.0) + z2sq * du2 * (law.eta - 1.0))
        )
        var j22 = 1.0 + d * (
            z1sq * z1 * du1
            + 2.0 * z1sq * z2 * du2
            + z1 * z2sq * du1 * (law.eta - 1.0)
            + z2sq * z2 * du2 * law.eta
        )
        if abs(j11) <= BEARING_EPSILON or abs(j22) <= BEARING_EPSILON:
            return False
        var correction = _spatial_correction(j11, j12, j21, j22, f1, f2)
        var correction1 = correction[0]
        var correction2 = correction[1]
        z1 -= correction1
        z2 -= correction2
        history.internal = [z1, z2]
        count += 1
        if count >= law.iterations:
            return False
        if not (sqrt(correction1 * correction1 + correction2 * correction2) >= law.tolerance):
            break

    comptime if not modified:
        # OpenSees uses the norm and sign from the last residual evaluation.
        var h = pow(norm, law.eta - 2.0) * factor
        var du1du2 = 0.0
        var du2du1 = 0.0
        if du1 * du2 != 0.0:
            du1du2 = du1 / du2
            du2du1 = du2 / du1
        var tangent: BearingShearMatrix = [
            [1.0 - z1 * h * (z1 + z2 * du2du1), (1.0 - z1 * z1 * h) * du1du2 - z1 * z2 * h],
            [(1.0 - z2 * z2 * h) * du2du1 - z1 * z2 * h, 1.0 - z2 * h * (z2 + z1 * du1du2)],
        ]
        for i in range(2):
            for j in range(2):
                if abs(tangent[i][j]) > 1.0:
                    tangent[i][j] = 1.0 if i == j else bearing_sign(tangent[i][j])
        history.shear_tangent = tangent^
    return True


def update_elastomeric_bouc_wen(
    law: BearingLaw, shear_count: Int, mut history: BearingHistory
) -> Bool:
    var k0 = (1.0 - law.alpha1) * law.stiffness
    var k2 = law.alpha1 * law.stiffness
    var k3 = law.alpha2 * law.stiffness
    var du1 = history.displacement[1] - history.committed_displacement[1]
    var du2 = history.displacement[2] - history.committed_displacement[2]
    var uy = law.yield_force / k0
    if shear_count == 1:
        if abs(du1) == 0.0:
            return True
        if not _evolve_planar(law, du1, uy, history):
            return False
    else:
        if sqrt(du1 * du1 + du2 * du2) <= BEARING_EPSILON:
            return True
        if not _evolve_spatial(law, du1, du2, uy, history):
            return False

    for i in range(shear_count):
        var displacement = history.displacement[i + 1]
        history.force[i + 1] = (
            law.yield_force * history.internal[i]
            + k2 * displacement
            + (k3 * bearing_sign(displacement) * pow(abs(displacement), law.exponent))
        )
        for j in range(shear_count):
            history.shear_tangent[i][j] *= k0
        history.shear_tangent[i][i] += k2
        history.shear_tangent[i][i] += (
            k3 * law.exponent * pow(abs(displacement), law.exponent - 1.0)
        )
    return True


def modified_bouc_wen_stiffness(
    shear_modulus: Float64,
    bulk_modulus: Float64,
    inner: Float64,
    outer: Float64,
    steel_thickness: Float64,
    rubber_thickness: Float64,
    layers: Int,
) -> SIMD[DType.float64, 4]:
    var area = (3.14159 / 4.0) * (outer * outer - inner * inner)
    var shape = (outer - inner) / (4.0 * rubber_thickness)
    var correction = 1.0
    if inner >= BEARING_EPSILON:
        var ratio = outer / inner
        correction = (ratio * ratio + 1.0) / ((ratio - 1.0) * (ratio - 1.0))
        correction += (1.0 + ratio) / ((1.0 - ratio) * log(ratio))
    var modulus = 1.0 / (
        1.0 / (6.0 * shear_modulus * shape * shape * correction) + (4.0 / 3.0) / bulk_modulus
    )
    var rubber_height = Float64(layers) * rubber_thickness
    var height = rubber_height + Float64(layers - 1) * steel_thickness
    var area_moment = (3.14159 / 64.0) * (pow(outer, 4.0) - pow(inner, 4.0))
    var adjusted = area_moment * height / rubber_height
    return SIMD[DType.float64, 4](
        area * modulus / rubber_height,
        shear_modulus * (2.0 * adjusted) / height,
        (modulus / 3.0) * adjusted / height,
        area,
    )


def update_modified_bouc_wen(
    law: BearingLaw,
    pressure: Float64,
    pressure_scale: Float64,
    pressure_constant: Float64,
    temperature_scale: Float64,
    mut history: BearingHistory,
) -> Bool:
    var du1 = history.displacement[1] - history.committed_displacement[1]
    var du2 = history.displacement[2] - history.committed_displacement[2]
    if sqrt(du1 * du1 + du2 * du2) == 0.0:
        return True
    var scale = temperature_scale * (pressure_scale * log(abs(pressure)) + pressure_constant)
    var stiffness = law.stiffness * scale
    var k0 = (1.0 - law.alpha1) * stiffness
    var k2 = law.alpha1 * stiffness
    var k3 = law.alpha2 * stiffness
    var q_yield = (
        1.0 - law.alpha1 - law.alpha2 * pow(law.yield_force / stiffness, law.exponent - 1.0)
    ) * law.yield_force
    if not _evolve_spatial[True](law, du1, du2, q_yield / k0, history):
        return False
    var increments: BearingShear = [du1, du2]
    for i in range(2):
        var dz = history.internal[i] - history.committed_internal[i]
        var displacement = history.displacement[i + 1]
        history.force[i + 1] = (
            q_yield * history.internal[i]
            + k2 * displacement
            + k3 * bearing_sign(displacement) * pow(abs(displacement), law.exponent)
        )
        for j in range(2):
            if abs(increments[j]) > 0.0:
                history.bouc_wen_secant[i][j] = dz / increments[j]
            history.shear_tangent[i][j] = q_yield * history.bouc_wen_secant[i][j]
        history.shear_tangent[i][i] += k2 + k3 * law.exponent * pow(
            abs(displacement), law.exponent - 1.0
        )
    return True
