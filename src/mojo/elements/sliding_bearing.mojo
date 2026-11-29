from std.math import pow, sqrt
from elements.bearing_state import BearingHistory, BearingLaw, BearingShear
from elements.friction_model import FrictionModel, friction_response


def update_sliding_shear(
    law: BearingLaw,
    model: FrictionModel,
    shear_count: Int,
    surface_speed: Float64,
    radii: BearingShear,
    rotations: BearingShear,
    mut history: BearingHistory,
    flat: Bool,
    clamp_planar_normal: Bool = False,
) -> Bool:
    var iteration = 0
    var limit = law.iterations
    if flat or shear_count == 2:
        limit += 1
    while True:
        var old: BearingShear = [history.force[1], history.force[2] if shear_count == 2 else 0.0]
        var normal = -history.force[0]
        if not flat:
            for i in range(shear_count):
                normal += old[i] / radii[i] * history.displacement[i + 1]
        for i in range(shear_count):
            normal += old[i] * rotations[i]
        if (shear_count == 2 or clamp_planar_normal) and not (normal > 0.0):
            normal = 0.0
        var yield_force = friction_response(
            model, normal, surface_speed, history.friction_interval
        ).force
        var trial = BearingShear(fill=0)
        var k0 = BearingShear(fill=law.stiffness)
        var k2 = BearingShear(fill=0)
        for i in range(shear_count):
            if not flat:
                k2[i] = normal / radii[i]
                k0[i] -= k2[i]
            trial[i] = k0[i] * (history.displacement[i + 1] - history.committed_internal[i])
        var norm = abs(trial[0])
        if shear_count == 2:
            norm = sqrt(trial[0] * trial[0] + trial[1] * trial[1])
        var residual = norm - yield_force
        history.shear_tangent[0][1] = 0.0
        history.shear_tangent[1][0] = 0.0
        for i in range(shear_count):
            var force = trial[i]
            var tangent = law.stiffness
            if residual > 0.0:
                history.internal[i] = (
                    history.committed_internal[i] + (residual / k0[i]) * trial[i] / norm
                )
                force = yield_force * trial[i] / norm
                tangent = k2[i]
                if shear_count == 2:
                    var other = trial[1 - i]
                    tangent += yield_force * k0[i] * other * other / pow(norm, 3.0)
                    history.shear_tangent[i][1 - i] = (
                        -yield_force * k0[1 - i] * other * trial[i] / pow(norm, 3.0)
                    )
            history.force[i + 1] = (
                force + k2[i] * history.displacement[i + 1] + normal * rotations[i]
            )
            history.shear_tangent[i][i] = tangent
        var error = abs(history.force[1] - old[0])
        if shear_count == 2:
            var dy = history.force[1] - old[0]
            var dz = history.force[2] - old[1]
            error = sqrt(dy * dy + dz * dz)
        iteration += 1
        if not (error >= law.tolerance) or iteration >= limit:
            return iteration < law.iterations
