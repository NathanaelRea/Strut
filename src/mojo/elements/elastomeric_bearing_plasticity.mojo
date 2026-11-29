from std.math import pow, sqrt
from elements.bearing_state import BearingHistory, BearingLaw, BearingShear, bearing_sign


def update_elastomeric_plasticity(law: BearingLaw, shear_count: Int, mut history: BearingHistory):
    var k0 = (1.0 - law.alpha1) * law.stiffness
    var k2 = law.alpha1 * law.stiffness
    var k3 = law.alpha2 * law.stiffness
    var trial = BearingShear(fill=0)
    for i in range(shear_count):
        trial[i] = k0 * (history.displacement[i + 1] - history.committed_internal[i])
    var norm = abs(trial[0])
    if shear_count == 2:
        norm = sqrt(trial[0] * trial[0] + trial[1] * trial[1])
    var yield_residual = norm - law.yield_force
    history.shear_tangent[0][1] = 0.0
    history.shear_tangent[1][0] = 0.0
    for i in range(shear_count):
        var displacement = history.displacement[i + 1]
        var force = trial[i]
        var tangent = k0
        if yield_residual > 0.0:
            var increment = yield_residual / k0
            history.internal[i] = history.committed_internal[i] + increment * trial[i] / norm
            force = law.yield_force * trial[i] / norm
            tangent = 0.0
            if shear_count == 2:
                var other = trial[1 - i]
                tangent = law.yield_force * k0 * other * other / pow(norm, 3.0)
        history.force[i + 1] = (
            force
            + k2 * displacement
            + k3 * bearing_sign(displacement) * pow(abs(displacement), law.exponent)
        )
        history.shear_tangent[i][i] = (
            tangent + k2 + k3 * law.exponent * pow(abs(displacement), law.exponent - 1.0)
        )
    if shear_count == 2 and yield_residual > 0.0:
        var coupling = -law.yield_force * k0 * trial[0] * trial[1] / pow(norm, 3.0)
        history.shear_tangent[0][1] = coupling
        history.shear_tangent[1][0] = coupling
