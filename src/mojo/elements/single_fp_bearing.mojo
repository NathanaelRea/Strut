from std.math import sqrt
from elements.bearing_state import BearingHistory, BearingLaw, BearingVector, BearingShear
from elements.friction_model import FrictionModel
from elements.sliding_bearing import update_sliding_shear


def update_single_fp(
    law: BearingLaw,
    model: FrictionModel,
    shear_count: Int,
    velocity: BearingVector,
    local: BearingVector,
    mut history: BearingHistory,
) -> Bool:
    var uy = history.displacement[1]
    var uz = history.displacement[2]
    var radius = law.radius
    var radii = BearingShear(fill=radius)
    var rotations: BearingShear = [-local[2], 0.0]
    var vertical_velocity = velocity[1] / radius * uy
    var speed = sqrt(vertical_velocity * vertical_velocity + velocity[1] * velocity[1])
    if shear_count == 2:
        rotations = [-local[5], local[4]]
        radii = [sqrt(radius * radius - uz * uz), sqrt(radius * radius - uy * uy)]
        vertical_velocity = velocity[1] / radii[0] * uy + velocity[2] / radii[1] * uz
        speed = sqrt(
            vertical_velocity * vertical_velocity
            + velocity[1] * velocity[1]
            + velocity[2] * velocity[2]
        )
    return update_sliding_shear(law, model, shear_count, speed, radii, rotations, history, False)


def single_fp_axial_displacement(
    law: BearingLaw, displacement: BearingVector, shear_count: Int
) -> Float64:
    if not law.include_vertical:
        return displacement[0]
    var uy = displacement[1]
    var squared = law.radius * law.radius - uy * uy
    if shear_count == 2:
        var uz = displacement[2]
        squared -= uz * uz
    return displacement[0] - (law.radius - sqrt(squared))
