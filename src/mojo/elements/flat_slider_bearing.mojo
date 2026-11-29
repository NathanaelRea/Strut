from std.math import sqrt
from elements.bearing_state import BearingHistory, BearingLaw, BearingShear, BearingVector
from elements.friction_model import FrictionModel
from elements.sliding_bearing import update_sliding_shear


def update_flat_slider(
    law: BearingLaw,
    model: FrictionModel,
    shear_count: Int,
    velocity: BearingVector,
    local: BearingVector,
    mut history: BearingHistory,
    sliding_at_node_j: Bool = False,
) -> Bool:
    var rotation_offset = 0
    if sliding_at_node_j:
        rotation_offset = 3 if shear_count == 1 else 6
    var rotations: BearingShear = [-local[rotation_offset + 2], 0.0]
    var speed = abs(velocity[1])
    if shear_count == 2:
        rotations = [-local[rotation_offset + 5], local[rotation_offset + 4]]
        speed = sqrt(velocity[1] * velocity[1] + velocity[2] * velocity[2])
    return update_sliding_shear(
        law,
        model,
        shear_count,
        speed,
        BearingShear(fill=0),
        rotations,
        history,
        True,
        sliding_at_node_j,
    )
