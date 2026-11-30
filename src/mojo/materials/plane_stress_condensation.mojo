from std.math import sqrt

from materials.j2_plasticity import J2Tangent, J2Vector
from sections.nd_fiber import invert_section_matrix


def plane_stress_inverse(tangent: J2Tangent, membrane_only: Bool) -> J2Tangent:
    var inverse = J2Tangent(fill=0.0)
    if not membrane_only:
        inverse[0] = 1.0 / tangent[14]
        return inverse^
    var constrained = [2, 4, 5]
    var block = J2Tangent(fill=0.0)
    for i in range(3):
        for j in range(3):
            block[6 * i + j] = tangent[6 * constrained[i] + constrained[j]]
    _ = invert_section_matrix(block, 3, inverse)
    return inverse^


def update_plane_stress_strains(
    stress: J2Vector, inverse: J2Tangent, mut strain: J2Vector, membrane_only: Bool
) -> Float64:
    var constrained = [2, 4, 5]
    var count = 3 if membrane_only else 1
    var norm = 0.0
    for i in range(count):
        var delta = 0.0
        for j in range(count):
            delta += inverse[6 * i + j] * stress[constrained[j]]
        strain[constrained[i]] -= delta
        norm += stress[constrained[i]] * stress[constrained[i]]
    return sqrt(norm) if membrane_only else abs(stress[2])


def condense_plane_stress_tangent(mut tangent: J2Tangent, inverse: J2Tangent, membrane_only: Bool):
    var constrained = [2, 4, 5]
    var active = [0, 1, 3, 4, 5]
    var count = 3 if membrane_only else 1
    for i in range(3 if membrane_only else 5):
        var row = active[i]
        for j in range(3 if membrane_only else 5):
            var col = active[j]
            var correction = 0.0
            for k in range(count):
                var factor = 0.0
                for l in range(count):
                    factor += inverse[6 * k + l] * tangent[6 * constrained[l] + col]
                correction += tangent[6 * row + constrained[k]] * factor
            tangent[6 * row + col] -= correction
