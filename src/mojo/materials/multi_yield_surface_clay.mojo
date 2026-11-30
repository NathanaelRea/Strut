from std.math import sqrt

from materials.multi_yield import SoilTangent, SoilVector, _dot, _equivalent


# OpenSees resets this derivative at the start of every subincrement.
def clay_predictor_tangent(shear: Float64) -> SoilTangent:
    var tangent = SoilTangent(fill=0.0)
    for i in range(3):
        tangent[7 * i] = 2.0 * shear
        tangent[7 * (i + 3)] = shear
    return tangent


def clay_correction_tangent(
    mut tangent: SoilTangent,
    offset: SoilVector,
    contact_offset: SoilVector,
    difference: SoilVector,
    normal: SoilVector,
    size: Float64,
    elastic: Float64,
    hardening: Float64,
    crossing_factor: Float64,
    loading: Float64,
):
    var equivalent = _equivalent(offset)
    var normal_scale = 1.0 / sqrt(_dot(contact_offset, contact_offset))
    for col in range(6):
        var derivative = SoilVector(fill=0.0)
        for row in range(6):
            derivative[row] = tangent[6 * row + col]
        var equivalent_derivative = _dot(offset, derivative) * (3.0 / (2.0 * equivalent))
        var contact_derivative = SoilVector(fill=0.0)
        for row in range(6):
            contact_derivative[row] = derivative[row] * (size / equivalent) - (
                offset[row] * equivalent_derivative * (size / equivalent / equivalent)
            )
        var radial = _dot(contact_offset, contact_derivative)
        var normal_derivative = SoilVector(fill=0.0)
        var difference_derivative = SoilVector(fill=0.0)
        for row in range(6):
            normal_derivative[row] = (
                contact_offset[row] * radial * (-normal_scale * normal_scale * normal_scale)
                + normal_scale * contact_derivative[row]
            )
            difference_derivative[row] = derivative[row] - contact_derivative[row]
        var loading_derivative = (
            (_dot(difference, normal_derivative) + _dot(normal, difference_derivative))
            / (elastic + hardening)
            * crossing_factor
        )
        for row in range(6):
            tangent[6 * row + col] -= elastic * normal[row] * loading_derivative
            tangent[6 * row + col] -= elastic * loading * normal_derivative[row]


def clay_total_tangent(mut tangent: SoilTangent, bulk: Float64):
    for row in range(6):
        var trace = tangent[6 * row] + tangent[6 * row + 1] + tangent[6 * row + 2]
        for col in range(3):
            tangent[6 * row + col] -= trace / 3.0
            if row < 3:
                tangent[6 * row + col] += bulk
