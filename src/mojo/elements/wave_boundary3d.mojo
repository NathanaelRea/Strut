from std.collections import List
from std.math import sqrt
from std.os import abort
from elements.continuum import ContinuumVector, _quadrilateral_shape
from elements.fluid_structure2d import AcousticMatrices


@fieldwise_init
struct ViscousBoundary3DProperties(ImplicitlyCopyable, Movable):
    var compression_modulus: Float64
    var shear_modulus: Float64
    var density: Float64
    var radius: Float64
    var alpha_normal: Float64
    var alpha_tangent: Float64


def _wave_surface_normal(
    points: List[ContinuumVector],
    r: Float64,
    s: Float64,
) -> ContinuumVector:
    var a = ContinuumVector(0.0)
    var b = ContinuumVector(0.0)
    for i in range(4):
        var shape = _quadrilateral_shape(r, s, i, 4)
        a += points[i] * shape[1]
        b += points[i] * shape[2]
    return ContinuumVector(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def _normal_length(normal: ContinuumVector) -> Float64:
    var length = sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
    if length == 0.0:
        abort("wave boundary requires a nonsingular surface")
    return length


def spatial_acoustic_interface(points: List[ContinuumVector]) -> AcousticMatrices:
    var result = AcousticMatrices(16)
    var gauss = 0.5773502691896258
    for r in [-gauss, gauss]:
        for s in [-gauss, gauss]:
            var normal = _wave_surface_normal(points, r, s)
            for i in range(4):
                var ni = _quadrilateral_shape(r, s, i, 4)[0]
                for j in range(4):
                    var nij = ni * _quadrilateral_shape(r, s, j, 4)[0]
                    for d in range(3):
                        var u = 3 * i + d
                        var p = 12 + j
                        var value = nij * normal[d]
                        result.stiffness[16 * u + p] += value
                        result.mass[16 * p + u] -= value
    return result^


def spatial_acoustic_boundary(
    points: List[ContinuumVector],
    bulk: Float64,
    density: Float64,
) -> AcousticMatrices:
    if bulk * density <= 0.0:
        abort("AV3D4 requires positive acoustic impedance")
    var result = AcousticMatrices(4)
    var gauss = 0.5773502691896258
    var inverse_impedance = 1.0 / sqrt(bulk * density)
    for r in [-gauss, gauss]:
        for s in [-gauss, gauss]:
            var weight = _normal_length(_wave_surface_normal(points, r, s)) * inverse_impedance
            for i in range(4):
                var ni = _quadrilateral_shape(r, s, i, 4)[0]
                for j in range(4):
                    result.damping[4 * i + j] += weight * ni * _quadrilateral_shape(r, s, j, 4)[0]
    return result^


def spatial_viscous_boundary(
    points: List[ContinuumVector],
    properties: ViscousBoundary3DProperties,
) -> AcousticMatrices:
    var result = AcousticMatrices(12)
    var gauss = 0.5773502691896258
    var normal = _wave_surface_normal(points, -gauss, -gauss)
    normal /= _normal_length(normal)
    var area = 0.0
    for r in [-gauss, gauss]:
        for s in [-gauss, gauss]:
            area += _normal_length(_wave_surface_normal(points, r, s))
    var spring = properties.shear_modulus * area * 0.25 / properties.radius
    var kn = properties.alpha_normal * spring
    var kt = properties.alpha_tangent * spring
    var cn = sqrt(properties.compression_modulus * properties.density) * area * 0.25
    var ct = sqrt(properties.shear_modulus * properties.density) * area * 0.25
    for node in range(4):
        for i in range(3):
            for j in range(3):
                var projector = normal[i] * normal[j]
                var entry = 12 * (3 * node + i) + 3 * node + j
                result.stiffness[entry] = (kn - kt) * projector
                result.damping[entry] = (cn - ct) * projector
                if i == j:
                    result.stiffness[entry] += kt
                    result.damping[entry] += ct
    return result^
