"""Consistent translational mass for shell elements."""

from std.collections import Array, List
from std.math import sqrt


@fieldwise_init
struct ShellMass(ImplicitlyCopyable, Movable):
    var element: Int
    var dofs: Array[Int, 4]
    var weights: Array[Float64, 16]
    var node_count: Int
    var rho_area: Float64

    def __init__(out self, *, copy: Self):
        self.element = copy.element
        self.dofs = copy.dofs.copy()
        self.weights = copy.weights.copy()
        self.node_count = copy.node_count
        self.rho_area = copy.rho_area


def shell_quad_mass(
    x: List[Float64], y: List[Float64], z: List[Float64], rho_area: Float64
) -> Array[Float64, 16]:
    # The determinant projected onto the ShellMITC4 reference plane equals
    # the dot product of its unit normal with the natural-coordinate tangents.
    var ax = x[2] + x[1] - x[3] - x[0]
    var ay = y[2] + y[1] - y[3] - y[0]
    var az = z[2] + z[1] - z[3] - z[0]
    var bx = x[3] + x[2] - x[1] - x[0]
    var by = y[3] + y[2] - y[1] - y[0]
    var bz = z[3] + z[2] - z[1] - z[0]
    var nx = ay * bz - az * by
    var ny = az * bx - ax * bz
    var nz = ax * by - ay * bx
    return _shell_quad_mass_projected(x, y, z, rho_area, nx, ny, nz)


def _shell_quad_mass_projected(
    x: List[Float64],
    y: List[Float64],
    z: List[Float64],
    rho_area: Float64,
    nx: Float64,
    ny: Float64,
    nz: Float64,
) -> Array[Float64, 16]:
    var ax = x[2] + x[1] - x[3] - x[0]
    var ay = y[2] + y[1] - y[3] - y[0]
    var az = z[2] + z[1] - z[3] - z[0]
    var bx = x[3] + x[2] - x[1] - x[0]
    var by = y[3] + y[2] - y[1] - y[0]
    var bz = z[3] + z[2] - z[1] - z[0]
    var scale = rho_area / (16.0 * sqrt(nx * nx + ny * ny + nz * nz))
    var cx = x[0] - x[1] + x[2] - x[3]
    var cy = y[0] - y[1] + y[2] - y[3]
    var cz = z[0] - z[1] + z[2] - z[3]
    var g = 1.0 / sqrt(3.0)
    var weights = Array[Float64, 16](fill=0.0)
    for s in [-g, g]:
        for t in [-g, g]:
            var dx = ax + cx * t
            var dy = ay + cy * t
            var dz = az + cz * t
            var ex = bx + cx * s
            var ey = by + cy * s
            var ez = bz + cz * s
            var weight = scale * (
                nx * (dy * ez - dz * ey) + ny * (dz * ex - dx * ez) + nz * (dx * ey - dy * ex)
            )
            var shape: List[_] = [
                0.25 * (1.0 - s) * (1.0 - t),
                0.25 * (1.0 + s) * (1.0 - t),
                0.25 * (1.0 + s) * (1.0 + t),
                0.25 * (1.0 - s) * (1.0 + t),
            ]
            for i in range(4):
                for j in range(4):
                    weights[4 * i + j] += weight * shape[i] * shape[j]
    return weights^


def shell_triangle_mass(area: Float64, rho_area: Float64) -> Array[Float64, 16]:
    var weights = Array[Float64, 16](fill=0.0)
    var scale = rho_area * area / 12.0
    for i in range(3):
        for j in range(3):
            weights[4 * i + j] = scale
        weights[5 * i] = 2.0 * scale
    return weights^
