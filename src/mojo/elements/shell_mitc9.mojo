"""Reference geometry for the OpenSees nine-node shell."""

from std.collections import Array, List
from std.math import sqrt
from elements.utils import _cross, _dot, _normalize


comptime SHELL9_DOFS = 54
comptime SHELL9_POINTS = 9


@fieldwise_init
struct ShellMITC9Point(Copyable, Movable):
    var b: Array[Float64, 8 * SHELL9_DOFS]
    var drill: Array[Float64, SHELL9_DOFS]
    var shape: Array[Float64, 9]
    var volume: Float64


def shell_mitc9_geometry(
    x: List[Float64], y: List[Float64], z: List[Float64]
) -> List[ShellMITC9Point]:
    var (g1x, g1y, g1z) = _normalize(
        0.5 * (x[2] + x[1] - x[3] - x[0]),
        0.5 * (y[2] + y[1] - y[3] - y[0]),
        0.5 * (z[2] + z[1] - z[3] - z[0]),
    )
    var vx = 0.5 * (x[3] + x[2] - x[1] - x[0])
    var vy = 0.5 * (y[3] + y[2] - y[1] - y[0])
    var vz = 0.5 * (z[3] + z[2] - z[1] - z[0])
    var alpha = _dot(vx, vy, vz, g1x, g1y, g1z)
    var (g2x, g2y, g2z) = _normalize(vx - alpha * g1x, vy - alpha * g1y, vz - alpha * g1z)
    var (g3x, g3y, g3z) = _cross(g1x, g1y, g1z, g2x, g2y, g2z)
    var g1: Array[Float64, 3] = [g1x, g1y, g1z]
    var g2: Array[Float64, 3] = [g2x, g2y, g2z]
    var g3: Array[Float64, 3] = [g3x, g3y, g3z]
    var local_x = Array[Float64, 9](fill=0.0)
    var local_y = Array[Float64, 9](fill=0.0)
    for i in range(9):
        local_x[i] = _dot(x[i], y[i], z[i], g1x, g1y, g1z)
        local_y[i] = _dot(x[i], y[i], z[i], g2x, g2y, g2z)

    # Node ordering is corners, edge midpoints, then center. The same
    # tensor-product basis is evaluated in OpenSees Gauss-point order.
    var si: Array[Int, 9] = [0, 2, 2, 0, 1, 2, 1, 0, 1]
    var ti: Array[Int, 9] = [0, 0, 2, 2, 0, 1, 2, 1, 1]
    var gs: Array[Int, 9] = [0, 1, 2, 2, 2, 1, 0, 0, 1]
    var gt: Array[Int, 9] = [0, 0, 0, 1, 2, 2, 2, 1, 1]
    var gauss = sqrt(3.0) / sqrt(5.0)
    var coordinates: Array[Float64, 3] = [-gauss, 0.0, gauss]
    var weights: Array[Float64, 3] = [5.0, 8.0, 5.0]
    var result: List[ShellMITC9Point] = []
    for gp in range(SHELL9_POINTS):
        var s = coordinates[gs[gp]]
        var t = coordinates[gt[gp]]
        var ns: Array[Float64, 3] = [0.5 * s * (s - 1), 1 - s * s, 0.5 * s * (s + 1)]
        var nt: Array[Float64, 3] = [0.5 * t * (t - 1), 1 - t * t, 0.5 * t * (t + 1)]
        var ds: Array[Float64, 3] = [s - 0.5, -2 * s, s + 0.5]
        var dt: Array[Float64, 3] = [t - 0.5, -2 * t, t + 0.5]
        var point = ShellMITC9Point(
            Array[Float64, 8 * SHELL9_DOFS](fill=0.0),
            Array[Float64, SHELL9_DOFS](fill=0.0),
            Array[Float64, 9](fill=0.0),
            0.0,
        )
        var dn_ds = Array[Float64, 9](fill=0.0)
        var dn_dt = Array[Float64, 9](fill=0.0)
        var dx_ds = 0.0
        var dx_dt = 0.0
        var dy_ds = 0.0
        var dy_dt = 0.0
        for i in range(9):
            point.shape[i] = ns[si[i]] * nt[ti[i]]
            dn_ds[i] = ds[si[i]] * nt[ti[i]]
            dn_dt[i] = ns[si[i]] * dt[ti[i]]
            dx_ds += local_x[i] * dn_ds[i]
            dx_dt += local_x[i] * dn_dt[i]
            dy_ds += local_y[i] * dn_ds[i]
            dy_dt += local_y[i] * dn_dt[i]
        var jac = dx_ds * dy_dt - dx_dt * dy_ds
        point.volume = jac * (weights[gs[gp]] * weights[gt[gp]] / 81.0)
        for i in range(9):
            var dx = (dn_ds[i] * dy_dt - dn_dt[i] * dy_ds) / jac
            var dy = (dn_dt[i] * dx_ds - dn_ds[i] * dx_dt) / jac
            var n = point.shape[i]
            for axis in range(3):
                var u = 6 * i + axis
                var r = u + 3
                point.b[u] = dx * g1[axis]
                point.b[SHELL9_DOFS + u] = dy * g2[axis]
                point.b[2 * SHELL9_DOFS + u] = dy * g1[axis] + dx * g2[axis]
                point.b[3 * SHELL9_DOFS + r] = -dx * g2[axis]
                point.b[4 * SHELL9_DOFS + r] = dy * g1[axis]
                point.b[5 * SHELL9_DOFS + r] = dx * g1[axis] - dy * g2[axis]
                point.b[6 * SHELL9_DOFS + u] = dx * g3[axis]
                point.b[7 * SHELL9_DOFS + u] = dy * g3[axis]
                point.b[6 * SHELL9_DOFS + r] = n * g2[axis]
                point.b[7 * SHELL9_DOFS + r] = -n * g1[axis]
                point.drill[u] = 0.5 * (dx * g2[axis] - dy * g1[axis])
                point.drill[r] = -n * g3[axis]
        result.append(point^)
    return result^
