from std.collections import Array, List
from std.math import abs, log
from std.os import abort
from std.utils import StaticTuple

from elements.continuum import ContinuumVector

comptime PMLCondensedProperties = StaticTuple[Float64, 11]


def form_pml_condensed_2d(
    points: List[ContinuumVector],
    p: PMLCondensedProperties,
    modes: Int,
    mut stiffness: List[Float64],
    mut mass: List[Float64],
    mut damping: List[Float64],
):
    var width = 8 + modes
    var a = abs(points[3][0] - points[0][0])
    var b = abs(points[0][1] - points[1][1])
    var x0 = points[0][0]
    var y0 = points[1][1]
    var stress_x = points[4][0]
    var stress_y = points[4][1]
    var at_side = stress_x > p[5] - 1.0e-4 or stress_x < -p[5] + 1.0e-4
    var at_bottom = stress_y < -p[6]
    if stress_y >= 0.0 or (not at_side and not at_bottom):
        abort("condensed PML stress node must lie in the absorbing layer below y=0")
    if a <= 0.0 or b <= 0.0:
        abort("condensed PML requires a nondegenerate axis-aligned rectangle")
    var lx = p[3] if at_side else 2.0 * p[5]
    if stress_x < -p[5] + 1.0e-4:
        lx = -p[3]
    var ly = -p[4] if at_bottom else p[6]
    var x_scale = 1.5 * log(1.0 / p[8]) / p[3] if at_side else 0.0
    var y_scale = 1.5 * log(1.0 / p[8]) / p[4] if at_bottom else 0.0
    var young = p[0]
    var nu = p[1]
    var rho = p[2]
    var vx = p[9] * x_scale
    var vy = p[9] * y_scale
    var alpha_x = p[7] * x_scale
    var alpha_y = p[7] * y_scale
    var a_diag = (1.0 - nu * nu) / young
    var a_off = -nu * (1.0 + nu) / young
    var a_shear = 2.0 * (1.0 + nu) / young
    var g: Array[Float64, 4] = [
        -0.8611363115940526,
        -0.3399810435848563,
        0.3399810435848563,
        0.8611363115940526,
    ]
    var w: Array[Float64, 4] = [
        0.34785484513745385,
        0.6521451548625461,
        0.6521451548625461,
        0.34785484513745385,
    ]
    for i in range(4):
        for j in range(4):
            var r = g[i]
            var s = g[j]
            var weight = 0.25 * a * b * w[i] * w[j]
            var x = (x0 + 0.5 * a * (1.0 + r)) / lx
            var y = (y0 + 0.5 * b * (1.0 + s)) / ly
            var ax = 1.0 + alpha_x * x * x
            var ay = 1.0 + alpha_y * y * y
            var bx = vx * x * x
            var by = vy * y * y
            var mk = bx * by
            var mc = ax * by + ay * bx
            var mm = ax * ay if modes == 3 else (1.0 + alpha_x * x) * (1.0 + alpha_y * y)
            var n = (
                ContinuumVector(
                    (1.0 - r) * (1.0 + s),
                    (1.0 - r) * (1.0 - s),
                    (1.0 + r) * (1.0 - s),
                    (1.0 + r) * (1.0 + s),
                )
                * 0.25
            )
            var nx = ContinuumVector(-(1.0 + s), -(1.0 - s), 1.0 - s, 1.0 + s) / (2.0 * a)
            var ny = ContinuumVector(1.0 - r, -(1.0 - r), -(1.0 + r), 1.0 + r) / (2.0 * b)
            for l in range(4):
                for h in range(4):
                    var contribution = weight * rho * n[l] * n[h]
                    for d in range(2):
                        var slot = width * (2 * l + d) + 2 * h + d
                        stiffness[slot] += contribution * mk
                        mass[slot] += contribution * mm
                        damping[slot] += contribution * mc
            for l in range(modes):
                var c_l = l if l < 3 else l - 3
                var scale_l = s if l == 3 else (r if l == 4 else 1.0)
                for h in range(modes):
                    var c_h = h if h < 3 else h - 3
                    var scale_h = s if h == 3 else (r if h == 4 else 1.0)
                    var compliance = 0.0
                    if c_l == c_h:
                        compliance = a_diag if c_l < 2 else a_shear
                    elif c_l < 2 and c_h < 2:
                        compliance = a_off
                    var value = weight * scale_l * scale_h * compliance
                    var slot = width * (8 + l) + 8 + h
                    stiffness[slot] -= value * mk
                    mass[slot] -= value * mm
                    damping[slot] -= value * mc
                for h in range(4):
                    for d in range(2):
                        if c_l != d and c_l != 2:
                            continue
                        var direction = d if c_l < 2 else 1 - d
                        var gradient = nx[h] if direction == 0 else ny[h]
                        var k = weight * scale_l * gradient * (by if direction == 0 else bx)
                        var c = weight * scale_l * gradient * (ay if direction == 0 else ax)
                        var row = 2 * h + d
                        var col = 8 + l
                        stiffness[width * row + col] += k
                        stiffness[width * col + row] += k
                        damping[width * row + col] += c
                        damping[width * col + row] += c
