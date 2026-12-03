"""Two-node updated-Lagrangian elastic beam."""

from std.collections import List
from std.math import atan, sqrt

comptime GnlVector = Array[Float64, 6]
comptime GnlMatrix = Array[GnlVector, 6]


def gnl_local_vector(u: GnlVector, c: Float64, s: Float64) -> GnlVector:
    var result = u.copy()
    for j in [0, 3]:
        result[j] = c * u[j] + s * u[j + 1]
        result[j + 1] = c * u[j + 1] - s * u[j]
    return result^


def gnl_global_force(local: GnlVector, dx: Float64, dy: Float64) -> List[Float64]:
    var length = sqrt(dx * dx + dy * dy)
    var force = gnl_local_vector(local, dx / length, -dy / length)
    var values: List[Float64] = []
    for i in range(6):
        values.append(force[i])
    return values^


def gnl_stiffness(ea: Float64, ei: Float64, length: Float64, p: Float64) -> GnlMatrix:
    var ea_l = ea / length + p / length
    var ei_l = ei / length
    var shear = (12.0 / (length * length)) * ei_l + 1.2 * p / length
    var coupled = (6.0 / length) * ei_l + p / 10.0
    var diagonal = 4.0 * ei_l + 2.0 * p * length / 15.0
    var cross = 2.0 * ei_l - p * length / 30.0
    return [
        [ea_l, 0.0, 0.0, -ea_l, 0.0, 0.0],
        [0.0, shear, coupled, 0.0, -shear, coupled],
        [0.0, coupled, diagonal, 0.0, -coupled, cross],
        [-ea_l, 0.0, 0.0, ea_l, 0.0, 0.0],
        [0.0, -shear, -coupled, 0.0, shear, -coupled],
        [0.0, coupled, cross, 0.0, -coupled, diagonal],
    ]


def gnl_response(
    ea: Float64,
    ei: Float64,
    dx: Float64,
    dy: Float64,
    linear: Bool,
    u: GnlVector,
    mut history: List[GnlVector],
    initial: Bool,
    form_tangent: Bool,
) -> Tuple[List[Float64], List[Float64]]:
    ref committed_u = history[1]
    ref committed_force = history[3]
    var old_dx = dx
    var old_dy = dy
    var new_dx = dx
    var new_dy = dy
    if not linear:
        old_dx += committed_u[3] - committed_u[0]
        old_dy += committed_u[4] - committed_u[1]
        new_dx += u[3] - u[0]
        new_dy += u[4] - u[1]
    var old_length = sqrt(old_dx * old_dx + old_dy * old_dy)
    var local = gnl_stiffness(ea, ei, old_length, 0.0 if linear else committed_force[3])
    var increment = GnlVector(fill=0.0)
    for i in range(6):
        increment[i] = u[i] - committed_u[i]
    increment = gnl_local_vector(increment, old_dx / old_length, old_dy / old_length)
    if not linear:
        var axial = increment[3] - increment[0]
        var transverse = increment[4] - increment[1]
        var rotation = atan(transverse / (old_length + axial))
        increment = [
            0.0,
            0.0,
            increment[2] - rotation,
            axial + (axial * axial + transverse * transverse) / (2.0 * old_length),
            0.0,
            increment[5] - rotation,
        ]
    var force = committed_force.copy()
    for i in range(6):
        var change = 0.0
        for j in range(6):
            change += local[i][j] * increment[j]
        force[i] += change
    history[0] = u.copy()
    history[2] = force.copy()
    var global_force = gnl_global_force(force, new_dx, new_dy)
    var tangent: List[Float64] = []
    if form_tangent:
        var tangent_dx = dx if initial else new_dx
        var tangent_dy = dy if initial else new_dy
        var length = sqrt(tangent_dx * tangent_dx + tangent_dy * tangent_dy)
        var c = tangent_dx / length
        var s = tangent_dy / length
        if initial:
            local = gnl_stiffness(ea, ei, length, 0.0)
        var transform: GnlMatrix = [
            [c, s, 0.0, 0.0, 0.0, 0.0],
            [-s, c, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c, s, 0.0],
            [0.0, 0.0, 0.0, -s, c, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
        tangent.resize(36, 0.0)
        for j in range(6):
            var column = GnlVector(fill=0.0)
            for k in range(6):
                for l in range(6):
                    column[k] += local[k][l] * transform[l][j]
            for i in range(j + 1):
                var value = 0.0
                for k in range(6):
                    value += transform[k][i] * column[k]
                tangent[6 * i + j] = value
                tangent[6 * j + i] = value
    return (global_force^, tangent^)
