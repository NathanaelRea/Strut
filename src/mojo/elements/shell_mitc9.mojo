"""Reference geometry for the OpenSees nine-node shell."""

from sections.shell_layered import ShellNDLayerState

from std.collections import Array, List
from std.math import sqrt
from elements.utils import _cross, _dot, _normalize
from materials import UniMaterialDef
from materials.concrete_s import ConcreteSState
from sections.shell_rebar_bank import ShellRebarStates
from sections import LayeredShellSectionDef, layered_shell_set_trial_from_offset
from sections.shell_layered_batch import layered_shell_set_trial_batch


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


comptime SHELL9_POINT_SIZE = 9 * SHELL9_DOFS + 1
comptime SHELL9_GEOMETRY_SIZE = SHELL9_POINTS * SHELL9_POINT_SIZE


def pack_shell9_geometry(points: List[ShellMITC9Point], dest: MutPointer[Float64, _]):
    for gp in range(SHELL9_POINTS):
        ref point = points[gp]
        var row = dest.unsafe_offset(gp * SHELL9_POINT_SIZE)
        for i in range(8 * SHELL9_DOFS):
            row[unsafe_offset=i] = point.b[i]
        for i in range(SHELL9_DOFS):
            row[unsafe_offset=8 * SHELL9_DOFS + i] = point.drill[i]
        row[unsafe_offset=SHELL9_POINT_SIZE - 1] = point.volume


def _shell9_dot(row: Pointer[Float64, _], u: Pointer[Float64, _]) -> Float64:
    var value = 0.0
    for i in range(SHELL9_DOFS):
        value += row[unsafe_offset=i] * u[unsafe_offset=i]
    return value


def shell9_response[
    tangent: Bool, elastic: Bool = False
](
    sec: LayeredShellSectionDef,
    definitions: Pointer[UniMaterialDef, _],
    states: ShellRebarStates,
    concrete: MutPointer[ConcreteSState, _],
    j2_states: MutPointer[ShellNDLayerState, _],
    geometry: Pointer[Float64, _],
    u: Pointer[Float64, _],
    matrix: MutPointer[Float64, _],
    force: MutPointer[Float64, _],
    dt: Float64 = 0.0,
):
    comptime if tangent:
        for i in range(SHELL9_DOFS * SHELL9_DOFS):
            matrix[unsafe_offset=i] = 0.0
    comptime if not elastic:
        for i in range(SHELL9_DOFS):
            force[unsafe_offset=i] = 0.0
    # Every point's section update comes before the sums: each update reads
    # only its own strain and states, so the order gives the same bits.
    var strains = Array[Float64, 8 * SHELL9_POINTS](fill=0.0)
    var stresses = Array[Float64, 8 * SHELL9_POINTS](fill=0.0)
    var tangents = Array[Float64, 64 * SHELL9_POINTS](fill=0.0)
    comptime if elastic:
        for gp in range(SHELL9_POINTS):
            for i in range(64):
                tangents[64 * gp + i] = sec.elastic_tangent[i]
    else:
        for gp in range(SHELL9_POINTS):
            var point = geometry.unsafe_offset(gp * SHELL9_POINT_SIZE)
            for r in range(8):
                strains[8 * gp + r] = _shell9_dot(point.unsafe_offset(r * SHELL9_DOFS), u)
        if sec.batch:
            layered_shell_set_trial_batch[tangent, SHELL9_POINTS](
                sec,
                definitions,
                states,
                concrete,
                Pointer(to=strains[0]),
                Pointer(to=stresses[0]),
                Pointer(to=tangents[0]),
            )
        else:
            for gp in range(SHELL9_POINTS):
                layered_shell_set_trial_from_offset[tangent](
                    sec,
                    definitions,
                    states.unsafe_offset(gp * len(sec.rebars)),
                    concrete.unsafe_offset(gp * len(sec.concretes)),
                    j2_states.unsafe_offset(gp * len(sec.j2_layers)),
                    Pointer(to=strains[8 * gp]),
                    Pointer(to=stresses[8 * gp]),
                    Pointer(to=tangents[64 * gp]),
                )
    for gp in range(SHELL9_POINTS):
        var point = geometry.unsafe_offset(gp * SHELL9_POINT_SIZE)
        var drill = point.unsafe_offset(8 * SHELL9_DOFS)
        var volume = point[unsafe_offset=SHELL9_POINT_SIZE - 1]
        var stress = Pointer(to=stresses[8 * gp])
        var d = Pointer(to=tangents[64 * gp])
        var tau = 0.0
        comptime if not elastic:
            tau = sec.drill_stiffness * _shell9_dot(drill, u)
        for i in range(SHELL9_DOFS):
            var left = Array[Float64, 8](fill=0.0)
            var residual = tau * drill[unsafe_offset=i]
            for r in range(8):
                var sign = -1.0 if 3 <= r and r < 6 else 1.0
                var b = sign * point[unsafe_offset=r * SHELL9_DOFS + i]
                comptime if not elastic:
                    residual += b * stress[unsafe_offset=r]
                comptime if tangent:
                    for c in range(8):
                        left[c] += b * d[unsafe_offset=8 * r + c]
            comptime if not elastic:
                force[unsafe_offset=i] += residual * volume
            comptime if tangent:
                for j in range(SHELL9_DOFS):
                    var stiffness = (
                        sec.drill_stiffness * drill[unsafe_offset=i] * drill[unsafe_offset=j]
                    )
                    for c in range(8):
                        stiffness += left[c] * point[unsafe_offset=c * SHELL9_DOFS + j]
                    matrix[unsafe_offset=i * SHELL9_DOFS + j] += stiffness * volume
