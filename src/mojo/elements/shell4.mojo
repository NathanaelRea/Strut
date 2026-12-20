from std.collections import Array, List
from std.math import atan2, cos, sin, sqrt
from materials import UniMaterialDef
from materials.concrete_s import ConcreteSState
from sections.shell_layered import ShellConcreteStates, ShellNDLayerState
from std.os import abort
from std.sys import simd_width_of

from elements.utils import _cross, _dot, _normalize, _zero_matrix
from sections.shell_rebar_bank import ShellRebarStates
from sections import LayeredShellSectionDef, layered_shell_set_trial_from_offset
from sections.shell_layered_batch import layered_shell_set_trial_batch


comptime SHELL4_DOFS = 24
comptime SHELL4_MATRIX_SIZE = SHELL4_DOFS * SHELL4_DOFS
comptime SHELL4_POINT_SIZE = 8 * SHELL4_DOFS + SHELL4_DOFS + 1
comptime SHELL4_GEOMETRY_SIZE = 4 * SHELL4_POINT_SIZE
# Section scratch only: strain, stress and tangent of the four Gauss points.
# The assembler owns the displacement and output buffers.
comptime SHELL4_SCRATCH_SIZE = 4 * (8 + 8 + 64)
# Device layer sums of one Gauss point: N, M, then A, B and D row-major.
comptime SHELL4_DEVICE_TERMS = 33
comptime _WIDTH = min(8, simd_width_of[DType.float64]())


def shell4_precompute_geometry(
    x: List[Float64],
    y: List[Float64],
    z: List[Float64],
    out_geometry: MutPointer[Float64, _],
    translations: Optional[Pointer[Float64, ImmUntrackedOrigin]] = None,
):
    """Write four Gauss blocks of row-major B, a drilling row, and dvol.

    The basis is folded into B and the drilling row, so their columns already
    correspond to the global translational and rotational DOFs of each node.
    """
    if len(x) != 4 or len(y) != 4 or len(z) != 4:
        abort("shell4 requires 4 nodes")

    # Compute MITC4 basis vectors (g1, g2, g3) and local coords.
    var v1x = (x[2] + x[1] - x[3] - x[0]) * 0.5
    var v1y = (y[2] + y[1] - y[3] - y[0]) * 0.5
    var v1z = (z[2] + z[1] - z[3] - z[0]) * 0.5
    var v2x = (x[3] + x[2] - x[1] - x[0]) * 0.5
    var v2y = (y[3] + y[2] - y[1] - y[0]) * 0.5
    var v2z = (z[3] + z[2] - z[1] - z[0]) * 0.5

    if translations:
        var u = translations.value()
        v1x += (
            u[unsafe_offset=12] + u[unsafe_offset=6] - u[unsafe_offset=18] - u[unsafe_offset=0]
        ) * 0.5
        v1y += (
            u[unsafe_offset=13] + u[unsafe_offset=7] - u[unsafe_offset=19] - u[unsafe_offset=1]
        ) * 0.5
        v1z += (
            u[unsafe_offset=14] + u[unsafe_offset=8] - u[unsafe_offset=20] - u[unsafe_offset=2]
        ) * 0.5
        v2x += (
            u[unsafe_offset=18] + u[unsafe_offset=12] - u[unsafe_offset=6] - u[unsafe_offset=0]
        ) * 0.5
        v2y += (
            u[unsafe_offset=19] + u[unsafe_offset=13] - u[unsafe_offset=7] - u[unsafe_offset=1]
        ) * 0.5
        v2z += (
            u[unsafe_offset=20] + u[unsafe_offset=14] - u[unsafe_offset=8] - u[unsafe_offset=2]
        ) * 0.5

    var g1x: Float64
    var g1y: Float64
    var g1z: Float64
    (g1x, g1y, g1z) = _normalize(v1x, v1y, v1z)

    var alpha = _dot(v2x, v2y, v2z, g1x, g1y, g1z)
    v2x -= alpha * g1x
    v2y -= alpha * g1y
    v2z -= alpha * g1z

    var g2x: Float64
    var g2y: Float64
    var g2z: Float64
    (g2x, g2y, g2z) = _normalize(v2x, v2y, v2z)

    var g3x: Float64
    var g3y: Float64
    var g3z: Float64
    (g3x, g3y, g3z) = _cross(g1x, g1y, g1z, g2x, g2y, g2z)

    # Match OpenSees ShellMITC4 basis orientation without extra axis flips.

    var xl: List[List[Float64]] = []
    for _ in range(2):
        var row: List[Float64] = []
        row.resize(4, 0.0)
        xl.append(row^)
    for i in range(4):
        xl[0][i] = _dot(x[i], y[i], z[i], g1x, g1y, g1z)
        xl[1][i] = _dot(x[i], y[i], z[i], g2x, g2y, g2z)

    # MITC4 shear interpolation helpers.
    var dx34 = xl[0][2] - xl[0][3]
    var dy34 = xl[1][2] - xl[1][3]
    var dx21 = xl[0][1] - xl[0][0]
    var dy21 = xl[1][1] - xl[1][0]
    var dx32 = xl[0][2] - xl[0][1]
    var dy32 = xl[1][2] - xl[1][1]
    var dx41 = xl[0][3] - xl[0][0]
    var dy41 = xl[1][3] - xl[1][0]

    var Gm = _zero_matrix(4, 12)
    var one_over_four = 0.25
    Gm[0][0] = -0.5
    Gm[0][1] = -dy41 * one_over_four
    Gm[0][2] = dx41 * one_over_four
    Gm[0][9] = 0.5
    Gm[0][10] = -dy41 * one_over_four
    Gm[0][11] = dx41 * one_over_four

    Gm[1][0] = -0.5
    Gm[1][1] = -dy21 * one_over_four
    Gm[1][2] = dx21 * one_over_four
    Gm[1][3] = 0.5
    Gm[1][4] = -dy21 * one_over_four
    Gm[1][5] = dx21 * one_over_four

    Gm[2][3] = -0.5
    Gm[2][4] = -dy32 * one_over_four
    Gm[2][5] = dx32 * one_over_four
    Gm[2][6] = 0.5
    Gm[2][7] = -dy32 * one_over_four
    Gm[2][8] = dx32 * one_over_four

    Gm[3][6] = 0.5
    Gm[3][7] = -dy34 * one_over_four
    Gm[3][8] = dx34 * one_over_four
    Gm[3][9] = -0.5
    Gm[3][10] = -dy34 * one_over_four
    Gm[3][11] = dx34 * one_over_four

    var Ax = -xl[0][0] + xl[0][1] + xl[0][2] - xl[0][3]
    var Bx = xl[0][0] - xl[0][1] + xl[0][2] - xl[0][3]
    var Cx = -xl[0][0] - xl[0][1] + xl[0][2] + xl[0][3]

    var Ay = -xl[1][0] + xl[1][1] + xl[1][2] - xl[1][3]
    var By = xl[1][0] - xl[1][1] + xl[1][2] - xl[1][3]
    var Cy = -xl[1][0] - xl[1][1] + xl[1][2] + xl[1][3]

    var alph = atan2(Ay, Ax)
    var beta = 0.5 * 3.141592653589793 - atan2(Cx, Cy)
    var Rot = _zero_matrix(2, 2)
    Rot[0][0] = sin(beta)
    Rot[0][1] = -sin(alph)
    Rot[1][0] = -cos(beta)
    Rot[1][1] = cos(alph)

    var sg: List[_] = [-1.0 / sqrt(3.0), 1.0 / sqrt(3.0), 1.0 / sqrt(3.0), -1.0 / sqrt(3.0)]
    var tg: List[_] = [-1.0 / sqrt(3.0), -1.0 / sqrt(3.0), 1.0 / sqrt(3.0), 1.0 / sqrt(3.0)]
    var wg: List[_] = [1.0, 1.0, 1.0, 1.0]
    var s: List[_] = [-0.5, 0.5, 0.5, -0.5]
    var t: List[_] = [-0.5, -0.5, 0.5, 0.5]

    var shp = _zero_matrix(3, 4)
    var xs = _zero_matrix(2, 2)
    var Ms = _zero_matrix(2, 4)
    var Bsv = _zero_matrix(2, 12)
    var Bs = _zero_matrix(2, 12)

    var Bmem = _zero_matrix(3, 2)
    var Bb = _zero_matrix(3, 2)
    var Bshear = _zero_matrix(2, 3)

    var Gmem = _zero_matrix(2, 3)
    Gmem[0][0] = g1x
    Gmem[0][1] = g1y
    Gmem[0][2] = g1z
    Gmem[1][0] = g2x
    Gmem[1][1] = g2y
    Gmem[1][2] = g2z

    var BmemShell = _zero_matrix(3, 3)
    var BbendShell = _zero_matrix(3, 3)

    var Gshear = _zero_matrix(3, 6)
    Gshear[0][0] = g3x
    Gshear[0][1] = g3y
    Gshear[0][2] = g3z
    Gshear[1][3] = g1x
    Gshear[1][4] = g1y
    Gshear[1][5] = g1z
    Gshear[2][3] = g2x
    Gshear[2][4] = g2y
    Gshear[2][5] = g2z

    var BshearShell = _zero_matrix(2, 6)
    for gp in range(4):
        var ss = sg[gp]
        var tt = tg[gp]

        for i in range(4):
            shp[2][i] = (0.5 + s[i] * ss) * (0.5 + t[i] * tt)
            shp[0][i] = s[i] * (0.5 + t[i] * tt)
            shp[1][i] = t[i] * (0.5 + s[i] * ss)

        for i in range(2):
            for j in range(2):
                xs[i][j] = 0.0
        for i in range(2):
            for j in range(2):
                for k in range(4):
                    xs[i][j] += xl[i][k] * shp[j][k]

        var xsj = xs[0][0] * xs[1][1] - xs[0][1] * xs[1][0]
        if xsj == 0.0:
            abort("shell4 singular jacobian")
        var jinv = 1.0 / xsj
        var sx00 = xs[1][1] * jinv
        var sx11 = xs[0][0] * jinv
        var sx01 = -xs[0][1] * jinv
        var sx10 = -xs[1][0] * jinv

        for i in range(4):
            var temp = shp[0][i] * sx00 + shp[1][i] * sx10
            shp[1][i] = shp[0][i] * sx01 + shp[1][i] * sx11
            shp[0][i] = temp

        var point = out_geometry.unsafe_offset(gp * SHELL4_POINT_SIZE)
        point[unsafe_offset=216] = wg[gp] * xsj
        for i in range(192):
            point[unsafe_offset=i] = 0.0

        for i in range(2):
            for j in range(4):
                Ms[i][j] = 0.0
        Ms[1][0] = 1.0 - ss
        Ms[0][1] = 1.0 - tt
        Ms[1][2] = 1.0 + ss
        Ms[0][3] = 1.0 + tt

        for i in range(2):
            for j in range(12):
                var sum = 0.0
                for k in range(4):
                    sum += Ms[i][k] * Gm[k][j]
                Bsv[i][j] = sum

        var r1 = Cx + ss * Bx
        var r3 = Cy + ss * By
        r1 = sqrt(r1 * r1 + r3 * r3)
        var r2 = Ax + tt * Bx
        r3 = Ay + tt * By
        r2 = sqrt(r2 * r2 + r3 * r3)

        for j in range(12):
            Bsv[0][j] = Bsv[0][j] * r1 / (8.0 * xsj)
            Bsv[1][j] = Bsv[1][j] * r2 / (8.0 * xsj)

        for j in range(12):
            Bs[0][j] = Rot[0][0] * Bsv[0][j] + Rot[0][1] * Bsv[1][j]
            Bs[1][j] = Rot[1][0] * Bsv[0][j] + Rot[1][1] * Bsv[1][j]

        for j in range(4):
            for p in range(3):
                for q in range(2):
                    Bmem[p][q] = 0.0
            Bmem[0][0] = shp[0][j]
            Bmem[1][1] = shp[1][j]
            Bmem[2][0] = shp[1][j]
            Bmem[2][1] = shp[0][j]

            for p in range(3):
                for q in range(2):
                    Bb[p][q] = 0.0
            Bb[0][1] = -shp[0][j]
            Bb[1][0] = shp[1][j]
            Bb[2][0] = shp[0][j]
            Bb[2][1] = -shp[1][j]

            for p in range(3):
                Bshear[0][p] = Bs[0][j * 3 + p]
                Bshear[1][p] = Bs[1][j * 3 + p]
            for p in range(3):
                for q in range(3):
                    var sum_m = 0.0
                    var sum_b = 0.0
                    for r in range(2):
                        sum_m += Bmem[p][r] * Gmem[r][q]
                        sum_b += Bb[p][r] * Gmem[r][q]
                    BmemShell[p][q] = sum_m
                    BbendShell[p][q] = sum_b

            for p in range(2):
                for q in range(6):
                    var sum_s = 0.0
                    for r in range(3):
                        sum_s += Bshear[p][r] * Gshear[r][q]
                    BshearShell[p][q] = sum_s

            for p in range(3):
                for q in range(3):
                    point[unsafe_offset=p * 24 + j * 6 + q] = BmemShell[p][q]
                    point[unsafe_offset=(p + 3) * 24 + j * 6 + q + 3] = BbendShell[p][q]
            for p in range(2):
                for q in range(6):
                    point[unsafe_offset=(p + 6) * 24 + j * 6 + q] = BshearShell[p][q]

            var B1 = -0.5 * shp[1][j]
            var B2 = 0.5 * shp[0][j]
            var B6 = -shp[2][j]
            var drill = point.unsafe_offset(192).unsafe_offset(j * 6)
            drill[unsafe_offset=0] = B1 * g1x + B2 * g2x
            drill[unsafe_offset=1] = B1 * g1y + B2 * g2y
            drill[unsafe_offset=2] = B1 * g1z + B2 * g2z
            drill[unsafe_offset=3] = B6 * g3x
            drill[unsafe_offset=4] = B6 * g3y
            drill[unsafe_offset=5] = B6 * g3z


@always_inline
def shell4_dot_row(row: Pointer[Float64, _], u: Pointer[Float64, _]) -> Float64:
    var sum = SIMD[DType.float64, _WIDTH](0.0)

    comptime for col in range(0, 24, _WIDTH):
        sum += row.unsafe_load[width=_WIDTH](col) * u.unsafe_load[width=_WIDTH](col)
    return sum.reduce_add()


@always_inline
def _clear_matrix(matrix: MutPointer[Float64, _]):
    for i in range(0, SHELL4_MATRIX_SIZE, _WIDTH):
        matrix.unsafe_store(i, SIMD[DType.float64, _WIDTH](0.0))


@always_inline
def _add_gauss_tangent(
    b: Pointer[Float64, _],
    d: MutPointer[Float64, _],
    matrix: MutPointer[Float64, _],
    ktt: Float64,
    dvol: Float64,
    first: Bool = False,
):
    var drill = b.unsafe_offset(192)
    for row in range(24):
        # OpenSees negates the bending rows on the left for equilibrium.
        var left_d = SIMD[DType.float64, 8](0.0)

        comptime for j in range(8):
            var left = b[unsafe_offset=j * 24 + row]

            comptime if 3 <= j and j < 6:
                left = -left
            left_d += left * (d.unsafe_load[width=8](j * 8) * dvol)

        var drill_left = drill[unsafe_offset=row] * ktt * dvol

        comptime for col in range(0, 24, _WIDTH):
            var value = SIMD[DType.float64, _WIDTH](0.0)

            comptime for j in range(8):
                value += left_d[j] * b.unsafe_load[width=_WIDTH](j * 24 + col)
            value += drill_left * drill.unsafe_load[width=_WIDTH](col)
            var index = row * 24 + col
            var sum = SIMD[DType.float64, _WIDTH](0.0)
            if not first:
                sum = matrix.unsafe_load[width=_WIDTH](index)
            matrix.unsafe_store(index, sum + value)


def shell4_mindlin_stiffness(
    E: Float64,
    nu: Float64,
    h: Float64,
    geometry: Pointer[Float64, _],
    matrix: MutPointer[Float64, _],
    plate_mod: Float64 = 1.0,
):
    """Fill the constant elastic shell stiffness during model setup."""
    var d = elastic_membrane_plate_tangent(E, nu, h, plate_mod)
    var drill = E / (2.0 * (1.0 + nu)) * h
    shell4_integrate_tangent(Pointer(to=d[0]), geometry, matrix, drill)


def elastic_membrane_plate_tangent(
    E: Float64, nu: Float64, h: Float64, plate_mod: Float64
) -> Array[Float64, 64]:
    var d = Array[Float64, 64](fill=0.0)
    var factor = E / (1.0 - nu * nu)
    var bend_factor = E * plate_mod * h * h * h / (12.0 * (1.0 - nu * nu))
    var G = E / (2.0 * (1.0 + nu))
    d[0] = factor * h
    d[1] = factor * nu * h
    d[8] = d[1]
    d[9] = d[0]
    d[18] = (factor * (1.0 - nu) / 2.0) * h
    d[27] = -bend_factor
    d[28] = -bend_factor * nu
    d[35] = d[28]
    d[36] = d[27]
    d[45] = -(bend_factor * (1.0 - nu) / 2.0)
    d[54] = (5.0 / 6.0) * G * h * plate_mod
    d[63] = d[54]
    return d^


def shell4_integrate_tangent(
    tangent: MutPointer[Float64, _],
    geometry: Pointer[Float64, _],
    matrix: MutPointer[Float64, _],
    drill_stiffness: Float64,
):
    _clear_matrix(matrix)
    for gp in range(4):
        var point = geometry.unsafe_offset(gp * SHELL4_POINT_SIZE)
        _add_gauss_tangent(point, tangent, matrix, drill_stiffness, point[unsafe_offset=216])


def compact_shell_matrix(matrix: MutPointer[Float64, _], dof_count: Int):
    # Assembly consumes a packed square block, while the Gauss kernel uses
    # the same 24-column strides for both element shapes.
    for row in range(1, dof_count):
        for col in range(dof_count):
            matrix[unsafe_offset=row * dof_count + col] = matrix[
                unsafe_offset=row * SHELL4_DOFS + col
            ]


def shell4_layered_stiffness_and_residual[
    tangent: Bool,
    incremental: Bool = False,
    include_geometric_tangent: Bool = incremental,
    nodewise_quadratic: Bool = False,
](
    sec_def: LayeredShellSectionDef,
    uniaxial_defs: Pointer[UniMaterialDef, _],
    states: ShellRebarStates,
    concrete_states: MutPointer[ConcreteSState, _],
    j2_states: MutPointer[ShellNDLayerState, _],
    geometry: Pointer[Float64, _],
    u: Pointer[Float64, _],
    matrix: MutPointer[Float64, _],
    force: MutPointer[Float64, _],
    scratch: MutPointer[Float64, _],
    committed_strain: MutPointer[Float64, _] = Pointer[
        Float64, MutUntrackedOrigin
    ].unsafe_dangling(),
    trial_strain: MutPointer[Float64, _] = Pointer[Float64, MutUntrackedOrigin].unsafe_dangling(),
    geometric: MutPointer[Float64, _] = Pointer[Float64, MutUntrackedOrigin].unsafe_dangling(),
    dt: Float64 = 0.0,
    update_thermal_trial: Bool = False,
    bank: Optional[ShellConcreteStates] = None,
    plastic_flag: Optional[Pointer[UInt8, MutUntrackedOrigin]] = None,
    cached_tangents: Optional[Pointer[UInt64, MutUntrackedOrigin]] = None,
    cached_valid: Optional[Pointer[UInt8, MutUntrackedOrigin]] = None,
):
    # Strains, stresses and tangents of the four points occupy disjoint slices
    # of the workspace. Each point's section update reads only its own strain
    # and states, so updating every point before the sums gives the same bits
    # as alternating them.
    var strains = scratch.unsafe_origin_cast[MutUntrackedOrigin]()
    var stresses = strains.unsafe_offset(32)
    var tangents = strains.unsafe_offset(64)

    for gp in range(4):
        var point = geometry.unsafe_offset(gp * SHELL4_POINT_SIZE)
        var strain = strains.unsafe_offset(gp * 8)
        for row in range(8):
            strain[unsafe_offset=row] = shell4_dot_row(point.unsafe_offset(row * 24), u)

            comptime if incremental:
                strain[unsafe_offset=row] += committed_strain[unsafe_offset=gp * 8 + row]

        comptime if nodewise_quadratic:
            var bg = geometric.unsafe_offset(gp * 2 * SHELL4_DOFS)
            for node in range(3):
                var gx = 0.0
                var gy = 0.0
                for axis in range(6):
                    var col = 6 * node + axis
                    gx += bg[unsafe_offset=col] * u[unsafe_offset=col]
                    gy += bg[unsafe_offset=SHELL4_DOFS + col] * u[unsafe_offset=col]
                strain[unsafe_offset=0] += 0.5 * gx * gx
                strain[unsafe_offset=1] += 0.5 * gy * gy
                strain[unsafe_offset=2] += gx * gy
        comptime if incremental:
            for row in range(8):
                trial_strain[unsafe_offset=gp * 8 + row] = strain[unsafe_offset=row]

    if bank:
        layered_shell_set_trial_batch[tangent, 4, True](
            sec_def,
            uniaxial_defs,
            states,
            concrete_states,
            strains,
            stresses,
            tangents,
            bank.value(),
            plastic_flag,
        )
    elif sec_def.batch:
        layered_shell_set_trial_batch[tangent, 4](
            sec_def,
            uniaxial_defs,
            states,
            concrete_states,
            strains,
            stresses,
            tangents,
            plastic_flag=plastic_flag,
        )
    else:
        if plastic_flag:
            plastic_flag.value()[] = 1
        for gp in range(4):
            layered_shell_set_trial_from_offset[tangent](
                sec_def,
                uniaxial_defs,
                states.unsafe_offset(gp * len(sec_def.rebars)),
                concrete_states.unsafe_offset(gp * len(sec_def.concretes)),
                j2_states.unsafe_offset(gp * len(sec_def.j2_layers)),
                strains.unsafe_offset(gp * 8),
                stresses.unsafe_offset(gp * 8),
                tangents.unsafe_offset(gp * 64),
                dt,
                update_thermal_trial=update_thermal_trial,
            )

    var ktt = sec_def.drill_stiffness
    for gp in range(4):
        var point = geometry.unsafe_offset(gp * SHELL4_POINT_SIZE)
        var drill = point.unsafe_offset(192)
        var dvol = point[unsafe_offset=216]
        var stress = stresses.unsafe_offset(gp * 8)
        var tau_drill = ktt * shell4_dot_row(drill, u) * dvol
        for col in range(0, 24, _WIDTH):
            var value = SIMD[DType.float64, _WIDTH](0.0)

            comptime for row in range(8):
                var stress_component = stress[unsafe_offset=row] * dvol

                comptime if 3 <= row and row < 6:
                    stress_component = -stress_component
                value += stress_component * point.unsafe_load[width=_WIDTH](row * 24 + col)
            value += tau_drill * drill.unsafe_load[width=_WIDTH](col)
            var sum = SIMD[DType.float64, _WIDTH](0.0)
            if gp != 0:
                sum = force.unsafe_load[width=_WIDTH](col)
            force.unsafe_store(col, sum + value)

    comptime if tangent:
        comptime if not include_geometric_tangent:
            if cached_tangents and cached_valid:
                var t_u64 = tangents.unsafe_bitcast[UInt64]()
                var c_u64 = cached_tangents.value()
                if cached_valid.value()[] != 0:
                    var diff = SIMD[DType.uint64, 8](0)
                    for k in range(0, 256, 8):
                        diff |= t_u64.unsafe_load[width=8, alignment=1](k) ^ c_u64.unsafe_load[
                            width=8, alignment=1
                        ](k)
                    if diff.reduce_or() == 0:
                        return
                for k in range(0, 256, 8):
                    c_u64.unsafe_store[width=8, alignment=1](
                        k, t_u64.unsafe_load[width=8, alignment=1](k)
                    )
                cached_valid.value()[] = 1

        for gp in range(4):
            var point = geometry.unsafe_offset(gp * SHELL4_POINT_SIZE)
            var dvol = point[unsafe_offset=216]
            var d = tangents.unsafe_offset(gp * 64)
            _add_gauss_tangent(point, d, matrix, ktt, dvol, gp == 0)

            comptime if include_geometric_tangent:
                var stress = stresses.unsafe_offset(gp * 8)
                var dx = geometric.unsafe_offset(gp * 48)
                var dy = dx.unsafe_offset(24)
                for i in range(24):
                    var nx = dvol * (
                        dx[unsafe_offset=i] * stress[unsafe_offset=0]
                        + dy[unsafe_offset=i] * stress[unsafe_offset=2]
                    )
                    var ny = dvol * (
                        dx[unsafe_offset=i] * stress[unsafe_offset=2]
                        + dy[unsafe_offset=i] * stress[unsafe_offset=1]
                    )
                    for j in range(24):
                        matrix[unsafe_offset=i * 24 + j] += (
                            nx * dx[unsafe_offset=j] + ny * dy[unsafe_offset=j]
                        )


def shell4_layered_from_device_sums[
    tangent: Bool
](
    sec_def: LayeredShellSectionDef,
    geometry: Pointer[Float64, _],
    sums: Pointer[Float64, _],
    u: Pointer[Float64, _],
    matrix: MutPointer[Float64, _],
    force: MutPointer[Float64, _],
    scratch: MutPointer[Float64, _],
):
    """`shell4_layered_stiffness_and_residual` with the layer sums of the device.

    `sums` holds `SHELL4_DEVICE_TERMS` values for each of the four Gauss
    points: the ConcreteS and rebar sums of `layered_shell_set_trial_batch`
    for the strains of `u`, each started from zero (see
    `gpu_targets/device/strut_shells.mojo`). The section's elastic part, which
    has all transverse shear, is added here. No host material state is read
    or written.
    """
    var strains = scratch.unsafe_origin_cast[MutUntrackedOrigin]()
    var stresses = strains.unsafe_offset(32)
    var tangents = strains.unsafe_offset(64)

    var elastic = Pointer(to=sec_def.elastic_tangent[0])
    var ktt = sec_def.drill_stiffness
    for gp in range(4):
        var point = geometry.unsafe_offset(gp * SHELL4_POINT_SIZE)
        var strain = strains.unsafe_offset(gp * 8)
        var stress = stresses.unsafe_offset(gp * 8)
        var d = tangents.unsafe_offset(gp * 64)
        var terms = sums.unsafe_offset(gp * SHELL4_DEVICE_TERMS)
        for row in range(8):
            strain[unsafe_offset=row] = shell4_dot_row(point.unsafe_offset(row * 24), u)
        var eps = strain.unsafe_load[width=8]()

        comptime for i in range(8):
            var row = elastic.unsafe_load[width=8](i * 8)
            stress[unsafe_offset=i] = (row * eps).reduce_add()

            comptime if tangent:
                d.unsafe_store(i * 8, row)

        # The signs of `_add_concrete_layer` and `_sum_rebar`.
        comptime for p in range(3):
            stress[unsafe_offset=p] += terms[unsafe_offset=p]
            stress[unsafe_offset=p + 3] += terms[unsafe_offset=3 + p]

            comptime if tangent:
                comptime for q in range(3):
                    var coupling = terms[unsafe_offset=15 + 3 * p + q]
                    d[unsafe_offset=p * 8 + q] += terms[unsafe_offset=6 + 3 * p + q]
                    d[unsafe_offset=p * 8 + q + 3] -= coupling
                    d[unsafe_offset=(p + 3) * 8 + q] += coupling
                    d[unsafe_offset=(p + 3) * 8 + q + 3] -= terms[unsafe_offset=24 + 3 * p + q]

        var drill = point.unsafe_offset(192)
        var dvol = point[unsafe_offset=216]
        var tau_drill = ktt * shell4_dot_row(drill, u) * dvol
        for col in range(0, 24, _WIDTH):
            var value = SIMD[DType.float64, _WIDTH](0.0)

            comptime for row in range(8):
                var stress_component = stress[unsafe_offset=row] * dvol

                comptime if 3 <= row and row < 6:
                    stress_component = -stress_component
                value += stress_component * point.unsafe_load[width=_WIDTH](row * 24 + col)
            value += tau_drill * drill.unsafe_load[width=_WIDTH](col)
            var sum = SIMD[DType.float64, _WIDTH](0.0)
            if gp != 0:
                sum = force.unsafe_load[width=_WIDTH](col)
            force.unsafe_store(col, sum + value)

        comptime if tangent:
            _add_gauss_tangent(point, d, matrix, ktt, dvol, gp == 0)
