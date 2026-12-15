from std.ffi import external_call
from std.collections import Array, List
from std.math import atan2, hypot, sqrt
from std.os import abort

from solver.run_case.input_types import ElementLoadInput
from tag_types import ElementLoadTypeTag
from elements.beam_loads import beam_temperature_basic


def _beam2d_transform_u_global_to_local(
    c: Float64, s: Float64, u_global: Array[Float64, 6]
) -> Array[Float64, 6]:
    var u_local = Array[Float64, 6](fill=0.0)
    u_local[0] = c * u_global[0] + s * u_global[1]
    u_local[1] = -s * u_global[0] + c * u_global[1]
    u_local[2] = u_global[2]
    u_local[3] = c * u_global[3] + s * u_global[4]
    u_local[4] = -s * u_global[3] + c * u_global[4]
    u_local[5] = u_global[5]
    return u_local^


def _beam2d_transform_force_local_to_global_array(
    c: Float64, s: Float64, f_local: Array[Float64, 6]
) -> Array[Float64, 6]:
    var f_global = Array[Float64, 6](fill=0.0)
    f_global[0] = c * f_local[0] - s * f_local[1]
    f_global[1] = s * f_local[0] + c * f_local[1]
    f_global[2] = f_local[2]
    f_global[3] = c * f_local[3] - s * f_local[4]
    f_global[4] = s * f_local[3] + c * f_local[4]
    f_global[5] = f_local[5]
    return f_global^


def _beam2d_transform_force_local_to_global(
    c: Float64, s: Float64, f_local: List[Float64]
) -> List[Float64]:
    var f_global: List[Float64] = []
    f_global.resize(6, 0.0)
    f_global[0] = c * f_local[0] - s * f_local[1]
    f_global[1] = s * f_local[0] + c * f_local[1]
    f_global[2] = f_local[2]
    f_global[3] = c * f_local[3] - s * f_local[4]
    f_global[4] = s * f_local[3] + c * f_local[4]
    f_global[5] = f_local[5]
    return f_global^


# The element matrices below are built in fixed-size stack arrays. A nested
# List[List[Float64]] costs about ten heap allocations per 6x6 matrix, which is most
# of a load step for a model with a handful of elements.


def _beam2d_local_stiffness_array(
    E: Float64,
    A: Float64,
    I: Float64,
    L: Float64,
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
) -> Array[Float64, 36]:
    var k = Array[Float64, 36](fill=0.0)

    # ElasticBeam2d builds the basic stiffness first. Rotating this into
    # the end shears by 1/L matters for very stiff, nearly rigid members.
    var EA_L = A * (E / L)
    var inv_length = 1.0 / L
    var bend_cross = 2.0 * I * (E / L)
    var bend_i = 2.0 * bend_cross
    var bend_j = bend_i
    var shear_i = inv_length * (bend_i + bend_cross)
    var shear_j = shear_i
    var shear = inv_length * (shear_i + shear_j)
    if bending_factors:
        var f = bending_factors.value()
        bend_i = f[0] * I * (E / L)
        bend_j = f[1] * I * (E / L)
        bend_cross = f[2] * I * (E / L)
        shear_i = (bend_i + bend_cross) / L
        shear_j = (bend_j + bend_cross) / L
        shear = (bend_i + bend_j + 2.0 * bend_cross) / (L * L)

    k[0] = EA_L
    k[3] = -EA_L
    k[18] = -EA_L
    k[21] = EA_L

    k[7] = shear
    k[8] = shear_i
    k[10] = -shear
    k[11] = shear_j

    k[13] = shear_i
    k[14] = bend_i
    k[16] = -shear_i
    k[17] = bend_cross

    k[25] = -shear
    k[26] = -shear_i
    k[28] = shear
    k[29] = -shear_j

    k[31] = shear_j
    k[32] = bend_cross
    k[34] = -shear_j
    k[35] = bend_j

    return k^


def _beam2d_rotate_stiffness_array(
    c: Float64, s: Float64, k_local: Array[Float64, 36]
) -> Array[Float64, 36]:
    var tmp = Array[Float64, 36](fill=0.0)
    for i in range(6):
        var row = i * 6
        var r0 = k_local[row]
        var r1 = k_local[row + 1]
        var r3 = k_local[row + 3]
        var r4 = k_local[row + 4]
        tmp[row] = c * r0 - s * r1
        tmp[row + 1] = s * r0 + c * r1
        tmp[row + 2] = k_local[row + 2]
        tmp[row + 3] = c * r3 - s * r4
        tmp[row + 4] = s * r3 + c * r4
        tmp[row + 5] = k_local[row + 5]

    var k_global = Array[Float64, 36](fill=0.0)
    for j in range(6):
        var t0 = tmp[j]
        var t1 = tmp[6 + j]
        var t3 = tmp[18 + j]
        var t4 = tmp[24 + j]
        k_global[j] = c * t0 - s * t1
        k_global[6 + j] = s * t0 + c * t1
        k_global[12 + j] = tmp[12 + j]
        k_global[18 + j] = c * t3 - s * t4
        k_global[24 + j] = s * t3 + c * t4
        k_global[30 + j] = tmp[30 + j]

    return k_global^


def _beam2d_matrix_from_array(k: Array[Float64, 36]) -> List[List[Float64]]:
    var out = List[List[Float64]](capacity=6)
    for i in range(6):
        var row = List[Float64](capacity=6)
        for j in range(6):
            row.append(k[i * 6 + j])
        out.append(row^)
    return out^


def _beam2d_global_stiffness_array(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
) -> Array[Float64, 36]:
    var dx = x2 - x1
    var dy = y2 - y1
    var L = hypot(dx, dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L

    return _beam2d_rotate_stiffness_array(
        c, s, _beam2d_local_stiffness_array(E, A, I, L, bending_factors)
    )


def _beam2d_pdelta_global_stiffness_array(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
) -> Array[Float64, 36]:
    var dx = x2 - x1
    var dy = y2 - y1
    var L = hypot(dx, dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L

    var u_local_0 = c * u_elem_global[0] + s * u_elem_global[1]
    var u_local_3 = c * u_elem_global[3] + s * u_elem_global[4]
    var du = u_local_3 - u_local_0
    var N = (E * A / L) * du
    var N_over_L = N / L

    var k_local = _beam2d_local_stiffness_array(E, A, I, L, bending_factors)
    k_local[7] += N_over_L
    k_local[28] += N_over_L
    k_local[10] -= N_over_L
    k_local[25] -= N_over_L

    return _beam2d_rotate_stiffness_array(c, s, k_local)


def beam_local_stiffness(
    E: Float64,
    A: Float64,
    I: Float64,
    L: Float64,
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
) -> List[List[Float64]]:
    return _beam2d_matrix_from_array(_beam2d_local_stiffness_array(E, A, I, L, bending_factors))


def beam_global_stiffness(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
) -> List[List[Float64]]:
    return _beam2d_matrix_from_array(
        _beam2d_global_stiffness_array(E, A, I, x1, y1, x2, y2, bending_factors)
    )


def beam2d_global_stiffness_flat(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    mut k_flat: List[Float64],
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
):
    """Row-major 6x6 global stiffness into `k_flat[0:36]`, without allocating."""
    var k = _beam2d_global_stiffness_array(E, A, I, x1, y1, x2, y2, bending_factors)
    for i in range(36):
        k_flat[i] = k[i]


def beam2d_pdelta_global_stiffness_flat(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    mut k_flat: List[Float64],
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
):
    """Row-major 6x6 PDelta global stiffness into `k_flat[0:36]`, without allocating."""
    var k = _beam2d_pdelta_global_stiffness_array(
        E, A, I, x1, y1, x2, y2, u_elem_global, bending_factors
    )
    for i in range(36):
        k_flat[i] = k[i]


def beam_uniform_load_global_2d(
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    wy: Float64,
    wx: Float64,
) -> List[Float64]:
    var dx = x2 - x1
    var dy = y2 - y1
    var L = hypot(dx, dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L

    var f_local: List[Float64] = [
        wx * L / 2.0,
        wy * L / 2.0,
        wy * L * L / 12.0,
        wx * L / 2.0,
        wy * L / 2.0,
        -wy * L * L / 12.0,
    ]

    return _beam2d_transform_force_local_to_global(c, s, f_local)


def beam_uniform_load_global(
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    w: Float64,
) -> List[Float64]:
    return beam_uniform_load_global_2d(x1, y1, x2, y2, w, 0.0)


def beam2d_element_load_global_array(
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    elem_index: Int,
    load_scale: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    thermal: Optional[Tuple[Float64, Float64, Float64, Float64]] = None,
) -> Array[Float64, 6]:
    var f_local = Array[Float64, 6](fill=0.0)
    if load_scale == 0.0:
        return _beam2d_transform_force_local_to_global_array(1.0, 0.0, f_local)

    var dx = x2 - x1
    var dy = y2 - y1
    var L = hypot(dx, dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L

    for slot in range(elem_load_offsets[elem_index], elem_load_offsets[elem_index + 1]):
        var load = element_loads[elem_load_pool[slot]]
        if load.type_tag == ElementLoadTypeTag.BeamUniform:
            var wx = load.wx * load_scale
            var wy = load.wy * load_scale
            f_local[0] += wx * L / 2.0
            f_local[1] += wy * L / 2.0
            f_local[2] += wy * L * L / 12.0
            f_local[3] += wx * L / 2.0
            f_local[4] += wy * L / 2.0
            f_local[5] -= wy * L * L / 12.0
        elif thermal and load.type_tag == ElementLoadTypeTag.BeamTemp:
            var (axial, m_i, m_j) = beam_temperature_basic(load, load_scale, thermal.value())
            var shear = (m_i + m_j) / L
            f_local[0] += axial
            f_local[1] -= 2.0 * shear
            f_local[2] -= m_i
            f_local[3] -= axial
            f_local[4] += 2.0 * shear
            f_local[5] -= m_j
        elif load.type_tag == ElementLoadTypeTag.BeamPoint:
            var xi = load.x
            if xi < 0.0 or xi > 1.0:
                continue
            var px = load.px * load_scale
            var py = load.py * load_scale
            var xi2 = xi * xi
            var xi3 = xi2 * xi
            f_local[0] += px * (1.0 - xi)
            f_local[3] += px * xi
            f_local[1] += py * (1.0 - 3.0 * xi2 + 2.0 * xi3)
            f_local[2] += py * L * (xi - 2.0 * xi2 + xi3)
            f_local[4] += py * (3.0 * xi2 - 2.0 * xi3)
            f_local[5] += py * L * (-xi2 + xi3)

    return _beam2d_transform_force_local_to_global_array(c, s, f_local)


def beam2d_element_load_global(
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    elem_index: Int,
    load_scale: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    thermal: Optional[Tuple[Float64, Float64, Float64, Float64]] = None,
) -> List[Float64]:
    var f = beam2d_element_load_global_array(
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        elem_index,
        load_scale,
        x1,
        y1,
        x2,
        y2,
        thermal,
    )
    var out = List[Float64](capacity=6)
    for i in range(6):
        out.append(f[i])
    return out^


def beam2d_pdelta_global_stiffness(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
) -> List[List[Float64]]:
    return _beam2d_matrix_from_array(
        _beam2d_pdelta_global_stiffness_array(
            E, A, I, x1, y1, x2, y2, u_elem_global, bending_factors
        )
    )


def beam2d_global_internal_force_array(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u: List[Float64],
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
    *,
    pdelta: Bool,
) -> Array[Float64, 6]:
    var dx = x2 - x1
    var dy = y2 - y1
    var L = hypot(dx, dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L
    var cl = c / L if pdelta else c * (1.0 / L)
    var sl = s / L if pdelta else s * (1.0 / L)

    # ElasticBeam2d forms forces from basic deformations before transforming
    # to global coordinates. Multiplying the global tangent by displacement
    # can cancel large terms on nearly released, axially rigid members.
    var axial = -c * u[0] - s * u[1] + c * u[3] + s * u[4]
    var theta_i = -sl * u[0] + cl * u[1] + u[2] + sl * u[3] - cl * u[4]
    var theta_j = theta_i + u[5] - u[2]
    var N = A * (E / L) * axial
    var EI2 = 2.0 * I * (E / L)
    var m_i = 2.0 * EI2 * theta_i + EI2 * theta_j
    var m_j = EI2 * theta_i + 2.0 * EI2 * theta_j
    if bending_factors:
        var f = bending_factors.value()
        var ei = I * (E / L)
        m_i = f[0] * ei * theta_i + f[2] * ei * theta_j
        m_j = f[2] * ei * theta_i + f[1] * ei * theta_j
    var shear = (1.0 / L) * (m_i + m_j)
    if pdelta:
        var transverse_i = -s * u[0] + c * u[1]
        var transverse_j = -s * u[3] + c * u[4]
        shear = (m_i + m_j) / L + (transverse_i - transverse_j) * N / L
    var local_force: Array[Float64, 6] = [-N, shear, m_i, N, -shear, m_j]
    return _beam2d_transform_force_local_to_global_array(c, s, local_force)


def beam2d_pdelta_global_internal_force(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u: List[Float64],
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
) -> List[Float64]:
    var force = beam2d_global_internal_force_array(
        E, A, I, x1, y1, x2, y2, u, bending_factors, pdelta=True
    )
    var result = List[Float64](capacity=6)
    for i in range(6):
        result.append(force[i])
    return result^


def beam2d_corotational_global_tangent_and_internal_array(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: Array[Float64, 6],
    mut k_global: Array[Float64, 36],
    mut f_global: Array[Float64, 6],
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
):
    var dx = x2 - x1
    var dy = y2 - y1
    var L = sqrt(dx * dx + dy * dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L

    var u_local = _beam2d_transform_u_global_to_local(c, s, u_elem_global)
    var dulx = u_local[3] - u_local[0]
    var duly = u_local[4] - u_local[1]
    var Lx = L + dulx
    var Ly = duly
    var Ln = sqrt(Lx * Lx + Ly * Ly)
    if Ln == 0.0:
        abort("zero-length element")

    var cos_alpha = Lx / Ln
    var sin_alpha = Ly / Ln
    var alpha = external_call["atan2", Float64](sin_alpha, cos_alpha)

    var ub0 = Ln - L
    var ub1 = u_local[2] - alpha
    var ub2 = u_local[5] - alpha

    var E_L = E / L
    var EA_L = A * E_L
    var EI_L = E * I / L
    var kb00 = EA_L
    var kb12 = 2.0 * I * E_L
    var kb11 = 2.0 * kb12
    var kb22 = kb11
    if bending_factors:
        var f = bending_factors.value()
        kb11 = f[0] * EI_L
        kb22 = f[1] * EI_L
        kb12 = f[2] * EI_L

    var pb0 = kb00 * ub0
    var pb1 = kb11 * ub1 + kb12 * ub2
    var pb2 = kb12 * ub1 + kb22 * ub2

    var Tbl: Array[Array[Float64, 6], 3] = [
        [-cos_alpha, -sin_alpha, 0.0, cos_alpha, sin_alpha, 0.0],
        [
            -sin_alpha / Ln,
            cos_alpha / Ln,
            1.0,
            sin_alpha / Ln,
            -cos_alpha / Ln,
            0.0,
        ],
        [
            -sin_alpha / Ln,
            cos_alpha / Ln,
            0.0,
            sin_alpha / Ln,
            -cos_alpha / Ln,
            1.0,
        ],
    ]

    var kl = Array[Float64, 36](fill=0.0)
    var kb: Array[Array[Float64, 3], 3] = [
        [kb00, 0.0, 0.0],
        [0.0, kb11, kb12],
        [0.0, kb12, kb22],
    ]
    var intermediate = Array[Array[Float64, 6], 3](fill=Array[Float64, 6](fill=0.0))
    for j in range(6):
        for k in range(3):
            for i in range(3):
                intermediate[i][j] += kb[i][k] * Tbl[k][j]
        for i in range(6):
            for k in range(3):
                kl[6 * i + j] += Tbl[k][i] * intermediate[k][j]

    var s2 = sin_alpha * sin_alpha
    var c2 = cos_alpha * cos_alpha
    var cs = sin_alpha * cos_alpha

    var kg0 = Array[Array[Float64, 6], 6](fill=Array[Float64, 6](fill=0.0))
    kg0[0][0] = s2
    kg0[3][3] = s2
    kg0[0][1] = -cs
    kg0[3][4] = -cs
    kg0[1][0] = -cs
    kg0[4][3] = -cs
    kg0[1][1] = c2
    kg0[4][4] = c2

    kg0[0][3] = -s2
    kg0[3][0] = -s2
    kg0[0][4] = cs
    kg0[3][1] = cs
    kg0[1][3] = cs
    kg0[4][0] = cs
    kg0[1][4] = -c2
    kg0[4][1] = -c2

    var kg12 = Array[Array[Float64, 6], 6](fill=Array[Float64, 6](fill=0.0))
    kg12[0][0] = -2.0 * cs
    kg12[3][3] = -2.0 * cs
    kg12[0][1] = c2 - s2
    kg12[3][4] = c2 - s2
    kg12[1][0] = c2 - s2
    kg12[4][3] = c2 - s2
    kg12[1][1] = 2.0 * cs
    kg12[4][4] = 2.0 * cs

    kg12[0][3] = 2.0 * cs
    kg12[3][0] = 2.0 * cs
    kg12[0][4] = -c2 + s2
    kg12[3][1] = -c2 + s2
    kg12[1][3] = -c2 + s2
    kg12[4][0] = -c2 + s2
    kg12[1][4] = -2.0 * cs
    kg12[4][1] = -2.0 * cs

    var scale0 = pb0 / Ln
    var scale12 = (pb1 + pb2) / (Ln * Ln)
    for i in range(6):
        for j in range(6):
            kl[6 * i + j] += kg0[i][j] * scale0 + kg12[i][j] * scale12

    var pl = Array[Float64, 6](fill=0.0)
    for i in range(6):
        pl[i] = Tbl[0][i] * pb0 + Tbl[1][i] * pb1 + Tbl[2][i] * pb2

    k_global = _beam2d_rotate_stiffness_array(c, s, kl)
    f_global = _beam2d_transform_force_local_to_global_array(c, s, pl)


def beam2d_corotational_global_tangent_and_internal(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    mut k_global: List[List[Float64]],
    mut f_global: List[Float64],
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
):
    var u = Array[Float64, 6](fill=0.0)
    for i in range(6):
        u[i] = u_elem_global[i]
    var stiffness = Array[Float64, 36](fill=0.0)
    var force = Array[Float64, 6](fill=0.0)
    beam2d_corotational_global_tangent_and_internal_array(
        E, A, I, x1, y1, x2, y2, u, stiffness, force, bending_factors
    )
    k_global = _beam2d_matrix_from_array(stiffness)
    f_global.resize(6, 0.0)
    for i in range(6):
        f_global[i] = force[i]


def beam2d_corotational_global_stiffness(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
) -> List[List[Float64]]:
    var k_global: List[List[Float64]] = []
    var f_dummy: List[Float64] = []
    beam2d_corotational_global_tangent_and_internal(
        E, A, I, x1, y1, x2, y2, u_elem_global, k_global, f_dummy, bending_factors
    )
    return k_global^


def beam2d_corotational_global_internal_force(
    E: Float64,
    A: Float64,
    I: Float64,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    bending_factors: Optional[Tuple[Float64, Float64, Float64]] = None,
) -> List[Float64]:
    var k_dummy: List[List[Float64]] = []
    var f_global: List[Float64] = []
    beam2d_corotational_global_tangent_and_internal(
        E, A, I, x1, y1, x2, y2, u_elem_global, k_dummy, f_global, bending_factors
    )
    return f_global^
