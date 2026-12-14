from std.collections import List
from std.math import sqrt
from std.os import abort
from std.utils import StaticTuple

from dense_linalg import lu_factorize_into, lu_solve_into
from solver.rocking_numeric import invert_small_lapack

from materials.multi_yield import SoilTangent, SoilVector


# OpenSees SSPbrickUP interpolations and hourglass stabilization (see COPYRIGHT.md).
comptime SpatialVector = StaticTuple[Float64, 3]
comptime BrickCoordinates = StaticTuple[SpatialVector, 8]
comptime BrickUPVector = StaticTuple[Float64, 68]
comptime _Matrix3 = StaticTuple[Float64, 9]
comptime _NodeScalars = StaticTuple[Float64, 8]


def _node_signs(node: Int) -> SpatialVector:
    var corner = node % 4
    return SpatialVector(
        1.0 if corner == 1 or corner == 2 else -1.0,
        1.0 if corner >= 2 else -1.0,
        1.0 if node >= 4 else -1.0,
    )


def _det(matrix: _Matrix3) -> Float64:
    return (
        matrix[0] * matrix[4] * matrix[8]
        + matrix[1] * matrix[5] * matrix[6]
        + matrix[2] * matrix[3] * matrix[7]
        - matrix[2] * matrix[4] * matrix[6]
        - matrix[1] * matrix[3] * matrix[8]
        - matrix[0] * matrix[5] * matrix[7]
    )


def _cross(a: SpatialVector, b: SpatialVector) -> SpatialVector:
    return SpatialVector(
        a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]
    )


def _triple(a: SpatialVector, b: SpatialVector, c: SpatialVector, scale: Float64 = 1.0) -> Float64:
    var bc = _cross(b, c)
    return scale * a[0] * bc[0] + scale * a[1] * bc[1] + scale * a[2] * bc[2]


def _coordinate_modes(nodes: BrickCoordinates) -> StaticTuple[SpatialVector, 7]:
    var modes = StaticTuple[SpatialVector, 7](fill=SpatialVector(fill=0.0))
    for i in range(8):
        var sign = _node_signs(i)
        var r = sign[0]
        var s = sign[1]
        var t = sign[2]
        var monomials = StaticTuple[Float64, 7](r, s, t, s * t, r * t, r * s, r * s * t)
        for j in range(7):
            for axis in range(3):
                modes[j][axis] += 0.125 * monomials[j] * nodes[i][axis]
    return modes


def _jacobian_polynomial(modes: StaticTuple[SpatialVector, 7]) -> StaticTuple[Float64, 20]:
    var r = modes[0]
    var s = modes[1]
    var t = modes[2]
    var st = modes[3]
    var rt = modes[4]
    var rs = modes[5]
    var rst = modes[6]
    return StaticTuple[Float64, 20](
        _triple(r, s, t),
        _triple(r, s, rt) + _triple(r, rs, t),
        _triple(r, s, st) + _triple(rs, s, t),
        _triple(rt, s, t) + _triple(r, st, t),
        _triple(rst, s, t) + _triple(st, rt, s) + _triple(st, t, rs),
        _triple(r, rst, t) + _triple(st, rt, r) + _triple(t, rt, rs),
        _triple(r, s, rst) + _triple(st, r, rs) + _triple(s, rt, rs),
        _triple(r, rt, rs, -1.0),
        _triple(st, s, rs, -1.0),
        _triple(st, rt, t, -1.0),
        _triple(s, st, rst),
        _triple(t, st, rst, -1.0),
        _triple(t, rt, rst),
        _triple(r, rt, rst, -1.0),
        _triple(r, rs, rst),
        _triple(s, rs, rst, -1.0),
        _triple(st, rt, rs, 2.0),
        _triple(rst, rt, rs),
        _triple(st, rst, rs),
        _triple(st, rt, rst),
    )


def _inverse[order: Int](matrix: Array[Float64, order * order]) -> Array[Float64, order * order]:
    var inverted = Array[Float64, order * order](fill=0.0)
    for row in range(order):
        for col in range(order):
            inverted[col * order + row] = matrix[row * order + col]
    try:
        if not invert_small_lapack[order](inverted):
            abort("SSPbrickUP requires a nonsingular matrix")
        var result = Array[Float64, order * order](fill=0.0)
        for row in range(order):
            for col in range(order):
                result[row * order + col] = inverted[col * order + row]
        return result^
    except:
        var factors: List[List[Float64]] = []
        for row in range(order):
            var values = List[Float64](length=order, fill=0.0)
            for col in range(order):
                values[col] = matrix[row * order + col]
            factors.append(values^)
        var pivots: List[Int] = []
        lu_factorize_into(factors, pivots)
        var right = List[Float64](length=order, fill=0.0)
        var work: List[Float64] = []
        var solved: List[Float64] = []
        for col in range(order):
            right[col] = 1.0
            lu_solve_into(factors, pivots, right, work, solved)
            right[col] = 0.0
            for row in range(order):
                inverted[row * order + col] = solved[row]
        return inverted^


def _transform_gradient(local_derivative: SpatialVector, inverse: _Matrix3) -> SpatialVector:
    var result = SpatialVector(fill=0.0)
    for dim in range(3):
        for i in range(3):
            result[dim] += local_derivative[i] * inverse[3 * i + dim]
    return result


struct _BrickPoint(ImplicitlyCopyable, Movable):
    var gradient: BrickCoordinates
    var inverse: _Matrix3
    var det: Float64

    def __init__(out self, nodes: BrickCoordinates, r: Float64, s: Float64, t: Float64):
        var local_derivatives = BrickCoordinates(fill=SpatialVector(fill=0.0))
        var jacobian = _Matrix3(fill=0.0)
        for node in range(8):
            var sign = _node_signs(node)
            var x = 1.0 + sign[0] * r
            var y = 1.0 + sign[1] * s
            var z = 1.0 + sign[2] * t
            var local = SpatialVector(
                0.125 * sign[0] * y * z, 0.125 * sign[1] * x * z, 0.125 * sign[2] * x * y
            )
            local_derivatives[node] = local
            for row in range(3):
                for col in range(3):
                    jacobian[3 * row + col] += nodes[node][row] * local[col]
        self.det = _det(jacobian)
        if self.det <= 0.0:
            abort("SSPbrickUP requires a positive Jacobian")
        var matrix = Array[Float64, 9](fill=0.0)
        for i in range(9):
            matrix[i] = jacobian[i]
        var inverse = _inverse[3](matrix)
        self.inverse = _Matrix3(fill=0.0)
        for i in range(9):
            self.inverse[i] = inverse[i]
        self.gradient = BrickCoordinates(fill=SpatialVector(fill=0.0))
        for node in range(8):
            self.gradient[node] = _transform_gradient(local_derivatives[node], self.inverse)


def _hourglass_values(sign: SpatialVector) -> StaticTuple[Float64, 4]:
    return StaticTuple[Float64, 4](
        0.125 * sign[0] * sign[1],
        0.125 * sign[1] * sign[2],
        0.125 * sign[0] * sign[2],
        0.125 * sign[0] * sign[1] * sign[2],
    )


def _gradient_cross_sum(
    a: SpatialVector, b: SpatialVector, c: SpatialVector, d: SpatialVector, x: Int, y: Int
) -> Float64:
    return a[x] * b[y] - a[y] * b[x] + c[x] * d[y] - c[y] * d[x]


def _modified_gradient(
    modes: StaticTuple[SpatialVector, 7], sign: SpatialVector, volume: Float64
) -> SpatialVector:
    # GetStab integrates the cofactors of the Jacobian against each shape derivative.
    var r = modes[0]
    var s = modes[1]
    var t = modes[2]
    var st = modes[3]
    var rt = modes[4]
    var rs = modes[5]
    var first = _cross(s, t)
    var second = _cross(t, r)
    var third = _cross(r, s)
    var first_correction = _cross(rs, rt)
    var second_correction = _cross(st, rs)
    var third_correction = _cross(rt, st)
    var result = SpatialVector(fill=0.0)
    var hourglass = _hourglass_values(sign)
    var x = 0.125 * sign[0]
    var y = 0.125 * sign[1]
    var z = 0.125 * sign[2]
    for i in range(3):
        var base = first[i] * x + second[i] * y + third[i] * z
        var a = (i + 1) % 3
        var b = (i + 2) % 3
        var correction = (
            first_correction[i] * x
            + second_correction[i] * y
            + third_correction[i] * z
            + _gradient_cross_sum(rt, r, s, st, a, b) * hourglass[0]
            + _gradient_cross_sum(rs, s, t, rt, a, b) * hourglass[1]
            + _gradient_cross_sum(r, rs, st, t, a, b) * hourglass[2]
        )
        result[i] = (8.0 * base + (8.0 / 3.0) * correction) / volume
    return result


@always_inline
def _paired_product(inv: _Matrix3, i: Int, j: Int, row: Int, col: Int) -> Float64:
    return inv[3 * i + row] * inv[3 * j + col] + inv[3 * j + row] * inv[3 * i + col]


def _hourglass_moments(jac: StaticTuple[Float64, 20], inv: _Matrix3) -> Array[_Matrix3, 10]:
    # Analytical integrals of the hourglass gradients times det(J).
    # The subscripts in GetStab identify the contributing Jacobian coefficients.
    var j0789 = 8.0 * (jac[0] / 3.0 + jac[7] / 5.0 + jac[8] / 9.0 + jac[9] / 9.0)
    var j0879 = 8.0 * (jac[0] / 3.0 + jac[8] / 5.0 + jac[7] / 9.0 + jac[9] / 9.0)
    var j0978 = 8.0 * (jac[0] / 3.0 + jac[9] / 5.0 + jac[7] / 9.0 + jac[8] / 9.0)
    var j417 = 8.0 * (jac[4] / 9.0 + jac[17] / 27.0)
    var j518 = 8.0 * (jac[5] / 9.0 + jac[18] / 27.0)
    var j619 = 8.0 * (jac[6] / 9.0 + jac[19] / 27.0)
    var j11215 = 8.0 * (jac[1] / 9.0 + jac[12] / 15.0 + jac[15] / 27.0)
    var j11512 = 8.0 * (jac[1] / 9.0 + jac[15] / 15.0 + jac[12] / 27.0)
    var j21114 = 8.0 * (jac[2] / 9.0 + jac[11] / 15.0 + jac[14] / 27.0)
    var j21411 = 8.0 * (jac[2] / 9.0 + jac[14] / 15.0 + jac[11] / 27.0)
    var j31013 = 8.0 * (jac[3] / 9.0 + jac[10] / 15.0 + jac[13] / 27.0)
    var j31310 = 8.0 * (jac[3] / 9.0 + jac[13] / 15.0 + jac[10] / 27.0)
    var j789 = 8.0 * (jac[0] / 9.0 + jac[7] / 15.0 + jac[8] / 15.0 + jac[9] / 27.0)
    var j897 = 8.0 * (jac[0] / 9.0 + jac[8] / 15.0 + jac[9] / 15.0 + jac[7] / 27.0)
    var j798 = 8.0 * (jac[0] / 9.0 + jac[7] / 15.0 + jac[9] / 15.0 + jac[8] / 27.0)
    var j174 = 8.0 * (jac[4] / 27.0 + 64.0 * jac[17] / 45.0)
    var j185 = 8.0 * (jac[5] / 27.0 + 64.0 * jac[18] / 45.0)
    var j196 = 8.0 * (jac[6] / 27.0 + 64.0 * jac[19] / 45.0)
    var j16 = 8.0 * jac[16] / 27.0
    var moments = Array[_Matrix3, 10](fill=_Matrix3(fill=0.0))
    for row in range(3):
        for col in range(3):
            var xx = inv[row]
            var xy = inv[col]
            var yx = inv[3 + row]
            var yy = inv[3 + col]
            var zx = inv[6 + row]
            var zy = inv[6 + col]
            var index = 3 * row + col
            var xy_pair = _paired_product(inv, 0, 1, row, col)
            var yz_pair = _paired_product(inv, 1, 2, row, col)
            var xz_pair = _paired_product(inv, 0, 2, row, col)
            moments[0][index] = j0879 * xx * xy + j0789 * yx * yy + j619 * xy_pair
            moments[1][index] = j0978 * yx * yy + j0879 * zx * zy + j417 * yz_pair
            moments[2][index] = j0978 * xx * xy + j0789 * zx * zy + j518 * xz_pair
            moments[3][index] = (
                j897 * xx * xy
                + j798 * yx * yy
                + j789 * zx * zy
                + j185 * xz_pair
                + j196 * xy_pair
                + j174 * yz_pair
            )
            moments[4][index] = j0879 * xx * zy + j417 * xx * yy + j518 * yx * yy + j619 * yx * zy
            moments[5][index] = j0789 * yx * zy + j417 * xx * xy + j518 * yx * xy + j619 * xx * zy
            moments[6][index] = j0978 * yx * xy + j417 * zx * xy + j518 * yx * zy + j619 * zx * zy
            moments[7][index] = (
                j31013 * xx * xy
                + j31310 * yx * yy
                + j21411 * zx * yy
                + j11512 * zx * xy
                + j16 * xy_pair
            )
            moments[8][index] = (
                j21114 * xx * yy
                + j31013 * xx * zy
                + j11215 * yx * yy
                + j11512 * zx * zy
                + j16 * yz_pair
            )
            moments[9][index] = (
                j21114 * xx * xy
                + j11215 * yx * xy
                + j31310 * yx * zy
                + j21411 * zx * zy
                + j16 * xz_pair
            )
    return moments^


def _hourglass_energy(
    jac: StaticTuple[Float64, 20], inv: _Matrix3, tangent: SoilTangent
) -> Array[Float64, 144]:
    var diagonal = tangent[0]
    var off_diagonal = tangent[1]
    var shear = tangent[21]
    var moments = _hourglass_moments(jac, inv)
    var block_index = StaticTuple[Int, 16](0, 4, 5, 7, 4, 1, 6, 8, 5, 6, 2, 9, 7, 8, 9, 3)
    var result = Array[Float64, 144](fill=0.0)
    for first in range(4):
        for second in range(first, 4):
            ref moment = moments[block_index[4 * first + second]]
            for row in range(3):
                for col in range(row if first == second else 0, 3):
                    var coefficient = moment[3 * row + col]
                    var value: Float64
                    if row == col:
                        var p = 1 if row != 1 else 0
                        var q = 2 if row != 2 else 0
                        value = shear * (moment[4 * p] + moment[4 * q])
                        if second != 3:
                            value = diagonal * coefficient + value
                    elif second == 3:
                        value = shear * coefficient
                    elif first == second:
                        value = (off_diagonal + shear) * coefficient
                    else:
                        value = off_diagonal * coefficient + shear * moment[3 * col + row]
                    var i = 3 * first + row
                    var j = 3 * second + col
                    result[12 * i + j] = value
                    result[12 * j + i] = value
    return result^


def _enhanced_energy(inv: _Matrix3, tangent: SoilTangent) -> Array[_Matrix3, 9]:
    var diagonal = tangent[0]
    var off_diagonal = tangent[1]
    var shear = tangent[21]
    var result = Array[_Matrix3, 9](fill=_Matrix3(fill=0.0))
    for first in range(3):
        for second in range(first, 3):
            for row in range(3):
                for col in range(row if first == second else 0, 3):
                    var left = inv[3 * first + row]
                    var right = inv[3 * second + col]
                    var value: Float64
                    if row == col:
                        var p = 1 if row == 0 else 0
                        var q = 1 if row == 2 else 2
                        value = diagonal * left * right + shear * _paired_diagonal(
                            inv, first, second, p, q
                        )
                    elif first == second:
                        value = (off_diagonal + shear) * left * right
                    else:
                        value = (
                            off_diagonal * left * right
                            + shear * inv[3 * first + col] * inv[3 * second + row]
                        )
                    result[3 * first + second][3 * row + col] = value
                    result[3 * second + first][3 * col + row] = value
    return result^


@always_inline
def _paired_diagonal(inv: _Matrix3, first: Int, second: Int, p: Int, q: Int) -> Float64:
    return inv[3 * first + p] * inv[3 * second + p] + inv[3 * first + q] * inv[3 * second + q]


def _condensed_hourglass(
    jac: StaticTuple[Float64, 20], inverse: _Matrix3, tangent: SoilTangent
) -> Array[Float64, 144]:
    var stiffness = _hourglass_energy(jac, inverse, tangent)
    var energy = _enhanced_energy(inverse, tangent)
    var j0789 = 8.0 * (jac[0] / 3.0 + jac[7] / 5.0 + jac[8] / 9.0 + jac[9] / 9.0)
    var j0879 = 8.0 * (jac[0] / 3.0 + jac[8] / 5.0 + jac[7] / 9.0 + jac[9] / 9.0)
    var j0978 = 8.0 * (jac[0] / 3.0 + jac[9] / 5.0 + jac[7] / 9.0 + jac[8] / 9.0)
    var j417 = 8.0 * (jac[4] / 9.0 + jac[17] / 27.0)
    var j518 = 8.0 * (jac[5] / 9.0 + jac[18] / 27.0)
    var j619 = 8.0 * (jac[6] / 9.0 + jac[19] / 27.0)
    var weights = _Matrix3(j0789, j619, j518, j619, j0879, j417, j518, j417, j0978)
    var enhanced = Array[Float64, 81](fill=0.0)
    var coupling = Array[Float64, 108](fill=0.0)
    var pairs = StaticTuple[Int, 6](1, 0, 2, 1, 2, 0)
    for first in range(3):
        for second in range(3):
            var l = pairs[2 * second]
            var r = pairs[2 * second + 1]
            if first == r:
                swap(l, r)
            for row in range(3):
                for col in range(3):
                    var index = 3 * row + col
                    var i = 3 * first + row
                    var k = 3 * first + second
                    enhanced[9 * i + 3 * second + col] = energy[k][index] * weights[k]
                    coupling[12 * i + 3 * second + col] = (
                        energy[3 * first + l][index] * weights[3 * first + r]
                        + energy[3 * first + r][index] * weights[3 * first + l]
                    )
    var flexibility = _inverse[9](enhanced)
    var weighted = Array[Float64, 108](fill=0.0)
    for row in range(12):
        for col in range(9):
            for i in range(9):
                weighted[9 * row + col] += coupling[12 * i + row] * flexibility[9 * i + col]
    for row in range(12):
        for col in range(12):
            var correction = 0.0
            for i in range(9):
                correction += weighted[9 * row + i] * coupling[12 * i + col]
            stiffness[12 * row + col] -= correction
    return stiffness^


struct SSPBrickUPGeometry(Copyable, Movable):
    var volume: Float64
    var gradient: BrickCoordinates
    var mass_weights: _NodeScalars
    var body_weights: _NodeScalars
    var permeability_gradients: List[_BrickPoint]
    var stabilization: List[Float64]
    var strain_matrix: List[Float64]

    def __init__(out self, nodes: BrickCoordinates, initial_tangent: SoilTangent):
        self.volume = 0.0
        self.gradient = BrickCoordinates(fill=SpatialVector(fill=0.0))
        self.mass_weights = _NodeScalars(fill=0.0)
        self.body_weights = _NodeScalars(fill=0.0)
        self.permeability_gradients = []
        self.stabilization = []
        self.strain_matrix = []
        self.stabilization.resize(1024, 0.0)
        self.strain_matrix.resize(6 * 32, 0.0)
        var one_point = _BrickPoint(nodes, 0.0, 0.0, 0.0)
        var modes = _coordinate_modes(nodes)
        var jac = _jacobian_polynomial(modes)
        self.volume = 8.0 * (jac[0] + (jac[7] + jac[8] + jac[9]) / 3.0)
        var hourglass = _condensed_hourglass(jac, one_point.inverse, initial_tangent)
        for node in range(8):
            var sign = _node_signs(node)
            var coord = _hourglass_values(sign)
            var rx = 0.125 * sign[0]
            var sy = 0.125 * sign[1]
            var tz = 0.125 * sign[2]
            var linear = (jac[1] * rx + jac[2] * sy + jac[3] * tz + jac[7] + jac[8] + jac[9]) / 3.0
            var quadratic = (
                jac[4] * coord[1]
                + jac[5] * coord[2]
                + jac[6] * coord[0]
                + jac[10] * tz
                + jac[11] * sy
                + jac[12] * rx
                + jac[13] * tz
                + jac[14] * sy
                + jac[15] * rx
            ) / 9.0
            var cubic = (
                jac[16] * coord[3] + jac[17] * coord[1] + jac[18] * coord[2] + jac[19] * coord[0]
            ) / 27.0
            self.mass_weights[node] = jac[0] + linear + quadratic + cubic
            self.body_weights[node] = jac[0] * (1.0 + linear + quadratic + cubic)
            var p = (8.0 / sqrt(3.0)) * 0.125
            self.permeability_gradients.append(
                _BrickPoint(nodes, p * sign[0], p * sign[1], p * sign[2])
            )
            self.gradient[node] = _modified_gradient(modes, sign, self.volume)
        var gamma = Array[Float64, 8 * 4](fill=0.0)
        for node in range(8):
            var d = self.gradient[node]
            for other in range(8):
                var projection = (
                    d[0] * nodes[other][0] + d[1] * nodes[other][1] + d[2] * nodes[other][2]
                )
                var value = (1.0 if node == other else 0.0) - projection
                var hourglass_mode = _hourglass_values(_node_signs(other))
                for k in range(4):
                    gamma[4 * node + k] += value * hourglass_mode[k]
            var col = 4 * node
            self.strain_matrix[col] = d[0]
            self.strain_matrix[32 + col + 1] = d[1]
            self.strain_matrix[64 + col + 2] = d[2]
            self.strain_matrix[96 + col] = d[1]
            self.strain_matrix[96 + col + 1] = d[0]
            self.strain_matrix[128 + col + 1] = d[2]
            self.strain_matrix[128 + col + 2] = d[1]
            self.strain_matrix[160 + col] = d[2]
            self.strain_matrix[160 + col + 2] = d[0]

        # Preserve the two products in Mben' * (hourglass * Mben).
        var weighted = Array[Float64, 12 * 24](fill=0.0)
        for row in range(12):
            for node in range(8):
                for axis in range(3):
                    var value = 0.0
                    for mode in range(4):
                        value += hourglass[12 * row + 3 * mode + axis] * gamma[4 * node + mode]
                    weighted[24 * row + 3 * node + axis] = value
        for i in range(8):
            for j in range(8):
                for a in range(3):
                    for b in range(3):
                        var value = 0.0
                        for mode in range(4):
                            value += gamma[4 * i + mode] * weighted[24 * (3 * mode + a) + 3 * j + b]
                        self.stabilization[32 * (4 * i + a) + 4 * j + b] = value

    def strain(self, displacement: BrickUPVector) -> SoilVector:
        var result = SoilVector(fill=0.0)
        for i in range(6):
            for j in range(32):
                result[i] += self.strain_matrix[32 * i + j] * displacement[j]
        return result

    def add_solid_response(
        self,
        stress: SoilVector,
        tangent: SoilTangent,
        displacement: BrickUPVector,
        form_tangent: Bool,
        mut force: BrickUPVector,
        mut matrix: List[Float64],
    ):
        for row in range(32):
            var stabilization_force = 0.0
            for col in range(32):
                stabilization_force += self.stabilization[row * 32 + col] * displacement[col]
            var stress_force = 0.0
            for i in range(6):
                stress_force += self.strain_matrix[32 * i + row] * stress[i]
            force[row] += stabilization_force + self.volume * stress_force
        if not form_tangent:
            return

        # OpenSees adds B' * (C * (B * volume)) to the stabilization matrix.
        comptime width = 4
        comptime Columns = SIMD[DType.float64, width]
        matrix.resize(32 * 32, 0.0)
        var output = matrix.unsafe_ptr()
        var stabilization = self.stabilization.unsafe_ptr()
        var strain = self.strain_matrix.unsafe_ptr()
        for col in range(0, 32, width):
            var weighted_strain = Array[Columns, 6](fill=Columns(0.0))
            comptime for i in range(6):
                weighted_strain[i] = self.volume * strain.unsafe_load[width=width](32 * i + col)
            var tangent_strain = Array[Columns, 6](fill=Columns(0.0))
            comptime for i in range(6):
                comptime for j in range(6):
                    tangent_strain[i] += tangent[6 * i + j] * weighted_strain[j]
            for row in range(32):
                var value = Columns(0.0)

                comptime for i in range(6):
                    value += strain[unsafe_offset=32 * i + row] * tangent_strain[i]
                var index = 32 * row + col
                output.unsafe_store(index, stabilization.unsafe_load[width=width](index) + value)
