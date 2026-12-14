"""Spatial beam transformation using the nodal triads of CorotCrdTransf3d."""

from std.math import asin, cos, sin, sqrt, tan
from std.os import abort
from std.utils import StaticTuple


comptime _Vector = SIMD[DType.float64, 4]
comptime _Mat3 = StaticTuple[_Vector, 3]
comptime _Jacobian = Array[_Vector, 24]
comptime _LocalJacobian = Array[_Vector, 28]
comptime _LOCAL_TO_BASIC = StaticTuple[Int, 7](5, 1, 3, 5, 2, 4, 0)
comptime _LOCAL_SIGNS = StaticTuple[Float64, 7](-1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0)
# Row major, with four three-DOF column blocks per row.
comptime _Tangent = Array[_Vector, 48]


def _cross(a: _Vector, b: _Vector) -> _Vector:
    return _Vector(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def _dot(a: _Vector, b: _Vector) -> Float64:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _outer(a: _Vector, b: _Vector) -> _Mat3:
    var result = _Mat3(fill=_Vector(0.0))
    for j in range(3):
        result[j] = b[j] * a
    return result


def _skew(a: _Vector) -> _Mat3:
    var result = _Mat3(fill=_Vector(0.0))
    result[0] = _Vector(0.0, a[2], -a[1], 0.0)
    result[1] = _Vector(-a[2], 0.0, a[0], 0.0)
    result[2] = _Vector(a[1], -a[0], 0.0, 0.0)
    return result


def _apply(a: _Mat3, b: _Vector) -> _Vector:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _matmul(a: _Mat3, b: _Mat3) -> _Mat3:
    var result = _Mat3(fill=_Vector(0.0))
    for j in range(3):
        result[j] = _apply(a, b[j])
    return result


def _add_matrix_product(mut result: _Mat3, a: _Mat3, b: _Mat3, scale: Float64):
    for j in range(3):
        for k in range(3):
            result[j] += a[k] * (b[j][k] * scale)


def _matrix_product(a: _Mat3, b: _Mat3, scale: Float64) -> _Mat3:
    var result = _Mat3(fill=_Vector(0.0))
    _add_matrix_product(result, a, b, scale)
    return result


def _combine(a: _Mat3, b: _Mat3, sa: Float64, sb: Float64) -> _Mat3:
    var result = _Mat3(fill=_Vector(0.0))
    for j in range(3):
        result[j] = sa * a[j] + sb * b[j]
    return result


@always_inline
def _add_block[
    transpose: Bool = False
](mut tangent: _Tangent, a: _Mat3, row: Int, col: Int, scale: Float64):
    comptime for i in range(3):
        var values = a[i] if transpose else _Vector(a[0][i], a[1][i], a[2][i], 0.0)
        tangent[4 * (row + i) + col // 3] += scale * values


@always_inline
def _add_translation_block(mut tangent: _Tangent, a: _Mat3, scale: Float64):
    _add_block(tangent, a, 0, 0, scale)
    _add_block(tangent, a, 0, 6, -scale)
    _add_block(tangent, a, 6, 0, -scale)
    _add_block(tangent, a, 6, 6, scale)


@always_inline
def _add_translation_rotation_blocks(
    mut tangent: _Tangent, a: _Mat3, rotation: Int, scale: Float64
):
    _add_block(tangent, a, 0, rotation, scale)
    _add_block(tangent, a, 6, rotation, -scale)
    _add_block[True](tangent, a, rotation, 0, scale)
    _add_block[True](tangent, a, rotation, 6, -scale)


def _quaternion(spin: _Vector) -> _Vector:
    var theta = sqrt(_dot(spin, spin))
    var q = _Vector(0.0)
    if theta != 0.0:
        q = (sin(0.5 * theta) / theta) * spin
    q[3] = cos(0.5 * theta)
    return q


def _quaternion_product(a: _Vector, b: _Vector) -> _Vector:
    var q = a[3] * b + b[3] * a + _cross(a, b)
    q[3] = a[3] * b[3] - _dot(a, b)
    return q


def _rotate(q: _Vector, axis: _Vector) -> _Vector:
    var qs = q[3]
    var qv = q
    qv[3] = 0.0
    return (qs * qs - _dot(qv, qv)) * axis + 2.0 * (_dot(qv, axis) * qv + qs * _cross(qv, axis))


def _quaternion_from_axes(r: _Mat3) -> _Vector:
    var trace = r[0][0] + r[1][1] + r[2][2]
    var largest = max(trace, max(r[0][0], max(r[1][1], r[2][2])))
    var q = _Vector(0.0)
    if largest == trace:
        q[3] = sqrt(1.0 + largest) * 0.5
        for i in range(3):
            var j = (i + 1) % 3
            var k = (i + 2) % 3
            q[i] = (r[j][k] - r[k][j]) / (4.0 * q[3])
    else:
        for i in range(3):
            if largest == r[i][i]:
                var j = (i + 1) % 3
                var k = (i + 2) % 3
                q[i] = sqrt(largest * 0.5 + (1.0 - trace) / 4.0)
                q[3] = (r[j][k] - r[k][j]) / (4.0 * q[i])
                q[j] = (r[i][j] + r[j][i]) / (4.0 * q[i])
                q[k] = (r[i][k] + r[k][i]) / (4.0 * q[i])
    return q


def _axes_from_quaternion(q: _Vector) -> _Mat3:
    var diagonal = q[3] * q[3] - _dot(q, q)
    var result = _Mat3(fill=_Vector(0.0))
    var product = _outer(q, q)
    var spin = _skew(q)
    for i in range(3):
        result[i][i] = diagonal
        result[i] += 2.0 * product[i]
        result[i] += (2.0 * q[3]) * spin[i]
        result[i][3] = 0.0
    return result


def _reference_axes(values: StaticTuple[Float64, 9]) -> _Mat3:
    var axes = _Mat3(fill=_Vector(0.0))
    for i in range(3):
        axes[i] = _Vector(values[3 * i], values[3 * i + 1], values[3 * i + 2], 0.0)
    return axes


def _absolute_mean_axes(axes_i: _Mat3, axes_j: _Mat3) -> _Mat3:
    # CorotCrdTransf3d obtains the midpoint frame from the tangent-scaled
    # pseudo-vector of the relative rotation matrix Rj * Ri^T.
    var relative_rotation = _Mat3(fill=_Vector(0.0))
    for j in range(3):
        for k in range(3):
            relative_rotation[j] += axes_j[k] * axes_i[k][j]
    var relative_q = _quaternion_from_axes(relative_rotation)
    var half_spin = _Vector(0.0)
    for i in range(3):
        half_spin[i] = (2.0 * relative_q[i] / relative_q[3]) / 2.0
    var skew = _skew(half_spin)
    var half_rotation = _Mat3(fill=_Vector(0.0))
    var scale = 1.0 / (1.0 + _dot(half_spin, half_spin) / 4.0)
    for j in range(3):
        var column = skew[j]
        for k in range(3):
            column += skew[k] * (0.5 * skew[j][k])
        half_rotation[j][j] = 1.0
        half_rotation[j] += column * scale
    var mean = _Mat3(fill=_Vector(0.0))
    for j in range(3):
        for k in range(3):
            mean[j] += half_rotation[k] * axes_i[j][k]
    return mean


@fieldwise_init
struct _NodalTriads(ImplicitlyCopyable, Movable):
    var spin_i: _Vector
    var spin_j: _Vector
    var q_i: _Vector
    var q_j: _Vector

    def __init__(out self):
        var identity = _Vector(0.0, 0.0, 0.0, 1.0)
        self = _NodalTriads(_Vector(0.0), _Vector(0.0), identity, identity)


struct Corotational3dState(ImplicitlyCopyable, Movable):
    var trial: _NodalTriads
    var committed: _NodalTriads
    var absolute_axes: Bool

    def __init__(out self):
        self.trial = _NodalTriads()
        self.committed = _NodalTriads()
        self.absolute_axes = False

    def initialize_reference_axes(mut self, axes: StaticTuple[Float64, 9]):
        if not self.absolute_axes:
            var reference = _quaternion_from_axes(_reference_axes(axes))
            self.trial.q_i = reference
            self.trial.q_j = reference
            self.committed = self.trial
            self.absolute_axes = True

    def update(mut self, u: List[Float64]):
        var spin_i = _Vector(u[3], u[4], u[5], 0.0)
        var spin_j = _Vector(u[9], u[10], u[11], 0.0)
        self.trial.q_i = _quaternion_product(
            _quaternion(spin_i - self.trial.spin_i), self.trial.q_i
        )
        self.trial.q_j = _quaternion_product(
            _quaternion(spin_j - self.trial.spin_j), self.trial.q_j
        )
        self.trial.spin_i = spin_i
        self.trial.spin_j = spin_j

    def commit(mut self):
        self.committed = self.trial

    def revert(mut self):
        self.trial = self.committed


struct Corotational3dTrial(Copyable, Movable):
    var axes_i: _Mat3
    var axes_j: _Mat3
    var mean_axes: _Mat3
    var length: Float64
    var e1: _Vector
    var e2: _Vector
    var e3: _Vector
    var midpoint: _Vector
    var denominators: Array[Float64, 6]
    var angles: Array[Float64, 6]
    var basic: Array[Float64, 6]

    def __init__(
        out self,
        reference_axes: StaticTuple[Float64, 9],
        length: Float64,
        u: List[Float64],
        state: Corotational3dState,
        element_chord: Optional[_Vector] = None,
    ):
        ref triads = state.trial
        var delta = _Vector(u[6] - u[0], u[7] - u[1], u[8] - u[2], 0.0)
        if state.absolute_axes:
            self.axes_i = _axes_from_quaternion(triads.q_i)
            self.axes_j = _axes_from_quaternion(triads.q_j)
            self.mean_axes = _absolute_mean_axes(self.axes_i, self.axes_j)
        else:
            var frame = _reference_axes(reference_axes)
            var inverse_i = -triads.q_i
            inverse_i[3] = triads.q_i[3]
            var relative = _quaternion_product(triads.q_j, inverse_i)
            # The half tangent-scaled pseudo-vector gives the mean nodal triad.
            relative[3] *= 2.0
            relative /= sqrt(_dot(relative, relative) + relative[3] * relative[3])
            var mean = _quaternion_product(relative, triads.q_i)
            self.axes_i = _Mat3(fill=_Vector(0.0))
            self.axes_j = _Mat3(fill=_Vector(0.0))
            self.mean_axes = _Mat3(fill=_Vector(0.0))
            for i in range(3):
                self.axes_i[i] = _rotate(triads.q_i, frame[i])
                self.axes_j[i] = _rotate(triads.q_j, frame[i])
                self.mean_axes[i] = _rotate(mean, frame[i])
        var reference_chord = (
            element_chord.value() if state.absolute_axes
            and element_chord else length
            * _Vector(reference_axes[0], reference_axes[1], reference_axes[2], 0.0)
        )

        var chord = reference_chord + delta
        self.length = sqrt(_dot(chord, chord))
        if self.length == 0.0:
            abort("zero-length deformed beam")
        self.e1 = chord / self.length
        self.midpoint = 0.5 * (self.e1 + self.mean_axes[0])
        self.e2 = self.mean_axes[1] - _dot(self.mean_axes[1], self.e1) * self.midpoint
        self.e3 = self.mean_axes[2] - _dot(self.mean_axes[2], self.e1) * self.midpoint
        self.basic = Array[Float64, 6](fill=0.0)
        self.angles = Array[Float64, 6](fill=0.0)
        self.denominators = Array[Float64, 6](fill=0.0)
        if state.absolute_axes:
            self.basic[0] = (
                2.0 * _dot(reference_chord + 0.5 * delta, delta) / (self.length + length)
            )
        else:
            self.basic[0] = _dot(2.0 * reference_chord + delta, delta) / (
                self.length + sqrt(_dot(reference_chord, reference_chord))
            )

        comptime for end in range(2):
            var axes = self.axes_i.copy() if end == 0 else self.axes_j.copy()
            var a1 = axes[0]
            var a2 = axes[1]
            var a3 = axes[2]
            var spin_x = 0.5 * (_dot(a2, self.e3) - _dot(a3, self.e2))
            var spin_z = 0.5 * (_dot(a1, self.e2) - _dot(a2, self.e1))
            var spin_y = 0.5 * (_dot(a3, self.e1) - _dot(a1, self.e3))
            var torsion_sign = -1.0 if end == 0 else 1.0
            self.angles[3 * end] = asin(spin_x)
            self.angles[3 * end + 1] = asin(spin_z)
            self.angles[3 * end + 2] = -asin(spin_y)
            self.denominators[3 * end] = 2.0 * sqrt(1.0 - spin_x * spin_x)
            self.denominators[3 * end + 1] = 2.0 * sqrt(1.0 - spin_z * spin_z)
            self.denominators[3 * end + 2] = 2.0 * sqrt(1.0 - spin_y * spin_y)
            self.basic[5] += torsion_sign * self.angles[3 * end]
            self.basic[1 + end] = self.angles[3 * end + 1]
            self.basic[3 + end] = -self.angles[3 * end + 2]

    def _jacobian(self) -> _Jacobian:
        var jacobian = _Jacobian(fill=_Vector(0.0))
        jacobian[0] = -self.e1
        jacobian[2] = self.e1
        var r1 = self.mean_axes[0]
        var r2 = self.mean_axes[1]
        var r3 = self.mean_axes[2]
        var r2_along_chord = _dot(r2, self.e1)
        var r3_along_chord = _dot(r3, self.e1)

        comptime for end in range(2):
            var axes = self.axes_i.copy() if end == 0 else self.axes_j.copy()
            var a1 = axes[0]
            var a2 = axes[1]
            var a3 = axes[2]
            var torsion_sign = -1.0 if end == 0 else 1.0

            comptime for j in range(3):
                var basis = _Vector(0.0)
                basis[j] = 1.0

                comptime for block in range(4):
                    var de1 = _Vector(0.0)
                    var dr1 = _Vector(0.0)
                    var dr2 = _Vector(0.0)
                    var dr3 = _Vector(0.0)
                    var da1 = _Vector(0.0)
                    var da2 = _Vector(0.0)
                    var da3 = _Vector(0.0)

                    comptime if block % 2 == 0:
                        var sign = -1.0 if block == 0 else 1.0
                        de1 = (sign / self.length) * (basis - _dot(basis, self.e1) * self.e1)
                    else:
                        # CorotCrdTransf3d's L matrix splits the mean spin
                        # equally between the two end rotations.
                        dr1 = 0.5 * _cross(basis, r1)
                        dr2 = 0.5 * _cross(basis, r2)
                        dr3 = 0.5 * _cross(basis, r3)

                        comptime if block == 2 * end + 1:
                            da1 = _cross(basis, a1)
                            da2 = _cross(basis, a2)
                            da3 = _cross(basis, a3)
                    var dm = 0.5 * (de1 + dr1)
                    var de2 = (
                        dr2
                        - (_dot(dr2, self.e1) + _dot(r2, de1)) * self.midpoint
                        - r2_along_chord * dm
                    )
                    var de3 = (
                        dr3
                        - (_dot(dr3, self.e1) + _dot(r3, de1)) * self.midpoint
                        - r3_along_chord * dm
                    )
                    jacobian[20 + block][j] += (
                        torsion_sign
                        * (_dot(da2, self.e3) + _dot(a2, de3) - _dot(da3, self.e2) - _dot(a3, de2))
                        / self.denominators[3 * end + 0]
                    )
                    jacobian[4 * (1 + end) + block][j] = (
                        _dot(da1, self.e2) + _dot(a1, de2) - _dot(da2, self.e1) - _dot(a2, de1)
                    ) / self.denominators[3 * end + 1]
                    jacobian[4 * (3 + end) + block][j] = (
                        _dot(da3, self.e1) + _dot(a3, de1) - _dot(da1, self.e3) - _dot(a1, de3)
                    ) / self.denominators[3 * end + 2]

        return jacobian^

    def geometric_tangent(
        self,
        q: StaticTuple[Float64, 6],
        jacobian: _Jacobian,
        mut tangent: _Tangent,
    ):
        var local_force = StaticTuple[Float64, 6](fill=0.0)
        local_force[0] = -q[5]
        local_force[1] = q[1]
        local_force[2] = -q[3]
        local_force[3] = q[5]
        local_force[4] = q[2]
        local_force[5] = -q[4]
        self._geometric_tangent(q[0], local_force, jacobian, tangent)

    def _geometric_tangent(
        self,
        axial: Float64,
        local_force: StaticTuple[Float64, 6],
        jacobian: _Jacobian,
        mut tangent: _Tangent,
    ):
        var length = self.length
        var e1 = self.e1
        var r1 = self.mean_axes[0]
        var r2 = self.mean_axes[1]
        var r3 = self.mean_axes[2]
        var e2 = self.e2
        var e3 = self.e3
        var projection = _outer(-e1, e1)
        for i in range(3):
            projection[i][i] += 1.0
            projection[i] /= length
        _add_translation_block(tangent, projection, axial)

        var l2 = _mean_axis_blocks(r1, r2, e1, projection)
        var l3 = _mean_axis_blocks(r1, r3, e1, projection)
        var m = StaticTuple[Float64, 6](fill=0.0)
        for i in range(6):
            m[i] = local_force[i] / (2.0 * cos(self.angles[i]))

        var i_axes = self.axes_i.copy()
        var j_axes = self.axes_j.copy()
        var v = (m[1] * i_axes[1] + m[2] * i_axes[2] + m[4] * j_axes[1] + m[5] * j_axes[2]) / length
        var projected_v = _apply(projection, v)
        var translation = _combine(_outer(projected_v, e1), _outer(e1, projected_v), 1.0, 1.0)
        translation = _combine(translation, projection, 1.0, _dot(e1, v))
        _add_translation_block(tangent, translation, 1.0)

        var skew_e1 = _skew(e1)
        var skew_e2 = _skew(e2)
        var skew_e3 = _skew(e3)

        comptime for end in range(2):
            var axes = i_axes.copy() if end == 0 else j_axes.copy()
            var rotation = 3 + 6 * end
            var torsion = m[3] if end == 0 else -m[3]
            var bend_z = m[3 * end + 1]
            var bend_y = m[3 * end + 2]
            var skew_r1 = _skew(axes[0])
            var skew_r2 = _skew(axes[1])
            var skew_r3 = _skew(axes[2])

            # Ks3 couples variation of the mean frame to the end triad.
            var sm2 = _skew(-torsion * axes[2] - bend_z * axes[0])
            var sm3 = _skew(torsion * axes[1] - bend_y * axes[0])
            var coupling = _combine(_matmul(l2[0], sm2), _matmul(l3[0], sm3), 1.0, 1.0)
            _add_translation_rotation_blocks(tangent, coupling, rotation, 1.0)
            coupling = _combine(_matmul(l2[1], sm2), _matmul(l3[1], sm3), 1.0, 1.0)
            for end_row in range(2):
                var row = 3 + 6 * end_row
                _add_block(tangent, coupling, row, rotation, 1.0)
                _add_block[True](tangent, coupling, rotation, row, 1.0)

            # Ks4 and Ks5 differentiate the terms attached to one end.
            var end_rotation = _combine(
                _matmul(skew_e2, skew_r3), _matmul(skew_e3, skew_r2), torsion, -torsion
            )
            end_rotation = _combine(end_rotation, _matmul(skew_e2, skew_r1), 1.0, bend_z)
            end_rotation = _combine(end_rotation, _matmul(skew_e3, skew_r1), 1.0, bend_y)
            var bending_skew = _skew(bend_z * axes[1] + bend_y * axes[2])
            end_rotation = _combine(end_rotation, _matmul(skew_e1, bending_skew), 1.0, -1.0)
            _add_block(tangent, end_rotation, rotation, rotation, 1.0)
            _add_translation_rotation_blocks(
                tangent,
                _matmul(projection, bending_skew),
                rotation,
                -1.0,
            )
            _add_mean_axis_geometric_tangent(
                tangent, projection, length, e1, r1, r2, axes[0], bend_z
            )
            _add_mean_axis_geometric_tangent(
                tangent, projection, length, e1, r1, r3, axes[0], bend_y
            )
        _add_mean_axis_geometric_tangent(
            tangent, projection, length, e1, r1, r2, i_axes[2] - j_axes[2], m[3]
        )
        _add_mean_axis_geometric_tangent(
            tangent, projection, length, e1, r1, r3, j_axes[1] - i_axes[1], m[3]
        )

        # The derivative of asin contributes the diagonal terms in T^T D T.
        comptime for end in range(2):
            var weight_x = local_force[3 * end] * tan(self.angles[3 * end])
            var weight_z = local_force[3 * end + 1] * tan(self.angles[3 * end + 1])
            var weight_y = local_force[3 * end + 2] * tan(self.angles[3 * end + 2])
            var torsion_row = self._end_torsion_jacobian[end](l2, l3)
            for i in range(12):
                var i_block = i // 3
                var i_lane = i % 3
                var x = weight_x * torsion_row[i_block][i_lane]
                var z = weight_z * jacobian[4 * (1 + end) + i_block][i_lane]
                var y = weight_y * jacobian[4 * (3 + end) + i_block][i_lane]
                for block in range(4):
                    tangent[4 * i + block] += (
                        x * torsion_row[block]
                        + z * jacobian[4 * (1 + end) + block]
                        + y * jacobian[4 * (3 + end) + block]
                    )

    def _end_torsion_jacobian[
        end: Int
    ](self, l2: Tuple[_Mat3, _Mat3], l3: Tuple[_Mat3, _Mat3]) -> StaticTuple[_Vector, 4]:
        var axes = self.axes_i.copy() if end == 0 else self.axes_j.copy()
        var denominator = self.denominators[3 * end]
        var row = StaticTuple[_Vector, 4](fill=_Vector(0.0))
        row[0] = (_apply(l3[0], axes[1]) - _apply(l2[0], axes[2])) / denominator
        row[2] = -row[0]
        row[1] = (_apply(l3[1], axes[1]) - _apply(l2[1], axes[2])) / denominator
        row[3] = row[1]
        row[2 * end + 1] += (_cross(axes[1], self.e3) - _cross(axes[2], self.e2)) / denominator
        return row


def _mean_axis_blocks(
    r1: _Vector, axis: _Vector, e1: _Vector, projection: _Mat3
) -> Tuple[_Mat3, _Mat3]:
    var along_chord = _dot(axis, e1)
    var chord_plus_axis = e1 + r1
    var skew_axis = _skew(axis)
    var translation = _combine(
        projection,
        _outer(_apply(projection, axis), chord_plus_axis),
        0.5 * along_chord,
        0.5,
    )
    var rotation = _combine(skew_axis, _skew(r1), 0.5, -0.25 * along_chord)
    rotation = _combine(rotation, _outer(_cross(axis, e1), chord_plus_axis), 1.0, -0.25)
    return (translation, rotation)


def _add_mean_axis_geometric_tangent(
    mut tangent: _Tangent,
    projection: _Mat3,
    length: Float64,
    e1: _Vector,
    r1: _Vector,
    axis: _Vector,
    z: _Vector,
    scale: Float64,
):
    # The Ks2 blocks in CorotCrdTransf3d::getKs2Matrix.
    var axis_e1 = _dot(axis, e1)
    var z_e1 = _dot(z, e1)
    var z_r1 = _dot(z, r1)
    var d = z_e1 + z_r1
    var az = _apply(projection, z)
    var ar = _apply(projection, axis)
    var u = _combine(_outer(az, ar), _outer(az, e1), -0.5, axis_e1 / (2.0 * length))
    u = _combine(u, _outer(ar, e1), 1.0, d / (2.0 * length))
    _add_translation_block(tangent, u, scale)
    var transpose = _Mat3(fill=_Vector(0.0))
    for i in range(3):
        for j in range(3):
            transpose[i][j] = u[j][i]
    _add_translation_block(tangent, transpose, scale)
    _add_translation_block(
        tangent, projection, scale * axis_e1 * (2.0 * z_e1 + z_r1) / (2.0 * length)
    )

    var sr = _skew(axis)
    var sr1 = _skew(r1)
    var sz = _skew(z)
    var se1 = _skew(e1)
    var mixed = _combine(_matmul(_outer(az, e1), sr), _matmul(_outer(ar, z), sr1), -0.25, -0.25)
    mixed = _combine(mixed, _matmul(projection, sr), 1.0, -0.25 * d)
    _add_translation_rotation_blocks(tangent, mixed, 3, scale)
    _add_translation_rotation_blocks(tangent, mixed, 9, scale)
    var rotational = _combine(
        _matmul(sz, sr1), _matmul(_outer(_cross(r1, z), e1), sr), -0.125 * axis_e1, 0.125
    )
    rotational = _combine(rotational, _matmul(_outer(_cross(axis, e1), z), sr1), 1.0, 0.125)
    rotational = _combine(rotational, _matmul(se1, sr), 1.0, -0.125 * d)
    rotational = _combine(rotational, _matmul(sz, sr), 1.0, 0.25)
    for i in range(2):
        for j in range(2):
            _add_block(tangent, rotational, 3 + 6 * i, 3 + 6 * j, scale)


def _chord_projection(trial: Corotational3dTrial) -> _Mat3:
    var projection = _outer(-trial.e1, trial.e1)
    for i in range(3):
        projection[i][i] += 1.0
        projection[i] /= trial.length
    return projection


def _add_geometric_tangent(
    trial: Corotational3dTrial,
    q: StaticTuple[Float64, 6],
    local: _LocalJacobian,
    mut tangent: _Tangent,
):
    var projection = _chord_projection(trial)
    _add_translation_block(tangent, projection, q[0])

    var local_force = StaticTuple[Float64, 6](fill=0.0)
    var m = StaticTuple[Float64, 6](fill=0.0)
    for i in range(6):
        local_force[i] = _LOCAL_SIGNS[i] * q[_LOCAL_TO_BASIC[i]]
        m[i] = local_force[i] / (2.0 * cos(trial.angles[i]))
    var r2 = trial.mean_axes[1]
    var r3 = trial.mean_axes[2]
    var l2 = _local_mean_axis(trial, r2, projection)
    var l3 = _local_mean_axis(trial, r3, projection)
    var e1 = trial.e1
    var se1 = _skew(e1)
    var se2 = _skew(trial.e2)
    var se3 = _skew(trial.e3)

    # Ks3 couples the midpoint and nodal triads.
    for end in range(2):
        var axes = trial.axes_i.copy() if end == 0 else trial.axes_j.copy()
        var rotation = 3 + 6 * end
        var torsion_sign = 1.0 if end == 0 else -1.0
        var sk1 = _skew(axes[0])
        var sk2 = _skew(axes[1])
        var sk3 = _skew(axes[2])
        var sm2 = _combine(sk3, sk1, m[3], torsion_sign * m[3 * end + 1])
        var sm3 = _combine(sk2, sk1, m[3], -torsion_sign * m[3 * end + 2])
        var coupling = StaticTuple[_Mat3, 4](fill=_Mat3(fill=_Vector(0.0)))
        for block in range(4):
            var l2_block = l2[0] if block % 2 == 0 else l2[1]
            var l3_block = l3[0] if block % 2 == 0 else l3[1]
            var sign = -torsion_sign if block != 2 else torsion_sign
            _add_matrix_product(coupling[block], l2_block, sm2, sign)
            _add_matrix_product(coupling[block], l3_block, sm3, -sign)
            _add_block(tangent, coupling[block], 3 * block, rotation, 1.0)
        for block in range(4):
            _add_block[True](tangent, coupling[block], rotation, 3 * block, 1.0)

    # Ks4 differentiates the nodal triads.
    for end in range(2):
        var axes = trial.axes_i.copy() if end == 0 else trial.axes_j.copy()
        var rotation = 3 + 6 * end
        var torsion = m[3] if end == 0 else -m[3]
        var bend_z = m[3 * end + 1]
        var bend_y = m[3 * end + 2]
        var sk1 = _skew(axes[0])
        var sk2 = _skew(axes[1])
        var sk3 = _skew(axes[2])
        var end_rotation = _matrix_product(se2, sk3, torsion)
        _add_matrix_product(end_rotation, se3, sk2, -torsion)
        _add_matrix_product(end_rotation, se2, sk1, bend_z)
        _add_matrix_product(end_rotation, se1, sk2, -bend_z)
        _add_matrix_product(end_rotation, se3, sk1, bend_y)
        _add_matrix_product(end_rotation, se1, sk3, -bend_y)
        _add_block(tangent, end_rotation, rotation, rotation, 1.0)

    # Ks5 differentiates the chord projection.
    var v = trial.axes_i[1] * m[1]
    v += trial.axes_i[2] * m[2]
    v += trial.axes_j[1] * m[4]
    v += trial.axes_j[2] * m[5]
    v /= trial.length
    var translation = _Mat3(fill=_Vector(0.0))
    var e1_dot_v = _dot(e1, v)
    for i in range(3):
        translation[i] = e1_dot_v * projection[i]
    _add_matrix_product(translation, projection, _outer(v, e1), 1.0)
    _add_matrix_product(translation, _outer(e1, v), projection, 1.0)
    _add_translation_block(tangent, translation, 1.0)
    for end in range(2):
        var axes = trial.axes_i.copy() if end == 0 else trial.axes_j.copy()
        var rotation = 3 + 6 * end
        var coupling = _matrix_product(projection, _skew(axes[1]), -m[3 * end + 1])
        _add_matrix_product(coupling, projection, _skew(axes[2]), -m[3 * end + 2])
        _add_translation_rotation_blocks(tangent, coupling, rotation, 1.0)

    # Ks2 is the six weighted midpoint-frame derivatives.
    _add_local_mean_axis_geometric_tangent(
        tangent, trial, projection, r2, trial.axes_i[2] - trial.axes_j[2], m[3]
    )
    _add_local_mean_axis_geometric_tangent(
        tangent, trial, projection, r3, trial.axes_j[1] - trial.axes_i[1], m[3]
    )
    _add_local_mean_axis_geometric_tangent(tangent, trial, projection, r2, trial.axes_i[0], m[1])
    _add_local_mean_axis_geometric_tangent(tangent, trial, projection, r3, trial.axes_i[0], m[2])
    _add_local_mean_axis_geometric_tangent(tangent, trial, projection, r2, trial.axes_j[0], m[4])
    _add_local_mean_axis_geometric_tangent(tangent, trial, projection, r3, trial.axes_j[0], m[5])

    # Differentiate asin for each of the two nodal torsion and four bending rows.
    for a in range(6):
        var weight = local_force[a] * tan(trial.angles[a])
        for i in range(12):
            var value = local[4 * a + i // 3][i % 3] * weight
            for block in range(4):
                tangent[4 * i + block] += value * local[4 * a + block]


def _add_local_mean_axis_geometric_tangent(
    mut tangent: _Tangent,
    trial: Corotational3dTrial,
    projection: _Mat3,
    axis: _Vector,
    z: _Vector,
    scale: Float64,
):
    # The three 3x3 Ks2 blocks in CorotCrdTransf3d::getKs2Matrix.
    var e1 = trial.e1
    var r1 = trial.mean_axes[0]
    var twice_length = 2.0 * trial.length
    var axis_e1 = _dot(axis, e1)
    var z_e1 = _dot(z, e1)
    var z_r1 = _dot(z, r1)
    var d = z_e1 + z_r1
    var z_e1_outer = _outer(z, e1)
    var inner = _matrix_product(_outer(z, axis), projection, -0.5)
    var u = _matrix_product(projection, inner, 1.0)
    _add_matrix_product(u, projection, z_e1_outer, axis_e1 / twice_length)
    _add_matrix_product(u, projection, _outer(axis, e1), d / twice_length)
    var translation = u.copy()
    var translation_scale = axis_e1 * (2.0 * z_e1 + z_r1) / twice_length
    for j in range(3):
        for i in range(3):
            translation[j][i] += u[i][j]
        translation[j] += projection[j] * translation_scale
    _add_translation_block(tangent, translation, scale)

    var sr = _skew(axis)
    var sr1 = _skew(r1)
    var sz = _skew(z)
    var se1 = _skew(e1)
    inner = _matrix_product(projection, z_e1_outer, -1.0)
    var mixed = _matrix_product(inner, sr, 0.25)
    inner = _matrix_product(projection, _outer(axis, z), -1.0)
    _add_matrix_product(mixed, inner, sr1, 0.25)
    _add_matrix_product(mixed, projection, sr, -0.25 * d)
    _add_translation_rotation_blocks(tangent, mixed, 3, scale)
    _add_translation_rotation_blocks(tangent, mixed, 9, scale)

    var rotational = _matrix_product(sz, sr1, -0.125 * axis_e1)
    inner = _matrix_product(sr1, z_e1_outer, 1.0)
    _add_matrix_product(rotational, inner, sr, 0.125)
    inner = _matrix_product(sr, _outer(e1, z), 1.0)
    _add_matrix_product(rotational, inner, sr1, 0.125)
    _add_matrix_product(rotational, se1, sr, -0.125 * d)
    _add_matrix_product(rotational, sz, sr, 0.25)
    for i in range(2):
        for j in range(2):
            _add_block(tangent, rotational, 3 + 6 * i, 3 + 6 * j, scale)


def _add_applied(mut out: _Vector, matrix: _Mat3, vector: _Vector, factor: Float64 = 1.0):
    for col in range(3):
        out += (factor * vector[col]) * matrix[col]


def _local_mean_axis(
    trial: Corotational3dTrial, axis: _Vector, projection: _Mat3
) -> Tuple[_Mat3, _Mat3]:
    var r1 = trial.mean_axes[0]
    var e1 = trial.e1
    var along = _dot(axis, e1)
    var axis_skew = _skew(axis)
    var mean_skew = _skew(r1)
    var translation = _Mat3(fill=_Vector(0.0))
    var rotation = _Mat3(fill=_Vector(0.0))
    for col in range(3):
        var chord = e1[col] + r1[col]
        translation[col] = (along * 0.5) * projection[col]
        _add_applied(translation[col], projection, chord * axis, 0.5)
        rotation[col] = 0.5 * axis_skew[col]
        rotation[col] += (-along / 4.0) * mean_skew[col]
        _add_applied(rotation[col], axis_skew, chord * e1, -0.25)
    return (translation, rotation)


def _local_corotational_jacobian(trial: Corotational3dTrial) -> _LocalJacobian:
    var result = _LocalJacobian(fill=_Vector(0.0))
    var projection = _chord_projection(trial)
    var l2 = _local_mean_axis(trial, trial.mean_axes[1], projection)
    var l3 = _local_mean_axis(trial, trial.mean_axes[2], projection)
    for end in range(2):
        var axes = trial.axes_i.copy() if end == 0 else trial.axes_j.copy()
        var end_block = 2 * end + 1
        var torsion = 12 * end
        var bend_z = torsion + 4
        var bend_y = torsion + 8
        var s1 = _skew(axes[0])
        var s2 = _skew(axes[1])
        var s3 = _skew(axes[2])

        _add_applied(result[torsion + end_block], s3, trial.e2, -1.0)
        _add_applied(result[torsion + end_block], s2, trial.e3)
        _add_applied(result[bend_z + end_block], s2, trial.e1, -1.0)
        _add_applied(result[bend_z + end_block], s1, trial.e2)
        _add_applied(result[bend_y + end_block], s3, trial.e1, -1.0)
        _add_applied(result[bend_y + end_block], s1, trial.e3)

        _add_applied(result[bend_z], projection, axes[1])
        _add_applied(result[bend_y], projection, axes[2])
        result[bend_z + 2] = -result[bend_z]
        result[bend_y + 2] = -result[bend_y]

        for block in range(4):
            var sign = -1.0 if block == 2 else 1.0
            var l2_block = l2[0] if block % 2 == 0 else l2[1]
            var l3_block = l3[0] if block % 2 == 0 else l3[1]
            var x = _Vector(0.0)
            var z = _Vector(0.0)
            var y = _Vector(0.0)
            _add_applied(x, l3_block, axes[1], sign)
            _add_applied(x, l2_block, axes[2], -sign)
            _add_applied(z, l2_block, axes[0], sign)
            _add_applied(y, l3_block, axes[0], sign)
            result[torsion + block] += x
            result[bend_z + block] += z
            result[bend_y + block] += y

        for row in range(3):
            var divisor = 2.0 * cos(trial.angles[3 * end + row])
            for block in range(4):
                result[torsion + 4 * row + block] /= divisor
    result[24] = -trial.e1
    result[26] = trial.e1
    return result^


def corotational3d_resisting_force_and_tangent(
    trial: Corotational3dTrial,
    q: StaticTuple[Float64, 6],
    k_axial_bending: StaticTuple[Float64, 25],
    k_torsion: Float64,
    mut force: List[Float64],
    mut tangent: List[List[Float64]],
):
    var local = _local_corotational_jacobian(trial)
    var weighted = Array[_Vector, 28](fill=_Vector(0.0))
    # Tp moves the six basic components into the seven local coordinates.
    # Transform kl = Tp^T kb Tp before accumulating T^T kl T.
    comptime for a in range(7):
        comptime ai = _LOCAL_TO_BASIC[a]
        comptime for b in range(7):
            comptime bi = _LOCAL_TO_BASIC[b]
            var value = 0.0
            comptime if ai == 5 and bi == 5:
                value = k_torsion
            elif ai < 5 and bi < 5:
                value = k_axial_bending[5 * ai + bi]
            value *= _LOCAL_SIGNS[a] * _LOCAL_SIGNS[b]
            for block in range(4):
                weighted[4 * a + block] += value * local[4 * b + block]

    var stiffness = _Tangent(fill=_Vector(0.0))
    for i in range(12):
        var i_block = i // 3
        var i_lane = i % 3
        var force_i = 0.0
        comptime for a in range(7):
            var entry = local[4 * a + i_block][i_lane]
            force_i += entry * (q[_LOCAL_TO_BASIC[a]] * _LOCAL_SIGNS[a])
            for block in range(4):
                stiffness[4 * i + block] += entry * weighted[4 * a + block]
        force[i] = force_i

    _add_geometric_tangent(trial, q, local, stiffness)
    for i in range(12):
        ref row = tangent[i]
        for block in range(4):
            var entries = stiffness[4 * i + block]

            comptime for lane in range(3):
                row[3 * block + lane] = entries[lane]


def corotational3d_coupled_resisting_force_and_tangent(
    trial: Corotational3dTrial,
    q: Array[Float64, 6],
    stiffness: Array[Float64, 36],
    mut force: List[Float64],
    mut tangent: List[List[Float64]],
):
    var jacobian = trial._jacobian()
    var weighted = Array[_Vector, 24](fill=_Vector(0.0))
    for a in range(6):
        for block in range(4):
            for b in range(6):
                weighted[4 * a + block] += stiffness[6 * a + b] * jacobian[4 * b + block]
    var global_stiffness = _Tangent(fill=_Vector(0.0))
    for i in range(12):
        var i_block = i // 3
        var i_lane = i % 3
        force[i] = 0.0
        for a in range(6):
            force[i] += q[a] * jacobian[4 * a + i_block][i_lane]
        for block in range(4):
            for a in range(6):
                global_stiffness[4 * i + block] += (
                    jacobian[4 * a + i_block][i_lane] * weighted[4 * a + block]
                )
    var load = StaticTuple[Float64, 6](fill=0.0)
    for i in range(6):
        load[i] = q[i]
    trial.geometric_tangent(load, jacobian, global_stiffness)
    for i in range(12):
        for block in range(4):
            for lane in range(3):
                tangent[i][3 * block + lane] = global_stiffness[4 * i + block][lane]


comptime WarpingVector = Array[Float64, 9]
comptime WarpingMatrix = Array[Float64, 81]


def warping3d_basic_coordinates(
    trial: Corotational3dTrial, axes: StaticTuple[Float64, 9], length: Float64, u: List[Float64]
) -> WarpingVector:
    var result = WarpingVector(fill=0.0)
    for i in range(3):
        result[i] = trial.angles[i]
        result[4 + i] = trial.angles[3 + i]
    result[3] = u[6]
    result[7] = u[13]
    # Use the same midpoint chord projection as CorotCrdTransfWarping3d.
    for i in range(3):
        var delta = u[7 + i] - u[i]
        result[8] += (length * axes[i] + 0.5 * delta) * delta
    result[8] *= 2.0 / (trial.length + length)
    return result^


def warping3d_global_response(
    trial: Corotational3dTrial,
    force: WarpingVector,
    basic_stiffness: WarpingMatrix,
    tangent: Bool,
    mut global_force: List[Float64],
    mut global_stiffness: List[Float64],
):
    var ordinary = trial._jacobian()
    var projection = _outer(-trial.e1, trial.e1)
    for i in range(3):
        projection[i][i] += 1.0
        projection[i] /= trial.length
    var r = trial.mean_axes.copy()
    var l2 = _mean_axis_blocks(r[0], r[1], trial.e1, projection)
    var l3 = _mean_axis_blocks(r[0], r[2], trial.e1, projection)
    var torsion_i = trial._end_torsion_jacobian[0](l2, l3)
    var torsion_j = trial._end_torsion_jacobian[1](l2, l3)
    var jacobian = Array[Array[Float64, 14], 9](fill=Array[Float64, 14](fill=0.0))
    var indices: Array[Int, 12] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    for i in range(12):
        var block = i // 3
        var lane = i % 3
        var col = indices[i]
        jacobian[0][col] = torsion_i[block][lane]
        jacobian[1][col] = ordinary[4 + block][lane]
        jacobian[2][col] = -ordinary[12 + block][lane]
        jacobian[4][col] = torsion_j[block][lane]
        jacobian[5][col] = ordinary[8 + block][lane]
        jacobian[6][col] = -ordinary[16 + block][lane]
        jacobian[8][col] = ordinary[block][lane]
    jacobian[3][6] = 1.0
    jacobian[7][13] = 1.0
    for i in range(14):
        global_force[i] = 0.0
        for a in range(9):
            global_force[i] += jacobian[a][i] * force[a]

    if tangent:
        var weighted = Array[Array[Float64, 14], 9](fill=Array[Float64, 14](fill=0.0))
        for a in range(9):
            for b in range(9):
                for i in range(14):
                    weighted[a][i] += basic_stiffness[9 * a + b] * jacobian[b][i]
        for i in range(14):
            for j in range(14):
                var entry = 0.0
                for a in range(9):
                    entry += jacobian[a][i] * weighted[a][j]
                global_stiffness[14 * i + j] = entry
        var geometry = _Tangent(fill=_Vector(0.0))
        var moments = StaticTuple[Float64, 6](fill=0.0)
        for i in range(3):
            moments[i] = force[i]
            moments[3 + i] = force[4 + i]
        trial._geometric_tangent(force[8], moments, ordinary, geometry)
        for i in range(12):
            for j in range(12):
                global_stiffness[14 * indices[i] + indices[j]] += geometry[4 * i + j // 3][j % 3]
