"""Linear and polar-aligned corotational transformations for ASD shells."""

from std.collections import Array
from std.math import atan2, cos, sin, sqrt, tan
from std.os import abort

from elements.shell4 import SHELL4_DOFS, SHELL4_MATRIX_SIZE, shell4_dot_row


comptime ASDPoint = SIMD[DType.float64, 4]
comptime ASDPoints = Array[ASDPoint, 4]
comptime _Axes = Array[ASDPoint, 3]
comptime _Vector = Array[Float64, SHELL4_DOFS]
comptime _Matrix = Array[Float64, SHELL4_MATRIX_SIZE]


def _cross(a: ASDPoint, b: ASDPoint) -> ASDPoint:
    return ASDPoint(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def _dot(a: ASDPoint, b: ASDPoint) -> Float64:
    return (a * b).reduce_add()


def _unit(a: ASDPoint) -> ASDPoint:
    var length = sqrt(_dot(a, a))
    if length == 0.0:
        abort("ASDShellQ4 degenerate reference or trial geometry")
    return a / length


def _rotate(axes: _Axes, a: ASDPoint) -> ASDPoint:
    return ASDPoint(_dot(axes[0], a), _dot(axes[1], a), _dot(axes[2], a), 0.0)


struct ASDFrame(Copyable, Movable):
    var axes: _Axes
    var points: ASDPoints
    var node_count: Int

    def __init__(out self, points: ASDPoints, alpha: Float64 = 0.0, node_count: Int = 4):
        self.node_count = node_count
        var center = 0.25 * (points[0] + points[1] + points[2] + points[3])
        var diagonal = _cross(points[2] - points[0], points[3] - points[1])
        if node_count == 3:
            center = (points[0] + points[1] + points[2]) / 3.0
            diagonal = _cross(points[1] - points[0], points[2] - points[0])
        var normal = _unit(diagonal)
        var side = points[1] - points[0]
        var x = _unit(side - _dot(side, normal) * normal)
        var y = _cross(normal, x)
        self.axes = _Axes(fill=ASDPoint(0.0))
        self.axes[0] = cos(alpha) * x + sin(alpha) * y
        self.axes[1] = cos(alpha) * y - sin(alpha) * x
        self.axes[2] = normal
        self.points = ASDPoints(fill=ASDPoint(0.0))
        for i in range(node_count):
            self.points[i] = _rotate(self.axes, points[i] - center)

    def __init__(out self, *, copy: Self):
        self.node_count = copy.node_count
        self.axes = copy.axes.copy()
        self.points = copy.points.copy()


def _frame_rotation(ref_frame: ASDFrame, trial_frame: ASDFrame) -> Float64:
    var a = ref_frame.points[2] + ref_frame.points[1] - ref_frame.points[0] - ref_frame.points[3]
    var b = ref_frame.points[2] + ref_frame.points[3] - ref_frame.points[0] - ref_frame.points[1]
    var c = (
        trial_frame.points[2]
        + trial_frame.points[1]
        - trial_frame.points[0]
        - trial_frame.points[3]
    )
    var d = (
        trial_frame.points[2]
        + trial_frame.points[3]
        - trial_frame.points[0]
        - trial_frame.points[1]
    )
    if ref_frame.node_count == 3:
        a = ref_frame.points[1] - ref_frame.points[0]
        b = ref_frame.points[2] - ref_frame.points[0]
        c = trial_frame.points[1] - trial_frame.points[0]
        d = trial_frame.points[2] - trial_frame.points[0]
    # F is the center displacement map J_trial J_reference^-1. Its planar
    # polar rotation makes the local deformation gradient symmetric.
    var det = a[0] * b[1] - a[1] * b[0]
    var f11 = (c[0] * b[1] - d[0] * a[1]) / det
    var f12 = (d[0] * a[0] - c[0] * b[0]) / det
    var f21 = (c[1] * b[1] - d[1] * a[1]) / det
    var f22 = (d[1] * a[0] - c[1] * b[0]) / det
    return atan2(f21 - f12, f11 + f22)


# Quaternions store the vector part in lanes 0–2 and the scalar in lane 3.
comptime _Quaternion = SIMD[DType.float64, 4]


def _rotation_quaternion(v: ASDPoint) -> _Quaternion:
    var magnitude = sqrt(_dot(v, v))
    if magnitude == 0.0:
        return _Quaternion(0.0, 0.0, 0.0, 1.0)
    var q = (sin(0.5 * magnitude) / magnitude) * v
    q[3] = cos(0.5 * magnitude)
    return q


def _quaternion_product(a: _Quaternion, b: _Quaternion) -> _Quaternion:
    var q = a[3] * b + b[3] * a + _cross(a, b)
    q[3] = 2.0 * a[3] * b[3] - _dot(a, b)
    return q


def _frame_quaternion(axes: _Axes) -> _Quaternion:
    var tr = axes[0][0] + axes[1][1] + axes[2][2]
    if tr > max(axes[0][0], max(axes[1][1], axes[2][2])):
        var scale = 2.0 * sqrt(1.0 + tr)
        return _Quaternion(
            (axes[2][1] - axes[1][2]) / scale,
            (axes[0][2] - axes[2][0]) / scale,
            (axes[1][0] - axes[0][1]) / scale,
            0.25 * scale,
        )
    var i = 0
    if axes[1][1] >= axes[i][i]:
        i = 1
    if axes[2][2] >= axes[i][i]:
        i = 2
    var j = (i + 1) % 3
    var k = (i + 2) % 3
    var scale = 2.0 * sqrt(1.0 + axes[i][i] - axes[j][j] - axes[k][k])
    var q = _Quaternion(0.0)
    q[i] = 0.25 * scale
    q[j] = (axes[i][j] + axes[j][i]) / scale
    q[k] = (axes[i][k] + axes[k][i]) / scale
    q[3] = (axes[k][j] - axes[j][k]) / scale
    return q


def _rotation_vector(q: _Quaternion) -> ASDPoint:
    var v = ASDPoint(q[0], q[1], q[2], 0.0)
    var length = sqrt(_dot(v, v))
    if length == 0.0:
        return v
    var scale = 2.0 * atan2(length, abs(q[3])) / length
    if q[3] < 0.0:
        scale = -scale
    return scale * v


def _apply_axial_jacobian(v: ASDPoint, direction: ASDPoint) -> ASDPoint:
    var angle_sq = _dot(v, v)
    var eta = 1.0 / 12.0 + angle_sq * (
        1.0 / 720.0 + angle_sq * (1.0 / 30240.0 + angle_sq / 1209600.0)
    )
    if angle_sq >= 0.0025:
        var angle = sqrt(angle_sq)
        eta = (1.0 - 0.5 * angle * tan(1.5707963267948966 - 0.5 * angle)) / angle_sq
    var spin = _cross(v, direction)
    return direction - 0.5 * spin + eta * _cross(v, spin)


def _project_translations(mut values: _Vector, count: Int):
    for d in range(3):
        var mean = values[d] + values[6 + d] + values[12 + d]
        if count == 4:
            mean += values[18 + d]
        mean /= Float64(count)
        for n in range(count):
            values[6 * n + d] -= mean


def _load_point(values: Pointer[Float64, _], offset: Int) -> ASDPoint:
    return ASDPoint(
        values[unsafe_offset=offset],
        values[unsafe_offset=offset + 1],
        values[unsafe_offset=offset + 2],
        0.0,
    )


def _write_point(values: MutPointer[Float64, _], offset: Int, v: ASDPoint):
    for d in range(3):
        values[unsafe_offset=offset + d] = v[d]


def asd_linear_transformation(frame: ASDFrame, out_transform: MutPointer[Float64, _]):
    # The linear transformation includes the warpage correction W * T.
    for n in range(frame.node_count):
        var p = 6 * n
        var warp = 0.0
        if frame.node_count == 4:
            warp = frame.points[0][2] if n % 2 == 0 else -frame.points[0][2]
        for i in range(3):
            for j in range(3):
                out_transform[unsafe_offset=(p + i) * 24 + p + j] = frame.axes[i][j]
                out_transform[unsafe_offset=(p + i + 3) * 24 + p + j + 3] = frame.axes[i][j]
        for j in range(3):
            out_transform[unsafe_offset=p * 24 + p + 3 + j] = -warp * frame.axes[1][j]
            out_transform[unsafe_offset=(p + 1) * 24 + p + 3 + j] = warp * frame.axes[0][j]


def _transform_tangent(
    local: Pointer[Float64, _],
    left: ImmPointer[Float64, _],
    right: ImmPointer[Float64, _],
    matrix: MutPointer[Float64, _],
):
    comptime width = 4
    comptime Columns = SIMD[DType.float64, width]
    var product = _Matrix(fill=0.0)
    var product_ptr = Pointer(to=product[0])
    # Work on adjacent columns and accumulate each entry in the same k order.
    for i in range(24):
        var row = 24 * i
        for k in range(24):
            var value = local[unsafe_offset=row + k]
            if value != 0.0:
                for j in range(0, 24, width):
                    var index = row + j
                    var accumulated = product_ptr.unsafe_load[width=width](index)
                    product_ptr.unsafe_store(
                        index, accumulated + value * right.unsafe_load[width=width](24 * k + j)
                    )
    for i in range(24):
        for j in range(0, 24, width):
            var value = Columns(0.0)
            for k in range(24):
                value += left[unsafe_offset=24 * k + i] * product_ptr.unsafe_load[width=width](
                    24 * k + j
                )
            matrix.unsafe_store(24 * i + j, value)


def asd_linear_stiffness(
    local: Pointer[Float64, _], frame: ASDFrame, matrix: MutPointer[Float64, _]
):
    var transform = _Matrix(fill=0.0)
    var t = Pointer(to=transform[0])
    asd_linear_transformation(frame, t)
    _transform_tangent(local, t.as_imm(), t.as_imm(), matrix)


struct ASDCorotational(Copyable, Movable):
    var points: ASDPoints
    var reference: ASDFrame
    var inverse_initial_rotation: _Quaternion
    var trial_q: Array[_Quaternion, 4]
    var committed_q: Array[_Quaternion, 4]
    var trial_r: ASDPoints
    var committed_r: ASDPoints
    var rayleigh_frozen_tangent: List[Float64]
    var rayleigh_trial_tangent: List[Float64]

    def __init__(out self, points: ASDPoints, node_count: Int = 4):
        self.points = points.copy()
        self.reference = ASDFrame(points, node_count=node_count)
        self.inverse_initial_rotation = _frame_quaternion(self.reference.axes)
        self.inverse_initial_rotation *= _Quaternion(-1.0, -1.0, -1.0, 1.0)
        self.trial_q = Array[_Quaternion, 4](fill=_Quaternion(0.0, 0.0, 0.0, 1.0))
        self.committed_q = self.trial_q.copy()
        self.trial_r = ASDPoints(fill=ASDPoint(0.0))
        self.committed_r = self.trial_r.copy()
        self.rayleigh_frozen_tangent = []
        self.rayleigh_trial_tangent = []

    def __init__(out self, *, copy: Self):
        self.points = copy.points.copy()
        self.reference = copy.reference.copy()
        self.inverse_initial_rotation = copy.inverse_initial_rotation
        self.trial_q = copy.trial_q.copy()
        self.committed_q = copy.committed_q.copy()
        self.trial_r = copy.trial_r.copy()
        self.committed_r = copy.committed_r.copy()
        self.rayleigh_frozen_tangent = copy.rayleigh_frozen_tangent.copy()
        self.rayleigh_trial_tangent = copy.rayleigh_trial_tangent.copy()

    def commit(mut self):
        self.committed_q = self.trial_q.copy()
        self.committed_r = self.trial_r.copy()

    def revert(mut self):
        self.trial_q = self.committed_q.copy()
        self.trial_r = self.committed_r.copy()

    def local_displacement(
        mut self, u: Pointer[Float64, _], local: MutPointer[Float64, _]
    ) -> ASDFrame:
        var positions = self.points.copy()
        var count = self.reference.node_count
        for i in range(count):
            var p = 6 * i
            positions[i] += _load_point(u, p)
            var rotation = _load_point(u, p + 3)
            var delta_q = _rotation_quaternion(rotation - self.trial_r[i])
            self.trial_q[i] = _quaternion_product(delta_q, self.trial_q[i])
            self.trial_r[i] = rotation
        var initial_trial = ASDFrame(positions, node_count=count)
        var frame = ASDFrame(positions, _frame_rotation(self.reference, initial_trial), count)
        var q = _frame_quaternion(frame.axes)
        for i in range(count):
            var deformation_q = _quaternion_product(
                _quaternion_product(q, self.trial_q[i]), self.inverse_initial_rotation
            )
            _write_point(local, 6 * i, frame.points[i] - self.reference.points[i])
            _write_point(local, 6 * i + 3, _rotation_vector(deformation_q))
        return frame^


def asd_corotational_response[
    tangent: Bool
](
    frame: ASDFrame,
    local_u: Pointer[Float64, _],
    local_stiffness: Pointer[Float64, _],
    matrix: MutPointer[Float64, _],
    force: MutPointer[Float64, _],
):
    var local_force = _Vector(fill=0.0)
    for i in range(24):
        local_force[i] = shell4_dot_row(local_stiffness.unsafe_offset(24 * i), local_u)
    asd_corotational_transform[tangent](
        frame, local_u, local_stiffness, local_force^, matrix, force
    )


def asd_corotational_transform[
    tangent: Bool
](
    frame: ASDFrame,
    local_u: Pointer[Float64, _],
    local_stiffness: Pointer[Float64, _],
    var local_force: _Vector,
    matrix: MutPointer[Float64, _],
    force: MutPointer[Float64, _],
):
    var count = frame.node_count
    # With the source's polar alignment the rotation-gradient matrix is
    # zero. The EICR projector therefore only removes mean translation.
    _project_translations(local_force, count)
    for i in range(6 * count):
        var value = 0.0
        var first = (i // 3) * 3
        for j in range(3):
            value += frame.axes[j][i % 3] * local_force[first + j]
        force[unsafe_offset=i] = value

    comptime if tangent:
        var left = _Matrix(fill=0.0)
        var right = _Matrix(fill=0.0)
        for n in range(count):
            var p = n * 6
            var rotation = _load_point(local_u, p + 3)
            for j in range(3):
                var direction = ASDPoint(frame.axes[0][j], frame.axes[1][j], frame.axes[2][j], 0.0)
                var axial = _apply_axial_jacobian(rotation, direction)
                for i in range(3):
                    left[(p + i + 3) * 24 + p + j + 3] = direction[i]
                    right[(p + i + 3) * 24 + p + j + 3] = axial[i]
                    var fraction = 1.0 / Float64(count)
                    for m in range(count):
                        var factor = 1.0 - fraction if m == n else -fraction
                        var index = (6 * m + i) * 24 + p + j
                        left[index] = factor * direction[i]
                        right[index] = left[index]
        _transform_tangent(local_stiffness, Pointer(to=left[0]), Pointer(to=right[0]), matrix)
