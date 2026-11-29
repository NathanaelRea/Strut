from std.collections import List
from std.ffi import external_call
from std.math import sqrt

from elements.zero_length_contact import ContactPoint3D


def _dot(a: ContactPoint3D, b: ContactPoint3D) -> Float64:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: ContactPoint3D, b: ContactPoint3D) -> ContactPoint3D:
    return ContactPoint3D(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def _unit(a: ContactPoint3D) -> ContactPoint3D:
    return a / sqrt(_dot(a, a))


def embedded_node_stiffness(
    points: List[ContactPoint3D],
    dof_counts: List[Int],
    dimension: Int,
    with_rotations: Bool,
    with_pressure: Bool,
    penalty: Float64,
    pressure_penalty: Float64,
) -> List[Float64]:
    var support_count = len(points) - 1
    var tetrahedron = support_count == 4
    var rotation_count = 0
    if with_rotations and dof_counts[0] == (3 if dimension == 2 else 6):
        rotation_count = 1 if dimension == 2 else 3
    var pressure_active = with_pressure
    for count in dof_counts:
        pressure_active = pressure_active and count == dimension + 1
    var rows = dimension + rotation_count + (1 if pressure_active else 0)

    var edge_x = points[2] - points[1]
    var edge_y = points[3] - points[1]
    var offset = points[0] - points[1]
    var weights = Array[Float64, 4](fill=0.0)
    var derivative = Array[ContactPoint3D, 4](fill=ContactPoint3D(0.0))
    var axes: Array[ContactPoint3D, 3] = [
        ContactPoint3D(1.0, 0.0, 0.0, 0.0),
        ContactPoint3D(0.0, 1.0, 0.0, 0.0),
        ContactPoint3D(0.0, 0.0, 1.0, 0.0),
    ]
    var length_scale: Float64
    if tetrahedron:
        var edge_z = points[4] - points[1]
        var det = _dot(edge_x, _cross(edge_y, edge_z))
        derivative[1] = _cross(edge_y, edge_z) / det
        derivative[2] = _cross(edge_z, edge_x) / det
        derivative[3] = _cross(edge_x, edge_y) / det
        length_scale = external_call["cbrt", Float64](det / 6.0)
    else:
        if dimension == 3:
            # TRI_3D_U and TRI_3D_UP clear the inverse Jacobian's global Z column.
            if rotation_count == 0:
                offset[2] = 0.0
            axes[0] = _unit(edge_x)
            axes[2] = _unit(_cross(axes[0], _unit(edge_y)))
            axes[1] = _cross(axes[2], axes[0])
        var ax = _dot(edge_x, axes[0])
        var ay = _dot(edge_x, axes[1])
        var bx = _dot(edge_y, axes[0])
        var by = _dot(edge_y, axes[1])
        var det = ax * by - ay * bx
        derivative[1] = ContactPoint3D(by / det, -bx / det, 0.0, 0.0)
        derivative[2] = ContactPoint3D(-ay / det, ax / det, 0.0, 0.0)
        offset = ContactPoint3D(_dot(offset, axes[0]), _dot(offset, axes[1]), 0.0, 0.0)
        length_scale = sqrt(det / 2.0)
    derivative[0] = -derivative[1] - derivative[2] - derivative[3]
    for i in range(1, support_count):
        weights[i] = _dot(derivative[i], offset)
    weights[0] = (
        1.0
        - (weights[1] + weights[2] + weights[3]) if tetrahedron else 1.0
        - weights[1]
        - weights[2]
    )

    var size = 0
    for count in dof_counts:
        size += count
    var coefficients: List[Float64] = []
    coefficients.resize(rows * size, 0.0)
    var spatial_triangle_rot = dimension == 3 and not tetrahedron and rotation_count > 0
    for i in range(dimension):
        if spatial_triangle_rot:
            for j in range(3):
                coefficients[i * size + j] = -axes[i][j]
                coefficients[(i + 3) * size + j + 3] = -axes[i][j]
        else:
            coefficients[i * size + i] = -1.0
    if not spatial_triangle_rot:
        for i in range(dimension, rows):
            coefficients[i * size + i] = -1.0

    var start = dof_counts[0]
    for i in range(support_count):
        var grad = derivative[i]
        if spatial_triangle_rot:
            for j in range(3):
                for k in range(3):
                    coefficients[k * size + start + j] = weights[i] * axes[k][j]
                coefficients[3 * size + start + j] = grad[1] * axes[2][j]
                coefficients[4 * size + start + j] = -grad[0] * axes[2][j]
                coefficients[5 * size + start + j] = (
                    -grad[1] / 2.0 * axes[0][j] + grad[0] / 2.0 * axes[1][j]
                )
        else:
            for dof in range(dimension):
                coefficients[dof * size + start + dof] = weights[i]
            if pressure_active:
                coefficients[dimension * size + start + dimension] = weights[i]
            elif rotation_count > 0:
                if dimension == 3:
                    coefficients[3 * size + start + 1] = -grad[2] / 2.0
                    coefficients[3 * size + start + 2] = grad[1] / 2.0
                    coefficients[4 * size + start] = grad[2] / 2.0
                    coefficients[4 * size + start + 2] = -grad[0] / 2.0
                var rz = rows - 1
                coefficients[rz * size + start] = -grad[1] / 2.0
                coefficients[rz * size + start + 1] = grad[0] / 2.0
        start += dof_counts[i + 1]

    var matrix: List[Float64] = []
    matrix.resize(size * size, 0.0)
    var k = penalty * length_scale
    var kp = pressure_penalty * length_scale
    for i in range(size):
        for j in range(size):
            var value = 0.0
            for row in range(rows):
                var left = coefficients[row * size + i]
                var right = coefficients[row * size + j]
                if pressure_active:
                    right *= kp if row == dimension else k
                value += left * right
            matrix[i * size + j] = value if pressure_active else k * value
    return matrix^
