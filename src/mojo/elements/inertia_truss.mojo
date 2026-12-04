from std.math import sqrt

comptime InertiaTrussVector = SIMD[DType.float64, 4]


def inertia_truss_direction(dx: Float64, dy: Float64, dz: Float64) -> InertiaTrussVector:
    var length = sqrt(dx * dx + dy * dy + dz * dz)
    if length == 0.0:
        return InertiaTrussVector(0.0)
    return InertiaTrussVector(dx, dy, dz, 0.0) / length


def inertia_truss_mass(
    dimension: Int, dofs_per_node: Int, mass: Float64, direction: InertiaTrussVector
) -> List[Float64]:
    var width = 2 * dofs_per_node
    var matrix: List[Float64] = []
    matrix.resize(width * width, 0.0)
    for i in range(dimension):
        for j in range(dimension):
            var value = mass * direction[i] * direction[j]
            matrix[i * width + j] = value
            matrix[(i + dofs_per_node) * width + j] = -value
            matrix[i * width + j + dofs_per_node] = -value
            matrix[(i + dofs_per_node) * width + j + dofs_per_node] = value
    return matrix^
