from std.collections import List


def pile_toe_stiffness(radius: Float64, subgrade: Float64) -> List[Float64]:
    # OpenSees assembles global Uz, Rx, and Ry without transforming the stiffness.
    var pi = 3.1415926535897
    var area = pi * radius * radius
    var inertia = pi * radius * radius * radius * radius / 4.0
    var matrix: List[Float64] = []
    matrix.resize(36, 0.0)
    matrix[2 * 6 + 2] = subgrade * area
    matrix[3 * 6 + 3] = subgrade * inertia
    matrix[4 * 6 + 4] = subgrade * inertia
    return matrix^
