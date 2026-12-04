from dense_linalg import lu_factorize_into, lu_solve_into
from std.math import cos, sin, sqrt

comptime Point = SIMD[DType.float64, 4]
comptime _Matrix = Array[Point, 3]


def cross(a: Point, b: Point) -> Point:
    return Point(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def beam_axes(delta: Point, reference: Point) raises -> _Matrix:
    var length = sqrt((delta * delta).reduce_add())
    if length <= 1e-12:
        raise Error("interface beam has zero length")
    var x = delta / length
    var y = cross(reference, x)
    var magnitude = sqrt((y * y).reduce_add())
    if magnitude <= 1e-12:
        raise Error("invalid interface beam transformation")
    y /= magnitude
    return [x, y, cross(x, y)]


def _natural_signs() -> Array[Point, 8]:
    return [
        Point(-1, -1, -1, 0),
        Point(1, -1, -1, 0),
        Point(1, 1, -1, 0),
        Point(-1, 1, -1, 0),
        Point(-1, -1, 1, 0),
        Point(1, -1, 1, 0),
        Point(1, 1, 1, 0),
        Point(-1, 1, 1, 0),
    ]


def brick_weights(coords: List[Point], point: Point) -> Optional[Array[Float64, 8]]:
    var signs = _natural_signs()
    var natural = Point(0)
    var weights = Array[Float64, 8](fill=0.0)
    for _ in range(21):
        var residual = -point
        var jacobian = _Matrix(fill=Point(0))
        for i in range(8):
            var factors = Point(1) + natural * signs[i]
            weights[i] = 0.125 * factors[0] * factors[1] * factors[2]
            residual += weights[i] * coords[i]
            for j in range(3):
                jacobian[j] += (
                    0.125 * signs[i][j] * factors[(j + 1) % 3] * factors[(j + 2) % 3] * coords[i]
                )
        if (residual * residual).reduce_add() < (1.0e-10 / 8.0) ** 2:
            if abs(natural[0]) <= 1 and abs(natural[1]) <= 1 and abs(natural[2]) <= 1:
                return weights^
            return None
        var determinant = (jacobian[0] * cross(jacobian[1], jacobian[2])).reduce_add()
        if determinant == 0.0:
            return None
        for j in range(3):
            natural[j] -= (
                residual * cross(jacobian[(j + 1) % 3], jacobian[(j + 2) % 3])
            ).reduce_add() / determinant
    return None


def _rotate(axes: _Matrix, value: Point) -> Point:
    return value[0] * axes[0] + value[1] * axes[1] + value[2] * axes[2]


def _local(axes: _Matrix, component: Int) -> Point:
    return Point(axes[0][component], axes[1][component], axes[2][component], 0.0)


@fieldwise_init
struct InterfaceInterpolation(Copyable, Movable):
    var displacement: Array[Point, 12]
    var traction: Array[Point, 12]
    var normal: Point


@fieldwise_init
struct InterfaceMaterialPoint(Copyable, Movable):
    var strain: List[Float64]
    var weight: Float64


def interface_interpolation(
    axes: _Matrix, rho: Float64, theta: Float64, length: Float64, radius: Float64
) -> InterfaceInterpolation:
    var square = rho * rho
    var cube = rho * square
    var n = [0.5 * (1 - rho), 0.5 * (1 + rho)]
    var h = [0.125 * (4 - 6 * rho + 2 * cube), 0.125 * (4 + 6 * rho - 2 * cube)]
    var hr = [
        0.125 * length * (1 - rho - square + cube),
        0.125 * length * (-1 - rho + square + cube),
    ]
    var dh = [1.5 * (-1 + square) / length, 1.5 * (1 - square) / length]
    var dhr = [0.25 * (-1 - 2 * rho + 3 * square), 0.25 * (-1 + 2 * rho + 3 * square)]
    var c = cos(theta)
    var s = sin(theta)
    var radial = radius * Point(0, c, s, 0)
    var axial = Point(1, 0, 0, 0)
    var displacement = Array[Point, 12](fill=Point(0))
    var traction = Array[Point, 12](fill=Point(0))
    var scale = 0.5 / 3.14159265358979323846 / radius

    for end in range(2):
        for component in range(3):
            var local = _local(axes, component)
            var perpendicular = cross(axial, local)
            var translation = local * Point(n[end], h[end], h[end], 0)
            var rotation = local * Point(n[end], dhr[end], dhr[end], 0)
            displacement[6 * end + component] = _rotate(
                axes, translation - cross(radial, dh[end] * perpendicular)
            )
            displacement[6 * end + component + 3] = _rotate(
                axes, -hr[end] * perpendicular - cross(radial, rotation)
            )
            traction[6 * end + component] = scale * n[end] * _rotate(axes, local)
            traction[6 * end + component + 3] = (
                scale
                * n[end]
                / radius
                * _rotate(
                    axes, Point(2 * (s * local[1] - c * local[2]), -s * local[0], c * local[0], 0)
                )
            )
    return InterfaceInterpolation(displacement^, traction^, c * axes[1] + s * axes[2])


def accumulate_interface(
    mut factors: List[Float64],
    width: Int,
    solid_rows: Array[Int, 8],
    beam_rows: Array[Int, 2],
    beam_columns: Array[Int, 2],
    weights: Array[Float64, 8],
    interpolation: InterfaceInterpolation,
    area: Float64,
):
    # The coupling combines the solid and negative beam interpolations.
    for j in range(12):
        var column = beam_columns[j // 6] + j % 6
        for i in range(8):
            for k in range(3):
                factors[(solid_rows[i] + k) * width + column] += (
                    weights[i] * interpolation.traction[j][k] * area
                )
        for i in range(12):
            var row = beam_rows[i // 6] + i % 6
            factors[row * width + column] -= (
                interpolation.displacement[i] * interpolation.traction[j]
            ).reduce_add() * area


def penalty_stiffness(factors: List[Float64], width: Int, penalty: Float64) -> List[Float64]:
    var dofs = len(factors) // width
    var stiffness = List[Float64](length=dofs * dofs, fill=0.0)
    for i in range(dofs):
        for j in range(i, dofs):
            var value = 0.0
            for k in range(width):
                value += factors[i * width + k] * factors[j * width + k]
            stiffness[i * dofs + j] = penalty * value
            stiffness[j * dofs + i] = penalty * value
    return stiffness^


def lagrange_stiffness(factors: List[Float64], width: Int) -> List[Float64]:
    var physical_dofs = len(factors) // width
    var dofs = physical_dofs + width
    var stiffness = List[Float64](length=dofs * dofs, fill=0.0)
    for physical in range(physical_dofs):
        for multiplier in range(width):
            var value = factors[physical * width + multiplier]
            var row = physical_dofs + multiplier
            stiffness[physical * dofs + row] = value
            stiffness[row * dofs + physical] = value
    return stiffness^


def interface_relative_displacement(factors: List[Float64], width: Int) -> List[List[Float64]]:
    var dofs = len(factors) // width
    var solid_dofs = dofs - width
    # The beam block in factors is -B. Solve B transpose times X = A transpose.
    var matrix: List[List[Float64]] = []
    for column in range(width):
        var row: List[Float64] = []
        for beam_dof in range(width):
            row.append(-factors[(solid_dofs + beam_dof) * width + column])
        matrix.append(row^)
    var pivots: List[Int] = []
    lu_factorize_into(matrix, pivots)
    var result = List[List[Float64]](length=width, fill=List[Float64](length=dofs, fill=0.0))
    var rhs = List[Float64](length=width, fill=0.0)
    var work: List[Float64] = []
    var solution: List[Float64] = []
    for solid_dof in range(solid_dofs):
        for column in range(width):
            rhs[column] = factors[solid_dof * width + column]
        lu_solve_into(matrix, pivots, rhs, work, solution)
        for beam_dof in range(width):
            result[beam_dof][solid_dof] = -solution[beam_dof]
    for beam_dof in range(width):
        result[beam_dof][solid_dofs + beam_dof] = 1.0
    return result^


def interface_material_point(
    relative: List[List[Float64]],
    columns: Array[Int, 2],
    interpolation: InterfaceInterpolation,
    area: Float64,
    thickness: Float64,
) -> InterfaceMaterialPoint:
    var dofs = len(relative[0])
    var strain = List[Float64](length=6 * dofs, fill=0.0)
    var normal = interpolation.normal
    for a in range(dofs):
        var gap = Point(0.0)
        for k in range(12):
            gap += interpolation.displacement[k] * relative[columns[k // 6] + k % 6][a]
        gap /= thickness
        strain[a] = gap[0] * normal[0]
        strain[dofs + a] = gap[1] * normal[1]
        strain[2 * dofs + a] = gap[2] * normal[2]
        strain[3 * dofs + a] = gap[0] * normal[1] + gap[1] * normal[0]
        strain[4 * dofs + a] = gap[1] * normal[2] + gap[2] * normal[1]
        strain[5 * dofs + a] = gap[0] * normal[2] + gap[2] * normal[0]
    return InterfaceMaterialPoint(strain^, area * thickness)
