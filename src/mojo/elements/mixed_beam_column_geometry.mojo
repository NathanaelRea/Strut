from dense_linalg import lu_factorize_into, lu_solve_into
from elements.beam_integration import BeamIntegrationCache
from elements.utils import _zero_matrix, _ensure_zero_vector


def mixed_moment_lever(xi: Float64, length: Float64, i: Float64, j: Float64) -> Float64:
    var xi2 = xi * xi
    return length * ((xi - 2.0 * xi2 + xi2 * xi) * i + (-xi2 + xi2 * xi) * j)


def mixed_elastic_geometric_response(
    reference_length: Float64,
    length: Float64,
    quadrature: BeamIntegrationCache,
    basic: List[Float64],
    rigidity: List[Float64],
    loads: List[List[Float64]],
    mut natural: List[Float64],
    mut force: List[Float64],
    mut tangent: List[List[Float64]],
):
    """Solve the mixed compatibility equations for elastic section flexibility."""
    var count = len(basic)
    var sections = len(rigidity)
    var inverse_length = 1.0 / length
    var axial_derivative = inverse_length + inverse_length * inverse_length * basic[0]
    var shape_force: List[List[List[Float64]]] = []
    var shape_derivative: List[List[List[Float64]]] = []
    var shape_deformation: List[List[Float64]] = []
    var H = _zero_matrix(count, count)
    var target: List[Float64] = []
    target.resize(count, 0.0)

    for point in range(quadrature.num_int_pts):
        var xi = quadrature.xis[point]
        var weight = reference_length * quadrature.weights[point]
        var xi2 = xi * xi
        var slope_i = 1.0 - 4.0 * xi + 3.0 * xi2
        var slope_j = -2.0 * xi + 3.0 * xi2
        var B = _zero_matrix(sections, count)
        var D = _zero_matrix(sections, count)
        var d: List[Float64] = []
        d.resize(sections, 0.0)
        B[0][0] = 1.0
        D[0][0] = axial_derivative
        d[0] = inverse_length * basic[0]
        if sections == 3:
            d[0] += 0.5 * inverse_length * inverse_length * basic[0] * basic[0]
        for section in range(1, sections):
            var i = 2 * section - 1
            var j = i + 1
            B[section][0] = mixed_moment_lever(xi, length, basic[i], basic[j])
            B[section][i] = 1.0 - xi
            B[section][j] = xi
            var gradient = slope_i * basic[i] + slope_j * basic[j]
            D[0][i] = slope_i * gradient
            D[0][j] = slope_j * gradient
            D[section][i] = (-4.0 + 6.0 * xi) * inverse_length
            D[section][j] = (-2.0 + 6.0 * xi) * inverse_length
            d[0] += 0.5 * gradient * gradient
            d[section] = D[section][i] * basic[i] + D[section][j] * basic[j]
        for section in range(sections):
            var compliance = weight / rigidity[section]
            for i in range(count):
                target[i] += B[section][i] * (
                    weight * d[section] - compliance * loads[point][section]
                )
                for j in range(count):
                    H[i][j] += B[section][i] * compliance * B[section][j]
        shape_force.append(B^)
        shape_derivative.append(D^)
        shape_deformation.append(d^)

    var pivots: List[Int] = []
    var work: List[Float64] = []
    lu_factorize_into(H, pivots)
    lu_solve_into(H, pivots, target, work, natural)
    var axial_force = reference_length * axial_derivative * natural[0]
    var compatibility = _zero_matrix(count, count)
    _ensure_zero_vector(force, count)
    tangent = _zero_matrix(count, count)

    for point in range(quadrature.num_int_pts):
        var xi = quadrature.xis[point]
        var weight = reference_length * quadrature.weights[point]
        var xi2 = xi * xi
        var slope_i = 1.0 - 4.0 * xi + 3.0 * xi2
        var slope_j = -2.0 * xi + 3.0 * xi2
        var lever_i = length * (xi - 2.0 * xi2 + xi2 * xi)
        var lever_j = length * (-xi2 + xi2 * xi)
        ref B = shape_force[point]
        ref D = shape_derivative[point]
        ref d = shape_deformation[point]
        var section_axial = natural[0] + loads[point][0]
        tangent[0][0] += weight * section_axial * inverse_length * inverse_length
        for section in range(sections):
            var stress = loads[point][section]
            var projected = 0.0
            for i in range(count):
                projected += B[section][i] * natural[i]
            stress += projected
            var mismatch = d[section] - stress / rigidity[section]
            var B2: List[Float64] = []
            B2.resize(count, 0.0)
            if section != 0:
                var i = 2 * section - 1
                var j = i + 1
                B2[i] = axial_force * lever_i
                B2[j] = axial_force * lever_j
                compatibility[0][i] += weight * lever_i * mismatch
                compatibility[0][j] += weight * lever_j * mismatch
                var scale = weight * section_axial
                tangent[i][i] += scale * slope_i * slope_i
                tangent[i][j] += scale * slope_i * slope_j
                tangent[j][i] += scale * slope_i * slope_j
                tangent[j][j] += scale * slope_j * slope_j
            for i in range(count):
                force[i] += weight * (D[section][i] * projected + B2[i] * mismatch)
                for j in range(count):
                    compatibility[i][j] += (
                        weight * B[section][i] * (D[section][j] - B2[j] / rigidity[section])
                    )
                    tangent[i][j] += weight * (
                        B2[i] * D[section][j]
                        + D[section][i] * B2[j]
                        - B2[i] * B2[j] / rigidity[section]
                    )

    var column: List[Float64] = []
    column.resize(count, 0.0)
    var solution: List[Float64] = []
    for j in range(count):
        for i in range(count):
            column[i] = compatibility[i][j]
        lu_solve_into(H, pivots, column, work, solution)
        for i in range(count):
            for k in range(count):
                tangent[i][j] += compatibility[k][i] * solution[k]
