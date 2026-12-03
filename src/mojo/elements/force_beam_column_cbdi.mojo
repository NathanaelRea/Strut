from elements.beam_integration import BeamIntegrationCache, beam_integration_rule
from elements.utils import _ensure_zero_matrix
from dense_linalg import gaussian_elimination, lu_factorize_into, lu_solve_into
from std.math import sqrt


comptime CBDI_2D_STATE_SIZE = 15


struct CbdiSettings(ImplicitlyCopyable, Movable):
    var max_iters: Int
    var tolerance: Float64
    var include_shear: Bool

    def __init__(out self, max_iters: Int, tolerance: Float64, include_shear: Bool = False):
        self.max_iters = max_iters
        self.tolerance = tolerance
        self.include_shear = include_shear

    def enabled(self) -> Bool:
        return self.max_iters > 0


def _curvature_influence(
    xis: List[Float64], length: Float64, requested: List[Float64] = []
) -> List[List[Float64]]:
    # Twice integrate the interpolating curvature polynomial and impose
    # zero transverse displacement at both element ends.
    var n = len(xis)
    var vandermonde: List[List[Float64]] = []
    var influence: List[List[Float64]] = []
    _ensure_zero_matrix(vandermonde, n, n)
    ref sites = requested if len(requested) != 0 else xis
    _ensure_zero_matrix(influence, len(sites), n)
    for i in range(n):
        var power = 1.0
        for k in range(n):
            vandermonde[k][i] = power
            power *= xis[i]
    var pivots: List[Int] = []
    var integrals: List[Float64] = []
    var work: List[Float64] = []
    integrals.resize(n, 0.0)
    lu_factorize_into(vandermonde, pivots)
    for i in range(len(sites)):
        var x = sites[i]
        var power = x * x
        for k in range(n):
            integrals[k] = length * length * (power - x) / Float64((k + 1) * (k + 2))
            power *= x
        lu_solve_into(vandermonde, pivots, integrals, work, influence[i])
    return influence^


def _csbdi_influence(xis: List[Float64], length: Float64) -> List[List[Float64]]:
    # The first n rows produce w from curvature and shear strain. The last
    # n produce -w', matching the axial-force term in shear equilibrium.
    var n = len(xis)
    var vandermonde: List[List[Float64]] = []
    var influence: List[List[Float64]] = []
    _ensure_zero_matrix(vandermonde, n, n)
    _ensure_zero_matrix(influence, 2 * n, 2 * n)
    for i in range(n):
        var power = 1.0
        for k in range(n):
            vandermonde[k][i] = power
            power *= xis[i]
    var pivots: List[Int] = []
    var rhs: List[Float64] = []
    var coefficients: List[Float64] = []
    var work: List[Float64] = []
    rhs.resize(n, 0.0)
    lu_factorize_into(vandermonde, pivots)
    for i in range(n):
        var x = xis[i]
        for block in range(4):
            var power = 1.0
            for k in range(n):
                var degree = Float64(k + 1)
                if block == 0:
                    rhs[k] = length * length * (x * x * power - x) / (degree * (degree + 1.0))
                elif block == 1:
                    rhs[k] = length * (x * power - x) / degree
                elif block == 2:
                    rhs[k] = -length * (x * power / degree - 1.0 / degree / (degree + 1.0))
                else:
                    # OpenSees getHgp uses integer division for 1/(j+1).
                    rhs[k] = 0.0 if k == 0 else -power
                power *= x
            lu_solve_into(vandermonde, pivots, rhs, work, coefficients)
            var row = i + (block // 2) * n
            var column = (block % 2) * n
            for k in range(n):
                influence[row][column + k] = coefficients[k]
    return influence^


def cbdi_elastic_shear_section(
    length: Float64,
    ei: Float64,
    ga: Float64,
    integration: String,
    count: Int,
    point: Int,
    axial: Float64,
    moment_i: Float64,
    moment_j: Float64,
) -> Tuple[Float64, Float64]:
    var xis: List[Float64] = []
    var weights: List[Float64] = []
    beam_integration_rule(integration, count, xis, weights)
    var matrix = _csbdi_influence(xis, length)
    var rhs: List[Float64] = []
    for i in range(2 * count):
        for j in range(2 * count):
            matrix[i][j] *= -axial
        matrix[i][i] += ei if i < count else ga
        if i < count:
            var x = xis[i]
            rhs.append((x - 1.0) * moment_i + x * moment_j)
        else:
            rhs.append(-(moment_i + moment_j) / length)
    var deformations = gaussian_elimination(matrix, rhs)
    return (deformations[point], deformations[count + point])


def cbdi_elastic_curvature(
    length: Float64,
    ei: Float64,
    integration: String,
    num_int_pts: Int,
    point: Int,
    axial: Float64,
    moment_i: Float64,
    moment_j: Float64,
    particular_moments: List[Float64] = List[Float64](),
) -> Float64:
    var xis: List[Float64] = []
    var weights: List[Float64] = []
    beam_integration_rule(integration, num_int_pts, xis, weights)
    var matrix = _curvature_influence(xis, length)
    var moments: List[Float64] = []
    for i in range(num_int_pts):
        for j in range(num_int_pts):
            matrix[i][j] *= -axial
        matrix[i][i] += ei
        var particular = 0.0 if len(particular_moments) == 0 else particular_moments[i]
        moments.append((xis[i] - 1.0) * moment_i + xis[i] * moment_j + particular)
    return gaussian_elimination(matrix, moments)[point]


def cbdi_elastic_basic_state(
    length: Float64,
    axial_rigidity: Float64,
    bending_rigidities: List[Float64],
    quadrature: BeamIntegrationCache,
    section_loads: List[List[Float64]],
    target: List[Float64],
    settings: CbdiSettings,
    mut q: List[Float64],
    mut tangent: List[List[Float64]],
    previous_tangent: List[List[Float64]] = List[List[Float64]](),
    shear_rigidity: Float64 = 0.0,
):
    var n = quadrature.num_int_pts
    var basic_size = len(target)
    var has_shear = shear_rigidity > 0.0
    var size = 2 * n if has_shear else n
    var influence = _csbdi_influence(quadrature.xis, length) if has_shear else _curvature_influence(
        quadrature.xis, length
    )
    var section_matrix: List[List[Float64]] = []
    var flexibility: List[List[Float64]] = []
    var section_derivatives: List[List[Float64]] = []
    _ensure_zero_matrix(section_matrix, size, size)
    _ensure_zero_matrix(section_derivatives, 3, size)
    _ensure_zero_matrix(flexibility, basic_size, basic_size)
    _ensure_zero_matrix(tangent, basic_size, basic_size)
    q.resize(basic_size, 0.0)
    var section_pivots: List[Int] = []
    var basic_pivots: List[Int] = []
    var curvature: List[Float64] = []
    var transverse: List[Float64] = []
    var section_rhs: List[Float64] = []
    var section_work: List[Float64] = []
    var basic_rhs: List[Float64] = []
    var basic_work: List[Float64] = []
    var increment: List[Float64] = []
    section_rhs.resize(size, 0.0)
    transverse.resize(size, 0.0)
    basic_rhs.resize(basic_size, 0.0)
    increment.resize(basic_size, 0.0)

    # For an elastic section and a fixed axial force the section equilibrium
    # equations are linear in curvature. Differentiate that system to obtain
    # the basic flexibility used in the compatibility iteration.
    var axial_flexibility = length / axial_rigidity
    var incremental = len(previous_tangent) != 0
    if not incremental:
        q[0] = target[0] / axial_flexibility
    for iteration in range(settings.max_iters):
        _ensure_zero_matrix(flexibility, basic_size, basic_size)
        for i in range(basic_size):
            basic_rhs[i] = target[i]
        basic_rhs[0] -= q[0] * axial_flexibility
        flexibility[0][0] = axial_flexibility
        for ip in range(n):
            basic_rhs[0] -= quadrature.weights[ip] * axial_flexibility * section_loads[0][ip]
        for plane in range(len(bending_rigidities)):
            var i_end = 1 + 2 * plane
            var j_end = i_end + 1
            for i in range(size):
                for j in range(size):
                    section_matrix[i][j] = -q[0] * influence[i][j]
                if i < n:
                    var x = quadrature.xis[i]
                    section_matrix[i][i] += bending_rigidities[plane]
                    section_rhs[i] = (
                        (x - 1.0) * q[i_end] + x * q[j_end] + section_loads[plane + 1][i]
                    )
                else:
                    section_matrix[i][i] += shear_rigidity
                    section_rhs[i] = -(q[i_end] + q[j_end]) / length
            lu_factorize_into(section_matrix, section_pivots)
            lu_solve_into(section_matrix, section_pivots, section_rhs, section_work, curvature)
            for i in range(size):
                transverse[i] = 0.0
                for j in range(size):
                    transverse[i] += influence[i][j] * curvature[j]
                section_rhs[i] = transverse[i]
            lu_solve_into(
                section_matrix, section_pivots, section_rhs, section_work, section_derivatives[0]
            )
            for i in range(size):
                section_rhs[i] = quadrature.xis[i] - 1.0 if i < n else -1.0 / length
            lu_solve_into(
                section_matrix, section_pivots, section_rhs, section_work, section_derivatives[1]
            )
            for i in range(size):
                section_rhs[i] = quadrature.xis[i] if i < n else -1.0 / length
            lu_solve_into(
                section_matrix, section_pivots, section_rhs, section_work, section_derivatives[2]
            )

            for i in range(size):
                var point = i % n
                var x = quadrature.xis[point]
                var i_shape = x - 1.0 if i < n else -1.0 / length
                var j_shape = x if i < n else -1.0 / length
                var weight = quadrature.weights[point] * length
                var weighted_curvature = weight * curvature[i]
                basic_rhs[0] -= 0.5 * transverse[i] * weighted_curvature
                basic_rhs[i_end] -= i_shape * weighted_curvature
                basic_rhs[j_end] -= j_shape * weighted_curvature
                for local_column in range(3):
                    var column = 0 if local_column == 0 else i_end + local_column - 1
                    var d_curvature = section_derivatives[local_column][i]
                    var d_transverse = 0.0
                    for j in range(size):
                        d_transverse += influence[i][j] * section_derivatives[local_column][j]
                    flexibility[0][column] += (
                        0.5 * weight * (transverse[i] * d_curvature + d_transverse * curvature[i])
                    )
                    flexibility[i_end][column] += weight * i_shape * d_curvature
                    flexibility[j_end][column] += weight * j_shape * d_curvature

        if incremental:
            for i in range(basic_size):
                increment[i] = 0.0
                for j in range(basic_size):
                    increment[i] += previous_tangent[i][j] * basic_rhs[j]
        else:
            lu_factorize_into(flexibility, basic_pivots)
            lu_solve_into(flexibility, basic_pivots, basic_rhs, basic_work, increment)
        var residual_work = 0.0
        var relative_correction = 0.0
        for i in range(basic_size):
            residual_work += basic_rhs[i] * increment[i]
            relative_correction = max(relative_correction, abs(increment[i]) / max(1.0, abs(q[i])))
        if (
            abs(residual_work) < settings.tolerance
            and (incremental or relative_correction < 8.0e-15)
        ) or iteration + 1 == settings.max_iters:
            break
        for i in range(basic_size):
            q[i] += increment[i]

    if incremental:
        lu_factorize_into(flexibility, basic_pivots)
    for column in range(basic_size):
        for i in range(basic_size):
            basic_rhs[i] = 1.0 if i == column else 0.0
        lu_solve_into(flexibility, basic_pivots, basic_rhs, basic_work, increment)
        for i in range(basic_size):
            tangent[i][column] = increment[i]


def cbdi_elastic_2d_update[
    origin: Origin[mut=True]
](
    length: Float64,
    ea: Float64,
    ei: Float64,
    shear_rigidity: Float64,
    quadrature: BeamIntegrationCache,
    target: List[Float64],
    settings: CbdiSettings,
    state: Span[Float64, origin],
    update: Bool,
    has_element_loads: Bool,
    mut q: List[Float64],
    mut tangent: List[List[Float64]],
):
    # The force-beam state vector saves these values together on a retry.
    # The first three entries are also the basic-force recorder values.
    _ensure_zero_matrix(tangent, 3, 3)
    q.resize(3, 0.0)
    var initial = state[6] == 0.0
    if initial and shear_rigidity > 0.0:
        # Integrate the initial section flexibility using the chosen quadrature.
        var f11 = 1.0 / (length * shear_rigidity)
        var f12 = f11
        var f22 = f11
        for i in range(quadrature.num_int_pts):
            var x = quadrature.xis[i]
            var weight = length * quadrature.weights[i] / ei
            f11 += weight * (x - 1.0) * (x - 1.0)
            f12 += weight * (x - 1.0) * x
            f22 += weight * x * x
        var determinant = f11 * f22 - f12 * f12
        tangent[0][0] = ea / length
        tangent[1][1] = f22 / determinant
        tangent[1][2] = -f12 / determinant
        tangent[2][1] = tangent[1][2]
        tangent[2][2] = f11 / determinant
    elif initial:
        tangent[0][0] = ea / length
        tangent[1][1] = 4.0 * ei / length
        tangent[2][2] = tangent[1][1]
        tangent[1][2] = 2.0 * ei / length
        tangent[2][1] = tangent[1][2]
    else:
        for i in range(3):
            q[i] = state[i]
            for j in range(3):
                tangent[i][j] = state[6 + 3 * i + j]
    if not update:
        return

    var dv: List[Float64] = [target[i] - state[3 + i] for i in range(3)]
    var dv_norm = sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2])
    for i in range(3):
        state[3 + i] = target[i]
    if not initial and not has_element_loads and dv_norm <= 2.220446049250313e-16:
        return

    # ForceBeamColumnCBDI2d::update uses the prior tangent to predict the
    # trial force and to correct compatibility, then publishes a new tangent.
    for i in range(3):
        for j in range(3):
            q[i] += tangent[i][j] * dv[j]
    var previous_tangent = tangent.copy()
    var loads: List[List[Float64]] = []
    _ensure_zero_matrix(loads, 2, quadrature.num_int_pts)
    cbdi_elastic_basic_state(
        length,
        ea,
        [ei],
        quadrature,
        loads,
        target,
        settings,
        q,
        tangent,
        previous_tangent,
        shear_rigidity,
    )
    for i in range(3):
        state[i] = q[i]
        for j in range(3):
            state[6 + 3 * i + j] = tangent[i][j]
