from std.math import abs, sqrt
from std.os import abort
from dense_linalg import lu_factorize_into, lu_solve_into
from elements.joint2d import Joint2DSpring
from elements.joint_material_response import joint_uniaxial_response, joint_uniaxial_commit_energy
from elements.utils import _ensure_zero_vector
from materials import uniaxial_commit, uniaxial_set_trial_strain

comptime InnoVector = SIMD[DType.float64, 4]
comptime InnoAxes = Array[InnoVector, 3]


def _inno_cross(a: InnoVector, b: InnoVector) -> InnoVector:
    return InnoVector(
        a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0], 0.0
    )


def _inno_norm(a: InnoVector) -> Float64:
    return sqrt((a * a).reduce_add())


def _inno_zeros(rows: Int, cols: Int) -> List[List[Float64]]:
    var values: List[List[Float64]] = []
    for _ in range(rows):
        values.append(List[Float64](length=cols, fill=0.0))
    return values^


def _inno_mapping(dcX: Float64, dcZ: Float64) -> List[List[Float64]]:
    var matrix = _inno_zeros(32, 34)
    matrix[0][0] = 1.0
    matrix[0][24] = -1.0
    matrix[0][28] = -dcZ / 2.0
    matrix[1][1] = 1.0
    matrix[1][25] = -1.0
    matrix[1][27] = dcZ / 2.0
    matrix[2][2] = 1.0
    matrix[2][30] = -1.0
    matrix[3][3] = -1.0
    matrix[3][27] = -1.0
    matrix[4][4] = 1.0
    matrix[4][28] = -1.0
    matrix[5][5] = 1.0
    matrix[5][29] = -1.0
    matrix[6][6] = 1.0
    matrix[6][31] = -1.0
    matrix[7][7] = -1.0
    matrix[7][25] = 1.0
    matrix[7][29] = dcX / 2.0
    matrix[8][8] = 1.0
    matrix[8][26] = -1.0
    matrix[8][28] = dcX / 2.0
    matrix[9][9] = 1.0
    matrix[9][27] = -1.0
    matrix[10][10] = 1.0
    matrix[10][28] = -1.0
    matrix[11][11] = 1.0
    matrix[11][29] = -1.0
    matrix[12][12] = -1.0
    matrix[12][24] = 1.0
    matrix[12][28] = -dcZ / 2.0
    matrix[13][13] = -1.0
    matrix[13][25] = 1.0
    matrix[13][27] = dcZ / 2.0
    matrix[14][14] = -1.0
    matrix[14][32] = 1.0
    matrix[15][15] = 1.0
    matrix[15][27] = 1.0
    matrix[16][16] = -1.0
    matrix[16][28] = 1.0
    matrix[17][17] = -1.0
    matrix[17][29] = 1.0
    matrix[18][18] = -1.0
    matrix[18][33] = 1.0
    matrix[19][19] = 1.0
    matrix[19][25] = -1.0
    matrix[19][29] = dcX / 2.0
    matrix[20][20] = -1.0
    matrix[20][26] = 1.0
    matrix[20][28] = dcX / 2.0
    matrix[21][21] = -1.0
    matrix[21][27] = 1.0
    matrix[22][22] = -1.0
    matrix[22][28] = 1.0
    matrix[23][23] = -1.0
    matrix[23][29] = 1.0
    matrix[24][26] = -1.0
    matrix[24][30] = 1.0
    matrix[25][24] = -1.0
    matrix[25][31] = 1.0
    matrix[26][26] = 1.0
    matrix[26][32] = -1.0
    matrix[27][24] = 1.0
    matrix[27][33] = -1.0
    matrix[28][24] = 1.0
    matrix[28][26] = -1.0
    matrix[28][30] = 1.0
    matrix[28][33] = -1.0
    matrix[29][24] = -1.0
    matrix[29][26] = -1.0
    matrix[29][30] = 1.0
    matrix[29][31] = 1.0
    matrix[30][24] = 1.0
    matrix[30][26] = 1.0
    matrix[30][32] = -1.0
    matrix[30][33] = -1.0
    matrix[31][24] = -1.0
    matrix[31][26] = 1.0
    matrix[31][31] = 1.0
    matrix[31][32] = -1.0
    return matrix^


struct Inno3DJoint(Copyable, Movable):
    var springs: List[Joint2DSpring]
    var axes: InnoAxes
    var compatibility: List[List[Float64]]
    var internal: List[Float64]
    var external: List[Float64]
    var reaction: List[Float64]

    def __init__(out self, var springs: List[Joint2DSpring], coordinates: List[InnoVector]):
        self.springs = springs^
        var a = coordinates[0]
        var b = coordinates[1]
        var c = coordinates[2]
        var d = coordinates[3]
        var center = coordinates[4]
        var z = a - c
        var x = b - d
        var normal = _inno_cross(b - a, c - a)
        if (
            abs((normal * (d - a)).reduce_add()) >= 1.0e-2
            or abs((normal * (center - a)).reduce_add()) >= 1.0e-2
            or abs((x * z).reduce_add()) >= 1.0e-2
            or _inno_norm(_inno_cross(center - a, center - c)) != 0.0
            or _inno_norm(_inno_cross(center - b, center - d)) != 0.0
            or _inno_norm(center - a) != _inno_norm(center - c)
            or _inno_norm(center - b) != _inno_norm(center - d)
            or _inno_norm(center - a) <= 0.001
            or _inno_norm(center - b) <= 0.001
        ):
            abort("Inno3DPnPJoint requires opposite face nodes with a common midpoint")
        var y = _inno_cross(a, b)
        if _inno_norm(a) == 0.0 or _inno_norm(b) == 0.0 or _inno_norm(y) == 0.0:
            abort("Inno3DPnPJoint requires independent first and second coordinate vectors")
        self.axes = [b / _inno_norm(b), y / _inno_norm(y), a / _inno_norm(a)]
        self.compatibility = _inno_mapping(_inno_norm(x), _inno_norm(z))
        self.internal = List[Float64](length=4, fill=0.0)
        self.external = List[Float64](length=30, fill=0.0)
        self.reaction = List[Float64](length=34, fill=0.0)

    def commit(mut self):
        for i in range(32):
            ref spring = self.springs[i]
            spring.energy += joint_uniaxial_commit_energy(spring.definition, spring.state)
            uniaxial_commit(spring.state)

    def evaluate_springs(mut self, local: List[Float64]):
        for p in range(32):
            var deformation = 0.0
            for i in range(30):
                deformation += self.compatibility[p][i] * local[i]
            for i in range(4):
                deformation += self.compatibility[p][30 + i] * self.internal[i]
            ref spring = self.springs[p]
            uniaxial_set_trial_strain(spring.definition, spring.state, deformation)

    def internal_system(self, mut residual: List[Float64], mut tangent: List[List[Float64]]):
        for i in range(4):
            residual[i] = 0.0
            for j in range(4):
                tangent[i][j] = 0.0
        for p in range(32):
            ref spring = self.springs[p]
            ref row = self.compatibility[p]
            for i in range(4):
                residual[i] -= row[30 + i] * spring.state.sig_t
                for j in range(4):
                    tangent[i][j] += row[30 + i] * spring.state.tangent_t * row[30 + j]

    def evaluate(
        mut self, u: List[Float64], form_tangent: Bool, mut stiffness: List[Float64]
    ) -> List[Float64]:
        var local = List[Float64](length=30, fill=0.0)
        for n in range(10):
            for i in range(3):
                for j in range(3):
                    local[n * 3 + i] += self.axes[i][j] * u[n * 3 + j]
        var residual = List[Float64](length=4, fill=0.0)
        var internal_tangent = _inno_zeros(4, 4)
        var pivots = List[Int](length=4, fill=0)
        var step = List[Float64](length=4, fill=0.0)
        var solve_work: List[Float64] = []
        var tolerance = 1.0e-12
        for iteration in range(1000):
            self.evaluate_springs(local)
            self.internal_system(residual, internal_tangent)
            var error = 0.0
            for value in residual:
                error += value * value
            error = sqrt(error)
            if iteration == 0:
                tolerance *= max(1.0, error)
            if error < tolerance:
                break
            lu_factorize_into(internal_tangent, pivots)
            lu_solve_into(internal_tangent, pivots, residual, solve_work, step)
            var max_step = 0.0
            var max_internal = 0.0
            for i in range(4):
                self.internal[i] += step[i]
                max_step = max(max_step, abs(step[i]))
                max_internal = max(max_internal, abs(self.internal[i]))
            if max_step < 1.0e-12 * max(1.0, max_internal):
                self.evaluate_springs(local)
                self.internal_system(residual, internal_tangent)
                break
            if iteration == 999:
                abort("Inno3DPnPJoint internal spring equilibrium did not converge")

        var force = List[Float64](length=30, fill=0.0)
        var local_force = List[Float64](length=30, fill=0.0)
        for p in range(32):
            for i in range(30):
                local_force[i] += self.compatibility[p][i] * self.springs[p].state.sig_t
        for n in range(10):
            for i in range(3):
                self.external[3 * n + i] = 0.0
                for j in range(3):
                    force[3 * n + i] += self.axes[j][i] * local_force[3 * n + j]
                    self.external[3 * n + i] += self.axes[j][i] * local[3 * n + j]
                self.reaction[3 * n + i] = force[3 * n + i]
        for i in range(4):
            self.reaction[30 + i] = -residual[i]

        if form_tangent:
            var reduced = _inno_zeros(30, 30)
            var coupling = _inno_zeros(30, 4)
            for p in range(32):
                ref row = self.compatibility[p]
                var k = self.springs[p].state.tangent_t
                for i in range(30):
                    var factor = row[i] * k
                    if factor == 0.0:
                        continue
                    for j in range(30):
                        reduced[i][j] += factor * row[j]
                    for j in range(4):
                        coupling[i][j] += factor * row[30 + j]
            lu_factorize_into(internal_tangent, pivots)
            for i in range(30):
                lu_solve_into(internal_tangent, pivots, coupling[i], solve_work, step)
                for j in range(30):
                    var correction = 0.0
                    for k in range(4):
                        if abs(step[k]) >= 1.0e-15:
                            correction += step[k] * coupling[j][k]
                    if abs(correction) >= 1.0e-15:
                        reduced[i][j] -= correction
            _ensure_zero_vector(stiffness, 30 * 30)
            for ni in range(10):
                for nj in range(10):
                    for i in range(3):
                        for j in range(3):
                            for p in range(3):
                                for q in range(3):
                                    stiffness[30 * (3 * ni + i) + 3 * nj + j] += (
                                        self.axes[p][i]
                                        * reduced[3 * ni + p][3 * nj + q]
                                        * self.axes[q][j]
                                    )
        return force^

    def record(self, response: String, component: Int, material_response: String) -> List[Float64]:
        if response == "reaction":
            return self.reaction.copy()
        if response == "intDisp":
            return self.internal.copy()
        if response == "extDisp":
            return self.external.copy()
        if response == "spring":
            ref spring = self.springs[component]
            return joint_uniaxial_response(
                spring.definition,
                spring.state,
                material_response,
                spring.energy,
            )
        var result: List[Float64] = []
        if response == "disp":
            result = self.external.copy()
            result.extend(self.internal.copy())
        elif response == "matStress":
            for p in range(32):
                result.append(self.springs[p].state.sig_t)
        else:
            for p in range(32):
                result.append(self.springs[p].state.eps_t)
            if response == "matStressStrain":
                for p in range(32):
                    result.append(self.springs[p].state.sig_t)
        return result^
