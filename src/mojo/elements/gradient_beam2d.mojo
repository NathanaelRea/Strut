from dense_linalg import gaussian_elimination
from elements.beam3d import _beam3d_rotation
from materials import UniMaterialState
from sections.fiber2d import (
    FiberSection2dDef,
    fiber_section2d_commit_from_offset,
    fiber_section2d_revert_trial_from_offset,
    fiber_section2d_runtime_alloc_instances,
    fiber_section2d_set_trial_from_offset,
)
from sections.fiber3d import (
    FiberSection3dDef,
    fiber_section3d_commit_from_offset,
    fiber_section3d_revert_trial_from_offset,
    fiber_section3d_runtime_alloc_instances,
    fiber_section3d_set_trial_from_offset,
)
from std.collections import List
from std.math import sqrt
from std.os import abort


@fieldwise_init
struct GradientBeamHistory(Copyable, Movable):
    var basic: List[Float64]
    var local: List[Float64]
    var nonlocal_strain: List[Float64]
    var stress: List[Float64]
    var diagonal: List[Float64]


def _matrix(rows: Int, columns: Int) -> List[List[Float64]]:
    var result: List[List[Float64]] = []
    for _ in range(rows):
        result.append(List[Float64](length=columns, fill=0.0))
    return result^


struct GradientBeam(Copyable, Movable):
    var sections2d: List[FiberSection2dDef]
    var sections3d: List[FiberSection3dDef]
    var offsets: List[Int]
    var torsion: List[Float64]
    var order: Int
    var basic_count: Int
    var dofs: Int
    var material_states: List[UniMaterialState]
    var constant_h: Bool
    var iterations: Int
    var min_tol: Float64
    var max_tol: Float64
    var length: Float64
    var xis: List[Float64]
    var weights: List[Float64]
    var global_map: List[List[Float64]]
    var equilibrium: List[List[Float64]]
    var compatibility: List[List[Float64]]
    var operator: List[List[Float64]]
    var force_weights: List[Float64]
    var basic_weights: List[Float64]
    var committed: GradientBeamHistory
    var trial: GradientBeamHistory

    def __init__(
        out self,
        var sections2d: List[FiberSection2dDef],
        var sections3d: List[FiberSection3dDef],
        var torsion: List[Float64],
        dx: Float64,
        dy: Float64,
        dz: Float64,
        vecxz: SIMD[DType.float64, 4],
        var xis: List[Float64],
        var weights: List[Float64],
        options: Tuple[Float64, Bool, Int, Float64, Float64],
    ):
        self.sections2d = sections2d^
        self.sections3d = sections3d^
        self.torsion = torsion^
        self.dofs = 12 if len(self.sections3d) else 6
        self.order = 4 if self.dofs == 12 else 2
        self.basic_count = 6 if self.dofs == 12 else 3
        self.offsets = []
        for i in range(len(self.sections2d)):
            self.offsets.append(fiber_section2d_runtime_alloc_instances(self.sections2d[i], 1))
        for i in range(len(self.sections3d)):
            self.offsets.append(fiber_section3d_runtime_alloc_instances(self.sections3d[i], 1))
        self.material_states = []
        self.constant_h = options[1]
        self.iterations = options[2]
        self.min_tol = options[3]
        self.max_tol = options[4]
        self.length = sqrt(dx * dx + dy * dy + dz * dz)
        if self.length == 0.0:
            abort("gradient beam has zero length")
        self.xis = xis^
        self.weights = weights^
        var count = len(self.xis)
        if self.dofs == 6:
            var c = dx / self.length
            var s = dy / self.length
            var x = -s / self.length
            var y = c / self.length
            self.global_map = [
                [-c, -s, 0.0, c, s, 0.0],
                [x, y, 1.0, -x, -y, 0.0],
                [x, y, 0.0, -x, -y, 1.0],
            ]
        else:
            var r = _beam3d_rotation(0.0, 0.0, 0.0, dx, dy, dz, True, vecxz[0], vecxz[1], vecxz[2])
            var transform = _matrix(6, 12)
            for i in range(3):
                transform[0][i] = -r[0][i]
                transform[0][6 + i] = r[0][i]
                for j in range(1, 3):
                    transform[j][i] = r[1][i] / self.length
                    transform[j][6 + i] = -transform[j][i]
                    transform[j][3 + 6 * (j - 1) + i] = r[2][i]
                    transform[j + 2][i] = -r[2][i] / self.length
                    transform[j + 2][6 + i] = -transform[j + 2][i]
                    transform[j + 2][3 + 6 * (j - 1) + i] = r[1][i]
                transform[5][3 + i] = -r[0][i]
                transform[5][9 + i] = r[0][i]
            self.global_map = transform^
        self.equilibrium = _matrix(self.order * count, self.basic_count)
        self.compatibility = _matrix(self.basic_count, self.order * count)
        self.operator = _matrix(count, count)
        self.force_weights = List[Float64](length=self.order * count, fill=0.0)
        self.basic_weights = List[Float64](length=self.basic_count, fill=0.0)
        self.trial = GradientBeamHistory(
            List[Float64](length=self.basic_count, fill=0.0),
            List[Float64](length=self.order * count, fill=0.0),
            List[Float64](length=self.order * count, fill=0.0),
            List[Float64](length=self.order * count, fill=0.0),
            List[Float64](length=self.order * count, fill=1.0),
        )
        self.committed = self.trial.copy()
        for i in range(count):
            var j = self.order * i
            var w = self.length * self.weights[i]
            self.equilibrium[j][0] = 1.0
            self.equilibrium[j + 1][1] = self.xis[i] - 1.0
            self.equilibrium[j + 1][2] = self.xis[i]
            if self.dofs == 12:
                self.equilibrium[j + 2][3] = self.xis[i] - 1.0
                self.equilibrium[j + 2][4] = self.xis[i]
                self.equilibrium[j + 3][5] = 1.0
            for row in range(self.basic_count):
                for col in range(self.order):
                    self.compatibility[row][j + col] = w * self.equilibrium[j + col][row]
            self.operator[i][i] = 1.0
            if 0 < i and i < count - 1:
                var left = self.length * (self.xis[i] - self.xis[i - 1])
                var right = self.length * (self.xis[i + 1] - self.xis[i])
                var lc2 = options[0] * options[0]
                self.operator[i][i - 1] = -lc2 / (left * (left + right))
                self.operator[i][i] += lc2 / (left * right)
                self.operator[i][i + 1] = -lc2 / (right * (left + right))
        var initial = self.section_matrix()
        for i in range(count):
            for col in range(self.order):
                var j = self.order * i + col
                self.force_weights[j] = self.length * self.weights[i] / initial[j][j]
        var initial_operator = self.operator.copy()
        self.update_diagonal(initial_operator)
        var jacobian = self.jacobian(initial, self.operator)
        var basic = self.basic_tangent(jacobian)
        for i in range(self.basic_count):
            self.basic_weights[i] = basic[i][i]
        self.committed = self.trial.copy()

    def update_diagonal(mut self, h: List[List[Float64]]):
        # The spatial source reports the inverse operator in Hdiagonal.
        var count = len(h)
        for i in range(count):
            var diagonal = h[i][i]
            if self.dofs == 12:
                var rhs = List[Float64](length=count, fill=0.0)
                rhs[i] = 1.0
                var coefficients = h.copy()
                diagonal = gaussian_elimination(coefficients, rhs)[i]
            for j in range(self.order):
                self.trial.diagonal[self.order * i + j] = diagonal

    def section_matrix(mut self) -> List[List[Float64]]:
        var count = len(self.xis)
        var result = _matrix(self.order * count, self.order * count)
        for i in range(count):
            var j = self.order * i
            if self.dofs == 6:
                ref section = self.sections2d[i]
                var output = fiber_section2d_set_trial_from_offset(
                    section,
                    self.material_states,
                    self.offsets[i],
                    section.fiber_count,
                    self.trial.local[j],
                    self.trial.local[j + 1],
                )
                self.trial.stress[j] = output.axial_force
                self.trial.stress[j + 1] = output.moment_z
                result[j][j] = output.k11
                result[j][j + 1] = output.k12
                result[j + 1][j] = output.k12
                result[j + 1][j + 1] = output.k22
            else:
                ref section = self.sections3d[i]
                var output = fiber_section3d_set_trial_from_offset(
                    section,
                    self.material_states,
                    self.offsets[i],
                    section.fiber_count,
                    self.trial.local[j],
                    self.trial.local[j + 2],
                    self.trial.local[j + 1],
                )
                self.trial.stress[j] = output.axial_force
                self.trial.stress[j + 1] = output.moment_z
                self.trial.stress[j + 2] = output.moment_y
                self.trial.stress[j + 3] = self.torsion[i] * self.trial.local[j + 3]
                result[j][j] = output.k11
                result[j][j + 1] = output.k13
                result[j + 1][j] = output.k13
                result[j][j + 2] = output.k12
                result[j + 2][j] = output.k12
                result[j + 1][j + 1] = output.k33
                result[j + 1][j + 2] = output.k23
                result[j + 2][j + 1] = output.k23
                result[j + 2][j + 2] = output.k22
                result[j + 3][j + 3] = self.torsion[i]
        return result^

    def jacobian(self, section: List[List[Float64]], h: List[List[Float64]]) -> List[List[Float64]]:
        var count = len(self.xis)
        var size = self.order * count
        var result = _matrix(size + self.basic_count, size + self.basic_count)
        for i in range(size):
            for j in range(self.basic_count):
                result[i][j] = -self.equilibrium[i][j]
            for j in range(size):
                result[i][self.basic_count + j] = section[i][j]
        # Solve H^T A^T = B_q^T for each section component.
        var ht = _matrix(count, count)
        for i in range(count):
            for j in range(count):
                ht[i][j] = h[j][i]
        for basic in range(self.basic_count):
            for component in range(self.order):
                var rhs = List[Float64](length=count, fill=0.0)
                for i in range(count):
                    rhs[i] = self.compatibility[basic][self.order * i + component]
                var coefficients = ht.copy()
                var mapped = gaussian_elimination(coefficients, rhs)
                for i in range(count):
                    result[size + basic][self.basic_count + self.order * i + component] = mapped[i]
        return result^

    def basic_tangent(self, jacobian: List[List[Float64]]) -> List[List[Float64]]:
        var size = self.order * len(self.xis)
        var result = _matrix(self.basic_count, self.basic_count)
        for j in range(self.basic_count):
            var rhs = List[Float64](length=size + self.basic_count, fill=0.0)
            rhs[size + j] = 1.0
            var coefficients = jacobian.copy()
            var delta = gaussian_elimination(coefficients, rhs)
            for i in range(self.basic_count):
                result[i][j] = delta[i]
        return result^

    def evaluate(mut self, u: List[Float64], tangent: Bool, mut k: List[Float64]) -> List[Float64]:
        var count = len(self.xis)
        var size = self.order * count
        var target = List[Float64](length=self.basic_count, fill=0.0)
        for i in range(self.basic_count):
            for j in range(self.dofs):
                target[i] += self.global_map[i][j] * u[j]
        self.trial = self.committed.copy()
        for iteration in range(self.iterations):
            var section = self.section_matrix()
            var h = self.operator.copy()
            if not self.constant_h:
                for i in range(1, count - 1):
                    var energy = 0.0
                    var increment = 0.0
                    for col in range(self.order):
                        var j = self.order * i + col
                        var de = self.trial.local[j] - self.committed.local[j]
                        energy += (self.trial.stress[j] - self.committed.stress[j]) * de
                        increment += abs(de)
                    if energy <= 0.0 and increment > 2.220446049250313e-16:
                        for col in range(count):
                            h[i][col] = 0.0
                        h[i][i] = 1.0
            for component in range(self.order):
                var rhs = List[Float64](length=count, fill=0.0)
                for i in range(count):
                    var j = self.order * i + component
                    rhs[i] = self.trial.local[j] - self.committed.local[j]
                var coefficients = h.copy()
                var increment = gaussian_elimination(coefficients, rhs)
                for i in range(count):
                    var j = self.order * i + component
                    self.trial.nonlocal_strain[j] = self.committed.nonlocal_strain[j] + increment[i]
            var current = self.jacobian(section, h)
            var residual = List[Float64](length=size + self.basic_count, fill=0.0)
            var f_norm = 0.0
            var stress_norm = 0.0
            var equilibrium_norm = 0.0
            var f_reference = 0.0
            for i in range(size):
                var force = 0.0
                for j in range(self.basic_count):
                    force += self.equilibrium[i][j] * self.trial.basic[j]
                residual[i] = force - self.trial.stress[i]
                var w = self.force_weights[i]
                f_norm += w * residual[i] * residual[i]
                stress_norm += w * self.trial.stress[i] * self.trial.stress[i]
                equilibrium_norm += w * force * force
                f_reference += w
            var q_norm = 0.0
            var q_reference = 0.0
            var q_target = 0.0
            for i in range(self.basic_count):
                residual[size + i] = target[i]
                for j in range(size):
                    residual[size + i] -= self.compatibility[i][j] * self.trial.nonlocal_strain[j]
                var w = self.basic_weights[i]
                q_norm += w * residual[size + i] * residual[size + i]
                q_target += w * target[i] * target[i]
                q_reference += w
            var f_scale = max(
                sqrt(stress_norm), max(sqrt(equilibrium_norm), 100.0 * sqrt(f_reference))
            )
            var q_scale = max(sqrt(q_target), sqrt(q_reference))
            if iteration < self.iterations // 3:
                f_scale = min(
                    sqrt(stress_norm), min(sqrt(equilibrium_norm), 100.0 * sqrt(f_reference))
                )
                q_scale = min(sqrt(q_target), sqrt(q_reference))
            var tol = self.min_tol if iteration < 2 * self.iterations // 3 else self.max_tol
            if sqrt(q_norm) <= tol * q_scale and sqrt(f_norm) <= tol * f_scale:
                if not self.constant_h:
                    self.update_diagonal(h)
                if tangent:
                    var basic = self.basic_tangent(current)
                    for i in range(self.dofs):
                        for j in range(self.dofs):
                            k[self.dofs * i + j] = 0.0
                            for a in range(self.basic_count):
                                for b in range(self.basic_count):
                                    k[self.dofs * i + j] += (
                                        self.global_map[a][i] * basic[a][b] * self.global_map[b][j]
                                    )
                return self.global_force(self.trial.basic)
            var coefficients = current.copy()
            var delta = gaussian_elimination(coefficients, residual)
            for i in range(self.basic_count):
                self.trial.basic[i] += delta[i]
            for i in range(size):
                self.trial.local[i] += delta[self.basic_count + i]
        abort("gradient beam compatibility iterations failed")

    def global_force(self, basic: List[Float64]) -> List[Float64]:
        var result = List[Float64](length=self.dofs, fill=0.0)
        for i in range(self.dofs):
            for j in range(self.basic_count):
                result[i] += self.global_map[j][i] * basic[j]
        return result^

    def commit(mut self):
        for i in range(len(self.sections2d)):
            ref section = self.sections2d[i]
            fiber_section2d_commit_from_offset(
                section, self.material_states, self.offsets[i], section.fiber_count
            )
        for i in range(len(self.sections3d)):
            ref section = self.sections3d[i]
            fiber_section3d_commit_from_offset(
                section, self.material_states, self.offsets[i], section.fiber_count
            )
        self.committed = self.trial.copy()

    def revert(mut self):
        for i in range(len(self.sections2d)):
            ref section = self.sections2d[i]
            fiber_section2d_revert_trial_from_offset(
                section, self.material_states, self.offsets[i], section.fiber_count
            )
        for i in range(len(self.sections3d)):
            ref section = self.sections3d[i]
            fiber_section3d_revert_trial_from_offset(
                section, self.material_states, self.offsets[i], section.fiber_count
            )
        self.trial = self.committed.copy()

    def record(self, response: String, component: Int) -> List[Float64]:
        ref state = self.committed
        if response in ["localStrain", "localStrains"]:
            return state.local.copy()
        if response in ["nonlocalStrain", "nonlocalStrains"]:
            return state.nonlocal_strain.copy()
        if response == "Hdiagonal":
            return state.diagonal.copy()
        if response in ["basicForce", "basicForces"]:
            return state.basic.copy()
        if response in ["localForce", "localForces"]:
            var shear = (state.basic[1] + state.basic[2]) / self.length
            if self.dofs == 6:
                return [
                    -state.basic[0],
                    shear,
                    state.basic[1],
                    state.basic[0],
                    -shear,
                    state.basic[2],
                ]
            var shear_z = (state.basic[3] + state.basic[4]) / self.length
            return [
                -state.basic[0],
                state.basic[3],
                state.basic[1],
                shear,
                shear_z,
                -state.basic[5],
                state.basic[0],
                state.basic[4],
                state.basic[2],
                -shear,
                -shear_z,
                state.basic[5],
            ]
        if response in ["section force", "section deformation"]:
            var j = self.order * (component - 1)
            if j < 0 or j >= len(state.local):
                return []
            var values: List[Float64] = []
            for i in range(self.order):
                values.append(
                    state.local[j + i] if response == "section deformation" else state.stress[j + i]
                )
            return values^
        return self.global_force(state.basic)
