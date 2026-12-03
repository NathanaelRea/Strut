from elements.link import LinkOrientation
from std.os import abort
from std.math import sin, cos, pi, sqrt, cosh
from dense_linalg import invert_section_matrix
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_commit,
    uniaxial_set_trial_strain,
)

comptime Vector18 = Array[Float64, 18]
comptime Vector12 = Array[Float64, 12]
comptime Vector6 = Array[Float64, 6]
comptime Matrix18 = Array[Float64, 324]


@fieldwise_init
struct KikuchiOptions(ImplicitlyCopyable, Movable):
    var round: Bool
    var size: Float64
    var rubber: Float64
    var height: Float64
    var shear_count: Int
    var normal_count: Int
    var distribution: Float64
    var limit_disp: Float64
    var p_delta: Bool
    var tilt: Bool
    var balance: Int
    var inner_tolerance: Float64
    var outer_tolerance: Float64
    var moment_i: Float64
    var moment_j: Float64


def _i0(x: Float64) -> Float64:
    var sum = 1.0
    var term = 1.0
    for k in range(1, 256):
        term *= x * x / (4.0 * Float64(k * k))
        sum += term
        if abs(term) <= 2e-16 * abs(sum):
            break
    return sum


def _normal_points(options: KikuchiOptions) -> List[SIMD[DType.float64, 4]]:
    var points: List[SIMD[DType.float64, 4]] = []
    var n = options.normal_count
    var scale = options.distribution
    var radius = options.size / 2.0
    if options.round:
        var odd = n % 2
        var norm = _i0(scale) if scale > 0 else 1.0
        if odd != 0:
            var weight = 1.0 if scale < 0 else 2.0 if scale == 0 else 1.0 - 1.0 / norm
            points.append(SIMD[DType.float64, 4](0.0, 0.0, weight, 0.0))
        for i in range(1 + odd, (n + odd) // 2 + 1):
            var count = 2 * i - 1 - odd
            var angle = pi / (4.0 * Float64(count))
            var r1 = Float64(count - 1) * radius / Float64(n)
            var r2 = Float64(count + 1) * radius / Float64(n)
            var r = (2.0 / 3.0) * (sin(angle) / angle) * (r1 * r1 + r1 * r2 + r2 * r2) / (r1 + r2)
            var rho = r / radius
            var weight = (
                1.0 if scale
                < 0 else 2.0 * (1.0 - rho * rho) if scale
                == 0 else (1.0 - _i0(scale * rho) / norm)
            )
            for j in range(4 * count):
                var theta = Float64(2 * j + 1) * angle
                points.append(SIMD[DType.float64, 4](r * cos(theta), r * sin(theta), weight, 0.0))
    else:
        for i in range(n):
            for j in range(n):
                var y = Float64(2 * i - n + 1) / Float64(n)
                var z = Float64(2 * j - n + 1) / Float64(n)
                var weight = 1.0
                if scale >= 0.0:
                    weight = 0.0
                    for m in range(1, 20, 2):
                        var k = Float64(m) * pi / 2.0
                        var alpha = sqrt(scale * scale + k * k)
                        weight += (
                            sin(k)
                            * 2.0
                            / k
                            * (scale / alpha)
                            * (scale / alpha)
                            * (1.0 - cosh(alpha * z) / cosh(alpha))
                            * cos(k * y)
                        )
                points.append(SIMD[DType.float64, 4](radius * y, radius * z, weight, 0.0))
    var sum = 0.0
    for i in range(len(points)):
        sum += points[i][2]
    var area = options.size * options.size * (0.25 * pi if options.round else 1.0)
    for i in range(len(points)):
        points[i][2] *= area / sum
    return points^


def _middle_rows(options: KikuchiOptions, displacement: Vector18) -> Array[Vector18, 6]:
    var rows = Array[Vector18, 6](fill=Vector18(fill=0.0))
    var ry_i = displacement[13] if options.tilt else 0.0
    var rz_i = displacement[14] if options.tilt else 0.0
    var ry_j = displacement[16] if options.tilt else 0.0
    var rz_j = displacement[17] if options.tilt else 0.0
    var half = 0.5 * options.height
    var shear_y = (
        0.5 * (displacement[7] - displacement[1] - half * (rz_i + rz_j)) if options.p_delta else 0.0
    )
    var shear_z = (
        0.5 * (displacement[8] - displacement[2] + half * (ry_i + ry_j)) if options.p_delta else 0.0
    )
    rows[0][1] = -rz_i
    rows[0][2] = ry_i
    rows[0][7] = rz_j
    rows[0][8] = -ry_j
    rows[0][12] = -1.0
    rows[0][13] = -shear_z
    rows[0][14] = shear_y
    rows[0][15] = 1.0
    rows[0][16] = -shear_z
    rows[0][17] = shear_y
    rows[1][1] = -1.0
    rows[1][7] = 1.0
    rows[1][14] = -half
    rows[1][17] = -half
    rows[2][2] = -1.0
    rows[2][8] = 1.0
    rows[2][13] = half
    rows[2][16] = half
    rows[3][3] = -1.0
    rows[3][9] = 1.0
    rows[4][13] = -1.0
    rows[4][16] = 1.0
    rows[5][14] = -1.0
    rows[5][17] = 1.0
    return rows^


def _dot(a: Vector18, b: Vector18) -> Float64:
    var result = 0.0
    for i in range(18):
        result += a[i] * b[i]
    return result


def _accumulate(
    row: Vector18, stress: Float64, modulus: Float64, mut force: Vector18, mut K: Matrix18
):
    for i in range(18):
        if row[i] != 0.0:
            force[i] += row[i] * stress
            for j in range(18):
                if row[j] != 0.0:
                    K[18 * i + j] += row[i] * modulus * row[j]


def _inverse(K: Matrix18) -> Array[Float64, 36]:
    var internal = Array[Float64, 36](fill=0.0)
    for i in range(6):
        for j in range(6):
            internal[6 * i + j] = K[18 * (12 + i) + 12 + j]
    var inverse = Array[Float64, 36](fill=0.0)
    if not invert_section_matrix(internal, 6, inverse):
        abort("singular internal Kikuchi bearing tangent")
    return inverse^


struct KikuchiBearing(Copyable, Movable):
    var axes: LinkOrientation
    var options: KikuchiOptions
    var shear: UniMaterialDef
    var normal: UniMaterialDef
    var directions: List[SIMD[DType.float64, 2]]
    var shear_states: List[UniMaterialState]
    var normal_rows: List[Vector18]
    var normal_areas: List[Float64]
    var normal_states: List[UniMaterialState]
    var middle_stiffness: Vector6
    var middle_committed: Vector6
    var middle_trial: Vector6
    var committed: Vector18
    var trial: Vector18
    var last_force: Vector12
    var local_tangent: List[Float64]
    var last_displacement: Vector12
    var force_scale: Float64
    var tangent_scale: Float64

    def __init__(out self, options: KikuchiOptions, shear: UniMaterialDef, normal: UniMaterialDef):
        self.options = options
        self.axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        self.shear = shear.copy()
        self.normal = normal.copy()
        self.directions = []
        self.shear_states = []
        self.normal_rows = []
        self.normal_areas = []
        self.normal_states = []
        self.middle_stiffness = Vector6(fill=0.0)
        self.middle_committed = Vector6(fill=0.0)
        self.middle_trial = Vector6(fill=0.0)
        self.committed = Vector18(fill=0.0)
        self.trial = Vector18(fill=0.0)
        self.last_force = Vector12(fill=0.0)
        self.local_tangent = []
        self.last_displacement = Vector12(fill=0.0)
        self.force_scale = 1.0
        self.tangent_scale = 1.0
        for i in range(options.shear_count):
            var angle = pi * Float64(i) / Float64(options.shear_count)
            self.directions.append(SIMD[DType.float64, 2](cos(angle), sin(angle)))
            self.shear_states.append(UniMaterialState(shear))
        var points = _normal_points(options)
        for end in range(2):
            var exterior = 6 * end
            var interior = 12 + 3 * end
            var sign = 1.0 if end == 0 else -1.0
            for p in points:
                var row = Vector18(fill=0.0)
                row[exterior] = -sign
                row[exterior + 4] = -sign * p[1]
                row[exterior + 5] = sign * p[0]
                row[interior] = sign
                row[interior + 1] = sign * p[1]
                row[interior + 2] = -sign * p[0]
                self.normal_rows.append(row^)
                self.normal_states.append(UniMaterialState(normal))
                self.normal_areas.append(p[2])
        var area = options.size * options.size * (0.25 * pi if options.round else 1.0)
        var inertia = (
            options.size
            * options.size
            * options.size
            * options.size
            * (pi / 64.0 if options.round else 1.0 / 12.0)
        )
        var normal_stiffness = 1e4 * uni_mat_initial_tangent(normal) / options.rubber
        self.middle_stiffness[0] = normal_stiffness * area
        self.middle_stiffness[3] = 2e4 * uni_mat_initial_tangent(shear) * inertia / options.rubber
        self.middle_stiffness[4] = normal_stiffness * inertia
        self.middle_stiffness[5] = normal_stiffness * inertia
        self._update_shear_equivalence()

    def assemble(self, rows: Array[Vector18, 6], mut force: Vector18, mut K: Matrix18):
        force = Vector18(fill=0.0)
        K = Matrix18(fill=0.0)
        for i in range(len(self.normal_rows)):
            ref state = self.normal_states[i]
            var area = self.normal_areas[i]
            _accumulate(
                self.normal_rows[i],
                area * state.sig_t,
                2.0 * area * state.tangent_t / self.options.rubber,
                force,
                K,
            )
        for i in range(len(self.shear_states)):
            var direction = self.directions[i]
            var row = Vector18(fill=0.0)
            for j in range(18):
                row[j] = direction[0] * rows[1][j] + direction[1] * rows[2][j]
            ref state = self.shear_states[i]
            _accumulate(
                row, self.force_scale * state.sig_t, self.tangent_scale * state.tangent_t, force, K
            )
        for i in [0, 3, 4, 5]:
            _accumulate(
                rows[i],
                self.middle_stiffness[i] * self.middle_trial[i],
                self.middle_stiffness[i],
                force,
                K,
            )

    def set_trial(mut self, rows: Array[Vector18, 6], delta: Vector18, balancing: Bool):
        var dy = _dot(rows[1], delta)
        var dz = _dot(rows[2], delta)
        for i in range(len(self.shear_states)):
            ref state = self.shear_states[i]
            var start = state.eps_t if balancing else state.eps_c
            var direction = self.directions[i]
            uniaxial_set_trial_strain(
                self.shear, state, start + direction[0] * dy + direction[1] * dz
            )
        for i in range(len(self.normal_states)):
            ref state = self.normal_states[i]
            var start = state.eps_t if balancing else state.eps_c
            var strain = start + 2.0 * _dot(self.normal_rows[i], delta) / self.options.rubber
            uniaxial_set_trial_strain(self.normal, state, strain)
        for i in [0, 3, 4, 5]:
            var start = self.middle_trial[i] if balancing else self.middle_committed[i]
            self.middle_trial[i] = start + _dot(rows[i], delta)

    def evaluate(mut self, u: Vector12, mut tangent: List[Float64]) -> Vector12:
        var rows = _middle_rows(self.options, self.committed)
        var residual = Vector18(fill=0.0)
        var K = Matrix18(fill=0.0)
        self.assemble(rows, residual, K)
        var inverse = _inverse(K)
        var delta = Vector18(fill=0.0)
        for i in range(12):
            delta[i] = u[i] - self.committed[i]
        var rhs = Vector6(fill=0.0)
        for i in range(6):
            rhs[i] = residual[12 + i]
            for j in range(12):
                rhs[i] += K[18 * (12 + i) + j] * delta[j]
        for i in range(6):
            for j in range(6):
                delta[12 + i] -= inverse[6 * i + j] * rhs[j]
        self.set_trial(rows, delta, False)
        self.assemble(rows, residual, K)
        inverse = _inverse(K)
        self.last_force = Vector12(fill=0.0)
        tangent.resize(144, 0.0)
        for i in range(12):
            self.last_force[i] = residual[i]
            for j in range(12):
                tangent[12 * i + j] = K[18 * i + j]
            for a in range(6):
                var projected = 0.0
                for b in range(6):
                    projected += K[18 * i + 12 + b] * inverse[6 * b + a]
                self.last_force[i] -= projected * residual[12 + a]
                for j in range(12):
                    tangent[12 * i + j] -= projected * K[18 * (12 + a) + j]
        for i in range(18):
            self.trial[i] = self.committed[i] + delta[i]
        if self.options.p_delta:
            var moment_y = self.last_force[6] * (u[7] - u[1])
            var moment_z = -self.last_force[6] * (u[8] - u[2])
            self.last_force[4] += moment_y * self.options.moment_i
            self.last_force[5] += moment_z * self.options.moment_i
            self.last_force[10] += moment_y * self.options.moment_j
            self.last_force[11] += moment_z * self.options.moment_j
        return self.last_force.copy()

    def commit(mut self):
        for _ in range(self.options.balance):
            var rows = _middle_rows(self.options, self.trial)
            var force = Vector18(fill=0.0)
            var K = Matrix18(fill=0.0)
            self.assemble(rows, force, K)
            var inverse = _inverse(K)
            var correction = Vector18(fill=0.0)
            for a in range(6):
                for b in range(6):
                    correction[12 + a] -= inverse[6 * a + b] * force[12 + b]
                self.trial[12 + a] += correction[12 + a]
            self.set_trial(rows, correction, True)
            self.assemble(rows, force, K)
            var balanced = True
            for a in range(6):
                balanced = balanced and abs(force[12 + a]) <= self.options.inner_tolerance
            if balanced:
                break
        for i in range(len(self.shear_states)):
            uniaxial_commit(self.shear_states[i])
        for i in range(len(self.normal_states)):
            uniaxial_commit(self.normal_states[i])
        self.committed = self.trial.copy()
        self.middle_committed = self.middle_trial.copy()
        self._update_shear_equivalence()

    def _update_shear_equivalence(mut self):
        if self.options.limit_disp >= 0.0:
            var dy = self.trial[7] - self.trial[1]
            var dz = self.trial[8] - self.trial[2]
            var target = max(self.options.limit_disp, sqrt(dy * dy + dz * dz))
            var state = UniMaterialState(self.shear)
            uniaxial_set_trial_strain(self.shear, state, target)
            var force_ref = state.sig_t
            var tangent_ref = state.tangent_t
            var force = 0.0
            var tangent = 0.0
            for direction in self.directions:
                var cosine = direction[0]
                uniaxial_set_trial_strain(self.shear, state, target * cosine)
                force += state.sig_t * cosine
                tangent += state.tangent_t * cosine * cosine
            self.force_scale = force_ref / force
            self.tangent_scale = tangent_ref / tangent

    def global_force(self) -> List[Float64]:
        var result = List[Float64](length=12, fill=0.0)
        for i in range(12):
            for d in range(3):
                result[i] += self.axes[d][i % 3] * self.last_force[i - i % 3 + d]
        return result^

    def evaluate_global(
        mut self, u: List[Float64], form_tangent: Bool, mut tangent: List[Float64]
    ) -> List[Float64]:
        var local = Vector12(fill=0.0)
        for i in range(12):
            for d in range(3):
                local[i] += self.axes[i % 3][d] * u[i - i % 3 + d]
        # OpenSees updates the internal nodes when the external trial displacement
        # changes. Force and tangent assembly both read that same trial state.
        var changed = len(self.local_tangent) == 0
        for i in range(12):
            changed = changed or local[i] != self.last_displacement[i]
        if changed:
            var local_tangent: List[Float64] = []
            _ = self.evaluate(local, local_tangent)
            self.local_tangent = local_tangent^
            self.last_displacement = local.copy()
        if form_tangent:
            tangent.resize(144, 0.0)
            for i in range(12):
                for j in range(12):
                    var entry = 0.0
                    for a in range(3):
                        for b in range(3):
                            entry += (
                                self.axes[a][i % 3]
                                * self.local_tangent[12 * (i - i % 3 + a) + j - j % 3 + b]
                                * self.axes[b][j % 3]
                            )
                    tangent[12 * i + j] = entry
        return self.global_force()

    def response(self, name: String) -> List[Float64]:
        var result: List[Float64] = []
        if name in ["force", "forces", "globalForce", "globalForces"]:
            return self.global_force()
        if name in ["localForce", "localForces", "localDisplacement", "localDisplacements"]:
            for i in range(12):
                result.append(
                    self.last_force[i] if name in ["localForce", "localForces"] else self.trial[i]
                )
        elif name in ["basicForce", "basicForces"]:
            for i in range(6):
                result.append(0.5 * (self.last_force[6 + i] - self.last_force[i]))
        elif name in [
            "deformation",
            "deformations",
            "basicDeformation",
            "basicDeformations",
            "basicDisplacement",
            "basicDisplacements",
        ]:
            for i in range(6):
                result.append(self.trial[6 + i] - self.trial[i])
        return result^
