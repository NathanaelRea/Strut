from std.math import abs, sqrt
from std.os import abort
from dense_linalg import lu_factorize_into, lu_solve_into
from elements.rocking_bc_influence import I_calc, J_calc


@fieldwise_init
struct RockingBCParameters(Copyable, Movable):
    var points: Int
    var young: Float64
    var poisson: Float64
    var yield_stress: Float64
    var depth: Float64
    var width: Float64
    var friction: Float64
    var tolerance: Float64
    var iterations: Int
    var bilinear_period: Int


@fieldwise_init
struct RockingTrial(Copyable, Movable):
    var residual: List[Float64]
    var basic_force: List[Float64]
    var local_force: List[Float64]
    var slip: Float64
    var min_strain: Float64
    var plastic: List[List[RockingPlasticPoint]]


@fieldwise_init
struct RockingPlasticPoint(Copyable, Movable):
    var coordinate: Float64
    var offset: Float64


@fieldwise_init
struct RockingInterval(Copyable, Movable):
    var normal: Float64
    var moment: Float64
    var plastic: List[RockingPlasticPoint]


@fieldwise_init
struct RockingStressPoint(Copyable, Movable):
    var coordinate: Float64
    var offset: Float64
    var stress: Float64


def _rocking_normalized_stress(stress: Float64, yield_strain: Float64, du: Float64) -> Float64:
    if stress >= 0.0:
        return stress
    if stress >= yield_strain:
        return stress * du
    return du * yield_strain + (stress - yield_strain)


def _rocking_interval(
    history: List[RockingPlasticPoint],
    left: Float64,
    right: Float64,
    yield_strain: Float64,
) -> RockingInterval:
    comptime pi = 3.141592653589793
    var last = len(history) - 1
    var start = history[0].coordinate
    var width = history[last].coordinate - start
    var du = width / pi
    var cap = yield_strain * du
    var a = _rocking_normalized_stress(left, yield_strain, du)
    var b = _rocking_normalized_stress(right, yield_strain, du)
    var stress_gradient = (b - a) / width
    var offset_gradient = (history[last].offset - history[0].offset) / width
    var points: List[RockingStressPoint] = []
    var previous = RockingStressPoint(start, history[0].offset, a)
    points.append(previous.copy())
    for j in range(1, len(history)):
        ref point = history[j]
        var x = point.coordinate - start
        var offset_line = history[0].offset + x * offset_gradient
        var stress = a + x * stress_gradient + (offset_line - point.offset)
        var increasing = stress > previous.stress
        for crossing in range(2):
            var limit = cap if Bool(crossing) != increasing else 0.0
            if (previous.stress < limit and stress > limit) or (
                previous.stress > limit and stress < limit
            ):
                var ratio = (limit - previous.stress) / (stress - previous.stress)
                var coordinate = previous.coordinate + ratio * (
                    point.coordinate - previous.coordinate
                )
                var offset = previous.offset + ratio * (point.offset - previous.offset)
                if coordinate > points[len(points) - 1].coordinate + 1.0e-14 and (
                    coordinate < point.coordinate - 1.0e-14
                ):
                    points.append(RockingStressPoint(coordinate, offset, limit))
        previous = RockingStressPoint(point.coordinate, point.offset, stress)
        points.append(previous.copy())
    var normal = 0.0
    var moment = 0.0
    var plastic: List[RockingPlasticPoint] = []
    for j in range(len(points)):
        ref point = points[j]
        var keep = True
        if 0 < j and j + 1 < len(points):
            keep = (
                point.stress + points[j - 1].stress > 2.0 * cap
                or point.stress + points[j + 1].stress > 2.0 * cap
            )
        if keep:
            plastic.append(
                RockingPlasticPoint(
                    point.coordinate,
                    point.offset + min(0.0, point.stress - cap),
                )
            )
        if j > 0:
            ref preceding = points[j - 1]
            var sy = max(cap, min(0.0, preceding.stress)) / du
            var ey = max(cap, min(0.0, point.stress)) / du
            var x0 = preceding.coordinate
            var x1 = point.coordinate
            normal += (x1 - x0) * (sy + ey) / 2.0
            moment += (x1 - x0) * (sy * (2.0 * x0 + x1) + ey * (x0 + 2.0 * x1)) / 6.0
    return RockingInterval(normal, moment, plastic^)


def _rocking_rows(rows: Int, columns: Int) -> List[List[Float64]]:
    var values: List[List[Float64]] = []
    for _ in range(rows):
        values.append(List[Float64](length=columns, fill=0.0))
    return values^


struct RockingBC(Copyable, Movable):
    var parameters: RockingBCParameters
    var length: Float64
    var cosine: Float64
    var sine: Float64
    var half_depth: Float64
    var normal_influence: List[List[Float64]]
    var moment_influence: List[List[Float64]]
    var positions: List[Float64]
    var k1: Float64
    var k2: Float64
    var f12: Float64
    var frr: Float64
    var trial_width: List[Float64]
    var committed_width: List[Float64]
    var trial: RockingTrial
    var committed: RockingTrial
    var committed_plastic: List[List[RockingPlasticPoint]]
    var local_displacement: List[Float64]

    def __init__(out self, parameters: RockingBCParameters, dx: Float64, dy: Float64):
        self.parameters = parameters.copy()
        self.length = sqrt(dx * dx + dy * dy)
        if self.length <= 0.0:
            abort("RockingBC requires distinct node coordinates")
        self.cosine = dx / self.length
        self.sine = dy / self.length
        self.half_depth = parameters.depth / 2.0
        var points = parameters.points
        self.positions = List[Float64](length=points, fill=0.0)
        self.normal_influence = _rocking_rows(points, points - 1)
        self.moment_influence = _rocking_rows(points, points - 1)
        for i in range(points):
            self.positions[i] = -1.0 + 2.0 * Float64(i) / Float64(points - 1)
        for i in range(points):
            var y = self.positions[i]
            var base = I_calc(y, -1.0)
            var left_i = base
            var left_j = J_calc(y, -1.0)
            for j in range(points - 1):
                var left = self.positions[j]
                var right = self.positions[j + 1]
                var step = right - left
                var right_i = I_calc(y, right)
                var right_j = J_calc(y, right)
                var left_u = left_i - base
                var right_u = right_i - base
                var integral = right * right_i - right_j - left * left_i + left_j - step * base
                self.normal_influence[i][j] = (
                    6.0 * (left + right) * integral / (step * step * step)
                    - 2.0 * (2.0 * right + left) * left_u / (step * step)
                    - 2.0 * (right + 2.0 * left) * right_u / (step * step)
                )
                self.moment_influence[i][j] = -12.0 * integral / (step * step * step) + 6.0 * (
                    left_u + right_u
                ) / (step * step)
                left_i = right_i
                left_j = right_j
        var aspect = self.length / self.half_depth
        var shear_flexibility = 1.2 * (1.0 + parameters.poisson)
        self.k1 = 1.0 / (-aspect * aspect / 2.0 - shear_flexibility)
        self.k2 = -0.75 * aspect * self.k1
        self.f12 = aspect * aspect / 4.0 - shear_flexibility
        self.frr = 0.75 * aspect - self.f12 * self.k2
        self.committed_width = List[Float64](length=points, fill=0.0)
        self.trial_width = self.committed_width.copy()
        self.local_displacement = List[Float64](length=6, fill=0.0)
        self.committed_plastic = []
        for i in range(points - 1):
            var interval: List[RockingPlasticPoint] = [
                RockingPlasticPoint(self.positions[i], 0.0),
                RockingPlasticPoint(self.positions[i + 1], 0.0),
            ]
            self.committed_plastic.append(interval^)
        self.trial = RockingTrial(
            List[Float64](length=points, fill=0.0),
            List[Float64](length=3, fill=0.0),
            List[Float64](length=6, fill=0.0),
            0.0,
            0.0,
            [],
        )
        self.committed = self.trial.copy()

    def write_initial_tangent(self, mut stiffness: List[Float64]):
        var l = self.length
        var c = self.cosine
        var s = self.sine
        var depth = self.parameters.depth
        var ea = self.parameters.young * self.parameters.width * depth
        var ei = ea * depth * depth / 12.0
        var ga = ea / (2.0 * (1.0 + self.parameters.poisson))
        var shear = 1.2 / (ga * l)
        var f22 = l / (3.0 * ei) + shear
        var f23 = -l / (6.0 * ei) + shear
        var determinant = f22 * f22 - f23 * f23
        var bending = f22 / determinant
        var coupled = -f23 / determinant
        var axial = [-c, -s, 0.0, c, s, 0.0]
        var t1 = [-s / l, c / l, 0.0, s / l, -c / l, 1.0]
        var t2 = [-s / l, c / l, 1.0, s / l, -c / l, 0.0]
        for i in range(6):
            for j in range(6):
                stiffness[i * 6 + j] = (
                    ea / l * axial[i] * axial[j]
                    + t1[i] * (bending * t1[j] + coupled * t2[j])
                    + t2[i] * (coupled * t1[j] + bending * t2[j])
                )

    def trial_state(self, widths: List[Float64], local: List[Float64]) -> RockingTrial:
        comptime pi = 3.141592653589793
        var segments = self.parameters.points - 1
        var axial = List[Float64](length=segments, fill=0.0)
        var bending = List[Float64](length=segments, fill=0.0)
        var normal = 0.0
        var moment = 0.0
        var min_strain = 0.0
        var yield_strain = self.parameters.yield_stress / self.parameters.young
        var plastic: List[List[RockingPlasticPoint]] = []
        for i in range(segments):
            var left = self.positions[i]
            var right = self.positions[i + 1]
            var step = right - left
            var left_width = widths[i]
            var right_width = widths[i + 1]
            min_strain = min(min_strain, min(left_width, right_width))
            if self.parameters.bilinear_period <= 0:
                var interval = _rocking_interval(
                    self.committed_plastic[i],
                    left_width,
                    right_width,
                    yield_strain,
                )
                axial[i] = interval.normal
                bending[i] = interval.moment
                normal += interval.normal
                moment += interval.moment
                var points: List[RockingPlasticPoint] = []
                swap(points, interval.plastic)
                plastic.append(points^)
                continue
            var a = left_width if left_width >= 0.0 else left_width * step / pi
            var b = right_width if right_width >= 0.0 else right_width * step / pi
            if a >= 0.0 and b >= 0.0:
                continue
            if a > 0.0:
                left += step * a / (a - b)
                a = 0.0
            elif b > 0.0:
                right -= step * b / (b - a)
                b = 0.0
            a *= pi / step
            b *= pi / step
            axial[i] = (right - left) * (a + b) / 2.0
            bending[i] = (
                (right - left) * (a * (2.0 * left + right) + b * (left + 2.0 * right)) / 6.0
            )
            normal += axial[i]
            moment += bending[i]

        var rotation = (local[4] - local[1]) / self.length
        var slip = self.committed.slip
        var friction = self.parameters.friction
        if friction != 0.0 or normal == 0.0:
            var lower = normal * (local[5] + friction) / (1.0 - friction * local[5])
            var upper = normal * (local[5] - friction) / (1.0 + friction * local[5])
            var pa = self.k1 * (local[2] - rotation) - self.k2 * moment + rotation * normal
            var pb = normal - self.k1
            var force = pa + pb * slip
            if pb != 0.0 and (force < lower or force > upper):
                slip = ((lower if force < lower else upper) - pa) / pb
        rotation += slip
        var shear = self.k1 * (local[2] - rotation) - self.k2 * moment
        var extension = (
            local[3]
            - local[0]
            - slip * self.length * local[5]
            + self.length * rotation * rotation / 2.0
        )
        var residual = List[Float64](length=segments + 1, fill=0.0)
        for i in range(segments + 1):
            var y = self.positions[i]
            var offset = 0.0
            if self.parameters.bilinear_period <= 0:
                var j = min(i, segments - 1)
                ref history = self.committed_plastic[j]
                offset = history[0 if i < segments else len(history) - 1].offset
                offset += min(0.0, widths[i] - yield_strain)
            residual[i] = (
                offset
                + max(widths[i], 0.0)
                + self.length * normal / (2.0 * self.half_depth)
                + y * (self.frr * moment + self.f12 * self.k1 * (local[2] - rotation))
                - extension / self.half_depth
                - y * (local[5] - rotation)
            )
            for j in range(segments):
                residual[i] += self.normal_influence[i][j] * axial[j]
                residual[i] += self.moment_influence[i][j] * bending[j]
        var scale = self.half_depth * self.parameters.width * self.parameters.young
        var n = scale * normal
        var m1 = scale * self.half_depth * moment
        var m2 = -m1 - scale * self.length * shear
        var v = -rotation * n + (m1 + m2) / self.length
        var basic: List[Float64] = [n, m1, m2]
        var force: List[Float64] = [
            -n,
            v,
            m2,
            n,
            -v,
            m1 - slip * self.length * (n - v * local[5]),
        ]
        return RockingTrial(residual^, basic^, force^, slip, min_strain, plastic^)

    def solve(
        self, local: List[Float64], initial: List[Float64]
    ) -> Tuple[List[Float64], RockingTrial]:
        var points = self.parameters.points
        var widths = initial.copy()
        var current = self.trial_state(widths, local)
        var tangent = _rocking_rows(points, points)
        var pivots = List[Int](length=points, fill=0)
        var step = List[Float64](length=points, fill=0.0)
        var work: List[Float64] = []
        var plus = widths.copy()
        for _ in range(self.parameters.iterations):
            var norm = 0.0
            for value in current.residual:
                norm += value * value
            if norm <= self.parameters.tolerance * self.parameters.tolerance:
                break
            for j in range(points):
                var perturbation = 1.0e-10 * max(1.0, abs(widths[j]))
                widths[j] += perturbation
                var p = self.trial_state(widths, local)
                widths[j] -= 2.0 * perturbation
                var m = self.trial_state(widths, local)
                widths[j] += perturbation
                for i in range(points):
                    tangent[i][j] = (p.residual[i] - m.residual[i]) / (2.0 * perturbation)
            lu_factorize_into(tangent, pivots)
            lu_solve_into(tangent, pivots, current.residual, work, step)
            var factor = 1.0
            for _ in range(24):
                for i in range(points):
                    plus[i] = widths[i] - factor * step[i]
                var candidate = self.trial_state(plus, local)
                var new_norm = 0.0
                for value in candidate.residual:
                    new_norm += value * value
                if new_norm < norm:
                    current = candidate^
                    for i in range(points):
                        widths[i] = plus[i]
                    break
                factor *= 0.5
        return (widths^, current^)

    def to_global(self, local: List[Float64]) -> List[Float64]:
        var result = local.copy()
        for node in range(0, 6, 3):
            result[node] = self.cosine * local[node] - self.sine * local[node + 1]
            result[node + 1] = self.sine * local[node] + self.cosine * local[node + 1]
        return result^

    def evaluate(
        mut self, displacement: List[Float64], tangent: Bool, mut stiffness: List[Float64]
    ) -> List[Float64]:
        var local = displacement.copy()
        for node in range(0, 6, 3):
            local[node] = self.cosine * displacement[node] + self.sine * displacement[node + 1]
            local[node + 1] = -self.sine * displacement[node] + self.cosine * displacement[node + 1]
        var solved = self.solve(local, self.committed_width)
        self.trial_width = solved[0].copy()
        self.trial = solved[1].copy()
        self.local_displacement = local.copy()
        var virgin = True
        for value in local:
            virgin = virgin and value == 0.0
        for width in self.committed_width:
            virgin = virgin and width == 0.0
        if tangent and virgin:
            # At the undeformed origin the contact tangent uses the closed
            # branch for the first compression predictor.
            self.write_initial_tangent(stiffness)
        elif tangent:
            for j in range(6):
                var perturbation = 1.0e-7 / max(1.0, self.length)
                var varied = displacement.copy()
                varied[j] = perturbation
                for i in range(6):
                    if i != j:
                        varied[i] = 0.0
                var direction = varied.copy()
                for node in range(0, 6, 3):
                    direction[node] = self.cosine * varied[node] + self.sine * varied[node + 1]
                    direction[node + 1] = -self.sine * varied[node] + self.cosine * varied[node + 1]
                var plus = local.copy()
                var minus = local.copy()
                for i in range(6):
                    plus[i] += direction[i]
                    minus[i] -= direction[i]
                var positive = self.solve(plus, self.trial_width)
                var negative = self.solve(minus, self.trial_width)
                var fplus = self.to_global(positive[1].local_force)
                var fminus = self.to_global(negative[1].local_force)
                for i in range(6):
                    stiffness[i * 6 + j] = (fplus[i] - fminus[i]) / (2.0 * perturbation)
        return self.to_global(self.trial.local_force)

    def commit(mut self):
        if self.parameters.bilinear_period <= 0:
            self.committed_plastic = self.trial.plastic.copy()
        elif self.trial.min_strain < self.parameters.yield_stress / self.parameters.young:
            abort("RockingBC plastic contact history is unavailable")
        self.committed_width = self.trial_width.copy()
        self.committed = self.trial.copy()

    def record(self, response: String) -> List[Float64]:
        if response == "force":
            return self.to_global(self.committed.local_force)
        if response == "basicForce":
            return self.committed.basic_force.copy()
        if response == "localForce":
            return self.committed.local_force.copy()
        if response == "localDisplacements":
            return self.local_displacement.copy()
        if response == "sL":
            return [self.committed.slip * self.length]
        return []
