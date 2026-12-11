from std.math import abs, sqrt
from std.os import abort
from dense_linalg import lu_factorize_into, lu_solve_into
from elements.rocking_bc_influence import I_calc, J_calc
from elements.rocking_bc_distribution import (
    OPEN,
    ELASTIC,
    YIELD,
    RockingSample,
    RockingDistribution,
    RockingDistributionTrial,
    redistribute_rocking_interval,
)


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
    var relaxation: Float64
    var min_relaxation: Float64
    var tolerance_multiplier: Float64
    var normal_limit: Float64
    var tangent_limit: Float64
    var minimum_step: Float64
    var limit_errors: Bool


@fieldwise_init
struct RockingTrial(Copyable, Movable):
    var residual: List[Float64]
    var basic_force: List[Float64]
    var damping_force: List[Float64]
    var local_force: List[Float64]
    var slip: Float64
    var contact: List[RockingDistributionTrial]
    var residual_tangent: List[List[Float64]]
    var normal_gradient: List[Float64]
    var moment_gradient: List[Float64]
    var slip_normal_gradient: Float64
    var slip_moment_gradient: Float64
    var slip_local_gradient: List[Float64]


@fieldwise_init
struct RockingInterval(Copyable, Movable):
    var normal: Float64
    var moment: Float64
    var history: RockingDistributionTrial
    var normal_slope: RockingSlope
    var moment_slope: RockingSlope


comptime RockingSlope = SIMD[DType.float64, 2]


@fieldwise_init
struct RockingDifferential(ImplicitlyCopyable, Movable):
    var value: Float64
    var slope: RockingSlope

    def __add__(self, other: Self) -> Self:
        return Self(self.value + other.value, self.slope + other.slope)

    def __sub__(self, other: Self) -> Self:
        return Self(self.value - other.value, self.slope - other.slope)

    def __mul__(self, other: Self) -> Self:
        return Self(self.value * other.value, self.slope * other.value + other.slope * self.value)

    def __truediv__(self, other: Self) -> Self:
        var quotient = self.value / other.value
        return Self(quotient, (self.slope - other.slope * quotient) / other.value)

    def scale(self, factor: Float64) -> Self:
        return Self(self.value * factor, self.slope * factor)


@fieldwise_init
struct RockingStressPoint(ImplicitlyCopyable, Movable):
    var coordinate: RockingDifferential
    var offset: Float64
    var stress: RockingDifferential
    var limit: RockingDifferential

    def elastic_stress(self, cap: Float64) -> RockingDifferential:
        if self.stress.value > self.limit.value:
            return self.limit
        if self.stress.value > cap:
            return self.stress
        return RockingDifferential(cap, RockingSlope(0.0))


def _rocking_normalized_stress(
    stress: Float64, yield_strain: Float64, du: Float64, limit: Float64, slope: RockingSlope
) -> RockingDifferential:
    if stress >= limit:
        return RockingDifferential(stress - limit + limit * du, slope)
    if stress >= yield_strain:
        return RockingDifferential(stress * du, slope * du)
    return RockingDifferential(du * yield_strain + (stress - yield_strain), slope)


def _rocking_interval(
    history: RockingDistribution,
    left: Float64,
    right: Float64,
    yield_strain: Float64,
    damp_fraction: Float64,
) -> RockingInterval:
    comptime pi = 3.141592653589793
    ref offsets = history.offsets
    ref stresses = history.stresses
    var last_offset = len(offsets) - 1
    var last_stress = len(stresses) - 1
    var start = offsets[0].coordinate
    var width = offsets[last_offset].coordinate - start
    var du = width / pi
    var cap = yield_strain * du
    var left_limit = stresses[0].value * damp_fraction
    var right_limit = stresses[last_stress].value * damp_fraction
    var a = _rocking_normalized_stress(left, yield_strain, du, left_limit, RockingSlope(1.0, 0.0))
    var b = _rocking_normalized_stress(right, yield_strain, du, right_limit, RockingSlope(0.0, 1.0))
    var stress_gradient = (b - a).scale(1.0 / width)
    var offset_gradient = (offsets[last_offset].value - offsets[0].value) / width
    var points: List[RockingStressPoint] = []
    var previous = RockingStressPoint(
        RockingDifferential(start, RockingSlope(0.0)),
        offsets[0].value,
        a,
        RockingDifferential(left_limit * du, RockingSlope(0.0)),
    )
    points.append(previous)
    var i = 1
    var j = 1
    while i <= last_offset and j <= last_stress:
        var coordinate = min(offsets[i].coordinate, stresses[j].coordinate)
        var offset = offsets[i].value
        var limit = stresses[j].value
        if coordinate < offsets[i].coordinate:
            offset = offsets[i - 1].interpolate(offsets[i], coordinate)
        else:
            i += 1
        if coordinate < stresses[j].coordinate:
            limit = stresses[j - 1].interpolate(stresses[j], coordinate)
        else:
            j += 1
        var x = coordinate - start
        var offset_line = offsets[0].value + x * offset_gradient
        var stress = (
            a
            + stress_gradient.scale(x)
            + RockingDifferential(offset_line - offset, RockingSlope(0.0))
        )
        var stress_limit = RockingDifferential(limit * damp_fraction * du, RockingSlope(0.0))
        var cap_stress = RockingDifferential(cap, RockingSlope(0.0))
        var open_before = previous.stress - previous.limit
        var open_after = stress - stress_limit
        var yield_before = previous.stress - cap_stress
        var yield_after = stress - cap_stress
        var open_crossing = RockingDifferential(1.0, RockingSlope(0.0))
        var yield_crossing = open_crossing
        if (open_before.value < 0.0 < open_after.value) or (
            open_after.value < 0.0 < open_before.value
        ):
            open_crossing = open_before / (open_before - open_after)
        if (yield_before.value < 0.0 < yield_after.value) or (
            yield_after.value < 0.0 < yield_before.value
        ):
            yield_crossing = yield_before / (yield_before - yield_after)
        var open_first = open_crossing.value <= yield_crossing.value
        for side in [open_first, not open_first]:
            var fraction = open_crossing if side else yield_crossing
            if fraction.value < 1.0:
                var crossing = previous.coordinate + fraction.scale(
                    coordinate - previous.coordinate.value
                )
                if (
                    crossing.value > points[len(points) - 1].coordinate.value
                    and crossing.value < coordinate
                ):
                    var crossing_limit = previous.limit + fraction * (stress_limit - previous.limit)
                    points.append(
                        RockingStressPoint(
                            crossing,
                            previous.offset + fraction.value * (offset - previous.offset),
                            crossing_limit if side else cap_stress,
                            crossing_limit,
                        )
                    )
        previous = RockingStressPoint(
            RockingDifferential(coordinate, RockingSlope(0.0)), offset, stress, stress_limit
        )
        points.append(previous)
    var categories: List[Int] = []
    for j in range(1, len(points)):
        var midpoint = (points[j - 1].stress.value + points[j].stress.value) / 2.0
        var limit = (points[j - 1].limit.value + points[j].limit.value) / 2.0
        categories.append(OPEN if midpoint > limit else ELASTIC if midpoint > cap else YIELD)

    var next = RockingDistribution([], [])
    var opening: List[Float64] = []
    var segments: List[Int] = []
    var normal = RockingDifferential(0.0, RockingSlope(0.0))
    var moment = RockingDifferential(0.0, RockingSlope(0.0))
    var previous_position = points[0].coordinate
    var previous_stress = points[0].elastic_stress(cap).scale(1.0 / du)
    for j in range(len(points)):
        if 0 < j < len(points) - 1 and categories[j - 1] == YIELD and categories[j] == YIELD:
            continue
        ref point = points[j]
        var stress = point.elastic_stress(cap).scale(1.0 / du)
        var position = point.coordinate
        next.stresses.append(RockingSample(position.value, stress.value))
        next.offsets.append(
            RockingSample(position.value, point.offset + min(0.0, point.stress.value - cap))
        )
        opening.append(max(0.0, point.stress.value - point.limit.value))
        if j < len(categories):
            segments.append(categories[j])
        var interval = position - previous_position
        normal = normal + (interval * (previous_stress + stress)).scale(0.5)
        moment = moment + (
            interval
            * (
                previous_stress * (previous_position.scale(2.0) + position)
                + stress * (previous_position + position.scale(2.0))
            )
        ).scale(1.0 / 6.0)
        previous_position = position
        previous_stress = stress
    return RockingInterval(
        normal.value,
        moment.value,
        RockingDistributionTrial(next^, opening^, segments^),
        normal.slope,
        moment.slope,
    )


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
    var width_tangent: List[List[Float64]]
    var committed_width_tangent: List[List[Float64]]
    var trial_stiffness: List[Float64]
    var committed_stiffness: List[Float64]
    var use_committed_tangent: Bool
    var global_displacement: List[Float64]
    var committed_global_displacement: List[Float64]
    var committed_width: List[Float64]
    var trial: RockingTrial
    var committed: RockingTrial
    var committed_contact: List[RockingDistribution]
    var commits: Int
    var local_displacement: List[Float64]
    var committed_displacement: List[Float64]
    var dynamic: Bool
    var stiffness_damping: Float64
    var transient_commits: Int
    var trial_time: Float64
    var committed_time: Float64
    var failed: Bool
    var static_force: Float64
    var normal_ratio: Float64
    var tangent_ratio: Float64
    var max_normal_ratio: Float64
    var max_tangent_ratio: Float64
    var previous_step: Float64
    var first_trial: Bool

    def __init__(out self, parameters: RockingBCParameters, dx: Float64, dy: Float64):
        self.parameters = parameters.copy()
        self.dynamic = False
        self.stiffness_damping = 0.0
        self.transient_commits = 0
        self.trial_time = 0.0
        self.committed_time = 0.0
        self.failed = False
        self.static_force = 0.0
        self.normal_ratio = 0.0
        self.tangent_ratio = 0.0
        self.max_normal_ratio = 0.0
        self.max_tangent_ratio = 0.0
        self.previous_step = 0.0
        self.first_trial = True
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
        self.width_tangent = _rocking_rows(points, 6)
        self.committed_width_tangent = self.width_tangent.copy()
        self.trial_stiffness = List[Float64](length=36, fill=0.0)
        self.committed_stiffness = []
        self.use_committed_tangent = False
        self.global_displacement = List[Float64](length=6, fill=0.0)
        self.committed_global_displacement = self.global_displacement.copy()
        self.local_displacement = List[Float64](length=6, fill=0.0)
        self.committed_displacement = self.local_displacement.copy()
        self.commits = 0
        self.committed_contact = []
        for i in range(points - 1):
            var samples: List[RockingSample] = [
                RockingSample(self.positions[i], 0.0),
                RockingSample(self.positions[i + 1], 0.0),
            ]
            self.committed_contact.append(RockingDistribution(samples.copy(), samples^))
        self.trial = RockingTrial(
            List[Float64](length=points, fill=0.0),
            List[Float64](length=3, fill=0.0),
            List[Float64](length=3, fill=0.0),
            List[Float64](length=6, fill=0.0),
            0.0,
            [],
            [],
            [],
            [],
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

    def trial_state(
        self, widths: List[Float64], local: List[Float64], damping: Float64
    ) -> RockingTrial:
        var damp_fraction = 1.0 if damping < 0.0 else damping / (1.0 + damping)
        var segments = self.parameters.points - 1
        var axial = List[Float64](length=segments, fill=0.0)
        var bending = List[Float64](length=segments, fill=0.0)
        var normal = 0.0
        var moment = 0.0
        var yield_strain = self.parameters.yield_stress / self.parameters.young
        var contact: List[RockingDistributionTrial] = []
        var closed = False
        var axial_slopes = List[RockingSlope](length=segments, fill=RockingSlope(0.0))
        var moment_slopes = List[RockingSlope](length=segments, fill=RockingSlope(0.0))
        var normal_gradient = List[Float64](length=segments + 1, fill=0.0)
        var moment_gradient = List[Float64](length=segments + 1, fill=0.0)
        for i in range(segments):
            var left_width = widths[i]
            var right_width = widths[i + 1]
            var interval = _rocking_interval(
                self.committed_contact[i], left_width, right_width, yield_strain, damp_fraction
            )
            axial[i] = interval.normal
            bending[i] = interval.moment
            normal += interval.normal
            moment += interval.moment
            axial_slopes[i] = interval.normal_slope
            moment_slopes[i] = interval.moment_slope
            normal_gradient[i] += interval.normal_slope[0]
            normal_gradient[i + 1] += interval.normal_slope[1]
            moment_gradient[i] += interval.moment_slope[0]
            moment_gradient[i + 1] += interval.moment_slope[1]
            for category in interval.history.categories:
                closed = closed or category != OPEN
            var history = interval.history.copy()
            contact.append(history^)

        var rotation = (local[4] - local[1]) / self.length
        var slip = self.committed.slip
        var friction = self.parameters.friction
        var scale = self.half_depth * self.parameters.width * self.parameters.young
        var old_shear = -(self.committed.basic_force[1] + self.committed.basic_force[2]) / (
            scale * self.length
        )
        var total_normal = normal + (
            damping * (normal - self.committed.basic_force[0] / scale) if damping
            >= 0.0 else self.committed.damping_force[0] / scale
        )
        var slip_slope_n = 0.0
        var slip_slope_m = 0.0
        var slip_local_gradient = List[Float64](length=6, fill=0.0)
        if friction != 0.0 or not closed:
            var damp_scale = max(0.0, damping) + 1.0
            var normal_scale = 0.0 if total_normal > 0.0 else damp_scale
            total_normal = min(0.0, total_normal)
            var friction_lower = (local[5] + friction) / (1.0 - friction * local[5])
            var friction_upper = (local[5] - friction) / (1.0 + friction * local[5])
            var lower = total_normal * friction_lower
            var upper = total_normal * friction_upper
            var pa = self.k1 * (local[2] - rotation) - self.k2 * moment
            var mb = self.k1
            if damping >= 0.0:
                pa = (1.0 + damping) * pa - damping * old_shear
                mb *= 1.0 + damping
            else:
                pa -= (self.committed.damping_force[1] + self.committed.damping_force[2]) / (
                    scale * self.length
                )
            pa += rotation * total_normal
            var pb = total_normal - mb
            var force = pa + pb * slip
            if pb != 0.0 and (force < lower or force > upper):
                var limit = friction_lower if force < lower else friction_upper
                slip = (total_normal * limit - pa) / pb
                slip_slope_n = (limit - rotation - slip) * normal_scale / pb
                slip_slope_m = damp_scale * self.k2 / pb
                var rotation_slope = (damp_scale * self.k1 - total_normal) / (self.length * pb)
                slip_local_gradient[1] = -rotation_slope
                slip_local_gradient[2] = -damp_scale * self.k1 / pb
                slip_local_gradient[4] = rotation_slope
                var friction_denominator = (1.0 - friction * local[5]) if force < lower else (
                    1.0 + friction * local[5]
                )
                slip_local_gradient[5] = (
                    total_normal
                    * (1.0 + friction * friction)
                    / (friction_denominator * friction_denominator * pb)
                )
        rotation += slip
        var shear = self.k1 * (local[2] - rotation) - self.k2 * moment
        var extension = (
            local[3]
            - local[0]
            - slip * self.length * local[5]
            + self.length * rotation * rotation / 2.0
        )
        var residual = List[Float64](length=segments + 1, fill=0.0)
        var residual_tangent = _rocking_rows(segments + 1, segments + 1)
        for i in range(segments + 1):
            var y = self.positions[i]
            var j = min(i, segments - 1)
            ref history = self.committed_contact[j]
            ref stress = history.stresses[0 if i < segments else len(history.stresses) - 1]
            ref offset = history.offsets[0 if i < segments else len(history.offsets) - 1]
            var opening_limit = stress.value * damp_fraction
            var opening = max(0.0, widths[i] - opening_limit)
            var slip_slope = (
                y * (1.0 - self.f12 * self.k1)
                - self.length * (rotation - local[5]) / self.half_depth
            )
            var axial_slope = self.length / (2.0 * self.half_depth) + slip_slope * slip_slope_n
            var bending_slope = y * self.frr + slip_slope * slip_slope_m
            ref row = residual_tangent[i]
            for j in range(segments + 1):
                row[j] = axial_slope * normal_gradient[j] + bending_slope * moment_gradient[j]
            if widths[i] > opening_limit or widths[i] <= yield_strain:
                row[i] += 1.0
            residual[i] = (
                offset.value
                + min(0.0, widths[i] - yield_strain)
                + opening
                + self.length * normal / (2.0 * self.half_depth)
                + y * (self.frr * moment + self.f12 * self.k1 * (local[2] - rotation))
                - extension / self.half_depth
                - y * (local[5] - rotation)
            )
            for j in range(segments):
                residual[i] += self.normal_influence[i][j] * axial[j]
                residual[i] += self.moment_influence[i][j] * bending[j]
                var axial_coefficient = self.normal_influence[i][j]
                var moment_coefficient = self.moment_influence[i][j]
                row[j] += (
                    axial_coefficient * axial_slopes[j][0]
                    + moment_coefficient * moment_slopes[j][0]
                )
                row[j + 1] += (
                    axial_coefficient * axial_slopes[j][1]
                    + moment_coefficient * moment_slopes[j][1]
                )
        var basic: List[Float64] = [scale * normal, scale * self.half_depth * moment, 0.0]
        basic[2] = -basic[1] - scale * self.length * shear
        var damping_force = self.committed.damping_force.copy()
        if damping >= 0.0:
            for i in range(3):
                damping_force[i] = damping * (basic[i] - self.committed.basic_force[i])
        var n = basic[0] + damping_force[0]
        var m1 = basic[1] + damping_force[1]
        var m2 = basic[2] + damping_force[2]
        var v = -rotation * n + (m1 + m2) / self.length
        var force: List[Float64] = [
            -n,
            v,
            m2,
            n,
            -v,
            m1 - slip * self.length * (n - v * local[5]),
        ]
        return RockingTrial(
            residual^,
            basic^,
            damping_force^,
            force^,
            slip,
            contact^,
            residual_tangent^,
            normal_gradient^,
            moment_gradient^,
            slip_slope_n,
            slip_slope_m,
            slip_local_gradient^,
        )

    def solve(
        self, local: List[Float64], initial: List[Float64], damping: Float64, analytic: Bool
    ) -> Tuple[List[Float64], RockingTrial, Bool]:
        var points = self.parameters.points
        var widths = initial.copy()
        var current = self.trial_state(widths, local, damping)
        var pivots = List[Int](length=points, fill=0)
        var step = List[Float64](length=points, fill=0.0)
        var work: List[Float64] = []
        var plus = widths.copy()
        var relaxation = self.parameters.relaxation
        var tolerance = self.parameters.tolerance
        var tries = 0
        var retries = 0
        while True:
            var norm = 0.0
            for value in current.residual:
                norm += value * value
            if norm < tolerance * tolerance:
                return (widths^, current^, True)
            tries += 1
            if Float64(tries) >= Float64(self.parameters.iterations) / (
                relaxation * relaxation * relaxation
            ):
                if relaxation <= self.parameters.min_relaxation:
                    break
                retries += 1
                if retries > 1:
                    for i in range(points):
                        widths[i] = 0.0
                else:
                    widths = initial.copy()
                current = self.trial_state(widths, local, damping)
                relaxation = self.parameters.relaxation * 0.5 if retries <= 2 else relaxation * 0.5
                tolerance = (
                    self.parameters.tolerance if retries <= 2 else tolerance
                ) * self.parameters.tolerance_multiplier
                continue
            var tangent = current.residual_tangent.copy()
            if not analytic:
                # A centered slope can follow a different active set at a
                # contact corner. The same physical residual governs both solves.
                for j in range(points):
                    var perturbation = 1.0e-10 * max(1.0, abs(widths[j]))
                    plus[j] = widths[j] + perturbation
                    var positive = self.trial_state(plus, local, damping)
                    plus[j] = widths[j] - perturbation
                    var negative = self.trial_state(plus, local, damping)
                    plus[j] = widths[j]
                    for i in range(points):
                        tangent[i][j] = (positive.residual[i] - negative.residual[i]) / (
                            2.0 * perturbation
                        )
            lu_factorize_into(tangent, pivots)
            lu_solve_into(tangent, pivots, current.residual, work, step)
            var factor = relaxation
            for _ in range(24):
                for i in range(points):
                    plus[i] = widths[i] - factor * step[i]
                var candidate = self.trial_state(plus, local, damping)
                var new_norm = 0.0
                for value in candidate.residual:
                    new_norm += value * value
                if new_norm < norm:
                    current = candidate^
                    for i in range(points):
                        widths[i] = plus[i]
                    break
                factor *= 0.5
            for i in range(points):
                plus[i] = widths[i]
        return (widths^, current^, False)

    def to_global(self, local: List[Float64]) -> List[Float64]:
        var result = local.copy()
        for node in range(0, 6, 3):
            result[node] = self.cosine * local[node] - self.sine * local[node + 1]
            result[node + 1] = self.sine * local[node] + self.cosine * local[node + 1]
        return result^

    def evaluate(
        mut self,
        displacement: List[Float64],
        tangent: Bool,
        mut stiffness: List[Float64],
    ) -> List[Float64]:
        if self.use_committed_tangent and len(self.committed_stiffness):
            if tangent:
                stiffness = self.committed_stiffness.copy()
            return self.to_global(self.committed.local_force)
        var local = displacement.copy()
        for node in range(0, 6, 3):
            local[node] = self.cosine * displacement[node] + self.sine * displacement[node + 1]
            local[node + 1] = -self.sine * displacement[node] + self.cosine * displacement[node + 1]
        var damping = 0.0
        var dt = self.trial_time - self.committed_time
        if self.dynamic:
            if dt > 0.0:
                damping = self.stiffness_damping / dt
            elif dt == 0.0:
                damping = -1.0
            elif self.transient_commits > 0:
                self.failed = True
                return self.to_global(self.committed.local_force)
        var predicted = self.trial_width.copy()
        for i in range(len(predicted)):
            var increment = 0.0
            for j in range(6):
                increment += self.width_tangent[i][j] * (
                    displacement[j] - self.global_displacement[j]
                )
            predicted[i] += self.parameters.relaxation * increment
        var solved = self.solve(local, predicted, damping, True)
        if not solved[2]:
            solved = self.solve(local, self.committed_width, damping, False)
        self.trial_width = solved[0].copy()
        self.trial = solved[1].copy()
        self.local_displacement = local.copy()
        self.global_displacement = displacement.copy()
        self.failed = not solved[2]
        if self.dynamic and self.static_force > 0.0 and dt > 0.0:
            self.normal_ratio = (
                abs(self.trial.basic_force[0] - self.committed.basic_force[0]) / self.static_force
            )
            self.tangent_ratio = (
                abs(self.trial.local_force[0] - self.committed.local_force[0]) / self.static_force
            )
            if self.first_trial:
                self.max_normal_ratio = 0.0
                self.max_tangent_ratio = 0.0
                self.first_trial = False
            var moved = False
            for i in range(len(local)):
                moved = moved or local[i] != self.committed_displacement[i]
            if moved:
                self.max_normal_ratio = max(self.max_normal_ratio, self.normal_ratio)
                self.max_tangent_ratio = max(self.max_tangent_ratio, self.tangent_ratio)
            self.previous_step = dt
            self.failed = (
                self.failed
                or self.parameters.limit_errors
                and moved
                and dt > 1.01 * self.parameters.minimum_step
                and (
                    self.normal_ratio > self.parameters.normal_limit
                    or self.tangent_ratio > self.parameters.tangent_limit
                )
            )
        var virgin = True
        for value in local:
            virgin = virgin and value == 0.0
        for width in self.committed_width:
            virgin = virgin and width == 0.0
        if not self.failed:
            var local_stiffness = self.trial_stiffness.copy()
            self.write_tangent(local, damping, local_stiffness, not virgin)
            if virgin:
                # At the undeformed origin the contact tangent uses the closed
                # branch for the first compression predictor.
                self.write_initial_tangent(local_stiffness)
            if tangent:
                stiffness = local_stiffness.copy()
            self.trial_stiffness = local_stiffness^
        return self.to_global(self.trial.local_force)

    def write_tangent(
        mut self,
        local: List[Float64],
        damping: Float64,
        mut stiffness: List[Float64],
        assemble: Bool,
    ):
        # Eliminate the contact-width increments from the linearization of
        # the local compatibility equations before forming the global forces.
        var points = self.parameters.points
        var matrix = self.trial.residual_tangent.copy()
        var pivots = List[Int](length=points, fill=0)
        lu_factorize_into(matrix, pivots)
        var work: List[Float64] = []
        var rhs = List[Float64](length=points, fill=0.0)
        var width_slope = List[Float64](length=points, fill=0.0)
        var scale = self.half_depth * self.parameters.width * self.parameters.young
        var damping_scale = 1.0 + max(0.0, damping)
        var rotation = (local[4] - local[1]) / self.length + self.trial.slip
        var force_derivative = List[Float64](length=6, fill=0.0)
        for column in range(6):
            var direction = List[Float64](length=6, fill=0.0)
            var local_start = column - column % 3
            if column % 3 == 0:
                direction[local_start] = self.cosine
                direction[local_start + 1] = -self.sine
            elif column % 3 == 1:
                direction[local_start] = self.sine
                direction[local_start + 1] = self.cosine
            else:
                direction[column] = 1.0
            var ds = 0.0
            for j in range(6):
                ds += self.trial.slip_local_gradient[j] * direction[j]
            var dr = (direction[4] - direction[1]) / self.length + ds
            var extension = (
                direction[3]
                - direction[0]
                - self.length * (ds * local[5] + self.trial.slip * direction[5])
                + self.length * rotation * dr
            )
            for j in range(points):
                var y = self.positions[j]
                rhs[j] = extension / self.half_depth + y * (
                    direction[5] - dr - self.f12 * self.k1 * (direction[2] - dr)
                )
            lu_solve_into(matrix, pivots, rhs, work, width_slope)
            for j in range(points):
                self.width_tangent[j][column] = width_slope[j]
            if not assemble:
                continue
            var d_normal = 0.0
            var d_moment = 0.0
            for j in range(points):
                d_normal += self.trial.normal_gradient[j] * width_slope[j]
                d_moment += self.trial.moment_gradient[j] * width_slope[j]
            var slip_correction = (
                self.trial.slip_normal_gradient * d_normal
                + self.trial.slip_moment_gradient * d_moment
            )
            ds += slip_correction
            dr += slip_correction
            var d_shear = self.k1 * (direction[2] - dr) - self.k2 * d_moment
            var dn = scale * damping_scale * d_normal
            var dm1 = scale * damping_scale * self.half_depth * d_moment
            var dm2 = -dm1 - scale * damping_scale * self.length * d_shear
            var n = self.trial.local_force[3]
            var v = self.trial.local_force[1]
            var dv = -dr * n - rotation * dn + (dm1 + dm2) / self.length
            force_derivative[0] = -dn
            force_derivative[1] = dv
            force_derivative[2] = dm2
            force_derivative[3] = dn
            force_derivative[4] = -dv
            force_derivative[5] = dm1 - self.length * (
                ds * (n - v * local[5]) + self.trial.slip * (dn - dv * local[5] - v * direction[5])
            )
            var global_force = self.to_global(force_derivative)
            for row in range(6):
                stiffness[row * 6 + column] = global_force[row]

    def commit(mut self):
        self.commits += 1
        var period = self.parameters.bilinear_period
        var redistribute = period > 0 and self.commits % period == 0
        var yield_strain = self.parameters.yield_stress / self.parameters.young
        for i in range(len(self.trial.contact)):
            ref trial = self.trial.contact[i]
            self.committed_contact[i] = redistribute_rocking_interval(
                trial, yield_strain
            ) if redistribute else trial.values.copy()
        self.committed_width = self.trial_width.copy()
        self.committed_width_tangent = self.width_tangent.copy()
        self.committed_stiffness = self.trial_stiffness.copy()
        self.committed_global_displacement = self.global_displacement.copy()
        self.committed_displacement = self.local_displacement.copy()
        self.committed = self.trial.copy()
        self.committed_time = self.trial_time
        if self.dynamic:
            self.transient_commits += 1
        else:
            self.static_force = abs(self.trial.local_force[3])
        self.first_trial = True

    def revert(mut self):
        self.trial_width = self.committed_width.copy()
        self.width_tangent = self.committed_width_tangent.copy()
        if len(self.committed_stiffness):
            self.trial_stiffness = self.committed_stiffness.copy()
        self.global_displacement = self.committed_global_displacement.copy()
        self.trial = self.committed.copy()
        self.local_displacement = self.committed_displacement.copy()
        self.trial_time = self.committed_time
        self.failed = False
        self.first_trial = True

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
        if response == "rockingDistributionResult":
            return [0.0]
        if response.startswith("rockingDistribution "):
            var use_stress = response in ["rockingDistribution S", "rockingDistribution Ys"]
            var coordinates = response in ["rockingDistribution Ys", "rockingDistribution Yup"]
            var scale = 1.0 if response == "rockingDistribution S" else self.half_depth
            var result: List[Float64] = []
            for i in range(len(self.committed_contact)):
                ref contact = self.committed_contact[i]
                var points = contact.stresses.copy() if use_stress else contact.offsets.copy()
                var count = len(points) - Int(i + 1 < len(self.committed_contact))
                for j in range(count):
                    ref point = points[j]
                    result.append(scale * (point.coordinate if coordinates else point.value))
            return result^
        if response == "forceratioN":
            return [self.normal_ratio]
        if response == "forceratioT":
            return [self.tangent_ratio]
        if response == "forceratioNmax":
            return [self.max_normal_ratio]
        if response == "forceratioTmax":
            return [self.max_tangent_ratio]
        if response == "Dtmax":
            var factor = self.previous_step / self.parameters.minimum_step
            var normal = (
                -1.0 if self.parameters.normal_limit == 0.0
                or self.normal_ratio
                < 1.0e-12 else (factor * self.parameters.normal_limit / self.normal_ratio)
            )
            var tangent = (
                -1.0 if self.parameters.tangent_limit == 0.0
                or self.tangent_ratio
                < 1.0e-12 else (factor * self.parameters.tangent_limit / self.tangent_ratio)
            )
            var step = max(normal, tangent) if min(normal, tangent) < 0.0 else min(normal, tangent)
            return [0.0 if step < 1.0e-5 else -1.0 if step > 1000.0 else step]
        return []
