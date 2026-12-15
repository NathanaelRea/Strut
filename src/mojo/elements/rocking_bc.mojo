from solver.rocking_numeric import has_rocking_lapack, solve_condensed_lapack
from dense_linalg import lu_factorize_into, lu_solve_into
from std.math import abs, sqrt
from std.os import abort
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
struct RockingLinearWork(Copyable, Movable):
    var lapack_matrix: List[Float64]
    var lapack_pivots: List[Int32]
    var factor: List[List[Float64]]
    var pivots: List[Int]
    var work: List[Float64]
    var result: List[Float64]
    var rhs: List[Float64]


def _solve_dgesv_many(
    matrix: List[List[Float64]],
    mut right: List[Float64],
    cols: Int32,
    mut scratch: RockingLinearWork,
):
    if has_rocking_lapack():
        try:
            solve_condensed_lapack(
                matrix, cols, right, scratch.lapack_matrix, scratch.lapack_pivots
            )
            return
        except:
            pass
    var n = len(matrix)
    if len(scratch.factor) != n:
        scratch.factor = _rocking_rows(n, n)
        scratch.rhs.resize(n, 0.0)
    for i in range(n):
        for j in range(n):
            scratch.factor[i][j] = matrix[i][j]
    lu_factorize_into(scratch.factor, scratch.pivots)
    for j in range(Int(cols)):
        for i in range(n):
            scratch.rhs[i] = right[j * n + i]
        lu_solve_into(scratch.factor, scratch.pivots, scratch.rhs, scratch.work, scratch.result)
        for i in range(n):
            right[j * n + i] = scratch.result[i]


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
    var raw_force: List[Float64]
    var raw_damping_force: List[Float64]
    var local_force: List[Float64]
    var slip: Float64
    var contact: List[RockingDistributionTrial]
    var residual_tangent: List[List[Float64]]
    var normal_gradient: List[Float64]
    var moment_gradient: List[Float64]
    var slip_width_gradient: List[Float64]
    var slip_local_gradient: List[Float64]
    var sliding_mode: Int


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
        return RockingDifferential(limit * du + (stress - limit), slope)
    if stress >= yield_strain:
        return RockingDifferential(stress * du, slope * du)
    return RockingDifferential(du * yield_strain + (stress - yield_strain), slope)


def crosses_limit(a: Float64, b: Float64, first: Float64, second: Float64) -> Bool:
    return (a < first and b > second) or (a > first and b < second)


def stress_crossing(
    a: RockingStressPoint, b: RockingStressPoint, cap: Float64, opening: Bool
) -> RockingStressPoint:
    var interval = b.coordinate.value - a.coordinate.value
    var difference = b.stress.value - a.stress.value
    var denom = difference
    var head = a.stress.value - cap
    if opening:
        denom = b.stress.value - b.limit.value - a.stress.value + a.limit.value
        head = a.stress.value - a.limit.value
    var coordinate = a.coordinate.value - interval * head / denom
    var tail = b.stress.slope - a.stress.slope
    var slope = (
        -interval * a.stress.slope / denom
        + (interval * head / (denom * denom))
        * tail if opening else -interval
        * a.stress.slope
        / denom
        + (interval * head / denom / denom) * tail
    )
    var fraction = (coordinate - a.coordinate.value) / interval
    var offset = a.offset + fraction * (b.offset - a.offset)
    var limit_difference = b.limit.value - a.limit.value
    var limit = RockingDifferential(
        a.limit.value + fraction * limit_difference,
        slope / interval * limit_difference,
    )
    var stress = RockingDifferential(
        a.stress.value - head / denom * difference,
        a.stress.slope + slope / interval * difference + fraction * tail,
    ) if opening else RockingDifferential(cap, RockingSlope(0.0))
    return RockingStressPoint(RockingDifferential(coordinate, slope), offset, stress, limit)


def _rocking_interval(
    history: RockingDistribution,
    left: Float64,
    right: Float64,
    yield_strain: Float64,
    damp_fraction: Float64,
    mut points: List[RockingStressPoint],
    mut categories: List[Int],
    mut trial: RockingDistributionTrial,
) -> Tuple[Float64, Float64, RockingSlope, RockingSlope]:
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
    var stress_gradient = RockingDifferential(
        (b.value - a.value) / width, b.slope / width - a.slope / width
    )
    var offset_gradient = (offsets[last_offset].value - offsets[0].value) / width
    points.clear()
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
        var next = RockingStressPoint(
            RockingDifferential(coordinate, RockingSlope(0.0)), offset, stress, stress_limit
        )
        var has_open = crosses_limit(
            previous.stress.value, stress.value, previous.limit.value, stress_limit.value
        )
        var has_yield = crosses_limit(previous.stress.value, stress.value, cap, cap)
        if has_open and has_yield:
            var open_at = stress_crossing(previous, next, cap, True)
            var yield_at = stress_crossing(previous, next, cap, False)
            if open_at.coordinate.value <= yield_at.coordinate.value:
                points.append(open_at)
                points.append(yield_at)
            else:
                points.append(yield_at)
                points.append(open_at)
        elif has_open:
            points.append(stress_crossing(previous, next, cap, True))
        elif has_yield:
            points.append(stress_crossing(previous, next, cap, False))
        previous = next
        points.append(previous)
    categories.clear()
    for j in range(1, len(points)):
        var midpoint = (points[j - 1].stress.value + points[j].stress.value) / 2.0
        var limit = (points[j - 1].limit.value + points[j].limit.value) / 2.0
        categories.append(OPEN if midpoint > limit else ELASTIC if midpoint > cap else YIELD)

    ref next = trial.values
    ref opening = trial.opening
    ref segments = trial.categories
    next.stresses.clear()
    next.offsets.clear()
    opening.clear()
    segments.clear()
    var normal = RockingDifferential(0.0, RockingSlope(0.0))
    var moment = RockingDifferential(0.0, RockingSlope(0.0))
    var previous_position = points[0].coordinate
    var previous_stress = RockingDifferential(0.0, RockingSlope(0.0))
    for j in range(len(points)):
        if 0 < j < len(points) - 1 and categories[j - 1] == YIELD and categories[j] == YIELD:
            continue
        ref point = points[j]
        var clipped = point.elastic_stress(cap)
        var stress = RockingDifferential(
            yield_strain, RockingSlope(0.0)
        ) if point.stress.value <= point.limit.value and point.stress.value <= cap else RockingDifferential(
            clipped.value / du, clipped.slope / du
        )
        var position = point.coordinate
        next.stresses.append(RockingSample(position.value, stress.value))
        next.offsets.append(
            RockingSample(
                position.value,
                (
                    point.offset + point.stress.value - cap if point.stress.value
                    <= point.limit.value
                    and point.stress.value <= cap else point.offset
                ),
            )
        )
        opening.append(max(0.0, point.stress.value - point.limit.value))
        if j < len(categories):
            segments.append(categories[j])
        if j != 0:
            var y1 = previous_position.value
            var y2 = position.value
            var s1 = previous_stress.value
            var s2 = stress.value
            normal.value += (y2 - y1) * (s1 + s2) / 2.0
            moment.value += (y2 - y1) * (2.0 * s1 * y1 + s1 * y2 + s2 * y1 + 2.0 * s2 * y2) / 6.0
            normal.slope += (
                (-s1 / 2.0 - s2 / 2.0) * previous_position.slope
                + (s1 / 2.0 + s2 / 2.0) * position.slope
                + (y2 / 2.0 - y1 / 2.0) * previous_stress.slope
                + (y2 / 2.0 - y1 / 2.0) * stress.slope
            )
            moment.slope += (
                (
                    -(s1 * y1) / 3.0
                    - (s1 * y2) / 6.0
                    - (s2 * y1) / 6.0
                    - (s2 * y2) / 3.0
                    - ((2.0 * s1 + s2) * (y1 - y2)) / 6.0
                )
                * previous_position.slope
                + (
                    (s1 * y1) / 3.0
                    + (s1 * y2) / 6.0
                    + (s2 * y1) / 6.0
                    + (s2 * y2) / 3.0
                    - ((s1 + 2.0 * s2) * (y1 - y2)) / 6.0
                )
                * position.slope
                + (-((y1 - y2) * (2.0 * y1 + y2)) / 6.0) * previous_stress.slope
                + (-((y1 - y2) * (y1 + 2.0 * y2)) / 6.0) * stress.slope
            )
        previous_position = position
        previous_stress = stress
    return (normal.value, moment.value, normal.slope, moment.slope)


def _copy_values(source: List[Float64], mut destination: List[Float64]):
    destination.resize(len(source), 0.0)
    for i in range(len(source)):
        destination[i] = source[i]


def _copy_samples(source: List[RockingSample], mut destination: List[RockingSample]):
    destination.resize(len(source), RockingSample(0.0, 0.0))
    for i in range(len(source)):
        destination[i] = source[i].copy()


def _rocking_rows(rows: Int, columns: Int) -> List[List[Float64]]:
    var values: List[List[Float64]] = []
    for _ in range(rows):
        values.append(List[Float64](length=columns, fill=0.0))
    return values^


def _rocking_trial(points: Int) -> RockingTrial:
    if points == 0:
        return RockingTrial([], [], [], [], [], 0.0, [], [], [], [], [], [], 0)
    var contact = List[RockingDistributionTrial](capacity=points - 1)
    for _ in range(points - 1):
        contact.append(RockingDistributionTrial(RockingDistribution([], []), [], []))
    return RockingTrial(
        List[Float64](length=points, fill=0.0),
        List[Float64](length=3, fill=0.0),
        List[Float64](length=3, fill=0.0),
        List[Float64](length=3, fill=0.0),
        List[Float64](length=6, fill=0.0),
        0.0,
        contact^,
        _rocking_rows(points, points),
        List[Float64](length=points, fill=0.0),
        List[Float64](length=points, fill=0.0),
        List[Float64](length=points, fill=0.0),
        List[Float64](length=6, fill=0.0),
        0,
    )


struct RockingTrialScratch(Copyable, Movable):
    var axial: List[Float64]
    var bending: List[Float64]
    var axial_slopes: List[RockingSlope]
    var moment_slopes: List[RockingSlope]
    var points: List[RockingStressPoint]
    var categories: List[Int]

    def __init__(out self):
        self.axial = []
        self.bending = []
        self.axial_slopes = []
        self.moment_slopes = []
        self.points = []
        self.categories = []

    def __init__(out self, segments: Int):
        self.axial = List[Float64](length=segments, fill=0.0)
        self.bending = List[Float64](length=segments, fill=0.0)
        self.axial_slopes = List[RockingSlope](length=segments, fill=RockingSlope(0.0))
        self.moment_slopes = List[RockingSlope](length=segments, fill=RockingSlope(0.0))
        self.points = []
        self.categories = []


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
    var trial_is_committed: Bool
    var trial_scratch: RockingTrialScratch
    var linear_work: RockingLinearWork
    var width_rhs: List[Float64]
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
    var restored_commit: Bool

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
        self.restored_commit = False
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
            if i < (points + 1) // 2:
                self.positions[i] = -1.0 + 2.0 * Float64(i) / Float64(points - 1)
            else:
                self.positions[i] = 1.0 - 2.0 * Float64(points - i - 1) / Float64(points - 1)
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
                var integral = (right * right_i - right_j) - (left * left_i - left_j) - step * base
                self.normal_influence[i][j] = (
                    6.0 * (right + left) / step / step / step * integral
                    - 2.0 * (2.0 * right + left) / step / step * left_u
                    - 2.0 * (right + 2.0 * left) / step / step * right_u
                )
                self.moment_influence[i][
                    j
                ] = -12.0 / step / step / step * integral + 6.0 / step / step * (left_u + right_u)
                left_i = right_i
                left_j = right_j
        var shear_flexibility = 1.2 * (1.0 + parameters.poisson)
        var fr11 = 0.75 * self.length / self.half_depth
        var fr12 = (
            self.length * self.length / 4.0 / self.half_depth / self.half_depth - shear_flexibility
        )
        var fr21 = -0.75 * self.length / self.half_depth
        var fr22 = (
            -self.length * self.length / 2.0 / self.half_depth / self.half_depth - shear_flexibility
        )
        self.k1 = 1.0 / fr22
        self.k2 = fr21 / fr22
        self.f12 = fr12 / fr22
        self.frr = fr11 - fr12 * fr21 / fr22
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
        self.trial = _rocking_trial(points)
        self.committed = _rocking_trial(0)
        self.committed.basic_force.resize(3, 0.0)
        self.committed.raw_force.resize(3, 0.0)
        self.committed.raw_damping_force.resize(3, 0.0)
        self.committed.local_force.resize(6, 0.0)
        self.trial_is_committed = True
        self.trial_scratch = RockingTrialScratch(points - 1)
        self.linear_work = RockingLinearWork([], [], [], [], [], [], [])
        self.width_rhs = List[Float64](length=6 * points, fill=0.0)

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
        self,
        widths: List[Float64],
        local: List[Float64],
        damping: Float64,
        fixed_sliding_mode: Int,
        mut trial: RockingTrial,
        mut scratch: RockingTrialScratch,
    ):
        var damp_fraction = 1.0 if damping < 0.0 else damping / (1.0 + damping)
        var segments = self.parameters.points - 1
        ref axial = scratch.axial
        ref bending = scratch.bending
        ref axial_slopes = scratch.axial_slopes
        ref moment_slopes = scratch.moment_slopes
        var normal = 0.0
        var moment = 0.0
        var yield_strain = self.parameters.yield_stress / self.parameters.young
        var closed = False
        ref normal_gradient = trial.normal_gradient
        ref moment_gradient = trial.moment_gradient
        for i in range(segments + 1):
            normal_gradient[i] = 0.0
            moment_gradient[i] = 0.0
        for i in range(segments):
            ref history = trial.contact[i]
            var interval = _rocking_interval(
                self.committed_contact[i],
                widths[i],
                widths[i + 1],
                yield_strain,
                damp_fraction,
                scratch.points,
                scratch.categories,
                history,
            )
            axial[i] = interval[0]
            bending[i] = interval[1]
            normal += interval[0]
            moment += interval[1]
            axial_slopes[i] = interval[2]
            moment_slopes[i] = interval[3]
            normal_gradient[i] += interval[2][0]
            normal_gradient[i + 1] += interval[2][1]
            moment_gradient[i] += interval[3][0]
            moment_gradient[i + 1] += interval[3][1]
            for category in history.categories:
                closed = closed or category != OPEN

        var rotation = (local[4] - local[1]) / self.length
        var slip = self.committed.slip
        var friction = self.parameters.friction
        var scale = self.half_depth * self.parameters.width * self.parameters.young
        var old_shear = self.committed.raw_force[2]
        var total_normal = (1.0 + damping) * normal - damping * self.committed.raw_force[
            0
        ] if damping >= 0.0 else normal + self.committed.raw_damping_force[0]
        ref slip_width_gradient = trial.slip_width_gradient
        ref slip_local_gradient = trial.slip_local_gradient
        for i in range(segments + 1):
            slip_width_gradient[i] = 0.0
        for i in range(6):
            slip_local_gradient[i] = 0.0
        var sliding_mode = 0
        if friction != 0.0 or not closed or fixed_sliding_mode > 0:
            var damp_scale = max(0.0, damping) + 1.0
            var normal_scale = 0.0 if total_normal > 0.0 else damp_scale
            total_normal = min(0.0, total_normal)
            var lower_factor = local[5] + friction
            var upper_factor = local[5] - friction
            var lower_divisor = 1.0 - friction * local[5]
            var upper_divisor = 1.0 + friction * local[5]
            var lower = total_normal * lower_factor / lower_divisor if friction != 0.0 else 0.0
            var upper = total_normal * upper_factor / upper_divisor if friction != 0.0 else 0.0
            var pa = self.k1 * (local[2] - rotation) - self.k2 * moment
            var mb = self.k1
            if damping >= 0.0:
                pa = (1.0 + damping) * pa - damping * old_shear
                mb *= 1.0 + damping
            else:
                pa += self.committed.raw_damping_force[2]
            pa += rotation * total_normal
            var pb = total_normal - mb
            var force = pa + pb * slip
            if pb != 0.0 and (friction != 0.0 or not closed):
                sliding_mode = 1 if force < lower else (2 if force > upper else 0)
            var active_mode = sliding_mode if fixed_sliding_mode < 0 else fixed_sliding_mode
            if pb != 0.0 and active_mode > 0:
                var limit = lower if active_mode == 1 else upper
                var factor = lower_factor if active_mode == 1 else upper_factor
                var divisor = lower_divisor if active_mode == 1 else upper_divisor
                slip = (limit - pa) / pb
                for j in range(segments + 1):
                    var dn = normal_scale * normal_gradient[j]
                    var dpa = damp_scale * (-self.k2 * moment_gradient[j]) + rotation * dn
                    var dlimit = dn * factor / divisor if friction != 0.0 else 0.0
                    slip_width_gradient[j] = (dlimit - dpa) / pb - (limit - pa) / pb / pb * dn
                var inv_length = 1.0 / self.length
                for j in range(6):
                    var dr = inv_length * (Float64(j == 4) - Float64(j == 1))
                    var dpa = damp_scale * self.k1 * (Float64(j == 2) - dr) + dr * total_normal
                    var dlimit = 0.0
                    if j == 5 and friction != 0.0:
                        var sign = 1.0 if active_mode == 1 else -1.0
                        dlimit = total_normal / divisor + sign * (
                            total_normal * factor / divisor / divisor * friction
                        )
                    slip_local_gradient[j] = (dlimit - dpa) / pb
        var shifted_4 = local[4] + slip * self.length
        var shifted_3 = local[3] - slip * self.length * local[5]
        var rotation_delta = (shifted_4 - local[1]) / self.length
        var shear = self.k1 * (local[2] - rotation - slip) - self.k2 * moment
        var half_rotation = 0.5 * (shifted_4 - local[1]) / self.length
        var extension = -local[0] - half_rotation * local[1] + shifted_3 + half_rotation * shifted_4
        var inverse_length = 1.0 / self.length
        var target_rotation = inverse_length * local[1] - inverse_length * shifted_4 + local[5]
        var other_rotation = inverse_length * local[1] + local[2] - inverse_length * shifted_4
        var inverse_depth = 1.0 / self.half_depth
        var axial_rotation = self.length / 2.0
        var torsion = self.f12
        var axial_rotation_residual = axial_rotation * normal
        var bend_rotation_residual = self.frr * moment + torsion * other_rotation
        ref residual = trial.residual
        ref residual_tangent = trial.residual_tangent
        for i in range(segments + 1):
            var y = self.positions[i]
            var j = min(i, segments - 1)
            ref history = self.committed_contact[j]
            ref stress = history.stresses[0 if i < segments else len(history.stresses) - 1]
            ref offset = history.offsets[0 if i < segments else len(history.offsets) - 1]
            var opening_limit = stress.value * damp_fraction
            var opening = (
                widths[i] - opening_limit if widths[i]
                > opening_limit else widths[i] - yield_strain if widths[i]
                <= yield_strain else 0.0
            )
            var uel_n = 0.0
            var uel_m = 0.0
            for j in range(segments):
                uel_n += self.normal_influence[i][j] * axial[j]
                uel_m += self.moment_influence[i][j] * bending[j]
            var urf = inverse_depth * axial_rotation_residual + y * bend_rotation_residual
            var target = inverse_depth * extension + y * target_rotation
            residual[i] = uel_n + uel_m + opening + offset.value + urf - target
            ref row = residual_tangent[i]
            for j in range(segments + 1):
                var d_uel_n = 0.0
                var d_uel_m = 0.0
                if j != 0:
                    d_uel_n += self.normal_influence[i][j - 1] * axial_slopes[j - 1][1]
                    d_uel_m += self.moment_influence[i][j - 1] * moment_slopes[j - 1][1]
                if j < segments:
                    d_uel_n += self.normal_influence[i][j] * axial_slopes[j][0]
                    d_uel_m += self.moment_influence[i][j] * moment_slopes[j][0]
                var d_slip = slip_width_gradient[j]
                var d_ues3 = -d_slip * self.length * local[5]
                var d_ues4 = d_slip * self.length
                var d_un0 = d_ues3 + rotation_delta * d_ues4
                var d_un1 = -inverse_length * d_ues4
                var d_un2 = -inverse_length * d_ues4
                var d_urf = inverse_depth * (axial_rotation * normal_gradient[j]) + y * (
                    self.frr * moment_gradient[j] + torsion * d_un2
                )
                var d_target = inverse_depth * d_un0 + y * d_un1
                var d_opening = (
                    1.0 if j == i
                    and (widths[i] > opening_limit or widths[i] <= yield_strain) else 0.0
                )
                row[j] = d_uel_n + d_uel_m + d_opening + d_urf - d_target
        trial.basic_force[0] = scale * normal
        trial.basic_force[1] = (
            self.half_depth * self.parameters.width * self.half_depth * self.parameters.young
        ) * moment
        trial.basic_force[2] = (
            -self.half_depth * self.parameters.width * self.half_depth * self.parameters.young
        ) * moment + (
            -self.half_depth * self.parameters.width * self.length * self.parameters.young
        ) * shear
        trial.raw_force[0] = normal
        trial.raw_force[1] = moment
        trial.raw_force[2] = shear
        ref raw_damping = trial.raw_damping_force
        for i in range(3):
            raw_damping[i] = (
                damping * (trial.raw_force[i] - self.committed.raw_force[i]) if damping
                >= 0.0 else self.committed.raw_damping_force[i]
            )
        var n = scale * (normal + raw_damping[0])
        var moment_scale = (
            self.half_depth * self.parameters.width * self.half_depth * self.parameters.young
        )
        var shear_scale = (
            -self.half_depth * self.parameters.width * self.length * self.parameters.young
        )
        var m1 = moment_scale * (moment + raw_damping[1])
        var m2 = -moment_scale * (moment + raw_damping[1]) + shear_scale * (shear + raw_damping[2])
        var v = -rotation_delta * n + inverse_length * m1 + inverse_length * m2
        var v2 = rotation_delta * n - inverse_length * m1 - inverse_length * m2
        trial.local_force[0] = -n
        trial.local_force[1] = v
        trial.local_force[2] = m2
        trial.local_force[3] = n
        trial.local_force[4] = v2
        trial.local_force[5] = (m1 - n * slip * self.length) - v2 * slip * self.length * local[5]
        trial.slip = slip
        trial.sliding_mode = sliding_mode

    def solve(
        self,
        local: List[Float64],
        initial: List[Float64],
        damping: Float64,
        analytic: Bool,
        fixed_sliding_mode: Int,
        mut widths: List[Float64],
        mut current: RockingTrial,
        mut scratch: RockingTrialScratch,
        mut linear_work: RockingLinearWork,
    ) -> Bool:
        var points = self.parameters.points
        for i in range(points):
            widths[i] = initial[i]
        self.trial_state(widths, local, damping, fixed_sliding_mode, current, scratch)
        var plus = [] if analytic else widths.copy()
        var probe = _rocking_trial(0) if analytic else _rocking_trial(points)
        var tangent = _rocking_rows(0, 0) if analytic else _rocking_rows(points, points)
        var step = List[Float64](length=points, fill=0.0)
        var relaxation = self.parameters.relaxation
        var tolerance = self.parameters.tolerance
        var tries = 0
        var retries = 0
        while True:
            var norm = 0.0
            for value in current.residual:
                norm += value * value
            if sqrt(norm) < tolerance:
                return True
            tries += 1
            if Float64(tries) >= Float64(self.parameters.iterations) / (
                relaxation * relaxation * relaxation
            ):
                if relaxation <= self.parameters.min_relaxation:
                    break
                retries += 1
                for i in range(points):
                    widths[i] = 0.0 if retries > 1 else initial[i]
                self.trial_state(widths, local, damping, fixed_sliding_mode, current, scratch)
                relaxation = self.parameters.relaxation * 0.5 if retries <= 2 else relaxation * 0.5
                tolerance = (
                    self.parameters.tolerance if retries <= 2 else tolerance
                ) * self.parameters.tolerance_multiplier
                continue
            if not analytic:
                # A centered slope can follow a different active set at a
                # contact corner. The same physical residual governs both solves.
                for j in range(points):
                    var perturbation = 1.0e-10 * max(1.0, abs(widths[j]))
                    plus[j] = widths[j] + perturbation
                    self.trial_state(plus, local, damping, fixed_sliding_mode, probe, scratch)
                    for i in range(points):
                        tangent[i][j] = probe.residual[i]
                    plus[j] = widths[j] - perturbation
                    self.trial_state(plus, local, damping, fixed_sliding_mode, probe, scratch)
                    plus[j] = widths[j]
                    for i in range(points):
                        tangent[i][j] = (tangent[i][j] - probe.residual[i]) / (2.0 * perturbation)
            for i in range(points):
                step[i] = -current.residual[i]
            if analytic:
                _solve_dgesv_many(current.residual_tangent, step, 1, linear_work)
                for i in range(points):
                    widths[i] += relaxation * step[i]
                self.trial_state(widths, local, damping, fixed_sliding_mode, current, scratch)
                continue
            _solve_dgesv_many(tangent, step, 1, linear_work)
            var factor = relaxation
            for _ in range(24):
                for i in range(points):
                    plus[i] = widths[i] + factor * step[i]
                self.trial_state(plus, local, damping, fixed_sliding_mode, probe, scratch)
                var new_norm = 0.0
                for value in probe.residual:
                    new_norm += value * value
                if new_norm < norm:
                    swap(current, probe)
                    for i in range(points):
                        widths[i] = plus[i]
                    break
                factor *= 0.5
            for i in range(points):
                plus[i] = widths[i]
        return False

    def to_global(self, local: List[Float64]) -> List[Float64]:
        var result = local.copy()
        for node in range(0, 6, 3):
            result[node] = self.cosine * local[node] - self.sine * local[node + 1]
            result[node + 1] = self.sine * local[node] + self.cosine * local[node + 1]
        return result^

    def trial_global_force(self) -> List[Float64]:
        if self.trial_is_committed:
            return self.to_global(self.committed.local_force)
        return self.to_global(self.trial.local_force)

    def evaluate(
        mut self,
        displacement: List[Float64],
        tangent: Bool,
        mut stiffness: List[Float64],
    ) -> List[Float64]:
        # OpenSees skips the element update when the domain restores the committed
        # displacement after a failure. Probing that restored state must not change
        # the width predictor used when the step is retried.
        var reuse_committed = self.use_committed_tangent
        if self.dynamic and self.restored_commit and self.trial_time == self.committed_time:
            var matches_commit = len(displacement) == len(self.committed_global_displacement)
            for i in range(len(displacement)):
                matches_commit = (
                    matches_commit and displacement[i] == self.committed_global_displacement[i]
                )
            reuse_committed = reuse_committed or matches_commit
        if reuse_committed and len(self.committed_stiffness):
            if tangent:
                stiffness = self.committed_stiffness.copy()
            return self.to_global(self.committed.local_force)
        self.restored_commit = False
        var local = displacement.copy()
        for node in range(0, 6, 3):
            local[node] = self.cosine * displacement[node] + self.sine * displacement[node + 1]
            local[node + 1] = self.cosine * displacement[node + 1] - self.sine * displacement[node]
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
                increment += self.width_tangent[i][j] * (local[j] - self.local_displacement[j])
            predicted[i] += self.parameters.relaxation * increment
        # OpenSees holds one sliding mode fixed during the width solve. At
        # lift-off, switching modes inside Newton can prevent either root from
        # converging. Retry the other modes from the same contact predictor.
        var fixed_mode = self.committed.sliding_mode if self.dynamic else -1
        var widths: List[Float64] = []
        var trial = _rocking_trial(0)
        var scratch = RockingTrialScratch()
        var linear_work = RockingLinearWork([], [], [], [], [], [], [])
        swap(widths, self.trial_width)
        swap(trial, self.trial)
        swap(scratch, self.trial_scratch)
        swap(linear_work, self.linear_work)
        # The initial committed state has no contact output. Allocate its trial
        # buffers when the state first becomes the reusable trial slot.
        if len(trial.contact) == 0:
            trial = _rocking_trial(self.parameters.points)
        var converged = self.solve(
            local, predicted, damping, True, fixed_mode, widths, trial, scratch, linear_work
        )
        if fixed_mode >= 0 and (not converged or trial.sliding_mode != fixed_mode):
            for mode in range(3):
                if mode == fixed_mode:
                    continue
                converged = self.solve(
                    local, predicted, damping, True, mode, widths, trial, scratch, linear_work
                )
                if converged and trial.sliding_mode == mode:
                    break
        if not converged:
            converged = self.solve(
                local, self.committed_width, damping, False, -1, widths, trial, scratch, linear_work
            )
        self.trial_width = widths^
        self.trial = trial^
        self.trial_scratch = scratch^
        self.linear_work = linear_work^
        self.trial_is_committed = False
        self.local_displacement = local.copy()
        _copy_values(displacement, self.global_displacement)
        self.failed = not converged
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
        if not self.failed:
            self.write_tangent(local, damping)
            if tangent:
                stiffness = self.trial_stiffness.copy()
        return self.to_global(self.trial.local_force)

    def write_tangent(mut self, local: List[Float64], damping: Float64):
        # Eliminate the contact-width increments from the linearization of
        # the local compatibility equations before forming the global forces.
        var points = self.parameters.points
        ref local_width_rhs = self.width_rhs
        var shifted4 = local[4] + self.trial.slip * self.length
        var real_rotation = (shifted4 - local[1]) / self.length
        var inv_length = 1.0 / self.length
        var inv_depth = 1.0 / self.half_depth
        var torsion = self.f12
        for col in range(6):
            var dsp = self.trial.slip_local_gradient[col]
            var d3 = Float64(col == 3)
            if col == 5:
                d3 -= self.trial.slip * self.length
            d3 -= dsp * self.length * local[5]
            var d4 = Float64(col == 4) + dsp * self.length
            var un0 = (
                -Float64(col == 0) - real_rotation * Float64(col == 1) + d3 + real_rotation * d4
            )
            var un1 = inv_length * Float64(col == 1) - inv_length * d4 + Float64(col == 5)
            var un2 = inv_length * Float64(col == 1) + Float64(col == 2) - inv_length * d4
            for i in range(points):
                var y = self.positions[i]
                local_width_rhs[col * points + i] = -(
                    y * (torsion * un2) - (inv_depth * un0 + y * un1)
                )
        _solve_dgesv_many(self.trial.residual_tangent, local_width_rhs, 6, self.linear_work)
        var shear_scale = (
            -self.half_depth * self.parameters.width * self.length * self.parameters.young
        )
        var normal_scale = self.half_depth * self.parameters.width * self.parameters.young
        var moment_scale = (
            self.half_depth * self.parameters.width * self.half_depth * self.parameters.young
        )
        var damping_scale = max(0.0, damping)
        var n = self.trial.local_force[3]
        var vv = self.trial.local_force[4]
        var slip = self.trial.slip
        var r = (shifted4 - local[1]) / self.length
        var iv = 1.0 / self.length
        var local_k = Array[Float64, 36](fill=0.0)
        for j in range(points + 6):
            var dn_raw = self.trial.normal_gradient[j] if j < points else 0.0
            var dm_raw = self.trial.moment_gradient[j] if j < points else 0.0
            var col = j - points
            var ds = (
                self.trial.slip_width_gradient[j] if j
                < points else self.trial.slip_local_gradient[col]
            )
            var d1 = Float64(col == 1)
            var d2 = Float64(col == 2)
            var d4 = Float64(col == 4) + ds * self.length
            var d5 = Float64(col == 5)
            var dq_raw = self.k1 * (-ds) - self.k2 * dm_raw if j < points else self.k1 * (
                d2 - (iv * Float64(col == 4) - iv * d1) - ds
            )
            var dn = normal_scale * (dn_raw + damping_scale * dn_raw)
            var dm = moment_scale * (dm_raw + damping_scale * dm_raw)
            var dq = -moment_scale * (dm_raw + damping_scale * dm_raw) + shear_scale * (
                dq_raw + damping_scale * dq_raw
            )
            var dv1 = -r * dn + iv * dm + iv * dq - (d4 - d1) / self.length * n
            var dv2 = r * dn - iv * dm - iv * dq + (d4 - d1) / self.length * n
            var dm2 = dm - (dn * slip * self.length + n * ds * self.length)
            if j < points:
                dm2 -= dv2 * slip * self.length * local[5] + vv * ds * self.length * local[5]
            else:
                dm2 -= (
                    dv2 * slip * self.length * local[5]
                    + vv * ds * self.length * local[5]
                    + vv * slip * self.length * d5
                )
            var df = Array[Float64, 6](uninitialized=True)
            df[0] = -dn
            df[1] = dv1
            df[2] = dq
            df[3] = dn
            df[4] = dv2
            df[5] = dm2
            if j < points:
                for c in range(6):
                    for i in range(6):
                        local_k[i * 6 + c] += df[i] * local_width_rhs[c * points + j]
            else:
                for i in range(6):
                    local_k[i * 6 + col] = df[i] + local_k[i * 6 + col]
        for column in range(6):
            for j in range(points):
                self.width_tangent[j][column] = local_width_rhs[column * points + j]
            var direction = Array[Float64, 6](fill=0.0)
            var local_start = column - column % 3
            if column % 3 == 0:
                direction[local_start] = self.cosine
                direction[local_start + 1] = -self.sine
            elif column % 3 == 1:
                direction[local_start] = self.sine
                direction[local_start + 1] = self.cosine
            else:
                direction[column] = 1.0
            var local_column = Array[Float64, 6](fill=0.0)
            for j in range(6):
                for i in range(6):
                    local_column[i] += local_k[i * 6 + j] * direction[j]
            for node in range(0, 6, 3):
                self.trial_stiffness[node * 6 + column] = (
                    self.cosine * local_column[node] - self.sine * local_column[node + 1]
                )
                self.trial_stiffness[(node + 1) * 6 + column] = (
                    self.sine * local_column[node] + self.cosine * local_column[node + 1]
                )
                self.trial_stiffness[(node + 2) * 6 + column] = local_column[node + 2]

    def commit(mut self):
        self.commits += 1
        var period = self.parameters.bilinear_period
        var redistribute = period > 0 and self.commits % period == 0
        var yield_strain = self.parameters.yield_stress / self.parameters.young
        if not self.trial_is_committed:
            swap(self.trial, self.committed)
            self.trial_is_committed = True
        for i in range(len(self.committed.contact)):
            ref trial = self.committed.contact[i]
            if redistribute:
                self.committed_contact[i] = redistribute_rocking_interval(trial, yield_strain)
            else:
                ref history = self.committed_contact[i]
                _copy_samples(trial.values.stresses, history.stresses)
                _copy_samples(trial.values.offsets, history.offsets)
        _copy_values(self.trial_width, self.committed_width)
        for i in range(len(self.width_tangent)):
            _copy_values(self.width_tangent[i], self.committed_width_tangent[i])
        _copy_values(self.trial_stiffness, self.committed_stiffness)
        _copy_values(self.global_displacement, self.committed_global_displacement)
        _copy_values(self.local_displacement, self.committed_displacement)
        self.committed_time = self.trial_time
        if self.dynamic:
            self.transient_commits += 1
        else:
            self.static_force = abs(self.committed.local_force[3])
        self.first_trial = True
        self.restored_commit = False

    def revert(mut self):
        _copy_values(self.committed_width, self.trial_width)
        for i in range(len(self.width_tangent)):
            _copy_values(self.committed_width_tangent[i], self.width_tangent[i])
        if len(self.committed_stiffness):
            _copy_values(self.committed_stiffness, self.trial_stiffness)
        _copy_values(self.committed_global_displacement, self.global_displacement)
        _copy_values(self.committed_displacement, self.local_displacement)
        self.trial_is_committed = True
        self.trial_time = self.committed_time
        self.failed = False
        self.first_trial = True
        self.restored_commit = True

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
