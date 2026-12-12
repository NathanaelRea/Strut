# Piecewise-linear contact histories and their periodic redistribution in RockingBC.
from std.collections import List
from std.math import abs


@fieldwise_init
struct RockingSample(Copyable, Movable):
    var coordinate: Float64
    var value: Float64

    def interpolate(self, right: Self, y: Float64) -> Float64:
        return self.value + (y - self.coordinate) / (right.coordinate - self.coordinate) * (
            right.value - self.value
        )


@fieldwise_init
struct RockingDistribution(Copyable, Movable):
    var stresses: List[RockingSample]
    var offsets: List[RockingSample]


# OpenSees's compression categories determine which knots can move.
comptime OPEN = 0
comptime ELASTIC = 1
comptime YIELD = 2


@fieldwise_init
struct RockingDistributionTrial(Copyable, Movable):
    var values: RockingDistribution
    var opening: List[Float64]
    var categories: List[Int]


def _moment(left: RockingSample, right: RockingSample) -> Float64:
    return (
        (right.coordinate - left.coordinate)
        * (
            2.0 * left.value * left.coordinate
            + left.value * right.coordinate
            + right.value * left.coordinate
            + 2.0 * right.value * right.coordinate
        )
        / 6.0
    )


def _bilinear_fit(points: List[RockingSample], first: Int, last: Int) -> List[RockingSample]:
    comptime limit = 1.0e-18
    ref left = points[first]
    ref right = points[last]
    var normal = 0.0
    var moment = 0.0
    for i in range(first, last):
        ref a = points[i]
        ref b = points[i + 1]
        normal += (b.coordinate - a.coordinate) * (a.value + b.value) / 2.0
        moment += _moment(a, b)
    var span = right.coordinate - left.coordinate
    normal -= span * (left.value + right.value) / 2.0
    moment -= _moment(left, right)
    if abs(normal) < limit and abs(moment) < limit:
        return [left.copy(), right.copy()]
    if abs(normal) < limit and abs(moment) > limit:
        return []
    var position = 3.0 * moment / normal
    if (
        not 2.0 * left.coordinate + right.coordinate
        < position
        < left.coordinate + 2.0 * right.coordinate
    ):
        return []
    var y = position - left.coordinate - right.coordinate
    var slope = (right.value - left.value) / span
    var value = left.value + (y - left.coordinate) * slope + 2.0 * normal / span
    return [left.copy(), RockingSample(y, value), right.copy()]


def _fit_knot(points: List[RockingSample]) -> RockingSample:
    if len(points) == 3:
        return points[1].copy()
    return RockingSample(
        (points[0].coordinate + points[1].coordinate) / 2.0,
        (points[0].value + points[1].value) / 2.0,
    )


def _fit_intersects(a: List[RockingSample], b: List[RockingSample]) -> Bool:
    var center_a = _fit_knot(a)
    var center_b = _fit_knot(b)
    var last_a = len(a) - 1
    var last_b = len(b) - 1
    var a_at_b: Float64
    var b_at_a: Float64
    if center_a.coordinate <= center_b.coordinate:
        a_at_b = center_a.interpolate(a[last_a], center_b.coordinate)
        b_at_a = b[0].interpolate(center_b, center_a.coordinate)
    else:
        a_at_b = a[0].interpolate(center_a, center_b.coordinate)
        b_at_a = center_b.interpolate(b[last_b], center_a.coordinate)
    return not (
        a[0].value <= b[0].value
        and a[last_a].value <= b[last_b].value
        and center_a.value <= b_at_a
        and a_at_b <= center_b.value
    ) and not (
        a[0].value >= b[0].value
        and a[last_a].value >= b[last_b].value
        and center_a.value >= b_at_a
        and a_at_b >= center_b.value
    )


def _local_extremum(points: List[RockingSample], i: Int) -> Bool:
    var left = points[i].value - points[i - 1].value
    var right = points[i + 1].value - points[i].value
    return left * right <= 0.0 and (left != 0.0 or right != 0.0)


def _append_distribution(
    mut distribution: RockingDistribution,
    stress: List[RockingSample],
    offsets: List[RockingSample],
    previous_fitted: Bool,
):
    # When two fitted regions touch, the first fit owns the shared endpoint.
    if len(distribution.stresses) and not previous_fitted:
        distribution.stresses[len(distribution.stresses) - 1] = stress[0].copy()
        distribution.offsets[len(distribution.offsets) - 1] = offsets[0].copy()
    var first = Int(len(distribution.stresses) != 0)
    for i in range(first, len(stress)):
        distribution.stresses.append(stress[i].copy())
    for i in range(first, len(offsets)):
        distribution.offsets.append(offsets[i].copy())


def _retain_distribution(
    mut distribution: RockingDistribution, source: RockingDistribution, var first: Int, last: Int
):
    if len(distribution.stresses):
        first += 1
    for i in range(first, last + 1):
        distribution.stresses.append(source.stresses[i].copy())
        distribution.offsets.append(source.offsets[i].copy())


def redistribute_rocking_interval(
    trial: RockingDistributionTrial, yield_strain: Float64
) -> RockingDistribution:
    ref source = trial.values
    ref stress = source.stresses
    ref offsets = source.offsets
    var last = len(stress) - 1
    if (
        last < 1
        or len(offsets) != len(stress)
        or len(trial.categories) != last
        or len(trial.opening) != len(stress)
    ):
        return source.copy()

    comptime pi = 3.141592653589793
    var scale = (stress[last].coordinate - stress[0].coordinate) / pi
    var normalized: List[RockingSample] = []
    var width: List[RockingSample] = []
    for i in range(last + 1):
        var value = stress[i].value * scale
        normalized.append(RockingSample(stress[i].coordinate, value))
        width.append(RockingSample(stress[i].coordinate, value + trial.opening[i]))

    var result = RockingDistribution([], [])
    var first = 0
    var previous_fitted = False
    while first < last:
        var stop = first + 1
        var category = trial.categories[first]
        while stop < last and trial.categories[stop] == category:
            if category != YIELD and (
                _local_extremum(stress, stop) or _local_extremum(offsets, stop)
            ):
                break
            stop += 1

        if category == YIELD:
            _retain_distribution(result, source, first, stop)
            previous_fitted = False
            first = stop
            continue

        var fitted: List[RockingSample]
        var fitted_offsets: List[RockingSample] = [offsets[first].copy()]
        if category == OPEN:
            fitted = _bilinear_fit(normalized, first, stop)
            var fitted_width = _bilinear_fit(width, first, stop)
            if len(fitted) and len(fitted_width) and not _fit_intersects(fitted, fitted_width):
                if len(fitted_width) == 3:
                    var knot = fitted_width[1].copy()
                    var offset = offsets[first].interpolate(offsets[stop], knot.coordinate)
                    offset = (
                        offset + fitted_width[0].interpolate(fitted_width[2], knot.coordinate)
                    ) - knot.value
                    if (
                        fitted[1].value <= 0.0
                        and fitted[1].value / scale >= yield_strain
                        and offset <= 0.0
                    ):
                        fitted_offsets.append(RockingSample(knot.coordinate, offset))
                    else:
                        fitted.clear()
                for i in range(len(fitted)):
                    fitted[i].value /= scale
            else:
                fitted.clear()
        else:
            fitted = _bilinear_fit(stress, first, stop)
            if len(fitted) == 3:
                var knot = fitted[1].copy()
                var offset = offsets[first].interpolate(offsets[stop], knot.coordinate)
                offset -= (knot.value - fitted[0].interpolate(fitted[2], knot.coordinate)) * scale
                if yield_strain <= knot.value <= 0.0 and offset <= 0.0:
                    fitted_offsets.append(RockingSample(knot.coordinate, offset))
                else:
                    fitted.clear()
        if len(fitted):
            fitted_offsets.append(offsets[stop].copy())
            _append_distribution(result, fitted, fitted_offsets, previous_fitted)
        else:
            _retain_distribution(result, source, first, stop)
        previous_fitted = len(fitted) != 0
        first = stop
    return result^
