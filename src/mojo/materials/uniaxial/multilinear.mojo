from std.collections import List


@fieldwise_init
struct StressStrainPoint(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64


@fieldwise_init
struct MultilinearSegment(ImplicitlyCopyable, Movable):
    var positive: StressStrainPoint
    var negative: StressStrainPoint
    var tangent: Float64
    var width: Float64


def elastic_multilinear_response(
    points: List[StressStrainPoint],
    mut segment: Int,
    strain: Float64,
    damping_stress: Float64,
) -> Tuple[Float64, Float64]:
    var last_segment = len(points) - 2
    if strain >= points[segment + 1].strain:
        while segment < last_segment and strain >= points[segment + 1].strain:
            segment += 1
    elif strain < points[segment].strain:
        # At an exact knot, a descending trial can select the segment to its left.
        while segment > 0 and strain <= points[segment].strain:
            segment -= 1
    ref first = points[segment]
    ref last = points[segment + 1]
    var tangent = (last.stress - first.stress) / (last.strain - first.strain)
    var stress = first.stress + tangent * (strain - first.strain) + damping_stress
    if abs(stress) < tangent * 2.220446049250313e-16:
        stress = 0.0
    return (stress, tangent)


struct MultilinearHistory(Defaultable, ImplicitlyCopyable, Movable):
    var segments: List[MultilinearSegment]
    var trial_segment: Int

    def __init__(out self):
        self.segments = []
        self.trial_segment = 0

    def __init__(out self, points: List[StressStrainPoint]):
        self.segments = List[MultilinearSegment](capacity=len(points))
        self.trial_segment = 0
        var previous = StressStrainPoint(0.0, 0.0)
        for i in range(len(points)):
            var point = points[i]
            var width = point.strain - previous.strain
            self.segments.append(
                MultilinearSegment(
                    point,
                    StressStrainPoint(-point.strain, -point.stress),
                    (point.stress - previous.stress) / width,
                    width,
                )
            )
            previous = point

    def __init__(out self, *, copy: Self):
        self.segments = copy.segments.copy()
        self.trial_segment = copy.trial_segment

    def evaluate(mut self, strain: Float64) -> Tuple[Float64, Float64]:
        var index = 0
        var anchor = self.segments[0].negative
        if strain < anchor.strain:
            index = 1
            while index < len(self.segments) - 1 and strain < self.segments[index].negative.strain:
                index += 1
            anchor = self.segments[index].negative
        elif strain > self.segments[0].positive.strain:
            index = 1
            while index < len(self.segments) - 1 and strain > self.segments[index].positive.strain:
                index += 1
            anchor = self.segments[index].positive
        self.trial_segment = index
        var tangent = self.segments[index].tangent
        return (anchor.stress + (strain - anchor.strain) * tangent, tangent)

    def commit(mut self, strain: Float64, stress: Float64):
        var yielded_segment = self.trial_segment
        if yielded_segment == 0:
            return
        if strain > self.segments[0].positive.strain:
            ref first = self.segments[0]
            first.positive = StressStrainPoint(strain, stress)
            first.negative = StressStrainPoint(
                strain - 2.0 * first.width, stress - 2.0 * first.width * first.tangent
            )
            for i in range(1, yielded_segment):
                var previous = self.segments[i - 1].negative
                ref current = self.segments[i]
                current.positive = StressStrainPoint(strain, stress)
                current.negative = StressStrainPoint(
                    previous.strain - 2.0 * current.width,
                    previous.stress - 2.0 * current.width * current.tangent,
                )
            for i in range(yielded_segment, len(self.segments)):
                var previous = self.segments[i - 1]
                ref current = self.segments[i]
                var limit = previous.negative.strain - 2.0 * current.width
                limit += current.positive.strain
                limit -= previous.positive.strain
                current.negative = StressStrainPoint(
                    limit,
                    previous.negative.stress + (limit - previous.negative.strain) * current.tangent,
                )
        else:
            ref first = self.segments[0]
            first.negative = StressStrainPoint(strain, stress)
            first.positive = StressStrainPoint(
                strain + 2.0 * first.width, stress + 2.0 * first.width * first.tangent
            )
            for i in range(1, yielded_segment):
                var previous = self.segments[i - 1].positive
                ref current = self.segments[i]
                current.negative = StressStrainPoint(strain, stress)
                current.positive = StressStrainPoint(
                    previous.strain + 2.0 * current.width,
                    previous.stress + 2.0 * current.width * current.tangent,
                )
            for i in range(yielded_segment, len(self.segments)):
                var previous = self.segments[i - 1]
                ref current = self.segments[i]
                var limit = previous.positive.strain + 2.0 * current.width
                limit += current.negative.strain
                limit -= previous.negative.strain
                current.positive = StressStrainPoint(
                    limit,
                    previous.positive.stress + (limit - previous.positive.strain) * current.tangent,
                )
