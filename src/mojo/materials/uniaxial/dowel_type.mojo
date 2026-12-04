from std.math import acos, cos, exp, pow, sqrt

comptime _EPS = 2.220446049250313e-16
comptime _TOL = 1e-12
comptime _TWO_PI = 6.283185307179586


@fieldwise_init
struct _Point(ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64


def _lerp(p: _Point, q: _Point, fraction: Float64) -> _Point:
    return _Point(fraction * (q.x - p.x) + p.x, fraction * (q.y - p.y) + p.y)


def _line(a: _Point, b: _Point, x: Float64) -> Tuple[Float64, Float64]:
    var slope = (a.y - b.y) / (a.x - b.x)
    return (slope * (x - a.x) + a.y, slope)


def _between(x: Float64, a: Float64, b: Float64, inclusive: Bool) -> Bool:
    if inclusive:
        return (x >= a and x <= b) or (x <= a and x >= b)
    return (x > a and x < b) or (x < a and x > b)


def _cube_root(x: Float64) -> Float64:
    return pow(abs(x), 1.0 / 3.0) if x > 0.0 else -pow(abs(x), 1.0 / 3.0)


def _bezier_parameter(p: _Point, q: _Point, r: _Point, s: _Point, x: Float64) -> Float64:
    if abs(x - p.x) < _TOL:
        return 0.0
    if abs(x - s.x) < _TOL:
        return 1.0
    var a = -p.x + 3.0 * q.x - 3.0 * r.x + s.x
    var b = 3.0 * p.x - 6.0 * q.x + 3.0 * r.x
    var c = -3.0 * p.x + 3.0 * q.x
    var d = p.x - x
    if abs(a) > _EPS:
        var aa = b / a
        var bb = c / a
        var cc = d / a
        var q0 = (3.0 * bb - pow(aa, 2.0)) / 9.0
        var r0 = (9.0 * aa * bb - 27.0 * cc - 2.0 * pow(aa, 3.0)) / 54.0
        var discriminant = pow(q0, 3.0) + pow(r0, 2.0)
        if discriminant >= 0.0:
            var first = _cube_root(r0 + sqrt(discriminant))
            var second = _cube_root(r0 - sqrt(discriminant))
            var t = -aa / 3.0 + first + second
            if t >= 0.0 and t <= 1.0:
                return t
            if first == second:
                t = -aa / 3.0 - (first + second) / 2.0
                if t >= 0.0 and t <= 1.0:
                    return t
        else:
            var theta = acos(r0 / sqrt(-pow(q0, 3.0)))
            for i in range(3):
                var t = 2.0 * sqrt(-q0) * cos((theta + Float64(i) * _TWO_PI) / 3.0) - aa / 3.0
                if t >= 0.0 and t <= 1.0:
                    return t
    elif abs(b) > _EPS:
        var delta = pow(c, 2.0) - 4.0 * b * d
        if delta >= 0.0:
            var root = pow(delta, 0.5)
            var t = (-c + root) / (2.0 * b)
            return t if t > 0.0 and t < 1.0 else (-c - root) / (2.0 * b)
    else:
        return -d / c
    return -1.0


def _bezier_value(p: Float64, q: Float64, r: Float64, s: Float64, t: Float64) -> Float64:
    return (
        pow(1.0 - t, 3.0) * p
        + 3.0 * pow(1.0 - t, 2.0) * t * q
        + 3.0 * (1.0 - t) * pow(t, 2.0) * r
        + pow(t, 3.0) * s
    )


def _bezier_derivative(p: Float64, q: Float64, r: Float64, s: Float64, t: Float64) -> Float64:
    return (
        (-3.0 * p + 9.0 * q - 9.0 * r + 3.0 * s) * t * t
        + (6.0 * p - 12.0 * q + 6.0 * r) * t
        + (-3.0 * p + 3.0 * q)
    )


def _bezier(p: _Point, q: _Point, r: _Point, s: _Point, x: Float64) -> Tuple[Float64, Float64]:
    var t = _bezier_parameter(p, q, r, s, x)
    var tangent_x = _bezier_derivative(p.x, q.x, r.x, s.x, t)
    var tangent_y = _bezier_derivative(p.y, q.y, r.y, s.y, t)
    var value = _bezier_value(p.y, q.y, r.y, s.y, t)
    return (value, tangent_y if tangent_x == 0.0 else tangent_y / tangent_x)


@fieldwise_init
struct _Direction(ImplicitlyCopyable, Movable):
    var initial: Float64
    var cap: _Point
    var softening: Float64
    var ultimate: Float64
    var k1: Float64
    var f0: Float64
    var controls1: _Point
    var controls2: _Point
    var energy: Float64


def _exponential(
    p: List[Float64], start: Int, reversed: Bool, ultimate_input: Float64
) -> _Direction:
    var sign = -1.0 if reversed else 1.0
    var k = p[start]
    var k1 = p[start + 1] * k
    var f = p[start + 2] * sign
    var x = p[start + 3] * sign
    var softening = p[start + 4]
    var cap = (f + k1 * x) * (1.0 - exp(-k * x / f))
    var u = x + cap / softening if abs(ultimate_input) < _EPS else ultimate_input * sign
    var integral = exp(k * x / f)
    var energy = (
        x * x * k1 / 2.0
        - pow(f / k, 2.0) * (k + k1) / integral * (integral - 1.0)
        + x * (f * k1 / integral / k + f)
        + 0.5 * (1.0 + 0.8) * (1.0 - 0.8) * pow(cap, 2.0) / softening
    )
    var zero = _Point(0.0, 0.0)
    return _Direction(k, _Point(x, cap), softening, u, k1, f, zero, zero, energy)


def _bezier_envelope(
    p: List[Float64], start: Int, reversed: Bool, ultimate_input: Float64
) -> _Direction:
    var sign = -1.0 if reversed else 1.0
    var first = _Point(p[start] * sign, p[start + 1] * sign)
    var second = _Point(p[start + 2] * sign, p[start + 3] * sign)
    var cap = _Point(p[start + 4] * sign, p[start + 5] * sign)
    var softening = p[start + 6]
    var u = cap.x + cap.y / softening if abs(ultimate_input) < _EPS else ultimate_input * sign
    var energy = 0.0
    var previous = _Point(0.0, 0.0)
    # The reference samples up to t=2.0 for its cyclic energy normalization.
    for i in range(20):
        var t = Float64(i) * 0.1 + 0.1
        var x = _bezier_value(0.0, first.x, second.x, cap.x, t)
        var y = _bezier_value(0.0, first.y, second.y, cap.y, t)
        energy += 0.5 * (y + previous.y) * (x - previous.x)
        previous = _Point(x, y)
    return _Direction(first.y / first.x, cap, softening, u, 0.0, 0.0, first, second, energy)


def _piecewise_points(values: List[Float64]) -> List[_Point]:
    var points: List[_Point] = [_Point(0.0, 0.0)]
    for i in range(11, len(values), 2):
        var p = _Point(values[i], values[i + 1])
        points.append(p)
        var j = len(points) - 1
        while j > 0 and p.x <= points[j - 1].x:
            points[j] = points[j - 1]
            j -= 1
        points[j] = p
    if points[0].x >= 0.0:
        var symmetric: List[_Point] = []
        for i in range(len(points) - 1, 0, -1):
            symmetric.append(_Point(-points[i].x, -points[i].y))
        symmetric.extend(points^)
        return symmetric^
    return points^


def _piecewise_direction(points: List[_Point], origin: Int, negative: Bool) -> _Direction:
    var end = 0 if negative else len(points) - 1
    var start = origin - 1 if negative else origin + 1
    var inc = -1 if negative else 1
    var energy = 0.0
    var previous = points[origin]
    for i in range(start, end + inc, inc):
        var p = points[i]
        energy += 0.5 * (p.y + previous.y) * (p.x - previous.x)
        previous = p
    var zero = _Point(0.0, 0.0)
    return _Direction(
        points[start].y / points[start].x,
        zero,
        0.0,
        points[end].x,
        0.0,
        0.0,
        zero,
        zero,
        -energy if negative else energy,
    )


@fieldwise_init
struct _Response(ImplicitlyCopyable, Movable):
    var point: _Point
    var tangent: Float64
    var path: Int


struct DowelTypeHistory(Copyable, Movable):
    var mode: Int
    var parameters: List[Float64]
    var positive: _Direction
    var negative: _Direction
    var positive_yield_force: Float64
    var negative_yield_force: Float64
    var points: List[_Point]
    var origin: Int
    var committed: _Response
    var trial: _Response
    var maximum: _Point
    var minimum: _Point
    var positive_cycles: Float64
    var negative_cycles: Float64
    var positive_full_cycles: Float64
    var negative_full_cycles: Float64
    var partial_cycle: Bool
    var reverse: List[_Point]

    def __init__(out self, mode: Int, values: List[Float64]):
        self.mode = mode
        self.parameters = values.copy()
        self.points = _piecewise_points(values) if mode == 3 else []
        self.origin = 0
        var count = len(values) - 11
        if mode == 3:
            for i in range(len(self.points)):
                if abs(self.points[i].x) < _TOL:
                    self.origin = i
                    break
            self.positive = _piecewise_direction(self.points, self.origin, False)
            self.negative = _piecewise_direction(self.points, self.origin, True)
        elif mode == 1:
            var pos_ultimate = values[16] if count in [6, 12] else 0.0
            self.positive = _exponential(values, 11, False, pos_ultimate)
            var start = 11 if count <= 6 else 17 if count == 12 else 16
            var neg_ultimate = values[22] if count == 12 else pos_ultimate
            self.negative = _exponential(values, start, count <= 6, neg_ultimate)
        else:
            var pos_ultimate = values[18] if count in [8, 16] else 0.0
            self.positive = _bezier_envelope(values, 11, False, pos_ultimate)
            var start = 11 if count <= 8 else 19 if count == 16 else 18
            var neg_ultimate = values[26] if count == 16 else pos_ultimate
            self.negative = _bezier_envelope(values, start, count <= 8, neg_ultimate)
        var zero = _Point(0.0, 0.0)
        self.positive_yield_force = 0.0
        self.negative_yield_force = 0.0
        self.committed = _Response(zero, self.positive.initial, 1)
        self.trial = self.committed
        self.maximum = zero
        self.minimum = zero
        self.positive_cycles = 0.0
        self.negative_cycles = 0.0
        self.positive_full_cycles = 0.0
        self.negative_full_cycles = 0.0
        self.partial_cycle = True
        self.reverse = List[_Point](length=20, fill=zero)
        self.positive_yield_force = self.envelope(values[7])[0]
        self.negative_yield_force = self.envelope(-values[7])[0]

    def initial_tangent(self) -> Float64:
        return self.positive.initial

    def envelope(self, x: Float64) -> Tuple[Float64, Float64]:
        if self.mode == 3:
            if x < self.negative.ultimate or x > self.positive.ultimate:
                return (_EPS, 0.0)
            for i in range(1, len(self.points)):
                if x <= self.points[i].x:
                    var first = self.points[i - 1]
                    var tangent = (self.points[i].y - first.y) / (self.points[i].x - first.x)
                    return (tangent * (x - first.x) + first.y, tangent)
            return (0.0, 0.0)
        var side = self.negative if x < 0.0 else self.positive
        if (
            x < self.negative.ultimate
            or x > self.positive.ultimate
            or (self.mode == 1 and x == self.positive.ultimate)
        ):
            return (_EPS, -side.softening)
        if x < self.negative.cap.x or x >= self.positive.cap.x:
            return (side.cap.y - side.softening * (x - side.cap.x), -side.softening)
        if self.mode == 2:
            return _bezier(_Point(0.0, 0.0), side.controls1, side.controls2, side.cap, x)
        var exponential = exp(-side.initial * x / side.f0)
        var stress = (side.f0 + side.k1 * x) * (1.0 - exponential)
        var slope = (
            side.k1
            + ((side.initial - side.k1) + (x * side.initial * side.k1) / side.f0) * exponential
        )
        return (stress, slope)

    def intersection(mut self, k: Float64, b: Float64) -> Float64:
        if self.mode == 3:
            var forward = b > 0.0
            var inc = 1 if forward else -1
            var end = len(self.points) if forward else -1
            if b == 0.0:
                return 0.0
            for i in range(self.origin + inc, end, inc):
                var current = self.points[i]
                var line = k * current.x + b
                if (forward and current.y > line) or (not forward and current.y < line):
                    var before = self.points[i - inc]
                    var slope = (current.y - before.y) / (current.x - before.x)
                    return (b - before.y + slope * before.x) / (slope - k)
            return 0.0

        var low = self.negative.cap.x
        var high = self.positive.cap.x
        var span = high / 50.0 if high + low > 0.0 else -low / 50.0
        var offset = span if b > 0.0 else -span
        var x0 = 0.0
        var x1 = offset
        var y0 = self.envelope(x0)[0] - (k * x0 + b)
        var y1 = self.envelope(x1)[0] - (k * x1 + b)
        for _ in range(2000):
            if not (y0 * y1 > 0.0 and x1 <= high and x1 >= low):
                break
            y0 = y1
            x0 = x1
            x1 += offset
            y1 = self.envelope(x1)[0] - (k * x1 + b)
        # OpenSees clamps the coordinate without recomputing its residual.
        if x1 > high or x1 < low:
            x1 = high if b > 0.0 else low
        if abs(y0) <= _TOL:
            return x0
        if abs(y1) <= _TOL:
            return x1
        if not (y0 * y1 > 0.0):
            for _ in range(2000):
                var x = x0 - y0 * (x0 - x1) / (y0 - y1)
                var y = self.envelope(x)[0] - (k * x + b)
                if abs(y) < _TOL or abs(x1 - x0) < _TOL:
                    return x
                if y * y0 < 0.0 and y * y1 > 0.0:
                    x1 = x
                    y1 = y
                else:
                    x0 = x
                    y0 = y
        self.trial.path = 4
        return 0.0

    def reset_reverse(mut self, a: _Point, backward: Bool):
        ref parameters = self.parameters
        var peak = self.minimum if backward else self.maximum
        var same_peak = self.maximum if backward else self.minimum
        var same_max = same_peak.x if backward else -same_peak.x
        var other_max = -peak.x if backward else peak.x
        var extent = max(self.maximum.x, -self.minimum.x)
        var intercept = -parameters[0] if backward else parameters[0]
        var same = self.positive if backward else self.negative
        var other = self.negative if backward else self.positive
        var yield_force = self.positive_yield_force if backward else self.negative_yield_force
        var partial_energy = self.negative_cycles if backward else self.positive_cycles
        var full_energy = self.negative_full_cycles if backward else self.positive_full_cycles
        var yield_strain = parameters[7]
        var force_ratio = same_peak.y / same_peak.x / same.initial if same_max >= _EPS else 0.0
        var unload = _adjust_stiffness(
            parameters[2] * same.initial,
            parameters[9],
            same_max,
            same_max,
            yield_strain,
            force_ratio,
        )
        var pinch = _adjust_stiffness(
            parameters[1], parameters[8], extent, same_max, yield_strain, force_ratio
        )
        var reload = _adjust_stiffness(
            other.initial, parameters[10], other_max, same_max, yield_strain, force_ratio
        )

        var m = _Point(0.0, intercept)
        if same_max <= yield_strain:
            m.y = same_max / yield_strain * intercept
        elif abs(same_peak.y) > abs(yield_force):
            m.y = intercept - parameters[6] * (same_peak.y - yield_force)

        var damage = (partial_energy + full_energy) / (other.energy + full_energy)
        var x = peak.x * parameters[4] * pow(parameters[5], damage)
        var d = _Point(x, self.envelope(x)[0])
        var bx = ((m.y - pinch * m.x) - (a.y - unload * a.x)) / (unload - pinch)
        var cx = ((m.y - pinch * m.x) - (d.y - reload * d.x)) / (reload - pinch)
        var b = _Point(bx, pinch * (bx - m.x) + m.y)
        var c = _Point(cx, pinch * (cx - m.x) + m.y)
        var n = _lerp(b, c, 0.5)
        var direction = -1.0 if backward else 1.0
        var pinching_to_envelope = False
        if direction * c.y >= direction * d.y:
            var target = self.intersection(pinch, m.y)
            if direction * d.x <= direction * target:
                var delta = c.x - d.x
                d = _Point(target, self.envelope(target)[0])
                reload = pinch
                c = _Point(0.0, m.y)
                if -direction * a.x > yield_strain:
                    x = target + delta
                    var response = self.envelope(x)
                    d = _Point(x, response[0])
                    reload = response[1]
                    pinching_to_envelope = True
                n = _lerp(b, c, 0.5)
        if direction * c.y >= direction * d.y:
            var target = self.intersection(pinch, m.y)
            if direction * d.x > direction * target:
                c = d
                if direction * b.y > direction * c.y:
                    b = _Point((c.y - a.y) / unload + a.x, c.y)
                n = _lerp(c, b, 0.5)
                pinch = (c.y - b.y) / (c.x - b.x)
        if direction * b.x > direction * c.x and direction * b.x >= direction * a.x:
            n = a
            pinch = unload
            cx = ((a.y - unload * a.x) - (d.y - reload * d.x)) / (reload - unload)
            c = _Point(cx, reload * (cx - d.x) + d.y)
            b = a
        if direction * b.x < direction * a.x:
            b = a
            n = a
            if direction * c.x < direction * a.x:
                c = a
            if direction * c.x > direction * a.x and direction * c.y < direction * a.y:
                cx = ((a.y - pinch * a.x) - (d.y - reload * d.x)) / (reload - pinch)
                c = _Point(cx, reload * (cx - d.x) + d.y)
                if direction * c.x > direction * d.x:
                    c = a
        self.set_reverse_points(a, b, c, d, n, reload, direction, pinching_to_envelope, backward)

    def set_reverse_points(
        mut self,
        a: _Point,
        b: _Point,
        c: _Point,
        d: _Point,
        n: _Point,
        reload: Float64,
        direction: Float64,
        pinching_to_envelope: Bool,
        backward: Bool,
    ):
        var offset = 0 if backward else 10
        var shape = self.parameters[3]
        if shape <= 1.0:
            self.reverse[offset] = a
            self.reverse[offset + 1] = _lerp(b, a, shape)
            self.reverse[offset + 2] = b
            self.reverse[offset + 3] = b
            self.reverse[offset + 4] = _lerp(b, n, shape)
            self.reverse[offset + 5] = _lerp(c, n, shape)
            self.reverse[offset + 6] = c
            self.reverse[offset + 7] = c
            self.reverse[offset + 8] = _lerp(c, d, shape)
            self.reverse[offset + 9] = d
        elif shape < 2.0:
            var t = shape - 1.0
            self.reverse[offset] = a
            self.reverse[offset + 1] = a
            self.reverse[offset + 2] = _lerp(b, a, t)
            self.reverse[offset + 3] = _lerp(b, n, t)
            self.reverse[offset + 4] = n
            self.reverse[offset + 5] = n
            self.reverse[offset + 6] = _lerp(c, n, t)
            self.reverse[offset + 7] = _lerp(c, d, t)
            self.reverse[offset + 8] = d
            self.reverse[offset + 9] = d
        if pinching_to_envelope:
            var intercept = reload * -d.x + d.y
            if direction * intercept < direction * c.y:
                intercept = c.y
            self.reverse[offset + 5] = n
            self.reverse[offset + 6] = c
            self.reverse[offset + 7] = _Point(0.0, intercept)
            self.reverse[offset + 8] = d

    def reverse_response(mut self, x: Float64, backward: Bool) -> Tuple[Float64, Float64]:
        var start = 0 if backward else 10
        for i in range(5):
            var index = start + i * 2
            var cubic = i % 2 == 1
            var first = self.reverse[index - 1] if cubic else self.reverse[index]
            var last = self.reverse[index + 2] if cubic else self.reverse[index + 1]
            if _between(x, first.x, last.x, cubic):
                if cubic:
                    return _bezier(first, self.reverse[index], self.reverse[index + 1], last, x)
                return _line(first, last, x)
        self.committed.path = 4
        return (0.0, 0.0)

    def evaluate(mut self, x: Float64) -> Tuple[Float64, Float64, Float64]:
        if abs(self.trial.point.x - x) < _EPS and abs(self.trial.point.x) > _EPS:
            self.trial.point.x = x
            return self.response()
        self.trial.point.x = x
        var branch = self.committed.path
        if branch == 4 or x > self.positive.ultimate or x < self.negative.ultimate:
            self.trial = _Response(_Point(x, _EPS), _EPS, 4)
            return self.response()
        var change = x - self.committed.point.x
        var upper = self.reverse[19].x
        var lower = self.reverse[9].x
        var next = 0
        if branch == 1:
            if (change >= 0.0 and x >= upper) or (change <= 0.0 and x <= lower):
                next = 1
            elif change < 0.0:
                next = 2
            elif change > 0.0:
                next = 3
        elif branch == 2:
            next = (
                1 if (change <= 0.0 and x <= lower)
                or (change > 0.0 and x > upper) else 2 if change <= 0.0 else 3
            )
        elif branch == 3:
            next = (
                1 if (change >= 0.0 and x >= upper)
                or (change < 0.0 and x < lower) else 3 if change >= 0.0 else 2
            )
        if next != 0:
            var value = self.envelope(x) if next == 1 else self.reverse_response(x, next == 2)
            self.trial = _Response(_Point(x, value[0]), value[1], next)
        return self.response()

    def response(self) -> Tuple[Float64, Float64, Float64]:
        return (self.trial.point.x, self.trial.point.y, self.trial.tangent)

    def commit(mut self):
        var current = self.trial.point
        var previous = self.committed.point
        var energy = 0.5 * (current.x - previous.x) * (current.y + previous.y)
        self.committed = self.trial
        if current.x >= self.maximum.x:
            self.partial_cycle = True
            self.maximum = current
        if current.x <= self.minimum.x:
            self.partial_cycle = True
            self.minimum = current
        if self.partial_cycle:
            if current.x > 0.0:
                self.positive_cycles += energy
            else:
                self.negative_cycles += energy
        elif current.x > 0.0:
            self.positive_full_cycles += energy
        else:
            self.negative_full_cycles += energy
        if self.partial_cycle and (
            (current.x > 0.0 and current.y < 0.0) or (current.x < 0.0 and current.y > 0.0)
        ):
            self.partial_cycle = False
        var branch = self.committed.path
        if (branch == 1 and current.x >= 0.0) or branch == 3:
            self.reset_reverse(current, True)
        elif (branch == 1 and current.x < 0.0) or branch == 2:
            self.reset_reverse(current, False)

    def revert(mut self):
        self.trial = self.committed


def _adjust_stiffness(
    base: Float64,
    alpha: Float64,
    demand: Float64,
    same_peak: Float64,
    yield_strain: Float64,
    force_ratio: Float64,
) -> Float64:
    if alpha >= 0.0:
        return base if demand <= yield_strain else base * pow(yield_strain / demand, alpha)
    return base if same_peak < _EPS else base * pow(force_ratio, -alpha)
