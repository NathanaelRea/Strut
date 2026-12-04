from std.math import acos, cos, exp, isnan, log, nan, pow, sqrt

comptime _EPS = 2.220446049250313e-16
comptime _MAX = 1.7976931348623157e308


@fieldwise_init
struct _Point(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64
    var tangent: Float64


@fieldwise_init
struct _Side(ImplicitlyCopyable, Movable):
    var shift: Float64
    var unloading: _Point
    var rejoin: _Point
    var ultimate: _Point
    var reversal: _Point
    var major: _Point
    var mode: Int


struct _Step(Copyable, Movable):
    var sides: List[_Side]
    var strain: Float64
    var stress: Float64
    var tangent: Float64
    var natural: _Point
    var reversal: _Point
    var direction: Int
    var maximum_shift: Float64
    var hardening: Bool
    var fracture: Int

    def __init__(out self, stiffness: Float64, ultimate_strain: Float64, ultimate_stress: Float64):
        var zero = _Point(0.0, 0.0, 0.0)
        self.sides = [
            _Side(
                0.0,
                zero,
                zero,
                _Point(ultimate_strain, ultimate_stress, ultimate_stress),
                zero,
                zero,
                0,
            ),
            _Side(
                0.0,
                zero,
                zero,
                _Point(-ultimate_strain, -ultimate_stress, ultimate_stress),
                zero,
                zero,
                0,
            ),
        ]
        self.strain = 0.0
        self.stress = 0.0
        self.tangent = stiffness
        self.natural = _Point(0.0, 0.0, stiffness)
        self.reversal = zero
        self.direction = 0
        self.maximum_shift = 0.0
        self.hardening = False
        self.fracture = 0


def _natural(strain: Float64) -> Float64:
    return -_MAX if strain <= -1.0 else log(1.0 + strain)


def _fmin(a: Float64, b: Float64) -> Float64:
    return b if isnan(a) else a if isnan(b) or a < b else b


def _fmax(a: Float64, b: Float64) -> Float64:
    return b if isnan(a) else a if isnan(b) or a > b else b


def _sign(value: Float64) -> Float64:
    return 1.0 if value >= 0.0 else -1.0


struct SteelDRCHistory(Copyable, Movable):
    var stiffness: Float64
    var yield_stress: Float64
    var ultimate_stress: Float64
    var yield_strain: Float64
    var ultimate: _Point
    var hardening_strain: Float64
    var fracture_strain: Float64
    var exponent: Float64
    var omega_factor: Float64
    var bauschinger: Int
    var stiffness_mode: Int
    var viscosity: Float64
    var viscosity_exponent: Float64
    var unloading_length: Float64
    var trial: _Step
    var committed: _Step

    def __init__(out self, values: List[Float64]):
        self.stiffness = values[0]
        self.yield_stress = values[1]
        self.ultimate_stress = values[3]
        self.yield_strain = _natural(values[1] / values[0])
        var ultimate_strain = _natural(values[2])
        var ultimate_stress = values[3] * (1.0 + values[2])
        self.ultimate = _Point(ultimate_strain, ultimate_stress, ultimate_stress)
        self.hardening_strain = _natural(values[4])
        self.fracture_strain = -1.0 if values[8] == -1.0 else _natural(values[8])
        var exponent = values[5]
        if values[6] != 0.0 and values[7] != 0.0:
            var point_strain = _natural(values[6])
            var point_stress = values[7] * (1.0 + values[6])
            var c = (
                values[1] * exp(self.hardening_strain)
                + ultimate_stress * (ultimate_strain - self.hardening_strain)
                - ultimate_stress
            )
            exponent = log(
                (
                    point_stress
                    + ultimate_stress * (ultimate_strain - point_strain)
                    - ultimate_stress
                )
                / c
            ) / log((ultimate_strain - point_strain) / (ultimate_strain - self.hardening_strain))
        self.exponent = exponent
        self.omega_factor = values[9]
        self.bauschinger = Int(values[10])
        self.stiffness_mode = Int(values[11])
        self.viscosity = values[12]
        self.viscosity_exponent = values[13]
        self.unloading_length = values[14]
        self.trial = _Step(self.stiffness, ultimate_strain, ultimate_stress)
        self.committed = self.trial.copy()

    def commit(mut self):
        var negative_unloading_stress = self.committed.sides[1].unloading.stress
        self.committed = self.trial.copy()
        # OpenSees commits the positive unloading stress twice.
        self.committed.sides[1].unloading.stress = negative_unloading_stress

    def reset_trial(self) -> _Step:
        var step = self.committed.copy()
        # OpenSees leaves the negative unloading stress untouched during rollback.
        step.sides[1].unloading.stress = self.trial.sides[1].unloading.stress
        return step^

    def revert(mut self):
        self.trial = self.reset_trial()

    def trial_strain(self) -> Float64:
        return self.trial.strain

    def tangent(self) -> Float64:
        var raw = self.trial.tangent
        var lower = 0.005 * self.stiffness
        if self.stiffness_mode == 0:
            return _fmin(_fmax(lower, raw), self.stiffness)
        if self.stiffness_mode == 1:
            var strain_change = self.trial.strain - self.trial.reversal.strain
            if abs(strain_change) <= _EPS:
                return _fmin(_fmax(lower, raw), self.stiffness)
            var slope = (self.trial.stress - self.trial.reversal.stress) / strain_change
            return _fmin(_fmax(_fmax(raw, slope), lower), self.stiffness)
        if self.stiffness_mode == 2:
            return self.stiffness
        return raw

    def skeleton(self, strain: Float64, mut step: _Step) -> _Point:
        var direction = 0.0 if strain == 0.0 else _sign(strain)
        var magnitude = direction * strain
        var fu = self.ultimate.stress
        var eu = self.ultimate.strain
        if magnitude <= self.yield_strain:
            var stretch = exp(strain)
            return _Point(
                strain,
                self.stiffness * stretch * (stretch - 1.0),
                self.stiffness * stretch * (2.0 * stretch - 1.0),
            )
        if magnitude < self.hardening_strain:
            var stress = self.yield_stress * exp(magnitude)
            return _Point(strain, direction * stress, stress)
        step.hardening = True
        if magnitude <= eu:
            var span = eu - self.hardening_strain
            var distance = eu - magnitude
            var c = self.yield_stress * exp(self.hardening_strain) + fu * span - fu
            var stress = (
                direction * c * pow(distance / span, self.exponent)
                - direction * fu * distance
                + direction * fu
            )
            var tangent = -self.exponent * c / span * pow(distance / span, self.exponent - 1.0) + fu
            return _Point(strain, stress, tangent)
        if strain > eu:
            step.fracture = 1
            if self.fracture_strain == -1.0:
                var stress = self.ultimate_stress * exp(strain)
                return _Point(strain, stress, stress)
            var ef = self.fracture_strain
            var a = -fu * (1.0 + ef - eu) / pow(ef - eu, 2.0)
            var stress = _fmax(a * (strain - ef) * (strain + ef - 2.0 * eu) - fu * (ef - eu), 0.0)
            if stress == 0.0:
                step.fracture = -1
                return _Point(strain, 0.0, 0.0)
            return _Point(strain, stress, 2.0 * a * (strain - eu) + fu)
        step.fracture = 2
        return _Point(strain, fu * (strain + eu - 1.0), fu)

    def omega(self, step: _Step, a: _Point, direction: Float64, index: Int) -> Float64:
        var positive = self.ultimate.strain + step.sides[0].shift
        var negative = -self.ultimate.strain + step.sides[1].shift
        var limit = positive if index == 0 else negative
        var sig_p = self.ultimate.stress * (direction - limit + a.strain) - a.stress
        var sig_t = self.ultimate.stress * (2.0 - positive + negative)
        var eps_p = abs(0.2 * direction + step.sides[index].shift - a.strain) / 0.2
        var omega = (0.001 + 0.00108 / (1.043 - eps_p)) / 0.18 * (abs(sig_p / sig_t) - 0.69) + 0.085
        return _fmin(_fmax(omega, 0.05), 0.085) * self.omega_factor

    def nurbs_factor(self, omega: Float64) -> Float64:
        var ey = self.yield_stress / self.stiffness
        var reserve = (self.ultimate_stress - self.yield_stress) / self.ultimate_stress
        var w0 = 0.04
        var w1 = 0.069 * reserve + 0.0555
        var w3 = 0.0753 * reserve + 0.0691
        var md = 17034.0 * ey - 85.66
        var wj = (0.404 - w3 * md) / (10.1 - md)
        var w2 = (w3 - wj) * (self.exponent - 1.0) / (84.0 + self.exponent) * w1 / wj + wj
        if omega <= w0 or omega >= w3:
            return 0.0
        if omega <= w1:
            return 10.1 * (omega - w0)
        if omega <= w2:
            var span = w2 - 2.0 * wj + w1
            var u = (
                2.0 * (w1 - wj) + sqrt(pow(2.0 * (wj - w1), 2.0) - 4.0 * span * (w1 - omega))
            ) / (2.0 * span)
            return (
                pow(1.0 - u, 2.0) * (10.1 * (w1 - w0))
                + 2.0 * u * (1.0 - u) * (10.1 * (wj - w0))
                + pow(u, 2.0) * (md * (w2 - w3))
            )
        return md * (omega - w3)

    def bausch(
        self,
        step: _Step,
        strain: Float64,
        a: _Point,
        b: _Point,
        direction: Float64,
        index: Int,
        major: Bool,
        seed: _Point,
    ) -> _Point:
        var omega = self.omega(step, seed, direction, index) if major else 0.04
        if self.bauschinger == 0:
            var d = omega - 0.077
            return _bausch_power(strain, a, b, 56.689 * pow(d, 2.0) - 4.921 * d + 0.1)
        if self.bauschinger == 1:
            return _bausch_bezier(strain, a, b, 643.4 * exp(-100.0 * omega))
        if self.bauschinger == 2:
            return _bausch_nurbs(strain, a, b, self.nurbs_factor(omega) if major else 0.0)
        return _Point(strain, step.natural.stress, step.natural.tangent)


def _bausch_power(strain: Float64, a: _Point, b: _Point, power: Float64) -> _Point:
    if strain > _fmax(a.strain, b.strain) or strain < _fmin(a.strain, b.strain):
        return _Point(strain, nan[DType.float64](), nan[DType.float64]())
    if abs(strain - a.strain) < _EPS:
        return a
    if abs(strain - b.strain) < _EPS:
        return b

    var de = b.strain - a.strain
    var df = b.stress - a.stress
    var dt = a.tangent - b.tangent
    var c1 = (df - a.tangent * de) / (df - b.tangent * de)
    var c2 = (dt * (strain - a.strain)) / (df - b.tangent * de)
    var normalized_strain = (strain - a.strain) / de
    var next_strain = normalized_strain
    var error = pow(1.0 - pow(1.0 - normalized_strain, 2.0), power) - c1 * normalized_strain - c2
    for _ in range(20):
        if not (abs(error) > 10.0 * _EPS):
            break
        var base = 1.0 - pow(1.0 - normalized_strain, 2.0)
        next_strain = normalized_strain - (pow(base, power) - c1 * normalized_strain - c2) / (
            2.0 * power * pow(base, power - 1.0) * (1.0 - normalized_strain) - c1
        )
        if next_strain < 0.2:
            break
        if next_strain > 1.0:
            next_strain = 0.2
        normalized_strain = next_strain
        error = pow(1.0 - pow(1.0 - normalized_strain, 2.0), power) - c1 * normalized_strain - c2

    if next_strain < 0.2:
        var normalized_stress = 0.5 * (c2 / (1.0 - c1) + 1.0)
        var root = sqrt(1.0 - pow(normalized_stress, 1.0 / power))
        error = normalized_stress - c1 * (1.0 - root) - c2
        for _ in range(20):
            if not (abs(error) > 10.0 * _EPS):
                break
            var updated = normalized_stress - 2.0 * power * root * (
                normalized_stress - c1 * (1.0 - root) - c2
            ) / (2.0 * power * root - c1 * pow(normalized_stress, 1.0 / power - 1.0))
            normalized_stress = _fmin(updated, 1.0 - 1e-5)
            root = sqrt(1.0 - pow(normalized_stress, 1.0 / power))
            error = normalized_stress - c1 * (1.0 - root) - c2
        normalized_strain = _fmax(1.0 / c1 * (normalized_stress - c2), 0.0)
    var stress = (
        normalized_strain * (df - a.tangent * de) + a.tangent * (strain - a.strain) + a.stress
    )
    var slope = (
        2.0
        * power
        * pow(1.0 - pow(1.0 - normalized_strain, 2.0), power - 1.0)
        * (1.0 - normalized_strain)
    )
    if slope > _MAX:
        return _Point(strain, stress, a.tangent)
    var transformed = slope * ((df - b.tangent * de) * dt) / (a.tangent * de - df)
    return _Point(strain, stress, transformed * dt / (dt + transformed) + b.tangent)


def _nurbs(strain: Float64, a: _Point, b: _Point) -> _Point:
    var de = b.strain - a.strain
    var df = b.stress - a.stress
    var e = (strain - a.strain) / de
    var ei = (df - b.tangent * de) / ((a.tangent - b.tangent) * de)
    var root = sqrt(pow(ei, 2.0) + (1.0 - 2.0 * ei) * e)
    var u = (-ei + root) / (1.0 - 2.0 * ei)
    var fi = ei * a.tangent * de / df
    var f = 2.0 * u * (1.0 - u) * fi + pow(u, 2.0)
    var slope = ((1.0 - 2.0 * u) * fi + u) / root
    return _Point(strain, f * df + a.stress, df / de * slope)


def _bausch_nurbs(strain: Float64, a: _Point, b: _Point, factor: Float64) -> _Point:
    var dt = a.tangent - b.tangent
    if abs(dt) < _EPS:
        return _Point(strain, a.tangent * (strain - a.strain) + a.stress, a.tangent)
    if factor == 0.0:
        return _nurbs(strain, a, b)
    var de = b.strain - a.strain
    var characteristic = (b.stress - a.stress + a.tangent * a.strain - b.tangent * b.strain) / dt
    var x1 = factor * (2.0 - factor) * (characteristic - a.strain) / de
    var x2 = _fmin(1.0 - x1, 0.5)
    var e1 = x1 * de + a.strain
    var e2 = x2 * de + a.strain
    var p1 = _Point(e1, a.stress + a.tangent * (e1 - a.strain), a.tangent)
    var p2 = _Point(e2, b.stress + b.tangent * (e2 - b.strain), b.tangent)
    var midpoint = _nurbs(characteristic, p1, p2)
    var direction = _sign(de)
    if direction * strain <= direction * characteristic:
        return _nurbs(strain, a, midpoint)
    return _nurbs(strain, midpoint, b)


def _root_for_bezier(a: Float64, b: Float64, c: Float64, d: Float64) -> Float64:
    if abs(a) < abs(b) * 1e-6:
        var root = sqrt(pow(c, 2.0) - 4.0 * b * d)
        var first = (-c + root) / (2.0 * b)
        var second = (-c - root) / (2.0 * b)
        if 0.0 <= first and first <= 1.0:
            return first
        if 0.0 <= second and second <= 1.0:
            return second
        return nan[DType.float64]()
    var p = -b / (3.0 * a)
    var q = c / (3.0 * a) - pow(p, 2.0)
    var r = pow(p, 3.0) + (c * b - 3.0 * d * a) / (6.0 * pow(a, 2.0))
    var discriminant = pow(q, 3.0) + pow(r, 2.0)
    if abs(discriminant) < _EPS:
        var sign = 0.0 if abs(r) < _EPS else _sign(r)
        var root = sign * pow(sign * r, 1.0 / 3.0)
        var first = p + 2.0 * root
        var second = p - root
        if 0.0 <= first and first <= 1.0:
            return first
        if 0.0 <= second and second <= 1.0:
            return second
        return nan[DType.float64]()
    if discriminant > 0.0:
        var root = sqrt(discriminant)
        var positive = r + root
        var negative = r - root
        return (
            p
            + _sign(positive) * pow(abs(positive), 1.0 / 3.0)
            + _sign(negative) * pow(abs(negative), 1.0 / 3.0)
        )
    var angle = acos(r / sqrt(-pow(q, 3.0)))
    var scale = 2.0 * sqrt(-q)
    for i in range(3):
        var root = scale * cos((angle + Float64(i) * 6.283185307179586) / 3.0) + p
        if 0.0 <= root and root <= 1.0:
            return root
    return nan[DType.float64]()


def _bausch_bezier(strain: Float64, a: _Point, b: _Point, end_weight: Float64) -> _Point:
    var dt = a.tangent - b.tangent
    if abs(dt) < _EPS:
        return _Point(strain, a.tangent * (strain - a.strain) + a.stress, a.tangent)
    if abs(strain - a.strain) < _EPS:
        return a
    if abs(strain - b.strain) < _EPS:
        return b
    var de = b.strain - a.strain
    var df = b.stress - a.stress
    var e1 = a.strain + 0.9 * (df - b.tangent * de) / dt
    var e2 = b.strain + 0.9 * (df - a.tangent * de) / dt
    var f1 = a.stress + 0.9 * (a.tangent * b.tangent * (-de) + a.tangent * df) / dt
    var f2 = b.stress + 0.9 * (a.tangent * b.tangent * (-de) + b.tangent * df) / dt
    var d0 = a.strain - strain
    var d1 = e1 - strain
    var d2 = e2 - strain
    var d3 = b.strain - strain
    var t = _root_for_bezier(
        -d0 + 3.0 * 1.3 * d1 - 3.0 * 0.7 * d2 + end_weight * d3,
        3.0 * d0 - 6.0 * 1.3 * d1 + 3.0 * 0.7 * d2,
        -3.0 * d0 + 3.0 * 1.3 * d1,
        d0,
    )
    var v = 1.0 - t
    var basis: List[Float64] = [
        pow(v, 3.0),
        3.0 * t * pow(v, 2.0),
        3.0 * pow(t, 2.0) * v,
        pow(t, 3.0),
    ]
    var slope: List[Float64] = [
        -3.0 * pow(v, 2.0),
        -6.0 * t * v + 3.0 * pow(v, 2.0),
        -3.0 * pow(t, 2.0) + 6.0 * t * v,
        3.0 * pow(t, 2.0),
    ]
    var x: List[Float64] = [a.strain, e1, e2, b.strain]
    var y: List[Float64] = [a.stress, f1, f2, b.stress]
    var w: List[Float64] = [1.0, 1.3, 0.7, end_weight]
    var stress_num = 0.0
    var stress_den = 0.0
    var dy = 0.0
    var dw = 0.0
    var dx = 0.0
    var bx = 0.0
    for i in range(4):
        stress_num += basis[i] * y[i] * w[i]
        stress_den += basis[i] * w[i]
        dy += slope[i] * y[i] * w[i]
        dw += slope[i] * w[i]
        dx += slope[i] * x[i] * w[i]
        bx += basis[i] * x[i] * w[i]
    return _Point(
        strain,
        stress_num / stress_den,
        (dy * stress_den - stress_num * dw) / (dx * stress_den - bx * dw),
    )


def _determine(
    h: SteelDRCHistory,
    mut step: _Step,
    strain: Float64,
    sign: Float64,
    index: Int,
    unloading: Float64,
) -> _Point:
    if step.fracture == -1:
        return _Point(strain, 0.0, 0.0)
    if step.sides[0].shift == 0.0 and step.sides[1].shift == 0.0:
        return h.skeleton(strain, step)
    var d = Float64(step.direction)
    var last = 0 if step.direction == 1 else 1
    if d * step.reversal.strain < d * strain and d * strain < d * step.sides[last].unloading.strain:
        return _Point(
            strain, unloading * (strain - step.reversal.strain) + step.reversal.stress, unloading
        )
    var side = step.sides[index]
    var rejoins = not isnan(side.rejoin.strain)
    if (rejoins and sign * strain > sign * side.rejoin.strain) or (
        not isnan(side.ultimate.strain) and sign * strain > sign * side.ultimate.strain
    ):
        return h.skeleton(strain - side.shift, step)
    var begin = _Point(side.unloading.strain, side.unloading.stress, unloading)
    var delta = side.reversal.strain - side.unloading.strain
    if (
        sign * (side.unloading.stress + side.reversal.tangent * delta) > sign * side.reversal.stress
        or sign * (side.unloading.stress + unloading * delta) < sign * side.reversal.stress
    ) and step.hardening:
        return h.bausch(step, strain, begin, side.ultimate, sign, index, True, side.major)
    if (sign * strain > sign * side.reversal.strain or side.mode == 1) and not rejoins:
        begin = _Point(side.major.strain, side.major.stress, unloading)
        return h.bausch(step, strain, begin, side.ultimate, sign, index, True, side.major)
    return h.bausch(
        step,
        strain,
        begin,
        side.rejoin if rejoins else side.reversal,
        sign,
        index,
        False,
        side.major,
    )


def _updated_ultimate(
    h: SteelDRCHistory, mut step: _Step, target: Float64, shift: Float64
) -> _Point:
    var fracture = step.fracture
    var point = h.skeleton(target - shift, step)
    step.fracture = fracture
    return _Point(target, point.stress, _fmax(point.tangent, 0.0))


def _first_major_reversal(
    h: SteelDRCHistory,
    step: _Step,
    old_side: _Side,
    sign: Float64,
    previous_index: Int,
    unloading: Float64,
) -> Tuple[_Point, _Point]:
    var lower = old_side.shift
    var upper = old_side.shift - sign * h.ultimate.stress / unloading
    var strain = 0.5 * (lower + upper)
    var beginning = _Point(strain, unloading * (strain - old_side.shift), unloading)
    var reversal = step.reversal
    var trial = h.bausch(
        step, reversal.strain, beginning, old_side.ultimate, -sign, previous_index, True, beginning
    )
    var difference = -sign * (reversal.stress - trial.stress)
    var delta = abs((reversal.stress - trial.stress) / reversal.stress)
    if abs(reversal.stress) > _EPS:
        while delta > 1e-8 and abs(upper - lower) > 1e-8:
            if difference > 0.0:
                lower = strain
                strain = 0.5 * (strain + upper)
            else:
                upper = strain
                strain = 0.5 * (lower + strain)
            beginning = _Point(strain, unloading * (strain - old_side.shift), unloading)
            trial = h.bausch(
                step,
                reversal.strain,
                beginning,
                old_side.ultimate,
                -sign,
                previous_index,
                True,
                beginning,
            )
            difference = -sign * (reversal.stress - trial.stress)
            delta = abs((reversal.stress - trial.stress) / reversal.stress)
    return (beginning, _Point(reversal.strain, trial.stress, trial.tangent))


def _reverse(
    h: SteelDRCHistory, mut step: _Step, sign: Float64, index: Int, unloading: Float64
) -> Float64:
    var prev = step.natural
    if (
        step.sides[0].shift == 0.0
        and step.sides[1].shift == 0.0
        and abs(prev.strain) <= h.yield_strain
    ):
        return unloading
    var last = 0 if step.direction == 1 else 1
    var d = Float64(step.direction)
    if (
        d * step.reversal.strain < d * prev.strain
        and d * prev.strain < d * step.sides[last].unloading.strain
    ):
        return unloading
    var previous_index = 1 - index
    var current = step.sides[index]
    var previous = step.sides[previous_index]
    var modulus = unloading
    step.reversal = prev
    step.direction = Int(sign)
    var force_change = sign * h.unloading_length * h.yield_stress
    var offset = sign * (prev.stress / modulus - prev.strain)
    if offset > step.maximum_shift:
        step.maximum_shift = offset
        modulus = h.stiffness * (0.82 + 1.0 / (5.55 + 1000.0 * offset))
    current.unloading = _Point(
        prev.strain + force_change / modulus, prev.stress + force_change, modulus
    )
    if not step.hardening and not isnan(previous.rejoin.strain):
        if sign * prev.strain > sign * previous.rejoin.strain:
            step.sides[index] = current
            return modulus
        if sign * prev.strain <= sign * previous.rejoin.strain:
            previous.rejoin = prev
            current.shift = prev.strain - prev.stress / modulus
            var rejoin = current.shift + previous.shift - prev.strain
            var ultimate = sign * h.ultimate.strain + current.shift
            var target = h.skeleton(ultimate - current.shift, step)
            current.ultimate = _Point(ultimate, target.stress, target.tangent)
            step.hardening = False
            target = h.skeleton(rejoin - current.shift, step)
            current.rejoin = _Point(rejoin, target.stress, target.tangent)
            step.sides[index] = current
            step.sides[previous_index] = previous
            return modulus

    var no_rejoin = nan[DType.float64]()
    var shift = prev.strain - prev.stress / modulus
    if not isnan(previous.rejoin.strain) and step.hardening:
        previous.rejoin.strain = prev.strain
        current.rejoin.strain = no_rejoin
        current.shift = shift
        if -sign * (prev.strain - previous.shift) > h.ultimate.strain:
            previous.ultimate = _Point(prev.strain, prev.stress, _fmax(prev.tangent, 0.0))
        var amplitude = -sign * (previous.ultimate.strain - previous.shift)
        current.ultimate = _updated_ultimate(
            h, step, current.shift + sign * amplitude, current.shift
        )
        step.sides[index] = current
        step.sides[previous_index] = previous
        var first = _first_major_reversal(h, step, previous, sign, previous_index, modulus)
        previous.major = first[0]
        previous.reversal = first[1]
        current.major = current.unloading
        current.mode = 1
        previous.mode = -1
    elif (
        sign * shift < sign * current.shift
        or sign * (current.reversal.stress - prev.stress)
        > 2.0 * h.unloading_length * h.yield_stress
        or (sign * prev.strain < sign * previous.reversal.strain and previous.mode == -1)
    ):
        current.rejoin.strain = no_rejoin
        previous.rejoin.strain = no_rejoin
        if -sign * prev.strain > -sign * previous.ultimate.strain:
            previous.ultimate = _Point(prev.strain, prev.stress, _fmax(prev.tangent, 0.0))
        if sign * shift < sign * current.shift:
            current.shift = shift
        previous.reversal = prev
        current.major = current.unloading
        if -sign * (previous.ultimate.strain - previous.shift) > sign * (
            current.ultimate.strain - current.shift
        ):
            var target = current.shift + previous.shift - previous.ultimate.strain
            current.ultimate = _updated_ultimate(h, step, target, current.shift)
        current.mode = 1
        previous.mode = -1
    elif previous.mode == 1 or sign * prev.strain < sign * previous.reversal.strain:
        current.rejoin.strain = no_rejoin
        previous.rejoin.strain = no_rejoin
        previous.reversal = prev
        previous.mode = 0

    step.sides[index] = current
    step.sides[previous_index] = previous
    return modulus


def steel_drc_trial(
    mut history: SteelDRCHistory, strain: Float64, strain_rate: Float64
) -> Tuple[Float64, Float64]:
    var step = history.reset_trial()
    if abs(step.strain - strain) >= _EPS:
        var natural = _natural(strain)
        var difference = natural - step.natural.strain
        var sign = 1.0 if difference > 0.0 else -1.0
        var index = 0 if difference > 0.0 else 1
        var unloading = history.stiffness * (0.82 + 1.0 / (5.55 + 1000.0 * abs(step.maximum_shift)))
        if (step.natural.strain - step.reversal.strain) * difference < 0.0:
            unloading = _reverse(history, step, sign, index, unloading)
        var response = _determine(history, step, natural, sign, index, unloading)
        step.natural = _Point(natural, response.stress, response.tangent)
        step.strain = strain
        step.stress = response.stress / exp(natural)
        step.tangent = (response.tangent - response.stress) * exp(-2.0 * natural)
        if abs(strain_rate) > 1e-10:
            step.stress += (
                _sign(strain_rate)
                * history.viscosity
                * pow(abs(strain_rate), history.viscosity_exponent)
            )
    history.trial = step^
    return (history.trial.stress, history.tangent())
