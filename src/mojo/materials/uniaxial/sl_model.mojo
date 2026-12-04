from std.math import exp, log, pow

comptime _ELASTIC = 1
comptime _YIELD_TENSION = 2
comptime _YIELD_COMPRESSION = 3
comptime _BUCKLING = 4
comptime _DESCENDING = 5
comptime _TENSION_UNLOAD = 6
comptime _TENSION_RELOAD = 7
comptime _TENSION_HARDEN = 8
comptime _COMPRESSION_UNLOAD = 9
comptime _COMPRESSION_RELOAD = 10
comptime _FAILED = 1000


@fieldwise_init
struct _Point(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64


@fieldwise_init
struct _Compression(ImplicitlyCopyable, Movable):
    var slope: Float64
    var hardening: Float64
    var softening: Float64
    var residual_slope: Float64
    var hardening_intercept: Float64
    var softening_intercept: Float64
    var residual_intercept: Float64
    var yield_point: _Point
    var peak: _Point
    var softening_end: _Point
    var residual_end: Float64


@fieldwise_init
struct _Tension(ImplicitlyCopyable, Movable):
    var slope: Float64
    var yield_point: _Point
    var peak: _Point
    var reload_slope: Float64
    var reload_end: Float64


struct _Properties(ImplicitlyCopyable, Movable):
    var stiffness: Float64
    var yield_stress: Float64
    var hardening: Float64
    var recovery: Float64
    var saturation: Float64
    var saturation_rate: Float64
    var yield_degradation: Float64
    var modulus_degradation: Float64
    var energy_limit: Float64
    var energy_exponent: Float64
    var compression: _Compression

    def __init__(out self, parameters: List[Float64]):
        var e = parameters[1]
        var fy = parameters[2]
        self.stiffness = e
        self.yield_stress = fy
        self.hardening = parameters[3]
        self.recovery = parameters[4]
        self.saturation = parameters[5]
        self.saturation_rate = parameters[6]
        self.yield_degradation = parameters[12]
        self.modulus_degradation = parameters[13]
        self.energy_limit = parameters[14]
        self.energy_exponent = parameters[15]
        var ey = fy / e
        var cap = -1.0 * (parameters[7] / fy) * fy
        var xc = -1.0 * (parameters[8] / ey) * ey
        var h = (cap + fy) / (xc - (-fy / e))
        var k = (parameters[9] / e) * e
        var r = (parameters[10] / e) * e
        var fd = parameters[11] / parameters[7] * cap
        var xd = xc - (cap - fd) / k
        var bh = -fy - h * (-fy / e)
        var bk = cap - k * xc
        var br = fd - r * xd
        self.compression = _Compression(
            e, h, k, r, bh, bk, br, _Point(-fy / e, -fy), _Point(xc, cap), _Point(xd, fd), -br / r
        )


struct _Step(ImplicitlyCopyable, Movable):
    var status: Int
    var engineering: _Point
    var natural: _Point
    var tangent: Float64
    var evaluated_strain: Float64
    var true_plastic: Float64
    var plastic: Float64
    var accumulated_plastic: Float64
    var backstress: Float64
    var yield_stress: Float64
    var yield_strain_positive: Float64
    var yield_strain_negative: Float64
    var reference_strain: Float64
    var compression: _Compression
    var tension: _Tension
    var capacity_factor: Float64
    var residual_factor: Float64
    var reload_factor: Float64
    var energy: Float64

    def __init__(out self, p: _Properties):
        self.engineering = _Point(0.0, 0.0)
        self.natural = _Point(0.0, 0.0)
        self.status = _ELASTIC
        self.tangent = 0.0
        self.evaluated_strain = 0.0
        self.true_plastic = 0.0
        self.plastic = 0.0
        self.accumulated_plastic = 0.0
        self.backstress = 0.0
        self.yield_stress = p.yield_stress
        self.yield_strain_positive = p.yield_stress / p.stiffness
        self.yield_strain_negative = -p.yield_stress / p.stiffness
        self.reference_strain = 0.0
        self.capacity_factor = 1.0
        self.residual_factor = 1.0
        self.reload_factor = 1.0
        self.energy = 0.0
        var c = p.compression
        c.peak.strain = -(c.softening_intercept - c.hardening_intercept) / (
            c.softening - c.hardening
        )
        c.peak.stress = c.softening * c.peak.strain + c.softening_intercept
        c.softening_end.strain = (
            c.peak.strain - (c.peak.stress - c.softening_end.stress) / c.softening
        )
        c.residual_intercept = c.softening_end.stress - c.residual_slope * c.softening_end.strain
        c.residual_end = -c.residual_intercept / c.residual_slope
        c.softening_intercept = c.peak.stress - c.softening * c.peak.strain
        c.hardening_intercept = c.peak.stress - c.hardening * c.peak.strain
        c.yield_point = _Point(
            c.hardening_intercept / (c.slope - c.hardening),
            c.slope * c.hardening_intercept / (c.slope - c.hardening),
        )
        self.compression = c
        self.tension = _Tension(
            p.stiffness,
            _Point(p.yield_stress / p.stiffness, p.yield_stress),
            _Point(c.peak.strain, p.yield_stress),
            p.stiffness,
            c.peak.strain,
        )


def _secant(current: _Point, previous: _Point) -> Float64:
    return (current.stress - previous.stress) / (current.strain - previous.strain)


def _hardening(mut t: _Step, p: _Properties, delta: Float64, direction: Float64):
    for _ in range(5):
        var change = (
            p.hardening / t.yield_stress * (t.natural.stress - t.backstress) * delta
            - p.recovery * t.backstress * delta
        )
        t.backstress += direction * change
        t.accumulated_plastic += abs(delta)
        t.yield_stress = p.yield_stress + p.saturation * (
            1.0 - exp(-p.saturation_rate * t.accumulated_plastic)
        )
        t.natural.stress = t.backstress + direction * t.yield_stress


def _pre_buckling(mut t: _Step, p: _Properties, last: _Step):
    var e = t.natural.strain
    var descending = e <= last.natural.strain
    if t.status == _YIELD_TENSION and e == last.natural.strain:
        descending = False
    if descending:
        t.status = (
            _ELASTIC if e >= t.yield_strain_negative
            and last.status != _YIELD_COMPRESSION else _YIELD_COMPRESSION
        )
    else:
        t.status = (
            _ELASTIC if e <= t.yield_strain_positive
            and last.status != _YIELD_TENSION else _YIELD_TENSION
        )
    if t.status == _ELASTIC:
        t.natural.stress = (e - t.true_plastic) * p.stiffness
        t.engineering.stress = t.natural.stress / exp(e)
        t.tangent = p.stiffness
    else:
        var direction = 1.0 if t.status == _YIELD_TENSION else -1.0
        t.true_plastic = e - t.natural.stress / p.stiffness
        _hardening(t, p, (t.true_plastic - last.true_plastic) / 5.0, direction)
        t.engineering.stress = t.natural.stress / exp(e)
        t.plastic = t.engineering.strain - t.engineering.stress / p.stiffness
        t.tangent = _secant(t.engineering, last.engineering)
        if t.status == _YIELD_TENSION:
            t.yield_strain_positive = e
            t.yield_strain_negative = e - 2.0 * t.yield_stress / p.stiffness
        else:
            t.yield_strain_positive = e + 2.0 * t.yield_stress / p.stiffness
            t.yield_strain_negative = e

    if (
        descending
        and last.status != _YIELD_TENSION
        and t.engineering.stress < t.compression.peak.stress
    ):
        ref c = t.compression
        c.peak.strain = last.engineering.strain + (
            t.engineering.strain - last.engineering.strain
        ) / (t.engineering.stress - last.engineering.stress) * (
            c.peak.stress - last.engineering.stress
        )
        c.softening_end.strain = (
            c.peak.strain - (c.peak.stress - c.softening_end.stress) / c.softening
        )
        c.residual_intercept = c.softening_end.stress - c.residual_slope * c.softening_end.strain
        c.residual_end = -c.residual_intercept / c.residual_slope
        t.tension.peak = _Point(c.peak.strain, p.yield_stress)
        t.reference_strain = c.peak.strain - p.compression.peak.strain
        c.yield_point.strain = t.reference_strain - p.yield_stress / p.stiffness
        t.status = _BUCKLING


def _post_buckling(mut t: _Step, p: _Properties, previous: _Point):
    var x = t.engineering.strain
    ref c = t.compression
    ref tension = t.tension
    if x < previous.strain:
        if c.yield_point.strain < x:
            t.status = _COMPRESSION_UNLOAD
            t.engineering.stress = c.yield_point.stress - c.slope * (c.yield_point.strain - x)
        elif c.peak.strain < x and x <= c.yield_point.strain:
            t.status = _COMPRESSION_RELOAD
            t.engineering.stress = c.yield_point.stress + c.hardening * (x - c.yield_point.strain)
        elif c.softening_end.strain < x and x <= c.peak.strain:
            t.status = _BUCKLING
            t.engineering.stress = c.peak.stress + c.softening * (x - c.peak.strain)
        elif c.residual_end < x and x <= c.softening_end.strain:
            t.status = _DESCENDING
            t.engineering.stress = c.residual_slope * x + c.residual_intercept
        elif x <= c.residual_end:
            t.status = _FAILED
            t.engineering.stress = -0.0001
        t.tangent = 1e-10 if t.status == _FAILED else _secant(t.engineering, previous)
        t.plastic = x - t.engineering.stress / tension.slope
    elif x > previous.strain:
        if x < tension.yield_point.strain:
            t.status = _TENSION_UNLOAD
            t.engineering.stress = tension.yield_point.stress - tension.slope * (
                tension.yield_point.strain - x
            )
        elif tension.yield_point.strain <= x and x < tension.reload_end:
            t.status = _TENSION_RELOAD
            t.engineering.stress = tension.yield_point.stress + tension.reload_slope * (
                x - tension.yield_point.strain
            )
        elif tension.reload_end <= x:
            t.status = _TENSION_HARDEN
            var start = (
                tension.reload_end if log(1.0 + previous.strain)
                < log(1.0 + tension.reload_end) else previous.strain
            )
            var delta = (t.natural.strain - log(1.0 + start)) / 5.0
            t.natural.stress = previous.stress * (1.0 + start)
            _hardening(t, p, delta, 1.0)
            t.engineering.stress = t.natural.stress / exp(t.natural.strain)
        t.tangent = _secant(t.engineering, previous)
        t.plastic = x - t.engineering.stress / c.slope


def _unloading_slope(p: _Properties, d: Float64) -> Float64:
    if d > 0.0:
        var k = p.stiffness * (p.modulus_degradation / (p.modulus_degradation + d))
        return p.stiffness if k > p.stiffness else k
    return p.stiffness


def _compression_update(mut t: _Step, p: _Properties):
    var initial = p.compression
    ref c = t.compression
    var x = t.engineering.strain
    var f = t.engineering.stress
    c.slope = _unloading_slope(p, t.tension.peak.strain - x)
    c.hardening_intercept = initial.hardening_intercept * t.capacity_factor
    c.softening_intercept = initial.softening_intercept * t.capacity_factor
    c.yield_point = _Point(
        c.hardening_intercept / (p.stiffness - initial.hardening),
        p.stiffness * c.hardening_intercept / (p.stiffness - initial.hardening),
    )
    c.hardening = initial.hardening * t.capacity_factor
    c.hardening_intercept = c.yield_point.stress - c.hardening * c.yield_point.strain
    c.peak.strain = -(c.softening_intercept - c.hardening_intercept) / (
        initial.softening - c.hardening
    )
    c.peak.stress = initial.softening * c.peak.strain + c.softening_intercept
    c.softening = initial.softening * t.capacity_factor
    c.softening_intercept = c.peak.stress - c.softening * c.peak.strain
    c.residual_slope = initial.residual_slope * t.capacity_factor
    c.residual_intercept = initial.residual_intercept * t.residual_factor
    c.residual_end = -c.residual_intercept / c.residual_slope
    c.softening_end.strain = -(c.residual_intercept - c.softening_intercept) / (
        c.residual_slope - c.softening
    )
    c.softening_end.stress = c.softening * c.softening_end.strain + c.softening_intercept
    var offset = x - f / c.slope
    if t.reference_strain >= offset:
        offset = t.reference_strain
    else:
        t.reference_strain = offset
    c.yield_point.strain += offset
    c.peak.strain += offset
    c.softening_end.strain += offset
    c.residual_end += offset
    c.residual_intercept = c.softening_end.stress - c.residual_slope * c.softening_end.strain
    c.softening_intercept = c.softening_end.stress - c.softening * c.softening_end.strain
    c.hardening_intercept = c.peak.stress - c.hardening * c.peak.strain


def _compression_intersection(mut t: _Step, p: _Properties):
    var x = t.engineering.strain
    var f = t.engineering.stress
    ref c = t.compression
    var collapsed = c.peak.strain < c.softening_end.strain
    if collapsed:
        c.yield_point.strain = -(p.stiffness * t.reference_strain - c.residual_intercept) / (
            p.stiffness - c.residual_slope
        )
        c.yield_point.stress = p.stiffness * (c.yield_point.strain - t.reference_strain)
        c.peak = c.yield_point
        c.softening_end = c.yield_point
    var intercept = f - c.slope * x
    var upper = x - (f - c.peak.stress) / c.slope
    var lower = x - (f - c.softening_end.stress) / c.slope
    var end = x - f / c.slope
    if c.peak.strain <= upper:
        if not collapsed:
            c.yield_point.strain = -(intercept - c.hardening_intercept) / (c.slope - c.hardening)
            c.yield_point.stress = c.slope * c.yield_point.strain + intercept
        else:
            c.yield_point.strain = -(intercept - c.residual_intercept) / (
                c.slope - c.residual_slope
            )
            c.yield_point.stress = c.slope * c.yield_point.strain + intercept
            c.softening_end.stress = c.yield_point.stress
            c.hardening_intercept = c.yield_point.stress - c.hardening * c.yield_point.strain
            c.peak.strain = -(c.hardening_intercept - c.residual_intercept) / (
                c.hardening - c.residual_slope
            )
            c.peak.stress = c.hardening * c.peak.strain + c.hardening_intercept
            c.softening_end.strain = c.peak.strain
    elif upper < c.peak.strain and c.softening_end.strain <= lower:
        c.yield_point.strain = -(intercept - c.softening_intercept) / (c.slope - c.softening)
        c.yield_point.stress = c.slope * c.yield_point.strain + intercept
        c.hardening_intercept = c.yield_point.stress - c.hardening * c.yield_point.strain
        var first = -(c.hardening_intercept - c.softening_intercept) / (c.hardening - c.softening)
        var second = -(c.hardening_intercept - c.residual_intercept) / (
            c.hardening - c.residual_slope
        )
        c.peak.strain = first if first < second else second
        c.peak.stress = c.hardening * c.peak.strain + c.hardening_intercept
    elif lower < c.softening_end.strain and c.residual_end <= end:
        c.yield_point.strain = -(intercept - c.residual_intercept) / (c.slope - c.residual_slope)
        c.yield_point.stress = c.slope * c.yield_point.strain + intercept
        c.hardening_intercept = c.yield_point.stress - c.hardening * c.yield_point.strain
        c.peak.strain = -(c.hardening_intercept - c.residual_intercept) / (
            c.hardening - c.residual_slope
        )
        c.peak.stress = c.hardening * c.peak.strain + c.hardening_intercept
        c.softening_end.strain = c.peak.strain
    if f > t.tension.peak.stress:
        t.tension.peak = t.engineering


def _yield_on_tension(p: _Properties, distance: Float64, reduce: Bool) -> Float64:
    var limit = p.yield_stress * 0.999999
    if reduce:
        var stress = p.yield_stress * (p.yield_degradation / (p.yield_degradation + distance))
        return limit if stress > limit else stress
    return limit


def _tension_update(mut t: _Step, p: _Properties):
    ref tension = t.tension
    var x = t.engineering.strain
    var d = tension.peak.strain - x
    tension.slope = _unloading_slope(p, d)
    var stress = _yield_on_tension(p, d, x < tension.peak.strain)
    var strain = x + (stress - t.engineering.stress) / tension.slope
    for _ in range(20):
        var next_stress = _yield_on_tension(p, d, strain < tension.peak.strain)
        var change = next_stress - stress
        stress = next_stress
        strain += change / tension.slope
        if abs(change) < 1e-5:
            break
    tension.yield_point = _Point(strain, stress)
    var slope = (tension.peak.stress - stress) / (tension.peak.strain - strain)
    tension.reload_slope = slope * t.reload_factor
    tension.reload_end = strain + (tension.peak.stress - stress) / tension.reload_slope
    var natural_stress = tension.peak.stress * (1.0 + tension.reload_end)
    t.backstress = natural_stress - t.yield_stress


def _degrade(factor: Float64, energy: Float64, limit: Float64, exponent: Float64) -> Float64:
    if limit < 0.0 or energy > limit:
        return factor
    return factor * (1.0 - pow(energy / limit, exponent))


struct SLModelHistory(ImplicitlyCopyable, Movable):
    var data: _Properties
    var trial: _Step
    var committed: _Step

    def __init__(out self, values: List[Float64]):
        self.data = _Properties(values)
        self.trial = _Step(self.data)
        self.committed = self.trial

    def evaluate(mut self, x: Float64) -> Tuple[Float64, Float64]:
        var t = self.committed
        var p = self.data
        t.engineering.strain = x
        t.natural.strain = log(1.0 + x)
        if abs(x - self.committed.engineering.strain) < 1e-18 and x != 0.0:
            self.trial = t
            return (t.engineering.stress, t.tangent)
        var last = self.committed
        last.engineering.strain = last.evaluated_strain
        last.natural.strain = log(1.0 + last.evaluated_strain)
        t.evaluated_strain = x
        if t.status < _BUCKLING:
            _pre_buckling(t, p, last)
        if t.status >= _BUCKLING and t.status < _FAILED:
            _post_buckling(t, p, last.engineering)
        elif t.status == _FAILED:
            t.engineering.stress = -0.00001
            t.tangent = 1e-10

        var energy = 0.0
        if t.status >= _BUCKLING and t.status != _FAILED:
            energy = (
                abs(t.plastic - last.plastic)
                * abs(t.engineering.stress + last.engineering.stress)
                / 2.0
            )
        var limit = p.energy_limit * p.yield_stress
        var long_limit = (p.energy_limit * 3.0) * p.yield_stress
        t.capacity_factor = _degrade(t.capacity_factor, energy, limit - t.energy, p.energy_exponent)
        t.residual_factor = _degrade(
            t.residual_factor, energy, long_limit - t.energy, p.energy_exponent
        )
        t.reload_factor = _degrade(
            t.reload_factor, energy, long_limit - t.energy, p.energy_exponent
        )
        t.energy += energy

        if t.status in [_BUCKLING, _DESCENDING, _COMPRESSION_RELOAD]:
            _tension_update(t, p)
        elif t.status in [_TENSION_RELOAD, _TENSION_HARDEN]:
            _compression_update(t, p)
            _compression_intersection(t, p)
        elif t.status == _COMPRESSION_UNLOAD:
            ref tension = t.tension
            tension.slope = t.compression.slope
            var elastic = t.engineering.stress - tension.slope * t.engineering.strain
            var offset = tension.peak.stress - tension.reload_end * tension.reload_slope
            var strain = -(elastic - offset) / (tension.slope - tension.reload_slope)
            tension.yield_point = _Point(strain, tension.slope * strain + elastic)
        elif t.status == _TENSION_UNLOAD:
            t.compression.slope = t.tension.slope
            _compression_intersection(t, p)
        self.trial = t
        return (t.engineering.stress, t.tangent)

    def commit(mut self):
        self.committed = self.trial

    def revert(mut self):
        self.trial = self.committed
