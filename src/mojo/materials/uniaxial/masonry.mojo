from std.math import pow, sqrt

comptime _EPS = 2.220446049250313e-16


@fieldwise_init
struct _Point(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64
    var tangent: Float64


struct _Parameters(ImplicitlyCopyable, Movable):
    var compression: Float64
    var tension: Float64
    var peak: Float64
    var ultimate: Float64
    var closure: Float64
    var stiffness: Float64
    var length: Float64
    var area: Float64
    var cracked_area: Float64
    var area_start: Float64
    var area_end: Float64
    var change_strain_factor: Float64
    var inner_reloading_factor: Float64
    var plastic_strain_factor: Float64
    var change_stress_factor: Float64
    var unload_factor: Float64
    var plastic_unload_factor: Float64
    var plastic_reload_factor: Float64
    var unload_exponent: Float64
    var inner_exponent: Float64
    var envelope: Int
    var tensile_model: Bool

    def __init__(out self, values: List[Float64], tensile_model: Bool):
        self.compression = values[0]
        self.tension = values[1]
        self.peak = values[2]
        self.ultimate = values[3]
        self.closure = values[4]
        self.stiffness = values[5]
        self.length = 1.0 if tensile_model else values[6]
        self.area = values[7]
        self.cracked_area = values[8]
        self.area_start = values[9]
        self.area_end = values[10]
        self.change_strain_factor = values[11]
        self.inner_reloading_factor = values[12]
        self.plastic_strain_factor = values[13]
        self.change_stress_factor = values[14]
        self.unload_factor = values[15]
        self.plastic_unload_factor = values[16]
        self.plastic_reload_factor = values[17]
        self.unload_exponent = values[18]
        self.inner_exponent = values[19]
        self.envelope = Int(values[20])
        self.tensile_model = tensile_model


struct _Step(ImplicitlyCopyable, Movable):
    var rule: Int
    var virgin: Bool
    var cycles: Int
    var unloading: _Point
    var reloading: _Point
    var change: _Point
    var first: _Point
    var second: _Point
    var inner_unload: Float64
    var plastic_strain: Float64
    var tensile_strength: Float64
    var tension_peak: Float64
    var tension_started: Bool
    var point: _Point
    var deformation: Float64
    var force: Float64
    var tangent: Float64

    def __init__(out self, data: _Parameters):
        var unload = data.unload_factor * data.stiffness
        var zero = _Point(0.0, 0.0, 0.0)
        self.rule = 3
        self.virgin = True
        self.cycles = 1
        self.unloading = _Point(0.0, 0.0, unload)
        self.reloading = _Point(0.0, 0.0, unload)
        self.change = zero
        self.first = zero
        self.second = zero
        self.inner_unload = 0.0
        self.plastic_strain = 0.0
        self.tensile_strength = data.tension
        self.tension_peak = 0.0
        self.tension_started = False
        self.point = _Point(0.0, 0.0, data.stiffness)
        self.deformation = 0.0
        self.force = 0.0
        self.tangent = data.area * data.stiffness / data.length

    def update_response(mut self, response: _Point):
        self.point.stress = response.stress
        self.point.tangent = response.tangent

    def near_zero(mut self):
        self.point.stress = 1e-20
        self.point.tangent = 1e-20


def _sargin(strain: Float64, p: _Parameters) -> _Point:
    if (strain > p.peak and p.envelope == 1) or (strain > p.ultimate and p.envelope == 2):
        var a1 = p.stiffness * p.peak / p.compression
        var a2 = 1.0 - a1 * p.peak / p.ultimate
        var x = strain / p.peak
        var denominator = 1.0 + (a1 - 2.0) * x + a2 * pow(x, 2.0)
        var stress = p.compression * (a1 * x + (a2 - 1.0) * pow(x, 2.0)) / denominator
        var slope = (
            p.compression
            / p.peak
            * (a1 + 2.0 * (a2 - 1.0) * x + (2.0 - a1 - 2.0 * a2) * pow(x, 2.0))
        )
        return _Point(strain, stress, max(slope / pow(denominator, 2.0), 0.0))
    if p.envelope == 1:
        var span = p.ultimate - p.peak
        var stress = min(p.compression * (1.0 - pow((strain - p.peak) / span, 2.0)), 0.0)
        var tangent = -2.0 * p.compression * (strain - p.peak) / pow(span, 2.0)
        return _Point(strain, stress, tangent)
    return _Point(strain, 0.0, 0.0)


def _secant(first: _Point, second: _Point) -> Float64:
    return (second.stress - first.stress) / (second.strain - first.strain)


def _cycle(strain: Float64, first: _Point, second: _Point) -> _Point:
    var secant = _secant(first, second)
    var b1 = first.tangent / secant
    var b3 = 2.0 - second.tangent / secant * (1.0 + b1)
    var b2 = b1 - b3
    var x = (strain - first.strain) / (second.strain - first.strain)
    var top = b1 * x + pow(x, 2.0)
    var bottom = 1.0 + b2 * x + b3 * pow(x, 2.0)
    var stress = first.stress + (second.stress - first.stress) * top / bottom
    var tangent = secant * ((b1 + 2.0 * x) * bottom - top * (b2 + 2.0 * b3 * x)) / pow(bottom, 2.0)
    return _Point(strain, stress, tangent)


def _plastic_unload(mut t: _Step, p: _Parameters):
    var u = t.unloading.strain
    var s = t.unloading.stress
    var f = p.plastic_strain_factor * abs(p.compression)
    t.plastic_strain = u - (u - f / p.stiffness) * s / (s - f)
    if t.plastic_strain > p.peak and t.plastic_strain <= 0.0 and t.tensile_strength != 0.0:
        t.tensile_strength = max(p.tension * (1.0 - t.plastic_strain / p.peak), 0.0)
    else:
        t.tensile_strength = 0.0


def _set_unload(
    mut t: _Step, p: _Parameters, previous: _Point, tangent: Float64, store_plastic: Bool
):
    t.rule = 2
    t.first = _Point(previous.strain, previous.stress, tangent)
    var x = max(previous.strain - 1.5 * previous.stress / tangent, t.plastic_strain)
    if store_plastic:
        t.plastic_strain = x
    t.second = _Point(x, 0.0, 0.0)
    var e = (
        p.plastic_unload_factor
        * p.stiffness
        / pow(1.0 + t.unloading.strain / p.peak, p.unload_exponent)
    )
    t.second.tangent = min(e, 0.5 * _secant(t.first, t.second))


def _reloading_point(mut t: _Step, p: _Parameters, previous: _Point):
    var r = t.reloading.strain
    if t.inner_unload < t.plastic_strain:
        var limit = min(previous.strain, t.plastic_strain)
        r += (
            p.inner_reloading_factor
            * (t.inner_unload - limit)
            / pow(Float64(t.cycles), p.inner_exponent)
        )
        t.cycles += 1
    t.reloading = _sargin(r, p)
    var unloading = t.unloading
    var b = t.plastic_strain + p.change_strain_factor * (
        unloading.strain - unloading.stress / unloading.tangent - t.plastic_strain
    )
    var k = unloading.stress / (unloading.strain - b)
    var f = min(
        p.change_stress_factor * t.reloading.stress / pow(Float64(t.cycles), 0.4),
        0.5 * t.reloading.stress,
    )
    t.change = _Point(b + f / k, f, k)


def _first_compression(mut t: _Step, p: _Parameters):
    t.rule = 1
    t.virgin = False
    t.update_response(_sargin(t.point.strain, p))


def _tension(mut t: _Step, p: _Parameters):
    var x = t.point.strain
    var peak = p.tension / p.stiffness
    var ultimate = max(p.closure, 5.0 * peak)
    t.tension_peak = max(t.tension_peak, peak)
    var previous = t.tension_peak
    if ultimate - peak == 0.0:
        ultimate *= 0.95
    var force = p.tension * (ultimate - previous) / (ultimate - peak)
    var plastic = t.plastic_strain
    if x > 0.0 and x < peak and not t.tension_started:
        t.point.tangent = p.stiffness
        t.point.stress = p.stiffness * x
        t.tension_started = True
    elif x > 0.0 and x < ultimate and x >= peak:
        if previous == plastic:
            previous *= 1.05
        var slope = force / (previous - plastic)
        t.point.tangent = slope
        t.point.stress = min(slope * (x - plastic), p.tension / (1.0 + sqrt(800.0 * (x - peak))))
        t.tension_started = True
        t.tension_peak = max(x, previous)
    elif x < 0.0 and x > p.peak:
        if abs(plastic) > abs(p.peak):
            plastic = p.peak
        var slope = force / (previous - plastic)
        t.point.stress = slope * (x - plastic)
        t.point.tangent = slope
        t.tension_started = True
    elif x > 0.0 and x < peak and t.tension_started:
        var slope = force / (previous - plastic)
        t.point.stress = slope * (x - plastic)
        t.point.tangent = slope
    else:
        t.near_zero()


def _reloading_from_zero(mut t: _Step, p: _Parameters, previous: _Point):
    var x = t.point.strain
    _reloading_point(t, p, previous)
    if not (t.reloading.stress < 0.0):
        t.rule = 3
        if p.tensile_model:
            t.plastic_strain = x
            _tension(t, p)
        else:
            t.plastic_strain = 1000.0 * p.peak
            t.near_zero()
        return
    t.rule = 4
    t.first = t.change
    t.second = _Point(previous.strain, min(previous.stress, 0.0), 0.0)
    var reload = p.plastic_reload_factor * (
        p.unload_factor * p.stiffness / pow(1.0 + t.unloading.strain / p.peak, p.unload_exponent)
    )
    var end_slope = reload
    if t.plastic_strain <= p.closure:
        var closure = 0.15 * reload
        end_slope = (
            closure if p.closure >= t.second.strain
            and t.second.strain
            > 0.0 else closure + abs(t.second.strain / t.plastic_strain) * (reload - closure)
        )
    t.second.tangent = min(min(0.2 * t.first.tangent, 0.9 * _secant(t.first, t.second)), end_slope)
    t.update_response(_cycle(x, t.first, t.second))


def _linear_tension(mut t: _Step, p: _Parameters):
    t.point.tangent = p.stiffness * t.tensile_strength / p.tension
    t.point.stress = t.point.tangent * (t.point.strain - t.first.strain)


def _rule_response(mut t: _Step, p: _Parameters, previous: _Point, du: Float64):
    var x = t.point.strain
    var unload = p.unload_factor * p.stiffness
    if t.rule == 1:
        if du < 0.0:
            if x <= p.ultimate:
                t.rule = 3
                if p.tensile_model:
                    t.plastic_strain = x
                else:
                    t.plastic_strain = 1000.0 * p.peak
                    t.near_zero()
            else:
                t.update_response(_sargin(x, p))
            return
        t.cycles = 1
        t.unloading = _Point(previous.strain, previous.stress, unload)
        t.inner_unload = previous.strain
        t.reloading.strain = previous.strain
        _plastic_unload(t, p)
        _set_unload(t, p, previous, unload, False)
        t.update_response(_cycle(x, t.first, t.second))
        return

    if t.rule == 2:
        if x >= t.second.strain:
            if p.tensile_model:
                t.rule = 3
                t.plastic_strain = x
                _tension(t, p)
            elif t.tensile_strength > 0.0:
                t.rule = 6
                t.first.strain = t.plastic_strain
                _linear_tension(t, p)
                if t.point.stress >= t.tensile_strength:
                    t.point.stress = t.tensile_strength
                    t.tensile_strength = 0.0
            elif t.tensile_strength == 0.0:
                t.rule = 3
                t.near_zero()
            return
        if du > 0.0:
            t.update_response(_cycle(x, t.first, t.second))
            return
        _reloading_point(t, p, previous)
        if t.reloading.stress == 0.0:
            t.rule = 3
            if p.tensile_model:
                t.plastic_strain = x
            else:
                t.plastic_strain = 1000.0 * p.peak
                t.near_zero()
            return
        if previous.stress >= 0.9 * t.change.stress and previous.strain >= 0.9 * t.change.strain:
            t.rule = 4
            t.first = t.change
            t.second = previous
            t.second.tangent = min(1.2 * previous.tangent, 0.9 * _secant(t.first, t.second))
        else:
            t.rule = 5
            t.first = previous
            t.second = t.reloading
            var secant = _secant(t.first, t.second)
            t.first.tangent = min(max(2.0 * previous.tangent, 1.2 * secant), unload)
            if t.second.tangent <= 0.0:
                t.second.tangent = 0.5 * secant
        t.update_response(_cycle(x, t.first, t.second))
        return

    if t.rule == 3:
        if du >= 0.0:
            if p.tensile_model:
                _tension(t, p)
            elif t.tensile_strength > 0.0:
                t.rule = 6
                t.first.strain = 0.0
                t.point.tangent = p.stiffness
                t.point.tangent = t.point.tangent * t.tensile_strength / p.tension
                t.point.stress = t.point.tangent * x
                if t.point.stress >= t.tensile_strength:
                    t.point.stress = t.tensile_strength
                    t.tensile_strength = 0.0
                    t.rule = 3
            else:
                t.near_zero()
            return
        if x <= t.plastic_strain or x <= p.closure:
            if t.virgin:
                if x <= 0.0:
                    _first_compression(t, p)
                else:
                    t.rule = 4
                    t.first = _sargin(-p.tension / p.stiffness, p)
                    t.second = _Point(x, 0.0, 0.01 * p.stiffness)
                    t.update_response(_cycle(x, t.first, t.second))
            else:
                _reloading_from_zero(t, p, previous)
        elif p.tensile_model:
            _tension(t, p)
        else:
            t.near_zero()
        return

    if t.rule == 4:
        if du < 0.0:
            if x <= t.first.strain:
                if t.virgin:
                    _first_compression(t, p)
                    return
                t.rule = 5
                t.second = t.reloading
                if t.second.tangent <= 0.0:
                    # OpenSees uses the difference in tangents here, not the strain span.
                    t.second.tangent = (
                        0.5
                        * (t.second.stress - t.first.stress)
                        / (t.second.tangent - t.first.tangent)
                    )
        else:
            t.inner_unload = previous.strain
            _set_unload(t, p, previous, min(2.0 * previous.tangent, unload), True)
        t.update_response(_cycle(x, t.first, t.second))
        return

    if t.rule == 5:
        if x <= t.reloading.strain:
            t.rule = 1
            t.update_response(_sargin(x, p))
            return
        if du > 0.0:
            t.inner_unload = previous.strain
            if t.unloading.strain > t.inner_unload:
                t.unloading.strain = previous.strain
                t.unloading.stress = previous.stress
                t.reloading.strain = previous.strain
                t.cycles = 1
                _plastic_unload(t, p)
            t.unloading.tangent = unload
            _set_unload(t, p, previous, unload, False)
        t.update_response(_cycle(x, t.first, t.second))
        return

    if t.rule == 6:
        if p.tensile_model:
            _tension(t, p)
            return
        _linear_tension(t, p)
        if t.point.stress >= t.tensile_strength:
            t.rule = 3
            t.point.stress = t.tensile_strength
            t.tensile_strength = 0.0
        elif t.point.stress < 0.0:
            if t.virgin and x <= 0.0:
                _first_compression(t, p)
            else:
                _reloading_from_zero(t, p, previous)


struct MasonryHistory(ImplicitlyCopyable, Movable):
    var data: _Parameters
    var trial: _Step
    var committed: _Step
    var area: Float64

    def __init__(out self, values: List[Float64], tensile_model: Bool):
        self.data = _Parameters(values, tensile_model)
        self.trial = _Step(self.data)
        self.committed = self.trial
        self.area = self.data.area

    def commit(mut self):
        self.committed = self.trial

    def revert(mut self):
        self.trial = self.committed

    def evaluate(mut self, deformation: Float64) -> Tuple[Float64, Float64]:
        var t = self.committed
        var p = self.data
        t.tension_started = self.trial.tension_started
        t.tension_peak = self.trial.tension_peak
        var x = deformation / p.length
        var du = x - t.point.strain
        t.deformation = deformation
        t.point.strain = x
        if abs(du) > _EPS:
            t.point.stress = self.trial.point.stress
            t.point.tangent = self.trial.point.tangent
            _rule_response(t, p, self.committed.point, du)

        if p.area == p.cracked_area or self.area == p.cracked_area:
            self.area = p.cracked_area
        elif deformation > p.area_start:
            self.area = p.area
        elif deformation < p.area_end:
            self.area = p.cracked_area
        else:
            self.area = p.area - (p.area - p.cracked_area) * (p.area_start - deformation) / (
                p.area_start - p.area_end
            )
        t.force = t.point.stress * self.area
        t.tangent = (t.point.tangent * self.area / p.stiffness / p.area) * (
            p.area * p.stiffness / p.length
        )
        self.trial = t
        return (t.force, t.tangent)
