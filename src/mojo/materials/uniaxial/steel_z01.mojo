from std.collections import Array
from std.math import abs, pow, sqrt
from std.os import abort

comptime _Point = SIMD[DType.float64, 2]
comptime _REVERSALS = 30


struct SteelZ01Definition(ImplicitlyCopyable):
    var yield_stress: Float64
    var modulus: Float64
    var concrete_strength: Float64
    var ratio: Float64
    var loop_scale: Float64
    var loop_exponent: Float64
    var tendon: Bool
    var initial_strain: Float64

    def __init__(
        out self,
        yield_stress: Float64,
        modulus: Float64,
        concrete_strength: Float64,
        ratio: Float64,
        loop_scale: Float64,
        loop_exponent: Float64,
        tendon: Bool = False,
        initial_strain: Float64 = 0.0,
    ):
        self.yield_stress = yield_stress
        self.modulus = modulus
        self.concrete_strength = concrete_strength
        self.ratio = ratio
        self.loop_scale = loop_scale
        self.loop_exponent = loop_exponent
        self.tendon = tendon
        self.initial_strain = initial_strain

    def tension_parameter(self) -> Float64:
        if self.tendon:
            return 0.0
        return pow(0.31 * sqrt(self.concrete_strength) / self.yield_stress, 1.5) / max(
            self.ratio, 0.0025
        )

    def tension_yield(self, parameter: Float64) -> Float64:
        if self.tendon:
            return 0.7 * self.concrete_strength / self.modulus
        return (
            self.yield_stress / self.modulus * (0.91 - 2.0 * parameter) / (0.98 - 0.25 * parameter)
        )

    def tendon_tension(self, strain: Float64) -> _Point:
        var modulus = 1.046 * self.modulus
        var scale = 1.0 + pow(modulus * strain / (0.963 * self.concrete_strength), 5.0)
        return _Point(modulus / pow(scale, 0.2) * strain, modulus / pow(scale, 1.2))

    def tendon_intersection(self, strain: Float64, stress: Float64, slope: Float64) -> Float64:
        var candidate = strain
        var residual = slope * (candidate - strain) + stress - self.tendon_tension(candidate)[0]
        while abs(residual) > 1.0e-2:
            candidate += 0.0001
            residual = slope * (candidate - strain) + stress - self.tendon_tension(candidate)[0]
        return candidate

    def reversal_strain(self, origin: _Point, stress: Float64, extreme: Float64) -> Float64:
        var onset = self.tension_yield(self.tension_parameter())
        var chosen = extreme if extreme > onset or extreme < 0.0 else -extreme
        var plastic_ratio = abs((chosen - onset) / onset)
        var scale = self.loop_scale * pow(plastic_ratio, -0.1)
        var exponent = self.loop_exponent * pow(plastic_ratio, -0.2)
        var fraction = abs((stress - origin[1]) / self.yield_stress)
        return (
            origin[0]
            + (stress - origin[1])
            * (1.0 + pow(scale, -exponent) * pow(fraction, exponent - 1.0))
            / self.modulus
        )


struct _SteelHistory(ImplicitlyCopyable):
    var minimum: Float64
    var maximum: Float64
    var loading: Int
    var path: Int
    var tops: Array[_Point, _REVERSALS]
    var bottoms: Array[_Point, _REVERSALS]
    var top_index: Int
    var bottom_index: Int

    def __init__(out self):
        self.minimum = 0.0
        self.maximum = 0.0
        self.loading = 0
        self.path = 0
        self.tops = Array[_Point, _REVERSALS](fill=_Point(0.0))
        self.bottoms = Array[_Point, _REVERSALS](fill=_Point(0.0))
        self.top_index = 0
        self.bottom_index = 0

    def __init__(out self, *, copy: Self):
        self.minimum = copy.minimum
        self.maximum = copy.maximum
        self.loading = copy.loading
        self.path = copy.path
        self.tops = copy.tops.copy()
        self.bottoms = copy.bottoms.copy()
        self.top_index = copy.top_index
        self.bottom_index = copy.bottom_index


struct SteelZ01State(ImplicitlyCopyable):
    var strain: Float64
    var stress: Float64
    var tangent: Float64
    var committed: SIMD[DType.float64, 4]
    var trial_history: _SteelHistory
    var history: _SteelHistory
    var lower: Float64
    var upper: Float64

    def __init__(out self, modulus: Float64):
        self.strain = 0.0
        self.stress = 0.0
        self.tangent = modulus
        self.committed = SIMD[DType.float64, 4](0.0, 0.0, modulus, 0.0)
        self.trial_history = _SteelHistory()
        self.history = _SteelHistory()
        self.lower = 0.0
        self.upper = 0.0

    def commit(mut self):
        self.committed = SIMD[DType.float64, 4](self.strain, self.stress, self.tangent, 0.0)
        self.history = self.trial_history

    def revert(mut self):
        self.strain = self.committed[0]
        self.stress = self.committed[1]
        self.tangent = self.committed[2]
        self.trial_history = self.history

    def evaluate(mut self, mat: SteelZ01Definition, input_strain: Float64, combined: Bool = False):
        self.trial_history = self.history
        var strain = input_strain + mat.initial_strain
        self.strain = strain
        var increment = strain - self.committed[0]
        if not combined and abs(increment) <= 1.0e-10:
            return
        var loading = self.trial_history.loading
        var parameter = mat.tension_parameter()
        var onset = mat.tension_yield(parameter)
        var yield_strain = mat.yield_stress / mat.modulus
        if (
            loading == 1 and self.trial_history.maximum > onset or loading == 2
        ) and increment < 0.0:
            self._reverse_down(mat)
        elif (
            loading == 1 and self.trial_history.minimum < -yield_strain or loading == 3
        ) and increment > 0.0:
            self._reverse_up(mat)
        elif (
            loading == 4
            and (strain > self.upper or abs(strain - self.upper) < 1.0e-6)
            or (loading == 5 and strain > self.upper)
        ):
            self._leave_loop(mat, 2)
        elif (
            loading == 4
            and (strain < self.lower or abs(strain - self.lower) < 1.0e-6)
            or (loading == 5 and strain < self.lower)
        ):
            self._leave_loop(mat, 3)
        elif loading == 4 or loading == 5:
            self._loop(mat, increment)
        else:
            self._envelope(mat, max(loading, 1))
        self.trial_history.maximum = max(self.trial_history.maximum, strain)
        self.trial_history.minimum = min(self.trial_history.minimum, strain)

    def _envelope(mut self, mat: SteelZ01Definition, loading: Int):
        self.trial_history.loading = loading
        var parameter = mat.tension_parameter()
        var onset = mat.tension_yield(parameter)
        var fy = mat.yield_stress
        var modulus = mat.modulus
        if loading == 3 or (loading == 1 and self.strain < -fy / modulus):
            self.tangent = 0.001 * modulus
            self.stress = self.tangent * (self.strain + fy / modulus) - fy
        elif self.strain > onset and mat.tendon:
            var response = mat.tendon_tension(self.strain)
            self.stress = response[0]
            self.tangent = response[1]
        elif self.strain > onset:
            self.tangent = (0.25 * parameter + 0.02) * modulus
            self.stress = fy * (0.91 - 2.0 * parameter) + self.tangent * self.strain
        elif loading == 2:
            self.tangent = 0.001 * modulus
            self.stress = self.tangent * (self.strain - onset) + modulus * onset
        else:
            self.tangent = modulus
            self.stress = modulus * self.strain

    def _reverse_down(mut self, mat: SteelZ01Definition):
        var top = _Point(self.committed[0], self.committed[1])
        self.upper = top[0]
        self.lower = mat.reversal_strain(top, -mat.yield_stress, top[0])
        if self.strain < self.lower:
            self._envelope(mat, 3)
        else:
            var bottom_stress = (
                0.001 * mat.modulus * (self.lower + mat.yield_stress / mat.modulus)
                - mat.yield_stress
            )
            self._enter_loop(mat, top, _Point(self.lower, bottom_stress), False)

    def _reverse_up(mut self, mat: SteelZ01Definition):
        var bottom = _Point(self.committed[0], self.committed[1])
        self.lower = bottom[0]
        var fy = mat.yield_stress
        var parameter = mat.tension_parameter()
        var onset = mat.tension_yield(parameter)
        var knee_stress = 0.65 * fy
        var first = bottom[0] - bottom[1] / mat.modulus
        var second = mat.reversal_strain(bottom, knee_stress, bottom[0])
        var slope = -knee_stress / (first - second)
        var envelope_slope = (0.25 * parameter + 0.02) * mat.modulus
        if mat.tendon:
            self.upper = mat.tendon_intersection(first, 0.0, slope)
        else:
            self.upper = (slope * first + fy * (0.91 - 2.0 * parameter)) / (slope - envelope_slope)
        var top_stress = slope * (self.upper - first)
        if top_stress >= knee_stress:
            slope *= 0.25
            if mat.tendon:
                self.upper = mat.tendon_intersection(second, knee_stress, slope)
            else:
                self.upper = (slope * second + fy * (0.26 - 2.0 * parameter)) / (
                    slope - envelope_slope
                )
            top_stress = slope * (self.upper - second) + knee_stress
        if self.upper < onset:
            self.upper = mat.reversal_strain(bottom, mat.modulus * onset, bottom[0])
            top_stress = 0.001 * mat.modulus * (self.upper - onset) + mat.modulus * onset
        if self.strain > self.upper:
            self._envelope(mat, 2)
        else:
            self._enter_loop(mat, _Point(self.upper, top_stress), bottom, True)

    def _enter_loop(mut self, mat: SteelZ01Definition, top: _Point, bottom: _Point, up: Bool):
        self.trial_history.loading = 5 if up else 4
        self.trial_history.top_index = 0
        self.trial_history.bottom_index = 0
        self.trial_history.tops[0] = top
        self.trial_history.bottoms[0] = bottom
        self._path(mat, up)

    def _leave_loop(mut self, mat: SteelZ01Definition, loading: Int):
        self.trial_history.path = 0
        self.trial_history.top_index = 0
        self.trial_history.bottom_index = 0
        self._envelope(mat, loading)

    def _loop(mut self, mat: SteelZ01Definition, increment: Float64):
        ref history = self.trial_history
        var up = history.path >= 4
        var above = self.strain > history.tops[history.top_index][0]
        var below = self.strain < history.bottoms[history.bottom_index][0]
        if above or below:
            while self.strain > history.tops[history.top_index][0] if above else (
                self.strain < history.bottoms[history.bottom_index][0]
            ):
                if history.top_index == 0 and history.bottom_index == 0:
                    break
                history.top_index = max(0, history.top_index - 1)
                history.bottom_index = max(0, history.bottom_index - 1)
            up = above
        elif history.path in [2, 3] and increment > 0.0:
            if history.bottom_index == _REVERSALS - 1:
                abort("SteelZ01 unloading history exceeded its reversal capacity")
            history.bottom_index += 1
            history.bottoms[history.bottom_index] = _Point(self.committed[0], self.committed[1])
            up = True
        elif history.path in [5, 6] and increment < 0.0:
            if history.top_index == _REVERSALS - 1:
                abort("SteelZ01 reloading history exceeded its reversal capacity")
            history.top_index += 1
            history.tops[history.top_index] = _Point(self.committed[0], self.committed[1])
            up = False
        self._path(mat, up)

    def _path(mut self, mat: SteelZ01Definition, up: Bool):
        ref history = self.trial_history
        var top = history.tops[history.top_index]
        var bottom = history.bottoms[history.bottom_index]
        var extreme = top[0] if abs(top[0]) > abs(bottom[0]) else bottom[0]
        var origin = bottom if up else top
        var end = top if up else bottom
        var first = _Point(mat.reversal_strain(origin, 0.0, extreme), 0.0)
        var knee = 0.65 * mat.yield_stress if up else -0.65 * mat.yield_stress
        var second = end if (end[1] < knee if up else end[1] > knee) else (
            _Point(mat.reversal_strain(origin, knee, extreme), knee)
        )
        var left = origin
        var right = first
        history.path = 4 if up else 1
        if self.strain > first[0] if up else self.strain < first[0]:
            history.path += 1
            left = first
            right = second
            if self.strain > second[0] if up else self.strain < second[0]:
                history.path += 1
                left = second
                right = end
        self.tangent = (right[1] - left[1]) / (right[0] - left[0])
        self.stress = left[1] + self.tangent * (self.strain - left[0])
