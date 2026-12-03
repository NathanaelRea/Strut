from std.collections import Array
from std.math import abs, asin, cos, isfinite, isnan, pow, sin, sqrt, tan

comptime ASDPlasticVoigt = SIMD[DType.float64, 8]
comptime _EPSILON = 2.220446049250313e-16
comptime _DEGREE = 0.017453292519943295


def asd_backstress_name(policy: Int) -> String:
    if policy == 1:
        return "TensorLinearHardeningFunction"
    if policy == 2:
        return "ArmstrongFrederickHardeningFunction"
    return "NullHardeningTensorFunction"


def asd_backstress_policy(name: String) -> Int:
    for i in range(3):
        if name == asd_backstress_name(i):
            return i
    return -1


def asd_backstress_supported(
    yield_policy: Int, flow_policy: Int, mohr_yield: Bool, mohr_flow: Bool, dp_flow: Bool
) -> Bool:
    return (
        yield_policy >= 0
        and flow_policy >= 0
        and ((yield_policy == 0) == mohr_yield)
        and (not mohr_flow or flow_policy == 0)
        and (not dp_flow or flow_policy != 0)
    )


def _dot(a: ASDPlasticVoigt, b: ASDPlasticVoigt, weighted: Bool = False) -> Float64:
    var start = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    var tail = a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
    return start + (2.0 * tail if weighted else tail)


def _mean(stress: ASDPlasticVoigt) -> Float64:
    return (stress[0] + stress[1] + stress[2]) / 3.0


def _hydrostatic(p: Float64) -> ASDPlasticVoigt:
    return ASDPlasticVoigt(p, p, p, 0, 0, 0, 0, 0)


def _deviator(stress: ASDPlasticVoigt) -> ASDPlasticVoigt:
    return stress - _hydrostatic(_mean(stress))


def _norm_weighted(stress: ASDPlasticVoigt) -> Float64:
    return sqrt(max(_dot(stress, stress, True), 0.0))


def _mohr_invariants(stress: ASDPlasticVoigt) -> SIMD[DType.float64, 2]:
    var s = _deviator(stress)
    var j2 = 0.5 * _dot(s, s, True)
    if j2 <= _EPSILON:
        return [j2, 0.0]
    var j3 = (
        s[0] * s[1] * s[2]
        - s[0] * s[4] * s[4]
        - s[1] * s[5] * s[5]
        - s[2] * s[3] * s[3]
        + 2.0 * s[3] * s[4] * s[5]
    )
    var ratio = (-3.0 * sqrt(3.0) * j3) / (2.0 * j2 * sqrt(j2))
    return [j2, asin(max(-1.0, min(1.0, ratio))) / 3.0]


def _mohr_value(stress: ASDPlasticVoigt, friction: Float64, cohesion: Float64) -> Float64:
    var invariants = _mohr_invariants(stress)
    var theta = invariants[1]
    return (
        (cos(theta) - sin(theta) * sin(friction) / sqrt(3.0)) * sqrt(invariants[0])
        + (stress[0] + stress[1] + stress[2]) * sin(friction) / 3.0
        - cohesion * cos(friction)
    )


def _mohr_difference(
    stress: ASDPlasticVoigt, friction: Float64, cohesion: Float64, step: Float64
) -> ASDPlasticVoigt:
    var result = ASDPlasticVoigt(0.0)
    for i in range(6):
        var plus = stress
        var minus = stress
        plus[i] += step
        minus[i] -= step
        result[i] = (
            _mohr_value(plus, friction, cohesion) - _mohr_value(minus, friction, cohesion)
        ) / (2.0 * step)
    return result


def _mohr_direction(
    stress: ASDPlasticVoigt, friction: Float64, cohesion: Float64, relative_step: Float64
) -> ASDPlasticVoigt:
    var step = max(relative_step, relative_step * _norm_weighted(stress))
    if step > 0.0:
        return _mohr_difference(stress, friction, cohesion, step)
    var invariants = _mohr_invariants(stress)
    var j2 = invariants[0]
    var theta = invariants[1]
    var friction_sine = sin(friction)
    if j2 < 1.0e-15:
        return _hydrostatic(friction_sine / 3.0)
    var s = _deviator(stress)
    var second = s / (2.0 * sqrt(j2))
    for i in range(3, 6):
        second[i] *= 2.0
    if abs(theta / _DEGREE) >= 29.0:
        return second + _hydrostatic(
            3.0 * (2.0 * friction_sine / (sqrt(3.0) * (3.0 - friction_sine)))
        )
    var denominator = 2.0 * j2 * cos(3.0 * theta)
    if abs(denominator) < 1.0e-15:
        return _mohr_difference(stress, friction, cohesion, 1.0e-6)
    var third = ASDPlasticVoigt(
        s[1] * s[2] - s[4] * s[4] + j2 / 3.0,
        s[0] * s[2] - s[5] * s[5] + j2 / 3.0,
        s[0] * s[1] - s[3] * s[3] + j2 / 3.0,
        2.0 * (s[4] * s[5] - s[3] * s[2]),
        2.0 * (s[3] * s[4] - s[1] * s[5]),
        2.0 * (s[5] * s[3] - s[0] * s[4]),
        0.0,
        0.0,
    )
    var c2 = (
        0.5
        * cos(theta)
        * (
            1.0
            + tan(theta) * sin(3.0 * theta)
            + friction_sine * (tan(3.0 * theta) - tan(theta)) / sqrt(3.0)
        )
    )
    var c3 = (sqrt(3.0) * sin(theta) + friction_sine * cos(theta)) / denominator
    var result = _hydrostatic(friction_sine / 3.0) + c2 * second + c3 * third
    for i in range(6):
        if not isfinite(result[i]):
            return _mohr_difference(stress, friction, cohesion, 1.0e-6)
    return result


@fieldwise_init
struct ASDVonMisesDefinition(ImplicitlyCopyable):
    var modulus: Float64
    var poisson: Float64
    var initial_backstress: ASDPlasticVoigt
    var initial_yield: Float64
    var linear_kinematic: Float64
    var isotropic: Float64
    var af_kinematic: Float64
    var recovery: Float64
    var return_mode: Int
    var integration_method: Int
    var yield_tolerance: Float64
    var error_tolerance: Float64
    var minimum_step: Float64
    var maximum_steps: Int
    var drucker_prager_yield: Bool
    var drucker_prager_flow: Bool
    var friction: Float64
    var dilation: Float64
    var cohesion: Float64
    var tangent_mode: Int
    var initial_flow_cohesion: Float64
    var return_iterations: Int
    var initial_pressure: Float64
    var mohr_yield: Bool
    var mohr_flow: Bool
    var mohr_friction: Float64
    var mohr_cohesion: Float64
    var mohr_perturbation: Float64
    var mohr_dilation: Float64
    var yield_backstress_policy: Int
    var flow_backstress_policy: Int

    def separate_backstress(self) -> Bool:
        return self.yield_backstress_policy != self.flow_backstress_policy

    def initial_tangent(self) -> Array[Float64, 36]:
        var tangent = Array[Float64, 36](fill=0.0)
        for j in range(6):
            var basis = ASDPlasticVoigt(0)
            basis[j] = 1.0
            var column = self.elastic(basis)
            for i in range(6):
                tangent[6 * i + j] = column[i]
        return tangent^

    def elastic(self, strain: ASDPlasticVoigt) -> ASDPlasticVoigt:
        var lame = self.poisson * self.modulus / ((1.0 + self.poisson) * (1.0 - 2.0 * self.poisson))
        var shear = self.modulus / (2.0 * (1.0 + self.poisson))
        var p = lame * (strain[0] + strain[1] + strain[2])
        return ASDPlasticVoigt(
            p + 2 * shear * strain[0],
            p + 2 * shear * strain[1],
            p + 2 * shear * strain[2],
            shear * strain[3],
            shear * strain[4],
            shear * strain[5],
            0,
            0,
        )


@fieldwise_init
struct _Variables(ImplicitlyCopyable):
    var strain: ASDPlasticVoigt
    var stress: ASDPlasticVoigt
    var backstress: ASDPlasticVoigt
    var yield_stress: Float64
    var plastic: ASDPlasticVoigt
    var flow_cohesion: Float64
    var flow_backstress: ASDPlasticVoigt

    def add_scaled(mut self, increment: Self, scale: Float64):
        self.stress += scale * increment.stress
        self.plastic += scale * increment.plastic
        self.backstress += scale * increment.backstress
        self.flow_backstress += scale * increment.flow_backstress
        self.yield_stress += scale * increment.yield_stress
        self.flow_cohesion += scale * increment.flow_cohesion

    def norm(self) -> Float64:
        return (
            _norm_weighted(self.stress)
            + _norm_weighted(self.plastic)
            + _norm_weighted(self.backstress)
            + _norm_weighted(self.flow_backstress)
            + abs(self.yield_stress)
            + abs(self.flow_cohesion)
        )

    def error(self, other: Self) -> Float64:
        var a = self.stress - other.stress
        var b = self.plastic - other.plastic
        # The BackStress difference is an Eigen expression in OpenSees.
        var c = self.backstress - other.backstress
        var d = self.flow_backstress - other.flow_backstress
        return (
            _norm_weighted(a)
            + _norm_weighted(b)
            + sqrt(_dot(c, c))
            + sqrt(_dot(d, d))
            + abs(self.yield_stress - other.yield_stress)
            + abs(self.flow_cohesion - other.flow_cohesion)
        )

    def yield_value(self, definition: ASDVonMisesDefinition, stress: ASDPlasticVoigt) -> Float64:
        if definition.mohr_yield:
            return _mohr_value(stress, definition.mohr_friction * _DEGREE, definition.mohr_cohesion)
        var shifted = _deviator(stress) - self.backstress
        if definition.drucker_prager_yield:
            return (
                sqrt(0.5 * _dot(shifted, shifted, True))
                + definition.friction * _mean(stress)
                - definition.cohesion
            )
        return _norm_weighted(shifted) - sqrt(2.0 / 3.0) * self.yield_stress

    def normal(self, definition: ASDVonMisesDefinition, stress: ASDPlasticVoigt) -> ASDPlasticVoigt:
        if definition.mohr_yield:
            return _mohr_direction(
                stress,
                definition.mohr_friction * _DEGREE,
                definition.mohr_cohesion,
                definition.mohr_perturbation,
            )
        var shifted = _deviator(stress) - self.backstress
        if definition.drucker_prager_yield:
            var den = sqrt(0.5 * _dot(shifted, shifted, True))
            var dev = shifted / den if den > 100 * _EPSILON else ASDPlasticVoigt(0)
            return dev + _hydrostatic(definition.friction / 3.0)
        var den = _norm_weighted(shifted)
        return shifted / den if den > 100 * _EPSILON else shifted

    def flow(self, definition: ASDVonMisesDefinition, stress: ASDPlasticVoigt) -> ASDPlasticVoigt:
        if definition.mohr_flow:
            var direction = _mohr_direction(
                stress,
                definition.mohr_friction * _DEGREE,
                definition.mohr_cohesion * _DEGREE,
                definition.mohr_perturbation,
            )
            return _deviator(direction) + _hydrostatic(
                sin(definition.mohr_dilation * _DEGREE) / 3.0
            )
        var dev_stress = _deviator(stress)
        var backstress = (
            self.flow_backstress if definition.separate_backstress() else self.backstress
        )
        var shifted = dev_stress - backstress
        if definition.drucker_prager_flow:
            var den = sqrt(0.5 * _dot(shifted, shifted, True))
            var cutoff = sqrt(0.5 * _dot(dev_stress, dev_stress, True)) * _EPSILON
            var dev = shifted / den if den > cutoff else ASDPlasticVoigt(0)
            return dev + _hydrostatic(definition.dilation / 3.0)
        var den = _norm_weighted(shifted)
        return shifted / den if den > _norm_weighted(dev_stress) * _EPSILON else shifted

    def backstress_rate(
        self, definition: ASDVonMisesDefinition, flow: ASDPlasticVoigt
    ) -> ASDPlasticVoigt:
        return _backstress_rate(
            definition, definition.yield_backstress_policy, self.backstress, flow
        )

    def flow_backstress_rate(
        self, definition: ASDVonMisesDefinition, flow: ASDPlasticVoigt
    ) -> ASDPlasticVoigt:
        if not definition.separate_backstress():
            return ASDPlasticVoigt(0.0)
        return _backstress_rate(
            definition, definition.flow_backstress_policy, self.flow_backstress, flow
        )

    def hardening(
        self, definition: ASDVonMisesDefinition, flow: ASDPlasticVoigt, stress: ASDPlasticVoigt
    ) -> SIMD[DType.float64, 2]:
        var iso_rate = definition.isotropic * sqrt((2.0 * _dot(flow, flow)) / 3.0)
        if definition.mohr_yield:
            return [iso_rate if definition.drucker_prager_flow else 0.0, 0.0]
        var scale = 0.5 if definition.drucker_prager_yield else 1.0
        var isotropic_term = (
            -iso_rate if definition.drucker_prager_yield else -sqrt(2.0 / 3.0) * iso_rate
        )
        var dev_stress = _deviator(stress)
        var shifted = dev_stress - self.backstress
        var den = sqrt(scale * _dot(shifted, shifted, True))
        var cutoff = sqrt(scale * _dot(dev_stress, dev_stress, True)) * _EPSILON
        var value = isotropic_term
        if den >= cutoff:
            value -= _dot(shifted / den, self.backstress_rate(definition, flow), True)
        return [iso_rate, value]


def _backstress_rate(
    definition: ASDVonMisesDefinition, policy: Int, current: ASDPlasticVoigt, flow: ASDPlasticVoigt
) -> ASDPlasticVoigt:
    if policy == 0:
        return ASDPlasticVoigt(0.0)
    var direction = _deviator(flow)
    if policy == 1:
        return definition.linear_kinematic * direction
    var backstress = _deviator(current)
    var rate = sqrt(2.0 / 3.0) * _norm_weighted(direction)
    var magnitude = sqrt(2.0 / 3.0) * _norm_weighted(backstress)
    if magnitude >= definition.af_kinematic / definition.recovery:
        return ASDPlasticVoigt(0.0)
    return definition.af_kinematic * direction - definition.recovery * rate * backstress


struct ASDVonMisesPoint(ImplicitlyCopyable):
    var committed: _Variables
    var trial: _Variables
    var plastic_trial: Bool
    var first_step: Bool

    def __init__(out self, definition: ASDVonMisesDefinition):
        self.committed = _Variables(
            ASDPlasticVoigt(0),
            ASDPlasticVoigt(0),
            definition.initial_backstress,
            definition.initial_yield,
            ASDPlasticVoigt(0),
            definition.initial_flow_cohesion,
            definition.initial_backstress if definition.separate_backstress() else ASDPlasticVoigt(
                0.0
            ),
        )
        self.trial = self.committed
        self.plastic_trial = False
        self.first_step = True

    def commit(mut self):
        self.committed = self.trial
        self.first_step = False

    def response(self, stress: Bool) -> List[Float64]:
        var values = self.trial.stress if stress else self.trial.strain
        return [values[0], values[1], values[2], values[3], values[4], values[5]]

    def trial_stress(
        mut self, definition: ASDVonMisesDefinition, strain: Array[Float64, 6]
    ) -> Array[Float64, 6]:
        var full_strain = ASDPlasticVoigt(
            strain[0], strain[1], strain[2], strain[3], strain[4], strain[5], 0, 0
        )
        var stress = self.evaluate(definition, full_strain)
        return [stress[0], stress[1], stress[2], stress[3], stress[4], stress[5]]

    def evaluate(
        mut self, definition: ASDVonMisesDefinition, strain: ASDPlasticVoigt
    ) -> ASDPlasticVoigt:
        if self.first_step:
            self.committed.stress = _hydrostatic(definition.initial_pressure)
        self.trial = self.committed
        self.plastic_trial = False
        var increment = strain - self.committed.strain
        var start = self.committed.stress
        var change = definition.elastic(increment)
        var end = start + change
        self.trial.strain = strain
        self.trial.stress = end
        var f_start = self.committed.yield_value(definition, start)
        var f_end = self.committed.yield_value(definition, end)
        if (f_start <= 0.0 and f_end <= 0.0) or f_start > f_end:
            return end
        self.plastic_trial = True
        if f_start < 0.0:
            var ratio = _yield_crossing(definition, self.committed, start, end, f_start, f_end)
            start = (1.0 - ratio) * start + ratio * end
            increment *= 1.0 - ratio
        if definition.integration_method != 0:
            self.trial.stress = start
            if definition.integration_method == 2:
                self.trial = _modified_euler(definition, self.trial, increment)
            else:
                self.trial = _runge_kutta(definition, self.trial, increment)
            return self.trial.stress
        var normal = self.committed.normal(definition, start)
        var flow = self.committed.flow(definition, start)
        var elastic_flow = definition.elastic(flow)
        var hardening = self.committed.hardening(definition, flow, start)
        var multiplier = max(
            0.0,
            _dot(normal, definition.elastic(increment))
            / (_dot(normal, elastic_flow) - hardening[1]),
        )
        self.trial.plastic += multiplier * flow
        self.trial.backstress += multiplier * self.committed.backstress_rate(definition, flow)
        self.trial.flow_backstress += multiplier * self.committed.flow_backstress_rate(
            definition, flow
        )
        if not definition.mohr_yield:
            self.trial.yield_stress += multiplier * hardening[0]
        if definition.drucker_prager_flow and not definition.drucker_prager_yield:
            self.trial.flow_cohesion += multiplier * hardening[0]
        self.trial.stress = start + definition.elastic(increment) - multiplier * elastic_flow
        if definition.return_mode != 0:
            var corrected = self.trial.normal(definition, self.trial.stress)
            var correction_flow = self.trial.flow(definition, self.trial.stress)
            var elastic_corrected = definition.elastic(correction_flow)
            var correction_hardening = self.trial.hardening(
                definition, correction_flow, self.trial.stress
            )
            var residual = self.trial.yield_value(definition, self.trial.stress)
            var correction = residual / (
                _dot(corrected, elastic_corrected) - correction_hardening[1]
            )
            self.trial.stress -= correction * elastic_corrected
            self.trial.plastic += correction * correction_flow
        return self.trial.stress

    def tangent(self, definition: ASDVonMisesDefinition) -> Array[Float64, 36]:
        var tangent = definition.initial_tangent()
        if (
            definition.tangent_mode == 0
            or definition.integration_method == 0
            or not self.plastic_trial
        ):
            return tangent^
        var normal = self.trial.normal(definition, self.trial.stress)
        var flow = self.trial.flow(definition, self.trial.stress)
        var left = definition.elastic(flow)
        var right = definition.elastic(normal)
        var hardening = self.trial.hardening(definition, flow, self.trial.stress)
        var factor = (0.5 if definition.tangent_mode == 2 else 1.0) / (
            _dot(normal, left) - hardening[1]
        )
        for i in range(6):
            for j in range(6):
                tangent[6 * i + j] -= factor * left[i] * right[j]
        return tangent^


def _yield_crossing(
    definition: ASDVonMisesDefinition,
    state: _Variables,
    start: ASDPlasticVoigt,
    end: ASDPlasticVoigt,
    f_start: Float64,
    f_end: Float64,
) -> Float64:
    # Brent interpolation with the parameter tolerance used by OpenSees.
    var a = 0.0
    var b = 1.0
    var c = b
    var fa = f_start
    var fb = f_end
    var fc = fb
    var d = 0.0
    var e = 0.0
    for _ in range(50):
        if fb * fc > 0.0:
            c = a
            fc = fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a = b
            b = c
            c = a
            fa = fb
            fb = fc
            fc = fa
        var tolerance = 2.0 * _EPSILON * abs(b) + 0.5 * definition.yield_tolerance
        var midpoint = 0.5 * (c - b)
        if abs(midpoint) <= tolerance or fb == 0.0:
            break
        var previous_step = e
        e = midpoint
        if abs(previous_step) >= tolerance and abs(fa) > abs(fb):
            var ratio = fb / fa
            var p = 2.0 * midpoint * ratio
            var q = 1.0 - ratio
            if a != c:
                q = fa / fc
                var r = fb / fc
                p = ratio * (2.0 * midpoint * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (ratio - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * midpoint * q - abs(tolerance * q), abs(previous_step * q)):
                e = d
                midpoint = p / q
        d = midpoint
        a = b
        fa = fb
        b += d if abs(d) > tolerance else (tolerance if c > b else -tolerance)
        fb = state.yield_value(definition, (1.0 - b) * start + b * end)
    return min(max(b, 0.0), 1.0)


def _derivative(
    definition: ASDVonMisesDefinition,
    current: _Variables,
    base: _Variables,
    increment: ASDPlasticVoigt,
) -> _Variables:
    var normal = current.normal(definition, current.stress)
    var flow = current.flow(definition, current.stress)
    var hardening = current.hardening(definition, flow, current.stress)
    var denominator = _dot(normal, definition.elastic(flow)) - hardening[1]
    var dl = (
        _dot(normal, definition.elastic(increment)) / denominator if denominator != 0.0 else 0.0
    )
    var plastic = dl * flow
    return _Variables(
        ASDPlasticVoigt(0.0),
        definition.elastic(increment - plastic),
        dl * base.backstress_rate(definition, flow),
        dl * hardening[0] if not definition.mohr_yield else 0.0,
        plastic,
        dl * hardening[0] if definition.drucker_prager_flow
        and not definition.drucker_prager_yield else 0.0,
        dl * base.flow_backstress_rate(definition, flow),
    )


def _runge_kutta(
    definition: ASDVonMisesDefinition, var current: _Variables, strain: ASDPlasticVoigt
) -> _Variables:
    var coefficients: Array[Array[Float64, 6], 6] = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
        [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
        [19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0],
        [9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0],
    ]
    var fifth: Array[Float64, 6] = [
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
    ]
    var fourth: Array[Float64, 6] = [
        5179.0 / 57600.0,
        0.0,
        7571.0 / 16695.0,
        393.0 / 640.0,
        -92097.0 / 339200.0,
        187.0 / 2100.0,
    ]
    var time = 0.0
    var step = 1.0
    var previous_error = definition.error_tolerance
    var count = 0
    while time < 1.0:
        count += 1
        var effective_step = min(step, 1.0 - time)
        var increment = effective_step * strain
        var stages: Array[_Variables, 6] = Array[_Variables, 6](fill=current)
        for i in range(6):
            var stage = current
            for j in range(i):
                stage.add_scaled(stages[j], coefficients[i][j])
            stages[i] = _derivative(definition, stage, current, increment)
        var next_high = current
        var next_low = current
        for i in range(6):
            next_high.add_scaled(stages[i], fifth[i])
            next_low.add_scaled(stages[i], fourth[i])
        var error = next_high.error(next_low)
        var scale = next_high.norm()
        if scale > 0.1:
            error /= scale
        if isnan(error):
            step *= 0.5
            if step < definition.minimum_step:
                break
            continue
        var scale_factor = (
            0.9
            * pow(definition.error_tolerance / max(error, 1.0e-15), 0.2)
            * pow(previous_error / error, 0.04)
        )
        scale_factor = scale_factor if scale_factor < 5.0 else 5.0
        scale_factor = max(0.2, scale_factor)
        if error <= definition.error_tolerance or effective_step <= definition.minimum_step:
            current = next_high
            time += effective_step
            previous_error = error
        step = max(definition.minimum_step, min(scale_factor * effective_step, 1.0 - time))
        if count > definition.maximum_steps:
            break
    return _return_to_yield(definition, current)


def _modified_euler(
    definition: ASDVonMisesDefinition, initial: _Variables, strain: ASDPlasticVoigt
) -> _Variables:
    var current = initial
    var time = 0.0
    var step = 1.0
    var previous_error = definition.error_tolerance
    var count = 0
    while time < 1.0:
        count += 1
        var effective_step = min(step, 1.0 - time)
        var increment = effective_step * strain
        var first = _derivative(definition, current, current, increment)
        # OpenSees bases both estimates of internal variables on the global commit.
        var base = initial
        base.stress = current.stress
        base.plastic = current.plastic
        var predictor = base
        predictor.add_scaled(first, 1.0)
        var second = _derivative(definition, predictor, current, increment)
        var corrector = base
        corrector.add_scaled(first, 0.5)
        corrector.add_scaled(second, 0.5)
        var stress_error = corrector.stress - predictor.stress
        var plastic_error = corrector.plastic - predictor.plastic
        var error = _norm_weighted(stress_error) + _norm_weighted(plastic_error)
        var scale = _norm_weighted(corrector.stress) + _norm_weighted(corrector.plastic)
        if scale > 0.1:
            error /= scale
        if isnan(error) or isnan(scale):
            step *= 0.5
            if step < definition.minimum_step:
                return initial
            continue
        var scale_factor = (
            0.9
            * pow(definition.error_tolerance / max(error, 1.0e-15), 0.5)
            * pow(previous_error / error, 0.04)
        )
        scale_factor = scale_factor if scale_factor < 4.0 else 4.0
        scale_factor = max(0.25, scale_factor)
        if error <= definition.error_tolerance or effective_step <= definition.minimum_step:
            current = corrector
            time += effective_step
            previous_error = error
        step = max(definition.minimum_step, min(scale_factor * effective_step, 1.0 - time))
        if count > definition.maximum_steps:
            return initial
    return _return_to_yield(definition, current)


def _return_drift(
    definition: ASDVonMisesDefinition,
    var current: _Variables,
    change: _Variables,
    multiplier: Float64,
) -> Float64:
    if definition.integration_method == 1:
        current.add_scaled(change, multiplier)
    else:
        current.stress += multiplier * change.stress
    return current.yield_value(definition, current.stress)


def _return_to_yield(definition: ASDVonMisesDefinition, var current: _Variables) -> _Variables:
    if definition.return_mode == 0:
        return current
    var residual = current.yield_value(definition, current.stress)
    if residual <= definition.yield_tolerance:
        return current
    var normal = current.normal(definition, current.stress)
    var flow = current.flow(definition, current.stress)
    var elastic = definition.elastic(flow)
    var hardening = current.hardening(definition, flow, current.stress)
    var denominator = _dot(normal, elastic) - hardening[1]
    if abs(denominator) <= _EPSILON:
        return current
    var change = _Variables(
        ASDPlasticVoigt(0.0),
        -elastic,
        current.backstress_rate(definition, flow),
        hardening[0] if not definition.mohr_yield else 0.0,
        flow,
        hardening[0] if definition.drucker_prager_flow
        and not definition.drucker_prager_yield else 0.0,
        current.flow_backstress_rate(definition, flow),
    )
    var multiplier = residual / denominator
    if definition.return_mode == 2:
        if definition.return_iterations <= 0:
            return current
        var drift = _return_drift(definition, current, change, multiplier)
        for _ in range(definition.return_iterations):
            if drift <= 0.0:
                break
            multiplier *= 1.1
            drift = _return_drift(definition, current, change, multiplier)
        if drift < 0.0:
            var lower = 0.0
            var upper = multiplier
            multiplier *= 0.5
            drift = _return_drift(definition, current, change, multiplier)
            for _ in range(definition.return_iterations):
                if abs(drift) <= definition.yield_tolerance:
                    break
                if drift > 0.0:
                    lower = multiplier
                else:
                    upper = multiplier
                multiplier = 0.5 * (lower + upper)
                drift = _return_drift(definition, current, change, multiplier)
    current.add_scaled(change, multiplier)
    return current
