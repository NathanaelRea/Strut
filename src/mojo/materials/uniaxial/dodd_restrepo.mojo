from std.ffi import external_call

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


comptime DoddPair = SIMD[DType.float64, 2]


def _pow(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


def _log(value: Float64) -> Float64:
    return external_call["log", Float64](value)


def _exp(value: Float64) -> Float64:
    return external_call["exp", Float64](value)


def _single(value: Float32) -> Float64:
    # The original Fortran uses default real constants with double-precision variables.
    return Float64(value)


def _interpolate_root(upper: Float64, c1: Float64, c2: Float64, power: Float64) -> Float64:
    var offset = 1.0 - upper
    var upper_residual = _pow(1.0 - offset * offset, power) - c1 * upper - c2
    var high = upper
    var low = 0.0
    var lower_residual = -c2
    var root = -lower_residual * high / (upper_residual - lower_residual)
    if root < 0.0:
        root = 0.0
    for _ in range(9):
        offset = 1.0 - root
        var residual = _pow(1.0 - offset * offset, power) - c1 * root - c2
        if residual > 0.0:
            high = root
            upper_residual = residual
        else:
            low = root
            lower_residual = residual
        root = low - lower_residual * (high - low) / (upper_residual - lower_residual)
        if root < 0.0:
            root = 0.0
    return root


def _bauschinger(
    strain: Float64,
    start_strain: Float64,
    start_stress: Float64,
    end_strain: Float64,
    end_stress: Float64,
    start_slope: Float64,
    end_slope: Float64,
    power: Float64,
) -> Tuple[Float64, Float64, Float64]:
    var slope_bound = _single(0.8) * (end_stress - start_stress) / (end_strain - start_strain)
    var slope = end_slope if end_slope < slope_bound else slope_bound
    var stress_range = end_stress - start_stress
    var strain_range = end_strain - start_strain
    var c1 = (stress_range - strain_range * start_slope) / (stress_range - strain_range * slope)
    var c2 = (strain - start_strain) * (start_slope - slope) / (stress_range - slope * strain_range)
    var normalized = (strain - start_strain) / (end_strain - start_strain)
    for _ in range(10):
        var offset = 1.0 - normalized
        var shape = 1.0 - offset * offset
        var residual = _pow(shape, power) - c1 * normalized - c2
        var next = normalized - residual / (2.0 * power * _pow(shape, power - 1.0) * offset - c1)
        if next > _single(0.02):
            normalized = next
            if abs(residual) <= _single(0.001):
                break
        else:
            normalized = _interpolate_root(normalized, c1, c2, power)
            break
    var stress = (
        normalized * (stress_range - strain_range * start_slope)
        + (strain - start_strain) * start_slope
        + start_stress
    )
    if normalized < _single(0.0001) or (start_slope - slope) / start_slope < _single(0.01):
        return (stress, start_slope, slope)
    var offset = 1.0 - normalized
    var derivative = 2.0 * power * _pow(1.0 - _pow(offset, 2.0), power - 1.0) * offset
    derivative = (
        derivative
        * (stress_range - slope * strain_range)
        / ((strain_range * start_slope - stress_range) / (start_slope - slope))
    )
    return (stress, derivative * start_slope / (derivative + start_slope) + slope, slope)


struct DoddRestrepoStep(ImplicitlyCopyable):
    var reversal_strain: DoddPair
    var reversal_stress: DoddPair
    var unload_end_strain: DoddPair
    var unload_end_stress: DoddPair
    var origin: DoddPair
    var maximum_shift: Float64
    var shifted_ultimate: DoddPair
    var unloading_modulus: Float64
    var curve_power: DoddPair
    var curve_flag: DoddPair
    var last_major_direction: Int
    var major_strain: DoddPair
    var major_stress: DoddPair
    var major_unload_end_strain: DoddPair
    var major_unload_end_stress: DoddPair
    var major_tangent: DoddPair
    var major_power: DoddPair

    def __init__(out self, modulus: Float64, ultimate: Float64):
        self.reversal_strain = DoddPair(0.0)
        self.reversal_stress = DoddPair(0.0)
        self.unload_end_strain = DoddPair(0.0)
        self.unload_end_stress = DoddPair(0.0)
        self.origin = DoddPair(0.0)
        self.maximum_shift = 0.0
        self.shifted_ultimate = DoddPair(ultimate, -ultimate)
        self.unloading_modulus = modulus
        self.curve_power = DoddPair(0.0)
        self.curve_flag = DoddPair(0.0)
        self.last_major_direction = 0
        self.major_strain = DoddPair(0.0)
        self.major_stress = DoddPair(0.0)
        self.major_unload_end_strain = DoddPair(0.0)
        self.major_unload_end_stress = DoddPair(0.0)
        self.major_tangent = DoddPair(0.0)
        self.major_power = DoddPair(0.0)

    def minor_curve(
        mut self, strain: Float64, direction_index: Int, opposite: Int
    ) -> Tuple[Float64, Float64]:
        var stress, tangent, final_slope = _bauschinger(
            strain,
            self.unload_end_strain[opposite],
            self.unload_end_stress[opposite],
            self.major_strain[direction_index],
            self.major_stress[direction_index],
            self.unloading_modulus,
            self.major_tangent[direction_index],
            self.curve_power[direction_index],
        )
        self.major_tangent[direction_index] = final_slope
        return (stress, tangent)


struct DoddRestrepoHistory(ImplicitlyCopyable):
    var committed: DoddRestrepoStep
    var trial: DoddRestrepoStep
    var modulus: Float64
    var yield_stress: Float64
    var yield_strain: Float64
    var hardening_strain: Float64
    var ultimate_strain: Float64
    var ultimate_stress: Float64
    var hardening_power: Float64
    var omega_factor: Float64
    var old_strain: Float64
    var last_strain: Float64
    var last_stress: Float64
    var last_tangent: Float64
    var natural_strain: Float64
    var natural_stress: Float64
    var natural_tangent: Float64
    var stress: Float64
    var tangent: Float64

    def __init__(out self, definition: UniMaterialDefinition):
        var modulus = definition.p0
        var yield_stress = definition.p1
        var conversion = definition.p8
        var hardening = _log(1.0 + definition.p3 / conversion)
        var ultimate = _log(1.0 + definition.p4 / conversion)
        var ultimate_stress = definition.p2 * (1.0 + definition.p4 / conversion)
        var mid_strain = _log(1.0 + definition.p5 / conversion)
        var start_stress = yield_stress * (1.0 + definition.p3 / conversion)
        var mid_stress = definition.p6 * (1.0 + definition.p5 / conversion)
        var span = start_stress - ultimate_stress + ultimate_stress * (ultimate - hardening)
        self.modulus = modulus
        self.yield_stress = yield_stress
        self.yield_strain = yield_stress / modulus
        self.hardening_strain = hardening
        self.ultimate_strain = ultimate
        self.ultimate_stress = ultimate_stress
        self.hardening_power = _log(
            (mid_stress + ultimate_stress * (ultimate - mid_strain) - ultimate_stress) / span
        ) / _log((ultimate - mid_strain) / (ultimate - hardening))
        self.omega_factor = min(max(definition.p7, 0.65), 1.15)
        self.committed = DoddRestrepoStep(modulus, ultimate)
        self.trial = self.committed
        self.old_strain = 0.0
        self.last_strain = 0.0
        self.last_stress = 0.0
        self.last_tangent = modulus
        self.natural_strain = 0.0
        self.natural_stress = 0.0
        self.natural_tangent = modulus
        self.stress = 0.0
        self.tangent = 0.0

    def commit(mut self, previous_strain: Float64, strain: Float64):
        if strain != previous_strain:
            self.old_strain = self.last_strain
            self.last_strain = self.natural_strain
            self.last_stress = self.natural_stress
            self.last_tangent = self.natural_tangent
        self.committed = self.trial

    def evaluate(mut self, engineering_strain: Float64):
        self.trial = self.committed
        ref trial = self.trial
        var strain = _log(1.0 + engineering_strain)
        self.natural_strain = strain
        var increment = strain - self.last_strain
        var previous_increment = self.last_strain - self.old_strain
        if increment == 0.0:
            increment = previous_increment
        var direction = 1 if increment > 0.0 else -1
        var sign = Float64(direction)
        var current = 0 if direction > 0 else 1
        var opposite = 1 - current
        if strain * sign > trial.shifted_ultimate[current] * sign:
            self.natural_stress = 0.0
            self.ultimate_stress = 0.0
            return

        var relative_direction = trial.last_major_direction * direction
        if previous_increment * increment < 0.0 and not (
            (
                trial.origin[0] == 0.0
                and trial.origin[1] == 0.0
                and abs(self.last_strain) < self.yield_strain
            )
            or (
                relative_direction == -1
                and (self.last_strain - trial.unload_end_strain[current]) * sign >= 0.0
            )
            or (
                relative_direction == 1
                and (self.last_strain - trial.reversal_strain[opposite]) * sign >= 0.0
            )
        ):
            var shift = self.last_strain - self.last_stress / trial.unloading_modulus
            var new_extreme = sign * trial.origin[current] > sign * shift
            if new_extreme:
                trial.origin[current] = shift
                trial.shifted_ultimate[current] = self.ultimate_strain * sign + shift
                if abs(shift) > trial.maximum_shift:
                    trial.maximum_shift = abs(shift)
                    trial.unloading_modulus = self.modulus * (
                        _single(0.82) + 1.0 / (_single(5.55) + 1000.0 * trial.maximum_shift)
                    )
            trial.last_major_direction = direction
            trial.reversal_strain[opposite] = self.last_strain
            trial.reversal_stress[opposite] = self.last_stress
            trial.unload_end_strain[opposite] = (
                self.last_strain + sign * self.yield_stress / trial.unloading_modulus
            )
            trial.unload_end_stress[opposite] = self.last_stress + sign * self.yield_stress

            if (
                (
                    (trial.curve_flag[current] == 0.0 or trial.curve_flag[opposite] == 0.0)
                    and new_extreme
                )
                or sign * (trial.major_stress[current] - trial.reversal_stress[opposite])
                > 2.0 * self.yield_stress
                or (
                    (trial.reversal_strain[opposite] - trial.major_unload_end_strain[current])
                    / (trial.major_strain[opposite] - trial.major_unload_end_strain[current])
                    > 1.0
                    and trial.curve_flag[current] == 1.0
                )
            ):
                trial.major_strain[opposite] = self.last_strain
                trial.major_stress[opposite] = self.last_stress
                trial.major_unload_end_strain[opposite] = trial.unload_end_strain[opposite]
                trial.major_unload_end_stress[opposite] = trial.unload_end_stress[opposite]
                trial.major_tangent[opposite] = self.last_tangent
                trial.reversal_strain[current] = self.last_strain
                trial.major_strain[current] = self.last_strain
                var power = _single(0.35)
                if trial.origin[1] - trial.origin[0] >= self.hardening_strain - self.yield_strain:
                    trial.curve_flag[current] = 1.0
                    var span = self.ultimate_stress * (
                        2.0 - trial.shifted_ultimate[0] + trial.shifted_ultimate[1]
                    )
                    var projection = (
                        self.ultimate_stress
                        * (
                            sign
                            - trial.shifted_ultimate[current]
                            + trial.unload_end_strain[opposite]
                        )
                        - trial.unload_end_stress[opposite]
                    )
                    var adjusted_strain = abs(
                        (
                            _single(0.2) * sign
                            + trial.origin[current]
                            - trial.unload_end_strain[opposite]
                        )
                        / _single(0.2)
                    )
                    var normalized_stress = abs(projection / span)
                    var omega = (
                        _single(0.001) + _single(1.08e-3) / (_single(1.043) - adjusted_strain)
                    ) / _single(0.18) * (normalized_stress - _single(0.69)) + _single(0.085)
                    if omega > _single(0.085):
                        omega = _single(0.085)
                    if omega < _single(0.05):
                        omega = _single(0.05)
                    omega *= self.omega_factor
                    var offset = omega - _single(0.077)
                    power = (
                        _single(56.689) * _pow(offset, 2.0) - _single(4.921) * offset + _single(0.1)
                    )
                trial.curve_power[current] = power
                trial.major_power[current] = power
            else:
                if (trial.reversal_strain[opposite] - trial.major_strain[opposite]) * sign < 0.0:
                    trial.major_strain[opposite] = self.last_strain
                    trial.major_stress[opposite] = self.last_stress
                    trial.major_tangent[opposite] = self.last_tangent
                trial.curve_power[current] = _single(0.35)

        relative_direction = trial.last_major_direction * direction
        var linear_index = current if relative_direction == -1 else opposite
        var curve = (
            relative_direction == -1 and strain * sign > trial.reversal_strain[current] * sign
        ) or (relative_direction == 1 and strain * sign > trial.unload_end_strain[opposite] * sign)
        var past_major = sign * (strain - trial.major_strain[current]) > 0.0
        if trial.curve_flag[current] == 1.0:
            if curve and past_major:
                self.natural_stress, self.natural_tangent, self.ultimate_stress = _bauschinger(
                    strain,
                    trial.major_unload_end_strain[opposite],
                    trial.major_unload_end_stress[opposite],
                    trial.shifted_ultimate[current],
                    self.ultimate_stress * sign,
                    trial.unloading_modulus,
                    self.ultimate_stress,
                    trial.major_power[current],
                )
            elif curve:
                self.natural_stress, self.natural_tangent = trial.minor_curve(
                    strain, current, opposite
                )
            else:
                self.natural_stress = (
                    trial.reversal_stress[linear_index]
                    + (strain - trial.reversal_strain[linear_index]) * trial.unloading_modulus
                )
                self.natural_tangent = trial.unloading_modulus
        elif trial.origin[0] == 0.0 and trial.origin[1] == 0.0 and abs(strain) <= self.yield_strain:
            self.natural_stress = strain * self.modulus
            self.natural_tangent = self.modulus
        elif sign * (
            strain - trial.origin[opposite] - sign * self.yield_stress / trial.unloading_modulus
        ) >= _single(-1.0e-5):
            if sign * (strain - trial.origin[current] - sign * self.yield_strain) <= (
                self.hardening_strain - self.yield_strain
            ):
                self.natural_stress = self.yield_stress * sign * (
                    1.0 + engineering_strain
                ) if direction > 0 else -self.yield_stress * (1.0 / (1.0 + engineering_strain))
                self.natural_tangent = self.yield_stress * _exp(sign * strain)
            else:
                var span = self.ultimate_strain - self.hardening_strain
                var start_stress = self.yield_stress * _exp(self.hardening_strain)
                var c1 = start_stress - self.ultimate_stress + self.ultimate_stress * span
                var remaining = self.ultimate_strain - sign * (strain - trial.origin[current])
                var ratio = remaining / span
                self.natural_stress = (
                    sign * c1 * _pow(ratio, self.hardening_power)
                    - (
                        self.ultimate_stress
                        * (sign * self.ultimate_strain - (strain - trial.origin[current]))
                    )
                    + sign * self.ultimate_stress
                )
                self.natural_tangent = (
                    -self.hardening_power * (c1 / span) * _pow(ratio, self.hardening_power - 1.0)
                    + self.ultimate_stress
                )
        elif curve:
            if (
                trial.major_strain[current] - trial.origin[current]
            ) * sign < self.hardening_strain and past_major:
                self.natural_stress, self.natural_tangent, self.yield_stress = _bauschinger(
                    strain,
                    trial.major_unload_end_strain[opposite],
                    trial.major_unload_end_stress[opposite],
                    trial.origin[opposite] + sign * self.yield_stress / trial.unloading_modulus,
                    self.yield_stress * sign * (1.0 + engineering_strain),
                    trial.unloading_modulus,
                    self.yield_stress,
                    trial.curve_power[current],
                )
            else:
                self.natural_stress, self.natural_tangent = trial.minor_curve(
                    strain, current, opposite
                )
        else:
            self.natural_stress = (
                trial.reversal_stress[linear_index]
                + (strain - trial.reversal_strain[linear_index]) * trial.unloading_modulus
            )
            self.natural_tangent = trial.unloading_modulus
        self.stress = self.natural_stress / (1.0 + engineering_strain)
        self.tangent = (self.natural_tangent - self.natural_stress) * _exp(-2.0 * strain)


def dodd_restrepo_trial(mut state: UniMaterialPointState, strain: Float64):
    if abs(strain - state.eps_t) <= 2.220446049250313e-16:
        return
    ref history = state.dodd_restrepo[0]
    history.evaluate(strain)
    state.eps_t = strain
    state.sig_t = history.stress
    state.tangent_t = history.tangent
