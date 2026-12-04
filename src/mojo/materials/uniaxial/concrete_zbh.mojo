from std.ffi import external_call
from materials.uniaxial.core import StressTangent, UniMaterialDefinition, UniMaterialPointState


def _min(first: Float64, second: Float64) -> Float64:
    return external_call["fmin", Float64](first, second)


def _max(first: Float64, second: Float64) -> Float64:
    return external_call["fmax", Float64](first, second)


def _power(value: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](value, exponent)


@fieldwise_init
struct ConcreteZBHCurve(ImplicitlyCopyable):
    var strength: Float64
    var peak_strain: Float64
    var exponent: Float64

    def response(self, strain: Float64) -> StressTangent:
        var ratio = strain / self.peak_strain
        var power = _power(ratio, self.exponent)
        var denominator = self.exponent - 1.0 + power
        var stress = self.strength * ratio * self.exponent / denominator
        var tangent = (self.strength * self.exponent / self.peak_strain) / denominator - (
            self.strength * _power(self.exponent, 2.0) * power / self.peak_strain
        ) / _power(denominator, 2.0)
        return StressTangent(stress, tangent)


def _confined_strength(unconfined_strength: Float64, pressure: Float64) -> Float64:
    var magnitude = abs(unconfined_strength)
    return (
        2.254 * _power(1.0 + 7.94 * pressure / magnitude, 0.5) - 2.0 * pressure / magnitude - 1.254
    ) * unconfined_strength


@fieldwise_init
struct ConcreteZBHBranch(ImplicitlyCopyable):
    var flag: Int
    var pressure: Float64
    var lateral_strain: Float64
    var minimum_strain: Float64
    var unload_lateral_strain: Float64
    var unload_force: Float64
    var unload_stiffness: Float64
    var reload_stiffness: Float64
    var unload_zero: Float64
    var open_crack_zero: Float64
    var reload_zero: Float64
    var inner_reload_stiffness: Float64
    var lateral_slope: Float64


struct ConcreteZBHHistory(ImplicitlyCopyable):
    var committed: ConcreteZBHBranch
    var trial: ConcreteZBHBranch
    var unconfined: ConcreteZBHCurve
    var steel_confined: ConcreteZBHCurve
    var beta: Float64
    var steel_factor: Float64
    var frp_factor: Float64
    var steel_pressure: Float64
    var steel_limit_strain: Float64
    var steel_limit_stress: Float64
    var frp_limit_strain: Float64
    var frp_limit_stress: Float64

    def __init__(out self, values: List[Float64], variant: Int):
        var strength = values[0]
        var peak_strain = values[1]
        var stiffness = values[2]
        var secant = strength / peak_strain
        self.committed = ConcreteZBHBranch(
            4, 0.0, 0.0, 0.0, 0.0, 0.0, secant, secant, 0.0, 0.0, 0.0, secant, 0.0
        )
        self.trial = self.committed
        self.beta = stiffness / abs(strength) - 1.0 / abs(peak_strain)
        self.unconfined = ConcreteZBHCurve(strength, peak_strain, stiffness / (stiffness - secant))
        self.steel_factor = 0.0
        self.frp_factor = 0.0
        self.steel_pressure = 0.0
        self.steel_confined = ConcreteZBHCurve(0.0, 0.0, 0.0)
        self.steel_limit_strain = 0.0
        self.steel_limit_stress = 0.0
        self.frp_limit_strain = 0.0
        self.frp_limit_stress = 0.0
        if variant == 2:
            self.steel_confined = ConcreteZBHCurve(values[3], values[4], values[5])
            self.steel_limit_strain = values[18] * peak_strain
            self.steel_limit_stress = values[19] * strength
            self.frp_limit_strain = values[16] * peak_strain
            self.frp_limit_stress = values[17] * strength
            return
        var frp_ratio = 4.0 * values[10] / values[11]
        var stirrup_ratio = 4.0 * values[7] / (values[6] * values[12])
        var longitudinal_ratio = values[13] / (0.25 * 3.1416 * _power(values[12], 2.0))
        var effective_core = (
            1.0 - 0.5 * (values[6] - 2.0 * _power(values[7] / 3.1416, 0.5)) / values[12]
        )
        var steel_effectiveness = 0.0
        if effective_core > 0.0:
            steel_effectiveness = _min(
                _power(effective_core, values[17]) / (1.0 - longitudinal_ratio), 1.0
            )
        self.steel_factor = 0.5 * values[15] * steel_effectiveness * stirrup_ratio
        self.frp_factor = 0.5 * values[16] * values[14] * frp_ratio * values[8]
        self.steel_pressure = self.steel_factor * values[4]
        self.steel_confined = self._curve(self.steel_pressure, stiffness)
        self.steel_limit_strain = -0.004 - 1.4 * stirrup_ratio * values[4] * values[5] / abs(
            self.steel_confined.strength
        )
        if variant == 1:
            self.steel_limit_stress = self.steel_confined.response(self.steel_limit_strain).stress
            var frp_curve = self._curve(
                self.frp_factor * values[9] + self.steel_pressure, stiffness
            )
            var frp_secant = frp_curve.strength / frp_curve.peak_strain
            var ultimate_secant = stiffness / (1.0 + 2.0 * self.beta * values[9])
            self.frp_limit_strain = frp_curve.peak_strain * _power(
                frp_secant
                * (stiffness - ultimate_secant)
                / (ultimate_secant * (stiffness - frp_secant)),
                1.0 - frp_secant / stiffness,
            )
            self.frp_limit_stress = ultimate_secant * self.frp_limit_strain
            if abs(self.frp_limit_strain) > abs(self.steel_limit_strain):
                self.steel_limit_strain = self.frp_limit_strain
                self.steel_limit_stress = self.frp_limit_stress

    def _curve(self, pressure: Float64, stiffness: Float64) -> ConcreteZBHCurve:
        var strength = _confined_strength(self.unconfined.strength, pressure)
        var strain = self.unconfined.peak_strain * (
            1.0 + 5.0 * (strength / self.unconfined.strength - 1.0)
        )
        return ConcreteZBHCurve(strength, strain, stiffness / (stiffness - strength / strain))

    def _pressure_response(
        mut self, values: List[Float64], strain: Float64, smoothing: Bool
    ) -> Float64:
        var stiffness = values[2]
        var curve = self._curve(self.committed.pressure, stiffness)
        var ratio = strain / curve.peak_strain
        var stress = (
            curve.strength
            * ratio
            * curve.exponent
            / (curve.exponent - 1.0 + _power(ratio, curve.exponent))
        )
        var lateral = (stiffness * strain - stress) / (2.0 * self.beta * stress)
        self.trial.lateral_strain = lateral
        var frp_lateral = lateral
        var steel_lateral = abs(lateral)
        if not smoothing:
            frp_lateral = 0.0 if lateral >= values[9] else abs(lateral)
            if strain <= self.steel_limit_strain:
                steel_lateral = 0.0
        self.trial.pressure = self.frp_factor * frp_lateral + self.steel_factor * _min(
            values[3] * steel_lateral, values[4]
        )
        return stress

    def _fitted_primary(self, values: List[Float64], x: Float64) -> Float64:
        return (
            values[6] * _power(x, 3.0)
            + values[7] * _power(x, 2.0)
            + (values[2] * values[1] / values[0]) * x
        ) / (values[8] * _power(x, 2.0) + values[9] * x + 1.0)

    def _envelope(
        mut self,
        values: List[Float64],
        variant: Int,
        strain: Float64,
        increment: Float64,
        previous_stress: Float64,
    ) -> StressTangent:
        var stiffness = values[2]
        if variant == 0 or (variant == 1 and strain >= self.frp_limit_strain):
            var smoothing = variant == 1
            var divisor = 100000000.0 if smoothing else 10000.0
            var absolute_tolerance = 1.0e-11 if smoothing else 1.0e-7
            var stress = self._pressure_response(values, strain, smoothing)
            var iterations = 0
            while (
                abs(self.trial.pressure - self.committed.pressure)
                > _max(self.trial.pressure / divisor, absolute_tolerance)
                and iterations < 21
            ):
                # OpenSees also uses this pressure to start subsequent trials.
                self.committed.pressure = self.trial.pressure
                stress = self._pressure_response(values, strain, smoothing)
                iterations += 1
            return StressTangent(stress, (stress - previous_stress) / increment)
        var normalized = strain / values[1]
        if variant == 2 and normalized < values[16]:
            var yield_ratio = values[15]
            var stress: Float64
            if normalized < yield_ratio:
                stress = (
                    values[6] * _power(normalized, 3.0)
                    + values[7] * _power(normalized, 2.0)
                    + (stiffness * values[1] / values[0]) * strain / values[1]
                ) / (values[8] * _power(normalized, 2.0) + values[9] * normalized + 1.0)
            else:
                var dx = normalized - yield_ratio
                stress = self._fitted_primary(values, yield_ratio) + (
                    values[10] * _power(dx, 3.0) + values[11] * _power(dx, 2.0) + values[12] * dx
                ) / (values[13] * _power(dx, 2.0) + values[14] * dx + 1.0)
            stress *= values[0]
            self.trial.lateral_strain = (stiffness * strain - stress) / (2.0 * self.beta * stress)
            return StressTangent(stress, (stress - previous_stress) / increment)
        var before_steel_failure = (
            normalized
            <= values[18] if variant
            == 2 else (self.steel_pressure != 0.0 and strain >= self.steel_limit_strain)
        )
        var curve = self.steel_confined if before_steel_failure else self.unconfined
        var intercept = self.frp_limit_stress - (strain - self.frp_limit_strain) * stiffness
        if not before_steel_failure and (variant == 2 or self.steel_pressure != 0.0):
            var extrapolated = (
                self.frp_limit_stress
                - (self.steel_limit_strain - self.frp_limit_strain) * stiffness
            )
            intercept = (
                _min(self.steel_limit_stress, extrapolated)
                - (strain - self.steel_limit_strain) * stiffness
            )
        var response = curve.response(strain)
        var use_curve = (
            response.stress < intercept if variant == 2 else response.stress <= intercept
        )
        if not use_curve:
            response = StressTangent(intercept, -stiffness)
        self.trial.lateral_strain = (stiffness * strain - response.stress) / (
            2.0 * self.beta * response.stress
        )
        return response

    def evaluate(
        mut self,
        values: List[Float64],
        variant: Int,
        strain: Float64,
        previous_strain: Float64,
        previous_stress: Float64,
        previous_tangent: Float64,
    ) -> StressTangent:
        self.trial = self.committed
        ref trial = self.trial
        var increment = strain - previous_strain
        var stiffness = values[2]
        trial.minimum_strain = _min(strain, self.committed.minimum_strain)
        if abs(increment) < 2.220446049250313e-15:
            return StressTangent(previous_stress, previous_tangent)
        if strain > 0.0:
            trial.flag = 2
        elif (trial.flag == 4 and increment < 0.0) or (
            trial.flag != 4 and strain <= trial.minimum_strain
        ):
            trial.flag = 4
            return self._envelope(values, variant, strain, increment, previous_stress)
        elif trial.flag == 4:
            trial.unload_lateral_strain = self.committed.lateral_strain
            if variant == 2 and trial.unload_lateral_strain < 0.0:
                trial.unload_lateral_strain = 0.0
            var stiffness_ratio = 1.0 + 40.0 * trial.unload_lateral_strain
            trial.unload_force = previous_stress
            trial.unload_stiffness = stiffness
            trial.reload_stiffness = stiffness / stiffness_ratio
            trial.open_crack_zero = trial.minimum_strain - previous_stress / trial.reload_stiffness
            if variant == 2 and trial.open_crack_zero > 0.0:
                trial.reload_stiffness = previous_stress / trial.minimum_strain
                trial.unload_stiffness = trial.reload_stiffness * stiffness_ratio
                trial.open_crack_zero = 0.0
            trial.unload_zero = trial.minimum_strain - previous_stress / trial.unload_stiffness
            trial.lateral_slope = (
                0.4 * trial.unload_lateral_strain * trial.reload_stiffness / previous_stress
            )
            trial.flag = 1
            if strain > trial.open_crack_zero:
                trial.flag = 2
            elif strain <= trial.unload_zero:
                trial.flag = 0
                return self._unload_response(strain)
        elif strain > trial.open_crack_zero:
            trial.flag = 2
        elif trial.flag == 0 and strain <= trial.unload_zero:
            return self._unload_response(strain)
        elif trial.flag == 2:
            trial.lateral_strain = trial.unload_lateral_strain + (
                trial.lateral_slope * (strain - trial.minimum_strain)
            )
            return StressTangent(
                trial.reload_stiffness * (strain - trial.open_crack_zero), trial.reload_stiffness
            )
        elif trial.flag == 1 and increment < 0.0:
            trial.flag = 3
            trial.reload_zero = previous_strain
            trial.inner_reload_stiffness = trial.unload_force / (
                trial.minimum_strain - trial.reload_zero
            )
            return self._inner_reload_response(strain)
        elif trial.flag == 3 and strain <= trial.reload_zero:
            return self._inner_reload_response(strain)
        else:
            trial.flag = 1

        trial.lateral_strain = trial.unload_lateral_strain + (
            (stiffness / trial.reload_stiffness)
            * trial.lateral_slope
            * (trial.unload_zero - trial.minimum_strain)
        )
        return StressTangent(0.0, 1.0e-10)

    def _unload_response(mut self, strain: Float64) -> StressTangent:
        ref trial = self.trial
        trial.lateral_strain = trial.unload_lateral_strain + (
            (trial.unload_stiffness / trial.reload_stiffness)
            * trial.lateral_slope
            * (strain - trial.minimum_strain)
        )
        return StressTangent(
            trial.unload_stiffness * (strain - trial.unload_zero), trial.unload_stiffness
        )

    def _inner_reload_response(mut self, strain: Float64) -> StressTangent:
        ref trial = self.trial
        trial.lateral_strain = trial.unload_lateral_strain + (
            (trial.inner_reload_stiffness / trial.reload_stiffness)
            * trial.lateral_slope
            * (strain - trial.minimum_strain)
        )
        return StressTangent(
            trial.inner_reload_stiffness * (strain - trial.reload_zero),
            trial.inner_reload_stiffness,
        )


def concrete_zbh_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var response = state.concrete_zbh[0].evaluate(
        definition.parameters.value()[],
        Int(definition.p1),
        strain,
        state.eps_c,
        state.sig_c,
        state.tangent_c,
    )
    state.eps_t = strain
    state.sig_t = response.stress
    state.tangent_t = response.tangent
