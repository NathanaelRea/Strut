from std.math import nan, pow


@fieldwise_init
struct _Point(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64


@fieldwise_init
struct _Quadratic(ImplicitlyCopyable, Movable):
    var a: Float64
    var b: Float64
    var c: Float64


struct _History(ImplicitlyCopyable, Movable):
    var response: _Point
    var tangent: Float64
    var plastic_strain: Float64
    var tension_peak_strain: Float64
    var tension_end_strain: Float64
    var tension_unload: Float64
    var tension_reload: Float64
    var unload: _Point
    var envelope_unload: _Point
    var unload_stiffness: Float64
    var reload: _Point
    var reload_stiffness: Float64
    var reload_return: Float64
    var reference: _Point
    var deteriorated_stress: Float64
    var strength_ratio: Float64
    var gamma: Float64
    var beta: Float64
    var full_recovery: Float64
    var full_strength: Float64
    var cycles: Int
    var effective_cycles: Int
    var loading: Bool
    var minor_reload: Bool
    var crushed: Bool

    def __init__(
        out self, stiffness: Float64, tensile_strength: Float64, tension_softening: Float64
    ):
        self.response = _Point(0.0, 0.0)
        self.tangent = stiffness
        self.plastic_strain = 0.0
        self.tension_peak_strain = tensile_strength / stiffness
        self.tension_end_strain = self.tension_peak_strain + tensile_strength / tension_softening
        self.tension_unload = stiffness
        self.tension_reload = stiffness
        self.unload = _Point(0.0, 0.0)
        self.envelope_unload = _Point(0.0, 0.0)
        self.unload_stiffness = stiffness
        self.reload = _Point(0.0, 0.0)
        self.reload_stiffness = 0.0
        self.reload_return = 0.0
        self.reference = _Point(0.0, 0.0)
        self.deteriorated_stress = 0.0
        self.strength_ratio = 1.0
        self.gamma = 0.0
        self.beta = 0.0
        self.full_recovery = 0.0
        self.full_strength = 1.0
        self.cycles = 0
        self.effective_cycles = 1
        self.loading = True
        self.minor_reload = False
        self.crushed = False


struct FRPConfinedConcrete02History(Copyable, Movable):
    var stiffness: Float64
    var strength: Float64
    var ultimate_strain: Float64
    var compression_slope: Float64
    var transition: Float64
    var tension_softening: Float64
    var unit_scale: Float64
    var trial: _History
    var committed: _History
    var previous: _Point
    var previous_tangent: Float64
    var previous_reference: _Point

    def __init__(out self, parameters: List[Float64]):
        var count = len(parameters)
        self.stiffness = parameters[1]
        self.strength = -parameters[0]
        var peak_strain = -parameters[2]
        var ultimate_stress = 0.85 * self.strength
        var ultimate_strain = peak_strain * 1.75
        if count == 8:
            ultimate_stress = -parameters[3]
            ultimate_strain = -parameters[4]
        elif count == 10:
            var pressure = parameters[4] * parameters[3] * parameters[5] / parameters[6]
            var pressure_ratio = pressure / self.strength
            var strain_ratio = parameters[5] / peak_strain
            ultimate_stress = self.strength * (1.0 + 3.5 * pressure_ratio - 0.035 * strain_ratio)
            ultimate_strain = peak_strain * (
                1.75 + 6.5 * pow(pressure_ratio, 0.8) * pow(strain_ratio, 0.65)
            )
        self.ultimate_strain = ultimate_strain
        self.compression_slope = (ultimate_stress - self.strength) / ultimate_strain
        self.transition = 2.0 * self.strength / (self.stiffness - self.compression_slope)
        self.tension_softening = parameters[count - 2]
        self.unit_scale = 6.895 if Int(parameters[count - 1]) == 0 else 1.0
        self.trial = _History(self.stiffness, -parameters[count - 3], self.tension_softening)
        self.committed = self.trial
        self.previous = _Point(0.0, 0.0)
        self.previous_tangent = self.stiffness
        self.previous_reference = _Point(0.0, 0.0)

    def commit(mut self):
        self.committed = self.trial
        self.previous = self.trial.response
        self.previous_tangent = self.trial.tangent
        self.previous_reference = self.trial.reference

    def revert(mut self):
        self.trial = self.committed
        self.trial.response = self.previous
        self.trial.tangent = self.previous_tangent
        self.trial.reference = self.previous_reference

    def response(self) -> Tuple[Float64, Float64, Float64]:
        return (-self.trial.response.strain, -self.trial.response.stress, self.trial.tangent)

    def update_reference(mut self):
        ref step = self.trial
        if step.cycles == 1:
            step.reference = step.envelope_unload
        elif step.unload.strain <= self.previous_reference.strain:
            step.reference = _Point(self.previous_reference.strain, step.deteriorated_stress)
        else:
            step.reference = step.unload
        self.previous_reference = step.reference

    def update_plastic_strain(mut self):
        ref step = self.trial
        var envelope_strain = step.envelope_unload.strain
        if step.cycles == 1:
            var factor = 0.87 - 0.004 * self.strength * self.unit_scale
            if envelope_strain > 0.0 and envelope_strain <= 0.001:
                step.plastic_strain = 0.0
            elif envelope_strain >= 0.001 and envelope_strain < 0.0035:
                step.plastic_strain = (1.4 * factor - 0.64) * (envelope_strain - 0.001)
            elif envelope_strain >= 0.0035 and envelope_strain <= self.ultimate_strain:
                step.plastic_strain = factor * envelope_strain - 0.0016
            return
        var k = Float64(step.effective_cycles)
        if k == 1.0 or k >= 6.0:
            step.full_recovery = 1.0
        elif envelope_strain >= 0.0 and envelope_strain <= 0.001:
            step.full_recovery = 1.0
        elif envelope_strain > 0.001 and envelope_strain < 0.0035:
            step.full_recovery = 1.0 + 400.0 * (0.0212 * k - 0.12) * (envelope_strain - 0.001)
        elif envelope_strain > 0.0035 and envelope_strain <= self.ultimate_strain:
            step.full_recovery = 0.0212 * k + 0.88
        var candidate = step.full_recovery - 0.25 * (step.gamma - 1.0)
        var omega = 1.0 if 1.0 < candidate else candidate
        step.plastic_strain = (1.0 - omega) * step.unload.strain + omega * step.plastic_strain

    def deteriorate(mut self):
        ref step = self.trial
        var factor = step.strength_ratio
        var e = step.envelope_unload.strain
        if step.cycles == 1:
            if e >= 0.0 and e <= 0.001:
                factor = 1.0
            elif e > 0.001 and e < 0.002:
                factor = 1.0 - 80.0 * (e - 0.001)
            else:
                factor = 0.92
        elif step.cycles >= 2:
            var k = Float64(step.effective_cycles)
            if k == 1.0 or k >= 6.0 or e <= 0.001:
                step.full_strength = 1.0
            elif e > 0.001 and e < 0.002:
                step.full_strength = 1.0 + 1000.0 * (0.013 * k - 0.075) * (e - 0.001)
            else:
                step.full_strength = 0.013 * k + 0.925
            var candidate = step.full_strength - 0.2 * (step.beta - 1.0)
            factor = 1.0 if 1.0 < candidate else candidate
        step.strength_ratio = factor
        step.deteriorated_stress = factor * step.reference.stress

    def compression_envelope(mut self, strain: Float64):
        ref step = self.trial
        step.minor_reload = False
        if strain >= 0.0 and strain <= self.transition:
            var slope_change = self.stiffness - self.compression_slope
            step.response.stress = (
                self.stiffness * strain - pow(slope_change * strain, 2.0) / 4.0 / self.strength
            )
            step.tangent = self.stiffness - pow(slope_change, 2.0) * strain / 2.0 / self.strength
        elif strain > self.transition and strain <= self.ultimate_strain:
            step.response.stress = self.strength + self.compression_slope * strain
            step.tangent = self.compression_slope
        elif strain > self.ultimate_strain:
            step.response.stress = 0.0
            step.tangent = 1e-15

    def compression_unload(mut self, strain: Float64):
        ref step = self.trial
        var e = step.unload.strain
        var plastic = step.plastic_strain
        var p = 350.0 * e + 3.0
        var initial = 0.5 * self.strength / e if e != 0.0 else self.stiffness
        var secant = step.unload.stress / (e - plastic) if e != plastic else self.stiffness
        var unload = initial if initial < secant else secant
        var a = (step.unload.stress - unload * (e - plastic)) / (
            pow(e, p) - pow(plastic, p) - p * pow(plastic, p - 1.0) * (e - plastic)
        )
        var b = unload - p * pow(plastic, p - 1.0) * a
        var c = -a * pow(plastic, p) - b * plastic
        step.response.stress = a * pow(strain, p) + b * strain + c
        step.tangent = a * p * pow(strain, p - 1.0) + b
        step.unload_stiffness = unload

    def compression_reload(mut self, strain: Float64):
        ref step = self.trial
        var reference = step.reference.strain
        if strain >= step.reload.strain and strain <= reference:
            var e = step.envelope_unload.strain
            var force = step.envelope_unload.stress
            var above = step.reload.stress > 0.85 * force
            if e != step.reload.strain and (
                e <= 0.001
                or (
                    e > 0.001
                    and above
                    and (step.cycles == 1 or (step.cycles > 1 and step.reload_return == e))
                )
            ):
                step.reload_return = e
                step.reload_stiffness = (force - step.reload.stress) / (e - step.reload.strain)
                step.minor_reload = True
            elif reference != step.reload.strain:
                step.reload_stiffness = (step.deteriorated_stress - step.reload.stress) / (
                    reference - step.reload.strain
                )
                step.minor_reload = False
            step.response.stress = step.reload.stress + step.reload_stiffness * (
                strain - step.reload.strain
            )
            step.tangent = step.reload_stiffness
        elif strain > reference:
            if not step.minor_reload:
                var curve = self.reload_curve()
                if strain <= self.trial.reload_return:
                    self.trial.response.stress = (
                        curve.a * pow(strain, 2.0) + curve.b * strain + curve.c
                    )
                    self.trial.tangent = 2.0 * curve.a * strain + curve.b
                    return
            self.trial.cycles = 0
            self.compression_envelope(strain)

    def reload_curve(mut self) -> _Quadratic:
        ref step = self.trial
        var d = self.stiffness - self.compression_slope
        var r = step.reference.strain
        var k = step.reload_stiffness
        var f = step.deteriorated_stress
        var a: Float64
        var b: Float64
        var c: Float64
        if step.envelope_unload.strain < self.transition:
            a = (pow(d, 2.0) * (k * r - f) + pow(self.stiffness - k, 2.0) * self.strength) / (
                4.0 * (f - self.stiffness * r) * self.strength + pow(d * r, 2.0)
            )
            b = k - 2.0 * a * r
            c = f - a * pow(r, 2.0) - b * r
            step.reload_return = (self.stiffness - b) / (
                2.0 * a + pow(d, 2.0) / self.strength / 2.0
            )
            if (
                not (step.reload_return >= self.transition)
                or f - self.strength - self.compression_slope * r == 0.0
            ):
                return _Quadratic(a, b, c)
        var offset = f - self.strength - self.compression_slope * r
        if offset == 0.0:
            var invalid = nan[DType.float64]()
            return _Quadratic(invalid, invalid, invalid)
        a = pow(k - self.compression_slope, 2.0) / (4.0 * offset)
        b = k - 2.0 * a * r
        c = f - a * pow(r, 2.0) - b * r
        step.reload_return = (self.compression_slope - b) / (2.0 * a)
        return _Quadratic(a, b, c)

    def tension(mut self, strain: Float64):
        ref step = self.trial
        var plastic = step.plastic_strain
        if strain <= step.tension_end_strain + plastic or abs(step.tension_reload) < 1.0:
            step.tension_unload = 0.0
            step.tension_reload = 0.0
            step.response.stress = 0.0
            step.tangent = 1e-15
            return
        if strain > self.previous.strain:
            if not step.loading:
                if (
                    self.previous.strain <= step.tension_peak_strain + plastic
                    and plastic != self.previous.strain
                ):
                    step.tension_reload = -self.previous.stress / (plastic - self.previous.strain)
                step.tension_unload = step.tension_reload
            step.loading = True
            step.response.stress = (strain - plastic) * step.tension_reload
            step.tangent = step.tension_reload
            return
        step.loading = False
        if not (step.tension_unload < step.unload_stiffness):
            step.tension_unload = step.unload_stiffness
        step.tension_peak_strain = step.tension_end_strain / (
            step.tension_unload / self.tension_softening + 1.0
        )
        var offset = strain - plastic
        if offset <= 0.0 and offset >= step.tension_peak_strain:
            step.response.stress = step.tension_unload * offset
            step.tangent = step.tension_unload
        elif offset <= 0.0 and offset > step.tension_end_strain:
            step.response.stress = (
                step.tension_unload * step.tension_peak_strain
                - self.tension_softening * (offset - step.tension_peak_strain)
            )
            step.tangent = -self.tension_softening
        elif offset <= step.tension_end_strain:
            step.response.stress = 0.0
            step.tangent = 1e-15

    def trial_strain(mut self, eps: Float64):
        var strain = -eps
        self.trial.response.strain = strain
        if self.trial.crushed:
            self.trial.response.stress = 0.0
            self.trial.tangent = 1e-15
            self.previous = self.trial.response
            return
        if strain == self.previous.strain and self.previous.strain == 0.0:
            self.trial.response.stress = 0.0
            self.previous = self.trial.response
            return
        if abs(strain - self.previous.strain) <= 1e-15:
            self.trial.response = self.previous
            self.trial.tangent = self.previous_tangent
            return
        if not (strain >= self.trial.plastic_strain):
            self.tension(strain)
            return
        if strain > self.ultimate_strain:
            self.trial.response.stress = 0.0
            self.trial.tangent = 1e-15
            self.previous = self.trial.response
            self.trial.crushed = True
            return

        if strain > self.previous.strain:
            if not self.trial.loading or self.previous.strain < self.trial.plastic_strain:
                self.trial.reload = self.previous
                if self.previous.strain < self.trial.plastic_strain:
                    self.trial.reload = _Point(self.trial.plastic_strain, 0.0)
                var envelope_stress = self.trial.envelope_unload.stress
                var degraded_stress = self.trial.deteriorated_stress
                if self.trial.cycles == 1 and envelope_stress != 0.0:
                    self.trial.beta = (envelope_stress - self.trial.reload.stress) / envelope_stress
                elif self.trial.cycles >= 2 and degraded_stress != 0.0:
                    self.trial.beta = (
                        self.trial.unload.stress - self.trial.reload.stress
                    ) / degraded_stress
                self.deteriorate()
            self.trial.loading = True
            if self.trial.cycles == 0:
                self.compression_envelope(strain)
            elif self.trial.cycles >= 1:
                self.compression_reload(strain)
            return

        if self.trial.loading:
            if self.previous.stress > self.trial.envelope_unload.stress:
                self.trial.cycles = 1
            elif self.previous.stress <= self.trial.envelope_unload.stress:
                self.trial.cycles += 1
            self.trial.unload = self.previous
            if self.trial.cycles == 1:
                self.trial.envelope_unload = self.trial.unload
            self.update_reference()
            var span = self.previous_reference.strain - self.trial.plastic_strain
            if self.trial.cycles >= 2 and span != 0.0:
                self.trial.gamma = (self.trial.unload.strain - self.trial.plastic_strain) / span
                if self.trial.gamma > 0.7 and self.trial.beta > 0.7:
                    self.trial.effective_cycles += 1
            self.update_plastic_strain()
        self.trial.loading = False
        if self.trial.cycles == 1:
            self.trial.effective_cycles = 1
        if self.trial.cycles >= 1:
            self.compression_unload(strain)
