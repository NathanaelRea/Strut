from std.math import exp, log, pow


struct Concrete07History(ImplicitlyCopyable, Movable):
    var minimum_strain: Float64
    var minimum_stress: Float64
    var unload_strain: Float64
    var unload_stress: Float64
    var unload_stiffness: Float64
    var maximum_strain: Float64
    var maximum_stress: Float64
    var reload_strain: Float64
    var reload_stress: Float64
    var crack_closure_zero: Float64
    var crack_closure_strain: Float64
    var crack_closure_stress: Float64
    var loading: Int
    var cracked: Bool
    var rule: Int
    var strain: Float64
    var stress: Float64
    var tangent: Float64

    def __init__(out self, modulus: Float64):
        self.minimum_strain = 0.0
        self.minimum_stress = 0.0
        self.unload_strain = 0.0
        self.unload_stress = 0.0
        self.unload_stiffness = 0.0
        self.maximum_strain = 0.0
        self.maximum_stress = 0.0
        self.reload_strain = 0.0
        self.reload_stress = 0.0
        self.crack_closure_zero = 0.0
        self.crack_closure_strain = 0.0
        self.crack_closure_stress = 0.0
        self.loading = 0
        self.cracked = False
        self.rule = 0
        self.strain = 0.0
        self.stress = 0.0
        self.tangent = modulus

    def reset_from_commit(mut self, committed: Self):
        # setTrialStrain leaves the crack-closure point and trial tangent intact.
        var zero = self.crack_closure_zero
        var strain = self.crack_closure_strain
        var stress = self.crack_closure_stress
        var tangent = self.tangent
        self = committed
        self.crack_closure_zero = zero
        self.crack_closure_strain = strain
        self.crack_closure_stress = stress
        self.tangent = tangent

    def _envelope(
        self, params: Concrete07Parameters, x: Float64, direction: Int
    ) -> Tuple[Float64, Float64, Int]:
        var tension = direction >= 0
        var knee = params.tension_knee if tension else params.compression_knee
        var limit = params.crack_limit if tension else params.spall_limit
        var peak = params.tension_strength if tension else params.compression_strength
        var n = params.tension_n if tension else params.compression_n
        if x < knee:
            var y, z = _tsai(x, n, params.shape)
            return (peak * y, params.modulus * z, 2 if tension else 1)
        if x <= limit:
            var y, z = _tsai(knee, n, params.shape)
            return (peak * (y + n * z * (x - knee)), params.modulus * z, 2 if tension else 1)
        return (0.0, 0.0, 6 if tension else 5)

    def evaluate(
        mut self,
        params: Concrete07Parameters,
        strain: Float64,
        committed_strain: Float64,
        committed_stress: Float64,
        committed_tangent: Float64,
    ):
        self.strain = strain
        var increment = strain - committed_strain
        comptime tension_origin = 0.0
        var compression_strain: Float64
        var compression_stress: Float64
        var compression_secant: Float64
        var plastic_compression: Float64
        var tension_strain: Float64
        var tension_stress: Float64 = self.maximum_stress
        var tension_secant: Float64
        var plastic_tension: Float64
        var normalized_strain: Float64
        compression_strain = self.minimum_strain
        compression_stress = self.minimum_stress
        compression_secant = params.modulus * (
            (compression_stress / (params.modulus * params.compression_peak_strain) + 0.57)
            / (compression_strain / params.compression_peak_strain + 0.57)
        )
        plastic_compression = compression_strain - compression_stress / compression_secant
        tension_strain = self.maximum_strain
        if (
            tension_strain == 0
            and compression_strain / params.compression_peak_strain <= params.spall_limit
        ):
            var saved_rule: Int = self.rule
            tension_strain = (
                compression_strain / params.compression_peak_strain * params.tension_peak_strain
            )
            var response = self._envelope(params, tension_strain / params.tension_peak_strain, 1)
            tension_stress = response[0]
            self.rule = response[2]
            self.rule = saved_rule
            self.maximum_strain = tension_strain
            self.maximum_stress = tension_stress
        elif compression_strain / params.compression_peak_strain > params.spall_limit:
            self.cracked = True
        else:
            tension_stress = self.maximum_stress
        tension_secant = params.modulus * (
            (tension_stress / (params.modulus * params.tension_peak_strain) + 0.67)
            / ((tension_strain - tension_origin) / params.tension_peak_strain + 0.67)
        )
        plastic_tension = tension_strain - tension_stress / tension_secant
        if plastic_tension < 0:
            plastic_tension = 0
        if self.strain >= 0.0:
            normalized_strain = abs((self.strain - tension_origin) / params.tension_peak_strain)
            if normalized_strain > params.crack_limit:
                self.cracked = True
        else:
            normalized_strain = self.strain / params.compression_peak_strain
        if abs(increment) <= 2.220446049250313e-16:
            self.stress = committed_stress
            return
        if self.loading == 0:
            if self.strain >= 0:
                var response = self._envelope(params, normalized_strain, 1)
                self.stress = response[0]
                self.tangent = response[1]
                self.rule = response[2]
                self.loading = -1
                self.maximum_strain = self.strain
                self.maximum_stress = self.stress
            else:
                var response = self._envelope(params, normalized_strain, -1)
                self.stress = response[0]
                self.tangent = response[1]
                self.rule = response[2]
                self.loading = 1
                self.minimum_strain = self.strain
                self.minimum_stress = self.stress
            return
        if self.loading > 0:
            if increment < 0.0:
                if self.strain <= compression_strain:
                    var response = self._envelope(params, normalized_strain, -1)
                    self.stress = response[0]
                    self.tangent = response[1]
                    self.rule = response[2]
                    self.minimum_strain = self.strain
                    self.minimum_stress = self.stress
                    return
                elif self.strain < plastic_tension and not self.cracked:
                    if self.rule == 71:
                        var reverse_compression_strain: Float64
                        var reverse_compression_stress: Float64
                        reverse_compression_strain = self.reload_strain
                        reverse_compression_stress = self.reload_stress
                        self.tangent = (compression_stress - reverse_compression_stress) / (
                            compression_strain - reverse_compression_strain
                        )
                        self.stress = (
                            self.tangent * (self.strain - reverse_compression_strain)
                            + reverse_compression_stress
                        )
                        self.rule = 71
                        return
                    elif self.rule == 11:
                        var reversal_strain: Float64 = self.reload_strain
                        var reversal_stress: Float64 = self.reload_stress
                        var plastic_tension_tangent: Float64
                        var end_stress: Float64
                        var end_strain: Float64
                        var compression_reload_tangent: Float64
                        plastic_tension_tangent = params.modulus / (
                            pow(
                                abs((tension_strain - tension_origin) / params.tension_peak_strain),
                                1.1,
                            )
                            + 1.00
                        )
                        compression_reload_tangent = compression_stress / (
                            compression_strain - plastic_compression
                        )
                        end_strain = compression_strain - (
                            reversal_strain - plastic_compression
                        ) / (tension_strain - plastic_compression) * (
                            compression_strain - plastic_tension
                        )
                        if self.strain > end_strain:
                            var response = _stress_transition(
                                end_strain,
                                plastic_tension,
                                0.0,
                                plastic_tension_tangent,
                                compression_strain,
                                compression_stress,
                                compression_reload_tangent,
                            )
                            end_stress = response[0]
                            self.tangent = (end_stress - reversal_stress) / (
                                end_strain - reversal_strain
                            )
                            self.stress = (
                                self.tangent * (self.strain - reversal_strain) + reversal_stress
                            )
                            self.rule = 11
                            return
                        else:
                            var response = _stress_transition(
                                self.strain,
                                plastic_tension,
                                0.0,
                                plastic_tension_tangent,
                                compression_strain,
                                compression_stress,
                                compression_reload_tangent,
                            )
                            self.stress = response[0]
                            self.tangent = response[1]
                            self.rule = 10
                            return
                    else:
                        var compression_reload_tangent: Float64
                        var plastic_tension_tangent: Float64
                        if compression_strain == 0 and compression_stress == 0:
                            compression_strain = -0.00002
                            var response = self._envelope(
                                params, compression_strain / params.compression_peak_strain, -1
                            )
                            compression_stress = response[0]
                            self.rule = response[2]
                            self.minimum_strain = compression_strain
                            self.minimum_stress = compression_stress
                            compression_secant = params.modulus * (
                                (
                                    compression_stress
                                    / (params.modulus * params.compression_peak_strain)
                                    + 0.57
                                )
                                / (compression_strain / params.compression_peak_strain + 0.57)
                            )
                            plastic_compression = (
                                compression_strain - compression_stress / compression_secant
                            )
                        compression_reload_tangent = compression_stress / (
                            compression_strain - plastic_compression
                        )
                        plastic_tension_tangent = params.modulus / (
                            pow(
                                abs((tension_strain - tension_origin) / params.tension_peak_strain),
                                1.1,
                            )
                            + 1.00
                        )
                        var response = _stress_transition(
                            self.strain,
                            plastic_tension,
                            0.0,
                            plastic_tension_tangent,
                            compression_strain,
                            compression_stress,
                            compression_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 10
                        return
                elif not self.cracked:
                    if self.rule == 4:
                        var plastic_tension_tangent: Float64
                        plastic_tension_tangent = params.modulus / (
                            pow(
                                abs((tension_strain - tension_origin) / params.tension_peak_strain),
                                1.1,
                            )
                            + 1.00
                        )
                        var response = _stress_transition(
                            self.strain,
                            tension_strain,
                            tension_stress,
                            params.modulus,
                            plastic_tension,
                            0.0,
                            plastic_tension_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 4
                        return
                    elif self.rule == 811 and self.strain > self.unload_strain:
                        var scaled_tension_reload_tangent: Float64
                        var reverse_tension_strain: Float64
                        var reverse_tension_stress: Float64
                        reverse_tension_strain = self.unload_strain
                        reverse_tension_stress = self.unload_stress
                        scaled_tension_reload_tangent = (
                            tension_stress - reverse_tension_stress
                        ) / (tension_strain - reverse_tension_strain)
                        self.tangent = scaled_tension_reload_tangent
                        self.stress = (
                            self.tangent * (self.strain - reverse_tension_strain)
                            + reverse_tension_stress
                        )
                        self.rule = 811
                        return
                    elif self.rule == 11:
                        var reversal_strain: Float64 = self.reload_strain
                        var reversal_stress: Float64 = self.reload_stress
                        var plastic_tension_tangent: Float64
                        var end_stress: Float64
                        var end_strain: Float64
                        var compression_reload_tangent: Float64
                        plastic_tension_tangent = params.modulus / (
                            pow(
                                abs((tension_strain - tension_origin) / params.tension_peak_strain),
                                1.1,
                            )
                            + 1.00
                        )
                        compression_reload_tangent = compression_stress / (
                            compression_strain - plastic_compression
                        )
                        end_strain = compression_strain - (
                            reversal_strain - plastic_compression
                        ) / (tension_strain - plastic_compression) * (
                            compression_strain - plastic_tension
                        )
                        if self.strain > end_strain:
                            var response = _stress_transition(
                                end_strain,
                                plastic_tension,
                                0.0,
                                plastic_tension_tangent,
                                compression_strain,
                                compression_stress,
                                compression_reload_tangent,
                            )
                            end_stress = response[0]
                            self.tangent = (end_stress - reversal_stress) / (
                                end_strain - reversal_strain
                            )
                            self.stress = (
                                self.tangent * (self.strain - reversal_strain) + reversal_stress
                            )
                            self.rule = 11
                            return
                        else:
                            var response = _stress_transition(
                                self.strain,
                                plastic_tension,
                                0.0,
                                plastic_tension_tangent,
                                compression_strain,
                                compression_stress,
                                compression_reload_tangent,
                            )
                            self.stress = response[0]
                            self.tangent = response[1]
                            self.rule = 10
                            return
                    else:
                        var plastic_tension_tangent: Float64
                        plastic_tension_tangent = params.modulus / (
                            pow(
                                abs((tension_strain - tension_origin) / params.tension_peak_strain),
                                1.1,
                            )
                            + 1.00
                        )
                        var response = _stress_transition(
                            self.strain,
                            tension_strain,
                            tension_stress,
                            params.modulus,
                            plastic_tension,
                            0.0,
                            plastic_tension_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 4
                        return
                elif self.rule == 71:
                    var reverse_compression_strain: Float64
                    var reverse_compression_stress: Float64
                    var scaled_compression_reload_tangent: Float64
                    reverse_compression_strain = self.reload_strain
                    reverse_compression_stress = self.reload_stress
                    scaled_compression_reload_tangent = (
                        compression_stress - reverse_compression_stress
                    ) / (compression_strain - reverse_compression_strain)
                    self.tangent = scaled_compression_reload_tangent
                    self.stress = (
                        self.tangent * (self.strain - reverse_compression_strain)
                        + reverse_compression_stress
                    )
                    self.rule = 71
                    return
                elif self.rule == 15:
                    var start_strain: Float64 = self.crack_closure_strain
                    var start_stress: Float64 = self.crack_closure_stress
                    var reversal_strain: Float64 = self.reload_strain
                    var reversal_stress: Float64 = self.reload_stress
                    if self.strain > start_strain:
                        self.tangent = (start_stress - reversal_stress) / (
                            start_strain - reversal_strain
                        )
                        self.stress = (
                            self.tangent * (self.strain - reversal_strain) + reversal_stress
                        )
                        self.rule = 15
                        return
                    else:
                        var compression_reload_tangent: Float64
                        compression_reload_tangent = compression_stress / (
                            compression_strain - plastic_compression
                        )
                        _ = (compression_stress) / (compression_strain - self.crack_closure_zero)
                        var response = _crack_closure(
                            self.strain,
                            self.crack_closure_zero,
                            compression_strain,
                            compression_stress,
                            compression_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 13
                        return
                else:
                    if compression_strain / params.compression_peak_strain >= params.spall_limit:
                        self.stress = 0.0
                        self.tangent = 0.0
                        self.rule = 5
                        self.cracked = True
                        return
                    var reversal_strain: Float64
                    var compression_reload_tangent: Float64
                    reversal_strain = self.crack_closure_zero
                    compression_reload_tangent = compression_stress / (
                        compression_strain - plastic_compression
                    )
                    _ = (compression_stress) / (compression_strain - reversal_strain)
                    var response = _crack_closure(
                        self.strain,
                        reversal_strain,
                        compression_strain,
                        compression_stress,
                        compression_reload_tangent,
                    )
                    self.stress = response[0]
                    self.tangent = response[1]
                    self.rule = 13
                    return
            elif increment > 0.0:
                if self.rule == 1:
                    self.loading = -1
                    self.minimum_stress = committed_stress
                    self.minimum_strain = committed_strain
                    compression_strain = committed_strain
                    compression_stress = committed_stress
                    var plastic_compression_tangent: Float64
                    var tension_reload_tangent: Float64
                    plastic_compression_tangent = (
                        0.1
                        * params.modulus
                        * exp(-2 * (compression_strain / params.compression_peak_strain))
                    )
                    tension_reload_tangent = tension_stress / (tension_strain - plastic_tension)
                    if self.strain <= plastic_compression:
                        var response = _stress_transition(
                            self.strain,
                            compression_strain,
                            compression_stress,
                            params.modulus,
                            plastic_compression,
                            0.0,
                            plastic_compression_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 3
                        return
                    elif self.strain < tension_strain and not self.cracked:
                        var response = _stress_transition(
                            self.strain,
                            plastic_compression,
                            0.0,
                            plastic_compression_tangent,
                            tension_strain,
                            tension_stress,
                            tension_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 9
                        return
                    elif not self.cracked:
                        var response = self._envelope(params, normalized_strain, 1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.maximum_strain = self.strain
                        self.maximum_stress = self.stress
                        return
                    else:
                        self.stress = 0.0
                        self.strain = 0.0
                        self.rule = 6
                        return
                elif self.rule == 4:
                    self.loading = -1
                    var reverse_tension_strain: Float64 = committed_strain
                    var reverse_tension_stress: Float64 = committed_stress
                    self.unload_strain = reverse_tension_strain
                    self.unload_stress = reverse_tension_stress
                    if self.strain < tension_strain:
                        self.tangent = (tension_stress - reverse_tension_stress) / (
                            tension_strain - reverse_tension_strain
                        )
                        self.stress = (
                            self.tangent * (self.strain - reverse_tension_strain)
                            + reverse_tension_stress
                        )
                        self.rule = 81
                        return
                    else:
                        var response = self._envelope(params, normalized_strain, 1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.maximum_strain = self.strain
                        self.maximum_stress = self.stress
                        return
                elif self.rule == 811:
                    self.loading = -1
                    var reverse_tension_strain: Float64 = self.unload_strain
                    var reverse_tension_stress: Float64 = self.unload_stress
                    if self.strain < tension_strain:
                        self.tangent = (tension_stress - reverse_tension_stress) / (
                            tension_strain - reverse_tension_strain
                        )
                        self.stress = (
                            self.tangent * (self.strain - reverse_tension_strain)
                            + reverse_tension_stress
                        )
                        self.rule = 81
                        return
                    else:
                        var response = self._envelope(params, normalized_strain, 1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.maximum_strain = self.strain
                        self.maximum_stress = self.stress
                        return
                elif self.rule == 71:
                    self.loading = -1
                    var reverse_compression_strain: Float64
                    var reverse_compression_stress: Float64
                    reverse_compression_strain = self.reload_strain
                    reverse_compression_stress = self.reload_stress
                    if self.strain < reverse_compression_strain:
                        self.tangent = (compression_stress - reverse_compression_stress) / (
                            compression_strain - reverse_compression_strain
                        )
                        self.stress = (
                            self.tangent * (self.strain - reverse_compression_strain)
                            + reverse_compression_stress
                        )
                        self.rule = 711
                        return
                    var plastic_compression_tangent: Float64
                    var tension_reload_tangent: Float64
                    plastic_compression_tangent = (
                        0.1
                        * params.modulus
                        * exp(-2 * (compression_strain / params.compression_peak_strain))
                    )
                    tension_reload_tangent = tension_stress / (tension_strain - plastic_tension)
                    if self.strain <= plastic_compression:
                        var response = _stress_transition(
                            self.strain,
                            compression_strain,
                            compression_stress,
                            params.modulus,
                            plastic_compression,
                            0.0,
                            plastic_compression_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 3
                        return
                    elif self.strain < tension_strain and not self.cracked:
                        var response = _stress_transition(
                            self.strain,
                            plastic_compression,
                            0.0,
                            plastic_compression_tangent,
                            tension_strain,
                            tension_stress,
                            tension_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 9
                        return
                    elif not self.cracked:
                        var response = self._envelope(params, normalized_strain, 1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.maximum_strain = self.strain
                        self.maximum_stress = self.stress
                        return
                    else:
                        self.stress = 0.0
                        self.strain = 0.0
                        self.rule = 6
                        return
                elif self.rule == 10 or self.rule == 11:
                    self.loading = -1
                    var reversal_strain: Float64 = committed_strain
                    var reversal_stress: Float64 = committed_stress
                    var plastic_compression_tangent: Float64
                    var start_stress: Float64
                    var start_strain: Float64
                    var tension_reload_tangent: Float64
                    self.unload_strain = reversal_strain
                    self.unload_stress = reversal_stress
                    self.unload_stiffness = committed_tangent
                    plastic_compression_tangent = (
                        0.1
                        * params.modulus
                        * exp(-2 * (compression_strain / params.compression_peak_strain))
                    )
                    tension_reload_tangent = tension_stress / (tension_strain - plastic_tension)
                    start_strain = (compression_strain - reversal_strain) / (
                        compression_strain - plastic_tension
                    ) * (tension_strain - plastic_compression) + plastic_compression
                    if self.strain < start_strain:
                        var response = _stress_transition(
                            start_strain,
                            plastic_compression,
                            0.0,
                            plastic_compression_tangent,
                            tension_strain,
                            tension_stress,
                            tension_reload_tangent,
                        )
                        start_stress = response[0]
                        self.tangent = (start_stress - reversal_stress) / (
                            start_strain - reversal_strain
                        )
                        self.stress = (
                            self.tangent * (self.strain - reversal_strain) + reversal_stress
                        )
                        self.rule = 12
                        return
                    elif self.strain < tension_strain:
                        var response = _stress_transition(
                            self.strain,
                            plastic_compression,
                            0.0,
                            plastic_compression_tangent,
                            tension_strain,
                            tension_stress,
                            tension_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 9
                        return
                    else:
                        var response = self._envelope(params, normalized_strain, 1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.maximum_strain = self.strain
                        self.maximum_stress = self.stress
                        return
                else:
                    self.loading = -1
                    if self.rule == 5:
                        self.stress = 0.0
                        self.tangent = 0.0
                        self.cracked = True
                        self.rule = 6
                        return
                    var reversal_strain: Float64 = committed_strain
                    var reversal_stress: Float64 = committed_stress
                    self.unload_stiffness = committed_tangent
                    self.unload_strain = reversal_strain
                    self.unload_stress = reversal_stress
                    var end_strain: Float64 = reversal_strain - reversal_stress / compression_secant
                    if self.strain < end_strain:
                        if self.rule == 13:
                            self.crack_closure_strain = reversal_strain
                            self.crack_closure_stress = reversal_stress
                        self.tangent = (0.0 - reversal_stress) / (end_strain - reversal_strain)
                        self.stress = (
                            self.tangent * (self.strain - reversal_strain) + reversal_stress
                        )
                        self.rule = 14
                        return
                    self.stress = 0.0
                    self.tangent = 0.0
                    self.rule = 6
                    return
        if self.loading < 0:
            if increment > 0.0:
                if self.strain > tension_strain and not self.cracked:
                    var response = self._envelope(params, normalized_strain, 1)
                    self.stress = response[0]
                    self.tangent = response[1]
                    self.rule = response[2]
                    self.maximum_strain = self.strain
                    self.maximum_stress = self.stress
                    return
                elif self.strain > plastic_compression and not self.cracked:
                    if self.rule == 81:
                        var scaled_tension_reload_tangent: Float64
                        var reverse_tension_strain: Float64
                        var reverse_tension_stress: Float64
                        reverse_tension_strain = self.unload_strain
                        reverse_tension_stress = self.unload_stress
                        scaled_tension_reload_tangent = (
                            tension_stress - reverse_tension_stress
                        ) / (tension_strain - reverse_tension_strain)
                        self.tangent = scaled_tension_reload_tangent
                        self.stress = (
                            self.tangent * (self.strain - reverse_tension_strain)
                            + reverse_tension_stress
                        )
                        self.rule = 81
                        return
                    elif self.rule == 12:
                        var reversal_strain: Float64 = self.unload_strain
                        var reversal_stress: Float64 = self.unload_stress
                        var plastic_compression_tangent: Float64
                        var start_stress: Float64
                        var start_strain: Float64
                        var tension_reload_tangent: Float64
                        tension_reload_tangent = tension_stress / (tension_strain - plastic_tension)
                        plastic_compression_tangent = (
                            0.1
                            * params.modulus
                            * exp(-2 * (compression_strain / params.compression_peak_strain))
                        )
                        start_strain = (compression_strain - reversal_strain) / (
                            compression_strain - plastic_tension
                        ) * (tension_strain - plastic_compression) + plastic_compression
                        if self.strain < start_strain:
                            var response = _stress_transition(
                                start_strain,
                                plastic_compression,
                                0.0,
                                plastic_compression_tangent,
                                tension_strain,
                                tension_stress,
                                tension_reload_tangent,
                            )
                            start_stress = response[0]
                            self.tangent = (start_stress - reversal_stress) / (
                                start_strain - reversal_strain
                            )
                            self.stress = (
                                self.tangent * (self.strain - reversal_strain) + reversal_stress
                            )
                            self.rule = 12
                            return
                        else:
                            var response = _stress_transition(
                                self.strain,
                                plastic_compression,
                                0.0,
                                plastic_compression_tangent,
                                tension_strain,
                                tension_stress,
                                tension_reload_tangent,
                            )
                            self.stress = response[0]
                            self.tangent = response[1]
                            self.rule = 9
                            return
                    else:
                        var tension_reload_tangent: Float64
                        var plastic_compression_tangent: Float64
                        tension_reload_tangent = tension_stress / (tension_strain - plastic_tension)
                        plastic_compression_tangent = (
                            0.1
                            * params.modulus
                            * exp(-2 * (compression_strain / params.compression_peak_strain))
                        )
                        var response = _stress_transition(
                            self.strain,
                            plastic_compression,
                            0.0,
                            plastic_compression_tangent,
                            tension_strain,
                            tension_stress,
                            tension_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 9
                        return
                elif self.strain < plastic_compression:
                    if self.rule == 12:
                        var reversal_strain: Float64 = self.unload_strain
                        var reversal_stress: Float64 = self.unload_stress
                        var plastic_compression_tangent: Float64
                        var start_stress: Float64
                        var start_strain: Float64
                        var tension_reload_tangent: Float64
                        tension_reload_tangent = tension_stress / (tension_strain - plastic_tension)
                        plastic_compression_tangent = (
                            0.1
                            * params.modulus
                            * exp(-2 * (compression_strain / params.compression_peak_strain))
                        )
                        start_strain = (compression_strain - reversal_strain) / (
                            compression_strain - plastic_tension
                        ) * (tension_strain - plastic_compression) + plastic_compression
                        if self.strain < start_strain:
                            var response = _stress_transition(
                                start_strain,
                                plastic_compression,
                                0.0,
                                plastic_compression_tangent,
                                tension_strain,
                                tension_stress,
                                tension_reload_tangent,
                            )
                            start_stress = response[0]
                            self.tangent = (start_stress - reversal_stress) / (
                                start_strain - reversal_strain
                            )
                            self.stress = (
                                self.tangent * (self.strain - reversal_strain) + reversal_stress
                            )
                            self.rule = 12
                            return
                        else:
                            var response = _stress_transition(
                                self.strain,
                                plastic_compression,
                                0.0,
                                plastic_compression_tangent,
                                tension_strain,
                                tension_stress,
                                tension_reload_tangent,
                            )
                            self.stress = response[0]
                            self.tangent = response[1]
                            self.rule = 9
                            return
                    if self.rule == 14:
                        var reversal_strain: Float64
                        var reversal_stress: Float64
                        reversal_strain = self.unload_strain
                        reversal_stress = self.unload_stress
                        var end_strain: Float64 = (
                            reversal_strain - reversal_stress / compression_secant
                        )
                        if self.strain < end_strain:
                            self.tangent = (0.0 - reversal_stress) / (end_strain - reversal_strain)
                            self.stress = (
                                self.tangent * (self.strain - reversal_strain) + reversal_stress
                            )
                            self.rule = 14
                            return
                        else:
                            self.stress = 0.0
                            self.tangent = 0.0
                            self.rule = 6
                            return
                    if self.rule == 711 and self.strain < self.reload_strain:
                        var reverse_compression_strain: Float64
                        var reverse_compression_stress: Float64
                        reverse_compression_strain = self.reload_strain
                        reverse_compression_stress = self.reload_stress
                        self.tangent = (compression_stress - reverse_compression_stress) / (
                            compression_strain - reverse_compression_strain
                        )
                        self.stress = (
                            self.tangent * (self.strain - reverse_compression_strain)
                            + reverse_compression_stress
                        )
                        self.rule = 711
                        return
                    var plastic_compression_tangent: Float64
                    plastic_compression_tangent = (
                        0.1
                        * params.modulus
                        * exp(-2 * (compression_strain / params.compression_peak_strain))
                    )
                    var response = _stress_transition(
                        self.strain,
                        compression_strain,
                        compression_stress,
                        params.modulus,
                        plastic_compression,
                        0.0,
                        plastic_compression_tangent,
                    )
                    self.stress = response[0]
                    self.tangent = response[1]
                    self.rule = 3
                    return
                else:
                    if self.rule == 14:
                        var reversal_strain: Float64
                        var reversal_stress: Float64
                        reversal_strain = self.unload_strain
                        reversal_stress = self.unload_stress
                        var end_strain: Float64 = (
                            reversal_strain - reversal_stress / compression_secant
                        )
                        if self.strain < end_strain:
                            self.tangent = (0.0 - reversal_stress) / (end_strain - reversal_strain)
                            self.stress = (
                                self.tangent * (self.strain - reversal_strain) + reversal_stress
                            )
                            self.rule = 14
                            return
                    self.stress = 0.0
                    self.tangent = 0.0
                    self.rule = 6
                    return
            if increment < 0.0:
                if self.rule == 2:
                    self.loading = 1
                    self.maximum_stress = committed_stress
                    self.maximum_strain = committed_strain
                    tension_strain = committed_strain
                    tension_stress = committed_stress
                    var plastic_tension_tangent: Float64
                    var compression_reload_tangent: Float64
                    if compression_strain == 0 and compression_stress == 0:
                        compression_strain = -0.00002
                        var response = self._envelope(
                            params, compression_strain / params.compression_peak_strain, -1
                        )
                        compression_stress = response[0]
                        self.rule = response[2]
                        self.minimum_strain = compression_strain
                        self.minimum_stress = compression_stress
                        compression_secant = params.modulus * (
                            (
                                compression_stress
                                / (params.modulus * params.compression_peak_strain)
                                + 0.57
                            )
                            / (compression_strain / params.compression_peak_strain + 0.57)
                        )
                        plastic_compression = (
                            compression_strain - compression_stress / compression_secant
                        )
                    plastic_tension_tangent = params.modulus / (
                        pow(
                            abs((tension_strain - tension_origin) / params.tension_peak_strain), 1.1
                        )
                        + 1.00
                    )
                    compression_reload_tangent = compression_stress / (
                        compression_strain - plastic_compression
                    )
                    if self.strain >= plastic_tension:
                        var response = _stress_transition(
                            self.strain,
                            tension_strain,
                            tension_stress,
                            params.modulus,
                            plastic_tension,
                            0.0,
                            plastic_tension_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 4
                        return
                    elif self.strain >= compression_strain:
                        var response = _stress_transition(
                            self.strain,
                            plastic_tension,
                            0.0,
                            plastic_tension_tangent,
                            compression_strain,
                            compression_stress,
                            compression_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 10
                        return
                    else:
                        var response = self._envelope(params, normalized_strain, -1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.minimum_stress = self.stress
                        self.minimum_strain = self.strain
                        return
                elif self.rule == 3:
                    self.loading = 1
                    var reverse_compression_strain: Float64 = committed_strain
                    var reverse_compression_stress: Float64 = committed_stress
                    var scaled_compression_reload_tangent: Float64
                    self.reload_strain = reverse_compression_strain
                    self.reload_stress = reverse_compression_stress
                    scaled_compression_reload_tangent = (
                        compression_stress - reverse_compression_stress
                    ) / (compression_strain - reverse_compression_strain)
                    if self.strain > compression_strain:
                        self.tangent = scaled_compression_reload_tangent
                        self.stress = (
                            self.tangent * (self.strain - reverse_compression_strain)
                            + reverse_compression_stress
                        )
                        self.rule = 71
                        return
                    else:
                        var response = self._envelope(params, normalized_strain, -1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.minimum_stress = self.stress
                        self.minimum_strain = self.strain
                        return
                elif self.rule == 711:
                    self.loading = 1
                    var reverse_compression_strain: Float64
                    var reverse_compression_stress: Float64
                    reverse_compression_strain = self.reload_strain
                    reverse_compression_stress = self.reload_stress
                    if self.strain > compression_strain:
                        self.tangent = (compression_stress - reverse_compression_stress) / (
                            compression_strain - reverse_compression_strain
                        )
                        self.stress = (
                            self.tangent * (self.strain - reverse_compression_strain)
                            + reverse_compression_stress
                        )
                        self.rule = 71
                        return
                    else:
                        var response = self._envelope(params, normalized_strain, -1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.minimum_stress = self.stress
                        self.minimum_strain = self.strain
                        return
                elif self.rule == 81:
                    self.loading = 1
                    var scaled_tension_reload_tangent: Float64
                    var reverse_tension_strain: Float64
                    var reverse_tension_stress: Float64
                    var plastic_tension_tangent: Float64
                    var compression_reload_tangent: Float64
                    if compression_strain == 0 and compression_stress == 0:
                        compression_strain = -0.00002
                        var response = self._envelope(
                            params, compression_strain / params.compression_peak_strain, -1
                        )
                        compression_stress = response[0]
                        self.rule = response[2]
                        self.minimum_strain = compression_strain
                        self.minimum_stress = compression_stress
                        compression_secant = params.modulus * (
                            (
                                compression_stress
                                / (params.modulus * params.compression_peak_strain)
                                + 0.57
                            )
                            / (compression_strain / params.compression_peak_strain + 0.57)
                        )
                        plastic_compression = (
                            compression_strain - compression_stress / compression_secant
                        )
                    plastic_tension_tangent = params.modulus / (
                        pow(
                            abs((tension_strain - tension_origin) / params.tension_peak_strain), 1.1
                        )
                        + 1.00
                    )
                    compression_reload_tangent = compression_stress / (
                        compression_strain - plastic_compression
                    )
                    reverse_tension_strain = self.unload_strain
                    reverse_tension_stress = self.unload_stress
                    scaled_tension_reload_tangent = (tension_stress - reverse_tension_stress) / (
                        tension_strain - reverse_tension_strain
                    )
                    if self.strain > reverse_tension_strain:
                        self.tangent = scaled_tension_reload_tangent
                        self.stress = (
                            self.tangent * (self.strain - reverse_tension_strain)
                            + reverse_tension_stress
                        )
                        self.rule = 811
                        return
                    elif self.strain >= plastic_tension:
                        var response = _stress_transition(
                            self.strain,
                            tension_strain,
                            tension_stress,
                            params.modulus,
                            plastic_tension,
                            0.0,
                            plastic_tension_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 4
                        return
                    elif self.strain >= compression_strain:
                        var response = _stress_transition(
                            self.strain,
                            plastic_tension,
                            0.0,
                            plastic_tension_tangent,
                            compression_strain,
                            compression_stress,
                            compression_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 10
                        return
                    else:
                        var response = self._envelope(params, normalized_strain, -1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.minimum_stress = self.stress
                        self.minimum_strain = self.strain
                        return
                elif self.rule == 9 or self.rule == 12:
                    self.loading = 1
                    var reversal_strain: Float64 = committed_strain
                    var reversal_stress: Float64 = committed_stress
                    var plastic_tension_tangent: Float64
                    var end_stress: Float64
                    var end_strain: Float64
                    var compression_reload_tangent: Float64
                    self.reload_strain = reversal_strain
                    self.reload_stress = reversal_stress
                    plastic_tension_tangent = params.modulus / (
                        pow(
                            abs((tension_strain - tension_origin) / params.tension_peak_strain), 1.1
                        )
                        + 1.00
                    )
                    compression_reload_tangent = compression_stress / (
                        compression_strain - plastic_compression
                    )
                    end_strain = compression_strain - (reversal_strain - plastic_compression) / (
                        tension_strain - plastic_compression
                    ) * (compression_strain - plastic_tension)
                    if self.strain > end_strain:
                        var response = _stress_transition(
                            end_strain,
                            plastic_tension,
                            0.0,
                            plastic_tension_tangent,
                            compression_strain,
                            compression_stress,
                            compression_reload_tangent,
                        )
                        end_stress = response[0]
                        self.tangent = (end_stress - reversal_stress) / (
                            end_strain - reversal_strain
                        )
                        self.stress = (
                            self.tangent * (self.strain - reversal_strain) + reversal_stress
                        )
                        self.rule = 11
                        return
                    elif self.strain > compression_strain:
                        var response = _stress_transition(
                            self.strain,
                            plastic_tension,
                            0.0,
                            plastic_tension_tangent,
                            compression_strain,
                            compression_stress,
                            compression_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 10
                        return
                    else:
                        var response = self._envelope(params, normalized_strain, -1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.minimum_stress = self.stress
                        self.minimum_strain = self.strain
                        return
                elif self.rule == 14:
                    self.loading = 1
                    var reversal_strain: Float64 = committed_strain
                    var reversal_stress: Float64 = committed_stress
                    var start_strain: Float64
                    var start_stress: Float64
                    var compression_reload_tangent: Float64
                    self.reload_strain = reversal_strain
                    self.reload_stress = reversal_stress
                    start_strain = self.crack_closure_strain
                    start_stress = self.crack_closure_stress
                    compression_reload_tangent = compression_stress / (
                        compression_strain - plastic_compression
                    )
                    if self.strain > start_strain:
                        self.tangent = (start_stress - reversal_stress) / (
                            start_strain - reversal_strain
                        )
                        self.stress = (
                            self.tangent * (self.strain - reversal_strain) + reversal_stress
                        )
                        self.rule = 15
                        return
                    elif self.strain > compression_strain:
                        _ = (compression_stress) / (compression_strain - self.crack_closure_zero)
                        var response = _crack_closure(
                            self.strain,
                            self.crack_closure_zero,
                            compression_strain,
                            compression_stress,
                            compression_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 13
                        return
                    else:
                        var response = self._envelope(params, normalized_strain, -1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.minimum_strain = self.strain
                        self.minimum_stress = self.stress
                        return
                else:
                    self.loading = 1
                    var reversal_strain: Float64 = committed_strain
                    var reversal_stress: Float64 = committed_stress
                    var compression_reload_tangent: Float64
                    if compression_strain == 0 and compression_stress == 0:
                        compression_strain = 0.05 * params.compression_peak_strain
                        var response = self._envelope(
                            params, compression_strain / params.compression_peak_strain, -1
                        )
                        compression_stress = response[0]
                        self.rule = response[2]
                        self.minimum_strain = compression_strain
                        self.minimum_stress = compression_stress
                        compression_secant = params.modulus * (
                            (
                                compression_stress
                                / (params.modulus * params.compression_peak_strain)
                                + 0.57
                            )
                            / (compression_strain / params.compression_peak_strain + 0.57)
                        )
                        plastic_compression = (
                            compression_strain - compression_stress / compression_secant
                        )
                    self.reload_strain = reversal_strain
                    self.reload_stress = reversal_stress
                    compression_reload_tangent = compression_stress / (
                        compression_strain - plastic_compression
                    )
                    if compression_strain / params.compression_peak_strain >= params.spall_limit:
                        self.stress = 0.0
                        self.tangent = 0.0
                        self.rule = 5
                        self.cracked = True
                        return
                    if self.strain > compression_strain:
                        _ = (compression_stress) / (compression_strain - reversal_strain)
                        self.crack_closure_zero = reversal_strain
                        var response = _crack_closure(
                            self.strain,
                            reversal_strain,
                            compression_strain,
                            compression_stress,
                            compression_reload_tangent,
                        )
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = 13
                        return
                    else:
                        var response = self._envelope(params, normalized_strain, -1)
                        self.stress = response[0]
                        self.tangent = response[1]
                        self.rule = response[2]
                        self.minimum_strain = self.strain
                        self.minimum_stress = self.stress
                        return


struct Concrete07Parameters(ImplicitlyCopyable, Movable):
    var compression_strength: Float64
    var compression_peak_strain: Float64
    var modulus: Float64
    var tension_strength: Float64
    var tension_peak_strain: Float64
    var tension_knee: Float64
    var compression_knee: Float64
    var shape: Float64
    var compression_n: Float64
    var tension_n: Float64
    var crack_limit: Float64
    var spall_limit: Float64

    def __init__(
        out self,
        compression_strength: Float64,
        compression_peak_strain: Float64,
        modulus: Float64,
        tension_strength: Float64,
        tension_peak_strain: Float64,
        tension_knee: Float64,
        compression_knee: Float64,
        shape: Float64,
    ):
        self.compression_strength = -abs(compression_strength)
        self.compression_peak_strain = -abs(compression_peak_strain)
        self.modulus = modulus
        self.tension_strength = tension_strength
        self.tension_peak_strain = tension_peak_strain
        self.tension_knee = tension_knee
        self.compression_knee = compression_knee
        self.shape = shape
        self.compression_n = (modulus * self.compression_peak_strain) / self.compression_strength
        self.tension_n = (modulus * tension_peak_strain) / tension_strength
        var y, z = _tsai(compression_knee, self.compression_n, shape)
        self.spall_limit = compression_knee - y / (self.compression_n * z)
        var tension_y, tension_z = _tsai(tension_knee, self.tension_n, shape)
        self.crack_limit = tension_knee - tension_y / (self.tension_n * tension_z)


def _tsai(x: Float64, n: Float64, shape: Float64) -> Tuple[Float64, Float64]:
    var power = pow(x, shape)
    var denominator: Float64
    if shape == 1.0:
        denominator = 1.0 + (n - 1.0 + log(x)) * x
    else:
        denominator = 1.0 + (n - shape / (shape - 1.0)) * x + power / (shape - 1.0)
    return (n * x / denominator, (1.0 - power) / pow(denominator, 2.0))


def _stress_transition(
    strain: Float64,
    start: Float64,
    start_stress: Float64,
    start_tangent: Float64,
    end: Float64,
    end_stress: Float64,
    end_tangent: Float64,
) -> Tuple[Float64, Float64]:
    var breakpoint = (start_tangent * start - end_tangent * end - start_stress + end_stress) / (
        start_tangent - end_tangent
    )
    var first = (breakpoint + start) / 2.0
    var second = (end + breakpoint) / 2.0
    var first_stress = start_tangent * (first - start) + start_stress
    var second_stress = end_tangent * (second - end) + end_stress
    var increasing = start < end
    if (increasing and breakpoint >= end) or (not increasing and end >= breakpoint):
        var tangent = abs((end_stress - start_stress) / (end - start))
        return (tangent * (strain - start) + start_stress, tangent)
    if (increasing and strain <= first) or (not increasing and strain >= first):
        return (start_tangent * (strain - start) + start_stress, start_tangent)
    if (increasing and strain <= second) or (not increasing and strain >= second):
        var tangent = (second_stress - first_stress) / (second - first)
        return (tangent * (strain - first) + first_stress, tangent)
    return (end_tangent * (strain - end) + end_stress, end_tangent)


def _crack_closure(
    strain: Float64, start: Float64, end: Float64, end_stress: Float64, end_tangent: Float64
) -> Tuple[Float64, Float64]:
    var secant = end_stress / (end - start)
    var exponent = abs((end_tangent - secant) / secant)
    if 0.985 <= 0.0 / secant < 1.015:
        exponent = 0.0
    if exponent > 100.0:
        return _stress_transition(strain, start, 0.0, 0.25 * secant, end, end_stress, end_tangent)
    if 0.9999 < end / start < 1.0001:
        exponent = 0.0
    var coefficient = secant / pow(abs(end - start), exponent)
    if coefficient > pow(10.0, 300.0):
        return _stress_transition(strain, start, 0.0, 0.25 * secant, end, end_stress, end_tangent)
    var power = pow(abs(strain - start), exponent)
    return ((strain - start) * (coefficient * power), coefficient * (exponent + 1.0) * power)
