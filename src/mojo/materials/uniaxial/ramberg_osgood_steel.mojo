from std.math import pow


@fieldwise_init
struct RambergOsgoodHistory(ImplicitlyCopyable, Movable):
    var mode: Int
    var reversal_strain: Float64
    var reversal_stress: Float64

    def evaluate(
        mut self,
        fy: Float64,
        modulus: Float64,
        a: Float64,
        n: Float64,
        strain: Float64,
        committed_strain: Float64,
        committed_stress: Float64,
    ) -> Tuple[Float64, Float64]:
        var increment = strain - committed_strain
        if self.mode == 0 or self.mode == 3:
            if abs(increment) < 10.0 * 2.220446049250313e-16:
                self.mode = 3
                return (0.0, modulus)
            self.mode = 2 if increment < 0.0 else 1

        var next_mode = self.mode
        if self.mode == 2 and increment > 0.0:
            next_mode = 20
        elif self.mode == 1 and increment < 0.0:
            next_mode = 10
        elif self.mode == 10 and committed_stress <= 0.0:
            next_mode = 2
        elif self.mode == 20 and committed_stress >= 0.0:
            next_mode = 1
        if next_mode != self.mode:
            self.mode = next_mode
            self.reversal_strain = committed_strain
            self.reversal_stress = committed_stress

        var distance = abs(strain - self.reversal_strain)
        var stress = modulus * distance
        var tangent = modulus
        if self.mode == 1 or self.mode == 2:
            stress = 1.0
            var elastic_compliance = 1.0 / modulus
            var nonlinear_compliance = a * (1.0 / fy) * n
            for _ in range(999):
                var residual = stress / modulus + a * pow(stress / fy, n) - distance
                var derivative = elastic_compliance + nonlinear_compliance * pow(
                    stress / fy, n - 1.0
                )
                var updated = stress - residual / derivative
                var change = abs(updated - stress)
                stress = updated
                if not (change >= 0.0001):
                    break
            tangent = 1.0 / (elastic_compliance + nonlinear_compliance * pow(stress / fy, n - 1.0))
        if strain < self.reversal_strain:
            stress = -stress
        return (stress + self.reversal_stress, tangent)
