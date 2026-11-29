from std.math import pow


@fieldwise_init
struct SteelMPHistory(ImplicitlyCopyable, Movable):
    var minimum: Float64
    var maximum: Float64
    var direction: Int
    var yield_strain: Float64
    var yield_stress: Float64
    var reversal_strain: Float64
    var reversal_stress: Float64
    var excursion: Float64

    def __init__(out self, yield_strain: Float64):
        self = SteelMPHistory(-yield_strain, yield_strain, 0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def evaluate(
        mut self,
        fy: Float64,
        modulus: Float64,
        b: Float64,
        r0: Float64,
        cr1: Float64,
        cr2: Float64,
        a1: Float64,
        a2: Float64,
        strain: Float64,
        committed_strain: Float64,
        committed_stress: Float64,
    ) -> Tuple[Float64, Float64]:
        var increment = strain - committed_strain
        var post_yield = b * modulus
        var ey = fy / modulus
        if self.direction == 0:
            if increment > 0.0:
                self.direction = 1
                self.yield_strain = self.maximum
                self.yield_stress = fy
            else:
                self.direction = -1
                self.yield_strain = self.minimum
                self.yield_stress = -fy
            self.excursion = self.yield_strain
        elif self.direction == 1 and increment < 0.0:
            self.direction = -1
            self.reversal_strain = committed_strain
            self.reversal_stress = committed_stress
            self.maximum = max(committed_strain, self.maximum)
            var peak = max(abs(self.minimum), abs(self.maximum))
            var shift = max(fy * a1 * (peak / ey - a2), 0.0)
            self.yield_strain = (
                committed_stress + fy + shift - (modulus * committed_strain + post_yield * ey)
            ) / (post_yield - modulus)
            self.yield_stress = post_yield * (self.yield_strain + ey) - fy - shift
            self.excursion = self.minimum
        elif self.direction == -1 and increment > 0.0:
            self.direction = 1
            self.reversal_strain = committed_strain
            self.reversal_stress = committed_stress
            self.minimum = min(committed_strain, self.minimum)
            var peak = max(abs(self.minimum), abs(self.maximum))
            var shift = max(fy * a1 * (peak / ey - a2), 0.0)
            self.yield_strain = (
                committed_stress + post_yield * ey - (modulus * committed_strain + fy + shift)
            ) / (post_yield - modulus)
            self.yield_stress = post_yield * (self.yield_strain - ey) + fy + shift
            self.excursion = self.maximum

        var xi = abs((self.excursion - self.yield_strain) / ey)
        var curvature = r0 - (cr1 * xi) / (cr2 + xi)
        var strain_range = self.yield_strain - self.reversal_strain
        var stress_range = self.yield_stress - self.reversal_stress
        var ratio = (strain - self.reversal_strain) / strain_range
        var power = pow(abs(ratio), curvature)
        var transition = pow(1.0 + power, 1.0 / curvature)
        var stress_ratio = b * ratio + (1.0 - b) * ratio / transition
        var tangent_ratio = b + (1.0 - b) * (1.0 - power / (1.0 + power)) / transition
        return (
            stress_ratio * stress_range + self.reversal_stress,
            tangent_ratio * stress_range / strain_range,
        )
