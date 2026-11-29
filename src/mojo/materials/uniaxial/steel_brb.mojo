from std.math import exp, pow


@fieldwise_init
struct SteelBRBBranch(ImplicitlyCopyable, Movable):
    var saturation: Float64
    var exponent: Float64
    var kinematic: Float64
    var saturation_strain: Float64


@fieldwise_init
struct SteelBRBHistory(ImplicitlyCopyable, Movable):
    var plastic_strain: Float64
    var accumulated_plastic_strain: Float64

    def evaluate(
        mut self,
        modulus: Float64,
        initial_yield: Float64,
        tensile: SteelBRBBranch,
        compressive: SteelBRBBranch,
        tolerance: Float64,
        increment: Float64,
        committed_stress: Float64,
    ) -> Tuple[Float64, Float64]:
        if increment == 0.0:
            return (committed_stress, modulus)

        var loading_stress = committed_stress
        var loading_increment = increment
        var branch = tensile if committed_stress >= 0.0 else compressive
        if committed_stress * increment < 0.0:
            if abs(increment) <= abs(committed_stress / modulus):
                return (committed_stress + modulus * increment, modulus)
            loading_increment = increment - (-1.0 * committed_stress / modulus)
            loading_stress = 0.0
            branch = tensile if committed_stress < 0.0 else compressive

        var plastic_increment = self._solve_increment(
            modulus, initial_yield, branch, tolerance, loading_stress, loading_increment
        )
        var stress = loading_stress + modulus * (loading_increment - plastic_increment)
        self.plastic_strain += plastic_increment
        self.accumulated_plastic_strain += abs(plastic_increment)
        var relative_stress = stress - branch.kinematic * modulus * self.plastic_strain
        var decay = exp(-self.accumulated_plastic_strain / branch.saturation_strain)
        var yield_stress = initial_yield + (branch.saturation - initial_yield) * (1.0 - decay)
        var ratio = relative_stress / yield_stress
        var flow_derivative = branch.exponent * pow(abs(ratio), branch.exponent - 2.0) * ratio
        var elastic_term = flow_derivative * loading_increment * modulus / yield_stress
        var sign = 1.0 if plastic_increment >= 0.0 else -1.0
        var isotropic_term = (
            flow_derivative
            * loading_increment
            * relative_stress
            / yield_stress
            / yield_stress
            * (branch.saturation - initial_yield)
            / branch.saturation_strain
            * sign
            * decay
        )
        var plastic_derivative = (elastic_term + pow(abs(ratio), branch.exponent)) / (
            1.0 + elastic_term * (1.0 + branch.kinematic) + isotropic_term
        )
        return (stress, modulus * (1.0 - plastic_derivative))

    def _residual(
        self,
        modulus: Float64,
        initial_yield: Float64,
        branch: SteelBRBBranch,
        stress: Float64,
        increment: Float64,
        plastic_increment: Float64,
    ) -> Tuple[Float64, Float64]:
        var relative = (
            stress
            + modulus * (increment - plastic_increment)
            - (branch.kinematic * modulus * (self.plastic_strain + plastic_increment))
        )
        var decay = exp(
            -(self.accumulated_plastic_strain + abs(plastic_increment)) / branch.saturation_strain
        )
        var yield_stress = initial_yield + (branch.saturation - initial_yield) * (1.0 - decay)
        var ratio = relative / yield_stress
        var sign = 1.0 if plastic_increment >= 0.0 else -1.0
        var hardening = (
            (branch.saturation - initial_yield) / branch.saturation_strain * sign * decay
        )
        var ratio_derivative = (
            ((-modulus - branch.kinematic * modulus) * yield_stress - relative * hardening)
            / yield_stress
            / yield_stress
        )
        var residual = plastic_increment - pow(abs(ratio), branch.exponent) * increment
        var derivative = 1.0 - (
            increment
            * branch.exponent
            * pow(abs(ratio), branch.exponent - 2.0)
            * ratio
            * ratio_derivative
        )
        return (residual, derivative)

    def _solve_increment(
        self,
        modulus: Float64,
        initial_yield: Float64,
        branch: SteelBRBBranch,
        tolerance: Float64,
        stress: Float64,
        increment: Float64,
    ) -> Float64:
        if abs(increment) < 1.0e-16:
            return 0.0
        var lower = min(0.0, increment)
        var upper = max(0.0, increment)
        var lower_residual = self._residual(
            modulus, initial_yield, branch, stress, increment, lower
        )[0]
        var upper_residual = self._residual(
            modulus, initial_yield, branch, stress, increment, upper
        )[0]
        var plastic_increment = 0.0
        var response = self._residual(
            modulus, initial_yield, branch, stress, increment, plastic_increment
        )
        for _ in range(20):
            if not (abs(response[0]) > tolerance):
                break
            var next_increment = plastic_increment - response[0] / response[1]
            if next_increment < lower or next_increment > upper:
                next_increment = (lower + upper) / 2.0
            response = self._residual(
                modulus, initial_yield, branch, stress, increment, next_increment
            )
            if lower_residual * response[0] < 0.0:
                upper = next_increment
                upper_residual = response[0]
            elif upper_residual * response[0] < 0.0:
                lower = next_increment
                lower_residual = response[0]
            plastic_increment = next_increment
        return 0.0 if abs(response[0]) > tolerance else plastic_increment
