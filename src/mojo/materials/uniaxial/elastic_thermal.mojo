from materials.thermal_isotropic import thermoelastic_elongation


struct ElasticThermalHistory(ImplicitlyCopyable, Movable):
    var modulus_positive: Float64
    var modulus_negative: Float64
    var viscosity: Float64
    var factor: Float64
    var trial_rate: Float64
    var committed_rate: Float64

    def __init__(
        out self, modulus_positive: Float64, modulus_negative: Float64, viscosity: Float64
    ):
        self.modulus_positive = modulus_positive
        self.modulus_negative = modulus_negative
        self.viscosity = viscosity
        self.factor = 1.0
        self.trial_rate = 0.0
        self.committed_rate = 0.0

    def response(self, strain: Float64, combined: Bool) -> Tuple[Float64, Float64]:
        var signed_modulus = self.modulus_negative if strain < 0.0 else self.modulus_positive
        var stress = signed_modulus * self.factor * strain + self.viscosity * self.trial_rate
        var tangent = signed_modulus * self.factor
        if strain == 0.0 and not combined:
            tangent = max(self.modulus_positive * self.factor, self.modulus_negative * self.factor)
        return (stress, tangent)

    def apply_temperature(mut self, temperature: Float64, expansion: Float64, mode: Int) -> Float64:
        return thermoelastic_elongation(temperature, expansion, mode, self.factor)
