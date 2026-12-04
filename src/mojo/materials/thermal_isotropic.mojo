from std.utils import StaticTuple


def thermoelastic_softening(option: String) -> Int:
    if option in ["-SteelSoft", "-SSoft", "-sSoft"]:
        return 1
    if option in ["-ConcreteSoft", "-CSoft", "-cSoft"]:
        return 2
    return 0


@fieldwise_init
struct ThermalIsotropicDefinition(ImplicitlyCopyable, Movable):
    var modulus: Float64
    var poisson: Float64
    var density: Float64
    var expansion: Float64
    var softening: Int

    def properties(
        self, temperature: Float64, previous_modulus: Float64, previous_elongation: Float64
    ) -> Tuple[Float64, Float64]:
        if self.softening != 0 and temperature > 1180.0:
            return (previous_modulus, previous_elongation)
        var factor = 1.0
        var elongation = thermoelastic_elongation(
            temperature, self.expansion, self.softening, factor
        )
        return (self.modulus * factor, elongation)


def thermoelastic_elongation(
    temperature: Float64, expansion: Float64, mode: Int, mut factor: Float64
) -> Float64:
    if mode == 0:
        return expansion * temperature
    if temperature > 1180.0:
        return 0.0

    var factors = StaticTuple[Float64, 12](
        1.0, 0.9, 0.8, 0.7, 0.6, 0.31, 0.13, 0.09, 0.0675, 0.045, 0.0225, 0.0
    )
    if mode == 2:
        factors = StaticTuple[Float64, 12](
            0.625, 0.4318, 0.3036, 0.1875, 0.1, 0.045, 0.03, 0.015, 0.008, 0.004, 0.001, 0.0
        )
    if temperature <= 80.0:
        factor = 1.0 - temperature * (1.0 - factors[0]) / 80.0
    else:
        for i in range(1, 12):
            if temperature <= 80.0 + 100.0 * Float64(i):
                factor = (
                    factors[i - 1]
                    - (temperature + 20.0 - 100.0 * Float64(i))
                    * (factors[i - 1] - factors[i])
                    / 100.0
                )
                break
    var absolute_increment = temperature + 20.0
    if mode == 1:
        if temperature <= 1.0:
            return temperature * 1.2164e-5
        if temperature <= 730.0:
            return (
                -2.416e-4
                + 1.2e-5 * absolute_increment
                + 0.4e-8 * absolute_increment * absolute_increment
            )
        if temperature <= 840.0:
            return 0.011
        return -6.2e-3 + 2.0e-5 * absolute_increment
    if temperature <= 1.0:
        return temperature * 9.213e-6
    if temperature <= 680.0:
        return (
            -1.8e-4
            + 9.0e-6 * absolute_increment
            + 2.3e-11 * absolute_increment * absolute_increment * absolute_increment
        )
    return 0.014
