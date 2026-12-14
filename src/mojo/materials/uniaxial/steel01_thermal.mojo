from std.ffi import external_call
from std.math import sqrt
from std.os import abort
from std.utils import StaticTuple

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


comptime _MACHINE_EPSILON = 2.220446049250313e-16


@fieldwise_init
struct Steel01ThermalProperties(Copyable, Movable):
    var modulus: Float64
    var yield_stress: Float64
    var proportional_stress: Float64
    var elongation: Float64


def steel01_thermal_properties(
    mat: UniMaterialDefinition, temperature: Float64
) -> Steel01ThermalProperties:
    if temperature >= 1200.0:
        abort("Steel01Thermal requires a temperature below 1200 degrees")
    var modulus_factor = 1.0
    var yield_factor = 1.0
    var proportional_factor = 1.0
    if temperature > 100.0:
        var modulus = StaticTuple[Float64, 12](
            1.0, 0.9, 0.8, 0.7, 0.6, 0.31, 0.13, 0.09, 0.0675, 0.045, 0.0225, 0.0
        )
        var strength = StaticTuple[Float64, 12](
            1.0, 1.0, 1.0, 1.0, 0.78, 0.47, 0.23, 0.11, 0.06, 0.04, 0.02, 0.0
        )
        var proportional = StaticTuple[Float64, 12](
            1.0, 0.807, 0.613, 0.42, 0.36, 0.18, 0.075, 0.05, 0.0375, 0.025, 0.0125, 0.0
        )
        # Steel01Thermal specifies the reductions per 100-degree interval.
        # Multiply by the temperature change before dividing by 100.
        var modulus_loss = StaticTuple[Float64, 11](
            0.1, 0.1, 0.1, 0.1, 0.29, 0.18, 0.04, 0.0225, 0.0675 - 0.045, 0.045 - 0.0225, 0.0225
        )
        var yield_loss = StaticTuple[Float64, 11](
            0.0, 0.0, 0.0, 0.22, 0.31, 0.24, 0.12, 0.05, 0.02, 0.02, 0.02
        )
        var interval = Int(temperature / 100.0) - 1
        if temperature == Float64(interval + 1) * 100.0:
            interval -= 1
        var delta = temperature - Float64(interval + 1) * 100.0
        modulus_factor = modulus[interval] - delta * modulus_loss[interval] / 100.0
        yield_factor = strength[interval] - delta * yield_loss[interval] / 100.0
        proportional_factor = (
            proportional[interval]
            - delta * (proportional[interval] - proportional[interval + 1]) / 100.0
        )

    var elongation = 1.52466e-20
    if temperature > 860.0:
        elongation = -0.00619160 + 2.0e-5 * temperature
    elif temperature > 750.0:
        elongation = 0.01100840
    elif temperature > 20.0:
        elongation = -2.416e-4 + 1.2e-5 * temperature + 0.4e-8 * temperature * temperature
    return Steel01ThermalProperties(
        mat.p1 * modulus_factor, mat.p0 * yield_factor, mat.p0 * proportional_factor, elongation
    )


struct _Steel01ThermalEnvelope(Copyable, Movable):
    var modulus: Float64
    var proportional_stress: Float64
    var proportional_strain: Float64
    var increment: Float64
    var a: Float64
    var b: Float64
    var c: Float64

    def __init__(out self, properties: Steel01ThermalProperties):
        self.modulus = properties.modulus
        self.proportional_stress = properties.proportional_stress
        self.proportional_strain = self.proportional_stress / self.modulus
        var span = 0.02 - self.proportional_strain
        self.increment = span / 500.0
        var delta = properties.yield_stress - self.proportional_stress
        self.c = delta * delta / (span * self.modulus - 2.0 * delta)
        self.b = sqrt(self.c * span * self.modulus + self.c * self.c)
        self.a = span * (span + self.c / self.modulus)

    def sample(self, index: Int) -> Tuple[Float64, Float64]:
        # Steel01Thermal constructs a 500-segment envelope. Its segment
        # slope is sensitive to rounding of the two end strains.
        var strain = (
            self.proportional_strain + Float64(index) * (0.02 - self.proportional_strain) / 500.0
        )
        var distance = 0.02 - strain
        var stress = (
            self.proportional_stress
            - self.c
            + self.b
            / sqrt(self.a)
            * external_call["pow", Float64](self.a - distance * distance, Float64(0.5))
        )
        return (strain, stress)

    def upper_strain(self, plastic_strain: Float64) -> Float64:
        var low = 0
        var high = 500
        while high - low > 1:
            var mid = (high + low) // 2
            var point = self.sample(mid)
            if point[0] - point[1] / self.modulus < plastic_strain:
                low = mid
            else:
                high = mid
        var a = self.sample(low)
        var b = self.sample(high)
        var plastic_a = a[0] - a[1] / self.modulus
        var plastic_b = b[0] - b[1] / self.modulus
        return a[0] + (plastic_strain - plastic_a) / (plastic_b - plastic_a) * (b[0] - a[0])

    def stress_and_tangent(self, strain: Float64) -> Tuple[Float64, Float64]:
        var segment = 0
        if strain >= self.proportional_strain and strain <= 0.02:
            segment = min(Int((strain - self.proportional_strain) / self.increment), 499)
            # The reference scans downward, choosing the lower segment
            # when the strain lies exactly on a shared endpoint.
            if segment > 0 and self.sample(segment)[0] >= strain:
                segment -= 1
            elif segment < 499 and self.sample(segment + 1)[0] < strain:
                segment += 1
        var a = self.sample(segment)
        var b = self.sample(segment + 1)
        var tangent = (b[1] - a[1]) / (b[0] - a[0])
        return (a[1] + (b[1] - a[1]) * (strain - a[0]) / (b[0] - a[0]), abs(tangent))


def steel01_thermal_set_trial(
    mat: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    total_strain: Float64,
    temperature: Float64,
    cooling_predictor: Bool = False,
):
    var properties = steel01_thermal_properties(mat, temperature)
    if cooling_predictor:
        # Before the first LoadControl correction, the section still has
        # its committed stress and tangent. Its thermal load accounts for
        # the change in elongation at that tangent.
        var elongation_increment = properties.elongation - (total_strain - state.eps_c)
        state.sig_t = state.sig_c - state.tangent_c * elongation_increment
        state.tangent_t = state.tangent_c
        return
    var strain = total_strain - properties.elongation
    var increment = strain - state.eps_c
    state.eps_t = state.eps_c
    state.sig_t = state.sig_c
    state.tangent_t = state.tangent_c
    state.unload_slope_t = state.unload_slope_c
    if increment != 0.0 and abs(increment) <= _MACHINE_EPSILON:
        return

    state.eps_t = strain
    var e = properties.modulus
    var fy = properties.yield_stress
    if e == mat.p1:
        var elastic_stress = state.sig_c + e * increment
        var hardening_stress = mat.p2 * e * strain
        var limit = fy * (1.0 - mat.p2)
        state.sig_t = max(hardening_stress - limit, min(hardening_stress + limit, elastic_stress))
        state.tangent_t = e if abs(state.sig_t - elastic_stress) < _MACHINE_EPSILON else mat.p2 * e
        return

    var fp = properties.proportional_stress
    var ep = fp / e
    var plastic = state.eps_c - state.sig_c / state.unload_slope_c
    var plastic_sign = -1.0 if plastic < 0.0 else 1.0
    var strain_sign = -1.0 if strain < 0.0 else 1.0
    var rounded = abs(plastic) + fy / e < 0.02
    var envelope = _Steel01ThermalEnvelope(properties)
    var bound = abs(plastic) + fy / e
    if rounded:
        bound = envelope.upper_strain(abs(plastic))
    var opposite = bound - 2.0 * ep
    var directed_strain = plastic_sign * strain
    var stress: Float64
    var tangent: Float64
    if opposite <= directed_strain and directed_strain <= bound:
        stress = e * (strain - plastic)
        tangent = e
    elif (rounded and abs(strain) >= 0.02) or (
        not rounded and abs(strain) > max(abs(bound), abs(opposite))
    ):
        stress = strain_sign * fy
        tangent = 1.0e-10 * e
    elif rounded and abs(strain) > abs(bound):
        var envelope_point = envelope.stress_and_tangent(abs(strain))
        stress = strain_sign * envelope_point[0]
        tangent = envelope_point[1]
    else:
        var bound_stress = fy
        if rounded:
            bound_stress = envelope.stress_and_tangent(abs(bound))[0]
        tangent = abs((2.0 * bound_stress - 2.0 * fp) / (opposite + bound))
        stress = plastic_sign * (
            bound_stress - 2.0 * fp - tangent * abs(directed_strain - opposite)
        )

    state.sig_t = min(fy, max(-fy, stress))
    state.tangent_t = tangent
    state.unload_slope_t = e
