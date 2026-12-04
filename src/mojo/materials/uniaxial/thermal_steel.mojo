from std.collections import Array
from std.ffi import external_call
from std.math import sqrt

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from materials.uniaxial.steel02 import steel02_set_trial_at_yield
from tag_types import UniMaterialTypeTag


@fieldwise_init
struct ThermalSteelProperties(ImplicitlyCopyable):
    var modulus: Float64
    var yield_stress: Float64
    var proportional_stress: Float64
    var ultimate_stress: Float64
    var transition_tangent: Float64
    var ultimate_strain: Float64
    var elongation: Float64


struct ThermalSteelHistory(ImplicitlyCopyable):
    var properties: ThermalSteelProperties
    var committed_modulus: Float64
    var committed_strength: Float64
    var last_temperature: Float64
    var initial_strain: Float64

    def __init__(out self, definition: UniMaterialDefinition):
        var index = Int(definition.p3) - 1
        var ultimate_strain = 0.0
        var transition_tangent = 0.0
        self.initial_strain = 0.0
        if definition.mat_type == UniMaterialTypeTag.StainlessECThermal:
            var ambient_tangents = [0.11, 0.05, 0.06, 0.055, 0.1]
            ultimate_strain = 0.4 if index < 3 else 0.2
            transition_tangent = definition.p1 * ambient_tangents[index]
            var stress = definition.p10
            if abs(stress) < definition.p0:
                self.initial_strain = stress / definition.p1
            elif definition.p0 != 0.0:
                self.initial_strain = 0.02 if stress > 0.0 else -0.02
        self.properties = ThermalSteelProperties(
            definition.p1,
            definition.p0,
            definition.p0,
            definition.p2,
            transition_tangent,
            ultimate_strain,
            0.0,
        )
        self.committed_modulus = definition.p1
        self.committed_strength = definition.p0
        self.last_temperature = 0.0

    def commit(mut self):
        self.committed_modulus = self.properties.modulus
        self.committed_strength = self.properties.yield_stress


def _reduction(
    factors: Array[Float64, 12], temperature: Float64, ambient: Float64 = 1.0
) -> Float64:
    if temperature <= 80.0:
        return ambient - temperature * (ambient - factors[0]) / 80.0
    var interval = min(Int((temperature + 20.0) / 100.0), 11)
    return (
        factors[interval - 1]
        - (temperature + 20.0 - 100.0 * Float64(interval))
        * (factors[interval - 1] - factors[interval])
        / 100.0
    )


def _carbon_elongation(temperature: Float64) -> Float64:
    if temperature <= 1.0:
        return temperature * 1.2164e-5
    if temperature <= 730.0:
        var absolute_temperature = temperature + 20.0
        return (
            -2.416e-4
            + 1.2e-5 * absolute_temperature
            + 0.4e-8 * absolute_temperature * absolute_temperature
        )
    if temperature <= 840.0:
        return 0.011
    return -0.0062 + 2.0e-5 * (temperature + 20.0)


def _carbon_properties(
    definition: UniMaterialDefinition, temperature: Float64, standard: Int
) -> ThermalSteelProperties:
    var yield_factors: Array[Float64, 12]
    var limit_factors: Array[Float64, 12]
    var modulus_factors: Array[Float64, 12]
    if standard == 0 or standard == 3:
        yield_factors = [1.0, 1.0, 1.0, 1.0, 0.78, 0.47, 0.23, 0.11, 0.06, 0.04, 0.02, 0.0]
        limit_factors = [
            1.0,
            0.807,
            0.613,
            0.42,
            0.36,
            0.18,
            0.075,
            0.05,
            0.0375,
            0.025,
            0.0125,
            0.0,
        ]
        modulus_factors = [1.0, 0.9, 0.8, 0.7, 0.6, 0.31, 0.13, 0.09, 0.0675, 0.045, 0.0225, 0.0]
    elif standard == 21:
        yield_factors = [1.0, 1.0, 1.0, 1.0, 0.78, 0.47, 0.23, 0.11, 0.06, 0.04, 0.02, 0.0]
        limit_factors = [1.0, 0.81, 0.61, 0.42, 0.36, 0.18, 0.07, 0.05, 0.04, 0.02, 0.01, 0.0]
        modulus_factors = [1.0, 0.9, 0.8, 0.7, 0.6, 0.31, 0.13, 0.09, 0.07, 0.04, 0.02, 0.0]
    elif standard == 22:
        yield_factors = [1.0, 1.0, 1.0, 0.94, 0.67, 0.4, 0.12, 0.11, 0.08, 0.05, 0.03, 0.0]
        limit_factors = [0.96, 0.92, 0.81, 0.63, 0.44, 0.26, 0.08, 0.06, 0.05, 0.03, 0.02, 0.0]
        modulus_factors = [1.0, 0.87, 0.72, 0.56, 0.4, 0.24, 0.08, 0.06, 0.05, 0.03, 0.02, 0.0]
    else:
        yield_factors = [1.0, 1.0, 1.0, 0.9, 0.7, 0.47, 0.23, 0.11, 0.06, 0.04, 0.02, 0.0]
        limit_factors = [1.0, 0.87, 0.74, 0.7, 0.51, 0.18, 0.07, 0.05, 0.04, 0.02, 0.01, 0.0]
        modulus_factors = [1.0, 0.95, 0.9, 0.75, 0.6, 0.31, 0.13, 0.09, 0.07, 0.04, 0.02, 0.0]

    return ThermalSteelProperties(
        definition.p1 * _reduction(modulus_factors, temperature),
        definition.p0 * _reduction(yield_factors, temperature),
        definition.p0 * _reduction(limit_factors, temperature),
        0.0,
        0.0,
        0.0,
        _carbon_elongation(temperature),
    )


def _stainless_properties(
    definition: UniMaterialDefinition, temperature: Float64
) -> ThermalSteelProperties:
    var grade = Int(definition.p3)
    var yield_factors: Array[Float64, 12]
    var ultimate_factors: Array[Float64, 12]
    var modulus_factors: Array[Float64, 12]
    var transition_factors: Array[Float64, 12]
    var strain_factors: Array[Float64, 12]
    if grade == 1:
        yield_factors = [0.82, 0.68, 0.64, 0.6, 0.54, 0.49, 0.4, 0.27, 0.14, 0.06, 0.03, 0.0]
        ultimate_factors = [0.87, 0.77, 0.73, 0.72, 0.67, 0.58, 0.43, 0.27, 0.15, 0.07, 0.03, 0.0]
        modulus_factors = [0.96, 0.92, 0.88, 0.84, 0.8, 0.76, 0.71, 0.63, 0.45, 0.2, 0.1, 0.0]
        transition_factors = [
            0.05,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
        ]
        strain_factors = [0.4, 0.4, 0.4, 0.4, 0.4, 0.35, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2]
    elif grade == 2:
        yield_factors = [0.88, 0.76, 0.71, 0.66, 0.63, 0.61, 0.51, 0.4, 0.19, 0.1, 0.005, 0.0]
        ultimate_factors = [0.93, 0.87, 0.84, 0.83, 0.79, 0.72, 0.55, 0.34, 0.18, 0.09, 0.04, 0.0]
        modulus_factors = [0.96, 0.92, 0.88, 0.84, 0.8, 0.76, 0.71, 0.63, 0.45, 0.2, 0.1, 0.0]
        transition_factors = [
            0.049,
            0.047,
            0.045,
            0.03,
            0.025,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
        ]
        strain_factors = [0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2]
    elif grade == 3:
        yield_factors = [0.89, 0.83, 0.77, 0.72, 0.69, 0.66, 0.59, 0.5, 0.28, 0.15, 0.075, 0.0]
        ultimate_factors = [0.88, 0.81, 0.8, 0.8, 0.77, 0.71, 0.57, 0.38, 0.22, 0.11, 0.055, 0.0]
        modulus_factors = [0.96, 0.92, 0.88, 0.84, 0.8, 0.76, 0.71, 0.63, 0.45, 0.2, 0.1, 0.0]
        transition_factors = [
            0.06,
            0.05,
            0.04,
            0.03,
            0.025,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
            0.02,
        ]
        strain_factors = [0.4, 0.4, 0.4, 0.4, 0.4, 0.35, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2]
    elif grade == 4:
        yield_factors = [1.0, 1.0, 0.98, 0.91, 0.8, 0.45, 0.19, 0.13, 0.1, 0.07, 0.035, 0.0]
        ultimate_factors = [0.94, 0.88, 0.86, 0.83, 0.81, 0.42, 0.21, 0.12, 0.11, 0.09, 0.045, 0.0]
        modulus_factors = [0.96, 0.92, 0.88, 0.84, 0.8, 0.76, 0.71, 0.63, 0.45, 0.2, 0.1, 0.0]
        transition_factors = [
            0.03,
            0.03,
            0.03,
            0.03,
            0.03,
            0.03,
            0.03,
            0.03,
            0.03,
            0.03,
            0.03,
            0.03,
        ]
        strain_factors = [0.2, 0.2, 0.2, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15]
    else:
        yield_factors = [0.91, 0.8, 0.75, 0.72, 0.65, 0.56, 0.37, 0.26, 0.1, 0.03, 0.015, 0.0]
        ultimate_factors = [0.93, 0.85, 0.83, 0.82, 0.71, 0.57, 0.38, 0.29, 0.12, 0.04, 0.02, 0.0]
        modulus_factors = [0.96, 0.92, 0.88, 0.84, 0.8, 0.76, 0.71, 0.63, 0.45, 0.2, 0.1, 0.0]
        transition_factors = [
            0.07,
            0.037,
            0.035,
            0.03,
            0.03,
            0.025,
            0.025,
            0.025,
            0.025,
            0.025,
            0.025,
            0.025,
        ]
        strain_factors = [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15]

    var elongation = 1.61e-10
    if temperature > 1.0:
        var absolute_temperature = temperature + 20.0
        elongation = (
            (
                16.0
                + 4.79e-3 * absolute_temperature
                - 1.243e-6 * absolute_temperature * absolute_temperature
            )
            * temperature
            * 1.0e-6
        )
    return ThermalSteelProperties(
        definition.p1 * _reduction(modulus_factors, temperature),
        definition.p0 * _reduction(yield_factors, temperature),
        0.0,
        definition.p2 * _reduction(ultimate_factors, temperature),
        definition.p1 * _reduction(transition_factors, temperature, 0.11),
        _reduction(strain_factors, temperature, 0.4 if grade < 4 else 0.2),
        elongation,
    )


def _steel02_thermal_trial(
    definition: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    strain: Float64,
    temperature: Float64,
):
    ref history = state.thermal_steel[0]
    var properties = history.properties
    var old_eps_y = history.committed_strength / history.committed_modulus
    var eps_y = properties.yield_stress / properties.modulus
    if abs(state.s2_epsmax_c - old_eps_y) < 1.0e-6:
        state.s2_epsmax_c = eps_y
    if abs(state.s2_epsmin_c + old_eps_y) < 1.0e-6:
        state.s2_epsmin_c = -eps_y
    if abs(state.s2_epspl_c - old_eps_y) < 1.0e-6:
        state.s2_epspl_c = eps_y
    if abs(state.s2_epspl_c + old_eps_y) < 1.0e-6:
        state.s2_epspl_c = -eps_y
    if abs(state.s2_epss0_c - old_eps_y) < 1.0e-6:
        state.s2_epss0_c = eps_y
    if abs(state.s2_epss0_c + old_eps_y) < 1.0e-6:
        state.s2_epss0_c = -eps_y
    if abs(state.s2_sigs0_c - history.committed_strength) < 1.0e-6:
        state.s2_sigs0_c = properties.yield_stress
    if abs(state.s2_sigs0_c + history.committed_strength) < 1.0e-6:
        state.s2_sigs0_c = -properties.yield_stress
    var initial_strain = definition.p10 / properties.modulus if definition.p10 != 0.0 else 0.0
    var advancing = state.s2_kon_c not in [0, 3] or (
        abs((strain + initial_strain) - state.eps_c) >= 2.220446049250313e-15
    )
    steel02_set_trial_at_yield[reference_pow=True](
        definition,
        state,
        strain,
        properties.yield_stress,
        modulus=properties.modulus,
        allow_reversal=temperature < history.last_temperature,
    )
    if advancing:
        state.thermal_steel[0].last_temperature = temperature


def _ec_carbon_response(
    properties: ThermalSteelProperties,
    strain: Float64,
    hardening: Float64,
) -> Tuple[Float64, Float64]:
    var e = properties.modulus
    var fy = properties.yield_stress
    var fp = properties.proportional_stress
    var proportional_strain = fp / e
    if strain <= proportional_strain:
        return (e * strain, e)
    if strain <= 0.02:
        var span = 0.02 - proportional_strain
        var delta = fy - fp
        var c = delta * delta / (span * e - 2.0 * delta)
        var b = sqrt(c * span * e + c * c)
        var a = sqrt(span * (span + c / e))
        var distance = 0.02 - strain
        var root = sqrt(a * a - distance * distance)
        return (fp - c + (b / a) * root, b * distance / (a * root))
    if strain <= 0.15:
        return (fy + (strain - 0.02) * hardening * e, hardening * e)
    if strain <= 0.2:
        var plateau = fy + (0.2 - 0.02) * hardening * e
        return (plateau * (1.0 - (strain - 0.15) / (0.2 - 0.15)), -plateau / (0.2 - 0.15))
    return (1.0e-10, 1.0e-10)


def _ec_stainless_stress(properties: ThermalSteelProperties, strain: Float64) -> Float64:
    var modulus = properties.modulus
    var fy = properties.yield_stress
    var fu = properties.ultimate_stress
    var transition = properties.transition_tangent
    var proof_strain = fy / modulus + 0.002
    if strain <= proof_strain:
        var exponent = (
            (1.0 - proof_strain * transition / fy)
            * modulus
            * proof_strain
            / ((modulus * proof_strain / fy - 1.0) * fy)
        )
        var coefficient = (modulus * proof_strain - fy) / (
            fy * external_call["pow", Float64](proof_strain, exponent)
        )
        return (
            modulus * strain / (1.0 + coefficient * external_call["pow", Float64](strain, exponent))
        )
    var ultimate = properties.ultimate_strain
    if strain <= ultimate:
        var span = ultimate - proof_strain
        var delta = fu - fy
        var offset = delta * delta / (span * transition - 2.0 * delta)
        var height = sqrt(offset * span * transition + offset * offset)
        var width = sqrt(span * (span + offset / transition))
        var distance = ultimate - strain
        return fy - offset + (height / width) * sqrt(width * width - distance * distance)
    if strain <= ultimate + 0.01:
        return fu * (1.0 - (strain - ultimate) / 0.01)
    return 1.0e-10


def thermal_steel_set_trial(
    definition: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    strain: Float64,
    temperature: Float64,
    update_properties: Bool = True,
):
    ref history = state.thermal_steel[0]
    var stainless = definition.mat_type == UniMaterialTypeTag.StainlessECThermal
    var steel02 = definition.mat_type == UniMaterialTypeTag.Steel02Thermal
    if update_properties:
        if stainless and temperature <= 1200.0:
            var previous = history.properties
            history.properties = _stainless_properties(definition, temperature)
            if temperature > 1180.0:
                var elongation = history.properties.elongation
                history.properties = previous
                history.properties.elongation = elongation
        elif not stainless and temperature <= 1180.0:
            history.properties = _carbon_properties(
                definition, temperature, 3 if steel02 else Int(definition.p3)
            )
    var mechanical = strain - history.properties.elongation if update_properties else strain
    if steel02:
        _steel02_thermal_trial(definition, state, mechanical, temperature)
        return

    state.eps_t = state.eps_c
    state.sig_t = state.sig_c
    state.tangent_t = state.tangent_c
    state.s2_kon_t = state.s2_kon_c
    var increment = mechanical - state.eps_c
    if abs(increment) <= 2.220446049250313e-16 and temperature <= history.last_temperature:
        return
    state.eps_t = mechanical + history.initial_strain
    var loading = state.s2_kon_c
    if loading == 0:
        loading = 1 if increment > 0.0 else -1
    var temperature_changed = temperature != history.last_temperature
    if stainless:
        temperature_changed = abs(temperature - history.last_temperature) > 1.0e-5
    if not temperature_changed:
        loading = 1 if state.eps_t > 0.0 or (state.eps_t == 0.0 and state.eps_c > 0.0) else -1
    elif state.s2_kon_c != 0:
        loading = state.s2_kon_c
    state.s2_kon_t = loading
    if stainless:
        state.sig_t = Float64(loading) * _ec_stainless_stress(history.properties, abs(state.eps_t))
        state.tangent_t = 1.0e11
    else:
        var response = _ec_carbon_response(history.properties, abs(state.eps_t), definition.p2)
        state.sig_t = Float64(loading) * response[0]
        state.tangent_t = response[1]
    history.last_temperature = temperature
