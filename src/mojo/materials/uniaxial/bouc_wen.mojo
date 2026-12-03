from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from simd_math import pow_nonneg


def _sign(value: Float64) -> Float64:
    return 1.0 if value > 0.0 else -1.0


def bouc_wen_initial_tangent(definition: UniMaterialDefinition) -> Float64:
    return definition.p0 * definition.p1 + (1.0 - definition.p0) * definition.p1 * definition.p5


@fieldwise_init
struct BoucWenHistory(ImplicitlyCopyable, Movable):
    var z: Float64
    var energy: Float64
    var maximum_strain: Float64


def bouc_wen_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var elastic_stiffness = definition.p0 * definition.p1
    var hysteretic_stiffness = (1.0 - definition.p0) * definition.p1
    var increment = strain - state.eps_c
    var energy_derivative = hysteretic_stiffness * increment
    var energy_deterioration = definition.p6
    var strength_deterioration = definition.p7
    var shape_deterioration = definition.p8
    var exponent = definition.p2
    ref committed = state.bouc_wen[0]
    ref trial = state.bouc_wen[1]
    state.eps_t = strain
    trial.z = 0.01
    var change = 0.99
    var iteration = 0
    while change > definition.p9 and iteration < Int(definition.p10):
        var old_z = trial.z
        var energy = committed.energy + energy_derivative * old_z
        var strength = 1.0 + strength_deterioration * energy
        var shape = 1.0 + shape_deterioration * energy
        var amplitude = definition.p5 - energy_deterioration * energy
        var direction = definition.p3 + definition.p4 * _sign(increment * old_z)
        var power = pow_nonneg(abs(old_z), exponent)
        var phi = amplitude - power * direction * strength
        var residual = old_z - committed.z - phi / shape * increment
        var power_derivative = 0.0
        var degradation_power = 0.0
        if old_z != 0.0:
            power_derivative = exponent * pow_nonneg(abs(old_z), exponent - 1.0) * _sign(old_z)
            degradation_power = power
        var phi_derivative = (
            -energy_deterioration * energy_derivative
            - power_derivative * direction * strength
            - degradation_power * direction * strength_deterioration * energy_derivative
        )
        var shape_derivative = shape_deterioration * energy_derivative
        var derivative = (
            1.0 - (phi_derivative * shape - phi * shape_derivative) / (shape * shape) * increment
        )
        trial.z = old_z - residual / derivative
        change = abs(old_z - trial.z)
        iteration += 1

    if iteration == 0:
        return
    var z = trial.z
    state.sig_t = elastic_stiffness * strain + hysteretic_stiffness * z
    trial.energy = committed.energy + energy_derivative * z
    if z == 0.0:
        state.tangent_t = elastic_stiffness + hysteretic_stiffness
        return
    var amplitude = definition.p5 - energy_deterioration * trial.energy
    var strength = 1.0 + strength_deterioration * trial.energy
    var shape = 1.0 + shape_deterioration * trial.energy
    var direction = definition.p3 + definition.p4 * _sign(increment * z)
    var power = pow_nonneg(abs(z), exponent)
    var phi = amplitude - power * direction * strength
    var energy_rate = hysteretic_stiffness * z
    var strain_over_shape = increment / shape
    var numerator = (
        -strain_over_shape * energy_deterioration * energy_rate
        - strain_over_shape * power * direction * strength_deterioration * energy_rate
        - phi / (shape * shape) * increment * shape_deterioration * energy_rate
        + phi / shape
    )
    var denominator = (
        1.0
        + strain_over_shape * energy_deterioration * energy_derivative
        + strain_over_shape
        * exponent
        * pow_nonneg(abs(z), exponent - 1.0)
        * _sign(z)
        * direction
        * strength
        + strain_over_shape * power * direction * strength_deterioration * energy_derivative
        + phi / (shape * shape) * increment * shape_deterioration * energy_derivative
    )
    state.tangent_t = elastic_stiffness + hysteretic_stiffness * (numerator / denominator)


def _sign_with_zero(x: Float64) -> Float64:
    return Float64(Int(x > 0.0) - Int(x < 0.0))


def bouc_wen_original_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    state.eps_t = strain
    var increment = strain - state.eps_c
    if increment == 0.0:
        return
    var modulus = definition.p0
    var yield_stress = definition.p1
    var yield_strain = yield_stress / modulus
    var linear = definition.p2 * modulus
    var nonlinear = definition.p3 * modulus
    var mu = definition.p4
    var eta = definition.p5
    var beta = definition.p6
    var gamma = definition.p7
    var limit = Int(definition.p9)
    var normalized = increment / yield_strain
    var q = yield_stress - linear * yield_strain - nonlinear * (yield_strain**mu)
    ref trial = state.bouc_wen[1]
    var zc = state.bouc_wen[0].z
    var iterations = 0
    while True:
        var zabs = abs(trial.z)
        if zabs == 0.0:
            zabs = 2.220446049250313e-16
        var direction = gamma + beta * _sign_with_zero(trial.z * increment)
        var residual = trial.z - zc - normalized * (1.0 - pow_nonneg(zabs, eta) * direction)
        var derivative = (
            1.0
            + normalized * eta * pow_nonneg(zabs, eta - 1.0) * _sign_with_zero(trial.z) * direction
        )
        if abs(derivative) <= 2.220446049250313e-16:
            return
        var change = residual / derivative
        trial.z -= change
        iterations += 1
        if iterations >= limit:
            return
        if abs(change) < definition.p8:
            break
    var dz = 1.0 - pow_nonneg(abs(trial.z), eta) * (
        gamma + beta * _sign_with_zero(trial.z * increment)
    )
    state.sig_t = (
        q * trial.z
        + linear * strain
        + nonlinear * _sign_with_zero(strain) * pow_nonneg(abs(strain), mu)
    )
    state.tangent_t = (
        (modulus - linear) * dz + linear + nonlinear * mu * pow_nonneg(abs(strain), mu - 1.0)
    )
