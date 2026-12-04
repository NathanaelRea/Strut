from std.collections import List
from std.math import exp, pow
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


def _sign(value: Float64) -> Float64:
    return 1.0 if value > 0.0 else -1.0


@fieldwise_init
struct DegradingPinchedBWEvaluation(ImplicitlyCopyable, Movable):
    var index: Float64
    var pinch: Float64
    var amplitude: Float64
    var strength: Float64
    var power: Float64
    var power_z: Float64
    var direction: Float64

    def phi(self, shape: Float64) -> Float64:
        return self.amplitude - self.power * shape * self.amplitude * self.strength * self.direction


@fieldwise_init
struct DamageDerivatives(ImplicitlyCopyable, Movable):
    var pinch: Float64
    var amplitude: Float64
    var strength: Float64


def _degradation(
    z: Float64, increment: Float64, index: Float64, values: List[Float64]
) -> DegradingPinchedBWEvaluation:
    var pinch = exp(-values[10] * index)
    var amplitude = exp(-values[11] * index * pinch)
    var strength = exp(values[5] * values[12] * index)
    var power = pow(abs(z), values[5]) if z != 0.0 else 0.0
    var power_z = values[5] * pow(abs(z), values[5] - 1.0) * _sign(z) if z != 0.0 else 0.0
    return DegradingPinchedBWEvaluation(
        index, pinch, amplitude, strength, power, power_z, values[6] + _sign(increment * z)
    )


def _damage_derivatives(
    sample: DegradingPinchedBWEvaluation, index_derivative: Float64, values: List[Float64]
) -> DamageDerivatives:
    var pinch = sample.pinch * (-values[10] * index_derivative)
    var amplitude = sample.amplitude * (
        -values[11] * index_derivative * sample.pinch - values[11] * sample.index * pinch
    )
    var strength = sample.strength * (values[5] * values[12] * index_derivative)
    return DamageDerivatives(pinch, amplitude, strength)


def degrading_pinched_bw_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    ref values = definition.parameters.value()[]
    var m = values[0]
    var yield_force = values[1]
    var ultimate_strain = values[2]
    var alpha = values[3]
    var stiffness = values[4]
    var shape = values[7]
    var strain_decay = values[9]
    var gp = exp(-0.5 * pow(state.eps_c / values[13], values[14]))
    var feps = 1.0 - exp(-0.5 * pow(state.bouc_wen[0].energy / values[15], 8.0))
    var kp = stiffness * (1.0 - feps * gp * values[16])
    var hysteretic = (1.0 - alpha) * kp
    var increment = strain - state.eps_c
    var cumulative_energy_z = hysteretic * increment / m
    var energy_damage = values[8] * m / (yield_force * ultimate_strain)
    var damage_z = energy_damage * cumulative_energy_z
    ref committed = state.bouc_wen[0]
    ref trial = state.bouc_wen[1]
    state.eps_t = strain
    trial.z = 0.01
    var change = 0.99
    var iteration = 0
    var residual = 0.0
    var residual_z = 0.0
    var old_phi_z = 0.0
    var old_pinching_z = DamageDerivatives(0.0, 0.0, 0.0)
    while change > values[17] and iteration < Int(values[18]):
        var z = trial.z
        var energy = committed.energy + cumulative_energy_z * z
        trial.maximum_strain = (
            abs(strain) if abs(strain) >= abs(trial.maximum_strain) else committed.maximum_strain
        )
        var index = (
            energy_damage * energy + strain_decay * abs(trial.maximum_strain) / ultimate_strain
        )
        var sample = _degradation(z, increment, index, values)
        var derivatives = _damage_derivatives(sample, damage_z, values)
        var beta_amplitude = shape * sample.amplitude
        var beta_amplitude_z = shape * derivatives.amplitude
        var phi = sample.phi(shape)
        old_phi_z = (
            derivatives.amplitude
            - (
                sample.power_z * beta_amplitude * sample.strength
                + sample.power * beta_amplitude_z * sample.strength
                + sample.power * beta_amplitude * derivatives.strength
            )
            * sample.direction
        )
        residual = z - committed.z - phi * increment
        residual_z = 1.0 - old_phi_z * increment
        old_pinching_z = derivatives
        trial.z = z - residual / residual_z
        change = abs(z - trial.z)
        iteration += 1

    if iteration == 0:
        return
    var z = trial.z
    trial.energy = committed.energy + cumulative_energy_z * z
    state.sig_t = alpha * kp * strain + hysteretic * z
    if z == 0.0:
        state.tangent_t = stiffness
        return
    var index = (
        energy_damage * trial.energy + strain_decay * abs(trial.maximum_strain) / ultimate_strain
    )
    var sample = _degradation(z, increment, index, values)
    var damage_x = energy_damage * (hysteretic * z / m)
    if trial.maximum_strain == strain:
        damage_x += strain_decay / ultimate_strain
    var damage_zx = energy_damage * (hysteretic / m)
    var derivative_x = _damage_derivatives(sample, damage_x, values)
    var beta_amplitude = shape * sample.amplitude
    var beta_amplitude_x = shape * derivative_x.amplitude
    var phi_x = (
        derivative_x.amplitude
        - (
            sample.power * beta_amplitude_x * sample.strength
            + sample.power * beta_amplitude * derivative_x.strength
        )
        * sample.direction
    )
    var residual_x = -sample.phi(shape) - phi_x * increment

    # OpenSees differentiates the last Newton evaluation with its old z-derivatives.
    var pinch_zx = derivative_x.pinch * (-values[10] * damage_z) + sample.pinch * (
        -values[10] * damage_zx
    )
    var amplitude_zx = derivative_x.amplitude * (
        -values[11] * damage_z * sample.pinch - values[11] * sample.index * old_pinching_z.pinch
    ) - sample.amplitude * (
        values[11] * damage_zx * sample.pinch
        + values[11] * damage_z * derivative_x.pinch
        + values[11] * damage_x * old_pinching_z.pinch
        + values[11] * sample.index * pinch_zx
    )
    var beta_zx = shape * amplitude_zx
    var strength_zx = derivative_x.strength * (
        values[5] * values[12] * damage_z
    ) + sample.strength * (values[5] * values[12] * damage_zx)
    var beta_z = shape * old_pinching_z.amplitude
    var phi_zx = (
        amplitude_zx
        - (
            sample.power_z * beta_amplitude * derivative_x.strength
            + sample.power_z * beta_amplitude_x * sample.strength
            + sample.power * strength_zx * beta_amplitude
            + sample.power * old_pinching_z.strength * beta_amplitude_x
            + sample.power * derivative_x.strength * beta_z
            + sample.power * sample.strength * beta_zx
        )
        * sample.direction
    )
    var residual_zx = -old_phi_z - phi_zx * increment
    var dz = -(residual_x * residual_z - residual * residual_zx) / (residual_z * residual_z)
    state.tangent_t = alpha * kp + hysteretic * dz
