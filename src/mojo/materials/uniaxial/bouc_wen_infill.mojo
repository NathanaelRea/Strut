from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from std.math import abs, exp, pow


@fieldwise_init
struct InfillDamage(ImplicitlyCopyable):
    var index: Float64
    var peak_decay: Float64
    var amplitude: Float64
    var stiffness_factor: Float64
    var strength_factor: Float64
    var power: Float64
    var power_derivative: Float64
    var direction: Float64
    var evolution: Float64


def _infill_sign(value: Float64) -> Float64:
    return 1.0 if value > 0.0 else -1.0


def _infill_damage(
    properties: List[Float64],
    energy: Float64,
    extreme: Float64,
    increment: Float64,
    z: Float64,
) -> InfillDamage:
    var index = (
        energy * properties[0] / (properties[5] * pow(properties[6], 2.0))
        + abs(extreme) / properties[6]
    )
    var peak_decay = exp(-properties[9] * index)
    var amplitude = exp(-properties[7] * index * peak_decay)
    var stiffness = properties[2] * amplitude
    var strength = exp(properties[4] * properties[8] * index)
    var power = pow(abs(z), properties[4])
    var direction = properties[3] + _infill_sign(increment * z)
    var evolution = amplitude - power * stiffness * strength * direction
    var power_derivative = 0.0
    if z != 0.0:
        power_derivative = properties[4] * pow(abs(z), properties[4] - 1.0) * _infill_sign(z)
    else:
        power = 0.0
    return InfillDamage(
        index,
        peak_decay,
        amplitude,
        stiffness,
        strength,
        power,
        power_derivative,
        direction,
        evolution,
    )


def bouc_wen_infill_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    ref p = definition.parameters.value()[]
    ref committed = state.bouc_wen[0]
    ref trial = state.bouc_wen[1]
    var mass = p[0]
    var alpha = p[1]
    var beta = p[2]
    var elastic = p[5]
    var yield_displacement = p[6]
    var stiffness_decay = p[7]
    var strength_decay = p[4] * p[8]
    var peak_decay = p[9]
    var slip_lock = p[10]
    var slip_scale = p[11]
    var energy_scale = p[12]
    var energy_scale_squared = pow(energy_scale, 2.0)
    var mass_stiffness = (1.0 - alpha) * elastic / mass
    var damage_scale = elastic * pow(yield_displacement, 2.0)
    var increment = strain - state.eps_c
    state.eps_t = strain
    trial.z = 0.01
    var change = 0.99
    var iteration = 0
    var energy_z = mass_stiffness * increment
    var damage_z = energy_z * mass / damage_scale
    while change > p[13] and iteration < Int(p[14]):
        var old_z = trial.z
        var old_energy = committed.energy + energy_z * old_z
        if abs(strain) >= abs(trial.maximum_strain):
            trial.maximum_strain = abs(strain)
        else:
            trial.maximum_strain = committed.maximum_strain
        var extreme = trial.maximum_strain
        var slip = exp(-pow(old_z / slip_lock, 2.0))
        var slip_z = -2.0 * old_z / pow(slip_lock, 2.0) * slip
        var lock_amplitude = slip_scale * abs(extreme) / yield_displacement
        var lock_energy = 1.0 - exp(-0.5 * pow(old_energy / energy_scale, 2.0))
        var lock_energy_z = (
            exp(-0.5 * pow(old_energy / energy_scale, 2.0))
            * old_energy
            * energy_z
            / energy_scale_squared
        )
        var old = _infill_damage(p, old_energy, extreme, increment, old_z)
        var phi = old.evolution
        var denom = 1.0 + lock_amplitude * slip * lock_energy * phi
        var root = old_z - committed.z - increment * phi / denom
        var peak_z = old.peak_decay * (-peak_decay * damage_z)
        var amplitude_z = old.amplitude * (
            -stiffness_decay * damage_z * old.peak_decay - stiffness_decay * old.index * peak_z
        )
        var stiffness_z = beta * amplitude_z
        var strength_z = old.strength_factor * strength_decay * damage_z
        var phi_z = (
            amplitude_z
            - (
                old.power_derivative * old.stiffness_factor * old.strength_factor
                + old.power * stiffness_z * old.strength_factor
                + old.power * old.stiffness_factor * strength_z
            )
            * old.direction
        )
        var denom_z = (
            lock_amplitude * slip_z * lock_energy * phi
            + lock_amplitude * slip * lock_energy_z * phi
            + lock_amplitude * slip * lock_energy * phi_z
        )
        var root_z = 1.0 - increment * (phi_z * denom - phi * denom_z) / pow(denom, 2.0)
        var root_z_numerator = (
            phi_z
            - lock_amplitude * slip_z * lock_energy * pow(phi, 2.0)
            - lock_amplitude * slip * lock_energy_z * pow(phi, 2.0)
        )
        var root_z_denominator = pow(denom, 2.0)
        var z = old_z - root / root_z
        trial.z = z
        change = abs(old_z - z)
        iteration += 1

        state.sig_t = alpha * elastic * strain + (1.0 - alpha) * elastic * z
        trial.energy = committed.energy + energy_z * z
        if z == 0.0:
            state.tangent_t = alpha * elastic + (1.0 - alpha) * elastic
            continue

        # The tangent combines updated damage with the root evaluated before
        # the Newton step. Retain those old root and slip terms.
        var updated = _infill_damage(p, trial.energy, extreme, increment, z)
        phi = updated.evolution
        var energy_x = mass_stiffness * z
        var damage_x = energy_x * mass / damage_scale
        var lock_amplitude_x = 0.0
        if extreme == strain:
            damage_x += 1.0 / yield_displacement
            lock_amplitude_x = slip_scale / yield_displacement
        var energy_exp = exp(-0.5 * pow(trial.energy / energy_scale, 2.0))
        var lock_energy_x = energy_exp * trial.energy * energy_x / energy_scale_squared
        var peak_x = updated.peak_decay * (-peak_decay * damage_x)
        var amplitude_x = updated.amplitude * (
            -stiffness_decay * damage_x * updated.peak_decay
            - stiffness_decay * updated.index * peak_x
        )
        var stiffness_x = beta * amplitude_x
        var strength_x = updated.strength_factor * strength_decay * damage_x
        var phi_x = (
            amplitude_x
            - (stiffness_x * updated.strength_factor + updated.stiffness_factor * strength_x)
            * updated.power
            * updated.direction
        )
        denom = 1.0 + lock_amplitude * slip * lock_energy * phi
        var denom_x = (
            lock_amplitude_x * slip * lock_energy * phi
            + lock_amplitude * slip * lock_energy_x * phi
            + lock_amplitude * slip * lock_energy * phi_x
        )
        var root_x = -phi / denom - increment * (phi_x * denom - phi * denom_x) / pow(denom, 2.0)

        var lock_energy_z_x = (
            -lock_energy_x * trial.energy * energy_z / energy_scale_squared
            + energy_exp * energy_x * energy_z / energy_scale_squared
            + energy_exp * trial.energy * mass_stiffness / energy_scale_squared
        )
        var damage_z_x = mass_stiffness * mass / damage_scale
        var peak_z_x = peak_x * (-peak_decay * damage_z) + updated.peak_decay * (
            -peak_decay * damage_z_x
        )
        var amplitude_z_x = amplitude_x * (
            -stiffness_decay * damage_z * updated.peak_decay
            - stiffness_decay * updated.index * peak_z
        ) - updated.amplitude * (
            stiffness_decay * damage_z_x * updated.peak_decay
            + stiffness_decay * damage_z * peak_x
            + stiffness_decay * damage_x * peak_z
            + stiffness_decay * updated.index * peak_z_x
        )
        var stiffness_z_x = beta * amplitude_z_x
        var strength_z_x = strength_x * (strength_decay * damage_z) + updated.strength_factor * (
            strength_decay * damage_z_x
        )
        var phi_z_x = (
            amplitude_z_x
            - (
                updated.power_derivative * updated.stiffness_factor * strength_x
                + updated.power_derivative * stiffness_x * updated.strength_factor
                + updated.power * strength_z_x * updated.stiffness_factor
                + updated.power * strength_z * stiffness_x
                + updated.power * strength_x * stiffness_z
                + updated.power * updated.strength_factor * stiffness_z_x
            )
            * updated.direction
        )
        var numerator_x = (
            phi_z_x
            - (
                lock_amplitude_x * slip_z * lock_energy * pow(phi, 2.0)
                + lock_amplitude * slip_z * lock_energy_x * pow(phi, 2.0)
                + 2.0 * lock_amplitude * slip_z * lock_energy * phi * phi_x
            )
            - (
                lock_amplitude_x * slip * lock_energy_z * pow(phi, 2.0)
                + lock_amplitude * slip * lock_energy_z_x * pow(phi, 2.0)
                + 2.0 * lock_amplitude * slip * lock_energy_z * phi * phi_x
            )
        )
        var denominator_x = 2.0 * denom * denom_x
        var root_z_x = -root_z_numerator / root_z_denominator - increment * (
            numerator_x * root_z_denominator - root_z_numerator * denominator_x
        ) / pow(root_z_denominator, 2.0)
        var tangent_z = -(root_x * root_z - root * root_z_x) / pow(root_z, 2.0)
        state.tangent_t = alpha * elastic + (1.0 - alpha) * elastic * tangent_z
