from std.math import exp, pow
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


def _sign(value: Float64) -> Float64:
    return 1.0 if value > 0.0 else -1.0


@fieldwise_init
struct BWBNPinching(ImplicitlyCopyable, Movable):
    var amplitude: Float64
    var width: Float64
    var distance: Float64
    var gaussian: Float64
    var amplitude_energy_derivative: Float64

    def value(self) -> Float64:
        return 1.0 - self.amplitude * self.gaussian

    def derivative(
        self,
        initial_width: Float64,
        width_rate: Float64,
        width_scale: Float64,
        energy: Float64,
        energy_rate: Float64,
        distance_rate: Float64,
    ) -> Float64:
        var amplitude_rate = self.amplitude_energy_derivative * energy_rate
        var width_derivative = (
            initial_width * amplitude_rate
            + width_scale * width_rate * energy_rate
            + width_rate * energy * amplitude_rate
            + width_rate * energy_rate * self.amplitude
        )
        var width2 = self.width * self.width
        return -self.gaussian * (
            amplitude_rate
            - self.amplitude * 2.0 * self.distance * distance_rate / width2
            + width_derivative
            * self.amplitude
            * 2.0
            * self.distance
            * self.distance
            / (width2 * self.width)
        )


def _pinching(
    energy: Float64,
    distance: Float64,
    saturation: Float64,
    rate: Float64,
    initial_width: Float64,
    width_rate: Float64,
    width_scale: Float64,
) -> BWBNPinching:
    var exponential = exp(-rate * energy)
    var amplitude = saturation * (1.0 - exponential)
    var width = (initial_width + width_rate * energy) * (width_scale + amplitude)
    var gaussian = exp(-(distance * distance) / (width * width))
    return BWBNPinching(amplitude, width, distance, gaussian, saturation * rate * exponential)


def bwbn_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var elastic = definition.p0 * definition.p1
    var hysteretic = (1.0 - definition.p0) * definition.p1
    var exponent = definition.p2
    var gamma = definition.p3
    var beta = definition.p4
    var amplitude = definition.p5
    ref values = definition.parameters.value()[]
    var distance_offset = values[0] * pow(1.0 / (beta + gamma), 1.0 / exponent)
    var saturation = values[1]
    var rate = values[2]
    var initial_width = values[3]
    var width_rate = values[4]
    var width_scale = values[5]
    var tolerance = values[6]
    var limit = Int(values[7])
    var increment = strain - state.eps_c
    var increment_sign = _sign(increment)
    var energy_z = hysteretic * increment
    ref committed = state.bouc_wen[0]
    ref trial = state.bouc_wen[1]
    state.eps_t = strain
    trial.z = 0.01
    var error = 0.99
    var iteration = 0
    while error > tolerance and iteration < limit:
        var z = trial.z
        var energy = committed.energy + energy_z * z
        var pinching = _pinching(
            energy,
            z * increment_sign - distance_offset,
            saturation,
            rate,
            initial_width,
            width_rate,
            width_scale,
        )
        var direction = gamma + beta * _sign(increment * z)
        var phi = amplitude - pow(abs(z), exponent) * direction
        var phi_z = (
            -exponent * (pow(abs(z), exponent - 1.0) if z != 0.0 else 0.0) * _sign(z) * direction
        )
        var pinching_z = pinching.derivative(
            initial_width, width_rate, width_scale, energy, energy_z, increment_sign
        )
        var residual = z - committed.z - phi * pinching.value() * increment
        var derivative = 1.0 - (phi_z * pinching.value() + phi * pinching_z) * increment
        trial.z = z - residual / derivative
        error = abs(z - trial.z)
        iteration += 1

    if iteration == 0:
        return
    var z = trial.z
    trial.energy = committed.energy + energy_z * z
    state.sig_t = elastic * strain + hysteretic * z
    if z == 0.0:
        state.tangent_t = elastic + hysteretic
        return
    var pinching = _pinching(
        trial.energy,
        z * increment_sign - distance_offset,
        saturation,
        rate,
        initial_width,
        width_rate,
        width_scale,
    )
    var direction = gamma + beta * _sign(increment * z)
    var phi = amplitude - pow(abs(z), exponent) * direction
    var phi_z = -exponent * pow(abs(z), exponent - 1.0) * _sign(z) * direction
    var pinching_z = pinching.derivative(
        initial_width, width_rate, width_scale, trial.energy, energy_z, increment_sign
    )
    var pinching_strain = pinching.derivative(
        initial_width, width_rate, width_scale, trial.energy, hysteretic * z, 0.0
    )
    # OpenSees subtracts the partial strain derivative here without an increment multiplier.
    var dz = (pinching.value() * phi - pinching_strain * phi) / (
        1.0 - (phi_z * pinching.value() + phi * pinching_z) * increment
    )
    state.tangent_t = elastic + hysteretic * dz
