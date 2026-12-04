from materials.uniaxial.concrete02 import _concrete02_set_trial
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct Concrete02ThermalCompression(ImplicitlyCopyable):
    var factor: Float64
    var peak_strain: Float64
    var ultimate_strain: Float64


def _compression_at_temperature(temperature: Float64) -> Concrete02ThermalCompression:
    var bounds: Array[Float64, 12] = [
        0.0,
        80.0,
        180.0,
        280.0,
        380.0,
        480.0,
        580.0,
        680.0,
        780.0,
        880.0,
        980.0,
        1080.0,
    ]
    var strength: Array[Float64, 12] = [
        1.0,
        1.0,
        0.95,
        0.85,
        0.75,
        0.60,
        0.45,
        0.30,
        0.15,
        0.08,
        0.04,
        0.01,
    ]
    var peak: Array[Float64, 12] = [
        -0.0025,
        -0.004,
        -0.0055,
        -0.007,
        -0.010,
        -0.015,
        -0.025,
        -0.025,
        -0.025,
        -0.025,
        -0.025,
        -0.025,
    ]
    var ultimate: Array[Float64, 12] = [
        -0.020,
        -0.0225,
        -0.025,
        -0.0275,
        -0.030,
        -0.0325,
        -0.035,
        -0.0375,
        -0.040,
        -0.0425,
        -0.045,
        -0.0475,
    ]
    var lower = 0
    var t = max(temperature, 0.0)
    while lower < len(bounds) - 2 and t > bounds[lower + 1]:
        lower += 1
    var upper = lower + 1
    var fraction = (t - bounds[lower]) / (bounds[upper] - bounds[lower])
    return Concrete02ThermalCompression(
        strength[lower] + fraction * (strength[upper] - strength[lower]),
        peak[lower] + fraction * (peak[upper] - peak[lower]),
        ultimate[lower] + fraction * (ultimate[upper] - ultimate[lower]),
    )


struct Concrete02ThermalHistory(ImplicitlyCopyable):
    var committed_temperature: Float64
    var trial_temperature: Float64
    var elongation: Float64
    var committed_elongation: Float64
    var compression: Float64
    var residual_compression: Float64
    var peak_strain: Float64
    var ultimate_strain: Float64
    var tension_softening: Float64

    def __init__(
        out self,
        compression: Float64,
        peak_strain: Float64,
        residual_compression: Float64,
        ultimate_strain: Float64,
        tension_softening: Float64,
    ):
        self.committed_temperature = 0.0
        self.trial_temperature = 0.0
        self.elongation = 0.0
        self.committed_elongation = 0.0
        self.compression = compression
        self.peak_strain = peak_strain
        self.residual_compression = residual_compression
        self.ultimate_strain = ultimate_strain
        self.tension_softening = tension_softening


def _thermal_elongation(temperature: Float64, previous: Float64) -> Float64:
    if temperature <= 1.0:
        return temperature * 9.213e-6
    if temperature <= 680.0:
        var absolute_temperature = temperature + 20.0
        return (
            -1.8e-4
            + 9.0e-6 * absolute_temperature
            + 2.3e-11 * absolute_temperature * absolute_temperature * absolute_temperature
        )
    if temperature <= 1180.0:
        return 14.009e-3
    return previous


def concrete02_thermal_set_trial(
    definition: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    strain: Float64,
    temperature: Float64,
    maximum_temperature: Float64 = 0.0,
    cooling_predictor: Bool = False,
):
    ref history = state.concrete02_thermal[0]
    # A new thermal load contributes its elongation increment to the first
    # LoadControl residual using the previously accepted tangent.
    if cooling_predictor and temperature < history.committed_temperature:
        var elongation = _thermal_elongation(temperature, history.committed_elongation)
        state.sig_t = state.sig_c - state.tangent_c * (elongation - history.committed_elongation)
        state.tangent_t = state.tangent_c
        return
    history.trial_temperature = temperature
    var tension = definition.p5
    if temperature > 580.0:
        tension = 1.0e-3
        history.tension_softening = 1.0e-3
    elif temperature > 80.0:
        var factor = 1.0 - (temperature - 80.0) / 500.0
        tension *= factor
        history.tension_softening = factor * definition.p0 * 1.5 / definition.p1

    if temperature <= 1080.0:
        var compression = _compression_at_temperature(temperature)
        history.compression = definition.p0 * compression.factor
        history.residual_compression = definition.p2 * compression.factor
        history.peak_strain = compression.peak_strain
        history.ultimate_strain = compression.ultimate_strain

    history.elongation = _thermal_elongation(temperature, history.elongation)

    if temperature < history.committed_temperature:
        var maximum = _compression_at_temperature(maximum_temperature)
        var ambient_factor = maximum.factor
        if maximum_temperature > 280.0:
            ambient_factor *= 0.9
        elif maximum_temperature > 80.0:
            ambient_factor = 1.0 - 0.235 * (maximum_temperature - 80.0) / 200.0
        var max_compression = definition.p0 * maximum.factor
        var residual_max = definition.p2 * maximum.factor
        history.compression = max_compression - (
            (max_compression - definition.p0 * ambient_factor)
            * (maximum_temperature - temperature)
            / maximum_temperature
        )
        history.residual_compression = residual_max - (
            (residual_max - definition.p2 * ambient_factor)
            * (maximum_temperature - temperature)
            / maximum_temperature
        )
        history.peak_strain = maximum.peak_strain
        history.ultimate_strain = history.peak_strain + (
            (maximum.ultimate_strain - maximum.peak_strain) * history.compression / max_compression
        )
        tension = 0.0

    var adjusted = definition
    adjusted.p0 = history.compression
    adjusted.p1 = history.peak_strain
    adjusted.p2 = history.residual_compression
    adjusted.p3 = history.ultimate_strain
    adjusted.p5 = tension
    adjusted.p6 = history.tension_softening
    _concrete02_set_trial(adjusted, state, strain - history.elongation)


def concrete_ec_thermal_set_trial(
    definition: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    strain: Float64,
    temperature: Float64,
    update_properties: Bool = True,
):
    var adjusted = definition
    if update_properties:
        ref history = state.concrete02_thermal[0]
        history.trial_temperature = temperature
        if temperature <= 1080.0:
            var compression = _compression_at_temperature(temperature)
            history.compression = definition.p0 * compression.factor
            history.residual_compression = definition.p2 * compression.factor
            history.peak_strain = compression.peak_strain
            history.ultimate_strain = compression.ultimate_strain
        if temperature > 580.0:
            adjusted.p5 = 1.0e-10
            history.tension_softening = 1.0e-10
        elif temperature > 80.0:
            var factor = 1.0 - (temperature - 80.0) / 500.0
            adjusted.p5 *= factor
            history.tension_softening = factor * definition.p0 * 1.5 / definition.p1
        if 680.0 < temperature <= 1180.0:
            history.elongation = 0.014
        else:
            history.elongation = _thermal_elongation(temperature, history.elongation)
        adjusted.p0 = history.compression
        adjusted.p1 = history.peak_strain
        adjusted.p2 = history.residual_compression
        adjusted.p3 = history.ultimate_strain
        adjusted.p6 = history.tension_softening
        _concrete02_set_trial(adjusted, state, strain - history.elongation)
    else:
        _concrete02_set_trial(adjusted, state, strain)
