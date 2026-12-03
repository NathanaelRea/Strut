from std.ffi import external_call
from std.math import atan, cos, sin, sqrt

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


struct SmoothPSConcreteHistory(ImplicitlyCopyable):
    var branch: Int
    var reversal_strain: Float64
    var reversal_stress: Float64
    var plastic_strain: Float64
    var unload_stiffness: Float64
    var upper_strain: Float64
    var lower_strain: Float64
    var upper_stress: Float64
    var lower_stress: Float64
    var lower_tangent: Float64

    def __init__(out self, modulus: Float64):
        self.branch = -1
        self.reversal_strain = 0.0
        self.reversal_stress = 0.0
        self.plastic_strain = 0.0
        self.unload_stiffness = modulus
        self.upper_strain = 0.0
        self.lower_strain = 0.0
        self.upper_stress = 0.0
        self.lower_stress = 0.0
        self.lower_tangent = modulus


def _pow(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


def _saenz_coefficients(
    stiffness_ratio: Float64, strength_ratio: Float64, strain_ratio: Float64
) -> Tuple[Float64, Float64, Float64]:
    var c = (
        stiffness_ratio * (strength_ratio - 1.0) / _pow(strain_ratio - 1.0, 2.0)
        - 1.0 / strain_ratio
    )
    return (c + stiffness_ratio - 2.0, 1.0 - 2.0 * c, c)


def smooth_ps_concrete_limit(
    modulus: Float64,
    strength: Float64,
    residual_strength: Float64,
    peak: Float64,
    ultimate: Float64,
) -> Tuple[Float64, Float64]:
    var k = modulus * peak / strength
    var a, b, c = _saenz_coefficients(k, strength / residual_strength, ultimate / peak)
    var a2 = 0.5 * b / c
    var a0 = -0.5 / c
    var q = -a2 * a2 / 9.0
    var r = -(27.0 * a0 + 2.0 * a2 * a2 * a2) / 54.0
    var discriminant = _pow(q, 3.0) + r * r
    var ratio = 1000.0
    if discriminant < 0.0:
        var amplitude = sqrt(r * r + abs(discriminant))
        var phase = atan(sqrt(abs(discriminant)) / r)
        var cosine = 2.0 * _pow(amplitude, 1.0 / 3.0) * cos(1.0 / 3.0 * phase)
        var sine = 2.0 * _pow(amplitude, 1.0 / 3.0) * sin(1.0 / 3.0 * phase)
        var root_values = [
            -a2 / 3.0 + cosine,
            -a2 / 3.0 - 0.5 * cosine + 0.5 * _pow(3.0, 0.5) * sine,
            -a2 / 3.0 - 0.5 * cosine - 0.5 * _pow(3.0, 0.5) * sine,
        ]
        var largest = 0
        var smallest = 0
        var middle = 0
        for i in range(3):
            if root_values[i] > root_values[largest]:
                largest = i
            if root_values[i] < root_values[smallest]:
                smallest = i
        for i in range(3):
            if i != largest and i != smallest:
                middle = i
        if root_values[largest] < 1.0 + 1.0e-14:
            ratio = 1.0
        elif abs(root_values[middle] - 1.0) < 1.0e-14:
            ratio = root_values[largest]
        else:
            ratio = root_values[middle]
    var limit_strain = ratio * peak
    var x = limit_strain / peak
    return (
        limit_strain,
        -strength * k * x / (1.0 + a * x + b * x * x + c * _pow(x, 3.0)),
    )


def _envelope(definition: UniMaterialDefinition, strain: Float64) -> Tuple[Float64, Float64]:
    var modulus = definition.p0
    var strength = definition.p1
    var peak = definition.p3
    var k = modulus * peak / strength
    var x = strain / -peak
    if strain > -peak:
        var d = k - 1.0
        var exponent = k / d
        var power = _pow(x, exponent)
        var denominator = 1.0 + d * power
        return (
            -strength * k * x / denominator,
            -(1.0 / peak)
            * strength
            * k
            * (-1.0 - d * power + d * power * exponent)
            / _pow(denominator, 2.0),
        )
    if strain <= -peak and strain > -definition.p6:
        var a, b, c = _saenz_coefficients(k, strength / definition.p2, definition.p4 / peak)
        return (
            -strength * k * x / (1.0 + a * x + b * x * x + c * _pow(x, 3.0)),
            -(1.0 / peak)
            * strength
            * k
            * (-1.0 + b * x * x + 2.0 * c * _pow(x, 3.0))
            / _pow(1.0 + a * x + b * x * x + c * x * x * x, 2.0),
        )
    return (definition.p7, 0.0)


def _reversal_transition(
    definition: UniMaterialDefinition,
    trial: SmoothPSConcreteHistory,
    strain: Float64,
    upper_threshold: Float64,
    upper_tangent: Float64,
) -> Tuple[Float64, Float64]:
    var span = trial.lower_strain - trial.upper_strain
    var offset = strain - trial.upper_strain
    var b = (
        -(trial.lower_tangent + 2.0 * upper_tangent) * span
        + 3.0 * (trial.lower_stress - trial.upper_stress)
    ) / (span * span)
    var a = (trial.lower_tangent - upper_tangent - 2.0 * b * span) / 3.0 / (span * span)
    if abs(trial.upper_strain - upper_threshold) < 1.0e-16 or (
        strain > trial.lower_strain and strain < trial.upper_strain
    ):
        return (
            a * _pow(offset, 3.0)
            + b * offset * offset
            + upper_tangent * offset
            + trial.upper_stress,
            3.0 * a * offset * offset + 2.0 * b * offset + upper_tangent,
        )
    if strain >= trial.upper_strain:
        return (trial.upper_stress + upper_tangent * offset, upper_tangent)
    return _envelope(definition, strain)


def _plastic_transition(
    trial: SmoothPSConcreteHistory, strain: Float64, width: Float64
) -> Tuple[Float64, Float64]:
    var upper = trial.plastic_strain + width
    var lower = trial.plastic_strain - width
    var span = lower - upper
    var offset = strain - upper
    var lower_stress = -width * trial.unload_stiffness
    var a = (trial.unload_stiffness * span - 2.0 * lower_stress) / _pow(span, 3.0)
    var b = (-trial.unload_stiffness * span + 3.0 * lower_stress) / _pow(span, 2.0)
    return (
        a * _pow(offset, 3.0) + b * offset * offset,
        3.0 * a * offset * offset + 2.0 * b * offset,
    )


def smooth_ps_concrete_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    state.smooth_ps_concrete[1] = state.smooth_ps_concrete[0]
    ref trial = state.smooth_ps_concrete[1]
    state.eps_t = strain
    state.sig_t = state.sig_c
    state.tangent_t = state.tangent_c
    var increment = strain - state.eps_c
    var smoothing = definition.p5
    var modulus = definition.p0
    var peak = definition.p3
    var width = smoothing * (trial.plastic_strain - trial.reversal_strain)
    if abs(increment) < 2.220446049250313e-16:
        return
    # Virgin compression and tension.
    if trial.branch == -1:
        if strain >= 0.0001:
            trial.branch = -2
            trial.upper_strain = 0.0001
            trial.upper_stress = 0
            trial.lower_strain = -0.0001
            trial.lower_stress, trial.lower_tangent = _envelope(definition, trial.lower_strain)
            state.sig_t = 0
            state.tangent_t = 0
        elif (strain >= 0) and (strain < 0.0001):
            trial.branch = -3
            state.sig_t = 0
            state.tangent_t = 0
        elif (strain < 0) and (strain > -0.0001):
            trial.branch = -3
            state.sig_t, state.tangent_t = _envelope(definition, strain)
        elif strain <= -0.0001:
            trial.branch = 0
            state.sig_t, state.tangent_t = _envelope(definition, strain)
    # Initial tension and compression transition.
    elif trial.branch == -2:
        if strain >= 0.0001:
            state.sig_t = 0
            state.tangent_t = 0
        elif (strain > -0.0001) and (strain < 0.0001):
            state.sig_t, state.tangent_t = _reversal_transition(definition, trial, strain, 0.001, 0)
        elif strain <= -0.0001:
            trial.branch = 0
            state.sig_t, state.tangent_t = _envelope(definition, strain)
    # Temporary branch near zero.
    elif trial.branch == -3:
        if (strain >= 0) and (strain < 0.0001):
            if increment > 0:
                state.sig_t = 0
                state.tangent_t = 0
            else:
                trial.branch = -2
                trial.upper_strain = strain - increment
                trial.upper_stress = 0
                trial.lower_strain = -trial.upper_strain
                trial.lower_stress, trial.lower_tangent = _envelope(definition, trial.lower_strain)
                state.sig_t, state.tangent_t = _reversal_transition(
                    definition, trial, strain, 0.001, 0
                )
        elif (strain < 0) and (strain > -0.0001):
            if increment < 0:
                state.sig_t, state.tangent_t = _envelope(definition, strain)
            else:
                trial.branch = -2
                trial.lower_strain = strain - increment
                trial.lower_stress, trial.lower_tangent = _envelope(definition, trial.lower_strain)
                trial.upper_strain = -trial.lower_strain
                trial.upper_stress = 0
                state.sig_t, state.tangent_t = _reversal_transition(
                    definition, trial, strain, 0.001, 0
                )
        elif strain >= 0.0001:
            trial.branch = -2
            trial.upper_strain = 0.0001
            trial.upper_stress = 0
            trial.lower_strain = -0.0001
            trial.lower_stress, trial.lower_tangent = _envelope(definition, trial.lower_strain)
            state.sig_t = 0
            state.tangent_t = 0
        elif strain <= -0.0001:
            trial.branch = 0
            state.sig_t, state.tangent_t = _envelope(definition, strain)
    # Monotonic compression envelope.
    elif trial.branch == 0:
        if increment < 0:
            state.sig_t, state.tangent_t = _envelope(definition, strain)
        else:
            trial.reversal_strain = strain - increment
            trial.reversal_stress = state.sig_c
            if abs(trial.reversal_strain) < peak:
                trial.plastic_strain = -(
                    abs(trial.reversal_strain) - abs(trial.reversal_stress) / modulus
                )
            else:
                trial.plastic_strain = -(peak - definition.p1 / modulus)
            trial.unload_stiffness = abs(
                trial.reversal_stress / (trial.reversal_strain - trial.plastic_strain)
            )
            width = smoothing * (trial.plastic_strain - trial.reversal_strain)
            if strain < trial.reversal_strain + width:
                trial.branch = 3
                state.sig_t = trial.unload_stiffness * (strain - trial.plastic_strain)
                state.tangent_t = trial.unload_stiffness
            else:
                trial.upper_strain = trial.reversal_strain + width
                trial.lower_strain = trial.reversal_strain - width
                trial.upper_stress = trial.unload_stiffness * (
                    trial.upper_strain - trial.plastic_strain
                )
                trial.lower_stress, trial.lower_tangent = _envelope(definition, trial.lower_strain)
                if (strain >= trial.reversal_strain + width) and (
                    strain <= trial.plastic_strain - width
                ):
                    trial.branch = 1
                    state.sig_t = trial.unload_stiffness * (strain - trial.plastic_strain)
                    state.tangent_t = trial.unload_stiffness
                elif (strain > trial.plastic_strain - width) and (
                    strain < trial.plastic_strain + width
                ):
                    trial.branch = 1
                    state.sig_t, state.tangent_t = _plastic_transition(trial, strain, width)
                elif strain >= trial.plastic_strain + width:
                    trial.branch = 2
                    state.sig_t = 0
                    state.tangent_t = 0
    # Unloading with fixed endpoints, or reloading after the gap opened.
    elif trial.branch == 1 or trial.branch == 2:
        if strain >= trial.plastic_strain + width:
            trial.branch = 2
            state.sig_t = 0.0
            state.tangent_t = 0.0
        elif strain > trial.plastic_strain - width and strain < trial.plastic_strain + width:
            trial.branch = 1
            state.sig_t, state.tangent_t = _plastic_transition(trial, strain, width)
        elif strain <= trial.plastic_strain - width and strain >= trial.reversal_strain + width:
            trial.branch = 1
            state.sig_t = trial.unload_stiffness * (strain - trial.plastic_strain)
            state.tangent_t = trial.unload_stiffness
        elif strain < trial.reversal_strain + width and strain > trial.reversal_strain - width:
            trial.branch = 1
            state.sig_t, state.tangent_t = _reversal_transition(
                definition, trial, strain, trial.reversal_strain + width, trial.unload_stiffness
            )
        elif strain <= trial.reversal_strain - width:
            trial.branch = 0
            state.sig_t, state.tangent_t = _envelope(definition, strain)
    # Unloading with variable endpoints.
    elif trial.branch == 3:
        if (strain > trial.reversal_strain) and (strain < trial.reversal_strain + width):
            if increment > 0:
                state.sig_t = trial.unload_stiffness * (strain - trial.plastic_strain)
                state.tangent_t = trial.unload_stiffness
            else:
                trial.branch = 1
                trial.upper_strain = strain - increment
                trial.upper_stress = trial.unload_stiffness * (
                    trial.upper_strain - trial.plastic_strain
                )
                trial.lower_strain = 2 * trial.reversal_strain - trial.upper_strain
                trial.lower_stress, trial.lower_tangent = _envelope(definition, trial.lower_strain)
                state.sig_t, state.tangent_t = _reversal_transition(
                    definition, trial, strain, trial.reversal_strain + width, trial.unload_stiffness
                )
        elif strain <= trial.reversal_strain - width:
            trial.branch = 0
            state.sig_t, state.tangent_t = _envelope(definition, strain)
        elif (strain <= trial.reversal_strain) and (strain > trial.reversal_strain - width):
            trial.branch = 1
            trial.upper_strain = strain - increment
            trial.upper_stress = trial.unload_stiffness * (
                trial.upper_strain - trial.plastic_strain
            )
            trial.lower_strain = 2 * trial.reversal_strain - trial.upper_strain
            trial.lower_stress, trial.lower_tangent = _envelope(definition, trial.lower_strain)
            state.sig_t, state.tangent_t = _reversal_transition(
                definition, trial, strain, trial.reversal_strain + width, trial.unload_stiffness
            )
        else:
            trial.upper_strain = trial.reversal_strain + width
            trial.upper_stress = trial.unload_stiffness * (
                trial.upper_strain - trial.plastic_strain
            )
            trial.lower_strain = trial.reversal_strain - width
            trial.lower_stress, trial.lower_tangent = _envelope(definition, trial.lower_strain)
            if ((strain >= trial.reversal_strain + width)) and (
                strain <= trial.plastic_strain - width
            ):
                trial.branch = 1
                state.sig_t = trial.unload_stiffness * (strain - trial.plastic_strain)
                state.tangent_t = trial.unload_stiffness
            elif (strain > trial.plastic_strain - width) and (
                strain < trial.plastic_strain + width
            ):
                trial.branch = 1
                state.sig_t, state.tangent_t = _plastic_transition(trial, strain, width)
            elif strain >= trial.plastic_strain + width:
                trial.branch = 2
                state.sig_t = 0
                state.tangent_t = 0
