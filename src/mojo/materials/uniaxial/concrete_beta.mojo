from std.collections import List
from std.math import exp, sqrt
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


struct ConcreteBetaHistory(ImplicitlyCopyable, Movable):
    var minimum_strain: Float64
    var minimum_stress: Float64
    var minimum_unreduced_stress: Float64
    var maximum_strain: Float64
    var maximum_stress: Float64
    var beta: Float64

    def __init__(out self):
        self.minimum_strain = 0.0
        self.minimum_stress = 0.0
        self.minimum_unreduced_stress = 0.0
        self.maximum_strain = 0.0
        self.maximum_stress = 0.0
        self.beta = 1.0


def prepare_concrete_beta_parameters(mut values: List[Float64]):
    var fpc = values[0]
    var ec0 = values[1]
    if values[19] == 0.0 or values[19] > fpc or values[20] > ec0:
        values[19] = fpc
        values[20] = ec0
    var modulus = values[18]
    var secant = fpc / ec0
    if modulus == 0.0:
        modulus = 2.0 * secant
    elif modulus < secant:
        modulus = secant
    elif modulus > 2.0 * secant:
        modulus = 2.0 * secant
    values[18] = modulus
    if ec0 == 0.0:
        values.extend([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        return
    var compression_target = -values[12] * values[6]
    var coefficient = fpc - modulus * ec0
    var root = sqrt(modulus * modulus - 4.0 * coefficient / (ec0 * ec0) * -compression_target)
    var first = (-modulus + root) / coefficient * 0.5 * (ec0 * ec0)
    var second = (-modulus - root) / coefficient * 0.5 * (ec0 * ec0)
    var crossing = first if first > second and first <= 0.0 else second
    var slope1 = (values[19] - values[2]) / (values[20] - values[3]) if ec0 != values[3] else 0.0
    var slope2 = (values[2] - values[4]) / (values[3] - values[5]) if values[3] != values[
        5
    ] else 0.0
    var tension_decay = 540.0 / sqrt(values[17]) if values[17] > 0.0 else 1.0
    values.extend(
        [values[6] / modulus, compression_target, crossing, slope1, slope2, tension_decay]
    )


def _tensile_envelope(p: List[Float64], strain: Float64) -> Tuple[Float64, Float64]:
    var modulus = p[18]
    var first = p[21]
    if strain <= first:
        return (modulus * strain, modulus)
    if p[17] == 0.0:
        if strain <= p[8]:
            var tangent = (p[6] - p[7]) / (first - p[8])
            return (tangent * (strain - p[8]) + p[7], tangent)
        if strain <= p[10]:
            var tangent = (p[7] - p[9]) / (p[8] - p[10])
            return (tangent * (strain - p[10]) + p[9], tangent)
        return (p[9], 0.0)
    var decay = p[26]
    if decay == 1.0:
        return (p[6], 0.0)
    var term = (1.0 - p[17]) * exp(-decay * (strain - first))
    return (p[6] * (term + p[17]), -decay * p[6] * term)


def _compression_envelope(
    p: List[Float64],
    history: ConcreteBetaHistory,
    strain: Float64,
    old_strain: Float64,
    old_stress: Float64,
    beta: Float64,
) -> Tuple[Float64, Float64, Float64]:
    var increment = strain - old_strain
    var modulus = p[18]
    if strain >= p[23] and history.maximum_strain > 0.0:
        var pure = (p[22] - old_stress) / (p[23] - old_strain) * increment + old_stress
        var tangent = (beta * p[22] - old_stress) / (p[23] - old_strain)
        return (tangent * increment + old_stress, pure, tangent)
    if strain >= p[1]:
        var coefficient = p[0] / (p[1] * p[1]) - modulus / p[1]
        var stress = modulus * strain + coefficient * (strain * strain)
        return (beta * stress, stress, beta * (modulus + 2.0 * coefficient * strain))
    if strain >= p[20]:
        var total = p[1] - p[20]
        var relative = strain - p[20]
        var coefficient = (p[0] - p[19]) / (total * total * total) * (relative * relative)
        var stress = coefficient * relative + p[19]
        return (beta * stress, stress, 3.0 * coefficient)
    if strain >= p[3]:
        var stress = p[24] * (strain - p[3]) + p[2]
        return (beta * stress, stress, beta * p[24])
    if strain >= p[5]:
        var stress = p[25] * (strain - p[5]) + p[4]
        return (beta * stress, stress, beta * p[25])
    return (beta * p[4], p[4], (beta * p[4] - old_stress) / increment)


def _stress_response(
    p: List[Float64],
    history: ConcreteBetaHistory,
    strain: Float64,
    old_strain: Float64,
    old_stress: Float64,
    transverse_beta: Float64,
) -> Tuple[Float64, Float64, Float64]:
    var modulus = p[18]
    if modulus == 0.0:
        return (0.0, 0.0, 0.0)
    var beta = 1.0 if old_stress >= 0.0 else transverse_beta
    var increment = strain - old_strain
    if increment > 0.0:
        if strain > history.maximum_strain:
            var stress_tangent = _tensile_envelope(p, strain)
            return (stress_tangent[0], stress_tangent[0], stress_tangent[1])
        if old_stress < 0.0:
            var secant = old_stress / old_strain if old_strain != 0.0 else 0.0
            var tangent = (1.0 - p[11]) * modulus + p[11] * secant
            var stress = tangent * increment + old_stress
            if secant > modulus or secant < 0.0:
                tangent = (history.maximum_stress - old_stress) / (
                    history.maximum_strain - old_strain
                )
                stress = tangent * increment + old_stress
            elif stress > 0.0:
                var zero = strain - stress / tangent
                tangent = history.maximum_stress / (history.maximum_strain - zero)
                stress = tangent * (strain - zero)
            return (stress, stress, tangent)
        var tangent = (history.maximum_stress - old_stress) / (history.maximum_strain - old_strain)
        var alternative = old_stress / old_strain
        if strain < 0.0 and alternative > tangent:
            tangent = alternative
        var stress = tangent * increment + old_stress
        return (stress, stress, tangent)

    if strain - history.minimum_strain <= 2.220446049250313e-16:
        return _compression_envelope(p, history, strain, old_strain, old_stress, beta)
    if modulus * increment + old_stress >= 0.0:
        var stress = modulus * increment + old_stress
        return (stress, stress, modulus)

    var stress0 = old_stress
    var strain0 = old_strain
    var unload_stress = 0.0
    var unload_strain = 0.0
    if old_stress > 0.0:
        unload_stress = old_stress
        unload_strain = old_stress / modulus
        strain0 -= unload_strain
        if strain0 < strain:
            strain0 = strain
            unload_strain = strain0 - strain
            unload_stress = modulus * unload_strain
        stress0 -= unload_stress
    var min_reduced = beta * history.minimum_unreduced_stress
    if strain0 >= p[23]:
        var target = min_reduced
        var pure_target = history.minimum_unreduced_stress
        if min_reduced <= history.minimum_stress:
            target = history.minimum_stress
            pure_target = target / beta
        var comp_slope_pure = (pure_target - stress0) / (history.minimum_strain - strain0)
        var anchor_slope_pure = (p[22] - stress0) / (p[23] - strain0)
        if anchor_slope_pure <= comp_slope_pure or history.minimum_strain > p[1]:
            var slope = (beta * p[22] - stress0) / (p[23] - strain0)
            return (
                slope * (strain - strain0) + stress0,
                anchor_slope_pure * (strain - strain0) + stress0,
                (beta * p[22] - (stress0 + unload_stress)) / (p[23] - (strain0 + unload_strain)),
            )
        var slope = (target - stress0) / (history.minimum_strain - strain0)
        return (
            slope * (strain - strain0) + stress0,
            comp_slope_pure * (strain - strain0) + stress0,
            (target - (stress0 + unload_stress))
            / (history.minimum_strain - (strain0 + unload_strain)),
        )

    var span = history.minimum_strain - (strain0 + unload_strain)
    var tangent = (min_reduced - (stress0 + unload_stress)) / span
    var pure_tangent = (history.minimum_unreduced_stress - (stress0 + unload_stress)) / span
    return (
        tangent * (strain - strain0) + stress0,
        pure_tangent * (strain - strain0) + stress0,
        tangent,
    )


def concrete_beta_set_trial(
    material: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    strain: Float64,
    transverse_strain: Float64,
):
    ref p = material.parameters.value()[]
    ref committed = state.concrete_beta[0]
    ref trial = state.concrete_beta[1]
    trial = committed
    state.eps_t = state.eps_c
    state.sig_t = state.sig_c
    state.tangent_t = state.tangent_c
    if abs(strain - state.eps_c) < 2.220446049250313e-16:
        return
    var beta = 1.0
    if transverse_strain > 0.0:
        if transverse_strain <= p[14]:
            beta = (1.0 - p[13]) / -p[14] * (transverse_strain - p[14]) + p[13]
        elif transverse_strain <= p[16]:
            beta = (p[13] - p[15]) / (p[14] - p[16]) * (transverse_strain - p[16]) + p[15]
        else:
            beta = p[15]
    var response = _stress_response(p, committed, strain, state.eps_c, state.sig_c, beta)
    state.eps_t = strain
    state.sig_t = response[0]
    state.tangent_t = response[2]
    trial.beta = beta
    if strain >= committed.maximum_strain:
        trial.maximum_strain = strain
        trial.maximum_stress = state.sig_t
    elif strain <= committed.minimum_strain:
        trial.minimum_strain = strain
        trial.minimum_stress = state.sig_t
        trial.minimum_unreduced_stress = response[1]
