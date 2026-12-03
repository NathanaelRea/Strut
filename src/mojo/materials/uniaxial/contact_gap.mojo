from std.math import pow
from std.collections import List
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


def hook_gap_response(
    modulus: Float64, negative_gap: Float64, positive_gap: Float64, strain: Float64
) -> Tuple[Float64, Float64]:
    var stress = 0.0
    if strain > positive_gap:
        stress = modulus * (strain - positive_gap)
    elif strain < negative_gap:
        stress = modulus * (strain - negative_gap)
    var tangent = 0.0 if negative_gap < strain and strain < positive_gap else modulus
    return (stress, tangent)


def jankowski_response(
    kh: Float64,
    xi: Float64,
    mass: Float64,
    gap: Float64,
    exponent: Float64,
    strain: Float64,
    rate: Float64,
) -> Tuple[Float64, Float64]:
    if strain >= gap:
        return (0.0, 0.0)
    var compression = gap - strain
    var stress = -kh * pow(compression, exponent)
    var tangent = -exponent * kh * pow(compression, exponent - 1.0)
    if rate < 0.0:
        stress += 2.0 * xi * pow(kh * pow(compression, exponent - 1.0) * mass, 0.5) * rate
        tangent += (
            (exponent - 1.0) * xi * pow(kh * pow(compression, exponent - 3.0) * mass, 0.5) * rate
        )
    return (stress, tangent)


def elastic_power_response(values: List[Float64], strain: Float64) -> Tuple[Float64, Float64]:
    var stress = 0.0
    var tangent = 0.0
    var magnitude = abs(strain)
    var polarity = 0.0 if strain == 0.0 else (1.0 if strain > 0.0 else -1.0)
    var count = len(values) // 2
    for i in range(count):
        var coefficient = values[i]
        var exponent = values[count + i]
        if exponent >= 0.0 or strain != 0.0:
            stress += coefficient * polarity * pow(magnitude, exponent)
        if exponent >= 1.0 or strain != 0.0:
            tangent += coefficient * exponent * pow(magnitude, exponent - 1.0)
        else:
            tangent += coefficient * pow(2.220446049250313e-16, exponent - 1.0)
    return (stress, tangent)


def hyperbolic_gap_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    state.eps_t = strain
    if strain <= state.min_strain_c:
        state.min_strain_t = strain
        var gap = definition.p4
        var compression = strain - gap
        state.sig_t = 0.0
        state.tangent_t = 0.0
        if strain <= gap:
            var flexibility = 1.0 / definition.p0 + definition.p2 * compression / definition.p3
            state.tangent_t = 1.0 / (definition.p0 * pow(flexibility, 2.0))
            if strain < gap:
                state.sig_t = compression / flexibility
        return

    var increment = strain - state.eps_c
    var unload_stiffness = definition.p1
    # End strain is the zero-force strain at which reloading resumes.
    if increment > 0.0:
        if state.min_strain_t == state.eps_c:
            state.end_strain_t = state.min_strain_t - state.sig_c / unload_stiffness
        state.sig_t = state.sig_c + unload_stiffness * increment
        state.tangent_t = unload_stiffness
        if state.sig_t > 0.0:
            state.sig_t = 0.0
            state.tangent_t = 0.0
    elif increment < 0.0:
        state.sig_t = state.sig_c + unload_stiffness * increment
        if strain < state.end_strain_t and state.sig_c == 0.0:
            state.sig_t = unload_stiffness * (strain - state.end_strain_t)
        state.tangent_t = unload_stiffness
        if strain > state.end_strain_t:
            state.sig_t = 0.0
            state.tangent_t = 0.0
