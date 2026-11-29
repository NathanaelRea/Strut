from std.math import log

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from simd_math import pow_nonneg


@fieldwise_init
struct Concrete04History(ImplicitlyCopyable, Movable):
    var min_strain: Float64
    var max_strain: Float64
    var compressive_offset: Float64
    var compressive_unload: Float64
    var tensile_unload: Float64

    def __init__(out self, stiffness: Float64, tension_enabled: Bool):
        self = Self(0.0, 0.0, 0.0, stiffness, stiffness if tension_enabled else 0.0)


def _compression_strength(
    definition: UniMaterialDefinition, strain: Float64
) -> Tuple[Float64, Float64]:
    if strain < definition.p2:
        return (0.0, 0.0)
    var secant = definition.p0 / definition.p1
    var exponent = 400.0 if secant >= definition.p3 else definition.p3 / (definition.p3 - secant)
    var ratio = strain / definition.p1
    var power = pow_nonneg(ratio, exponent)
    var denominator = exponent - 1.0 + power
    var stress = definition.p0 * ratio * exponent / denominator
    var tangent = (
        definition.p0
        * exponent
        * (exponent - 1.0)
        * (1.0 - power)
        / (denominator * denominator * definition.p1)
    )
    return (stress, tangent)


def _tensile_strength(
    definition: UniMaterialDefinition, strain: Float64
) -> Tuple[Float64, Float64]:
    var cracking_strain = definition.p4 / definition.p3
    if strain <= cracking_strain:
        return (strain * definition.p3, definition.p3)
    if strain > definition.p5:
        return (0.0, 0.0)
    var span = definition.p5 - cracking_strain
    var stress = definition.p4 * pow_nonneg(definition.p6, (strain - cracking_strain) / span)
    return (stress, stress * log(definition.p6) / span)


def concrete04_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    state.concrete04[1] = state.concrete04[0]
    ref trial = state.concrete04[1]
    state.eps_t = state.eps_c
    state.sig_t = state.sig_c
    state.tangent_t = state.tangent_c
    if definition.p4 == 0.0 and strain > 0.0:
        state.eps_t = strain
        state.sig_t = 0.0
        state.tangent_t = 0.0
        trial.tensile_unload = 0.0
        return
    var increment = strain - state.eps_c
    if abs(increment) < 2.220446049250313e-16:
        return
    state.eps_t = strain
    if strain > 0.0 or (strain == 0.0 and increment > 0.0):
        if increment <= 0.0 or strain < trial.max_strain:
            state.tangent_t = trial.tensile_unload
            state.sig_t = strain * trial.tensile_unload
        else:
            trial.max_strain = strain
            var response = _tensile_strength(definition, strain)
            state.sig_t = response[0]
            state.tangent_t = response[1]
            trial.tensile_unload = state.sig_t / strain
    elif increment <= 0.0 and strain <= trial.min_strain:
        trial.min_strain = strain
        var response = _compression_strength(definition, strain)
        state.sig_t = response[0]
        state.tangent_t = response[1]

        var ratio = max(strain, definition.p2) / definition.p1
        var unload_ratio = 0.707 * (ratio - 2.0) + 0.834
        if ratio < 2.0:
            unload_ratio = 0.145 * ratio * ratio + 0.13 * ratio
        trial.compressive_offset = unload_ratio * definition.p1
        var span = strain - trial.compressive_offset
        var elastic_span = state.sig_t / definition.p3
        if span > -2.220446049250313e-16:
            trial.compressive_unload = definition.p3
        elif span <= elastic_span:
            trial.compressive_offset = strain - span
            trial.compressive_unload = state.sig_t / span
        else:
            trial.compressive_offset = strain - elastic_span
            trial.compressive_unload = definition.p3
    elif strain < trial.compressive_offset or (
        increment > 0.0 and strain == trial.compressive_offset
    ):
        state.tangent_t = trial.compressive_unload
        state.sig_t = state.tangent_t * (strain - trial.compressive_offset)
    else:
        state.sig_t = 0.0
        state.tangent_t = 0.0
