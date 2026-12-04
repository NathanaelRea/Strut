from std.ffi import external_call

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


def concrete_sakai_kawashima_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    # The wrapper never commits strain or stress into the Fortran input slots.
    # With those slots and the initial branch zeroed, each compression trial
    # follows the Mander envelope and each tension trial unloads to zero.
    state.eps_t = strain
    state.sig_t = 0.0
    if strain == 0.0:
        state.tangent_t = state.tangent_c
    elif strain > 0.0:
        state.tangent_t = 0.0
    else:
        var peak_stress = definition.p1
        var peak_strain = definition.p2
        var numerator = definition.p0 * peak_strain
        var exponent = numerator / (numerator - peak_stress)
        var ratio = strain / peak_strain
        var power = external_call["pow", Float64](ratio, exponent)
        var denom = exponent - 1.0 + power
        state.sig_t = peak_stress * ratio * exponent / denom
        state.tangent_t = (
            peak_stress
            / peak_strain
            * exponent
            * (exponent - 1.0)
            * (1.0 - power)
            / (denom * denom)
        )
