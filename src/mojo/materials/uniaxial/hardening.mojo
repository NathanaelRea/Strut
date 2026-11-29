from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


def hardening_set_trial(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    comptime epsilon = 2.220446049250313e-16
    if abs(state.eps_t - strain) < epsilon:
        return

    var modulus = mat_def.p0
    var yield_stress = mat_def.p1
    var isotropic = mat_def.p2
    var kinematic = mat_def.p3
    state.eps_t = strain
    state.sig_t = modulus * (strain - state.eps_p_c)
    var relative_stress = state.sig_t - kinematic * state.eps_p_c
    # Alpha stores the accumulated plastic strain for Hardening.
    var yield_excess = abs(relative_stress) - (yield_stress + isotropic * state.alpha_c)
    if yield_excess <= -epsilon * modulus:
        state.tangent_t = modulus
        return

    # OpenSees HardeningMaterial accepts eta but does not use it in the return mapping.
    var increment = yield_excess / (modulus + isotropic + kinematic)
    var direction = -1.0 if relative_stress < 0.0 else 1.0
    state.sig_t -= increment * modulus * direction
    state.eps_p_t = state.eps_p_c + increment * direction
    state.alpha_t = state.alpha_c + increment
    state.tangent_t = modulus * (kinematic + isotropic) / (modulus + kinematic + isotropic)
