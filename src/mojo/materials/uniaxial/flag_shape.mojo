from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


def flag_shape_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    comptime epsilon = 2.220446049250313e-16
    if abs(state.eps_t - strain) < epsilon:
        return

    var modulus = definition.p0
    var yield_stress = definition.p1
    var hardening_tangent = definition.p2
    var beta = definition.p3
    var kinematic = hardening_tangent / (1.0 - hardening_tangent / modulus)
    var flag_yield_stress = beta * yield_stress if abs(state.alpha_c) > 0.0 else yield_stress
    var stress = modulus * (strain - state.eps_p_c)
    var relative_stress = stress - state.alpha_c
    var yield_excess = abs(relative_stress) - flag_yield_stress
    var tangent = modulus

    # OpenSees keeps the previous trial plastic strain and back stress on elastic trials.
    if not (yield_excess <= -epsilon * modulus):
        var direction = -1.0 if relative_stress < 0.0 else 1.0
        var increment = yield_excess / (modulus + kinematic)
        stress -= increment * modulus * direction
        var plastic_strain = state.eps_p_c + increment * direction
        tangent = hardening_tangent
        if plastic_strain * state.eps_p_c < 0.0:
            stress = modulus * strain
            yield_excess = abs(stress) - yield_stress
            if yield_excess <= -epsilon * modulus:
                plastic_strain = 0.0
                tangent = modulus
            else:
                direction = Float64(Int(stress > 0.0) - Int(stress < 0.0))
                increment = yield_excess / (modulus + kinematic)
                plastic_strain = increment * direction
                stress -= increment * modulus * direction
        state.eps_p_t = plastic_strain
        state.alpha_t = 0.0
        if abs(plastic_strain / (yield_stress / modulus)) > 1.0e-12:
            direction = Float64(Int(plastic_strain > 0.0) - Int(plastic_strain < 0.0))
            state.alpha_t = direction * (1.0 - beta) * yield_stress + kinematic * plastic_strain

    if beta == 0.0:
        state.eps_p_t = 0.0
        state.alpha_t = 0.0

    state.eps_t = strain
    state.sig_t = stress
    state.tangent_t = tangent
