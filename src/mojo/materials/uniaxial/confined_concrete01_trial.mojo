from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


def confined_concrete01_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    comptime epsilon = 2.220446049250313e-16
    state.min_strain_t = state.min_strain_c
    state.end_strain_t = state.end_strain_c
    state.unload_slope_t = state.unload_slope_c
    state.eps_t = state.eps_c
    state.sig_t = state.sig_c
    state.tangent_t = state.tangent_c
    if abs(strain - state.eps_c) < epsilon:
        return

    state.eps_t = strain
    if strain > 0.0:
        state.sig_t = 0.0
        state.tangent_t = 0.0
        return

    var unloading_stress = (
        state.sig_c + state.unload_slope_c * strain - state.unload_slope_c * state.eps_c
    )
    if strain < state.eps_c:
        if strain <= state.min_strain_c:
            state.min_strain_t = strain
            if strain < definition.p2:
                state.sig_t = 0.0
                state.tangent_t = 0.0
            else:
                ref envelope = definition.parameters.value()[]
                for i in range(2, len(envelope), 2):
                    if strain > envelope[i]:
                        state.tangent_t = (envelope[i + 1] - envelope[i - 1]) / (
                            envelope[i] - envelope[i - 2]
                        )
                        state.sig_t = (strain - envelope[i - 2]) * state.tangent_t + envelope[i - 1]
                        break

            var ratio = max(state.min_strain_t, definition.p2) / definition.p1
            var intercept = 0.707 * (ratio - 2.0) + 0.834
            if ratio < 2.0:
                intercept = 0.145 * ratio * ratio + 0.13 * ratio
            state.end_strain_t = intercept * definition.p1
            var distance = state.min_strain_t - state.end_strain_t
            var elastic_distance = state.sig_t / definition.p0
            if distance > -epsilon:
                state.unload_slope_t = definition.p0
            elif distance <= elastic_distance:
                state.end_strain_t = state.min_strain_t - distance
                state.unload_slope_t = state.sig_t / distance
            else:
                state.end_strain_t = state.min_strain_t - elastic_distance
                state.unload_slope_t = definition.p0
        elif strain <= state.end_strain_t:
            state.tangent_t = state.unload_slope_t
            state.sig_t = state.tangent_t * (strain - state.end_strain_t)
        else:
            state.sig_t = 0.0
            state.tangent_t = 0.0
        if unloading_stress > state.sig_t:
            state.sig_t = unloading_stress
            state.tangent_t = state.unload_slope_t
    elif unloading_stress <= 0.0:
        state.sig_t = unloading_stress
        state.tangent_t = state.unload_slope_t
    else:
        state.sig_t = 0.0
        state.tangent_t = 0.0
