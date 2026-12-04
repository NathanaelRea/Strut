from materials.uniaxial.concrete01 import _concrete01_envelope, _concrete01_unload
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct SITCBranch(ImplicitlyCopyable, Movable):
    var slope: Float64
    var mode: Int


def _open_crack(mut state: UniMaterialPointState):
    state.sitc[1].mode = 5
    state.sig_t = 0.0
    state.tangent_t = 0.0


def _continue_branch(
    mut state: UniMaterialPointState, tangent: Float64, stress: Float64, mode: Int
):
    state.tangent_t = tangent
    state.sig_t = stress
    state.sitc[1].mode = mode


def concrete01_sitc_set_trial[
    combined: Bool = False
](definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64):
    comptime epsilon = 2.220446049250313e-16
    state.eps_t = strain
    state.min_strain_t = state.min_strain_c
    state.unload_slope_t = state.unload_slope_c
    state.sitc[1] = state.sitc[0]
    var increment = strain - state.eps_c
    if abs(increment) < epsilon:
        return
    var end_sitc = definition.p4
    var mode = state.sitc[0].mode
    var sitc_slope = state.sitc[0].slope
    var unload_slope = state.unload_slope_t

    comptime if combined:
        if strain >= end_sitc:
            _open_crack(state)
            return

    if strain < 0.0 and strain <= state.min_strain_c:
        state.min_strain_t = strain
        var response = _concrete01_envelope(
            definition.p0, definition.p1, definition.p2, definition.p3, strain
        )
        var unload = _concrete01_unload(
            definition.p0, definition.p1, definition.p3, strain, response.stress, epsilon
        )
        state.end_strain_t = unload.end_strain
        state.unload_slope_t = unload.unload_slope
        state.sitc[1].slope = response.stress / (strain - end_sitc)
        _continue_branch(state, response.tangent, response.stress, 1)
        return

    if strain >= end_sitc:
        _open_crack(state)
        return
    comptime if not combined:
        if strain >= 0.0:
            _open_crack(state)
            return

    if mode == 3:
        _continue_branch(state, sitc_slope, state.sig_c + sitc_slope * increment, 3)
    elif mode == 1 or mode == 2:
        if increment > 0.0 and (strain >= state.end_strain_t or strain >= 0.0):
            _open_crack(state)
        elif strain < 0.0:
            _continue_branch(state, unload_slope, state.sig_c + unload_slope * increment, 2)
    elif mode == 5:
        if increment <= 0.0 and state.eps_c >= end_sitc:
            _continue_branch(state, sitc_slope, sitc_slope * (strain - end_sitc), 3)
        elif increment <= 0.0 and strain < 0.0 and strain <= state.end_strain_t:
            _continue_branch(state, unload_slope, unload_slope * (strain - state.end_strain_t), 2)
        else:
            _open_crack(state)
    elif mode == 0 and strain >= 0.0 and increment > 0.0:
        _open_crack(state)
