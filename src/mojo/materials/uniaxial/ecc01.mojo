from std.ffi import external_call

from materials.uniaxial.core import StressTangent, UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct ECC01History(ImplicitlyCopyable):
    var minimum: Float64
    var maximum: Float64
    var reversal_stress: Float64
    var reversal_strain: Float64
    var branch: Int

    def __init__(out self):
        self = Self(0.0, 0.0, 0.0, 0.0, 0)


def _pow(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


def _envelope(
    definition: UniMaterialDefinition, strain: Float64, exponent: Float64
) -> StressTangent:
    var t0 = definition.p1
    var t1 = definition.p3
    var t2 = definition.p4
    var c0 = definition.p6
    var c1 = definition.p7
    if strain > 0.0:
        if strain < t0:
            var tangent = definition.p0 / t0
            return StressTangent(tangent * strain, tangent)
        if strain < t1:
            var tangent = (definition.p2 - definition.p0) / (t1 - t0)
            return StressTangent(definition.p0 + tangent * (strain - t0), tangent)
        if strain < t2:
            var tangent = -definition.p2 / (t2 - t1)
            return StressTangent(definition.p2 + tangent * (strain - t1), tangent)
    else:
        var peak = definition.p5
        if strain > c0:
            var ratio = strain / c0
            return StressTangent(peak * 5.0 * ratio * (1.0 / (4.0 + _pow(ratio, 5.0))), peak / c0)
        if strain > c1:
            var ratio = (strain - c1) / (c0 - c1)
            return StressTangent(
                peak * _pow(ratio, exponent),
                exponent * peak * _pow(ratio, exponent - 1.0) * (1.0 / (c0 - c1)),
            )
    return StressTangent(0.0, 0.0)


def ecc01_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    ref committed = state.ecc01[0]
    ref trial = state.ecc01[1]
    ref shape = definition.parameters.value()[]
    state.eps_t = strain
    trial.minimum = min(trial.minimum, strain)
    trial.maximum = max(trial.maximum, strain)
    if abs(strain - state.eps_c) < 2.220446049250313e-16:
        return

    var extreme_stress = 0.0
    var residual = 0.0
    var t0 = definition.p1
    var t1 = definition.p3
    var t2 = definition.p4
    var c0 = definition.p6
    var c1 = definition.p7
    if strain > 0.0:
        if trial.maximum <= strain:
            trial.branch = 1 if strain <= t0 else 2 if strain <= t1 else 3 if strain <= t2 else 4
        elif trial.maximum <= t0:
            trial.branch = 1
        elif trial.maximum <= t2:
            var hardening = trial.maximum <= t1
            var unload = 5 if hardening else 6
            var reload = 7 if hardening else 8
            if hardening:
                residual = shape[4] * (trial.maximum - t0)
                extreme_stress = definition.p0 + (definition.p2 - definition.p0) * (
                    trial.maximum - t0
                ) / (t1 - t0)
            else:
                residual = shape[4] * (t1 - t0)
                extreme_stress = definition.p2 * (1.0 - (trial.maximum - t1) / (t2 - t1))
            if strain <= residual:
                trial.branch = 9
            elif strain <= state.eps_c:
                trial.branch = unload
                if committed.branch == unload - 3:
                    trial.reversal_stress = extreme_stress
                    trial.reversal_strain = trial.maximum
                elif committed.branch == reload:
                    trial.reversal_stress = state.sig_c
                    trial.reversal_strain = state.eps_c
            else:
                trial.branch = reload
                if committed.branch == unload:
                    trial.reversal_stress = state.sig_c
                    trial.reversal_strain = state.eps_c
                elif committed.branch == 9 or (hardening and committed.branch <= -1):
                    trial.reversal_stress = 0.0
                    trial.reversal_strain = residual
        else:
            trial.branch = 9 if strain <= t2 else 4
    else:
        if trial.minimum >= strain:
            trial.branch = -1 if strain >= c0 else -2 if strain >= c1 else -3
        elif trial.minimum >= c0:
            trial.branch = -1
        elif trial.minimum >= c1:
            residual = shape[5] * (trial.minimum - c0)
            extreme_stress = definition.p5 * _pow((trial.minimum - c1) / (c0 - c1), shape[3])
            if strain >= residual:
                trial.branch = -6
            elif strain >= state.eps_c:
                trial.branch = -4
                if committed.branch == -2:
                    trial.reversal_stress = extreme_stress
                    trial.reversal_strain = trial.minimum
                elif committed.branch == -5:
                    trial.reversal_stress = state.sig_c
                    trial.reversal_strain = state.eps_c
            else:
                trial.branch = -5
                if committed.branch == -4:
                    trial.reversal_stress = state.sig_c
                    trial.reversal_strain = state.eps_c
                elif committed.branch == -6 or committed.branch >= 1:
                    trial.reversal_stress = 0.0
                    trial.reversal_strain = residual
        else:
            trial.branch = -6 if strain >= c1 else -3

    var branch = trial.branch
    if branch >= -3 and branch <= 4:
        var response = _envelope(definition, strain, shape[3])
        state.sig_t = response.stress
        state.tangent_t = response.tangent
    elif branch == 5 or branch == 6 or branch == -4:
        var exponent = shape[2] if branch < 0 else shape[branch - 5]
        var delta = trial.reversal_strain - residual
        if delta != 0.0:
            var ratio = (strain - residual) / delta
            state.sig_t = trial.reversal_stress * _pow(ratio, exponent)
            state.tangent_t = (
                exponent * trial.reversal_stress * _pow(ratio, exponent - 1.0) * (1.0 / delta)
            )
    elif branch == 7 or branch == 8 or branch == -5:
        var extreme = trial.minimum if branch < 0 else trial.maximum
        var delta = extreme - trial.reversal_strain
        if delta != 0.0:
            var slope = extreme_stress - trial.reversal_stress
            state.sig_t = trial.reversal_stress + slope * (strain - trial.reversal_strain) / delta
            state.tangent_t = slope / delta
    else:
        state.sig_t = 0.0
        state.tangent_t = 0.0
