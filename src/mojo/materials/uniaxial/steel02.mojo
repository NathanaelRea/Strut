from std.ffi import external_call
from materials.uniaxial.core import _abs, UniMaterialDefinition, UniMaterialPointState
from simd_math import pow_nonneg


def _steel02_set_trial(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, trial_eps: Float64
):
    steel02_set_trial_at_yield(mat_def, state, trial_eps, mat_def.p0)


def _steel02_power[reference_pow: Bool](base: Float64, exponent: Float64) -> Float64:
    comptime if reference_pow:
        return external_call["pow", Float64](base, exponent)
    else:
        return pow_nonneg(base, exponent)


def steel02_set_trial_at_yield[
    reference_pow: Bool = False, cast_fuse: Bool = False
](
    mat_def: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    trial_eps: Float64,
    Fy: Float64,
    modulus: Optional[Float64] = None,
    allow_reversal: Bool = True,
):
    var E0 = modulus.value() if modulus else mat_def.p1
    var b = mat_def.p2
    var R0 = mat_def.p3
    var cR1 = mat_def.p4
    var cR2 = mat_def.p5
    var a1 = mat_def.p6
    var a2 = mat_def.p7
    var a3 = mat_def.p8
    var a4 = mat_def.p9
    var sigini = 0.0 if cast_fuse else mat_def.p10

    var Esh = b * E0
    var epsy = Fy / E0

    var eps = trial_eps
    if sigini != 0.0:
        var epsini = sigini / E0
        eps = trial_eps + epsini
    state.eps_t = eps

    var deps = eps - state.eps_c

    var epsmax = state.s2_epsmax_c
    var epsmin = state.s2_epsmin_c
    var epspl = state.s2_epspl_c
    var epss0 = state.s2_epss0_c
    var sigs0 = state.s2_sigs0_c
    var epsr = state.s2_epsr_c
    var sigr = state.s2_sigr_c
    var kon = state.s2_kon_c

    if kon == 0 or kon == 3:
        if _abs(deps) < 2.220446049250313e-15:
            state.tangent_t = E0
            state.sig_t = sigini
            state.s2_kon_t = 0 if cast_fuse else 3
            state.s2_epsmin_t = epsmin
            state.s2_epsmax_t = epsmax
            state.s2_epspl_t = epspl
            state.s2_epss0_t = epss0
            state.s2_sigs0_t = sigs0
            state.s2_epsr_t = epsr
            state.s2_sigr_t = sigr
            state.eps_p_t = state.eps_p_c
            state.alpha_t = state.alpha_c
            return
        else:
            epsmax = epsy
            epsmin = -epsy
            if deps < 0.0:
                kon = 2
                epss0 = epsmin
                sigs0 = -Fy
                epspl = epsmin
            else:
                kon = 1
                epss0 = epsmax
                sigs0 = Fy
                epspl = epsmax

    if allow_reversal and kon == 2 and deps > 0.0:
        kon = 1
        var prior_ratio = (eps - epsr) / (epss0 - epsr) if cast_fuse else 0.0
        epsr = state.eps_c
        sigr = state.sig_c
        comptime if cast_fuse:
            if _same_cast_quadrant(eps, state.sig_t):
                sigr *= external_call["cos", Float64](2.0 * epsr / mat_def.p10)
        if state.eps_c < epsmin:
            epsmin = state.eps_c
        var d1 = (epsmax - epsmin) / (2.0 * (a4 * epsy))
        comptime if cast_fuse:
            # The positive reversal bound is local to this trial.
            var positive_bound = epsmax if abs(prior_ratio) > 1.0 else epsy
            d1 = (positive_bound - epsmin) / (2.0 * (a2 * epsy))
        var shft = 1.0 + a3 * _steel02_power[reference_pow](d1, 0.8)
        epss0 = (Fy * shft - Esh * epsy * shft - sigr + E0 * epsr) / (E0 - Esh)
        sigs0 = Fy * shft + Esh * (epss0 - epsy * shft)
        epspl = epsmax
    elif allow_reversal and kon == 1 and deps < 0.0:
        kon = 2
        epsr = state.eps_c
        sigr = state.sig_c
        comptime if cast_fuse:
            if _same_cast_quadrant(eps, state.sig_t):
                sigr *= external_call["cos", Float64](2.0 * epsr / mat_def.p10)
        if state.eps_c > epsmax:
            epsmax = state.eps_c
        var d1 = (epsmax - epsmin) / (2.0 * (a2 * epsy))
        comptime if cast_fuse:
            # The source's negative bound remains at its original value.
            d1 = (epsmax + epsy) / (2.0 * (a2 * epsy))
        var shft = 1.0 + a1 * _steel02_power[reference_pow](d1, 0.8)
        epss0 = (-Fy * shft + Esh * epsy * shft - sigr + E0 * epsr) / (E0 - Esh)
        sigs0 = -Fy * shft + Esh * (epss0 + epsy * shft)
        epspl = epsmin

    var xi = _abs((epspl - epss0) / epsy)
    var R = R0 * (1.0 - (cR1 * xi) / (cR2 + xi))
    var epsrat = (eps - epsr) / (epss0 - epsr)
    var dum1 = 1.0 + _steel02_power[reference_pow](_abs(epsrat), R)
    var dum2 = _steel02_power[reference_pow](dum1, 1.0 / R)

    var sig = b * epsrat + (1.0 - b) * epsrat / dum2
    sig = sig * (sigs0 - sigr) + sigr

    var e = b + (1.0 - b) / (dum1 * dum2)
    e = e * (sigs0 - sigr) / (epss0 - epsr)

    comptime if cast_fuse:
        if _same_cast_quadrant(eps, sig):
            var delta = eps - epsr
            var span = epsr - epss0
            var ratio = abs(delta) / abs(span)
            var power = 1.0 + _steel02_power[True](ratio, R)
            var denominator = _steel02_power[True](power, 1.0 / R)
            var angle = (2.0 * eps) / mat_def.p10
            var sine = external_call["sin", Float64](angle)
            var cosine = external_call["cos", Float64](angle)
            var direction = -1.0 if delta < 0.0 else 1.0
            var derivative = (sigr - sigs0) * (
                b / span
                - (b - 1.0) / (span * denominator)
                + direction
                * delta
                * _steel02_power[True](ratio, R - 1.0)
                * (b - 1.0)
                / (abs(span) * span * _steel02_power[True](power, 1.0 / R + 1.0))
            )
            var force = sigr + (b * delta / span - delta * (b - 1.0) / (span * denominator)) * (
                sigr - sigs0
            )
            e = derivative / cosine + 2.0 * sine * force / (
                mat_def.p10 * _steel02_power[True](cosine, 2.0)
            )
            sig /= cosine
    state.sig_t = sig
    state.tangent_t = e
    state.eps_p_t = state.eps_p_c
    state.alpha_t = state.alpha_c

    state.s2_epsmin_t = epsmin
    state.s2_epsmax_t = epsmax
    state.s2_epspl_t = epspl
    state.s2_epss0_t = epss0
    state.s2_sigs0_t = sigs0
    state.s2_epsr_t = epsr
    state.s2_sigr_t = sigr
    state.s2_kon_t = kon


def _same_cast_quadrant(strain: Float64, stress: Float64) -> Bool:
    return (strain > 0.0 and stress > 0.0) or (strain < 0.0 and stress < 0.0)
