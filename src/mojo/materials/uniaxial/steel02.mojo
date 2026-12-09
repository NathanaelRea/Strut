from std.ffi import external_call
from materials.uniaxial.core import _abs, UniMaterialDefinition, UniMaterialPointState
from simd_math import pow_below_half_ulp_of_one, pow_nonneg


def _steel02_set_trial(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, trial_eps: Float64
):
    steel02_set_trial_at_yield(mat_def, state, trial_eps, mat_def.p0)


def _steel02_power[reference_pow: Bool](base: Float64, exponent: Float64) -> Float64:
    comptime if reference_pow:
        return external_call["pow", Float64](base, exponent)
    else:
        return pow_nonneg(base, exponent)


@fieldwise_init
struct Steel02History(ImplicitlyCopyable, Movable):
    """Steel02's reversal history: one committed or trial copy."""

    var epsmin: Float64
    var epsmax: Float64
    var epspl: Float64
    var epss0: Float64
    var sigs0: Float64
    var epsr: Float64
    var sigr: Float64
    var kon: Int


@fieldwise_init
struct Steel02Trial(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64
    var tangent: Float64
    var history: Steel02History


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
    var trial = steel02_trial_response[reference_pow, cast_fuse](
        mat_def,
        trial_eps,
        Fy,
        modulus,
        allow_reversal,
        state.eps_c,
        state.sig_c,
        state.sig_t,
        Steel02History(
            state.s2_epsmin_c,
            state.s2_epsmax_c,
            state.s2_epspl_c,
            state.s2_epss0_c,
            state.s2_sigs0_c,
            state.s2_epsr_c,
            state.s2_sigr_c,
            state.s2_kon_c,
        ),
    )
    state.eps_t = trial.strain
    state.sig_t = trial.stress
    state.tangent_t = trial.tangent
    state.eps_p_t = state.eps_p_c
    state.alpha_t = state.alpha_c
    state.s2_epsmin_t = trial.history.epsmin
    state.s2_epsmax_t = trial.history.epsmax
    state.s2_epspl_t = trial.history.epspl
    state.s2_epss0_t = trial.history.epss0
    state.s2_sigs0_t = trial.history.sigs0
    state.s2_epsr_t = trial.history.epsr
    state.s2_sigr_t = trial.history.sigr
    state.s2_kon_t = trial.history.kon


@always_inline
def steel02_trial_response[
    reference_pow: Bool = False, cast_fuse: Bool = False
](
    mat_def: UniMaterialDefinition,
    trial_eps: Float64,
    Fy: Float64,
    modulus: Optional[Float64],
    allow_reversal: Bool,
    committed_strain: Float64,
    committed_stress: Float64,
    previous_stress: Float64,
    committed: Steel02History,
) -> Steel02Trial:
    """Steel02's trial response from its committed state and last trial stress."""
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
    var deps = eps - committed_strain

    var epsmax = committed.epsmax
    var epsmin = committed.epsmin
    var epspl = committed.epspl
    var epss0 = committed.epss0
    var sigs0 = committed.sigs0
    var epsr = committed.epsr
    var sigr = committed.sigr
    var kon = committed.kon

    if kon == 0 or kon == 3:
        if _abs(deps) < 2.220446049250313e-15:
            return Steel02Trial(
                eps,
                sigini,
                E0,
                Steel02History(
                    epsmin, epsmax, epspl, epss0, sigs0, epsr, sigr, 0 if cast_fuse else 3
                ),
            )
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
        epsr = committed_strain
        sigr = committed_stress
        comptime if cast_fuse:
            if _same_cast_quadrant(eps, previous_stress):
                sigr *= external_call["cos", Float64](2.0 * epsr / mat_def.p10)
        if committed_strain < epsmin:
            epsmin = committed_strain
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
        epsr = committed_strain
        sigr = committed_stress
        comptime if cast_fuse:
            if _same_cast_quadrant(eps, previous_stress):
                sigr *= external_call["cos", Float64](2.0 * epsr / mat_def.p10)
        if committed_strain > epsmax:
            epsmax = committed_strain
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
    var abs_epsrat = _abs(epsrat)
    # When |epsrat|**R is below half an ulp of one, 1 + |epsrat|**R rounds to exactly 1
    # and pow(1, 1/R) is 1, so both powers can be skipped with identical bits.
    var dum1 = 1.0
    var dum2 = 1.0
    if not pow_below_half_ulp_of_one[1](abs_epsrat, R)[0]:
        dum1 = 1.0 + _steel02_power[reference_pow](abs_epsrat, R)
        dum2 = _steel02_power[reference_pow](dum1, 1.0 / R)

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
    return Steel02Trial(
        eps, sig, e, Steel02History(epsmin, epsmax, epspl, epss0, sigs0, epsr, sigr, kon)
    )


def _same_cast_quadrant(strain: Float64, stress: Float64) -> Bool:
    return (strain > 0.0 and stress > 0.0) or (strain < 0.0 and stress < 0.0)
