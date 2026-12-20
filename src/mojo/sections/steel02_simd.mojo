"""Steel02 evaluation shared by CPU fibers and the local GPU build."""
from simd_math import pow_below_half_ulp_of_one, simd_pow_nonneg


@always_inline
def _simd_abs_float64[width: Int](x: SIMD[DType.float64, width]) -> SIMD[DType.float64, width]:
    return x.lt(0.0).select(-x, x)


@always_inline
def _steel02_reversal_shift[
    width: Int
](base: SIMD[DType.float64, width], hardening: SIMD[DType.float64, width]) -> SIMD[
    DType.float64, width
]:
    # A finite base raised to 0.8 is finite here. A disabled isotropic
    # hardening term adds signed zero to one, regardless of the base.
    var one = SIMD[DType.float64, width](1.0)
    if all(hardening.eq(0.0) & _simd_abs_float64[width](base).le(Float64.MAX_FINITE)):
        return one
    return one + hardening * simd_pow_nonneg[width](base, SIMD[DType.float64, width](0.8))


@always_inline
def steel02_keeps_branch[
    width: Int
](
    trial_eps: SIMD[DType.float64, width],
    eps_c: SIMD[DType.float64, width],
    kon_c: SIMD[DType.int32, width],
    sigini: SIMD[DType.float64, width],
    sigini_over_e0: SIMD[DType.float64, width],
) -> Bool:
    """True when no lane starts loading, reverses or first becomes unloaded.

    `_steel02_eval_simd_step` then returns epsmin, epsmax, epspl, epss0,
    sigs0, epsr, sigr and kon unchanged, and its strain, stress and tangent
    do not depend on sig_c, tangent_c, epsmin_c or epsmax_c.
    """
    var eps = sigini.ne(0.0).select(trial_eps + sigini_over_e0, trial_eps)
    var deps = eps - eps_c
    var tol = SIMD[DType.float64, width](2.220446049250313e-15)
    var changes = (
        kon_c.eq(0)
        | (kon_c.eq(3) & ~_simd_abs_float64[width](deps).lt(tol))
        | (kon_c.eq(2) & deps.gt(0.0))
        | (kon_c.eq(1) & deps.lt(0.0))
    )
    return all(~changes)


@always_inline
def _steel02_eval_simd_step[
    width: Int
](
    trial_eps: SIMD[DType.float64, width],
    eps_c: SIMD[DType.float64, width],
    sig_c: SIMD[DType.float64, width],
    tangent_c: SIMD[DType.float64, width],
    epsmin_c: SIMD[DType.float64, width],
    epsmax_c: SIMD[DType.float64, width],
    epspl_c: SIMD[DType.float64, width],
    epss0_c: SIMD[DType.float64, width],
    sigs0_c: SIMD[DType.float64, width],
    epsr_c: SIMD[DType.float64, width],
    sigr_c: SIMD[DType.float64, width],
    kon_c: SIMD[DType.int32, width],
    fy: SIMD[DType.float64, width],
    e0: SIMD[DType.float64, width],
    b: SIMD[DType.float64, width],
    r0: SIMD[DType.float64, width],
    cr1: SIMD[DType.float64, width],
    cr2: SIMD[DType.float64, width],
    a1: SIMD[DType.float64, width],
    a3: SIMD[DType.float64, width],
    sigini: SIMD[DType.float64, width],
    esh: SIMD[DType.float64, width],
    epsy: SIMD[DType.float64, width],
    sigini_over_e0: SIMD[DType.float64, width],
    pos_inv_denom: SIMD[DType.float64, width],
    neg_inv_denom: SIMD[DType.float64, width],
) -> Tuple[
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.int32, width],
]:
    var eps = sigini.ne(0.0).select(trial_eps + sigini_over_e0, trial_eps)
    var deps = eps - eps_c

    var epsmin_t = epsmin_c
    var epsmax_t = epsmax_c
    var epspl_t = epspl_c
    var epss0_t = epss0_c
    var sigs0_t = sigs0_c
    var epsr_t = epsr_c
    var sigr_t = sigr_c
    var kon_t = kon_c
    var sig_t = sig_c
    var tangent_t = tangent_c

    var tol = SIMD[DType.float64, width](2.220446049250313e-15)
    var no_change_mask = (kon_c.eq(0) | kon_c.eq(3)) & _simd_abs_float64[width](deps).lt(tol)
    sig_t = no_change_mask.select(sigini, sig_t)
    tangent_t = no_change_mask.select(e0, tangent_t)
    kon_t = no_change_mask.select(SIMD[DType.int32, width](3), kon_t)
    if all(no_change_mask):
        return (
            eps,
            sig_t,
            tangent_t,
            epsmin_t,
            epsmax_t,
            epspl_t,
            epss0_t,
            sigs0_t,
            epsr_t,
            sigr_t,
            kon_t,
        )

    var active_mask = ~no_change_mask
    var initial_mask = active_mask & (kon_c.eq(0) | kon_c.eq(3))
    epsmax_t = initial_mask.select(epsy, epsmax_t)
    epsmin_t = initial_mask.select(-epsy, epsmin_t)

    var initial_neg_mask = initial_mask & deps.lt(0.0)
    var initial_pos_mask = initial_mask & ~deps.lt(0.0)
    kon_t = initial_neg_mask.select(SIMD[DType.int32, width](2), kon_t)
    epss0_t = initial_neg_mask.select(epsmin_t, epss0_t)
    sigs0_t = initial_neg_mask.select(-fy, sigs0_t)
    epspl_t = initial_neg_mask.select(epsmin_t, epspl_t)

    kon_t = initial_pos_mask.select(SIMD[DType.int32, width](1), kon_t)
    epss0_t = initial_pos_mask.select(epsmax_t, epss0_t)
    sigs0_t = initial_pos_mask.select(fy, sigs0_t)
    epspl_t = initial_pos_mask.select(epsmax_t, epspl_t)

    var pos_reversal_mask = active_mask & kon_t.eq(2) & deps.gt(0.0)
    if not all(~pos_reversal_mask):
        var epsmin_after_pos = eps_c.lt(epsmin_t).select(eps_c, epsmin_t)
        var d1_pos = (epsmax_t - epsmin_after_pos) * pos_inv_denom
        var shft_pos = _steel02_reversal_shift[width](d1_pos, a3)
        var epss0_pos = (fy * shft_pos - esh * epsy * shft_pos - sig_c + e0 * eps_c) / (e0 - esh)
        var sigs0_pos = fy * shft_pos + esh * (epss0_pos - epsy * shft_pos)
        kon_t = pos_reversal_mask.select(SIMD[DType.int32, width](1), kon_t)
        epsr_t = pos_reversal_mask.select(eps_c, epsr_t)
        sigr_t = pos_reversal_mask.select(sig_c, sigr_t)
        epsmin_t = pos_reversal_mask.select(epsmin_after_pos, epsmin_t)
        epss0_t = pos_reversal_mask.select(epss0_pos, epss0_t)
        sigs0_t = pos_reversal_mask.select(sigs0_pos, sigs0_t)
        epspl_t = pos_reversal_mask.select(epsmax_t, epspl_t)

    var neg_reversal_mask = active_mask & kon_t.eq(1) & deps.lt(0.0)
    if not all(~neg_reversal_mask):
        var epsmax_after_neg = eps_c.gt(epsmax_t).select(eps_c, epsmax_t)
        var d1_neg = (epsmax_after_neg - epsmin_t) * neg_inv_denom
        var shft_neg = _steel02_reversal_shift[width](d1_neg, a1)
        var epss0_neg = (-fy * shft_neg + esh * epsy * shft_neg - sig_c + e0 * eps_c) / (e0 - esh)
        var sigs0_neg = -fy * shft_neg + esh * (epss0_neg + epsy * shft_neg)
        kon_t = neg_reversal_mask.select(SIMD[DType.int32, width](2), kon_t)
        epsr_t = neg_reversal_mask.select(eps_c, epsr_t)
        sigr_t = neg_reversal_mask.select(sig_c, sigr_t)
        epsmax_t = neg_reversal_mask.select(epsmax_after_neg, epsmax_t)
        epss0_t = neg_reversal_mask.select(epss0_neg, epss0_t)
        sigs0_t = neg_reversal_mask.select(sigs0_neg, sigs0_t)
        epspl_t = neg_reversal_mask.select(epsmin_t, epspl_t)

    var xi = _simd_abs_float64[width]((epspl_t - epss0_t) / epsy)
    var r = r0 * (SIMD[DType.float64, width](1.0) - (cr1 * xi) / (cr2 + xi))
    var epsrat = (eps - epsr_t) / (epss0_t - epsr_t)
    var abs_epsrat = _simd_abs_float64[width](epsrat)
    # 1 + |epsrat|**r is exactly 1 when the power is below half an ulp of one, so skip
    # the power only when that holds in every lane whose result is kept.
    var dum1 = SIMD[DType.float64, width](1.0)
    if not all(pow_below_half_ulp_of_one[width](abs_epsrat, r) | no_change_mask):
        dum1 = SIMD[DType.float64, width](1.0) + simd_pow_nonneg[width](abs_epsrat, r)
    var dum2 = SIMD[DType.float64, width](1.0)
    var inverse_r = dum2 / r
    if not all(dum1.eq(1.0) & _simd_abs_float64[width](inverse_r).le(Float64.MAX_FINITE)):
        dum2 = simd_pow_nonneg[width](dum1, inverse_r)

    var sig_active = b * epsrat + (SIMD[DType.float64, width](1.0) - b) * epsrat / dum2
    sig_active = sig_active * (sigs0_t - sigr_t) + sigr_t
    var tangent_active = b + (SIMD[DType.float64, width](1.0) - b) / (dum1 * dum2)
    tangent_active = tangent_active * (sigs0_t - sigr_t) / (epss0_t - epsr_t)
    sig_t = active_mask.select(sig_active, sig_t)
    tangent_t = active_mask.select(tangent_active, tangent_t)
    return (
        eps,
        sig_t,
        tangent_t,
        epsmin_t,
        epsmax_t,
        epspl_t,
        epss0_t,
        sigs0_t,
        epsr_t,
        sigr_t,
        kon_t,
    )
