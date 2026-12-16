"""Concrete01 and Concrete02 evaluation shared by CPU fibers and the GPU."""

from .steel02_simd import _simd_abs_float64


@always_inline
def _concrete01_eval_simd_step[
    width: Int
](
    eps: SIMD[DType.float64, width],
    eps_c: SIMD[DType.float64, width],
    sig_c: SIMD[DType.float64, width],
    tangent_c: SIMD[DType.float64, width],
    min_strain_c: SIMD[DType.float64, width],
    end_strain_c: SIMD[DType.float64, width],
    unload_slope_c: SIMD[DType.float64, width],
    fpc: SIMD[DType.float64, width],
    epsc0: SIMD[DType.float64, width],
    fpcu: SIMD[DType.float64, width],
    epscu: SIMD[DType.float64, width],
    ec0: SIMD[DType.float64, width],
    softening_tangent: SIMD[DType.float64, width],
) -> Tuple[
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
]:
    var zero = SIMD[DType.float64, width](0.0)
    var d_strain = eps - eps_c
    var sig_t = sig_c
    var tangent_t = tangent_c
    var min_strain_t = min_strain_c
    var end_strain_t = end_strain_c
    var unload_slope_t = unload_slope_c

    var done_mask = _simd_abs_float64[width](d_strain).lt(2.220446049250313e-16)
    if all(done_mask):
        return (sig_t, tangent_t, min_strain_t, end_strain_t, unload_slope_t)

    var tens_mask = (~done_mask) & eps.gt(0.0)
    sig_t = tens_mask.select(zero, sig_t)
    tangent_t = tens_mask.select(zero, tangent_t)
    done_mask = done_mask | tens_mask
    if all(done_mask):
        return (sig_t, tangent_t, min_strain_t, end_strain_t, unload_slope_t)

    var rem_mask = ~done_mask
    var temp_stress = sig_c + unload_slope_c * eps - unload_slope_c * eps_c
    var load_mask = rem_mask & eps.le(eps_c)
    if not all(~load_mask):
        var new_min_mask = load_mask & eps.le(min_strain_c)
        var reload_sig = zero
        var reload_tan = zero
        if not all(~new_min_mask):
            var eta_env = eps / epsc0
            var par_sig = fpc * (SIMD[DType.float64, width](2.0) * eta_env - eta_env * eta_env)
            var par_tan = ec0 * (SIMD[DType.float64, width](1.0) - eta_env)
            var lin_sig = fpc + softening_tangent * (eps - epsc0)
            var above_c0 = eps.gt(epsc0)
            var above_cu = eps.gt(epscu)
            var env_sig = above_c0.select(par_sig, above_cu.select(lin_sig, fpcu))
            var env_tan = above_c0.select(par_tan, above_cu.select(softening_tangent, zero))

            var temp_strain = eps.lt(epscu).select(epscu, eps)
            var eta = temp_strain / epsc0
            var ratio_lin = SIMD[DType.float64, width](0.707) * (
                eta - SIMD[DType.float64, width](2.0)
            ) + SIMD[DType.float64, width](0.834)
            var ratio_quad = (
                SIMD[DType.float64, width](0.145) * eta * eta
                + SIMD[DType.float64, width](0.13) * eta
            )
            var ratio = eta.lt(2.0).select(ratio_quad, ratio_lin)
            var end_s = ratio * epsc0
            var temp1 = eps - end_s
            var temp2 = env_sig / ec0
            var t1_gt_tol = temp1.gt(-1.0e-14)
            var t1_le_t2 = temp1.le(temp2)
            var safe_temp1 = (t1_le_t2 & ~t1_gt_tol).select(temp1, SIMD[DType.float64, width](-1.0))
            var new_end_s = t1_gt_tol.select(
                end_s,
                t1_le_t2.select(eps - temp1, eps - temp2),
            )
            var new_slope = t1_gt_tol.select(
                ec0,
                t1_le_t2.select(env_sig / safe_temp1, ec0),
            )
            min_strain_t = new_min_mask.select(eps, min_strain_t)
            end_strain_t = new_min_mask.select(new_end_s, end_strain_t)
            unload_slope_t = new_min_mask.select(new_slope, unload_slope_t)
            reload_sig = new_min_mask.select(env_sig, reload_sig)
            reload_tan = new_min_mask.select(env_tan, reload_tan)

        var mid_mask = load_mask & (~new_min_mask) & eps.le(end_strain_c)
        reload_sig = mid_mask.select(unload_slope_c * (eps - end_strain_c), reload_sig)
        reload_tan = mid_mask.select(unload_slope_c, reload_tan)

        var use_temp = temp_stress.gt(reload_sig)
        var final_load_sig = use_temp.select(temp_stress, reload_sig)
        var final_load_tan = use_temp.select(unload_slope_t, reload_tan)
        sig_t = load_mask.select(final_load_sig, sig_t)
        tangent_t = load_mask.select(final_load_tan, tangent_t)

    var unload_mask = rem_mask & (~load_mask)
    if not all(~unload_mask):
        var neg_temp = temp_stress.le(0.0)
        sig_t = unload_mask.select(neg_temp.select(temp_stress, zero), sig_t)
        tangent_t = unload_mask.select(neg_temp.select(unload_slope_c, zero), tangent_t)

    return (sig_t, tangent_t, min_strain_t, end_strain_t, unload_slope_t)


@always_inline
def _concrete02_compr_envlp_simd[
    width: Int
](
    fc: SIMD[DType.float64, width],
    epsc0: SIMD[DType.float64, width],
    fcu: SIMD[DType.float64, width],
    epscu: SIMD[DType.float64, width],
    strain: SIMD[DType.float64, width],
) -> Tuple[SIMD[DType.float64, width], SIMD[DType.float64, width]]:
    var ec0 = (SIMD[DType.float64, width](2.0) * fc) / epsc0
    return _concrete02_compr_envlp_precomputed_ec0_simd[width](fc, epsc0, fcu, epscu, ec0, strain)


@always_inline
def _concrete02_compr_envlp_precomputed_ec0_simd[
    width: Int
](
    fc: SIMD[DType.float64, width],
    epsc0: SIMD[DType.float64, width],
    fcu: SIMD[DType.float64, width],
    epscu: SIMD[DType.float64, width],
    ec0: SIMD[DType.float64, width],
    strain: SIMD[DType.float64, width],
) -> Tuple[SIMD[DType.float64, width], SIMD[DType.float64, width]]:
    var rat = strain / epsc0
    var sig = fc * rat * (SIMD[DType.float64, width](2.0) - rat)
    var tangent = ec0 * (SIMD[DType.float64, width](1.0) - rat)

    # A group still on the ascending branch needs neither the softening
    # slope nor the residual-stress blend. Keep the crush check independent
    # for materials whose limiting strains are supplied out of order.
    var peak_mask = strain.ge(epsc0)
    var crush_mask = strain.le(epscu)
    if all(peak_mask & ~crush_mask):
        return (sig, tangent)
    var softening_sig = (fcu - fc) * (strain - epsc0) / (epscu - epsc0) + fc
    var softening_tangent = (fcu - fc) / (epscu - epsc0)
    sig = peak_mask.select(sig, softening_sig)
    tangent = peak_mask.select(tangent, softening_tangent)

    sig = crush_mask.select(fcu, sig)
    tangent = crush_mask.select(SIMD[DType.float64, width](1.0e-10), tangent)
    return (sig, tangent)


@always_inline
def _concrete02_tens_envlp_simd[
    width: Int
](
    fc: SIMD[DType.float64, width],
    epsc0: SIMD[DType.float64, width],
    ft: SIMD[DType.float64, width],
    ets: SIMD[DType.float64, width],
    strain: SIMD[DType.float64, width],
) -> Tuple[SIMD[DType.float64, width], SIMD[DType.float64, width]]:
    var ec0 = (SIMD[DType.float64, width](2.0) * fc) / epsc0
    var eps0 = ft / ec0
    var epsu = ft * (SIMD[DType.float64, width](1.0) / ets + SIMD[DType.float64, width](1.0) / ec0)
    return _concrete02_tens_envlp_precomputed_simd[width](ft, ets, ec0, eps0, epsu, strain)


@always_inline
def _concrete02_tens_envlp_precomputed_simd[
    width: Int
](
    ft: SIMD[DType.float64, width],
    ets: SIMD[DType.float64, width],
    ec0: SIMD[DType.float64, width],
    eps0: SIMD[DType.float64, width],
    epsu: SIMD[DType.float64, width],
    strain: SIMD[DType.float64, width],
) -> Tuple[SIMD[DType.float64, width], SIMD[DType.float64, width]]:
    var sig = strain * ec0
    var tangent = ec0

    var softening_mask = strain.gt(eps0)
    var softening_sig = ft - ets * (strain - eps0)
    sig = softening_mask.select(softening_sig, sig)
    tangent = softening_mask.select(-ets, tangent)

    # Match the scalar branch when ft and Ets are both zero. The computed
    # cutoff is NaN and the strain <= epsu test selects the residual tangent.
    var zero_mask = softening_mask & ~strain.le(epsu)
    sig = zero_mask.select(SIMD[DType.float64, width](0.0), sig)
    tangent = zero_mask.select(SIMD[DType.float64, width](1.0e-10), tangent)
    return (sig, tangent)


@always_inline
def _concrete02_eval_simd_step[
    width: Int
](
    strain: SIMD[DType.float64, width],
    eps_c: SIMD[DType.float64, width],
    sig_c: SIMD[DType.float64, width],
    previous_stress: SIMD[DType.float64, width],
    previous_tangent: SIMD[DType.float64, width],
    ecmin_c: SIMD[DType.float64, width],
    dept_c: SIMD[DType.float64, width],
    fc: SIMD[DType.float64, width],
    epsc0: SIMD[DType.float64, width],
    fcu: SIMD[DType.float64, width],
    epscu: SIMD[DType.float64, width],
    ft: SIMD[DType.float64, width],
    ets: SIMD[DType.float64, width],
    ec0: SIMD[DType.float64, width],
    eps0_tension: SIMD[DType.float64, width],
    epsu_tension: SIMD[DType.float64, width],
    epsr: SIMD[DType.float64, width],
    sigmr: SIMD[DType.float64, width],
) -> Tuple[
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
]:
    var deps = strain - eps_c
    var tol = SIMD[DType.float64, width](2.220446049250313e-16)
    var sig_t = previous_stress
    var tangent_t = previous_tangent
    var ecmin_t = ecmin_c
    var dept_t = dept_c

    var done_mask = _simd_abs_float64[width](deps).lt(tol)
    if all(done_mask):
        return (sig_t, tangent_t, ecmin_t, dept_t)

    var compression_mask = strain.lt(ecmin_t) & ~done_mask
    if not all(~compression_mask):
        var compr_env = _concrete02_compr_envlp_precomputed_ec0_simd[width](
            fc, epsc0, fcu, epscu, ec0, strain
        )
        if all(compression_mask):
            return (compr_env[0], compr_env[1], strain, dept_c)
        sig_t = compression_mask.select(compr_env[0], sig_t)
        tangent_t = compression_mask.select(compr_env[1], tangent_t)
        ecmin_t = compression_mask.select(strain, ecmin_t)
    done_mask = done_mask | compression_mask
    if all(done_mask):
        return (sig_t, tangent_t, ecmin_t, dept_t)

    var remaining_mask = ~done_mask
    var half = SIMD[DType.float64, width](0.5)
    var sigmm_env = _concrete02_compr_envlp_precomputed_ec0_simd[width](
        fc, epsc0, fcu, epscu, ec0, ecmin_t
    )
    var sigmm = sigmm_env[0]
    var er = (sigmm - sigmr) / (ecmin_t - epsr)
    var ept = ecmin_t - sigmm / er

    var reload_mask = remaining_mask & strain.le(ept)
    if not all(~reload_mask):
        var sig_trial = sig_c + ec0 * deps
        var tangent_trial = ec0
        var sigmin = sigmm + er * (strain - ecmin_t)
        var sigmax = half * er * (strain - ept)
        # Clamp to sigmin first and test sigmax on the clamped stress, in the same
        # order as the scalar path and OpenSees Concrete02::setTrialStrain.
        var reload_low_mask = reload_mask & sig_trial.le(sigmin)
        sig_trial = reload_low_mask.select(sigmin, sig_trial)
        tangent_trial = reload_low_mask.select(er, tangent_trial)
        var reload_high_mask = reload_mask & sig_trial.ge(sigmax)
        sig_trial = reload_high_mask.select(sigmax, sig_trial)
        tangent_trial = reload_high_mask.select(half * er, tangent_trial)
        if all(reload_mask):
            return (sig_trial, tangent_trial, ecmin_c, dept_c)
        sig_t = reload_mask.select(sig_trial, sig_t)
        tangent_t = reload_mask.select(tangent_trial, tangent_t)
    done_mask = done_mask | reload_mask
    if all(done_mask):
        return (sig_t, tangent_t, ecmin_t, dept_t)

    var tension_mask = ~done_mask
    var epn = ept + dept_t
    var pre_tension_mask = tension_mask & strain.le(epn)
    if not all(~pre_tension_mask):
        var sicn_env = _concrete02_tens_envlp_precomputed_simd[width](
            ft, ets, ec0, eps0_tension, epsu_tension, dept_t
        )
        var dept_nonzero_mask = dept_t.ne(0.0)
        var e = dept_nonzero_mask.select(sicn_env[0] / dept_t, ec0)
        var sig_pre_tension = e * (strain - ept)
        sig_t = pre_tension_mask.select(sig_pre_tension, sig_t)
        tangent_t = pre_tension_mask.select(e, tangent_t)
    var tension_env_mask = tension_mask & ~pre_tension_mask
    if not all(~tension_env_mask):
        var tens_env = _concrete02_tens_envlp_precomputed_simd[width](
            ft, ets, ec0, eps0_tension, epsu_tension, strain - ept
        )
        sig_t = tension_env_mask.select(tens_env[0], sig_t)
        tangent_t = tension_env_mask.select(tens_env[1], tangent_t)
        dept_t = tension_env_mask.select(strain - ept, dept_t)
    return (sig_t, tangent_t, ecmin_t, dept_t)
