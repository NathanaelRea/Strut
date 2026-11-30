from std.collections import Array, List
from materials.fsam import PanelVector
from std.os import abort
from std.math import pow

from materials.uniaxial.concrete01 import _concrete01_reload
from materials.uniaxial.concrete02 import _concrete02_set_trial
from materials.uniaxial.core import (
    _abs,
    _sign,
    ParallelComponent,
    SeriesComponentHistory,
    UniMaterialDef,
    UniMaterialDefinition,
    UniMaterialLeafState,
    UniMaterialParams,
    UniMaterialPointState,
    UniMaterialState,
)
from materials.uniaxial.concrete04 import concrete04_set_trial
from materials.uniaxial.concrete06 import concrete06_set_trial
from materials.uniaxial.bouc_wen import bouc_wen_set_trial
from materials.uniaxial.self_centering import self_centering_set_trial
from materials.uniaxial.ent import ent_set_trial
from materials.uniaxial.multilinear import elastic_multilinear_response
from materials.uniaxial.elastic_pp import elastic_pp_set_trial
from materials.uniaxial.elastic_bilin import elastic_bilin_set_trial
from materials.uniaxial.hardening import hardening_set_trial
from materials.uniaxial.sand_cpt import sand_cpt_response, SAND_CPT_STRAIN_TOLERANCE
from materials.uniaxial.py_simple3 import py_simple3_response
from materials.uniaxial.py_simple1 import py_simple1_set_trial
from materials.uniaxial.qz_simple1 import qz_simple1_set_trial
from materials.uniaxial.hysteretic import hysteretic_asym_set_trial, hysteretic_smooth_set_trial
from materials.uniaxial.concrete_cm import ConcreteCMTrial
from materials.uniaxial.mod_imk_pinching import ModIMKPinchingParameters
from materials.uniaxial.steel_brb import SteelBRBBranch
from materials.uniaxial.steel_mpf import SteelMPFPoint
from materials.uniaxial.additional_dampers import (
    bilinear_oil_damper_set_trial,
    coulomb_damper_set_trial,
    hertzdamp_set_trial,
    maxwell_set_trial,
)
from materials.uniaxial.confined_concrete01_trial import confined_concrete01_set_trial
from materials.uniaxial.steel02 import _steel02_set_trial, steel02_set_trial_at_yield
from materials.uniaxial.steel01_thermal import steel01_thermal_set_trial
from materials.uniaxial.tz_simple1 import tz_simple1_set_trial
from materials.uniaxial.viscous_damper import _viscous_damper_set_trial
from tag_types import UniMaterialTypeTag


def uniaxial_set_trial_strain_elastic(
    mat_def: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    eps: Float64,
    strain_rate: Float64 = 0.0,
):
    if eps == state.eps_t and mat_def.p1 == 0.0:
        return
    state.eps_t = eps
    var E = mat_def.p2 if eps < 0.0 and mat_def.p3 != 0.0 else mat_def.p0
    state.sig_t = E * eps + mat_def.p1 * strain_rate
    state.tangent_t = E
    state.eps_p_t = state.eps_p_c
    state.alpha_t = state.alpha_c
    return


def uniaxial_set_trial_strain_steel01(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    if mat_def.steel01_isotropic():
        _steel01_isotropic_trial(mat_def, state, eps)
        return
    if abs(eps - state.eps_c) <= 2.220446049250313e-16:
        state.eps_t = state.eps_c
        state.sig_t = state.sig_c
        state.tangent_t = state.tangent_c
        state.eps_p_t = state.eps_p_c
        state.alpha_t = state.alpha_c
        return
    state.eps_t = eps
    var Fy = mat_def.p0
    var E0 = mat_def.p1
    var b = mat_def.p2
    if b >= 1.0:
        abort("Steel01 b must be < 1")
    var H = (b * E0) / (1.0 - b)
    var eps_p = state.eps_p_c
    var alpha = state.alpha_c
    var sigma_trial = E0 * (eps - eps_p)
    var xi = sigma_trial - alpha
    var f = _abs(xi) - Fy
    if f <= 0.0:
        state.sig_t = sigma_trial
        state.tangent_t = E0
        state.eps_p_t = eps_p
        state.alpha_t = alpha
        return
    var dg = f / (E0 + H)
    var sgn = _sign(xi)
    state.eps_p_t = eps_p + dg * sgn
    state.alpha_t = alpha + H * dg * sgn
    state.sig_t = sigma_trial - E0 * dg * sgn
    state.tangent_t = (E0 * H) / (E0 + H)
    return


def _steel01_isotropic_trial(
    mat: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    # Reuse the cyclic steel history slots for the two reversal extrema,
    # two envelope shifts (stored as deltas from 1), and loading direction.
    state.s2_epsmin_t = state.s2_epsmin_c
    state.s2_epsmax_t = state.s2_epsmax_c
    state.s2_sigs0_t = state.s2_sigs0_c
    state.s2_sigr_t = state.s2_sigr_c
    state.s2_kon_t = state.s2_kon_c
    var increment = eps - state.eps_c
    if abs(increment) <= 2.220446049250313e-16:
        state.eps_t = state.eps_c
        state.sig_t = state.sig_c
        state.tangent_t = state.tangent_c
        return

    state.eps_t = eps
    var hardening = mat.p2 * mat.p1
    var envelope = hardening * eps
    var width = mat.p0 * (1.0 - mat.p2)
    var elastic = state.sig_c + mat.p1 * increment
    state.sig_t = max(
        envelope - width * (1.0 + state.s2_sigs0_c),
        min(envelope + width * (1.0 + state.s2_sigr_c), elastic),
    )
    state.tangent_t = mat.p1 if abs(state.sig_t - elastic) < 2.220446049250313e-16 else hardening

    # OpenSees updates the shifts after calculating the current stress.
    var loading = 1 if increment > 0.0 else -1
    var yield_strain = mat.p0 / mat.p1
    if state.s2_kon_c == 1 and loading == -1:
        state.s2_epsmax_t = max(state.s2_epsmax_c, state.eps_c)
        var range = state.s2_epsmax_t - state.s2_epsmin_t
        state.s2_sigs0_t = mat.p3 * pow(range / (2.0 * mat.p4 * yield_strain), 0.8)
    elif state.s2_kon_c == -1 and loading == 1:
        state.s2_epsmin_t = min(state.s2_epsmin_c, state.eps_c)
        var range = state.s2_epsmax_t - state.s2_epsmin_t
        state.s2_sigr_t = mat.p5 * pow(range / (2.0 * mat.p6 * yield_strain), 0.8)
    state.s2_kon_t = loading


def uniaxial_set_trial_strain_concrete01(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    var fpc = mat_def.p0
    var epsc0 = mat_def.p1
    var fpcu = mat_def.p2
    var epscu = mat_def.p3
    var d_strain = eps - state.eps_c
    if _abs(d_strain) < 2.220446049250313e-16:
        state.eps_t = state.eps_c
        state.sig_t = state.sig_c
        state.tangent_t = state.tangent_c
        state.eps_p_t = state.eps_p_c
        state.alpha_t = state.alpha_c
        state.min_strain_t = state.min_strain_c
        state.end_strain_t = state.end_strain_c
        state.unload_slope_t = state.unload_slope_c
        return
    state.eps_t = eps
    state.min_strain_t = state.min_strain_c
    state.end_strain_t = state.end_strain_c
    state.unload_slope_t = state.unload_slope_c
    if eps > 0.0:
        state.sig_t = 0.0
        state.tangent_t = 0.0
        state.eps_p_t = state.eps_p_c
        state.alpha_t = state.alpha_c
        return
    var temp_stress = state.sig_c + state.unload_slope_t * eps - state.unload_slope_t * state.eps_c
    if eps <= state.eps_c:
        var reload = _concrete01_reload(
            fpc,
            epsc0,
            fpcu,
            epscu,
            eps,
            state.min_strain_t,
            state.end_strain_t,
            state.unload_slope_t,
        )
        state.sig_t = reload.stress
        state.tangent_t = reload.tangent
        if temp_stress > state.sig_t:
            state.sig_t = temp_stress
            state.tangent_t = state.unload_slope_t
    elif temp_stress <= 0.0:
        state.sig_t = temp_stress
        state.tangent_t = state.unload_slope_t
    else:
        state.sig_t = 0.0
        state.tangent_t = 0.0
    state.eps_p_t = state.eps_p_c
    state.alpha_t = state.alpha_c
    return


def uniaxial_set_trial_strain_steel02(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    if eps == state.eps_t and mat_def.p10 == 0.0:
        return
    _steel02_set_trial(mat_def, state, eps)


def uniaxial_set_trial_strain_concrete02(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    if eps == state.eps_t:
        return
    _concrete02_set_trial(mat_def, state, eps)


def uniaxial_set_trial_strain_py_simple1(
    mat_def: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    eps: Float64,
    strain_rate: Float64 = 0.0,
):
    py_simple1_set_trial(
        mat_def.p0,
        mat_def.p1,
        mat_def.p2,
        mat_def.p3,
        mat_def.p4,
        state.eps_t,
        state.sig_t,
        state.tangent_t,
        state.py_tz_qz,
        eps,
        mat_def.mat_type == UniMaterialTypeTag.PySimple2,
        strain_rate,
        state.eps_c,
    )


def uniaxial_set_trial_strain_tz_simple1(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    tz_simple1_set_trial(
        mat_def.p0,
        mat_def.p1,
        mat_def.p2,
        mat_def.p3,
        state.eps_t,
        state.sig_t,
        state.tangent_t,
        state.py_tz_qz,
        eps,
    )


def uniaxial_set_trial_strain_qz_simple1(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    qz_simple1_set_trial(
        mat_def.p0,
        mat_def.p1,
        mat_def.p2,
        mat_def.p3,
        mat_def.p4,
        state.eps_t,
        state.sig_t,
        state.tangent_t,
        state.py_tz_qz,
        eps,
    )


def uniaxial_set_trial_strain_viscous_damper(
    mat_def: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    eps: Float64,
    strain_rate: Float64,
    dt: Float64,
):
    _viscous_damper_set_trial(mat_def, state, eps, strain_rate, dt)


def _set_trial_component(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    if mat_def.mat_type == UniMaterialTypeTag.Elastic:
        uniaxial_set_trial_strain_elastic(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Steel01:
        uniaxial_set_trial_strain_steel01(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Steel01Thermal:
        steel01_thermal_set_trial(mat_def, state, eps, 0.0)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Concrete01:
        uniaxial_set_trial_strain_concrete01(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Concrete07:
        var committed = state.concrete07[0]
        ref history = state.concrete07[1]
        history.reset_from_commit(committed)
        history.evaluate(
            mat_def.concrete07_params(), eps, state.eps_c, state.sig_c, state.tangent_c
        )
        state.eps_t = history.strain
        state.sig_t = history.stress
        state.tangent_t = history.tangent
        return
    if mat_def.mat_type == UniMaterialTypeTag.ConfinedConcrete01:
        confined_concrete01_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Steel02Fatigue:
        var fatigue = state.steel02_fatigue[0]
        steel02_set_trial_at_yield(mat_def, state, eps, mat_def.p0 * (1.0 - fatigue.reduction))
        if fatigue.cycles.failed:
            state.sig_t *= 1.0e-8
            state.tangent_t *= 1.0e-8
        return
    if mat_def.mat_type == UniMaterialTypeTag.Steel02:
        if not mat_def.fatigue.enabled:
            uniaxial_set_trial_strain_steel02(mat_def, state, eps)
        else:
            state.fatigue.trial_strain = eps
            if state.fatigue.failed:
                _steel02_set_trial(mat_def, state, eps)
                state.sig_t *= 1.0e-8
                state.tangent_t = 1.0e-8 * mat_def.p1
            else:
                uniaxial_set_trial_strain_steel02(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Concrete02:
        uniaxial_set_trial_strain_concrete02(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Bilin:
        state.bilin_history[1] = state.bilin_history[0]
        ref trial = state.bilin_history[1]
        trial.set_trial(mat_def.bilin, state.eps_c, state.bilin_has_commit, eps)
        state.eps_t = trial.U
        state.sig_t = trial.fP
        state.tangent_t = trial.Tangent
        return
    if mat_def.mat_type == UniMaterialTypeTag.Hysteretic:
        _hysteretic_set_trial(mat_def, state, eps)
        return
    if (
        mat_def.mat_type == UniMaterialTypeTag.QbSandCPT
        or mat_def.mat_type == UniMaterialTypeTag.TzSandCPT
    ):
        if abs(state.eps_t - eps) < SAND_CPT_STRAIN_TOLERANCE:
            return
        state.eps_t = eps
        if eps <= 0.0 and mat_def.mat_type == UniMaterialTypeTag.QbSandCPT:
            state.sig_t = 0.0
            state.tangent_t = 0.0
        else:
            ref points = mat_def.points.value()[]
            var count = len(
                points
            ) // 2 if mat_def.mat_type == UniMaterialTypeTag.TzSandCPT else len(points)
            var start = count if eps <= 0.0 else 0
            var response = sand_cpt_response(points, eps, start, count)
            state.sig_t = response[0]
            state.tangent_t = response[1]
        return
    if (
        mat_def.mat_type == UniMaterialTypeTag.PySimple1
        or mat_def.mat_type == UniMaterialTypeTag.PySimple2
    ):
        uniaxial_set_trial_strain_py_simple1(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.TzSimple1:
        uniaxial_set_trial_strain_tz_simple1(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.QzSimple1:
        uniaxial_set_trial_strain_qz_simple1(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ViscousDamper:
        uniaxial_set_trial_strain_viscous_damper(mat_def, state, eps, 0.0, 0.0)
        return
    if mat_def.mat_type == UniMaterialTypeTag.HystereticSmooth:
        hysteretic_smooth_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.HystereticAsym:
        hysteretic_asym_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ENT:
        ent_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ModIMKPinching:
        state.mod_imk_pinching[1] = state.mod_imk_pinching[0]
        ref history = state.mod_imk_pinching[1]
        var params = ModIMKPinchingParameters(mat_def.parameters.value()[])
        history.evaluate(params, eps, state.mod_imk_pinching_has_commit)
        state.eps_t = history.strain
        state.sig_t = history.stress
        state.tangent_t = history.tangent
        return
    if mat_def.mat_type == UniMaterialTypeTag.ModIMKPeakOriented:
        state.imk_peak_history[1] = state.imk_peak_history[0]
        ref history = state.imk_peak_history[1]
        history.evaluate(mat_def.imk_peak, eps, state.imk_peak_has_commit)
        state.eps_t = history.strain
        state.sig_t = history.stress
        state.tangent_t = history.tangent
        return
    if mat_def.mat_type == UniMaterialTypeTag.ConcreteCM:
        var concrete = ConcreteCMTrial(mat_def.concrete_cm_params(), state.wall_history.concrete[0])
        concrete.evaluate(eps)
        state.wall_history.concrete[1] = concrete.trial
        state.eps_t = eps
        state.sig_t = concrete.trial.stress
        state.tangent_t = concrete.trial.tangent
        return
    if mat_def.mat_type == UniMaterialTypeTag.SteelMPF:
        state.wall_history.steel[1] = state.wall_history.steel[0]
        ref steel = state.wall_history.steel[1]
        var response = steel.evaluate(
            mat_def.steel_mpf_params(),
            SteelMPFPoint(state.eps_c, state.sig_c),
            eps,
        )
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.ElasticPP:
        elastic_pp_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ElasticBilin:
        elastic_bilin_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Ratchet:
        var response = state.ratchet.value().evaluate(eps)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.Viscous:
        state.eps_t = eps
        return
    if mat_def.mat_type == UniMaterialTypeTag.Hardening:
        hardening_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.MultiLinear:
        if abs(state.eps_t - eps) < 2.220446049250313e-16:
            return
        var response = state.multilinear.evaluate(eps)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.ElasticPPGap:
        var response = state.gap_history[0].evaluate(eps)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if (
        mat_def.mat_type == UniMaterialTypeTag.Pinching4
        or mat_def.mat_type == UniMaterialTypeTag.BarSlip
    ):
        var response = state.pinching4[0].evaluate(eps, state.eps_c, state.sig_c)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.ReinforcingSteel:
        var response = state.reinforcing_steel[0].evaluate(eps)
        state.eps_t = response[0]
        state.sig_t = response[1]
        state.tangent_t = response[2]
        return
    if mat_def.mat_type == UniMaterialTypeTag.Concrete04:
        concrete04_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Concrete06:
        concrete06_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Steel4:
        var response = state.steel4[0].evaluate(eps)
        state.eps_t = response[0]
        state.sig_t = response[1]
        state.tangent_t = response[2]
        return
    if mat_def.mat_type == UniMaterialTypeTag.RambergOsgoodSteel:
        state.ramberg_osgood[1] = state.ramberg_osgood[0]
        var response = state.ramberg_osgood[1].evaluate(
            mat_def.p0,
            mat_def.p1,
            mat_def.p2,
            mat_def.p3,
            eps,
            state.eps_c,
            state.sig_c,
        )
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.SteelBRB:
        state.steel_brb[1] = state.steel_brb[0]
        var tensile = SteelBRBBranch(mat_def.p2, mat_def.p3, mat_def.p4, mat_def.p5)
        var compressive = SteelBRBBranch(mat_def.p6, mat_def.p7, mat_def.p8, mat_def.p9)
        var response = state.steel_brb[1].evaluate(
            mat_def.p0,
            mat_def.p1,
            tensile,
            compressive,
            mat_def.p10,
            eps - state.eps_c,
            state.sig_c,
        )
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.SteelMP:
        state.steel_mp[1] = state.steel_mp[0]
        state.eps_t = eps
        if abs(eps - state.eps_c) > 2.220446049250313e-16:
            var response = state.steel_mp[1].evaluate(
                mat_def.p0,
                mat_def.p1,
                mat_def.p2,
                mat_def.p3,
                mat_def.p4,
                mat_def.p5,
                mat_def.p6,
                mat_def.p7,
                eps,
                state.eps_c,
                state.sig_c,
            )
            state.sig_t = response[0]
            state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.BoucWen:
        bouc_wen_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.SelfCentering:
        self_centering_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.HystereticSM:
        var response = state.hysteretic_sm[0].evaluate(
            eps, state.eps_c, state.sig_c, (state.sig_t, state.tangent_t)
        )
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if (
        mat_def.mat_type == UniMaterialTypeTag.IMKBilin
        or mat_def.mat_type == UniMaterialTypeTag.IMKPinching
    ):
        var response = state.imk[0].evaluate(eps, state.eps_c, state.tangent_t)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    abort("unsupported uniaxial material")


def _hysteretic_set_trial(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    if state.hysteretic_t.direction == 0 and eps == 0.0:
        return
    ref trial = state.hysteretic_t
    var previous_direction = trial.direction
    trial = state.hysteretic_c
    state.eps_t = eps
    var delta = eps - state.eps_c
    if abs(delta) < 2.220446049250313e-16:
        trial.direction = previous_direction
        return

    var direction = 1 if delta > 0.0 else -1
    if eps >= trial.strain_max:
        trial.strain_max = eps
        trial.direction = 1
        state.sig_t = mat_def.hysteretic.positive.stress(eps)
        state.tangent_t = mat_def.hysteretic.positive.tangent(eps)
    elif eps <= trial.strain_min:
        trial.strain_min = eps
        trial.direction = -1
        state.sig_t = -mat_def.hysteretic.negative.stress(-eps)
        state.tangent_t = mat_def.hysteretic.negative.tangent(-eps)
    else:
        var response = trial.increment(mat_def.hysteretic, direction, state.eps_c, state.sig_c, eps)
        state.sig_t = response[0]
        state.tangent_t = response[1]
    trial.energy += 0.5 * (state.sig_c + state.sig_t) * delta


def _accept_trial(mut state: UniMaterialPointState, eps: Float64) -> Bool:
    if state.min_max:
        return state.min_max.value().set_trial(eps, state.sig_t, state.tangent_t)
    return True


def _set_trial_with_rate(
    mat_def: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    eps: Float64,
    strain_rate: Float64,
    dt: Float64,
):
    if mat_def.mat_type == UniMaterialTypeTag.Elastic:
        uniaxial_set_trial_strain_elastic(mat_def, state, eps, strain_rate)
    elif mat_def.mat_type == UniMaterialTypeTag.BilinearOilDamper:
        bilinear_oil_damper_set_trial(mat_def, state, eps, strain_rate, dt)
    elif mat_def.mat_type == UniMaterialTypeTag.Hertzdamp:
        hertzdamp_set_trial(mat_def, state, eps, strain_rate)
    elif mat_def.mat_type == UniMaterialTypeTag.Maxwell:
        maxwell_set_trial(mat_def, state, eps, dt)
    elif mat_def.mat_type == UniMaterialTypeTag.CoulombDamper:
        coulomb_damper_set_trial(mat_def, state, eps, strain_rate)
    elif mat_def.mat_type == UniMaterialTypeTag.ViscoelasticGap:
        state.eps_t = eps
        state.sig_t = 0.0
        state.tangent_t = 0.0
        if eps < mat_def.p2:
            state.sig_t = mat_def.p0 * (eps - mat_def.p2) + mat_def.p1 * strain_rate
            state.tangent_t = mat_def.p0
    elif mat_def.mat_type == UniMaterialTypeTag.ViscousDamper:
        uniaxial_set_trial_strain_viscous_damper(mat_def, state, eps, strain_rate, dt)
    elif mat_def.mat_type == UniMaterialTypeTag.PySimple2:
        uniaxial_set_trial_strain_py_simple1(mat_def, state, eps, strain_rate)
    elif (
        mat_def.mat_type == UniMaterialTypeTag.PyLiq1
        or mat_def.mat_type == UniMaterialTypeTag.TzLiq1
    ):
        var stage = state.liquefied_spring[0].stage
        var mean_stress = state.liquefied_spring[0].mean_stress
        var response = state.liquefied_spring[0].update(
            mat_def.mat_type == UniMaterialTypeTag.PyLiq1,
            mat_def.p0,
            mat_def.p1,
            mat_def.p2,
            mat_def.p3,
            mat_def.p4,
            mat_def.p5,
            state.py_tz_qz,
            eps,
            state.eps_c,
            strain_rate,
            stage,
            mean_stress,
        )
        state.eps_t = eps
        state.sig_t = response.stress
        state.tangent_t = response.tangent
    elif mat_def.mat_type == UniMaterialTypeTag.PySimple3:
        var previous_trial = state.py_simple3[1]
        var result = py_simple3_response(
            mat_def.p0,
            mat_def.p1,
            mat_def.p2,
            mat_def.p3,
            mat_def.p4,
            state.py_simple3[0],
            previous_trial,
            state.eps_c,
            state.sig_c,
            state.tangent_c,
            eps,
            strain_rate,
            dt,
        )
        state.eps_t = result[0]
        state.sig_t = result[1]
        state.tangent_t = result[2]
        state.py_simple3[1] = result[3]
    elif mat_def.mat_type == UniMaterialTypeTag.ElasticMultiLinear:
        var response = elastic_multilinear_response(
            mat_def.points.value()[],
            state.multilinear.trial_segment,
            eps,
            mat_def.p1 * strain_rate,
        )
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
    else:
        _set_trial_component(mat_def, state, eps)


def _set_composite_child(
    definitions: List[ParallelComponent],
    mut children: List[UniMaterialLeafState],
    index: Int,
    eps: Float64,
    strain_rate: Float64,
    dt: Float64,
):
    if not _accept_trial(children[index], eps):
        return
    ref component = definitions[index]
    if component.descendants == 0:
        _set_trial_with_rate(component.definition, children[index], eps, strain_rate, dt)
        return
    var previous = (children[index].eps_t, children[index].sig_t, children[index].tangent_t)
    var response = _composite_response(
        component.definition.params(),
        definitions,
        children,
        index + 1,
        index + 1 + component.descendants,
        previous,
        eps,
        strain_rate,
        dt,
        children[index].initial_stress_strain,
    )
    children[index].eps_t = response[0]
    children[index].sig_t = response[1]
    children[index].tangent_t = response[2]
    children[index].damping_tangent = _composite_damping_tangent(
        component.definition.mat_type,
        definitions,
        children,
        index + 1,
        index + 1 + component.descendants,
    )


def _series_flexibility(tangent: Float64) -> Float64:
    if abs(tangent) > 1.0e-12:
        return 1.0 / tangent
    return -1.0e12 if tangent < 0.0 else 1.0e12


def _series_response(
    material: UniMaterialParams,
    definitions: List[ParallelComponent],
    mut children: List[UniMaterialLeafState],
    start: Int,
    end: Int,
    previous: Tuple[Float64, Float64, Float64],
    eps: Float64,
    dt: Float64,
) -> Tuple[Float64, Float64, Float64]:
    var delta = eps - previous[0]
    if abs(delta) < 2.220446049250313e-16:
        return previous
    var tangent = previous[2]
    var increment = tangent * delta
    var stress = previous[1] + increment
    for _ in range(Int(material.p1)):
        var flexibility = 0.0
        var predicted_strain = 0.0
        var i = start
        while i < end:
            var input = children[i].series_input
            input.strain += input.flexibility * (stress - input.stress)
            _set_composite_child(definitions, children, i, input.strain, 0.0, dt)
            input.stress = children[i].sig_t
            input.flexibility = _series_flexibility(children[i].tangent_t)
            flexibility += input.flexibility
            predicted_strain += input.strain + input.flexibility * (stress - input.stress)
            children[i].series_input = input
            i += definitions[i].descendants + 1
        tangent = _series_flexibility(flexibility)
        delta = eps - predicted_strain
        increment = tangent * delta
        if abs(increment * delta) < material.p2:
            break
    return (eps, stress + increment, tangent)


def _composite_response(
    material: UniMaterialParams,
    definitions: List[ParallelComponent],
    mut children: List[UniMaterialLeafState],
    start: Int,
    end: Int,
    previous: Tuple[Float64, Float64, Float64],
    eps: Float64,
    strain_rate: Float64,
    dt: Float64,
    initial_stress_strain: Float64,
) -> Tuple[Float64, Float64, Float64]:
    if material.mat_type == UniMaterialTypeTag.Series:
        return _series_response(material, definitions, children, start, end, previous, eps, dt)
    if material.mat_type == UniMaterialTypeTag.Damper:
        _set_composite_child(definitions, children, start, strain_rate, 0.0, dt)
        return (eps, children[start].sig_t, 0.0)
    if material.mat_type == UniMaterialTypeTag.TensionOnly:
        _set_composite_child(definitions, children, start, eps, strain_rate, dt)
        return children[start].tension_only_response()
    if material.mat_type == UniMaterialTypeTag.InitStrain:
        _set_composite_child(definitions, children, start, eps + material.p1, strain_rate, dt)
        return (eps, children[start].sig_t, children[start].tangent_t)
    if material.mat_type == UniMaterialTypeTag.InitStress:
        _set_composite_child(
            definitions, children, start, eps + initial_stress_strain, strain_rate, dt
        )
        return (children[start].eps_t, children[start].sig_t, children[start].tangent_t)
    var stress = 0.0
    var tangent = 0.0
    var i = start
    while i < end:
        ref component = definitions[i]
        _set_composite_child(definitions, children, i, eps, strain_rate, dt)
        stress += component.factor * children[i].sig_t
        tangent += component.factor * children[i].tangent_t
        i += component.descendants + 1
    return (eps, stress, tangent)


def initialize_composite_response(
    material: UniMaterialParams,
    mut state: UniMaterialPointState,
    definitions: List[ParallelComponent],
    mut children: List[UniMaterialLeafState],
    start: Int,
    end: Int,
):
    if material.mat_type == UniMaterialTypeTag.InitStrain:
        _set_composite_child(definitions, children, start, material.p1, 0.0, 0.0)
        _commit_composite_children(children, start, end)
        ref child = children[start]
        _refresh_initial_offset_response(state, child.eps_t, child.sig_t, child.tangent_t)
    elif material.mat_type == UniMaterialTypeTag.InitStress:
        var target = material.p1
        var tolerance = 1.0e-12 if target == 0.0 else abs(target) * 1.0e-12
        var residual = target
        var offset = 0.0
        # OpenSees runs up to 101 trials before accepting the last offset.
        for _ in range(101):
            offset += residual / children[start].tangent_t
            _set_composite_child(definitions, children, start, offset, 0.0, 0.0)
            residual = target - children[start].sig_t
            if not (abs(residual) > tolerance):
                break
        state.initial_stress_strain = offset
        if abs(residual) < tolerance:
            _set_composite_child(definitions, children, start, offset, 0.0, 0.0)
            _commit_composite_children(children, start, end)
        else:
            print(
                "WARNING: InitStressMaterial could not reach",
                target,
                "using",
                children[start].sig_t,
            )
        ref child = children[start]
        _refresh_initial_offset_response(state, child.eps_t, child.sig_t, child.tangent_t)
    elif material.mat_type == UniMaterialTypeTag.TensionOnly:
        state.sync_tension_only(children[start].tension_only_response())
    elif material.mat_type == UniMaterialTypeTag.Parallel:
        var i = start
        while i < end:
            state.sig_t += definitions[i].factor * children[i].sig_t
            i += definitions[i].descendants + 1
    state.sig_c = state.sig_t
    state.eps_c = state.eps_t
    state.tangent_c = state.tangent_t


def _composite_damping_tangent(
    tag: Int,
    definitions: List[ParallelComponent],
    states: List[UniMaterialLeafState],
    start: Int,
    end: Int,
) -> Float64:
    if tag == UniMaterialTypeTag.Damper:
        return states[start].tangent_t
    if tag != UniMaterialTypeTag.Parallel:
        return 0.0
    var result = 0.0
    var i = start
    while i < end:
        result += definitions[i].factor * states[i].damping_tangent
        i += definitions[i].descendants + 1
    return result


def _set_trial_material(
    mat_def: UniMaterialDef,
    mut state: UniMaterialState,
    eps: Float64,
    strain_rate: Float64,
    dt: Float64,
):
    if not mat_def.components:
        _set_trial_with_rate(mat_def, state, eps, strain_rate, dt)
        return
    ref definitions = mat_def.components.value()[]
    ref children = state.components.value()
    var previous = (state.eps_t, state.sig_t, state.tangent_t)
    var response = _composite_response(
        mat_def.params(),
        definitions,
        children,
        0,
        len(definitions),
        previous,
        eps,
        strain_rate,
        dt,
        state.initial_stress_strain,
    )
    state.eps_t = response[0]
    state.sig_t = response[1]
    state.tangent_t = response[2]
    state.damping_tangent = _composite_damping_tangent(
        mat_def.mat_type, definitions, children, 0, len(definitions)
    )


def uniaxial_set_trial_strain[
    combined_response: Bool = False
](mat_def: UniMaterialDef, mut state: UniMaterialState, eps: Float64):
    comptime if combined_response:
        if (
            mat_def.mat_type == UniMaterialTypeTag.Concrete07
            and not state.min_max
            and not state.fatigue.params.enabled
        ):
            var zero = state.concrete07[0].crack_closure_zero
            state.concrete07[1].crack_closure_zero = zero
    uniaxial_set_trial_strain_rate(mat_def, state, eps, 0.0, 0.0)


def uniaxial_set_trial_strain_rate(
    mat_def: UniMaterialDef,
    mut state: UniMaterialState,
    eps: Float64,
    strain_rate: Float64,
    dt: Float64,
):
    if _accept_trial(state, eps):
        _set_trial_material(mat_def, state, eps, strain_rate, dt)


def _commit_point[keep_fatigue_stress: Bool = False](mut state: UniMaterialPointState):
    if state.fatigue.params.enabled:
        if state.fatigue.failed:
            return
        state.fatigue.commit(state.sig_t)
        if state.fatigue.failed:
            comptime if not keep_fatigue_stress:
                state.sig_t *= 1.0e-8
            state.tangent_t = 1.0e-8 * state.fatigue.initial_tangent
            return
    if len(state.steel02_fatigue) != 0:
        ref fatigue = state.steel02_fatigue[0]
        if fatigue.cycles.failed:
            return
        fatigue.commit(state.eps_t, state.sig_t)
        if fatigue.cycles.failed:
            state.sig_t *= 1.0e-8
            state.tangent_t *= 1.0e-8
            return
    if state.ratchet:
        state.ratchet.value().commit(state.eps_t, state.eps_c)
    if state.material_type == UniMaterialTypeTag.MultiLinear:
        state.multilinear.commit(state.eps_t, state.sig_t)
    if state.material_type == UniMaterialTypeTag.ElasticPPGap:
        state.gap_history[0].commit(state.eps_t, state.sig_t)
    if (
        state.material_type == UniMaterialTypeTag.Pinching4
        or state.material_type == UniMaterialTypeTag.BarSlip
    ):
        state.pinching4[0].commit()
    if state.material_type == UniMaterialTypeTag.ReinforcingSteel:
        state.reinforcing_steel[0].commit()
    if state.material_type == UniMaterialTypeTag.Concrete04:
        state.concrete04[0] = state.concrete04[1]
    if state.material_type == UniMaterialTypeTag.Concrete06:
        state.concrete06[0] = state.concrete06[1]
    if state.material_type == UniMaterialTypeTag.Steel4:
        state.steel4[0].commit()
    if state.material_type == UniMaterialTypeTag.RambergOsgoodSteel:
        state.ramberg_osgood[0] = state.ramberg_osgood[1]
    if state.material_type == UniMaterialTypeTag.Concrete07:
        state.concrete07[0] = state.concrete07[1]
    if state.material_type == UniMaterialTypeTag.SteelBRB:
        state.steel_brb[0] = state.steel_brb[1]
    if state.material_type == UniMaterialTypeTag.SteelMP:
        state.steel_mp[0] = state.steel_mp[1]
    if state.material_type == UniMaterialTypeTag.BoucWen:
        state.bouc_wen[0] = state.bouc_wen[1]
    if state.material_type == UniMaterialTypeTag.SelfCentering:
        state.self_centering[0] = state.self_centering[1]
    if state.material_type == UniMaterialTypeTag.HystereticSM:
        state.hysteretic_sm[0].commit()
    if (
        state.material_type == UniMaterialTypeTag.IMKBilin
        or state.material_type == UniMaterialTypeTag.IMKPinching
    ):
        state.imk[0].commit()
    state.wall_history.commit()
    if len(state.mod_imk_pinching) != 0:
        state.mod_imk_pinching[0] = state.mod_imk_pinching[1]
        state.mod_imk_pinching_has_commit = True
    if len(state.imk_peak_history) != 0:
        state.imk_peak_history[0] = state.imk_peak_history[1]
        state.imk_peak_has_commit = True
    state.eps_c = state.eps_t
    state.sig_c = state.sig_t
    state.tangent_c = state.tangent_t
    state.eps_p_c = state.eps_p_t
    state.alpha_c = state.alpha_t
    state.min_strain_c = state.min_strain_t
    state.end_strain_c = state.end_strain_t
    state.unload_slope_c = state.unload_slope_t

    state.s2_epsmin_c = state.s2_epsmin_t
    state.s2_epsmax_c = state.s2_epsmax_t
    state.s2_epspl_c = state.s2_epspl_t
    state.s2_epss0_c = state.s2_epss0_t
    state.s2_sigs0_c = state.s2_sigs0_t
    state.s2_epsr_c = state.s2_epsr_t
    state.s2_sigr_c = state.s2_sigr_t
    state.s2_kon_c = state.s2_kon_t

    state.c2_ecmin_c = state.c2_ecmin_t
    state.c2_dept_c = state.c2_dept_t
    state.hysteretic_c = state.hysteretic_t
    if len(state.bilin_history) != 0:
        state.bilin_history[0] = state.bilin_history[1]
        state.bilin_has_commit = True
    if len(state.py_simple3) > 0:
        state.py_simple3[0] = state.py_simple3[1]
    if len(state.liquefied_spring) > 0:
        state.liquefied_spring[0].commit()
    if state.has_py_tz_qz:
        state.py_tz_qz.commit()

    state.coulomb_flips = 0
    state.vd_vel_c = state.vd_vel_t
    state.vd_pugr_c = state.vd_pugr_t
    state.vd_nugr_c = state.vd_nugr_t


def _revert_point(mut state: UniMaterialPointState):
    if state.fatigue.failed or state.retain_trial_response:
        return
    if state.material_type == UniMaterialTypeTag.RambergOsgoodSteel:
        state.ramberg_osgood[1] = state.ramberg_osgood[0]
    if state.material_type == UniMaterialTypeTag.Concrete07:
        state.concrete07[1] = state.concrete07[0]
    if state.material_type == UniMaterialTypeTag.SteelMP:
        state.steel_mp[1] = state.steel_mp[0]
    if len(state.steel02_fatigue) != 0:
        state.steel02_fatigue[0].revert()
    if state.ratchet:
        state.ratchet.value().revert()
    if (
        state.material_type == UniMaterialTypeTag.Pinching4
        or state.material_type == UniMaterialTypeTag.BarSlip
    ):
        state.pinching4[0].revert()
    if state.material_type == UniMaterialTypeTag.ReinforcingSteel:
        state.reinforcing_steel[0].revert()
    if state.material_type == UniMaterialTypeTag.Concrete04:
        state.concrete04[1] = state.concrete04[0]
    if state.material_type == UniMaterialTypeTag.Concrete06:
        state.concrete06[1] = state.concrete06[0]
    if state.material_type == UniMaterialTypeTag.Steel4:
        state.steel4[0].revert()
    if state.material_type == UniMaterialTypeTag.HystereticSM:
        state.hysteretic_sm[0].revert()
    if (
        state.material_type == UniMaterialTypeTag.IMKBilin
        or state.material_type == UniMaterialTypeTag.IMKPinching
    ):
        state.imk[0].revert()
    state.wall_history.revert()
    if len(state.mod_imk_pinching) != 0:
        state.mod_imk_pinching[1] = state.mod_imk_pinching[0]
    if len(state.imk_peak_history) != 0:
        state.imk_peak_history[1] = state.imk_peak_history[0]
    state.eps_t = state.eps_c
    state.sig_t = state.sig_c
    # Hysteretic and ElasticPP leave the trial tangent intact on revert.
    if not state.retain_trial_tangent:
        state.tangent_t = state.tangent_c
    state.eps_p_t = state.eps_p_c
    state.alpha_t = state.alpha_c
    state.min_strain_t = state.min_strain_c
    state.end_strain_t = state.end_strain_c
    state.unload_slope_t = state.unload_slope_c

    state.s2_epsmin_t = state.s2_epsmin_c
    state.s2_epsmax_t = state.s2_epsmax_c
    state.s2_epspl_t = state.s2_epspl_c
    state.s2_epss0_t = state.s2_epss0_c
    state.s2_sigs0_t = state.s2_sigs0_c
    state.s2_epsr_t = state.s2_epsr_c
    state.s2_sigr_t = state.s2_sigr_c
    state.s2_kon_t = state.s2_kon_c

    state.c2_ecmin_t = state.c2_ecmin_c
    state.c2_dept_t = state.c2_dept_c
    state.hysteretic_t = state.hysteretic_c
    if len(state.bilin_history) != 0:
        state.bilin_history[1] = state.bilin_history[0]
    if len(state.py_simple3) > 0:
        state.py_simple3[1] = state.py_simple3[0]
    if len(state.liquefied_spring) > 0:
        state.liquefied_spring[0].revert()
    if state.has_py_tz_qz:
        state.py_tz_qz.revert_trial()

    state.vd_vel_t = state.vd_vel_c
    if state.material_type != UniMaterialTypeTag.Hertzdamp:
        state.vd_pugr_t = state.vd_pugr_c
    state.coulomb_flips = 0
    state.damping_tangent = 0.0
    state.vd_nugr_t = state.vd_nugr_c


def fsam_set_trial_strain(mut state: UniMaterialState, strain: PanelVector):
    ref panel = state.fsam[0]
    panel.set_strain(strain)
    ref definitions = state.fsam_components.value()[]
    ref children = state.components.value()
    var tangents = Array[Float64, 8](fill=0.0)
    var concrete_start = 2 if panel.crack_count == 0 else 4
    var concrete_end = 4 + 2 * panel.crack_count
    for i in range(concrete_start, concrete_end):
        _set_trial_component(definitions[i].definition, children[i], panel.trial.material_strain[i])
        panel.trial.material_stress[i] = children[i].sig_t
        tangents[i] = children[i].tangent_t
    for i in range(2):
        _set_trial_component(definitions[i].definition, children[i], panel.trial.material_strain[i])
        panel.trial.material_stress[i] = children[i].sig_t
        tangents[i] = children[i].tangent_t
    panel.set_response(tangents)


def _commit_fsam(mut state: UniMaterialState):
    state.fsam[0].converged_stress = state.fsam[0].trial.stress
    for i in range(3):
        state.fsam[0].converged_tangent[i] = state.fsam[0].trial.tangent[i][i]
    var strain = state.fsam[0].trial.strain
    fsam_set_trial_strain(state, strain)
    var crack_count = state.fsam[0].crack_count
    if crack_count == 0 and state.fsam[0].try_first_crack():
        state.fsam[0].cracks[0] = state.fsam[0].trial_cracks[0]
        fsam_set_trial_strain(state, strain)
    ref children = state.components.value()
    for i in range(len(children)):
        _commit_point(children[i])
    ref panel = state.fsam[0]
    panel.cracks = panel.trial_cracks.copy()
    if crack_count == 1 and panel.try_second_crack(children[5].wall_history.concrete[0].eunp):
        fsam_set_trial_strain(state, strain)
        ref updated_children = state.components.value()
        for i in range(len(updated_children)):
            _commit_point(updated_children[i])
        state.fsam[0].cracks = state.fsam[0].trial_cracks.copy()
    state.fsam[0].committed = state.fsam[0].trial


def _commit_material_point[
    keep_fatigue_stress: Bool = False
](mut state: UniMaterialPointState) -> Bool:
    if state.min_max:
        ref limits = state.min_max.value()
        limits.committed_failed = limits.trial_failed
        if limits.committed_failed:
            return False
    _commit_point[keep_fatigue_stress](state)
    return True


def _revert_material_point(mut state: UniMaterialPointState) -> Bool:
    if state.min_max:
        ref limits = state.min_max.value()
        if limits.committed_failed:
            return False
        if limits.trial_failed:
            limits.restore_response(state.sig_t, state.tangent_t)
            _revert_point(state)
            limits.hide_response(state.sig_t, state.tangent_t)
            return True
    _revert_point(state)
    return True


def uniaxial_commit[keep_fatigue_stress: Bool = False](mut state: UniMaterialState):
    if state.trial_only:
        return
    if len(state.bearing_history) != 0:
        state.bearing_history[0].commit()
    if len(state.fsam) != 0:
        _commit_fsam(state)
        return
    if state.coupled_force and state.eps_t != 0.0 and state.sig_t != 0.0:
        ref force = state.coupled_force.value()
        force.committed = force.trial
    if _commit_material_point[keep_fatigue_stress](state) and state.components:
        ref children = state.components.value()
        if state.material_type != UniMaterialTypeTag.TensionOnly or children[0].sig_t >= 0.0:
            _commit_composite_children(children, 0, len(children))
        if state.material_type == UniMaterialTypeTag.TensionOnly:
            state.sync_tension_only(children[0].tension_only_response())
        ref child = children[0]
        _refresh_initial_offset_response(state, child.eps_t, child.sig_t, child.tangent_t)


def _commit_composite_children(mut children: List[UniMaterialLeafState], start: Int, end: Int):
    var i = start
    while i < end:
        var next = i + 1 + children[i].descendants
        if _commit_material_point(children[i]) and next > i + 1:
            var tension_only = children[i].material_type == UniMaterialTypeTag.TensionOnly
            if not tension_only or children[i + 1].sig_t >= 0.0:
                _commit_composite_children(children, i + 1, next)
            if tension_only:
                var response = children[i + 1].tension_only_response()
                children[i].sync_tension_only(response)
            ref child = children[i + 1]
            _refresh_initial_offset_response(children[i], child.eps_t, child.sig_t, child.tangent_t)
        i = next


def _refresh_initial_offset_response(
    mut state: UniMaterialPointState, strain: Float64, stress: Float64, tangent: Float64
):
    if state.min_max and state.min_max.value().trial_failed:
        return
    if state.material_type == UniMaterialTypeTag.InitStress:
        state.eps_t = strain
    if (
        state.material_type == UniMaterialTypeTag.InitStrain
        or state.material_type == UniMaterialTypeTag.InitStress
    ):
        state.sig_t = stress
        state.tangent_t = tangent


def _revert_composite_children(
    mut children: List[UniMaterialLeafState], start: Int, end: Int, material_type: Int
):
    var i = start
    while i < end:
        var next = i + 1 + children[i].descendants
        if _revert_material_point(children[i]) and next > i + 1:
            var child_type = children[i].material_type
            _revert_composite_children(children, i + 1, next, child_type)
            if child_type == UniMaterialTypeTag.TensionOnly and (
                not children[i].min_max or not children[i].min_max.value().trial_failed
            ):
                var response = children[i + 1].tension_only_response()
                children[i].sync_tension_only(response)
            ref child = children[i + 1]
            _refresh_initial_offset_response(children[i], child.eps_t, child.sig_t, child.tangent_t)
        if material_type == UniMaterialTypeTag.Series:
            ref child = children[i]
            child.series_input = SeriesComponentHistory(
                child.eps_t, child.sig_t, _series_flexibility(child.tangent_t)
            )
        i = next


def uniaxial_revert_trial(mut state: UniMaterialState):
    if state.trial_only:
        return
    if len(state.fsam) != 0:
        state.fsam[0].revert()
    if _revert_material_point(state) and state.components:
        ref children = state.components.value()
        _revert_composite_children(children, 0, len(children), state.material_type)
        if state.material_type == UniMaterialTypeTag.TensionOnly and (
            not state.min_max or not state.min_max.value().trial_failed
        ):
            state.sync_tension_only(children[0].tension_only_response())
        ref child = children[0]
        _refresh_initial_offset_response(state, child.eps_t, child.sig_t, child.tangent_t)


def uniaxial_commit_all(mut states: List[UniMaterialState]):
    for i in range(len(states)):
        ref state = states[i]
        uniaxial_commit(state)


def uniaxial_revert_trial_all(mut states: List[UniMaterialState]):
    for i in range(len(states)):
        ref state = states[i]
        uniaxial_revert_trial(state)
