from materials.j2_plasticity import J2Definition
from materials.uniaxial.continuum import continuum_j2_trial
from materials.uniaxial.kikuchi_aiken import kikuchi_aiken_trial
from materials.uniaxial.ecc01 import ecc01_trial
from materials.uniaxial.spsw02 import spsw02_trial
from materials.uniaxial.concrete_sakai_kawashima import concrete_sakai_kawashima_trial
from materials.uniaxial.frcc import frcc_trial
from materials.uniaxial.dodd_restr import dodd_restr_trial
from materials.uniaxial.steel_drc import steel_drc_trial
from materials.uniaxial.dodd_restrepo import dodd_restrepo_trial
from materials.uniaxial.snap_bilinear import snap_bilinear_trial
from materials.uniaxial.snap_cyclic import snap_cyclic_trial
from materials.uniaxial.smooth_ps_concrete import smooth_ps_concrete_trial
from materials.uniaxial.saws import saws_trial
from materials.uniaxial.bond_sp01 import bond_sp01_set_trial
from std.collections import Array, List
from materials.fsam import PanelVector
from std.memory import bitcast
from std.os import abort
from std.math import pow

from materials.uniaxial.cable import cable_response
from materials.uniaxial.contact_gap import (
    elastic_power_response,
    hook_gap_response,
    hyperbolic_gap_set_trial,
    jankowski_response,
)
from materials.uniaxial.backbone import backbone_response
from materials.uniaxial.origin_centered import origin_centered_response
from materials.uniaxial.simple_fracture import SimpleFractureHistory
from materials.uniaxial.asd_steel_1d import ASDSteel1DHistory
from materials.uniaxial.j2 import uniaxial_j2_set_trial
from materials.uniaxial.hysteretic_poly import hysteretic_poly_set_trial
from materials.uniaxial.concrete01 import _concrete01_reload
from materials.uniaxial.concrete01_sitc import concrete01_sitc_set_trial
from materials.uniaxial.concrete_zbh import concrete_zbh_set_trial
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
    UniPointKind,
    uni_mat_initial_tangent,
)
from materials.uniaxial.concrete04 import concrete04_set_trial
from materials.uniaxial.concrete06 import concrete06_set_trial
from materials.uniaxial.bouc_wen import bouc_wen_set_trial, bouc_wen_original_set_trial
from materials.uniaxial.bwbn import bwbn_set_trial
from materials.uniaxial.axial_spring import axial_spring_set_trial
from materials.uniaxial.concrete_d import concrete_d_set_trial
from materials.uniaxial.concrete_beta import concrete_beta_set_trial
from materials.uniaxial.uvc_uniaxial import uvc_uniaxial_set_trial
from materials.uniaxial.steel2 import steel2_set_trial
from materials.uniaxial.steel03 import steel03_set_trial
from materials.uniaxial.core import steel_z01_parameters, concrete_z01_parameters
from materials.uniaxial.bouc_wen_infill import bouc_wen_infill_set_trial
from materials.uniaxial.resilience_hr import resilience_hr_set_trial
from materials.uniaxial.resilience_low import resilience_low_set_trial
from materials.uniaxial.shape_memory import asd_sma_set_trial, sma_set_trial
from materials.uniaxial.steel_fracture_di import steel_fracture_di_set_trial
from materials.uniaxial.degrading_pinched_bw import degrading_pinched_bw_set_trial
from materials.uniaxial.self_centering import self_centering_set_trial
from materials.uniaxial.ent import ent_set_trial
from materials.uniaxial.multilinear import elastic_multilinear_response
from materials.uniaxial.elastic_pp import elastic_pp_set_trial
from materials.uniaxial.elastic_bilin import elastic_bilin_set_trial
from materials.uniaxial.hardening import drain_hardening_set_trial, hardening_set_trial
from materials.uniaxial.flag_shape import flag_shape_set_trial
from materials.uniaxial.sand_cpt import sand_cpt_response, SAND_CPT_STRAIN_TOLERANCE
from materials.uniaxial.py_simple3 import py_simple3_response
from materials.uniaxial.py_simple1 import py_simple1_set_trial
from materials.uniaxial.qz_simple1 import qz_simple1_set_trial
from materials.uniaxial.hysteretic import (
    HystereticParameters,
    hysteretic_asym_set_trial,
    hysteretic_smooth_set_trial,
)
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
    state.sig_t = E * (eps - state.actuator_control_strain) + mat_def.p1 * strain_rate
    state.tangent_t = E
    state.eps_p_t = state.eps_p_c
    state.alpha_t = state.alpha_c
    return


def uniaxial_set_trial_strain_steel01(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    if mat_def.steel01_isotropic() or mat_def.p11 != 0.0:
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
        mat_def.mat_type == UniMaterialTypeTag.TzSimple2,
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
        mat_def.mat_type == UniMaterialTypeTag.QzSimple2,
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
    if mat_def.mat_type == UniMaterialTypeTag.Concrete01WithSITC:
        concrete01_sitc_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type in [UniMaterialTypeTag.Concrete02, UniMaterialTypeTag.Concrete02IS]:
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
    if mat_def.mat_type == UniMaterialTypeTag.PinchingLimitState:
        var result = state.pinching_limit_state[0].evaluate(eps)
        state.eps_t = eps
        state.sig_t = result[0]
        state.tangent_t = result[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.GMGCyclicReinforcedConcrete:
        var result = state.gmg_cyclic_concrete[0].evaluate(eps)
        state.eps_t = eps
        state.sig_t = result[0]
        state.tangent_t = result[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.LimitState:
        ref history = state.limit_state[0]
        if history.axial:
            var result = history.evaluate(
                eps,
                history.raw_strain_committed,
                history.raw_stress_committed,
                history.raw_stress,
                state.tangent_t,
            )
            history.raw_strain = eps
            history.raw_stress = result[0]
            var reported = history.axial_response(eps, result[0], result[1])
            state.eps_t = reported[0]
            state.sig_t = reported[1]
            state.tangent_t = reported[2]
        else:
            var result = history.evaluate(
                eps, state.eps_c, state.sig_c, state.sig_t, state.tangent_t
            )
            state.eps_t = eps
            state.sig_t = result[0]
            state.tangent_t = result[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.Hysteretic:
        _hysteretic_set_trial(mat_def.hysteretic, state, eps)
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
    if mat_def.mat_type == UniMaterialTypeTag.HystereticPoly:
        hysteretic_poly_set_trial(mat_def, state, eps)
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
    if mat_def.mat_type == UniMaterialTypeTag.FlagShape:
        flag_shape_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.DrainHardening:
        drain_hardening_set_trial(mat_def, state, eps)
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
    if mat_def.mat_type == UniMaterialTypeTag.OriginCentered:
        origin_centered_response(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Cable:
        state.eps_t = eps
        var response = cable_response(mat_def.p0, mat_def.p1, mat_def.p2, mat_def.p3, eps)
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.ContinuumJ2:
        var kinematic: Optional[Float64] = None
        if mat_def.p8 != 0.0:
            kinematic = mat_def.p7
        var definition = J2Definition(
            mat_def.p1, mat_def.p2, mat_def.p3, mat_def.p4, mat_def.p5, mat_def.p6, 0.0, kinematic
        )
        var committed = state.continuum_j2[0]
        var result = continuum_j2_trial(definition, committed, state.continuum_j2[1], eps)
        state.eps_t = eps
        state.sig_t = result[0]
        state.tangent_t = result[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.UniaxialJ2Plasticity:
        uniaxial_j2_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.GNG:
        var response = state.gng[0].evaluate(eps, state.eps_c)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.HookGap:
        state.eps_t = eps
        var response = hook_gap_response(mat_def.p0, mat_def.p1, mat_def.p2, eps)
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.HyperbolicGapMaterial:
        hyperbolic_gap_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ImpactMaterial:
        state.eps_t = eps
        var increment = eps - state.eps_c
        if eps >= mat_def.p3:
            state.sig_t = 0.0
            state.tangent_t = 0.0
        elif increment != 0.0:
            var contact_strain = eps - mat_def.p3
            var elastic_stress = state.sig_c + mat_def.p0 * increment
            var envelope = mat_def.p2 * mat_def.p0 + mat_def.p1 * (contact_strain - mat_def.p2)
            if increment > 0.0:
                envelope = mat_def.p1 * contact_strain
            var on_envelope = (
                elastic_stress < envelope if increment < 0.0 else elastic_stress > envelope
            )
            state.sig_t = envelope if on_envelope else elastic_stress
            state.tangent_t = mat_def.p1 if on_envelope else mat_def.p0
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
        or mat_def.mat_type == UniMaterialTypeTag.ShearPanel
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
    if mat_def.mat_type == UniMaterialTypeTag.Backbone:
        var response = backbone_response(Int(mat_def.p2), mat_def.parameters.value()[], eps)
        state.eps_t = eps
        state.sig_t = mat_def.p1 * response[0]
        state.tangent_t = mat_def.p1 * response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.PyUCLA:
        state.py_ucla[1] = state.py_ucla[0]
        state.eps_t = eps
        var response = state.py_ucla[1].evaluate(mat_def.p0, mat_def.p1, mat_def.p2, eps)
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.Steel2:
        steel2_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type in [UniMaterialTypeTag.SteelZ01, UniMaterialTypeTag.TendonL01]:
        _steel_z01_trial(mat_def, state, eps)
        return
    if mat_def.mat_type in [UniMaterialTypeTag.ConcreteZ01, UniMaterialTypeTag.ConcreteL01]:
        ref point = state.concrete_z01[0]
        point.evaluate(concrete_z01_parameters(mat_def), eps)
        state.eps_t = eps
        state.sig_t = point.stress
        state.tangent_t = point.tangent
        return
    if mat_def.mat_type == UniMaterialTypeTag.Steel03:
        steel03_set_trial(mat_def, state, eps)
        return
    if len(state.thermal_steel):
        # The two-argument OpenSees overload leaves thermal steel unchanged.
        return
    if len(state.kikuchi_aiken):
        kikuchi_aiken_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ECC01:
        ecc01_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Cast:
        steel02_set_trial_at_yield[reference_pow=True, cast_fuse=True](
            mat_def, state, eps, mat_def.p0
        )
        return
    if mat_def.mat_type == UniMaterialTypeTag.SPSW02:
        spsw02_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ConcreteSakaiKawashima:
        concrete_sakai_kawashima_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.FRCC:
        frcc_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.OOHysteretic:
        var response = state.oo_hysteretic[0].evaluate(eps)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.SLModel:
        var response = state.sl_model[0].evaluate(eps)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.Masonry:
        var response = state.masonry[0].evaluate(eps)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.DowelType:
        var response = state.dowel_type[0].evaluate(eps)
        state.eps_t = response[0]
        state.sig_t = response[1]
        state.tangent_t = response[2]
        return
    if mat_def.mat_type == UniMaterialTypeTag.FRPConfinedConcrete02:
        ref history = state.frp_confined_concrete02[0]
        history.trial_strain(eps)
        var response = history.response()
        state.eps_t = response[0]
        state.sig_t = response[1]
        state.tangent_t = response[2]
        return
    if mat_def.mat_type == UniMaterialTypeTag.DoddRestr:
        dodd_restr_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.DoddRestrepo:
        dodd_restrepo_trial(state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.SnapBilinear:
        snap_bilinear_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.SnapCyclic:
        snap_cyclic_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.SmoothPSConcrete:
        smooth_ps_concrete_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.SAWS:
        saws_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.BondSP01:
        bond_sp01_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.Concrete02Thermal:
        abort("Concrete02Thermal requires a temperature-aware section")
    if mat_def.mat_type == UniMaterialTypeTag.ConcreteECThermal:
        # The upstream overload without a temperature leaves the response unchanged.
        return
    if mat_def.mat_type == UniMaterialTypeTag.ConcreteZBH:
        concrete_zbh_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.TDConcrete:
        if state.td_concrete[0].reuse_response:
            return
        var response = state.td_concrete[0].evaluate(
            mat_def.parameters.value()[], eps, state.tangent_t, mat_def.p1 != 0.0, mat_def.p2 != 0.0
        )
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if mat_def.mat_type == UniMaterialTypeTag.BoucWenInfill:
        bouc_wen_infill_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ResilienceLow:
        resilience_low_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ResilienceHR:
        resilience_hr_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.SMA:
        sma_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ASDSMA3K:
        asd_sma_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.SteelFractureDI:
        steel_fracture_di_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.UVCUniaxial:
        uvc_uniaxial_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ConcretewBeta:
        concrete_beta_set_trial(mat_def, state, eps, 0.0)
        return
    if mat_def.mat_type == UniMaterialTypeTag.ConcreteD:
        concrete_d_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.AxialSpring:
        axial_spring_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.DegradingPinchedBW:
        degrading_pinched_bw_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.BWBN:
        bwbn_set_trial(mat_def, state, eps)
        return
    if mat_def.mat_type == UniMaterialTypeTag.BoucWenOriginal:
        bouc_wen_original_set_trial(mat_def, state, eps)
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
        or mat_def.mat_type == UniMaterialTypeTag.IMKPeakOriented
    ):
        var response = state.imk[0].evaluate(eps, state.eps_c, state.tangent_t)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    abort("unsupported uniaxial material")


def _hysteretic_set_trial(
    parameters: HystereticParameters,
    mut state: UniMaterialPointState,
    eps: Float64,
    limit_peak: Bool = True,
):
    state.hysteretic_t.set_trial(
        parameters,
        state.hysteretic_c,
        state.eps_c,
        state.sig_c,
        state.eps_t,
        state.sig_t,
        state.tangent_t,
        eps,
        limit_peak,
    )


def _accept_trial(mut state: UniMaterialPointState, eps: Float64) -> Bool:
    if state.min_max:
        return state.min_max.value().set_trial(eps, state.sig_t, state.tangent_t)
    return True


def elastic_thermal_set_trial(
    definition: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    strain: Float64,
    temperature: Float64,
    rate: Float64 = 0.0,
    combined: Bool = False,
):
    ref history = state.elastic_thermal[0]
    var elongation = history.apply_temperature(temperature, definition.p1, Int(definition.p4))
    state.eps_t = strain - elongation
    history.trial_rate = rate
    var response = history.response(state.eps_t, combined)
    state.sig_t = response[0]
    state.tangent_t = response[1]


def _set_trial_with_rate(
    mat_def: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    eps: Float64,
    strain_rate: Float64,
    dt: Float64,
):
    if mat_def.mat_type == UniMaterialTypeTag.ASDSteel1D:
        if len(state.asd_steel_buckling):
            state.asd_steel_buckling[0].evaluate(state.asd_steel_1d[0], eps, dt)
        else:
            state.asd_steel_1d[0].evaluate(eps, dt)
        state.eps_t = eps
        state.sig_t = state.asd_steel_1d[0].stress
        state.tangent_t = state.asd_steel_1d[0].tangent
    elif mat_def.mat_type == UniMaterialTypeTag.ASDConcrete1D:
        var response = state.asd_concrete_1d[0].evaluate(eps, dt)
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
    elif mat_def.mat_type == UniMaterialTypeTag.SteelDRC:
        ref history = state.steel_drc[0]
        var response = steel_drc_trial(history, eps, strain_rate)
        state.eps_t = history.trial_strain()
        state.sig_t = response[0]
        state.tangent_t = response[1]
    elif mat_def.mat_type == UniMaterialTypeTag.TrilinWP:
        if state.hysteretic_t.direction != 0 or eps != 0.0:
            var parameters = state.trilin[0].response(
                mat_def.hysteretic, Int(mat_def.p2), mat_def.p0, mat_def.p1, strain_rate
            )
            _hysteretic_set_trial(parameters, state, eps, mat_def.p3 == 0.0)
    elif mat_def.mat_type == UniMaterialTypeTag.Elastic:
        uniaxial_set_trial_strain_elastic(mat_def, state, eps, strain_rate)
    elif mat_def.mat_type == UniMaterialTypeTag.BilinearOilDamper:
        bilinear_oil_damper_set_trial(mat_def, state, eps, strain_rate, dt)
    elif mat_def.mat_type == UniMaterialTypeTag.Elastic2:
        if state.initial_strain_offset == 99999.99:
            state.initial_strain_offset = eps
        state.eps_t = eps - state.initial_strain_offset
        state.sig_t = mat_def.p0 * state.eps_t + mat_def.p1 * strain_rate
        state.tangent_t = mat_def.p0
        state.damping_tangent = mat_def.p1
    elif mat_def.mat_type == UniMaterialTypeTag.ElasticThermal:
        elastic_thermal_set_trial(mat_def, state, eps, 0.0, strain_rate)
    elif mat_def.mat_type == UniMaterialTypeTag.ElasticPowerFunc:
        var response = elastic_power_response(mat_def.parameters.value()[], eps)
        state.eps_t = eps
        state.sig_t = response[0] + mat_def.p1 * strain_rate
        state.tangent_t = response[1]
        state.damping_tangent = mat_def.p1
    elif mat_def.mat_type == UniMaterialTypeTag.JankowskiImpact:
        var response = jankowski_response(
            mat_def.p0, mat_def.p1, mat_def.p2, mat_def.p3, mat_def.p4, eps, strain_rate
        )
        state.eps_t = eps
        state.sig_t = response[0]
        state.tangent_t = response[1]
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
    elif mat_def.mat_type in [UniMaterialTypeTag.TzSimple2, UniMaterialTypeTag.QzSimple2]:
        var is_qz = mat_def.mat_type == UniMaterialTypeTag.QzSimple2
        if is_qz:
            uniaxial_set_trial_strain_qz_simple1(mat_def, state, eps)
        else:
            uniaxial_set_trial_strain_tz_simple1(mat_def, state, eps)
        ref spring = state.py_tz_qz
        var far_flexibility = 1.0 / spring.t_far_tang
        var flexibility = far_flexibility + 1.0 / spring.t_nf_tang
        if is_qz:
            flexibility += 1.0 / spring.t_gap_tang
        var ratio = far_flexibility / flexibility
        if state.eps_t != state.eps_c:
            ratio = min(
                max((spring.t_far_y - spring.c_far_y) / (state.eps_t - state.eps_c), 0.0), 1.0
            )
        var dashpot = max(0.0, mat_def.p4 if is_qz else mat_def.p3)
        state.damping_tangent = max(dashpot * ratio, spring.t_far_tang * 1.0e-12)
        var force = spring.t_p_raw + dashpot * strain_rate * ratio
        var limit = (1.0 - 1.0e-12) * mat_def.p1
        state.sig_t = limit * force / abs(force) if abs(force) >= limit else force
    elif mat_def.mat_type == UniMaterialTypeTag.PySimple2:
        uniaxial_set_trial_strain_py_simple1(mat_def, state, eps, strain_rate)
    elif (
        mat_def.mat_type == UniMaterialTypeTag.PyLiq1
        or mat_def.mat_type == UniMaterialTypeTag.TzLiq1
        or mat_def.mat_type == UniMaterialTypeTag.QzLiq1
    ):
        var stage = state.liquefied_spring[0].stage
        var mean_stress = state.liquefied_spring[0].mean_stress
        var response = state.liquefied_spring[0].update(
            mat_def.mat_type,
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


def _asd_steel_slip_probe(
    definitions: List[ParallelComponent],
    children: List[UniMaterialLeafState],
    start: Int,
    slip: Float64,
    dt: Float64,
) -> Float64:
    var trial = children.copy()
    _set_wrapped_child_trial(definitions, trial, start, slip, 0.0, dt)
    _commit_composite_children(trial, start, start + 1 + definitions[start].descendants)
    return trial[start].sig_t


def _asd_steel_slip_gradient_sign(
    definitions: List[ParallelComponent],
    children: List[UniMaterialLeafState],
    start: Int,
    slip: Float64,
    epsilon: Float64,
    tolerance: Float64,
    dt: Float64,
) -> Int:
    var stress = _asd_steel_slip_probe(definitions, children, start, slip, dt)
    var next = _asd_steel_slip_probe(definitions, children, start, slip + epsilon, dt)
    var gradient = (next - stress) / epsilon
    if abs(gradient) < tolerance:
        return 0
    return 1 if gradient > 0.0 else -1


def _asd_steel_slip_anchor(
    definitions: List[ParallelComponent],
    children: List[UniMaterialLeafState],
    start: Int,
    radius: Float64,
    yield_stress: Float64,
    dt: Float64,
) -> Float64:
    var left = 0.0
    var right = 100.0 * radius
    var epsilon = right * 1.0e-8
    var tolerance = yield_stress * 1.0e-6
    var left_sign = _asd_steel_slip_gradient_sign(
        definitions, children, start, left, epsilon, tolerance, dt
    )
    var right_sign = _asd_steel_slip_gradient_sign(
        definitions, children, start, right, epsilon, tolerance, dt
    )
    var middle = (right + left) / 2.0
    var found_peak = False
    for _ in range(20):
        var sign = _asd_steel_slip_gradient_sign(
            definitions, children, start, middle, epsilon, tolerance, dt
        )
        if left_sign != sign:
            right = middle
            right_sign = sign
        elif right_sign != sign:
            left = middle
            left_sign = sign
        else:
            break
        found_peak = True
        middle = (left + right) / 2.0
    if found_peak:
        var peak = _asd_steel_slip_probe(definitions, children, start, middle, dt)
        return yield_stress * radius / (2.0 * peak)
    return 80.0 * radius


def _asd_steel_slip_response(
    mut history: ASDSteel1DHistory,
    definitions: List[ParallelComponent],
    mut children: List[UniMaterialLeafState],
    start: Int,
    strain: Float64,
    explicit: Bool,
    scale: Float64 = 1.0,
) -> Tuple[Float64, Float64, Bool]:
    var radius = history.properties.radius
    var modulus = history.properties.modulus
    var yield_stress = history.properties.yield_stress
    if history.anchor_length == 0.0:
        history.anchor_length = _asd_steel_slip_anchor(
            definitions, children, start, radius, yield_stress, history.dt
        )
    var length = history.anchor_length
    var slip = children[start].eps_t / length
    var stress_factor = 2.0 * length / radius
    var stiffness_factor = stress_factor * length
    var tangent_tolerance = 1.0e-12 * modulus
    for _ in range(100):
        var steel = history.steel(strain * scale - slip, explicit)
        _set_wrapped_child_trial(definitions, children, start, slip * length, 0.0, history.dt)
        var stress = children[start].sig_t * stress_factor
        var tangent = children[start].tangent_t * stiffness_factor
        var residual = stress - steel[0]
        var slope = tangent + steel[1]
        if abs(slope) < tangent_tolerance:
            slope = (
                modulus + uni_mat_initial_tangent(definitions[start].definition) * stiffness_factor
            )
        var increment = -residual / slope
        slip += increment
        if abs(residual) < 1.0e-6 * yield_stress or abs(increment) < 1.0e-6:
            var steel_stiffness = (
                tangent_tolerance if abs(steel[1]) < tangent_tolerance else steel[1]
            )
            var slip_stiffness = tangent_tolerance if abs(tangent) < tangent_tolerance else tangent
            return (steel[0], scale / (1.0 / steel_stiffness + 1.0 / slip_stiffness), True)
    return (history.stress, history.tangent, False)


def _asd_steel_slip_trial(
    mut history: ASDSteel1DHistory,
    definitions: List[ParallelComponent],
    mut children: List[UniMaterialLeafState],
    start: Int,
    strain: Float64,
    dt: Float64,
):
    history.begin_trial(strain, dt)
    if history.properties.implex and history.properties.control:
        var implicit = _asd_steel_slip_response(
            history, definitions, children, start, strain, False
        )
        var explicit = _asd_steel_slip_response(history, definitions, children, start, strain, True)
        history.error = abs(explicit[0] - implicit[0]) / history.properties.yield_stress
        history.failed = not implicit[2] or not explicit[2]
        history.finish_trial(explicit[0], explicit[1])
    else:
        var explicit = history.properties.implex
        var result = _asd_steel_slip_response(
            history, definitions, children, start, strain, explicit
        )
        history.failed = not result[2]
        history.finish_trial(result[0], result[1])


def _asd_steel_slip_prepare_commit(
    mut history: ASDSteel1DHistory,
    definitions: List[ParallelComponent],
    mut children: List[UniMaterialLeafState],
    start: Int,
):
    if history.properties.implex:
        var strain = history.strain
        var implicit = _asd_steel_slip_response(
            history, definitions, children, start, strain, False
        )
        history.error = abs(history.stress - implicit[0]) / history.properties.yield_stress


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
    if component.definition.mat_type == UniMaterialTypeTag.ASDSteel1D:
        var history = children[index].asd_steel_1d[0]
        if len(children[index].asd_steel_buckling):
            var buckling = children[index].asd_steel_buckling[0]
            buckling.evaluate_with_slip(history, eps, dt, definitions, children, index + 1)
            children[index].asd_steel_buckling[0] = buckling
        else:
            _asd_steel_slip_trial(history, definitions, children, index + 1, eps, dt)
        children[index].eps_t = eps
        children[index].sig_t = history.stress
        children[index].tangent_t = history.tangent
        children[index].asd_steel_1d[0] = history
        return
    if component.definition.mat_type == UniMaterialTypeTag.DuctileFracture:
        _set_wrapped_child_trial(definitions, children, index + 1, eps, strain_rate, dt)
        ref child = children[index + 1]
        children[index].ductile_fracture[0].requested_strain = eps
        _refresh_wrapped_response(
            children[index], child.eps_t, child.sig_t, child.tangent_t, child.damping_tangent
        )
        return
    if component.definition.mat_type == UniMaterialTypeTag.CreepWrapper:
        if children[index].creep_wrapper[0].reuse_response:
            return
        var mechanical = (
            children[index]
            .creep_wrapper[0]
            .mechanical_strain(
                component.definition.parameters.value()[], component.definition.p0, eps
            )
        )
        children[index].eps_t = eps
        children[index].sig_t = 0.0
        if mechanical:
            _set_wrapped_child_trial(
                definitions, children, index + 1, mechanical.value(), strain_rate, dt
            )
            children[index].sig_t = children[index + 1].sig_t
            children[index].tangent_t = children[index + 1].tangent_t
        return
    var previous = (children[index].eps_t, children[index].sig_t, children[index].tangent_t)
    var fracture: Optional[SimpleFractureHistory] = None
    if len(children[index].fracture) > 0:
        fracture = children[index].fracture[0]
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
        children[index].initial_strain_offset,
        fracture,
    )
    if fracture:
        children[index].fracture[0] = fracture.value()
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


def _set_wrapped_child_trial(
    definitions: List[ParallelComponent],
    mut children: List[UniMaterialLeafState],
    index: Int,
    strain: Float64,
    rate: Float64,
    dt: Float64,
):
    if definitions[index].definition.mat_type == UniMaterialTypeTag.Viscous:
        ref child = children[index]
        if _accept_trial(child, strain):
            child.eps_t = strain
            child.sig_t = definitions[index].definition.p0 * rate
            child.damping_tangent = definitions[index].definition.p0
    else:
        _set_composite_child(definitions, children, index, strain, rate, dt)


def _fracture_compression_strain(
    definitions: List[ParallelComponent],
    mut children: List[UniMaterialLeafState],
    index: Int,
    strain: Float64,
    rate: Float64,
    dt: Float64,
) -> Float64:
    var compression = strain
    var decrement = abs(strain / 1.0e4)
    for _ in range(1000000):
        if not (children[index].sig_t > 0.0):
            return compression
        var next = compression - decrement
        if next == compression:
            break
        compression = next
        _set_wrapped_child_trial(definitions, children, index, compression, rate, dt)
    abort("SimpleFracture cannot find zero stress toward compression")


def _fracture_response(
    maximum: Float64,
    definitions: List[ParallelComponent],
    mut children: List[UniMaterialLeafState],
    start: Int,
    end: Int,
    strain: Float64,
    rate: Float64,
    dt: Float64,
    mut history: SimpleFractureHistory,
) -> Tuple[Float64, Float64, Float64]:
    history.revert()
    _revert_composite_children(children, start, end, UniMaterialTypeTag.SimpleFracture)
    if history.failed and strain >= history.start_compression:
        return (strain, 0.0, 0.0)
    if not history.failed and strain > maximum:
        history.failed = True
        _set_wrapped_child_trial(definitions, children, start, maximum, 0.0, dt)
        history.start_compression = _fracture_compression_strain(
            definitions, children, start, strain, rate, dt
        )
        return (strain, 0.0, 0.0)
    _set_wrapped_child_trial(definitions, children, start, strain, rate, dt)
    if history.failed and children[start].sig_t > 0.0:
        history.start_compression = _fracture_compression_strain(
            definitions, children, start, strain, rate, dt
        )
        return (strain, 0.0, 0.0)
    return (strain, children[start].sig_t, children[start].tangent_t)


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
    initial_strain_offset: Float64,
    mut fracture: Optional[SimpleFractureHistory],
) -> Tuple[Float64, Float64, Float64]:
    if material.mat_type == UniMaterialTypeTag.SimpleFracture:
        return _fracture_response(
            material.p1, definitions, children, start, end, eps, strain_rate, dt, fracture.value()
        )
    if material.mat_type == UniMaterialTypeTag.Series:
        return _series_response(material, definitions, children, start, end, previous, eps, dt)
    if material.mat_type == UniMaterialTypeTag.Damper:
        _set_composite_child(definitions, children, start, strain_rate, 0.0, dt)
        return (eps, children[start].sig_t, 0.0)
    if material.mat_type in [UniMaterialTypeTag.Multiplier, UniMaterialTypeTag.PathIndependent]:
        _set_wrapped_child_trial(definitions, children, start, eps, strain_rate, dt)
        ref child = children[start]
        return (child.eps_t, material.p1 * child.sig_t, material.p1 * child.tangent_t)
    if material.mat_type == UniMaterialTypeTag.Penalty:
        _set_wrapped_child_trial(definitions, children, start, eps, strain_rate, dt)
        ref child = children[start]
        var stress = child.sig_t
        if material.p2 != 0.0:
            stress += material.p1 * child.eps_t
        return (child.eps_t, stress, child.tangent_t + material.p1)
    if material.mat_type == UniMaterialTypeTag.TensionOnly:
        _set_composite_child(definitions, children, start, eps, strain_rate, dt)
        return children[start].tension_only_response()
    if material.mat_type == UniMaterialTypeTag.InitStrain:
        _set_composite_child(definitions, children, start, eps + material.p1, strain_rate, dt)
        return (eps, children[start].sig_t, children[start].tangent_t)
    if material.mat_type == UniMaterialTypeTag.InitStress:
        _set_composite_child(
            definitions, children, start, eps + initial_strain_offset, strain_rate, dt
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
        _refresh_wrapped_response(state, child.eps_t, child.sig_t, child.tangent_t)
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
        state.initial_strain_offset = offset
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
        _refresh_wrapped_response(state, child.eps_t, child.sig_t, child.tangent_t)
    elif material.mat_type == UniMaterialTypeTag.DuctileFracture:
        ref child = children[start]
        _refresh_wrapped_response(
            state, child.eps_t, child.sig_t, child.tangent_t, child.damping_tangent
        )
    elif material.mat_type == UniMaterialTypeTag.SimpleFracture:
        ref child = children[start]
        state.eps_t = child.eps_t
        state.sig_t = child.sig_t
        state.tangent_t = child.tangent_t
    elif material.mat_type in [UniMaterialTypeTag.Multiplier, UniMaterialTypeTag.PathIndependent]:
        ref child = children[start]
        _refresh_wrapped_response(state, child.eps_t, child.sig_t, child.tangent_t)
    elif material.mat_type == UniMaterialTypeTag.Penalty:
        ref child = children[start]
        _refresh_wrapped_response(
            state, child.eps_t, child.sig_t, child.tangent_t, child.damping_tangent
        )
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
    if tag in [
        UniMaterialTypeTag.SimpleFracture,
        UniMaterialTypeTag.DuctileFracture,
        UniMaterialTypeTag.Penalty,
    ]:
        return states[start].damping_tangent
    if tag in [UniMaterialTypeTag.Multiplier, UniMaterialTypeTag.PathIndependent]:
        return definitions[start].factor * states[start].damping_tangent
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
    if mat_def.mat_type == UniMaterialTypeTag.ASDSteel1D:
        var history = state.asd_steel_1d[0]
        if len(state.asd_steel_buckling):
            state.asd_steel_buckling[0].evaluate_with_slip(
                history, eps, dt, definitions, children, 0
            )
        else:
            _asd_steel_slip_trial(history, definitions, children, 0, eps, dt)
        state.eps_t = eps
        state.sig_t = history.stress
        state.tangent_t = history.tangent
        state.asd_steel_1d[0] = history
        return
    if mat_def.mat_type == UniMaterialTypeTag.DuctileFracture:
        _set_wrapped_child_trial(definitions, children, 0, eps, strain_rate, dt)
        ref child = children[0]
        state.ductile_fracture[0].requested_strain = eps
        _refresh_wrapped_response(
            state, child.eps_t, child.sig_t, child.tangent_t, child.damping_tangent
        )
        return
    if mat_def.mat_type == UniMaterialTypeTag.CreepWrapper:
        if state.creep_wrapper[0].reuse_response:
            return
        var mechanical = state.creep_wrapper[0].mechanical_strain(
            mat_def.parameters.value()[], mat_def.p0, eps
        )
        state.eps_t = eps
        state.sig_t = 0.0
        if mechanical:
            _set_wrapped_child_trial(definitions, children, 0, mechanical.value(), strain_rate, dt)
            state.sig_t = children[0].sig_t
            state.tangent_t = children[0].tangent_t
        return
    var previous = (state.eps_t, state.sig_t, state.tangent_t)
    var fracture: Optional[SimpleFractureHistory] = None
    if len(state.fracture) > 0:
        fracture = state.fracture[0]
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
        state.initial_strain_offset,
        fracture,
    )
    if fracture:
        state.fracture[0] = fracture.value()
    state.eps_t = response[0]
    state.sig_t = response[1]
    state.tangent_t = response[2]
    state.damping_tangent = _composite_damping_tangent(
        mat_def.mat_type, definitions, children, 0, len(definitions)
    )


def _steel_z01_trial(
    mat_def: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    eps: Float64,
    combined: Bool = False,
):
    ref point = state.steel_z01[0]
    point.evaluate(steel_z01_parameters(mat_def), eps, combined)
    state.eps_t = point.strain
    state.sig_t = point.stress
    state.tangent_t = point.tangent


def uniaxial_set_trial_strain[
    combined_response: Bool = False
](mat_def: UniMaterialDef, mut state: UniMaterialState, eps: Float64):
    comptime if combined_response:
        if (
            mat_def.mat_type in [UniMaterialTypeTag.SteelZ01, UniMaterialTypeTag.TendonL01]
            and not state.min_max
            and not state.fatigue.params.enabled
        ):
            _steel_z01_trial(mat_def, state, eps, combined=True)
            return
        if (
            mat_def.mat_type == UniMaterialTypeTag.Concrete01WithSITC
            and not state.min_max
            and not state.fatigue.params.enabled
        ):
            concrete01_sitc_set_trial[combined=True](mat_def, state, eps)
            return
        if (
            mat_def.mat_type == UniMaterialTypeTag.ElasticThermal
            and not state.min_max
            and not state.fatigue.params.enabled
        ):
            elastic_thermal_set_trial(mat_def, state, eps, 0.0, combined=True)
            return
        if (
            mat_def.mat_type == UniMaterialTypeTag.Concrete07
            and not state.min_max
            and not state.fatigue.params.enabled
        ):
            var zero = state.concrete07[0].crack_closure_zero
            state.concrete07[1].crack_closure_zero = zero
    uniaxial_set_trial_strain_rate(mat_def, state, eps, 0.0, 0.0)


def uniaxial_set_trial_strain_with_transverse(
    mat_def: UniMaterialDef,
    mut state: UniMaterialState,
    axial_strain: Float64,
    transverse_strain: Float64,
    strain_rate: Float64 = 0.0,
    dt: Float64 = 0.0,
):
    if mat_def.mat_type == UniMaterialTypeTag.ConcretewBeta:
        if _accept_trial(state, axial_strain):
            concrete_beta_set_trial(mat_def, state, axial_strain, transverse_strain)
    else:
        uniaxial_set_trial_strain_rate(mat_def, state, axial_strain, strain_rate, dt)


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
    if state.material_type == UniMaterialTypeTag.ConcretewBeta:
        state.concrete_beta[0] = state.concrete_beta[1]
    if state.material_type == UniMaterialTypeTag.ConcreteD:
        state.concrete_d[0] = state.concrete_d[1]
    if len(state.kikuchi_aiken):
        state.kikuchi_aiken[0].committed = state.kikuchi_aiken[0].trial
    if len(state.ecc01):
        state.ecc01[0] = state.ecc01[1]
    if len(state.spsw02):
        state.spsw02[0].commit(state.eps_t, state.sig_t, state.eps_c, state.sig_c)
    if len(state.frcc):
        state.frcc[0].committed = state.frcc[0].trial
    if len(state.asd_concrete_1d):
        state.sig_t = state.asd_concrete_1d[0].commit()
    if len(state.limit_state):
        state.limit_state[0].committed = state.limit_state[0].trial
        state.limit_state[0].raw_strain_committed = state.limit_state[0].raw_strain
        state.limit_state[0].raw_stress_committed = state.limit_state[0].raw_stress
    if len(state.asd_steel_1d):
        if len(state.asd_steel_buckling):
            if not state.asd_steel_slip:
                state.asd_steel_buckling[0].commit(state.asd_steel_1d[0])
        elif state.asd_steel_slip:
            state.asd_steel_1d[0].commit_response()
        else:
            state.asd_steel_1d[0].commit()
    if len(state.gmg_cyclic_concrete):
        state.gmg_cyclic_concrete[0].commit()
    if len(state.oo_hysteretic):
        state.oo_hysteretic[0].commit()
    if len(state.sl_model):
        state.sl_model[0].commit()
    if len(state.masonry):
        state.masonry[0].commit()
    if len(state.dowel_type):
        state.dowel_type[0].commit()
    if len(state.frp_confined_concrete02):
        state.frp_confined_concrete02[0].commit()
    if len(state.dodd_restr):
        state.dodd_restr[0].committed = state.dodd_restr[0].trial
    if len(state.steel_drc):
        state.steel_drc[0].commit()
    if len(state.dodd_restrepo):
        state.dodd_restrepo[0].commit(state.eps_c, state.eps_t)
    if len(state.snap_bilinear):
        state.snap_bilinear[0].commit()
    if len(state.snap_cyclic):
        state.snap_cyclic[0].commit()
    if len(state.smooth_ps_concrete):
        state.smooth_ps_concrete[0] = state.smooth_ps_concrete[1]
    if len(state.saws):
        state.saws[0] = state.saws[1]
    if len(state.bond_sp01):
        state.bond_sp01[0] = state.bond_sp01[1]
    if state.material_type == UniMaterialTypeTag.SteelFractureDI:
        state.steel_fracture_di[0] = state.steel_fracture_di[1]
    if len(state.thermal_steel):
        state.thermal_steel[0].commit()
    if len(state.concrete02_thermal):
        ref history = state.concrete02_thermal[0]
        history.committed_temperature = history.trial_temperature
        history.committed_elongation = history.elongation
    if len(state.concrete_zbh):
        state.concrete_zbh[0].committed = state.concrete_zbh[0].trial
    if len(state.td_concrete) != 0:
        state.td_concrete[0].commit(state.sig_t, state.sig_c)
    if len(state.creep_wrapper):
        state.creep_wrapper[0].commit(state.sig_t, state.sig_c)
    if len(state.steel_z01):
        state.steel_z01[0].commit()
    if len(state.concrete_z01):
        state.concrete_z01[0].commit()
    if state.material_type == UniMaterialTypeTag.Steel03:
        state.steel03[0] = state.steel03[1]
    if state.material_type == UniMaterialTypeTag.Steel2:
        state.steel2[0] = state.steel2[1]
    if state.material_type == UniMaterialTypeTag.PyUCLA:
        state.py_ucla[0] = state.py_ucla[1]
    if state.material_type == UniMaterialTypeTag.ResilienceLow:
        state.resilience_low[0] = state.resilience_low[1]
    if state.material_type == UniMaterialTypeTag.ResilienceHR:
        state.resilience_hr[0] = state.resilience_hr[1]
    if state.material_type == UniMaterialTypeTag.ASDSMA3K:
        state.asd_sma[0] = state.asd_sma[1]
    if state.material_type == UniMaterialTypeTag.UVCUniaxial:
        state.uvc_uniaxial[0] = state.uvc_uniaxial[1]
    if state.material_type == UniMaterialTypeTag.AxialSpring:
        state.axial_spring[0].commit()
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
    if state.material_type == UniMaterialTypeTag.Concrete01WithSITC:
        state.sitc[0] = state.sitc[1]
    if state.material_type == UniMaterialTypeTag.UniaxialJ2Plasticity:
        state.uniaxial_j2[0] = state.uniaxial_j2[1]
    if state.material_type == UniMaterialTypeTag.ContinuumJ2:
        state.continuum_j2[0] = state.continuum_j2[1]
    if state.material_type == UniMaterialTypeTag.SimpleFracture:
        state.fracture[0].commit()
    if state.material_type == UniMaterialTypeTag.GNG:
        state.gng[0].commit(state.eps_t, state.sig_t, state.eps_c, state.sig_c)
    if state.material_type == UniMaterialTypeTag.ElasticThermal:
        ref history = state.elastic_thermal[0]
        history.committed_rate = history.trial_rate
    if state.material_type == UniMaterialTypeTag.OriginCentered:
        state.origin_centered[0] = state.origin_centered[1]
    if state.material_type == UniMaterialTypeTag.ElasticPPGap:
        state.gap_history[0].commit(state.eps_t, state.sig_t)
    if (
        state.material_type == UniMaterialTypeTag.Pinching4
        or state.material_type == UniMaterialTypeTag.BarSlip
        or state.material_type == UniMaterialTypeTag.ShearPanel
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
    if state.material_type == UniMaterialTypeTag.Concrete07:
        state.concrete07[0] = state.concrete07[1]
    if state.material_type == UniMaterialTypeTag.SteelBRB:
        state.steel_brb[0] = state.steel_brb[1]
    if state.material_type == UniMaterialTypeTag.SteelMP:
        state.steel_mp[0] = state.steel_mp[1]
    if state.material_type in [
        UniMaterialTypeTag.BoucWen,
        UniMaterialTypeTag.BoucWenOriginal,
        UniMaterialTypeTag.BWBN,
        UniMaterialTypeTag.DegradingPinchedBW,
        UniMaterialTypeTag.BoucWenInfill,
    ]:
        state.bouc_wen[0] = state.bouc_wen[1]
    if state.material_type == UniMaterialTypeTag.SelfCentering:
        state.self_centering[0] = state.self_centering[1]
    if state.material_type == UniMaterialTypeTag.HystereticSM:
        state.hysteretic_sm[0].commit()
    if (
        state.material_type == UniMaterialTypeTag.IMKBilin
        or state.material_type == UniMaterialTypeTag.IMKPinching
        or state.material_type == UniMaterialTypeTag.IMKPeakOriented
    ):
        state.imk[0].commit()
    state.wall_history.commit()
    if len(state.mod_imk_pinching) != 0:
        state.mod_imk_pinching[0] = state.mod_imk_pinching[1]
        state.mod_imk_pinching_has_commit = True
    if len(state.imk_peak_history) != 0:
        state.imk_peak_history[0] = state.imk_peak_history[1]
        state.imk_peak_has_commit = True
    if state.material_type in [
        UniMaterialTypeTag.Steel01,
        UniMaterialTypeTag.Steel02,
        UniMaterialTypeTag.ElasticPP,
        UniMaterialTypeTag.Concrete01,
    ]:
        state.response_energy += 0.5 * (state.sig_c + state.sig_t) * (state.eps_t - state.eps_c)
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
    if state.material_type == UniMaterialTypeTag.PyUCLA:
        return
    if len(state.concrete_zbh):
        state.concrete_zbh[0].trial = state.concrete_zbh[0].committed
    if len(state.td_concrete) != 0:
        state.td_concrete[0].revert()
    if len(state.creep_wrapper):
        state.creep_wrapper[0].revert()
    if len(state.steel_z01):
        state.steel_z01[0].revert()
    if len(state.concrete_z01):
        state.concrete_z01[0].revert()
    if state.material_type == UniMaterialTypeTag.Steel03:
        state.steel03[1] = state.steel03[0]
    if state.material_type == UniMaterialTypeTag.Steel2:
        state.steel2[1] = state.steel2[0]
    if state.material_type == UniMaterialTypeTag.BoucWenInfill:
        state.bouc_wen[1].maximum_strain = state.bouc_wen[0].maximum_strain
        return
    if state.material_type == UniMaterialTypeTag.ResilienceLow:
        return
    if state.material_type == UniMaterialTypeTag.ResilienceHR:
        state.resilience_hr[1].mode = state.resilience_hr[0].mode
    if state.material_type == UniMaterialTypeTag.ASDSMA3K:
        state.asd_sma[1] = state.asd_sma[0]
    if state.material_type == UniMaterialTypeTag.ConcretewBeta:
        state.concrete_beta[1] = state.concrete_beta[0]
    if state.material_type == UniMaterialTypeTag.ConcreteD:
        state.concrete_d[1] = state.concrete_d[0]
        state.sig_t = state.sig_c
        state.tangent_t = state.tangent_c
        return
    if state.material_type == UniMaterialTypeTag.SteelFractureDI:
        ref trial = state.steel_fracture_di[1]
        var compression_force = trial.compression_force
        trial = state.steel_fracture_di[0]
        trial.compression_force = compression_force
        trial.compression_yield = state.steel_fracture_di[0].unloading_zero
    if state.material_type == UniMaterialTypeTag.UVCUniaxial:
        state.uvc_uniaxial[1] = state.uvc_uniaxial[0]
    if state.material_type == UniMaterialTypeTag.AxialSpring:
        state.axial_spring[0].revert()
    if state.material_type == UniMaterialTypeTag.DegradingPinchedBW:
        state.bouc_wen[1].maximum_strain = state.bouc_wen[0].maximum_strain
        return
    if state.fatigue.failed or state.retain_trial_response:
        return
    if state.material_type == UniMaterialTypeTag.Concrete01WithSITC:
        state.sitc[1] = state.sitc[0]
    if state.material_type == UniMaterialTypeTag.SimpleFracture:
        state.fracture[0].revert()
    if state.material_type == UniMaterialTypeTag.GNG:
        state.eps_t = state.eps_c
        return
    if state.material_type == UniMaterialTypeTag.ElasticThermal:
        ref history = state.elastic_thermal[0]
        history.trial_rate = history.committed_rate
        state.eps_t = state.eps_c
        var response = history.response(state.eps_t, False)
        state.sig_t = response[0]
        state.tangent_t = response[1]
        return
    if state.material_type == UniMaterialTypeTag.BoucWenOriginal:
        state.eps_t = state.eps_c
        state.bouc_wen[1] = state.bouc_wen[0]
        return
    if state.material_type == UniMaterialTypeTag.OriginCentered:
        state.origin_centered[1] = state.origin_centered[0]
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
        or state.material_type == UniMaterialTypeTag.ShearPanel
    ):
        state.pinching4[0].revert()
    if state.material_type == UniMaterialTypeTag.ReinforcingSteel:
        state.reinforcing_steel[0].revert()
    if state.material_type == UniMaterialTypeTag.Concrete04:
        state.concrete04[1] = state.concrete04[0]
    if len(state.kikuchi_aiken):
        state.kikuchi_aiken[0].trial = state.kikuchi_aiken[0].committed
    if len(state.ecc01):
        state.ecc01[1] = state.ecc01[0]
    if len(state.spsw02):
        state.spsw02[0].trial = state.spsw02[0].committed
    if state.material_type == UniMaterialTypeTag.ConcreteSakaiKawashima:
        state.eps_t = 0.0
        state.tangent_t = state.tangent_c
        return
    if len(state.frcc):
        state.frcc[0].trial = state.frcc[0].committed
    if len(state.asd_concrete_1d):
        state.asd_concrete_1d[0].revert()
    if len(state.limit_state):
        state.limit_state[0].trial = state.limit_state[0].committed
        state.limit_state[0].raw_strain = state.limit_state[0].raw_strain_committed
        state.limit_state[0].raw_stress = state.limit_state[0].raw_stress_committed
    if len(state.pinching_limit_state):
        state.pinching_limit_state[0].trial = state.pinching_limit_state[0].committed
    if len(state.asd_steel_1d):
        state.asd_steel_1d[0].revert()
        if len(state.asd_steel_buckling):
            state.asd_steel_buckling[0].revert()
    if len(state.gmg_cyclic_concrete):
        state.gmg_cyclic_concrete[0].revert()
    if len(state.oo_hysteretic):
        state.oo_hysteretic[0].revert()
    if len(state.sl_model):
        state.sl_model[0].revert()
    if len(state.masonry):
        state.masonry[0].revert()
    if len(state.dowel_type):
        state.dowel_type[0].revert()
    if len(state.frp_confined_concrete02):
        ref history = state.frp_confined_concrete02[0]
        history.revert()
        var response = history.response()
        state.eps_t = response[0]
        state.sig_t = response[1]
        state.tangent_t = response[2]
        return
    if len(state.dodd_restr):
        state.dodd_restr[0].trial = state.dodd_restr[0].committed
    if len(state.steel_drc):
        state.steel_drc[0].revert()
    if len(state.snap_cyclic):
        ref history = state.snap_cyclic[0]
        history.revert()
        state.eps_t = history.trial.displacement
        state.sig_t, state.tangent_t = history.response(history.trial)
        state.eps_c = history.committed.displacement
        state.sig_c, state.tangent_c = history.response(history.committed)
        return
    if len(state.snap_bilinear):
        ref history = state.snap_bilinear[0]
        history.revert()
        state.eps_t = history.trial.strain
        state.sig_t = history.trial.stress
        state.tangent_t = history.trial.tangent
        state.eps_c = history.committed.strain
        state.sig_c = history.committed.stress
        state.tangent_c = history.committed.tangent
        return
    if len(state.smooth_ps_concrete):
        state.smooth_ps_concrete[1] = state.smooth_ps_concrete[0]
    if len(state.saws):
        state.saws[1] = state.saws[0]
    if len(state.bond_sp01):
        state.bond_sp01[1] = state.bond_sp01[0]
    if state.material_type == UniMaterialTypeTag.Concrete06:
        state.concrete06[1] = state.concrete06[0]
    if state.material_type == UniMaterialTypeTag.Steel4:
        state.steel4[0].revert()
    if state.material_type == UniMaterialTypeTag.HystereticSM:
        state.hysteretic_sm[0].revert()
    if (
        state.material_type == UniMaterialTypeTag.IMKBilin
        or state.material_type == UniMaterialTypeTag.IMKPinching
        or state.material_type == UniMaterialTypeTag.IMKPeakOriented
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
    if state.material_type == UniMaterialTypeTag.ContinuumJ2:
        state.continuum_j2[1] = state.continuum_j2[0]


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
    if state.material_type == UniMaterialTypeTag.PathIndependent:
        return False
    if len(state.ductile_fracture):
        ref fracture = state.ductile_fracture[0]
        fracture.commit()
        state.sig_t, state.tangent_t = fracture.stress_tangent()
        var failed = fracture.failed
        if failed:
            state.damping_tangent = 0.0
        _commit_point[keep_fatigue_stress](state)
        return not failed
    _commit_point[keep_fatigue_stress](state)
    return True


def _revert_material_point(mut state: UniMaterialPointState) -> Bool:
    if len(state.ductile_fracture) and state.ductile_fracture[0].failed:
        return False
    if state.min_max:
        ref limits = state.min_max.value()
        if limits.committed_failed:
            return False
        if limits.trial_failed:
            limits.restore_response(state.sig_t, state.tangent_t)
            _revert_point(state)
            limits.hide_response(state.sig_t, state.tangent_t)
            return state.material_type != UniMaterialTypeTag.PathIndependent
    _revert_point(state)
    return state.material_type != UniMaterialTypeTag.PathIndependent


def _classify_point(state: UniMaterialState) -> Int:
    """Return the material tag of a plain simple point, else `UniPointKind.Generic`.

    A plain point has no wrapper or element-owned history, so the generic
    commit and revert reduce to copying its own history. The history fields its
    material never writes must already match, so skipping their copies cannot
    change the state.

    The result is cached in `point_kind` on the first commit or revert, so the
    check above holds only while each listed material's trial update writes the
    shared response (`eps`, `sig`, `tangent`, `eps_p`, `alpha`) and its own
    history group alone: the `s2_` fields for Steel01 and Steel02,
    `min_strain`, `end_strain` and `unload_slope` for Concrete01, and the `c2_`
    fields for Concrete02. A material whose trial update writes another kind's
    history fields, as Steel01's isotropic hardening writes the `s2_` fields,
    must be added to that group here and in `_commit_plain_point` and
    `_revert_plain_point`, or its commits would drop the write.
    `tests/mojo/test_uniaxial_commit_dispatch.mojo` compares every field with
    the generic path.
    """
    if not uniaxial_revert_restores_step(state):
        return UniPointKind.Generic
    var kind = state.material_type
    var unused_match = (
        state.coulomb_flips == 0
        and _same_bits(state.vd_vel_t, state.vd_vel_c)
        and _same_bits(state.vd_pugr_t, state.vd_pugr_c)
        and _same_bits(state.vd_nugr_t, state.vd_nugr_c)
        and _same_bits(state.hysteretic_t.strain_max, state.hysteretic_c.strain_max)
        and _same_bits(state.hysteretic_t.strain_min, state.hysteretic_c.strain_min)
        and _same_bits(state.hysteretic_t.unload_positive, state.hysteretic_c.unload_positive)
        and _same_bits(state.hysteretic_t.unload_negative, state.hysteretic_c.unload_negative)
        and _same_bits(state.hysteretic_t.energy, state.hysteretic_c.energy)
        and state.hysteretic_t.direction == state.hysteretic_c.direction
    )
    if kind != UniMaterialTypeTag.Concrete01:
        unused_match = (
            unused_match
            and _same_bits(state.min_strain_t, state.min_strain_c)
            and _same_bits(state.end_strain_t, state.end_strain_c)
            and _same_bits(state.unload_slope_t, state.unload_slope_c)
        )
    if kind != UniMaterialTypeTag.Steel01 and kind != UniMaterialTypeTag.Steel02:
        unused_match = (
            unused_match
            and _same_bits(state.s2_epsmin_t, state.s2_epsmin_c)
            and _same_bits(state.s2_epsmax_t, state.s2_epsmax_c)
            and _same_bits(state.s2_epspl_t, state.s2_epspl_c)
            and _same_bits(state.s2_epss0_t, state.s2_epss0_c)
            and _same_bits(state.s2_sigs0_t, state.s2_sigs0_c)
            and _same_bits(state.s2_epsr_t, state.s2_epsr_c)
            and _same_bits(state.s2_sigr_t, state.s2_sigr_c)
            and state.s2_kon_t == state.s2_kon_c
        )
    if kind != UniMaterialTypeTag.Concrete02:
        unused_match = (
            unused_match
            and _same_bits(state.c2_ecmin_t, state.c2_ecmin_c)
            and _same_bits(state.c2_dept_t, state.c2_dept_c)
        )
    return kind if unused_match else UniPointKind.Generic


@always_inline
def _point_kind(mut state: UniMaterialState) -> Int:
    if state.point_kind == UniPointKind.Unclassified:
        state.point_kind = _classify_point(state)
    return state.point_kind


@always_inline
def _commit_plain_point(mut state: UniMaterialState, kind: Int):
    # The generic commit of these materials, without the wrapper checks.
    if kind != UniMaterialTypeTag.Elastic and kind != UniMaterialTypeTag.Concrete02:
        state.response_energy += 0.5 * (state.sig_c + state.sig_t) * (state.eps_t - state.eps_c)
    state.eps_c = state.eps_t
    state.sig_c = state.sig_t
    state.tangent_c = state.tangent_t
    state.eps_p_c = state.eps_p_t
    state.alpha_c = state.alpha_t
    if kind == UniMaterialTypeTag.Steel02 or kind == UniMaterialTypeTag.Steel01:
        state.s2_epsmin_c = state.s2_epsmin_t
        state.s2_epsmax_c = state.s2_epsmax_t
        state.s2_epspl_c = state.s2_epspl_t
        state.s2_epss0_c = state.s2_epss0_t
        state.s2_sigs0_c = state.s2_sigs0_t
        state.s2_epsr_c = state.s2_epsr_t
        state.s2_sigr_c = state.s2_sigr_t
        state.s2_kon_c = state.s2_kon_t
    elif kind == UniMaterialTypeTag.Concrete01:
        state.min_strain_c = state.min_strain_t
        state.end_strain_c = state.end_strain_t
        state.unload_slope_c = state.unload_slope_t
    elif kind == UniMaterialTypeTag.Concrete02:
        state.c2_ecmin_c = state.c2_ecmin_t
        state.c2_dept_c = state.c2_dept_t


@always_inline
def _revert_plain_point(mut state: UniMaterialState, kind: Int):
    # The generic revert of these materials, without the wrapper checks.
    state.eps_t = state.eps_c
    state.sig_t = state.sig_c
    state.tangent_t = state.tangent_c
    state.eps_p_t = state.eps_p_c
    state.alpha_t = state.alpha_c
    if kind == UniMaterialTypeTag.Steel02 or kind == UniMaterialTypeTag.Steel01:
        state.s2_epsmin_t = state.s2_epsmin_c
        state.s2_epsmax_t = state.s2_epsmax_c
        state.s2_epspl_t = state.s2_epspl_c
        state.s2_epss0_t = state.s2_epss0_c
        state.s2_sigs0_t = state.s2_sigs0_c
        state.s2_epsr_t = state.s2_epsr_c
        state.s2_sigr_t = state.s2_sigr_c
        state.s2_kon_t = state.s2_kon_c
    elif kind == UniMaterialTypeTag.Concrete01:
        state.min_strain_t = state.min_strain_c
        state.end_strain_t = state.end_strain_c
        state.unload_slope_t = state.unload_slope_c
    elif kind == UniMaterialTypeTag.Concrete02:
        state.c2_ecmin_t = state.c2_ecmin_c
        state.c2_dept_t = state.c2_dept_c
    state.damping_tangent = 0.0


def uniaxial_commit[keep_fatigue_stress: Bool = False](mut state: UniMaterialState):
    if state.trial_only:
        return
    var kind = _point_kind(state)
    if kind != UniPointKind.Generic:
        _commit_plain_point(state, kind)
        return
    if len(state.bearing_history) != 0:
        state.bearing_history[0].commit()
    if state.gate_gap:
        state.gate_gap.value()[1] = state.gate_gap.value()[0]
    if len(state.component) != 0:
        state.component[1] = state.component[0]
        state.component[3] = state.component[2]
    if len(state.gnl_beam) != 0:
        state.gnl_beam[1] = state.gnl_beam[0].copy()
        state.gnl_beam[3] = state.gnl_beam[2].copy()
        return
    if len(state.py_macro) != 0:
        state.py_macro[0].commit()
        return
    if len(state.fsam) != 0:
        _commit_fsam(state)
        return
    if state.coupled_force and state.eps_t != 0.0 and state.sig_t != 0.0:
        ref force = state.coupled_force.value()
        force.committed = force.trial
    if state.asd_steel_slip and state.components:
        var history = state.asd_steel_1d[0]
        ref definitions = state.asd_steel_slip.value()[]
        if len(state.asd_steel_buckling):
            state.asd_steel_buckling[0].commit_with_slip(
                history, definitions, state.components.value(), 0
            )
        else:
            _asd_steel_slip_prepare_commit(history, definitions, state.components.value(), 0)
        state.asd_steel_1d[0] = history
    if _commit_material_point[keep_fatigue_stress](state) and state.components:
        ref children = state.components.value()
        if state.material_type != UniMaterialTypeTag.TensionOnly or children[0].sig_t >= 0.0:
            _commit_composite_children(children, 0, len(children))
        if state.material_type == UniMaterialTypeTag.TensionOnly:
            state.sync_tension_only(children[0].tension_only_response())
        ref child = children[0]
        _refresh_wrapped_response(
            state, child.eps_t, child.sig_t, child.tangent_t, child.damping_tangent, True
        )


def _commit_composite_children(mut children: List[UniMaterialLeafState], start: Int, end: Int):
    var i = start
    while i < end:
        var next = i + 1 + children[i].descendants
        if children[i].asd_steel_slip and next > i + 1:
            var history = children[i].asd_steel_1d[0]
            var definitions = children[i].asd_steel_slip.value()
            if len(children[i].asd_steel_buckling):
                var buckling = children[i].asd_steel_buckling[0]
                buckling.commit_with_slip(history, definitions[], children, i + 1)
                children[i].asd_steel_buckling[0] = buckling
            else:
                _asd_steel_slip_prepare_commit(history, definitions[], children, i + 1)
            children[i].asd_steel_1d[0] = history
        if _commit_material_point(children[i]) and next > i + 1:
            var tension_only = children[i].material_type == UniMaterialTypeTag.TensionOnly
            if not tension_only or children[i + 1].sig_t >= 0.0:
                _commit_composite_children(children, i + 1, next)
            if tension_only:
                var response = children[i + 1].tension_only_response()
                children[i].sync_tension_only(response)
            ref child = children[i + 1]
            _refresh_wrapped_response(
                children[i], child.eps_t, child.sig_t, child.tangent_t, child.damping_tangent, True
            )
        i = next


def _refresh_wrapped_response(
    mut state: UniMaterialPointState,
    strain: Float64,
    stress: Float64,
    tangent: Float64,
    damping: Float64 = 0.0,
    after_commit: Bool = False,
):
    if state.min_max and state.min_max.value().trial_failed:
        return
    if len(state.ductile_fracture):
        ref fracture = state.ductile_fracture[0]
        fracture.child_stress = stress
        fracture.child_tangent = tangent
        state.eps_t = strain
        state.sig_t, state.tangent_t = fracture.stress_tangent()
        state.damping_tangent = 0.0 if fracture.failed else damping
        if after_commit:
            state.eps_c = state.eps_t
            state.sig_c = state.sig_t
            state.tangent_c = state.tangent_t
        return
    if state.material_type in [UniMaterialTypeTag.Multiplier, UniMaterialTypeTag.PathIndependent]:
        state.eps_t = strain
        state.sig_t = state.multiplier * stress
        state.tangent_t = state.multiplier * tangent
    if state.material_type == UniMaterialTypeTag.Penalty:
        state.eps_t = strain
        state.sig_t = stress + state.multiplier * strain if state.penalty_add_stress else stress
        state.tangent_t = tangent + state.multiplier
        state.damping_tangent = damping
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
        # ElasticMaterial::revertToLastCommit keeps its last trial strain.
        var keep_slip_trial = material_type == UniMaterialTypeTag.ASDSteel1D and children[
            i
        ].material_type in [UniMaterialTypeTag.Elastic, UniMaterialTypeTag.ElasticMultiLinear]
        if not keep_slip_trial and _revert_material_point(children[i]) and next > i + 1:
            var child_type = children[i].material_type
            _revert_composite_children(children, i + 1, next, child_type)
            if child_type == UniMaterialTypeTag.TensionOnly and (
                not children[i].min_max or not children[i].min_max.value().trial_failed
            ):
                var response = children[i + 1].tension_only_response()
                children[i].sync_tension_only(response)
            ref child = children[i + 1]
            _refresh_wrapped_response(
                children[i], child.eps_t, child.sig_t, child.tangent_t, child.damping_tangent
            )
        if material_type == UniMaterialTypeTag.Series:
            ref child = children[i]
            child.series_input = SeriesComponentHistory(
                child.eps_t, child.sig_t, _series_flexibility(child.tangent_t)
            )
        i = next


def uniaxial_revert_trial(mut state: UniMaterialState):
    if state.trial_only:
        return
    var kind = _point_kind(state)
    if kind != UniPointKind.Generic:
        _revert_plain_point(state, kind)
        return
    if state.gate_gap:
        state.gate_gap.value()[0] = state.gate_gap.value()[1]
    if len(state.component) != 0:
        state.component[0] = state.component[1]
        state.component[2] = state.component[3]
    if len(state.gnl_beam) != 0:
        state.gnl_beam[0] = state.gnl_beam[1].copy()
        state.gnl_beam[2] = state.gnl_beam[3].copy()
        return
    if len(state.py_macro) != 0:
        state.py_macro[0].revert()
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
        _refresh_wrapped_response(
            state, child.eps_t, child.sig_t, child.tangent_t, child.damping_tangent
        )


@always_inline
def _same_bits(a: Float64, b: Float64) -> Bool:
    return bitcast[DType.uint64](a) == bitcast[DType.uint64](b)


def uniaxial_revert_restores_step(state: UniMaterialState) -> Bool:
    """Whether `uniaxial_revert_trial` can stand in for a step-base copy of `state`.

    True for a plain Elastic, Steel01, Steel02, Concrete01 or Concrete02 state
    with no wrapper or element-owned history: their trial update writes only
    trial fields that revert resets. The step base must hold a state whose
    trial fields equal its committed fields, which `uniaxial_revert_is_identity`
    checks when the base is saved. Then reverting returns these materials to the
    saved state. The OpenSees `revertToLastCommit` of Steel01, Steel02,
    Concrete01 and Concrete02 resets the same history. ElasticMaterial keeps its
    trial strain there, but Strut's Elastic revert already resets it, and the
    step base held the committed value. Materials that keep a trial field on
    revert, such as the trial tangent of Hysteretic and ElasticPP, and every
    wrapper or element-owned history, keep the copy. `_classify_point` also
    dispatches commit and revert on the material tag only for states that pass.
    """
    if state.trial_only or state.retain_trial_tangent or state.retain_trial_response:
        return False
    if state.material_type not in [
        UniMaterialTypeTag.Elastic,
        UniMaterialTypeTag.Steel01,
        UniMaterialTypeTag.Steel02,
        UniMaterialTypeTag.Concrete01,
        UniMaterialTypeTag.Concrete02,
    ]:
        return False
    if (
        state.components
        or state.min_max
        or state.ratchet
        or state.coupled_force
        or state.gate_gap
        or state.asd_steel_slip
        or state.fsam_components
        or state.fatigue.params.enabled
    ):
        return False
    return (
        len(state.bearing_history) == 0
        and len(state.component) == 0
        and len(state.gnl_beam) == 0
        and len(state.py_macro) == 0
        and len(state.fsam) == 0
        and len(state.ductile_fracture) == 0
        and len(state.steel02_fatigue) == 0
        and len(state.wall_history.concrete) == 0
        and len(state.wall_history.steel) == 0
        and not state.has_py_tz_qz
    )


def uniaxial_revert_is_identity(state: UniMaterialState) -> Bool:
    """Whether reverting leaves `state` bit for bit unchanged.

    Only meaningful for states that `uniaxial_revert_restores_step` accepts.
    """
    return (
        _same_bits(state.eps_t, state.eps_c)
        and _same_bits(state.sig_t, state.sig_c)
        and _same_bits(state.tangent_t, state.tangent_c)
        and _same_bits(state.eps_p_t, state.eps_p_c)
        and _same_bits(state.alpha_t, state.alpha_c)
        and _same_bits(state.min_strain_t, state.min_strain_c)
        and _same_bits(state.end_strain_t, state.end_strain_c)
        and _same_bits(state.unload_slope_t, state.unload_slope_c)
        and _same_bits(state.s2_epsmin_t, state.s2_epsmin_c)
        and _same_bits(state.s2_epsmax_t, state.s2_epsmax_c)
        and _same_bits(state.s2_epspl_t, state.s2_epspl_c)
        and _same_bits(state.s2_epss0_t, state.s2_epss0_c)
        and _same_bits(state.s2_sigs0_t, state.s2_sigs0_c)
        and _same_bits(state.s2_epsr_t, state.s2_epsr_c)
        and _same_bits(state.s2_sigr_t, state.s2_sigr_c)
        and state.s2_kon_t == state.s2_kon_c
        and _same_bits(state.c2_ecmin_t, state.c2_ecmin_c)
        and _same_bits(state.c2_dept_t, state.c2_dept_c)
        and _same_bits(state.vd_vel_t, state.vd_vel_c)
        and _same_bits(state.vd_pugr_t, state.vd_pugr_c)
        and _same_bits(state.vd_nugr_t, state.vd_nugr_c)
        and _same_bits(state.damping_tangent, 0.0)
        and state.coulomb_flips == 0
        and _same_bits(state.hysteretic_t.strain_max, state.hysteretic_c.strain_max)
        and _same_bits(state.hysteretic_t.strain_min, state.hysteretic_c.strain_min)
        and _same_bits(state.hysteretic_t.unload_positive, state.hysteretic_c.unload_positive)
        and _same_bits(state.hysteretic_t.unload_negative, state.hysteretic_c.unload_negative)
        and _same_bits(state.hysteretic_t.energy, state.hysteretic_c.energy)
        and state.hysteretic_t.direction == state.hysteretic_c.direction
    )


def uniaxial_commit_all(mut states: List[UniMaterialState]):
    for i in range(len(states)):
        ref state = states[i]
        uniaxial_commit(state)


def uniaxial_revert_trial_all(mut states: List[UniMaterialState]):
    for i in range(len(states)):
        ref state = states[i]
        uniaxial_revert_trial(state)
