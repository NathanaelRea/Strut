# Constitutive equations from OpenSees 3.8.0 GMG_CyclicReinforcedConcrete.cpp.
# R. Ghorbani, UTSA, 2022. See the OpenSees COPYRIGHT file for terms.
from std.math import acos, cos, isnan, pow, sqrt


def _minimum(left: Float64, right: Float64) -> Float64:
    return right if isnan(left) else left if isnan(right) else min(left, right)


def _maximum(left: Float64, right: Float64) -> Float64:
    return right if isnan(left) else left if isnan(right) else max(left, right)


struct GMGConcreteProperties(ImplicitlyCopyable, Movable):
    var elastic_positive: Float64
    var elastic_negative: Float64
    var yield_positive: Float64
    var yield_negative: Float64
    var cap_force_positive: Float64
    var cap_force_negative: Float64
    var cap_strain_positive: Float64
    var cap_strain_negative: Float64
    var softening_positive: Float64
    var softening_negative: Float64
    var residual_positive: Float64
    var residual_negative: Float64
    var ultimate_positive: Float64
    var ultimate_negative: Float64
    var alpha_er_post_yielding: Float64
    var beta_er_post_yielding: Float64
    var alpha_er_post_capping: Float64
    var beta_er_post_capping: Float64
    var er_post_yielding: Float64
    var er_post_capping: Float64
    var kun_post_yielding: Float64
    var kun_post_capping: Float64
    var kr_post_yielding: Float64
    var kr_post_capping: Float64
    var delta_ratio_max_hard: Float64
    var ref_energy_coe: Float64
    var c1: Float64
    var c2: Float64
    var c3: Float64
    var solpe_post_yielding: Float64
    var solpe_post_capping: Float64

    def __init__(out self, values: List[Float64]):
        self.elastic_positive = values[0]
        self.elastic_negative = values[1]
        self.yield_positive = values[2]
        self.yield_negative = values[3]
        self.cap_force_positive = values[4]
        self.cap_force_negative = values[5]
        self.cap_strain_positive = values[6]
        self.cap_strain_negative = values[7]
        self.softening_positive = values[8]
        self.softening_negative = values[9]
        self.residual_positive = values[10]
        self.residual_negative = values[11]
        self.ultimate_positive = values[12]
        self.ultimate_negative = values[13]
        self.alpha_er_post_yielding = values[14]
        self.beta_er_post_yielding = values[15]
        self.alpha_er_post_capping = values[16]
        self.beta_er_post_capping = values[17]
        self.er_post_yielding = values[18]
        self.er_post_capping = values[19]
        self.kun_post_yielding = values[20]
        self.kun_post_capping = values[21]
        self.kr_post_yielding = values[22]
        self.kr_post_capping = values[23]
        self.delta_ratio_max_hard = values[24]
        self.ref_energy_coe = values[25]
        self.c1 = values[26]
        self.c2 = values[27]
        self.c3 = values[28]
        self.solpe_post_yielding = values[29]
        self.solpe_post_capping = values[30]


struct GMGConcretePoint(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64
    var tangent: Float64
    var epos: Float64
    var eneg: Float64
    var in_cyc_fac: Float64
    var in_cyc_fac_6: Float64
    var in_cyc_fac_7: Float64
    var in_cyc_fac_neg_6: Float64
    var in_cyc_fac_neg_7: Float64
    var kon: Int
    var trig: Int
    var damage_active: Int
    var hardening_damage_active: Int
    var hardening_strength_damage_active: Int
    var flagstop: Int
    var flagcap: Int
    var dpeakmax: Float64
    var dpeakmax_inner: Float64
    var dpeakmax_inner_inner: Float64
    var dpealmax_bench: Float64
    var ffmax_inner_inner: Float64
    var fouter_np_max: Float64
    var ffmin_inner: Float64
    var ffmin_inner_inner: Float64
    var fouter_pn_min: Float64
    var dpeakmin: Float64
    var dpeakmin_inner: Float64
    var dpeakmin_inner_inner: Float64
    var dpeakmin_bench: Float64
    var ffmin: Float64
    var ffmax: Float64
    var ffmax_inner: Float64
    var spos: Float64
    var sneg: Float64
    var foffpos: Float64
    var foffneg: Float64
    var dmg_spos: Float64
    var dmg_sneg: Float64
    var alpha: Float64
    var et: Float64
    var ec: Float64
    var eposnorm: Float64
    var enegnorm: Float64
    var drespos: Float64
    var dresneg: Float64
    var dppos: Float64
    var dpneg: Float64
    var maximum_strain: Float64
    var minimum_strain: Float64
    var state_flag: Int
    var d12: Float64
    var f12: Float64
    var d_12: Float64
    var f_12: Float64
    var d12neg: Float64
    var f12neg: Float64
    var d_12neg: Float64
    var f_12neg: Float64
    var d2: Float64
    var f2: Float64
    var d_2: Float64
    var f_2: Float64
    var d2neg: Float64
    var f2neg: Float64
    var d_2neg: Float64
    var f_2neg: Float64
    var d3: Float64
    var f3: Float64
    var d_3: Float64
    var f_3: Float64
    var d3neg: Float64
    var f3neg: Float64
    var d_3neg: Float64
    var f_3neg: Float64
    var strain_increment: Float64
    var dmg_counter: Float64
    var benchmark56_up: Float64
    var benchmark56_down: Float64
    var benchmark_neg_56_up: Float64
    var benchmark_neg_56_down: Float64
    var benchmark67_up: Float64
    var benchmark67_down: Float64
    var benchmark_neg_67_up: Float64
    var benchmark_neg_67_down: Float64
    var spos_pos: Float64
    var sneg_pos: Float64
    var et_pos: Float64
    var ec_pos: Float64
    var spos_neg: Float64
    var sneg_neg: Float64
    var et_neg: Float64
    var ec_neg: Float64
    var epos_pos: Float64
    var eneg_neg: Float64
    var et_hard: Float64
    var ec_hard: Float64
    var spos_hard: Float64
    var sneg_hard: Float64
    var spos_pos_hard: Float64
    var sneg_pos_hard: Float64
    var et_pos_hard: Float64
    var ec_pos_hard: Float64
    var spos_neg_hard: Float64
    var sneg_neg_hard: Float64
    var et_neg_hard: Float64
    var ec_neg_hard: Float64
    var epos_pos_hard: Float64
    var eneg_neg_hard: Float64
    var epos_hard: Float64
    var eneg_hard: Float64
    var eposnorm_hard: Float64
    var enegnorm_hard: Float64
    var delta_pos_hard: Float64
    var delta_neg_hard: Float64
    var alpha_pos: Float64
    var alpha_neg: Float64
    var slope_pos: Float64
    var intcpt_slope_pos: Float64
    var r_dcapneg: Float64
    var r_dresneg: Float64
    var r_drespos: Float64
    var slope_neg: Float64
    var intcpt_slope_neg: Float64
    var intcpt_deg_pos: Float64
    var intcpt_deg_neg: Float64
    var intcpt_res_pos: Float64
    var intcpt_res_neg: Float64
    var intcpt_xaxis_pos: Float64
    var intcpt_xaxis_neg: Float64
    var r_dypos: Float64
    var r_fypos: Float64
    var r_fcappos: Float64
    var r_fyneg: Float64
    var r_dyneg: Float64
    var r_fcapneg: Float64
    var r_frespos: Float64
    var r_fresneg: Float64
    var r_kdegneg: Float64
    var r_kdegpos: Float64
    var r_dcappos: Float64

    def __init__(out self):
        self.strain = 0.0
        self.stress = 0.0
        self.tangent = 0.0
        self.epos = 0.0
        self.eneg = 0.0
        self.in_cyc_fac = 0.0
        self.in_cyc_fac_6 = 0.0
        self.in_cyc_fac_7 = 0.0
        self.in_cyc_fac_neg_6 = 0.0
        self.in_cyc_fac_neg_7 = 0.0
        self.kon = 0
        self.trig = 0
        self.damage_active = 0
        self.hardening_damage_active = 0
        self.hardening_strength_damage_active = 0
        self.flagstop = 0
        self.flagcap = 0
        self.dpeakmax = 0.0
        self.dpeakmax_inner = 0.0
        self.dpeakmax_inner_inner = 0.0
        self.dpealmax_bench = 0.0
        self.ffmax_inner_inner = 0.0
        self.fouter_np_max = 0.0
        self.ffmin_inner = 0.0
        self.ffmin_inner_inner = 0.0
        self.fouter_pn_min = 0.0
        self.dpeakmin = 0.0
        self.dpeakmin_inner = 0.0
        self.dpeakmin_inner_inner = 0.0
        self.dpeakmin_bench = 0.0
        self.ffmin = 0.0
        self.ffmax = 0.0
        self.ffmax_inner = 0.0
        self.spos = 0.0
        self.sneg = 0.0
        self.foffpos = 0.0
        self.foffneg = 0.0
        self.dmg_spos = 0.0
        self.dmg_sneg = 0.0
        self.alpha = 0.0
        self.et = 0.0
        self.ec = 0.0
        self.eposnorm = 0.0
        self.enegnorm = 0.0
        self.drespos = 0.0
        self.dresneg = 0.0
        self.dppos = 0.0
        self.dpneg = 0.0
        self.maximum_strain = 0.0
        self.minimum_strain = 0.0
        self.state_flag = 0
        self.d12 = 0.0
        self.f12 = 0.0
        self.d_12 = 0.0
        self.f_12 = 0.0
        self.d12neg = 0.0
        self.f12neg = 0.0
        self.d_12neg = 0.0
        self.f_12neg = 0.0
        self.d2 = 0.0
        self.f2 = 0.0
        self.d_2 = 0.0
        self.f_2 = 0.0
        self.d2neg = 0.0
        self.f2neg = 0.0
        self.d_2neg = 0.0
        self.f_2neg = 0.0
        self.d3 = 0.0
        self.f3 = 0.0
        self.d_3 = 0.0
        self.f_3 = 0.0
        self.d3neg = 0.0
        self.f3neg = 0.0
        self.d_3neg = 0.0
        self.f_3neg = 0.0
        self.strain_increment = 0.0
        self.dmg_counter = 0.0
        self.benchmark56_up = 0.0
        self.benchmark56_down = 0.0
        self.benchmark_neg_56_up = 0.0
        self.benchmark_neg_56_down = 0.0
        self.benchmark67_up = 0.0
        self.benchmark67_down = 0.0
        self.benchmark_neg_67_up = 0.0
        self.benchmark_neg_67_down = 0.0
        self.spos_pos = 0.0
        self.sneg_pos = 0.0
        self.et_pos = 0.0
        self.ec_pos = 0.0
        self.spos_neg = 0.0
        self.sneg_neg = 0.0
        self.et_neg = 0.0
        self.ec_neg = 0.0
        self.epos_pos = 0.0
        self.eneg_neg = 0.0
        self.et_hard = 0.0
        self.ec_hard = 0.0
        self.spos_hard = 0.0
        self.sneg_hard = 0.0
        self.spos_pos_hard = 0.0
        self.sneg_pos_hard = 0.0
        self.et_pos_hard = 0.0
        self.ec_pos_hard = 0.0
        self.spos_neg_hard = 0.0
        self.sneg_neg_hard = 0.0
        self.et_neg_hard = 0.0
        self.ec_neg_hard = 0.0
        self.epos_pos_hard = 0.0
        self.eneg_neg_hard = 0.0
        self.epos_hard = 0.0
        self.eneg_hard = 0.0
        self.eposnorm_hard = 0.0
        self.enegnorm_hard = 0.0
        self.delta_pos_hard = 0.0
        self.delta_neg_hard = 0.0
        self.alpha_pos = 0.0
        self.alpha_neg = 0.0
        self.slope_pos = 0.0
        self.intcpt_slope_pos = 0.0
        self.r_dcapneg = 0.0
        self.r_dresneg = 0.0
        self.r_drespos = 0.0
        self.slope_neg = 0.0
        self.intcpt_slope_neg = 0.0
        self.intcpt_deg_pos = 0.0
        self.intcpt_deg_neg = 0.0
        self.intcpt_res_pos = 0.0
        self.intcpt_res_neg = 0.0
        self.intcpt_xaxis_pos = 0.0
        self.intcpt_xaxis_neg = 0.0
        self.r_dypos = 0.0
        self.r_fypos = 0.0
        self.r_fcappos = 0.0
        self.r_fyneg = 0.0
        self.r_dyneg = 0.0
        self.r_fcapneg = 0.0
        self.r_frespos = 0.0
        self.r_fresneg = 0.0
        self.r_kdegneg = 0.0
        self.r_kdegpos = 0.0
        self.r_dcappos = 0.0


struct GMGConcreteHistory(ImplicitlyCopyable, Movable):
    var properties: GMGConcreteProperties
    var trial: GMGConcretePoint
    var committed: GMGConcretePoint
    var mto_rref: Float64
    var kr_r: Float64
    var krel: Float64
    var ku_r: Float64
    var kun: Float64
    var er: Float64
    var e: Float64
    var x: Float64
    var dirtag: Int
    var fspl: Float64
    var fderspl: Float64
    var dderspl: Float64
    var fouter_pn: Float64
    var fouter_np: Float64
    var ekouter_pn: Float64
    var ekouter_np: Float64
    var finner: Float64
    var ekinner: Float64
    var dypos: Float64
    var dyneg: Float64
    var d_upos: Float64
    var d_uneg: Float64
    var dpcpos: Float64
    var dpcneg: Float64
    var ahardpos: Float64
    var ahardneg: Float64
    var adegpos: Float64
    var adegneg: Float64
    var ed0pos: Float64
    var ed0neg: Float64
    var ed1pos: Float64
    var ed1neg: Float64
    var delta_d: Float64
    var cdelta_d: Float64
    var ed0neg_hard: Float64
    var ed0pos_hard: Float64
    var ed1pos_hard: Float64
    var ed1neg_hard: Float64
    var ben_mark: Float64
    var ratio: Float64
    var cratio: Float64

    def __init__(out self, values: List[Float64]):
        self.properties = GMGConcreteProperties(values)
        self.trial = GMGConcretePoint()
        self.committed = GMGConcretePoint()
        self.mto_rref = 0.0
        self.kr_r = 0.0
        self.krel = 0.0
        self.ku_r = 0.0
        self.kun = 0.0
        self.er = 0.0
        self.e = 0.0
        self.x = 0.0
        self.dirtag = 0
        self.fspl = 0.0
        self.fderspl = 0.0
        self.dderspl = 0.0
        self.fouter_pn = 0.0
        self.fouter_np = 0.0
        self.ekouter_pn = 0.0
        self.ekouter_np = 0.0
        self.finner = 0.0
        self.ekinner = 0.0
        self.dypos = 0.0
        self.dyneg = 0.0
        self.d_upos = 0.0
        self.d_uneg = 0.0
        self.dpcpos = 0.0
        self.dpcneg = 0.0
        self.ahardpos = 0.0
        self.ahardneg = 0.0
        self.adegpos = 0.0
        self.adegneg = 0.0
        self.ed0pos = 0.0
        self.ed0neg = 0.0
        self.ed1pos = 0.0
        self.ed1neg = 0.0
        self.delta_d = 0.0
        self.cdelta_d = 0.0
        self.ed0neg_hard = 0.0
        self.ed0pos_hard = 0.0
        self.ed1pos_hard = 0.0
        self.ed1neg_hard = 0.0
        self.ben_mark = 0.0
        self.ratio = 0.0
        self.cratio = 0.0
        self.reset()

    def evaluate(mut self, strain: Float64) -> Tuple[Float64, Float64]:
        self.revert()
        self.trial.strain = strain
        self.trial.strain_increment = self.trial.strain - self.committed.strain
        if (self.trial.strain_increment == 0.0) or (abs(self.trial.strain_increment) > 1.0):
            return (self.trial.stress, self.trial.tangent)
        if self.trial.strain >= self.trial.maximum_strain:
            self.trial.maximum_strain = self.trial.strain
        elif self.trial.strain < self.trial.minimum_strain:
            self.trial.minimum_strain = self.trial.strain
        if self.trial.state_flag == 0:
            self.trial.damage_active = 0
            if self.trial.strain >= 0.0:
                self.trial.stress = self.properties.elastic_positive * self.trial.strain
                self.trial.tangent = self.properties.elastic_positive
                if self.trial.strain >= self.trial.dpeakmax:
                    self.trial.state_flag = 12
                    self.define_backbone()
                    self.trial.stress = (
                        self.trial.slope_pos * self.trial.strain
                    ) + self.trial.intcpt_slope_pos
                    self.trial.tangent = self.trial.slope_pos
            elif self.trial.strain < 0.0:
                self.trial.stress = self.properties.elastic_negative * self.trial.strain
                self.trial.tangent = self.properties.elastic_negative
                if self.trial.strain <= self.trial.dpeakmin:
                    self.trial.state_flag = -12
                    self.define_backbone()
                    self.trial.stress = -(
                        (self.trial.slope_neg * abs(self.trial.strain))
                        - self.trial.intcpt_slope_neg
                    )
                    self.trial.tangent = self.trial.slope_neg
        else:
            self.trial.state_flag = self.next_state()
            if self.trial.state_flag == 1:
                self._case_positive_1()
            elif self.trial.state_flag == -1:
                self._case_negative_1()
            elif self.trial.state_flag == 12:
                self._case_positive_12()
            elif self.trial.state_flag == -12:
                self._case_negative_12()
            elif self.trial.state_flag == 2:
                self._case_positive_2()
            elif self.trial.state_flag == -2:
                self._case_negative_2()
            elif self.trial.state_flag == 3:
                self._case_positive_3()
            elif self.trial.state_flag == -3:
                self._case_negative_3()
            elif self.trial.state_flag == 30:
                self._case_positive_30()
            elif self.trial.state_flag == -30:
                self._case_negative_30()
            elif self.trial.state_flag == 40:
                self._case_positive_40()
            elif self.trial.state_flag == -40:
                self._case_negative_40()
            elif self.trial.state_flag == 31:
                self._case_positive_31()
            elif self.trial.state_flag == 41:
                self._case_positive_41()
            elif self.trial.state_flag == 4:
                self._case_positive_4()
            elif self.trial.state_flag == 5:
                self._case_positive_5()
            elif self.trial.state_flag == 6:
                self._case_positive_6()
            elif self.trial.state_flag == 7:
                self._case_positive_7()
            elif self.trial.state_flag == -4:
                self._case_negative_4()
            elif self.trial.state_flag == -5:
                self._case_negative_5()
            elif self.trial.state_flag == -6:
                self._case_negative_6()
            elif self.trial.state_flag == -7:
                self._case_negative_7()
        return (self.trial.stress, self.trial.tangent)

    def commit(mut self):
        if self.trial.state_flag == 5:
            self.trial.dpeakmin_inner = self.trial.strain
            self.trial.ffmin_inner = self.trial.stress
        if self.trial.state_flag == (-5):
            self.trial.dpeakmax_inner = self.trial.strain
            self.trial.ffmax_inner = self.trial.stress
        if self.trial.state_flag == 6:
            self.trial.dpeakmax_inner_inner = self.trial.strain
            self.trial.ffmax_inner_inner = self.trial.stress
        if self.trial.state_flag == (-6):
            self.trial.dpeakmin_inner_inner = self.trial.strain
            self.trial.ffmin_inner_inner = self.trial.stress
        if self.trial.state_flag == 7:
            self.trial.dpeakmin_inner_inner = self.trial.strain
            self.trial.ffmin_inner_inner = self.trial.stress
        if self.trial.state_flag == (-7):
            self.trial.dpeakmax_inner_inner = self.trial.strain
            self.trial.ffmax_inner_inner = self.trial.stress
        self.cdelta_d = self.delta_d
        self.cratio = self.ratio
        self.committed = self.trial

    def revert(mut self):
        self.trial = self.committed

    def reset(mut self):
        self.trial.tangent = self.properties.elastic_positive
        self.dypos = self.properties.yield_positive / self.properties.elastic_positive
        self.trial.drespos = self.properties.cap_strain_positive + (
            (self.properties.residual_positive - self.properties.cap_force_positive)
            / self.properties.softening_positive
        )
        self.d_upos = self.trial.drespos + self.properties.ultimate_positive
        self.trial.dppos = self.properties.cap_strain_positive - self.dypos
        self.dpcpos = self.trial.drespos - self.properties.cap_strain_positive
        self.ahardpos = (
            (self.properties.cap_force_positive - self.properties.yield_positive) / self.trial.dppos
        ) / self.properties.elastic_positive
        self.adegpos = self.properties.softening_positive / self.properties.elastic_positive
        self.dyneg = self.properties.yield_negative / self.properties.elastic_negative
        self.trial.dresneg = self.properties.cap_strain_negative + (
            (self.properties.residual_negative - self.properties.cap_force_negative)
            / self.properties.softening_negative
        )
        self.d_uneg = self.trial.dresneg + self.properties.ultimate_negative
        self.trial.dpneg = self.properties.cap_strain_negative - self.dyneg
        self.dpcneg = self.trial.dresneg - self.properties.cap_strain_negative
        self.ahardneg = (
            (self.properties.cap_force_negative - self.properties.yield_negative) / self.trial.dpneg
        ) / self.properties.elastic_negative
        self.adegneg = self.properties.softening_negative / self.properties.elastic_negative
        self.trial.dpealmax_bench = self.dypos
        self.trial.dpeakmax = self.dypos
        self.trial.dpeakmin_bench = self.dyneg
        self.trial.dpeakmin = self.dyneg
        self.trial.ffmax = self.properties.yield_positive
        self.trial.ffmin = self.properties.yield_negative
        self.trial.foffpos = self.properties.cap_force_positive - (
            self.properties.softening_positive * self.properties.cap_strain_positive
        )
        self.ed1pos = (
            (
                (self.ed0pos + abs(((0.5 * self.properties.yield_positive) * self.dypos)))
                + (
                    (
                        0.5
                        * abs((self.properties.yield_positive + self.properties.cap_force_positive))
                    )
                    * abs(self.trial.dppos)
                )
            )
            + (
                (
                    0.5
                    * abs((self.properties.cap_force_positive + self.properties.residual_positive))
                )
                * abs(self.dpcpos)
            )
        ) + (
            (0.5 * abs(self.properties.residual_positive))
            * abs((self.properties.residual_positive / self.properties.softening_positive))
        )
        self.ed1pos_hard = (
            self.ed0pos_hard
            + abs(
                (
                    (self.properties.yield_positive * self.dypos)
                    * (self.properties.ref_energy_coe - 1)
                )
            )
        ) + (abs((self.properties.yield_positive * self.dypos)) / 2.0)
        self.trial.foffneg = self.properties.cap_force_negative - (
            self.properties.softening_negative * self.properties.cap_strain_negative
        )
        self.ed1neg = (
            (
                (self.ed0neg + (0.5 * abs((self.properties.yield_negative * self.dyneg))))
                + (
                    (
                        0.5
                        * abs((self.properties.yield_negative + self.properties.cap_force_negative))
                    )
                    * abs(self.trial.dpneg)
                )
            )
            + (
                (
                    0.5
                    * abs((self.properties.cap_force_negative + self.properties.residual_negative))
                )
                * abs(self.dpcneg)
            )
        ) + (
            (0.5 * abs(self.properties.residual_negative))
            * abs((self.properties.residual_negative / self.properties.softening_negative))
        )
        self.ed1neg_hard = self.ed0neg_hard + (
            abs(
                (
                    (self.properties.yield_negative * self.dyneg)
                    * (self.properties.ref_energy_coe - 1)
                )
            )
            + (abs((self.properties.yield_negative * self.dyneg)) / 2.0)
        )
        self.committed = self.trial

    def define_backbone(mut self):
        self.ben_mark = self.trial.strain
        if self.ben_mark >= 0:
            self.trial.r_dypos = self.properties.yield_positive / self.properties.elastic_positive
            self.trial.r_fypos = self.properties.yield_positive
            self.trial.r_dcappos = self.properties.cap_strain_positive
            self.trial.r_fcappos = self.properties.cap_force_positive
            self.trial.r_kdegpos = self.properties.softening_positive
            self.trial.r_fyneg = self.properties.yield_negative
            self.trial.r_dyneg = self.properties.yield_negative / self.properties.elastic_negative
            self.trial.r_fcapneg = self.properties.cap_force_negative
            self.trial.r_dcapneg = self.properties.cap_strain_negative
            self.trial.r_kdegneg = self.properties.softening_negative
            self.trial.dppos = self.properties.cap_strain_positive - self.dypos
            self.trial.slope_pos = (
                self.properties.cap_force_positive - self.properties.yield_positive
            ) / self.trial.dppos
            self.trial.r_frespos = self.properties.residual_positive
            self.trial.drespos = self.properties.cap_strain_positive + (
                (self.properties.residual_positive - self.properties.cap_force_positive)
                / self.properties.softening_positive
            )
            self.trial.r_drespos = self.trial.drespos
            self.trial.intcpt_slope_pos = self.properties.cap_force_positive - (
                self.trial.slope_pos * self.trial.r_dcappos
            )
            self.trial.intcpt_deg_pos = abs(
                (self.trial.r_fcappos - (self.properties.softening_positive * self.trial.r_dcappos))
            )
            self.trial.intcpt_res_pos = abs(
                (
                    self.trial.r_frespos
                    - (self.properties.softening_positive * self.properties.ultimate_positive)
                )
            )
            self.trial.intcpt_xaxis_pos = (
                (self.properties.softening_positive * self.properties.ultimate_positive)
                - self.trial.r_frespos
            ) / self.properties.softening_positive
            self.trial.dpneg = self.trial.r_dcapneg - self.trial.r_dyneg
            self.trial.slope_neg = (self.trial.r_fcapneg - self.trial.r_fyneg) / self.trial.dpneg
            self.trial.r_fresneg = self.properties.residual_negative
            self.trial.dresneg = self.trial.r_dcapneg + (
                (self.trial.r_fresneg - self.trial.r_fcapneg) / self.trial.r_kdegneg
            )
            self.trial.r_dresneg = self.trial.dresneg
            self.trial.intcpt_slope_neg = self.trial.r_fcapneg - (
                self.trial.slope_neg * self.trial.r_dcapneg
            )
            self.trial.intcpt_deg_neg = abs(
                (self.trial.r_fcapneg - (self.properties.softening_negative * self.trial.r_dcapneg))
            )
            self.trial.intcpt_res_neg = abs(
                (
                    self.trial.r_fresneg
                    - (self.properties.softening_negative * self.properties.ultimate_negative)
                )
            )
            self.trial.intcpt_xaxis_neg = (
                (self.properties.softening_negative * self.properties.ultimate_negative)
                - self.trial.r_fresneg
            ) / self.properties.softening_negative
        elif self.ben_mark < 0:
            self.trial.r_dyneg = self.properties.yield_negative / self.properties.elastic_negative
            self.trial.r_fyneg = self.properties.yield_negative
            self.trial.r_dcapneg = self.properties.cap_strain_negative
            self.trial.r_fcapneg = self.properties.cap_force_negative
            self.trial.r_kdegneg = self.properties.softening_negative
            self.trial.r_fypos = self.properties.yield_positive
            self.trial.r_dypos = self.properties.yield_positive / self.properties.elastic_positive
            self.trial.r_dcappos = self.properties.cap_strain_positive
            self.trial.r_fcappos = self.properties.cap_force_positive
            self.trial.dpneg = self.trial.r_dcapneg - self.trial.r_dyneg
            self.trial.slope_neg = (self.trial.r_fcapneg - self.trial.r_fyneg) / self.trial.dpneg
            self.trial.r_fresneg = self.properties.residual_negative
            self.trial.dresneg = self.trial.r_dcapneg + (
                (self.trial.r_fresneg - self.trial.r_fcapneg) / self.trial.r_kdegneg
            )
            self.trial.r_dresneg = self.trial.dresneg
            self.trial.intcpt_slope_neg = self.trial.r_fcapneg - (
                self.trial.slope_neg * self.trial.r_dcapneg
            )
            self.trial.intcpt_deg_neg = abs(
                (self.trial.r_fcapneg - (self.properties.softening_negative * self.trial.r_dcapneg))
            )
            self.trial.intcpt_res_neg = abs(
                (
                    self.trial.r_fresneg
                    - (self.properties.softening_negative * self.properties.ultimate_negative)
                )
            )
            self.trial.intcpt_xaxis_neg = (
                (self.properties.softening_negative * self.properties.ultimate_negative)
                - self.trial.r_fresneg
            ) / self.properties.softening_negative
            self.trial.dppos = self.trial.r_dcappos - self.trial.r_dypos
            self.trial.slope_pos = (self.trial.r_fcappos - self.trial.r_fypos) / self.trial.dppos
            self.trial.r_frespos = self.properties.residual_positive
            self.trial.drespos = self.properties.cap_strain_positive + (
                (self.properties.residual_positive - self.properties.cap_force_positive)
                / self.properties.softening_positive
            )
            self.trial.r_drespos = self.trial.drespos
            self.trial.intcpt_slope_pos = self.trial.r_fcappos - (
                self.trial.slope_pos * self.trial.r_dcappos
            )
            self.trial.intcpt_deg_pos = abs(
                (self.trial.r_fcappos - (self.properties.softening_positive * self.trial.r_dcappos))
            )
            self.trial.intcpt_res_pos = abs(
                (
                    self.trial.r_frespos
                    - (self.properties.softening_positive * self.properties.ultimate_positive)
                )
            )
            self.trial.intcpt_xaxis_pos = (
                (self.properties.softening_positive * self.properties.ultimate_positive)
                - self.trial.r_frespos
            ) / self.properties.softening_positive

    def next_state(self) -> Int:
        if (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (self.committed.state_flag == 0)
                                            or (self.committed.state_flag == 12)
                                        )
                                        or (self.committed.state_flag == (-5))
                                    )
                                    or (self.committed.state_flag == 6)
                                )
                                or (self.committed.state_flag == (-7))
                            )
                            or (self.committed.state_flag == 5)
                        )
                        or (self.committed.state_flag == 4)
                    )
                    and (self.trial.strain_increment > 0.0)
                )
                and (self.trial.strain >= self.trial.dpeakmax)
            )
            and (self.trial.strain < self.trial.r_dcappos)
        ) and (self.ben_mark > 0):
            return 12
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (self.committed.state_flag == 0)
                                            or (self.committed.state_flag == 12)
                                        )
                                        or (self.committed.state_flag == (-5))
                                    )
                                    or (self.committed.state_flag == 6)
                                )
                                or (self.committed.state_flag == (-7))
                            )
                            or (self.committed.state_flag == 5)
                        )
                        or (self.committed.state_flag == 4)
                    )
                    and (self.trial.strain_increment > 0.0)
                )
                and (self.trial.strain >= self.trial.dpeakmax)
            )
            and (self.trial.strain < self.trial.r_dcappos)
        ) and (self.ben_mark < 0):
            return 12
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (self.committed.state_flag == 12)
                                                or (self.committed.state_flag == 2)
                                            )
                                            or (self.committed.state_flag == (-5))
                                        )
                                        or (self.committed.state_flag == 6)
                                    )
                                    or (self.committed.state_flag == (-7))
                                )
                                or (self.committed.state_flag == 5)
                            )
                            or (self.committed.state_flag == 4)
                        )
                        and (self.trial.strain_increment > 0.0)
                    )
                    and (self.trial.strain >= self.trial.r_dcappos)
                )
                and (self.trial.strain >= self.trial.dpeakmax)
            )
            and (self.trial.strain < self.trial.r_drespos)
        ) and (self.ben_mark > 0):
            return 2
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (self.committed.state_flag == 12)
                                                or (self.committed.state_flag == 2)
                                            )
                                            or (self.committed.state_flag == (-5))
                                        )
                                        or (self.committed.state_flag == 6)
                                    )
                                    or (self.committed.state_flag == (-7))
                                )
                                or (self.committed.state_flag == 5)
                            )
                            or (self.committed.state_flag == 4)
                        )
                        and (self.trial.strain_increment > 0.0)
                    )
                    and (self.trial.strain >= self.trial.r_dcappos)
                )
                and (self.trial.strain >= self.trial.dpeakmax)
            )
            and (self.trial.strain < self.trial.r_drespos)
        ) and (self.ben_mark < 0):
            return 2
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (self.committed.state_flag == 12)
                                                    or (self.committed.state_flag == 2)
                                                )
                                                or (self.committed.state_flag == 3)
                                            )
                                            or (self.committed.state_flag == (-5))
                                        )
                                        or (self.committed.state_flag == 6)
                                    )
                                    or (self.committed.state_flag == (-7))
                                )
                                or (self.committed.state_flag == 5)
                            )
                            or (self.committed.state_flag == 4)
                        )
                        and (self.trial.strain_increment > 0.0)
                    )
                    and (self.trial.strain >= self.trial.r_drespos)
                )
                and (self.trial.strain < self.properties.ultimate_positive)
            )
            and (self.trial.strain >= self.trial.dpeakmax)
        ) and (self.ben_mark > 0):
            return 3
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (self.committed.state_flag == 12)
                                                    or (self.committed.state_flag == 2)
                                                )
                                                or (self.committed.state_flag == 3)
                                            )
                                            or (self.committed.state_flag == (-5))
                                        )
                                        or (self.committed.state_flag == 6)
                                    )
                                    or (self.committed.state_flag == (-7))
                                )
                                or (self.committed.state_flag == 5)
                            )
                            or (self.committed.state_flag == 4)
                        )
                        and (self.trial.strain_increment > 0.0)
                    )
                    and (self.trial.strain >= self.trial.r_drespos)
                )
                and (self.trial.strain < self.properties.ultimate_positive)
            )
            and (self.trial.strain >= self.trial.dpeakmax)
        ) and (self.ben_mark < 0):
            return 3
        elif (
            (
                (
                    (
                        (
                            ((self.committed.state_flag == 3) or (self.committed.state_flag == 30))
                            or (self.committed.state_flag == 31)
                        )
                        and (self.trial.strain_increment > 0.0)
                    )
                    and (self.trial.strain >= self.properties.ultimate_positive)
                )
                and (self.trial.strain <= self.trial.intcpt_xaxis_pos)
            )
            and (self.trial.strain >= self.trial.dpeakmax)
        ) and (self.ben_mark > 0):
            return 30
        elif (
            (
                (
                    (
                        (
                            ((self.committed.state_flag == 3) or (self.committed.state_flag == 30))
                            or (self.committed.state_flag == 31)
                        )
                        and (self.trial.strain_increment > 0.0)
                    )
                    and (self.trial.strain >= self.properties.ultimate_positive)
                )
                and (self.trial.strain <= self.trial.intcpt_xaxis_pos)
            )
            and (self.trial.strain >= self.trial.dpeakmax)
        ) and (self.ben_mark < 0):
            return 30
        elif (
            (
                (
                    ((self.committed.state_flag == 30) or (self.committed.state_flag == 40))
                    and (self.trial.strain_increment > 0.0)
                )
                and (self.trial.strain >= self.trial.intcpt_xaxis_pos)
            )
            and (self.trial.strain >= self.trial.dpeakmax)
        ) and (self.ben_mark > 0):
            return 40
        elif (
            (
                (
                    ((self.committed.state_flag == 30) or (self.committed.state_flag == 40))
                    and (self.trial.strain_increment > 0.0)
                )
                and (self.trial.strain >= self.trial.intcpt_xaxis_pos)
            )
            and (self.trial.strain >= self.trial.dpeakmax)
        ) and (self.ben_mark < 0):
            return 40
        elif (
            ((self.committed.state_flag == 30) or (self.committed.state_flag == 31))
            and ((self.trial.strain_increment > 0.0) or (self.trial.strain_increment <= 0.0))
        ) and (
            (self.trial.strain > self.trial.dpeakmin) or (self.trial.strain < self.trial.dpeakmax)
        ):
            return 31
        elif ((self.committed.state_flag == 40) or (self.committed.state_flag == 41)) and (
            (self.trial.strain_increment > 0.0) or (self.trial.strain_increment <= 0.0)
        ):
            return 41
        elif (
            ((self.committed.state_flag == 12) or (self.committed.state_flag == 2))
            or (self.committed.state_flag == 3)
        ) and (self.trial.strain_increment < 0.0):
            return 4
        elif (
            ((self.committed.state_flag == 4) or (self.committed.state_flag == 5))
            and (self.trial.strain_increment < 0.0)
        ) and (self.trial.strain > self.trial.dpeakmin):
            return 5
        elif (
            (
                ((self.committed.state_flag == 4) or (self.committed.state_flag == 5))
                or (self.committed.state_flag == 6)
            )
            and (self.trial.strain_increment > 0.0)
        ) and (self.trial.strain < self.trial.dpeakmax):
            return 6
        elif (
            (
                ((self.committed.state_flag == 6) or (self.committed.state_flag == 7))
                or (self.committed.state_flag == (-7))
            )
            and (self.trial.strain_increment < 0.0)
        ) and (self.trial.strain > self.trial.dpeakmin):
            return 7
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (self.committed.state_flag == 0)
                                            or (self.committed.state_flag == (-12))
                                        )
                                        or (self.committed.state_flag == 5)
                                    )
                                    or (self.committed.state_flag == (-6))
                                )
                                or (self.committed.state_flag == 7)
                            )
                            or (self.committed.state_flag == (-5))
                        )
                        or (self.committed.state_flag == (-4))
                    )
                    and (self.trial.strain_increment < 0.0)
                )
                and (self.trial.strain <= self.trial.dpeakmin)
            )
            and (self.trial.strain > self.trial.r_dcapneg)
        ) and (self.ben_mark > 0):
            return -12
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (self.committed.state_flag == 0)
                                            or (self.committed.state_flag == (-12))
                                        )
                                        or (self.committed.state_flag == 5)
                                    )
                                    or (self.committed.state_flag == (-6))
                                )
                                or (self.committed.state_flag == 7)
                            )
                            or (self.committed.state_flag == (-5))
                        )
                        or (self.committed.state_flag == (-4))
                    )
                    and (self.trial.strain_increment < 0.0)
                )
                and (self.trial.strain <= self.trial.dpeakmin)
            )
            and (self.trial.strain > self.trial.r_dcapneg)
        ) and (self.ben_mark < 0):
            return -12
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (self.committed.state_flag == (-12))
                                                or (self.committed.state_flag == (-2))
                                            )
                                            or (self.committed.state_flag == 5)
                                        )
                                        or (self.committed.state_flag == (-6))
                                    )
                                    or (self.committed.state_flag == 7)
                                )
                                or (self.committed.state_flag == (-5))
                            )
                            or (self.committed.state_flag == (-4))
                        )
                        and (self.trial.strain_increment < 0.0)
                    )
                    and (self.trial.strain <= self.trial.r_dcapneg)
                )
                and (self.trial.strain <= self.trial.dpeakmin)
            )
            and (self.trial.strain > self.trial.r_dresneg)
        ) and (self.ben_mark > 0):
            return -2
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (self.committed.state_flag == (-12))
                                                or (self.committed.state_flag == (-2))
                                            )
                                            or (self.committed.state_flag == 5)
                                        )
                                        or (self.committed.state_flag == (-6))
                                    )
                                    or (self.committed.state_flag == 7)
                                )
                                or (self.committed.state_flag == (-5))
                            )
                            or (self.committed.state_flag == (-4))
                        )
                        and (self.trial.strain_increment < 0.0)
                    )
                    and (self.trial.strain <= self.trial.r_dcapneg)
                )
                and (self.trial.strain <= self.trial.dpeakmin)
            )
            and (self.trial.strain > self.trial.r_dresneg)
        ) and (self.ben_mark < 0):
            return -2
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (self.committed.state_flag == (-2))
                                                or (self.committed.state_flag == (-3))
                                            )
                                            or (self.committed.state_flag == 5)
                                        )
                                        or (self.committed.state_flag == (-6))
                                    )
                                    or (self.committed.state_flag == 7)
                                )
                                or (self.committed.state_flag == (-5))
                            )
                            or (self.committed.state_flag == (-4))
                        )
                        and (self.trial.strain_increment < 0.0)
                    )
                    and (self.trial.strain <= self.trial.r_dresneg)
                )
                and (self.trial.strain > self.properties.ultimate_negative)
            )
            and (self.trial.strain <= self.trial.dpeakmin)
        ) and (self.ben_mark > 0):
            return -3
        elif (
            (
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (self.committed.state_flag == (-2))
                                                or (self.committed.state_flag == (-3))
                                            )
                                            or (self.committed.state_flag == 5)
                                        )
                                        or (self.committed.state_flag == (-6))
                                    )
                                    or (self.committed.state_flag == 7)
                                )
                                or (self.committed.state_flag == (-5))
                            )
                            or (self.committed.state_flag == (-4))
                        )
                        and (self.trial.strain_increment < 0.0)
                    )
                    and (self.trial.strain <= self.trial.r_dresneg)
                )
                and (self.trial.strain > self.properties.ultimate_negative)
            )
            and (self.trial.strain <= self.trial.dpeakmin)
        ) and (self.ben_mark < 0):
            return -3
        elif (
            (
                (
                    (
                        (
                            (
                                (self.committed.state_flag == (-3))
                                or (self.committed.state_flag == (-30))
                            )
                            or (self.committed.state_flag == 31)
                        )
                        and (self.trial.strain_increment < 0.0)
                    )
                    and (self.trial.strain <= self.properties.ultimate_negative)
                )
                and (self.trial.strain >= self.trial.intcpt_xaxis_neg)
            )
            and (self.trial.strain <= self.trial.dpeakmin)
        ) and (self.ben_mark > 0):
            return -30
        elif (
            (
                (
                    (
                        (
                            (
                                (self.committed.state_flag == (-3))
                                or (self.committed.state_flag == (-30))
                            )
                            or (self.committed.state_flag == 31)
                        )
                        and (self.trial.strain_increment < 0.0)
                    )
                    and (self.trial.strain <= self.properties.ultimate_negative)
                )
                and (self.trial.strain >= self.trial.intcpt_xaxis_neg)
            )
            and (self.trial.strain <= self.trial.dpeakmin)
        ) and (self.ben_mark < 0):
            return -30
        elif (
            (
                (
                    ((self.committed.state_flag == (-30)) or (self.committed.state_flag == (-40)))
                    and (self.trial.strain_increment < 0.0)
                )
                and (self.trial.strain < self.trial.intcpt_xaxis_neg)
            )
            and (self.trial.strain <= self.trial.dpeakmin)
        ) and (self.ben_mark > 0):
            return -40
        elif (
            (
                (
                    ((self.committed.state_flag == (-30)) or (self.committed.state_flag == (-40)))
                    and (self.trial.strain_increment < 0.0)
                )
                and (self.trial.strain < self.trial.intcpt_xaxis_neg)
            )
            and (self.trial.strain <= self.trial.dpeakmin)
        ) and (self.ben_mark < 0):
            return -40
        elif (
            ((self.committed.state_flag == (-30)) or (self.committed.state_flag == 31))
            and ((self.trial.strain_increment > 0.0) or (self.trial.strain_increment < 0.0))
        ) and (
            (self.trial.strain > self.trial.dpeakmin) or (self.trial.strain < self.trial.dpeakmax)
        ):
            return 31
        elif ((self.committed.state_flag == (-40)) or (self.committed.state_flag == 41)) and (
            (self.trial.strain_increment > 0.0) or (self.trial.strain_increment < 0.0)
        ):
            return 41
        elif (
            ((self.committed.state_flag == (-12)) or (self.committed.state_flag == (-2)))
            or (self.committed.state_flag == (-3))
        ) and (self.trial.strain_increment > 0.0):
            return -4
        elif (
            ((self.committed.state_flag == (-4)) or (self.committed.state_flag == (-5)))
            and (self.trial.strain_increment > 0.0)
        ) and (self.trial.strain < self.trial.dpeakmax):
            return -5
        elif (
            (
                ((self.committed.state_flag == (-4)) or (self.committed.state_flag == (-5)))
                or (self.committed.state_flag == (-6))
            )
            and (self.trial.strain_increment < 0.0)
        ) and (self.trial.strain > self.trial.dpeakmin):
            return -6
        elif (
            (
                ((self.committed.state_flag == (-6)) or (self.committed.state_flag == (-7)))
                or (self.committed.state_flag == 7)
            )
            and (self.trial.strain_increment > 0.0)
        ) and (self.trial.strain < self.trial.dpeakmax):
            return -7
        else:
            return 999

    def update_peaks(mut self):
        var ffmax_effective: Float64
        var ffmin_effective: Float64
        var delta_R_fcappos: Float64
        var delta_R_fcapneg: Float64
        if (self.committed.state_flag == 12) and (self.trial.state_flag == 4):
            self.trial.dpeakmax = self.committed.strain
            self.trial.ffmax = self.committed.stress
            if self.trial.hardening_strength_damage_active == 1:
                delta_R_fcapneg = self.trial.dmg_sneg * abs(self.properties.cap_force_negative)
                self.trial.r_dcapneg = self.committed.r_dcapneg + (
                    (
                        abs(self.properties.softening_negative)
                        / (abs(self.trial.slope_neg) + abs(self.properties.softening_negative))
                    )
                    * (abs(delta_R_fcapneg) / abs(self.properties.softening_negative))
                )
                self.trial.r_fcapneg = -(
                    (self.trial.slope_neg * abs(self.trial.r_dcapneg)) - self.trial.intcpt_slope_neg
                )
                self.trial.r_dresneg = self.committed.r_dresneg + (
                    abs(delta_R_fcapneg) / abs(self.properties.softening_negative)
                )
                self.trial.intcpt_deg_neg = self.committed.intcpt_deg_neg - abs(delta_R_fcapneg)
            if self.trial.hardening_damage_active == 1:
                self.trial.dpealmax_bench = self.trial.dpeakmax * (
                    1 + self.properties.delta_ratio_max_hard
                )
                if self.trial.dpeakmin > self.trial.dpeakmin_bench:
                    self.trial.dpeakmin = _maximum(
                        ((1 + self.trial.alpha_neg) * self.trial.dpeakmin),
                        self.trial.dpeakmin_bench,
                    )
                    self.trial.ffmin = -(
                        (self.trial.slope_neg * abs(self.trial.dpeakmin))
                        - self.trial.intcpt_slope_neg
                    )
                    if self.trial.dpeakmin < self.trial.r_dcapneg:
                        self.trial.ffmin = -(
                            (self.properties.softening_negative * abs(self.trial.dpeakmin))
                            + self.trial.intcpt_deg_neg
                        )
                elif self.trial.dpeakmin <= self.trial.dpeakmin_bench:
                    self.trial.dpeakmin = self.trial.dpeakmin_bench
                    self.trial.ffmin = -(
                        (self.trial.slope_neg * abs(self.trial.dpeakmin))
                        - self.trial.intcpt_slope_neg
                    )
                    if self.trial.dpeakmin < self.trial.r_dcapneg:
                        self.trial.ffmin = -(
                            (self.properties.softening_negative * abs(self.trial.dpeakmin))
                            + self.trial.intcpt_deg_neg
                        )
        if (self.committed.state_flag == (-12)) and (self.trial.state_flag == (-4)):
            self.trial.dpeakmin = self.committed.strain
            self.trial.ffmin = self.committed.stress
            if self.trial.hardening_strength_damage_active == 1:
                delta_R_fcappos = self.trial.dmg_spos * self.properties.cap_force_positive
                self.trial.r_dcappos = self.committed.r_dcappos - (
                    (
                        abs(self.properties.softening_positive)
                        / (abs(self.trial.slope_pos) + abs(self.properties.softening_positive))
                    )
                    * (abs(delta_R_fcappos) / abs(self.properties.softening_positive))
                )
                self.trial.r_fcappos = (
                    self.trial.slope_pos * abs(self.trial.r_dcappos)
                ) + self.trial.intcpt_slope_pos
                self.trial.r_drespos = self.committed.r_drespos - (
                    abs(delta_R_fcappos) / abs(self.properties.softening_positive)
                )
                self.trial.intcpt_deg_pos = self.committed.intcpt_deg_pos - abs(delta_R_fcappos)
            if self.trial.hardening_damage_active == 1:
                self.trial.dpeakmin_bench = self.trial.dpeakmin * (
                    1 + self.properties.delta_ratio_max_hard
                )
                if self.trial.dpeakmax < self.trial.dpealmax_bench:
                    self.trial.dpeakmax = _minimum(
                        ((1 + self.trial.alpha_pos) * self.trial.dpeakmax),
                        self.trial.dpealmax_bench,
                    )
                    self.trial.ffmax = (
                        self.trial.slope_pos * self.trial.dpeakmax
                    ) + self.trial.intcpt_slope_pos
                    if self.trial.dpeakmax > self.trial.r_dcappos:
                        self.trial.ffmax = (
                            self.properties.softening_positive * abs(self.trial.dpeakmax)
                        ) + self.trial.intcpt_deg_pos
                elif self.trial.dpeakmax >= self.trial.dpealmax_bench:
                    self.trial.dpeakmax = self.trial.dpealmax_bench
                    self.trial.ffmax = (
                        self.trial.slope_pos * self.trial.dpeakmax
                    ) + self.trial.intcpt_slope_pos
                    if self.trial.dpeakmax > self.trial.r_dcappos:
                        self.trial.ffmax = (
                            self.properties.softening_positive * abs(self.trial.dpeakmax)
                        ) + self.trial.intcpt_deg_pos
        if self.trial.hardening_strength_damage_active == 1:
            if (
                ((self.committed.state_flag == 5) and (self.trial.state_flag == 6))
                or ((self.committed.state_flag == (-6)) and (self.trial.state_flag == (-7)))
            ) or ((self.committed.state_flag == 7) and (self.trial.state_flag == (-7))):
                delta_R_fcappos = self.trial.dmg_spos * self.properties.cap_force_positive
                self.trial.r_dcappos = self.committed.r_dcappos - (
                    (
                        abs(self.properties.softening_positive)
                        / (abs(self.trial.slope_pos) + abs(self.properties.softening_positive))
                    )
                    * (abs(delta_R_fcappos) / abs(self.properties.softening_positive))
                )
                self.trial.r_fcappos = (
                    self.trial.slope_pos * abs(self.trial.r_dcappos)
                ) + self.trial.intcpt_slope_pos
                self.trial.r_drespos = self.committed.r_drespos - (
                    abs(delta_R_fcappos) / abs(self.properties.softening_positive)
                )
                self.trial.intcpt_deg_pos = self.committed.intcpt_deg_pos - abs(delta_R_fcappos)
                if self.trial.dpeakmax > self.trial.r_dcappos:
                    self.trial.ffmax = (
                        self.properties.softening_positive * abs(self.trial.dpeakmax)
                    ) + self.trial.intcpt_deg_pos
        if self.trial.hardening_strength_damage_active == 1:
            if (
                ((self.committed.state_flag == (-5)) and (self.trial.state_flag == (-6)))
                or ((self.committed.state_flag == 6) and (self.trial.state_flag == 7))
            ) or ((self.committed.state_flag == (-7)) and (self.trial.state_flag == 7)):
                delta_R_fcapneg = self.trial.dmg_sneg * abs(self.properties.cap_force_negative)
                self.trial.r_dcapneg = self.committed.r_dcapneg + (
                    (
                        abs(self.properties.softening_negative)
                        / (abs(self.trial.slope_neg) + abs(self.properties.softening_negative))
                    )
                    * (abs(delta_R_fcapneg) / abs(self.properties.softening_negative))
                )
                self.trial.r_fcapneg = -(
                    (self.trial.slope_neg * abs(self.trial.r_dcapneg)) - self.trial.intcpt_slope_neg
                )
                self.trial.r_dresneg = self.committed.r_dresneg + (
                    abs(delta_R_fcapneg) / abs(self.properties.softening_negative)
                )
                self.trial.intcpt_deg_neg = self.committed.intcpt_deg_neg - abs(delta_R_fcapneg)
                if self.trial.dpeakmin < self.trial.r_dcapneg:
                    self.trial.ffmin = -(
                        (self.properties.softening_negative * abs(self.trial.dpeakmin))
                        + self.trial.intcpt_deg_neg
                    )
        if (self.trial.hardening_damage_active == 1) and (
            self.trial.dpeakmax < self.trial.dpealmax_bench
        ):
            if (
                ((self.committed.state_flag == 5) and (self.trial.state_flag == 6))
                or ((self.committed.state_flag == (-6)) and (self.trial.state_flag == (-7)))
            ) or ((self.committed.state_flag == 7) and (self.trial.state_flag == (-7))):
                self.trial.dpeakmax = _minimum(
                    ((1 + self.trial.alpha_pos) * self.trial.dpeakmax), self.trial.dpealmax_bench
                )
                self.trial.ffmax = (
                    self.trial.slope_pos * self.trial.dpeakmax
                ) + self.trial.intcpt_slope_pos
                if self.trial.dpeakmax > self.trial.r_dcappos:
                    self.trial.ffmax = (
                        self.properties.softening_positive * abs(self.trial.dpeakmax)
                    ) + self.trial.intcpt_deg_pos
        if (self.trial.hardening_damage_active == 1) and (
            self.trial.dpeakmin > self.trial.dpeakmin_bench
        ):
            if (
                ((self.committed.state_flag == (-5)) and (self.trial.state_flag == (-6)))
                or ((self.committed.state_flag == 6) and (self.trial.state_flag == 7))
            ) or ((self.committed.state_flag == (-7)) and (self.trial.state_flag == 7)):
                self.trial.dpeakmin = _maximum(
                    ((1 + self.trial.alpha_neg) * self.trial.dpeakmin), self.trial.dpeakmin_bench
                )
                self.trial.ffmin = -(
                    (self.trial.slope_neg * abs(self.trial.dpeakmin)) - self.trial.intcpt_slope_neg
                )
                if self.trial.dpeakmin < self.trial.r_dcapneg:
                    self.trial.ffmin = -(
                        (self.properties.softening_negative * abs(self.trial.dpeakmin))
                        + self.trial.intcpt_deg_neg
                    )
        if (self.committed.state_flag == 2) and (self.trial.state_flag == 4):
            self.trial.dpeakmax = self.committed.strain
            self.trial.ffmax = self.committed.stress
            self.ratio = (self.trial.dpeakmax - self.properties.cap_strain_positive) / (
                self.trial.drespos - self.properties.cap_strain_positive
            )
            self.trial.dpeakmin = (
                (self.trial.dresneg - self.properties.cap_strain_negative) * self.ratio
            ) + self.properties.cap_strain_negative
            ffmin_effective = -(
                (self.properties.softening_negative * abs(self.trial.dpeakmin))
                + self.trial.intcpt_deg_neg
            )
            self.trial.ffmin = ffmin_effective
            if self.trial.dmg_sneg > 0.0:
                delta_R_fcapneg = self.trial.dmg_sneg * abs(self.properties.cap_force_negative)
                self.trial.ffmin = _minimum(
                    (ffmin_effective + delta_R_fcapneg), self.trial.r_fresneg
                )
                self.trial.r_dcapneg = self.committed.r_dcapneg + (
                    (
                        abs(self.properties.softening_negative)
                        / (abs(self.trial.slope_neg) + abs(self.properties.softening_negative))
                    )
                    * (abs(delta_R_fcapneg) / abs(self.properties.softening_negative))
                )
                self.trial.r_dresneg = self.committed.r_dresneg + (
                    abs(delta_R_fcapneg) / abs(self.properties.softening_negative)
                )
                self.trial.intcpt_deg_neg = self.committed.intcpt_deg_neg - abs(delta_R_fcapneg)
        if (self.committed.state_flag == (-2)) and (self.trial.state_flag == (-4)):
            self.trial.dpeakmin = self.committed.strain
            self.trial.ffmin = self.committed.stress
            self.ratio = (self.trial.dpeakmin - self.properties.cap_strain_negative) / (
                self.trial.dresneg - self.properties.cap_strain_negative
            )
            self.trial.dpeakmax = (
                (self.trial.drespos - self.properties.cap_strain_positive) * self.ratio
            ) + self.properties.cap_strain_positive
            ffmax_effective = (
                self.properties.softening_positive * abs(self.trial.dpeakmax)
            ) + self.trial.intcpt_deg_pos
            self.trial.ffmax = ffmax_effective
            if self.trial.dmg_spos > 0.0:
                delta_R_fcappos = self.trial.dmg_spos * self.properties.cap_force_positive
                self.trial.ffmax = _maximum(
                    (ffmax_effective - delta_R_fcappos), self.properties.residual_positive
                )
                self.trial.r_drespos = self.committed.r_drespos - (
                    abs(delta_R_fcappos) / abs(self.properties.softening_positive)
                )
                self.trial.r_dcappos = self.committed.r_dcappos - (
                    (
                        abs(self.properties.softening_positive)
                        / (abs(self.trial.slope_pos) + abs(self.properties.softening_positive))
                    )
                    * (abs(delta_R_fcappos) / abs(self.properties.softening_positive))
                )
                self.trial.intcpt_deg_pos = self.committed.intcpt_deg_pos - abs(delta_R_fcappos)
        if self.trial.damage_active == 1:
            if (
                ((self.committed.state_flag == 5) and (self.trial.state_flag == 6))
                or ((self.committed.state_flag == (-6)) and (self.trial.state_flag == (-7)))
            ) or ((self.committed.state_flag == 7) and (self.trial.state_flag == (-7))):
                ffmax_effective = (
                    self.properties.softening_positive * abs(self.trial.dpeakmax)
                ) + self.trial.intcpt_deg_pos
                self.trial.ffmax = ffmax_effective
                if self.trial.dmg_spos > 0.0:
                    delta_R_fcappos = self.trial.dmg_spos * self.properties.cap_force_positive
                    self.trial.ffmax = _maximum(
                        (ffmax_effective - delta_R_fcappos), self.properties.residual_positive
                    )
                    self.trial.r_drespos = self.committed.r_drespos - (
                        abs(delta_R_fcappos) / abs(self.properties.softening_positive)
                    )
                    self.trial.r_dcappos = self.committed.r_dcappos - (
                        (
                            abs(self.properties.softening_positive)
                            / (abs(self.trial.slope_pos) + abs(self.properties.softening_positive))
                        )
                        * (abs(delta_R_fcappos) / abs(self.properties.softening_positive))
                    )
                    self.trial.intcpt_deg_pos = self.committed.intcpt_deg_pos - abs(delta_R_fcappos)
        if self.trial.damage_active == 1:
            if (
                ((self.committed.state_flag == (-5)) and (self.trial.state_flag == (-6)))
                or ((self.committed.state_flag == 6) and (self.trial.state_flag == 7))
            ) or ((self.committed.state_flag == (-7)) and (self.trial.state_flag == 7)):
                ffmin_effective = -(
                    (self.properties.softening_negative * abs(self.trial.dpeakmin))
                    + self.trial.intcpt_deg_neg
                )
                self.trial.ffmin = ffmin_effective
                if self.trial.dmg_sneg > 0.0:
                    delta_R_fcapneg = self.trial.dmg_sneg * abs(self.properties.cap_force_negative)
                    self.trial.ffmin = _minimum(
                        (ffmin_effective + delta_R_fcapneg), self.trial.r_fresneg
                    )
                    self.trial.r_dcapneg = self.committed.r_dcapneg + (
                        (
                            abs(self.properties.softening_negative)
                            / (abs(self.trial.slope_neg) + abs(self.properties.softening_negative))
                        )
                        * (abs(delta_R_fcapneg) / abs(self.properties.softening_negative))
                    )
                    self.trial.r_dresneg = self.committed.r_dresneg + (
                        abs(delta_R_fcapneg) / abs(self.properties.softening_negative)
                    )
                    self.trial.intcpt_deg_neg = self.committed.intcpt_deg_neg - abs(delta_R_fcapneg)
        if (self.committed.state_flag == 3) and (self.trial.state_flag == 4):
            self.trial.dpeakmax = self.committed.strain
            self.trial.ffmax = self.committed.stress
            self.ratio = (self.trial.dpeakmax - self.trial.r_drespos) / (
                self.properties.ultimate_positive - self.trial.r_drespos
            )
            self.trial.dpeakmin = (
                (self.properties.ultimate_negative - self.trial.r_dresneg) * self.ratio
            ) + self.trial.r_dresneg
            self.trial.ffmin = self.properties.residual_negative
        if (self.committed.state_flag == (-3)) and (self.trial.state_flag == (-4)):
            self.trial.dpeakmin = self.committed.strain
            self.trial.ffmin = self.committed.stress
            self.ratio = (self.trial.dpeakmin - self.trial.r_dresneg) / (
                self.properties.ultimate_negative - self.trial.r_dresneg
            )
            self.trial.dpeakmax = (
                (self.properties.ultimate_positive - self.trial.r_drespos) * self.ratio
            ) + self.trial.r_drespos
            self.trial.ffmax = self.properties.residual_positive
        if (self.committed.state_flag == 30) and (self.trial.state_flag == 31):
            self.trial.dpeakmax = self.committed.strain
            self.trial.ffmax = self.committed.stress
            self.ratio = (self.trial.dpeakmax - self.properties.ultimate_positive) / (
                self.trial.intcpt_xaxis_pos - self.properties.ultimate_positive
            )
            self.trial.dpeakmin = (
                (self.trial.intcpt_xaxis_neg - self.properties.ultimate_negative) * self.ratio
            ) + self.properties.ultimate_negative
            self.trial.ffmin = -(
                (self.properties.softening_negative * abs(self.trial.dpeakmin))
                + self.trial.intcpt_res_neg
            )
        if (self.committed.state_flag == (-30)) and (self.trial.state_flag == 31):
            self.trial.dpeakmin = self.committed.strain
            self.trial.ffmin = self.committed.stress
            self.ratio = (self.trial.dpeakmin - self.properties.ultimate_negative) / (
                self.trial.intcpt_xaxis_neg - self.properties.ultimate_negative
            )
            self.trial.dpeakmax = (
                (self.trial.intcpt_xaxis_pos - self.properties.ultimate_positive) * self.ratio
            ) + self.properties.ultimate_positive
            self.trial.ffmax = (
                self.properties.softening_positive * abs(self.trial.dpeakmax)
            ) + self.trial.intcpt_res_pos

    def spline_parameters(
        mut self,
        MtoRref: Float64,
        dpeakpos: Float64,
        dcappose: Float64,
        dpeakneg: Float64,
        dcapneg: Float64,
    ):
        if (abs(dpeakpos) < abs(dcappose)) and (abs(dpeakneg) < abs(dcapneg)):
            self.er = _minimum(
                (
                    self.properties.alpha_er_post_yielding
                    * pow(
                        (
                            (
                                (self.trial.ffmax - self.trial.ffmin)
                                / (self.trial.dpeakmax - self.trial.dpeakmin)
                            )
                            / (
                                (
                                    self.properties.elastic_positive
                                    + self.properties.elastic_negative
                                )
                                / 2
                            )
                        ),
                        self.properties.beta_er_post_yielding,
                    )
                ),
                self.properties.er_post_yielding,
            )
            self.kr_r = self.properties.kr_post_yielding
            self.ku_r = self.properties.kun_post_yielding
        else:
            self.er = _minimum(
                (
                    self.properties.alpha_er_post_capping
                    * pow(
                        (
                            (
                                (self.trial.ffmax - self.trial.ffmin)
                                / (self.trial.dpeakmax - self.trial.dpeakmin)
                            )
                            / (
                                (
                                    self.properties.elastic_positive
                                    + self.properties.elastic_negative
                                )
                                / 2
                            )
                        ),
                        self.properties.beta_er_post_capping,
                    )
                ),
                self.properties.er_post_capping,
            )
            self.kr_r = self.properties.kr_post_capping
            self.ku_r = self.properties.kun_post_capping

    def spline_curve(
        mut self,
        dirtag: Float64,
        P0x: Float64,
        P0y: Float64,
        P4x: Float64,
        P4y: Float64,
        Krel: Float64,
        Kun: Float64,
        E: Float64,
        var x: Float64,
    ):
        var delx: Float64
        var C: Float64
        var P1x: Float64
        var P2x: Float64
        var P3x: Float64
        var P1y: Float64
        var P2y: Float64
        var P3y: Float64
        var a: Float64
        var b: Float64
        var c: Float64
        var Q: Float64
        var R: Float64
        var theta: Float64
        var u: Float64
        var B11: Float64
        var B21: Float64
        var B31: Float64
        var B41: Float64
        var B51: Float64
        var B12: Float64
        var B22: Float64
        var B32: Float64
        var B42: Float64
        var B52: Float64
        var PI: Float64 = 3.141592653589793238463
        if dirtag == 0:
            x = self.trial.dpeakmax - (x - self.trial.dpeakmin)
        delx = (P4x - P0x) / 4
        if (P4x * 100) > 4:
            C = 0.1
        else:
            C = 0.1
        P1x = P0x + ((C / 4) * (P4x - P0x))
        P2x = P0x + (2 * delx)
        P3x = P4x - ((C / 4) * (P4x - P0x))
        P3y = P4y - (Kun * (C * delx))
        P1y = P0y + (Krel * (C * delx))
        P2y = ((((0.5 * C) * delx) * (2.0 * (Kun - Krel))) - ((0.5 * E) / delx)) + (
            0.5 * (P0y + P4y)
        )
        a = ((P0x - P4x) * (((9.0 / 2.0) * C) - 3.0)) / ((P0x - P4x) * (2.0 - (3.0 * C)))
        b = (((3.0 / 2.0) * C) * (P4x - P0x)) / ((P0x - P4x) * (2.0 - (3.0 * C)))
        c = (P0x - x) / ((P0x - P4x) * (2.0 - (3.0 * C)))
        Q = (pow(a, 2.0) - (3.0 * b)) / 9.0
        R = (((2.0 * pow(a, 3.0)) - ((9.0 * a) * b)) + (27.0 * c)) / 54.0
        theta = acos((R / sqrt(pow(Q, 3.0))))
        u = (((-2.0) * sqrt(Q)) * cos(((theta - (2.0 * PI)) / 3.0))) - (a / 3.0)
        if u < 0.5:
            B11 = (-8.0) * pow((u - 0.5), 3.0)
            B21 = (14.0 * u) * ((0.428571 - (1.28571 * u)) + pow(u, 2.0))
            B31 = ((-8.0) * pow(u, 2.0)) * (u - 0.75)
            B41 = 2.0 * pow(u, 3.0)
            B51 = 0.0
            B12 = (-24.0) * pow((u - 0.5), 2.0)
            B22 = 6.0 * ((1.0 - (6.0 * u)) + (7.0 * pow(u, 2.0)))
            B32 = (12.0 * u) * (1.0 - (2.0 * u))
            B42 = 6.0 * pow(u, 2.0)
            B52 = 0.0
        else:
            B11 = 0.0
            B21 = (-2.0) * pow((u - 1.0), 3.0)
            B31 = (8.0 * pow((1.0 - u), 2.0)) * (u - 0.25)
            B41 = ((2.0 - (12.0 * u)) + (24.0 * pow(u, 2.0))) - (14.0 * pow(u, 3.0))
            B51 = 8.0 * pow((u - 0.5), 3.0)
            B12 = 0.0
            B22 = (-6.0) * pow((1.0 - u), 2.0)
            B32 = 12.0 * ((1.0 - (3.0 * u)) + (2.0 * pow(u, 2.0)))
            B42 = ((-12.0) + (48.0 * u)) - (42.0 * pow(u, 2.0))
            B52 = 24.0 * pow((u - 0.5), 2.0)
        self.fspl = ((((P0y * B11) + (P1y * B21)) + (P2y * B31)) + (P3y * B41)) + (P4y * B51)
        self.fderspl = ((((P0y * B12) + (P1y * B22)) + (P2y * B32)) + (P3y * B42)) + (P4y * B52)
        self.dderspl = ((((P0x * B12) + (P1x * B22)) + (P2x * B32)) + (P3x * B42)) + (P4x * B52)
        self.trial.tangent = self.fderspl / self.dderspl
        if dirtag == 0:
            self.fspl = ((-self.fspl) + P0y) + P4y

    def check_envelope(mut self):
        if (self.trial.stress >= 0.0) and (self.trial.strain >= 0.0):
            if (self.trial.strain >= self.trial.dpeakmax) and (
                self.trial.strain <= self.trial.r_dcappos
            ):
                self.trial.state_flag = 12
                self.trial.tangent = self.trial.slope_pos
                self.trial.strain = self.trial.dpeakmax
                self.trial.stress = self.trial.ffmax
            if (
                (self.trial.strain >= self.trial.dpeakmax)
                and (self.trial.strain >= self.trial.r_dcappos)
            ) and (self.trial.strain <= self.trial.r_drespos):
                self.trial.state_flag = 2
                self.trial.tangent = self.properties.softening_positive
                self.trial.strain = self.trial.dpeakmax
                self.trial.stress = self.trial.ffmax
            if (
                (
                    (self.trial.strain >= self.trial.r_dcappos)
                    and (self.trial.strain <= self.trial.r_drespos)
                )
                and (self.trial.strain < self.trial.dpeakmax)
            ) and (
                self.trial.stress
                >= (
                    (self.properties.softening_positive * abs(self.trial.strain))
                    + self.trial.intcpt_deg_pos
                )
            ):
                self.trial.state_flag = 2
                self.trial.tangent = self.properties.softening_positive
                self.trial.stress = (
                    self.properties.softening_positive * abs(self.trial.strain)
                ) + self.trial.intcpt_deg_pos
                self.trial.dpeakmax = self.trial.strain
            if (
                (self.trial.strain >= self.trial.dpeakmax)
                and (self.trial.strain >= self.trial.r_drespos)
            ) and (self.trial.strain < self.properties.ultimate_positive):
                self.trial.state_flag = 3
                self.trial.tangent = 0.0001
                self.trial.strain = self.trial.dpeakmax
                self.trial.stress = self.properties.residual_positive
            if (
                (self.trial.strain >= self.trial.dpeakmax)
                and (self.trial.strain >= self.properties.ultimate_positive)
            ) and (self.trial.strain <= self.trial.intcpt_xaxis_pos):
                self.trial.state_flag = 30
                self.trial.tangent = self.properties.softening_positive
                self.trial.strain = self.trial.dpeakmax
                self.trial.stress = self.trial.ffmax
        elif (self.trial.stress < 0.0) and (self.trial.strain < 0.0):
            if (self.trial.strain <= self.trial.dpeakmin) and (
                self.trial.strain >= self.trial.r_dcapneg
            ):
                self.trial.state_flag = -12
                self.trial.tangent = self.trial.slope_neg
                self.trial.strain = self.trial.dpeakmin
                self.trial.stress = self.trial.ffmin
            if (
                (self.trial.strain <= self.trial.dpeakmin)
                and (self.trial.strain <= self.trial.r_dcapneg)
            ) and (self.trial.strain >= self.trial.r_dresneg):
                self.trial.state_flag = -2
                self.trial.tangent = self.properties.softening_negative
                self.trial.strain = self.trial.dpeakmin
                self.trial.stress = self.trial.ffmin
            if (
                (
                    (self.trial.strain > self.trial.dpeakmin)
                    and (self.trial.strain <= self.trial.r_dcapneg)
                )
                and (self.trial.strain >= self.trial.r_dresneg)
            ) and (
                self.trial.stress
                <= (
                    -(
                        (self.properties.softening_negative * abs(self.trial.strain))
                        + self.trial.intcpt_deg_neg
                    )
                )
            ):
                self.trial.state_flag = -2
                self.trial.tangent = self.properties.softening_negative
                self.trial.stress = -(
                    (self.properties.softening_negative * abs(self.trial.strain))
                    + self.trial.intcpt_deg_neg
                )
                self.trial.dpeakmin = self.trial.strain
            if (
                (self.trial.strain <= self.trial.dpeakmin)
                and (self.trial.strain <= self.trial.r_dresneg)
            ) and (self.trial.strain > self.properties.ultimate_negative):
                self.trial.state_flag = -3
                self.trial.tangent = 0.0001
                self.trial.strain = self.trial.dpeakmin
                self.trial.stress = self.properties.residual_negative
            if (
                (self.trial.strain <= self.trial.dpeakmin)
                and (self.trial.strain <= self.properties.ultimate_negative)
            ) and (self.trial.strain >= self.trial.intcpt_xaxis_neg):
                self.trial.state_flag = -30
                self.trial.tangent = self.properties.softening_negative
                self.trial.strain = self.trial.dpeakmin
                self.trial.stress = self.trial.ffmin

    def update_damage(mut self):
        var Energy_Coe: Float64
        self.trial.spos = (self.trial.stress + abs(self.trial.stress)) / 2
        self.trial.sneg = (self.trial.stress - abs(self.trial.stress)) / 2
        if (self.trial.strain >= self.trial.dpeakmax) or (self.trial.strain <= self.trial.dpeakmin):
            Energy_Coe = self.properties.c3
        elif (self.trial.strain_increment <= 0) and (self.trial.stress >= 0):
            Energy_Coe = self.properties.c1
        elif (self.trial.strain_increment <= 0) and (self.trial.stress < 0):
            Energy_Coe = self.properties.c2
        elif (self.trial.strain_increment >= 0) and (self.trial.stress >= 0):
            Energy_Coe = self.properties.c2
        else:
            Energy_Coe = self.properties.c1
        self.trial.et = self.committed.et + (
            (
                (Energy_Coe * abs((self.committed.spos + self.trial.spos)))
                * abs(self.trial.strain_increment)
            )
            / 2
        )
        self.trial.ec = self.committed.ec + (
            (
                (Energy_Coe * abs((self.committed.sneg + self.trial.sneg)))
                * abs(self.trial.strain_increment)
            )
            / 2
        )
        self.trial.epos = self.trial.et + self.trial.ec
        self.trial.eneg = self.trial.et + self.trial.ec
        if self.trial.strain_increment < 0:
            if (
                (
                    (
                        ((self.committed.state_flag == (-5)) and (self.trial.state_flag == (-6)))
                        or ((self.committed.state_flag == 6) and (self.trial.state_flag == 7))
                    )
                    or ((self.committed.state_flag == (-7)) and (self.trial.state_flag == 7))
                )
                or ((self.committed.state_flag == 2) and (self.trial.state_flag == 4))
            ) or ((self.committed.state_flag == 12) and (self.trial.state_flag == 4)):
                self.trial.dmg_sneg = 0.0
                self.trial.enegnorm = 0.0
                self.committed.ec_neg = 0.0
                self.trial.ec_neg = 0.0
                self.committed.et_neg = 0.0
                self.trial.et_neg = 0.0
                self.committed.sneg_neg = 0.0
                self.trial.sneg_neg = 0.0
                self.committed.spos_neg = 0.0
                self.trial.spos_neg = 0.0
            if self.trial.epos >= self.ed0pos:
                self.trial.spos_pos = (self.trial.stress + abs(self.trial.stress)) / 2
                self.trial.sneg_pos = (self.trial.stress - abs(self.trial.stress)) / 2
                if (self.trial.strain >= self.trial.dpeakmax) or (
                    self.trial.strain <= self.trial.dpeakmin
                ):
                    Energy_Coe = self.properties.c3
                elif (self.trial.strain_increment <= 0) and (self.trial.stress >= 0):
                    Energy_Coe = self.properties.c1
                elif (self.trial.strain_increment <= 0) and (self.trial.stress < 0):
                    Energy_Coe = self.properties.c2
                self.trial.et_pos = self.committed.et_pos + (
                    (
                        (Energy_Coe * abs((self.committed.spos_pos + self.trial.spos_pos)))
                        * abs(self.trial.strain_increment)
                    )
                    / 2
                )
                self.trial.ec_pos = self.committed.ec_pos + (
                    (
                        (Energy_Coe * abs((self.committed.sneg_pos + self.trial.sneg_pos)))
                        * abs(self.trial.strain_increment)
                    )
                    / 2
                )
                self.trial.epos_pos = self.trial.et_pos + self.trial.ec_pos
                self.trial.eposnorm = _maximum(
                    0.0, (self.trial.epos_pos / (self.ed1pos - self.ed0pos))
                )
                if self.trial.damage_active == 1:
                    self.trial.dmg_spos = _minimum(
                        (self.properties.solpe_post_capping * self.trial.eposnorm), 1
                    )
                if self.trial.hardening_strength_damage_active == 1:
                    self.trial.dmg_spos = _minimum(
                        (self.properties.solpe_post_yielding * self.trial.eposnorm), 1
                    )
        if self.trial.strain_increment > 0:
            if (
                (
                    (
                        ((self.committed.state_flag == 5) and (self.trial.state_flag == 6))
                        or ((self.committed.state_flag == (-6)) and (self.trial.state_flag == (-7)))
                    )
                    or ((self.committed.state_flag == 7) and (self.trial.state_flag == (-7)))
                )
                or ((self.committed.state_flag == (-2)) and (self.trial.state_flag == (-4)))
            ) or ((self.committed.state_flag == (-12)) and (self.trial.state_flag == (-4))):
                self.trial.dmg_spos = 0.0
                self.trial.eposnorm = 0.0
                self.committed.ec_pos = 0.0
                self.trial.ec_pos = 0.0
                self.committed.et_pos = 0.0
                self.trial.et_pos = 0.0
                self.committed.sneg_pos = 0.0
                self.trial.sneg_pos = 0.0
                self.committed.spos_pos = 0.0
                self.trial.spos_pos = 0.0
            if self.trial.epos >= self.ed0pos:
                self.trial.spos_neg = (self.trial.stress + abs(self.trial.stress)) / 2
                self.trial.sneg_neg = (self.trial.stress - abs(self.trial.stress)) / 2
                if (self.trial.strain >= self.trial.dpeakmax) or (
                    self.trial.strain <= self.trial.dpeakmin
                ):
                    Energy_Coe = self.properties.c3
                elif (self.trial.strain_increment >= 0) and (self.trial.stress < 0):
                    Energy_Coe = self.properties.c1
                elif (self.trial.strain_increment >= 0) and (self.trial.stress >= 0):
                    Energy_Coe = self.properties.c2
                self.trial.et_neg = self.committed.et_neg + (
                    (
                        (Energy_Coe * abs((self.committed.spos_neg + self.trial.spos_neg)))
                        * abs(self.trial.strain_increment)
                    )
                    / 2
                )
                self.trial.ec_neg = self.committed.ec_neg + (
                    (
                        (Energy_Coe * abs((self.committed.sneg_neg + self.trial.sneg_neg)))
                        * abs(self.trial.strain_increment)
                    )
                    / 2
                )
                self.trial.eneg_neg = self.trial.et_neg + self.trial.ec_neg
                self.trial.enegnorm = _maximum(
                    0.0, (self.trial.eneg_neg / (self.ed1neg - self.ed0neg))
                )
                if self.trial.damage_active == 1:
                    self.trial.dmg_sneg = _minimum(
                        (self.properties.solpe_post_capping * self.trial.enegnorm), 1
                    )
                if self.trial.hardening_strength_damage_active == 1:
                    self.trial.dmg_sneg = _minimum(
                        (self.properties.solpe_post_yielding * self.trial.enegnorm), 1
                    )

    def update_hardening_damage(mut self):
        var Energy_Coe: Float64
        self.trial.spos_hard = (self.trial.stress + abs(self.trial.stress)) / 2
        self.trial.sneg_hard = (self.trial.stress - abs(self.trial.stress)) / 2
        Energy_Coe = 1.0
        self.trial.et_hard = self.committed.et_hard + (
            (
                (Energy_Coe * abs((self.committed.spos_hard + self.trial.spos_hard)))
                * abs(self.trial.strain_increment)
            )
            / 2
        )
        self.trial.ec_hard = self.committed.ec_hard + (
            (
                (Energy_Coe * abs((self.committed.sneg_hard + self.trial.sneg_hard)))
                * abs(self.trial.strain_increment)
            )
            / 2
        )
        self.trial.epos_hard = self.trial.et_hard + self.trial.ec_hard
        self.trial.eneg_hard = self.trial.et_hard + self.trial.ec_hard
        if (self.trial.strain_increment < 0) and (self.trial.dpeakmax > self.dypos):
            if (
                (
                    ((self.committed.state_flag == (-5)) and (self.trial.state_flag == (-6)))
                    or ((self.committed.state_flag == 6) and (self.trial.state_flag == 7))
                )
                or ((self.committed.state_flag == (-7)) and (self.trial.state_flag == 7))
            ) or ((self.committed.state_flag == 12) and (self.trial.state_flag == 4)):
                self.committed.ec_neg_hard = 0.0
                self.trial.ec_neg_hard = 0.0
                self.committed.et_neg_hard = 0.0
                self.trial.et_neg_hard = 0.0
                self.committed.sneg_neg_hard = 0.0
                self.trial.sneg_neg_hard = 0.0
                self.committed.spos_neg_hard = 0.0
                self.trial.spos_neg_hard = 0.0
                self.trial.enegnorm_hard = 0.0
                self.trial.eneg_neg_hard = 0.0
                self.committed.ec_neg_hard = 0.0
                self.trial.ec_neg_hard = 0.0
                self.committed.et_neg_hard = 0.0
                self.trial.et_neg_hard = 0.0
            if self.trial.epos_hard >= self.ed0pos_hard:
                self.trial.spos_pos_hard = (self.trial.stress + abs(self.trial.stress)) / 2
                self.trial.sneg_pos_hard = (self.trial.stress - abs(self.trial.stress)) / 2
                Energy_Coe = 1.0
                self.trial.et_pos_hard = self.committed.et_pos_hard + (
                    (
                        (
                            Energy_Coe
                            * abs((self.committed.spos_pos_hard + self.trial.spos_pos_hard))
                        )
                        * abs(self.trial.strain_increment)
                    )
                    / 2
                )
                self.trial.ec_pos_hard = self.committed.ec_pos_hard + (
                    (
                        (
                            Energy_Coe
                            * abs((self.committed.sneg_pos_hard + self.trial.sneg_pos_hard))
                        )
                        * abs(self.trial.strain_increment)
                    )
                    / 2
                )
                self.trial.epos_pos_hard = self.trial.et_pos_hard + self.trial.ec_pos_hard
                self.trial.eposnorm_hard = _maximum(
                    0.0, (self.trial.epos_pos_hard / (self.ed1pos_hard - self.ed0pos_hard))
                )
                self.trial.delta_pos_hard = (
                    self.properties.solpe_post_capping * self.trial.eposnorm_hard
                )
                self.trial.alpha_pos = (
                    self.properties.delta_ratio_max_hard * self.trial.eposnorm_hard
                )
        if (self.trial.strain_increment > 0) and (self.trial.dpeakmin < self.dyneg):
            if (
                (
                    ((self.committed.state_flag == 5) and (self.trial.state_flag == 6))
                    or ((self.committed.state_flag == (-6)) and (self.trial.state_flag == (-7)))
                )
                or ((self.committed.state_flag == 7) and (self.trial.state_flag == (-7)))
            ) or ((self.committed.state_flag == (-12)) and (self.trial.state_flag == (-4))):
                self.committed.ec_pos_hard = 0.0
                self.trial.ec_pos_hard = 0.0
                self.committed.et_pos_hard = 0.0
                self.trial.et_pos_hard = 0.0
                self.committed.sneg_pos_hard = 0.0
                self.trial.sneg_pos_hard = 0.0
                self.committed.spos_pos_hard = 0.0
                self.trial.spos_pos_hard = 0.0
                self.trial.eposnorm_hard = 0.0
                self.trial.epos_pos_hard = 0.0
                self.committed.ec_pos_hard = 0.0
                self.trial.ec_pos_hard = 0.0
                self.committed.et_pos_hard = 0.0
                self.trial.et_pos_hard = 0.0
            if self.trial.epos_hard >= self.ed0pos_hard:
                self.trial.spos_neg_hard = (self.trial.stress + abs(self.trial.stress)) / 2
                self.trial.sneg_neg_hard = (self.trial.stress - abs(self.trial.stress)) / 2
                Energy_Coe = 1.0
                self.trial.et_neg_hard = self.committed.et_neg_hard + (
                    (
                        (
                            Energy_Coe
                            * abs((self.committed.spos_neg_hard + self.trial.spos_neg_hard))
                        )
                        * abs(self.trial.strain_increment)
                    )
                    / 2
                )
                self.trial.ec_neg_hard = self.committed.ec_neg_hard + (
                    (
                        (
                            Energy_Coe
                            * abs((self.committed.sneg_neg_hard + self.trial.sneg_neg_hard))
                        )
                        * abs(self.trial.strain_increment)
                    )
                    / 2
                )
                self.trial.eneg_neg_hard = self.trial.et_neg_hard + self.trial.ec_neg_hard
                self.trial.enegnorm_hard = _maximum(
                    0.0, (self.trial.eneg_neg_hard / (self.ed1neg_hard - self.ed0neg_hard))
                )
                self.trial.delta_neg_hard = (
                    self.properties.solpe_post_capping * self.trial.enegnorm_hard
                )
                self.trial.alpha_neg = (
                    self.properties.delta_ratio_max_hard * self.trial.enegnorm_hard
                )

    def _case_positive_1(mut self):
        self.trial.stress = (self.trial.slope_pos * self.trial.strain) + self.trial.intcpt_slope_pos
        self.trial.tangent = self.trial.slope_pos

    def _case_negative_1(mut self):
        self.trial.stress = -(
            (self.trial.slope_neg * abs(self.trial.strain)) - self.trial.intcpt_slope_neg
        )
        self.trial.tangent = self.trial.slope_neg

    def _case_positive_12(mut self):
        self.trial.damage_active = 0
        self.trial.hardening_damage_active = 1
        self.trial.hardening_strength_damage_active = 1
        if self.ben_mark > 0:
            self.trial.tangent = self.trial.slope_pos
            self.trial.stress = (
                self.trial.slope_pos * self.trial.strain
            ) + self.trial.intcpt_slope_pos
        elif self.ben_mark < 0:
            self.trial.tangent = self.trial.slope_pos
            self.trial.stress = (
                self.trial.slope_pos * abs(self.trial.strain)
            ) + self.trial.intcpt_slope_pos
        self.trial.dpeakmax = self.trial.strain
        if self.trial.hardening_damage_active == 1:
            self.update_hardening_damage()
        if self.trial.hardening_strength_damage_active == 1:
            self.update_damage()

    def _case_negative_12(mut self):
        self.trial.damage_active = 0
        self.trial.hardening_damage_active = 1
        self.trial.hardening_strength_damage_active = 1
        if self.ben_mark > 0:
            self.trial.tangent = self.trial.slope_neg
            self.trial.stress = -(
                (self.trial.slope_neg * abs(self.trial.strain)) - self.trial.intcpt_slope_neg
            )
            self.trial.d12neg = self.trial.strain
            self.trial.f12neg = self.trial.stress
        elif self.ben_mark < 0:
            self.trial.tangent = self.trial.slope_neg
            self.trial.stress = -(
                (self.trial.slope_neg * abs(self.trial.strain)) - self.trial.intcpt_slope_neg
            )
            self.trial.d_12neg = self.trial.strain
            self.trial.f_12neg = self.trial.stress
        self.trial.dpeakmin = self.trial.strain
        if self.trial.hardening_damage_active == 1:
            self.update_hardening_damage()
        if self.trial.hardening_strength_damage_active == 1:
            self.update_damage()

    def _case_positive_2(mut self):
        self.trial.damage_active = 1
        self.trial.hardening_damage_active = 0
        self.trial.hardening_strength_damage_active = 0
        if self.ben_mark > 0:
            self.trial.tangent = self.properties.softening_positive
            self.trial.stress = (
                self.properties.softening_positive * abs(self.trial.strain)
            ) + self.trial.intcpt_deg_pos
        elif self.ben_mark < 0:
            self.trial.tangent = self.properties.softening_positive
            self.trial.stress = (
                self.properties.softening_positive * abs(self.trial.strain)
            ) + self.trial.intcpt_deg_pos
            self.trial.d_2 = self.trial.strain
            self.trial.f_2 = self.trial.stress
        if self.trial.damage_active == 1:
            self.update_damage()

    def _case_negative_2(mut self):
        self.trial.damage_active = 1
        self.trial.hardening_damage_active = 0
        self.trial.hardening_strength_damage_active = 0
        if self.ben_mark > 0:
            self.trial.tangent = self.properties.softening_negative
            self.trial.stress = -(
                (self.properties.softening_negative * abs(self.trial.strain))
                + self.trial.intcpt_deg_neg
            )
            self.trial.d2neg = self.trial.strain
            self.trial.f2neg = self.trial.stress
        elif self.ben_mark < 0:
            self.trial.tangent = self.properties.softening_negative
            self.trial.stress = -(
                (self.properties.softening_negative * abs(self.trial.strain))
                + self.trial.intcpt_deg_neg
            )
            self.trial.d_2neg = self.trial.strain
            self.trial.f_2neg = self.trial.stress
        if self.trial.damage_active == 1:
            self.update_damage()

    def _case_positive_3(mut self):
        self.trial.damage_active = 0
        self.trial.hardening_damage_active = 0
        self.trial.hardening_strength_damage_active = 0
        if self.ben_mark > 0:
            self.trial.tangent = -0.0001
            self.trial.stress = self.trial.r_frespos
            self.trial.d3 = self.trial.strain
            self.trial.f3 = self.trial.stress
        elif self.ben_mark < 0:
            self.trial.tangent = -0.0001
            self.trial.stress = self.trial.r_frespos
            self.trial.d_3 = self.trial.strain
            self.trial.f_3 = self.trial.stress

    def _case_negative_3(mut self):
        self.trial.damage_active = 0
        self.trial.hardening_damage_active = 0
        self.trial.hardening_strength_damage_active = 0
        if self.ben_mark > 0:
            self.trial.tangent = -0.0001
            self.trial.stress = self.trial.r_fresneg
            self.trial.d3neg = self.trial.strain
            self.trial.f3neg = self.trial.stress
        elif self.ben_mark < 0:
            self.trial.tangent = -0.0001
            self.trial.stress = self.trial.r_fresneg
            self.trial.d_3neg = self.trial.strain
            self.trial.f_3neg = self.trial.stress

    def _case_positive_30(mut self):
        self.trial.damage_active = 0
        self.trial.hardening_damage_active = 0
        self.trial.hardening_strength_damage_active = 0
        if self.ben_mark > 0:
            self.trial.tangent = self.properties.softening_positive
            self.trial.stress = (
                self.properties.softening_positive * abs(self.trial.strain)
            ) + self.trial.intcpt_res_pos
        elif self.ben_mark < 0:
            self.trial.tangent = self.properties.softening_positive
            self.trial.stress = (
                self.properties.softening_positive * abs(self.trial.strain)
            ) + self.trial.intcpt_res_pos

    def _case_negative_30(mut self):
        self.trial.damage_active = 0
        self.trial.hardening_damage_active = 0
        self.trial.hardening_strength_damage_active = 0
        if self.ben_mark > 0:
            self.trial.tangent = self.properties.softening_negative
            self.trial.stress = -(
                (self.properties.softening_negative * abs(self.trial.strain))
                + self.trial.intcpt_res_neg
            )
        elif self.ben_mark < 0:
            self.trial.tangent = self.properties.softening_negative
            self.trial.stress = -(
                (self.properties.softening_negative * abs(self.trial.strain))
                + self.trial.intcpt_res_neg
            )

    def _case_positive_40(mut self):
        self.trial.damage_active = 0
        self.trial.hardening_damage_active = 0
        self.trial.hardening_strength_damage_active = 0
        if self.ben_mark > 0:
            self.trial.tangent = -0.0001
            self.trial.stress = 0.0
        elif self.ben_mark < 0:
            self.trial.tangent = -0.0001
            self.trial.stress = 0.0

    def _case_negative_40(mut self):
        self.trial.damage_active = 0
        self.trial.hardening_damage_active = 0
        self.trial.hardening_strength_damage_active = 0
        if self.ben_mark > 0:
            self.trial.tangent = -0.0001
            self.trial.stress = 0.0
        elif self.ben_mark < 0:
            self.trial.tangent = -0.0001
            self.trial.stress = 0.0

    def _case_positive_31(mut self):
        if self.committed.state_flag != 31:
            self.update_peaks()
        self.trial.tangent = (self.trial.ffmax - self.trial.ffmin) / (
            self.trial.dpeakmax - self.trial.dpeakmin
        )
        self.trial.stress = (
            self.trial.tangent * (self.trial.strain - self.trial.dpeakmax)
        ) + self.trial.ffmax
        self.check_envelope()

    def _case_positive_41(mut self):
        self.trial.tangent = 0.0001
        self.trial.stress = 0.0

    def _case_positive_4(mut self):
        self.update_peaks()
        self.dirtag = 1
        self.mto_rref = (self.trial.ffmax - self.trial.ffmin) / (
            self.trial.dpeakmax - self.trial.dpeakmin
        )
        self.spline_parameters(
            self.mto_rref,
            self.trial.dpeakmax,
            self.trial.r_dcappos,
            self.trial.dpeakmin,
            self.trial.r_dcapneg,
        )
        self.krel = (
            pow(
                (
                    self.mto_rref
                    / ((self.properties.elastic_positive + self.properties.elastic_negative) / 2)
                ),
                self.kr_r,
            )
            * (self.properties.elastic_positive + self.properties.elastic_negative)
        ) / 2
        self.kun = _minimum(
            (self.ku_r * self.mto_rref),
            ((self.properties.elastic_positive + self.properties.elastic_negative) / 2),
        )
        self.e = (self.er * (self.trial.ffmax - self.trial.ffmin)) * (
            (self.trial.dpeakmax - self.trial.dpeakmin)
            - ((self.trial.ffmax - self.trial.ffmin) / self.properties.elastic_positive)
        )
        self.spline_curve(
            1,
            self.trial.dpeakmin,
            self.trial.ffmin,
            self.trial.dpeakmax,
            self.trial.ffmax,
            self.krel,
            self.kun,
            self.e,
            self.trial.strain,
        )
        self.trial.stress = self.fspl
        if self.trial.damage_active == 1:
            self.update_damage()
        if self.trial.hardening_damage_active == 1:
            self.update_hardening_damage()
        if self.trial.hardening_strength_damage_active == 1:
            self.update_damage()
        self.trial.dpeakmin_inner = self.trial.strain
        self.trial.ffmin_inner = self.trial.stress

    def _case_positive_5(mut self):
        self.spline_curve(
            1,
            self.trial.dpeakmin,
            self.trial.ffmin,
            self.trial.dpeakmax,
            self.trial.ffmax,
            self.krel,
            self.kun,
            self.e,
            self.trial.strain,
        )
        self.trial.stress = self.fspl
        if self.trial.damage_active == 1:
            self.update_damage()
        if self.trial.hardening_damage_active == 1:
            self.update_hardening_damage()
        if self.trial.hardening_strength_damage_active == 1:
            self.update_damage()
        self.check_envelope()

    def _case_positive_6(mut self):
        self.update_peaks()
        if self.committed.state_flag != 6:
            self.mto_rref = (self.trial.ffmax - self.trial.ffmin) / (
                self.trial.dpeakmax - self.trial.dpeakmin
            )
            self.spline_parameters(
                self.mto_rref,
                self.trial.dpeakmax,
                self.trial.r_dcappos,
                self.trial.dpeakmin,
                self.trial.r_dcapneg,
            )
            self.krel = (
                pow(
                    (
                        self.mto_rref
                        / (
                            (self.properties.elastic_positive + self.properties.elastic_negative)
                            / 2
                        )
                    ),
                    self.kr_r,
                )
                * (self.properties.elastic_positive + self.properties.elastic_negative)
            ) / 2
            self.kun = _minimum(
                (self.ku_r * self.mto_rref),
                ((self.properties.elastic_positive + self.properties.elastic_negative) / 2),
            )
            self.e = (self.er * (self.trial.ffmax - self.trial.ffmin)) * (
                (self.trial.dpeakmax - self.trial.dpeakmin)
                - ((self.trial.ffmax - self.trial.ffmin) / self.properties.elastic_negative)
            )
        if self.committed.state_flag != 6:
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.committed.strain,
            )
            self.trial.benchmark56_up = self.fspl
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.committed.strain,
            )
            self.trial.benchmark56_down = self.fspl
        if (self.trial.ffmin_inner <= self.trial.benchmark56_up) and (
            self.trial.ffmin_inner >= self.trial.benchmark56_down
        ):
            if self.committed.state_flag != 6:
                self.x = self.committed.strain
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.trial.fouter_pn_min = self.fspl
                self.ekouter_pn = self.trial.tangent
                self.x = self.committed.strain
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_np = self.fspl
                self.ekouter_np = self.trial.tangent
                self.trial.in_cyc_fac = (self.fouter_np - self.trial.ffmin_inner) / (
                    self.fouter_np - self.trial.fouter_pn_min
                )
            self.x = self.trial.strain
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.fouter_np = self.fspl
            self.ekouter_np = self.trial.tangent
            self.x = self.trial.dpeakmin + (self.trial.strain - self.trial.dpeakmin_inner)
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.finner = self.fouter_np - (
                self.trial.in_cyc_fac
                * (
                    self.fouter_np
                    - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                )
            )
            self.ekinner = (
                (
                    (self.trial.tangent - self.ekouter_np)
                    / (
                        self.fouter_np
                        - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                    )
                )
                * (
                    self.trial.in_cyc_fac
                    * (
                        self.fouter_np
                        - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                    )
                )
            ) + self.ekouter_np
            self.trial.tangent = self.ekinner
            self.trial.stress = _minimum(self.finner, self.fouter_np)
            if self.trial.stress == self.fouter_np:
                self.trial.tangent = self.ekouter_np
                self.trial.state_flag = -5
        if self.trial.ffmin_inner < self.trial.benchmark56_down:
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.strain,
            )
            self.fouter_pn = self.fspl
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.strain,
            )
            self.fouter_np = self.fspl
            self.ekouter_np = self.trial.tangent
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.dpeakmax,
            )
            self.trial.stress = self.trial.ffmin_inner + (
                self.trial.tangent * (self.trial.strain - self.trial.dpeakmin_inner)
            )
            self.trial.stress = _minimum(self.trial.stress, self.fouter_np)
            if self.trial.stress == self.fouter_np:
                self.trial.tangent = self.ekouter_np
                self.trial.state_flag = -5
            if (
                (self.trial.stress >= self.fouter_pn) and (self.committed.stress < self.fouter_pn)
            ) and (self.trial.stress < self.fouter_np):
                self.trial.dpeakmin_inner = self.trial.strain
                self.trial.ffmin_inner = self.trial.stress
                self.x = self.trial.strain
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.trial.fouter_pn_min = self.fspl
                self.ekouter_pn = self.trial.tangent
                self.x = self.trial.strain
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_np = self.fspl
                self.ekouter_np = self.trial.tangent
                self.trial.in_cyc_fac = (self.fouter_np - self.trial.ffmin_inner) / (
                    self.fouter_np - self.trial.fouter_pn_min
                )
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.dpeakmin,
            )
            if (
                (self.trial.stress >= self.fouter_pn) and (self.committed.stress > self.fouter_pn)
            ) and (self.trial.stress < self.fouter_np):
                self.x = self.trial.strain
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_np = self.fspl
                self.ekouter_np = self.trial.tangent
                self.x = self.trial.dpeakmin + (self.trial.strain - self.trial.dpeakmin_inner)
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.finner = self.fouter_np - (
                    self.trial.in_cyc_fac
                    * (
                        self.fouter_np
                        - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                    )
                )
                self.ekinner = (
                    (
                        (self.trial.tangent - self.ekouter_np)
                        / (
                            self.fouter_np
                            - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                        )
                    )
                    * (
                        self.trial.in_cyc_fac
                        * (
                            self.fouter_np
                            - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                        )
                    )
                ) + self.ekouter_np
                self.trial.tangent = self.ekinner
                self.trial.stress = _minimum(self.finner, self.fouter_np)
                if self.trial.stress == self.fouter_np:
                    self.trial.tangent = self.ekouter_np
                    self.trial.state_flag = -5
        if self.trial.ffmin_inner > self.trial.benchmark56_up:
            if self.committed.state_flag != 6:
                self.trial.in_cyc_fac = self.trial.ffmin_inner - self.trial.benchmark56_up
            self.x = self.trial.strain
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.trial.stress = self.fspl + (
                self.trial.in_cyc_fac
                + (
                    ((-self.trial.in_cyc_fac) / (self.trial.dpeakmax - self.trial.dpeakmin_inner))
                    * (self.trial.strain - self.trial.dpeakmin_inner)
                )
            )
            self.trial.tangent = self.trial.tangent - (
                self.trial.in_cyc_fac / (self.trial.dpeakmax - self.trial.dpeakmin_inner)
            )
        if self.trial.damage_active == 1:
            self.update_damage()
        if self.trial.hardening_damage_active == 1:
            self.update_hardening_damage()
        if self.trial.hardening_strength_damage_active == 1:
            self.update_damage()
        self.check_envelope()

    def _case_positive_7(mut self):
        self.update_peaks()
        if self.committed.state_flag != 7:
            self.mto_rref = (self.trial.ffmax - self.trial.ffmin) / (
                self.trial.dpeakmax - self.trial.dpeakmin
            )
            self.spline_parameters(
                self.mto_rref,
                self.trial.dpeakmax,
                self.trial.r_dcappos,
                self.trial.dpeakmin,
                self.trial.r_dcapneg,
            )
            self.krel = (
                pow(
                    (
                        self.mto_rref
                        / (
                            (self.properties.elastic_positive + self.properties.elastic_negative)
                            / 2
                        )
                    ),
                    self.kr_r,
                )
                * (self.properties.elastic_positive + self.properties.elastic_negative)
            ) / 2
            self.kun = _minimum(
                (self.ku_r * self.mto_rref),
                ((self.properties.elastic_positive + self.properties.elastic_negative) / 2),
            )
            self.e = (self.er * (self.trial.ffmax - self.trial.ffmin)) * (
                (self.trial.dpeakmax - self.trial.dpeakmin)
                - ((self.trial.ffmax - self.trial.ffmin) / self.properties.elastic_positive)
            )
        if self.committed.state_flag != 7:
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.committed.strain,
            )
            self.trial.benchmark67_up = self.fspl
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.committed.strain,
            )
            self.trial.benchmark67_down = self.fspl
        if (self.trial.ffmax_inner_inner <= self.trial.benchmark67_up) and (
            self.trial.ffmax_inner_inner >= self.trial.benchmark67_down
        ):
            if self.committed.state_flag != 7:
                self.x = self.committed.strain
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_pn = self.fspl
                self.ekouter_pn = self.trial.tangent
                self.x = self.committed.strain
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.trial.fouter_np_max = self.fspl
                self.ekouter_np = self.trial.tangent
                self.trial.in_cyc_fac = (self.trial.ffmax_inner_inner - self.fouter_pn) / (
                    self.trial.fouter_np_max - self.fouter_pn
                )
            self.x = self.trial.strain
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.fouter_pn = self.fspl
            self.ekouter_pn = self.trial.tangent
            self.x = (
                -abs((self.trial.dpeakmax_inner_inner - self.trial.strain))
            ) + self.trial.dpeakmax
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.finner = self.fouter_pn + (
                self.trial.in_cyc_fac
                * (
                    (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                    - self.fouter_pn
                )
            )
            self.ekinner = (
                (
                    (self.trial.tangent - self.ekouter_pn)
                    / (
                        (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                        - self.fouter_pn
                    )
                )
                * (
                    self.trial.in_cyc_fac
                    * (
                        (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                        - self.fouter_pn
                    )
                )
            ) + self.ekouter_pn
            self.trial.tangent = self.ekinner
            self.trial.stress = _maximum(self.finner, self.fouter_pn)
            if self.trial.stress == self.fouter_pn:
                self.trial.tangent = self.ekouter_pn
                self.trial.state_flag = 5
        if self.trial.ffmax_inner_inner > self.trial.benchmark67_up:
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.strain,
            )
            self.fouter_np = self.fspl
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.strain,
            )
            self.fouter_pn = self.fspl
            self.ekouter_pn = self.trial.tangent
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.dpeakmax,
            )
            self.trial.stress = self.trial.ffmax_inner_inner - (
                self.trial.tangent * (self.trial.dpeakmax_inner_inner - self.trial.strain)
            )
            self.trial.stress = _maximum(self.trial.stress, self.fouter_pn)
            if self.trial.stress == self.fouter_pn:
                self.trial.tangent = self.ekouter_pn
                self.trial.state_flag = 5
            if (
                (self.trial.stress <= self.fouter_np) and (self.committed.stress > self.fouter_np)
            ) and (self.trial.stress > self.fouter_pn):
                self.trial.dpeakmax_inner_inner = self.trial.strain
                self.trial.ffmax_inner_inner = self.trial.stress
                self.x = self.trial.strain
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_pn = self.fspl
                self.ekouter_pn = self.trial.tangent
                self.x = self.trial.strain
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.trial.fouter_np_max = self.fspl
                self.ekouter_np = self.trial.tangent
                self.trial.in_cyc_fac = (self.trial.ffmax_inner_inner - self.fouter_pn) / (
                    self.trial.fouter_np_max - self.fouter_pn
                )
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.dpeakmax,
            )
            if (
                (self.trial.stress <= self.fouter_np) and (self.committed.stress < self.fouter_np)
            ) and (self.trial.stress > self.fouter_pn):
                self.x = self.trial.strain
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_pn = self.fspl
                self.ekouter_pn = self.trial.tangent
                self.x = (
                    -abs((self.trial.dpeakmax_inner_inner - self.trial.strain))
                ) + self.trial.dpeakmax
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.finner = self.fouter_pn + (
                    self.trial.in_cyc_fac
                    * (
                        (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                        - self.fouter_pn
                    )
                )
                self.ekinner = (
                    (
                        (self.trial.tangent - self.ekouter_pn)
                        / (
                            (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                            - self.fouter_pn
                        )
                    )
                    * (
                        self.trial.in_cyc_fac
                        * (
                            (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                            - self.fouter_pn
                        )
                    )
                ) + self.ekouter_pn
                self.trial.tangent = self.ekinner
                self.trial.stress = _maximum(self.finner, self.fouter_pn)
                if self.trial.stress == self.fouter_pn:
                    self.trial.tangent = self.ekouter_pn
                    self.trial.state_flag = 5
        if self.trial.ffmax_inner_inner < self.trial.benchmark67_down:
            if self.committed.state_flag != 7:
                self.trial.in_cyc_fac = self.trial.benchmark67_down - self.trial.ffmax_inner_inner
            self.x = self.trial.strain
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.trial.stress = self.fspl - (
                self.trial.in_cyc_fac
                + (
                    (
                        (-self.trial.in_cyc_fac)
                        / (self.trial.dpeakmax_inner_inner - self.trial.dpeakmin)
                    )
                    * (self.trial.dpeakmax_inner_inner - self.trial.strain)
                )
            )
            self.trial.tangent = self.trial.tangent - (
                self.trial.in_cyc_fac / (self.trial.dpeakmax_inner_inner - self.trial.dpeakmin)
            )
        if self.trial.damage_active == 1:
            self.update_damage()
        if self.trial.hardening_damage_active == 1:
            self.update_hardening_damage()
        if self.trial.hardening_strength_damage_active == 1:
            self.update_damage()
        self.check_envelope()

    def _case_negative_4(mut self):
        self.update_peaks()
        self.dirtag = 0
        self.mto_rref = (self.trial.ffmax - self.trial.ffmin) / (
            self.trial.dpeakmax - self.trial.dpeakmin
        )
        self.spline_parameters(
            self.mto_rref,
            self.trial.dpeakmax,
            self.trial.r_dcappos,
            self.trial.dpeakmin,
            self.trial.r_dcapneg,
        )
        self.krel = (
            pow(
                (
                    self.mto_rref
                    / ((self.properties.elastic_positive + self.properties.elastic_negative) / 2)
                ),
                self.kr_r,
            )
            * (self.properties.elastic_positive + self.properties.elastic_negative)
        ) / 2
        self.kun = _minimum(
            (self.ku_r * self.mto_rref),
            ((self.properties.elastic_positive + self.properties.elastic_negative) / 2),
        )
        self.e = (self.er * (self.trial.ffmax - self.trial.ffmin)) * (
            (self.trial.dpeakmax - self.trial.dpeakmin)
            - ((self.trial.ffmax - self.trial.ffmin) / self.properties.elastic_negative)
        )
        self.spline_curve(
            0,
            self.trial.dpeakmin,
            self.trial.ffmin,
            self.trial.dpeakmax,
            self.trial.ffmax,
            self.krel,
            self.kun,
            self.e,
            self.trial.strain,
        )
        self.trial.stress = self.fspl
        if self.trial.damage_active == 1:
            self.update_damage()
        if self.trial.hardening_damage_active == 1:
            self.update_hardening_damage()
        if self.trial.hardening_strength_damage_active == 1:
            self.update_damage()
        self.trial.dpeakmax_inner = self.trial.strain
        self.trial.ffmax_inner = self.trial.stress

    def _case_negative_5(mut self):
        self.spline_curve(
            0,
            self.trial.dpeakmin,
            self.trial.ffmin,
            self.trial.dpeakmax,
            self.trial.ffmax,
            self.krel,
            self.kun,
            self.e,
            self.trial.strain,
        )
        self.trial.stress = self.fspl
        if self.trial.damage_active == 1:
            self.update_damage()
        if self.trial.hardening_damage_active == 1:
            self.update_hardening_damage()
        if self.trial.hardening_strength_damage_active == 1:
            self.update_damage()
        self.check_envelope()

    def _case_negative_6(mut self):
        self.update_peaks()
        if self.committed.state_flag != (-6):
            self.mto_rref = (self.trial.ffmax - self.trial.ffmin) / (
                self.trial.dpeakmax - self.trial.dpeakmin
            )
            self.spline_parameters(
                self.mto_rref,
                self.trial.dpeakmax,
                self.trial.r_dcappos,
                self.trial.dpeakmin,
                self.trial.r_dcapneg,
            )
            self.krel = (
                pow(
                    (
                        self.mto_rref
                        / (
                            (self.properties.elastic_positive + self.properties.elastic_negative)
                            / 2
                        )
                    ),
                    self.kr_r,
                )
                * (self.properties.elastic_positive + self.properties.elastic_negative)
            ) / 2
            self.kun = _minimum(
                (self.ku_r * self.mto_rref),
                ((self.properties.elastic_positive + self.properties.elastic_negative) / 2),
            )
            self.e = (self.er * (self.trial.ffmax - self.trial.ffmin)) * (
                (self.trial.dpeakmax - self.trial.dpeakmin)
                - ((self.trial.ffmax - self.trial.ffmin) / self.properties.elastic_negative)
            )
        if self.committed.state_flag != (-6):
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.committed.strain,
            )
            self.trial.benchmark_neg_56_up = self.fspl
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.committed.strain,
            )
            self.trial.benchmark_neg_56_down = self.fspl
        if (self.trial.ffmax_inner <= self.trial.benchmark_neg_56_up) and (
            self.trial.ffmax_inner >= self.trial.benchmark_neg_56_down
        ):
            if self.committed.state_flag != (-6):
                self.x = self.committed.strain
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_pn = self.fspl
                self.ekouter_pn = self.trial.tangent
                self.x = self.committed.strain
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.trial.fouter_np_max = self.fspl
                self.ekouter_np = self.trial.tangent
                self.trial.in_cyc_fac = (self.trial.ffmax_inner - self.fouter_pn) / (
                    self.trial.fouter_np_max - self.fouter_pn
                )
            self.x = self.trial.strain
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.fouter_pn = self.fspl
            self.ekouter_pn = self.trial.tangent
            self.x = (-abs((self.trial.dpeakmax_inner - self.trial.strain))) + self.trial.dpeakmax
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.finner = self.fouter_pn + (
                self.trial.in_cyc_fac
                * (
                    (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                    - self.fouter_pn
                )
            )
            self.ekinner = (
                (
                    (self.trial.tangent - self.ekouter_pn)
                    / (
                        (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                        - self.fouter_pn
                    )
                )
                * (
                    self.trial.in_cyc_fac
                    * (
                        (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                        - self.fouter_pn
                    )
                )
            ) + self.ekouter_pn
            self.trial.tangent = self.ekinner
            self.trial.stress = _maximum(self.finner, self.fouter_pn)
            if self.trial.stress == self.fouter_pn:
                self.trial.tangent = self.ekouter_pn
                self.trial.state_flag = 5
        if self.trial.ffmax_inner > self.trial.benchmark_neg_56_up:
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.strain,
            )
            self.fouter_np = self.fspl
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.strain,
            )
            self.fouter_pn = self.fspl
            self.ekouter_pn = self.trial.tangent
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.dpeakmax,
            )
            self.trial.stress = self.trial.ffmax_inner - (
                self.trial.tangent * (self.trial.dpeakmax_inner - self.trial.strain)
            )
            self.trial.stress = _maximum(self.trial.stress, self.fouter_pn)
            if self.trial.stress == self.fouter_pn:
                self.trial.tangent = self.ekouter_pn
                self.trial.state_flag = 5
            if (
                (self.trial.stress <= self.fouter_np) and (self.committed.stress > self.fouter_np)
            ) and (self.trial.stress > self.fouter_pn):
                self.trial.dpeakmax_inner = self.trial.strain
                self.trial.ffmax_inner = self.trial.stress
                self.x = self.trial.strain
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_pn = self.fspl
                self.ekouter_pn = self.trial.tangent
                self.x = self.trial.strain
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.trial.fouter_np_max = self.fspl
                self.ekouter_np = self.trial.tangent
                self.trial.in_cyc_fac = (self.trial.ffmax_inner - self.fouter_pn) / (
                    self.trial.fouter_np_max - self.fouter_pn
                )
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.dpeakmax,
            )
            if (
                (self.trial.stress <= self.fouter_np) and (self.committed.stress < self.fouter_np)
            ) and (self.trial.stress > self.fouter_pn):
                self.x = self.trial.strain
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_pn = self.fspl
                self.ekouter_pn = self.trial.tangent
                self.x = (
                    -abs((self.trial.dpeakmax_inner - self.trial.strain))
                ) + self.trial.dpeakmax
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.finner = self.fouter_pn + (
                    self.trial.in_cyc_fac
                    * (
                        (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                        - self.fouter_pn
                    )
                )
                self.ekinner = (
                    (
                        (self.trial.tangent - self.ekouter_pn)
                        / (
                            (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                            - self.fouter_pn
                        )
                    )
                    * (
                        self.trial.in_cyc_fac
                        * (
                            (self.trial.fouter_np_max - abs((self.trial.ffmax - self.fspl)))
                            - self.fouter_pn
                        )
                    )
                ) + self.ekouter_pn
                self.trial.tangent = self.ekinner
                self.trial.stress = _maximum(self.finner, self.fouter_pn)
                if self.trial.stress == self.fouter_pn:
                    self.trial.tangent = self.ekouter_pn
                    self.trial.state_flag = 5
        if self.trial.ffmax_inner < self.trial.benchmark_neg_56_down:
            if self.committed.state_flag != (-6):
                self.trial.in_cyc_fac = self.trial.benchmark_neg_56_down - self.trial.ffmax_inner
            self.x = self.trial.strain
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.trial.stress = self.fspl - (
                self.trial.in_cyc_fac
                + (
                    ((-self.trial.in_cyc_fac) / (self.trial.dpeakmax_inner - self.trial.dpeakmin))
                    * (self.trial.dpeakmax_inner - self.trial.strain)
                )
            )
            self.trial.tangent = self.trial.tangent - (
                self.trial.in_cyc_fac / (self.trial.dpeakmax_inner - self.trial.dpeakmin)
            )
        if self.trial.damage_active == 1:
            self.update_damage()
        if self.trial.hardening_damage_active == 1:
            self.update_hardening_damage()
        if self.trial.hardening_strength_damage_active == 1:
            self.update_damage()
        self.check_envelope()

    def _case_negative_7(mut self):
        self.update_peaks()
        if self.committed.state_flag != (-7):
            self.mto_rref = (self.trial.ffmax - self.trial.ffmin) / (
                self.trial.dpeakmax - self.trial.dpeakmin
            )
            self.spline_parameters(
                self.mto_rref,
                self.trial.dpeakmax,
                self.trial.r_dcappos,
                self.trial.dpeakmin,
                self.trial.r_dcapneg,
            )
            self.krel = (
                pow(
                    (
                        self.mto_rref
                        / (
                            (self.properties.elastic_positive + self.properties.elastic_negative)
                            / 2
                        )
                    ),
                    self.kr_r,
                )
                * (self.properties.elastic_positive + self.properties.elastic_negative)
            ) / 2
            self.kun = _minimum(
                (self.ku_r * self.mto_rref),
                ((self.properties.elastic_positive + self.properties.elastic_negative) / 2),
            )
            self.e = (self.er * (self.trial.ffmax - self.trial.ffmin)) * (
                (self.trial.dpeakmax - self.trial.dpeakmin)
                - ((self.trial.ffmax - self.trial.ffmin) / self.properties.elastic_negative)
            )
        if self.committed.state_flag != (-7):
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.committed.strain,
            )
            self.trial.benchmark_neg_67_up = self.fspl
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.committed.strain,
            )
            self.trial.benchmark_neg_67_down = self.fspl
        if (self.trial.ffmin_inner_inner <= self.trial.benchmark_neg_67_up) and (
            self.trial.ffmin_inner_inner >= self.trial.benchmark_neg_67_down
        ):
            if self.committed.state_flag != (-7):
                self.x = self.committed.strain
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.trial.fouter_pn_min = self.fspl
                self.ekouter_pn = self.trial.tangent
                self.x = self.committed.strain
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_np = self.fspl
                self.ekouter_np = self.trial.tangent
                self.trial.in_cyc_fac = (self.fouter_np - self.trial.ffmin_inner_inner) / (
                    self.fouter_np - self.trial.fouter_pn_min
                )
            self.x = self.trial.strain
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.fouter_np = self.fspl
            self.ekouter_np = self.trial.tangent
            self.x = self.trial.dpeakmin + (self.trial.strain - self.trial.dpeakmin_inner_inner)
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.finner = self.fouter_np - (
                self.trial.in_cyc_fac
                * (
                    self.fouter_np
                    - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                )
            )
            self.ekinner = (
                (
                    (self.trial.tangent - self.ekouter_np)
                    / (
                        self.fouter_np
                        - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                    )
                )
                * (
                    self.trial.in_cyc_fac
                    * (
                        self.fouter_np
                        - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                    )
                )
            ) + self.ekouter_np
            self.trial.tangent = self.ekinner
            self.trial.stress = _minimum(self.finner, self.fouter_np)
            if self.trial.stress == self.fouter_np:
                self.trial.tangent = self.ekouter_np
                self.trial.state_flag = -5
        if self.trial.ffmin_inner_inner < self.trial.benchmark_neg_67_down:
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.strain,
            )
            self.fouter_pn = self.fspl
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.strain,
            )
            self.fouter_np = self.fspl
            self.ekouter_np = self.trial.tangent
            self.spline_curve(
                1,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.dpeakmax,
            )
            self.trial.stress = self.trial.ffmin_inner_inner + (
                self.trial.tangent * (self.trial.strain - self.trial.dpeakmin_inner_inner)
            )
            self.trial.stress = _minimum(self.trial.stress, self.fouter_np)
            if self.trial.stress == self.fouter_np:
                self.trial.tangent = self.ekouter_np
                self.trial.state_flag = -5
            if (
                (self.trial.stress >= self.fouter_pn) and (self.committed.stress < self.fouter_pn)
            ) and (self.trial.stress < self.fouter_np):
                self.trial.dpeakmin_inner_inner = self.trial.strain
                self.trial.ffmin_inner_inner = self.trial.stress
                self.x = self.trial.strain
                self.spline_curve(
                    1,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.trial.fouter_pn_min = self.fspl
                self.ekouter_pn = self.trial.tangent
                self.x = self.trial.strain
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_np = self.fspl
                self.ekouter_np = self.trial.tangent
                self.trial.in_cyc_fac = (self.fouter_np - self.trial.ffmin_inner_inner) / (
                    self.fouter_np - self.trial.fouter_pn_min
                )
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.trial.dpeakmin,
            )
            if (
                (self.trial.stress >= self.fouter_pn) and (self.committed.stress > self.fouter_pn)
            ) and (self.trial.stress < self.fouter_np):
                self.x = self.trial.strain
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.fouter_np = self.fspl
                self.ekouter_np = self.trial.tangent
                self.x = self.trial.dpeakmin + (self.trial.strain - self.trial.dpeakmin_inner_inner)
                self.spline_curve(
                    0,
                    self.trial.dpeakmin,
                    self.trial.ffmin,
                    self.trial.dpeakmax,
                    self.trial.ffmax,
                    self.krel,
                    self.kun,
                    self.e,
                    self.x,
                )
                self.finner = self.fouter_np - (
                    self.trial.in_cyc_fac
                    * (
                        self.fouter_np
                        - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                    )
                )
                self.ekinner = (
                    (
                        (self.trial.tangent - self.ekouter_np)
                        / (
                            self.fouter_np
                            - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                        )
                    )
                    * (
                        self.trial.in_cyc_fac
                        * (
                            self.fouter_np
                            - (self.trial.fouter_pn_min + abs((self.trial.ffmin - self.fspl)))
                        )
                    )
                ) + self.ekouter_np
                self.trial.tangent = self.ekinner
                self.trial.stress = _minimum(self.finner, self.fouter_np)
                if self.trial.stress == self.fouter_np:
                    self.trial.tangent = self.ekouter_np
                    self.trial.state_flag = -5
        if self.trial.ffmin_inner_inner > self.trial.benchmark_neg_67_up:
            if self.committed.state_flag != (-7):
                self.trial.in_cyc_fac = (
                    self.trial.ffmin_inner_inner - self.trial.benchmark_neg_67_up
                )
            self.x = self.trial.strain
            self.spline_curve(
                0,
                self.trial.dpeakmin,
                self.trial.ffmin,
                self.trial.dpeakmax,
                self.trial.ffmax,
                self.krel,
                self.kun,
                self.e,
                self.x,
            )
            self.trial.stress = self.fspl + (
                self.trial.in_cyc_fac
                + (
                    (
                        (-self.trial.in_cyc_fac)
                        / (self.trial.dpeakmax - self.trial.dpeakmin_inner_inner)
                    )
                    * (self.trial.strain - self.trial.dpeakmin_inner_inner)
                )
            )
            self.trial.tangent = self.trial.tangent - (
                self.trial.in_cyc_fac / (self.trial.dpeakmax - self.trial.dpeakmin_inner_inner)
            )
        if self.trial.damage_active == 1:
            self.update_damage()
        if self.trial.hardening_damage_active == 1:
            self.update_hardening_damage()
        if self.trial.hardening_strength_damage_active == 1:
            self.update_damage()
        self.check_envelope()
