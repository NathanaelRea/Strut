from std.collections import Array, List
from std.ffi import external_call
from std.math import exp, log, sqrt


def _power(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


@fieldwise_init
struct ReinforcingCurve(ImplicitlyCopyable, Movable):
    var exponent: Float64
    var reference_stress: Float64
    var weight: Float64
    var secant: Float64
    var start_strain: Float64
    var start_stress: Float64
    var start_tangent: Float64
    var end_strain: Float64
    var end_stress: Float64
    var end_tangent: Float64


struct ReinforcingSteelHistory(ImplicitlyCopyable, Movable):
    var zero_tolerance: Float64
    var buckling_reduction: Float64
    var residual_strength_fraction: Float64
    var buckling_coefficient: Float64
    var failed: Bool
    var backbone_exponent: Float64
    var natural_modulus: Float64
    var natural_hardening_strain: Float64
    var natural_hardening_stress: Float64
    var natural_hardening_modulus: Float64
    var natural_ultimate_strain: Float64
    var natural_ultimate_stress: Float64
    var natural_ultimate_modulus: Float64
    var natural_plateau_modulus: Float64
    var natural_plateau_intercept: Float64
    var natural_yield_strain: Float64
    var natural_yield_stress: Float64
    var yield_stress: Float64
    var ultimate_stress: Float64
    var elastic_modulus: Float64
    var hardening_modulus: Float64
    var hardening_strain: Float64
    var ultimate_strain: Float64
    var transition_strain: Float64
    var transition_modulus: Float64
    var isotropic_hardening: Float64
    var isotropic_limit: Float64
    var trial_hardening: Float64
    var committed_hardening: Float64
    var trial_plastic_strains: Array[Float64, 11]
    var committed_plastic_strains: Array[Float64, 11]
    var trial_fatigue: Float64
    var committed_fatigue: Float64
    var slenderness: Float64
    var fatigue_coefficient: Float64
    var fatigue_exponent: Float64
    var fatigue_degradation: Float64
    var buckling_model: Int
    var back_stress: Float64
    var curvature_exponent: Float64
    var curvature_scale: Float64
    var curvature_decay: Float64
    var curve: ReinforcingCurve
    var curves: Array[ReinforcingCurve, 11]
    var reversal_strain: Float64
    var trial_branch: Int
    var branch_memory: Int
    var positive_offset: Float64
    var negative_offset: Float64
    var maximum_strain: Float64
    var minimum_strain: Float64
    var absolute_maximum_strain: Float64
    var absolute_minimum_strain: Float64
    var cumulative_plastic_strain: Float64
    var committed_branch: Int
    var committed_positive_offset: Float64
    var committed_negative_offset: Float64
    var committed_maximum_strain: Float64
    var committed_minimum_strain: Float64
    var committed_absolute_maximum_strain: Float64
    var committed_absolute_minimum_strain: Float64
    var committed_cumulative_plastic_strain: Float64
    var trial_strain: Float64
    var trial_stress: Float64
    var trial_tangent: Float64
    var committed_strain: Float64
    var committed_stress: Float64
    var committed_tangent: Float64

    def __init__(out self, *, copy: Self):
        self.zero_tolerance = copy.zero_tolerance
        self.buckling_reduction = copy.buckling_reduction
        self.residual_strength_fraction = copy.residual_strength_fraction
        self.buckling_coefficient = copy.buckling_coefficient
        self.failed = copy.failed
        self.backbone_exponent = copy.backbone_exponent
        self.natural_modulus = copy.natural_modulus
        self.natural_hardening_strain = copy.natural_hardening_strain
        self.natural_hardening_stress = copy.natural_hardening_stress
        self.natural_hardening_modulus = copy.natural_hardening_modulus
        self.natural_ultimate_strain = copy.natural_ultimate_strain
        self.natural_ultimate_stress = copy.natural_ultimate_stress
        self.natural_ultimate_modulus = copy.natural_ultimate_modulus
        self.natural_plateau_modulus = copy.natural_plateau_modulus
        self.natural_plateau_intercept = copy.natural_plateau_intercept
        self.natural_yield_strain = copy.natural_yield_strain
        self.natural_yield_stress = copy.natural_yield_stress
        self.yield_stress = copy.yield_stress
        self.ultimate_stress = copy.ultimate_stress
        self.elastic_modulus = copy.elastic_modulus
        self.hardening_modulus = copy.hardening_modulus
        self.hardening_strain = copy.hardening_strain
        self.ultimate_strain = copy.ultimate_strain
        self.transition_strain = copy.transition_strain
        self.transition_modulus = copy.transition_modulus
        self.isotropic_hardening = copy.isotropic_hardening
        self.isotropic_limit = copy.isotropic_limit
        self.trial_hardening = copy.trial_hardening
        self.committed_hardening = copy.committed_hardening
        self.trial_plastic_strains = copy.trial_plastic_strains.copy()
        self.committed_plastic_strains = copy.committed_plastic_strains.copy()
        self.trial_fatigue = copy.trial_fatigue
        self.committed_fatigue = copy.committed_fatigue
        self.slenderness = copy.slenderness
        self.fatigue_coefficient = copy.fatigue_coefficient
        self.fatigue_exponent = copy.fatigue_exponent
        self.fatigue_degradation = copy.fatigue_degradation
        self.buckling_model = copy.buckling_model
        self.back_stress = copy.back_stress
        self.curvature_exponent = copy.curvature_exponent
        self.curvature_scale = copy.curvature_scale
        self.curvature_decay = copy.curvature_decay
        self.curve = copy.curve
        self.curves = copy.curves.copy()
        self.reversal_strain = copy.reversal_strain
        self.trial_branch = copy.trial_branch
        self.branch_memory = copy.branch_memory
        self.positive_offset = copy.positive_offset
        self.negative_offset = copy.negative_offset
        self.maximum_strain = copy.maximum_strain
        self.minimum_strain = copy.minimum_strain
        self.absolute_maximum_strain = copy.absolute_maximum_strain
        self.absolute_minimum_strain = copy.absolute_minimum_strain
        self.cumulative_plastic_strain = copy.cumulative_plastic_strain
        self.committed_branch = copy.committed_branch
        self.committed_positive_offset = copy.committed_positive_offset
        self.committed_negative_offset = copy.committed_negative_offset
        self.committed_maximum_strain = copy.committed_maximum_strain
        self.committed_minimum_strain = copy.committed_minimum_strain
        self.committed_absolute_maximum_strain = copy.committed_absolute_maximum_strain
        self.committed_absolute_minimum_strain = copy.committed_absolute_minimum_strain
        self.committed_cumulative_plastic_strain = copy.committed_cumulative_plastic_strain
        self.trial_strain = copy.trial_strain
        self.trial_stress = copy.trial_stress
        self.trial_tangent = copy.trial_tangent
        self.committed_strain = copy.committed_strain
        self.committed_stress = copy.committed_stress
        self.committed_tangent = copy.committed_tangent

    def __init__(out self, values: List[Float64]):
        self.zero_tolerance = 1.0e-14
        self.yield_stress = values[0]
        self.ultimate_stress = values[1]
        self.elastic_modulus = values[2]
        self.hardening_modulus = values[3]
        self.hardening_strain = values[4]
        self.ultimate_strain = values[5]
        self.buckling_model = Int(values[6])
        self.slenderness = values[7]
        self.buckling_coefficient = values[8]
        self.buckling_reduction = min(max(values[9], 0.0), 1.0)
        self.residual_strength_fraction = values[10]
        self.fatigue_coefficient = 9.9e30
        self.fatigue_exponent = 1.0
        self.fatigue_degradation = 0.0
        if values[11] != 0.0 and values[12] != 0.0:
            self.fatigue_coefficient = values[11]
            self.fatigue_exponent = 1.0 / values[12]
            if values[13] != 0.0:
                self.fatigue_degradation = _power(
                    self.fatigue_coefficient / values[13], self.fatigue_exponent
                )
        self.curvature_exponent = values[14]
        self.curvature_scale = values[15]
        self.curvature_decay = values[16]
        self.isotropic_hardening = values[17]
        self.isotropic_limit = values[18]

        var yield_stretch = 1.0 + self.yield_stress / self.elastic_modulus
        self.natural_yield_strain = log(yield_stretch)
        self.natural_yield_stress = self.yield_stress * yield_stretch
        self.natural_modulus = self.natural_yield_stress / self.natural_yield_strain
        self.natural_ultimate_strain = log(1.0 + self.ultimate_strain)
        self.natural_ultimate_modulus = self.ultimate_stress * (1.0 + self.ultimate_strain)
        self.backbone_exponent = 0.0
        self.natural_hardening_strain = 0.0
        self.natural_hardening_stress = 0.0
        self.natural_hardening_modulus = 0.0
        self.natural_ultimate_stress = 0.0
        self.natural_plateau_modulus = 0.0
        self.natural_plateau_intercept = 0.0
        self.transition_strain = 0.0
        self.transition_modulus = 0.0

        self.failed = False
        self.trial_hardening = 1.0
        self.committed_hardening = 1.0
        self.trial_plastic_strains = Array[Float64, 11](fill=0.0)
        self.committed_plastic_strains = Array[Float64, 11](fill=0.0)
        self.trial_fatigue = 0.0
        self.committed_fatigue = 0.0
        self.back_stress = 0.0
        self.curve = ReinforcingCurve(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.curves = Array[ReinforcingCurve, 11](fill=self.curve)
        self.reversal_strain = 0.0
        self.trial_branch = 0
        self.branch_memory = 0
        self.positive_offset = 0.0
        self.negative_offset = 0.0
        self.maximum_strain = 0.0
        self.minimum_strain = 0.0
        self.absolute_maximum_strain = 0.0
        self.absolute_minimum_strain = 0.0
        self.cumulative_plastic_strain = 0.0
        self.committed_branch = 0
        self.committed_positive_offset = 0.0
        self.committed_negative_offset = 0.0
        self.committed_maximum_strain = 0.0
        self.committed_minimum_strain = 0.0
        self.committed_absolute_maximum_strain = 0.0
        self.committed_absolute_minimum_strain = 0.0
        self.committed_cumulative_plastic_strain = 0.0
        self.trial_strain = 0.0
        self.trial_stress = 0.0
        self.trial_tangent = self.natural_modulus
        self.committed_strain = 0.0
        self.committed_stress = 0.0
        self.committed_tangent = self.natural_modulus
        self.update_backbone()

    def commit(mut self):
        var index = (self.trial_branch + 1) // 2 if self.trial_branch > 1 else 0
        self.branch_memory = index
        self.committed_plastic_strains = self.trial_plastic_strains.copy()
        self.committed_fatigue = self.trial_fatigue
        self.committed_branch = self.trial_branch
        self.committed_positive_offset = self.positive_offset
        self.committed_negative_offset = self.negative_offset
        self.committed_maximum_strain = self.maximum_strain
        self.committed_minimum_strain = self.minimum_strain
        self.committed_absolute_maximum_strain = self.absolute_maximum_strain
        self.committed_absolute_minimum_strain = self.absolute_minimum_strain
        self.committed_cumulative_plastic_strain = self.cumulative_plastic_strain
        self.committed_hardening = self.trial_hardening
        if self.trial_branch > 2:
            self.curves[index] = self.curve
        self.committed_strain = self.trial_strain
        self.committed_stress = self.trial_stress
        self.committed_tangent = self.trial_tangent

    def revert(mut self):
        self.trial_plastic_strains = self.committed_plastic_strains.copy()
        self.trial_fatigue = self.committed_fatigue
        self.trial_branch = self.committed_branch
        self.positive_offset = self.committed_positive_offset
        self.negative_offset = self.committed_negative_offset
        self.maximum_strain = self.committed_maximum_strain
        self.minimum_strain = self.committed_minimum_strain
        self.absolute_maximum_strain = self.committed_absolute_maximum_strain
        self.absolute_minimum_strain = self.committed_absolute_minimum_strain
        self.cumulative_plastic_strain = self.committed_cumulative_plastic_strain
        self.trial_hardening = self.committed_hardening
        self.update_backbone()
        if self.trial_branch > 2:
            self.load_curve(self.trial_branch)
        self.trial_stress = self.committed_stress
        self.trial_tangent = self.committed_tangent

    def evaluate(mut self, strain: Float64) -> Tuple[Float64, Float64, Float64]:
        self.revert()
        if strain >= -0.95:
            self.trial_strain = log(1.0 + strain)
            if self.trial_strain != self.committed_strain:
                if self.trial_branch == 0:
                    self.trial_branch = 1 if self.trial_strain > 0.0 else 2
                _ = self.evaluate_branch()
        var natural_strain = self.trial_strain
        var stretch = exp(natural_strain)
        var natural_stress = self.trial_stress
        var raw_stress = natural_stress
        var natural_tangent = self.trial_tangent
        if self.buckling_model == 1:
            raw_stress = self.gomes_stress(natural_strain, natural_stress)
            natural_tangent += (
                self.gomes_stress(natural_strain + 0.00005, natural_stress)
                - self.gomes_stress(natural_strain - 0.00005, natural_stress)
            ) / 0.0001
        elif self.buckling_model == 2:
            raw_stress = self.dhakal_stress(natural_strain, natural_stress)
            var upper_stress = self.dhakal_stress(natural_strain + 0.00005, natural_stress)
            var lower_stress = self.dhakal_stress(natural_strain - 0.00005, natural_stress)
            natural_tangent += (upper_stress - lower_stress) / 0.0001
        var scale = self.strength_scale()
        return (
            stretch - 1.0,
            raw_stress * scale / stretch,
            (natural_tangent - natural_stress) * scale / _power(stretch, 2.0),
        )

    def evaluate_branch(mut self) -> Int:
        var branch = self.trial_branch
        if branch == 1:
            return self.rule_1(0)
        if branch == 2:
            return self.rule_2(0)
        if branch == 3:
            return self.rule_3(0)
        if branch == 4:
            return self.rule_4(0)
        if branch == 5:
            return self.rule_5(0)
        if branch == 6:
            return self.rule_6(0)
        if branch == 7:
            return self.rule_7(0)
        if branch == 8:
            return self.rule_8(0)
        if branch <= 0:
            self.trial_stress = 0.0
            self.trial_tangent = (
                self.natural_modulus / 1.0e6 if branch < 0 else self.natural_modulus
            )
            return 0
        if branch % 4 == 1:
            return self.rule_9(0)
        if branch % 4 == 2:
            return self.rule_10(0)
        if branch % 4 == 3:
            return self.rule_11(0)
        return self.rule_12(0)

    def update_hardening(mut self, plastic: Float64):
        var ep: Float64
        var tension_plastic_strain: Float64 = (
            self.maximum_strain - self.backbone_stress(self.maximum_strain) / self.natural_modulus
        )
        var compression_plastic_strain: Float64 = (
            self.minimum_strain + self.backbone_stress(self.minimum_strain) / self.natural_modulus
        )
        if tension_plastic_strain > -compression_plastic_strain:
            ep = plastic - tension_plastic_strain
        else:
            ep = plastic + compression_plastic_strain
        self.trial_hardening = 1.0 - self.isotropic_hardening * ep
        if self.trial_hardening < self.isotropic_limit:
            self.trial_hardening = self.isotropic_limit
        if self.trial_hardening > 1.0:
            self.trial_hardening = 1.0
        self.update_backbone()

    def update_backbone(mut self):
        var ey: Float64 = exp(self.natural_yield_strain) - 1.0
        var fy: Float64 = self.natural_yield_stress / (1.0 + ey)
        var hardening_location: Float64 = self.trial_hardening * (self.hardening_strain - ey) + ey
        self.natural_hardening_strain = log(1.0 + hardening_location)
        self.natural_hardening_stress = fy * (1.0 + hardening_location)
        self.natural_ultimate_stress = (
            self.natural_ultimate_modulus
            - (self.natural_ultimate_strain - self.natural_hardening_strain)
            * self.natural_ultimate_modulus
        )
        self.natural_hardening_modulus = (
            self.hardening_modulus * _power(1.0 + hardening_location, 2.0)
            + self.natural_hardening_stress
            - self.natural_ultimate_modulus
        )
        self.natural_plateau_modulus = (
            self.natural_hardening_stress - self.natural_yield_stress
        ) / (self.natural_hardening_strain - self.natural_yield_strain)
        self.natural_plateau_intercept = (
            self.natural_yield_stress - self.natural_plateau_modulus * self.natural_yield_strain
        )
        self.backbone_exponent = (
            self.natural_hardening_modulus
            * (self.natural_ultimate_strain - self.natural_hardening_strain)
            / (self.natural_ultimate_stress - self.natural_hardening_stress)
        )
        var transition_stress: Float64 = self.positive_backbone_stress(
            self.natural_hardening_strain + 0.0002
        )
        self.transition_modulus = self.natural_hardening_modulus * _power(
            (self.natural_ultimate_stress - transition_stress)
            / (self.natural_ultimate_stress - self.natural_hardening_stress),
            1.0 - 1.0 / self.backbone_exponent,
        )
        self.transition_strain = (
            self.natural_hardening_strain
            + 0.0002
            - 2.0 * (transition_stress - self.natural_hardening_stress) / self.transition_modulus
        )

    def mp_residual(self, a: Float64) -> Float64:
        return (
            self.curve.end_tangent
            - self.curve.secant * (1 - _power(a, self.curve.exponent + 1)) / (1 - a)
            + self.curve.start_tangent * a * (1 - _power(a, self.curve.exponent)) / (1 - a)
        )

    def solve_mp_curve(mut self) -> Int:
        var minimum_exponent: Float64
        var a: Float64 = 0.01
        var ao: Float64
        var iteration: Int
        var iteration_limit: Int = 50
        var converged: Bool
        if self.curve.end_tangent - self.curve.secant == 0.0:
            self.curve.weight = 1.0
            self.curve.reference_stress = self.curve.end_stress
        else:
            if self.curve.secant != self.curve.start_tangent:
                minimum_exponent = (self.curve.end_tangent - self.curve.secant) / (
                    self.curve.secant - self.curve.start_tangent
                )
                if minimum_exponent < 0.0:
                    minimum_exponent = 0.0
                if self.curve.exponent <= minimum_exponent:
                    self.curve.exponent = minimum_exponent + 0.01
                iteration = 0
                converged = False
                while converged == False and iteration < iteration_limit:
                    iteration += 1
                    if a > 2.220446049250313e-16:
                        if self.mp_residual(a) * self.mp_residual(1.0 - a) > 0.0:
                            a = a / 2.0
                        else:
                            converged = True
                    else:
                        converged = True
                if iteration >= iteration_limit:
                    return -1
                ao = minimum_exponent / self.curve.exponent
                if ao >= 1.0:
                    ao = 0.999999
                iteration = 0
                converged = False
                while converged == False and iteration < iteration_limit:
                    iteration += 1
                    if a > 2.220446049250313e-16:
                        if self.mp_residual(ao) * self.mp_residual(1.0 - a) < 0.0:
                            ao = sqrt(ao)
                        else:
                            converged = True
                    else:
                        converged = True
                    if ao > 0.999999:
                        converged = True
                if iteration >= iteration_limit:
                    return -2
                if ao >= 1.0:
                    ao = 0.999999
                iteration = 0
                converged = False
                while converged == False and iteration < iteration_limit:
                    iteration += 1
                    var previous = ao
                    var da = 0.49 * (1 - ao)
                    if da > ao / 10.0:
                        da = ao / 10.0
                    if ao + da >= 1.0:
                        da = (1.0 - ao) / 10.0
                    var denominator: Float64 = self.mp_residual(ao + da) - self.mp_residual(ao - da)
                    if denominator != 0.0:
                        ao = ao - 2 * self.mp_residual(ao) * da / denominator
                        if ao > 0.99999999999:
                            ao = 0.99999999999
                        if ao < 0.0:
                            ao = 0.0
                            converged = True
                    if abs(previous - ao) < 1.0e-4:
                        converged = True
                if iteration >= iteration_limit:
                    return -3
                if ao > 0.99999999:
                    ao = 0.99999999
            else:
                ao = 0.99999999
            self.curve.weight = (self.curve.secant / self.curve.start_tangent - ao) / (1 - ao)
            var variable_power: Float64 = _power(ao, self.curve.exponent)
            var asymptote_factor: Float64 = _power(1.0 - variable_power, 1.0 / self.curve.exponent)
            var b: Float64 = asymptote_factor / ao
            self.curve.reference_stress = self.curve.start_stress + self.curve.start_tangent / b * (
                self.curve.end_strain - self.curve.start_strain
            )
        if abs(self.curve.end_strain - self.curve.start_strain) < 1.0e-7:
            self.curve.weight = 1.0
        return 0

    def mp_stress(self, e: Float64) -> Float64:
        return self.curve.start_stress + self.curve.start_tangent * (
            e - self.curve.start_strain
        ) * (
            self.curve.weight
            - (self.curve.weight - 1.0)
            / _power(
                _power(
                    abs(
                        self.curve.start_tangent
                        * (e - self.curve.start_strain)
                        / (self.curve.reference_stress - self.curve.start_stress)
                    ),
                    self.curve.exponent,
                )
                + 1.0,
                1 / self.curve.exponent,
            )
        )

    def mp_tangent(self, e: Float64) -> Float64:
        if self.curve.exponent > 100.0 or e == self.curve.start_strain:
            return self.curve.start_tangent
        else:
            var Esec: Float64 = (self.mp_stress(e) - self.curve.start_stress) / (
                e - self.curve.start_strain
            )
            return Esec - (Esec - self.curve.weight * self.curve.start_tangent) / (
                _power(
                    abs(
                        self.curve.start_tangent
                        * (e - self.curve.start_strain)
                        / (self.curve.reference_stress - self.curve.start_stress)
                    ),
                    -self.curve.exponent,
                )
                + 1.0
            )

    def set_positive_curvature(mut self):
        self.curve.exponent = (
            _power(self.natural_yield_stress / self.natural_modulus, self.curvature_exponent)
            * self.curvature_scale
            * (1.0 - self.curvature_decay * (self.curve.end_strain - self.curve.start_strain))
        )

    def set_negative_curvature(mut self):
        self.curve.exponent = (
            _power(self.natural_yield_stress / self.natural_modulus, self.curvature_exponent)
            * self.curvature_scale
            * (1.0 - self.curvature_decay * (self.curve.start_strain - self.curve.end_strain))
        )

    def load_curve(mut self, branch: Int):
        if branch == 1:
            self.branch_memory = 0
        else:
            self.branch_memory = (branch + 1) // 2
        self.curve = self.curves[self.branch_memory]

    def backbone_stress(self, e: Float64) -> Float64:
        if e < 0.0:
            return -self.positive_backbone_stress(abs(e))
        else:
            return self.positive_backbone_stress(abs(e))

    def positive_backbone_stress(self, strain: Float64) -> Float64:
        if strain > self.transition_strain:
            if strain > self.natural_ultimate_strain:
                return (
                    self.natural_ultimate_stress
                    + (strain - self.natural_hardening_strain) * self.natural_ultimate_modulus
                )
            else:
                if strain < self.natural_hardening_strain + 0.0002:
                    return (
                        (self.transition_modulus - self.natural_plateau_modulus)
                        * _power(strain - self.transition_strain, 2.0)
                        / (2 * (self.natural_hardening_strain + 0.0002 - self.transition_strain))
                        + strain * self.natural_plateau_modulus
                        + self.natural_plateau_intercept
                    )
                else:
                    return (
                        self.natural_hardening_stress
                        + (strain - self.natural_hardening_strain) * self.natural_ultimate_modulus
                        + (self.natural_ultimate_stress - self.natural_hardening_stress)
                        * (
                            1.0
                            - _power(
                                (self.natural_ultimate_strain - strain)
                                / (self.natural_ultimate_strain - self.natural_hardening_strain),
                                self.backbone_exponent,
                            )
                        )
                    )
        else:
            return strain * (
                (self.natural_modulus - self.natural_plateau_modulus)
                / _power(
                    1
                    + _power(
                        (self.natural_modulus - self.natural_plateau_modulus)
                        * strain
                        / self.natural_plateau_intercept,
                        10.0,
                    ),
                    0.1,
                )
                + self.natural_plateau_modulus
            )

    def backbone_tangent(self, e: Float64) -> Float64:
        var strain: Float64 = abs(e)
        if strain <= self.transition_strain:
            return (self.natural_modulus - self.natural_plateau_modulus) / _power(
                1.0
                + _power(
                    (self.natural_modulus - self.natural_plateau_modulus)
                    * strain
                    / self.natural_plateau_intercept,
                    10.0,
                ),
                1.1,
            ) + self.natural_plateau_modulus
        else:
            if strain > self.natural_ultimate_strain:
                return self.natural_ultimate_modulus
            else:
                if strain < self.natural_hardening_strain + 0.0002:
                    return (self.transition_modulus - self.natural_plateau_modulus) * (
                        strain - self.transition_strain
                    ) / (
                        self.natural_hardening_strain + 0.0002 - self.transition_strain
                    ) + self.natural_plateau_modulus
                else:
                    return (
                        self.natural_hardening_modulus
                        * _power(
                            (
                                self.natural_ultimate_stress
                                - self.natural_hardening_stress
                                - (self.natural_ultimate_stress - self.natural_hardening_stress)
                                * (
                                    1.0
                                    - _power(
                                        (self.natural_ultimate_strain - strain)
                                        / (
                                            self.natural_ultimate_strain
                                            - self.natural_hardening_strain
                                        ),
                                        self.backbone_exponent,
                                    )
                                )
                            )
                            / (self.natural_ultimate_stress - self.natural_hardening_stress),
                            1.0 - 1.0 / self.backbone_exponent,
                        )
                        + self.natural_ultimate_modulus
                    )

    def dhakal_stress(mut self, strain: Float64, stress: Float64) -> Float64:
        if self.slenderness <= 0.0:
            return stress
        var average_stress: Float64 = 0.0
        var crossover: Float64 = (
            self.maximum_strain - self.natural_ultimate_stress / self.natural_modulus
        )
        var e: Float64 = strain - crossover
        if e < -self.natural_yield_strain:
            var buckling_strain: Float64 = (
                55.0
                - 2.3
                * sqrt(self.natural_yield_stress / self.natural_modulus * 2000)
                * self.slenderness
            )
            if buckling_strain < 7.0:
                buckling_strain = 7.0
            buckling_strain = -buckling_strain * self.natural_yield_strain
            var backbone_at_buckling: Float64 = self.backbone_stress(buckling_strain)
            var buckling_stress: Float64 = (
                backbone_at_buckling
                * self.buckling_coefficient
                * (
                    1.1
                    - 0.016
                    * sqrt(self.natural_yield_stress / self.natural_modulus * 2000)
                    * self.slenderness
                )
            )
            if buckling_stress > -0.2 * self.natural_yield_stress:
                buckling_stress = -0.2 * self.natural_yield_stress
            if self.trial_branch % 4 > 1:
                if (e < -self.natural_yield_strain) and (e >= buckling_strain):
                    average_stress = stress * (
                        1.0
                        - (1.0 - buckling_stress / backbone_at_buckling)
                        * (e + self.natural_yield_strain)
                        / (buckling_strain + self.natural_yield_strain)
                    )
                elif e < buckling_strain:
                    average_stress = (
                        stress
                        * (buckling_stress - 0.02 * self.natural_modulus * (e - buckling_strain))
                        / backbone_at_buckling
                    )
                    if average_stress > -0.2 * self.natural_yield_stress:
                        average_stress = -0.2 * self.natural_yield_stress
                return average_stress
            else:
                if self.trial_branch == 4 or self.trial_branch == 5:
                    self.back_stress = self.mp_stress(crossover - self.natural_yield_strain)
                if (e < -self.natural_yield_strain) and (e >= buckling_strain):
                    average_stress = self.curve.start_stress * (
                        1.0
                        - (1.0 - buckling_stress / backbone_at_buckling)
                        * (e + self.natural_yield_strain)
                        / (buckling_strain + self.natural_yield_strain)
                    )
                elif e < buckling_strain:
                    average_stress = (
                        self.curve.start_stress
                        * (buckling_stress - 0.02 * self.natural_modulus * (e - buckling_strain))
                        / backbone_at_buckling
                    )
                    if average_stress > -0.2 * self.natural_yield_stress:
                        average_stress = -0.2 * self.natural_yield_stress
                return self.back_stress - (self.back_stress - stress) * (
                    self.back_stress - average_stress
                ) / (self.back_stress - self.curve.start_stress)
        else:
            return stress

    def gomes_stress(self, strain: Float64, stress: Float64) -> Float64:
        if self.slenderness <= 0.0:
            return stress
        var crossover: Float64 = (
            self.maximum_strain - self.natural_ultimate_stress / self.natural_modulus
        )
        if strain >= crossover:
            return stress
        var beta: Float64 = 1.0
        var gama: Float64 = 0.1
        var reduction_range: Float64 = 0.25
        var buckling_ratio: Float64 = (
            beta * sqrt(32.0 / (crossover - strain)) / (9.42477796076938 * self.slenderness)
        )
        var stress_diff: Float64 = abs(buckling_ratio - 1.0)
        if stress_diff <= reduction_range:
            beta = 1 - gama * (reduction_range - stress_diff) / reduction_range
        var factor: Float64 = (
            min(buckling_ratio, 1.0) * beta * (1 - self.buckling_reduction)
            + self.buckling_reduction
        )
        var reduced_stress: Float64 = (
            self.natural_ultimate_stress * self.residual_strength_fraction
            - (factor + self.residual_strength_fraction)
            * (self.natural_ultimate_stress * self.residual_strength_fraction - stress)
            / (1.0 + self.residual_strength_fraction)
        )
        return reduced_stress

    # Rules 1–12 are the numbered open and nested reversal paths in OpenSees.
    def rule_1(mut self, var result: Int) -> Int:
        var strain: Float64 = self.trial_strain - self.positive_offset
        if self.trial_strain - self.committed_strain < 0.0:
            if strain - self.natural_hardening_strain > -self.zero_tolerance:
                var minimum: Float64
                self.curve.start_strain = self.committed_strain
                self.maximum_strain = self.curve.start_strain - self.positive_offset
                if self.committed_strain > self.absolute_maximum_strain:
                    self.absolute_maximum_strain = self.committed_strain
                if self.minimum_strain > -self.natural_hardening_strain:
                    minimum = -self.natural_hardening_strain - 1.0e-14
                else:
                    minimum = self.minimum_strain
                var anchor_a: Float64 = (
                    self.positive_offset
                    + self.natural_hardening_strain
                    - self.natural_hardening_stress / self.natural_modulus
                )
                var anchor_b: Float64 = (
                    self.positive_offset
                    + self.maximum_strain
                    - self.committed_stress / self.natural_modulus
                )
                var blend: Float64 = exp(
                    -self.maximum_strain
                    / (5000 * self.natural_yield_strain * self.natural_yield_strain)
                )
                var new_offset: Float64 = anchor_a * blend + anchor_b * (1.0 - blend)
                if new_offset > self.negative_offset:
                    minimum -= new_offset - self.negative_offset
                    self.negative_offset = new_offset
                self.curve.end_strain = self.negative_offset + minimum
                self.curve.start_stress = self.committed_stress
                self.curves[0].start_stress = self.committed_stress
                self.curve.start_tangent = self.unloading_tangent()
                self.update_hardening(
                    self.cumulative_plastic_strain
                    + self.curve.start_strain
                    - minimum
                    - (self.curve.start_stress - self.backbone_stress(minimum))
                    / self.natural_modulus
                )
                self.curve.end_stress = self.backbone_stress(minimum)
                self.curve.end_tangent = self.backbone_tangent(minimum)
                self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                    self.curve.end_strain - self.curve.start_strain
                )
                if self.curve.secant < self.curve.end_tangent:
                    self.negative_offset = (
                        (self.curve.end_stress - self.curve.start_stress) / self.curve.end_tangent
                        + self.curve.start_strain
                        - minimum
                    )
                    self.curve.end_strain = self.negative_offset + minimum
                    self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                        self.curve.end_strain - self.curve.start_strain
                    )
                self.set_negative_curvature()
                result += self.solve_mp_curve()
                self.trial_plastic_strains[2] = 0.0
                self.trial_branch = 3
                _ = self.rule_3(result)
            elif strain - self.natural_yield_strain > -self.zero_tolerance:
                var minimum: Float64
                self.curve.start_strain = self.committed_strain
                self.maximum_strain = self.curve.start_strain - self.positive_offset
                if self.committed_strain > self.absolute_maximum_strain:
                    self.absolute_maximum_strain = self.committed_strain
                self.curve.start_stress = self.committed_stress
                self.curves[0].start_stress = self.committed_stress
                self.curve.start_tangent = self.unloading_tangent()
                var yield_progress: Float64 = (self.maximum_strain - self.natural_yield_strain) / (
                    self.natural_hardening_strain - self.natural_yield_strain
                )
                minimum = (
                    yield_progress * (self.natural_yield_strain - self.natural_hardening_strain)
                    - self.natural_yield_strain
                )
                self.negative_offset = (
                    self.curve.start_strain - self.curve.start_stress / self.natural_modulus
                )
                self.curve.end_strain = self.negative_offset + minimum
                self.update_hardening(
                    self.cumulative_plastic_strain
                    + self.curve.start_strain
                    - minimum
                    - (self.curve.start_stress - self.backbone_stress(minimum))
                    / self.natural_modulus
                )
                self.curve.end_stress = self.backbone_stress(minimum)
                self.curve.end_tangent = 1.0 / (
                    1.0 / self.natural_modulus
                    + yield_progress
                    * (1.0 / self.natural_hardening_modulus - 1.0 / self.natural_modulus)
                )
                self.set_negative_curvature()
                self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                    self.curve.end_strain - self.curve.start_strain
                )
                if self.curve.secant < self.curve.end_tangent:
                    self.curve.end_tangent = self.curve.secant * 0.999
                if self.curve.secant > self.curve.start_tangent:
                    self.curve.start_tangent = self.curve.secant * 1.001
                result += self.solve_mp_curve()
                self.trial_plastic_strains[2] = 0.0
                self.trial_branch = 3
                _ = self.rule_3(result)
            elif strain > -self.zero_tolerance:
                self.trial_stress = self.backbone_stress(strain)
                self.trial_tangent = self.backbone_tangent(strain)
            else:
                self.trial_branch = 2
                _ = self.rule_2(result)
        else:
            self.trial_stress = self.backbone_stress(strain)
            self.trial_tangent = self.backbone_tangent(strain)
            self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[0])
            self.cumulative_plastic_strain -= self.trial_plastic_strains[0]
            self.trial_plastic_strains[0] = self.plastic_strain(
                self.trial_strain - self.absolute_minimum_strain,
                self.trial_stress - self.curves[1].start_stress,
            )
            self.trial_fatigue += self.fatigue_damage(self.trial_plastic_strains[0])
            self.cumulative_plastic_strain += self.trial_plastic_strains[0]
        return result

    def rule_2(mut self, var result: Int) -> Int:
        var strain: Float64 = self.trial_strain - self.negative_offset
        if self.trial_strain - self.committed_strain > 0.0:
            if strain + self.natural_hardening_strain < self.zero_tolerance:
                var maximum: Float64
                self.curve.start_strain = self.committed_strain
                self.minimum_strain = self.curve.start_strain - self.negative_offset
                if self.committed_strain < self.absolute_minimum_strain:
                    self.absolute_minimum_strain = self.committed_strain
                if self.maximum_strain < self.natural_hardening_strain:
                    maximum = self.natural_hardening_strain + 1.0e-14
                else:
                    maximum = self.maximum_strain
                var anchor_a: Float64 = (
                    self.negative_offset
                    - self.natural_hardening_strain
                    + self.natural_hardening_stress / self.natural_modulus
                )
                var anchor_b: Float64 = (
                    self.negative_offset
                    + self.minimum_strain
                    - self.committed_stress / self.natural_modulus
                )
                var blend: Float64 = exp(
                    self.minimum_strain
                    / (5000 * self.natural_yield_strain * self.natural_yield_strain)
                )
                var new_offset: Float64 = anchor_a * blend + anchor_b * (1.0 - blend)
                if new_offset < self.positive_offset:
                    maximum += self.positive_offset - new_offset
                    self.positive_offset = new_offset
                self.curve.end_strain = self.positive_offset + maximum
                self.curve.start_stress = self.committed_stress
                self.curves[1].start_stress = self.committed_stress
                self.curve.start_tangent = self.unloading_tangent()
                self.update_hardening(
                    self.cumulative_plastic_strain
                    + maximum
                    - self.curve.start_strain
                    - (self.backbone_stress(maximum) - self.curve.start_stress)
                    / self.natural_modulus
                )
                self.curve.end_stress = self.backbone_stress(maximum)
                self.curve.end_tangent = self.backbone_tangent(maximum)
                self.set_positive_curvature()
                self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                    self.curve.end_strain - self.curve.start_strain
                )
                result += self.solve_mp_curve()
                self.trial_plastic_strains[2] = 0.0
                self.trial_branch = 4
                _ = self.rule_4(result)
            elif strain + self.natural_yield_strain < self.zero_tolerance:
                var maximum: Float64
                self.curve.start_strain = self.committed_strain
                self.minimum_strain = self.curve.start_strain - self.negative_offset
                if self.committed_strain < self.absolute_minimum_strain:
                    self.absolute_minimum_strain = self.committed_strain
                self.curve.start_stress = self.committed_stress
                self.curves[1].start_stress = self.committed_stress
                self.curve.start_tangent = self.unloading_tangent()
                var yield_progress: Float64 = (self.minimum_strain + self.natural_yield_strain) / (
                    self.natural_yield_strain - self.natural_hardening_strain
                )
                maximum = self.natural_yield_strain + yield_progress * (
                    self.natural_hardening_strain - self.natural_yield_strain
                )
                self.positive_offset = (
                    self.curve.start_strain - self.curve.start_stress / self.natural_modulus
                )
                self.curve.end_strain = self.positive_offset + maximum
                self.update_hardening(
                    self.cumulative_plastic_strain
                    + maximum
                    - self.curve.start_strain
                    - (self.backbone_stress(maximum) - self.curve.start_stress)
                    / self.natural_modulus
                )
                self.curve.end_stress = self.backbone_stress(maximum)
                self.curve.end_tangent = 1.0 / (
                    1.0 / self.natural_modulus
                    + yield_progress
                    * (1.0 / self.natural_hardening_modulus - 1.0 / self.natural_modulus)
                )
                self.set_positive_curvature()
                self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                    self.curve.end_strain - self.curve.start_strain
                )
                if self.curve.secant < self.curve.end_tangent:
                    self.curve.end_tangent = self.curve.secant * 0.999
                if self.curve.secant > self.curve.start_tangent:
                    self.curve.start_tangent = self.curve.secant * 1.001
                result += self.solve_mp_curve()
                self.trial_plastic_strains[2] = 0.0
                self.trial_branch = 4
                _ = self.rule_4(result)
            elif strain < self.zero_tolerance:
                self.trial_stress = self.backbone_stress(strain)
                self.trial_tangent = self.backbone_tangent(strain)
            else:
                self.trial_branch = 1
                _ = self.rule_1(result)
        else:
            self.trial_stress = self.backbone_stress(strain)
            self.trial_tangent = self.backbone_tangent(strain)
            self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[1])
            self.cumulative_plastic_strain -= self.trial_plastic_strains[1]
            self.trial_plastic_strains[1] = self.plastic_strain(
                self.absolute_maximum_strain - self.trial_strain,
                self.curves[0].start_stress - self.trial_stress,
            )
            self.trial_fatigue += self.fatigue_damage(self.trial_plastic_strains[1])
            self.cumulative_plastic_strain += self.trial_plastic_strains[1]
        return result

    def rule_3(mut self, var result: Int) -> Int:
        if self.trial_strain - self.committed_strain > 0.0:
            if self.minimum_strain > self.committed_strain - self.negative_offset:
                self.minimum_strain = self.committed_strain - self.negative_offset
            self.curve.start_strain = self.committed_strain
            var reversal_extension: Float64 = (
                self.curves[2].start_strain
                - self.curve.start_strain
                - self.natural_yield_stress / (1.2 * self.natural_modulus)
            )
            if reversal_extension < 0.0:
                reversal_extension = 0.0
            elif reversal_extension > self.natural_yield_stress / 3 / self.natural_modulus:
                reversal_extension = self.natural_yield_stress / 3 / self.natural_modulus
            self.curve.end_strain = self.positive_offset + self.maximum_strain + reversal_extension
            self.curve.start_stress = self.committed_stress
            self.curve.start_tangent = self.unloading_tangent()
            self.update_hardening(
                self.cumulative_plastic_strain
                + self.curve.end_strain
                - self.curve.start_strain
                - (
                    self.backbone_stress(self.curve.end_strain - self.positive_offset)
                    - self.curve.start_stress
                )
                / self.natural_modulus
            )
            self.curve.end_stress = self.backbone_stress(
                self.curve.end_strain - self.positive_offset
            )
            self.curve.end_tangent = self.backbone_tangent(
                self.curve.end_strain - self.positive_offset
            )
            self.set_positive_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            if self.curve.secant < self.curve.end_tangent:
                self.curve.end_tangent = self.curve.secant * 0.999
            if self.curve.secant > self.curve.start_tangent:
                self.curve.start_tangent = self.curve.secant * 1.001
            result += self.solve_mp_curve()
            self.trial_plastic_strains[3] = 0.0
            self.trial_branch = 5
            _ = self.rule_5(result)
        else:
            if self.trial_strain - self.curve.end_strain <= self.zero_tolerance:
                self.trial_plastic_strains[1] = self.trial_plastic_strains[2]
                self.trial_branch = 2
                _ = self.rule_2(result)
            else:
                self.trial_stress = self.mp_stress(self.trial_strain)
                self.trial_tangent = self.mp_tangent(self.trial_strain)
                self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[2])
                self.cumulative_plastic_strain -= self.trial_plastic_strains[2]
                self.trial_plastic_strains[2] = self.plastic_strain(
                    self.absolute_maximum_strain - self.trial_strain,
                    self.curve.start_stress - self.trial_stress,
                )
                self.trial_fatigue += self.fatigue_damage(self.trial_plastic_strains[2])
                self.cumulative_plastic_strain += self.trial_plastic_strains[2]
        return result

    def rule_4(mut self, var result: Int) -> Int:
        if self.trial_strain - self.committed_strain < 0.0:
            if self.maximum_strain < self.committed_strain - self.positive_offset:
                self.maximum_strain = self.committed_strain - self.positive_offset
            self.curve.start_strain = self.committed_strain
            var reversal_extension: Float64 = (
                self.curves[2].start_strain
                - self.curve.start_strain
                + self.natural_yield_stress / (1.2 * self.natural_modulus)
            )
            if reversal_extension > 0.0:
                reversal_extension = 0.0
            elif reversal_extension < -self.natural_yield_stress / 3 / self.natural_modulus:
                reversal_extension = -self.natural_yield_stress / 3 / self.natural_modulus
            self.curve.end_strain = self.negative_offset + self.minimum_strain + reversal_extension
            self.curve.start_stress = self.committed_stress
            self.curve.start_tangent = self.unloading_tangent()
            self.update_hardening(
                self.cumulative_plastic_strain
                + self.curve.start_strain
                - self.curve.end_strain
                - (
                    self.curve.start_stress
                    - self.backbone_stress(self.curve.end_strain - self.negative_offset)
                )
                / self.natural_modulus
            )
            self.curve.end_stress = self.backbone_stress(
                self.curve.end_strain - self.negative_offset
            )
            self.curve.end_tangent = self.backbone_tangent(
                self.curve.end_strain - self.negative_offset
            )
            self.set_negative_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            if self.curve.secant < self.curve.end_tangent:
                self.curve.end_tangent = self.curve.secant * 0.999
            if self.curve.secant > self.curve.start_tangent:
                self.curve.start_tangent = self.curve.secant * 1.001
            result += self.solve_mp_curve()
            self.trial_plastic_strains[3] = 0.0
            self.trial_branch = 6
            _ = self.rule_6(result)
        else:
            if self.trial_strain - self.curve.end_strain >= -self.zero_tolerance:
                self.trial_plastic_strains[0] = self.trial_plastic_strains[2]
                self.trial_branch = 1
                _ = self.rule_1(result)
            else:
                self.trial_stress = self.mp_stress(self.trial_strain)
                self.trial_tangent = self.mp_tangent(self.trial_strain)
                self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[2])
                self.cumulative_plastic_strain -= self.trial_plastic_strains[2]
                self.trial_plastic_strains[2] = self.plastic_strain(
                    self.trial_strain - self.absolute_minimum_strain,
                    self.trial_stress - self.curve.start_stress,
                )
                self.trial_fatigue += self.fatigue_damage(self.trial_plastic_strains[2])
                self.cumulative_plastic_strain += self.trial_plastic_strains[2]
        return result

    def rule_5(mut self, var result: Int) -> Int:
        if self.trial_strain - self.committed_strain < 0.0:
            self.curve.start_strain = self.curves[3].end_strain * (
                self.committed_strain - self.curves[3].start_strain
            ) / (self.curves[3].end_strain - self.curves[3].start_strain) + self.curves[
                2
            ].start_strain * (
                self.curves[3].end_strain - self.committed_strain
            ) / (
                self.curves[3].end_strain - self.curves[3].start_strain
            )
            self.curve.end_strain = self.curves[2].end_strain
            self.update_hardening(
                self.cumulative_plastic_strain
                + self.committed_strain
                - self.curve.start_strain
                + (
                    self.backbone_stress(self.curve.start_strain - self.positive_offset)
                    - self.committed_stress
                )
                / self.natural_modulus
            )
            self.curve.start_stress = self.backbone_stress(
                self.curve.start_strain - self.positive_offset
            )
            self.curve.start_tangent = self.curves[2].start_tangent
            self.update_hardening(
                self.cumulative_plastic_strain
                + self.committed_strain
                - self.curve.end_strain
                - (
                    self.committed_stress
                    - self.backbone_stress(self.curve.end_strain - self.negative_offset)
                )
                / self.natural_modulus
            )
            self.curve.end_stress = self.backbone_stress(
                self.curve.end_strain - self.negative_offset
            )
            self.curve.end_tangent = self.backbone_tangent(
                self.curve.end_strain - self.negative_offset
            )
            self.set_negative_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            result += self.solve_mp_curve()
            var fb: Float64 = self.mp_stress(self.curves[3].start_strain)
            var Eb: Float64 = self.mp_tangent(self.curves[3].start_strain)
            self.curve.start_strain = self.committed_strain
            self.curve.start_stress = self.committed_stress
            self.curve.start_tangent = self.unloading_tangent()
            self.curve.end_strain = self.curves[3].start_strain
            self.curve.end_stress = fb
            self.curve.end_tangent = Eb
            self.set_negative_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            if self.curve.secant < self.curve.end_tangent:
                self.curve.end_tangent = self.curve.secant * 0.999
            if self.curve.secant > self.curve.start_tangent:
                self.curve.start_tangent = self.curve.secant * 1.001
            result += self.solve_mp_curve()
            self.trial_plastic_strains[4] = 0.0
            self.trial_branch = 7
            _ = self.rule_7(result)
        else:
            if self.trial_strain - self.curve.end_strain >= -self.zero_tolerance:
                self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[3])
                self.cumulative_plastic_strain -= self.trial_plastic_strains[3]
                var plastic: Float64 = self.plastic_strain(
                    self.curve.end_strain - self.curve.start_strain,
                    self.curve.end_stress - self.curve.start_stress,
                )
                self.trial_fatigue += self.fatigue_damage(plastic)
                self.cumulative_plastic_strain += plastic
                self.trial_branch = 1
                _ = self.rule_1(result)
            else:
                self.trial_stress = self.mp_stress(self.trial_strain)
                self.trial_tangent = self.mp_tangent(self.trial_strain)
                self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[3])
                self.cumulative_plastic_strain -= self.trial_plastic_strains[3]
                self.trial_plastic_strains[3] = self.plastic_strain(
                    self.trial_strain - self.curve.start_strain,
                    self.trial_stress - self.curve.start_stress,
                )
                self.trial_fatigue += self.fatigue_damage(self.trial_plastic_strains[3])
                self.cumulative_plastic_strain += self.trial_plastic_strains[3]
        return result

    def rule_6(mut self, var result: Int) -> Int:
        if self.trial_strain - self.committed_strain > 0.0:
            self.curve.start_strain = self.curves[3].end_strain * (
                self.committed_strain - self.curves[3].start_strain
            ) / (self.curves[3].end_strain - self.curves[3].start_strain) + self.curves[
                2
            ].start_strain * (
                self.curves[3].end_strain - self.committed_strain
            ) / (
                self.curves[3].end_strain - self.curves[3].start_strain
            )
            self.curve.end_strain = self.curves[2].end_strain
            self.update_hardening(
                self.cumulative_plastic_strain
                + self.curve.start_strain
                - self.committed_strain
                + (
                    self.committed_stress
                    - self.backbone_stress(self.curve.start_strain - self.negative_offset)
                )
                / self.natural_modulus
            )
            self.curve.start_stress = self.backbone_stress(
                self.curve.start_strain - self.negative_offset
            )
            self.curve.start_tangent = self.curves[2].start_tangent
            self.update_hardening(
                self.cumulative_plastic_strain
                + self.curve.end_strain
                - self.committed_strain
                - (
                    self.backbone_stress(self.curve.end_strain - self.positive_offset)
                    - self.committed_stress
                )
                / self.natural_modulus
            )
            self.curve.end_stress = self.backbone_stress(
                self.curve.end_strain - self.positive_offset
            )
            self.curve.end_tangent = self.backbone_tangent(
                self.curve.end_strain - self.positive_offset
            )
            self.set_positive_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            result += self.solve_mp_curve()
            var fb: Float64 = self.mp_stress(self.curves[3].start_strain)
            var Eb: Float64 = self.mp_tangent(self.curves[3].start_strain)
            self.curve.start_strain = self.committed_strain
            self.curve.start_stress = self.committed_stress
            self.curve.start_tangent = self.unloading_tangent()
            self.curve.end_strain = self.curves[3].start_strain
            self.curve.end_stress = fb
            self.curve.end_tangent = Eb
            self.set_positive_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            if self.curve.secant < self.curve.end_tangent:
                self.curve.end_tangent = self.curve.secant * 0.999
            if self.curve.secant > self.curve.start_tangent:
                self.curve.start_tangent = self.curve.secant * 1.001
            result += self.solve_mp_curve()
            self.trial_plastic_strains[4] = 0.0
            self.trial_branch = 8
            _ = self.rule_8(result)
        else:
            if self.trial_strain - self.curve.end_strain <= self.zero_tolerance:
                self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[3])
                self.cumulative_plastic_strain -= self.trial_plastic_strains[3]
                var plastic: Float64 = self.plastic_strain(
                    self.curve.start_strain - self.curve.end_strain,
                    self.curve.start_stress - self.curve.end_stress,
                )
                self.trial_fatigue += self.fatigue_damage(plastic)
                self.cumulative_plastic_strain += plastic
                self.trial_branch = 2
                _ = self.rule_2(result)
            else:
                self.trial_stress = self.mp_stress(self.trial_strain)
                self.trial_tangent = self.mp_tangent(self.trial_strain)
                self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[3])
                self.cumulative_plastic_strain -= self.trial_plastic_strains[3]
                self.trial_plastic_strains[3] = self.plastic_strain(
                    self.curve.start_strain - self.trial_strain,
                    self.curve.start_stress - self.trial_stress,
                )
                self.trial_fatigue += self.fatigue_damage(self.trial_plastic_strains[3])
                self.cumulative_plastic_strain += self.trial_plastic_strains[3]
        return result

    def rule_7(mut self, var result: Int) -> Int:
        if self.trial_strain - self.committed_strain > 0.0:
            self.load_curve(self.trial_branch - 2)
            var fb: Float64 = self.mp_stress(self.curves[4].start_strain)
            var Eb: Float64 = self.mp_tangent(self.curves[4].start_strain)
            self.curve.start_strain = self.committed_strain
            self.curve.start_stress = self.committed_stress
            self.curve.start_tangent = self.unloading_tangent()
            self.curve.end_strain = self.curves[4].start_strain
            self.curve.end_stress = fb
            self.curve.end_tangent = Eb
            self.set_positive_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            if self.curve.secant < self.curve.end_tangent:
                self.curve.end_tangent = self.curve.secant * 0.999
            if self.curve.secant > self.curve.start_tangent:
                self.curve.start_tangent = self.curve.secant * 1.001
            result += self.solve_mp_curve()
            self.reversal_strain = self.curve.start_strain
            self.trial_plastic_strains[5] = 0.0
            self.trial_branch = 9
            _ = self.rule_9(result)
        else:
            if self.trial_strain - self.curve.end_strain <= self.zero_tolerance:
                self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[4])
                self.cumulative_plastic_strain -= self.trial_plastic_strains[4]
                var plastic: Float64 = self.plastic_strain(
                    self.curve.start_strain - self.curve.end_strain,
                    self.curve.start_stress - self.curve.end_stress,
                )
                self.trial_fatigue += self.fatigue_damage(plastic)
                self.cumulative_plastic_strain += plastic
                var tempTeb: Float64 = self.curve.end_strain
                self.curve.start_strain = self.curves[3].end_strain * (
                    self.curve.start_strain - self.curves[3].start_strain
                ) / (self.curves[3].end_strain - self.curves[3].start_strain) + self.curves[
                    2
                ].start_strain * (
                    self.curves[3].end_strain - self.curve.start_strain
                ) / (
                    self.curves[3].end_strain - self.curves[3].start_strain
                )
                self.curve.end_strain = self.curves[2].end_strain
                self.update_hardening(
                    self.cumulative_plastic_strain
                    + tempTeb
                    - self.curve.start_strain
                    + (
                        self.backbone_stress(self.curve.start_strain - self.positive_offset)
                        - self.curve.end_stress
                    )
                    / self.natural_modulus
                )
                self.curve.start_stress = self.backbone_stress(
                    self.curve.start_strain - self.positive_offset
                )
                self.curve.start_tangent = self.curves[2].start_tangent
                self.update_hardening(
                    self.cumulative_plastic_strain
                    + tempTeb
                    - self.curve.end_strain
                    - (
                        self.curve.end_stress
                        - self.backbone_stress(self.curve.end_strain - self.negative_offset)
                    )
                    / self.natural_modulus
                )
                self.curve.end_stress = self.backbone_stress(
                    self.curve.end_strain - self.negative_offset
                )
                self.curve.end_tangent = self.backbone_tangent(
                    self.curve.end_strain - self.negative_offset
                )
                self.set_negative_curvature()
                self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                    self.curve.end_strain - self.curve.start_strain
                )
                result += self.solve_mp_curve()
                self.trial_branch = 3
                _ = self.rule_3(result)
            else:
                self.trial_stress = self.mp_stress(self.trial_strain)
                self.trial_tangent = self.mp_tangent(self.trial_strain)
                self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[4])
                self.cumulative_plastic_strain -= self.trial_plastic_strains[4]
                self.trial_plastic_strains[4] = self.plastic_strain(
                    self.curve.start_strain - self.trial_strain,
                    self.curve.start_stress - self.trial_stress,
                )
                self.trial_fatigue += self.fatigue_damage(self.trial_plastic_strains[4])
                self.cumulative_plastic_strain += self.trial_plastic_strains[4]
        return result

    def rule_8(mut self, var result: Int) -> Int:
        if self.trial_strain - self.committed_strain < 0.0:
            self.load_curve(self.trial_branch - 2)
            var fb: Float64 = self.mp_stress(self.curves[4].start_strain)
            var Eb: Float64 = self.mp_tangent(self.curves[4].start_strain)
            self.curve.start_strain = self.committed_strain
            self.curve.start_stress = self.committed_stress
            self.curve.start_tangent = self.unloading_tangent()
            self.curve.end_strain = self.curves[4].start_strain
            self.curve.end_stress = fb
            self.curve.end_tangent = Eb
            self.set_negative_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            if self.curve.secant < self.curve.end_tangent:
                self.curve.end_tangent = self.curve.secant * 0.999
            if self.curve.secant > self.curve.start_tangent:
                self.curve.start_tangent = self.curve.secant * 1.001
            result += self.solve_mp_curve()
            self.reversal_strain = self.curve.start_strain
            self.trial_plastic_strains[5] = 0.0
            self.trial_branch = 10
            _ = self.rule_10(result)
        else:
            if self.trial_strain - self.curve.end_strain >= -self.zero_tolerance:
                self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[4])
                self.cumulative_plastic_strain -= self.trial_plastic_strains[4]
                var plastic: Float64 = self.plastic_strain(
                    self.curve.end_strain - self.curve.start_strain,
                    self.curve.end_stress - self.curve.start_stress,
                )
                self.trial_fatigue += self.fatigue_damage(plastic)
                self.cumulative_plastic_strain += plastic
                var tempTeb: Float64 = self.curve.end_strain
                self.curve.start_strain = self.curves[3].end_strain * (
                    self.curve.start_strain - self.curves[3].start_strain
                ) / (self.curves[3].end_strain - self.curves[3].start_strain) + self.curves[
                    2
                ].start_strain * (
                    self.curves[3].end_strain - self.curve.start_strain
                ) / (
                    self.curves[3].end_strain - self.curves[3].start_strain
                )
                self.curve.end_strain = self.curves[2].end_strain
                self.update_hardening(
                    self.cumulative_plastic_strain
                    + self.curve.start_strain
                    - tempTeb
                    + (
                        self.curve.end_stress
                        - self.backbone_stress(self.curve.start_strain - self.negative_offset)
                    )
                    / self.natural_modulus
                )
                self.curve.start_stress = self.backbone_stress(
                    self.curve.start_strain - self.negative_offset
                )
                self.curve.start_tangent = self.curves[2].start_tangent
                self.update_hardening(
                    self.cumulative_plastic_strain
                    + self.curve.end_strain
                    - tempTeb
                    - (
                        self.backbone_stress(self.curve.end_strain - self.positive_offset)
                        - self.curve.end_stress
                    )
                    / self.natural_modulus
                )
                self.curve.end_stress = self.backbone_stress(
                    self.curve.end_strain - self.positive_offset
                )
                self.curve.end_tangent = self.backbone_tangent(
                    self.curve.end_strain - self.positive_offset
                )
                self.set_positive_curvature()
                self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                    self.curve.end_strain - self.curve.start_strain
                )
                result += self.solve_mp_curve()
                self.trial_branch = 4
                _ = self.rule_4(result)
            else:
                self.trial_stress = self.mp_stress(self.trial_strain)
                self.trial_tangent = self.mp_tangent(self.trial_strain)
                self.trial_fatigue -= self.fatigue_damage(self.trial_plastic_strains[4])
                self.cumulative_plastic_strain -= self.trial_plastic_strains[4]
                self.trial_plastic_strains[4] = self.plastic_strain(
                    self.trial_strain - self.curve.start_strain,
                    self.trial_stress - self.curve.start_stress,
                )
                self.trial_fatigue += self.fatigue_damage(self.trial_plastic_strains[4])
                self.cumulative_plastic_strain += self.trial_plastic_strains[4]
        return result

    def rule_9(mut self, var result: Int) -> Int:
        if self.trial_strain - self.committed_strain < 0.0:
            var anchor_b: Float64 = self.curve.start_strain
            if self.trial_branch + 4 <= 20:
                self.reversal_strain = self.curve.start_strain
            self.load_curve(self.trial_branch - 2)
            var fb: Float64 = self.mp_stress(self.reversal_strain)
            var Eb: Float64 = self.mp_tangent(self.reversal_strain)
            self.curve.start_strain = self.committed_strain
            self.curve.start_stress = self.committed_stress
            self.curve.start_tangent = self.unloading_tangent()
            self.curve.end_strain = self.reversal_strain
            self.curve.end_stress = fb
            self.curve.end_tangent = Eb
            self.set_negative_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            if self.curve.secant < self.curve.end_tangent:
                self.curve.end_tangent = self.curve.secant * 0.999
            if self.curve.secant > self.curve.start_tangent:
                self.curve.start_tangent = self.curve.secant * 1.001
            result += self.solve_mp_curve()
            self.trial_branch += 2
            self.branch_memory = (self.trial_branch + 1) // 2
            self.trial_plastic_strains[self.branch_memory] = 0.0
            _ = self.rule_11(result)
        else:
            if self.trial_strain - self.curve.end_strain >= -self.zero_tolerance:
                self.branch_memory = (self.trial_branch + 1) // 2
                self.trial_fatigue -= self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory]
                )
                self.cumulative_plastic_strain -= self.trial_plastic_strains[self.branch_memory]
                var plastic: Float64 = self.plastic_strain(
                    self.curve.end_strain - self.curve.start_strain,
                    self.curve.end_stress - self.curve.start_stress,
                )
                self.trial_fatigue += self.fatigue_damage(plastic)
                self.cumulative_plastic_strain += plastic
                self.trial_branch -= 4
                self.load_curve(self.trial_branch)
                if self.trial_branch == 5:
                    _ = self.rule_5(result)
                else:
                    _ = self.rule_9(result)
            else:
                self.trial_stress = self.mp_stress(self.trial_strain)
                self.trial_tangent = self.mp_tangent(self.trial_strain)
                self.branch_memory = (self.trial_branch + 1) // 2
                self.trial_fatigue -= self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory]
                )
                self.cumulative_plastic_strain -= self.trial_plastic_strains[self.branch_memory]
                self.trial_plastic_strains[self.branch_memory] = self.plastic_strain(
                    self.trial_strain - self.curve.start_strain,
                    self.trial_stress - self.curve.start_stress,
                )
                self.trial_fatigue += self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory]
                )
                self.cumulative_plastic_strain += self.trial_plastic_strains[self.branch_memory]
        return result

    def rule_10(mut self, var result: Int) -> Int:
        if self.trial_strain - self.committed_strain > 0.0:
            var anchor_b: Float64 = self.curve.start_strain
            if self.trial_branch + 4 <= 20:
                self.reversal_strain = self.curve.start_strain
            self.load_curve(self.trial_branch - 2)
            var fb: Float64 = self.mp_stress(self.reversal_strain)
            var Eb: Float64 = self.mp_tangent(self.reversal_strain)
            self.curve.start_strain = self.committed_strain
            self.curve.start_stress = self.committed_stress
            self.curve.start_tangent = self.unloading_tangent()
            self.curve.end_strain = self.reversal_strain
            self.curve.end_stress = fb
            self.curve.end_tangent = Eb
            self.set_positive_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            if self.curve.secant < self.curve.end_tangent:
                self.curve.end_tangent = self.curve.secant * 0.999
            if self.curve.secant > self.curve.start_tangent:
                self.curve.start_tangent = self.curve.secant * 1.001
            result += self.solve_mp_curve()
            self.trial_branch += 2
            self.branch_memory = (self.trial_branch + 1) // 2
            self.trial_plastic_strains[self.branch_memory] = 0.0
            _ = self.rule_12(result)
        else:
            if self.trial_strain - self.curve.end_strain <= self.zero_tolerance:
                self.branch_memory = (self.trial_branch + 1) // 2
                self.trial_fatigue -= self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory]
                )
                self.cumulative_plastic_strain -= self.trial_plastic_strains[self.branch_memory]
                var plastic: Float64 = self.plastic_strain(
                    self.curve.start_strain - self.curve.end_strain,
                    self.curve.start_stress - self.curve.end_stress,
                )
                self.trial_fatigue += self.fatigue_damage(plastic)
                self.cumulative_plastic_strain += plastic
                self.trial_branch -= 4
                self.load_curve(self.trial_branch)
                if self.trial_branch == 6:
                    _ = self.rule_6(result)
                else:
                    _ = self.rule_10(result)
            else:
                self.trial_stress = self.mp_stress(self.trial_strain)
                self.trial_tangent = self.mp_tangent(self.trial_strain)
                self.branch_memory = (self.trial_branch + 1) // 2
                self.trial_fatigue -= self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory]
                )
                self.cumulative_plastic_strain -= self.trial_plastic_strains[self.branch_memory]
                self.trial_plastic_strains[self.branch_memory] = self.plastic_strain(
                    self.curve.start_strain - self.trial_strain,
                    self.curve.start_stress - self.trial_stress,
                )
                self.trial_fatigue += self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory]
                )
                self.cumulative_plastic_strain += self.trial_plastic_strains[self.branch_memory]
        return result

    def rule_11(mut self, var result: Int) -> Int:
        if self.trial_strain - self.committed_strain > 0.0:
            var anchor_b: Float64 = self.curve.start_strain
            if self.trial_branch + 2 > 20:
                self.branch_memory = (self.trial_branch + 1) // 2
                anchor_b = self.curves[self.branch_memory - 2].start_strain
                self.load_curve(self.trial_branch - 6)
            else:
                self.load_curve(self.trial_branch - 2)
            var fb: Float64 = self.mp_stress(anchor_b)
            var Eb: Float64 = self.mp_tangent(anchor_b)
            self.curve.start_strain = self.committed_strain
            self.curve.start_stress = self.committed_stress
            self.curve.start_tangent = self.unloading_tangent()
            self.curve.end_strain = anchor_b
            self.curve.end_stress = fb
            self.curve.end_tangent = Eb
            self.set_positive_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            if self.curve.secant < self.curve.end_tangent:
                self.curve.end_tangent = self.curve.secant * 0.999
            if self.curve.secant > self.curve.start_tangent:
                self.curve.start_tangent = self.curve.secant * 1.001
            result += self.solve_mp_curve()
            if self.trial_branch + 2 > 20:
                self.trial_branch -= 2
            else:
                self.trial_branch += 2
            self.branch_memory = (self.trial_branch + 1) // 2
            self.trial_plastic_strains[self.branch_memory] = 0.0
            _ = self.rule_9(result)
        else:
            if self.trial_strain - self.curve.end_strain <= self.zero_tolerance:
                self.branch_memory = (self.trial_branch + 1) // 2
                self.trial_fatigue -= self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory - 2]
                )
                self.cumulative_plastic_strain -= self.trial_plastic_strains[self.branch_memory - 2]
                var plastic: Float64 = self.plastic_strain(
                    self.curve.start_strain - self.curve.end_strain,
                    self.curve.start_stress - self.curve.end_stress,
                )
                self.trial_fatigue += self.fatigue_damage(plastic)
                self.cumulative_plastic_strain += plastic
                self.trial_branch -= 4
                self.load_curve(self.trial_branch)
                if self.trial_branch == 7:
                    _ = self.rule_7(result)
                else:
                    _ = self.rule_11(result)
            else:
                self.trial_stress = self.mp_stress(self.trial_strain)
                self.trial_tangent = self.mp_tangent(self.trial_strain)
                self.branch_memory = (self.trial_branch + 1) // 2
                self.trial_fatigue -= self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory]
                )
                self.cumulative_plastic_strain -= self.trial_plastic_strains[self.branch_memory]
                self.trial_plastic_strains[self.branch_memory] = self.plastic_strain(
                    self.curve.start_strain - self.trial_strain,
                    self.curve.start_stress - self.trial_stress,
                )
                self.trial_fatigue += self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory]
                )
                self.cumulative_plastic_strain += self.trial_plastic_strains[self.branch_memory]
        return result

    def rule_12(mut self, var result: Int) -> Int:
        if self.trial_strain - self.committed_strain < 0.0:
            var anchor_b: Float64 = self.curve.start_strain
            if self.trial_branch + 2 > 20:
                self.branch_memory = (self.trial_branch + 1) // 2
                anchor_b = self.curves[self.branch_memory - 2].start_strain
                self.load_curve(self.trial_branch - 6)
            else:
                self.load_curve(self.trial_branch - 2)
            var fb: Float64 = self.mp_stress(anchor_b)
            var Eb: Float64 = self.mp_tangent(anchor_b)
            self.curve.start_strain = self.committed_strain
            self.curve.start_stress = self.committed_stress
            self.curve.start_tangent = self.unloading_tangent()
            self.curve.end_strain = anchor_b
            self.curve.end_stress = fb
            self.curve.end_tangent = Eb
            self.set_negative_curvature()
            self.curve.secant = (self.curve.end_stress - self.curve.start_stress) / (
                self.curve.end_strain - self.curve.start_strain
            )
            if self.curve.secant < self.curve.end_tangent:
                self.curve.end_tangent = self.curve.secant * 0.999
            if self.curve.secant > self.curve.start_tangent:
                self.curve.start_tangent = self.curve.secant * 1.001
            result += self.solve_mp_curve()
            if self.trial_branch + 2 > 20:
                self.trial_branch -= 2
            else:
                self.trial_branch += 2
            self.branch_memory = (self.trial_branch + 1) // 2
            self.trial_plastic_strains[self.branch_memory] = 0.0
            _ = self.rule_10(result)
        else:
            if self.trial_strain - self.curve.end_strain >= -self.zero_tolerance:
                self.branch_memory = (self.trial_branch + 1) // 2
                self.trial_fatigue -= self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory - 2]
                )
                self.cumulative_plastic_strain -= self.trial_plastic_strains[self.branch_memory - 2]
                var plastic: Float64 = self.plastic_strain(
                    self.curve.end_strain - self.curve.start_strain,
                    self.curve.end_stress - self.curve.start_stress,
                )
                self.trial_fatigue += self.fatigue_damage(plastic)
                self.cumulative_plastic_strain += plastic
                self.trial_branch -= 4
                self.load_curve(self.trial_branch)
                if self.trial_branch == 8:
                    _ = self.rule_8(result)
                else:
                    _ = self.rule_12(result)
            else:
                self.trial_stress = self.mp_stress(self.trial_strain)
                self.trial_tangent = self.mp_tangent(self.trial_strain)
                self.branch_memory = (self.trial_branch + 1) // 2
                self.trial_fatigue -= self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory]
                )
                self.cumulative_plastic_strain -= self.trial_plastic_strains[self.branch_memory]
                self.trial_plastic_strains[self.branch_memory] = self.plastic_strain(
                    self.trial_strain - self.curve.start_strain,
                    self.trial_stress - self.curve.start_stress,
                )
                self.trial_fatigue += self.fatigue_damage(
                    self.trial_plastic_strains[self.branch_memory]
                )
                self.cumulative_plastic_strain += self.trial_plastic_strains[self.branch_memory]
        return result

    def plastic_strain(self, strain_range: Float64, stress_range: Float64) -> Float64:
        var plastic: Float64 = abs(strain_range) - abs(stress_range / self.natural_modulus)
        if plastic > 0.0:
            return plastic
        else:
            return 0.0

    def fatigue_damage(self, plastic: Float64) -> Float64:
        return _power(plastic / self.fatigue_coefficient, self.fatigue_exponent)

    def strength_scale(mut self) -> Float64:
        if self.failed:
            return 0.0
        var scale: Float64 = 1.0 - self.fatigue_degradation * self.trial_fatigue
        if self.trial_fatigue > 1.0:
            scale -= (self.trial_fatigue - 1.0) / 0.04
        if scale < 0.0:
            self.failed = True
            self.trial_branch = -1
            return 0.0
        else:
            return scale

    def unloading_tangent(self) -> Float64:
        if self.absolute_maximum_strain > -self.absolute_minimum_strain:
            return self.natural_modulus * (
                0.82 + 1.0 / (5.55 + 1000.0 * self.absolute_maximum_strain)
            )
        else:
            return self.natural_modulus * (
                0.82 + 1.0 / (5.55 - 1000.0 * self.absolute_minimum_strain)
            )
