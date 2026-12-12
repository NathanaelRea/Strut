"""OpenSees direct-integration predictors, corrections, and committed response."""

from std.collections import List
from std.os import abort

from solver.run_case.input_types import AnalysisInput, is_single_update_integrator
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    factorize,
    initialize_structure,
    load_pattern_values,
    load_reduced_matrix,
    solve,
)
from solver.profile import RuntimeProfileMetrics
from tag_types import AnalysisSystemTag, IntegratorTypeTag


struct TransientIntegrator(Movable):
    var tag: Int
    var form: String
    var dt: Float64
    var theta: Float64
    var gamma: Float64
    var beta: Float64
    var euler_option: Int
    var displacement_weight: Float64
    var mass_weight: Float64
    var time_fraction: Float64
    var du: Float64
    var dv: Float64
    var da: Float64
    var single_update: Bool
    var update_element_disp: Bool
    var kr_velocity_correction: List[Float64]
    var kr_predictor_acceleration: List[Float64]
    var operator_split: Bool
    var operator_split_tp: Bool
    var endpoint_weighted: Bool
    var endpoint_residual: List[Float64]
    var operator_split_predictor: List[Float64]
    var operator_split_error: List[Float64]
    var same_dt_steps: Int
    var u_previous: List[Float64]
    var u_older: List[Float64]
    var v_previous: List[Float64]
    var full_u: List[Float64]
    var full_v: List[Float64]
    var full_a: List[Float64]

    @inline(.never)
    def __deinit__(deinit self):
        # Share history cleanup across the transient drivers' error paths.
        pass

    def __init__(out self, analysis: AnalysisInput, size: Int):
        self.tag = analysis.integrator_tag
        self.form = analysis.integrator_form
        self.dt = analysis.dt
        self.theta = analysis.integrator_theta
        self.gamma = analysis.integrator_gamma
        self.beta = analysis.integrator_beta
        self.euler_option = analysis.integrator_euler_option
        self.displacement_weight = 1.0
        self.mass_weight = 1.0
        self.time_fraction = 1.0
        self.du = 1.0
        self.dv = 0.0
        self.da = 0.0
        self.single_update = is_single_update_integrator(self.tag)
        self.update_element_disp = analysis.integrator_update_element_disp
        self.kr_velocity_correction = []
        self.kr_predictor_acceleration = []
        self.operator_split_tp = self.tag in [
            IntegratorTypeTag.AlphaOS_TP,
            IntegratorTypeTag.AlphaOSGeneralized_TP,
        ]
        self.endpoint_weighted = self.tag in [
            IntegratorTypeTag.HHTGeneralized_TP,
            IntegratorTypeTag.HHTGeneralizedExplicit_TP,
            IntegratorTypeTag.HHT_TP,
        ]
        self.endpoint_residual = List[Float64](
            length=size if self.operator_split_tp or self.endpoint_weighted else 0,
            fill=0.0,
        )
        self.operator_split = self.operator_split_tp or (
            self.tag == IntegratorTypeTag.AlphaOS
            or self.tag == IntegratorTypeTag.AlphaOSGeneralized
        )
        self.operator_split_predictor = []
        self.operator_split_error = []
        if self.operator_split:
            self.operator_split_predictor.resize(size, 0.0)
            self.operator_split_error.resize(size, 0.0)
        if self.tag == IntegratorTypeTag.KRAlphaExplicit:
            self.kr_velocity_correction.resize(size, 0.0)
            self.kr_predictor_acceleration.resize(size, 0.0)
        self.same_dt_steps = 0
        self.u_previous = []
        self.u_older = []
        self.v_previous = []
        self.full_u = []
        self.full_v = []
        self.full_a = []
        if (
            self.is_multistep()
            or self.tag == IntegratorTypeTag.CentralDifference
            or self.tag == IntegratorTypeTag.ExplicitDifference
            or self.tag == IntegratorTypeTag.CentralDifferenceNoDamping
        ):
            self.u_previous.resize(size, 0.0)
            self.u_older.resize(size, 0.0)
            self.v_previous.resize(size, 0.0)
        if (
            self.tag == IntegratorTypeTag.HHT
            or self.tag == IntegratorTypeTag.GeneralizedAlpha
            or self.tag == IntegratorTypeTag.HHTGeneralized
            or self.endpoint_weighted
            or self.tag == IntegratorTypeTag.HHTExplicit
            or self.tag == IntegratorTypeTag.HHTGeneralizedExplicit
            or self.tag == IntegratorTypeTag.KRAlphaExplicit
            or self.operator_split
        ):
            self.displacement_weight = analysis.integrator_alpha_f
            self.mass_weight = analysis.integrator_alpha_m if (
                self.tag
                in [
                    IntegratorTypeTag.GeneralizedAlpha,
                    IntegratorTypeTag.HHTGeneralized,
                    IntegratorTypeTag.HHTGeneralized_TP,
                    IntegratorTypeTag.HHTGeneralizedExplicit,
                    IntegratorTypeTag.HHTGeneralizedExplicit_TP,
                    IntegratorTypeTag.AlphaOSGeneralized,
                ]
                or self.tag == IntegratorTypeTag.AlphaOSGeneralized_TP
                or self.tag == IntegratorTypeTag.KRAlphaExplicit
            ) else 1.0
            if not self.endpoint_weighted:
                self.time_fraction = 1.0 if self.operator_split_tp else self.displacement_weight
                self.full_u.resize(size, 0.0)
                self.full_v.resize(size, 0.0)
                self.full_a.resize(size, 0.0)
        elif self.tag in [
            IntegratorTypeTag.CentralDifference,
            IntegratorTypeTag.CentralDifferenceAlternative,
            IntegratorTypeTag.CentralDifferenceNoDamping,
        ]:
            self.time_fraction = 0.0
        elif self.tag == IntegratorTypeTag.WilsonTheta or self.tag == IntegratorTypeTag.Collocation:
            if self.theta == 0.0:
                abort("transient integrator theta must be nonzero")
            self.time_fraction = self.theta
            if self.tag == IntegratorTypeTag.WilsonTheta:
                self.gamma = 0.5
                self.beta = 1.0 / 6.0

    def is_generalized_explicit(self) -> Bool:
        return self.tag in [
            IntegratorTypeTag.HHTGeneralizedExplicit,
            IntegratorTypeTag.HHTGeneralizedExplicit_TP,
        ]

    def endpoint_trial_mass_weight(self) -> Float64:
        # The explicit endpoint residual has no new acceleration contribution.
        return 0.0 if self.tag == IntegratorTypeTag.HHTGeneralizedExplicit_TP else self.mass_weight

    def is_multistep(self) -> Bool:
        return (
            self.tag == IntegratorTypeTag.TRBDF2
            or self.tag == IntegratorTypeTag.TRBDF3
            or self.tag == IntegratorTypeTag.BackwardEuler
            or self.tag == IntegratorTypeTag.Houbolt
        )

    def keeps_element_displacement(self) -> Bool:
        return self.single_update and len(self.full_u) > 0 and not self.update_element_disp

    def tangent(self) -> Tuple[Float64, Float64, Float64]:
        if self.tag == IntegratorTypeTag.CentralDifference:
            return (0.0, self.dv, self.da)
        return (
            0.0 if self.is_generalized_explicit() else self.displacement_weight * self.du,
            self.displacement_weight * self.dv,
            self.mass_weight * self.da,
        )

    def predict(
        mut self,
        u_n: List[Float64],
        v_n: List[Float64],
        a_n: List[Float64],
        mut u: List[Float64],
        mut v: List[Float64],
        mut a: List[Float64],
    ):
        var n = len(u)
        var dt = self.dt * self.theta
        var gamma = self.gamma
        var beta = self.beta
        if self.tag == IntegratorTypeTag.GimmeMCK:
            for i in range(n):
                u[i] = u_n[i]
                v[i] = v_n[i]
                a[i] = a_n[i]
        elif self.single_update:
            self.predict_single_update(u_n, v_n, a_n, u, v, a)
        elif self.is_multistep():
            self.predict_multistep(u_n, v_n, a_n, u, v, a)
        elif self.tag == IntegratorTypeTag.PFEM:
            self.du = dt
            self.dv = 1.0
            self.da = 1.0 / dt
            for i in range(n):
                u[i] = u_n[i] + dt * v_n[i]
                v[i] = v_n[i]
                a[i] = 0.0
        elif self.tag == IntegratorTypeTag.Newmark and self.form == "A":
            self.du = beta * dt * dt
            self.dv = gamma * dt
            self.da = 1.0
            for i in range(n):
                u[i] = u_n[i] + dt * v_n[i] + (dt * dt / 2.0) * a_n[i]
                v[i] = v_n[i] + dt * a_n[i]
                a[i] = a_n[i]
        elif self.tag == IntegratorTypeTag.Newmark and self.form == "V":
            if gamma == 0.0 or beta == 0.0:
                abort("Newmark -form V requires nonzero gamma and beta")
            self.du = dt * beta / gamma
            self.dv = 1.0
            self.da = 1.0 / (gamma * dt)
            for i in range(n):
                u[i] = u_n[i] + dt * v_n[i] + dt * dt * (0.5 - beta / gamma) * a_n[i]
                v[i] = v_n[i]
                a[i] = (1.0 - 1.0 / gamma) * a_n[i]
        else:
            if gamma == 0.0 or beta == 0.0:
                abort("transient integrator requires nonzero gamma and beta")
            self.dv = gamma / (beta * dt)
            self.da = 1.0 / (beta * dt * dt)
            for i in range(n):
                u[i] = u_n[i]
                v[i] = (1.0 - gamma / beta) * v_n[i] + (dt * (1.0 - 0.5 * gamma / beta)) * a_n[i]
                a[i] = (1.0 - 0.5 / beta) * a_n[i] - v_n[i] / (beta * dt)
            if len(self.full_u) > 0:
                for i in range(n):
                    self.full_u[i] = u[i]
                    self.full_v[i] = v[i]
                    self.full_a[i] = a[i]
                    v[i] = (1.0 - self.displacement_weight) * v_n[i] + self.displacement_weight * v[
                        i
                    ]
                    a[i] = (1.0 - self.mass_weight) * a_n[i] + self.mass_weight * a[i]

    def predict_single_update(
        mut self,
        u_n: List[Float64],
        v_n: List[Float64],
        a_n: List[Float64],
        mut u: List[Float64],
        mut v: List[Float64],
        mut a: List[Float64],
    ):
        var dt = self.dt
        var gamma = self.gamma
        var beta = self.beta
        if (
            self.tag == IntegratorTypeTag.NewmarkExplicit
            or self.tag == IntegratorTypeTag.HHTExplicit
            or self.is_generalized_explicit()
            or self.operator_split
        ) and gamma == 0.0:
            abort("transient integrator gamma must be nonzero")
        self.du = 0.0
        self.dv = 0.0
        self.da = 1.0
        if self.tag == IntegratorTypeTag.CentralDifference:
            self.dv = 0.5 / dt
            self.da = 1.0 / (dt * dt)
            for i in range(len(u)):
                if self.same_dt_steps == 0:
                    self.u_previous[i] = u_n[i]
                u[i] = u_n[i]
                v[i] = -self.dv * self.u_previous[i]
                a[i] = (-2.0 * self.da) * u_n[i] + self.da * self.u_previous[i]
        elif self.tag in [
            IntegratorTypeTag.CentralDifferenceAlternative,
            IntegratorTypeTag.CentralDifferenceNoDamping,
        ]:
            for i in range(len(u)):
                u[i] = u_n[i]
                v[i] = v_n[i]
                a[i] = a_n[i]
        elif self.tag == IntegratorTypeTag.ExplicitDifference:
            for i in range(len(u)):
                var v_half = v_n[i] if self.same_dt_steps == 0 else self.v_previous[i]
                v[i] = v_half + dt * a_n[i]
                u[i] = u_n[i] + dt * v[i]
                a[i] = 0.0
        elif self.tag == IntegratorTypeTag.KRAlphaExplicit:
            for i in range(len(u)):
                self.full_u[i] = (
                    u_n[i] + dt * v_n[i] + ((0.5 + gamma) * dt) * self.kr_velocity_correction[i]
                )
                self.full_v[i] = v_n[i] + self.kr_velocity_correction[i]
                u[i] = (1.0 - self.displacement_weight) * u_n[
                    i
                ] + self.displacement_weight * self.full_u[i]
                v[i] = (1.0 - self.displacement_weight) * v_n[
                    i
                ] + self.displacement_weight * self.full_v[i]
                a[i] = self.kr_predictor_acceleration[i]
        else:
            var displacement_predictor = 0.5
            if self.operator_split:
                if beta == 0.0:
                    abort("operator-splitting integrator beta must be nonzero")
                displacement_predictor -= beta
                self.du = 1.0
                self.dv = gamma / (beta * dt)
                self.da = 1.0 / (beta * dt * dt)
            else:
                self.dv = gamma * dt
                if self.is_generalized_explicit():
                    displacement_predictor -= beta
                    self.du = beta * dt * dt
            for i in range(len(u)):
                var u_predicted = u_n[i] + dt * v_n[i] + (displacement_predictor * dt * dt) * a_n[i]
                var v_predicted = v_n[i] + (dt * (1.0 - gamma)) * a_n[i]
                u[i] = u_predicted
                v[i] = v_predicted
                a[i] = 0.0
                if len(self.full_u) > 0:
                    self.full_u[i] = u_predicted
                    self.full_v[i] = v_predicted
                    if self.operator_split_tp:
                        continue
                    var u_base = u_n[i]
                    if self.operator_split:
                        if self.same_dt_steps == 0:
                            self.operator_split_predictor[i] = u_n[i]
                        u_base = self.operator_split_predictor[i]
                        self.operator_split_error[i] = u_n[i] - u_base
                    u[i] = (
                        1.0 - self.displacement_weight
                    ) * u_base + self.displacement_weight * u_predicted
                    v[i] = (1.0 - self.displacement_weight) * v_n[
                        i
                    ] + self.displacement_weight * v_predicted
                    if self.tag in [
                        IntegratorTypeTag.AlphaOSGeneralized,
                        IntegratorTypeTag.HHTGeneralizedExplicit,
                    ]:
                        a[i] = (1.0 - self.mass_weight) * a_n[i]

    def correct_single_update(
        mut self,
        correction: List[Float64],
        u_n: List[Float64],
        v_n: List[Float64],
        a_n: List[Float64],
        mut u: List[Float64],
        mut v: List[Float64],
        mut a: List[Float64],
    ):
        if self.tag == IntegratorTypeTag.CentralDifference:
            for i in range(len(u)):
                u[i] = correction[i]
                v[i] = self.dv * (3.0 * u[i] - 4.0 * u_n[i] + self.u_previous[i])
                a[i] = (v[i] - v_n[i]) / self.dt
                self.u_previous[i] = u_n[i]
        elif self.tag == IntegratorTypeTag.CentralDifferenceAlternative:
            var dt = self.dt
            for i in range(len(u)):
                u[i] = dt * dt * correction[i] + u_n[i]
                u[i] += dt * v_n[i]
                v[i] = (u[i] - u_n[i]) / dt
        elif self.tag == IntegratorTypeTag.CentralDifferenceNoDamping:
            var dt = self.dt
            for i in range(len(u)):
                if self.same_dt_steps == 0:
                    self.v_previous[i] = v_n[i]
                self.v_previous[i] += dt * correction[i]
                u[i] = u_n[i] + dt * self.v_previous[i]
        elif self.tag == IntegratorTypeTag.ExplicitDifference:
            for i in range(len(u)):
                a[i] = correction[i]
                v[i] += (self.dt * 0.125) * (3.0 * a[i] + a_n[i])
        elif len(self.full_u) > 0:
            for i in range(len(u)):
                if self.operator_split:
                    self.operator_split_predictor[i] = self.full_u[i]
                self.full_u[i] += self.du * correction[i]
                self.full_v[i] += self.dv * correction[i]
                self.full_a[i] = self.da * correction[i]
                # OpenSees updates the elements with the stage displacement and
                # the full velocity and acceleration before moving the nodes.
                v[i] = self.full_v[i]
                a[i] = self.full_a[i]
        else:
            for i in range(len(u)):
                if self.tag == IntegratorTypeTag.HHTGeneralizedExplicit_TP:
                    u[i] += self.du * correction[i]
                v[i] += self.dv * correction[i]
                a[i] = correction[i]

    def predict_multistep(
        mut self,
        u_n: List[Float64],
        v_n: List[Float64],
        a_n: List[Float64],
        mut u: List[Float64],
        mut v: List[Float64],
        mut a: List[Float64],
    ):
        var dt = self.dt
        var n = len(u)
        for i in range(n):
            u[i] = u_n[i]
        var trbdf3 = self.tag == IntegratorTypeTag.TRBDF3
        var trbdf2 = self.tag == IntegratorTypeTag.TRBDF2
        var trapezoidal = self.same_dt_steps % 3 == 0 if trbdf3 else (
            self.same_dt_steps % 2 == 0 if trbdf2 else self.same_dt_steps < 2
        )
        if trapezoidal:
            self.dv = 2.0 / dt
            self.da = 4.0 / (dt * dt)
            for i in range(n):
                v[i] = -v_n[i]
                a[i] = -a_n[i] - (4.0 / dt) * v_n[i]
        elif self.tag == IntegratorTypeTag.Houbolt or (trbdf3 and self.same_dt_steps % 3 == 2):
            self.dv = 11.0 / (6.0 * dt)
            self.da = 2.0 / (dt * dt)
            for i in range(n):
                v[i] = (
                    -self.u_older[i] / (3.0 * dt)
                    + (3.0 / (2.0 * dt)) * self.u_previous[i]
                    - (7.0 / (6.0 * dt)) * u_n[i]
                )
                a[i] = (-self.u_older[i] + 4.0 * self.u_previous[i] - 3.0 * u_n[i]) / (dt * dt)
        else:
            var velocity_scale = 0.5 / dt
            var accel_scale = 3.0 / (4.0 * dt * dt)
            self.dv = 1.5 / dt
            self.da = (2.0 if self.euler_option == 1 else 2.25) / (dt * dt)
            for i in range(n):
                v[i] = velocity_scale * self.u_previous[i] - velocity_scale * u_n[i]
                if self.euler_option == 1:
                    a[i] = (-2.0 / dt) * v_n[i]
                else:
                    a[i] = velocity_scale * self.v_previous[i] - (2.0 / dt) * v_n[i]
                    # TRBDF2 forms the final term from its velocity predictor.
                    a[i] += (
                        self.dv * v[i] if trbdf2
                        or trbdf3 else accel_scale * self.u_previous[i] - accel_scale * u_n[i]
                    )

    def apply_correction(
        mut self,
        correction: List[Float64],
        scale: Float64,
        mut u: List[Float64],
        mut v: List[Float64],
        mut a: List[Float64],
    ):
        if len(self.full_u) == 0:
            for i in range(len(u)):
                var delta = scale * correction[i]
                u[i] += self.du * delta
                v[i] += self.dv * delta
                a[i] += self.da * delta
        else:
            for i in range(len(u)):
                var delta = scale * correction[i]
                self.full_u[i] += self.du * delta
                self.full_v[i] += self.dv * delta
                self.full_a[i] += self.da * delta
                u[i] += (self.displacement_weight * self.du) * delta
                v[i] += (self.displacement_weight * self.dv) * delta
                if self.tag == IntegratorTypeTag.HHTGeneralized:
                    a[i] += (self.mass_weight * self.da) * delta
                else:
                    # GeneralizedAlpha::update sets the full acceleration at the DOFs.
                    a[i] = self.full_a[i]

    def commit(
        mut self,
        u_n: List[Float64],
        v_n: List[Float64],
        a_n: List[Float64],
        mut u: List[Float64],
        mut v: List[Float64],
        mut a: List[Float64],
    ):
        if self.single_update:
            if self.tag == IntegratorTypeTag.ExplicitDifference:
                for i in range(len(v_n)):
                    # The committed node velocity is for output. OpenSees keeps
                    # the leapfrog half-step velocity, even when dt changes.
                    var v_half = v_n[i] if self.same_dt_steps == 0 else self.v_previous[i]
                    self.v_previous[i] = v_half + self.dt * a_n[i]
            self.same_dt_steps += 1
            if len(self.full_u) > 0 and not self.keeps_element_displacement():
                for i in range(len(u)):
                    u[i] = self.full_u[i]
        elif self.is_multistep():
            for i in range(len(u)):
                self.u_older[i] = self.u_previous[i]
                self.u_previous[i] = u_n[i]
                self.v_previous[i] = v_n[i]
            self.same_dt_steps += 1
        elif len(self.full_u) > 0:
            for i in range(len(u)):
                u[i] = self.full_u[i]
                v[i] = self.full_v[i]
                a[i] = self.full_a[i]
        elif self.tag == IntegratorTypeTag.Collocation or self.tag == IntegratorTypeTag.WilsonTheta:
            var dt = self.dt
            var theta = self.theta
            for i in range(len(u)):
                a[i] = a[i] / theta + ((theta - 1.0) / theta) * a_n[i]
                v[i] = v_n[i] + dt * (1.0 - self.gamma) * a_n[i] + dt * self.gamma * a[i]
                u[i] = (
                    u_n[i]
                    + dt * v_n[i]
                    + dt * dt * (0.5 - self.beta) * a_n[i]
                    + dt * dt * self.beta * a[i]
                )


struct KRAlphaOperators(Movable):
    var alpha_1: List[List[Float64]]
    var alpha_3: List[List[Float64]]
    var mass: List[List[Float64]]

    def __init__(out self):
        self.alpha_1 = []
        self.alpha_3 = []
        self.mass = []

    def initialize(
        mut self,
        analysis: AnalysisInput,
        mats: TransientSparseMatrices,
        integration: TransientIntegrator,
        mut metrics: RuntimeProfileMetrics,
    ) raises:
        var n = mats.pattern.n
        var lhs: List[List[Float64]] = []
        var mass: List[List[Float64]] = []
        var rhs_3: List[List[Float64]] = []
        var zeros: List[Float64] = []
        zeros.resize(n, 0.0)
        var k_scale = integration.beta * integration.dt * integration.dt
        var c_scale = integration.gamma * integration.dt
        var force_weight = 1.0 - integration.displacement_weight
        var mass_weight = 1.0 - integration.mass_weight
        for i in range(n):
            var lhs_row = zeros.copy()
            var rhs_3_row = zeros.copy()
            var mass_row = zeros.copy()
            for slot in range(mats.pattern.row_start[i], mats.pattern.row_start[i + 1]):
                var j = mats.pattern.col_index[slot]
                var k = k_scale * mats.k_init[slot]
                var c = c_scale * mats.damping_value(slot, True)
                var m = mats.mass[slot]
                var penalty = 0.0
                if len(mats.penalty.stiffness) > 0:
                    penalty = mats.penalty.stiffness[slot]
                lhs_row[j] = k + c + m + penalty
                rhs_3_row[j] = force_weight * k + force_weight * c + mass_weight * m + penalty
                mass_row[j] = m + penalty
            lhs.append(lhs_row^)
            rhs_3.append(rhs_3_row^)
            mass.append(mass_row^)
            self.alpha_1.append(zeros.copy())
            self.alpha_3.append(zeros.copy())
            self.mass.append(zeros.copy())

        var dense = LinearSolverBackend()
        var dense_analysis = analysis
        dense_analysis.system = "FullGeneral"
        dense_analysis.system_tag = AnalysisSystemTag.FullGeneral
        dense_analysis.gpu_requested = False
        initialize_structure(dense, dense_analysis, n)
        try:
            factorize(dense, lhs, metrics)
        except error:
            metrics.linear.take_auxiliary_from(dense.stats)
            raise error
        var rhs = zeros.copy()
        var solution = zeros.copy()
        for j in range(n):
            for i in range(n):
                rhs[i] = mass[i][j]
            solve(dense, rhs, solution)
            for i in range(n):
                self.alpha_1[i][j] = solution[i]
                rhs[i] = rhs_3[i][j]
            solve(dense, rhs, solution)
            for i in range(n):
                self.alpha_3[i][j] = solution[i]
        metrics.linear.take_auxiliary_from(dense.stats)
        for i in range(n):
            for j in range(n):
                var product = 0.0
                for slot in range(mats.pattern.row_start[i], mats.pattern.row_start[i + 1]):
                    var k = mats.pattern.col_index[slot]
                    product += mass[i][k] * self.alpha_3[k][j]
                self.mass[i][j] = mass[i][j] - product

    def predict(self, acceleration: List[Float64], mut integration: TransientIntegrator):
        for i in range(len(acceleration)):
            var velocity = 0.0
            var inertia = 0.0
            for j in range(len(acceleration)):
                velocity += self.alpha_1[i][j] * acceleration[j]
                inertia += self.alpha_3[i][j] * acceleration[j]
            integration.kr_velocity_correction[i] = integration.dt * velocity
            integration.kr_predictor_acceleration[i] = inertia

    def load_effective_mass(self, mut backend: LinearSolverBackend, mats: TransientSparseMatrices):
        if (
            backend.system_tag == AnalysisSystemTag.SuperLU
            or backend.system_tag == AnalysisSystemTag.UmfPack
            or backend.system_tag == AnalysisSystemTag.SparseSYM
        ):
            # OpenSees assembles Mhat into the existing equation graph.
            var values = List[Float64]()
            for i in range(mats.pattern.n):
                for slot in range(mats.pattern.row_start[i], mats.pattern.row_start[i + 1]):
                    values.append(self.mass[i][mats.pattern.col_index[slot]])
            load_pattern_values(backend, mats.pattern, values)
        else:
            load_reduced_matrix(backend, self.mass)
