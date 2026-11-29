"""OpenSees direct-integration predictors, corrections, and committed response."""

from std.collections import List
from std.os import abort

from solver.run_case.input_types import AnalysisInput
from tag_types import IntegratorTypeTag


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
    var updates: Int
    var same_dt_steps: Int
    var u_previous: List[Float64]
    var u_older: List[Float64]
    var v_previous: List[Float64]
    var full_u: List[Float64]
    var full_v: List[Float64]
    var full_a: List[Float64]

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
        self.updates = 0
        self.same_dt_steps = 0
        self.u_previous = []
        self.u_older = []
        self.v_previous = []
        self.full_u = []
        self.full_v = []
        self.full_a = []
        if self.is_multistep():
            self.u_previous.resize(size, 0.0)
            self.u_older.resize(size, 0.0)
            self.v_previous.resize(size, 0.0)
        if self.tag == IntegratorTypeTag.HHT or self.tag == IntegratorTypeTag.GeneralizedAlpha:
            self.displacement_weight = analysis.integrator_alpha_f
            self.mass_weight = (
                analysis.integrator_alpha_m if self.tag
                == IntegratorTypeTag.GeneralizedAlpha else 1.0
            )
            self.time_fraction = self.displacement_weight
            self.full_u.resize(size, 0.0)
            self.full_v.resize(size, 0.0)
            self.full_a.resize(size, 0.0)
        elif self.tag == IntegratorTypeTag.WilsonTheta or self.tag == IntegratorTypeTag.Collocation:
            if self.theta == 0.0:
                abort("transient integrator theta must be nonzero")
            self.time_fraction = self.theta
            if self.tag == IntegratorTypeTag.WilsonTheta:
                self.gamma = 0.5
                self.beta = 1.0 / 6.0

    def is_multistep(self) -> Bool:
        return (
            self.tag == IntegratorTypeTag.TRBDF2
            or self.tag == IntegratorTypeTag.BackwardEuler
            or self.tag == IntegratorTypeTag.Houbolt
        )

    def tangent(self) -> Tuple[Float64, Float64, Float64]:
        return (
            self.displacement_weight * self.du,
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
        self.updates = 0
        var n = len(u)
        var dt = self.dt * self.theta
        var gamma = self.gamma
        var beta = self.beta
        if self.is_multistep():
            self.predict_multistep(u_n, v_n, a_n, u, v, a)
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
        var is_trbdf2 = self.tag == IntegratorTypeTag.TRBDF2
        if (is_trbdf2 and self.same_dt_steps % 2 == 0) or (
            not is_trbdf2 and self.same_dt_steps < 2
        ):
            self.dv = 2.0 / dt
            self.da = 4.0 / (dt * dt)
            for i in range(n):
                v[i] = -v_n[i]
                a[i] = -a_n[i] - (4.0 / dt) * v_n[i]
        elif self.tag == IntegratorTypeTag.Houbolt:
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
                        self.dv * v[i] if is_trbdf2 else accel_scale * self.u_previous[i]
                        - accel_scale * u_n[i]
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
                # GeneralizedAlpha::update sets the full acceleration at the DOFs.
                a[i] = self.full_a[i]
        self.updates += 1

    def commit(
        mut self,
        u_n: List[Float64],
        v_n: List[Float64],
        a_n: List[Float64],
        mut u: List[Float64],
        mut v: List[Float64],
        mut a: List[Float64],
    ):
        if self.is_multistep():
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
