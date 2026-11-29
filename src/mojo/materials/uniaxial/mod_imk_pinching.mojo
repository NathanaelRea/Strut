from std.math import pow


struct ModIMKPinchingParameters(ImplicitlyCopyable, Movable):
    var member_stiffness: Float64
    var hardening_pos: Float64
    var hardening_neg: Float64
    var yield_pos: Float64
    var yield_neg: Float64
    var pinch_force_pos: Float64
    var pinch_force_neg: Float64
    var pinch_displacement: Float64
    var lambda_strength: Float64
    var lambda_capping: Float64
    var lambda_reload: Float64
    var lambda_unload: Float64
    var exponent_strength: Float64
    var exponent_capping: Float64
    var exponent_reload: Float64
    var exponent_unload: Float64
    var plastic_pos: Float64
    var plastic_neg: Float64
    var post_cap_pos: Float64
    var post_cap_neg: Float64
    var residual_pos: Float64
    var residual_neg: Float64
    var ultimate_pos: Float64
    var ultimate_neg: Float64
    var deterioration_pos: Float64
    var deterioration_neg: Float64
    var spring_factor: Float64

    def __init__(out self, values: List[Float64]):
        self.member_stiffness = values[0]
        self.hardening_pos = values[1]
        self.hardening_neg = values[2]
        self.yield_pos = values[3]
        self.yield_neg = values[4]
        self.pinch_force_pos = values[5]
        self.pinch_force_neg = values[6]
        self.pinch_displacement = values[7]
        self.lambda_strength = values[8]
        self.lambda_capping = values[9]
        self.lambda_reload = values[10]
        self.lambda_unload = values[11]
        self.exponent_strength = values[12]
        self.exponent_capping = values[13]
        self.exponent_reload = values[14]
        self.exponent_unload = values[15]
        self.plastic_pos = values[16]
        self.plastic_neg = values[17]
        self.post_cap_pos = values[18]
        self.post_cap_neg = values[19]
        self.residual_pos = values[20]
        self.residual_neg = values[21]
        self.ultimate_pos = values[22]
        self.ultimate_neg = values[23]
        self.deterioration_pos = values[24]
        self.deterioration_neg = values[25]
        self.spring_factor = values[26]

    def initial_tangent(self) -> Float64:
        return self.member_stiffness * (1.0 + self.spring_factor)


struct ModIMKPinchingHistory(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64
    var stiffness: Float64
    var tangent: Float64
    var direction: Int
    var stopped: Int
    var deteriorating: Int
    var yield_force_pos: Float64
    var yield_force_neg: Float64
    var hardening_stiffness_pos: Float64
    var hardening_stiffness_neg: Float64
    var zero_pos: Float64
    var zero_neg: Float64
    var excursion_energy: Float64
    var total_energy: Float64
    var strength_capacity: Float64
    var capping_capacity: Float64
    var unload_capacity: Float64
    var reload_capacity: Float64
    var cap_disp_pos: Float64
    var cap_disp_neg: Float64
    var cap_slope_pos: Float64
    var cap_slope_neg: Float64
    var cap_intercept_pos: Float64
    var cap_intercept_neg: Float64
    var max_disp: Float64
    var min_disp: Float64
    var max_force: Float64
    var min_force: Float64
    var pinched_force_pos: Float64
    var pinched_force_neg: Float64
    var unload_stiffness: Float64
    var hardening_neg: Float64
    var hardening_pos: Float64
    var unload_product: Float64

    def __init__(out self, params: ModIMKPinchingParameters):
        self.strain = 0.0
        self.stress = 0.0
        self.stiffness = params.initial_tangent()
        self.tangent = params.initial_tangent()
        self.direction = 0
        self.stopped = 0
        self.deteriorating = 0
        self.yield_force_pos = 0.0
        self.yield_force_neg = 0.0
        self.hardening_stiffness_pos = 0.0
        self.hardening_stiffness_neg = 0.0
        self.zero_pos = 0.0
        self.zero_neg = 0.0
        self.excursion_energy = 0.0
        self.total_energy = 0.0
        self.strength_capacity = 0.0
        self.capping_capacity = 0.0
        self.unload_capacity = 0.0
        self.reload_capacity = 0.0
        self.cap_disp_pos = 0.0
        self.cap_disp_neg = 0.0
        self.cap_slope_pos = 0.0
        self.cap_slope_neg = 0.0
        self.cap_intercept_pos = 0.0
        self.cap_intercept_neg = 0.0
        self.max_disp = 0.0
        self.min_disp = 0.0
        self.max_force = 0.0
        self.min_force = 0.0
        self.pinched_force_pos = 0.0
        self.pinched_force_neg = 0.0
        self.unload_stiffness = params.initial_tangent()
        self.hardening_neg = 0.0
        self.hardening_pos = 0.0
        self.unload_product = 1.0

    def evaluate(
        mut self, params: ModIMKPinchingParameters, trial_strain: Float64, has_commit: Bool
    ):
        var force: Float64 = 0.0
        var displacement: Float64 = trial_strain
        var increment: Float64 = displacement - self.strain
        if abs(increment) < 1.0e-18 and trial_strain != 0.0 and has_commit:
            return
        # The first trial initializes both envelopes and the cyclic energy capacities.
        if self.direction == 0:
            self.stiffness = params.member_stiffness * (1 + params.spring_factor)
            self.hardening_neg = params.hardening_neg / (
                1 + params.spring_factor * (1 - params.hardening_neg)
            )
            self.hardening_pos = params.hardening_pos / (
                1 + params.spring_factor * (1 - params.hardening_pos)
            )
            self.hardening_stiffness_pos = self.stiffness * self.hardening_pos
            self.hardening_stiffness_neg = self.stiffness * self.hardening_neg
            self.strength_capacity = params.lambda_strength * params.yield_pos
            self.unload_capacity = 2.0 * params.lambda_unload * params.yield_pos
            self.reload_capacity = params.lambda_reload * params.yield_pos
            self.capping_capacity = params.lambda_capping * params.yield_pos
            self.unload_stiffness = self.stiffness
            self.total_energy = 0.0
            self.excursion_energy = 0.0
            self.yield_force_pos = params.yield_pos
            self.yield_force_neg = params.yield_neg
            self.cap_disp_pos = params.yield_pos / self.stiffness + params.plastic_pos
            self.cap_disp_neg = params.yield_neg / self.stiffness + (-params.plastic_neg)
            self.cap_slope_pos = -(
                params.yield_pos + self.hardening_stiffness_pos * (params.plastic_pos)
            ) / (params.post_cap_pos * params.member_stiffness)
            self.cap_slope_pos = self.cap_slope_pos / (
                1 + params.spring_factor * (1 - self.cap_slope_pos)
            )
            self.cap_slope_neg = (
                params.yield_neg + self.hardening_stiffness_neg * (-params.plastic_neg)
            ) / (params.post_cap_neg * params.member_stiffness)
            self.cap_slope_neg = self.cap_slope_neg / (
                1 + params.spring_factor * (1 - self.cap_slope_neg)
            )
            self.cap_intercept_pos = -self.cap_slope_pos * self.stiffness * self.cap_disp_pos + (
                params.yield_pos + self.hardening_stiffness_pos * (params.plastic_pos)
            )
            self.cap_intercept_neg = -self.cap_slope_neg * self.stiffness * self.cap_disp_neg + (
                params.yield_neg + self.hardening_stiffness_neg * (-params.plastic_neg)
            )
            self.max_disp = params.yield_pos / self.stiffness
            self.min_disp = params.yield_neg / self.stiffness
            self.max_force = params.yield_pos
            self.min_force = params.yield_neg
            self.pinched_force_pos = params.pinch_force_pos * self.max_force
            self.pinched_force_neg = params.pinch_force_neg * self.min_force
            self.zero_neg = 0.0
            self.zero_pos = 0.0
            self.tangent = 0.0
            self.stress = 0.0
            self.deteriorating = 0
            self.stopped = 0
            self.strain = 0.0
            self.unload_product = 1.0
            if increment >= 0.0:
                self.direction = 1
            else:
                self.direction = 2
        if self.stopped == 0:
            if increment >= 0.0:
                if self.direction == 2:
                    self.direction = 1
                    var recoverable: Float64 = (
                        0.5 * self.stress * self.stress / self.unload_stiffness
                    )
                    var remaining: Float64 = self.unload_capacity - (
                        self.total_energy - recoverable
                    )
                    var beta_unload: Float64
                    var unload_limit: Float64
                    if remaining < 0.0 and self.unload_capacity != 0.0:
                        self.stopped = 1
                    if params.lambda_unload != 0.0:
                        beta_unload = pow(
                            (self.excursion_energy - recoverable)
                            / (self.unload_capacity - (self.total_energy - recoverable)),
                            params.exponent_unload,
                        )
                        if (self.total_energy - recoverable) >= self.unload_capacity:
                            beta_unload = 1.0
                        self.unload_stiffness = self.stiffness * (
                            (self.unload_product * (1.0 - beta_unload))
                            / (
                                1
                                + params.spring_factor
                                * (1 - (self.unload_product * (1.0 - beta_unload)))
                            )
                        )
                        self.unload_product = self.unload_product * (1 - beta_unload)
                        unload_limit = (self.max_force - self.min_force) / (
                            self.max_disp - self.min_disp
                        )
                        if self.unload_stiffness <= unload_limit:
                            self.unload_stiffness = unload_limit
                        if self.unload_stiffness <= self.hardening_stiffness_neg:
                            self.stopped = 1
                    if self.unload_stiffness <= 1.0e-7:
                        self.stopped = 1
                    if self.stress <= 0.0:
                        var zero_disp: Float64 = self.strain - self.stress / self.unload_stiffness
                        if (
                            abs(self.max_disp - params.yield_pos / self.stiffness) >= 1.0e-10
                            and abs(zero_disp) <= 1.0e-10
                        ):
                            self.zero_pos = 1.0e-9
                        else:
                            self.zero_pos = self.strain - self.stress / self.unload_stiffness
                    if abs(self.min_disp - self.strain) <= 1.0e-10:
                        self.zero_neg = self.zero_pos + 1.0e-10
                if displacement >= self.max_disp:
                    var response = _pinching_envelope(
                        1.0,
                        self.yield_force_pos,
                        self.hardening_pos,
                        self.cap_slope_pos,
                        self.cap_disp_pos,
                        displacement,
                        self.stiffness,
                        params.yield_pos,
                        params.residual_pos,
                        params.ultimate_pos,
                        self.stopped,
                    )
                    displacement = response[0]
                    force = response[1]
                    self.tangent = response[2]
                    self.stopped = response[3]
                    self.max_disp = displacement
                    self.max_force = force
                elif abs(self.zero_pos) > 1.0e-10:
                    var response = _pinching_envelope(
                        1.0,
                        self.yield_force_pos,
                        self.hardening_pos,
                        self.cap_slope_pos,
                        self.cap_disp_pos,
                        self.max_disp,
                        self.stiffness,
                        params.yield_pos,
                        params.residual_pos,
                        params.ultimate_pos,
                        self.stopped,
                    )
                    self.max_disp = response[0]
                    self.max_force = response[1]
                    self.tangent = response[2]
                    self.stopped = response[3]
                    var pinch_disp: Float64
                    var pinch_stiffness: Float64
                    var pinch_force: Float64
                    var target_displacement: Float64
                    if self.stiffness > params.member_stiffness:
                        var member_max_disp: Float64 = (
                            self.max_disp + self.max_force / params.member_stiffness
                        )
                        target_displacement = member_max_disp - self.max_force / (
                            self.unload_product * params.member_stiffness
                        )
                        self.pinched_force_pos = self.max_force * params.pinch_force_pos
                        pinch_stiffness = self.pinched_force_pos / (member_max_disp - self.zero_pos)
                        pinch_force = pinch_stiffness * (
                            params.pinch_displacement * target_displacement - self.zero_pos
                        )
                        pinch_stiffness = self.pinched_force_pos / (
                            member_max_disp
                            - self.pinched_force_pos / params.member_stiffness
                            - self.zero_pos
                        )
                        pinch_disp = (
                            params.pinch_displacement * target_displacement
                            - pinch_force / params.member_stiffness
                        )
                    else:
                        target_displacement = self.max_disp - self.max_force / self.unload_stiffness
                        self.pinched_force_pos = self.max_force * params.pinch_force_pos
                        pinch_stiffness = self.pinched_force_pos / (self.max_disp - self.zero_pos)
                        pinch_force = pinch_stiffness * (
                            params.pinch_displacement * target_displacement - self.zero_pos
                        )
                        pinch_disp = params.pinch_displacement * target_displacement
                    if self.zero_pos <= pinch_disp:
                        if displacement <= self.zero_pos:
                            self.tangent = self.unload_stiffness
                            force = self.stress + self.tangent * increment
                        elif displacement >= self.zero_pos and displacement < pinch_disp:
                            self.tangent = pinch_stiffness
                            var reload_force: Float64 = self.tangent * (
                                displacement - self.zero_pos
                            )
                            var unload_force: Float64 = (
                                self.stress + self.unload_stiffness * increment
                            )
                            if unload_force < reload_force:
                                force = unload_force
                            else:
                                force = reload_force
                            if self.unload_stiffness < self.tangent:
                                self.stopped = 1
                            if abs(force - unload_force) < 1.0e-10:
                                self.tangent = self.unload_stiffness
                        else:
                            self.tangent = (self.max_force - pinch_force) / (
                                self.max_disp - pinch_disp
                            )
                            var reload_force: Float64 = pinch_force + self.tangent * (
                                displacement - pinch_disp
                            )
                            var unload_force: Float64 = (
                                self.stress + self.unload_stiffness * increment
                            )
                            if unload_force < reload_force:
                                force = unload_force
                            else:
                                force = reload_force
                            if self.unload_stiffness < self.tangent:
                                self.stopped = 1
                            if abs(force - unload_force) < 1.0e-10:
                                self.tangent = self.unload_stiffness
                    elif self.zero_pos > pinch_disp:
                        if displacement <= self.zero_pos:
                            self.tangent = self.unload_stiffness
                            force = self.stress + self.tangent * increment
                        else:
                            self.tangent = self.max_force / (self.max_disp - self.zero_pos)
                            var reload_force: Float64 = self.tangent * (
                                displacement - self.zero_pos
                            )
                            var unload_force: Float64 = (
                                self.stress + self.unload_stiffness * increment
                            )
                            if unload_force < reload_force:
                                force = unload_force
                            else:
                                force = reload_force
                            if self.unload_stiffness < self.tangent:
                                self.stopped = 1
                            if abs(force - unload_force) < 1.0e-10:
                                self.tangent = self.unload_stiffness
                else:
                    if displacement > 0.0:
                        var response = _pinching_envelope(
                            1.0,
                            self.yield_force_pos,
                            self.hardening_pos,
                            self.cap_slope_pos,
                            self.cap_disp_pos,
                            displacement,
                            self.stiffness,
                            params.yield_pos,
                            params.residual_pos,
                            params.ultimate_pos,
                            self.stopped,
                        )
                        displacement = response[0]
                        force = response[1]
                        self.tangent = response[2]
                        self.stopped = response[3]
                    else:
                        var response = _pinching_envelope(
                            -1.0,
                            self.yield_force_neg,
                            self.hardening_neg,
                            self.cap_slope_neg,
                            self.cap_disp_neg,
                            displacement,
                            self.stiffness,
                            params.yield_neg,
                            params.residual_neg,
                            -params.ultimate_neg,
                            self.stopped,
                        )
                        displacement = response[0]
                        force = response[1]
                        self.tangent = response[2]
                        self.stopped = response[3]
            else:
                if self.direction == 1:
                    self.direction = 2
                    var recoverable: Float64 = (
                        0.5 * self.stress * self.stress / self.unload_stiffness
                    )
                    var remaining: Float64 = self.unload_capacity - (
                        self.total_energy - recoverable
                    )
                    var beta_unload: Float64
                    var unload_limit: Float64
                    if remaining <= 0.0 and params.lambda_unload != 0.0:
                        self.stopped = 1
                    if (
                        params.lambda_unload != 0.0
                        and self.max_disp > params.yield_pos / self.stiffness
                    ):
                        beta_unload = pow(
                            (self.excursion_energy - recoverable)
                            / (self.unload_capacity - (self.total_energy - recoverable)),
                            params.exponent_unload,
                        )
                        if (self.total_energy - recoverable) >= self.unload_capacity:
                            beta_unload = 1.0
                        self.unload_stiffness = self.stiffness * (
                            (self.unload_product * (1.0 - beta_unload))
                            / (
                                1
                                + params.spring_factor
                                * (1 - (self.unload_product * (1 - beta_unload)))
                            )
                        )
                        self.unload_product = self.unload_product * (1 - beta_unload)
                        unload_limit = (self.max_force - self.min_force) / (
                            self.max_disp - self.min_disp
                        )
                        if self.unload_stiffness <= unload_limit:
                            self.unload_stiffness = unload_limit
                        if self.unload_stiffness <= self.hardening_stiffness_pos:
                            self.stopped = 1
                    if self.unload_stiffness <= 1.0e-7:
                        self.stopped = 1
                    if self.stress > 0.0:
                        var zero_disp: Float64 = self.strain - self.stress / self.unload_stiffness
                        if (
                            abs(self.min_disp - params.yield_neg / self.stiffness) >= 1.0e-10
                            and abs(zero_disp) <= 1.0e-10
                        ):
                            self.zero_neg = 1.0e-9
                        else:
                            self.zero_neg = self.strain - self.stress / self.unload_stiffness
                    if abs(self.max_disp - self.strain) <= 1.0e-10:
                        self.zero_pos = self.zero_neg - 1.0e-10
                if displacement <= self.min_disp:
                    var response = _pinching_envelope(
                        -1.0,
                        self.yield_force_neg,
                        self.hardening_neg,
                        self.cap_slope_neg,
                        self.cap_disp_neg,
                        displacement,
                        self.stiffness,
                        params.yield_neg,
                        params.residual_neg,
                        -params.ultimate_neg,
                        self.stopped,
                    )
                    displacement = response[0]
                    force = response[1]
                    self.tangent = response[2]
                    self.stopped = response[3]
                    self.min_disp = displacement
                    self.min_force = force
                elif abs(self.zero_neg) > 1.0e-10:
                    var response = _pinching_envelope(
                        -1.0,
                        self.yield_force_neg,
                        self.hardening_neg,
                        self.cap_slope_neg,
                        self.cap_disp_neg,
                        self.min_disp,
                        self.stiffness,
                        params.yield_neg,
                        params.residual_neg,
                        -params.ultimate_neg,
                        self.stopped,
                    )
                    self.min_disp = response[0]
                    self.min_force = response[1]
                    self.tangent = response[2]
                    self.stopped = response[3]
                    var pinch_disp: Float64
                    var pinch_stiffness: Float64
                    var pinch_force: Float64
                    var target_displacement: Float64
                    if self.stiffness > params.member_stiffness:
                        var member_min_disp: Float64 = (
                            self.min_disp + self.min_force / params.member_stiffness
                        )
                        target_displacement = member_min_disp - self.min_force / (
                            self.unload_product * params.member_stiffness
                        )
                        self.pinched_force_neg = self.min_force * params.pinch_force_neg
                        pinch_stiffness = self.pinched_force_neg / (member_min_disp - self.zero_neg)
                        pinch_force = pinch_stiffness * (
                            params.pinch_displacement * target_displacement - self.zero_neg
                        )
                        pinch_stiffness = self.pinched_force_neg / (
                            member_min_disp
                            - self.pinched_force_neg / params.member_stiffness
                            - self.zero_neg
                        )
                        pinch_disp = (
                            params.pinch_displacement * target_displacement
                            - pinch_force / params.member_stiffness
                        )
                    else:
                        target_displacement = self.min_disp - self.min_force / self.unload_stiffness
                        self.pinched_force_neg = self.min_force * params.pinch_force_neg
                        pinch_stiffness = self.pinched_force_neg / (self.min_disp - self.zero_neg)
                        pinch_force = pinch_stiffness * (
                            params.pinch_displacement * target_displacement - self.zero_neg
                        )
                        pinch_disp = params.pinch_displacement * target_displacement
                    if self.zero_neg >= pinch_disp:
                        if displacement >= self.zero_neg:
                            self.tangent = self.unload_stiffness
                            force = self.stress + self.tangent * increment
                        elif displacement <= self.zero_neg and displacement > pinch_disp:
                            self.tangent = pinch_stiffness
                            var reload_force: Float64 = self.tangent * (
                                displacement - self.zero_neg
                            )
                            var unload_force: Float64 = (
                                self.stress + self.unload_stiffness * increment
                            )
                            if unload_force > reload_force:
                                force = unload_force
                            else:
                                force = reload_force
                            if self.unload_stiffness < self.tangent:
                                self.stopped = 1
                            if abs(force - unload_force) < 1.0e-10:
                                self.tangent = self.unload_stiffness
                        else:
                            self.tangent = (self.min_force - pinch_force) / (
                                self.min_disp - pinch_disp
                            )
                            var reload_force: Float64 = pinch_force + self.tangent * (
                                displacement - pinch_disp
                            )
                            var unload_force: Float64 = (
                                self.stress + self.unload_stiffness * increment
                            )
                            if unload_force > reload_force:
                                force = unload_force
                            else:
                                force = reload_force
                            if self.unload_stiffness < self.tangent:
                                self.stopped = 1
                            if abs(force - unload_force) < 1.0e-10:
                                self.tangent = self.unload_stiffness
                    elif self.zero_neg < pinch_disp:
                        if displacement >= self.zero_neg:
                            self.tangent = self.unload_stiffness
                            force = self.stress + self.tangent * increment
                        else:
                            self.tangent = self.min_force / (self.min_disp - self.zero_neg)
                            var reload_force: Float64 = self.tangent * (
                                displacement - self.zero_neg
                            )
                            var unload_force: Float64 = (
                                self.stress + self.unload_stiffness * increment
                            )
                            if unload_force > reload_force:
                                force = unload_force
                            else:
                                force = reload_force
                            if self.unload_stiffness < self.tangent:
                                self.stopped = 1
                            if abs(force - unload_force) < 1.0e-10:
                                self.tangent = self.unload_stiffness
                else:
                    if displacement > 0.0:
                        var response = _pinching_envelope(
                            1.0,
                            self.yield_force_pos,
                            self.hardening_pos,
                            self.cap_slope_pos,
                            self.cap_disp_pos,
                            displacement,
                            self.stiffness,
                            params.yield_pos,
                            params.residual_pos,
                            params.ultimate_pos,
                            self.stopped,
                        )
                        displacement = response[0]
                        force = response[1]
                        self.tangent = response[2]
                        self.stopped = response[3]
                    else:
                        var response = _pinching_envelope(
                            -1.0,
                            self.yield_force_neg,
                            self.hardening_neg,
                            self.cap_slope_neg,
                            self.cap_disp_neg,
                            displacement,
                            self.stiffness,
                            params.yield_neg,
                            params.residual_neg,
                            -params.ultimate_neg,
                            self.stopped,
                        )
                        displacement = response[0]
                        force = response[1]
                        self.tangent = response[2]
                        self.stopped = response[3]
            # Integrate the current excursion before updating deterioration.
            var increment_energy = 0.5 * (force + self.stress) * increment
            self.excursion_energy = self.excursion_energy + increment_energy
            self.total_energy = self.total_energy + increment_energy
            var beta_strength: Float64 = 0.0
            var beta_reload: Float64 = 0.0
            var beta_cap: Float64 = 0.0
            self.deteriorating = 0
            if force * self.stress < 0.0:
                if (
                    (self.stress > 0.0)
                    and (self.max_disp > (self.yield_force_pos / self.stiffness))
                ) or (
                    (self.stress < 0.0)
                    and (self.min_disp < (self.yield_force_neg / self.stiffness))
                ):
                    self.deteriorating = 1
            if self.deteriorating == 1:
                if self.total_energy >= self.strength_capacity and self.strength_capacity != 0.0:
                    beta_strength = 1.0
                elif self.total_energy >= self.reload_capacity and self.reload_capacity != 0.0:
                    beta_reload = 1.0
                elif self.total_energy >= self.capping_capacity and self.capping_capacity == 0.0:
                    beta_cap = 1.0
                else:
                    if params.lambda_strength != 0.0:
                        beta_strength = pow(
                            self.excursion_energy / (self.strength_capacity - self.total_energy),
                            params.exponent_strength,
                        )
                    else:
                        beta_strength = 0.0
                    if params.lambda_reload != 0.0:
                        beta_reload = pow(
                            self.excursion_energy / (self.reload_capacity - self.total_energy),
                            params.exponent_reload,
                        )
                    else:
                        beta_reload = 0.0
                    if params.lambda_capping != 0.0:
                        beta_cap = pow(
                            self.excursion_energy / (self.capping_capacity - self.total_energy),
                            params.exponent_capping,
                        )
                    else:
                        beta_cap = 0.0
                    if abs(beta_strength) >= 1.0:
                        beta_strength = 1.0
                        self.stopped = 1
                    if abs(beta_reload) >= 1.0:
                        beta_reload = 1.0
                        self.stopped = 1
                    if abs(beta_cap) >= 1.0:
                        beta_cap = 1.0
                        self.stopped = 1
                self.excursion_energy = 0.0
                if increment < 0.0:
                    self.yield_force_neg = self.yield_force_neg * (
                        1.0 - beta_strength * params.deterioration_neg
                    )
                    self.pinched_force_neg = self.pinched_force_neg * (
                        1.0 - beta_strength * params.deterioration_neg
                    )
                    self.hardening_neg = (
                        self.hardening_neg
                        * (1 + params.spring_factor)
                        / (1 + params.spring_factor * self.hardening_neg)
                    )
                    self.hardening_neg = self.hardening_neg * (
                        1.0 - beta_strength * params.deterioration_neg
                    )
                    self.hardening_neg = (self.hardening_neg) / (
                        1 + params.spring_factor * (1 - self.hardening_neg)
                    )
                    self.cap_intercept_neg = self.cap_intercept_neg * (
                        1.0 - beta_cap * params.deterioration_neg
                    )
                    var first_member_cap_neg: Float64 = self.cap_intercept_neg / (
                        params.member_stiffness
                        - self.cap_slope_neg
                        * (1 + params.spring_factor)
                        / (1 + params.spring_factor * self.cap_slope_neg)
                        * params.member_stiffness
                    )
                    var second_member_cap_neg: Float64 = (
                        self.cap_intercept_neg
                        + self.hardening_neg
                        * (1 + params.spring_factor)
                        / (1 + params.spring_factor * self.hardening_neg)
                        * params.member_stiffness
                        * self.yield_force_neg
                        / params.member_stiffness
                        - self.yield_force_neg
                    ) / (
                        self.hardening_neg
                        * (1 + params.spring_factor)
                        / (1 + params.spring_factor * self.hardening_neg)
                        * params.member_stiffness
                        - self.cap_slope_neg
                        * (1 + params.spring_factor)
                        / (1 + params.spring_factor * self.cap_slope_neg)
                        * params.member_stiffness
                    )
                    var member_cap_neg: Float64
                    if first_member_cap_neg < second_member_cap_neg:
                        member_cap_neg = first_member_cap_neg
                    else:
                        member_cap_neg = second_member_cap_neg
                    if self.stiffness > params.member_stiffness:
                        self.min_disp = self.min_disp + self.min_force / params.member_stiffness
                        self.min_disp = self.min_disp * (1.0 + beta_reload)
                        var member_force_neg: Float64
                        var response = _pinching_envelope(
                            -1.0,
                            self.yield_force_neg,
                            self.hardening_neg
                            * (1 + params.spring_factor)
                            / (1 + params.spring_factor * self.hardening_neg),
                            self.cap_slope_neg
                            * (1 + params.spring_factor)
                            / (1 + params.spring_factor * self.cap_slope_neg),
                            member_cap_neg,
                            self.min_disp,
                            params.member_stiffness,
                            params.yield_neg,
                            params.residual_neg,
                            -params.ultimate_neg,
                            self.stopped,
                        )
                        self.min_disp = response[0]
                        member_force_neg = response[1]
                        self.stopped = response[3]
                        self.min_disp = self.min_disp - member_force_neg / params.member_stiffness
                    else:
                        self.min_disp = self.min_disp * (1.0 + beta_reload)
                    var yield_disp_neg: Float64 = self.yield_force_neg / self.stiffness
                    self.hardening_stiffness_neg = self.hardening_neg * self.stiffness
                    var first_cap_neg: Float64 = self.cap_intercept_neg / (
                        self.stiffness - self.cap_slope_neg * self.stiffness
                    )
                    var second_cap_neg: Float64 = (
                        self.cap_intercept_neg
                        + self.hardening_stiffness_neg * yield_disp_neg
                        - self.yield_force_neg
                    ) / (self.hardening_stiffness_neg - self.cap_slope_neg * self.stiffness)
                    if first_cap_neg < second_cap_neg:
                        self.cap_disp_neg = first_cap_neg
                    else:
                        self.cap_disp_neg = second_cap_neg
                else:
                    self.yield_force_pos = self.yield_force_pos * (
                        1.0 - beta_strength * params.deterioration_pos
                    )
                    self.pinched_force_pos = self.pinched_force_pos * (
                        1.0 - beta_strength * params.deterioration_pos
                    )
                    self.hardening_pos = (
                        self.hardening_pos
                        * (1 + params.spring_factor)
                        / (1 + params.spring_factor * self.hardening_pos)
                    )
                    self.hardening_pos = self.hardening_pos * (
                        1.0 - beta_strength * params.deterioration_pos
                    )
                    self.hardening_pos = (self.hardening_pos) / (
                        1 + params.spring_factor * (1 - self.hardening_pos)
                    )
                    self.cap_intercept_pos = self.cap_intercept_pos * (
                        1.0 - beta_cap * params.deterioration_pos
                    )
                    var first_member_cap_pos: Float64 = self.cap_intercept_pos / (
                        params.member_stiffness
                        - self.cap_slope_pos
                        * (1 + params.spring_factor)
                        / (1 + params.spring_factor * self.cap_slope_pos)
                        * params.member_stiffness
                    )
                    var second_member_cap_pos: Float64 = (
                        self.cap_intercept_pos
                        + self.hardening_pos
                        * (1 + params.spring_factor)
                        / (1 + params.spring_factor * self.hardening_pos)
                        * params.member_stiffness
                        * self.yield_force_pos
                        / params.member_stiffness
                        - self.yield_force_pos
                    ) / (
                        self.hardening_pos
                        * (1 + params.spring_factor)
                        / (1 + params.spring_factor * self.hardening_pos)
                        * params.member_stiffness
                        - self.cap_slope_pos
                        * (1 + params.spring_factor)
                        / (1 + params.spring_factor * self.cap_slope_pos)
                        * params.member_stiffness
                    )
                    var member_cap_pos: Float64
                    if first_member_cap_pos > second_member_cap_pos:
                        member_cap_pos = first_member_cap_pos
                    else:
                        member_cap_pos = second_member_cap_pos
                    if self.stiffness > params.member_stiffness:
                        self.max_disp = self.max_disp + self.max_force / params.member_stiffness
                        self.max_disp = self.max_disp * (1.0 + beta_reload)
                        var member_force_pos: Float64
                        var response = _pinching_envelope(
                            1.0,
                            self.yield_force_pos,
                            self.hardening_pos
                            * (1 + params.spring_factor)
                            / (1 + params.spring_factor * self.hardening_pos),
                            self.cap_slope_pos
                            * (1 + params.spring_factor)
                            / (1 + params.spring_factor * self.cap_slope_pos),
                            member_cap_pos,
                            self.max_disp,
                            params.member_stiffness,
                            params.yield_pos,
                            params.residual_pos,
                            params.ultimate_pos,
                            self.stopped,
                        )
                        self.max_disp = response[0]
                        member_force_pos = response[1]
                        self.stopped = response[3]
                        self.max_disp = self.max_disp - member_force_pos / params.member_stiffness
                    else:
                        self.max_disp = self.max_disp * (1.0 + beta_reload)
                    var yield_disp_pos: Float64 = self.yield_force_pos / self.stiffness
                    self.hardening_stiffness_pos = self.hardening_pos * self.stiffness
                    var first_cap_pos: Float64 = self.cap_intercept_pos / (
                        self.stiffness - self.cap_slope_pos * self.stiffness
                    )
                    var second_cap_pos: Float64 = (
                        self.cap_intercept_pos
                        + self.hardening_stiffness_pos * yield_disp_pos
                        - self.yield_force_pos
                    ) / (self.hardening_stiffness_pos - self.cap_slope_pos * self.stiffness)
                    if first_cap_pos > second_cap_pos:
                        self.cap_disp_pos = first_cap_pos
                    else:
                        self.cap_disp_pos = second_cap_pos
        else:
            force = 0.0
            self.tangent = 0.0
        self.strain = displacement
        self.stress = force


def _pinching_envelope(
    sign: Float64,
    yield_force: Float64,
    hardening: Float64,
    cap_slope: Float64,
    cap_disp: Float64,
    displacement: Float64,
    stiffness: Float64,
    initial_yield_force: Float64,
    residual_ratio: Float64,
    ultimate: Float64,
    stopped: Int,
) -> Tuple[Float64, Float64, Float64, Int]:
    var yield_disp = yield_force / stiffness
    var yields_before_cap = sign * yield_disp <= sign * cap_disp
    var cap_force = stiffness * cap_disp
    var residual = residual_ratio * cap_force
    if yields_before_cap:
        cap_force = yield_force + hardening * stiffness * (cap_disp - yield_disp)
        residual = residual_ratio * initial_yield_force
    var residual_disp = cap_disp + (residual - cap_force) / (cap_slope * stiffness)
    if sign * displacement >= sign * ultimate:
        return (ultimate, 1.0e-10, 1.0e-7, 1)
    var force: Float64
    var tangent: Float64
    if sign * displacement < 0.0:
        force = 0.0
        tangent = 1.0e-7
    elif sign * displacement <= sign * (yield_disp if yields_before_cap else cap_disp):
        tangent = stiffness
        force = tangent * displacement
    elif yields_before_cap and sign * displacement <= sign * cap_disp:
        tangent = stiffness * hardening
        force = yield_force + tangent * (displacement - yield_disp)
    elif sign * displacement <= sign * residual_disp:
        tangent = cap_slope * stiffness
        force = cap_force + tangent * (displacement - cap_disp)
    else:
        tangent = 1.0e-7
        force = residual + displacement * tangent
    return (displacement, force, tangent, stopped)
