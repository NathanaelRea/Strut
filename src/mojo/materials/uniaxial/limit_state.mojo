from materials.uniaxial.hysteretic import (
    HystereticBackbone,
    HystereticHistory,
    HystereticParameters,
)


struct LimitStateHistory(ImplicitlyCopyable, Movable):
    var parameters: HystereticParameters
    var committed: HystereticHistory
    var trial: HystereticHistory
    var degrade: Bool
    var curve_state: Int
    var first_dof: Int
    var reference_element: Int
    var second_dof: Int
    var inverse_length: Float64
    var elastic_positive: Float64
    var elastic_negative: Float64
    var axial: Bool
    var axial_slope: Float64
    var lost_force: Float64
    var raw_strain: Float64
    var raw_stress: Float64
    var raw_strain_committed: Float64
    var raw_stress_committed: Float64

    def __init__(
        out self,
        parameters: HystereticParameters,
        degrade: Bool,
        axial: Bool,
        axial_slope: Float64,
    ):
        self.parameters = parameters
        self.committed = HystereticHistory()
        self.trial = HystereticHistory()
        self.degrade = degrade
        self.curve_state = 0
        self.first_dof = -1
        self.reference_element = -1
        self.second_dof = -1
        self.inverse_length = 0.0
        self.elastic_positive = parameters.positive.slope1
        self.elastic_negative = parameters.negative.slope1
        self.axial = axial
        self.axial_slope = axial_slope
        self.lost_force = 0.0
        self.raw_strain = 0.0
        self.raw_stress = 0.0
        self.raw_strain_committed = 0.0
        self.raw_stress_committed = 0.0
        self.reset_energy()

    def reset_energy(mut self):
        ref p = self.parameters.positive
        ref n = self.parameters.negative
        self.parameters.envelope_energy = 0.5 * (
            p.energy()
            + n.strain1 * n.force1
            + (n.strain2 - n.strain1)
            * (n.force2 + n.force1)
            * (n.strain3 - n.strain2)
            * (n.force3 + n.force2)
        )

    def evaluate(
        mut self,
        strain: Float64,
        committed_strain: Float64,
        committed_stress: Float64,
        previous_stress: Float64,
        previous_tangent: Float64,
    ) -> Tuple[Float64, Float64]:
        self.trial = self.committed
        ref point = self.trial
        var delta = strain - committed_strain
        var direction = 1 if delta >= 0.0 else -1
        if point.direction == 0:
            point.direction = direction
        var stress = previous_stress
        var tangent = previous_tangent
        if strain >= point.strain_max:
            point.strain_max = strain
            stress = self.parameters.positive.stress(strain)
            tangent = self.parameters.positive.tangent(strain)
        elif strain <= point.strain_min:
            point.strain_min = strain
            stress = -self.parameters.negative.stress(-strain)
            tangent = self.parameters.negative.tangent(-strain)
        elif delta != 0.0:
            var result = self.increment(direction, strain, committed_strain, committed_stress)
            stress = result[0]
            tangent = result[1]
        self.trial.energy += 0.5 * (committed_stress + stress) * delta
        return (stress, tangent)

    def increment(
        mut self,
        direction: Int,
        strain: Float64,
        committed_strain: Float64,
        committed_stress: Float64,
    ) -> Tuple[Float64, Float64]:
        ref p = self.parameters
        ref t = self.trial
        var sign = Float64(direction)
        var loading = p.positive if direction == 1 else p.negative
        var unloading = p.negative if direction == 1 else p.positive
        var peak = t.strain_max if direction == 1 else -t.strain_min
        var opposite = -t.strain_min if direction == 1 else t.strain_max
        var reversal = t.unload_negative if direction == 1 else -t.unload_positive
        var load_ratio = (peak / loading.strain1) ** p.beta
        var unload_ratio = (opposite / unloading.strain1) ** p.beta
        var load_slope = loading.slope1 * (1.0 if load_ratio < 1.0 else 1.0 / load_ratio)
        var unload_slope = unloading.slope1 * (1.0 if unload_ratio < 1.0 else 1.0 / unload_ratio)
        var previous_stress = sign * committed_stress
        if t.direction == -direction and previous_stress <= 0.0:
            reversal = sign * committed_strain - previous_stress / unload_slope
            if opposite > unloading.strain1:
                var energy = t.energy - 0.5 * previous_stress * previous_stress / unload_slope
                var damage = 1.0 + p.damage_energy * energy / p.envelope_energy
                if sign * committed_strain == -opposite:
                    damage += p.damage_ductility * (peak / loading.strain1 - 1.0)
                peak *= damage
        t.direction = direction
        peak = max(loading.strain1, peak)
        if self.degrade:
            peak = max(peak, opposite)
        if direction == 1:
            t.strain_max = peak
            t.unload_negative = reversal
        else:
            t.strain_min = -peak
            t.unload_positive = -reversal
        var release = reversal
        if unloading.stress(opposite) <= 0.0:
            release = -unloading.zero_stress_limit(opposite)
        var peak_stress = loading.stress(peak)
        var first_target = release + p.pinch_y * (peak - release)
        var second_target = peak - (1.0 - p.pinch_y) * peak_stress / load_slope
        var pinch_strain = first_target + (second_target - first_target) * p.pinch_x
        var x = sign * strain
        var dx = sign * (strain - committed_strain)
        if x < reversal:
            var stress = previous_stress + unload_slope * dx
            if stress >= 0.0:
                return (0.0, unloading.slope1 * 1.0e-9)
            return (sign * stress, unload_slope)
        var tangent: Float64
        var pinched_stress: Float64
        if x < pinch_strain:
            if x <= release:
                return (0.0, loading.slope1 * 1.0e-9)
            tangent = peak_stress * p.pinch_y / (pinch_strain - release)
            pinched_stress = (x - release) * tangent
        else:
            tangent = (1.0 - p.pinch_y) * peak_stress / (peak - pinch_strain)
            pinched_stress = p.pinch_y * peak_stress + (x - pinch_strain) * tangent
        var elastic_stress = previous_stress + load_slope * dx
        if elastic_stress < pinched_stress:
            return (sign * elastic_stress, load_slope)
        return (sign * pinched_stress, tangent)

    def check_limit(
        mut self,
        strain: Float64,
        stress: Float64,
        capacity: Float64,
        force: Float64,
        descending: Float64,
        residual: Float64,
    ):
        if self.curve_state == 0 and force >= capacity:
            self.curve_state = 1
            self.fail(strain, stress, descending, residual)
        elif self.curve_state != 0:
            self.curve_state = 2 if force >= capacity else 3

    def axial_response(
        self, strain: Float64, stress: Float64, tangent: Float64
    ) -> Tuple[Float64, Float64, Float64]:
        var reported_strain = strain + (
            self.lost_force / self.axial_slope if strain
            < 0.0 else -self.lost_force / self.axial_slope
        )
        var reported_tangent = tangent
        if self.curve_state in [1, 2]:
            var branch = self.parameters.positive if strain > 0.0 else self.parameters.negative
            reported_tangent = (
                branch.slope1 * 1.0e-9 if abs(strain) > branch.strain3 else branch.slope3
            )
        return (reported_strain, stress + self.lost_force, reported_tangent)

    def check_axial(
        mut self,
        capacity: Float64,
        force: Float64,
        residual: Float64,
    ):
        if self.curve_state == 4:
            return
        var previous = self.curve_state
        var flag: Int
        if force >= capacity:
            flag = 1 if previous == 0 else (4 if capacity == residual else 2)
            self.lost_force += abs(force) - abs(capacity)
        else:
            flag = 0 if previous == 0 else 3
        if flag in [1, 4] or (flag == 3 and previous in [1, 2]) or (flag == 2 and previous == 3):
            self.fail(self.raw_strain, self.raw_stress, self.axial_slope, residual, flag)
        self.curve_state = flag

    def fail(
        mut self,
        strain: Float64,
        stress: Float64,
        degradation: Float64,
        residual: Float64,
        axial_flag: Int = 0,
    ):
        var positive = stress > 0.0
        var branch = self.parameters.positive if positive else self.parameters.negative
        var magnitude_strain = strain if positive else -strain
        if axial_flag == 4:
            branch.force3 = abs(stress)
            branch.strain3 = magnitude_strain
            branch.strain2 = (branch.strain3 + branch.strain1) / 2.0
            branch.force2 = branch.force3 - (branch.strain3 - branch.strain2) * (
                branch.slope1 * 1.0e-9
            )
        else:
            branch.force2 = abs(stress)
            branch.strain2 = strain if positive else -strain
            if (
                strain <= self.parameters.positive.strain1
                and -strain <= self.parameters.negative.strain1
            ):
                branch.force1 = 0.5 * branch.force2
                branch.strain1 = branch.force1 / (
                    self.elastic_positive if positive else self.elastic_negative
                )
            if axial_flag == 3:
                branch.force3 = 10.0 * branch.force2
                var elastic = self.elastic_positive if positive else self.elastic_negative
                branch.strain3 = branch.strain2 + (branch.force3 - branch.force2) / (elastic * 0.01)
            else:
                branch.force3 = residual
                branch.strain3 = branch.strain2 + (branch.force3 - branch.force2) / degradation
        branch.slope1 = branch.force1 / branch.strain1
        branch.slope2 = (branch.force2 - branch.force1) / (branch.strain2 - branch.strain1)
        branch.slope3 = (branch.force3 - branch.force2) / (branch.strain3 - branch.strain2)
        if positive:
            self.parameters.positive = branch
        else:
            self.parameters.negative = branch
        self.reset_energy()
        if not self.axial:
            if positive:
                self.parameters.negative = branch
            else:
                self.parameters.positive = branch


def three_point_capacity(values: List[Float64], offset: Int, deform: Float64) -> Float64:
    var x1 = values[offset]
    var y1 = values[offset + 1]
    var x2 = values[offset + 2]
    var y2 = values[offset + 3]
    var x3 = values[offset + 4]
    var y3 = values[offset + 5]
    if deform < x1:
        return 0.0
    if deform < x2:
        return y1 + (y2 - y1) / (x2 - x1) * (deform - x1)
    if deform < x3:
        return y2 + (y3 - y2) / (x3 - x2) * (deform - x2)
    return y3
