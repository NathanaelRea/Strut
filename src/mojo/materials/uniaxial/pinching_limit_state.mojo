from std.math import pow, sqrt


@fieldwise_init
struct PinchingLimitDamage(ImplicitlyCopyable, Movable):
    var displacement: Float64
    var energy: Float64
    var displacement_power: Float64
    var energy_power: Float64
    var limit: Float64

    def value(self, displacement_ratio: Float64, energy_ratio: Float64) -> Float64:
        var damage = self.displacement * pow(displacement_ratio, self.displacement_power)
        damage += self.energy * pow(energy_ratio, self.energy_power)
        if damage > 1.0 or damage > self.limit:
            return min(1.0, self.limit)
        return damage


@fieldwise_init
struct PinchingLimitRatio(ImplicitlyCopyable, Movable):
    var unload_force: Float64
    var reload_force: Float64
    var reload_displacement: Float64


struct PinchingLimitPath(ImplicitlyCopyable, Movable):
    var unload_force: Float64
    var unload_displacement: Float64
    var reload_force: Float64
    var reload_displacement: Float64
    var unload_intercept: Float64
    var pinch_slope: Float64
    var pinch_intercept: Float64
    var reload_intercept: Float64
    var partial_intercept: Float64

    def __init__(out self):
        self.unload_force = 0.0
        self.unload_displacement = 0.0
        self.reload_force = 0.0
        self.reload_displacement = 0.0
        self.unload_intercept = 0.0
        self.pinch_slope = 0.0
        self.pinch_intercept = 0.0
        self.reload_intercept = 0.0
        self.partial_intercept = 0.0

    def define(
        mut self,
        ratio: PinchingLimitRatio,
        direction: Float64,
        force: Float64,
        displacement: Float64,
        prior_increment: Float64,
        stiffness: Float64,
    ):
        self.unload_force = force * ratio.unload_force
        self.unload_displacement = (self.unload_force - force) / stiffness + displacement
        self.unload_intercept = force - stiffness * displacement
        self.reload_force = -force * ratio.reload_force
        self.reload_displacement = -displacement * ratio.reload_displacement
        if direction * self.unload_force < direction * self.reload_force:
            self.reload_force = self.unload_force
        if direction * self.unload_displacement < direction * self.reload_displacement:
            self.reload_displacement = self.unload_displacement - direction * abs(prior_increment)
        self.pinch_slope = (self.reload_force - self.unload_force) / (
            self.reload_displacement - self.unload_displacement
        )
        self.pinch_intercept = self.unload_force - self.pinch_slope * self.unload_displacement


struct PinchingLimitPoint(ImplicitlyCopyable, Movable):
    var state: Int
    var stress: Float64
    var strain: Float64
    var tangent: Float64
    var flex: Float64
    var global_strain: Float64
    var increment: Float64
    var maximum: Float64
    var minimum: Float64
    var elastic: Float64
    var reload: Float64
    var energy: Float64
    var elastic_energy: Float64
    var descending_intercept: Float64
    var residual_strain: Float64
    var positive: PinchingLimitPath
    var negative: PinchingLimitPath

    def __init__(out self, stiffness: Float64):
        self.state = 0
        self.stress = 0.0
        self.strain = 0.0
        self.tangent = stiffness
        self.flex = 0.0
        self.global_strain = 0.0
        self.increment = 0.0
        self.maximum = 0.0
        self.minimum = 0.0
        self.elastic = stiffness
        self.reload = stiffness
        self.energy = 0.0
        self.elastic_energy = 0.0
        self.descending_intercept = 0.0
        self.residual_strain = 0.0
        self.positive = PinchingLimitPath()
        self.negative = PinchingLimitPath()


struct PinchingLimitStateHistory(ImplicitlyCopyable, Movable):
    var direct_stiffness: Float64
    var positive_ratio: PinchingLimitRatio
    var negative_ratio: PinchingLimitRatio
    var elastic_damage: PinchingLimitDamage
    var reload_damage: PinchingLimitDamage
    var strength_damage: PinchingLimitDamage
    var elastic_limit: Float64
    var ultimate_displacement: Float64
    var cyclic_reload: Float64
    var cyclic_strength: Float64
    var committed: PinchingLimitPoint
    var trial: PinchingLimitPoint
    var descending_slope: Float64
    var residual: Float64
    var failure_strain: Float64
    var monotonic_energy: Float64
    var global_slope: Float64
    var global_intercept: Float64
    var global_residual_strain: Float64
    var global_envelope_count: Int
    var reached_residual: Bool
    var unload_strain: Float64
    var unload_stress: Float64
    var unload_flex: Float64
    var reload_stress: Float64
    var reload_slope: Float64
    var flex_slope: Float64
    var flex_intercept: Float64
    var flex_i: Int
    var flex_j: Int
    var drift_i: Int
    var reference_element: Int
    var drift_j: Int
    var drift_inverse_length: Float64
    var calibration_element: Int
    var current_flex: Float64

    def __init__(out self, stiffness: Float64, values: List[Float64]):
        self.direct_stiffness = stiffness
        self.positive_ratio = PinchingLimitRatio(values[0], values[1], values[2])
        self.negative_ratio = PinchingLimitRatio(values[3], values[4], values[5])
        self.elastic_limit = max(0.0001, values[6])
        self.ultimate_displacement = values[7]
        self.elastic_damage = PinchingLimitDamage(
            values[8], values[9], values[10], values[11], values[12]
        )
        self.reload_damage = PinchingLimitDamage(
            values[13], values[14], values[15], values[16], values[17]
        )
        self.cyclic_reload = values[18]
        self.strength_damage = PinchingLimitDamage(
            values[19], values[20], values[21], values[22], values[23]
        )
        self.cyclic_strength = values[24]
        self.committed = PinchingLimitPoint(stiffness)
        self.trial = self.committed
        self.descending_slope = 0.0
        self.residual = 0.0
        self.failure_strain = 0.0
        self.monotonic_energy = 0.0
        self.global_slope = 0.0
        self.global_intercept = 0.0
        self.global_residual_strain = 0.0
        self.global_envelope_count = 0
        self.reached_residual = False
        self.unload_strain = 0.0
        self.unload_stress = 0.0
        self.unload_flex = 0.0
        self.reload_stress = 0.0
        self.reload_slope = 0.0
        self.flex_slope = 0.0
        self.flex_intercept = 0.0
        self.flex_i = -1
        self.flex_j = -1
        self.drift_i = -1
        self.reference_element = -1
        self.drift_j = -1
        self.drift_inverse_length = 0.0
        self.calibration_element = -1
        self.current_flex = 0.0

    def state_flag(self, t: PinchingLimitPoint, direction: Int) -> Int:
        ref c = self.committed
        var state = direction * c.state
        var sign = Float64(direction)
        var x = sign * t.strain
        var dx = sign * t.increment
        var path = t.positive if direction == 1 else t.negative
        var unload = sign * path.unload_displacement
        var reload = sign * path.reload_displacement
        if state in [1, 2] and dx > 0.0 and x < t.residual_strain:
            return 2
        if (
            state in [2, 3]
            and dx > 0.0
            and (
                x >= t.residual_strain
                or (self.reached_residual and sign * t.stress >= sign * self.residual)
            )
        ):
            return 3
        if state in [1, 2, 3] and dx < 0.0:
            return 4
        if state in [4, 5, 6] and dx < 0.0 and x >= unload:
            return 5
        if state in [4, 5, 6] and dx > 0.0:
            return 6
        if state in [5, 7] and dx < 0.0 and x < unload and x >= reload:
            return 7
        if state == 7 and dx > 0.0 and x < unload and x >= reload:
            return 8
        if state == 7 and dx < 0.0 and x < reload:
            return 9
        if state == 10 and dx < 0.0 and x < reload:
            return 10
        if state == 10 and dx > 0.0 and sign * c.strain < reload:
            return 11
        return 999

    def update_elastic(self, mut t: PinchingLimitPoint):
        ref c = self.committed
        var limit = self.elastic_limit / t.elastic
        var displacement = max(abs(t.maximum / limit), abs(t.minimum / limit))
        var reference_energy = max(0.0001, abs(0.5 * limit * self.elastic_limit))
        if (t.increment > 0.0 and t.strain > 0.0) or (t.increment < 0.0 and t.strain < 0.0):
            t.elastic_energy = (
                c.elastic_energy + abs(t.increment) * (abs(t.stress) + abs(c.stress)) / 2.0
            )
        var damage = self.elastic_damage.value(displacement, t.elastic_energy / reference_energy)
        t.elastic = min(t.elastic, self.direct_stiffness * (1.0 - damage))

    def reload_damage_factor(self, t: PinchingLimitPoint, damage: PinchingLimitDamage) -> Float64:
        var displacement = (
            max(abs(t.maximum), abs(t.minimum)) - self.failure_strain
        ) / self.ultimate_displacement
        return damage.value(displacement, t.energy / self.monotonic_energy)

    def update_reload(self, mut t: PinchingLimitPoint):
        var damage = self.reload_damage_factor(t, self.reload_damage)
        ref c = self.committed
        var stiffness = min(t.reload, t.reload * (1.0 - damage))
        if abs(t.state) == 6:
            stiffness = min(
                stiffness, abs((self.unload_stress - c.stress) / (self.unload_strain - c.strain))
            )
        elif abs(t.state) == 9:
            stiffness = min(
                stiffness, abs((-self.unload_stress - c.stress) / (-self.unload_strain - c.strain))
            )
        t.reload = stiffness

    def check_envelope(self, mut t: PinchingLimitPoint):
        var direction = 1 if t.stress >= 0.0 else -1
        var sign = Float64(direction)
        if direction == 1 and t.strain < 0.0 or direction == -1 and t.strain >= 0.0:
            return
        var magnitude = sign * t.stress
        var displacement = sign * t.global_strain
        var capacity = self.global_slope * abs(t.global_strain) + self.global_intercept
        if (
            magnitude >= capacity
            and displacement < self.global_residual_strain
            and not self.reached_residual
        ):
            t.state = 2 * direction
            t.tangent = self.descending_slope
            t.stress = sign * capacity
        elif magnitude >= self.residual and displacement >= self.global_residual_strain:
            t.state = 3 * direction
            t.tangent = 0.0001
            t.stress = sign * self.residual

    def evaluate(mut self, strain: Float64) -> Tuple[Float64, Float64]:
        var direction = 1 if self.committed.state > 0 else -1
        var t = self.trial
        var c = self.committed
        t.strain = strain
        t.flex = self.current_flex
        t.global_strain = t.flex + strain
        t.increment = strain - c.strain
        if t.increment == 0.0 or abs(t.increment) > 1.0:
            self.trial = t
            return (t.stress, t.tangent)
        t.maximum = max(t.maximum, strain)
        t.minimum = min(t.minimum, strain)
        if c.state == 0:
            self.update_elastic(t)
            t.stress = self.trial.elastic * strain
            t.tangent = self.trial.elastic
        else:
            var branch = self.state_flag(t, direction)
            var sign = Float64(direction)
            var active = t.positive if direction == 1 else t.negative
            var opposite = t.negative if direction == 1 else t.positive
            var ratio = self.positive_ratio if direction == 1 else self.negative_ratio
            var opposite_ratio = self.negative_ratio if direction == 1 else self.positive_ratio
            t.state = direction * branch if branch != 999 else 999
            if branch == 2:
                t.tangent = self.descending_slope
                t.stress = sign * (self.descending_slope * abs(strain) + t.descending_intercept)
            elif branch == 3:
                t.tangent = 0.0001
                t.stress = sign * self.residual
            elif branch in [4, 5, 11]:
                if branch == 11:
                    opposite.define(
                        opposite_ratio, -sign, c.stress, c.strain, c.increment, t.elastic
                    )
                    t.stress = t.elastic * strain + opposite.unload_intercept
                    t.state = -direction * 5
                else:
                    if branch == 4 or c.state == direction * 6:
                        active.define(ratio, sign, c.stress, c.strain, c.increment, t.elastic)
                    t.stress = t.elastic * strain + active.unload_intercept
                t.tangent = t.elastic
            elif branch in [6, 9, 10]:
                if branch == 6 and c.state != direction * 6:
                    self.update_reload(t)
                    active.partial_intercept = c.stress - t.reload * c.strain
                elif branch == 9:
                    self.update_reload(t)
                    active.reload_intercept = c.stress - t.reload * c.strain
                    t.state = direction * 10
                t.tangent = t.reload
                var offset = active.partial_intercept if branch == 6 else active.reload_intercept
                t.stress = t.reload * strain + offset
                if branch != 9:
                    self.check_envelope(t)
            elif branch == 7:
                t.tangent = active.pinch_slope
                t.stress = t.tangent * strain + active.pinch_intercept
            elif branch == 8:
                opposite.pinch_slope = (active.unload_force - c.stress) / (
                    active.unload_displacement - c.strain
                )
                opposite.pinch_intercept = c.stress - opposite.pinch_slope * c.strain
                t.state = -direction * 7
            else:
                t.tangent = t.elastic
                t.stress = t.tangent * strain
            if abs(t.state) in [2, 3] or t.state == -10:
                t.energy = c.energy + t.increment * (t.stress + c.stress) / 2.0
            t.positive = active if direction == 1 else opposite
            t.negative = opposite if direction == 1 else active
        self.trial = t
        return (t.stress, t.tangent)

    def calibrate(mut self, values: List[Float64], axial: Float64):
        var start = len(values) - 13
        var b = values[start + 0]
        var d = values[start + 1]
        var h = values[start + 2]
        if b == 0.0 or d == 0.0 or h == 0.0:
            return
        var gross = b * h
        var fc = values[start + 10]
        var longitudinal = values[start + 11] * values[start + 5] / (fc * gross)
        self.cyclic_strength = max(
            0.0,
            0.037133
            + 0.251204 * longitudinal
            - 0.354989 * values[start + 6] / gross
            + 0.056569 * values[start + 3] / d,
        )
        var unload = max(
            0.0,
            -0.169113
            + 0.088820 * (abs(self.trial.stress) / (b * d)) * 1000.0 / sqrt(fc * 1000.0)
            - 44.375649 * values[start + 9]
            + 0.189494 * values[start + 4] / d,
        )
        var reload_displacement = (
            -0.589984
            + 0.685461 * axial / (fc * gross)
            + 0.008966 * values[start + 7] / values[start + 8]
            - 0.209699 * longitudinal
        )
        var reload = max(
            0.0,
            0.262867
            + 0.761220 * axial / (fc * gross)
            - 1.066009 * longitudinal
            + 0.005967 * values[start + 7] / values[start + 8],
        )
        self.positive_ratio = PinchingLimitRatio(unload, reload, reload_displacement)
        self.negative_ratio = self.positive_ratio

    def commit(
        mut self,
        capacity: Float64,
        descending: Float64,
        residual: Float64,
        values: List[Float64],
        axial: Float64,
        force: Float64,
    ):
        var t = self.trial
        var c = self.committed
        var flag = abs(t.state)
        var direction = 1.0 if t.state > 0 else -1.0
        if flag == 2 and self.global_envelope_count < 2:
            self.global_envelope_count += 1
            self.global_slope = (abs(t.stress) - abs(c.stress)) / (
                abs(t.global_strain) - abs(c.global_strain)
            )
            self.global_intercept = abs(c.stress) - self.global_slope * abs(c.global_strain)
            self.global_residual_strain = (
                self.residual - self.global_intercept
            ) / self.global_slope
        if flag == 4:
            self.global_envelope_count = 2
        if flag == 3:
            self.reached_residual = True
        if flag == 4:
            self.unload_strain = c.strain
            self.unload_stress = c.stress
            self.unload_flex = c.flex
        elif flag == 5 and t.state * 2 == -c.state:
            self.unload_strain = -self.unload_strain
            self.unload_stress = -self.unload_stress
            self.unload_flex = -self.unload_flex
        if flag in [6, 10] and t.state != c.state:
            self.reload_stress = c.stress
            self.reload_slope = t.reload
            var sign = 1.0 if self.unload_stress * c.stress > 0.0 else -1.0
            self.flex_slope = (sign * self.unload_stress - c.stress) / (
                sign * self.unload_flex - c.flex
            )
            if not self.reached_residual and self.unload_stress * c.stress < 0.0:
                self.global_intercept -= abs(self.unload_stress) * self.cyclic_strength
                self.global_intercept *= 1.0 - self.reload_damage_factor(t, self.strength_damage)
                self.global_residual_strain = (
                    self.residual - self.global_intercept
                ) / self.global_slope
            self.flex_intercept = c.stress - self.flex_slope * c.flex
        if flag in [6, 10]:
            var predicted = (t.stress - self.flex_intercept) / self.flex_slope
            var sign = t.stress / abs(t.stress)
            var shift = sign * (predicted - t.flex)
            if shift < 0.0001:
                shift = 0.0001
            var slope = sign * (t.stress - self.reload_stress) / shift
            t.reload = (1.0 - self.cyclic_reload) / (1.0 / slope + 1.0 / self.reload_slope)
            var path = t.positive if direction > 0.0 else t.negative
            if flag == 6:
                path.partial_intercept = t.stress - t.reload * t.strain
            else:
                path.reload_intercept = t.stress - t.reload * t.strain
            if direction > 0.0:
                t.positive = path
            else:
                t.negative = path
        if (
            flag == 2
            and not self.reached_residual
            and (c.state == 3 * t.state or c.state == -5 * t.state)
        ):
            t.descending_intercept = abs(t.stress) - self.descending_slope * abs(t.strain)
            t.residual_strain = (self.residual - t.descending_intercept) / self.descending_slope
        if t.state == 0 and force >= capacity:
            t.state = 1 if t.stress >= 0.0 else -1
            self.descending_slope = descending
            self.residual = residual if abs(t.stress) >= residual else 0.2 * t.stress
            t.descending_intercept = abs(t.stress - descending * t.strain)
            t.residual_strain = (self.residual - t.descending_intercept) / descending
            self.failure_strain = abs(t.strain)
            if self.calibration_element >= 0:
                self.calibrate(values, axial)
            self.monotonic_energy = (
                0.5 * (t.residual_strain - t.strain) * (t.stress - self.residual)
                + (self.ultimate_displacement - t.strain) * self.residual
            )
        self.trial = t
        self.committed = t
