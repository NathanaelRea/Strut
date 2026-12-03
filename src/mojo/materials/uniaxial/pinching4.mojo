from std.collections import Array, List
from simd_math import pow_nonneg

from materials.uniaxial.multilinear import StressStrainPoint


# The branch and damage bookkeeping follows OpenSees Pinching4Material.
comptime PinchingPoint = StressStrainPoint


@fieldwise_init
struct PinchingFactors(ImplicitlyCopyable, Movable):
    var reload_strain: Float64
    var reload_force: Float64
    var unload_force: Float64


@fieldwise_init
struct PinchingDamage(ImplicitlyCopyable, Movable):
    var demand_coefficient: Float64
    var history_coefficient: Float64
    var demand_exponent: Float64
    var history_exponent: Float64
    var limit: Float64

    def __init__(out self, values: List[Float64], start: Int):
        self = Self(
            values[start],
            values[start + 1],
            values[start + 2],
            values[start + 3],
            values[start + 4],
        )


def _line_tangent(first: PinchingPoint, last: PinchingPoint) -> Float64:
    return (last.stress - first.stress) / (last.strain - first.strain)


def _line_value(anchor: PinchingPoint, strain: Float64, tangent: Float64) -> Float64:
    return anchor.stress + (strain - anchor.strain) * tangent


def _interpolate(first: PinchingPoint, last: PinchingPoint, fraction: Float64) -> PinchingPoint:
    return PinchingPoint(
        first.strain + fraction * (last.strain - first.strain),
        first.stress + fraction * (last.stress - first.stress),
    )


struct Pinching4Envelope(ImplicitlyCopyable, Movable):
    var points: Array[PinchingPoint, 6]
    var pinching: PinchingFactors
    var initial_stiffness: Float64
    var direction: Float64

    def __init__(out self, *, copy: Self):
        self.points = copy.points.copy()
        self.pinching = copy.pinching
        self.initial_stiffness = copy.initial_stiffness
        self.direction = copy.direction

    def __init__(
        out self,
        values: List[Float64],
        start: Int,
        direction: Float64,
        input_scale: Float64,
        origin: PinchingPoint,
        pinching: PinchingFactors,
    ):
        self.points = Array[PinchingPoint, 6](fill=origin)
        self.pinching = pinching
        self.direction = direction
        for i in range(4):
            self.points[i + 1] = PinchingPoint(
                input_scale * values[start + 2 * i + 1],
                input_scale * values[start + 2 * i],
            )
        self.initial_stiffness = self.points[1].stress / self.points[1].strain
        var previous = self.points[3]
        var limit = self.points[4]
        var tangent = _line_tangent(previous, limit)
        var last_strain = 1.0e6 * limit.strain
        var last_stress = (
            _line_value(limit, last_strain, tangent) if tangent > 0.0 else 1.1 * limit.stress
        )
        self.points[5] = PinchingPoint(last_strain, last_stress)

    def energy(self) -> Float64:
        var energy = 0.5 * self.points[0].strain * self.points[0].stress
        for i in range(4):
            energy += (
                0.5
                * (self.points[i].stress + self.points[i + 1].stress)
                * (self.points[i + 1].strain - self.points[i].strain)
            )
        return energy

    def scaled(self, i: Int, strength: Float64) -> PinchingPoint:
        return PinchingPoint(self.points[i].strain, self.points[i].stress * strength)

    def evaluate(self, strain: Float64, strength: Float64) -> Tuple[Float64, Float64]:
        for i in range(5):
            if self.direction * strain <= self.direction * self.points[i + 1].strain:
                var first = self.scaled(i, strength)
                var last = self.scaled(i + 1, strength)
                var tangent = _line_tangent(first, last)
                if tangent != 0.0:
                    var anchor = first if self.direction > 0.0 else last
                    return (_line_value(anchor, strain, tangent), tangent)
        var first = self.scaled(4, strength)
        var last = self.scaled(5, strength)
        var tangent = _line_tangent(first, last)
        return (_line_value(last, strain, tangent), tangent)


@fieldwise_init
struct Pinching4Step(ImplicitlyCopyable, Movable):
    var branch: Int
    var low: PinchingPoint
    var high: PinchingPoint
    var minimum: Float64
    var maximum: Float64
    var energy: Float64
    var cycles: Float64
    var damage: Array[Float64, 3]

    def __init__(out self, *, copy: Self):
        self.branch = copy.branch
        self.low = copy.low
        self.high = copy.high
        self.minimum = copy.minimum
        self.maximum = copy.maximum
        self.energy = copy.energy
        self.cycles = copy.cycles
        self.damage = copy.damage.copy()


struct Pinching4History(ImplicitlyCopyable, Movable):
    var positive: Pinching4Envelope
    var negative: Pinching4Envelope
    var damage_rules: Array[PinchingDamage, 3]
    var cycle_damage: Bool
    var bar_slip_damage: Int
    var shear_yield_strain: Optional[Float64]
    var energy_capacity: Float64
    var initial_tangent: Float64

    var committed: Pinching4Step
    var trial: Pinching4Step
    var committed_increment: Float64
    var trial_increment: Float64
    var reverted_increment: Float64
    var stiffness_damage_used: Float64
    var strength_damage_used: Float64
    var positive_stiffness: Float64
    var negative_stiffness: Float64
    var positive_strength: Float64
    var negative_strength: Float64
    var minimum_damaged: Float64
    var maximum_damaged: Float64

    def __init__(out self, *, copy: Self):
        self.positive = copy.positive
        self.negative = copy.negative
        self.damage_rules = copy.damage_rules.copy()
        self.cycle_damage = copy.cycle_damage
        self.bar_slip_damage = copy.bar_slip_damage
        self.shear_yield_strain = copy.shear_yield_strain
        self.energy_capacity = copy.energy_capacity
        self.initial_tangent = copy.initial_tangent
        self.committed = copy.committed
        self.trial = copy.trial
        self.committed_increment = copy.committed_increment
        self.trial_increment = copy.trial_increment
        self.reverted_increment = copy.reverted_increment
        self.stiffness_damage_used = copy.stiffness_damage_used
        self.strength_damage_used = copy.strength_damage_used
        self.positive_stiffness = copy.positive_stiffness
        self.negative_stiffness = copy.negative_stiffness
        self.positive_strength = copy.positive_strength
        self.negative_strength = copy.negative_strength
        self.minimum_damaged = copy.minimum_damaged
        self.maximum_damaged = copy.maximum_damaged

    def __init__(out self, values: List[Float64], cycle_damage: Bool, bar_slip_damage: Int = -1):
        var shear_panel = len(values) in [28, 39]
        var symmetric = len(values) in [27, 28]
        var negative_start = 0 if symmetric else 8
        var negative_sign = -1.0 if symmetric else 1.0
        var positive_factors_start = 8 if symmetric else 16
        var negative_factors_start = 8 if symmetric else 19
        var damage_start = 11 if symmetric else 22
        var positive_factors = PinchingFactors(
            values[positive_factors_start],
            values[positive_factors_start + 1],
            values[positive_factors_start + 2],
        )
        var negative_factors = PinchingFactors(
            values[negative_factors_start],
            values[negative_factors_start + 1],
            values[negative_factors_start + 2],
        )
        var initial = max(
            values[0] / values[1], values[negative_start] / values[negative_start + 1]
        )
        var origin = 1.0e-4 * max(values[1], -negative_sign * values[negative_start + 1])
        var positive_origin = PinchingPoint(origin, origin * initial)
        var negative_origin = PinchingPoint(-origin, -origin * initial)
        var positive = Pinching4Envelope(values, 0, 1.0, 1.0, positive_origin, positive_factors)
        var negative = Pinching4Envelope(
            values, negative_start, -1.0, negative_sign, negative_origin, negative_factors
        )
        self.positive = positive
        self.negative = negative
        self.damage_rules = Array[PinchingDamage, 3](fill=PinchingDamage(values, damage_start))
        self.damage_rules[1] = PinchingDamage(values, damage_start + 5)
        self.damage_rules[2] = PinchingDamage(values, damage_start + 10)
        self.cycle_damage = cycle_damage
        self.bar_slip_damage = bar_slip_damage
        self.shear_yield_strain = None
        if shear_panel:
            var yield_stress = values[damage_start + 16]
            var first = positive.points[1]
            var second = positive.points[2]
            var third = positive.points[3]
            var strain = 0.0
            if yield_stress < second.stress and yield_stress > first.stress:
                strain = first.strain + (yield_stress - first.stress) / _line_tangent(first, second)
            elif yield_stress <= third.stress and yield_stress >= second.stress:
                strain = second.strain + (yield_stress - second.stress) / _line_tangent(
                    second, third
                )
            self.shear_yield_strain = strain
        self.energy_capacity = values[damage_start + 15] * max(positive.energy(), negative.energy())
        self.initial_tangent = positive_origin.stress / positive_origin.strain
        self.committed = Pinching4Step(
            0,
            negative_origin,
            positive_origin,
            negative.points[1].strain,
            positive.points[1].strain,
            0.0,
            0.0,
            Array[Float64, 3](fill=0.0),
        )
        self.trial = self.committed
        self.committed_increment = 0.0
        self.trial_increment = 0.0
        self.reverted_increment = 0.0
        self.stiffness_damage_used = 0.0
        self.strength_damage_used = 0.0
        self.positive_stiffness = positive.initial_stiffness
        self.negative_stiffness = negative.initial_stiffness
        self.positive_strength = 1.0
        self.negative_strength = 1.0
        self.minimum_damaged = self.committed.minimum
        self.maximum_damaged = self.committed.maximum

    def _positive_envelope(mut self, strength: Float64):
        self.trial.branch = 1
        self.trial.low = self.positive.scaled(0, strength)
        self.trial.high = self.positive.scaled(5, strength)

    def _negative_envelope(mut self, strength: Float64):
        self.trial.branch = 2
        self.trial.low = self.negative.scaled(5, strength)
        self.trial.high = self.negative.scaled(0, strength)

    def _positive_reloading(mut self, committed_point: PinchingPoint):
        self.trial.branch = 4
        self.trial.low = committed_point
        self.strength_damage_used = self.committed.damage[2]
        self.positive_strength = 1.0 - self.strength_damage_used
        var target_stress = self.positive.evaluate(self.maximum_damaged, self.positive_strength)[0]
        self.trial.high = PinchingPoint(self.maximum_damaged, target_stress)

    def _negative_reloading(mut self, committed_point: PinchingPoint):
        self.trial.branch = 3
        self.strength_damage_used = self.committed.damage[2]
        self.negative_strength = 1.0 - self.strength_damage_used
        var target_stress = self.negative.evaluate(self.minimum_damaged, self.negative_strength)[0]
        self.trial.low = PinchingPoint(self.minimum_damaged, target_stress)
        self.trial.high = committed_point

    def _select_branch(mut self, strain: Float64, committed_point: PinchingPoint):
        var increment = self.trial_increment
        if (
            self.trial.low.strain <= strain <= self.trial.high.strain
            and increment * self.committed_increment > 0.0
        ):
            return
        var branch = self.trial.branch
        if branch == 0:
            if strain > self.trial.high.strain:
                self._positive_envelope(1.0)
            elif strain < self.trial.low.strain:
                self._negative_envelope(1.0)
        elif branch == 1 and increment < 0.0:
            if committed_point.strain > self.trial.maximum:
                self.trial.maximum = strain - increment
            self.trial.maximum = max(self.trial.maximum, self.maximum_damaged)
            if strain < self.minimum_damaged:
                self.strength_damage_used = self.committed.damage[2]
                self.negative_strength = 1.0 - self.strength_damage_used
                self._negative_envelope(1.0)
            else:
                self._negative_reloading(committed_point)
            self.stiffness_damage_used = self.committed.damage[0]
            self.positive_stiffness = self.positive.initial_stiffness * (
                1.0 - self.stiffness_damage_used
            )
        elif branch == 2 and increment > 0.0:
            self.trial.minimum = min(
                min(self.trial.minimum, committed_point.strain), self.minimum_damaged
            )
            if strain > self.maximum_damaged:
                self.strength_damage_used = self.committed.damage[2]
                self.positive_strength = 1.0 - self.strength_damage_used
                self._positive_envelope(1.0)
            else:
                self._positive_reloading(committed_point)
            self.stiffness_damage_used = self.committed.damage[0]
            self.negative_stiffness = self.negative.initial_stiffness * (
                1.0 - self.stiffness_damage_used
            )
        elif branch == 3:
            if strain < self.trial.low.strain:
                self._negative_envelope(self.negative_strength)
            elif strain > self.maximum_damaged and increment > 0.0:
                self._positive_envelope(1.0)
            elif increment > 0.0:
                self._positive_reloading(committed_point)
                self.stiffness_damage_used = self.committed.damage[0]
                self.negative_stiffness = self.negative.initial_stiffness * (
                    1.0 - self.stiffness_damage_used
                )
        elif branch == 4:
            if strain > self.trial.high.strain:
                self._positive_envelope(self.positive_strength)
            elif strain < self.minimum_damaged and increment < 0.0:
                self._negative_envelope(self.negative_strength)
            elif increment < 0.0:
                self._negative_reloading(committed_point)
                self.stiffness_damage_used = self.committed.damage[0]
                self.positive_stiffness = self.positive.initial_stiffness * (
                    1.0 - self.stiffness_damage_used
                )

    def _reload_response(self, strain: Float64, positive: Bool) -> Tuple[Float64, Float64]:
        var direction = 1.0 if positive else -1.0
        var first = self.trial.low if positive else self.trial.high
        var last = self.trial.high if positive else self.trial.low
        var reload_envelope = self.positive if positive else self.negative
        var reload_stiffness = self.positive_stiffness if positive else self.negative_stiffness
        var reload_strength = self.positive_strength if positive else self.negative_strength
        var reload_limit = self.trial.maximum if positive else self.trial.minimum
        var unload_stiffness = (
            self.negative_stiffness if first.strain < 0.0 else self.positive_stiffness
        )
        var start = PinchingPoint(direction * first.strain, direction * first.stress)
        var end = PinchingPoint(direction * last.strain, direction * last.stress)
        var unload = _interpolate(start, end, 0.33)
        var reload = _interpolate(start, end, 0.67)
        if start.strain * end.strain < 0.0:
            var factors = reload_envelope.pinching
            var past_third = direction * reload_limit > direction * reload_envelope.points[3].strain
            var peak = direction * reload_envelope.points[4].stress * reload_strength
            var unload_force = peak if past_third else (
                direction * reload_envelope.points[3].stress * reload_strength
            )
            var reload_force = end.stress * factors.reload_force
            if not (positive and factors.unload_force == 0.0) and (
                factors.reload_force - factors.unload_force <= 1.0e-8
            ):
                var anchor_force = end.stress if past_third else unload_force
                reload_force = max(
                    anchor_force * factors.unload_force * (1.0 + 1.0e-6),
                    peak * (1.0 + 1.0e-6),
                )
            var reload_point = PinchingPoint(end.strain * factors.reload_strain, reload_force)
            if _line_tangent(reload_point, end) > reload_stiffness:
                reload_point.strain = end.strain - (end.stress - reload_force) / reload_stiffness
            if reload_point.strain >= start.strain:
                unload_force *= factors.unload_force
                var unload_point = PinchingPoint(
                    start.strain + (unload_force - start.stress) / unload_stiffness,
                    unload_force,
                )
                var adjust_unload = unload_point.strain < start.strain
                if adjust_unload:
                    unload_point = _interpolate(start, reload_point, 0.5)
                var tangent = _line_tangent(unload_point, reload_point)
                if adjust_unload or not (tangent > max(unload_stiffness, reload_stiffness)):
                    if not adjust_unload and (
                        reload_point.strain < unload_point.strain or tangent < 0.0
                    ):
                        if unload_point.strain > 0.0:
                            unload_point = _interpolate(start, reload_point, 0.5)
                        elif reload_point.strain < 0.0:
                            reload_point = _interpolate(unload_point, end, 0.5)
                        else:
                            var force = 0.5 * (reload_point.stress + unload_point.stress)
                            var spread = abs(force) / 100.0
                            var first_tangent = _line_tangent(start, unload_point)
                            var last_tangent = _line_tangent(reload_point, end)
                            unload_point.stress = force - spread
                            reload_point.stress = force + spread
                            unload_point.strain = (
                                start.strain + (unload_point.stress - start.stress) / first_tangent
                            )
                            reload_point.strain = (
                                end.strain - (end.stress - reload_point.stress) / last_tangent
                            )
                    unload = unload_point
                    reload = reload_point
        var points = Array[PinchingPoint, 4](fill=self.trial.low)
        if positive:
            points[1] = unload
            points[2] = reload
        else:
            points[1] = PinchingPoint(-reload.strain, -reload.stress)
            points[2] = PinchingPoint(-unload.strain, -unload.stress)
        points[3] = self.trial.high
        for i in range(3):
            if points[i + 1].strain < points[i].strain or points[i + 1].stress < points[i].stress:
                points[1] = _interpolate(points[0], points[3], 0.33)
                points[2] = _interpolate(points[0], points[3], 0.67)
                var tangent = _line_tangent(points[0], points[3])
                var secant = points[0].stress / points[0].strain
                if tangent > 1.0e-8 and tangent < secant:
                    points[1] = PinchingPoint(0.0, 0.0)
                    points[2] = PinchingPoint(0.5 * points[3].strain, 0.5 * points[3].stress)
                break
        if self.bar_slip_damage >= 0 and points[2].stress <= points[1].stress:
            if positive:
                points[2].stress = points[1].stress * 1.02
            else:
                points[1].stress = points[2].stress * 1.02
        var segment = 0
        for i in range(3):
            if strain >= points[i].strain:
                segment = i
        var tangent = _line_tangent(points[segment], points[segment + 1])
        if tangent == 0.0 and strain >= points[0].strain:
            segment = 2
            tangent = _line_tangent(points[segment], points[segment + 1])
        return (_line_value(points[segment], strain, tangent), tangent)

    def _update_damage(mut self, strain: Float64, stress: Float64):
        var demand = max(self.trial.maximum, -self.trial.minimum)
        var ultimate = max(self.positive.points[4].strain, -self.negative.points[4].strain)
        self.trial.cycles = self.committed.cycles + abs(self.trial_increment) / (4.0 * demand)
        if abs(strain) >= ultimate:
            return
        var stiffness = self.positive_stiffness if strain > 0.0 else self.negative_stiffness
        var elastic_energy = 0.5 * stress / stiffness * stress
        var k_pos = self.positive.evaluate(self.trial.maximum, self.positive_strength)[0]
        k_pos /= self.trial.maximum
        var k_neg = self.negative.evaluate(self.trial.minimum, self.negative_strength)[0]
        k_neg /= self.trial.minimum
        var stiffness_limit = 1.0 - max(
            k_pos / self.positive.initial_stiffness, k_neg / self.negative.initial_stiffness
        )
        stiffness_limit = max(0.0, stiffness_limit)
        for i in range(3):
            ref rule = self.damage_rules[i]
            var damage = rule.limit
            if self.trial.energy < self.energy_capacity:
                damage = rule.demand_coefficient * pow_nonneg(
                    demand / ultimate, rule.demand_exponent
                )
                if i == 2 and self.shear_yield_strain:
                    var peak = self.shear_yield_strain.value()
                    damage = self.committed.damage[2]
                    if peak == 0.0:
                        damage = 0.0
                    elif demand >= peak:
                        var a = rule.limit * ultimate / (ultimate - peak)
                        var b = -rule.limit * peak * ultimate / (ultimate - peak)
                        damage = a * (demand / ultimate) + b
                elif i == 2 and self.bar_slip_damage == 1:
                    var peak = self.positive.points[3].strain
                    var end = self.positive.points[4].strain
                    damage = self.committed.damage[2]
                    if demand >= peak:
                        var a = rule.limit * end * ultimate / (end - peak)
                        var b = -rule.limit * peak * ultimate / (end - peak)
                        damage = a * (demand / ultimate) + b
                if self.cycle_damage:
                    damage += rule.history_coefficient * pow_nonneg(
                        self.trial.cycles, rule.history_exponent
                    )
                elif self.trial.energy > elastic_energy:
                    var energy_ratio = (self.trial.energy - elastic_energy) / self.energy_capacity
                    damage += rule.history_coefficient * pow_nonneg(
                        energy_ratio, rule.history_exponent
                    )
                damage = min(damage, rule.limit)
            self.trial.damage[i] = min(damage, stiffness_limit) if i == 0 else damage

    def evaluate(
        mut self, strain: Float64, committed_strain: Float64, committed_stress: Float64
    ) -> Tuple[Float64, Float64]:
        self.trial = self.committed
        self.trial_increment = strain - committed_strain
        if abs(self.trial_increment) < 1.0e-12:
            self.trial_increment = 0.0
        self._select_branch(strain, PinchingPoint(committed_strain, committed_stress))
        var stress: Float64
        var tangent = self.initial_tangent
        if self.trial.branch == 0:
            stress = tangent * strain
        else:
            var response: Tuple[Float64, Float64]
            if self.trial.branch == 1:
                response = self.positive.evaluate(strain, self.positive_strength)
            elif self.trial.branch == 2:
                response = self.negative.evaluate(strain, self.negative_strength)
            else:
                response = self._reload_response(strain, self.trial.branch == 4)
            stress = response[0]
            tangent = response[1]
        self.trial.energy = self.committed.energy + (
            0.5 * (stress + committed_stress) * self.trial_increment
        )
        self._update_damage(strain, stress)
        return (stress, tangent)

    def commit(mut self):
        self.committed = self.trial
        self.committed_increment = (
            self.trial_increment if abs(self.trial_increment) > 1.0e-12 else self.reverted_increment
        )
        var stiffness = 1.0 - self.stiffness_damage_used
        self.positive_stiffness = self.positive.initial_stiffness * stiffness
        self.negative_stiffness = self.negative.initial_stiffness * stiffness
        self.maximum_damaged = self.trial.maximum * (1.0 + self.committed.damage[1])
        self.minimum_damaged = self.trial.minimum * (1.0 + self.committed.damage[1])
        self.positive_strength = 1.0 - self.strength_damage_used
        self.negative_strength = self.positive_strength

    def revert(mut self):
        self.trial = self.committed
        self.reverted_increment = self.committed_increment
