from std.collections import List
from std.ffi import external_call

from materials.uniaxial.multilinear import StressStrainPoint


comptime IMKPoint = StressStrainPoint


def _power(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


def _unit_damage(damage: Float64) -> Float64:
    # OpenSees preserves NaN when the input to a nonintegral power is negative.
    return 0.0 if damage < 0.0 else (1.0 if damage > 1.0 else damage)


def _slope(first: IMKPoint, last: IMKPoint) -> Float64:
    return (last.stress - first.stress) / (last.strain - first.strain)


struct IMKSide(ImplicitlyCopyable, Movable):
    var yield_point: IMKPoint
    var capping: IMKPoint
    var local_peak: IMKPoint
    var global_peak: IMKPoint
    var residual_force: Float64
    var residual_strain: Float64
    var ultimate_strain: Float64
    var post_yield: Float64
    var post_cap: Float64
    var initial_post_cap: Float64
    var initial_yield_force: Float64
    var deterioration: Float64

    def __init__(out self, values: List[Float64], start: Int, stiffness: Float64, damage: Float64):
        var negative = start == 7
        var pre_cap = abs(values[start]) if negative else values[start]
        var post_cap = abs(values[start + 1]) if negative else values[start + 1]
        self.ultimate_strain = abs(values[start + 2]) if negative else values[start + 2]
        var force = abs(values[start + 3]) if negative else values[start + 3]
        self.initial_yield_force = force
        self.yield_point = IMKPoint(force / stiffness, force)
        var cap_force = force * values[start + 4]
        self.capping = IMKPoint(self.yield_point.strain + pre_cap, cap_force)
        self.post_yield = (cap_force - force) / pre_cap
        self.initial_post_cap = cap_force / post_cap
        self.post_cap = -self.initial_post_cap
        self.residual_force = force * values[start + 5]
        self.residual_strain = (
            self.residual_force - cap_force
        ) / self.post_cap + self.capping.strain
        self.local_peak = self.yield_point
        self.global_peak = self.yield_point
        self.deterioration = damage

    def update(
        mut self,
        stiffness: Float64,
        strength_damage: Float64,
        cap_damage: Float64,
        reload_damage: Float64,
        peak_oriented: Bool,
        previous: IMKPoint,
        unload: Float64,
    ):
        var cap_intercept = self.capping.stress - self.post_cap * self.capping.strain
        var strength = 1.0 - strength_damage * self.deterioration
        self.yield_point.stress *= strength
        self.post_yield *= strength
        cap_intercept *= 1.0 - cap_damage * self.deterioration
        self.yield_point.strain = self.yield_point.stress / stiffness
        if not peak_oriented:
            self.post_cap = 0.0
            if self.yield_point.stress >= self.residual_force:
                self.post_cap = (
                    -self.initial_post_cap
                    * (self.yield_point.stress - self.residual_force)
                    / (self.initial_yield_force - self.residual_force)
                )
        var yield_intercept = self.yield_point.stress - self.post_yield * self.yield_point.strain
        self.capping.strain = 0.0 if self.post_yield <= self.post_cap else (
            cap_intercept - yield_intercept
        ) / (self.post_yield - self.post_cap)
        self.capping.stress = yield_intercept + self.post_yield * self.capping.strain
        if peak_oriented:
            self.global_peak.strain *= 1.0 + reload_damage * self.deterioration
            var peak = self.global_peak.strain
            var force: Float64
            if peak < self.yield_point.strain:
                force = stiffness * peak
            elif peak < self.capping.strain:
                force = self.yield_point.stress + self.post_yield * (peak - self.yield_point.strain)
            else:
                force = self.capping.stress + self.post_cap * (peak - self.capping.strain)
            self.global_peak.stress = max(force, self.residual_force)
            self.residual_strain = (
                self.residual_force - self.capping.stress + self.post_cap * self.capping.strain
            ) / self.post_cap
        else:
            var candidate = (self.capping.stress - self.residual_force) / (
                self.capping.strain
                - previous.strain
                - (self.residual_force - previous.stress) / unload
            )
            if self.capping.stress < self.residual_force:
                self.yield_point = IMKPoint(self.residual_force / stiffness, self.residual_force)
                self.capping = IMKPoint(0.0, self.residual_force)
                self.post_yield = 0.0
                self.post_cap = 0.0
            elif candidate > 0.0 and self.post_yield > candidate:
                self.post_yield = candidate

    def backbone_force(self, strain: Float64) -> Float64:
        var slope = self.post_yield if strain < self.capping.strain else self.post_cap
        return self.capping.stress + (strain - self.capping.strain) * slope

    def reached_residual(self, strain: Float64, force: Float64) -> Bool:
        if self.post_cap == 0.0:
            return force == self.residual_force
        var limit = (
            self.residual_force - self.capping.stress + self.post_cap * self.capping.strain
        ) / self.post_cap
        return strain >= limit


@fieldwise_init
struct IMKStep(ImplicitlyCopyable, Movable):
    var positive: IMKSide
    var negative: IMKSide
    var unload: Float64
    var reload: Float64
    var energy: Float64
    var energy_at_excursion: Float64
    var failure: Int
    var branch: Int
    var on_backbone: Bool
    var pinch: IMKPoint
    var stress: Float64
    var tangent: Float64


struct IMKHistory(ImplicitlyCopyable, Movable):
    var stiffness: Float64
    var reference_strength: Float64
    var reference_cap: Float64
    var reference_reload: Float64
    var reference_unload: Float64
    var strength_exponent: Float64
    var cap_exponent: Float64
    var reload_exponent: Float64
    var unload_exponent: Float64
    var pinch_force: Float64
    var pinch_strain: Float64
    var pinched: Bool
    var peak_oriented: Bool
    var committed: IMKStep
    var trial: IMKStep

    def __init__(out self, values: List[Float64]):
        self.stiffness = values[0]
        self.pinched = len(values) == 25
        self.peak_oriented = len(values) >= 23
        var reference_force = values[4]
        self.reference_strength = values[13] * reference_force
        self.reference_cap = values[14] * reference_force
        self.reference_reload = values[15] * reference_force if self.peak_oriented else 0.0
        self.reference_unload = values[16 if self.peak_oriented else 15] * reference_force
        self.strength_exponent = values[17 if self.peak_oriented else 16]
        self.cap_exponent = values[18 if self.peak_oriented else 17]
        self.reload_exponent = values[19] if self.peak_oriented else 0.0
        self.unload_exponent = values[20 if self.peak_oriented else 18]
        self.pinch_force = values[23] if self.pinched else 0.0
        self.pinch_strain = values[24] if self.pinched else 0.0
        var positive = IMKSide(values, 1, self.stiffness, values[21 if self.peak_oriented else 19])
        var negative = IMKSide(values, 7, self.stiffness, values[22 if self.peak_oriented else 20])
        self.committed = IMKStep(
            positive,
            negative,
            self.stiffness,
            self.stiffness,
            0.0,
            0.0,
            0,
            0,
            False,
            IMKPoint(0.0, 0.0),
            0.0,
            self.stiffness,
        )
        self.trial = self.committed

    def _reloading_target(
        mut self, side: IMKSide, direction: Float64, offset: Int, previous: IMKPoint
    ):
        var zero = previous.strain - previous.stress / self.trial.unload
        var global_stiffness = side.global_peak.stress / (side.global_peak.strain - zero)
        var local_stiffness = side.local_peak.stress / (side.local_peak.strain - zero)
        if self.pinched:
            var plastic = side.global_peak.strain - side.global_peak.stress / self.trial.unload
            var pinch_strain = (1.0 - self.pinch_strain) * plastic
            var pinch_force = (
                self.pinch_force
                * side.global_peak.stress
                * (pinch_strain - zero)
                / (side.global_peak.strain - zero)
            )
            self.trial.pinch = IMKPoint(direction * pinch_strain, direction * pinch_force)
            if zero < pinch_strain:
                self.trial.branch = offset + 2
                self.trial.reload = pinch_force / (pinch_strain - zero)
                return
        if (
            zero < side.local_peak.strain
            and side.local_peak.stress < side.global_peak.stress
            and local_stiffness > global_stiffness
        ):
            self.trial.branch = offset + 3
            self.trial.reload = local_stiffness
        else:
            self.trial.branch = offset + 4
            self.trial.reload = global_stiffness

    def _peak_oriented_force(
        mut self, strain: Float64, previous: IMKPoint, elastic_force: Float64
    ) -> Float64:
        if self.trial.branch == 0:
            if strain > self.trial.positive.yield_point.strain:
                self.trial.branch = 5
            elif strain < -self.trial.negative.yield_point.strain:
                self.trial.branch = 15
            else:
                return self.stiffness * strain
        if self.trial.branch == 1:
            if previous.stress > 0.0 and strain > self.trial.positive.local_peak.strain:
                self._resume_reloading(True)
            elif previous.stress < 0.0 and strain < -self.trial.negative.local_peak.strain:
                self._resume_reloading(False)
            else:
                return elastic_force
        var positive = self.trial.branch < 10
        var direction = 1.0 if positive else -1.0
        var offset = 0 if positive else 10
        var side = self.trial.positive if positive else self.trial.negative
        var branch = self.trial.branch - offset
        var x = direction * strain
        var pinch = IMKPoint(
            direction * self.trial.pinch.strain, direction * self.trial.pinch.stress
        )
        if branch == 2 and x > pinch.strain:
            var global_stiffness = _slope(pinch, side.global_peak)
            var local_stiffness = _slope(pinch, side.local_peak)
            if (
                pinch.strain < side.local_peak.strain
                and pinch.stress < side.local_peak.stress
                and side.local_peak.stress < side.global_peak.stress
                and local_stiffness > global_stiffness
            ):
                self.trial.reload = local_stiffness
                branch = 3
            else:
                self.trial.reload = global_stiffness
                branch = 4
        if branch == 3 and x > side.local_peak.strain:
            self.trial.reload = _slope(side.local_peak, side.global_peak)
            branch = 4
        if branch == 4 and x > side.global_peak.strain:
            branch = 5
        if branch == 5 and x > side.capping.strain:
            branch = 6
        if branch == 6 and x > side.residual_strain:
            branch = 7
        self.trial.branch = offset + branch
        if branch == 7:
            return direction * side.residual_force
        if branch >= 5:
            var tangent = side.post_yield if branch == 5 else side.post_cap
            return direction * (side.capping.stress + tangent * (x - side.capping.strain))
        var anchor = pinch if branch == 2 else (
            side.local_peak if branch == 3 else side.global_peak
        )
        return direction * (anchor.stress + self.trial.reload * (x - anchor.strain))

    def _resume_reloading(mut self, positive: Bool):
        var side = self.trial.positive if positive else self.trial.negative
        var direction = 1.0 if positive else -1.0
        var offset = 0 if positive else 10
        var pinch = IMKPoint(
            direction * self.trial.pinch.strain, direction * self.trial.pinch.stress
        )
        var pinch_stiffness = _slope(side.local_peak, pinch)
        var global_stiffness = _slope(side.local_peak, side.global_peak)
        if (
            self.pinched
            and side.local_peak.strain < pinch.strain < side.global_peak.strain
            and side.local_peak.stress < pinch.stress < side.global_peak.stress
            and pinch_stiffness < global_stiffness
        ):
            self.trial.reload = pinch_stiffness
            self.trial.branch = offset + 2
        else:
            self.trial.reload = global_stiffness
            self.trial.branch = offset + 4

    def evaluate(
        mut self, strain: Float64, committed_strain: Float64, previous_tangent: Float64
    ) -> Tuple[Float64, Float64]:
        self.trial = self.committed
        self.trial.tangent = previous_tangent
        var previous_force = self.committed.stress
        var increment = strain - committed_strain
        if self.trial.failure == 5:
            self.trial.stress = 0.0
        elif increment != 0.0:
            self._step(strain, committed_strain, previous_force, increment)
        if self.trial.tangent == 0.0:
            self.trial.tangent = 1.0e-6
        return (self.trial.stress, self.trial.tangent)

    def _step(
        mut self,
        strain: Float64,
        committed_strain: Float64,
        previous_force: Float64,
        increment: Float64,
    ):
        var on_backbone = self.trial.branch > 1 if self.peak_oriented else self.trial.on_backbone
        var failure = False
        if on_backbone and (
            previous_force * increment < 0.0
            or (previous_force == 0.0 and committed_strain * increment <= 0.0)
        ):
            self.trial.on_backbone = False
            self.trial.branch = 1
            if self.peak_oriented:
                if previous_force > 0.0:
                    self.trial.positive.local_peak = IMKPoint(committed_strain, previous_force)
                    if committed_strain > self.trial.positive.global_peak.strain:
                        self.trial.positive.global_peak = self.trial.positive.local_peak
                else:
                    self.trial.negative.local_peak = IMKPoint(-committed_strain, -previous_force)
                    if -committed_strain > self.trial.negative.global_peak.strain:
                        self.trial.negative.global_peak = self.trial.negative.local_peak
            var stored = 0.5 * (previous_force / self.trial.unload) * previous_force
            var available = self.trial.energy - stored
            var excursion = self.trial.energy - self.trial.energy_at_excursion - stored
            var damage = _power(
                excursion / (self.reference_unload - available), self.unload_exponent
            )
            failure = damage > 1.0
            self.trial.unload *= 1.0 - _unit_damage(damage)
            if not self.peak_oriented and self.trial.failure > 1:
                self.trial.unload = 0.5 * self.stiffness
        var force = previous_force + self.trial.unload * increment
        var positive = increment > 0.0
        var direction = 1.0 if positive else -1.0
        var offset = 0 if positive else 10
        var side = self.trial.positive if positive else self.trial.negative
        var previous = IMKPoint(direction * committed_strain, direction * previous_force)
        var new_excursion = self.trial.branch == 1 if self.peak_oriented else (
            not self.trial.on_backbone and self.trial.failure > 0
        )
        if new_excursion and previous_force * force <= 0.0:
            var energy = max(0.0, self.trial.energy - self.trial.energy_at_excursion)
            var strength = _power(
                energy / (self.reference_strength - self.trial.energy), self.strength_exponent
            )
            var cap = _power(energy / (self.reference_cap - self.trial.energy), self.cap_exponent)
            var reload = _power(
                energy / (self.reference_reload - self.trial.energy), self.reload_exponent
            ) if self.peak_oriented else 0.0
            failure = failure or strength > 1.0 or cap > 1.0 or reload > 1.0
            self.trial.energy_at_excursion = self.trial.energy
            side.update(
                self.stiffness,
                _unit_damage(strength),
                _unit_damage(cap),
                _unit_damage(reload),
                self.peak_oriented,
                previous,
                self.trial.unload,
            )
            if positive:
                self.trial.positive = side
            else:
                self.trial.negative = side
            if self.peak_oriented:
                self._reloading_target(side, direction, offset, previous)
        if self.peak_oriented:
            force = self._peak_oriented_force(
                strain, IMKPoint(committed_strain, previous_force), force
            )
            if (
                failure
                or self.trial.positive.global_peak.stress == 0.0
                or self.trial.negative.global_peak.stress == 0.0
                or (self.trial.branch == 7 and force <= 0.0)
                or (self.trial.branch == 17 and force >= 0.0)
                or direction * strain >= side.ultimate_strain
            ):
                force = 0.0
                self.trial.failure = 5
        else:
            var limit = side.backbone_force(direction * strain)
            var failed_direction = 3 if positive else 4
            var failed_opposite = 4 if positive else 3
            if limit < side.residual_force or self.trial.failure == failed_opposite:
                limit = side.residual_force
            if self.trial.failure == failed_direction:
                limit = 0.0
            if direction * force > limit:
                force = direction * limit
                self.trial.on_backbone = True
            var reached_residual = self.trial.positive.reached_residual(strain, force) or (
                self.trial.negative.reached_residual(-strain, -force)
            )
            if failure:
                force = 0.0
                self.trial.failure = 5
            elif direction * strain >= side.ultimate_strain or (
                self.trial.on_backbone and direction * force <= 0.0
            ):
                force = 0.0
                self.trial.failure = (
                    5 if self.trial.failure == failed_opposite else failed_direction
                )
            elif self.trial.failure < 2 and reached_residual:
                self.trial.failure = 2
            elif self.trial.failure == 0 and self.trial.on_backbone:
                self.trial.failure = 1
        self.trial.energy += 0.5 * (force + previous_force) * increment
        self.trial.stress = force
        self.trial.tangent = (force - previous_force) / increment

    def commit(mut self):
        self.committed = self.trial

    def revert(mut self):
        self.trial = self.committed
