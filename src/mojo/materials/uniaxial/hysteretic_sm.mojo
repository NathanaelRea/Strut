from std.collections import Array, List

from materials.uniaxial.multilinear import StressStrainPoint
from simd_math import pow_nonneg


comptime _no_rotation_limit = 1.0e16
comptime _small = 1.0e-14


def hysteretic_sm_response_name(name: String) -> Bool:
    return name in [
        "MUy",
        "MU1",
        "defoPlastic",
        "thetaP",
        "defoDCR",
        "defoDCRMax",
        "defoLimitStates",
        "defoLimitStatesDCR",
        "defoLimitStatesDCRMax",
        "defoLimitStatesDCRMaxAbs",
        "forceLimitStates",
        "forceLimitStatesDCR",
        "AllData",
    ]


struct HystereticSMEnvelope(ImplicitlyCopyable, Movable):
    var reference: Array[StressStrainPoint, 7]
    var points: Array[StressStrainPoint, 7]
    var slopes: Array[Float64, 7]
    var unload_stiffness: Float64
    var elastic_rotation: Float64
    var elastic_stiffness: Float64
    var degradation: Float64

    def __init__(
        out self,
        values: List[Float64],
        offset: Int,
        elastic_rotation: Float64,
        degradation: Float64,
    ):
        self.reference = Array[StressStrainPoint, 7](fill=StressStrainPoint(0.0, 0.0))
        for i in range(7):
            self.reference[i] = StressStrainPoint(
                values[offset + 2 * i + 1], values[offset + 2 * i]
            )
        self.points = self.reference.copy()
        self.slopes = Array[Float64, 7](fill=0.0)
        self.unload_stiffness = 0.0
        self.elastic_rotation = elastic_rotation
        self.elastic_stiffness = self.points[0].stress / (
            elastic_rotation if elastic_rotation != 0.0 else self.points[0].strain
        )
        self.degradation = degradation
        self._slopes()

    def __init__(out self, *, copy: Self):
        self.reference = copy.reference.copy()
        self.points = copy.points.copy()
        self.slopes = copy.slopes.copy()
        self.unload_stiffness = copy.unload_stiffness
        self.elastic_rotation = copy.elastic_rotation
        self.elastic_stiffness = copy.elastic_stiffness
        self.degradation = copy.degradation

    def _slopes(mut self):
        self.slopes[0] = self.points[0].stress / self.points[0].strain
        self.unload_stiffness = self.slopes[0]
        for i in range(1, 7):
            var start = self.points[i - 1]
            var end = self.points[i]
            self.slopes[i] = (end.stress - start.stress) / (end.strain - start.strain)
            self.unload_stiffness = max(self.unload_stiffness, self.slopes[i])

    def energy(self) -> Float64:
        var area = (self.points[0].strain + self.elastic_rotation) * self.points[0].stress
        for i in range(1, 7):
            var start = self.points[i - 1]
            var end = self.points[i]
            area += (end.strain - start.strain) * (end.stress + start.stress)
        return area

    def degrade(mut self, damage: Float64):
        if self.degradation == 0.0 or damage <= 0.0:
            return
        var factor = max(1.0e-9, min(1.0, 1.0 - abs(self.degradation) * damage))
        for i in range(1, 7):
            self.points[i].stress = factor * self.reference[i].stress
            self.points[i].strain = self.reference[i].strain
            if self.degradation > 0.0:
                self.points[i].strain = self.reference[0].strain + factor * (
                    self.reference[i].strain - self.reference[0].strain
                )
        self._slopes()

    def evaluate(self, strain: Float64) -> Tuple[Float64, Float64]:
        if strain < 0.0:
            return (0.0, self.slopes[0] * 1.0e-9)
        if strain <= self.points[0].strain:
            return (self.slopes[0] * strain, self.slopes[0])
        for i in range(1, 7):
            var tangent = self.slopes[i]
            if strain <= self.points[i].strain or (i == 6 and tangent > 0.0):
                var anchor = self.points[i - 1]
                return (anchor.stress + tangent * (strain - anchor.strain), tangent)
        return (self.points[6].stress, self.slopes[0] * 1.0e-9)

    def rotation_limit(self, strain: Float64) -> Float64:
        if strain <= self.points[0].strain:
            return _no_rotation_limit
        for i in range(1, 7):
            if self.slopes[i] < 0.0 and (strain <= self.points[i].strain or i == 6):
                var limit = self.points[i - 1].strain - self.points[i - 1].stress / self.slopes[i]
                if self.evaluate(limit)[0] <= 0.0:
                    return limit
                return _no_rotation_limit
        return _no_rotation_limit

    def stiffness_factor(self, strain: Float64, exponent: Float64, elastic: Bool) -> Float64:
        var denominator = self.points[0].strain
        if elastic:
            denominator += self.elastic_rotation
        var factor = pow_nonneg(abs(strain / max(denominator, _small)), exponent)
        return 1.0 if factor < 1.0 else 1.0 / factor


@fieldwise_init
struct HystereticSMStep(ImplicitlyCopyable, Movable):
    var direction: Int
    var positive_demand: Float64
    var negative_demand: Float64
    var positive_ductility: Float64
    var negative_ductility: Float64
    var positive_zero: Float64
    var negative_zero: Float64
    var energy: Float64
    var peak_damage: Float64


struct HystereticSMHistory(ImplicitlyCopyable, Movable):
    var positive: HystereticSMEnvelope
    var negative: HystereticSMEnvelope
    var committed: HystereticSMStep
    var trial: HystereticSMStep
    var pinch_strain: Float64
    var pinch_force: Float64
    var ductility_damage: Float64
    var energy_damage: Float64
    var stiffness_exponent: Float64
    var energy_capacity: Float64

    def __init__(out self, values: List[Float64]):
        self.positive = HystereticSMEnvelope(values, 0, values[35], values[33])
        self.negative = HystereticSMEnvelope(values, 14, values[36], values[34])
        self.pinch_strain = values[28]
        self.pinch_force = values[29]
        self.ductility_damage = values[30]
        self.energy_damage = values[31]
        self.stiffness_exponent = values[32]
        self.energy_capacity = 0.5 * (self.positive.energy() + self.negative.energy())
        self.committed = HystereticSMStep(
            0,
            0.0,
            0.0,
            self.positive.points[0].strain,
            self.negative.points[0].strain,
            0.0,
            0.0,
            0.0,
            0.0,
        )
        self.trial = self.committed

    def __init__(out self, *, copy: Self):
        self.positive = copy.positive
        self.negative = copy.negative
        self.committed = copy.committed
        self.trial = copy.trial
        self.pinch_strain = copy.pinch_strain
        self.pinch_force = copy.pinch_force
        self.ductility_damage = copy.ductility_damage
        self.energy_damage = copy.energy_damage
        self.stiffness_exponent = copy.stiffness_exponent
        self.energy_capacity = copy.energy_capacity

    def _ductile_damage(mut self, positive: Bool) -> Float64:
        var envelope = self.positive if positive else self.negative
        var demand = self.committed.positive_demand if positive else self.committed.negative_demand
        var previous = (
            self.committed.positive_ductility if positive else self.committed.negative_ductility
        )
        var yield_strain = envelope.points[0].strain
        if demand <= yield_strain:
            return 0.0
        var ductility = max(demand, previous)
        if positive:
            self.trial.positive_ductility = ductility
        else:
            self.trial.negative_ductility = ductility
        var total_yield = max(yield_strain + envelope.elastic_rotation, _small)
        return abs(self.ductility_damage) * (ductility - yield_strain) / total_yield

    def _increment(
        mut self,
        positive: Bool,
        strain: Float64,
        increment: Float64,
        committed_strain: Float64,
        committed_stress: Float64,
    ) -> Tuple[Float64, Float64]:
        var direction = 1.0 if positive else -1.0
        var target_direction = 1 if positive else 2
        var target = self.positive if positive else self.negative
        var opposite = self.negative if positive else self.positive
        var target_demand = (
            self.committed.positive_demand if positive else self.committed.negative_demand
        )
        var opposite_demand = (
            self.committed.negative_demand if positive else self.committed.positive_demand
        )
        var target_factor = target.stiffness_factor(
            target_demand, self.stiffness_exponent, target_demand > target.points[0].strain
        )
        var opposite_factor = opposite.stiffness_factor(
            opposite_demand, self.stiffness_exponent, opposite_demand > opposite.points[0].strain
        )
        var reversal = self.trial.direction != target_direction
        self.trial.direction = target_direction
        if reversal and direction * committed_stress <= 0.0:
            var total_opposite = opposite_demand
            if opposite.elastic_rotation != 0.0:
                total_opposite -= direction * committed_stress / opposite.elastic_stiffness
            opposite_factor = opposite.stiffness_factor(
                total_opposite, self.stiffness_exponent, True
            )
            var opposite_stiffness = opposite.unload_stiffness * opposite_factor
            var zero = -direction * (committed_strain - committed_stress / opposite_stiffness)
            if positive:
                self.trial.negative_zero = zero
            else:
                self.trial.positive_zero = zero
            var energy = (
                self.committed.energy
                - 0.5 * committed_stress / opposite_stiffness * committed_stress
            )
            energy = max(0.0, energy)
            var degradation = (
                self.energy_damage * energy / self.energy_capacity if self.energy_capacity
                > 0.0 else 0.0
            )
            if self.ductility_damage < 0.0:
                degradation += self._ductile_damage(True) + self._ductile_damage(False)
            else:
                degradation += self._ductile_damage(positive)
            degradation = min(max(0.0, degradation), 1.0e6)
            if positive:
                self.positive.degrade(degradation)
                target = self.positive
            else:
                self.negative.degrade(degradation)
                target = self.negative
            degradation = max(degradation, self.committed.peak_damage)
            var ratio = (1.0 + degradation) / (1.0 + self.committed.peak_damage)
            target_demand *= ratio
            self.trial.peak_damage = degradation

        target_demand = max(min(target_demand, _no_rotation_limit), target.points[0].strain)
        if positive:
            self.trial.positive_demand = target_demand
        else:
            self.trial.negative_demand = target_demand
        var opposite_zero = self.trial.negative_zero if positive else self.trial.positive_zero
        var release = -min(opposite.rotation_limit(opposite_demand), opposite_zero)
        var max_force = target.evaluate(target_demand)[0]
        var target_tangent = target.unload_stiffness * target_factor
        var shifted = target_demand - (1.0 - self.pinch_force) * max_force / target_tangent
        var pinch = release + (shifted - release) * self.pinch_strain
        var oriented_strain = direction * strain
        var stress: Float64
        var tangent: Float64
        if oriented_strain < -opposite_zero:
            tangent = opposite.unload_stiffness * opposite_factor
            stress = direction * (committed_stress + tangent * increment)
            if stress >= 0.0:
                return (0.0, opposite.unload_stiffness * 1.0e-9)
        elif oriented_strain < pinch:
            if oriented_strain <= release:
                return (0.0, target.unload_stiffness * 1.0e-9)
            tangent = max_force * self.pinch_force / (pinch - release)
            stress = (oriented_strain - release) * tangent
        else:
            tangent = (1.0 - self.pinch_force) * max_force / (target_demand - pinch)
            stress = self.pinch_force * max_force + (oriented_strain - pinch) * tangent
        if oriented_strain >= -opposite_zero:
            var elastic_stress = direction * (committed_stress + target_tangent * increment)
            if elastic_stress < stress:
                stress = elastic_stress
                tangent = target_tangent
        return (direction * stress, tangent)

    def evaluate(
        mut self,
        strain: Float64,
        committed_strain: Float64,
        committed_stress: Float64,
        previous_response: Tuple[Float64, Float64],
    ) -> Tuple[Float64, Float64]:
        if self.trial.direction == 0 and strain == 0.0:
            return previous_response
        var peak = self.trial.peak_damage
        var previous_direction = self.trial.direction
        self.trial = self.committed
        self.trial.peak_damage = peak
        var increment = strain - committed_strain
        if abs(increment) < 2.220446049250313e-16:
            self.trial.direction = previous_direction
            return previous_response
        if self.trial.direction == 0:
            self.trial.direction = 2 if increment < 0.0 else 1
        var response: Tuple[Float64, Float64]
        if strain >= self.committed.positive_demand:
            self.trial.positive_demand = strain
            self.trial.direction = 1
            response = self.positive.evaluate(strain)
        elif strain <= -self.committed.negative_demand:
            self.trial.negative_demand = -strain
            self.trial.direction = 2
            var negative = self.negative.evaluate(-strain)
            response = (-negative[0], negative[1])
        else:
            response = self._increment(
                increment > 0.0, strain, increment, committed_strain, committed_stress
            )
        self.trial.energy = (
            self.committed.energy + 0.5 * (committed_stress + response[0]) * increment
        )
        return response

    def response(
        self,
        name: String,
        strain: Float64,
        stress: Float64,
        tangent: Float64,
        tag: Float64,
        properties: List[Float64],
    ) -> List[Float64]:
        var envelope = self.positive if strain > 0.0 else self.negative
        var positive = strain > 0.0
        var sign = 1.0 if positive else -1.0
        var yield_rotation = envelope.points[0].strain
        if name in ["MUy", "MU1"]:
            return [abs(strain) / (yield_rotation + envelope.elastic_rotation)]
        if name in ["defoPlastic", "thetaP"]:
            if abs(strain) <= yield_rotation:
                return [0.0]
            return [strain - stress / envelope.points[0].stress * yield_rotation]
        ref c = self.committed
        var values: List[Float64] = []
        if name == "defoDCR":
            for i in range(7):
                values.append(sign * strain / envelope.points[i].strain)
        elif name == "defoDCRMax":
            for i in range(7):
                values.append(c.positive_zero / self.positive.points[i].strain)
            for i in range(7):
                values.append(c.negative_zero / self.negative.points[i].strain)
        elif name == "AllData":
            values.append(tag)
            for i in range(7):
                values.append(self.positive.points[i].stress)
                values.append(self.positive.points[i].strain)
            for i in range(7):
                values.append(-self.negative.points[i].stress)
                values.append(-self.negative.points[i].strain)
            values.extend(
                [
                    self.pinch_strain,
                    self.pinch_force,
                    self.ductility_damage,
                    self.energy_damage,
                    self.stiffness_exponent,
                    self.positive.degradation,
                    self.negative.degradation,
                    self.positive.elastic_rotation,
                    -self.negative.elastic_rotation,
                    self.energy_capacity,
                    c.positive_demand,
                    -c.negative_demand,
                    c.positive_zero,
                    -c.negative_zero,
                    c.energy,
                    Float64(c.direction),
                    stress,
                    strain,
                    tangent,
                ]
            )
        elif len(properties) > 37:
            var deformation_end = 38 + Int(properties[37])
            if name in ["forceLimitStates", "forceLimitStatesDCR"]:
                for i in range(deformation_end, len(properties)):
                    var limit = properties[i]
                    values.append(limit if name == "forceLimitStates" else stress / limit)
            else:
                for i in range(38, deformation_end):
                    var limit = properties[i]
                    if name == "defoLimitStates":
                        values.append(limit)
                    elif name == "defoLimitStatesDCR":
                        values.append(strain / limit)
                    elif name == "defoLimitStatesDCRMax":
                        values.append(
                            (c.positive_zero if limit > 0.0 else -c.negative_zero) / limit
                        )
                    elif name == "defoLimitStatesDCRMaxAbs":
                        var negative = abs(c.negative_zero / limit)
                        var positive = abs(c.positive_zero / limit)
                        values.append(positive if positive > negative else negative)
        return values^

    def commit(mut self):
        self.committed = self.trial

    def revert(mut self):
        self.trial = self.committed
